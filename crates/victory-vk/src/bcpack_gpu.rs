//! BCPack's entropy stage on the card (B2 Phase 2a): many DirectStorage
//! streams decoded in one compute dispatch, byte for byte what
//! `victory_formats::bcpack::decode_lanes` makes on the CPU. The rest of a
//! decode (records into BC blocks, `bcpack::unpack_records`) stays on the
//! CPU: it is per format, short, and 20-30% of the CPU decode's time; the
//! lane stage is 70-80% of it (`bcpack_throughput`: BC1/BC4 81%, BC7 68%).
//! The lane stage is format-blind (each format is a lane layout: widths and
//! symbols per block), so one program serves BC1, BC3, BC4, BC5, BC6H and
//! BC7.
//!
//! # The program
//!
//! One workgroup of 16 invocations per stream, invocation `j` the stream's
//! rANS lane `j` (lanes past the layout's 12 or 16 idle), all 16 in one
//! subgroup with lane index `j` (checked at the start of each workgroup:
//! otherwise the stream reports failure and the CPU decodes it). The CPU
//! runs the schedule one lane after another; here each round is:
//!
//! 1. every lane not stalled steps (header, length or payload byte; at most
//!    one symbol), on its own state;
//! 2. the lanes that want a byte are a ballot; each counts the wanting lanes
//!    before it (`prefix`): the CPU's lanes take bytes in lane order, at
//!    most [`ROUND_BYTES`] a round and none past the stream's end, so lane
//!    `j` takes byte `in + prefix` iff `prefix < min(8, len - in)`, and had
//!    `min(prefix, 8, len - in)` bytes taken before it (its stall test);
//! 3. lanes that hold a symbol and are not stalled deliver it into their
//!    own register (row `r` of the block in byte `r`), and are a second
//!    ballot, which every invocation folds into the same `done` mask, row,
//!    block and idle count. A whole block's record is gathered from the
//!    lanes' registers through shared memory and goes out in words (each
//!    record byte is written once, so the output needs no clearing).
//!
//! Every invocation folds the same ballots, so the loop stays uniform: a
//! round has no barrier and no shared atomic (barriers come only at a
//! window refill and a block's end, both uniform).
//!
//! A stream's rounds run one after another, each a chain of dependent
//! steps, so a batch takes as long as its longest stream's rounds: nothing
//! a round reads is outside registers and shared memory. The models are
//! loaded once per workgroup ([`MODEL_WORDS`] each, 18.5 KiB in all; a
//! symbol's bucket is a count of the bucket starts at or below its slot,
//! the CPU's "last bucket starting at or below", without the CPU's window
//! table; the division is a 32-bit multiply by the reciprocal). The stream
//! is read through a 256-byte window in shared memory, refilled every
//! 30-odd rounds. (Shuffles with per-lane indices, for the window held in
//! registers and for the block's gather, measured 55% slower on the card.)
//! A stream that stalls (four rounds with nothing read or delivered, the
//! CPU's "ends early or is corrupt") stops and reports failure; its request
//! is decoded on the CPU, which reports the error as before.
//!
//! # Buffers (device addresses in the push block, no descriptors)
//!
//! - tables: [`MODEL_WORDS`] words per model ([`pack_tables`]);
//! - input: [`HEADER_WORDS`] words per stream, then the streams' bytes;
//! - output: one result word per stream (0 ok, 1 failed), then the records.
//!
//! The program is `bcpack_gpu.hlsl`, compiled by dxc into [`spv::SPIRV`].
//! Capabilities: `Shader`, `Int64` (device addresses),
//! `PhysicalStorageBufferAddresses`, `GroupNonUniform` with `Vote` and
//! `Ballot` ([`BcpackGpu::new`] checks the card offers them in compute, on
//! subgroups of at least 16; no 8-bit storage).

use ash::vk;
use victory_formats::bcpack::{Layout, RANS_BUCKETS, RANS_MODELS, RANS_ROUND_BYTES, Tables};

use crate::device::{Buf, Device};

/// Invocations per workgroup: one per lane (layouts have 12 or 16).
pub const LANES: u32 = 16;
/// Header words per stream in the input buffer.
pub const HEADER_WORDS: usize = 8;
/// Words per model in the tables buffer: frequencies (9), bucket starts
/// (10), reciprocals' low and high words (9 + 9). All 128 models are a
/// whole number of 16-byte loads (the program's).
pub const MODEL_WORDS: usize = RANS_BUCKETS + (RANS_BUCKETS + 1) + 2 * RANS_BUCKETS;
const _: () = assert!((RANS_MODELS * MODEL_WORDS).is_multiple_of(4));
/// Where a model's bucket starts and reciprocals begin in its words (the
/// HLSL's `AT_*`; the frequencies are at 0).
pub const AT_START: u32 = RANS_BUCKETS as u32;
pub const AT_RECIP_LO: u32 = AT_START + RANS_BUCKETS as u32 + 1;
pub const AT_RECIP_HI: u32 = AT_RECIP_LO + RANS_BUCKETS as u32;
/// Stream bytes the program's window holds.
pub const WINDOW_BYTES: u32 = 256;
/// Push block: three 64-bit addresses (tables, input, output), low word
/// first, and two spare words.
pub const PUSH_BYTES: u32 = 32;
/// Stream bytes all lanes take in one round at most.
pub const ROUND_BYTES: u32 = RANS_ROUND_BYTES as u32;

/// Streams one dispatch takes at most (its workgroup count).
pub const MAX_STREAMS: usize = 4096;

/// The tables as the program reads them.
pub fn pack_tables(t: &Tables) -> Vec<u32> {
    let r = t.rans();
    let mut out = Vec::with_capacity(RANS_MODELS * MODEL_WORDS);
    for m in 0..RANS_MODELS {
        out.extend_from_slice(&r.freq[m]);
        out.extend_from_slice(&r.start[m]);
        out.extend(r.recip[m].iter().map(|&v| v as u32));
        out.extend(r.recip[m].iter().map(|&v| (v >> 32) as u32));
    }
    debug_assert_eq!(out.len(), RANS_MODELS * MODEL_WORDS);
    out
}

/// One stream to decode: its lane layout, its bytes (after zlib, if any),
/// and the blocks its destination holds.
#[derive(Clone, Copy)]
pub struct Stream<'a> {
    pub layout: Layout,
    pub src: &'a [u8],
    pub blocks: usize,
}

impl Stream<'_> {
    /// Bytes of records it makes.
    pub fn records(&self) -> usize {
        self.blocks * self.layout.stride()
    }
}

/// Whether a stream of `src_len` bytes making `records` bytes of records
/// fits a batch alone, in a decoder made with `input_bytes` and
/// `output_bytes` of buffers ([`BcpackGpu::new`]); callers check before
/// they hand a stream over, without the decoder's lock.
pub fn fits_alone(src_len: usize, records: usize, input_bytes: u64, output_bytes: u64) -> bool {
    let input = (HEADER_WORDS * 4 + src_len.next_multiple_of(4)) as u64;
    let output = (4 + records.next_multiple_of(4)) as u64;
    input <= input_bytes && output <= output_bytes && src_len < u32::MAX as usize
}

/// The header words of a stream (see the module doc).
fn header(s: &Stream, src_at: u32, rec_at: u32, result: u32) -> [u32; HEADER_WORDS] {
    let (mut lo, mut hi) = (0u32, 0u32);
    for (j, &w) in s.layout.widths.iter().enumerate() {
        if j < 8 {
            lo |= u32::from(w) << (4 * j);
        } else {
            hi |= u32::from(w) << (4 * (j - 8));
        }
    }
    [
        src_at,
        s.src.len() as u32,
        rec_at,
        s.blocks as u32,
        lo,
        hi,
        s.layout.widths.len() as u32 | (s.layout.per as u32) << 8,
        result,
    ]
}

/// The compiled program (`bcpack_gpu.hlsl`; the header has the dxc command).
#[path = "bcpack_gpu_spv.rs"]
pub mod spv;

// ---------------------------------------------------------------------------
// The runner.
// ---------------------------------------------------------------------------

/// The decoder: its pipeline, its buffers (tables; input written by the
/// host and its copy in the card's memory; output), and its own command
/// buffer and fence on the device's background queue
/// ([`crate::device::queues::Queues::background`]): no title queue, no
/// submitter lock, no title timeline. Used by one thread at a time (the
/// caller's lock), one batch at a time; nothing else submits on that queue.
pub struct BcpackGpu {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    tables: Buf,
    input: Buf,
    /// The input in the card's memory (the program's reads of the stream
    /// bytes are latency-bound: host memory across the bus costs each
    /// round); `None` if none could be had (read in place).
    input_dev: Option<Buf>,
    output: Buf,
    queue: vk::Queue,
    pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    fence: vk::Fence,
}

// SAFETY: the mapped pointers and the Vulkan handles belong to this object;
// the caller serialises use (`&mut self`, one batch at a time).
unsafe impl Send for BcpackGpu {}

/// A batch staged in the input buffer: how many streams, the input bytes
/// used, and each stream's records (offset in the output, bytes).
pub struct Staged {
    pub streams: usize,
    in_bytes: u64,
    records: Vec<(usize, usize)>,
}

impl BcpackGpu {
    /// The pipeline, the tables uploaded, `input_bytes` / `output_bytes` of
    /// host-visible buffers (the output cached where the card offers it:
    /// the host reads the records), and the background queue's command
    /// buffer. `Err` if the device has no background queue.
    pub fn new(
        dev: &Device,
        tables: &Tables,
        input_bytes: u64,
        output_bytes: u64,
    ) -> Result<BcpackGpu, String> {
        use vk::MemoryPropertyFlags as M;
        let d = &dev.device;
        let queue = dev
            .queues
            .background
            .ok_or("the device has no background queue (fewer than 4 in the family)")?;
        // The program's subgroup operations, in compute, on subgroups of at
        // least 16 (its own check at run time covers the rest).
        let mut sub = vk::PhysicalDeviceSubgroupProperties::default();
        // SAFETY: `pdev` is the device's physical device; `sub` is chained
        // for the call only.
        unsafe {
            dev.instance.get_physical_device_properties2(
                dev.pdev,
                &mut vk::PhysicalDeviceProperties2::default().push_next(&mut sub),
            )
        };
        let ops = vk::SubgroupFeatureFlags::BASIC
            | vk::SubgroupFeatureFlags::VOTE
            | vk::SubgroupFeatureFlags::BALLOT;
        if !sub.supported_stages.contains(vk::ShaderStageFlags::COMPUTE)
            || !sub.supported_operations.contains(ops)
            || sub.subgroup_size < LANES
        {
            return Err(format!(
                "subgroups unfit: size {}, stages {:?}, operations {:?}",
                sub.subgroup_size, sub.supported_stages, sub.supported_operations
            ));
        }
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC;
        let words = pack_tables(tables);
        let table_bytes = (words.len() * 4) as u64;
        // Device-local and host-visible (resizable BAR) if there is such
        // memory, else host memory.
        let t = dev
            .buffer(
                table_bytes,
                usage,
                M::DEVICE_LOCAL | M::HOST_VISIBLE | M::HOST_COHERENT,
            )
            .or_else(|_| dev.buffer(table_bytes, usage, M::HOST_VISIBLE | M::HOST_COHERENT))?;
        // SAFETY: a host-visible mapping of `table_bytes`.
        unsafe {
            std::ptr::copy_nonoverlapping(words.as_ptr(), t.mapped.cast::<u32>(), words.len())
        };
        let input = match dev.buffer(input_bytes, usage, M::HOST_VISIBLE | M::HOST_COHERENT) {
            Ok(b) => b,
            Err(e) => {
                dev.free(&t);
                return Err(e);
            }
        };
        let output = match dev
            .buffer(
                output_bytes,
                usage,
                M::HOST_VISIBLE | M::HOST_COHERENT | M::HOST_CACHED,
            )
            .or_else(|_| dev.buffer(output_bytes, usage, M::HOST_VISIBLE | M::HOST_COHERENT))
        {
            Ok(b) => b,
            Err(e) => {
                dev.free(&t);
                dev.free(&input);
                return Err(e);
            }
        };
        // The card's copy of the input.
        let input_dev = dev.buffer(input_bytes, usage, M::DEVICE_LOCAL).ok();
        let free = |e: String| {
            dev.free(&t);
            dev.free(&input);
            if let Some(b) = &input_dev {
                dev.free(b);
            }
            dev.free(&output);
            e
        };
        // SAFETY: valid create infos; destroyed by `destroy` (or below on
        // failure).
        let (pool, cb, fence) = unsafe {
            let pool = d
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .flags(vk::CommandPoolCreateFlags::TRANSIENT)
                        .queue_family_index(dev.queues.background_family),
                    None,
                )
                .map_err(|r| free(format!("vkCreateCommandPool: {r}")))?;
            let cb = match d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            ) {
                Ok(cbs) => cbs[0],
                Err(r) => {
                    d.destroy_command_pool(pool, None);
                    return Err(free(format!("vkAllocateCommandBuffers: {r}")));
                }
            };
            let fence = match d.create_fence(&vk::FenceCreateInfo::default(), None) {
                Ok(f) => f,
                Err(r) => {
                    d.destroy_command_pool(pool, None);
                    return Err(free(format!("vkCreateFence: {r}")));
                }
            };
            (pool, cb, fence)
        };
        let free = |e: String| {
            // SAFETY: made above, unused.
            unsafe {
                d.destroy_fence(fence, None);
                d.destroy_command_pool(pool, None);
            }
            free(e)
        };
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(PUSH_BYTES)];
        // SAFETY: valid create info.
        let layout = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
                None,
            )
        }
        .map_err(|r| free(format!("vkCreatePipelineLayout: {r}")))?;
        // SAFETY: a complete SPIR-V module.
        let module = unsafe {
            d.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&spv::SPIRV),
                None,
            )
        };
        let module = match module {
            Ok(m) => m,
            Err(r) => {
                // SAFETY: made above, unused.
                unsafe { d.destroy_pipeline_layout(layout, None) };
                return Err(free(format!("vkCreateShaderModule: {r}")));
            }
        };
        let mut rob = crate::shader::pipeline::robustness(false);
        let mut ci = [vk::ComputePipelineCreateInfo::default()
            .stage(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main"),
            )
            .layout(layout)];
        ci[0].stage.p_next = (&raw mut rob).cast::<std::ffi::c_void>();
        // SAFETY: valid create info; `rob` outlives the call.
        let pipelines = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) };
        // SAFETY: made above; creation is done with it.
        unsafe { d.destroy_shader_module(module, None) };
        let pipeline = match pipelines {
            Ok(p) => p[0],
            Err((_, r)) => {
                // SAFETY: made above, unused.
                unsafe { d.destroy_pipeline_layout(layout, None) };
                return Err(free(format!("vkCreateComputePipelines: {r}")));
            }
        };
        Ok(BcpackGpu {
            pipeline,
            layout,
            tables: t,
            input,
            input_dev,
            output,
            queue,
            pool,
            cb,
            fence,
        })
    }

    /// Runs a staged batch on the background queue and waits for it, at
    /// most `timeout_ns`: `Ok(true)` once done (read its records),
    /// `Ok(false)` on a timeout (the batch may still run: the decoder must
    /// not be used again, nor destroyed).
    pub fn run(&mut self, dev: &Device, staged: &Staged, timeout_ns: u64) -> Result<bool, String> {
        let d = &dev.device;
        // SAFETY: the pool's one command buffer is not pending (the last
        // batch was waited for); the queue is ours alone (the background
        // queue's one owner, `&mut self`); the fence is unsignalled.
        unsafe {
            d.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty())
                .map_err(|r| format!("vkResetCommandPool: {r}"))?;
            d.begin_command_buffer(
                self.cb,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|r| format!("vkBeginCommandBuffer: {r}"))?;
            self.record(d, self.cb, staged);
            d.end_command_buffer(self.cb)
                .map_err(|r| format!("vkEndCommandBuffer: {r}"))?;
            let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(self.cb)];
            d.queue_submit2(
                self.queue,
                &[vk::SubmitInfo2::default().command_buffer_infos(&cbs)],
                self.fence,
            )
            .map_err(|r| format!("vkQueueSubmit2 (background): {r}"))?;
            match d.wait_for_fences(&[self.fence], true, timeout_ns) {
                Ok(()) => {
                    d.reset_fences(&[self.fence])
                        .map_err(|r| format!("vkResetFences: {r}"))?;
                    Ok(true)
                }
                Err(vk::Result::TIMEOUT) => Ok(false),
                Err(r) => Err(format!("vkWaitForFences: {r}")),
            }
        }
    }

    /// Whether a stream could ever fit a batch alone ([`fits_alone`]).
    pub fn fits(&self, s: &Stream) -> bool {
        fits_alone(s.src.len(), s.records(), self.input.size, self.output.size)
    }

    /// Writes the first streams of `streams` that fit into the input buffer
    /// (at least one, if it fits alone; at most [`MAX_STREAMS`]). The
    /// previous batch must have finished on the card.
    pub fn stage(&mut self, streams: &[Stream]) -> Staged {
        let mut n = streams.len().min(MAX_STREAMS);
        loop {
            let src: usize = streams[..n]
                .iter()
                .map(|s| s.src.len().next_multiple_of(4))
                .sum();
            let rec: usize = streams[..n]
                .iter()
                .map(|s| s.records().next_multiple_of(4))
                .sum();
            if ((n * HEADER_WORDS * 4 + src) as u64 <= self.input.size
                && (n * 4 + rec) as u64 <= self.output.size)
                || n == 0
            {
                break;
            }
            n -= 1;
        }
        let input = self.input.mapped;
        let mut src_at = n * HEADER_WORDS * 4;
        let mut rec_at = n * 4;
        let mut records = Vec::with_capacity(n);
        for (i, s) in streams[..n].iter().enumerate() {
            let h = header(s, src_at as u32, rec_at as u32, i as u32);
            // SAFETY: inside the mapping (checked above); the card is done
            // with the previous batch (the caller's contract).
            unsafe {
                std::ptr::copy_nonoverlapping(
                    h.as_ptr().cast::<u8>(),
                    input.add(i * HEADER_WORDS * 4),
                    HEADER_WORDS * 4,
                );
                std::ptr::copy_nonoverlapping(s.src.as_ptr(), input.add(src_at), s.src.len());
            }
            records.push((rec_at, s.records()));
            src_at += s.src.len().next_multiple_of(4);
            rec_at += s.records().next_multiple_of(4);
        }
        Staged {
            streams: n,
            in_bytes: src_at as u64,
            records,
        }
    }

    /// Records the batch: the input copied to the card's memory (if it has
    /// a copy), one workgroup per stream, then the output made visible to
    /// the host. [`BcpackGpu::run`] does this on its own command buffer;
    /// tests record into theirs.
    ///
    /// # Safety
    /// `cb` is recording on `d`, the device the decoder was made on; the
    /// batch's work must finish before the next [`BcpackGpu::stage`] or
    /// [`BcpackGpu::records`].
    pub unsafe fn record(&self, d: &ash::Device, cb: vk::CommandBuffer, staged: &Staged) {
        if staged.streams == 0 {
            return;
        }
        let input = self.input_dev.as_ref().unwrap_or(&self.input);
        let mut push = [0u8; PUSH_BYTES as usize];
        for (i, a) in [self.tables.address, input.address, self.output.address]
            .into_iter()
            .enumerate()
        {
            push[8 * i..8 * i + 8].copy_from_slice(&a.to_le_bytes());
        }
        let copied = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)];
        let host = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        // SAFETY: per the contract above; the buffers are ours and alive.
        unsafe {
            if let Some(dev_in) = &self.input_dev {
                let region = [vk::BufferCopy::default().size(staged.in_bytes)];
                d.cmd_copy_buffer(cb, self.input.buffer, dev_in.buffer, &region);
                d.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().memory_barriers(&copied),
                );
            }
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            d.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            d.cmd_dispatch(cb, staged.streams as u32, 1, 1);
            d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&host));
        }
    }

    /// Stream `i`'s records once the batch has finished on the card, or
    /// `None` if the card found the stream corrupt (decode it on the CPU).
    pub fn records(&self, staged: &Staged, i: usize) -> Option<&[u8]> {
        let out = self.output.mapped;
        // SAFETY: the batch has finished (the caller's contract); inside the
        // mapping.
        let failed = unsafe { out.cast::<u32>().add(i).read_volatile() } != 0;
        if failed {
            return None;
        }
        let (at, len) = staged.records[i];
        // SAFETY: as above.
        Some(unsafe { std::slice::from_raw_parts(out.add(at), len) })
    }

    /// # Safety
    /// No pending work uses the decoder.
    pub unsafe fn destroy(&self, dev: &Device) {
        // SAFETY: per the contract above.
        unsafe {
            dev.device.destroy_pipeline(self.pipeline, None);
            dev.device.destroy_pipeline_layout(self.layout, None);
            dev.device.destroy_fence(self.fence, None);
            dev.device.destroy_command_pool(self.pool, None);
        }
        dev.free(&self.tables);
        dev.free(&self.input);
        if let Some(b) = &self.input_dev {
            dev.free(b);
        }
        dev.free(&self.output);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_formats::bcpack::{self, RANS_LOW, testing};

    /// The program's rounds in plain Rust, lanes in lockstep as the
    /// workgroup runs them (step all, then the bytes by prefix, then the
    /// deliveries): the same records, or an error, as the CPU's lane-by-lane
    /// schedule. Checks the round logic the shader encodes, without a card.
    fn lockstep(t: &Tables, layout: &Layout, src: &[u8], blocks: usize) -> Option<Vec<u8>> {
        #[derive(Clone, Copy, Default)]
        struct L {
            width: u32,
            phase: u32,
            long: bool,
            reset: bool,
            model: u32,
            need: bool,
            latch: Option<u32>,
            out: Option<u32>,
            stalled: bool,
            x: u32,
            left: u32,
        }
        let words = pack_tables(t);
        let tw = |i: u32| words[i as usize];
        let n = layout.widths.len();
        let per = layout.per;
        let mut lanes = [L::default(); 16];
        for (l, &w) in lanes.iter_mut().zip(layout.widths) {
            l.width = u32::from(w);
            l.need = true;
        }
        let mut rec = vec![0u8; blocks * layout.stride()];
        let (mut pos, mut at, mut done, mut idle, mut inp) = (0usize, 0usize, 0u32, 0, 0usize);
        let full = (1u32 << n) - 1;
        while pos < blocks * per {
            for l in lanes[..n].iter_mut().filter(|l| !l.stalled) {
                if l.phase != 3 {
                    if let Some(b) = l.latch.take() {
                        l.need = true;
                        match l.phase {
                            0 => {
                                l.model = ((l.width - (b >> 6)) * 16 + (b & 15)) & 0xff;
                                l.reset = b & 0x10 != 0;
                                l.long = b & 0x20 != 0;
                                l.left = 0;
                                l.phase = 1;
                            }
                            1 if l.long => (l.left, l.phase) = (b, 2),
                            1 => (l.left, l.phase) = (b + 1, 3),
                            _ => (l.left, l.phase) = (((b << 8) | l.left) + 257, 3),
                        }
                    }
                    continue;
                }
                let mut x = l.x;
                if x < RANS_LOW
                    && let Some(b) = l.latch.take()
                {
                    l.left = l.left.wrapping_sub(1);
                    x = x << 8 | b;
                }
                l.need = l.left != 0 && l.latch.is_none();
                if x > RANS_LOW {
                    let base = l.model * MODEL_WORDS as u32;
                    let slot = x & 0xffff;
                    // The program's count of bucket starts at or below the slot.
                    let b = (1..RANS_BUCKETS as u32)
                        .filter(|&k| tw(base + AT_START + k) <= slot)
                        .count() as u32;
                    let (sym, f, rem) = if b == 0 {
                        (0, tw(base) - 1, slot.wrapping_sub(1))
                    } else {
                        let off = slot - tw(base + AT_START + b);
                        let q = ((u64::from(off) * u64::from(tw(base + AT_RECIP_LO + b))) >> 32)
                            as u32
                            + off * tw(base + AT_RECIP_HI + b);
                        let f = tw(base + b);
                        ((1 << (b - 1)) + q, f, off.wrapping_sub(q.wrapping_mul(f)))
                    };
                    l.x = (x >> 16).wrapping_mul(f).wrapping_add(rem);
                    l.out = Some(sym & 0xff);
                } else if l.left != 0 {
                    l.x = x;
                } else {
                    l.phase = 0;
                    l.need = l.latch.is_none();
                    if l.reset {
                        l.x = 0;
                    }
                }
            }
            let cap = 8.min(src.len() - inp);
            let wants: Vec<bool> = (0..16)
                .map(|j| {
                    let l = &lanes[j];
                    let waiting = l.out.is_some() && done & 1 << j != 0;
                    j < n && l.need && !waiting
                })
                .collect();
            let total = wants.iter().filter(|&&w| w).count();
            let mut mask = 0;
            for (j, l) in lanes[..n].iter_mut().enumerate() {
                let prefix = wants[..j].iter().filter(|&&w| w).count();
                let waiting = l.out.is_some() && done & 1 << j != 0;
                if wants[j] && prefix < cap {
                    l.latch = Some(u32::from(src[inp + prefix]));
                }
                l.stalled = (l.need && prefix.min(cap) >= 8) || waiting;
                if !l.stalled
                    && let Some(sym) = l.out.take()
                {
                    rec[at + j * per] = sym as u8;
                    mask |= 1 << j;
                }
            }
            let taken = total.min(cap);
            inp += taken;
            done |= mask;
            let mut moved = mask != 0;
            if done == full {
                pos += 1;
                at += if pos.is_multiple_of(per) {
                    layout.stride() - per + 1
                } else {
                    1
                };
                done = 0;
                moved = true;
            }
            idle = if taken > 0 || moved { 0 } else { idle + 1 };
            if idle > 3 {
                return None;
            }
        }
        Some(rec)
    }

    fn cpu(t: &Tables, layout: &Layout, src: &[u8], blocks: usize) -> Option<Vec<u8>> {
        let mut rec = vec![0u8; blocks * layout.stride()];
        bcpack::decode_lanes(layout, src, blocks, &mut rec, t)
            .ok()
            .map(|()| rec)
    }

    /// Synthetic streams of every format (made with the synthetic tables'
    /// encoder) and noise against the shipped tables: (bc, tables index,
    /// stream, blocks).
    fn vectors() -> (Vec<Tables>, Vec<(u8, usize, Vec<u8>, usize)>) {
        let tables = vec![
            Tables::parse(&testing::tables()).unwrap(),
            Tables::builtin().unwrap(),
        ];
        let mut out = Vec::new();
        let mut seed = 0x51f1_5eed_u64;
        for bc in [1u8, 3, 4, 5, 6, 7] {
            let layout = Layout::of(bc).unwrap();
            for blocks in [1, 3, 64, 257, 1500, 4096] {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let records = testing::random_records_seeded(
                    layout.widths,
                    layout.per,
                    blocks,
                    bc == 7,
                    seed | 1,
                );
                let src = testing::stream(&tables[0], layout.widths, layout.per, &records);
                out.push((bc, 0, src, blocks));
            }
            // Noise: garbage or an error, the same either way.
            for len in [0usize, 7, 300, 5000, 40000] {
                let src: Vec<u8> = (0..len)
                    .map(|_| {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        seed as u8
                    })
                    .collect();
                out.push((bc, 1, src, 1 + len / 64));
            }
        }
        (tables, out)
    }

    #[test]
    fn lockstep_rounds_match_the_cpu_schedule() {
        let (tables, vectors) = vectors();
        for (bc, ti, src, blocks) in &vectors {
            let layout = Layout::of(*bc).unwrap();
            let t = &tables[*ti];
            assert_eq!(
                lockstep(t, &layout, src, *blocks),
                cpu(t, &layout, src, *blocks),
                "BC{bc}, {} bytes, {blocks} blocks",
                src.len()
            );
        }
    }

    #[test]
    fn tables_pack_as_the_program_reads_them() {
        let t = Tables::builtin().unwrap();
        let w = pack_tables(&t);
        let r = t.rans();
        assert_eq!(w.len(), RANS_MODELS * MODEL_WORDS);
        let m = 77;
        let base = m * MODEL_WORDS;
        assert_eq!(w[base + 3], r.freq[m][3]);
        assert_eq!(w[base + AT_START as usize + 9], r.start[m][9]);
        assert_eq!(
            u64::from(w[base + AT_RECIP_LO as usize + 2])
                | u64::from(w[base + AT_RECIP_HI as usize + 2]) << 32,
            r.recip[m][2]
        );
        // The count of starts at or below a slot is the CPU's window
        // lookup, for every slot of every model.
        for m in 0..RANS_MODELS {
            let base = m * MODEL_WORDS;
            for slot in 0..1u32 << 16 {
                let count = (1..RANS_BUCKETS)
                    .filter(|&k| w[base + AT_START as usize + k] <= slot)
                    .count();
                let mut b = usize::from(r.bucket[m][(slot >> 8) as usize]);
                while r.start[m][b + 1] <= slot {
                    b += 1;
                }
                assert_eq!(count, b, "model {m} slot {slot}");
            }
        }
    }

    /// `bcpack_gpu_spv.rs` was compiled from this `bcpack_gpu.hlsl`
    /// (regenerate it with the command in its header otherwise).
    #[test]
    fn the_spirv_is_from_this_hlsl() {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for &b in include_bytes!("bcpack_gpu.hlsl")
            .iter()
            .filter(|&&b| b != b'\r')
        {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
        assert_eq!(
            h,
            spv::HLSL_HASH,
            "bcpack_gpu_spv.rs is stale: recompile bcpack_gpu.hlsl"
        );
        assert_eq!(spv::SPIRV[0], 0x0723_0203);
    }

    /// The HLSL's layout constants are this file's.
    #[test]
    fn the_hlsl_shares_the_layout() {
        let src = include_str!("bcpack_gpu.hlsl");
        let define = |name: &str| -> u32 {
            let line = src
                .lines()
                .find(|l| l.split_whitespace().take(2).eq(["#define", name]))
                .unwrap_or_else(|| panic!("no #define {name}"));
            let v = line
                .split_whitespace()
                .nth(2)
                .unwrap()
                .trim_end_matches('u');
            match v.strip_prefix("0x") {
                Some(hex) => u32::from_str_radix(hex, 16).unwrap(),
                None => v.parse().unwrap(),
            }
        };
        assert_eq!(define("LANES"), LANES);
        assert_eq!(define("HEADER_WORDS") as usize, HEADER_WORDS);
        assert_eq!(define("BUCKETS") as usize, RANS_BUCKETS);
        assert_eq!(define("MODEL_WORDS") as usize, MODEL_WORDS);
        assert_eq!(define("AT_START"), AT_START);
        assert_eq!(define("AT_RECIP_LO"), AT_RECIP_LO);
        assert_eq!(define("AT_RECIP_HI"), AT_RECIP_HI);
        assert_eq!(define("MODELS") as usize, RANS_MODELS);
        assert_eq!(4 * define("WINDOW_WORDS"), WINDOW_BYTES);
        assert_eq!(define("RANS_LOW"), RANS_LOW);
        assert_eq!(define("ROUND_BYTES"), ROUND_BYTES);
    }

    /// The card decodes every vector, all in one dispatch and again one
    /// stream a dispatch, byte for byte as the CPU (records, failures, and
    /// the BC blocks made from the records), VVL-clean.
    #[test]
    fn vk_gpu_bcpack_matches_cpu() {
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        k.validate_spirv_module(&spv::SPIRV).unwrap();
        let (tables, vectors) = vectors();
        for (ti, t) in tables.iter().enumerate() {
            let mut gpu = BcpackGpu::new(dev, t, 8 << 20, 8 << 20).unwrap();
            let mine: Vec<_> = vectors.iter().filter(|v| v.1 == ti).collect();
            let streams: Vec<Stream> = mine
                .iter()
                .map(|(bc, _, src, blocks)| Stream {
                    layout: Layout::of(*bc).unwrap(),
                    src,
                    blocks: *blocks,
                })
                .collect();
            let mut checked = 0;
            // All at once (as many as fit), then one at a time.
            let mut batches: Vec<Vec<usize>> = vec![(0..streams.len()).collect()];
            batches.extend((0..streams.len()).map(|i| vec![i]));
            for batch in batches {
                let mut left: &[usize] = &batch;
                while !left.is_empty() {
                    let these: Vec<Stream> = left.iter().map(|&i| streams[i]).collect();
                    let staged = gpu.stage(&these);
                    assert!(staged.streams > 0);
                    // On the background queue, as dstorage runs it.
                    assert!(gpu.run(dev, &staged, 10_000_000_000).unwrap());
                    for (n, &i) in left[..staged.streams].iter().enumerate() {
                        let (bc, _, src, blocks) = mine[i];
                        let layout = Layout::of(*bc).unwrap();
                        let want = cpu(t, &layout, src, *blocks);
                        let got = gpu.records(&staged, n).map(<[u8]>::to_vec);
                        assert_eq!(
                            got.is_some(),
                            want.is_some(),
                            "BC{bc} tables {ti}, {} bytes, {blocks} blocks: failure differs",
                            src.len()
                        );
                        if let (Some(got), Some(want)) = (&got, &want) {
                            assert!(
                                got == want,
                                "BC{bc} tables {ti}, {} bytes, {blocks} blocks: records differ at {:?}",
                                src.len(),
                                got.iter().zip(want).position(|(a, b)| a != b)
                            );
                            // The blocks made from them, against a whole CPU decode.
                            let size = blocks * layout.block;
                            let mut from_gpu = vec![0u8; size];
                            let mut from_cpu = vec![0u8; size];
                            let a = bcpack::unpack_records(*bc, got, &mut from_gpu, t);
                            let b = bcpack::decode(*bc, src, &mut from_cpu, t);
                            assert_eq!(a.is_ok(), b.is_ok());
                            assert!(from_gpu == from_cpu, "BC{bc}: blocks differ");
                        }
                        checked += 1;
                    }
                    left = &left[staged.streams..];
                }
            }
            assert!(checked >= 2 * mine.len());
            // SAFETY: `run` waited for every batch.
            unsafe { gpu.destroy(dev) };
        }
        k.vvl_check().unwrap();
    }

    /// How long a batch like dstorage's takes on the card (printed): 32
    /// streams of 64 KiB destinations (BC1 and BC7), the request size the
    /// title streams most. A batch waits for its slowest stream, so this is
    /// a request's added latency.
    #[test]
    fn vk_gpu_bcpack_batch_time() {
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let t = Tables::parse(&testing::tables()).unwrap();
        let mut gpu = BcpackGpu::new(dev, &t, 32 << 20, 64 << 20).unwrap();
        for bc in [1u8, 7] {
            let layout = Layout::of(bc).unwrap();
            let blocks = (64 << 10) / layout.block;
            let srcs: Vec<Vec<u8>> = (0..32u64)
                .map(|i| {
                    let records = testing::random_records_seeded(
                        layout.widths,
                        layout.per,
                        blocks,
                        bc == 7,
                        0x9e37_79b9 ^ i,
                    );
                    testing::stream(&t, layout.widths, layout.per, &records)
                })
                .collect();
            let streams: Vec<Stream> = srcs
                .iter()
                .map(|src| Stream {
                    layout,
                    src,
                    blocks,
                })
                .collect();
            let mut best = f64::MAX;
            for _ in 0..5 {
                let staged = gpu.stage(&streams);
                assert_eq!(staged.streams, streams.len());
                let t0 = std::time::Instant::now();
                assert!(gpu.run(dev, &staged, 10_000_000_000).unwrap());
                best = best.min(t0.elapsed().as_secs_f64() * 1e3);
                assert!((0..streams.len()).all(|i| gpu.records(&staged, i).is_some()));
            }
            let src_kb = srcs.iter().map(Vec::len).sum::<usize>() as f64 / 1024.0 / 32.0;
            eprintln!(
                "bcpack_gpu: BC{bc} 32 x 64 KiB ({src_kb:.0} KiB of stream each): {best:.2} ms a batch"
            );
        }
        // SAFETY: `run` waited for every batch.
        unsafe { gpu.destroy(dev) };
        k.vvl_check().unwrap();
    }
}
