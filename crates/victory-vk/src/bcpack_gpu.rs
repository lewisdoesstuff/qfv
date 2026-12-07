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
//! rANS lane `j` (lanes past the layout's 12 or 16 idle). The CPU runs the
//! schedule one lane after another; here each round is:
//!
//! 1. every lane not stalled steps (header, length or payload byte; at most
//!    one symbol), on its own state;
//! 2. the lanes that want a byte write a flag to shared memory; after a
//!    barrier each counts the wanting lanes before it (`prefix`): the CPU's
//!    lanes take bytes in lane order, at most [`ROUND_BYTES`] a round and
//!    none past the stream's end, so lane `j` takes byte `in + prefix` iff
//!    `prefix < min(8, len - in)`, and had `min(prefix, 8, len - in)` bytes
//!    taken before it (its stall test);
//! 3. lanes that hold a symbol and are not stalled deliver it (an atomic OR
//!    into the block's record in shared memory: neighbouring lanes write
//!    neighbouring bytes), and flag it; after a second barrier every
//!    invocation folds the flags into the same `done` mask, block position
//!    and idle count. A whole block's record goes out in words (each record
//!    byte is written once, so the output needs no clearing).
//!
//! Every invocation computes the round's shared values from the same shared
//! flags, so the loop's condition and the barriers stay uniform. A stream
//! that stalls (four rounds with nothing read or delivered, the CPU's
//! "ends early or is corrupt") stops and reports failure; its request is
//! decoded on the CPU, which reports the error as before.
//!
//! # Buffers (device addresses in the push block, no descriptors)
//!
//! - tables: [`MODEL_WORDS`] words per model ([`pack_tables`]);
//! - input: [`HEADER_WORDS`] words per stream, then the streams' bytes;
//! - output: one result word per stream (0 ok, 1 failed), then the records.
//!
//! The program is `bcpack_gpu.hlsl`, compiled by dxc into [`spv::SPIRV`].
//! Capabilities: `Shader`, `Int64` (the reciprocal multiply),
//! `PhysicalStorageBufferAddresses` (no 8-bit storage, no subgroup
//! operations).

use ash::vk;
use victory_formats::bcpack::{Layout, RANS_BUCKETS, RANS_MODELS, RANS_ROUND_BYTES, Tables};

use crate::device::{Buf, Device};

/// Invocations per workgroup: one per lane (layouts have 12 or 16).
pub const LANES: u32 = 16;
/// Header words per stream in the input buffer.
pub const HEADER_WORDS: usize = 8;
/// Words per model in the tables buffer: frequencies (9), bucket starts
/// (10), reciprocals' low and high words (9 + 9), window buckets (256
/// bytes as 64 words).
pub const MODEL_WORDS: usize = RANS_BUCKETS + (RANS_BUCKETS + 1) + 2 * RANS_BUCKETS + 64;
/// Where a model's bucket starts, reciprocals and window buckets begin in
/// its words (the HLSL's `AT_*`; the frequencies are at 0).
pub const AT_START: u32 = RANS_BUCKETS as u32;
pub const AT_RECIP_LO: u32 = AT_START + RANS_BUCKETS as u32 + 1;
pub const AT_RECIP_HI: u32 = AT_RECIP_LO + RANS_BUCKETS as u32;
pub const AT_BUCKET: u32 = AT_RECIP_HI + RANS_BUCKETS as u32;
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
        out.extend(
            r.bucket[m]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
        );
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

/// The decoder: its pipeline and three buffers (tables, input, output),
/// used by one thread at a time (the caller's lock), one batch at a time.
pub struct BcpackGpu {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    tables: Buf,
    input: Buf,
    output: Buf,
}

// SAFETY: the mapped pointers belong to buffers this object owns; the
// caller serialises use (`&mut self` to stage, one batch at a time).
unsafe impl Send for BcpackGpu {}

/// A batch staged in the input buffer: how many streams, and each stream's
/// records (offset in the output, bytes).
pub struct Staged {
    pub streams: usize,
    records: Vec<(usize, usize)>,
}

impl BcpackGpu {
    /// The pipeline, the tables uploaded, and `input_bytes` / `output_bytes`
    /// of host-visible buffers (the output cached where the card offers it:
    /// the host reads the records).
    pub fn new(
        dev: &Device,
        tables: &Tables,
        input_bytes: u64,
        output_bytes: u64,
    ) -> Result<BcpackGpu, String> {
        use vk::MemoryPropertyFlags as M;
        let d = &dev.device;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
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
        let free = |e: String| {
            dev.free(&t);
            dev.free(&input);
            dev.free(&output);
            e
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
            output,
        })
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
            records,
        }
    }

    /// Records the batch: one workgroup per stream, then the output made
    /// visible to the host.
    ///
    /// # Safety
    /// `cb` is recording on `d`, the device the decoder was made on; the
    /// batch's work must finish before the next [`BcpackGpu::stage`] or
    /// [`BcpackGpu::records`].
    pub unsafe fn record(&self, d: &ash::Device, cb: vk::CommandBuffer, staged: &Staged) {
        if staged.streams == 0 {
            return;
        }
        let mut push = [0u8; PUSH_BYTES as usize];
        for (i, a) in [self.tables.address, self.input.address, self.output.address]
            .into_iter()
            .enumerate()
        {
            push[8 * i..8 * i + 8].copy_from_slice(&a.to_le_bytes());
        }
        let host = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        // SAFETY: per the contract above; the buffers are ours and alive.
        unsafe {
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
        }
        dev.free(&self.tables);
        dev.free(&self.input);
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
                    let window = slot >> 8;
                    let mut b = (tw(base + AT_BUCKET + (window >> 2)) >> ((window & 3) * 8)) & 0xff;
                    while tw(base + AT_START + b + 1) <= slot {
                        b += 1;
                    }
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
        assert_eq!(
            (w[base + AT_BUCKET as usize + 200 / 4] >> (8 * (200 % 4))) as u8,
            r.bucket[m][200]
        );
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
        assert_eq!(define("AT_BUCKET"), AT_BUCKET);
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
                    // SAFETY: recorded and waited for by `once`.
                    dev.once(|cb| unsafe { gpu.record(&dev.device, cb, &staged) })
                        .unwrap();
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
            // SAFETY: `once` waited for every batch.
            unsafe { gpu.destroy(dev) };
        }
        k.vvl_check().unwrap();
    }
}
