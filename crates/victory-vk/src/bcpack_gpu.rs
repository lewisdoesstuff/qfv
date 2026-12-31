//! BCPack on the card: many DirectStorage streams decoded into BC blocks in
//! one compute dispatch a format, byte for byte what
//! `victory_formats::bcpack::decode` makes on the CPU (`bcpack_gpu.hlsl`).
//! One workgroup a stream, two subgroups of [`WAVE`] side by side:
//!
//! - **The lane stage** (B2 Phase 2a): the rANS lanes into records,
//!   `bcpack::decode_lanes`. Format-blind (each format is a lane layout:
//!   widths and symbols per block).
//! - **The unpack stage** (B2 Phase 2b): records into BC1, BC3, BC4, BC5,
//!   BC6H or BC7 blocks, `bcpack::unpack_records`, from a 256-block history
//!   in shared memory.
//!
//! The lane stage hands each block's record to the unpack stage through a
//! ring of [`RING`] records in shared memory, so a batch takes about the
//! slower stage's time, not the sum, and the records never leave the
//! workgroup. ([`Want::Records`] runs the lane stage alone and stores the
//! records, for the CPU to unpack.)
//!
//! # The lane stage
//!
//! Invocation `j` of the first subgroup is the stream's rANS lane `j` (lanes
//! past the layout's 12 or 16 idle). The CPU runs the schedule one lane
//! after another; here each round is:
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
//!    block and idle count. A whole block's record goes into the ring, lane
//!    `j`'s register in word `j`.
//!
//! Every invocation folds the same ballots, so the loop stays uniform. A
//! stream's rounds run one after another, each a chain of dependent steps,
//! so nothing a round reads is outside registers and shared memory: the
//! models are loaded once per workgroup ([`MODEL_WORDS`] each, 14 KiB in
//! all; a symbol's bucket is a count of the bucket starts at or below its
//! slot, the CPU's "last bucket starting at or below", without the CPU's
//! window table; the division is a 32-bit multiply by the reciprocal), and
//! the stream is read through a 256-byte window in shared memory, refilled
//! every 30-odd rounds. A stream that stalls (four rounds with nothing read
//! or delivered, the CPU's "ends early or is corrupt") fails.
//!
//! # The unpack stage
//!
//! A block's endpoints and indices are its residuals plus those of two
//! earlier blocks (up to 255 back) or dictionary entries, at any depth, and
//! BC6H and BC7 cut each sum to the block's own precision (no shortcut
//! through the chain): blocks go one after another, a block's elements side
//! by side. Invocation `w` of the second subgroup makes word `w` of the
//! block's state (its endpoints and indices packed, [`PLAIN_STATE`],
//! [`BC6_STATE`] or [`BC7_STATE`] words; a dictionary entry is the same
//! words, [`pack_unpack_tables`]); the invocations then put the block's
//! fields at their bit positions, and the block is their OR. BC7's unused
//! control code or a BC6H mode out of range (the CPU's errors) fail the
//! stream.
//!
//! # Between the stages
//!
//! Two counters in shared memory, records made and records used, written
//! after a release fence and read before an acquire one; a subgroup spins
//! only on an empty or full ring (and gives up, failing the stream, after
//! a few million tries). Within a subgroup, shared memory is ordered by
//! subgroup-scope barriers, so neither stage waits at the other's. A stream
//! that fails is decoded on the CPU, which reports the error as before.
//!
//! # Buffers (device addresses in the push block, no descriptors)
//!
//! - tables: [`MODEL_WORDS`] words per model ([`pack_tables`]); unpack
//!   tables ([`pack_unpack_tables`]);
//! - input (host, copied to the card's memory first): [`HEADER_WORDS`]
//!   lane-stage words per stream, then [`U_HEADER_WORDS`] words per stream
//!   grouped by format (a dispatch a format), then the streams' bytes;
//! - slab (the card's memory; shared by the device's queue family and the
//!   background queue's, for the texture path to read): one result word per
//!   stream (0 ok, 1 failed), then the blocks (or the records);
//! - output (host, cached): the slab copied back.
//!
//! The program is compiled by dxc into [`spv::SPIRV`]. Capabilities:
//! `Shader`, `Int64` (device addresses), `PhysicalStorageBufferAddresses`,
//! `GroupNonUniform` with `Vote`, `Ballot` and `Arithmetic`
//! ([`BcpackGpu::new`] checks the card offers them in compute, on subgroups
//! of exactly 32, and the shared memory it needs; no 8-bit storage).

use ash::vk;
use victory_formats::bcpack::{
    Layout, RANS_BUCKETS, RANS_MODELS, RANS_ROUND_BYTES, Tables, gpu as spec,
};

use crate::device::{Buf, Device};

/// rANS lanes at most (layouts have 12 or 16).
pub const LANES: u32 = 16;
/// Invocations a stage (a subgroup); a workgroup is two.
pub const WAVE: u32 = 32;
/// Records in flight between the stages, and words a record takes there.
pub const RING: usize = 32;
pub const RING_WORDS: usize = 16;
/// Header words per stream in the input buffer.
pub const HEADER_WORDS: usize = 8;
/// Words per model in the tables buffer: frequencies (9), bucket starts
/// (10), reciprocals' low words (9; a reciprocal `ceil(2^32 / f)` has high
/// word 1 only for `f = 1`, which the program knows). All 128 models are a
/// whole number of 16-byte loads (the program's).
pub const MODEL_WORDS: usize = RANS_BUCKETS + (RANS_BUCKETS + 1) + RANS_BUCKETS;
const _: () = assert!((RANS_MODELS * MODEL_WORDS).is_multiple_of(4));
/// Where a model's bucket starts and reciprocals begin in its words (the
/// HLSL's `AT_*`; the frequencies are at 0).
pub const AT_START: u32 = RANS_BUCKETS as u32;
pub const AT_RECIP_LO: u32 = AT_START + RANS_BUCKETS as u32 + 1;
/// Bytes of the stream window in shared memory.
pub const WINDOW_BYTES: u32 = 256;
/// The push block: tables, unpack tables, input, output addresses; the
/// dispatch's first unpack header (words into the input), and a spare.
pub const PUSH_BYTES: u32 = 40;
/// Input bytes the lanes take per round.
pub const ROUND_BYTES: u32 = RANS_ROUND_BYTES as u32;

/// Streams one dispatch takes at most (its workgroup count).
pub const MAX_STREAMS: usize = 4096;

/// The unpack stage's invocations (its subgroup).
pub const UNPACK_LANES: u32 = WAVE;
/// Unpack header words per stream in the input buffer: records at (bytes:
/// in the slab for [`Want::Records`]; in the input for the unpack stage's
/// tests), blocks, BC number, blocks at (bytes, in the slab), dictionary at
/// (words, in the unpack tables), state words, result index, lane header
/// index.
pub const U_HEADER_WORDS: usize = 8;
/// Words of a block's decoded state, and of a dictionary entry.
pub const PLAIN_STATE: usize = 10;
pub const BC6_STATE: usize = 15;
pub const BC7_STATE: usize = 29;
/// Where the unpack tables keep each part (words; the HLSL's `U_*`).
pub const U_RANK1: usize = 0;
pub const U_RANK3A: usize = 256;
pub const U_RANK3C: usize = 320;
pub const U_RANK4: usize = 576;
pub const U_RANK5: usize = 640;
pub const U_CTRL7: usize = 704;
pub const U_ANCHOR2: usize = 1216;
pub const U_ANCHOR3A: usize = 1280;
pub const U_ANCHOR3B: usize = 1344;
pub const U_BC7_BITS: usize = 1408;
pub const U_BC7_INDEX: usize = 1416;
pub const U_BC6_BITS: usize = 1424;
pub const U_BC6_CODE: usize = 1440;
pub const U_BC6_RUNS: usize = 1456;
pub const U_BC6_RUN_WORDS: usize = 32;
pub const U_FLAGS: usize = 1936;
pub const U_BC1_CODE: usize = 1937;
pub const U_BC4_CODE: usize = 1941;
/// The dictionaries, BC1, BC3, BC4, BC5, BC6H, BC7, each 255 entries.
pub const U_DICT: usize = 1952;
/// Shared memory the program needs (bytes): models, window, ring, history,
/// counters: about 45 KiB (cards commonly offer 48).
const SHARED: u32 =
    ((RANS_MODELS * MODEL_WORDS + RING * RING_WORDS + spec::HISTORY * BC7_STATE + 4) * 4) as u32
        + WINDOW_BYTES;

/// The tables as the lane stage reads them.
pub fn pack_tables(t: &Tables) -> Vec<u32> {
    let r = t.rans();
    let mut out = Vec::with_capacity(RANS_MODELS * MODEL_WORDS);
    for m in 0..RANS_MODELS {
        out.extend_from_slice(&r.freq[m]);
        out.extend_from_slice(&r.start[m]);
        out.extend(r.recip[m].iter().map(|&v| v as u32));
        debug_assert!(
            (0..RANS_BUCKETS)
                .all(|b| r.freq[m][b] == 0 || r.recip[m][b] >> 32 == u64::from(r.freq[m][b] == 1))
        );
    }
    debug_assert_eq!(out.len(), RANS_MODELS * MODEL_WORDS);
    out
}

/// State words of BC number `bc`'s blocks.
pub fn state_words(bc: u8) -> usize {
    match bc {
        6 => BC6_STATE,
        7 => BC7_STATE,
        _ => PLAIN_STATE,
    }
}

/// Where BC number `bc`'s dictionary is in the unpack tables (words).
pub fn dictionary_at(bc: u8) -> usize {
    let plain = spec::DICTIONARY * PLAIN_STATE;
    U_DICT
        + match bc {
            1 => 0,
            3 => plain,
            4 => 2 * plain,
            5 => 3 * plain,
            6 => 4 * plain,
            _ => 4 * plain + spec::DICTIONARY * BC6_STATE,
        }
}

fn pairs16(v: impl IntoIterator<Item = u16>) -> impl Iterator<Item = u32> {
    let v: Vec<u16> = v.into_iter().collect();
    (0..v.len().div_ceil(2))
        .map(move |k| u32::from(v[2 * k]) | u32::from(v.get(2 * k + 1).copied().unwrap_or(0)) << 16)
}

fn bytes4(v: &[u8]) -> impl Iterator<Item = u32> + '_ {
    v.chunks(4).map(|c| {
        c.iter()
            .enumerate()
            .fold(0u32, |acc, (k, &b)| acc | u32::from(b) << (8 * k))
    })
}

/// The tables as the unpack stage reads them (the `U_*` layout; the
/// dictionary entries in their state words). `VICTORY_BC7_PBIT` is read
/// here, as the CPU reads it.
pub fn pack_unpack_tables(t: &Tables) -> Vec<u32> {
    let mut out = Vec::new();
    for r in spec::ranks(t) {
        out.extend(r.iter().map(|&b| u32::from(b)));
    }
    debug_assert_eq!(out.len(), U_CTRL7);
    out.extend(spec::ctrl7(t).iter().map(|&c| u32::from(c)));
    for a in [spec::ANCHOR2, spec::ANCHOR3A, spec::ANCHOR3B] {
        out.extend(a.iter().map(|&b| u32::from(b)));
    }
    debug_assert_eq!(out.len(), U_BC7_BITS);
    out.extend(
        spec::BC7_BITS
            .iter()
            .flat_map(|b| bytes4(b).collect::<Vec<_>>()),
    );
    out.extend(
        spec::BC7_INDEX
            .iter()
            .map(|b| u32::from(b[0]) | u32::from(b[1]) << 8),
    );
    out.extend(
        spec::BC6_BITS
            .iter()
            .flat_map(|b| bytes4(b).collect::<Vec<_>>()),
    );
    out.push(0);
    debug_assert_eq!(out.len(), U_BC6_CODE);
    out.extend(spec::BC6_CODE.iter().map(|&(c, n)| c as u32 | n << 8));
    out.push(0);
    for mode in 0..15 {
        let (_, n) = spec::BC6_CODE[mode];
        let mut pos = n;
        let mut runs = Vec::new();
        for (ch, ep, first, len) in spec::bc6_layout(mode) {
            runs.push(
                u32::from(ch)
                    | u32::from(ep) << 4
                    | u32::from(first) << 8
                    | u32::from(len) << 16
                    | pos << 24,
            );
            pos += u32::from(len);
        }
        assert!(runs.len() < U_BC6_RUN_WORDS && pos < 128);
        out.push(runs.len() as u32 | pos << 8);
        out.extend(&runs);
        out.resize(U_BC6_RUNS + (mode + 1) * U_BC6_RUN_WORDS, 0);
    }
    debug_assert_eq!(out.len(), U_FLAGS);
    out.push(u32::from(spec::bc7_pbit_fix()));
    out.extend(spec::BC1_CODE);
    out.extend(spec::BC4_CODE.iter().map(|&c| c as u32));
    out.resize(U_DICT, 0);
    for bc in [1, 3, 4, 5] {
        debug_assert_eq!(out.len(), dictionary_at(bc));
        for (ep, ix) in spec::plain_dictionary(t, bc) {
            out.extend(bytes4(&ep));
            out.extend(bytes4(&ix));
        }
    }
    debug_assert_eq!(out.len(), dictionary_at(6));
    for (e, mode, ix) in spec::bc6_dictionary(t) {
        out.extend(pairs16(e.into_iter().flatten()));
        out.push(u32::from(mode));
        out.extend(pairs16(ix.map(|v| v as u16)));
    }
    debug_assert_eq!(out.len(), dictionary_at(7));
    for (ctrl, rows, bits, ix) in spec::bc7_dictionary(t) {
        out.push(u32::from(ctrl) | u32::from(bits[0]) << 16 | u32::from(bits[1]) << 24);
        out.extend(pairs16(rows.into_iter().flatten()));
        out.extend(pairs16(ix.into_iter().flatten().map(|v| v as u16)));
    }
    debug_assert_eq!(out.len(), dictionary_at(7) + spec::DICTIONARY * BC7_STATE);
    out
}

/// One stream to decode: its BC number and lane layout, its bytes (after
/// zlib, if any), and the blocks its destination holds.
#[derive(Clone, Copy)]
pub struct Stream<'a> {
    pub bc: u8,
    pub layout: Layout,
    pub src: &'a [u8],
    pub blocks: usize,
}

impl Stream<'_> {
    /// Bytes of records it makes.
    pub fn records(&self) -> usize {
        self.blocks * self.layout.stride()
    }

    /// Bytes of blocks it makes.
    pub fn block_bytes(&self) -> usize {
        self.blocks * self.layout.block
    }
}

/// Whether a stream of `src_len` bytes making `records` bytes of records
/// fits a batch alone, in a decoder made with `input_bytes` and
/// `output_bytes` of buffers ([`BcpackGpu::new`]); callers check before
/// they hand a stream over, without the decoder's lock. (Its blocks are
/// fewer bytes than its records.)
pub fn fits_alone(src_len: usize, records: usize, input_bytes: u64, output_bytes: u64) -> bool {
    let input = ((HEADER_WORDS + U_HEADER_WORDS) * 4 + src_len.next_multiple_of(4)) as u64;
    let output = (4 + records.next_multiple_of(4)) as u64;
    input <= input_bytes && output <= output_bytes && src_len < u32::MAX as usize
}

/// The lane-stage header words of a stream (see the module doc).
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

/// The compiled program (`bcpack_gpu.hlsl`; the header has the dxc
/// command).
#[path = "bcpack_gpu_spv.rs"]
pub mod spv;

/// The program's `SPEC_MODE`s.
const MODE_BLOCKS: u32 = 0;
const MODE_RECORDS: u32 = 1;
#[cfg(test)]
const MODE_RECORDS_IN: u32 = 2;

// ---------------------------------------------------------------------------
// The runner.
// ---------------------------------------------------------------------------

/// What a batch hands back to the host.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Want {
    /// The BC blocks ([`BcpackGpu::blocks`]): both stages.
    Blocks,
    /// The lane stage's records only ([`BcpackGpu::records`]), for the CPU
    /// to unpack (and the lane stage's tests).
    Records,
    /// No decode: bytes copied into the slab as they are
    /// ([`BcpackGpu::stage_raw`], `VICTORY_VK_DS_RAW_VRAM`).
    Raw,
}

/// The decoder (GPU BCPack v2): what every batch shares, immutable once
/// made (its pipelines, the tables, the slab, the device's background
/// queue ([`crate::device::queues::Queues::background`]) and one timeline
/// semaphore), and its [`Lane`]s, each a batch's buffers and command
/// buffer. No title queue, no submitter lock, no title timeline: nothing
/// else submits on that queue.
///
/// Batches are submitted one at a time ([`BcpackGpu::submit`], under the
/// queue's own short lock, which also hands out the timeline values in
/// submission order) and waited for by value ([`BcpackGpu::wait`]) from
/// any thread: as many in flight as there are lanes, each writing its own
/// span of the slab (the caller keeps the spans apart). A lane is used by
/// one thread at a time (`&mut Lane`), and only after its last batch's
/// value has passed.
///
/// [`BcpackGpu::new`] also makes one lane of its own (the single-batch
/// API: [`BcpackGpu::stage`], [`BcpackGpu::run`], [`BcpackGpu::blocks`],
/// [`BcpackGpu::records`]), for the tests and a one-lane caller.
pub struct BcpackGpu {
    /// Both stages, a pipeline for each of [`UNPACK_FORMATS`].
    blocks: [vk::Pipeline; 6],
    /// The lane stage alone, any format.
    records: vk::Pipeline,
    layout: vk::PipelineLayout,
    tables: Buf,
    unpack_tables: Buf,
    slab: Buf,
    queue: vk::Queue,
    /// Signalled by every batch with its own value ([`BcpackGpu::submit`]).
    timeline: vk::Semaphore,
    /// The queue's lock (external synchronisation), holding the last value
    /// handed to Vulkan: values are signalled in submission order.
    submitted: std::sync::Mutex<u64>,
    /// [`BcpackGpu::new`]'s own lane.
    lane: Option<Lane>,
}

// SAFETY: the Vulkan handles and the tables' mappings belong to this object
// and are not changed after `new`; the queue is used under `submitted`; the
// own lane is used through `&mut self` only.
unsafe impl Send for BcpackGpu {}
// SAFETY: as above: `&self` methods read immutable handles, or lock.
unsafe impl Sync for BcpackGpu {}

/// One batch's buffers and command buffer (see [`BcpackGpu`]): the input
/// (host, or device-local and host-visible), its copy on the card if the
/// input is host memory, the output (host, cached: the slab copied back),
/// and a command pool on the background queue's family.
pub struct Lane {
    input: Buf,
    /// The input in the card's memory (the programs' reads are
    /// latency-bound: host memory across the bus costs each round);
    /// `None` if the input is in the card's memory already (resizable BAR)
    /// or no copy could be had (read in place).
    input_dev: Option<Buf>,
    output: Buf,
    pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    /// The timeline value of its last batch (0: none yet).
    value: u64,
    /// The input is device-local and host-visible: read in place, fast.
    on_card: bool,
}

// SAFETY: the mapped pointers and the Vulkan handles belong to this lane;
// one thread at a time uses it (`&mut Lane`).
unsafe impl Send for Lane {}

impl Lane {
    /// The input bytes a batch of this lane holds at most.
    pub fn input_bytes(&self) -> u64 {
        self.input.size
    }

    /// The output bytes (the slab span) a batch of this lane holds at most.
    pub fn output_bytes(&self) -> u64 {
        self.output.size
    }

    /// The timeline value of its last batch (0: none yet).
    pub fn value(&self) -> u64 {
        self.value
    }

    /// Whether the input is read by the card where the host writes it
    /// (device-local, host-visible), with no copy.
    pub fn input_on_card(&self) -> bool {
        self.on_card
    }
}

/// A batch staged in the input buffer: how many streams, the input bytes
/// used, each stream's records or blocks (offset, bytes; in the slab), and
/// the slab's bytes used, result words included.
pub struct Staged {
    pub streams: usize,
    in_bytes: u64,
    out: Vec<(usize, usize)>,
    out_end: u64,
    want: Want,
    /// Where in the slab the batch's bytes start (its result words, then
    /// its blocks or records): 0, or a ring cursor
    /// (`VICTORY_VK_GPU_BCPACK_DIRECT`, [`BcpackGpu::stage_at`]).
    base: u64,
    /// The unpack headers, grouped by format: (format index, first, count).
    groups: Vec<(usize, u32, u32)>,
}

impl Staged {
    /// What the batch hands back.
    pub fn want(&self) -> Want {
        self.want
    }
}

/// A device-local buffer the device's queue family and the background
/// queue's both use (concurrent sharing when they differ).
fn shared_buffer(dev: &Device, size: u64, usage: vk::BufferUsageFlags) -> Result<Buf, String> {
    let families = [dev.family, dev.queues.background_family];
    if families[0] == families[1] {
        return dev.buffer(size, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL);
    }
    let d = &dev.device;
    let bci = vk::BufferCreateInfo::default()
        .size(size)
        .usage(usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
        .sharing_mode(vk::SharingMode::CONCURRENT)
        .queue_family_indices(&families);
    // SAFETY: valid create info.
    let buffer = unsafe { d.create_buffer(&bci, None) }.map_err(|e| e.to_string())?;
    let fail = |e: String| {
        // SAFETY: ours, unused.
        unsafe { d.destroy_buffer(buffer, None) };
        e
    };
    // SAFETY: our buffer.
    let req = unsafe { d.get_buffer_memory_requirements(buffer) };
    let ty = dev
        .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        .ok_or_else(|| fail("no device-local memory type".into()))?;
    let mut flags =
        vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let mut prio = vk::MemoryPriorityAllocateInfoEXT::default()
        .priority(crate::vram::priority(crate::vram::Site::Buffer).unwrap_or(0.5));
    let mut ai = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(ty)
        .push_next(&mut flags);
    if dev.feats.priority.memory_priority != 0
        && crate::vram::priority(crate::vram::Site::Buffer).is_some()
    {
        ai = ai.push_next(&mut prio);
    }
    // SAFETY: valid allocate info.
    let memory = unsafe { d.allocate_memory(&ai, None) }.map_err(|e| fail(e.to_string()))?;
    // SAFETY: fresh buffer and memory.
    if let Err(e) = unsafe { d.bind_buffer_memory(buffer, memory, 0) } {
        // SAFETY: ours, unused.
        unsafe { d.free_memory(memory, None) };
        return Err(fail(e.to_string()));
    }
    crate::vram::made(crate::vram::Site::Buffer, req.size);
    crate::vram::mem_made(
        memory,
        req.size,
        crate::vram::MemKind::LocalBuffer,
        crate::vram::SysSite::Named("bcpack"),
    );
    // SAFETY: a buffer with device-address usage.
    let address = unsafe {
        d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
    };
    Ok(Buf {
        buffer,
        memory,
        mapped: std::ptr::null_mut(),
        address,
        size,
    })
}

/// Compute pipelines of `code` on `layout`, one per value of its
/// specialization constants 0 and 1 in `specs`.
fn compute_pipelines(
    d: &ash::Device,
    layout: vk::PipelineLayout,
    code: &[u32],
    specs: &[[u32; 2]],
) -> Result<Vec<vk::Pipeline>, String> {
    // SAFETY: a complete SPIR-V module.
    let module =
        unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None) }
            .map_err(|r| format!("vkCreateShaderModule: {r}"))?;
    let entry = [0, 1].map(|k| {
        vk::SpecializationMapEntry::default()
            .constant_id(k)
            .offset(4 * k)
            .size(4)
    });
    let data: Vec<[u8; 8]> = specs
        .iter()
        .map(|&[a, b]| {
            let mut v = [0u8; 8];
            v[..4].copy_from_slice(&a.to_le_bytes());
            v[4..].copy_from_slice(&b.to_le_bytes());
            v
        })
        .collect();
    let infos: Vec<vk::SpecializationInfo> = data
        .iter()
        .map(|v| {
            vk::SpecializationInfo::default()
                .map_entries(&entry)
                .data(v)
        })
        .collect();
    let mut robs: Vec<_> = (0..specs.len())
        .map(|_| crate::shader::pipeline::robustness(false))
        .collect();
    let mut ci: Vec<vk::ComputePipelineCreateInfo> = infos
        .iter()
        .map(|info| {
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main")
                .specialization_info(info);
            vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout)
        })
        .collect();
    for (c, rob) in ci.iter_mut().zip(&mut robs) {
        c.stage.p_next = crate::shader::pipeline::robustness_p_next(rob);
    }
    // SAFETY: valid create infos; `infos`, `robs` outlive the call.
    let pipelines = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) };
    // SAFETY: made above; creation is done with it.
    unsafe { d.destroy_shader_module(module, None) };
    pipelines.map_err(|(made, r)| {
        for p in made.into_iter().filter(|p| *p != vk::Pipeline::null()) {
            // SAFETY: made above, unused.
            unsafe { d.destroy_pipeline(p, None) };
        }
        format!("vkCreateComputePipelines: {r}")
    })
}

/// The BC numbers the program has a pipeline for, in order.
pub const UNPACK_FORMATS: [u8; 6] = [1, 3, 4, 5, 6, 7];

fn format_index(bc: u8) -> usize {
    UNPACK_FORMATS.iter().position(|&f| f == bc).unwrap_or(0)
}

/// The memory dependencies a batch records.
#[derive(Clone, Copy)]
enum Dep {
    /// The input's copy, before the program reads it.
    CopiedToCompute,
    /// The program's writes, before the slab is copied back. (Readers of
    /// the slab on other queues, the texture uploads' detile, wait for the
    /// batch's timeline value instead: `crate::produced`. No barrier with
    /// every later command as its second scope is recorded, so the next
    /// lane's dispatches may run beside this one's.)
    ComputeToCopy,
    /// The copy back, before the host reads it.
    CopyToHost,
    /// Earlier copies into the slab (a raw span, `VICTORY_VK_DS_RAW_VRAM`),
    /// before a later copy reads it.
    CopyToCopy,
}

/// Records `dep` into `cb`.
///
/// # Safety
/// `cb` is recording on `d`.
unsafe fn dependency(d: &ash::Device, cb: vk::CommandBuffer, dep: Dep) {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as P;
    let (src, src_access, dst, dst_access) = match dep {
        Dep::CopiedToCompute => (
            P::COPY,
            A::TRANSFER_WRITE,
            P::COMPUTE_SHADER,
            A::SHADER_STORAGE_READ,
        ),
        Dep::ComputeToCopy => (
            P::COMPUTE_SHADER,
            A::SHADER_STORAGE_WRITE,
            P::COPY,
            A::TRANSFER_READ,
        ),
        Dep::CopyToHost => (P::COPY, A::TRANSFER_WRITE, P::HOST, A::HOST_READ),
        Dep::CopyToCopy => (P::COPY, A::TRANSFER_WRITE, P::COPY, A::TRANSFER_READ),
    };
    let b = [vk::MemoryBarrier2::default()
        .src_stage_mask(src)
        .src_access_mask(src_access)
        .dst_stage_mask(dst)
        .dst_access_mask(dst_access)];
    // SAFETY: per the contract above.
    unsafe { d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b)) };
}

impl BcpackGpu {
    /// The shared part ([`BcpackGpu::new_shared`], `output_bytes` of slab)
    /// and one lane of its own ([`BcpackGpu::new_lane`]: `input_bytes` of
    /// input, its copy on the card, `output_bytes` of output). `Err` if the
    /// device has no background queue, or subgroups or shared memory the
    /// program needs.
    pub fn new(
        dev: &Device,
        tables: &Tables,
        input_bytes: u64,
        output_bytes: u64,
    ) -> Result<BcpackGpu, String> {
        let mut gpu = BcpackGpu::new_shared(dev, tables, output_bytes)?;
        match gpu.new_lane(dev, input_bytes, output_bytes, false) {
            Ok(lane) => {
                gpu.lane = Some(lane);
                Ok(gpu)
            }
            Err(e) => {
                // SAFETY: nothing was submitted.
                unsafe { gpu.destroy(dev) };
                Err(e)
            }
        }
    }

    /// The pipelines, the tables uploaded, `slab_bytes` of slab (the card's
    /// memory, shared with the device's own queue family) and the timeline
    /// semaphore; no lane ([`BcpackGpu::new_lane`]).
    pub fn new_shared(dev: &Device, tables: &Tables, slab_bytes: u64) -> Result<BcpackGpu, String> {
        use vk::MemoryPropertyFlags as M;
        let d = &dev.device;
        let queue = dev
            .queues
            .background
            .ok_or("the device has no background queue (fewer than 4 in the family)")?;
        // The subgroup operations, in compute, on subgroups of 32 (the
        // program's own check at run time covers the rest).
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
            | vk::SubgroupFeatureFlags::BALLOT
            | vk::SubgroupFeatureFlags::ARITHMETIC;
        if !sub.supported_stages.contains(vk::ShaderStageFlags::COMPUTE)
            || !sub.supported_operations.contains(ops)
            || sub.subgroup_size != WAVE
        {
            return Err(format!(
                "subgroups unfit: size {}, stages {:?}, operations {:?}",
                sub.subgroup_size, sub.supported_stages, sub.supported_operations
            ));
        }
        let shared = dev.props.limits.max_compute_shared_memory_size;
        if shared < SHARED {
            return Err(format!(
                "{shared} bytes of shared memory a workgroup is too few"
            ));
        }
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC;
        let mut made: Vec<Buf> = Vec::new();
        let free_all = |made: &[Buf]| made.iter().for_each(|b| dev.free(b));
        // Tables: device-local and host-visible (resizable BAR) if there is
        // such memory, else host memory.
        for words in [pack_tables(tables), pack_unpack_tables(tables)] {
            let bytes = (words.len() * 4) as u64;
            let t = dev
                .buffer(
                    bytes,
                    usage,
                    M::DEVICE_LOCAL | M::HOST_VISIBLE | M::HOST_COHERENT,
                )
                .or_else(|_| dev.buffer(bytes, usage, M::HOST_VISIBLE | M::HOST_COHERENT))
                .inspect_err(|_| free_all(&made))?;
            // SAFETY: a host-visible mapping of `bytes`.
            unsafe {
                std::ptr::copy_nonoverlapping(words.as_ptr(), t.mapped.cast::<u32>(), words.len())
            };
            made.push(t);
        }
        let slab = shared_buffer(dev, slab_bytes, usage).inspect_err(|_| free_all(&made))?;
        made.push(slab);
        let free = |e: String| {
            free_all(&made);
            e
        };
        let mut ty = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        // SAFETY: valid create info; destroyed by `destroy` (or below).
        let timeline = unsafe {
            d.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None)
        }
        .map_err(|r| free(format!("vkCreateSemaphore (timeline): {r}")))?;
        let free = |e: String| {
            // SAFETY: made above, unused.
            unsafe { d.destroy_semaphore(timeline, None) };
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
        let free = |e: String| {
            // SAFETY: made above, unused.
            unsafe { d.destroy_pipeline_layout(layout, None) };
            free(e)
        };
        // A pipeline a format (the driver keeps only its code), and the
        // lane stage alone.
        let mut specs: Vec<[u32; 2]> = UNPACK_FORMATS
            .iter()
            .map(|&bc| [u32::from(bc), MODE_BLOCKS])
            .collect();
        specs.push([0, MODE_RECORDS]);
        let mut pipelines = compute_pipelines(d, layout, &spv::SPIRV, &specs).map_err(free)?;
        let records = pipelines.pop().expect("seven pipelines");
        let blocks: [vk::Pipeline; 6] = pipelines.try_into().expect("seven pipelines");
        let mut made = made.into_iter();
        let mut next = || made.next().expect("three buffers");
        Ok(BcpackGpu {
            blocks,
            records,
            layout,
            tables: next(),
            unpack_tables: next(),
            slab: next(),
            queue,
            timeline,
            submitted: std::sync::Mutex::new(0),
            lane: None,
        })
    }

    /// A lane (see [`Lane`]): `input_bytes` of input, `output_bytes` of
    /// output (a batch's slab span at most), and a command pool on the
    /// background queue's family. With `on_card`, the input is device-local
    /// and host-visible if the card has such memory (resizable BAR): the
    /// program reads it where the host wrote it, with no copy, so no
    /// barrier orders this lane's dispatches behind the copies of the
    /// batches before it. Otherwise host memory and a copy on the card, as
    /// [`BcpackGpu::new`]'s own lane.
    pub fn new_lane(
        &self,
        dev: &Device,
        input_bytes: u64,
        output_bytes: u64,
        on_card: bool,
    ) -> Result<Lane, String> {
        use vk::MemoryPropertyFlags as M;
        let d = &dev.device;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC;
        let bar = on_card
            .then(|| {
                dev.buffer(
                    input_bytes,
                    usage,
                    M::DEVICE_LOCAL | M::HOST_VISIBLE | M::HOST_COHERENT,
                )
                .ok()
            })
            .flatten();
        let on_card = bar.is_some();
        let input = match bar {
            Some(b) => b,
            None => dev.buffer(input_bytes, usage, M::HOST_VISIBLE | M::HOST_COHERENT)?,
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
                dev.free(&input);
                return Err(e);
            }
        };
        // The card's copy of a host input.
        let input_dev = if on_card {
            None
        } else {
            dev.buffer(input_bytes, usage, M::DEVICE_LOCAL).ok()
        };
        let free = |e: String| {
            dev.free(&input);
            dev.free(&output);
            if let Some(b) = &input_dev {
                dev.free(b);
            }
            e
        };
        // SAFETY: valid create infos; destroyed by `free_lane` (or below on
        // failure).
        let (pool, cb) = unsafe {
            let pool = d
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .flags(vk::CommandPoolCreateFlags::TRANSIENT)
                        .queue_family_index(dev.queues.background_family),
                    None,
                )
                .map_err(|r| free(format!("vkCreateCommandPool: {r}")))?;
            match d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            ) {
                Ok(cbs) => (pool, cbs[0]),
                Err(r) => {
                    d.destroy_command_pool(pool, None);
                    return Err(free(format!("vkAllocateCommandBuffers: {r}")));
                }
            }
        };
        Ok(Lane {
            input,
            input_dev,
            output,
            pool,
            cb,
            value: 0,
            on_card,
        })
    }

    /// Frees a lane.
    ///
    /// # Safety
    /// No pending work uses it (its last value has passed).
    pub unsafe fn free_lane(&self, dev: &Device, lane: &Lane) {
        // SAFETY: per the contract above.
        unsafe { dev.device.destroy_command_pool(lane.pool, None) };
        dev.free(&lane.input);
        dev.free(&lane.output);
        if let Some(b) = &lane.input_dev {
            dev.free(b);
        }
    }

    /// Records a staged batch into `lane`'s command buffer and submits it
    /// on the background queue, signalling the next timeline value, which
    /// it returns (and keeps in the lane). Never waits for the card.
    ///
    /// The lane's last batch must have finished (its value passed): the
    /// caller's contract, as for [`BcpackGpu::stage_lane`].
    pub fn submit(&self, dev: &Device, lane: &mut Lane, staged: &Staged) -> Result<u64, String> {
        let d = &dev.device;
        // SAFETY: the lane's command buffer is not pending (its last batch
        // has finished: the caller's contract).
        unsafe {
            d.reset_command_pool(lane.pool, vk::CommandPoolResetFlags::empty())
                .map_err(|r| format!("vkResetCommandPool: {r}"))?;
            d.begin_command_buffer(
                lane.cb,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|r| format!("vkBeginCommandBuffer: {r}"))?;
            self.record(d, lane.cb, lane, staged);
            d.end_command_buffer(lane.cb)
                .map_err(|r| format!("vkEndCommandBuffer: {r}"))?;
        }
        self.submit_cb(d, lane)
    }

    /// Submits `lane`'s ended command buffer, signalling the next value.
    fn submit_cb(&self, d: &ash::Device, lane: &mut Lane) -> Result<u64, String> {
        let mut last = self
            .submitted
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let value = *last + 1;
        let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(lane.cb)];
        let signal = [vk::SemaphoreSubmitInfo::default()
            .semaphore(self.timeline)
            .value(value)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        // SAFETY: the queue is used under `submitted` only; the command
        // buffer is ended and stays alive until its value passes (the
        // lane's contract); the values grow in submission order.
        unsafe {
            d.queue_submit2(
                self.queue,
                &[vk::SubmitInfo2::default()
                    .command_buffer_infos(&cbs)
                    .signal_semaphore_infos(&signal)],
                vk::Fence::null(),
            )
        }
        .map_err(|r| format!("vkQueueSubmit2 (background): {r}"))?;
        *last = value;
        lane.value = value;
        Ok(value)
    }

    /// Waits, at most `timeout_ns`, until the timeline reaches `value`:
    /// `Ok(true)` once it has, `Ok(false)` on a timeout (the batch may
    /// still run: its lane must not be used again, nor freed).
    pub fn wait(&self, dev: &Device, value: u64, timeout_ns: u64) -> Result<bool, String> {
        let sems = [self.timeline];
        let values = [value];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&values);
        // SAFETY: our semaphore.
        match unsafe { dev.device.wait_semaphores(&info, timeout_ns) } {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(r) => Err(format!("vkWaitSemaphores: {r}")),
        }
    }

    /// The timeline value the card has reached.
    pub fn completed(&self, dev: &Device) -> Result<u64, String> {
        // SAFETY: our semaphore.
        unsafe { dev.device.get_semaphore_counter_value(self.timeline) }
            .map_err(|r| format!("vkGetSemaphoreCounterValue: {r}"))
    }

    /// The timeline semaphore: a reader of the slab on another queue waits
    /// on it for the value of the batch that wrote what it reads
    /// (`crate::produced`).
    pub fn timeline(&self) -> vk::Semaphore {
        self.timeline
    }

    /// The last value handed to Vulkan.
    pub fn last_submitted(&self) -> u64 {
        *self
            .submitted
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Runs a staged batch on the decoder's own lane and waits for it, at
    /// most `timeout_ns`: `Ok(true)` once done (read its blocks or
    /// records), `Ok(false)` on a timeout (the batch may still run: the
    /// decoder must not be used again, nor destroyed).
    pub fn run(&mut self, dev: &Device, staged: &Staged, timeout_ns: u64) -> Result<bool, String> {
        let mut lane = self
            .lane
            .take()
            .ok_or("the decoder has no lane of its own")?;
        let submitted = self.submit(dev, &mut lane, staged);
        self.lane = Some(lane);
        let value = submitted?;
        self.wait(dev, value, timeout_ns)
    }

    /// Whether a stream could ever fit a batch of the own lane alone
    /// ([`fits_alone`]).
    pub fn fits(&self, s: &Stream) -> bool {
        self.lane.as_ref().is_some_and(|l| self.fits_lane(l, s))
    }

    /// Whether a stream could ever fit a batch of `lane` alone.
    pub fn fits_lane(&self, lane: &Lane, s: &Stream) -> bool {
        fits_alone(
            s.src.len(),
            s.records(),
            lane.input.size,
            lane.output.size.min(self.slab.size),
        )
    }

    /// Writes the first streams of `streams` that fit into the own lane's
    /// input buffer (at least one, if it fits alone; at most
    /// [`MAX_STREAMS`]), for `want`. The previous batch must have finished
    /// on the card.
    pub fn stage(&mut self, streams: &[Stream], want: Want) -> Staged {
        self.stage_at(streams, want, 0)
    }

    /// [`BcpackGpu::stage`], the batch's bytes from slab offset `base` (a
    /// multiple of 4; what fits in the rest of the slab: maybe no stream).
    pub fn stage_at(&mut self, streams: &[Stream], want: Want, base: u64) -> Staged {
        let slab = self.slab.size;
        let lane = self.lane.as_mut().expect("the decoder's own lane");
        stage_into(slab, lane, streams, want, base)
    }

    /// [`BcpackGpu::stage_at`] into `lane`'s input (its last batch must
    /// have finished on the card). The batch's slab span is at most the
    /// lane's output.
    pub fn stage_lane(&self, lane: &mut Lane, streams: &[Stream], want: Want, base: u64) -> Staged {
        stage_into(self.slab.size, lane, streams, want, base)
    }

    /// `VICTORY_VK_DS_RAW_VRAM`: `bytes` (a DirectStorage read that needs
    /// no decode) staged in `lane`'s input, for a copy into the slab from
    /// `base` ([`Want::Raw`]); `None` if they do not fit the lane or the
    /// rest of the slab.
    pub fn stage_raw(&self, lane: &mut Lane, bytes: &[u8], base: u64) -> Option<Staged> {
        let base = base.min(self.slab.size) & !3;
        let len = bytes.len() as u64;
        if len == 0
            || len > lane.input.size
            || len > lane.output.size
            || base + len.next_multiple_of(4) > self.slab.size
        {
            return None;
        }
        // SAFETY: inside the mapping (checked above); the lane's last batch
        // has finished (the caller's contract).
        unsafe {
            victory_mem::fast_copy::copy_fast_wc_nt(lane.input.mapped, bytes.as_ptr(), bytes.len())
        };
        Some(Staged {
            streams: 1,
            in_bytes: len,
            out: vec![(0, bytes.len())],
            out_end: len.next_multiple_of(4),
            want: Want::Raw,
            base,
            groups: Vec::new(),
        })
    }

    /// Records the batch: the input copied to the card's memory (if the
    /// lane has a copy there), the program (a dispatch a format, a
    /// workgroup a stream; for [`Want::Records`] one dispatch of the lane
    /// stage alone), and the slab copied back to the lane's output for the
    /// host. ([`Want::Raw`]: the input copied into the slab, and back.)
    /// [`BcpackGpu::submit`] does this on the lane's command buffer; tests
    /// record into theirs.
    ///
    /// # Safety
    /// `cb` is recording on `d`, the device the decoder was made on; the
    /// batch's work must finish before the lane's next stage, or a read of
    /// its blocks or records.
    pub unsafe fn record(
        &self,
        d: &ash::Device,
        cb: vk::CommandBuffer,
        lane: &Lane,
        staged: &Staged,
    ) {
        if staged.streams == 0 {
            return;
        }
        let n = staged.streams as u32;
        let headers = n * HEADER_WORDS as u32;
        // SAFETY: per the contract above; the buffers are ours and alive.
        unsafe {
            if staged.want == Want::Raw {
                // Earlier batches' copies out of the span, before this one
                // writes it (their compute writes are ordered by the
                // caller's ring: the span is not theirs any more).
                dependency(d, cb, Dep::CopyToCopy);
                let region = [vk::BufferCopy::default()
                    .dst_offset(staged.base)
                    .size(staged.in_bytes)];
                d.cmd_copy_buffer(cb, lane.input.buffer, self.slab.buffer, &region);
                dependency(d, cb, Dep::CopyToCopy);
                let region = [vk::BufferCopy::default()
                    .src_offset(staged.base)
                    .size(staged.in_bytes)];
                d.cmd_copy_buffer(cb, self.slab.buffer, lane.output.buffer, &region);
                dependency(d, cb, Dep::CopyToHost);
                return;
            }
            if let Some(dev_in) = &lane.input_dev {
                let region = [vk::BufferCopy::default().size(staged.in_bytes)];
                d.cmd_copy_buffer(cb, lane.input.buffer, dev_in.buffer, &region);
                dependency(d, cb, Dep::CopiedToCompute);
            }
            match staged.want {
                Want::Records => self.dispatch(d, cb, lane, self.records, headers, n, staged.base),
                Want::Blocks => {
                    for &(f, first, count) in &staged.groups {
                        let at = headers + first * U_HEADER_WORDS as u32;
                        self.dispatch(d, cb, lane, self.blocks[f], at, count, staged.base);
                    }
                }
                Want::Raw => unreachable!("recorded above"),
            }
            self.copy_back_from(d, cb, lane, staged.base, staged.out_end);
        }
    }

    /// `count` workgroups of `pipeline` on the unpack headers from word
    /// `headers` of `lane`'s input (the card's copy, if any).
    ///
    /// # Safety
    /// As [`BcpackGpu::record`].
    #[allow(clippy::too_many_arguments)]
    unsafe fn dispatch(
        &self,
        d: &ash::Device,
        cb: vk::CommandBuffer,
        lane: &Lane,
        pipeline: vk::Pipeline,
        headers: u32,
        count: u32,
        base: u64,
    ) {
        let input = lane.input_dev.as_ref().unwrap_or(&lane.input);
        let mut p = [0u8; PUSH_BYTES as usize];
        for (i, a) in [
            self.tables.address,
            self.unpack_tables.address,
            input.address,
            // The program addresses the batch's slab bytes from 0.
            self.slab.address + base,
        ]
        .into_iter()
        .enumerate()
        {
            p[8 * i..8 * i + 8].copy_from_slice(&a.to_le_bytes());
        }
        p[32..36].copy_from_slice(&headers.to_le_bytes());
        // SAFETY: per the contract above.
        unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
            d.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &p);
            d.cmd_dispatch(cb, count, 1, 1);
        }
    }

    /// The slab's `bytes` from `base` copied to `lane`'s output's start.
    ///
    /// # Safety
    /// As [`BcpackGpu::record`].
    unsafe fn copy_back_from(
        &self,
        d: &ash::Device,
        cb: vk::CommandBuffer,
        lane: &Lane,
        base: u64,
        bytes: u64,
    ) {
        // SAFETY: per the contract above.
        unsafe {
            dependency(d, cb, Dep::ComputeToCopy);
            let region = [vk::BufferCopy::default().src_offset(base).size(bytes)];
            d.cmd_copy_buffer(cb, self.slab.buffer, lane.output.buffer, &region);
            dependency(d, cb, Dep::CopyToHost);
        }
    }

    /// Copies slab bytes `[offset, offset + len)`, written by batches
    /// already submitted (whatever their queue order: the barrier orders
    /// the copy after them), into `lane`'s output and waits for it (at most
    /// `timeout_ns`): the bytes, `Ok(None)` if they do not fit the lane, or
    /// on a timeout (then the lane must not be used again). The
    /// materialisation of a produced entry (`crate::produced`,
    /// `VICTORY_VK_DS_EARLY`). The lane's last batch must have finished.
    pub fn copy_out(
        &self,
        dev: &Device,
        lane: &mut Lane,
        offset: u64,
        len: u64,
        timeout_ns: u64,
    ) -> Result<Option<Vec<u8>>, String> {
        if len == 0 || len > lane.output.size || offset.saturating_add(len) > self.slab.size {
            return Ok(None);
        }
        let d = &dev.device;
        // SAFETY: the lane's command buffer is not pending (the caller's
        // contract); the buffers are ours.
        unsafe {
            d.reset_command_pool(lane.pool, vk::CommandPoolResetFlags::empty())
                .map_err(|r| format!("vkResetCommandPool: {r}"))?;
            d.begin_command_buffer(
                lane.cb,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|r| format!("vkBeginCommandBuffer: {r}"))?;
            dependency(d, lane.cb, Dep::CopyToCopy);
            self.copy_back_from(d, lane.cb, lane, offset, len);
            d.end_command_buffer(lane.cb)
                .map_err(|r| format!("vkEndCommandBuffer: {r}"))?;
        }
        let value = self.submit_cb(d, lane)?;
        if !self.wait(dev, value, timeout_ns)? {
            return Ok(None);
        }
        // SAFETY: the copy has finished; inside the mapping.
        Ok(Some(
            unsafe { std::slice::from_raw_parts(lane.output.mapped, len as usize) }.to_vec(),
        ))
    }

    /// Stream `i`'s result word and bytes at `(at, len)` of `lane`'s
    /// output, or `None` if the card failed the stream.
    fn read<'a>(&self, lane: &'a Lane, staged: &Staged, i: usize) -> Option<&'a [u8]> {
        let (at, len) = staged.out[i];
        let out = lane.output.mapped;
        if staged.want != Want::Raw {
            // SAFETY: the batch has finished (the caller's contract); inside
            // the mapping.
            let failed = unsafe { out.cast::<u32>().add(i).read_volatile() } != 0;
            if failed {
                return None;
            }
        }
        // SAFETY: as above.
        Some(unsafe { std::slice::from_raw_parts(out.add(at), len) })
    }

    /// Stream `i`'s records once a [`Want::Records`] batch of the own lane
    /// has finished on the card, or `None` if the card found the stream
    /// corrupt.
    pub fn records(&self, staged: &Staged, i: usize) -> Option<&[u8]> {
        self.lane_records(
            self.lane.as_ref().expect("the decoder's own lane"),
            staged,
            i,
        )
    }

    /// Stream `i`'s BC blocks once a [`Want::Blocks`] batch of the own lane
    /// has finished on the card, or `None` if the card failed the stream
    /// (decode it on the CPU, which reports the error).
    pub fn blocks(&self, staged: &Staged, i: usize) -> Option<&[u8]> {
        self.lane_blocks(
            self.lane.as_ref().expect("the decoder's own lane"),
            staged,
            i,
        )
    }

    /// [`BcpackGpu::records`] of a batch of `lane`.
    pub fn lane_records<'a>(&self, lane: &'a Lane, staged: &Staged, i: usize) -> Option<&'a [u8]> {
        assert_eq!(staged.want, Want::Records);
        self.read(lane, staged, i)
    }

    /// [`BcpackGpu::blocks`] of a batch of `lane`.
    pub fn lane_blocks<'a>(&self, lane: &'a Lane, staged: &Staged, i: usize) -> Option<&'a [u8]> {
        assert_eq!(staged.want, Want::Blocks);
        self.read(lane, staged, i)
    }

    /// The bytes a [`Want::Raw`] batch of `lane` copied into the slab, as
    /// the card has them (read back).
    pub fn lane_raw<'a>(&self, lane: &'a Lane, staged: &Staged) -> Option<&'a [u8]> {
        assert_eq!(staged.want, Want::Raw);
        self.read(lane, staged, 0)
    }

    /// The slab: its buffer, device address and size (`crate::produced`).
    pub fn slab(&self) -> (vk::Buffer, u64, u64) {
        (self.slab.buffer, self.slab.address, self.slab.size)
    }

    /// The slab bytes a staged batch writes: `[base, base + out_end)`.
    pub fn span(staged: &Staged) -> (u64, u64) {
        (staged.base, staged.base + staged.out_end)
    }

    /// Stream `i`'s bytes in the slab: (offset, bytes).
    pub fn slot(staged: &Staged, i: usize) -> (u64, u64) {
        let (at, len) = staged.out[i];
        (staged.base + at as u64, len as u64)
    }

    /// # Safety
    /// No pending work uses the decoder (every value submitted has passed,
    /// and every lane made by [`BcpackGpu::new_lane`] was freed first).
    pub unsafe fn destroy(&self, dev: &Device) {
        // SAFETY: per the contract above.
        unsafe {
            if let Some(lane) = &self.lane {
                self.free_lane(dev, lane);
            }
            dev.device.destroy_pipeline(self.records, None);
            for p in self.blocks {
                dev.device.destroy_pipeline(p, None);
            }
            dev.device.destroy_pipeline_layout(self.layout, None);
            dev.device.destroy_semaphore(self.timeline, None);
        }
        for b in [&self.tables, &self.unpack_tables, &self.slab] {
            dev.free(b);
        }
    }
}

/// [`BcpackGpu::stage_lane`]: the first streams that fit `lane`'s input and
/// the slab's room from `base` (at most the lane's output) staged there.
fn stage_into(slab: u64, lane: &mut Lane, streams: &[Stream], want: Want, base: u64) -> Staged {
    assert!(want != Want::Raw, "a raw span is staged by `stage_raw`");
    let base = base.min(slab) & !3;
    let room = (slab - base).min(lane.output.size);
    let headers = (HEADER_WORDS + U_HEADER_WORDS) * 4;
    // What a stream leaves in the slab.
    let out_bytes = |s: &Stream| match want {
        Want::Records => s.records().next_multiple_of(4),
        _ => s.block_bytes(),
    };
    let mut n = streams.len().min(MAX_STREAMS);
    loop {
        let src: usize = streams[..n]
            .iter()
            .map(|s| s.src.len().next_multiple_of(4))
            .sum();
        let out: usize = streams[..n].iter().map(out_bytes).sum();
        if ((n * headers + src) as u64 <= lane.input.size && (n * 4 + out) as u64 <= room) || n == 0
        {
            break;
        }
        n -= 1;
    }
    let input = lane.input.mapped;
    let mut src_at = n * headers;
    let mut out_at = n * 4;
    let mut out = Vec::with_capacity(n);
    // The unpack headers by format (a dispatch a format): stream i's at
    // `slot[i]`.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| format_index(streams[i].bc));
    let mut slot = vec![0; n];
    let mut groups: Vec<(usize, u32, u32)> = Vec::new();
    for (k, &i) in order.iter().enumerate() {
        slot[i] = k;
        let f = format_index(streams[i].bc);
        match groups.last_mut() {
            Some(g) if g.0 == f => g.2 += 1,
            _ => groups.push((f, k as u32, 1)),
        }
    }
    for (i, s) in streams[..n].iter().enumerate() {
        let h = header(s, src_at as u32, out_at as u32, i as u32);
        let u: [u32; U_HEADER_WORDS] = [
            out_at as u32,
            s.blocks as u32,
            u32::from(s.bc),
            out_at as u32,
            dictionary_at(s.bc) as u32,
            state_words(s.bc) as u32,
            i as u32,
            i as u32,
        ];
        // SAFETY: inside the mapping (checked above); the card is done
        // with the lane's previous batch (the caller's contract).
        unsafe {
            std::ptr::copy_nonoverlapping(
                h.as_ptr().cast::<u8>(),
                input.add(i * HEADER_WORDS * 4),
                HEADER_WORDS * 4,
            );
            std::ptr::copy_nonoverlapping(
                u.as_ptr().cast::<u8>(),
                input.add(n * HEADER_WORDS * 4 + slot[i] * U_HEADER_WORDS * 4),
                U_HEADER_WORDS * 4,
            );
            victory_mem::fast_copy::copy_fast_wc_nt(input.add(src_at), s.src.as_ptr(), s.src.len());
        }
        out.push((
            out_at,
            match want {
                Want::Records => s.records(),
                _ => s.block_bytes(),
            },
        ));
        src_at += s.src.len().next_multiple_of(4);
        out_at += out_bytes(s);
    }
    Staged {
        streams: n,
        in_bytes: src_at as u64,
        out,
        out_end: out_at as u64,
        want,
        base,
        groups,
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
                            + if tw(base + b) == 1 { off } else { 0 };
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
            u64::from(w[base + AT_RECIP_LO as usize + 2]) | u64::from(r.freq[m][2] == 1) << 32,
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
        let fnv = |src: &[u8]| {
            let mut h = 0xcbf2_9ce4_8422_2325_u64;
            for &b in src.iter().filter(|&&b| b != b'\r') {
                h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
            }
            h
        };
        assert_eq!(
            fnv(include_bytes!("bcpack_gpu.hlsl")),
            spv::HLSL_HASH,
            "bcpack_gpu_spv.rs is stale: recompile bcpack_gpu.hlsl"
        );
        assert_eq!(spv::SPIRV[0], 0x0723_0203);
    }

    /// The unpack stage's layout constants are this file's, and the unpack
    /// tables fill their layout.
    #[test]
    fn the_unpack_hlsl_shares_the_layout() {
        let src = include_str!("bcpack_gpu.hlsl");
        let define = |name: &str| -> usize {
            let line = src
                .lines()
                .find(|l| l.split_whitespace().take(2).eq(["#define", name]))
                .unwrap_or_else(|| panic!("no #define {name}"));
            line.split_whitespace()
                .nth(2)
                .unwrap()
                .trim_end_matches('u')
                .parse()
                .unwrap()
        };
        for (name, v) in [
            ("UNPACK_LANES", UNPACK_LANES as usize),
            ("U_HEADER_WORDS", U_HEADER_WORDS),
            ("HISTORY", spec::HISTORY),
            ("MAX_STATE", BC7_STATE),
            ("PLAIN_STATE", PLAIN_STATE),
            ("BC6_STATE", BC6_STATE),
            ("BC7_STATE", BC7_STATE),
            ("U_RANK1", U_RANK1),
            ("U_RANK3A", U_RANK3A),
            ("U_RANK3C", U_RANK3C),
            ("U_RANK4", U_RANK4),
            ("U_RANK5", U_RANK5),
            ("U_CTRL7", U_CTRL7),
            ("U_ANCHOR2", U_ANCHOR2),
            ("U_ANCHOR3A", U_ANCHOR3A),
            ("U_ANCHOR3B", U_ANCHOR3B),
            ("U_BC7_BITS", U_BC7_BITS),
            ("U_BC7_INDEX", U_BC7_INDEX),
            ("U_BC6_BITS", U_BC6_BITS),
            ("U_BC6_CODE", U_BC6_CODE),
            ("U_BC6_RUNS", U_BC6_RUNS),
            ("U_BC6_RUN_WORDS", U_BC6_RUN_WORDS),
            ("U_FLAGS", U_FLAGS),
            ("U_BC1_CODE", U_BC1_CODE),
            ("U_BC4_CODE", U_BC4_CODE),
            ("U_DICT", U_DICT),
        ] {
            assert_eq!(define(name), v, "{name}");
        }
        let t = Tables::builtin().unwrap();
        let w = pack_unpack_tables(&t);
        assert_eq!(w.len(), dictionary_at(7) + spec::DICTIONARY * BC7_STATE);
        assert_eq!(w[U_CTRL7 + 5], u32::from(spec::ctrl7(&t)[5]));
        assert_eq!(w[U_ANCHOR3B + 63], u32::from(spec::ANCHOR3B[63]));
        // BC6H mode 1: the 2 mode bits, then the header's runs, then the
        // indices at 82 (the public layout).
        assert_eq!(w[U_BC6_RUNS + U_BC6_RUN_WORDS] >> 8, 82);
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
        assert_eq!(define("WAVE"), WAVE);
        assert_eq!(define("RING") as usize, RING);
        assert_eq!(define("RING_WORDS") as usize, RING_WORDS);
        assert_eq!(define("MODE_BLOCKS"), MODE_BLOCKS);
        assert_eq!(define("MODE_RECORDS"), MODE_RECORDS);
        assert_eq!(define("MODE_RECORDS_IN"), MODE_RECORDS_IN);
        assert_eq!(define("MODELS") as usize, RANS_MODELS);
        assert_eq!(4 * define("WINDOW_WORDS"), WINDOW_BYTES);
        assert_eq!(define("RANS_LOW"), RANS_LOW);
        assert_eq!(define("ROUND_BYTES"), ROUND_BYTES);
    }

    /// The card decodes every vector, all in one dispatch and again one
    /// stream a dispatch, byte for byte as the CPU: the lane stage's
    /// records and failures, then both stages' BC blocks against a whole
    /// CPU decode. VVL-clean.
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
                    bc: *bc,
                    layout: Layout::of(*bc).unwrap(),
                    src,
                    blocks: *blocks,
                })
                .collect();
            let mut checked = 0;
            // All at once (as many as fit), then one at a time.
            let mut batches: Vec<Vec<usize>> = vec![(0..streams.len()).collect()];
            batches.extend((0..streams.len()).map(|i| vec![i]));
            for want_what in [Want::Records, Want::Blocks] {
                for batch in &batches {
                    let mut left: &[usize] = batch;
                    while !left.is_empty() {
                        let these: Vec<Stream> = left.iter().map(|&i| streams[i]).collect();
                        let staged = gpu.stage(&these, want_what);
                        assert!(staged.streams > 0);
                        // On the background queue, as dstorage runs it.
                        assert!(gpu.run(dev, &staged, 10_000_000_000).unwrap());
                        for (n, &i) in left[..staged.streams].iter().enumerate() {
                            let (bc, _, src, blocks) = mine[i];
                            let layout = Layout::of(*bc).unwrap();
                            let what =
                                format!("BC{bc} tables {ti}, {} bytes, {blocks} blocks", src.len());
                            let (got, want) = if want_what == Want::Records {
                                (
                                    gpu.records(&staged, n).map(<[u8]>::to_vec),
                                    cpu(t, &layout, src, *blocks),
                                )
                            } else {
                                let mut whole = vec![0u8; blocks * layout.block];
                                let ok = bcpack::decode(*bc, src, &mut whole, t).is_ok();
                                (
                                    gpu.blocks(&staged, n).map(<[u8]>::to_vec),
                                    ok.then_some(whole),
                                )
                            };
                            assert_eq!(
                                got.is_some(),
                                want.is_some(),
                                "{what}: failure differs ({want_what:?})"
                            );
                            if let (Some(got), Some(want)) = (&got, &want) {
                                assert!(
                                    got == want,
                                    "{what}: {want_what:?} differ at {:?}",
                                    got.iter().zip(want).position(|(a, b)| a != b)
                                );
                            }
                            checked += 1;
                        }
                        left = &left[staged.streams..];
                    }
                }
            }
            assert!(checked >= 4 * mine.len());
            // SAFETY: `run` waited for every batch.
            unsafe { gpu.destroy(dev) };
        }
        k.vvl_check().unwrap();
    }

    /// GPU BCPack v2: four lanes in flight at once, each a batch at its own
    /// span of one slab, submitted before any is waited for. The timeline
    /// values grow in submission order, each batch's blocks are the CPU's,
    /// a span read back on its own (`copy_out`, the materialisation) is
    /// the batch's, and a raw span round-trips. VVL-clean.
    #[test]
    fn vk_gpu_bcpack_lanes_in_flight() {
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let t = Tables::parse(&testing::tables()).unwrap();
        let gpu = BcpackGpu::new_shared(dev, &t, 16 << 20).unwrap();
        let mut lanes: Vec<Lane> = (0..4)
            .map(|i| gpu.new_lane(dev, 2 << 20, 4 << 20, i % 2 == 0).unwrap())
            .collect();
        let srcs: Vec<(u8, Vec<u8>, usize)> = (0..16u64)
            .map(|i| {
                let bc = [1u8, 3, 5, 7][i as usize % 4];
                let layout = Layout::of(bc).unwrap();
                let blocks = 64 + 37 * i as usize;
                let records = testing::random_records_seeded(
                    layout.widths,
                    layout.per,
                    blocks,
                    bc == 7,
                    0x5eed ^ i,
                );
                (
                    bc,
                    testing::stream(&t, layout.widths, layout.per, &records),
                    blocks,
                )
            })
            .collect();
        let streams: Vec<Stream> = srcs
            .iter()
            .map(|(bc, src, blocks)| Stream {
                bc: *bc,
                layout: Layout::of(*bc).unwrap(),
                src,
                blocks: *blocks,
            })
            .collect();
        // Four batches of four streams, at 4 MiB apart in the slab.
        let mut sent = Vec::new();
        for (n, lane) in lanes.iter_mut().enumerate() {
            let these = &streams[4 * n..4 * n + 4];
            let staged = gpu.stage_lane(lane, these, Want::Blocks, (n as u64) << 22);
            assert_eq!(staged.streams, 4);
            let value = gpu.submit(dev, lane, &staged).unwrap();
            sent.push((staged, value));
        }
        let values: Vec<u64> = sent.iter().map(|s| s.1).collect();
        assert!(values.windows(2).all(|w| w[1] == w[0] + 1), "{values:?}");
        assert_eq!(gpu.last_submitted(), values[3]);
        // Waited for in reverse: a later value covers nothing earlier, each
        // is its own.
        for (n, (staged, value)) in sent.iter().enumerate().rev() {
            assert!(gpu.wait(dev, *value, 10_000_000_000).unwrap());
            for i in 0..4 {
                let s = &streams[4 * n + i];
                let mut want = vec![0u8; s.block_bytes()];
                bcpack::decode(s.bc, s.src, &mut want, &t).unwrap();
                let got = gpu.lane_blocks(&lanes[n], staged, i).unwrap();
                assert!(got == want.as_slice(), "batch {n} stream {i}");
                let (offset, len) = BcpackGpu::slot(staged, i);
                assert!(offset >= (n as u64) << 22 && offset + len <= ((n as u64) + 1) << 22);
            }
        }
        assert!(gpu.completed(dev).unwrap() >= values[3]);
        // The materialisation: a slot read back alone, on another lane.
        let (offset, len) = BcpackGpu::slot(&sent[2].0, 1);
        let got = gpu
            .copy_out(dev, &mut lanes[0], offset, len, 10_000_000_000)
            .unwrap()
            .unwrap();
        let s = &streams[9];
        let mut want = vec![0u8; s.block_bytes()];
        bcpack::decode(s.bc, s.src, &mut want, &t).unwrap();
        assert!(got == want);
        // A raw span (no decode) into the slab and back.
        let raw: Vec<u8> = (0..70_001u32).map(|i| (i * 7 + 3) as u8).collect();
        let staged = gpu.stage_raw(&mut lanes[1], &raw, 12 << 20).unwrap();
        let value = gpu.submit(dev, &mut lanes[1], &staged).unwrap();
        assert!(gpu.wait(dev, value, 10_000_000_000).unwrap());
        assert_eq!(gpu.lane_raw(&lanes[1], &staged).unwrap(), raw.as_slice());
        let back = gpu
            .copy_out(
                dev,
                &mut lanes[3],
                12 << 20,
                raw.len() as u64,
                10_000_000_000,
            )
            .unwrap()
            .unwrap();
        assert_eq!(back, raw);
        // Too long for the lane, or past the slab: nothing.
        assert!(
            gpu.stage_raw(&mut lanes[1], &raw, (16 << 20) - 1024)
                .is_none()
        );
        assert_eq!(
            gpu.copy_out(dev, &mut lanes[3], 0, 5 << 20, 1_000_000_000)
                .unwrap(),
            None
        );
        // SAFETY: every value submitted has passed.
        unsafe {
            for lane in &lanes {
                gpu.free_lane(dev, lane);
            }
            gpu.destroy(dev);
        }
        k.vvl_check().unwrap();
    }

    /// The unpack stage alone (`SPEC_MODE` records in), on records written
    /// into the input: `(bc, records)` into each stream's blocks, or `None`
    /// if it failed.
    fn unpack_only(
        gpu: &mut BcpackGpu,
        dev: &Device,
        items: &[(u8, Vec<u8>)],
    ) -> Vec<Option<Vec<u8>>> {
        let d = &dev.device;
        let specs: Vec<[u32; 2]> = UNPACK_FORMATS
            .iter()
            .map(|&bc| [u32::from(bc), MODE_RECORDS_IN])
            .collect();
        let pipelines = compute_pipelines(d, gpu.layout, &spv::SPIRV, &specs).unwrap();
        let n = items.len();
        let headers = n * U_HEADER_WORDS * 4;
        let input = gpu.lane.as_ref().unwrap().input.mapped;
        // Input: the unpack headers (items come a format at a time), then
        // the records; slab: n result words, then the blocks.
        let mut rec_at = headers;
        let mut block_at = n * 4;
        let mut blocks = Vec::new();
        let mut groups: Vec<(usize, u32, u32)> = Vec::new();
        for (i, (bc, records)) in items.iter().enumerate() {
            let layout = Layout::of(*bc).unwrap();
            let count = records.len() / layout.stride();
            let u: [u32; U_HEADER_WORDS] = [
                rec_at as u32,
                count as u32,
                u32::from(*bc),
                block_at as u32,
                dictionary_at(*bc) as u32,
                state_words(*bc) as u32,
                i as u32,
                0,
            ];
            // SAFETY: the test's sizes fit the mapping; nothing pending.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    u.as_ptr().cast::<u8>(),
                    input.add(i * U_HEADER_WORDS * 4),
                    U_HEADER_WORDS * 4,
                );
                std::ptr::copy_nonoverlapping(records.as_ptr(), input.add(rec_at), records.len());
            }
            blocks.push((block_at, count * layout.block));
            rec_at += records.len().next_multiple_of(4);
            block_at += count * layout.block;
            let f = format_index(*bc);
            match groups.last_mut() {
                Some(g) if g.0 == f => g.2 += 1,
                _ => groups.push((f, i as u32, 1)),
            }
        }
        let mut lane = gpu.lane.take().unwrap();
        let dev_in = lane.input_dev.as_ref().unwrap();
        // SAFETY: the decoder's own lane, idle; our buffers.
        unsafe {
            d.reset_command_pool(lane.pool, vk::CommandPoolResetFlags::empty())
                .unwrap();
            d.begin_command_buffer(lane.cb, &vk::CommandBufferBeginInfo::default())
                .unwrap();
            let cb = lane.cb;
            d.cmd_copy_buffer(
                cb,
                lane.input.buffer,
                dev_in.buffer,
                &[vk::BufferCopy::default().size(rec_at as u64)],
            );
            dependency(d, cb, Dep::CopiedToCompute);
            for &(f, first, count) in &groups {
                let at = first * U_HEADER_WORDS as u32;
                gpu.dispatch(d, cb, &lane, pipelines[f], at, count, 0);
            }
            gpu.copy_back_from(d, cb, &lane, 0, block_at as u64);
            d.end_command_buffer(cb).unwrap();
        }
        let value = gpu.submit_cb(d, &mut lane).unwrap();
        assert!(gpu.wait(dev, value, 10_000_000_000).unwrap());
        // SAFETY: waited for.
        unsafe {
            for p in pipelines {
                d.destroy_pipeline(p, None);
            }
        }
        let staged = Staged {
            streams: n,
            in_bytes: rec_at as u64,
            out: blocks,
            out_end: block_at as u64,
            want: Want::Blocks,
            base: 0,
            groups: Vec::new(),
        };
        let got = (0..n)
            .map(|i| gpu.lane_blocks(&lane, &staged, i).map(<[u8]>::to_vec))
            .collect();
        gpu.lane = Some(lane);
        got
    }

    /// Records for the shipped tables' unpack: every format, block counts
    /// around the history's and the dictionary's reach, references into
    /// both; BC7 with control codes the tables define (and a stream with an
    /// unused one), BC6H with modes in range (and a stream with one out).
    fn unpack_vectors(t: &Tables) -> Vec<(u8, Vec<u8>)> {
        let codes: Vec<usize> = (0..512).filter(|&c| spec::ctrl7(t)[c] != 0).collect();
        let unused = (0..512).find(|&c| spec::ctrl7(t)[c] == 0);
        let mut seed = 0x0bad_5eed_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut out = Vec::new();
        for bc in [1u8, 3, 4, 5, 6, 7] {
            let layout = Layout::of(bc).unwrap();
            for (n, blocks) in [1usize, 2, 255, 256, 257, 300, 1500, 4096, 700]
                .into_iter()
                .enumerate()
            {
                let mut records = testing::random_records_seeded(
                    layout.widths,
                    layout.per,
                    blocks,
                    false,
                    next() | 1,
                );
                for (b, r) in records.iter_mut().enumerate() {
                    if bc == 7 {
                        let mut code = codes[next() as usize % codes.len()];
                        if n == 8 && b == blocks / 2 {
                            code = unused.unwrap_or(code);
                        }
                        r[30] = (code & 31) as u8;
                        r[31] = (code >> 5) as u8;
                    }
                    if bc == 6 {
                        r[30] = (next() % 14) as u8;
                        if n == 8 && b == blocks / 2 {
                            r[30] = 14;
                        }
                    }
                }
                out.push((bc, records.concat()));
            }
        }
        out
    }

    /// The unpack stage on its own, byte for byte as the CPU's
    /// `unpack_records` with the shipped tables (their dictionaries, ranks
    /// and BC7 control codes), every format, all streams in one dispatch.
    #[test]
    fn vk_gpu_bcpack_unpack_matches_cpu() {
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let t = Tables::builtin().unwrap();
        let mut gpu = BcpackGpu::new(dev, &t, 8 << 20, 8 << 20).unwrap();
        let items = unpack_vectors(&t);
        let got = unpack_only(&mut gpu, dev, &items);
        let mut failures = 0;
        for ((bc, records), got) in items.iter().zip(&got) {
            let layout = Layout::of(*bc).unwrap();
            let blocks = records.len() / layout.stride();
            let mut want = vec![0u8; blocks * layout.block];
            let ok = bcpack::unpack_records(*bc, records, &mut want, &t).is_ok();
            failures += usize::from(!ok);
            assert_eq!(got.is_some(), ok, "BC{bc} {blocks} blocks: failure differs");
            if let Some(got) = got {
                let at = got.iter().zip(&want).position(|(a, b)| a != b);
                assert!(
                    at.is_none(),
                    "BC{bc} {blocks} blocks: differ at byte {at:?} (block {:?})",
                    at.map(|a| a / layout.block)
                );
            }
        }
        // The unused BC7 code and the BC6H mode out of range.
        assert_eq!(failures, 2);
        // SAFETY: `unpack_only` waited.
        unsafe { gpu.destroy(dev) };
        k.vvl_check().unwrap();
    }

    /// How long a batch like dstorage's takes on the card (printed): 32
    /// streams of 64 KiB destinations (BC1 and BC7), the request size the
    /// title streams most, the lane stage alone (records) and both stages
    /// side by side (blocks). A batch
    /// waits for its slowest stream, so this is a request's added latency.
    #[test]
    fn vk_gpu_bcpack_batch_time() {
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let t = Tables::parse(&testing::tables()).unwrap();
        let mut gpu = BcpackGpu::new(dev, &t, 16 << 20, 32 << 20).unwrap();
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
                    bc,
                    layout,
                    src,
                    blocks,
                })
                .collect();
            let mut best = [f64::MAX; 2];
            for (w, want) in [Want::Records, Want::Blocks].into_iter().enumerate() {
                for _ in 0..5 {
                    let staged = gpu.stage(&streams, want);
                    assert_eq!(staged.streams, streams.len());
                    let t0 = std::time::Instant::now();
                    assert!(gpu.run(dev, &staged, 10_000_000_000).unwrap());
                    best[w] = best[w].min(t0.elapsed().as_secs_f64() * 1e3);
                    assert!((0..streams.len()).all(|i| match want {
                        Want::Records => gpu.records(&staged, i).is_some(),
                        _ => gpu.blocks(&staged, i).is_some(),
                    }));
                }
            }
            let src_kb = srcs.iter().map(Vec::len).sum::<usize>() as f64 / 1024.0 / 32.0;
            eprintln!(
                "bcpack_gpu: BC{bc} 32 x 64 KiB ({src_kb:.0} KiB of stream each): records {:.2} ms, \
                 blocks {:.2} ms a batch",
                best[0], best[1]
            );
        }
        // SAFETY: `run` waited for every batch.
        unsafe { gpu.destroy(dev) };
        k.vvl_check().unwrap();
    }
}
