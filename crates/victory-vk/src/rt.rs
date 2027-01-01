//! vk_rt: acceleration structures for the title's ray queries.
//!
//! M0 V0.4: TLAS of 2,048 instances 0.118 ms; 5×6,271 0.23 ms; 64×5.4k
//! BLAS build 0.61 / refit 0.26 ms; ray query correct; three spliced title
//! programs create VVL-clean. victory-vk-probe's `rt.rs` was the starting
//! point.
//!
//! The title's console BVH records are decoded by victory-gpu into
//! [`Geometry`] and [`Instance`] lists; this builds and refits.
//!
//! Package: WP-16 (vk_gpu; t3-OK).
//!
//! # Ownership
//! - An [`Accel`] owns its storage buffer and handle; [`destroy`] frees both.
//!   Like every Vulkan object here it must die through the retire queue
//!   (`submit::Retire::after`) once the card is past its last use; `destroy`
//!   itself frees at once.
//! - Builds are recorded into the caller's command buffer and run later. The
//!   scratch memory and the TLAS instance records they read live in a
//!   [`BuildScratch`] the caller passes in and keeps alive until the command
//!   buffer has completed, then [`BuildScratch::reset`]s (keeps its memory for
//!   the next frame) or [`BuildScratch::destroy`]s. Nothing else is left
//!   behind: a build that fails after allocating frees what it made.
//!
//! # Barriers (caller's)
//! Builds write acceleration structures and read the vertex / index buffers
//! and (for a TLAS) the BLAS. Put [`barrier`] between a BLAS build or refit
//! and the TLAS build that uses it, and between a TLAS build and the first
//! ray query. Vertex / index data written on the card earlier needs the
//! caller's own barrier to `ACCELERATION_STRUCTURE_BUILD_KHR` / `SHADER_READ`.
//! A refit in place must not overlap ray queries still reading the BLAS.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use ash::vk::{self, Handle};

use crate::device::{Buf, Device};
use crate::error::{Error, Result};
use crate::submit::reuse_vec;

pub mod decoded;
mod defrag;
pub mod remap;
pub use defrag::*;

#[cfg(test)]
mod rayq_spv;

/// One triangle geometry of a BLAS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub vertices: vk::DeviceAddress,
    pub vertex_stride: u64,
    pub vertex_format: vk::Format,
    pub max_vertex: u32,
    pub indices: Option<(vk::DeviceAddress, vk::IndexType)>,
    pub triangles: u32,
    pub opaque: bool,
    /// `NO_DUPLICATE_ANY_HIT_INVOCATION` (D3D12 geometry flag bit 2 is
    /// Vulkan's `VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR`, also
    /// bit 2; `OPAQUE` is bit 1 in both).
    pub no_duplicate_any_hit: bool,
    /// The card address of a row-major 3x4 `f32` matrix (48 bytes, 16-byte
    /// aligned) the builder applies to the vertices (`transformData`), or
    /// `None` for none (a null address). Whether there is one is part of the
    /// structure's shape: the size query reads only that (any nonzero address
    /// does there), and an update must keep it.
    pub transform: Option<vk::DeviceAddress>,
}

/// One TLAS instance (the console record, decoded).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Instance {
    pub transform: [[f32; 4]; 3],
    /// 24 bits (`InstanceID` in the console record).
    pub custom_index: u32,
    /// 24 bits (`InstanceContributionToHitGroupIndex` in the console record;
    /// the shader reads it as `InstanceContribution`).
    pub contribution: u32,
    pub mask: u8,
    /// Only the low 8 bits exist in the record
    /// (`TRIANGLE_FACING_CULL_DISABLE` .. `FORCE_NO_OPAQUE`).
    pub flags: vk::GeometryInstanceFlagsKHR,
    pub blas: vk::DeviceAddress,
}

/// Storage backing an [`Accel`]: either a sub-allocated 256-byte-aligned slice
/// inside a shared 16 MiB slab buffer, or a dedicated buffer for large (> 8 MiB)
/// structures (or when `VICTORY_VK_RT_SLAB=0`).
enum AccelStore {
    Dedicated(Buf),
    Slab {
        dev_key: u64,
        slab_id: u64,
        offset: u64,
        len: u64,
    },
}

/// A built acceleration structure and its storage buffer.
pub struct Accel {
    pub handle: vk::AccelerationStructureKHR,
    pub address: vk::DeviceAddress,
    pub ty: vk::AccelerationStructureTypeKHR,
    /// Bytes of storage.
    pub size: u64,
    store: AccelStore,
}

impl std::fmt::Debug for Accel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Accel")
            .field("ty", &self.ty)
            .field("address", &format_args!("{:#x}", self.address))
            .field("size", &self.size)
            .finish()
    }
}

/// Build flags of every BLAS: the title refits some of them, and
/// `PREFER_FAST_TRACE` is what V0.4 measured (0.61 ms build / 0.26 ms refit
/// for 64 × 5.4k triangles).
const BLAS_FLAGS: vk::BuildAccelerationStructureFlagsKHR =
    vk::BuildAccelerationStructureFlagsKHR::from_raw(
        vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE.as_raw()
            | vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE.as_raw(),
    );
/// Build flags for non-refitted BLASes: omitting `ALLOW_UPDATE` shrinks VRAM,
/// and `PREFER_FAST_BUILD` cuts per-frame BLAS build time ~2-3x on Ada/Blackwell
/// (RT trace itself is only ~1.3% of GPU time vs 17% for BLAS/TLAS builds).
const BLAS_STATIC_FLAGS: vk::BuildAccelerationStructureFlagsKHR =
    vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD;
/// Wave 19A (`VICTORY_VK_W19A_OPT` bit 4): non-refitted BLASes built
/// `PREFER_FAST_TRACE` instead ([`set_static_fast_trace`]): they are built
/// once (300-900 a 10 s) and traced by every ray-tracing pass of every frame.
const BLAS_STATIC_TRACE_FLAGS: vk::BuildAccelerationStructureFlagsKHR =
    vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE;

static STATIC_FAST_TRACE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Wave 19A: non-refitted BLASes built from now on use `PREFER_FAST_TRACE`
/// (`on`) or `PREFER_FAST_BUILD` (off, the default). Read once per job: a
/// job's size query and build use the same flags; a structure already built
/// keeps its own (an in-place rebuild into it is taken only when its storage
/// holds the new build's size).
pub fn set_static_fast_trace(on: bool) {
    STATIC_FAST_TRACE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Wave 19A: static BLASes built `PREFER_FAST_TRACE` (a 10 s log line's).
pub static STATIC_TRACE_BUILDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Async static BLAS compaction (`VICTORY_VK_RT_COMPACT`, default on; `=0` off):
/// static BLASes are built with `ALLOW_COMPACTION`, queried for compacted size
/// after build completion, and asynchronously copied via `COMPACT` into smaller
/// `AccelSlabPool` slots (~45–55% BLAS VRAM reduction + higher RT L2 hit rate).
pub fn compact_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_RT_COMPACT").map_or(true, |v| v != "0"))
}

/// `VICTORY_VK_RT_ASYNC` (opt-in `=1` / `on`; default OFF until cross-list
/// async overlap lands): offload `vkrt` BLAS refits and TLAS builds onto the
/// async compute queue `(2,0)` when `VICTORY_VK_QUEUE_MODE=async_compute`.
/// Live A/B (#3295/#3296, #3311/#3313) proved intra-list offload adds
/// +0.8..1.0 ms `queued_not_exec` bubble because GTA 6 puts RT builds in
/// dedicated lists with zero trailing graphics work.
pub fn async_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("VICTORY_VK_RT_ASYNC").as_deref(),
            Ok("1" | "on" | "true")
        )
    })
}

/// `VICTORY_VK_RT_ASYNC_CROSS_LIST` (default OFF; `=1` / `on` / `true` to
/// enable): offload `vkrt` BLAS refits and TLAS builds onto async compute
/// `(2,0)` without forcing a wait at the end of the recording list. Live A/B
/// (`#3327` vs `#3328`) showed `rt_xlist_offloaded=0` while adding `+1.0 ms`
/// `queued_not_exec` and `+5,736` jobs/10s.
pub fn cross_list_async_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_cross_list_async(
            std::env::var("VICTORY_VK_RT_ASYNC_CROSS_LIST")
                .ok()
                .as_deref(),
        )
    })
}

fn parse_cross_list_async(val: Option<&str>) -> bool {
    matches!(val, Some("1" | "on" | "true"))
}

/// The flags of a non-refitted BLAS built now (see [`set_static_fast_trace`]).
fn blas_static_flags() -> vk::BuildAccelerationStructureFlagsKHR {
    let base = if STATIC_FAST_TRACE.load(std::sync::atomic::Ordering::Relaxed) {
        BLAS_STATIC_TRACE_FLAGS
    } else {
        BLAS_STATIC_FLAGS
    };
    if compact_on() {
        base | vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION
    } else {
        base
    }
}

/// Counts `n` static BLAS builds made with `flags`.
fn count_static(flags: vk::BuildAccelerationStructureFlagsKHR, n: usize) {
    if flags.contains(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE) {
        STATIC_TRACE_BUILDS.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
    }
}
/// Build flags of a BLAS the title refits ([`BlasJob::updatable`]): the
/// static ones plus `ALLOW_UPDATE`.
const BLAS_UPDATABLE_FLAGS: vk::BuildAccelerationStructureFlagsKHR =
    vk::BuildAccelerationStructureFlagsKHR::from_raw(
        vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD.as_raw()
            | vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE.as_raw(),
    );
/// Per-frame rebuilt TLASes always use `PREFER_FAST_BUILD`.
const TLAS_FLAGS: vk::BuildAccelerationStructureFlagsKHR =
    vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD;

/// Whether the device can build and query acceleration structures (the
/// extensions are on and the card has the features); `false` on a card
/// without them, where nothing here is called.
pub fn supported(dev: &Device) -> bool {
    dev.accel.is_some()
        && dev.feats.accel.acceleration_structure != 0
        && dev.feats.ray_query.ray_query != 0
}

fn accel_fns(dev: &Device) -> Result<&ash::khr::acceleration_structure::Device> {
    match &dev.accel {
        Some(a) if dev.feats.accel.acceleration_structure != 0 => Ok(a),
        _ => Err(Error::Unsupported("VK_KHR_acceleration_structure")),
    }
}

// ---------------------------------------------------------------------------
// Scratch

/// Start of an `align`ed `size`-byte block at or after offset `off` of a
/// chunk at `base` of `cap` bytes, and the offset after it.
fn bump(base: u64, cap: u64, off: u64, size: u64, align: u64) -> Option<(u64, u64)> {
    let start = (base + off).checked_next_multiple_of(align)? - base;
    let end = start.checked_add(size)?;
    (end <= cap).then_some((start, end))
}

/// Scratch chunk counters since the process began (every [`BuildScratch`],
/// with or without a [`ScratchStock`]): `[chunks allocated, bytes
/// allocated, chunks freed, bytes freed, chunks taken from a stock, bytes
/// taken from a stock, stock misses with chunks kept but none big enough,
/// stock misses with none kept]`. An allocation is a `vkAllocateMemory`, a
/// free a `vkFreeMemory`.
pub static CHUNK_STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const CH_ALLOC: usize = 0;
const CH_ALLOC_B: usize = 1;
const CH_FREE: usize = 2;
const CH_FREE_B: usize = 3;
const CH_REUSE: usize = 4;
const CH_REUSE_B: usize = 5;
const CH_MISS_FIT: usize = 6;
const CH_MISS_EMPTY: usize = 7;

/// The size of a new chunk for a block of `need` bytes (vk-tic-rt-alloc-opt):
/// at least `min_chunk`, rounded up to a power of two (past 32 MiB, to a
/// multiple of 8 MiB). Run 1882 kept ~120 instance chunks of exactly 256 KiB.
/// A ~300 KiB TLAS stage missed every one of them, so a chunk of its exact
/// size was made. Back in the stock, that chunk was the largest one over the
/// cap, so it was freed: ~10 allocations and frees a second. With a few size
/// classes, a kept chunk fits the next block of the same class. Later builds
/// in the same recording fill the room left over (the pools bump-allocate).
fn chunk_bytes(need: u64, min_chunk: u64) -> u64 {
    const BIG: u64 = 32 << 20;
    const STEP: u64 = 8 << 20;
    let n = need.max(min_chunk).max(1);
    if n <= BIG {
        n.next_power_of_two()
    } else {
        n.checked_next_multiple_of(STEP).unwrap_or(n)
    }
}

/// A stock's list of one kind: items of a size, each stamped with when it
/// was given back. Taking picks the smallest that fits. Over the cap, the
/// least recently given back goes first, so the size classes the builds use
/// stay and stale ones leave. (It used to shed the largest first, which was
/// the chunk that had just missed.) Generic so it is tested without a card.
struct Kept<T> {
    items: Vec<(T, u64, u64)>,
    seq: u64,
}

impl<T> Kept<T> {
    const fn new() -> Kept<T> {
        Kept {
            items: Vec::new(),
            seq: 0,
        }
    }

    /// The smallest kept item of at least `need` bytes. Counts a miss as
    /// [`CH_MISS_FIT`] or [`CH_MISS_EMPTY`].
    fn take(&mut self, need: u64) -> Option<(T, u64)> {
        let Some(i) = smallest_fit(self.items.iter().map(|c| c.1), need) else {
            let k = if self.items.is_empty() {
                CH_MISS_EMPTY
            } else {
                CH_MISS_FIT
            };
            CHUNK_STATS[k].fetch_add(1, Ordering::Relaxed);
            return None;
        };
        let (t, size, _) = self.items.swap_remove(i);
        Some((t, size))
    }

    /// Keeps `items` (`(item, size)`), returning those to free while over
    /// `cap` bytes: the least recently given back first.
    fn give(&mut self, items: impl IntoIterator<Item = (T, u64)>, cap: u64) -> Vec<T> {
        for (t, size) in items {
            self.seq += 1;
            self.items.push((t, size, self.seq));
        }
        let mut held: u64 = self.items.iter().map(|c| c.1).sum();
        let mut over = Vec::new();
        while held > cap {
            let Some(i) = oldest(self.items.iter().map(|c| c.2)) else {
                break;
            };
            let (t, size, _) = self.items.swap_remove(i);
            held -= size;
            over.push(t);
        }
        over
    }

    fn bytes(&self) -> u64 {
        self.items.iter().map(|c| c.1).sum()
    }

    fn len(&self) -> usize {
        self.items.len()
    }

    fn drain(&mut self) -> impl Iterator<Item = T> + '_ {
        self.items.drain(..).map(|c| c.0)
    }
}

/// Which pool of a [`BuildScratch`] a chunk belongs to (the index into a
/// [`ScratchStock`]'s lists).
const K_SCRATCH: usize = 0;
const K_INSTANCES: usize = 1;
/// Wave 16A: build input only the card touches (`BuildScratch::stage_device`).
const K_DEVICE: usize = 2;
/// Wave 16A: build input the host writes and the card reads, in card memory
/// the host maps (`BuildScratch::stage_bar`).
const K_BAR: usize = 3;
/// The kinds a [`ScratchStock`] keeps.
const KINDS: usize = 4;

/// Wave 16A: card memory the host maps (`BuildScratch::stage_bar`,
/// `decoded::DecodeArena::in_bar`).
pub const BAR_FLAGS: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
    vk::MemoryPropertyFlags::DEVICE_LOCAL.as_raw()
        | vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw()
        | vk::MemoryPropertyFlags::HOST_COHERENT.as_raw(),
);

/// Wave 16A: whether the card has [`BAR_FLAGS`] memory in a heap of at least
/// 1 GiB (resizable BAR on; the small 256 MiB window without it is left to
/// the driver). Read once. Without it [`BuildScratch::stage_bar`] and the
/// BAR decode arena fall back to host staging; asking a memory type the card
/// lacks of `Device::buffer` would fail at every call.
pub fn bar_usable(dev: &Device) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let Some(ty) = dev.memory_type(u32::MAX, BAR_FLAGS) else {
            return false;
        };
        let heap = dev.mem.memory_types[ty as usize].heap_index as usize;
        dev.mem.memory_heaps[heap].size >= 1 << 30
    })
}

fn free_chunk(dev: &Device, c: &Buf) {
    CHUNK_STATS[CH_FREE].fetch_add(1, Ordering::Relaxed);
    CHUNK_STATS[CH_FREE_B].fetch_add(c.size, Ordering::Relaxed);
    dev.free(c);
}

/// Chunks of finished [`BuildScratch`]es kept for the next ones: a chunk a
/// scratch made [`with_stock`](BuildScratch::with_stock) needs comes from
/// here before a new allocation, and [`BuildScratch::recycle`] gives them
/// back. Without it every recording with structure builds allocated its
/// scratch (`vkAllocateMemory`, made resident at the next submit) and freed
/// it at its end (`vkFreeMemory`, on the title thread that reset the list).
/// Holds at most `cap` bytes of each kind; the least recently given back
/// chunks go first ([`Kept`]).
pub struct ScratchStock {
    inner: Mutex<[Kept<Buf>; KINDS]>,
    cap: [u64; KINDS],
    /// The card's `minAccelerationStructureScratchOffsetAlignment` (at least
    /// 256), read once.
    align: u64,
}

impl ScratchStock {
    /// A stock keeping at most `scratch_cap` bytes of builder scratch and
    /// `instances_cap` bytes of host-visible staging (and as much again of
    /// each of Wave 16A's card-memory input pools, capped at 16 MiB each on
    /// `mid_vram()` cards).
    pub fn new(dev: &Device, scratch_cap: u64, instances_cap: u64) -> ScratchStock {
        let card_in_cap = if crate::mem::mid_vram() {
            instances_cap.min(16 << 20)
        } else {
            instances_cap
        };
        ScratchStock {
            inner: Mutex::new([Kept::new(), Kept::new(), Kept::new(), Kept::new()]),
            cap: [scratch_cap, instances_cap, card_in_cap, card_in_cap],
            align: scratch_align(dev),
        }
    }

    /// The smallest kept chunk of `kind` of at least `need` bytes.
    fn take(&self, kind: usize, need: u64) -> Option<Buf> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let (c, size) = g[kind].take(need)?;
        CHUNK_STATS[CH_REUSE].fetch_add(1, Ordering::Relaxed);
        CHUNK_STATS[CH_REUSE_B].fetch_add(size, Ordering::Relaxed);
        Some(c)
    }

    /// Keeps `chunks` of `kind` (the card is done with them), freeing the
    /// least recently given back while over the cap.
    fn give(&self, dev: &Device, kind: usize, chunks: Vec<Buf>) {
        if chunks.is_empty() {
            return;
        }
        let over = {
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            g[kind].give(
                chunks.into_iter().map(|c| {
                    let s = c.size;
                    (c, s)
                }),
                self.cap[kind],
            )
        };
        // Freed outside the lock (`vkFreeMemory` can take a while).
        for c in &over {
            free_chunk(dev, c);
        }
    }

    /// Bytes kept (card memory: scratch and Wave 16A's input pools; host
    /// staging) and the chunk count.
    pub fn held(&self) -> (u64, u64, usize) {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        (
            g[K_SCRATCH].bytes() + g[K_DEVICE].bytes() + g[K_BAR].bytes(),
            g[K_INSTANCES].bytes(),
            g.iter().map(Kept::len).sum(),
        )
    }

    /// Frees every kept chunk. Only after the card is done with them (they
    /// are kept only once it is).
    pub fn destroy(&self, dev: &Device) {
        let all: Vec<Buf> = {
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let mut v: Vec<Buf> = Vec::new();
            for k in g.iter_mut() {
                v.extend(k.drain());
            }
            v
        };
        for c in &all {
            free_chunk(dev, c);
        }
    }
}

impl Drop for ScratchStock {
    fn drop(&mut self) {
        let g = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        let n: usize = g.iter().map(Kept::len).sum();
        if n > 0 {
            eprintln!("victory-vk: rt::ScratchStock dropped holding {n} chunks (call destroy)");
        }
    }
}

/// The index of the smallest of `sizes` that is at least `need`.
fn smallest_fit(sizes: impl Iterator<Item = u64>, need: u64) -> Option<usize> {
    sizes
        .enumerate()
        .filter(|&(_, s)| s >= need)
        .min_by_key(|&(_, s)| s)
        .map(|(i, _)| i)
}

/// The index of the smallest of `stamps` (the least recently given back).
fn oldest(stamps: impl Iterator<Item = u64>) -> Option<usize> {
    stamps.enumerate().min_by_key(|&(_, s)| s).map(|(i, _)| i)
}

fn scratch_align(dev: &Device) -> u64 {
    let mut props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
    // SAFETY: plain property query on our physical device.
    unsafe {
        dev.instance
            .get_physical_device_properties2(dev.pdev, &mut p2)
    };
    u64::from(props.min_acceleration_structure_scratch_offset_alignment).max(256)
}

/// A bump allocator over a list of buffers: each build takes its own block,
/// so builds recorded into one command buffer never share scratch.
struct Pool {
    usage: vk::BufferUsageFlags,
    want: vk::MemoryPropertyFlags,
    min_chunk: u64,
    chunks: Vec<Buf>,
    /// The chunk being filled and the offset in it.
    at: usize,
    off: u64,
}

impl Pool {
    fn new(usage: vk::BufferUsageFlags, want: vk::MemoryPropertyFlags, min_chunk: u64) -> Pool {
        Pool {
            usage,
            want,
            min_chunk,
            chunks: Vec::new(),
            at: 0,
            off: 0,
        }
    }

    /// `size` bytes at an address multiple of `align`, and their host
    /// mapping (null when the memory is not host visible). A new chunk comes
    /// from `stock` (its list `kind`) when it has one big enough.
    fn alloc(
        &mut self,
        dev: &Device,
        size: u64,
        align: u64,
        stock: Option<(&ScratchStock, usize)>,
    ) -> Result<(vk::DeviceAddress, *mut u8)> {
        self.alloc_in(dev, size, align, stock)
            .map(|(_, _, at, mapped)| (at, mapped))
    }

    /// [`Self::alloc`], and the chunk's buffer and the block's offset in it.
    fn alloc_in(
        &mut self,
        dev: &Device,
        size: u64,
        align: u64,
        stock: Option<(&ScratchStock, usize)>,
    ) -> Result<(vk::Buffer, u64, vk::DeviceAddress, *mut u8)> {
        let size = size.max(1);
        loop {
            let Some(c) = self.chunks.get(self.at) else {
                // A kept chunk of `size + align` bytes always fits the block.
                let kept = stock.and_then(|(s, kind)| s.take(kind, size + align));
                let b = match kept {
                    Some(b) => b,
                    None => {
                        // Size classes only for a stock's chunks (a plain
                        // scratch keeps what it made, at its exact size).
                        let cap = if stock.is_some() {
                            chunk_bytes(size + align, self.min_chunk)
                        } else {
                            (size + align).max(self.min_chunk)
                        };
                        // For host-coherent pools (e.g. `BuildScratch::instances`,
                        // read back by `harvest_liveness` / `remap_stats` on the
                        // watcher thread), prefer `HOST_CACHED` to avoid uncached
                        // WC read stalls (uProf IPC 0.036), falling back if absent.
                        let b = if self.want.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
                            && !self.want.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                            && !self.want.contains(vk::MemoryPropertyFlags::HOST_CACHED)
                        {
                            dev.buffer(
                                cap,
                                self.usage,
                                self.want | vk::MemoryPropertyFlags::HOST_CACHED,
                            )
                            .or_else(|_| dev.buffer(cap, self.usage, self.want))
                            .map_err(Error::Other)?
                        } else {
                            dev.buffer(cap, self.usage, self.want)
                                .map_err(Error::Other)?
                        };
                        CHUNK_STATS[CH_ALLOC].fetch_add(1, Ordering::Relaxed);
                        CHUNK_STATS[CH_ALLOC_B].fetch_add(b.size, Ordering::Relaxed);
                        b
                    }
                };
                self.chunks.push(b);
                self.off = 0;
                continue;
            };
            if let Some((start, end)) = bump(c.address, c.size, self.off, size, align) {
                self.off = end;
                let mapped = if c.mapped.is_null() {
                    std::ptr::null_mut()
                } else {
                    // SAFETY: inside the chunk's mapping (`start + size <= cap`).
                    unsafe { c.mapped.add(start as usize) }
                };
                return Ok((c.buffer, start, c.address + start, mapped));
            }
            self.at += 1;
            self.off = 0;
        }
    }

    fn reset(&mut self) {
        self.at = 0;
        self.off = 0;
    }

    fn bytes(&self) -> u64 {
        self.chunks.iter().map(|c| c.size).sum()
    }

    fn destroy(&mut self, dev: &Device) {
        for c in self.chunks.drain(..) {
            free_chunk(dev, &c);
        }
        self.reset();
    }

    /// Every chunk, leaving the pool empty.
    fn take_chunks(&mut self) -> Vec<Buf> {
        self.reset();
        std::mem::take(&mut self.chunks)
    }
}

/// Memory the builds of one command buffer need while it runs: scratch for
/// the builder and the TLAS instance records it reads. One per recording
/// (or per frame in flight); the caller resets it after the command buffer's
/// completion.
pub struct BuildScratch {
    /// The card's `minAccelerationStructureScratchOffsetAlignment` (at least 256).
    align: u64,
    scratch: Pool,
    instances: Pool,
    /// Wave 16A: build input only the card writes and reads (a TLAS's
    /// remapped instance records), in card memory ([`Self::stage_device`]).
    device: Pool,
    /// Wave 16A: build input the host writes and the card reads, in card
    /// memory the host maps write-combined ([`Self::stage_bar`]).
    bar: Pool,
    /// Where new chunks come from first and [`recycle`](Self::recycle) puts
    /// them back.
    stock: Option<Arc<ScratchStock>>,
}

/// Wave 16A: blocks handed out by [`BuildScratch::stage_device`] and
/// [`BuildScratch::stage_bar`] since the process began, and the times either
/// fell back to host staging (no such memory, or none left).
pub static INPUT_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

impl BuildScratch {
    /// Allocates nothing yet; chunks come with the first builds and stay.
    pub fn new(dev: &Device) -> BuildScratch {
        Self::make(scratch_align(dev), None)
    }

    /// Like [`new`](Self::new), but chunks come from `stock` first and go
    /// back to it at [`recycle`](Self::recycle).
    pub fn with_stock(stock: Arc<ScratchStock>) -> BuildScratch {
        Self::make(stock.align, Some(stock))
    }

    fn make(align: u64, stock: Option<Arc<ScratchStock>>) -> BuildScratch {
        BuildScratch {
            align,
            stock,
            scratch: Pool::new(
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                2 << 20,
            ),
            // `STORAGE_BUFFER` too: step 5b's remap pass writes the remapped
            // instance records here and reads its table from here
            // ([`BuildScratch::stage`]). `TRANSFER_DST` lets
            // `vkCmdCopyQueryPoolResults` write compacted BLAS sizes directly
            // into this host-cached scratch pool for zero-stall readback.
            instances: Pool::new(
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                    | vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                256 << 10,
            ),
            device: Pool::new(
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                    | vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                256 << 10,
            ),
            bar: Pool::new(
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                    | vk::BufferUsageFlags::STORAGE_BUFFER,
                BAR_FLAGS,
                256 << 10,
            ),
        }
    }

    /// Wave 16A: a block of `size` bytes like [`Self::stage`]'s, but in card
    /// memory with no host mapping, for build input only the card writes and
    /// reads (a TLAS's remapped instance records: the remap pass writes them,
    /// the builder reads them, neither across the bus). Falls back to
    /// [`Self::stage`] when no such block can be had.
    pub fn stage_device(
        &mut self,
        dev: &Device,
        size: u64,
        align: u64,
    ) -> Result<vk::DeviceAddress> {
        Ok(self.stage_device_in(dev, size, align)?.2)
    }

    /// [`Self::stage_device`], and the block's buffer and offset in it (the
    /// tests fill it by a copy).
    fn stage_device_in(
        &mut self,
        dev: &Device,
        size: u64,
        align: u64,
    ) -> Result<(vk::Buffer, u64, vk::DeviceAddress)> {
        let stock = self.stock.as_deref().map(|s| (s, K_DEVICE));
        match self.device.alloc_in(dev, size, align.max(16), stock) {
            Ok((buf, off, at, _)) => {
                INPUT_STATS[0].fetch_add(1, Ordering::Relaxed);
                Ok((buf, off, at))
            }
            Err(_) => {
                INPUT_STATS[2].fetch_add(1, Ordering::Relaxed);
                let (at, _) = self.stage(dev, size, align)?;
                Ok((vk::Buffer::null(), 0, at))
            }
        }
    }

    /// Wave 16A: a block of `size` bytes like [`Self::stage`]'s (mapped,
    /// coherent), but in card memory the host maps (resizable BAR): the host
    /// writes it once, in order, and never reads it; the card reads (and may
    /// write) it at its own memory's speed. Falls back to [`Self::stage`]
    /// when the card has no such memory or none is left. Not for blocks the
    /// host reads back (write-combined: very slow host reads).
    pub fn stage_bar(
        &mut self,
        dev: &Device,
        size: u64,
        align: u64,
    ) -> Result<(vk::DeviceAddress, *mut u8)> {
        if !bar_usable(dev) {
            INPUT_STATS[2].fetch_add(1, Ordering::Relaxed);
            return self.stage(dev, size, align);
        }
        let stock = self.stock.as_deref().map(|s| (s, K_BAR));
        match self.bar.alloc(dev, size, align.max(16), stock) {
            Ok((at, mapped)) if !mapped.is_null() => {
                INPUT_STATS[1].fetch_add(1, Ordering::Relaxed);
                Ok((at, mapped))
            }
            _ => {
                INPUT_STATS[2].fetch_add(1, Ordering::Relaxed);
                self.stage(dev, size, align)
            }
        }
    }

    /// A block of `size` bytes at a device address multiple of `align`, in
    /// host-visible coherent memory the card reads (and the remap pass
    /// writes) until this scratch is [`reset`](BuildScratch::reset): the
    /// remap table and the remapped instance records of one TLAS build. The
    /// mapping is where the host writes its half. Each call is a block of its
    /// own, so builds recorded into one command buffer never share one.
    pub fn stage(
        &mut self,
        dev: &Device,
        size: u64,
        align: u64,
    ) -> Result<(vk::DeviceAddress, *mut u8)> {
        let stock = self.stock.as_deref().map(|s| (s, K_INSTANCES));
        self.instances.alloc(dev, size, align.max(16), stock)
    }

    /// Every block is free again. Only after the command buffers that used
    /// them have completed.
    pub fn reset(&mut self) {
        self.scratch.reset();
        self.instances.reset();
        self.device.reset();
        self.bar.reset();
    }

    /// Bytes held (card memory: scratch and Wave 16A's input pools; host
    /// staging).
    pub fn bytes(&self) -> (u64, u64) {
        (
            self.scratch.bytes() + self.device.bytes() + self.bar.bytes(),
            self.instances.bytes(),
        )
    }

    /// Frees every chunk. Only after the card is done with them.
    pub fn destroy(mut self, dev: &Device) {
        self.scratch.destroy(dev);
        self.instances.destroy(dev);
        self.device.destroy(dev);
        self.bar.destroy(dev);
    }

    /// Whether it was made [`with_stock`](Self::with_stock).
    pub fn stocked(&self) -> bool {
        self.stock.is_some()
    }

    /// Gives every chunk to the stock it was made with (which frees what is
    /// over its cap), or frees them without one. Only after the card is done
    /// with them.
    pub fn recycle(mut self, dev: &Device) {
        match self.stock.take() {
            Some(s) => {
                s.give(dev, K_SCRATCH, self.scratch.take_chunks());
                s.give(dev, K_INSTANCES, self.instances.take_chunks());
                s.give(dev, K_DEVICE, self.device.take_chunks());
                s.give(dev, K_BAR, self.bar.take_chunks());
            }
            None => self.destroy(dev),
        }
    }

    fn scratch(&mut self, dev: &Device, size: u64) -> Result<vk::DeviceAddress> {
        let stock = self.stock.as_deref().map(|s| (s, K_SCRATCH));
        Ok(self.scratch.alloc(dev, size, self.align, stock)?.0)
    }
}

impl Drop for BuildScratch {
    fn drop(&mut self) {
        if !self.scratch.chunks.is_empty()
            || !self.instances.chunks.is_empty()
            || !self.device.chunks.is_empty()
            || !self.bar.chunks.is_empty()
        {
            eprintln!(
                "victory-vk: rt::BuildScratch dropped holding {:?} bytes (call destroy)",
                self.bytes()
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Storage and recording

/// `VkAccelerationStructureCreateInfoKHR::offset` must be a multiple of 256.
const ACCEL_OFFSET_ALIGN: u64 = 256;
/// Size of each shared `DEVICE_LOCAL` slab buffer for sub-allocated BLAS/TLAS
/// storage. Keeping ~30-100 slabs instead of ~10,000 individual `VkDeviceMemory`
/// allocations eliminates WDDM per-submit residency-list overhead in
/// `vkQueueSubmit2` (-12 to -18 ms/f in BLAS-heavy scenes like `house`).
/// Small BLASes (`<= ACCEL_SMALL_CLASS_MAX`) use 8 MiB slabs so permanent small
/// meshes do not pin 16 MiB slabs of streamed building BLASes alive.
const ACCEL_SMALL_CLASS_MAX: u64 = 256 << 10;
const ACCEL_SMALL_SLAB_BYTES: u64 = 8 << 20;
const ACCEL_SLAB_BYTES: u64 = 16 << 20;
const ACCEL_SMALL_SLAB_BYTES_TIGHT: u64 = 4 << 20;
const ACCEL_SLAB_BYTES_TIGHT: u64 = 8 << 20;
/// Allocations larger than this use a dedicated `dev.buffer(...)`.
const ACCEL_SLAB_MAX_ALLOC: u64 = 8 << 20;

fn accel_slab_class(aligned: u64) -> (u8, u64) {
    // Smaller slabs strand less: at 8 and 16 MiB half of what the slabs held
    // was free (12-25: 376 MB for 189 live).
    let small = crate::mem::by_vram(true, true, false);
    if aligned <= ACCEL_SMALL_CLASS_MAX {
        (
            0,
            if small {
                ACCEL_SMALL_SLAB_BYTES_TIGHT
            } else {
                ACCEL_SMALL_SLAB_BYTES
            },
        )
    } else {
        (
            1,
            if small {
                ACCEL_SLAB_BYTES_TIGHT
            } else {
                ACCEL_SLAB_BYTES
            },
        )
    }
}

fn accel_slab_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_RT_SLAB")
            .ok()
            .is_none_or(|v| v.trim() != "0")
    })
}

struct AccelFreeList {
    /// Sorted, non-overlapping `(offset, len)` free ranges.
    free: Vec<(u64, u64)>,
    live: usize,
    used: u64,
    max_free: u64,
}

impl AccelFreeList {
    fn new(cap: u64) -> Self {
        Self {
            free: vec![(0, cap)],
            live: 0,
            used: 0,
            max_free: cap,
        }
    }

    fn refresh_max_free(&mut self) {
        self.max_free = self.free.iter().map(|&(_, l)| l).max().unwrap_or(0);
    }

    fn alloc(&mut self, len: u64) -> Option<u64> {
        if self.max_free < len {
            return None;
        }
        for i in 0..self.free.len() {
            let (off, flen) = self.free[i];
            if flen >= len {
                if flen == len {
                    self.free.remove(i);
                } else {
                    self.free[i] = (off + len, flen - len);
                }
                self.live += 1;
                self.used += len;
                if flen == self.max_free {
                    self.refresh_max_free();
                }
                return Some(off);
            }
        }
        None
    }

    fn free(&mut self, off: u64, len: u64) {
        debug_assert!(self.live > 0);
        self.live -= 1;
        self.used = self.used.saturating_sub(len);
        let idx = self.free.partition_point(|&(o, _)| o < off);
        self.free.insert(idx, (off, len));
        let mut merged_len = len;
        // Coalesce with next range if adjacent.
        if idx + 1 < self.free.len() {
            let (o0, l0) = self.free[idx];
            let (o1, l1) = self.free[idx + 1];
            if o0 + l0 == o1 {
                merged_len = l0 + l1;
                self.free[idx] = (o0, merged_len);
                self.free.remove(idx + 1);
            }
        }
        // Coalesce with previous range if adjacent.
        if idx > 0 {
            let (o0, l0) = self.free[idx - 1];
            let (o1, l1) = self.free[idx];
            if o0 + l0 == o1 {
                merged_len = l0 + l1;
                self.free[idx - 1] = (o0, merged_len);
                self.free.remove(idx);
            }
        }
        if merged_len > self.max_free {
            self.max_free = merged_len;
        }
    }
}

struct AccelSlab {
    id: u64,
    /// The size class ([`accel_slab_class`]), `+ FIXED_CLASS` for the slabs
    /// of structures the defrag seldom or never moves ([`Mobility`]).
    class: u8,
    /// A defrag pass is emptying it: new structures go elsewhere while other
    /// slabs have room. Counts down by one a pass ([`slabs_mark`]).
    draining: u8,
    /// A defrag pass found no room for one of its structures: no victim for
    /// this many passes.
    skip: u8,
    buf: Buf,
    list: AccelFreeList,
}

#[derive(Default)]
struct AccelSlabPool {
    next_id: u64,
    by_dev: HashMap<u64, Vec<AccelSlab>>,
}

impl AccelSlabPool {
    fn alloc(
        &mut self,
        dev: &Device,
        size: u64,
        mobility: Mobility,
    ) -> Result<(vk::Buffer, u64, AccelStore)> {
        let aligned = size.max(1).next_multiple_of(ACCEL_OFFSET_ALIGN);
        let (class, slab_bytes) = accel_slab_class(aligned);
        let class = class + mobility.class_offset();
        let dev_key = dev.device.handle().as_raw();
        let slabs = self.by_dev.entry(dev_key).or_default();
        // Fullest-fit within the matching size class so sparser slabs drain
        // completely and return their VRAM to WDDM. A slab the defrag is
        // emptying comes last, but before a new slab.
        let mut best: Option<(usize, (bool, u64))> = None;
        for (idx, s) in slabs.iter().enumerate() {
            if s.class == class && s.list.max_free >= aligned {
                let rank = (s.draining == 0, s.list.used);
                if best.is_none_or(|(_, u)| rank > u) {
                    best = Some((idx, rank));
                }
            }
        }
        if let Some((idx, _)) = best {
            let s = &mut slabs[idx];
            if let Some(offset) = s.list.alloc(aligned) {
                return Ok((
                    s.buf.buffer,
                    offset,
                    AccelStore::Slab {
                        dev_key,
                        slab_id: s.id,
                        offset,
                        len: aligned,
                    },
                ));
            }
        }
        let buf = dev
            .buffer(
                slab_bytes,
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .map_err(Error::Other)?;
        self.next_id += 1;
        let slab_id = self.next_id;
        let mut list = AccelFreeList::new(slab_bytes);
        let offset = list
            .alloc(aligned)
            .expect("aligned <= ACCEL_SLAB_MAX_ALLOC < slab_bytes");
        let handle = buf.buffer;
        slabs.push(AccelSlab {
            id: slab_id,
            class,
            draining: 0,
            skip: 0,
            buf,
            list,
        });
        Ok((
            handle,
            offset,
            AccelStore::Slab {
                dev_key,
                slab_id,
                offset,
                len: aligned,
            },
        ))
    }

    fn free(&mut self, dev: &Device, dev_key: u64, slab_id: u64, offset: u64, len: u64) {
        let Some(slabs) = self.by_dev.get_mut(&dev_key) else {
            return;
        };
        if let Some(s) = slabs.iter_mut().find(|s| s.id == slab_id) {
            s.list.free(offset, len);
        }
        let total_live: usize = slabs.iter().map(|s| s.list.live).sum();
        if total_live == 0 {
            // Free every slab when nothing is live (keeps tests/teardown VVL-clean).
            for s in slabs.drain(..) {
                dev.free(&s.buf);
            }
            self.by_dev.remove(&dev_key);
            return;
        }
        // Keep at most 1 empty slab per size class as hysteresis to avoid
        // alloc/free thrash at slab boundaries; free any extra empty slabs.
        Self::free_empty(dev, slabs, 1);
    }

    /// Frees the empty slabs of each class past the first `keep`.
    fn free_empty(dev: &Device, slabs: &mut Vec<AccelSlab>, keep: usize) {
        let mut empty_seen = [0usize; 4];
        let mut i = 0;
        while i < slabs.len() {
            if slabs[i].list.live == 0 {
                let c = (slabs[i].class as usize).min(3);
                empty_seen[c] += 1;
                if empty_seen[c] > keep {
                    let s = slabs.swap_remove(i);
                    dev.free(&s.buf);
                    continue;
                }
            }
            i += 1;
        }
    }
}

fn accel_slab_pool() -> &'static Mutex<AccelSlabPool> {
    static POOL: OnceLock<Mutex<AccelSlabPool>> = OnceLock::new();
    POOL.get_or_init(|| Mutex::new(AccelSlabPool::default()))
}

fn free_store(dev: &Device, store: AccelStore) {
    match store {
        AccelStore::Dedicated(b) => dev.free(&b),
        AccelStore::Slab {
            dev_key,
            slab_id,
            offset,
            len,
        } => {
            accel_slab_pool()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .free(dev, dev_key, slab_id, offset, len);
        }
    }
}

/// The structure of `ty` and `size` on storage already taken (`buffer` at
/// `offset`, held by `store`); the storage goes back on a failure.
fn create_on(
    dev: &Device,
    f: &ash::khr::acceleration_structure::Device,
    ty: vk::AccelerationStructureTypeKHR,
    size: u64,
    (buffer, offset, store): (vk::Buffer, u64, AccelStore),
) -> Result<Accel> {
    let ci = vk::AccelerationStructureCreateInfoKHR::default()
        .buffer(buffer)
        .offset(offset)
        .size(size)
        .ty(ty);
    // SAFETY: valid create info on our buffer.
    let handle = match unsafe { f.create_acceleration_structure(&ci, None) } {
        Ok(h) => h,
        Err(r) => {
            free_store(dev, store);
            return Err(Error::vk("vkCreateAccelerationStructureKHR", r));
        }
    };
    // SAFETY: ours.
    let address = unsafe {
        f.get_acceleration_structure_device_address(
            &vk::AccelerationStructureDeviceAddressInfoKHR::default()
                .acceleration_structure(handle),
        )
    };
    Ok(Accel {
        handle,
        address,
        ty,
        size,
        store,
    })
}

fn create(
    dev: &Device,
    f: &ash::khr::acceleration_structure::Device,
    ty: vk::AccelerationStructureTypeKHR,
    size: u64,
    mobility: Mobility,
) -> Result<Accel> {
    #[cfg(test)]
    if refused(size) {
        return Err(Error::Exhausted("card memory (a test's refusal)"));
    }
    let (buffer, offset, store) = if accel_slab_enabled() && size <= ACCEL_SLAB_MAX_ALLOC {
        accel_slab_pool()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .alloc(dev, size, mobility)?
    } else {
        let b = dev
            .buffer(
                size,
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .map_err(Error::Other)?;
        let handle = b.buffer;
        (handle, 0, AccelStore::Dedicated(b))
    };
    create_on(dev, f, ty, size, (buffer, offset, store))
}

/// Frees the structure and its storage. The card must be past its last use
/// (queue it on `submit::Retire`).
pub fn destroy(dev: &Device, a: Accel) {
    if let Some(f) = &dev.accel {
        // SAFETY: ours, no longer in use (the caller's contract).
        unsafe { f.destroy_acceleration_structure(a.handle, None) };
    }
    free_store(dev, a.store);
}

/// `VICTORY_VK_RT_BARRIER_NARROW` (default on; `=0` legacy `ALL_COMMANDS`
/// barriers and mid-op `compact_size_queries`): narrows RT build / compact /
/// slot-refresh barriers from `ALL_COMMANDS` to the exact AS + shader stages
/// that consume them, and defers `record_compact_size_queries` until after
/// the TLAS remap + build.
pub fn barrier_narrow() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_RT_BARRIER_NARROW").map_or(true, |v| v != "0"))
}

/// Makes builds and refits before it visible to later builds and to ray
/// queries after it (any stage when `VICTORY_VK_RT_BARRIER_NARROW=0`, or AS
/// build + compute + all graphics shader stages when on).
pub fn barrier(dev: &Device, cb: vk::CommandBuffer) {
    let dep = if barrier_narrow() {
        BUILD_BARRIER_NARROW
    } else {
        BUILD_BARRIER
    };
    record_dep(dev, cb, dep);
}

/// A memory dependency: (source stages, source accesses, destination
/// stages, destination accesses).
pub type Dep = (
    vk::PipelineStageFlags2,
    vk::AccessFlags2,
    vk::PipelineStageFlags2,
    vk::AccessFlags2,
);

/// [`barrier`]'s dependency (legacy `ALL_COMMANDS` mask).
pub const BUILD_BARRIER: Dep = (
    vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
    vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
    vk::PipelineStageFlags2::from_raw(
        vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR.as_raw()
            | vk::PipelineStageFlags2::ALL_COMMANDS.as_raw(),
    ),
    vk::AccessFlags2::from_raw(
        vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR.as_raw()
            | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR.as_raw(),
    ),
);

/// [`barrier`]'s narrowed dependency (`VICTORY_VK_RT_BARRIER_NARROW`): covers
/// later AS builds/refits/copies and all compute + graphics shader stages
/// (ray queries) without stalling transfers, copies, or unrelated stages.
pub const BUILD_BARRIER_NARROW: Dep = (
    vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
    vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
    vk::PipelineStageFlags2::from_raw(
        vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR.as_raw()
            | vk::PipelineStageFlags2::COMPUTE_SHADER.as_raw()
            | vk::PipelineStageFlags2::ALL_GRAPHICS.as_raw(),
    ),
    vk::AccessFlags2::from_raw(
        vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR.as_raw()
            | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR.as_raw(),
    ),
);

/// Wave 36 (W36-1): [`BUILD_BARRIER`] and the remap pass's barrier
/// (`remap::REMAP_BARRIER`) as one: the BLAS builds and the TLAS remap
/// dispatches recorded since the last barrier, before the TLAS builds that
/// read both (and, as [`barrier`], before every later stage).
pub const W36_MERGED_BARRIER: Dep = (
    vk::PipelineStageFlags2::from_raw(BUILD_BARRIER.0.as_raw() | remap::REMAP_BARRIER.0.as_raw()),
    vk::AccessFlags2::from_raw(BUILD_BARRIER.1.as_raw() | remap::REMAP_BARRIER.1.as_raw()),
    vk::PipelineStageFlags2::from_raw(BUILD_BARRIER.2.as_raw() | remap::REMAP_BARRIER.2.as_raw()),
    vk::AccessFlags2::from_raw(BUILD_BARRIER.3.as_raw() | remap::REMAP_BARRIER.3.as_raw()),
);

/// Narrowed [`W36_MERGED_BARRIER`] (`VICTORY_VK_RT_BARRIER_NARROW`).
pub const W36_MERGED_BARRIER_NARROW: Dep = (
    vk::PipelineStageFlags2::from_raw(
        BUILD_BARRIER_NARROW.0.as_raw() | remap::REMAP_BARRIER.0.as_raw(),
    ),
    vk::AccessFlags2::from_raw(BUILD_BARRIER_NARROW.1.as_raw() | remap::REMAP_BARRIER.1.as_raw()),
    vk::PipelineStageFlags2::from_raw(
        BUILD_BARRIER_NARROW.2.as_raw() | remap::REMAP_BARRIER.2.as_raw(),
    ),
    vk::AccessFlags2::from_raw(BUILD_BARRIER_NARROW.3.as_raw() | remap::REMAP_BARRIER.3.as_raw()),
);

/// The barrier a TLAS run records before its remap dispatches with Wave 36
/// off: the title's card-written instance records before them, and every
/// earlier reader of an in-place TLAS before its builds (what the op's
/// entry barrier, `list::Recorder::external`, already orders).
pub const PRE_REMAP_BARRIER: Dep = (
    vk::PipelineStageFlags2::ALL_COMMANDS,
    vk::AccessFlags2::MEMORY_WRITE,
    vk::PipelineStageFlags2::from_raw(
        vk::PipelineStageFlags2::COMPUTE_SHADER.as_raw()
            | vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR.as_raw(),
    ),
    vk::AccessFlags2::SHADER_READ,
);

/// One of the barriers of a structure build op ([`OpBarriers`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpBarrier {
    /// [`BUILD_BARRIER`].
    Build,
    /// [`PRE_REMAP_BARRIER`].
    PreRemap,
    /// `remap::REMAP_BARRIER`.
    Remap,
    /// [`W36_MERGED_BARRIER`].
    Merged,
}

impl OpBarrier {
    pub fn dep(self) -> Dep {
        let narrow = barrier_narrow();
        match self {
            OpBarrier::Build if narrow => BUILD_BARRIER_NARROW,
            OpBarrier::Build => BUILD_BARRIER,
            OpBarrier::PreRemap => PRE_REMAP_BARRIER,
            OpBarrier::Remap => remap::REMAP_BARRIER,
            OpBarrier::Merged if narrow => W36_MERGED_BARRIER_NARROW,
            OpBarrier::Merged => W36_MERGED_BARRIER,
        }
    }

    /// Records it on `cb`.
    pub fn record(self, dev: &Device, cb: vk::CommandBuffer) {
        record_dep(dev, cb, self.dep());
    }
}

/// The barriers of one structure build op (victory-gpu's
/// `VkRtManager::execute_op`, inside `Recorder::external`), told what the
/// op records: BLAS batches, TLAS runs (their remap dispatches, then their
/// builds) and its end. Each call answers the barrier to record there.
///
/// Wave 36 off (24341385d): a TLAS run after BLAS builds begins with the
/// BLAS barrier, then the pre-remap barrier, the remaps, the remap barrier,
/// the builds. Wave 36 on (W36-1): no pre-remap barrier (the entry
/// barrier's), and after BLAS builds the remaps' barrier is the merged one,
/// which also orders the BLAS builds; a run that records no build leaves
/// the BLAS barrier to its end.
#[derive(Debug)]
pub struct OpBarriers {
    w36: bool,
    blas_dirty: bool,
}

impl OpBarriers {
    pub fn new(w36: bool) -> OpBarriers {
        OpBarriers {
            w36,
            blas_dirty: false,
        }
    }

    /// A BLAS batch recorded at least one build.
    pub fn blas_built(&mut self) {
        self.blas_dirty = true;
    }

    /// A TLAS run begins (before anything of it is recorded).
    pub fn tlas_run_begins(&mut self) -> Option<OpBarrier> {
        (!self.w36).then(|| self.blas_barrier()).flatten()
    }

    /// The run's remap dispatches are recorded next.
    pub fn before_remaps(&mut self) -> Option<OpBarrier> {
        if self.w36 {
            crate::w36::count(crate::w36::RT_BARRIERS_SAVED, 1);
            None
        } else {
            Some(OpBarrier::PreRemap)
        }
    }

    /// The run's remap dispatches are recorded; its builds come next.
    pub fn after_remaps(&mut self) -> OpBarrier {
        if self.w36 && self.blas_dirty {
            self.blas_dirty = false;
            crate::w36::count(crate::w36::RT_BARRIERS_SAVED, 1);
            crate::w36::count(crate::w36::RT_MERGED_RUNS, 1);
            OpBarrier::Merged
        } else {
            OpBarrier::Remap
        }
    }

    /// The run is over (built, or given up at any point).
    pub fn tlas_run_ends(&mut self) -> Option<OpBarrier> {
        self.blas_barrier()
    }

    /// The op is over.
    pub fn op_ends(&mut self) -> Option<OpBarrier> {
        self.blas_barrier()
    }

    /// The BLAS barrier if BLAS builds wait for one.
    fn blas_barrier(&mut self) -> Option<OpBarrier> {
        std::mem::take(&mut self.blas_dirty).then_some(OpBarrier::Build)
    }
}

/// Records one memory barrier of `dep` on `cb`.
pub fn record_dep(dev: &Device, cb: vk::CommandBuffer, (ss, sa, ds, da): Dep) {
    let mb = [vk::MemoryBarrier2::default()
        .src_stage_mask(ss)
        .src_access_mask(sa)
        .dst_stage_mask(ds)
        .dst_access_mask(da)];
    // SAFETY: recording command buffer.
    unsafe {
        dev.device
            .cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb))
    };
}

/// One recorded build: everything `vkCmdBuildAccelerationStructuresKHR` takes.
struct Job<'a> {
    ty: vk::AccelerationStructureTypeKHR,
    flags: vk::BuildAccelerationStructureFlagsKHR,
    mode: vk::BuildAccelerationStructureModeKHR,
    geoms: &'a [vk::AccelerationStructureGeometryKHR<'a>],
    counts: &'a [u32],
    src: vk::AccelerationStructureKHR,
}

impl Job<'_> {
    fn info(&self) -> vk::AccelerationStructureBuildGeometryInfoKHR<'_> {
        vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(self.ty)
            .flags(self.flags)
            .mode(self.mode)
            .geometries(self.geoms)
    }

    fn sizes(
        &self,
        f: &ash::khr::acceleration_structure::Device,
    ) -> vk::AccelerationStructureBuildSizesInfoKHR<'static> {
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        // SAFETY: valid query on valid build info.
        unsafe {
            f.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &self.info(),
                self.counts,
                &mut sizes,
            )
        };
        sizes
    }

    /// Records the build into `dst` with scratch at `scratch`.
    fn record(
        &self,
        f: &ash::khr::acceleration_structure::Device,
        cb: vk::CommandBuffer,
        dst: vk::AccelerationStructureKHR,
        scratch: vk::DeviceAddress,
    ) {
        let info = self
            .info()
            .src_acceleration_structure(self.src)
            .dst_acceleration_structure(dst)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch,
            });
        let ranges: Vec<vk::AccelerationStructureBuildRangeInfoKHR> = self
            .counts
            .iter()
            .map(|&n| vk::AccelerationStructureBuildRangeInfoKHR {
                primitive_count: n,
                primitive_offset: 0,
                first_vertex: 0,
                transform_offset: 0,
            })
            .collect();
        // SAFETY: recording; inputs, scratch and destination are ours or the
        // caller's (the module's contract).
        unsafe { f.cmd_build_acceleration_structures(cb, &[info], &[&ranges[..]]) };
    }
}

// ---------------------------------------------------------------------------
// BLAS

/// The Vulkan flags of `g` (the title's D3D12 geometry flags `& 3`: the two
/// defined bits are the same bits in both APIs).
pub fn geometry_flags(g: &Geometry) -> vk::GeometryFlagsKHR {
    let mut f = vk::GeometryFlagsKHR::empty();
    if g.opaque {
        f |= vk::GeometryFlagsKHR::OPAQUE;
    }
    if g.no_duplicate_any_hit {
        f |= vk::GeometryFlagsKHR::NO_DUPLICATE_ANY_HIT_INVOCATION;
    }
    f
}

fn triangle_geometries(
    geometry: &[Geometry],
) -> (Vec<vk::AccelerationStructureGeometryKHR<'static>>, Vec<u32>) {
    (
        geometry.iter().map(triangle_geometry).collect(),
        geometry.iter().map(|g| g.triangles).collect(),
    )
}

fn triangle_geometry(g: &Geometry) -> vk::AccelerationStructureGeometryKHR<'static> {
    let (index_type, index_data) = match g.indices {
        Some((addr, ty)) => (ty, addr),
        None => (vk::IndexType::NONE_KHR, 0),
    };
    vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
        .flags(geometry_flags(g))
        .geometry(vk::AccelerationStructureGeometryDataKHR {
            triangles: vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                .vertex_format(g.vertex_format)
                .vertex_data(vk::DeviceOrHostAddressConstKHR {
                    device_address: g.vertices,
                })
                .vertex_stride(g.vertex_stride)
                .max_vertex(g.max_vertex)
                .index_type(index_type)
                .index_data(vk::DeviceOrHostAddressConstKHR {
                    device_address: index_data,
                })
                .transform_data(vk::DeviceOrHostAddressConstKHR {
                    device_address: g.transform.unwrap_or(0),
                }),
        })
}

/// Records a fresh BLAS build of `geometry` on `cb` and returns the structure
/// (usable by later work on the same queue after a [`barrier`]). Built with
/// `ALLOW_UPDATE`, so [`refit_blas`] works on it.
pub fn build_blas(
    dev: &Device,
    cb: vk::CommandBuffer,
    scratch: &mut BuildScratch,
    geometry: &[Geometry],
) -> Result<Accel> {
    build_blas_flags(dev, cb, scratch, geometry, BLAS_FLAGS)
}

/// Records a fresh BLAS build without `ALLOW_UPDATE` (`PREFER_FAST_BUILD`).
pub fn build_blas_static(
    dev: &Device,
    cb: vk::CommandBuffer,
    scratch: &mut BuildScratch,
    geometry: &[Geometry],
) -> Result<Accel> {
    let flags = blas_static_flags();
    count_static(flags, 1);
    build_blas_flags(dev, cb, scratch, geometry, flags)
}

/// Records a batch of non-updatable BLAS builds in a single
/// `vkCmdBuildAccelerationStructuresKHR` call so the GPU overlaps all BLAS
/// builds across SMs instead of draining the grid between each BLAS.
pub fn build_blas_static_batch(
    dev: &Device,
    cb: vk::CommandBuffer,
    scratch: &mut BuildScratch,
    batch: &[Vec<Geometry>],
) -> Result<Vec<Accel>> {
    if batch.is_empty() {
        return Ok(Vec::new());
    }
    let static_flags = blas_static_flags();
    count_static(static_flags, batch.len());
    if batch.len() == 1 {
        return Ok(vec![build_blas_flags(
            dev,
            cb,
            scratch,
            &batch[0],
            static_flags,
        )?]);
    }
    let f = accel_fns(dev)?;
    let mut prepared: Vec<(
        Vec<vk::AccelerationStructureGeometryKHR<'static>>,
        Vec<vk::AccelerationStructureBuildRangeInfoKHR>,
        Accel,
        vk::DeviceAddress,
    )> = Vec::with_capacity(batch.len());

    for geometry in batch {
        let (geoms, counts) = triangle_geometries(geometry);
        let job = Job {
            ty: vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
            flags: static_flags,
            mode: vk::BuildAccelerationStructureModeKHR::BUILD,
            geoms: &geoms,
            counts: &counts,
            src: vk::AccelerationStructureKHR::null(),
        };
        let sizes = job.sizes(f);
        let at = match scratch.scratch(dev, sizes.build_scratch_size) {
            Ok(a) => a,
            Err(e) => {
                for (_, _, acc, _) in prepared {
                    destroy(dev, acc);
                }
                return Err(e);
            }
        };
        let accel = match create(
            dev,
            f,
            vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
            sizes.acceleration_structure_size,
            Mobility::Static,
        ) {
            Ok(a) => a,
            Err(e) => {
                for (_, _, acc, _) in prepared {
                    destroy(dev, acc);
                }
                return Err(e);
            }
        };
        let ranges: Vec<vk::AccelerationStructureBuildRangeInfoKHR> = counts
            .iter()
            .map(|&n| vk::AccelerationStructureBuildRangeInfoKHR {
                primitive_count: n,
                primitive_offset: 0,
                first_vertex: 0,
                transform_offset: 0,
            })
            .collect();
        prepared.push((geoms, ranges, accel, at));
    }

    let infos: Vec<vk::AccelerationStructureBuildGeometryInfoKHR<'_>> = prepared
        .iter()
        .map(|(geoms, _, accel, at)| {
            vk::AccelerationStructureBuildGeometryInfoKHR::default()
                .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                .flags(static_flags)
                .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                .geometries(geoms)
                .dst_acceleration_structure(accel.handle)
                .scratch_data(vk::DeviceOrHostAddressKHR {
                    device_address: *at,
                })
        })
        .collect();
    let range_slices: Vec<&[vk::AccelerationStructureBuildRangeInfoKHR]> =
        prepared.iter().map(|(_, r, _, _)| r.as_slice()).collect();

    // SAFETY: `cb` is recording outside a render pass; every geometry, scratch
    // slice, and destination `Accel` in `prepared` is valid and alive for this call.
    unsafe { f.cmd_build_acceleration_structures(cb, &infos, &range_slices) };
    Ok(prepared.into_iter().map(|(_, _, a, _)| a).collect())
}

/// Options of [`build_blas_jobs_with`].
#[derive(Clone, Copy, Debug, Default)]
pub struct JobOpts {
    /// Each job's sizes come from a cache by shape ([`cached_blas_sizes`])
    /// instead of a `vkGetAccelerationStructureBuildSizesKHR` call per job.
    pub cache_sizes: bool,
}

/// Build-size cache answers since the process began: `[hits, misses]`.
pub static SIZES_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// What `vkGetAccelerationStructureBuildSizesKHR` reads of a BLAS build:
/// the flags and, per geometry, its format, stride, highest vertex, index
/// type, flags and triangle count. (The spec has it ignore the mode, the
/// source and destination and every address but whether a transform's is
/// null; none is given here.)
#[derive(Clone, Default, PartialEq, Eq, Hash)]
struct SizesKey {
    flags: u32,
    geoms: Vec<(i32, u64, u32, i32, u32, bool, bool, bool)>,
}

impl SizesKey {
    /// The key of `flags` over `geometry`, in this one's memory.
    fn set(&mut self, flags: vk::BuildAccelerationStructureFlagsKHR, geometry: &[Geometry]) {
        self.flags = flags.as_raw();
        self.geoms.clear();
        self.geoms.extend(geometry.iter().map(|g| {
            (
                g.vertex_format.as_raw(),
                g.vertex_stride,
                g.max_vertex,
                g.indices
                    .map_or(vk::IndexType::NONE_KHR, |(_, t)| t)
                    .as_raw(),
                g.triangles,
                g.opaque,
                g.no_duplicate_any_hit,
                g.transform.is_some(),
            )
        }));
    }
}

/// The sizes of a BLAS job of `flags` over `geometry`: the answer kept for
/// its shape, else `job`'s query (then kept). At most 8192 shapes are kept
/// (then the cache starts again). `key` is any key, for its memory.
fn cached_blas_sizes(
    f: &ash::khr::acceleration_structure::Device,
    job: &Job<'_>,
    flags: vk::BuildAccelerationStructureFlagsKHR,
    geometry: &[Geometry],
    key: &mut SizesKey,
) -> vk::AccelerationStructureBuildSizesInfoKHR<'static> {
    static CACHE: OnceLock<Mutex<HashMap<SizesKey, [u64; 3]>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    key.set(flags, geometry);
    let kept = cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(key)
        .copied();
    if let Some([a, u, b]) = kept {
        SIZES_STATS[0].fetch_add(1, Ordering::Relaxed);
        return vk::AccelerationStructureBuildSizesInfoKHR::default()
            .acceleration_structure_size(a)
            .update_scratch_size(u)
            .build_scratch_size(b);
    }
    SIZES_STATS[1].fetch_add(1, Ordering::Relaxed);
    let s = job.sizes(f);
    let mut c = cache.lock().unwrap_or_else(|e| e.into_inner());
    if c.len() >= 8192 {
        c.clear();
    }
    c.insert(
        key.clone(),
        [
            s.acceleration_structure_size,
            s.update_scratch_size,
            s.build_scratch_size,
        ],
    );
    s
}

/// One BLAS of [`build_blas_jobs`].
#[derive(Clone, Copy)]
pub struct BlasJob<'a> {
    pub geometry: &'a [Geometry],
    /// Built with `ALLOW_UPDATE` (`PREFER_FAST_BUILD | ALLOW_UPDATE`), so a
    /// later job can refit it; else `PREFER_FAST_BUILD` alone (what
    /// [`build_blas_static_batch`] builds).
    pub updatable: bool,
    /// Write this existing bottom level instead of a new one: its address
    /// stays. Used only when its storage holds the build; else a new one is
    /// made. The card must be past every reader of its old contents that is
    /// not ordered before this build (a queue-order barrier is the caller's).
    pub into: Option<&'a Accel>,
    /// Refit: `UPDATE` mode from this bottom level, which was built
    /// `updatable` over geometry of the same shape (counts, formats, index
    /// use, flags; only the vertex positions may differ). It may be `into`
    /// (an in-place refit). Needs `updatable`.
    pub update_from: Option<&'a Accel>,
}

/// What a [`BlasJob`] wrote.
#[derive(Debug)]
pub struct BlasOut {
    /// A new structure; `None`: the job's `into`, in place.
    pub made: Option<Accel>,
    /// Recorded as a refit (`UPDATE` from `update_from`), not a full build.
    pub refit: bool,
}

impl BlasOut {
    /// Whether the job wrote its `into`.
    pub fn in_place(&self) -> bool {
        self.made.is_none()
    }
}

/// Records `jobs` in one `vkCmdBuildAccelerationStructuresKHR` call (the
/// card overlaps them), each a fresh build or a refit, into a new structure
/// or its `into`. A job whose `into` another job of the batch already writes,
/// or whose `update_from` another job writes, would race inside the one call:
/// it gets a new structure (and a full build, for a refit source written by
/// another job). With no `into`, `update_from` or `updatable`, this records
/// exactly what [`build_blas_static_batch`] does.
pub fn build_blas_jobs(
    dev: &Device,
    cb: vk::CommandBuffer,
    scratch: &mut BuildScratch,
    jobs: &[BlasJob<'_>],
) -> Result<Vec<BlasOut>> {
    build_blas_jobs_with(dev, cb, scratch, jobs, JobOpts::default())
}

/// [`build_blas_jobs`] with `opts`.
pub fn build_blas_jobs_with(
    dev: &Device,
    cb: vk::CommandBuffer,
    scratch: &mut BuildScratch,
    jobs: &[BlasJob<'_>],
    opts: JobOpts,
) -> Result<Vec<BlasOut>> {
    let mut out: Vec<Option<BlasOut>> = jobs.iter().map(|_| None).collect();
    build_blas_jobs_into(dev, cb, scratch, jobs, opts, &mut out)?;
    Ok(out.into_iter().flatten().collect())
}

/// One job of a batch, ready to be recorded.
struct Prepared {
    /// Its geometries (and their ranges) in [`BlasSpare`].
    geoms: std::ops::Range<usize>,
    flags: vk::BuildAccelerationStructureFlagsKHR,
    mode: vk::BuildAccelerationStructureModeKHR,
    src: vk::AccelerationStructureKHR,
    dst: vk::AccelerationStructureKHR,
    made: Option<Accel>,
    at: vk::DeviceAddress,
}

/// What a batch of BLAS jobs is put together in, kept by the thread for its
/// next one: it was four vectors a job and six a batch.
#[derive(Default)]
struct BlasSpare {
    /// Destinations written in place by the batch, and those claimed so far.
    written: Vec<vk::AccelerationStructureKHR>,
    claimed: Vec<vk::AccelerationStructureKHR>,
    /// Every job's, one after another.
    geoms: Vec<vk::AccelerationStructureGeometryKHR<'static>>,
    counts: Vec<u32>,
    ranges: Vec<vk::AccelerationStructureBuildRangeInfoKHR>,
    prepared: Vec<Prepared>,
    key: SizesKey,
    infos: Vec<vk::AccelerationStructureBuildGeometryInfoKHR<'static>>,
    range_slices: Vec<&'static [vk::AccelerationStructureBuildRangeInfoKHR]>,
}

/// [`build_blas_jobs_with`], each job's result into its place in `out`. On an
/// error nothing is recorded and `out` is as it was.
fn build_blas_jobs_into(
    dev: &Device,
    cb: vk::CommandBuffer,
    scratch: &mut BuildScratch,
    jobs: &[BlasJob<'_>],
    opts: JobOpts,
    out: &mut [Option<BlasOut>],
) -> Result<()> {
    std::thread_local! {
        static SPARE: std::cell::RefCell<BlasSpare> = std::cell::RefCell::default();
    }
    if jobs.is_empty() {
        return Ok(());
    }
    let mut spare = SPARE.take();
    let r = record_blas_jobs(dev, cb, scratch, jobs, opts, &mut spare);
    match &r {
        Ok(()) => {
            for (out, p) in out.iter_mut().zip(spare.prepared.drain(..)) {
                *out = Some(BlasOut {
                    refit: p.mode == vk::BuildAccelerationStructureModeKHR::UPDATE,
                    made: p.made,
                });
            }
        }
        Err(_) => {
            for a in spare.prepared.drain(..).filter_map(|p| p.made) {
                destroy(dev, a);
            }
        }
    }
    SPARE.set(spare);
    r
}

/// Records `jobs`, leaving what each made in `spare.prepared`: on an error too
/// (then nothing is recorded, and those are to be destroyed).
fn record_blas_jobs(
    dev: &Device,
    cb: vk::CommandBuffer,
    scratch: &mut BuildScratch,
    jobs: &[BlasJob<'_>],
    opts: JobOpts,
    spare: &mut BlasSpare,
) -> Result<()> {
    let f = accel_fns(dev)?;
    let BlasSpare {
        written,
        claimed,
        geoms,
        counts,
        ranges,
        prepared,
        key,
        infos: spare_infos,
        range_slices: spare_slices,
    } = spare;
    written.clear();
    claimed.clear();
    geoms.clear();
    counts.clear();
    ranges.clear();
    debug_assert!(prepared.is_empty());
    for j in jobs {
        if let Some(a) = j.into
            && !written.contains(&a.handle)
        {
            written.push(a.handle);
        }
    }
    // Wave 19A: read once for the batch (each job's sizes and build agree).
    let static_flags = blas_static_flags();
    for j in jobs {
        let from = geoms.len();
        geoms.extend(j.geometry.iter().map(triangle_geometry));
        counts.extend(j.geometry.iter().map(|g| g.triangles));
        let flags = if j.updatable {
            BLAS_UPDATABLE_FLAGS
        } else {
            count_static(static_flags, 1);
            static_flags
        };
        // `into` once per batch (the first job naming it).
        let into = j.into.filter(|a| {
            a.ty == vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL && !claimed.contains(&a.handle)
        });
        // A refit source no other job of the batch writes.
        let src = j.update_from.filter(|s| {
            j.updatable
                && s.ty == vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL
                && (into.is_some_and(|i| i.handle == s.handle) || !written.contains(&s.handle))
        });
        let mode = if src.is_some() {
            vk::BuildAccelerationStructureModeKHR::UPDATE
        } else {
            vk::BuildAccelerationStructureModeKHR::BUILD
        };
        let job = Job {
            ty: vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
            flags,
            mode,
            geoms: &geoms[from..],
            counts: &counts[from..],
            src: src.map_or(vk::AccelerationStructureKHR::null(), |s| s.handle),
        };
        let sizes = if opts.cache_sizes {
            cached_blas_sizes(f, &job, flags, j.geometry, key)
        } else {
            job.sizes(f)
        };
        let src_handle = job.src;
        let need = if src.is_some() {
            sizes.update_scratch_size
        } else {
            sizes.build_scratch_size
        };
        let at = scratch.scratch(dev, need)?;
        let into = into.filter(|a| a.size >= sizes.acceleration_structure_size);
        let (dst, made) = match into {
            Some(a) => {
                claimed.push(a.handle);
                (a.handle, None)
            }
            None => {
                let a = create(
                    dev,
                    f,
                    vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
                    sizes.acceleration_structure_size,
                    Mobility::of_blas(j.updatable),
                )?;
                (a.handle, Some(a))
            }
        };
        ranges.extend(
            counts[from..]
                .iter()
                .map(|&n| vk::AccelerationStructureBuildRangeInfoKHR {
                    primitive_count: n,
                    primitive_offset: 0,
                    first_vertex: 0,
                    transform_offset: 0,
                }),
        );
        prepared.push(Prepared {
            geoms: from..geoms.len(),
            flags,
            mode,
            src: src_handle,
            dst,
            made,
            at,
        });
    }
    let mut infos: Vec<vk::AccelerationStructureBuildGeometryInfoKHR<'_>> =
        reuse_vec(std::mem::take(spare_infos));
    infos.extend(prepared.iter().map(|p| {
        vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(p.flags)
            .mode(p.mode)
            .geometries(&geoms[p.geoms.clone()])
            .src_acceleration_structure(p.src)
            .dst_acceleration_structure(p.dst)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: p.at,
            })
    }));
    let mut range_slices: Vec<&[vk::AccelerationStructureBuildRangeInfoKHR]> =
        reuse_vec(std::mem::take(spare_slices));
    range_slices.extend(prepared.iter().map(|p| &ranges[p.geoms.clone()]));
    // SAFETY: `cb` is recording outside a render pass; every geometry, scratch
    // block, source and destination is valid and alive for this call, and no
    // destination is written twice or read as another job's source.
    unsafe { f.cmd_build_acceleration_structures(cb, &infos, &range_slices) };
    *spare_infos = reuse_vec(infos);
    *spare_slices = reuse_vec(range_slices);
    Ok(())
}

/// Lone jobs that may fail one after another before the rest of a batch is
/// given up: then the card is out of memory, not one structure too big.
const LOST_IN_A_ROW: usize = 8;

/// [`build_blas_jobs_with`] for as many of `jobs` as can be built: a batch
/// that fails (its scratch or a structure's storage can't be had) is recorded
/// in halves, and those in halves, with a build barrier between the parts.
/// One result a job, in order (`None`: not built, nothing recorded for it),
/// and the first failure, if there was one.
///
/// Failing whole, one refused allocation used to cost up to a few hundred
/// structures, which nothing built again (12-23).
///
/// A part may refit from a structure an earlier part rebuilt (in one call
/// that would race, and is a full build): it is of the same shape, and the
/// barrier is between them.
pub fn build_blas_jobs_each(
    dev: &Device,
    cb: vk::CommandBuffer,
    scratch: &mut BuildScratch,
    jobs: &[BlasJob<'_>],
    opts: JobOpts,
) -> (Vec<Option<BlasOut>>, Option<Error>) {
    let mut out: Vec<Option<BlasOut>> = jobs.iter().map(|_| None).collect();
    let mut first = None;
    let (mut recorded, mut lost) = (false, 0);
    let mut whole = Some((0, jobs.len()));
    let mut parts = Vec::new();
    while let Some((start, end)) = whole.take().or_else(|| parts.pop()) {
        if start == end || lost >= LOST_IN_A_ROW {
            continue;
        }
        if recorded {
            barrier(dev, cb);
        }
        let part = start..end;
        match build_blas_jobs_into(dev, cb, scratch, &jobs[part.clone()], opts, &mut out[part]) {
            Ok(()) => (recorded, lost) = (true, 0),
            Err(e) => {
                first.get_or_insert(e);
                if end - start == 1 {
                    lost += 1;
                } else {
                    // The first half next (a later job may refit from it).
                    let mid = start + (end - start) / 2;
                    parts.push((mid, end));
                    parts.push((start, mid));
                }
            }
        }
    }
    (out, first)
}

#[cfg(test)]
std::thread_local! {
    /// Tests: on this thread, storage for a structure of more than this many
    /// bytes is refused; and the next so many requests are.
    static REFUSE: std::cell::Cell<(u64, u32)> = const { std::cell::Cell::new((u64::MAX, 0)) };
}

/// Tests: whether [`create`] is refused now ([`REFUSE`]).
#[cfg(test)]
fn refused(size: u64) -> bool {
    REFUSE.with(|r| {
        let (over, next) = r.get();
        r.set((over, next.saturating_sub(1)));
        size > over || next > 0
    })
}

fn build_blas_flags(
    dev: &Device,
    cb: vk::CommandBuffer,
    scratch: &mut BuildScratch,
    geometry: &[Geometry],
    flags: vk::BuildAccelerationStructureFlagsKHR,
) -> Result<Accel> {
    let f = accel_fns(dev)?;
    let (geoms, counts) = triangle_geometries(geometry);
    let job = Job {
        ty: vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
        flags,
        mode: vk::BuildAccelerationStructureModeKHR::BUILD,
        geoms: &geoms,
        counts: &counts,
        src: vk::AccelerationStructureKHR::null(),
    };
    let sizes = job.sizes(f);
    let at = scratch.scratch(dev, sizes.build_scratch_size)?;
    let accel = create(
        dev,
        f,
        vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
        sizes.acceleration_structure_size,
        Mobility::Static,
    )?;
    job.record(f, cb, accel.handle, at);
    Ok(accel)
}

/// Records an in-place update of `blas` to the vertices `geometry` now
/// describes. `geometry` must have the shape (geometry count, triangle
/// counts, formats, index use) the BLAS was built with; only the vertex
/// positions may have moved. TLASs that use the BLAS need a rebuild after it.
pub fn refit_blas(
    dev: &Device,
    cb: vk::CommandBuffer,
    scratch: &mut BuildScratch,
    blas: &Accel,
    geometry: &[Geometry],
) -> Result<()> {
    let f = accel_fns(dev)?;
    if blas.ty != vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL {
        return Err(Error::Other("refit_blas: not a bottom level".into()));
    }
    let (geoms, counts) = triangle_geometries(geometry);
    let job = Job {
        ty: vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
        flags: BLAS_FLAGS,
        mode: vk::BuildAccelerationStructureModeKHR::UPDATE,
        geoms: &geoms,
        counts: &counts,
        src: blas.handle,
    };
    let sizes = job.sizes(f);
    let at = scratch.scratch(dev, sizes.update_scratch_size)?;
    job.record(f, cb, blas.handle, at);
    Ok(())
}

// ---------------------------------------------------------------------------
// TLAS

/// The Vulkan record of an [`Instance`] (the shader binding table offset is
/// the console's instance contribution; the title only queries rays).
fn instance_record(i: &Instance) -> Result<vk::AccelerationStructureInstanceKHR> {
    if i.custom_index >= 1 << 24 {
        return Err(Error::Other(format!(
            "instance custom index {:#x} does not fit 24 bits",
            i.custom_index
        )));
    }
    if i.contribution >= 1 << 24 {
        return Err(Error::Other(format!(
            "instance contribution {:#x} does not fit 24 bits",
            i.contribution
        )));
    }
    if i.flags.as_raw() > 0xff {
        return Err(Error::Other(format!(
            "instance flags {:#x} do not fit 8 bits",
            i.flags.as_raw()
        )));
    }
    let t = &i.transform;
    let mut matrix = [0.0f32; 12];
    for (row, out) in t.iter().zip(matrix.chunks_exact_mut(4)) {
        out.copy_from_slice(row);
    }
    Ok(vk::AccelerationStructureInstanceKHR {
        transform: vk::TransformMatrixKHR { matrix },
        instance_custom_index_and_mask: vk::Packed24_8::new(i.custom_index, i.mask),
        instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
            i.contribution,
            i.flags.as_raw() as u8,
        ),
        acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
            device_handle: i.blas,
        },
    })
}

/// Writes the instance records into `scratch` and records the TLAS build of
/// `n` of them into `dst` (storage already checked).
fn record_tlas(
    dev: &Device,
    f: &ash::khr::acceleration_structure::Device,
    cb: vk::CommandBuffer,
    scratch: &mut BuildScratch,
    instances: &[Instance],
    dst: vk::AccelerationStructureKHR,
    storage: Option<u64>,
) -> Result<()> {
    let n = instances.len();
    let records: Vec<_> = instances
        .iter()
        .map(instance_record)
        .collect::<Result<_>>()?;
    let bytes = (n * size_of::<vk::AccelerationStructureInstanceKHR>()) as u64;
    let (addr, mapped) = scratch.stage(dev, bytes, 64)?;
    if mapped.is_null() {
        return Err(Error::Other(
            "instance records: memory not host visible".into(),
        ));
    }
    // SAFETY: `mapped` is `bytes` of host-visible coherent memory of ours,
    // 64-aligned; the card reads it only after the submit.
    unsafe {
        std::ptr::copy_nonoverlapping(
            records.as_ptr(),
            mapped.cast::<vk::AccelerationStructureInstanceKHR>(),
            n,
        )
    };
    record_tlas_at(dev, f, cb, scratch, addr, n as u32, dst, storage)
}

/// Records the TLAS build of `n` instance records already at `addr` into
/// `dst` (storage already checked against `storage` when given).
#[allow(clippy::too_many_arguments)]
fn record_tlas_at(
    dev: &Device,
    f: &ash::khr::acceleration_structure::Device,
    cb: vk::CommandBuffer,
    scratch: &mut BuildScratch,
    addr: vk::DeviceAddress,
    n: u32,
    dst: vk::AccelerationStructureKHR,
    storage: Option<u64>,
) -> Result<()> {
    let counts = [n];
    // The geometry's data address is read by the sizes query's sibling build only;
    // sizes depend on the count.
    let geom_at = |addr: vk::DeviceAddress| {
        [vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .geometry(vk::AccelerationStructureGeometryDataKHR {
                instances: vk::AccelerationStructureGeometryInstancesDataKHR::default()
                    .array_of_pointers(false)
                    .data(vk::DeviceOrHostAddressConstKHR {
                        device_address: addr,
                    }),
            })]
    };
    let probe = geom_at(0);
    let job = Job {
        ty: vk::AccelerationStructureTypeKHR::TOP_LEVEL,
        flags: TLAS_FLAGS,
        mode: vk::BuildAccelerationStructureModeKHR::BUILD,
        geoms: &probe,
        counts: &counts,
        src: vk::AccelerationStructureKHR::null(),
    };
    let sizes = job.sizes(f);
    if let Some(cap) = storage
        && sizes.acceleration_structure_size > cap
    {
        return Err(Error::Exhausted(
            "TLAS storage (instances over its capacity)",
        ));
    }
    let at = scratch.scratch(dev, sizes.build_scratch_size)?;
    let geoms = geom_at(addr);
    Job {
        geoms: &geoms,
        ..job
    }
    .record(f, cb, dst, at);
    Ok(())
}

/// What a structure takes of the card (the prebuild info the title asks
/// for): bytes of storage and of builder scratch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sizes {
    pub structure: u64,
    pub build_scratch: u64,
    pub update_scratch: u64,
}

impl From<vk::AccelerationStructureBuildSizesInfoKHR<'_>> for Sizes {
    fn from(s: vk::AccelerationStructureBuildSizesInfoKHR<'_>) -> Sizes {
        Sizes {
            structure: s.acceleration_structure_size,
            build_scratch: s.build_scratch_size,
            update_scratch: s.update_scratch_size,
        }
    }
}

/// The sizes of a BLAS over `geometry` (only counts, formats and index use
/// matter; the addresses may be 0).
pub fn blas_sizes(dev: &Device, geometry: &[Geometry]) -> Result<Sizes> {
    blas_sizes_flags(dev, geometry, BLAS_FLAGS)
}

/// The sizes of a non-updatable BLAS over `geometry` (`build_blas_static`).
pub fn blas_sizes_static(dev: &Device, geometry: &[Geometry]) -> Result<Sizes> {
    let flags = if compact_on() {
        BLAS_STATIC_FLAGS | vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION
    } else {
        BLAS_STATIC_FLAGS
    };
    blas_sizes_flags(dev, geometry, flags)
}

/// Wave 19A: the sizes of a non-refitted BLAS over `geometry` built with
/// `fast_trace` (`PREFER_FAST_TRACE`) or not (as [`blas_sizes_static`]).
pub fn blas_sizes_static_as(
    dev: &Device,
    geometry: &[Geometry],
    fast_trace: bool,
) -> Result<Sizes> {
    let base = if fast_trace {
        BLAS_STATIC_TRACE_FLAGS
    } else {
        BLAS_STATIC_FLAGS
    };
    let flags = if compact_on() {
        base | vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION
    } else {
        base
    };
    blas_sizes_flags(dev, geometry, flags)
}

/// A reusable query pool for `ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR`.
pub struct CompactQueryPool {
    handle: vk::QueryPool,
    cap: u32,
}

impl CompactQueryPool {
    pub fn new(dev: &Device, cap: u32) -> Result<CompactQueryPool> {
        let cap = cap.max(1);
        let ci = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR)
            .query_count(cap);
        // SAFETY: valid create info; destroyed by `destroy`.
        let handle = unsafe { dev.device.create_query_pool(&ci, None) }
            .map_err(|r| Error::vk("vkCreateQueryPool (as compacted size)", r))?;
        Ok(CompactQueryPool { handle, cap })
    }

    pub fn cap(&self) -> usize {
        self.cap as usize
    }

    pub fn destroy(self, dev: &Device) {
        // SAFETY: ours; no command buffer referencing it is in flight.
        unsafe { dev.device.destroy_query_pool(self.handle, None) };
    }
}

/// Records `vkCmdWriteAccelerationStructuresPropertiesKHR` for `handles`
/// (which must have been built with `ALLOW_COMPACTION` earlier in `cb`) and
/// copies their 64-bit compacted sizes into a zero-initialized host-cached
/// slice of `scratch`. Returns `(mapped_u64_ptr, count)` to read back once
/// `cb` completes (reads 0 if `cb` was never submitted).
pub fn record_compact_size_queries(
    dev: &Device,
    cb: vk::CommandBuffer,
    pool: &CompactQueryPool,
    scratch: &mut BuildScratch,
    handles: &[vk::AccelerationStructureKHR],
) -> Result<Option<(usize, usize)>> {
    let n = handles.len().min(pool.cap as usize);
    if n == 0 {
        return Ok(None);
    }
    let f = accel_fns(dev)?;
    let bytes = (n as u64) * 8;
    let stock = scratch.stock.as_deref().map(|s| (s, K_INSTANCES));
    let (dst_buf, dst_off, _addr, mapped) = scratch.instances.alloc_in(dev, bytes, 8, stock)?;
    if mapped.is_null() {
        return Ok(None);
    }
    // SAFETY: `mapped` is valid host-visible coherent memory for `bytes` bytes
    // inside `scratch.instances`.
    unsafe { std::ptr::write_bytes(mapped, 0, bytes as usize) };
    // Order the preceding BLAS build writes before querying their compacted sizes.
    record_dep(
        dev,
        cb,
        (
            vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
            vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
            vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
            vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR,
        ),
    );
    // SAFETY: `cb` is recording outside a render pass; `pool` has capacity >= `n`;
    // `handles[..n]` are valid BLAS handles built with `ALLOW_COMPACTION`;
    // `dst_buf` has `TRANSFER_DST` usage and space `[dst_off .. dst_off + bytes)`.
    unsafe {
        dev.device
            .cmd_reset_query_pool(cb, pool.handle, 0, n as u32);
        f.cmd_write_acceleration_structures_properties(
            cb,
            &handles[..n],
            vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
            pool.handle,
            0,
        );
        dev.device.cmd_copy_query_pool_results(
            cb,
            pool.handle,
            0,
            n as u32,
            dst_buf,
            dst_off,
            8,
            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
        );
    }
    record_dep(
        dev,
        cb,
        (
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::HOST,
            vk::AccessFlags2::HOST_READ,
        ),
    );
    Ok(Some((mapped as usize, n)))
}

/// Allocates compacted BLASes of the requested `compacted_size`s and records
/// `vkCmdCopyAccelerationStructureKHR(COMPACT)` for each `(src, compacted_size)`
/// pair, followed by a barrier making all compacted structures visible to
/// subsequent TLAS builds and ray queries.
pub fn compact_blas_batch(
    dev: &Device,
    cb: vk::CommandBuffer,
    pairs: &[(&Accel, u64)],
) -> Result<Vec<Accel>> {
    if pairs.is_empty() {
        return Ok(Vec::new());
    }
    let f = accel_fns(dev)?;
    let mut dests = Vec::with_capacity(pairs.len());
    for &(_, size) in pairs {
        match create(
            dev,
            f,
            vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
            size.max(256),
            Mobility::Static,
        ) {
            Ok(a) => dests.push(a),
            Err(e) => {
                for a in dests {
                    destroy(dev, a);
                }
                return Err(e);
            }
        }
    }
    for (&(src, _), dst) in pairs.iter().zip(&dests) {
        let info = vk::CopyAccelerationStructureInfoKHR::default()
            .src(src.handle)
            .dst(dst.handle)
            .mode(vk::CopyAccelerationStructureModeKHR::COMPACT);
        // SAFETY: `cb` is recording outside a render pass; `src` was built
        // with `ALLOW_COMPACTION` and completed on an earlier epoch; `dst`
        // has size >= compacted size and is kept alive by the caller.
        unsafe { f.cmd_copy_acceleration_structure(cb, &info) };
    }
    let dep = if barrier_narrow() {
        BUILD_BARRIER_NARROW
    } else {
        BUILD_BARRIER
    };
    record_dep(dev, cb, dep);
    Ok(dests)
}

fn blas_sizes_flags(
    dev: &Device,
    geometry: &[Geometry],
    flags: vk::BuildAccelerationStructureFlagsKHR,
) -> Result<Sizes> {
    let f = accel_fns(dev)?;
    let (geoms, counts) = triangle_geometries(geometry);
    Ok(Job {
        ty: vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
        flags,
        mode: vk::BuildAccelerationStructureModeKHR::BUILD,
        geoms: &geoms,
        counts: &counts,
        src: vk::AccelerationStructureKHR::null(),
    }
    .sizes(f)
    .into())
}

/// The sizes of a TLAS of `instances` instances. Wave 36 (W36-2, on): the
/// driver's answer kept by (device, flags, count) (`w36::SizesCache`); one
/// TLAS build asked it four or five times (prebuild, in-place room, its
/// checks, its scratch, its postbuild size).
pub fn tlas_sizes(dev: &Device, instances: u32) -> Result<Sizes> {
    if crate::w36::on() {
        static CACHE: OnceLock<crate::w36::SizesCache> = OnceLock::new();
        let key = (dev.device.handle().as_raw(), TLAS_FLAGS.as_raw(), instances);
        let cache = CACHE.get_or_init(|| crate::w36::SizesCache::new(4096));
        let [structure, build_scratch, update_scratch] = cache.get_or(key, || {
            tlas_sizes_asked(dev, instances)
                .map(|s| [s.structure, s.build_scratch, s.update_scratch])
        })?;
        return Ok(Sizes {
            structure,
            build_scratch,
            update_scratch,
        });
    }
    tlas_sizes_asked(dev, instances)
}

/// [`tlas_sizes`] asked of the driver.
fn tlas_sizes_asked(dev: &Device, instances: u32) -> Result<Sizes> {
    let f = accel_fns(dev)?;
    let counts = [instances];
    let geoms = [vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::INSTANCES)
        .geometry(vk::AccelerationStructureGeometryDataKHR {
            instances: vk::AccelerationStructureGeometryInstancesDataKHR::default(),
        })];
    Ok(Job {
        ty: vk::AccelerationStructureTypeKHR::TOP_LEVEL,
        flags: TLAS_FLAGS,
        mode: vk::BuildAccelerationStructureModeKHR::BUILD,
        geoms: &geoms,
        counts: &counts,
        src: vk::AccelerationStructureKHR::null(),
    }
    .sizes(f)
    .into())
}

/// A TLAS with storage for up to `max_instances`, not yet built: the
/// per-frame path makes it once and calls [`rebuild_tlas`] every frame.
pub fn new_tlas(dev: &Device, max_instances: u32) -> Result<Accel> {
    let f = accel_fns(dev)?;
    let counts = [max_instances];
    let geoms = [vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::INSTANCES)
        .geometry(vk::AccelerationStructureGeometryDataKHR {
            instances: vk::AccelerationStructureGeometryInstancesDataKHR::default(),
        })];
    let job = Job {
        ty: vk::AccelerationStructureTypeKHR::TOP_LEVEL,
        flags: TLAS_FLAGS,
        mode: vk::BuildAccelerationStructureModeKHR::BUILD,
        geoms: &geoms,
        counts: &counts,
        src: vk::AccelerationStructureKHR::null(),
    };
    create(
        dev,
        f,
        vk::AccelerationStructureTypeKHR::TOP_LEVEL,
        job.sizes(f).acceleration_structure_size,
        Mobility::Fixed,
    )
}

/// Records a fresh TLAS over `instances` on `cb` and returns it.
pub fn build_tlas(
    dev: &Device,
    cb: vk::CommandBuffer,
    scratch: &mut BuildScratch,
    instances: &[Instance],
) -> Result<Accel> {
    let f = accel_fns(dev)?;
    let tlas = new_tlas(dev, instances.len() as u32)?;
    if let Err(e) = record_tlas(dev, f, cb, scratch, instances, tlas.handle, None) {
        destroy(dev, tlas);
        return Err(e);
    }
    Ok(tlas)
}

/// Records a full rebuild of `tlas` (from [`new_tlas`] or an earlier build)
/// over `instances`. Fails with `Exhausted` if they need more storage than it
/// has. The previous contents must no longer be in use.
pub fn rebuild_tlas(
    dev: &Device,
    cb: vk::CommandBuffer,
    scratch: &mut BuildScratch,
    tlas: &Accel,
    instances: &[Instance],
) -> Result<()> {
    let f = accel_fns(dev)?;
    if tlas.ty != vk::AccelerationStructureTypeKHR::TOP_LEVEL {
        return Err(Error::Other("rebuild_tlas: not a top level".into()));
    }
    record_tlas(dev, f, cb, scratch, instances, tlas.handle, Some(tlas.size))
}

/// Like [`rebuild_tlas`], but the `count` [`vk::AccelerationStructureInstanceKHR`]
/// records are already on the card at `instances_va` (written by an earlier
/// pass of the same command buffer; the caller's barrier makes them visible to
/// `ACCELERATION_STRUCTURE_BUILD_KHR`). `instances_va` must be 16-byte aligned.
/// `storage` must be a top level with room for `count` instances.
pub fn build_tlas_from_buffer(
    dev: &Device,
    cb: vk::CommandBuffer,
    scratch: &mut BuildScratch,
    storage: &Accel,
    instances_va: vk::DeviceAddress,
    count: u32,
) -> Result<()> {
    let f = accel_fns(dev)?;
    if storage.ty != vk::AccelerationStructureTypeKHR::TOP_LEVEL {
        return Err(Error::Other(
            "build_tlas_from_buffer: not a top level".into(),
        ));
    }
    if instances_va & 15 != 0 {
        return Err(Error::Other(format!(
            "build_tlas_from_buffer: instance address {instances_va:#x} not 16-byte aligned"
        )));
    }
    record_tlas_at(
        dev,
        f,
        cb,
        scratch,
        instances_va,
        count,
        storage.handle,
        Some(storage.size),
    )
}

/// One build of [`build_tlases_from_buffers`]: `count` instance records at
/// `instances_va` (as [`build_tlas_from_buffer`] takes them) into `storage`.
#[derive(Clone, Copy)]
pub struct TlasFromBuffer<'a> {
    pub storage: &'a Accel,
    pub instances_va: vk::DeviceAddress,
    pub count: u32,
}

/// What [`build_tlas_from_buffer`] checks of one build before it records
/// anything: a top level, 16-byte aligned instance records, and storage
/// with room for `count` instances.
pub fn check_tlas_from_buffer(dev: &Device, t: &TlasFromBuffer<'_>) -> Result<()> {
    if t.storage.ty != vk::AccelerationStructureTypeKHR::TOP_LEVEL {
        return Err(Error::Other(
            "build_tlases_from_buffers: not a top level".into(),
        ));
    }
    if t.instances_va & 15 != 0 {
        return Err(Error::Other(format!(
            "build_tlases_from_buffers: instance address {:#x} not 16-byte aligned",
            t.instances_va
        )));
    }
    if tlas_sizes(dev, t.count)?.structure > t.storage.size {
        return Err(Error::Exhausted(
            "TLAS storage (instances over its capacity)",
        ));
    }
    Ok(())
}

/// [`build_tlas_from_buffer`] for several TLASes at once: one
/// `vkCmdBuildAccelerationStructuresKHR` call over all of them (the card
/// overlaps the builds instead of running them one after another), each with
/// its own scratch block. The destinations must be distinct (a race inside
/// the one call otherwise; refused) and none may be read by another build of
/// the call (top levels read only instance records and bottom levels). The
/// caller's barrier makes the records visible to the build stage; the next
/// reader needs [`barrier`]. An error records nothing.
pub fn build_tlases_from_buffers(
    dev: &Device,
    cb: vk::CommandBuffer,
    scratch: &mut BuildScratch,
    builds: &[TlasFromBuffer<'_>],
) -> Result<()> {
    if builds.is_empty() {
        return Ok(());
    }
    let f = accel_fns(dev)?;
    for (i, t) in builds.iter().enumerate() {
        check_tlas_from_buffer(dev, t)?;
        if builds[..i]
            .iter()
            .any(|o| o.storage.handle == t.storage.handle)
        {
            return Err(Error::Other(
                "build_tlases_from_buffers: one destination built twice".into(),
            ));
        }
    }
    let geoms: Vec<[vk::AccelerationStructureGeometryKHR<'_>; 1]> = builds
        .iter()
        .map(|t| {
            [vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::INSTANCES)
                .geometry(vk::AccelerationStructureGeometryDataKHR {
                    instances: vk::AccelerationStructureGeometryInstancesDataKHR::default()
                        .array_of_pointers(false)
                        .data(vk::DeviceOrHostAddressConstKHR {
                            device_address: t.instances_va,
                        }),
                })]
        })
        .collect();
    let mut at = Vec::with_capacity(builds.len());
    for t in builds {
        let need = tlas_sizes(dev, t.count)?.build_scratch;
        at.push(scratch.scratch(dev, need)?);
    }
    let infos: Vec<vk::AccelerationStructureBuildGeometryInfoKHR<'_>> = builds
        .iter()
        .zip(&geoms)
        .zip(&at)
        .map(|((t, g), &a)| {
            vk::AccelerationStructureBuildGeometryInfoKHR::default()
                .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
                .flags(TLAS_FLAGS)
                .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                .geometries(g)
                .dst_acceleration_structure(t.storage.handle)
                .scratch_data(vk::DeviceOrHostAddressKHR { device_address: a })
        })
        .collect();
    let ranges: Vec<[vk::AccelerationStructureBuildRangeInfoKHR; 1]> = builds
        .iter()
        .map(|t| {
            [vk::AccelerationStructureBuildRangeInfoKHR {
                primitive_count: t.count,
                primitive_offset: 0,
                first_vertex: 0,
                transform_offset: 0,
            }]
        })
        .collect();
    let range_slices: Vec<&[vk::AccelerationStructureBuildRangeInfoKHR]> =
        ranges.iter().map(|r| r.as_slice()).collect();
    // SAFETY: `cb` is recording outside a render pass; every instance buffer,
    // scratch block and destination is valid and alive for this call, the
    // scratch blocks are distinct (`scratch` bumps) and no destination is
    // written twice (checked above).
    unsafe { f.cmd_build_acceleration_structures(cb, &infos, &range_slices) };
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::bytes_of;
    use crate::shader::pipeline::WithRobustness;
    use crate::testkit::Kit;

    fn inst(custom_index: u32, mask: u8, flags: u32, x: f32) -> Instance {
        Instance {
            transform: [
                [1.0, 0.0, 0.0, x],
                [0.0, 2.0, 0.0, 3.0],
                [0.0, 0.0, 3.0, 4.0],
            ],
            custom_index,
            contribution: 0,
            mask,
            flags: vk::GeometryInstanceFlagsKHR::from_raw(flags),
            blas: 0xabcd_0000_1234_5678,
        }
    }

    /// Wave 36 (W36-1): the one barrier between `{BLAS builds, remap
    /// dispatches}` and the TLAS builds waits for and shows everything the
    /// two barriers it replaces did, and drains no stage it need not.
    #[test]
    fn vk_cpu_w36_merged_rt_barrier_covers_the_build_and_remap_barriers() {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let (ss, sa, ds, da) = W36_MERGED_BARRIER;
        for (bs, ba, bd, bda) in [BUILD_BARRIER, remap::REMAP_BARRIER] {
            assert!(ss.contains(bs) && sa.contains(ba), "{ss:?} {sa:?}");
            assert!(ds.contains(bd) && da.contains(bda), "{ds:?} {da:?}");
        }
        // The BLAS writes and the remapped records: waited for and shown to
        // the TLAS build (and, as `barrier`, to every later stage).
        assert_eq!(ss, S::ACCELERATION_STRUCTURE_BUILD_KHR | S::COMPUTE_SHADER);
        assert_eq!(sa, A::ACCELERATION_STRUCTURE_WRITE_KHR | A::SHADER_WRITE);
        assert!(ds.contains(S::ACCELERATION_STRUCTURE_BUILD_KHR | S::ALL_COMMANDS));
        assert!(da.contains(A::ACCELERATION_STRUCTURE_READ_KHR | A::SHADER_READ));
        assert!(
            da.contains(A::ACCELERATION_STRUCTURE_WRITE_KHR),
            "a refit or rebuild next"
        );
        // Not a drain of every earlier stage (the `ALL_COMMANDS` pre-barrier
        // it also replaces repeated the op's entry barrier).
        assert!(!ss.contains(S::ALL_COMMANDS));
    }

    /// `VICTORY_VK_RT_BARRIER_NARROW`: narrowed RT build and merged barriers
    /// cover AS builds/refits and compute + graphics shader stages without
    /// using `ALL_COMMANDS`.
    #[test]
    fn vk_cpu_rt_barrier_narrow_covers_as_and_shaders() {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        for (name, (ss, sa, ds, da)) in [
            ("build", BUILD_BARRIER_NARROW),
            ("merged", W36_MERGED_BARRIER_NARROW),
        ] {
            assert!(!ss.contains(S::ALL_COMMANDS), "{name}: src ALL_COMMANDS");
            assert!(!ds.contains(S::ALL_COMMANDS), "{name}: dst ALL_COMMANDS");
            assert!(
                ds.contains(
                    S::ACCELERATION_STRUCTURE_BUILD_KHR | S::COMPUTE_SHADER | S::ALL_GRAPHICS
                ),
                "{name}: missing consumer stages {ds:?}"
            );
            assert!(
                da.contains(
                    A::ACCELERATION_STRUCTURE_READ_KHR | A::ACCELERATION_STRUCTURE_WRITE_KHR
                ),
                "{name}: missing AS accesses {da:?}"
            );
            assert!(
                sa.contains(A::ACCELERATION_STRUCTURE_WRITE_KHR),
                "{name}: missing AS write src {sa:?}"
            );
        }
    }

    /// What a structure build op records, for [`op_trace`].
    #[derive(Clone, Copy, Debug)]
    enum Part {
        /// A BLAS batch that built something.
        Blas,
        /// A TLAS run that records its remaps and builds.
        Run,
        /// ... that gives up before any remap dispatch.
        RunNoRemaps,
        /// ... whose build call fails after its remaps (records nothing).
        RunBuildFails,
    }

    /// A write not yet seen by everything after it: its stage and access,
    /// and the (stages, accesses) barriers since made it visible to.
    struct Write {
        stage: vk::PipelineStageFlags2,
        access: vk::AccessFlags2,
        seen_by: Vec<(vk::PipelineStageFlags2, vk::AccessFlags2)>,
    }

    /// The card's view of an op: barriers recorded, the writes since, and
    /// every read checked against them.
    #[derive(Default)]
    struct Card {
        barriers: Vec<OpBarrier>,
        blas: Vec<Write>,
        remap: Vec<Write>,
        tlas: Vec<Write>,
    }

    impl Card {
        fn barrier(&mut self, b: Option<OpBarrier>) {
            let Some(b) = b else { return };
            self.barriers.push(b);
            self.dep(b.dep());
        }

        fn dep(&mut self, (ss, sa, ds, da): Dep) {
            use vk::AccessFlags2 as A;
            use vk::PipelineStageFlags2 as S;
            for w in self
                .blas
                .iter_mut()
                .chain(&mut self.remap)
                .chain(&mut self.tlas)
            {
                let stage = ss.contains(S::ALL_COMMANDS) || ss.contains(w.stage);
                let access = sa.contains(A::MEMORY_WRITE) || sa.contains(w.access);
                if stage && access {
                    w.seen_by.push((ds, da));
                }
            }
        }

        fn write(stage: vk::PipelineStageFlags2, access: vk::AccessFlags2) -> Write {
            Write {
                stage,
                access,
                seen_by: Vec::new(),
            }
        }

        /// Whether every write of `ws` is visible to `stage`'s `access`.
        fn seen(ws: &[Write], stage: vk::PipelineStageFlags2, access: vk::AccessFlags2) -> bool {
            use vk::AccessFlags2 as A;
            use vk::PipelineStageFlags2 as S;
            let graphics = S::VERTEX_SHADER
                | S::TESSELLATION_CONTROL_SHADER
                | S::TESSELLATION_EVALUATION_SHADER
                | S::GEOMETRY_SHADER
                | S::FRAGMENT_SHADER
                | S::TASK_SHADER_EXT
                | S::MESH_SHADER_EXT;
            ws.iter().all(|w| {
                w.seen_by.iter().any(|&(ds, da)| {
                    (ds.contains(S::ALL_COMMANDS)
                        || ds.contains(stage)
                        || (ds.contains(S::ALL_GRAPHICS) && graphics.contains(stage)))
                        && (da.contains(A::MEMORY_READ) || da.contains(access))
                })
            })
        }
    }

    /// Drives [`OpBarriers`] through `parts` as `VkRtManager::execute_op`
    /// and `build_tlas_batch` do, checking each read: the barriers recorded.
    fn op_trace(w36: bool, parts: &[Part]) -> Vec<OpBarrier> {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let (build, cs) = (S::ACCELERATION_STRUCTURE_BUILD_KHR, S::COMPUTE_SHADER);
        let mut bars = OpBarriers::new(w36);
        let mut card = Card::default();
        for (n, p) in parts.iter().enumerate() {
            let at = format!("w36 {w36} part {n} {p:?} of {parts:?}");
            match p {
                Part::Blas => {
                    // A refit's source, an in-place rebuild: earlier BLAS
                    // writes are read and written over.
                    assert!(
                        Card::seen(&card.blas, build, A::ACCELERATION_STRUCTURE_READ_KHR),
                        "{at}"
                    );
                    assert!(
                        Card::seen(&card.blas, build, A::ACCELERATION_STRUCTURE_WRITE_KHR),
                        "{at}"
                    );
                    card.blas
                        .push(Card::write(build, A::ACCELERATION_STRUCTURE_WRITE_KHR));
                    bars.blas_built();
                }
                Part::Run | Part::RunNoRemaps | Part::RunBuildFails => {
                    card.barrier(bars.tlas_run_begins());
                    if !matches!(p, Part::RunNoRemaps) {
                        card.barrier(bars.before_remaps());
                        card.remap.clear();
                        card.remap.push(Card::write(cs, A::SHADER_WRITE));
                        card.barrier(Some(bars.after_remaps()));
                    }
                    if matches!(p, Part::Run) {
                        // The builds read every BLAS and the remapped records.
                        assert!(
                            Card::seen(&card.blas, build, A::ACCELERATION_STRUCTURE_READ_KHR),
                            "{at}: BLAS before the TLAS build"
                        );
                        assert!(
                            Card::seen(&card.remap, build, A::SHADER_READ),
                            "{at}: records before the TLAS build"
                        );
                        card.tlas
                            .push(Card::write(build, A::ACCELERATION_STRUCTURE_WRITE_KHR));
                        // `build_tlas_batch`'s own barrier after the builds.
                        card.dep(BUILD_BARRIER);
                    }
                    card.barrier(bars.tlas_run_ends());
                }
            }
        }
        card.barrier(bars.op_ends());
        // After the op, any stage may trace through them.
        for ws in [&card.blas, &card.tlas] {
            assert!(
                Card::seen(ws, S::FRAGMENT_SHADER, A::ACCELERATION_STRUCTURE_READ_KHR),
                "w36 {w36} {parts:?}: structures after the op"
            );
        }
        card.barriers
    }

    /// Wave 36 (W36-1): the barriers of a structure build op, off and on:
    /// off as 24341385d recorded them; on, fewer, and every BLAS build,
    /// remap dispatch and TLAS build still ordered before what reads it.
    #[test]
    fn vk_cpu_w36_rt_op_barrier_plan_keeps_every_build_ordered() {
        use OpBarrier::{Build, Merged, PreRemap, Remap};
        use Part::*;
        let cases: &[(&[Part], &[OpBarrier], &[OpBarrier])] = &[
            (&[Blas, Run], &[Build, PreRemap, Remap], &[Merged]),
            (&[Run], &[PreRemap, Remap], &[Remap]),
            (&[Blas], &[Build], &[Build]),
            (
                &[Blas, Run, Blas, Run],
                &[Build, PreRemap, Remap, Build, PreRemap, Remap],
                &[Merged, Merged],
            ),
            (
                &[Blas, RunNoRemaps, Blas, Run],
                &[Build, Build, PreRemap, Remap],
                &[Build, Merged],
            ),
            (
                &[Blas, RunBuildFails, Blas],
                &[Build, PreRemap, Remap, Build],
                &[Merged, Build],
            ),
            (
                &[Blas, Run, Run],
                &[Build, PreRemap, Remap, PreRemap, Remap],
                &[Merged, Remap],
            ),
            (&[Run, Blas], &[PreRemap, Remap, Build], &[Remap, Build]),
        ];
        for (parts, off, on) in cases {
            assert_eq!(op_trace(false, parts), *off, "off {parts:?}");
            assert_eq!(op_trace(true, parts), *on, "on {parts:?}");
            assert!(on.len() <= off.len());
        }
    }

    #[test]
    fn vk_cpu_instance_record_packs_like_the_console_record() {
        let r = instance_record(&inst(0x00ab_cdef, 0x5a, 0x05, 7.0)).unwrap();
        assert_eq!(
            r.transform.matrix,
            [1.0, 0.0, 0.0, 7.0, 0.0, 2.0, 0.0, 3.0, 0.0, 0.0, 3.0, 4.0]
        );
        assert_eq!(r.instance_custom_index_and_mask.low_24(), 0x00ab_cdef);
        assert_eq!(r.instance_custom_index_and_mask.high_8(), 0x5a);
        assert_eq!(
            r.instance_shader_binding_table_record_offset_and_flags
                .low_24(),
            0
        );
        assert_eq!(
            r.instance_shader_binding_table_record_offset_and_flags
                .high_8(),
            0x05
        );
        // SAFETY: plain-old-data union read of the handle.
        assert_eq!(
            unsafe { r.acceleration_structure_reference.device_handle },
            0xabcd_0000_1234_5678
        );
        assert_eq!(size_of::<vk::AccelerationStructureInstanceKHR>(), 64);
        // Fields the record cannot hold are refused, not truncated.
        assert!(instance_record(&inst(1 << 24, 0xff, 0, 0.0)).is_err());
        assert!(instance_record(&inst(0, 0xff, 0x100, 0.0)).is_err());
    }

    #[test]
    fn vk_cpu_instance_record_packs_the_contribution_in_the_low_24_bits() {
        let mut i = inst(5, 0xff, 0x03, 0.0);
        i.contribution = 0x00fe_dcba;
        let r = instance_record(&i).unwrap();
        let w = r.instance_shader_binding_table_record_offset_and_flags;
        assert_eq!(w.low_24(), 0x00fe_dcba);
        assert_eq!(w.high_8(), 0x03);
        assert_eq!(r.instance_custom_index_and_mask.low_24(), 5);
        i.contribution = 1 << 24;
        assert!(instance_record(&i).is_err());
    }

    #[test]
    fn vk_cpu_bump_aligns_and_stops_at_the_end() {
        // A chunk at 0x1010 of 1,000 bytes.
        assert_eq!(bump(0x1010, 1000, 0, 100, 256), Some((240, 340)));
        assert_eq!(bump(0x1010, 1000, 340, 100, 256), Some((496, 596)));
        assert_eq!(bump(0x1010, 1000, 596, 100, 256), Some((752, 852)));
        // The next aligned start (1008) leaves no room.
        assert_eq!(bump(0x1010, 1000, 852, 100, 256), None);
        assert_eq!(bump(0x1000, 1000, 0, 1000, 256), Some((0, 1000)));
        assert_eq!(bump(0x1000, 1000, 0, 1001, 256), None);
        assert_eq!(bump(u64::MAX - 8, 1000, 0, 10, 256), None);
    }

    #[test]
    fn vk_cpu_stock_takes_the_smallest_fit_and_sheds_the_oldest() {
        let sizes = [2u64 << 20, 8 << 20, 4 << 20, 2 << 20];
        // The smallest chunk that holds the block (the first of equals).
        assert_eq!(smallest_fit(sizes.iter().copied(), 1 << 20), Some(0));
        assert_eq!(smallest_fit(sizes.iter().copied(), 3 << 20), Some(2));
        assert_eq!(smallest_fit(sizes.iter().copied(), 8 << 20), Some(1));
        assert_eq!(smallest_fit(sizes.iter().copied(), (8 << 20) + 1), None);
        assert_eq!(smallest_fit(std::iter::empty(), 1), None);
        // Over the cap, the least recently given back goes first.
        assert_eq!(oldest([5u64, 2, 9].into_iter()), Some(1));
        assert_eq!(oldest(std::iter::empty()), None);
    }

    /// vk-tic-rt-alloc-opt: a few size classes, so a kept chunk fits the
    /// next block of its class.
    #[test]
    fn vk_cpu_chunk_bytes_rounds_to_size_classes() {
        const K: u64 = 1 << 10;
        const M: u64 = 1 << 20;
        assert_eq!(
            chunk_bytes(1, 256 * K),
            256 * K,
            "at least the pool's minimum"
        );
        assert_eq!(chunk_bytes(256 * K, 256 * K), 256 * K);
        assert_eq!(chunk_bytes(256 * K + 1, 256 * K), 512 * K);
        assert_eq!(
            chunk_bytes(300 * K, 256 * K),
            512 * K,
            "run 1882's TLAS stages"
        );
        assert_eq!(chunk_bytes(3 * M, 2 * M), 4 * M);
        assert_eq!(chunk_bytes(32 * M, 2 * M), 32 * M);
        assert_eq!(
            chunk_bytes(32 * M + 1, 2 * M),
            40 * M,
            "past 32 MiB, 8 MiB steps"
        );
        assert_eq!(chunk_bytes(0, 0), 1);
        assert_eq!(chunk_bytes(u64::MAX - 3, 0), u64::MAX - 3, "no overflow");
        for need in [1, 4095, 300 * K, 5 * M + 7, 77 * M] {
            assert!(chunk_bytes(need, 256 * K) >= need);
        }
    }

    /// vk-tic-rt-alloc-opt (run 1882): a stock full of small chunks keeps a
    /// larger chunk that is in use, instead of freeing it at once as the
    /// largest. The chunk that is in use is given back last every time.
    #[test]
    fn vk_cpu_stock_keeps_the_size_in_use_and_sheds_stale_chunks() {
        const K: u64 = 1 << 10;
        let cap = 32 * 256 * K; // 32 chunks of 256 KiB
        let mut kept: Kept<u32> = Kept::new();
        assert!(kept.give((0..32).map(|i| (i, 256 * K)), cap).is_empty());
        assert_eq!(kept.len(), 32);
        // A 300 KiB block misses every kept chunk.
        assert!(kept.take(300 * K).is_none());
        // Its new 512 KiB chunk comes back; the stock sheds the oldest small
        // chunks to stay under the cap, not the new one.
        let shed = kept.give([(100, chunk_bytes(300 * K, 256 * K))], cap);
        assert_eq!(shed, vec![0, 1], "the two least recently given back");
        assert!(kept.bytes() <= cap);
        // From then on the same block reuses it, with no new allocation.
        for _ in 0..100 {
            let (id, size) = kept.take(300 * K).expect("the 512 KiB chunk is kept");
            assert_eq!((id, size), (100, 512 * K));
            assert!(kept.give([(id, size)], cap).is_empty(), "nothing to shed");
        }
        // Small blocks still take the smallest fit.
        assert_eq!(kept.take(100 * K).map(|c| c.1), Some(256 * K));
    }

    /// One chunk over the cap alone is freed at once; misses are counted as
    /// "none big enough" or "none kept".
    #[test]
    fn vk_cpu_stock_frees_a_chunk_over_the_cap_alone() {
        let mut kept: Kept<u32> = Kept::new();
        assert_eq!(kept.give([(7, 100)], 64), vec![7]);
        assert_eq!(kept.len(), 0);
        assert!(kept.take(1).is_none());
        assert!(kept.give([(1, 32), (2, 32)], 64).is_empty());
        assert!(kept.take(33).is_none());
        assert_eq!(kept.take(32).map(|c| c.1), Some(32));
    }

    /// The build-size key ignores addresses and keeps everything the size
    /// query reads.
    #[test]
    fn vk_cpu_sizes_key_ignores_addresses_only() {
        let g = Geometry {
            vertices: 0x1000,
            vertex_stride: 12,
            vertex_format: vk::Format::R32G32B32_SFLOAT,
            max_vertex: 99,
            indices: Some((0x2000, vk::IndexType::UINT16)),
            triangles: 40,
            opaque: true,
            no_duplicate_any_hit: false,
            transform: None,
        };
        let f = BLAS_STATIC_FLAGS;
        let key = |f, g: &[Geometry]| {
            let mut key = SizesKey::default();
            key.set(BLAS_UPDATABLE_FLAGS, &[g[0], g[0], g[0]]);
            key.set(f, g);
            key
        };
        let k = |g: Geometry| key(f, &[g]);
        let moved = Geometry {
            vertices: 0x9000,
            indices: Some((0xA000, vk::IndexType::UINT16)),
            ..g
        };
        assert!(k(g) == k(moved));
        let with_tx = Geometry {
            transform: Some(0x3000),
            ..g
        };
        assert!(
            k(with_tx)
                == k(Geometry {
                    transform: Some(16),
                    ..g
                }),
            "a transform's address is not the shape"
        );
        for other in [
            with_tx,
            Geometry { triangles: 41, ..g },
            Geometry {
                max_vertex: 100,
                ..g
            },
            Geometry { opaque: false, ..g },
            Geometry {
                indices: Some((0x2000, vk::IndexType::UINT32)),
                ..g
            },
            Geometry { indices: None, ..g },
            Geometry {
                vertex_format: vk::Format::R16G16B16A16_SFLOAT,
                ..g
            },
            Geometry {
                vertex_stride: 16,
                ..g
            },
        ] {
            assert!(k(g) != k(other));
        }
        assert!(key(BLAS_UPDATABLE_FLAGS, &[g]) != k(g));
        assert!(key(f, &[g, g]) != k(g));
    }

    #[test]
    fn vk_cpu_accel_free_list_coalesces_and_reuses() {
        let mut fl = AccelFreeList::new(1024);
        assert_eq!(fl.alloc(256), Some(0));
        assert_eq!(fl.alloc(512), Some(256));
        assert_eq!(fl.alloc(256), Some(768));
        assert_eq!(fl.alloc(256), None);
        assert_eq!(fl.live, 3);
        // Free first and last (non-adjacent).
        fl.free(0, 256);
        fl.free(768, 256);
        assert_eq!(fl.free, vec![(0, 256), (768, 256)]);
        // Free middle: should coalesce all three back into (0, 1024).
        fl.free(256, 512);
        assert_eq!(fl.live, 0);
        assert_eq!(fl.free, vec![(0, 1024)]);
        // Re-allocate full span.
        assert_eq!(fl.alloc(1024), Some(0));
        assert_eq!(fl.live, 1);
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(in crate::rt) struct Push {
        pub(in crate::rt) tlas: u64,
        pub(in crate::rt) out: u64,
        pub(in crate::rt) count: u32,
        pub(in crate::rt) side: u32,
        pub(in crate::rt) spacing: f32,
        pub(in crate::rt) pad: u32,
    }

    pub(in crate::rt) const MISS: (u32, u32) = (!0, 0);
    pub(in crate::rt) const T10: u32 = 10.0f32.to_bits();

    /// A ray-query compute pass over `tlas`: rays 0..4 of the 2-wide grid.
    pub(in crate::rt) fn trace(
        dev: &Device,
        cb: vk::CommandBuffer,
        pipe: vk::Pipeline,
        layout: vk::PipelineLayout,
        tlas: &Accel,
        out: &Buf,
    ) {
        let pc = Push {
            tlas: tlas.address,
            out: out.address,
            count: 4,
            side: 2,
            spacing: 2.0,
            pad: 0,
        };
        // SAFETY: recording; everything is ours.
        unsafe {
            dev.device
                .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
            dev.device.cmd_push_constants(
                cb,
                layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytes_of(&pc),
            );
            dev.device.cmd_dispatch(cb, 1, 1, 1);
        }
        dev.host_read_barrier(cb);
    }

    pub(in crate::rt) fn results(out: &Buf) -> Vec<(u32, u32)> {
        out.words().chunks_exact(2).map(|w| (w[0], w[1])).collect()
    }

    /// V0.4's ray-query check through `build_blas` / `build_tlas`: one
    /// triangle, three instances of it on a 2-unit grid (cells 0, 1, 2 of 4);
    /// a ray straight down each cell hits its instance at t = 10 and cell 3
    /// (no instance) misses. Then the triangle is moved by `refit_blas` and the
    /// TLAS rebuilt in place: only cell 3's ray, now over instance 1's moved
    /// triangle, hits.
    #[test]
    fn vk_gpu_ray_query_hits_the_built_triangle() {
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        if !supported(dev) {
            eprintln!("SKIPPED: no ray query on this card");
            return;
        }
        let d = &dev.device;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        // The triangle (0,0,0) (1,0,0) (0,1,0) facing +z.
        let vb = dev
            .buffer(
                36,
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                    | vk::BufferUsageFlags::STORAGE_BUFFER,
                host,
            )
            .unwrap();
        let set_y = |dy: f32| {
            let v = [0.0, dy, 0.0, 1.0, dy, 0.0, 0.0, 1.0 + dy, 0.0f32];
            for (w, f) in vb.words().iter_mut().zip(v) {
                *w = f.to_bits();
            }
        };
        set_y(0.0);
        let geometry = [Geometry {
            vertices: vb.address,
            vertex_stride: 12,
            vertex_format: vk::Format::R32G32B32_SFLOAT,
            max_vertex: 2,
            indices: None,
            triangles: 1,
            opaque: true,
            no_duplicate_any_hit: false,
            transform: None,
        }];
        let instances: Vec<Instance> = (0..3u32)
            .map(|i| Instance {
                transform: [
                    [1.0, 0.0, 0.0, (i % 2) as f32 * 2.0],
                    [0.0, 1.0, 0.0, (i / 2) as f32 * 2.0],
                    [0.0, 0.0, 1.0, 0.0],
                ],
                custom_index: 100 + i,
                contribution: 0,
                mask: 0xff,
                flags: vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE,
                blas: 0,
            })
            .collect();
        let out = dev
            .buffer(4 * 8, vk::BufferUsageFlags::STORAGE_BUFFER, host)
            .unwrap();

        // The compute pipeline: push block only, the TLAS by address.
        let words = rayq_spv::RAYQ_COMP;
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let module = dev.shader_module(&bytes).unwrap();
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(size_of::<Push>() as u32)];
        // Not robust (D3): the program reads only its push block and the TLAS.
        let mut rob = crate::shader::pipeline::robustness(false);
        // SAFETY: valid create infos; `rob` and the module outlive the call.
        let (layout, pipe) = unsafe {
            let layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
                    None,
                )
                .unwrap();
            let ci = [vk::ComputePipelineCreateInfo::default()
                .stage(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::COMPUTE)
                        .module(module)
                        .name(c"main")
                        .with_robustness(&mut rob),
                )
                .layout(layout)];
            let pipe = d
                .create_compute_pipelines(vk::PipelineCache::null(), &ci, None)
                .map_err(|(_, e)| e)
                .unwrap()[0];
            (layout, pipe)
        };

        let mut scratch = BuildScratch::new(dev);
        // Frame 1: build everything and trace.
        let mut built = None;
        dev.once(|cb| {
            built = Some((|| -> Result<(Accel, Accel)> {
                let blas = build_blas(dev, cb, &mut scratch, &geometry)?;
                barrier(dev, cb);
                let mut inst = instances.clone();
                for i in &mut inst {
                    i.blas = blas.address;
                }
                let tlas = build_tlas(dev, cb, &mut scratch, &inst)?;
                barrier(dev, cb);
                trace(dev, cb, pipe, layout, &tlas, &out);
                Ok((blas, tlas))
            })());
        })
        .unwrap();
        let (blas, tlas) = built.unwrap().unwrap();
        assert_eq!(
            results(&out),
            [(0, T10), (1, T10), (2, T10), MISS],
            "the built triangle: cells 0..3 hit instances 0, 1, 2 at t = 10, cell 3 misses"
        );
        let (held_scratch, held_inst) = scratch.bytes();
        assert!(held_scratch > 0 && held_inst > 0);
        scratch.reset();

        // Frame 2: move the triangle up by 2 (instance 1's now covers cell 3),
        // refit in place, rebuild the TLAS in place, trace again.
        set_y(2.0);
        out.words().fill(0);
        let mut done = None;
        dev.once(|cb| {
            done = Some((|| -> Result<()> {
                refit_blas(dev, cb, &mut scratch, &blas, &geometry)?;
                barrier(dev, cb);
                let mut inst = instances.clone();
                for i in &mut inst {
                    i.blas = blas.address;
                }
                rebuild_tlas(dev, cb, &mut scratch, &tlas, &inst)?;
                barrier(dev, cb);
                trace(dev, cb, pipe, layout, &tlas, &out);
                Ok(())
            })());
        })
        .unwrap();
        done.unwrap().unwrap();
        assert_eq!(
            results(&out),
            [MISS, MISS, (0, T10), (1, T10)],
            "after the refit (+2 in Y), instance 0 covers cell 2 (0,2) and instance 1 covers cell 3 (2,2)"
        );
        // The scratch is reused, not grown.
        assert_eq!(scratch.bytes(), (held_scratch, held_inst));
        // A TLAS cannot take more instances than it was made for.
        let small = new_tlas(dev, 1).unwrap();
        let many = vec![instances[0]; 4096];
        let mut over = None;
        dev.once(|cb| {
            over = Some(rebuild_tlas(dev, cb, &mut scratch, &small, &many));
        })
        .unwrap();
        assert!(matches!(over.unwrap(), Err(Error::Exhausted(_))));

        destroy(dev, small);
        destroy(dev, tlas);
        destroy(dev, blas);
        scratch.destroy(dev);
        // SAFETY: the card is idle (`once` waits).
        unsafe {
            d.destroy_pipeline(pipe, None);
            d.destroy_pipeline_layout(layout, None);
            d.destroy_shader_module(module, None);
        }
        dev.free(&out);
        dev.free(&vb);
        k.vvl_check().unwrap();
    }

    /// A geometry's `transformData` (a row-major 3x4 matrix, the console
    /// descriptor's `Transform3x4`): the triangle (0,0,0) (1,0,0) (0,1,0) of
    /// one identity instance, its BLAS built with a translation (+2, 0, +1),
    /// answers only the ray of cell 1 (x = 2.25), at t = 9 (the triangle at
    /// z = 1), and cell 0 (where the untransformed triangle is) misses. A
    /// refit with the matrix moved to (0, +2, +1) answers cell 2 instead.
    #[test]
    fn vk_gpu_blas_transform3x4_moves_hit_point() {
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        if !supported(dev) {
            eprintln!("SKIPPED: no ray query on this card");
            return;
        }
        let d = &dev.device;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let input = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
            | vk::BufferUsageFlags::STORAGE_BUFFER;
        let vb = dev.buffer(36, input, host).unwrap();
        let v = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0f32];
        for (w, f) in vb.words().iter_mut().zip(v) {
            *w = f.to_bits();
        }
        let tx = dev.buffer(48, input, host).unwrap();
        assert_eq!(tx.address % 16, 0, "transformData is 16-byte aligned");
        let set_tx = |dx: f32, dy: f32, dz: f32| {
            let m = [
                1.0, 0.0, 0.0, dx, //
                0.0, 1.0, 0.0, dy, //
                0.0, 0.0, 1.0, dz,
            ];
            for (w, f) in tx.words().iter_mut().zip(m) {
                *w = f32::to_bits(f);
            }
        };
        set_tx(2.0, 0.0, 1.0);
        let geometry = [Geometry {
            vertices: vb.address,
            vertex_stride: 12,
            vertex_format: vk::Format::R32G32B32_SFLOAT,
            max_vertex: 2,
            indices: None,
            triangles: 1,
            opaque: true,
            no_duplicate_any_hit: false,
            transform: Some(tx.address),
        }];
        let instance = Instance {
            transform: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            custom_index: 7,
            contribution: 0,
            mask: 0xff,
            flags: vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE,
            blas: 0,
        };
        let out = dev
            .buffer(4 * 8, vk::BufferUsageFlags::STORAGE_BUFFER, host)
            .unwrap();
        let words = rayq_spv::RAYQ_COMP;
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let module = dev.shader_module(&bytes).unwrap();
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(size_of::<Push>() as u32)];
        let mut rob = crate::shader::pipeline::robustness(false);
        // SAFETY: valid create infos; `rob` and the module outlive the call.
        let (layout, pipe) = unsafe {
            let layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
                    None,
                )
                .unwrap();
            let ci = [vk::ComputePipelineCreateInfo::default()
                .stage(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::COMPUTE)
                        .module(module)
                        .name(c"main")
                        .with_robustness(&mut rob),
                )
                .layout(layout)];
            let pipe = d
                .create_compute_pipelines(vk::PipelineCache::null(), &ci, None)
                .map_err(|(_, e)| e)
                .unwrap()[0];
            (layout, pipe)
        };
        const T9: u32 = 9.0f32.to_bits();

        let mut scratch = BuildScratch::new(dev);
        let mut built = None;
        dev.once(|cb| {
            built = Some((|| -> Result<(Accel, Accel)> {
                let blas = build_blas(dev, cb, &mut scratch, &geometry)?;
                barrier(dev, cb);
                let inst = [Instance {
                    blas: blas.address,
                    ..instance
                }];
                let tlas = build_tlas(dev, cb, &mut scratch, &inst)?;
                barrier(dev, cb);
                trace(dev, cb, pipe, layout, &tlas, &out);
                Ok((blas, tlas))
            })());
        })
        .unwrap();
        let (blas, tlas) = built.unwrap().unwrap();
        assert_eq!(
            results(&out),
            [MISS, (0, T9), MISS, MISS],
            "translated by (+2, 0, +1): only cell 1 hits, at t = 9; cell 0 (untransformed) misses"
        );
        scratch.reset();

        // A refit reads the matrix again.
        set_tx(0.0, 2.0, 1.0);
        out.words().fill(0);
        let mut done = None;
        dev.once(|cb| {
            done = Some((|| -> Result<()> {
                refit_blas(dev, cb, &mut scratch, &blas, &geometry)?;
                barrier(dev, cb);
                let inst = [Instance {
                    blas: blas.address,
                    ..instance
                }];
                rebuild_tlas(dev, cb, &mut scratch, &tlas, &inst)?;
                barrier(dev, cb);
                trace(dev, cb, pipe, layout, &tlas, &out);
                Ok(())
            })());
        })
        .unwrap();
        done.unwrap().unwrap();
        assert_eq!(
            results(&out),
            [MISS, MISS, (0, T9), MISS],
            "after the refit with (0, +2, +1): only cell 2 hits"
        );

        destroy(dev, tlas);
        destroy(dev, blas);
        scratch.destroy(dev);
        // SAFETY: the card is idle (`once` waits).
        unsafe {
            d.destroy_pipeline(pipe, None);
            d.destroy_pipeline_layout(layout, None);
            d.destroy_shader_module(module, None);
        }
        dev.free(&out);
        dev.free(&tx);
        dev.free(&vb);
        k.vvl_check().unwrap();
    }

    /// Wave 16A: build input in card memory. The triangle's positions and
    /// indices are written by the host into [`BuildScratch::stage_bar`]
    /// blocks (resizable BAR); one TLAS reads its instance records from a
    /// `stage_bar` block the host wrote, the other from a
    /// [`BuildScratch::stage_device`] block the card filled by a copy (no
    /// host mapping). Both answer the rays as the host-staged builds do. The
    /// blocks come from a stock and go back to it.
    #[test]
    fn vk_gpu_card_memory_inputs_feed_the_builds() {
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        if !supported(dev) {
            eprintln!("SKIPPED: no ray query on this card");
            return;
        }
        if !bar_usable(dev) {
            eprintln!("SKIPPED: no resizable-BAR memory on this card");
            return;
        }
        let d = &dev.device;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let instances: Vec<Instance> = (0..3u32)
            .map(|i| Instance {
                transform: [
                    [1.0, 0.0, 0.0, (i % 2) as f32 * 2.0],
                    [0.0, 1.0, 0.0, (i / 2) as f32 * 2.0],
                    [0.0, 0.0, 1.0, 0.0],
                ],
                custom_index: 100 + i,
                contribution: 0,
                mask: 0xff,
                flags: vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE,
                blas: 0,
            })
            .collect();
        let out_a = dev
            .buffer(4 * 8, vk::BufferUsageFlags::STORAGE_BUFFER, host)
            .unwrap();
        let out_b = dev
            .buffer(4 * 8, vk::BufferUsageFlags::STORAGE_BUFFER, host)
            .unwrap();
        let records_bytes = 3 * size_of::<vk::AccelerationStructureInstanceKHR>() as u64;
        let upload = dev
            .buffer(records_bytes, vk::BufferUsageFlags::TRANSFER_SRC, host)
            .unwrap();

        let words = rayq_spv::RAYQ_COMP;
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let module = dev.shader_module(&bytes).unwrap();
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(size_of::<Push>() as u32)];
        let mut rob = crate::shader::pipeline::robustness(false);
        // SAFETY: valid create infos; `rob` and the module outlive the call.
        let (layout, pipe) = unsafe {
            let layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
                    None,
                )
                .unwrap();
            let ci = [vk::ComputePipelineCreateInfo::default()
                .stage(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::COMPUTE)
                        .module(module)
                        .name(c"main")
                        .with_robustness(&mut rob),
                )
                .layout(layout)];
            let pipe = d
                .create_compute_pipelines(vk::PipelineCache::null(), &ci, None)
                .map_err(|(_, e)| e)
                .unwrap()[0];
            (layout, pipe)
        };
        let stock = Arc::new(ScratchStock::new(dev, 64 << 20, 16 << 20));
        let mut scratch = BuildScratch::with_stock(stock.clone());
        let tlas_a = new_tlas(dev, 3).unwrap();
        let tlas_b = new_tlas(dev, 3).unwrap();
        let mut built = None;
        dev.once(|cb| {
            built = Some((|| -> Result<Accel> {
                // The triangle (0,0,0) (1,0,0) (0,1,0), indexed, in card memory.
                let (v_at, v_map) = scratch.stage_bar(dev, 36, 16)?;
                let (i_at, i_map) = scratch.stage_bar(dev, 8, 16)?;
                let v = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0f32];
                let ix = [0u16, 1, 2, 0];
                // SAFETY: 36 and 8 bytes of the blocks' mappings, written once.
                unsafe {
                    std::ptr::copy_nonoverlapping(v.as_ptr().cast::<u8>(), v_map, 36);
                    std::ptr::copy_nonoverlapping(ix.as_ptr().cast::<u8>(), i_map, 8);
                }
                let geometry = [Geometry {
                    vertices: v_at,
                    vertex_stride: 12,
                    vertex_format: vk::Format::R32G32B32_SFLOAT,
                    max_vertex: 2,
                    indices: Some((i_at, vk::IndexType::UINT16)),
                    triangles: 1,
                    opaque: true,
                    no_duplicate_any_hit: false,
                    transform: None,
                }];
                let blas = build_blas(dev, cb, &mut scratch, &geometry)?;
                barrier(dev, cb);
                let records: Vec<vk::AccelerationStructureInstanceKHR> = instances
                    .iter()
                    .map(|i| {
                        instance_record(&Instance {
                            blas: blas.address,
                            ..*i
                        })
                    })
                    .collect::<Result<_>>()?;
                // SAFETY: plain records, `records_bytes` of them.
                let raw = unsafe {
                    std::slice::from_raw_parts(
                        records.as_ptr().cast::<u8>(),
                        records_bytes as usize,
                    )
                };
                // A: the host writes the records into card memory.
                let (a_at, a_map) = scratch.stage_bar(dev, records_bytes, 16)?;
                // SAFETY: `records_bytes` of the block's mapping.
                unsafe { std::ptr::copy_nonoverlapping(raw.as_ptr(), a_map, raw.len()) };
                // B: the card copies them into memory the host never maps.
                // SAFETY: `records_bytes` of the upload buffer's mapping.
                unsafe {
                    std::ptr::copy_nonoverlapping(raw.as_ptr(), upload.mapped, raw.len());
                }
                let (b_buf, b_off, b_at) = scratch.stage_device_in(dev, records_bytes, 16)?;
                assert_ne!(b_buf, vk::Buffer::null(), "a device-local block");
                let region = [vk::BufferCopy::default()
                    .src_offset(0)
                    .dst_offset(b_off)
                    .size(records_bytes)];
                let mb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
                    .dst_access_mask(vk::AccessFlags2::SHADER_READ)];
                // SAFETY: recording; both buffers live until the wait.
                unsafe {
                    d.cmd_copy_buffer(cb, upload.buffer, b_buf, &region);
                    d.cmd_pipeline_barrier2(
                        cb,
                        &vk::DependencyInfo::default().memory_barriers(&mb),
                    );
                }
                build_tlas_from_buffer(dev, cb, &mut scratch, &tlas_a, a_at, 3)?;
                build_tlas_from_buffer(dev, cb, &mut scratch, &tlas_b, b_at, 3)?;
                barrier(dev, cb);
                trace(dev, cb, pipe, layout, &tlas_a, &out_a);
                trace(dev, cb, pipe, layout, &tlas_b, &out_b);
                Ok(blas)
            })());
        })
        .unwrap();
        let blas = built.unwrap().unwrap();
        let want = [(0, T10), (1, T10), (2, T10), MISS];
        assert_eq!(results(&out_a), want, "records the host wrote into BAR");
        assert_eq!(
            results(&out_b),
            want,
            "records the card copied into device memory"
        );
        let (card_bytes, _) = scratch.bytes();
        assert!(card_bytes > 0);
        scratch.recycle(dev);
        let (stock_card, _, stock_n) = stock.held();
        assert!(
            stock_card > 0 && stock_n > 0,
            "the blocks went back to the stock"
        );

        destroy(dev, tlas_a);
        destroy(dev, tlas_b);
        destroy(dev, blas);
        stock.destroy(dev);
        // SAFETY: the card is idle (`once` waits).
        unsafe {
            d.destroy_pipeline(pipe, None);
            d.destroy_pipeline_layout(layout, None);
            d.destroy_shader_module(module, None);
        }
        dev.free(&upload);
        dev.free(&out_a);
        dev.free(&out_b);
        k.vvl_check().unwrap();
    }

    /// [`build_blas_jobs_each`]: the storage of one big structure of 21 is
    /// refused for good: the other 20 are built and hold (each is refit after,
    /// which needs a whole structure). A passing refusal loses nothing, and
    /// with every one refused the batch is given up after a few tries.
    #[test]
    fn vk_gpu_blas_jobs_each_loses_only_what_cannot_be_built() {
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        if !supported(dev) {
            eprintln!("SKIPPED: no ray query on this card");
            return;
        }
        const BIG: u32 = 4096;
        let vb = dev
            .buffer(
                u64::from(BIG) * 36,
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                    | vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .unwrap();
        for (i, w) in vb.words().iter_mut().enumerate() {
            *w = ((i * 7919 % 1000) as f32).to_bits();
        }
        let geometry = |triangles: u32| {
            [Geometry {
                vertices: vb.address,
                vertex_stride: 12,
                vertex_format: vk::Format::R32G32B32_SFLOAT,
                max_vertex: triangles * 3 - 1,
                indices: None,
                triangles,
                opaque: true,
                no_duplicate_any_hit: false,
                transform: None,
            }]
        };
        let (small, big) = (geometry(1), geometry(BIG));
        let job = |g| BlasJob {
            geometry: g,
            updatable: true,
            into: None,
            update_from: None,
        };
        let mut jobs: Vec<BlasJob<'_>> = (0..21).map(|_| job(&small)).collect();
        jobs[13] = job(&big);
        // Runs `f` in a command buffer of its own, with refusals `r`.
        let run = |r: (u64, u32), jobs: &[BlasJob<'_>]| {
            let mut scratch = BuildScratch::new(dev);
            let mut got = None;
            dev.once(|cb| {
                REFUSE.with(|c| c.set(r));
                got = Some(build_blas_jobs_each(
                    dev,
                    cb,
                    &mut scratch,
                    jobs,
                    JobOpts::default(),
                ));
                REFUSE.with(|c| c.set((u64::MAX, 0)));
            })
            .unwrap();
            scratch.destroy(dev);
            got.unwrap()
        };
        let made = |outs: Vec<Option<BlasOut>>| -> Vec<Option<Accel>> {
            outs.into_iter().map(|o| o.and_then(|o| o.made)).collect()
        };
        // The one call fails whole.
        let mut scratch = BuildScratch::new(dev);
        dev.once(|cb| {
            REFUSE.with(|c| c.set((64 << 10, 0)));
            assert!(
                build_blas_jobs_with(dev, cb, &mut scratch, &jobs, JobOpts::default()).is_err()
            );
            REFUSE.with(|c| c.set((u64::MAX, 0)));
        })
        .unwrap();
        scratch.destroy(dev);

        let (outs, e) = run((64 << 10, 0), &jobs);
        assert!(e.is_some());
        let blas = made(outs);
        let none: Vec<usize> = (0..21).filter(|&i| blas[i].is_none()).collect();
        assert_eq!(none, [13], "only the big one");
        let refits: Vec<BlasJob<'_>> = blas
            .iter()
            .flatten()
            .map(|a| BlasJob {
                into: Some(a),
                update_from: Some(a),
                ..job(&small)
            })
            .collect();
        let (outs, e) = run((u64::MAX, 0), &refits);
        assert!(e.is_none());
        assert!(outs.iter().all(|o| o.as_ref().is_some_and(|o| o.refit)));
        drop(refits);

        // A refusal that passes: all of them, in parts.
        let (outs, e) = run((u64::MAX, 1), &jobs);
        assert!(e.is_some());
        let all = made(outs);
        assert!(all.iter().all(Option::is_some));

        // Nothing to be had: given up, with nothing made.
        let (outs, e) = run((0, 0), &jobs);
        assert!(e.is_some() && outs.iter().all(Option::is_none));
        let (outs, e) = run((u64::MAX, 0), &[]);
        assert!(e.is_none() && outs.is_empty());
        for a in blas.into_iter().chain(all).flatten() {
            destroy(dev, a);
        }
        dev.free(&vb);
        k.vvl_check().unwrap();
    }

    /// A batch in steady state (refits in place of 24 structures of two
    /// geometries): what it takes from the heap, and its time.
    #[test]
    #[ignore]
    fn vk_gpu_blas_jobs_allocs_bench() {
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        if !supported(dev) {
            return;
        }
        let vb = dev
            .buffer(
                4096,
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                    | vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .unwrap();
        for (i, w) in vb.words().iter_mut().enumerate() {
            *w = ((i * 7919 % 1000) as f32).to_bits();
        }
        let geometry = [Geometry {
            vertices: vb.address,
            vertex_stride: 12,
            vertex_format: vk::Format::R32G32B32_SFLOAT,
            max_vertex: 2,
            indices: None,
            triangles: 1,
            opaque: true,
            no_duplicate_any_hit: false,
            transform: None,
        }; 2];
        let job = BlasJob {
            geometry: &geometry,
            updatable: true,
            into: None,
            update_from: None,
        };
        let opts = JobOpts { cache_sizes: true };
        let mut scratch = BuildScratch::new(dev);
        let mut blas = Vec::new();
        dev.once(|cb| {
            let (outs, e) = build_blas_jobs_each(dev, cb, &mut scratch, &[job; 24], opts);
            assert!(e.is_none());
            blas.extend(outs.into_iter().filter_map(|o| o?.made));
        })
        .unwrap();
        let refits: Vec<BlasJob<'_>> = blas
            .iter()
            .map(|a| BlasJob {
                into: Some(a),
                update_from: Some(a),
                ..job
            })
            .collect();
        const N: u32 = 200;
        for _ in 0..3 {
            dev.once(|cb| {
                let (mut allocs, mut bytes, mut best) = (0, 0, u128::MAX);
                for _ in 0..N {
                    let t = std::time::Instant::now();
                    let ((outs, _), n) = crate::submit::alloc_count::counted(|| {
                        build_blas_jobs_each(dev, cb, &mut scratch, &refits, opts)
                    });
                    best = best.min(t.elapsed().as_nanos());
                    (allocs, bytes) = (allocs + n.allocs, bytes + n.bytes);
                    assert!(outs.iter().flatten().all(|o| o.refit && o.in_place()));
                    barrier(dev, cb);
                }
                eprintln!(
                    "bench blas jobs: 24 refits: {:.1} blocks, {:.0} bytes, {:.1} us a batch",
                    allocs as f64 / f64::from(N),
                    bytes as f64 / f64::from(N),
                    best as f64 / 1000.0
                );
            })
            .unwrap();
        }
        drop(refits);
        blas.into_iter().for_each(|a| destroy(dev, a));
        scratch.destroy(dev);
        dev.free(&vb);
        k.vvl_check().unwrap();
    }

    /// [`build_blas_jobs`]: an updatable BLAS is built new, refit in place
    /// (its address stays; the TLAS is rebuilt in place over it) and then
    /// rebuilt in place, and each time the rays see the triangle where it now
    /// is. The scratch comes from a [`ScratchStock`] and goes back to it.
    #[test]
    fn vk_gpu_blas_jobs_refit_and_rebuild_in_place() {
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        if !supported(dev) {
            eprintln!("SKIPPED: no ray query on this card");
            return;
        }
        let d = &dev.device;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let vb = dev
            .buffer(
                36,
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                    | vk::BufferUsageFlags::STORAGE_BUFFER,
                host,
            )
            .unwrap();
        let set_y = |dy: f32| {
            let v = [0.0, dy, 0.0, 1.0, dy, 0.0, 0.0, 1.0 + dy, 0.0f32];
            for (w, f) in vb.words().iter_mut().zip(v) {
                *w = f.to_bits();
            }
        };
        let geometry = [Geometry {
            vertices: vb.address,
            vertex_stride: 12,
            vertex_format: vk::Format::R32G32B32_SFLOAT,
            max_vertex: 2,
            indices: None,
            triangles: 1,
            opaque: true,
            no_duplicate_any_hit: false,
            transform: None,
        }];
        let instances = |blas: vk::DeviceAddress| -> Vec<Instance> {
            (0..3u32)
                .map(|i| Instance {
                    transform: [
                        [1.0, 0.0, 0.0, (i % 2) as f32 * 2.0],
                        [0.0, 1.0, 0.0, (i / 2) as f32 * 2.0],
                        [0.0, 0.0, 1.0, 0.0],
                    ],
                    custom_index: 100 + i,
                    contribution: 0,
                    mask: 0xff,
                    flags: vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE,
                    blas,
                })
                .collect()
        };
        let out = dev
            .buffer(4 * 8, vk::BufferUsageFlags::STORAGE_BUFFER, host)
            .unwrap();
        let words = rayq_spv::RAYQ_COMP;
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let module = dev.shader_module(&bytes).unwrap();
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(size_of::<Push>() as u32)];
        let mut rob = crate::shader::pipeline::robustness(false);
        // SAFETY: valid create infos; `rob` and the module outlive the call.
        let (layout, pipe) = unsafe {
            let layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
                    None,
                )
                .unwrap();
            let ci = [vk::ComputePipelineCreateInfo::default()
                .stage(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::COMPUTE)
                        .module(module)
                        .name(c"main")
                        .with_robustness(&mut rob),
                )
                .layout(layout)];
            let pipe = d
                .create_compute_pipelines(vk::PipelineCache::null(), &ci, None)
                .map_err(|(_, e)| e)
                .unwrap()[0];
            (layout, pipe)
        };
        let stock = Arc::new(ScratchStock::new(dev, 64 << 20, 16 << 20));
        let original = [(0, T10), (1, T10), (2, T10), MISS];
        let moved = [MISS, MISS, (0, T10), (1, T10)];

        // Frame 1: a new updatable BLAS, a TLAS over it, rays.
        set_y(0.0);
        let mut scratch = BuildScratch::with_stock(stock.clone());
        let mut built = None;
        dev.once(|cb| {
            built = Some((|| -> Result<(Accel, Accel)> {
                let job = BlasJob {
                    geometry: &geometry,
                    updatable: true,
                    into: None,
                    update_from: None,
                };
                let mut outs = build_blas_jobs(dev, cb, &mut scratch, &[job])?;
                let Some(BlasOut {
                    made: Some(blas),
                    refit: false,
                }) = outs.pop()
                else {
                    return Err(Error::Other("not a new BLAS".into()));
                };
                barrier(dev, cb);
                let tlas = build_tlas(dev, cb, &mut scratch, &instances(blas.address))?;
                barrier(dev, cb);
                trace(dev, cb, pipe, layout, &tlas, &out);
                Ok((blas, tlas))
            })());
        })
        .unwrap();
        let (blas, tlas) = built.unwrap().unwrap();
        assert_eq!(results(&out), original);
        let first = scratch.bytes();
        scratch.recycle(dev);
        let (kept_s, kept_i, kept_n) = stock.held();
        assert_eq!(
            (kept_s, kept_i),
            first,
            "every chunk went back to the stock"
        );
        assert!(kept_n >= 2);

        // Frame 2: the triangle moves up by 2; an in-place refit, the TLAS
        // rebuilt in place over the same BLAS address.
        let run = |dy: f32, update: bool| {
            set_y(dy);
            out.words().fill(0);
            let mut scratch = BuildScratch::with_stock(stock.clone());
            let mut done = None;
            dev.once(|cb| {
                done = Some((|| -> Result<bool> {
                    let job = BlasJob {
                        geometry: &geometry,
                        updatable: true,
                        into: Some(&blas),
                        update_from: update.then_some(&blas),
                    };
                    let outs = build_blas_jobs(dev, cb, &mut scratch, &[job])?;
                    let in_place = outs[0].in_place() && outs[0].refit == update;
                    barrier(dev, cb);
                    rebuild_tlas(dev, cb, &mut scratch, &tlas, &instances(blas.address))?;
                    barrier(dev, cb);
                    trace(dev, cb, pipe, layout, &tlas, &out);
                    Ok(in_place)
                })());
            })
            .unwrap();
            let in_place = done.unwrap().unwrap();
            // The chunks of frame 1 served this frame: nothing new held.
            assert_eq!(scratch.bytes(), first);
            scratch.recycle(dev);
            in_place
        };
        assert!(run(2.0, true), "a refit writes its own BLAS");
        assert_eq!(results(&out), moved, "the refit moved the triangle");
        // Frame 3: back down, a full build in place.
        assert!(run(0.0, false), "a rebuild writes its own BLAS");
        assert_eq!(results(&out), original, "the in-place build moved it back");

        // The same `into` twice in one batch: the second gets a new one.
        let mut scratch = BuildScratch::with_stock(stock.clone());
        let mut twice = None;
        dev.once(|cb| {
            let job = BlasJob {
                geometry: &geometry,
                updatable: false,
                into: Some(&blas),
                update_from: None,
            };
            twice = Some(build_blas_jobs(dev, cb, &mut scratch, &[job, job]));
        })
        .unwrap();
        let mut twice = twice.unwrap().unwrap();
        assert!(twice[0].in_place());
        let Some(BlasOut {
            made: Some(extra), ..
        }) = twice.pop()
        else {
            panic!("the second write of one BLAS in a batch must get its own");
        };
        scratch.recycle(dev);

        destroy(dev, extra);
        destroy(dev, tlas);
        destroy(dev, blas);
        stock.destroy(dev);
        // SAFETY: the card is idle (`once` waits).
        unsafe {
            d.destroy_pipeline(pipe, None);
            d.destroy_pipeline_layout(layout, None);
            d.destroy_shader_module(module, None);
        }
        dev.free(&out);
        dev.free(&vb);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_compact_blas() {
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        if !supported(dev) || !compact_on() {
            return;
        }
        // Build a 1024-triangle mesh so the driver's compacted BLAS is
        // strictly smaller than the uncompacted build allocation.
        let mut verts: Vec<[f32; 3]> = Vec::with_capacity(1024 * 3);
        for i in 0..1024u32 {
            let x = (i % 32) as f32;
            let y = (i / 32) as f32;
            verts.push([x, y, 0.0]);
            verts.push([x + 0.8, y, 0.0]);
            verts.push([x, y + 0.8, 0.2]);
        }
        let vb_bytes = std::mem::size_of_val(verts.as_slice()) as u64;
        let vb = dev
            .buffer(
                vb_bytes,
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .unwrap();
        // SAFETY: host-visible mapped buffer of `vb_bytes`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                verts.as_ptr() as *const u8,
                vb.mapped,
                vb_bytes as usize,
            );
        }
        let geometry = [Geometry {
            vertices: vb.address,
            max_vertex: (verts.len() - 1) as u32,
            vertex_stride: 12,
            vertex_format: vk::Format::R32G32B32_SFLOAT,
            indices: None,
            triangles: 1024,
            opaque: true,
            no_duplicate_any_hit: false,
            transform: None,
        }];
        let mut scratch = BuildScratch::new(dev);
        let pool = CompactQueryPool::new(dev, 8).unwrap();
        let mut built: Option<Accel> = None;
        let mut qptr: Option<(usize, usize)> = None;
        dev.once(|cb| {
            let job = BlasJob {
                geometry: &geometry,
                updatable: false,
                into: None,
                update_from: None,
            };
            let mut outs = build_blas_jobs(dev, cb, &mut scratch, &[job]).unwrap();
            let a = outs.pop().unwrap().made.unwrap();
            qptr = record_compact_size_queries(dev, cb, &pool, &mut scratch, &[a.handle]).unwrap();
            built = Some(a);
        })
        .unwrap();
        let raw_blas = built.unwrap();
        let (ptr, count) = qptr.expect("query result pointer");
        assert_eq!(count, 1);
        // SAFETY: `once` waited for completion; `scratch` is still alive.
        let compacted_size = unsafe { *(ptr as *const u64) };
        eprintln!(
            "vk_gpu_compact_blas: raw={} compacted={} ({:.1}% saved)",
            raw_blas.size,
            compacted_size,
            100.0 * (raw_blas.size.saturating_sub(compacted_size)) as f64 / raw_blas.size as f64
        );
        assert!(
            compacted_size > 0 && compacted_size <= raw_blas.size,
            "compacted={compacted_size}, raw={}",
            raw_blas.size
        );
        scratch.reset();
        let mut compacted_blas: Option<Accel> = None;
        let mut tlas: Option<Accel> = None;
        dev.once(|cb| {
            let mut c = compact_blas_batch(dev, cb, &[(&raw_blas, compacted_size)]).unwrap();
            let cb_acc = c.pop().unwrap();
            let inst = Instance {
                transform: [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                ],
                custom_index: 0,
                mask: 0xFF,
                contribution: 0,
                flags: vk::GeometryInstanceFlagsKHR::empty(),
                blas: cb_acc.address,
            };
            tlas = Some(build_tlas(dev, cb, &mut scratch, &[inst]).unwrap());
            barrier(dev, cb);
            compacted_blas = Some(cb_acc);
        })
        .unwrap();
        let compacted_blas = compacted_blas.unwrap();
        assert_eq!(compacted_blas.size, compacted_size.max(256));
        // Wave D: a CLONE of the compacted one (defrag's copy) into a slab
        // that exists (its own: nothing is avoided), then a TLAS over the
        // clone; and none when its only slab is avoided (no slab is made).
        scratch.reset();
        let mut cloned: Option<Accel> = None;
        let mut tlas2: Option<Accel> = None;
        let mut elsewhere: Option<Accel> = None;
        dev.once(|cb| {
            if let Some(slab) = compacted_blas.slab_id() {
                // (Other tests' slabs may live on a shared device: a clone
                // there is fine, but never in the avoided slab.)
                let mut away = clone_blas_batch(dev, cb, &[&compacted_blas], &[slab]).unwrap();
                if let Some(a) = away.pop().flatten() {
                    assert_ne!(a.slab_id(), Some(slab), "never into an avoided slab");
                    elsewhere = Some(a); // destroyed after the copy ran
                }
            }
            let mut c = clone_blas_batch(dev, cb, &[&compacted_blas], &[]).unwrap();
            let a = c.pop().unwrap().expect("a clone in the live slab");
            assert_eq!(a.size, compacted_blas.size);
            let inst = Instance {
                transform: [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                ],
                custom_index: 0,
                mask: 0xFF,
                contribution: 0,
                flags: vk::GeometryInstanceFlagsKHR::empty(),
                blas: a.address,
            };
            tlas2 = Some(build_tlas(dev, cb, &mut scratch, &[inst]).unwrap());
            barrier(dev, cb);
            cloned = Some(a);
        })
        .unwrap();
        destroy(dev, tlas2.unwrap());
        destroy(dev, cloned.unwrap());
        if let Some(a) = elsewhere {
            destroy(dev, a);
        }
        destroy(dev, tlas.unwrap());
        destroy(dev, compacted_blas);
        destroy(dev, raw_blas);
        pool.destroy(dev);
        scratch.destroy(dev);
        dev.free(&vb);
        k.vvl_check().unwrap();
    }

    #[test]
    fn rt_cross_list_async_defaults_off_and_opts_in() {
        assert!(!parse_cross_list_async(None));
        assert!(!parse_cross_list_async(Some("")));
        assert!(!parse_cross_list_async(Some("0")));
        assert!(!parse_cross_list_async(Some("off")));
        assert!(!parse_cross_list_async(Some("false")));
        assert!(parse_cross_list_async(Some("1")));
        assert!(parse_cross_list_async(Some("on")));
        assert!(parse_cross_list_async(Some("true")));
    }
}
