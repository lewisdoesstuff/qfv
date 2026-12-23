//! Class B: section views as sparse buffer pages. Package: WP-M8 (owner
//! vk-mem since the 12-02 rebalance; vk-lead reviews; signatures agreed
//! with vk-lead 12-02).
//!
//! - One sparse buffer (`SPARSE_BINDING | RESIDENCY | ALIASED`) of
//!   [`POOL_SIZE`], indexed by title address − [`POOL_BASE`] (0: title
//!   addresses lie between 0 and 2^37, WP-M15: the title's 32-bit heap is a
//!   class B placeholder below 4 GiB), with a title buffer's usage
//!   (storage, uniform, index, vertex, indirect, transfer both ways, device
//!   address).
//! - **Condition 1 (M0):** at start every 2 MiB region of the pool has one
//!   page bound to the pool's zero page, and it stays bound: binds then stay
//!   in the fast class (3.4–4.4 ms per 950 pages, against 17–23 ms in fresh
//!   regions). 128 GiB took 1.47 s once and +0 MiB (Q2). `new` does it
//!   synchronously on the transfer queue, before the submitter exists, and
//!   logs its time once.
//! - A physical page gets card backing when it is first named (the
//!   engine's `SubmissionPlan::back`): [`SparsePool::back`] hands out
//!   64 KiB backings from 64 MiB blocks of device-local memory, reclaimed
//!   ones first. The release fills them (zero, or the page's current title
//!   bytes). The binds come from the engine (`take_binds`, S3: every alias
//!   of the page), through [`SparsePool::bind`]. Aliases share the backing
//!   (Q2: 9 aliases correct; 9,216 binds 37.6 ms to the fence).
//! - Pages stay bound: `to: None` binds the zero page, never "unbinds"
//!   (S3: the card never writes it; the engine names what the card writes).
//! - **Remaps.** A bind at an address that has real backing now (another
//!   backing, or the zero page in place of one) is a remap: a submission in
//!   flight may read the old bytes there, so the batch waits for the
//!   readers (graphics → bind → graphics: 0.14 ms round trip, Q2). Fresh
//!   binds (an address on the zero page or never bound) never wait.
//! - Sparse buffers take device-local memory only (Q2): cold pages give
//!   back their backing and become CPU memory again; they don't spill.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use ash::vk;
use victory_mem::{ArenaId, Backing, Bind, PAGE, PhysPage};

use crate::device::Device;
use crate::error::{Error, Result};
use crate::mem::release::TransferSlot;

/// Title address of the pool buffer's byte 0.
pub const POOL_BASE: u64 = 0;
/// The pool buffer's size (covers title addresses up to 2^37).
pub const POOL_SIZE: u64 = (1 << 37) - POOL_BASE;
/// The parking pages (WP-M13): pool offsets `POOL_SIZE..POOL_SIZE +
/// PARK_SIZE`, title addresses `POOL_BASE + POOL_SIZE..`. A backing that lost
/// its last title address is bound there (the engine's `PageTable` queues it),
/// so `target` still finds it. No title address, arena or descriptor reaches
/// them: the engine's window, the range table and the address table
/// (`ArenaVk::size`) all stop at `POOL_SIZE`.
pub const PARK_SIZE: u64 = victory_mem::page::PARK_PAGES * PAGE;
/// The sparse buffer's size: the pool and the parking pages.
const BUFFER_SIZE: u64 = POOL_SIZE + PARK_SIZE;
/// Backings per block of device-local memory: `VICTORY_VK_SPARSE_BLOCK_MB`
/// (default 4 MiB, 64 pages; Wave D's 16 MiB with `=16`), a whole
/// number of pages in [1 MiB, 64 MiB].
///
/// **Why 16 (Wave D).** Run 2420 (mirror, 0ff6e7d97): `sparse=4328MB` in
/// 4 MiB blocks is ~1,080 of the process's 3,768 live `vkAllocateMemory`
/// objects (`allocs_peak=3834`, NVIDIA's cap 4,096; the image arena's
/// soft/hard caps 2,800/3,400 were already refusing dedicated textures,
/// `capped=41`). 16 MiB blocks are a quarter of that (~270). The cost is
/// granularity: a block goes back to WDDM only when all 256 of its pages are
/// free, so a cold reclaim empties fewer blocks (`back` packs into the
/// busiest block, which keeps that loss small; `blocks[kept=]` counts the
/// empty ones kept for the cushion). 64 MiB blocks (the old size) emptied
/// too rarely (the 8x finer cut of H35a); 32 MiB image-arena blocks made at
/// the allocation cap stalled the driver (12-18, 345-595 ms hitches), so 16
/// is the size, not more; `blocks[made= make_max_ms=]` on the 10 s line
/// says what a 16 MiB `vkAllocateMemory` costs here.
///
/// **Default 4 MiB again (run 2427, vice-city-drive, 12-19).** With 16 MiB
/// blocks the pool held 4.5 GB by the last laps against 2.7 GB in 4 MiB
/// blocks (run 2430, same exe): usage went 1.3 GB over the budget, textures
/// shrank (307) and laps 2-3 fell to 8-13 fps. `=16` stays for the next try
/// (a reclaim that packs blocks first).
pub fn block_pages() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        let default_mb = if super::tight_vram() { 2 } else { 4 };
        block_pages_for_default(
            std::env::var("VICTORY_VK_SPARSE_BLOCK_MB").ok().as_deref(),
            default_mb,
        )
    })
}

/// [`block_pages`] for a switch value (4 MiB default).
#[cfg(test)]
fn block_pages_for(v: Option<&str>) -> u32 {
    block_pages_for_default(v, 4)
}

fn block_pages_for_default(v: Option<&str>, default_mb: u64) -> u32 {
    let mb = v
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&m| m > 0)
        .unwrap_or(default_mb)
        .clamp(1, 64);
    ((mb << 20) / PAGE) as u32
}

/// A block's size in bytes.
pub(crate) fn block_bytes() -> u64 {
    u64::from(block_pages()) * PAGE
}

/// The pre-touch region: one page in every 2 MiB.
const REGION: u64 = 2 << 20;
/// How long `new` waits for the pre-touch (it takes ~1.5 s).
const PRETOUCH_TIMEOUT_NS: u64 = 60_000_000_000;

/// Whether `SparsePool::new` pre-touches. It's a speed measure (1.47 s, which
/// saves first-bind stalls later), and the validation layer makes it ~55 s on
/// the 5070 Ti and ~240 s on t3. Inside `Backend::new` that stops the title's
/// threads past its 30 s heartbeat watchdog (rung 0, run 1112: a deliberate
/// write to 0 at victory-image+0x2215c35). So it is off with VVL unless
/// `VICTORY_VK_PRETOUCH=1`; `=0` turns it off without VVL.
pub fn pretouch_wanted(vvl: bool, env: Option<&str>) -> bool {
    match env {
        Some("1") => true,
        Some("0") => false,
        _ => !vvl,
    }
}

pub struct SparsePool {
    pub arena: ArenaId,
    pub buffer: vk::Buffer,
    pub address: vk::DeviceAddress,
    /// The memory type of every block and of the zero page.
    memory_type: u32,
    /// One allocation of zeros, [`zero_span_pages`] pages: what every
    /// unbacked page shows.
    zero: vk::DeviceMemory,
    /// Its size in bytes (a multiple of `PAGE`).
    zero_span: u64,
    /// 64 MiB blocks of device-local memory; `Backing::block` indexes this.
    /// `None` when a completely-empty block was freed back to the driver and
    /// its slot is waiting for reuse.
    blocks: Vec<Option<vk::DeviceMemory>>,
    /// Free page indices per block (parallel to `blocks`), so `back` can pack
    /// into the most-occupied block and empty blocks can be detected in O(1).
    free_by_block: Vec<Vec<u32>>,
    /// Live blocks (`blocks` that are `Some`), kept as they come and go so
    /// `bytes` costs nothing per release (T1.8).
    live_blocks: usize,
    /// Total free backings across all blocks (`sum(free_by_block[i].len())`).
    free_count: usize,
    /// Which pool pages are bound to which backing (as of the binds queued so
    /// far): what copies may target, and what makes a bind a remap.
    bound: Bound,
    /// Queued binds (last bind of a page wins; adjacent runs merged).
    queue: BindQueue,
    /// Whether a queued bind landed on a page that had real backing.
    remap: bool,
    /// H30: each pool page's last graphics and compute timeline values that
    /// may touch it ([`SparsePool::stamp`]).
    stamps: Stamps,
    /// H30: the pages the pruned batch remaps (pool offset, the backing it
    /// moves off), as [`SparsePool::prune`] judged them.
    remapped: Vec<(u64, Backing)>,
    /// [`SparsePool::hold_blocks`]: no block is freed while it is set.
    held: bool,
}

/// H30 (`VICTORY_VK_SPARSE_NARROW_WAIT`, on by default; `=0` / `off` the old
/// wait): a remap's bind waits for the graphics and compute values that may
/// touch the pages it moves, not for every value handed to Vulkan.
///
/// Why (run 2418: 423 of 447 bind flushes a 10 s were remaps, each waiting
/// for every graphics and compute value given: H28's `waited_after_submit`
/// 206 ms / 3 s, the card drained ~1.3 times a frame). Sparse binding
/// changes must not overlap the card's accesses to **the ranges rebound**
/// (Vulkan's sparse memory chapter), not to the whole buffer. Every access
/// to a pool page by work handed to Vulkan is one of (the H30 audit):
/// 1. a title list's: through an address it names (`Recorded::named`, which
///    holds `gpu_writes`; `named_weak`; RT inputs are named by `vkrt`), or
///    through a heap descriptor, which pins its range while it lives
///    (`create_pin`, the slot pins). Stamped per page at each batch handed
///    out (`MemRelease::stamp_given`); a page **pinned** at the flush makes
///    the wait the old full one; a page unpinned since the last flush is
///    stamped with every value handed out by then (`Engine::take_unpinned`:
///    its descriptor reached it only from work handed out before the
///    unpin);
/// 2. the release prelude's own copies through pool offsets (`target`):
///    fills, pushes (hot carry included: never named), zero fills, the card
///    base's and the claim audit's reads. Stamped at their batch's value;
/// 3. copy-backs: transfer-timeline items, ordered before the bind by its
///    wait on the previous transfer value (as before).
///
/// Nothing else reads or writes pool addresses (texture uploads read the
/// staging ring, alias-pool images and the class C refresh their own
/// memory, the descriptor translate a staging copy of the heap). So a wait
/// on each queue's largest stamp over the remapped pages (no wait once that
/// value has completed) covers every access to them. Backings are freed at
/// the release epoch as before (unchanged).
pub fn sparse_narrow_wait_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("VICTORY_VK_SPARSE_NARROW_WAIT")
                .as_deref()
                .map(str::trim),
            Ok("0") | Ok("off")
        )
    })
}

/// Pool pages per stamp chunk (4 MiB of the pool: 1 KiB of per-page stamps;
/// `chunk_all` is 512 KiB for the 128 GiB pool).
const STAMP_CHUNK: usize = 64;

/// H30: per pool page (title address − `POOL_BASE`, parking pages too),
/// `[graphics, compute]`: the largest timeline value of work handed to
/// Vulkan that may touch it. Whole-chunk stamps (`chunk_all`) cover large
/// ranges in O(1) per 4 MiB without touching per-page slots or allocating a
/// chunk; partial chunks allocate on first write.
struct Stamps {
    chunk_all: Vec<[u64; 2]>,
    chunks: Vec<Option<Box<[[u64; 2]]>>>,
}

impl Stamps {
    fn new() -> Stamps {
        let pages = (BUFFER_SIZE / PAGE) as usize;
        let n = pages.div_ceil(STAMP_CHUNK);
        Stamps {
            chunk_all: vec![[0u64; 2]; n],
            chunks: (0..n).map(|_| None).collect(),
        }
    }

    fn get(&self, page: usize) -> [u64; 2] {
        let ci = page / STAMP_CHUNK;
        let ca = self.chunk_all.get(ci).copied().unwrap_or([0, 0]);
        let pa = self
            .chunks
            .get(ci)
            .and_then(|c| c.as_ref())
            .map_or([0, 0], |c| c[page % STAMP_CHUNK]);
        [ca[0].max(pa[0]), ca[1].max(pa[1])]
    }

    /// Pages `p0..p1` touched by queue `q`'s value `v`. Returns the number of
    /// stamp slots actually written (chunk-level or page-level).
    fn stamp(&mut self, p0: usize, p1: usize, q: usize, v: u64) -> u64 {
        let mut p = p0;
        let mut ops = 0u64;
        while p < p1 {
            let ci = p / STAMP_CHUNK;
            let Some(ca) = self.chunk_all.get_mut(ci) else {
                return ops;
            };
            let base = ci * STAMP_CHUNK;
            let end = p1.min(base + STAMP_CHUNK);
            if ca[q] >= v {
                p = end;
                continue;
            }
            if p == base && end == base + STAMP_CHUNK {
                ca[q] = v;
                ops += 1;
                p = end;
                continue;
            }
            let c = self.chunks[ci]
                .get_or_insert_with(|| vec![[0u64; 2]; STAMP_CHUNK].into_boxed_slice());
            for s in &mut c[p - base..end - base] {
                if s[q] < v {
                    s[q] = v;
                }
            }
            ops += (end - p) as u64;
            p = end;
        }
        ops
    }
}

/// H30: where a remapped page's old backing went this release (the 10 s
/// line's `src=`): `[title map/unmap/copy, freed (section gone or a parked
/// page given back), budget reclaim, texture bypass, parking pages]`.
pub const REMAP_SRCS: usize = 5;
pub const SRC_TITLE: usize = 0;
pub const SRC_FREED: usize = 1;
pub const SRC_RECLAIM: usize = 2;
pub const SRC_BYPASS: usize = 3;
pub const SRC_PARK: usize = 4;

/// H30: why a remap waited for everything handed out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FullWhy {
    /// `VICTORY_VK_SPARSE_NARROW_WAIT=0`.
    Off,
    /// `VICTORY_VK_SPARSE_PRUNE=0`: the remapped pages are not listed.
    PruneOff,
    /// A remapped page is pinned by a live heap descriptor.
    Pinned,
}

/// H30: the waits of one remap flush, from [`SparsePool::remap_waits`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RemapWaits {
    /// Graphics and compute values the bind waits for (0: none).
    pub wait: [u64; 2],
    /// `Some`: the old full wait (the readers), and why.
    pub full: Option<FullWhy>,
}

/// H30 counters since the last [`take_h30_report`]: `[remap flushes, remapped
/// pages, waits zero, waits narrow, waits full, full: off, full: prune off,
/// full: pinned, values saved (graphics + compute), unpinned ranges stamped,
/// stamp calls, pages stamped]` then the [`REMAP_SRCS`] page counts.
static H30: [std::sync::atomic::AtomicU64; 12 + REMAP_SRCS] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 12 + REMAP_SRCS];

pub(crate) fn h30_stat(i: usize, n: u64) {
    H30[i].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) const H30_UNPINNED: usize = 9;
pub(crate) const H30_STAMP_CALLS: usize = 10;
pub(crate) const H30_STAMP_PAGES: usize = 11;

/// The 10 s line's `h30_sparse=`.
pub fn take_h30_report() -> String {
    let s: [u64; 12 + REMAP_SRCS] =
        std::array::from_fn(|i| H30[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    let remaps = s[0];
    format!(
        "{} remaps={} pages={} src=[title {} freed {} reclaim {} bypass {} park {}] waits_zero={} waits_narrow={} waits_full={} (off {} prune_off {} pinned {}) ahead_saved={} avg_ahead_saved={:.1} unpinned={} stamps={}/{}",
        if sparse_narrow_wait_on() { "on" } else { "off" },
        remaps,
        s[1],
        s[12 + SRC_TITLE],
        s[12 + SRC_FREED],
        s[12 + SRC_RECLAIM],
        s[12 + SRC_BYPASS],
        s[12 + SRC_PARK],
        s[2],
        s[3],
        s[4],
        s[5],
        s[6],
        s[7],
        s[8],
        if remaps > 0 {
            s[8] as f64 / remaps as f64
        } else {
            0.0
        },
        s[9],
        s[10],
        s[11],
    )
}

/// The pool pages bound to a real backing, as of the binds queued so far (the
/// flushed ones and those still in the queue: the card sees them all once the
/// next flush has landed). Both directions, so a bind updates them in O(1)
/// and [`Bound::target`] needs no allocation. A page absent from `at` shows
/// the zero page.
///
/// This, not the engine's alias list, says where a copy may go: an alias the
/// engine lists can be mapped but not yet bound, or remapped by a title thread
/// while a release is under way (Neon, top 4).
#[derive(Default)]
struct Bound {
    /// Pool offset (a multiple of `PAGE`) → the backing bound there.
    at: HashMap<u64, Backing>,
    /// The inverse: a backing → the pool offsets bound to it, most recently
    /// bound last.
    by: HashMap<Backing, Vec<u64>>,
}

impl Bound {
    /// Notes that pool page `off` is bound to `to` from now on (`None`: the
    /// zero page). Returns whether it was bound to a real backing before.
    fn set(&mut self, off: u64, to: Option<Backing>) -> bool {
        let old = match to {
            Some(b) => self.at.insert(off, b),
            None => self.at.remove(&off),
        };
        if let Some(old) = old {
            if let Some(v) = self.by.get_mut(&old) {
                if let Some(i) = v.iter().position(|&x| x == off) {
                    v.swap_remove(i);
                }
                if v.is_empty() {
                    self.by.remove(&old);
                }
            }
        }
        if let Some(b) = to {
            self.by.entry(b).or_default().push(off);
        }
        old.is_some()
    }

    /// A pool offset bound to `b` (any one; the most recently bound).
    fn target(&self, b: Backing) -> Option<u64> {
        self.by.get(&b).and_then(|v| v.last().copied())
    }
}

/// One queued run: `size` bytes of the pool from the key, onto `memory` from
/// `memory_offset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Run {
    size: u64,
    memory: vk::DeviceMemory,
    memory_offset: u64,
}

/// The binds of one batch, as disjoint runs by pool offset. A bind of a page
/// that a queued run covers replaces that page's part of it (the run splits),
/// so the batch holds at most one bind per page and the order in which the
/// card applies them doesn't matter.
#[derive(Default)]
struct BindQueue {
    runs: std::collections::BTreeMap<u64, Run>,
    /// `VICTORY_VK_SPARSE_PRUNE`: each page queued in this batch, with what
    /// was bound there when the batch began (what the card has, once the
    /// batches before it have landed).
    before: HashMap<u64, Option<Backing>>,
}

/// Drop the binds of a batch that leave a page as the batch found it, and
/// judge a remap by what the batch changes (`VICTORY_VK_SPARSE_PRUNE`,
/// default on). A title page moved away and back between two releases (a
/// tile mapped out and in again, a backing parked and unparked) costs no
/// bind and no wait for the readers. Off: every bind goes, and any bind
/// over real backing is a remap, as before.
pub fn sparse_prune_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_SPARSE_PRUNE").map_or(true, |v| v.trim() != "0"))
}

/// `VICTORY_VK_SPARSE_ZERO_SPAN` (pages, default 32 = 2 MiB; `1` = one page
/// as before): the zero page is this many pages of zeros, and a zero bind at
/// pool offset `off` takes the span from `off % span`. Zero binds of pages
/// next to each other then make one run (one `VkSparseMemoryBind`) instead
/// of one each: run 1929 sent 84,875 runs for 85,429 pages a 10 s
/// (`sparse_flush`), ~3 us a bind in `vkQueueBindSparse`.
pub fn zero_span_pages() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_VK_SPARSE_ZERO_SPAN")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(32)
            .clamp(1, 256)
    })
}

/// `VICTORY_VK_SPARSE_CONTIG` (default on): each block's free backings are
/// kept in order and handed out lowest first, so pages backed together get
/// backings next to each other and their binds join into runs (as a fresh
/// block's always did). Off: last freed, first out, as before.
pub fn sparse_contig_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_SPARSE_CONTIG").map_or(true, |v| v.trim() != "0"))
}

/// Flush counters, since the last [`take_flush_report`]: `[flushes, runs,
/// pages bound, pages pruned, remap flushes, queue-lock wait ns, bind call
/// ns, zero runs, zero pages]`.
static FLUSH_STATS: [std::sync::atomic::AtomicU64; 9] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 9];

fn flush_stat(i: usize, n: u64) {
    FLUSH_STATS[i].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// `n=<flushes> runs=<runs> pages=<pages> pruned=<pages> remaps=<flushes>
/// lock=<ms> call=<ms>` of the sparse-bind flushes since the last call.
pub fn take_flush_report() -> String {
    let s: [u64; 9] =
        std::array::from_fn(|i| FLUSH_STATS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    let k: [u64; 7] =
        std::array::from_fn(|i| BLOCK_STATS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    format!(
        "n={} runs={} pages={} pruned={} remaps={} lock={:.0} call={:.0} zero={}/{} \
         blocks[cushion_mb={} fill_pm={} made={} make_ms={:.1} make_max_ms={:.2} freed={} \
         free_ms={:.1} free_max_ms={:.2} kept={}]",
        s[0],
        s[1],
        s[2],
        s[3],
        s[4],
        s[5] as f64 / 1e6,
        s[6] as f64 / 1e6,
        s[7],
        s[8],
        (pressure_cushion_pages(super::vram_pressure()) as u64 * PAGE) >> 20,
        super::last_device_fill_permille().map_or_else(|| "-".to_string(), |p| p.to_string()),
        k[BS_MADE],
        k[BS_MADE_NS] as f64 / 1e6,
        k[BS_MADE_MAX] as f64 / 1e6,
        k[BS_FREED],
        k[BS_FREED_NS] as f64 / 1e6,
        k[BS_FREED_MAX] as f64 / 1e6,
        k[BS_KEPT],
    )
}

/// H35a, the blocks' 10 s figures ([`take_flush_report`]'s `blocks[...]`):
/// `vkAllocateMemory` of a new block inside [`SparsePool::back`] (under the
/// pool's lock, on the release's memory half: count, ns, the longest),
/// `vkFreeMemory` of an empty block in [`SparsePool::reclaim_and_free`]
/// (count, ns, the longest), and empty blocks kept for the cushion.
static BLOCK_STATS: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];
const BS_MADE: usize = 0;
const BS_MADE_NS: usize = 1;
const BS_MADE_MAX: usize = 2;
const BS_FREED: usize = 3;
const BS_FREED_NS: usize = 4;
const BS_FREED_MAX: usize = 5;
const BS_KEPT: usize = 6;

fn block_stat(n: usize, ns: usize, max: usize, took: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    BLOCK_STATS[n].fetch_add(1, Relaxed);
    BLOCK_STATS[ns].fetch_add(took, Relaxed);
    BLOCK_STATS[max].fetch_max(took, Relaxed);
}

/// The old cushion: free backings kept after an empty block is freed.
const OLD_CUSHION_PAGES: usize = 64;

/// H35a (`VICTORY_VK_SPARSE_CUSHION`, on; `=0`: the old 4 MiB cushion): the
/// free backings [`SparsePool::reclaim_and_free`] keeps before it frees an
/// empty block: the budget reclaim's own reserve
/// (`VICTORY_VK_RECLAIM_RESERVE_MB`, 128 MiB; `release::reclaim_cold` runs
/// when the free list is under it and refills it to twice that).
///
/// **Why.** With 4 MiB blocks and a 4 MiB cushion the two rules fought
/// whenever the card was over the reclaim's high watermark (4K
/// `city-drive`): the reclaim zero-bound cold pages to hold a 128-256 MiB
/// free list, and every block those pages emptied was `vkFreeMemory`d at
/// its retire, down to 4 MiB; the next releases that backed newly named
/// pages (a moving camera names ~continuously: `city-drive` p90 36-41 ms
/// against 33.2 ms for the stationary `lot`) found the free list dry and
/// made blocks again with `vkAllocateMemory` inline, under the pool's lock,
/// in the release's memory half, and the reclaim ran again. That churn is a
/// candidate for the `host release` spikes of 8.8-25.7 ms (H28); this
/// line's `blocks[made= make_max_ms=]` and the slow-frame line's
/// `mem_before` say how much of them it was. Held at the reserve, a block is
/// freed only from the excess, and the reclaim's refill stays a refill.
/// Costs at most the reserve in idle card memory (128 MiB of 16 GiB), which
/// the reclaim already meant to hold.
pub fn free_cushion_pages() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        let on = std::env::var("VICTORY_VK_SPARSE_CUSHION").map_or(true, |v| v.trim() != "0");
        let reserve_mb = std::env::var("VICTORY_VK_RECLAIM_RESERVE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(128);
        cushion_pages(on, reserve_mb)
    })
}

/// 12-17 (`VICTORY_VK_SPARSE_CUSHION_PRESSURE`, on; `=0`: always
/// [`free_cushion_pages`]): the cushion [`SparsePool::reclaim_and_free`]
/// keeps at the card's memory pressure ([`super::vram_pressure`]): H35a's
/// cushion under 95 % of the budget, the old 4 MiB one from 95 %, none at
/// or over the budget, where every empty block goes back to WDDM.
///
/// **Why.** In the 2.5 h playtest the card sat at 15,535 of 14,673 MB
/// (+862 MB over its budget, WDDM paging at 91 ms a frame) while the pool
/// kept its 128 MiB cushion of empty blocks (`kept=374 freed=0`).
pub fn pressure_cushion_pages(p: super::VramPressure) -> usize {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_SPARSE_CUSHION_PRESSURE").map_or(true, |v| v.trim() != "0")
    });
    let normal = free_cushion_pages();
    // Wave D: while the reclaim holds the pool under the texture grow line,
    // the old 4 MiB cushion (as at High), so emptied blocks go back to WDDM.
    let p = if on && super::grow_reserve::lowered() && p == super::VramPressure::Normal {
        super::VramPressure::High
    } else {
        p
    };
    cushion_at(on, p, normal)
}

/// [`pressure_cushion_pages`] for a switch, a pressure and the normal
/// cushion.
fn cushion_at(on: bool, p: super::VramPressure, normal: usize) -> usize {
    use super::VramPressure as V;
    match (on, p) {
        (false, _) | (true, V::Normal) => normal,
        (true, V::High) => OLD_CUSHION_PAGES.min(normal),
        (true, V::Over) => 0,
    }
}

/// Which of the blocks (`empty[i]`: block `i` is made and all its pages are
/// free) to free so the free list keeps `cushion` pages, in block order,
/// from `free` free pages; and how many empty blocks are kept.
fn plan_block_frees(mut free: usize, empty: &[bool], cushion: usize) -> (Vec<usize>, u64) {
    let mut out = Vec::new();
    let mut kept = 0u64;
    for (i, &e) in empty.iter().enumerate() {
        if !e {
            continue;
        }
        if free < block_pages() as usize + cushion {
            kept += 1;
            continue;
        }
        out.push(i);
        free -= block_pages() as usize;
    }
    (out, kept)
}

/// [`free_cushion_pages`] for a switch and a reserve (MiB): the reserve in
/// pages, never under the old cushion (a reserve of 0 is the reclaim's old
/// rule: the old cushion).
fn cushion_pages(on: bool, reserve_mb: u64) -> usize {
    if !on {
        return OLD_CUSHION_PAGES;
    }
    (((reserve_mb << 20) / PAGE) as usize).max(OLD_CUSHION_PAGES)
}

impl BindQueue {
    fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }

    /// Notes what pool page `off` showed before this batch's first bind of
    /// it (`VICTORY_VK_SPARSE_PRUNE`).
    fn note_before(&mut self, off: u64, was: Option<Backing>) {
        self.before.entry(off).or_insert(was);
    }

    /// Drops the queued binds that leave their page as the batch found it
    /// (`bound` is the state the queued binds make), and returns how many it
    /// dropped and whether a page that had real backing changed (a remap).
    /// H30: each such page (its offset and the backing it moves off) is
    /// added to `remapped`.
    fn prune(&mut self, bound: &Bound, remapped: &mut Vec<(u64, Backing)>) -> (u64, bool) {
        let (mut dropped, mut remap) = (0, false);
        for (off, was) in std::mem::take(&mut self.before) {
            if bound.at.get(&off).copied() == was {
                self.cut(off);
                dropped += 1;
            } else if let Some(w) = was {
                remap = true;
                remapped.push((off, w));
            }
        }
        (dropped, remap)
    }

    /// Cuts pool page `off` out of the run that covers it, if any.
    fn cut(&mut self, off: u64) {
        if let Some((&start, &run)) = self.runs.range(..=off).next_back() {
            let end = start + run.size;
            if end > off {
                self.runs.remove(&start);
                if start < off {
                    self.runs.insert(
                        start,
                        Run {
                            size: off - start,
                            ..run
                        },
                    );
                }
                if off + PAGE < end {
                    self.runs.insert(
                        off + PAGE,
                        Run {
                            size: end - off - PAGE,
                            memory_offset: run.memory_offset + (off + PAGE - start),
                            ..run
                        },
                    );
                }
            }
        }
    }

    /// Queues pool page `off` (a multiple of `PAGE`) onto `memory` at
    /// `memory_offset`, replacing an earlier bind of that page.
    fn set(&mut self, off: u64, memory: vk::DeviceMemory, memory_offset: u64) {
        // Cut the page out of the run that covers it, if any.
        if let Some((&start, &run)) = self.runs.range(..=off).next_back() {
            let end = start + run.size;
            if end > off {
                self.runs.remove(&start);
                if start < off {
                    self.runs.insert(
                        start,
                        Run {
                            size: off - start,
                            ..run
                        },
                    );
                }
                if off + PAGE < end {
                    self.runs.insert(
                        off + PAGE,
                        Run {
                            size: end - off - PAGE,
                            memory_offset: run.memory_offset + (off + PAGE - start),
                            ..run
                        },
                    );
                }
            }
        }
        // Join the runs before and after when they continue onto the same
        // backing.
        let mut start = off;
        let mut new = Run {
            size: PAGE,
            memory,
            memory_offset,
        };
        if let Some((&s, &p)) = self.runs.range(..off).next_back() {
            if s + p.size == off && p.memory == memory && p.memory_offset + p.size == memory_offset
            {
                self.runs.remove(&s);
                start = s;
                new = Run {
                    size: p.size + PAGE,
                    ..p
                };
            }
        }
        if let Some(&n) = self.runs.get(&(off + PAGE)) {
            if n.memory == memory && memory_offset + PAGE == n.memory_offset {
                self.runs.remove(&(off + PAGE));
                new.size += n.size;
            }
        }
        self.runs.insert(start, new);
    }

    /// Moves the runs, by address, into `out` as Vulkan binds.
    fn drain_into(&mut self, out: &mut Vec<vk::SparseMemoryBind>) {
        out.clear();
        out.extend(std::mem::take(&mut self.runs).into_iter().map(|(off, r)| {
            vk::SparseMemoryBind::default()
                .resource_offset(off)
                .size(r.size)
                .memory(r.memory)
                .memory_offset(r.memory_offset)
        }));
    }
}

/// `vkAllocateMemory` with the device-address flag every pool allocation
/// carries (the pool buffer has device-address usage).
fn allocate(
    dev: &Device,
    memory_type: u32,
    size: u64,
    what: &'static str,
) -> Result<vk::DeviceMemory> {
    let site = if what == ZERO_PAGE {
        // Every unbacked page of the pool reads it: never the first thing
        // WDDM demotes, as a block of (often cold) title memory is.
        crate::vram::Site::Buffer
    } else {
        crate::vram::Site::Sparse
    };
    let mut flags =
        vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let mut prio = vk::MemoryPriorityAllocateInfoEXT::default()
        .priority(crate::vram::priority(site).unwrap_or(0.5));
    let mut ai = vk::MemoryAllocateInfo::default()
        .allocation_size(size)
        .memory_type_index(memory_type)
        .push_next(&mut flags);
    if crate::vram::priority(crate::vram::Site::Sparse).is_some() {
        ai = ai.push_next(&mut prio);
    }
    // SAFETY: valid allocate info; freed by `destroy` (or by the caller on
    // an error path).
    let m = unsafe { dev.device.allocate_memory(&ai, None) }.map_err(|r| Error::vk(what, r))?;
    crate::vram::mem_made(
        m,
        size,
        crate::vram::MemKind::Other,
        crate::vram::SysSite::Named("sparse"),
    );
    Ok(m)
}

/// The zero page's allocation, by its call's name.
const ZERO_PAGE: &str = "vkAllocateMemory (zero page)";

/// Memory for one block of the pool (type [`SparsePool::block_type`]), made
/// with no lock of the pool held: [`SparsePool::move_blocks`] puts it in.
pub(crate) fn alloc_block(dev: &Device, memory_type: u32) -> Result<vk::DeviceMemory> {
    allocate(
        dev,
        memory_type,
        block_bytes(),
        "vkAllocateMemory (sparse block, moved)",
    )
}

/// One block of the pool moved to new memory of its size (`mem::wddm`: a
/// block WDDM demoted to the PC's memory is made again on the card): the
/// same block index, so every backing in it stays what it was.
#[derive(Clone, Copy, Debug)]
pub struct BlockMove {
    pub block: u32,
    pub old: vk::DeviceMemory,
    pub new: vk::DeviceMemory,
}

/// Bytes in use on `heap` (`VK_EXT_memory_budget`), if the card reports it.
fn heap_usage(dev: &Device, heap: u32) -> Option<u64> {
    if !dev.has("VK_EXT_memory_budget") {
        return None;
    }
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut p = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
    // SAFETY: plain query on our physical device; `p` and its chain are live.
    unsafe {
        dev.instance
            .get_physical_device_memory_properties2(dev.pdev, &mut p)
    };
    Some(budget.heap_usage[heap as usize])
}

/// One `vkQueueBindSparse` of the pool's buffer, built under the pool's lock
/// ([`SparsePool::prepare_flush`]) and made by [`call`](Self::call): its
/// binds, its waits (a remap's readers, the transfer timeline's previous
/// value) and the transfer value it signals.
pub struct BindCall {
    queue: vk::Queue,
    buffer: vk::Buffer,
    binds: Vec<vk::SparseMemoryBind>,
    wait: [vk::Semaphore; 3],
    wait_values: [u64; 3],
    n: usize,
    signal: vk::Semaphore,
    value: u64,
}

// SAFETY: plain Vulkan handles and values (no `p_next`); the buffer and the
// memory the binds name stay alive until the transfer value it signals has
// passed (a block is freed only after the release epoch that waits on it).
unsafe impl Send for BindCall {}

impl BindCall {
    /// The transfer value it signals.
    pub fn value(&self) -> u64 {
        self.value
    }

    /// Makes the call on the transfer queue (under `transfer_queue`).
    pub fn call(self, dev: &Device) -> Result<()> {
        let bb = [vk::SparseBufferMemoryBindInfo::default()
            .buffer(self.buffer)
            .binds(&self.binds)];
        let signal = [self.signal];
        let signal_values = [self.value];
        let mut timeline =
            vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&signal_values);
        let mut info = vk::BindSparseInfo::default().signal_semaphores(&signal);
        if !self.binds.is_empty() {
            info = info.buffer_binds(&bb);
        }
        let n = self.n;
        if n > 0 {
            info = info.wait_semaphores(&self.wait[..n]);
            timeline = timeline.wait_semaphore_values(&self.wait_values[..n]);
        }
        let info = [info.push_next(&mut timeline)];
        let t_lock = Instant::now();
        let _tq = dev.transfer_queue.lock().unwrap_or_else(|e| e.into_inner());
        let t_call = Instant::now();
        flush_stat(5, (t_call - t_lock).as_nanos() as u64);
        // SAFETY: our buffer and the memory the binds name (all alive
        // until `destroy`, and past this value); `transfer_queue`
        // serializes the transfer queue across SparsePool, Submitter, and
        // `tex::make_image_aliased`.
        let r = unsafe {
            dev.device
                .queue_bind_sparse(self.queue, &info, vk::Fence::null())
        };
        flush_stat(6, t_call.elapsed().as_nanos() as u64);
        // H28: on the card timeline's host intervals (window only).
        crate::list::card_gap::host(crate::list::card_gap::Host::BindSparse, t_call);
        r.map_err(|r| Error::vk("vkQueueBindSparse", r))
    }
}

/// `VICTORY_VK_QSUB_BINDS` (on unless `=0`): the memory half's binds go to
/// the `vk-qsub` FIFO ([`BindCall`]s in [`take_bind_outbox`]) instead of a
/// drain of it and a call on `vk-pipe-submit`.
pub fn qsub_binds_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("VICTORY_VK_QSUB_BINDS")
                .as_deref()
                .map(str::trim),
            Ok("0") | Ok("off")
        )
    })
}

thread_local! {
    /// Whether this thread's bind flushes go to [`BIND_OUTBOX`] (the
    /// submitter, around a memory half, with `vk-qsub` on).
    static BIND_OUTBOX_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static BIND_OUTBOX: std::cell::RefCell<Vec<BindCall>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Runs `f` with this thread's bind flushes queued ([`take_bind_outbox`])
/// instead of made.
pub(crate) fn with_bind_outbox<R>(f: impl FnOnce() -> R) -> R {
    let was = BIND_OUTBOX_ON.with(|c| c.replace(true));
    let r = f();
    BIND_OUTBOX_ON.with(|c| c.set(was));
    r
}

/// Whether this thread's bind flushes are queued now.
pub(crate) fn bind_outbox_on() -> bool {
    BIND_OUTBOX_ON.with(std::cell::Cell::get)
}

/// Queues `call` in this thread's outbox.
pub(crate) fn post_bind(call: BindCall) {
    BIND_OUTBOX.with(|b| b.borrow_mut().push(call));
}

/// This thread's queued bind calls, in order.
pub(crate) fn take_bind_outbox() -> Vec<BindCall> {
    BIND_OUTBOX.with(|b| std::mem::take(&mut *b.borrow_mut()))
}

impl SparsePool {
    /// The pool buffer and the condition-1 pre-touch (module doc), sent on
    /// `dev.queues.transfer` and waited for here. Fails if the card can't
    /// make the buffer, its sparse block isn't 64 KiB, it lacks aliased
    /// buffer residency, or unbound reads aren't guaranteed zero
    /// (`residencyNonResidentStrict`).
    pub fn new(dev: &Device, arena: ArenaId) -> Result<SparsePool> {
        let f = &dev.feats.core.features;
        if f.sparse_binding == vk::FALSE
            || f.sparse_residency_buffer == vk::FALSE
            || f.sparse_residency_aliased == vk::FALSE
        {
            return Err(Error::Unsupported(
                "sparse pool (needs sparseBinding, sparseResidencyBuffer and sparseResidencyAliased)",
            ));
        }
        if dev.props.sparse_properties.residency_non_resident_strict == vk::FALSE {
            return Err(Error::Unsupported(
                "sparse pool (needs residencyNonResidentStrict: unbound reads must be zero)",
            ));
        }
        if dev.props.limits.sparse_address_space_size < BUFFER_SIZE {
            return Err(Error::Other(format!(
                "sparse pool: the card's sparse address space is {:#x} bytes, the pool needs {BUFFER_SIZE:#x}",
                dev.props.limits.sparse_address_space_size
            )));
        }

        let d = &dev.device;
        // A title buffer's usage (the same set as `HostImport`).
        let usage = super::TITLE_BUFFER_USAGE;
        // Wave 10D: copy-backs copy the pool on the copy lane (`CONCURRENT`
        // when that is another family; `Device::share_copy_lane`).
        let mut share = [0u32; 3];
        let bci = dev.share_copy_lane(
            vk::BufferCreateInfo::default()
                .size(BUFFER_SIZE)
                .flags(
                    vk::BufferCreateFlags::SPARSE_BINDING
                        | vk::BufferCreateFlags::SPARSE_RESIDENCY
                        | vk::BufferCreateFlags::SPARSE_ALIASED,
                )
                .usage(usage),
            &mut share,
        );
        // SAFETY: valid create info; destroyed by `destroy` or on the error
        // paths below.
        let buffer = unsafe { d.create_buffer(&bci, None) }
            .map_err(|r| Error::vk("vkCreateBuffer (sparse pool)", r))?;
        // SAFETY: our buffer.
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        let fail = |e: Error| {
            // SAFETY: our buffer, with nothing bound or in flight.
            unsafe { d.destroy_buffer(buffer, None) };
            e
        };
        if req.alignment != PAGE {
            return Err(fail(Error::Other(format!(
                "sparse pool: the card's sparse block is {:#x} bytes, not {PAGE:#x}",
                req.alignment
            ))));
        }

        // The zero page's memory type must suit the temporary buffer that
        // zeroes it as well as the sparse buffer.
        let zero_span = zero_span_pages() * PAGE;
        let tbci = vk::BufferCreateInfo::default()
            .size(zero_span)
            .usage(vk::BufferUsageFlags::TRANSFER_DST);
        // SAFETY: valid create info; destroyed below.
        let tmp = match unsafe { d.create_buffer(&tbci, None) } {
            Ok(b) => b,
            Err(r) => return Err(fail(Error::vk("vkCreateBuffer (zero page)", r))),
        };
        // SAFETY: our buffer.
        let treq = unsafe { d.get_buffer_memory_requirements(tmp) };
        let Some(memory_type) = dev.memory_type(
            req.memory_type_bits & treq.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        ) else {
            // SAFETY: our buffer, never bound.
            unsafe { d.destroy_buffer(tmp, None) };
            return Err(fail(Error::Other(
                "sparse pool: no device-local memory type for the pool".into(),
            )));
        };

        // The zero page: one allocation, zeroed on the card.
        let zero = match allocate(dev, memory_type, zero_span, ZERO_PAGE) {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: our buffer, never bound.
                unsafe { d.destroy_buffer(tmp, None) };
                return Err(fail(e));
            }
        };
        let zeroed = (|| -> Result<()> {
            // SAFETY: fresh buffer and memory (`treq.size <= zero_span` for
            // a transfer buffer of that size, checked by the bind itself
            // under VVL).
            unsafe { d.bind_buffer_memory(tmp, zero, 0) }
                .map_err(|r| Error::vk("vkBindBufferMemory (zero page)", r))?;
            dev.once(|cb| {
                // SAFETY: recording into the one-shot buffer; `tmp` covers
                // the whole span.
                unsafe { d.cmd_fill_buffer(cb, tmp, 0, zero_span, 0) };
                dev.barrier(cb);
            })
            .map_err(|e| Error::Other(format!("sparse pool: zeroing the zero page: {e}")))
        })();
        // SAFETY: `once` has waited; nothing else uses the temporary buffer.
        unsafe { d.destroy_buffer(tmp, None) };
        if let Err(e) = zeroed {
            crate::vram::mem_freed(zero);
            // SAFETY: never bound to the pool.
            unsafe { d.free_memory(zero, None) };
            return Err(fail(e));
        }

        let mut pool = SparsePool {
            arena,
            buffer,
            address: 0,
            memory_type,
            zero,
            zero_span,
            blocks: Vec::new(),
            free_by_block: Vec::new(),
            live_blocks: 0,
            free_count: 0,
            bound: Bound::default(),
            queue: BindQueue::default(),
            remap: false,
            stamps: Stamps::new(),
            remapped: Vec::new(),
            held: false,
        };
        // From here `pool` owns the handles: an error path destroys it.
        if pretouch_wanted(
            dev.vvl,
            std::env::var("VICTORY_VK_PRETOUCH").ok().as_deref(),
        ) {
            if let Err(e) = pool.pretouch(dev) {
                pool.release(dev);
                return Err(e);
            }
        } else {
            eprintln!(
                "victory-vk: sparse pool pre-touch skipped (validation layer on, or VICTORY_VK_PRETOUCH=0)"
            );
        }
        // SAFETY: a buffer with device-address usage.
        pool.address = unsafe {
            d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        };
        Ok(pool)
    }

    /// Condition 1: one page of every 2 MiB region bound to the zero page,
    /// unless [`pretouch_wanted`] says no,
    /// one `vkQueueBindSparse` on the transfer queue, waited for.
    fn pretouch(&self, dev: &Device) -> Result<()> {
        let d = &dev.device;
        let regions = BUFFER_SIZE / REGION;
        let binds: Vec<vk::SparseMemoryBind> = (0..regions)
            .map(|r| {
                vk::SparseMemoryBind::default()
                    .resource_offset(r * REGION)
                    .size(PAGE)
                    .memory(self.zero)
                    .memory_offset(0)
            })
            .collect();
        let bb = [vk::SparseBufferMemoryBindInfo::default()
            .buffer(self.buffer)
            .binds(&binds)];
        let info = [vk::BindSparseInfo::default().buffer_binds(&bb)];
        let heap = dev.mem.memory_types[self.memory_type as usize].heap_index;
        let before = heap_usage(dev, heap);
        // SAFETY: a plain fence, destroyed below.
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|r| Error::vk("vkCreateFence (pre-touch)", r))?;
        let t0 = Instant::now();
        let sent = {
            let _tq = dev.transfer_queue.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: our buffer and zero page; `transfer_queue` serializes
            // `dev.queues.transfer` with `Submitter` and `tex::make_image_aliased`.
            let r = unsafe { d.queue_bind_sparse(dev.queues.transfer, &info, fence) }
                .map_err(|r| Error::vk("vkQueueBindSparse (pre-touch)", r));
            crate::list::card_gap::host(crate::list::card_gap::Host::BindSparse, t0);
            r
        };
        let waited = match sent {
            // SAFETY: our fence.
            Ok(()) => unsafe { d.wait_for_fences(&[fence], true, PRETOUCH_TIMEOUT_NS) }
                .map_err(|r| Error::vk("vkWaitForFences (pre-touch)", r)),
            Err(e) => Err(e),
        };
        let took: Duration = t0.elapsed();
        // If the bind failed or timed out, it may still be in flight: the fence
        // and the handles it names stay (leaked) rather than being destroyed under it.
        waited?;
        // SAFETY: signalled.
        unsafe { d.destroy_fence(fence, None) };
        let grew = match (before, heap_usage(dev, heap)) {
            (Some(a), Some(b)) => format!(", card heap {:+} MiB", (b as i64 - a as i64) >> 20),
            _ => String::new(),
        };
        // (victory-vk has no tracing dependency: it logs on stderr.)
        eprintln!(
            "victory-vk: sparse pool pre-touch: {regions} regions in {:.1} ms{grew}",
            took.as_secs_f64() * 1e3
        );
        Ok(())
    }

    /// Picks the most-occupied block that still has a free page (smallest
    /// non-zero `free_by_block[i].len()`), packing allocations into already
    /// busy blocks so cold blocks drain completely and can be `vkFreeMemory`'d.
    fn pop_free(&mut self) -> Option<Backing> {
        let block = self
            .free_by_block
            .iter()
            .enumerate()
            .filter(|&(i, v)| self.blocks[i].is_some() && !v.is_empty())
            .min_by_key(|&(_, v)| v.len())
            .map(|(i, _)| i)?;
        let page = self.free_by_block[block].pop()?;
        self.free_count -= 1;
        Some(Backing {
            block: block as u32,
            page,
        })
    }

    fn push_free(&mut self, b: Backing) {
        let free = &mut self.free_by_block[b.block as usize];
        if sparse_contig_on() {
            // Kept in descending order, so `pop` hands out the lowest page.
            let at = free.partition_point(|&p| p > b.page);
            free.insert(at, b.page);
        } else {
            free.push(b.page);
        }
        self.free_count += 1;
    }

    /// A backing for each of `pages` (the engine's `plan.back`), in order:
    /// reclaimed backings from the busiest block first, then new ones from
    /// blocks allocated as needed. Queues no binds.
    pub fn back(&mut self, dev: &Device, pages: &[PhysPage]) -> Result<Vec<(PhysPage, Backing)>> {
        let mut out: Vec<(PhysPage, Backing)> = Vec::with_capacity(pages.len());
        for &p in pages {
            if self.free_count == 0 {
                if let Err(e) = self.new_block(dev) {
                    // Hand back what this call took.
                    for &(_, b) in out.iter().rev() {
                        self.push_free(b);
                    }
                    return Err(e);
                }
            }
            let b = self.pop_free().expect("a block was just added");
            out.push((p, b));
        }
        Ok(out)
    }

    /// One more 64 MiB block (reusing a freed slot if any), its backings
    /// pushed so that page 0 comes out first.
    fn new_block(&mut self, dev: &Device) -> Result<()> {
        let t0 = Instant::now();
        let memory = allocate(
            dev,
            self.memory_type,
            block_bytes(),
            "vkAllocateMemory (sparse block)",
        )?;
        block_stat(
            BS_MADE,
            BS_MADE_NS,
            BS_MADE_MAX,
            t0.elapsed().as_nanos() as u64,
        );
        crate::vram::made(crate::vram::Site::Sparse, block_bytes());
        let pages: Vec<u32> = (0..block_pages()).rev().collect();
        if let Some(slot) = self.blocks.iter().position(|b| b.is_none()) {
            self.blocks[slot] = Some(memory);
            self.free_by_block[slot] = pages;
        } else {
            self.blocks.push(Some(memory));
            self.free_by_block.push(pages);
        }
        self.live_blocks += 1;
        self.free_count += block_pages() as usize;
        Ok(())
    }

    /// Queues the engine's binds, in order. A later bind of a page replaces
    /// an earlier queued one of it, in the same call or an earlier one (the
    /// batch holds one bind per page). `to: None` binds the zero page.
    /// Whether a bind is a remap is judged per page against the binds queued
    /// before it.
    pub fn bind(&mut self, binds: &[Bind]) {
        for b in binds {
            let off =
                b.va.checked_sub(POOL_BASE)
                    .filter(|&o| o < BUFFER_SIZE && o % PAGE == 0)
                    .unwrap_or_else(|| panic!("sparse bind at {:#x}: not a pool page", b.va));
            if sparse_prune_on() {
                // The remap is judged at the flush, by what the batch
                // changes (`prune`).
                let was = self.bound.at.get(&off).copied();
                self.queue.note_before(off, was);
                self.bound.set(off, b.to);
            } else if self.bound.set(off, b.to) {
                self.remap = true;
            }
            let (memory, memory_offset) = match b.to {
                Some(to) => (
                    self.blocks[to.block as usize].expect("sparse bind to freed block"),
                    u64::from(to.page) * PAGE,
                ),
                // The span's page that lines up with `off`, so zero binds of
                // pages next to each other join into one run.
                None => (self.zero, off % self.zero_span),
            };
            self.queue.set(off, memory, memory_offset);
        }
    }

    /// A pool offset (title address − `POOL_BASE`) at which `b`'s bytes show
    /// once the binds queued so far have landed, if any: where a copy to or
    /// from `b` goes. Only the binds made through [`SparsePool::bind`] count,
    /// never the engine's alias list. A page's address that was rebound to
    /// another backing, or to the zero page, is not one.
    ///
    /// The caller picks it **after** this release's binds are queued and uses
    /// it only in the same release (`MemRelease`, under the submitter's
    /// lock) or inside a copy-back item (same lock, no binds queued): a later
    /// remap of the address waits for that work as a reader.
    pub(crate) fn target(&self, b: Backing) -> Option<u64> {
        self.bound.target(b)
    }

    /// Whether binds are queued (the release reserves a transfer value only
    /// then). Call [`prune`](SparsePool::prune) first.
    pub fn pending(&self) -> bool {
        !self.queue.is_empty()
    }

    /// H29: whether the queued batch, flushed now, would be a remap (wait for
    /// the card's readers): what [`prune`](SparsePool::prune) would judge,
    /// without pruning (a second prune of one batch would judge against the
    /// queued binds, not the card's). Read only.
    pub fn remap_judged(&self) -> bool {
        if self.remap {
            return true;
        }
        sparse_prune_on()
            && self
                .queue
                .before
                .iter()
                .any(|(off, was)| was.is_some() && self.bound.at.get(off).copied() != *was)
    }

    /// `VICTORY_VK_SPARSE_PRUNE`: drops the queued binds that leave their
    /// page as this batch found it, and judges whether the batch remaps by
    /// the pages it changes. Called before [`pending`](SparsePool::pending)
    /// and [`flush`](SparsePool::flush) (a batch left empty is not sent). A
    /// no-op while off.
    pub fn prune(&mut self) {
        if !sparse_prune_on() {
            return;
        }
        let (dropped, remap) = self.queue.prune(&self.bound, &mut self.remapped);
        self.remap = remap;
        flush_stat(3, dropped);
    }

    /// H30: pool offsets `off..off + len` (clamped to the buffer) may be
    /// touched by queue `q`'s (0 graphics, 1 compute) value `v`, handed to
    /// Vulkan. Stamps only grow; the transfer queue (`q == 2`) needs none
    /// (a bind waits for its previous value).
    pub fn stamp(&mut self, q: usize, v: u64, off: u64, len: u64) {
        if q > 1 || len == 0 || off >= BUFFER_SIZE {
            return;
        }
        let end = off.saturating_add(len).min(BUFFER_SIZE);
        let (p0, p1) = ((off / PAGE) as usize, end.div_ceil(PAGE) as usize);
        let ops = self.stamps.stamp(p0, p1, q, v);
        h30_stat(H30_STAMP_CALLS, 1);
        h30_stat(H30_STAMP_PAGES, ops);
    }

    /// H30: title range `r` (title addresses), as [`stamp`](Self::stamp);
    /// the part outside the pool's title window is left out.
    pub fn stamp_title(&mut self, q: usize, v: u64, r: victory_mem::Range) {
        #[allow(clippy::unnecessary_min_or_max)]
        let start = r.start.max(POOL_BASE);
        let end = r.end.min(POOL_BASE + POOL_SIZE);
        if start < end {
            self.stamp(q, v, start - POOL_BASE, end - start);
        }
    }

    /// H30: the stamp of the page at pool offset `off` (`[graphics,
    /// compute]`; tests and the audit).
    pub fn stamp_at(&self, off: u64) -> [u64; 2] {
        self.stamps.get((off / PAGE) as usize)
    }

    /// H30: whether a page the pruned batch remaps is `pinned` (asked by
    /// title address; parking pages never are: no descriptor reaches them).
    /// Ask before the unpin log is taken (`MemRelease::flush_binds`).
    pub fn remap_pinned(&self, pinned: &dyn Fn(u64) -> bool) -> bool {
        self.remap
            && self
                .remapped
                .iter()
                .any(|&(off, _)| off < POOL_SIZE && pinned(POOL_BASE + off))
    }

    /// H30: what the pruned batch's bind must wait for, given the slot's
    /// readers (every graphics and compute value handed to Vulkan) and
    /// `done` (values those timelines are known to have reached):
    /// - no remap: nothing (`wait` 0, as before);
    /// - [`sparse_narrow_wait_on`] off, the prune off, or `pinned` (a
    ///   remapped page is pinned: [`remap_pinned`](Self::remap_pinned)):
    ///   the readers ([`RemapWaits::full`]);
    /// - else, per queue, the largest stamp of the remapped pages, capped at
    ///   the readers, and 0 once `done` has reached it.
    ///
    /// `src(off, was)` sorts each remapped page by where its old backing
    /// went ([`REMAP_SRCS`]; parking pages are sorted here). Counts the
    /// flush on the H30 line when it remaps.
    pub fn remap_waits(
        &self,
        readers: [u64; 2],
        done: [u64; 2],
        pinned: bool,
        src: &dyn Fn(u64, Backing) -> usize,
    ) -> RemapWaits {
        if !self.remap {
            return RemapWaits {
                wait: [0, 0],
                full: None,
            };
        }
        h30_stat(0, 1);
        h30_stat(1, self.remapped.len() as u64);
        for &(off, was) in &self.remapped {
            let s = if off >= POOL_SIZE {
                SRC_PARK
            } else {
                src(off, was).min(REMAP_SRCS - 1)
            };
            h30_stat(12 + s, 1);
        }
        let full = if !sparse_narrow_wait_on() {
            Some(FullWhy::Off)
        } else if !sparse_prune_on() || self.remapped.is_empty() {
            Some(FullWhy::PruneOff)
        } else if pinned {
            Some(FullWhy::Pinned)
        } else {
            None
        };
        let mut wait = readers;
        if full.is_none() {
            let mut need = [0u64; 2];
            for &(off, _) in &self.remapped {
                let s = self.stamps.get((off / PAGE) as usize);
                need = [need[0].max(s[0]), need[1].max(s[1])];
            }
            for q in 0..2 {
                wait[q] = if need[q] <= done[q] {
                    0
                } else {
                    need[q].min(readers[q])
                };
            }
        }
        match full {
            Some(why) => {
                h30_stat(4, 1);
                h30_stat(
                    match why {
                        FullWhy::Off => 5,
                        FullWhy::PruneOff => 6,
                        FullWhy::Pinned => 7,
                    },
                    1,
                );
            }
            None if wait == [0, 0] => h30_stat(2, 1),
            None => h30_stat(3, 1),
        }
        h30_stat(
            8,
            (0..2)
                .map(|q| readers[q].saturating_sub(wait[q].max(done[q])))
                .sum(),
        );
        RemapWaits { wait, full }
    }

    /// The live blocks: index and memory. `hold`: none of them is freed until
    /// [`release_blocks`](Self::release_blocks) (their memory is read and
    /// moved meanwhile, `mem::wddm`); a block emptied in between is freed by
    /// the first reclaim after.
    pub fn hold_blocks(&mut self) -> Vec<(u32, vk::DeviceMemory)> {
        self.held = true;
        self.blocks
            .iter()
            .enumerate()
            .filter_map(|(i, b)| b.map(|m| (i as u32, m)))
            .collect()
    }

    /// Ends [`hold_blocks`](Self::hold_blocks).
    pub fn release_blocks(&mut self) {
        self.held = false;
    }

    /// The memory type of a block ([`alloc_block`]).
    pub(crate) fn block_type(&self) -> u32 {
        self.memory_type
    }

    /// Puts each block of `moves` on its new memory: from here on a bind to
    /// one of its backings names the new memory, and every pool page that
    /// shows one of them is bound to it in the returned call (one bind a
    /// page run; the transfer timeline's previous value is all it waits for:
    /// the caller put the copy of the bytes there, behind every reader and
    /// writer of the old memory). Under the submitter's lock, held since
    /// before that copy was handed to the card, with no bind queued
    /// ([`pending`](Self::pending)); every later submission waits for the
    /// call's value. The caller frees the old memory once it has passed.
    ///
    /// A move whose block isn't on `old` any more is refused as a whole
    /// (`None`; blocks are held, so that is a caller's bug).
    pub fn move_blocks(&mut self, moves: &[BlockMove], slot: &TransferSlot) -> Option<BindCall> {
        if self.pending()
            || !moves
                .iter()
                .all(|m| self.blocks.get(m.block as usize).copied().flatten() == Some(m.old))
        {
            return None;
        }
        for m in moves {
            self.blocks[m.block as usize] = Some(m.new);
            for page in 0..block_pages() {
                let b = Backing {
                    block: m.block,
                    page,
                };
                for &off in self.bound.by.get(&b).map_or(&[][..], Vec::as_slice) {
                    self.queue.set(off, m.new, u64::from(page) * PAGE);
                }
            }
        }
        // Not a remap to wait for the readers of: the copy did.
        self.remap = false;
        Some(self.prepare_flush(slot, None))
    }

    /// (bytes of device memory the pool holds in live blocks, of those the
    /// bytes in backings free to hand out): WP-M23's card-budget line.
    pub fn bytes(&self) -> (u64, u64) {
        debug_assert_eq!(
            self.live_blocks,
            self.blocks.iter().filter(|b| b.is_some()).count()
        );
        (
            self.live_blocks as u64 * block_bytes(),
            self.free_count as u64 * PAGE,
        )
    }

    /// Returns `backings` to the free list at once. The caller defers it:
    /// `MemRelease` hands `plan.free` to `Retire` at the release epoch (the
    /// zero binds went out in that release, and that epoch covers every
    /// queue's in-flight readers, vk-lead 12-02).
    pub fn reclaim(&mut self, backings: &[Backing]) {
        for &b in backings {
            self.push_free(b);
        }
    }

    /// Returns `backings` to the free list and immediately `vkFreeMemory`s
    /// any completely-empty block, keeping the cushion for the card's memory
    /// pressure now ([`pressure_cushion_pages`]).
    /// `VICTORY_VK_SPARSE_FREE_BLOCKS=0` disables freeing blocks.
    pub fn reclaim_and_free(&mut self, device: &ash::Device, backings: &[Backing]) -> u64 {
        let cushion = pressure_cushion_pages(super::vram_pressure());
        self.reclaim_and_free_with_cushion(device, backings, cushion)
    }

    /// [`reclaim_and_free`](Self::reclaim_and_free) keeping `cushion` free
    /// pages after freeing an empty block (H35a: [`free_cushion_pages`],
    /// the reclaim's reserve; `VICTORY_VK_SPARSE_CUSHION=0`: 64 pages,
    /// 4 MiB; 12-17: less under memory pressure).
    pub fn reclaim_and_free_with_cushion(
        &mut self,
        device: &ash::Device,
        backings: &[Backing],
        cushion: usize,
    ) -> u64 {
        self.reclaim(backings);
        if self.held {
            return 0;
        }
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| {
            std::env::var("VICTORY_VK_SPARSE_FREE_BLOCKS").map_or(true, |v| v.trim() != "0")
        }) {
            return 0;
        }
        let empty: Vec<bool> = (0..self.blocks.len())
            .map(|i| {
                self.blocks[i].is_some() && self.free_by_block[i].len() == block_pages() as usize
            })
            .collect();
        let (to_free, kept) = plan_block_frees(self.free_count, &empty, cushion);
        let mut freed_blocks = 0u64;
        for i in to_free {
            let mem = self.blocks[i].take().unwrap();
            self.free_by_block[i].clear();
            self.free_by_block[i].shrink_to_fit();
            self.live_blocks -= 1;
            self.free_count -= block_pages() as usize;
            let t0 = Instant::now();
            crate::vram::mem_freed(mem);
            // SAFETY: all 1024 pages of block `i` are in `free_by_block`,
            // meaning every alias was zero-bound and its release epoch has
            // retired on the card before `reclaim_and_free` ran.
            unsafe { device.free_memory(mem, None) };
            block_stat(
                BS_FREED,
                BS_FREED_NS,
                BS_FREED_MAX,
                t0.elapsed().as_nanos() as u64,
            );
            crate::vram::freed(crate::vram::Site::Sparse, block_bytes());
            freed_blocks += 1;
        }
        if kept > 0 {
            BLOCK_STATS[BS_KEPT].fetch_add(kept, std::sync::atomic::Ordering::Relaxed);
        }
        // Said at most once a second (the blocks' figures are on the 10 s
        // line): a retire per release could log each time.
        static SAID_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let now_ms = crate::pace::now_ns() / 1_000_000 + 1;
        let said = SAID_MS.load(std::sync::atomic::Ordering::Relaxed);
        if freed_blocks > 0
            && now_ms.saturating_sub(said) >= 1000
            && SAID_MS
                .compare_exchange(
                    said,
                    now_ms,
                    std::sync::atomic::Ordering::Relaxed,
                    std::sync::atomic::Ordering::Relaxed,
                )
                .is_ok()
        {
            let (live_bytes, free_bytes) = self.bytes();
            tracing::info!(
                blocks_freed = freed_blocks,
                mb_freed = (freed_blocks * block_bytes()) >> 20,
                sparse_mb = live_bytes >> 20,
                free_mb = free_bytes >> 20,
                "vk: freed empty sparse 64 MiB blocks"
            );
        }
        freed_blocks * block_bytes()
    }

    /// Sends the queued binds in one `vkQueueBindSparse` on `slot.queue`
    /// that signals `slot.value` on `slot.semaphore`: always, even with
    /// nothing queued (the value is reserved). When the batch holds a remap
    /// it waits on `slot.readers` first; and whenever `slot.prev > 0` it
    /// waits for the transfer timeline to reach `prev`.
    pub fn flush(&mut self, dev: &Device, slot: &TransferSlot) -> Result<()> {
        self.flush_with(dev, slot, None)
    }

    /// [`flush`](Self::flush), with H30's waits for a remap: `Some(w)`
    /// waits for graphics value `w[0]` and compute value `w[1]` (a 0 is no
    /// wait) instead of the slot's readers ([`SparsePool::remap_waits`],
    /// called after [`prune`](Self::prune)). `None`: the readers, as before.
    pub fn flush_with(
        &mut self,
        dev: &Device,
        slot: &TransferSlot,
        waits: Option<[u64; 2]>,
    ) -> Result<()> {
        self.prepare_flush(slot, waits).call(dev)
    }

    /// [`flush_with`](Self::flush_with)'s bookkeeping, under the pool's
    /// lock: the queued binds taken and the batch spent; the driver call is
    /// [`BindCall::call`] (made now, or by `vk-qsub` in FIFO order,
    /// `VICTORY_VK_QSUB_BINDS`).
    pub fn prepare_flush(&mut self, slot: &TransferSlot, waits: Option<[u64; 2]>) -> BindCall {
        let mut binds = Vec::new();
        // A batch not pruned yet (a caller that skipped `prune`): judged
        // now, as `prune` would.
        if !self.queue.before.is_empty() {
            self.prune();
        }
        self.queue.drain_into(&mut binds);
        flush_stat(0, 1);
        flush_stat(1, binds.len() as u64);
        flush_stat(2, binds.iter().map(|b| b.size / PAGE).sum());
        let (zr, zp) = binds
            .iter()
            .filter(|b| b.memory == self.zero)
            .fold((0, 0), |(r, p), b| (r + 1, p + b.size / PAGE));
        flush_stat(7, zr);
        flush_stat(8, zp);
        flush_stat(4, u64::from(self.remap));
        // What to wait for: the readers of a remap, and always the transfer
        // timeline's previous value (`prev == 0` is already reached: a
        // timeline starts at 0), so every operation on the transfer queue
        // follows the one before it (Neon 2.1).
        let mut wait = [vk::Semaphore::null(); 3];
        let mut wait_values = [0u64; 3];
        let mut n = 0;
        if self.remap {
            for (q, (s, v)) in slot.readers.into_iter().enumerate() {
                // H30: the narrowed value (never past the reader's), or none.
                let v = waits.map_or(v, |w| w[q].min(v));
                if waits.is_some() && v == 0 {
                    continue;
                }
                (wait[n], wait_values[n]) = (s, v);
                n += 1;
            }
        }
        if slot.prev > 0 {
            (wait[n], wait_values[n]) = (slot.semaphore, slot.prev);
            n += 1;
        }
        // The batch is spent once taken (the value is reserved, and the
        // call is always made; a failure is fatal to the release).
        self.remap = false;
        self.remapped.clear();
        BindCall {
            queue: slot.queue,
            buffer: self.buffer,
            binds,
            wait,
            wait_values,
            n,
            signal: slot.semaphore,
            value: slot.value,
        }
    }

    pub fn destroy(self, dev: &Device) {
        let mut pool = self;
        pool.release(dev);
    }

    /// Destroys the buffer, the blocks and the zero page. The caller has
    /// waited for every use.
    fn release(&mut self, dev: &Device) {
        // SAFETY: ours, and idle (callers wait before destroying).
        unsafe {
            dev.device.destroy_buffer(self.buffer, None);
            for m in self.blocks.iter().flatten() {
                crate::vram::mem_freed(*m);
                dev.device.free_memory(*m, None);
            }
            crate::vram::mem_freed(self.zero);
            dev.device.free_memory(self.zero, None);
        }
        self.blocks.clear();
        self.free_by_block.clear();
        self.live_blocks = 0;
        self.free_count = 0;
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

    use victory_mem::{PAGE, SectionId};

    use super::*;
    use crate::submit::Timeline;
    use crate::testkit::Kit;

    const SECOND: u64 = 1_000_000_000;
    const SHORT: u64 = 100_000_000;

    /// One pool for the test binary (its pre-touch takes ~1.5 s), taken by
    /// one test at a time. Each test uses its own addresses and sections.
    fn pool(k: &Kit) -> MutexGuard<'static, SparsePool> {
        static POOL: OnceLock<Mutex<SparsePool>> = OnceLock::new();
        POOL.get_or_init(|| Mutex::new(SparsePool::new(&k.dev, ArenaId(9)).expect("pool")))
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// The transfer slot submit would hand out: `value` on `t`, readers
    /// graphics and compute at `g` and `c`.
    fn slot(
        k: &Kit,
        t: &Timeline,
        value: u64,
        g: (&Timeline, u64),
        c: (&Timeline, u64),
    ) -> TransferSlot {
        TransferSlot {
            queue: k.dev.queues.transfer,
            semaphore: t.semaphore,
            value,
            prev: 0,
            readers: [(g.0.semaphore, g.1), (c.0.semaphore, c.1)],
            done: [0, 0],
        }
    }

    fn signal(k: &Kit, t: &Timeline, value: u64) {
        let si = vk::SemaphoreSignalInfo::default()
            .semaphore(t.semaphore)
            .value(value);
        // SAFETY: a timeline of ours, signalled upward from the host.
        unsafe { k.dev.device.signal_semaphore(&si) }.expect("signal");
    }

    fn page(section: u32, page: u32) -> PhysPage {
        PhysPage {
            section: SectionId(section),
            page,
        }
    }

    /// Fills `len` bytes at title address `va` with `word` (graphics queue).
    fn fill(k: &Kit, p: &SparsePool, va: u64, len: u64, word: u32) {
        k.dev
            .once(|cb| {
                // SAFETY: recording into the kit's one-shot buffer; `va` is
                // backed (the card never writes the zero page).
                unsafe {
                    k.dev
                        .device
                        .cmd_fill_buffer(cb, p.buffer, va - POOL_BASE, len, word)
                };
                k.dev.barrier(cb);
            })
            .expect("fill");
    }

    /// The `len` bytes at title address `va`, as the card reads them.
    fn read(k: &Kit, p: &SparsePool, va: u64, len: u64) -> Vec<u8> {
        let out = k
            .dev
            .buffer(
                len,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .expect("readback buffer");
        k.dev
            .once(|cb| {
                let region = vk::BufferCopy {
                    src_offset: va - POOL_BASE,
                    dst_offset: 0,
                    size: len,
                };
                // SAFETY: both buffers live until `once` has waited.
                unsafe {
                    k.dev
                        .device
                        .cmd_copy_buffer(cb, p.buffer, out.buffer, &[region])
                };
                k.dev.host_read_barrier(cb);
            })
            .expect("read");
        // SAFETY: mapped host-coherent memory of `len` bytes, written above.
        let v = unsafe { std::slice::from_raw_parts(out.mapped, len as usize) }.to_vec();
        k.dev.free(&out);
        v
    }

    fn word(w: u32, n: usize) -> Vec<u8> {
        w.to_le_bytes().repeat(n)
    }

    #[test]
    fn vk_cpu_the_pool_reports_block_and_free_bytes() {
        // WP-M23: no card needed for the arithmetic (a pool made by hand).
        let pool = SparsePool {
            arena: ArenaId(1),
            buffer: vk::Buffer::null(),
            address: 0,
            memory_type: 0,
            zero: vk::DeviceMemory::null(),
            zero_span: PAGE,
            blocks: vec![Some(vk::DeviceMemory::null()); 3],
            free_by_block: vec![vec![1, 2, 3, 4, 5], Vec::new(), Vec::new()],
            live_blocks: 3,
            free_count: 5,
            bound: Bound::default(),
            queue: BindQueue::default(),
            remap: false,
            stamps: Stamps::new(),
            remapped: Vec::new(),
            held: false,
        };
        assert_eq!(pool.bytes(), (3 * block_bytes(), 5 * PAGE));
        std::mem::forget(pool); // no handles to destroy: nothing was made
    }

    /// `VICTORY_VK_SPARSE_CONTIG`: backings given back in any order come
    /// out lowest first, so pages backed together get neighbouring backings
    /// (their binds join into runs); the busiest block still goes first.
    #[test]
    fn vk_cpu_freed_backings_come_out_lowest_first_from_the_busiest_block() {
        let mut pool = SparsePool {
            arena: ArenaId(1),
            buffer: vk::Buffer::null(),
            address: 0,
            memory_type: 0,
            zero: vk::DeviceMemory::null(),
            zero_span: PAGE,
            blocks: vec![Some(vk::DeviceMemory::null()); 2],
            free_by_block: vec![Vec::new(), Vec::new()],
            live_blocks: 2,
            free_count: 0,
            bound: Bound::default(),
            queue: BindQueue::default(),
            remap: false,
            stamps: Stamps::new(),
            remapped: Vec::new(),
            held: false,
        };
        for page in [9, 3, 7, 4, 5, 8] {
            pool.push_free(Backing { block: 1, page });
        }
        for page in [20, 21, 22, 23, 24, 25, 26] {
            pool.push_free(Backing { block: 0, page });
        }
        let out: Vec<(u32, u32)> = (0..6)
            .map(|_| pool.pop_free().map(|b| (b.block, b.page)).unwrap())
            .collect();
        if sparse_contig_on() {
            assert_eq!(out, vec![(1, 3), (1, 4), (1, 5), (1, 7), (1, 8), (1, 9)]);
        } else {
            assert_eq!(out, vec![(1, 8), (1, 5), (1, 4), (1, 7), (1, 3), (1, 9)]);
        }
        assert_eq!(pool.pop_free().map(|b| b.block), Some(0));
        std::mem::forget(pool); // no handles to destroy: nothing was made
    }

    #[test]
    fn vk_cpu_h35a_block_cushion_is_the_reclaim_reserve() {
        // On: the reclaim's reserve in pages (128 MiB of 64 KiB pages).
        assert_eq!(cushion_pages(true, 128), ((128u64 << 20) / PAGE) as usize);
        // Never under the old cushion; a reserve of 0 is the old rule.
        assert_eq!(cushion_pages(true, 0), OLD_CUSHION_PAGES);
        // Off: the old 4 MiB.
        assert_eq!(cushion_pages(false, 128), OLD_CUSHION_PAGES);
        // The 10 s line carries the blocks' figures.
        assert!(take_flush_report().contains("blocks[cushion_mb="));
    }

    /// 12-17: the cushion drops under the card's memory pressure: H35a's
    /// under 95 % of the budget, the old 4 MiB from 95 %, none at or over
    /// it (every empty block is freed); `=0` keeps H35a's always. And the
    /// block plan frees accordingly.
    #[test]
    fn vk_cpu_cushion_drops_under_vram_pressure() {
        use crate::mem::VramPressure as V;
        assert_eq!(V::from_permille(0), V::Normal);
        assert_eq!(V::from_permille(949), V::Normal);
        assert_eq!(V::from_permille(950), V::High);
        assert_eq!(V::from_permille(999), V::High);
        assert_eq!(V::from_permille(1000), V::Over);
        assert_eq!(V::from_permille(1059), V::Over);
        let normal = cushion_pages(true, 128);
        assert_eq!(normal, 2048);
        assert_eq!(cushion_at(true, V::Normal, normal), normal);
        assert_eq!(cushion_at(true, V::High, normal), OLD_CUSHION_PAGES);
        assert_eq!(cushion_at(true, V::Over, normal), 0);
        for p in [V::Normal, V::High, V::Over] {
            assert_eq!(cushion_at(false, p, normal), normal, "off: H35a's cushion");
        }
        // Three empty blocks (and one busy one) with 10 free pages besides:
        // the playtest's `kept=374 freed=0` under 128 MiB, and the fix.
        let empty = [true, false, true, true];
        let b = block_pages() as usize;
        let plan = |free, p| plan_block_frees(free, &empty, cushion_at(true, p, normal));
        let free = 3 * b + 10;
        assert_eq!(plan(free, V::Normal), (vec![], 3), "128 MiB kept");
        assert_eq!(plan(free, V::High), (vec![0, 2], 1), "4 MiB kept");
        assert_eq!(
            plan(free, V::Over),
            (vec![0, 2, 3], 0),
            "every empty block freed"
        );
        // With the 128 MiB cushion and one block more, that one goes.
        assert_eq!(plan(normal + b + 10, V::Normal), (vec![0], 2));
        // The real pressure with no fresh budget read is `Normal`, and so
        // the cushion is H35a's unless a read says otherwise.
        assert!(pressure_cushion_pages(crate::mem::vram_pressure()) <= free_cushion_pages());
    }

    #[test]
    fn vk_cpu_wave_d_sparse_blocks_are_4_mib_unless_asked() {
        assert_eq!(block_pages_for(None), 64, "4 MiB of 64 KiB pages");
        assert_eq!(block_pages_for(Some("16")), 256, "Wave D's 16 MiB");
        assert_eq!(block_pages_for(Some(" 8 ")), 128);
        assert_eq!(block_pages_for(Some("0")), 64, "0 is the default");
        assert_eq!(block_pages_for(Some("junk")), 64);
        assert_eq!(block_pages_for(Some("1000")), 1024, "at most 64 MiB");
        assert_eq!(block_bytes(), u64::from(block_pages()) * PAGE);
    }

    #[test]
    fn vk_cpu_pretouch_is_off_with_the_validation_layer_unless_asked() {
        // Rung 0, run 1112: with VVL the pre-touch took ~55 s inside
        // Backend::new and the title's 30 s heartbeat watchdog fired.
        assert!(pretouch_wanted(false, None));
        assert!(!pretouch_wanted(true, None));
        assert!(pretouch_wanted(true, Some("1")));
        assert!(!pretouch_wanted(false, Some("0")));
        assert!(
            !pretouch_wanted(true, Some("x")),
            "anything else: the default"
        );
    }

    #[test]
    fn vk_gpu_a_backed_page_shows_the_same_bytes_at_every_alias() {
        let Some(k) = Kit::for_test() else { return };
        let mut p = pool(k);
        let (t, g, c) = (
            Timeline::new(&k.dev).unwrap(),
            Timeline::new(&k.dev).unwrap(),
            Timeline::new(&k.dev).unwrap(),
        );
        let got = p.back(&k.dev, &[page(1, 0)]).unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].0, page(1, 0));
        let b = got[0].1;
        // The pool's first page, one mid-pool, and its last page (2^37 − 64 KiB).
        let vas = [
            POOL_BASE,
            POOL_BASE + (5 << 30) + PAGE,
            POOL_BASE + POOL_SIZE - PAGE,
        ];
        p.bind(&vas.map(|va| Bind { va, to: Some(b) }));
        assert!(p.pending());
        p.flush(&k.dev, &slot(k, &t, 1, (&g, 0), (&c, 0))).unwrap();
        assert!(!p.pending());
        assert!(t.wait(&k.dev, 1, SECOND).unwrap());
        fill(k, &p, vas[1] + 0x100, 16, 0xDEAD_BEEF);
        for va in vas {
            assert_eq!(read(k, &p, va + 0x100, 16), word(0xDEAD_BEEF, 4), "{va:#x}");
        }
        p.bind(&vas.map(|va| Bind { va, to: None }));
        p.flush(&k.dev, &slot(k, &t, 2, (&g, 0), (&c, 0))).unwrap();
        assert!(t.wait(&k.dev, 2, SECOND).unwrap());
        p.reclaim(&[b]);
        for tl in [t, g, c] {
            tl.destroy(&k.dev);
        }
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_zero_bound_and_never_bound_addresses_read_zero() {
        let Some(k) = Kit::for_test() else { return };
        let mut p = pool(k);
        let (t, g, c) = (
            Timeline::new(&k.dev).unwrap(),
            Timeline::new(&k.dev).unwrap(),
            Timeline::new(&k.dev).unwrap(),
        );
        let b = p.back(&k.dev, &[page(2, 0)]).unwrap()[0].1;
        // A region's first page: the one the pre-touch bound to the zero page.
        let va = POOL_BASE + (7 << 30);
        p.bind(&[Bind { va, to: Some(b) }]);
        p.flush(&k.dev, &slot(k, &t, 1, (&g, 0), (&c, 0))).unwrap();
        assert!(t.wait(&k.dev, 1, SECOND).unwrap());
        fill(k, &p, va, PAGE, 0xFFFF_FFFF);
        assert_eq!(read(k, &p, va + PAGE - 16, 16), word(0xFFFF_FFFF, 4));
        // Back to the zero page: the backing's bytes no longer show there.
        p.bind(&[Bind { va, to: None }]);
        p.flush(&k.dev, &slot(k, &t, 2, (&g, 0), (&c, 0))).unwrap();
        assert!(t.wait(&k.dev, 2, SECOND).unwrap());
        assert_eq!(read(k, &p, va, 64), vec![0; 64]);
        p.reclaim(&[b]);
        // A pre-touched page never backed, and a page in its region never bound.
        let region = POOL_BASE + (9 << 30);
        assert_eq!(read(k, &p, region, 64), vec![0; 64]);
        assert_eq!(read(k, &p, region + 3 * PAGE + 0x40, 64), vec![0; 64]);
        for tl in [t, g, c] {
            tl.destroy(&k.dev);
        }
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_a_remap_waits_for_its_readers_and_a_fresh_bind_does_not() {
        let Some(k) = Kit::for_test() else { return };
        let mut p = pool(k);
        let (t, g, c) = (
            Timeline::new(&k.dev).unwrap(),
            Timeline::new(&k.dev).unwrap(),
            Timeline::new(&k.dev).unwrap(),
        );
        let got = p.back(&k.dev, &[page(3, 0), page(3, 1)]).unwrap();
        let (b0, b1) = (got[0].1, got[1].1);
        assert_ne!(b0, b1);
        let va = POOL_BASE + (11 << 30) + 2 * PAGE;
        // Fresh: lands although the readers (graphics 5, compute 7) never signal.
        p.bind(&[Bind { va, to: Some(b0) }]);
        p.flush(&k.dev, &slot(k, &t, 1, (&g, 5), (&c, 7))).unwrap();
        assert!(t.wait(&k.dev, 1, SECOND).unwrap(), "a fresh bind waited");
        // Remap to another backing: waits for both readers.
        p.bind(&[Bind { va, to: Some(b1) }]);
        p.flush(&k.dev, &slot(k, &t, 2, (&g, 5), (&c, 7))).unwrap();
        assert!(!t.wait(&k.dev, 2, SHORT).unwrap(), "a remap didn't wait");
        signal(k, &g, 5);
        assert!(
            !t.wait(&k.dev, 2, SHORT).unwrap(),
            "a remap didn't wait for compute"
        );
        signal(k, &c, 7);
        assert!(t.wait(&k.dev, 2, SECOND).unwrap());
        // The zero page in place of real backing is a remap too.
        p.bind(&[Bind { va, to: None }]);
        p.flush(&k.dev, &slot(k, &t, 3, (&g, 6), (&c, 7))).unwrap();
        assert!(
            !t.wait(&k.dev, 3, SHORT).unwrap(),
            "a zero bind didn't wait"
        );
        signal(k, &g, 6);
        assert!(t.wait(&k.dev, 3, SECOND).unwrap());
        p.reclaim(&[b0, b1]);
        for tl in [t, g, c] {
            tl.destroy(&k.dev);
        }
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_flush_signals_its_value_with_nothing_queued() {
        let Some(k) = Kit::for_test() else { return };
        let mut p = pool(k);
        let (t, g, c) = (
            Timeline::new(&k.dev).unwrap(),
            Timeline::new(&k.dev).unwrap(),
            Timeline::new(&k.dev).unwrap(),
        );
        assert!(!p.pending());
        p.flush(&k.dev, &slot(k, &t, 4, (&g, 100), (&c, 100)))
            .unwrap();
        assert!(t.wait(&k.dev, 4, SECOND).unwrap());
        for tl in [t, g, c] {
            tl.destroy(&k.dev);
        }
        k.vvl_check().unwrap();
    }

    /// WP-M11 (L2): every flush waits for the transfer timeline's previous
    /// value, a fresh bind too; `prev == 0` waits for nothing.
    #[test]
    fn vk_gpu_a_flush_waits_for_the_previous_transfer_value() {
        let Some(k) = Kit::for_test() else { return };
        let mut p = pool(k);
        let (t, g, c) = (
            Timeline::new(&k.dev).unwrap(),
            Timeline::new(&k.dev).unwrap(),
            Timeline::new(&k.dev).unwrap(),
        );
        // Value 10 follows 9, which nobody has signalled yet; the bind is
        // fresh (no remap), so only `prev` can hold it.
        let mut held = slot(k, &t, 10, (&g, 0), (&c, 0));
        held.prev = 9;
        p.flush(&k.dev, &held).unwrap();
        assert!(
            !t.wait(&k.dev, 10, SHORT).unwrap(),
            "a flush ran ahead of the previous transfer value"
        );
        signal(k, &t, 9);
        assert!(t.wait(&k.dev, 10, SECOND).unwrap());
        // No previous value: nothing to wait for.
        p.flush(&k.dev, &slot(k, &t, 11, (&g, 0), (&c, 0))).unwrap();
        assert!(t.wait(&k.dev, 11, SECOND).unwrap());
        for tl in [t, g, c] {
            tl.destroy(&k.dev);
        }
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_a_reclaimed_backing_is_handed_out_before_new_memory() {
        let Some(k) = Kit::for_test() else { return };
        let mut p = pool(k);
        let got: Vec<Backing> = p
            .back(&k.dev, &[page(4, 0), page(4, 1), page(4, 2)])
            .unwrap()
            .into_iter()
            .map(|(_, b)| b)
            .collect();
        assert!(got[0] != got[1] && got[1] != got[2] && got[0] != got[2]);
        p.reclaim(&[got[1]]);
        let again = p.back(&k.dev, &[page(4, 3)]).unwrap();
        assert_eq!(again, vec![(page(4, 3), got[1])]);
        // More than a block's worth: every backing distinct.
        let many = p
            .back(
                &k.dev,
                &(0..block_pages() + 8)
                    .map(|i| page(5, i))
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let mut seen: Vec<Backing> = many.iter().map(|(_, b)| *b).collect();
        seen.extend([got[0], got[1], got[2]]);
        let n = seen.len();
        seen.sort_by_key(|b| (b.block, b.page));
        seen.dedup();
        assert_eq!(seen.len(), n, "a backing was handed out twice");
        p.reclaim(&seen);
        k.vvl_check().unwrap();
    }

    /// H35a: freeing empty blocks never takes the free list under the
    /// cushion ([`free_cushion_pages`]), and frees only whole empty blocks.
    #[test]
    fn vk_gpu_h35a_freeing_empty_blocks_keeps_the_cushion() {
        let Some(k) = Kit::for_test() else { return };
        let mut p = pool(k);
        let pages: Vec<PhysPage> = (0..3 * block_pages()).map(|i| page(11, i)).collect();
        let got: Vec<Backing> = p
            .back(&k.dev, &pages)
            .unwrap()
            .into_iter()
            .map(|(_, b)| b)
            .collect();
        let (live_mid, free_mid) = p.bytes();
        let free_mid = (free_mid / PAGE) as usize + got.len();
        // H35a's cushion as such (the test card's memory pressure, which
        // `reclaim_and_free` reads, is not the question here).
        let cushion = free_cushion_pages();
        let freed = p.reclaim_and_free_with_cushion(&k.dev.device, &got, cushion);
        let (live_end, free_end) = p.bytes();
        let free_end = (free_end / PAGE) as usize;
        assert_eq!(
            live_mid - live_end,
            freed,
            "the bytes freed are whole blocks"
        );
        assert_eq!(freed % block_bytes(), 0);
        assert_eq!(free_mid - free_end, (freed / PAGE) as usize);
        assert!(
            free_end >= cushion.min(free_mid),
            "free {free_end} pages under the cushion {cushion} (had {free_mid})"
        );
        if free_mid < block_pages() as usize + cushion {
            assert_eq!(freed, 0, "nothing freed under the cushion");
        }
        k.vvl_check().unwrap();
    }

    /// WP-M8b: within one batch the later bind of a page wins, whether the
    /// earlier one stands alone or sits inside a merged run.
    #[test]
    fn vk_gpu_a_later_bind_in_the_same_batch_wins() {
        let Some(k) = Kit::for_test() else { return };
        let mut p = pool(k);
        let (t, g, c) = (
            Timeline::new(&k.dev).unwrap(),
            Timeline::new(&k.dev).unwrap(),
            Timeline::new(&k.dev).unwrap(),
        );
        // Plenty of backings, so four of them are consecutive pages of a block.
        let got: Vec<Backing> = p
            .back(
                &k.dev,
                &(0..2 * block_pages())
                    .map(|i| page(7, i))
                    .collect::<Vec<_>>(),
            )
            .unwrap()
            .into_iter()
            .map(|(_, b)| b)
            .collect();
        let set: std::collections::HashSet<(u32, u32)> =
            got.iter().map(|b| (b.block, b.page)).collect();
        let first = got
            .iter()
            .find(|b| (1..4).all(|i| set.contains(&(b.block, b.page + i))))
            .expect("four consecutive backings");
        let run: Vec<Backing> = (0..4)
            .map(|i| Backing {
                block: first.block,
                page: first.page + i,
            })
            .collect();
        let others: Vec<Backing> = got.iter().copied().filter(|b| !run.contains(b)).collect();
        let (d, e0, e1) = (others[0], others[1], others[2]);

        // Mark every backing through addresses of its own.
        let (a, b, v) = (
            POOL_BASE + (13 << 30),
            POOL_BASE + (14 << 30),
            POOL_BASE + (15 << 30),
        );
        let marks: Vec<(Backing, u32)> = run
            .iter()
            .copied()
            .zip(0x100..)
            .chain([(d, 0xD0), (e0, 0xE0), (e1, 0xE1)])
            .collect();
        let binds: Vec<Bind> = marks
            .iter()
            .enumerate()
            .map(|(i, &(to, _))| Bind {
                va: a + i as u64 * 2 * PAGE,
                to: Some(to),
            })
            .collect();
        p.bind(&binds);
        p.flush(&k.dev, &slot(k, &t, 1, (&g, 0), (&c, 0))).unwrap();
        assert!(t.wait(&k.dev, 1, SECOND).unwrap());
        for (bind, &(_, w)) in binds.iter().zip(&marks) {
            fill(k, &p, bind.va + 0x100, 16, w);
        }

        // One batch: the four-page run, its third page rebound to `d`; and
        // a page bound to `e0`, then to `e1`.
        let run_binds: Vec<Bind> = (0..4)
            .map(|i| Bind {
                va: b + i * PAGE,
                to: Some(run[i as usize]),
            })
            .collect();
        p.bind(&run_binds);
        assert_eq!(p.queue.runs.len(), 1, "the run merged");
        p.bind(&[
            Bind {
                va: b + 2 * PAGE,
                to: Some(d),
            },
            Bind {
                va: v,
                to: Some(e0),
            },
            Bind {
                va: v,
                to: Some(e1),
            },
        ]);
        // [c0 c1] [d] [c3] and [e1]: nothing of the replaced binds is left.
        assert_eq!(p.queue.runs.len(), 4);
        p.flush(&k.dev, &slot(k, &t, 2, (&g, 0), (&c, 0))).unwrap();
        assert!(t.wait(&k.dev, 2, SECOND).unwrap());
        for (i, w) in [0x100, 0x101, 0xD0, 0x103].into_iter().enumerate() {
            assert_eq!(
                read(k, &p, b + i as u64 * PAGE + 0x100, 16),
                word(w, 4),
                "page {i} of the run"
            );
        }
        assert_eq!(read(k, &p, v + 0x100, 16), word(0xE1, 4), "bound twice");

        // Back to the zero page and release.
        let zero: Vec<Bind> = binds
            .iter()
            .map(|x| x.va)
            .chain((0..4).map(|i| b + i * PAGE))
            .chain([v])
            .map(|va| Bind { va, to: None })
            .collect();
        p.bind(&zero);
        p.flush(&k.dev, &slot(k, &t, 3, (&g, 0), (&c, 0))).unwrap();
        assert!(t.wait(&k.dev, 3, SECOND).unwrap());
        p.reclaim(&got);
        for tl in [t, g, c] {
            tl.destroy(&k.dev);
        }
        k.vvl_check().unwrap();
    }

    /// H30: a pool made by hand (no card), its blocks null handles.
    fn cpu_pool() -> SparsePool {
        SparsePool {
            arena: ArenaId(1),
            buffer: vk::Buffer::null(),
            address: 0,
            memory_type: 0,
            zero: vk::DeviceMemory::null(),
            zero_span: PAGE,
            blocks: vec![Some(vk::DeviceMemory::null()); 1],
            free_by_block: vec![Vec::new()],
            live_blocks: 1,
            free_count: 0,
            bound: Bound::default(),
            queue: BindQueue::default(),
            remap: false,
            stamps: Stamps::new(),
            remapped: Vec::new(),
            held: false,
        }
    }

    /// H30: stamps keep each queue's largest value per page, across a chunk
    /// boundary, in the parking pages too, and never outside the buffer.
    #[test]
    fn vk_cpu_h30_stamps_keep_each_queues_largest_value_per_page() {
        let mut p = cpu_pool();
        let edge = STAMP_CHUNK as u64 * PAGE;
        // Pages edge-1, edge, edge+1 (a run over the chunk boundary).
        p.stamp(0, 5, edge - PAGE + 0x10, 2 * PAGE);
        assert_eq!(p.stamp_at(edge - 2 * PAGE), [0, 0]);
        for off in [edge - PAGE, edge, edge + PAGE] {
            assert_eq!(p.stamp_at(off), [5, 0], "{off:#x}");
        }
        assert_eq!(p.stamp_at(edge + 2 * PAGE), [0, 0]);
        // A lower value never lowers it; the other queue is its own.
        p.stamp(0, 3, edge, PAGE);
        p.stamp(1, 9, edge, 1);
        assert_eq!(p.stamp_at(edge), [5, 9]);
        // Transfer (2) needs none; an empty range stamps nothing.
        p.stamp(2, 50, edge, PAGE);
        p.stamp(0, 50, edge, 0);
        assert_eq!(p.stamp_at(edge), [5, 9]);
        // Title ranges: only the part in the pool window.
        p.stamp_title(
            0,
            7,
            victory_mem::Range::new(POOL_BASE + POOL_SIZE - PAGE, 4 * PAGE),
        );
        assert_eq!(p.stamp_at(POOL_SIZE - PAGE), [7, 0]);
        assert_eq!(
            p.stamp_at(POOL_SIZE),
            [0, 0],
            "parking: not by a title range"
        );
        // The parking pages take offsets; past the buffer nothing happens.
        p.stamp(1, 4, POOL_SIZE + PAGE, PAGE);
        assert_eq!(p.stamp_at(POOL_SIZE + PAGE), [0, 4]);
        p.stamp(1, 4, BUFFER_SIZE - PAGE, 8 * PAGE);
        assert_eq!(p.stamp_at(BUFFER_SIZE - PAGE), [0, 4]);
        p.stamp(1, 4, BUFFER_SIZE, PAGE);
        std::mem::forget(p); // no handles to destroy: nothing was made
    }

    /// H30: the prune lists the remapped pages, and the waits are each
    /// queue's largest stamp over them (not other pages'), capped at the
    /// readers, none once done, the readers when a page is pinned.
    #[test]
    fn vk_cpu_h30_a_remap_waits_for_its_own_pages_stamps_only() {
        if !sparse_prune_on() || !sparse_narrow_wait_on() {
            return; // the switches' defaults are what this checks
        }
        let mut p = cpu_pool();
        let (b0, b1) = (Backing { block: 0, page: 0 }, Backing { block: 0, page: 1 });
        let (a, b, fresh) = (3 * PAGE, 9 * PAGE, 20 * PAGE);
        p.bind(&[
            Bind {
                va: a,
                to: Some(b0),
            },
            Bind {
                va: b,
                to: Some(b1),
            },
        ]);
        p.prune();
        assert!(!p.remap, "fresh binds");
        p.queue.runs.clear(); // as a flush would
        // Page a moves to b1, page b stays, a fresh page is bound.
        p.bind(&[
            Bind {
                va: a,
                to: Some(b1),
            },
            Bind {
                va: b,
                to: Some(b0),
            },
            Bind {
                va: b,
                to: Some(b1),
            },
            Bind {
                va: fresh,
                to: Some(b0),
            },
        ]);
        p.prune();
        assert!(p.remap);
        assert_eq!(p.remapped, vec![(a, b0)], "only a remaps");
        p.stamp(0, 7, a, PAGE);
        p.stamp(1, 2, a, PAGE);
        p.stamp(0, 40, b, PAGE); // not remapped: not waited for
        p.stamp(1, 40, fresh, PAGE);
        let src = |_: u64, _: Backing| SRC_TITLE;
        let w = p.remap_waits([30, 30], [0, 0], false, &src);
        assert_eq!(
            w,
            RemapWaits {
                wait: [7, 2],
                full: None
            }
        );
        let w = p.remap_waits([30, 30], [7, 1], false, &src);
        assert_eq!(
            w,
            RemapWaits {
                wait: [0, 2],
                full: None
            },
            "graphics done"
        );
        let w = p.remap_waits([30, 30], [8, 2], false, &src);
        assert_eq!(
            w,
            RemapWaits {
                wait: [0, 0],
                full: None
            },
            "zero wait"
        );
        let w = p.remap_waits([5, 1], [0, 0], false, &src);
        assert_eq!(w.wait, [5, 1], "capped at the readers");
        assert!(p.remap_pinned(&|va| va == POOL_BASE + a));
        assert!(!p.remap_pinned(&|va| va == POOL_BASE + b));
        let w = p.remap_waits([30, 31], [8, 2], true, &src);
        assert_eq!(
            w,
            RemapWaits {
                wait: [30, 31],
                full: Some(FullWhy::Pinned)
            }
        );
        // No remap: no wait at all.
        p.remap = false;
        let w = p.remap_waits([30, 31], [0, 0], true, &src);
        assert_eq!(
            w,
            RemapWaits {
                wait: [0, 0],
                full: None
            }
        );
        std::mem::forget(p); // no handles to destroy: nothing was made
    }

    /// H30: `f`'s commands on the kit's queue in their own command pool,
    /// waiting for `gate` to reach 1 and signalling `g` at `v`. The caller
    /// destroys the pool once `g` reached `v` (and uses no `once` before:
    /// it would queue behind the gate).
    fn gated(
        k: &Kit,
        gate: &Timeline,
        g: &Timeline,
        v: u64,
        f: impl FnOnce(vk::CommandBuffer),
    ) -> vk::CommandPool {
        let d = &k.dev.device;
        let ci = vk::CommandPoolCreateInfo::default().queue_family_index(k.dev.family);
        // SAFETY: valid create info; destroyed by the caller.
        let pool = unsafe { d.create_command_pool(&ci, None) }.expect("command pool");
        let ai = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: our pool.
        let cb = unsafe { d.allocate_command_buffers(&ai) }.expect("command buffer")[0];
        // SAFETY: a fresh command buffer, recorded, ended and submitted once;
        // its pool outlives the submission (the caller waits for `v`).
        unsafe {
            d.begin_command_buffer(
                cb,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .expect("begin");
            f(cb);
            d.end_command_buffer(cb).expect("end");
            let waits = [vk::SemaphoreSubmitInfo::default()
                .semaphore(gate.semaphore)
                .value(1)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let signals = [vk::SemaphoreSubmitInfo::default()
                .semaphore(g.semaphore)
                .value(v)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(cb)];
            let si = [vk::SubmitInfo2::default()
                .wait_semaphore_infos(&waits)
                .command_buffer_infos(&cbs)
                .signal_semaphore_infos(&signals)];
            d.queue_submit2(k.dev.queue, &si, vk::Fence::null())
                .expect("gated submit");
        }
        pool
    }

    /// H30: a remap of a page whose last use has completed sends its bind
    /// with no graphics or compute wait: it lands while both readers are
    /// still short of their handed values, and every alias shows the right
    /// backing's bytes.
    #[test]
    fn vk_gpu_h30_a_remap_of_a_retired_page_waits_for_nothing() {
        let Some(k) = Kit::for_test() else { return };
        if !sparse_prune_on() || !sparse_narrow_wait_on() {
            return;
        }
        let mut p = pool(k);
        let (t, g, c) = (
            Timeline::new(&k.dev).unwrap(),
            Timeline::new(&k.dev).unwrap(),
            Timeline::new(&k.dev).unwrap(),
        );
        let got = p.back(&k.dev, &[page(31, 0), page(31, 1)]).unwrap();
        let (b0, b1) = (got[0].1, got[1].1);
        let va = POOL_BASE + (31 << 30);
        let (va_b1, va_b0) = (va + 4 * PAGE, va + 8 * PAGE);
        p.bind(&[
            Bind { va, to: Some(b0) },
            Bind {
                va: va_b0,
                to: Some(b0),
            },
            Bind {
                va: va_b1,
                to: Some(b1),
            },
        ]);
        p.flush(&k.dev, &slot(k, &t, 1, (&g, 0), (&c, 0))).unwrap();
        assert!(t.wait(&k.dev, 1, SECOND).unwrap());
        fill(k, &p, va, PAGE, 0x1111_1111);
        fill(k, &p, va_b1, PAGE, 0x2222_2222);
        // Its last user was graphics value 3, which has completed.
        p.stamp(0, 3, va - POOL_BASE, PAGE);
        signal(k, &g, 3);
        p.bind(&[Bind { va, to: Some(b1) }]);
        p.prune();
        assert!(!p.remap_pinned(&|_| false));
        let done = [g.completed(&k.dev).unwrap(), c.completed(&k.dev).unwrap()];
        let w = p.remap_waits([10, 12], done, false, &|_, _| SRC_TITLE);
        assert_eq!(
            w,
            RemapWaits {
                wait: [0, 0],
                full: None
            }
        );
        p.flush_with(&k.dev, &slot(k, &t, 2, (&g, 10), (&c, 12)), Some(w.wait))
            .unwrap();
        assert!(
            t.wait(&k.dev, 2, SECOND).unwrap(),
            "a retired page's remap waited for the readers"
        );
        // Unknown completion: a narrow wait on value 3 (reached) lands too.
        p.stamp(0, 3, va_b0 - POOL_BASE, PAGE);
        p.bind(&[Bind {
            va: va_b0,
            to: Some(b1),
        }]);
        p.prune();
        let w = p.remap_waits([10, 12], [0, 0], false, &|_, _| SRC_TITLE);
        assert_eq!(
            w,
            RemapWaits {
                wait: [3, 0],
                full: None
            }
        );
        p.flush_with(&k.dev, &slot(k, &t, 3, (&g, 10), (&c, 12)), Some(w.wait))
            .unwrap();
        assert!(
            t.wait(&k.dev, 3, SECOND).unwrap(),
            "a narrow wait on a reached value"
        );
        for a in [va, va_b0, va_b1] {
            assert_eq!(read(k, &p, a + 0x80, 16), word(0x2222_2222, 4), "{a:#x}");
        }
        // Back: b0 again at `va` (its bytes kept), then everything zero.
        p.bind(&[Bind { va, to: Some(b0) }]);
        p.flush(&k.dev, &slot(k, &t, 4, (&g, 3), (&c, 0))).unwrap();
        assert!(t.wait(&k.dev, 4, SECOND).unwrap());
        assert_eq!(read(k, &p, va, 16), word(0x1111_1111, 4));
        p.bind(&[va, va_b0, va_b1].map(|va| Bind { va, to: None }));
        p.flush(&k.dev, &slot(k, &t, 5, (&g, 3), (&c, 0))).unwrap();
        assert!(t.wait(&k.dev, 5, SECOND).unwrap());
        p.reclaim(&[b0, b1]);
        for tl in [t, g, c] {
            tl.destroy(&k.dev);
        }
        k.vvl_check().unwrap();
    }

    /// H30: a remap of a page a write still in flight reaches (as a release
    /// prelude's hot-carry push, which no list names) waits for exactly
    /// that write's value: not before it, and not for the later readers.
    /// The write lands in the old backing, never in the new one.
    #[test]
    fn vk_gpu_h30_a_remap_waits_for_an_in_flight_push_exactly() {
        let Some(k) = Kit::for_test() else { return };
        if !sparse_prune_on() || !sparse_narrow_wait_on() {
            return;
        }
        let mut p = pool(k);
        let (t, g, c, gate) = (
            Timeline::new(&k.dev).unwrap(),
            Timeline::new(&k.dev).unwrap(),
            Timeline::new(&k.dev).unwrap(),
            Timeline::new(&k.dev).unwrap(),
        );
        let got = p.back(&k.dev, &[page(33, 0), page(33, 1)]).unwrap();
        let (b0, b1) = (got[0].1, got[1].1);
        let va = POOL_BASE + (33 << 30);
        let (va_b1, va_b0) = (va + 4 * PAGE, va + 8 * PAGE);
        p.bind(&[
            Bind { va, to: Some(b0) },
            Bind {
                va: va_b0,
                to: Some(b0),
            },
            Bind {
                va: va_b1,
                to: Some(b1),
            },
        ]);
        p.flush(&k.dev, &slot(k, &t, 1, (&g, 0), (&c, 0))).unwrap();
        assert!(t.wait(&k.dev, 1, SECOND).unwrap());
        fill(k, &p, va, PAGE, 0x1111_1111);
        fill(k, &p, va_b1, PAGE, 0x2222_2222);
        // The push: written through `va`, held at the gate, graphics value 7.
        let buffer = p.buffer;
        let cmd_pool = gated(k, &gate, &g, 7, |cb| {
            // SAFETY: recording; `va` is bound to b0 until the remap, which
            // waits for value 7.
            unsafe {
                k.dev
                    .device
                    .cmd_fill_buffer(cb, buffer, va - POOL_BASE, PAGE, 0xC0FF_EE00)
            };
            k.dev.barrier(cb);
        });
        // What `stamp_given` records for it; a later reader of another page.
        p.stamp(0, 7, va - POOL_BASE, PAGE);
        p.stamp(0, 9, va_b1 - POOL_BASE, PAGE);
        p.bind(&[Bind { va, to: Some(b1) }]);
        p.prune();
        let w = p.remap_waits([9, 4], [0, 0], false, &|_, _| SRC_TITLE);
        assert_eq!(
            w,
            RemapWaits {
                wait: [7, 0],
                full: None
            }
        );
        p.flush_with(&k.dev, &slot(k, &t, 2, (&g, 9), (&c, 4)), Some(w.wait))
            .unwrap();
        assert!(
            !t.wait(&k.dev, 2, SHORT).unwrap(),
            "the remap went before the push in flight"
        );
        signal(k, &gate, 1);
        assert!(
            t.wait(&k.dev, 2, SECOND).unwrap(),
            "the remap waited past the push's value"
        );
        assert_eq!(g.completed(&k.dev).unwrap(), 7, "graphics never reached 9");
        // SAFETY: value 7 reached: the gated command buffer is done.
        unsafe { k.dev.device.destroy_command_pool(cmd_pool, None) };
        assert_eq!(
            read(k, &p, va + 0x40, 16),
            word(0x2222_2222, 4),
            "new backing"
        );
        assert_eq!(read(k, &p, va_b1, 16), word(0x2222_2222, 4));
        assert_eq!(
            read(k, &p, va_b0 + PAGE - 16, 16),
            word(0xC0FF_EE00, 4),
            "the push"
        );
        p.bind(&[va, va_b0, va_b1].map(|va| Bind { va, to: None }));
        p.flush(&k.dev, &slot(k, &t, 3, (&g, 7), (&c, 0))).unwrap();
        assert!(t.wait(&k.dev, 3, SECOND).unwrap());
        p.reclaim(&[b0, b1]);
        for tl in [t, g, c, gate] {
            tl.destroy(&k.dev);
        }
        k.vvl_check().unwrap();
    }

    /// H30: a remap of a page a live heap descriptor pins waits for every
    /// reader handed out (any list may reach it through the heap), here
    /// with a write in flight through it and an unrelated small stamp.
    #[test]
    fn vk_gpu_h30_a_remap_of_a_pinned_page_waits_for_every_reader() {
        let Some(k) = Kit::for_test() else { return };
        if !sparse_prune_on() || !sparse_narrow_wait_on() {
            return;
        }
        let mut p = pool(k);
        let (t, g, c, gate) = (
            Timeline::new(&k.dev).unwrap(),
            Timeline::new(&k.dev).unwrap(),
            Timeline::new(&k.dev).unwrap(),
            Timeline::new(&k.dev).unwrap(),
        );
        let got = p.back(&k.dev, &[page(35, 0), page(35, 1)]).unwrap();
        let (b0, b1) = (got[0].1, got[1].1);
        let va = POOL_BASE + (35 << 30);
        let (va_b1, va_b0) = (va + 4 * PAGE, va + 8 * PAGE);
        p.bind(&[
            Bind { va, to: Some(b0) },
            Bind {
                va: va_b0,
                to: Some(b0),
            },
            Bind {
                va: va_b1,
                to: Some(b1),
            },
        ]);
        p.flush(&k.dev, &slot(k, &t, 1, (&g, 0), (&c, 0))).unwrap();
        assert!(t.wait(&k.dev, 1, SECOND).unwrap());
        fill(k, &p, va_b1, PAGE, 0x2222_2222);
        // A descriptor's reader, in flight at graphics value 5; no stamp of
        // `va` says so (the heap reaches it unnamed).
        let buffer = p.buffer;
        let cmd_pool = gated(k, &gate, &g, 5, |cb| {
            // SAFETY: recording; `va` stays bound to b0 until value 5.
            unsafe {
                k.dev
                    .device
                    .cmd_fill_buffer(cb, buffer, va - POOL_BASE, PAGE, 0x5EED_5EED)
            };
            k.dev.barrier(cb);
        });
        p.stamp(0, 1, va - POOL_BASE, PAGE);
        p.bind(&[Bind { va, to: Some(b1) }]);
        p.prune();
        let pinned = p.remap_pinned(&|a| a == va);
        assert!(pinned);
        let w = p.remap_waits([5, 7], [1, 0], pinned, &|_, _| SRC_TITLE);
        assert_eq!(
            w,
            RemapWaits {
                wait: [5, 7],
                full: Some(FullWhy::Pinned)
            }
        );
        // As `MemRelease::flush_binds`: the readers' waits (`None`).
        p.flush_with(&k.dev, &slot(k, &t, 2, (&g, 5), (&c, 7)), None)
            .unwrap();
        assert!(
            !t.wait(&k.dev, 2, SHORT).unwrap(),
            "a pinned remap didn't wait"
        );
        signal(k, &gate, 1);
        assert!(g.wait(&k.dev, 5, SECOND).unwrap());
        assert!(
            !t.wait(&k.dev, 2, SHORT).unwrap(),
            "a pinned remap didn't wait for compute"
        );
        signal(k, &c, 7);
        assert!(t.wait(&k.dev, 2, SECOND).unwrap());
        // SAFETY: value 5 reached: the gated command buffer is done.
        unsafe { k.dev.device.destroy_command_pool(cmd_pool, None) };
        assert_eq!(read(k, &p, va, 16), word(0x2222_2222, 4), "new backing");
        assert_eq!(
            read(k, &p, va_b0 + 0x100, 16),
            word(0x5EED_5EED, 4),
            "the reader's write"
        );
        p.bind(&[va, va_b0, va_b1].map(|va| Bind { va, to: None }));
        p.flush(&k.dev, &slot(k, &t, 3, (&g, 5), (&c, 7))).unwrap();
        assert!(t.wait(&k.dev, 3, SECOND).unwrap());
        p.reclaim(&[b0, b1]);
        for tl in [t, g, c, gate] {
            tl.destroy(&k.dev);
        }
        k.vvl_check().unwrap();
    }

    /// WP-M13: where the parking pages lie.
    mod parking {
        use victory_mem::{ArenaId, Class, Engine, Home, Kind, Range};

        use super::*;

        /// The parking pages are the buffer's own, past the pool window the
        /// engine, the range table and the address table cover: no title
        /// address resolves to one, and every fixture window (the rung-05
        /// ones at (64 + slot) GiB, the rig's at 20 + slot GiB) is below.
        #[test]
        fn vk_cpu_the_parking_pages_lie_past_every_title_window() {
            let e = Engine::new(Range::new(POOL_BASE, POOL_SIZE));
            e.edit_ranges(|t| {
                t.insert(
                    Range::new(POOL_BASE, POOL_SIZE),
                    Home {
                        class: Class::Section,
                        kind: Kind::CardOnly,
                        arena: ArenaId(9),
                        offset: 0,
                    },
                )
                .unwrap()
            });
            let park = e.pages.parking();
            assert_eq!(park, Range::new(POOL_BASE + POOL_SIZE, PARK_SIZE));
            assert_eq!(BUFFER_SIZE, POOL_SIZE + PARK_SIZE);
            // Past the pool window, which ends at 2^37; the fixtures' windows
            // are in it, with room to spare for their sizes.
            assert_eq!(park.start, 1 << 37);
            for slot in 0..64u64 {
                for base in [(64 + slot) << 30, POOL_BASE + ((20 + slot) << 30)] {
                    assert!(base + (1 << 30) <= park.start, "{base:#x}");
                }
            }
            assert!(e.ranges().lookup(park.start).is_none());
            assert!(e.ranges().lookup(park.end - 1).is_none());
            assert_eq!(e.pages.phys_at(park.start), None);
            // A bind there lands inside the buffer; one past it does not.
            assert!(park.end - POOL_BASE <= BUFFER_SIZE);
            assert_eq!(park.end - POOL_BASE, BUFFER_SIZE);
        }
    }

    /// WP-M15: title addresses below 4 GiB (rung 0, run 1113: the title's
    /// 185 MiB 32-bit heap sits at 0x5b030000, its ring split at 0x5bb30000).
    mod low {
        use victory_mem::{Engine, Range};

        use super::*;

        /// The pool window covers every address the title can have a host
        /// placeholder at, including the low 4 GiB, and its offsets are the
        /// addresses themselves (`Home.offset`, `bind`'s offset and the
        /// parking pages stay as they are).
        #[test]
        #[allow(clippy::absurd_extreme_comparisons)]
        fn vk_cpu_the_pool_window_covers_title_addresses_below_4_gib() {
            for at in [0x1_0000u64, 0x5b03_0000, 0x5bb3_0000, 0xffff_0000] {
                assert!(
                    at >= POOL_BASE && at + PAGE <= POOL_BASE + POOL_SIZE,
                    "{at:#x} is outside the pool window [{:#x}, {:#x})",
                    POOL_BASE,
                    POOL_BASE + POOL_SIZE
                );
            }
            // The upper placeholders stay inside, and the parking pages stay
            // just past the top: nothing above 2^37 moved.
            assert_eq!(POOL_BASE + POOL_SIZE, 1 << 37);
            let e = Engine::new(Range::new(POOL_BASE, POOL_SIZE));
            assert!(e.pages.window().contains(0x5bb3_0000));
            assert!(e.pages.window().contains((1 << 37) - PAGE));
            assert_eq!(e.pages.parking().start, 1 << 37);
            assert_eq!(BUFFER_SIZE, POOL_SIZE + PARK_SIZE);
        }
    }

    /// WP-M11: the pool's record of which page is bound to which backing.
    mod bound {
        use super::*;

        fn b(block: u32, page: u32) -> Backing {
            Backing { block, page }
        }

        #[test]
        fn vk_cpu_a_bound_page_is_a_target_of_its_backing_only() {
            let mut t = Bound::default();
            assert_eq!(t.target(b(0, 1)), None, "nothing is bound yet");
            assert!(!t.set(5 * PAGE, Some(b(0, 1))), "fresh");
            assert!(!t.set(9 * PAGE, Some(b(0, 2))));
            assert_eq!(t.target(b(0, 1)), Some(5 * PAGE));
            assert_eq!(t.target(b(0, 2)), Some(9 * PAGE));
            assert_eq!(t.target(b(0, 3)), None);
        }

        #[test]
        fn vk_cpu_a_rebound_or_zero_bound_page_is_never_a_target() {
            let mut t = Bound::default();
            t.set(5 * PAGE, Some(b(0, 1)));
            t.set(6 * PAGE, Some(b(0, 1)));
            // Rebound to another backing: no longer one of the first's.
            assert!(t.set(5 * PAGE, Some(b(0, 2))), "a remap");
            assert_eq!(t.target(b(0, 1)), Some(6 * PAGE));
            assert_eq!(t.target(b(0, 2)), Some(5 * PAGE));
            // Zero-bound: nobody's.
            assert!(t.set(6 * PAGE, None), "the zero page in place of a backing");
            assert_eq!(t.target(b(0, 1)), None);
            // Zero again: nothing was bound there.
            assert!(!t.set(6 * PAGE, None));
        }

        #[test]
        fn vk_cpu_the_last_bind_of_a_page_wins() {
            let mut t = Bound::default();
            for (to, want_remap) in [
                (Some(b(1, 0)), false),
                (Some(b(1, 1)), true),
                (Some(b(1, 0)), true),
                (Some(b(1, 0)), true),
            ] {
                assert_eq!(t.set(7 * PAGE, to), want_remap);
            }
            assert_eq!(t.target(b(1, 0)), Some(7 * PAGE));
            assert_eq!(t.target(b(1, 1)), None);
            // Two pages on one backing: a target is one of them, and it is
            // one that is still bound there.
            t.set(8 * PAGE, Some(b(1, 0)));
            assert!(matches!(t.target(b(1, 0)), Some(o) if o == 7 * PAGE || o == 8 * PAGE));
            t.set(8 * PAGE, Some(b(1, 5)));
            assert_eq!(t.target(b(1, 0)), Some(7 * PAGE));
        }
    }

    mod queue {
        use ash::vk::Handle;

        use super::*;

        fn mem(n: u64) -> vk::DeviceMemory {
            vk::DeviceMemory::from_raw(n)
        }

        /// (offset, size, memory, memory offset) of each run, in pages.
        fn runs(q: &BindQueue) -> Vec<(u64, u64, u64, u64)> {
            q.runs
                .iter()
                .map(|(&o, r)| {
                    (
                        o / PAGE,
                        r.size / PAGE,
                        r.memory.as_raw(),
                        r.memory_offset / PAGE,
                    )
                })
                .collect()
        }

        fn set(q: &mut BindQueue, page: u64, memory: u64, at: u64) {
            q.set(page * PAGE, mem(memory), at * PAGE);
        }

        #[test]
        fn vk_cpu_the_later_bind_of_a_page_replaces_the_earlier() {
            let mut q = BindQueue::default();
            set(&mut q, 5, 1, 10);
            set(&mut q, 5, 2, 20);
            assert_eq!(runs(&q), [(5, 1, 2, 20)]);
            set(&mut q, 5, 1, 10);
            set(&mut q, 9, 1, 3);
            set(&mut q, 5, 3, 0);
            assert_eq!(runs(&q), [(5, 1, 3, 0), (9, 1, 1, 3)]);
        }

        #[test]
        fn vk_cpu_a_page_inside_a_merged_run_splits_it() {
            let mut q = BindQueue::default();
            for i in 0..5 {
                set(&mut q, 100 + i, 1, 40 + i);
            }
            assert_eq!(runs(&q), [(100, 5, 1, 40)]);
            set(&mut q, 102, 2, 7);
            assert_eq!(runs(&q), [(100, 2, 1, 40), (102, 1, 2, 7), (103, 2, 1, 43)]);
        }

        #[test]
        fn vk_cpu_a_page_at_either_end_of_a_run_shortens_it() {
            let mut q = BindQueue::default();
            for i in 0..4 {
                set(&mut q, 10 + i, 1, i);
            }
            set(&mut q, 10, 2, 50);
            set(&mut q, 13, 2, 90);
            assert_eq!(runs(&q), [(10, 1, 2, 50), (11, 2, 1, 1), (13, 1, 2, 90)]);
        }

        #[test]
        fn vk_cpu_rebinding_the_same_backing_joins_the_run_again() {
            let mut q = BindQueue::default();
            for i in 0..4 {
                set(&mut q, 10 + i, 1, i);
            }
            set(&mut q, 11, 2, 9);
            assert_eq!(runs(&q).len(), 3);
            set(&mut q, 11, 1, 1);
            assert_eq!(runs(&q), [(10, 4, 1, 0)]);
        }

        #[test]
        fn vk_cpu_pages_bound_out_of_order_still_merge() {
            let mut q = BindQueue::default();
            set(&mut q, 3, 1, 13);
            set(&mut q, 1, 1, 11);
            set(&mut q, 2, 1, 12);
            set(&mut q, 0, 1, 10);
            assert_eq!(runs(&q), [(0, 4, 1, 10)]);
            // Another memory object or a gap in the backing doesn't merge.
            set(&mut q, 4, 2, 14);
            set(&mut q, 5, 2, 16);
            assert_eq!(runs(&q), [(0, 4, 1, 10), (4, 1, 2, 14), (5, 1, 2, 16)]);
        }

        /// `VICTORY_VK_SPARSE_ZERO_SPAN`: zero binds take the span's page that
        /// lines up with their pool page, so neighbours join into one run
        /// (cut where the span starts over).
        #[test]
        fn vk_cpu_zero_binds_of_neighbouring_pages_join_within_the_span() {
            let span = 4;
            let mut q = BindQueue::default();
            for page in [7, 2, 3, 4, 5, 6, 9] {
                set(&mut q, page, 1, page % span);
            }
            assert_eq!(runs(&q), [(2, 2, 1, 2), (4, 4, 1, 0), (9, 1, 1, 1)]);
        }

        #[test]
        fn vk_cpu_draining_hands_out_binds_by_address_and_empties() {
            let mut q = BindQueue::default();
            set(&mut q, 8, 1, 0);
            set(&mut q, 2, 1, 5);
            let mut out = Vec::new();
            q.drain_into(&mut out);
            assert!(q.is_empty());
            let got: Vec<(u64, u64, u64)> = out
                .iter()
                .map(|b| {
                    (
                        b.resource_offset / PAGE,
                        b.size / PAGE,
                        b.memory_offset / PAGE,
                    )
                })
                .collect();
            assert_eq!(got, [(2, 1, 5), (8, 1, 0)]);
        }

        fn bk(block: u32, page: u32) -> Backing {
            Backing { block, page }
        }

        /// What `SparsePool::bind` does with `VICTORY_VK_SPARSE_PRUNE` on:
        /// note what the page showed, move `Bound`, queue the bind (memory 1
        /// at the backing's page index, or memory 9 for the zero page).
        fn bind(q: &mut BindQueue, b: &mut Bound, page: u64, to: Option<Backing>) {
            q.note_before(page * PAGE, b.at.get(&(page * PAGE)).copied());
            b.set(page * PAGE, to);
            match to {
                Some(t) => set(q, page, 1, u64::from(t.page)),
                None => set(q, page, 9, 0),
            }
        }

        /// A batch that leaves a page as it found it sends no bind for it,
        /// even from inside a merged run, and is a remap only if a page that
        /// had real backing ends on something else.
        #[test]
        fn vk_cpu_a_batch_that_puts_pages_back_sends_only_what_changes() {
            let (mut q, mut b) = (BindQueue::default(), Bound::default());
            // Flushed before the batch: 5 on backing 1, 7 on backing 4.
            b.set(5 * PAGE, Some(bk(0, 1)));
            b.set(7 * PAGE, Some(bk(0, 4)));
            // 5 moves away and back; 6 is fresh (backing 2: merges with 5).
            bind(&mut q, &mut b, 5, Some(bk(0, 3)));
            bind(&mut q, &mut b, 5, Some(bk(0, 1)));
            bind(&mut q, &mut b, 6, Some(bk(0, 2)));
            assert_eq!(runs(&q), [(5, 2, 1, 1)], "one merged run");
            let mut remapped = Vec::new();
            assert_eq!(
                q.prune(&b, &mut remapped),
                (1, false),
                "5 is dropped; 6 is fresh"
            );
            assert!(remapped.is_empty());
            assert_eq!(runs(&q), [(6, 1, 1, 2)]);
            assert_eq!(b.target(bk(0, 1)), Some(5 * PAGE), "5 still shows it");

            // Next batch: 7 goes to the zero page (a remap), 8 there and back.
            bind(&mut q, &mut b, 7, None);
            bind(&mut q, &mut b, 8, Some(bk(0, 6)));
            bind(&mut q, &mut b, 8, None);
            assert_eq!(q.prune(&b, &mut remapped), (1, true));
            assert_eq!(remapped, [(7 * PAGE, bk(0, 4))], "H30: 7 is listed");
            assert_eq!(runs(&q), [(6, 1, 1, 2), (7, 1, 9, 0)]);
            // A batch with nothing left to send is empty.
            let mut out = Vec::new();
            q.drain_into(&mut out);
            bind(&mut q, &mut b, 7, Some(bk(0, 4)));
            bind(&mut q, &mut b, 7, None);
            remapped.clear();
            assert_eq!(q.prune(&b, &mut remapped), (1, false));
            assert!(remapped.is_empty());
            assert!(q.is_empty());
        }
    }
}
