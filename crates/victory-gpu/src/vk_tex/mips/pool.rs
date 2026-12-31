//! The pool of read regions: blocks kept by size class for the next change,
//! within a cap that follows the PC's free memory.

use super::*;

// ---- the regions reads land in ------------------------------------------------

/// A change's region: zeroed memory of ours, committed by the system page by
/// page as it is written. Freed with its last reference: the change's (until
/// its image has its bytes) and the region index's (until every read into
/// it has landed or failed).
pub(crate) struct Memory {
    pub(super) at: usize,
    pub(super) len: usize,
    /// The allocation's size: `len`'s size class ([`class_size`]) for OS
    /// blocks, or the 4 KiB-aligned sub-allocation size for a Vulkan slab
    /// block.
    pub(super) cap: usize,
    /// Non-zero GPU buffer device address (`VkDeviceAddress`) when backed by
    /// `MipsSlabPool` (`VICTORY_VK_MIPS_GPU_DETILE`).
    pub(super) bda: u64,
    /// Vulkan slab handle (`Some` when backed by `MipsSlabPool`; `None` when
    /// backed by `mips::Pool` / `os_alloc`).
    pub(super) slab: Option<victory_vk::mem::mips_slab::MipsBlock>,
}

/// Regions let go, kept for the next of their size class: a change's region
/// is made and let go about a thousand times a second while the camera
/// moves (run 1999: 380k changes, 20 GB read). A fresh commit per change
/// faulted in every page, each free shot down the process's TLBs, and
/// `read_into` made it under the handles' lock, which the title's hooks
/// and every storage completion take. LARP lands reads in its heap's
/// buffers, which its allocator reuses; ours must be above the page window
/// ([`Memory::new`]), so they are reused here. The bytes are not zeroed
/// again: a level is uploaded or read only once landed whole.
///
/// W40-1 (run 2339: `residency_update` 1,542 ms/10 s on the title's thread,
/// single calls to 351 ms, +222 misses at 6.3 ms each once the pool was full
/// of early classes): a miss takes a block of a slightly larger class
/// ([`pool_fit_on`]); a full pool lets its oldest blocks of its largest class
/// go to the worker to free instead of freeing the new one here
/// ([`pool_evict_on`]); and the worker makes blocks ahead for the classes
/// that missed ([`pool_prefill_on`]). Every block still comes from
/// [`os_alloc`] (above the page window).
#[derive(Default)]
pub(super) struct Pool {
    /// Per size class, its blocks, oldest first.
    pub(super) free: HashMap<usize, VecDeque<usize>>,
    pub(super) bytes: u64,
    /// Blocks let go to make room, `(at, class)`, for the worker to free.
    pub(super) evicted: Vec<(usize, usize)>,
    pub(super) evicted_bytes: u64,
    /// The size classes that missed since the worker last looked, and how
    /// often (at most [`MISSED_MAX`] classes).
    pub(super) missed: Vec<(usize, u32)>,
}

/// Classes [`Pool::note_miss`] keeps.
pub(super) const MISSED_MAX: usize = 16;
/// The most bytes the evicted list holds: past it a give is refused (and
/// its block freed where it was let go, as before).
pub(super) const EVICTED_MAX: u64 = 256 << 20;
/// The classes above an exact class a fit looks at (each at most twice the
/// size asked for).
const FIT_CLASSES: usize = 4;
/// The most blocks the prefill makes for a class at a look, and in all.
const PREFILL_PER_CLASS: u32 = 4;
const PREFILL_MAX_BYTES: u64 = 64 << 20;

impl Pool {
    /// A block of class `cap`; on a miss, with `fit`, the smallest block of
    /// the next [`FIT_CLASSES`] classes up to twice `cap`. `(at, its class,
    /// whether it was fitted)`.
    pub(super) fn take(&mut self, cap: usize, fit: bool) -> Option<(usize, usize, bool)> {
        if let Some(at) = self.free.get_mut(&cap).and_then(VecDeque::pop_back) {
            self.bytes -= cap as u64;
            return Some((at, cap, false));
        }
        if !fit {
            return None;
        }
        let mut c = cap;
        for _ in 0..FIT_CLASSES {
            c = class_size(c + 1);
            if c > cap.saturating_mul(2) {
                break;
            }
            if let Some(at) = self.free.get_mut(&c).and_then(VecDeque::pop_back) {
                self.bytes -= c as u64;
                return Some((at, c, true));
            }
        }
        None
    }

    /// The oldest block of the class holding the most bytes (not `spare`),
    /// moved to the evicted list; false: none.
    fn evict_one(&mut self, spare: Option<usize>) -> bool {
        let Some(class) = self
            .free
            .iter()
            .filter(|&(&c, q)| !q.is_empty() && Some(c) != spare)
            .max_by_key(|&(&c, q)| (c as u64 * q.len() as u64, c))
            .map(|(&c, _)| c)
        else {
            return false;
        };
        let Some(at) = self.free.get_mut(&class).and_then(VecDeque::pop_front) else {
            return false;
        };
        self.bytes -= class as u64;
        self.evicted.push((at, class));
        self.evicted_bytes += class as u64;
        true
    }

    /// Keeps `[at, at + cap)` for reuse. Past `limit`, with `evict`, the
    /// oldest blocks of the fullest classes go to the evicted list first;
    /// [`Given::Full`]: refused (the caller frees it).
    pub(super) fn give(&mut self, at: usize, cap: usize, limit: u64, evict: bool) -> Given {
        let need = cap as u64;
        if self.bytes + need > limit {
            if !evict || need > limit || self.evicted_bytes >= EVICTED_MAX {
                return Given::Full;
            }
            while self.bytes + need > limit {
                if !self.evict_one(None) {
                    return Given::Full;
                }
            }
        }
        self.bytes += need;
        self.free.entry(cap).or_default().push_back(at);
        Given::Kept
    }

    /// H35a: the oldest blocks of the fullest classes go to the evicted list
    /// until the pool holds at most `limit`; how many went.
    pub(super) fn trim_to(&mut self, limit: u64) -> u64 {
        let mut n = 0;
        while self.bytes > limit && self.evict_one(None) {
            n += 1;
        }
        n
    }

    /// The evicted blocks, to free.
    pub(super) fn take_evicted(&mut self) -> Vec<(usize, usize)> {
        self.evicted_bytes = 0;
        std::mem::take(&mut self.evicted)
    }

    /// Class `cap` missed.
    pub(super) fn note_miss(&mut self, cap: usize) {
        if let Some(e) = self.missed.iter_mut().find(|e| e.0 == cap) {
            e.1 = e.1.saturating_add(1);
        } else if self.missed.len() < MISSED_MAX {
            self.missed.push((cap, 1));
        }
    }

    /// The blocks the prefill makes now, one class each, for the classes
    /// that missed (as often as each missed, at most [`PREFILL_PER_CLASS`],
    /// less the blocks it holds; at most [`PREFILL_MAX_BYTES`] in all).
    /// Room under `limit` is made by evicting other classes' oldest blocks;
    /// a class there is no room for is skipped. The missed list empties.
    pub(super) fn prefill_plan(&mut self, limit: u64) -> Vec<usize> {
        let missed = std::mem::take(&mut self.missed);
        let mut plan = Vec::new();
        let mut planned = 0u64;
        for (class, n) in missed {
            let held = self.free.get(&class).map_or(0, VecDeque::len) as u32;
            let want = n.min(PREFILL_PER_CLASS).saturating_sub(held);
            for _ in 0..want {
                let c = class as u64;
                if planned + c > PREFILL_MAX_BYTES || c > limit {
                    return plan;
                }
                while self.bytes + planned + c > limit {
                    if !self.evict_one(Some(class)) {
                        return plan;
                    }
                }
                planned += c;
                plan.push(class);
            }
        }
        plan
    }
}

/// What [`Pool::give`] did with a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Given {
    Kept,
    Full,
}

static POOL: Mutex<Option<Pool>> = Mutex::new(None);
/// Allocations taken from the pool, and made new.
pub(super) static POOL_HITS: AtomicU64 = AtomicU64::new(0);
pub(super) static POOL_MISSES: AtomicU64 = AtomicU64::new(0);
/// W40-1 totals: hits a fit served, blocks evicted, blocks the prefill made.
pub(super) static POOL_FIT_HITS: AtomicU64 = AtomicU64::new(0);
pub(super) static POOL_EVICTED: AtomicU64 = AtomicU64::new(0);
pub(super) static POOL_PREFILLED: AtomicU64 = AtomicU64::new(0);
/// W40-1, per 10 s line ([`pool_times`]): misses (count, ns of their
/// allocation, the longest), frees where a region was let go (count, ns),
/// and the worker's frees and allocations (count, ns each).
pub(super) static POOL_WINDOW: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
pub(super) const PW_MISS: usize = 0;
pub(super) const PW_MISS_NS: usize = 1;
pub(super) const PW_MISS_MAX: usize = 2;
pub(super) const PW_FREE: usize = 3;
pub(super) const PW_FREE_NS: usize = 4;
const PW_WORKER_FREE: usize = 5;
const PW_WORKER_FREE_NS: usize = 6;
const PW_PREFILL: usize = 7;
const PW_PREFILL_NS: usize = 8;

/// `VICTORY_VK_MIPS_POOL_FIT` (on; `=0`: exact classes only, as before).
fn pool_fit_on() -> bool {
    crate::toggled!("VICTORY_VK_MIPS_POOL_FIT", on)
}

/// `VICTORY_VK_MIPS_POOL_EVICT` (on; `=0`: a full pool refuses the block
/// and it is freed where it was let go, as before).
fn pool_evict_on() -> bool {
    crate::toggled!("VICTORY_VK_MIPS_POOL_EVICT", on)
}

/// `VICTORY_VK_MIPS_POOL_PREFILL` (on; `=0`: no blocks made ahead).
fn pool_prefill_on() -> bool {
    crate::toggled!("VICTORY_VK_MIPS_POOL_PREFILL", on)
}

/// `VICTORY_VK_MIPS_POOL_DRAIN` (on; `=0`: off): when `MipsSlabPool` is
/// active (`slab_hits > 0`) and `mips::Pool` has served zero takes/misses for
/// `>= 10 s` (then `>= 30 s`), lower the effective trim target to `32 MiB`
/// (then `0 MiB`) so `pool_service()` frees dead boot-era `os_alloc` blocks
/// off the title's threads. Any subsequent fallback take/miss resets the idle
/// clock so normal `pool_limit()` applies immediately.
fn pool_drain_on() -> bool {
    crate::toggled!("VICTORY_VK_MIPS_POOL_DRAIN", on)
}

pub(super) const IDLE_DRAIN_SOFT_MS: u64 = 10_000;
pub(super) const IDLE_DRAIN_HARD_MS: u64 = 30_000;
pub(super) const IDLE_DRAIN_SOFT_BYTES: u64 = 32 << 20;

/// Timestamp (ms on [`victory_vk::pace::now_ns`] + 1, `0` = never used) of
/// the last `pool_take` (hit or miss) on `mips::Pool`.
static POOL_LAST_USE_MS: AtomicU64 = AtomicU64::new(0);
/// Timestamp (ms + 1) when `MipsSlabPool` was first observed active while
/// `POOL_LAST_USE_MS == 0`.
static POOL_SLAB_ACTIVE_MS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn pool_now_ms() -> u64 {
    victory_vk::pace::now_ns() / 1_000_000 + 1
}

/// The most the pool keeps (`VICTORY_VK_MIPS_POOL_MB`, default 512).
fn pool_cap() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("VICTORY_VK_MIPS_POOL_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(512)
            << 20
    })
}

/// H35a (`VICTORY_VK_MIPS_POOL_PRESSURE`, on; `=0`: the pool keeps up to
/// [`pool_cap`] whatever the PC's memory): while the PC's free physical
/// memory is under [`PRESSURE_LOW_MB`] (until it is back over
/// [`PRESSURE_HIGH_MB`]) the pool keeps at most [`pressure_cap`]
/// (`VICTORY_VK_MIPS_POOL_PRESSURE_MB`, 512), and the worker frees the rest
/// of its idle blocks, oldest of the fullest classes first.
///
/// **Why.** Every 4K `city-drive` run on a69f0f0ee had 2.9-3.1 GB free, the
/// process at 29.2-30.7 GB commit, memory compression on 0.3-0.8 of a core
/// and 13-27 k hard faults a second, while the pool held 559-995 MB of
/// blocks no read was using (`pooled_mb`). Idle pages of ours are what the
/// working-set trimmer compresses first, and a pooled block taken again is
/// only overwritten (a level lands whole before it is read): each of its
/// compressed pages costs a decompressing fault for bytes nobody reads, as
/// well as the compression. A freed block costs a `VirtualAlloc2` at the
/// next miss of its class and zero-fill faults where its reads land, which
/// the prefill moves off the title's threads for the classes that miss. With
/// memory to spare nothing changes.
/// `VICTORY_VK_MIPS_POOL_PRESSURE` (on by default; `=0` off): while the PC's
/// free physical memory is under [`PRESSURE_LOW_MB`] (2048 MiB, until back
/// over [`PRESSURE_HIGH_MB`] = 3072 MiB) the pool trims idle blocks down to
/// [`pressure_cap`] (`VICTORY_VK_MIPS_POOL_PRESSURE_MB`, default 512 MiB).
/// Tighter than the original 4096 / 256 MiB H35a thresholds (which caused
/// `pool_miss` stalls at 3 GB free), so normal 4K runs keep the full 1024 MiB
/// pool while acute RAM pressure (< 2 GB free, before Windows paging hits)
/// hands 512 MiB back immediately.
fn pool_pressure_on() -> bool {
    crate::toggled!("VICTORY_VK_MIPS_POOL_PRESSURE", on)
}

/// Free physical memory (MiB) under which the pool is held to
/// [`pressure_cap`], and over which it is let go again.
pub(super) const PRESSURE_LOW_MB: u64 = 2048;
pub(super) const PRESSURE_HIGH_MB: u64 = 3072;

/// W4 (`VICTORY_VK_HOST_TRIM_EARLY`, on; `=0`: the
/// [`PRESSURE_LOW_MB`] / [`PRESSURE_HIGH_MB`] marks, as before): the
/// pressure starts under [`EARLY_LOW_MB`] free and ends only over
/// [`EARLY_HIGH_MB`].
///
/// **Why.** 4K `dock-walk` on 33df421ed (run 2420 w4-base): the PC sat at
/// 2.4-2.6 GB free from the first lap on, with 15 k hard faults a second
/// and the slowest scored lap where the title's commit peaked, while ours
/// held 512 MB of up staging slabs with 0-15 MB in use (mapped host
/// memory the card can read: never paged, so the title's pages go
/// instead) and a 1 GB pool of idle blocks with no misses. Under 2 GB the
/// title is already paging; from 3 GB the trims (the staging ring's idle
/// trailing slabs, the pool down to [`pressure_cap`]) give that memory
/// back first. Neither trim touches anything a read is using: the slabs go
/// only when no piece is in them and idle for 10 s, the pool's blocks are
/// idle by definition, and a class that misses afterwards is made ahead
/// again by the prefill, off the title's threads.
pub(super) const EARLY_LOW_MB: u64 = 3072;
pub(super) const EARLY_HIGH_MB: u64 = 4096;

fn early_trim_on() -> bool {
    crate::toggled!("VICTORY_VK_HOST_TRIM_EARLY", on)
}

/// The `(low, high)` marks in use ([`early_trim_on`]).
fn pressure_marks() -> (u64, u64) {
    if early_trim_on() {
        (EARLY_LOW_MB, EARLY_HIGH_MB)
    } else {
        (PRESSURE_LOW_MB, PRESSURE_HIGH_MB)
    }
}
/// How often the worker looks at the PC's free memory (ms).
const PRESSURE_LOOK_MS: u64 = 500;

/// The pool's most under memory pressure (`VICTORY_VK_MIPS_POOL_PRESSURE_MB`,
/// default 512).
fn pressure_cap() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("VICTORY_VK_MIPS_POOL_PRESSURE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(512)
            << 20
    })
}

/// Whether the PC is short of memory (the last look), the last look (ms on
/// [`victory_vk::pace::now_ns`]'s clock), and blocks the pressure let go.
static POOL_PRESSED: AtomicBool = AtomicBool::new(false);
static POOL_PRESSURE_LAST_MS: AtomicU64 = AtomicU64::new(0);
static POOL_PRESSURE_TRIMMED: AtomicU64 = AtomicU64::new(0);
static POOL_PRESSURE_AVAIL_MB: AtomicU64 = AtomicU64::new(0);

/// The pool's limit now: [`pool_cap`], or [`pressure_cap`] under memory
/// pressure ([`pool_pressure_on`]).
fn pool_limit() -> u64 {
    pool_limit_of(
        pool_cap(),
        pressure_cap(),
        pool_pressure_on() && POOL_PRESSED.load(Relaxed),
    )
}

pub(super) fn pool_limit_of(cap: u64, pressure_cap: u64, pressed: bool) -> u64 {
    if pressed { cap.min(pressure_cap) } else { cap }
}

/// Effective trim limit after applying idle drain when `MipsSlabPool` is
/// active (`slab_active`) and `mips::Pool` has seen zero takes/misses for
/// `idle_ms`:
/// - `>= IDLE_DRAIN_HARD_MS` (30 s): `0`
/// - `>= IDLE_DRAIN_SOFT_MS` (10 s): `base_limit.min(IDLE_DRAIN_SOFT_BYTES)` (32 MiB)
/// - `< 10 s` (or `!drain_on` or `!slab_active`): `base_limit`
pub(super) fn idle_drain_limit(
    base_limit: u64,
    drain_on: bool,
    slab_active: bool,
    idle_ms: u64,
) -> u64 {
    if !drain_on || !slab_active {
        return base_limit;
    }
    if idle_ms >= IDLE_DRAIN_HARD_MS {
        0
    } else if idle_ms >= IDLE_DRAIN_SOFT_MS {
        base_limit.min(IDLE_DRAIN_SOFT_BYTES)
    } else {
        base_limit
    }
}

/// Current effective pool limit for trimming (`pool_service`) and logging
/// (`pressure_line`): applies [`idle_drain_limit`] on top of [`pool_limit`].
fn effective_pool_limit() -> u64 {
    let base = pool_limit();
    if !pool_drain_on() {
        return base;
    }
    let slab_active = super::super::global()
        .card
        .get()
        .and_then(|c| c.mips_slab_stats())
        .is_some_and(|s| s.alloc_hits > 0);
    if !slab_active {
        return base;
    }
    let now = pool_now_ms();
    let last = POOL_LAST_USE_MS.load(Relaxed);
    let ref_ms = if last != 0 {
        last
    } else {
        let _ = POOL_SLAB_ACTIVE_MS.compare_exchange(0, now, Relaxed, Relaxed);
        POOL_SLAB_ACTIVE_MS.load(Relaxed)
    };
    idle_drain_limit(base, true, true, now.saturating_sub(ref_ms))
}

/// Pressure with hysteresis: on under `low` MiB free, off again only over
/// `high` ([`pressure_marks`]).
pub(super) fn pressed_next(pressed: bool, avail_mb: u64, (low, high): (u64, u64)) -> bool {
    if pressed {
        avail_mb < high
    } else {
        avail_mb < low
    }
}

/// System commit thresholds (MiB): Windows masks low `ullAvailPhys` via
/// memory compression/paging, so also trigger host pressure when committed
/// memory reaches `COMMIT_HIGH_MB` (26 GiB) and release below `COMMIT_LOW_MB`
/// (24 GiB).
pub(super) const COMMIT_HIGH_MB: u64 = 26 * 1024;
pub(super) const COMMIT_LOW_MB: u64 = 24 * 1024;

/// Pressure with hysteresis: on under `low` MiB free OR system commit >=
/// `COMMIT_HIGH_MB`, off again only over `high` MiB free AND system commit <
/// `COMMIT_LOW_MB`.
pub(super) fn pressed_next_with_commit(
    pressed: bool,
    avail_mb: u64,
    sys_commit_mb: u64,
    (low, high): (u64, u64),
) -> bool {
    if pressed {
        avail_mb < high || sys_commit_mb >= COMMIT_LOW_MB
    } else {
        avail_mb < low || sys_commit_mb >= COMMIT_HIGH_MB
    }
}

/// The worker's look at the PC's free memory, at most every
/// [`PRESSURE_LOOK_MS`].
fn look_pressure() {
    // Looked at whatever the pool's switch: the staging ring's trim reads it
    // too ([`pool_limit`] applies the pool's switch).
    let now_ms = victory_vk::pace::now_ns() / 1_000_000 + 1;
    let last = POOL_PRESSURE_LAST_MS.load(Relaxed);
    if last != 0 && now_ms.saturating_sub(last) < PRESSURE_LOOK_MS {
        return;
    }
    POOL_PRESSURE_LAST_MS.store(now_ms, Relaxed);
    let Some((avail_mb, sys_commit_mb)) = host_mem_mb() else {
        return;
    };
    POOL_PRESSURE_AVAIL_MB.store(avail_mb, Relaxed);
    let marks = pressure_marks();
    let was = POOL_PRESSED.load(Relaxed);
    let pressed = pressed_next_with_commit(was, avail_mb, sys_commit_mb, marks);
    POOL_PRESSED.store(pressed, Relaxed);
    static POOL_PHYS_PRESSED: AtomicBool = AtomicBool::new(false);
    let was_phys = POOL_PHYS_PRESSED.load(Relaxed);
    let phys_pressed = pressed_next(was_phys, avail_mb, marks);
    POOL_PHYS_PRESSED.store(phys_pressed, Relaxed);
    // The staging ring's idle-slab trim reads the same look
    // (`VICTORY_VK_STAGING_TRIM`).
    victory_vk::mem::staging::set_host_pressure(pressed);
    victory_vk::mem::staging::set_phys_pressure(phys_pressed);
}

/// The PC's free physical memory and system committed memory (MiB).
fn host_mem_mb() -> Option<(u64, u64)> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        // SAFETY: plain data the call fills in.
        let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        // SAFETY: a sized structure.
        let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
        if !ok {
            return None;
        }
        let avail = m.ullAvailPhys >> 20;
        let commit = m.ullTotalPageFile.saturating_sub(m.ullAvailPageFile) >> 20;
        Some((avail, commit))
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// The pressure's part of the 10 s line.
pub(super) fn pressure_line() -> String {
    format!(
        "pool_pressure={} pressure_low_mb={} pool_limit_mb={} avail_mb={} pressure_trimmed={}",
        u8::from(pool_pressure_on() && POOL_PRESSED.load(Relaxed)),
        pressure_marks().0,
        effective_pool_limit() >> 20,
        POOL_PRESSURE_AVAIL_MB.load(Relaxed),
        POOL_PRESSURE_TRIMMED.swap(0, Relaxed)
    )
}

/// `len`'s size class: 64 KiB at least, then quarter steps between powers
/// of two (at most a quarter more than asked).
pub(super) fn class_size(len: usize) -> usize {
    const MIN: usize = 64 << 10;
    if len <= MIN {
        return MIN;
    }
    let k = usize::BITS - 1 - (len - 1).leading_zeros();
    let base = 1usize << k;
    let quarter = base / 4;
    base + (len - base).div_ceil(quarter) * quarter
}

fn lock_pool() -> MutexGuard<'static, Option<Pool>> {
    POOL.lock().unwrap_or_else(|e| e.into_inner())
}

/// [`Pool::take`] of the pool; a miss is noted for the prefill (which is
/// woken).
pub(super) fn pool_take(cap: usize) -> Option<(usize, usize, bool)> {
    POOL_LAST_USE_MS.store(pool_now_ms(), Relaxed);
    let prefill = pool_prefill_on();
    let got = {
        let mut g = lock_pool();
        let p = g.get_or_insert_with(Pool::default);
        let got = p.take(cap, pool_fit_on());
        if got.is_none() && prefill {
            p.note_miss(cap);
        }
        got
    };
    if got.is_none() && prefill {
        wake();
    }
    got
}

/// Keeps `[at, at + cap)` for reuse; false: the pool is full (the caller
/// frees it).
pub(super) fn pool_give(at: usize, cap: usize) -> bool {
    let (given, evicted) = {
        let mut g = lock_pool();
        let p = g.get_or_insert_with(Pool::default);
        let before = p.evicted.len();
        let given = p.give(at, cap, pool_limit(), pool_evict_on());
        (given, p.evicted.len() - before)
    };
    if evicted > 0 {
        POOL_EVICTED.fetch_add(evicted as u64, Relaxed);
        wake();
    }
    given == Given::Kept
}

pub(super) fn pooled_bytes() -> u64 {
    lock_pool().as_ref().map_or(0, |p| p.bytes)
}

/// The worker's part of the pool (each round, off the title's threads): the
/// evicted blocks are freed, and blocks made ahead for the classes that
/// missed ([`pool_prefill_on`]).
pub(super) fn pool_service() {
    look_pressure();
    if let Some(card) = super::super::global().card.get() {
        card.trim_mips_slabs();
    }
    let limit = effective_pool_limit();
    let (plan, evicted) = {
        let mut g = lock_pool();
        let Some(p) = g.as_mut() else { return };
        // H35a: a limit lowered by memory pressure lets the oldest blocks of
        // the fullest classes go now (freed below, on this thread).
        let trimmed = p.trim_to(limit);
        if trimmed > 0 {
            POOL_PRESSURE_TRIMMED.fetch_add(trimmed, Relaxed);
        }
        let plan = if pool_prefill_on() {
            p.prefill_plan(limit)
        } else {
            p.missed.clear();
            Vec::new()
        };
        (plan, p.take_evicted())
    };
    if !evicted.is_empty() {
        let t = Instant::now();
        for &(at, cap) in &evicted {
            os_free(at, cap);
        }
        POOL_WINDOW[PW_WORKER_FREE].fetch_add(evicted.len() as u64, Relaxed);
        POOL_WINDOW[PW_WORKER_FREE_NS].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
    }
    if plan.is_empty() {
        return;
    }
    let t = Instant::now();
    let made: Vec<(usize, usize)> = plan
        .into_iter()
        .filter_map(|cap| {
            let at = os_alloc(cap)?;
            // The pages committed here, not at the first read's landing: a
            // block of the pool was written once already.
            for page in (0..cap).step_by(4096) {
                // SAFETY: ours, `cap` bytes, zeroed; nothing else has it.
                unsafe { std::ptr::write_volatile((at + page) as *mut u8, 0) };
            }
            Some((at, cap))
        })
        .collect();
    POOL_WINDOW[PW_PREFILL].fetch_add(made.len() as u64, Relaxed);
    POOL_WINDOW[PW_PREFILL_NS].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
    POOL_PREFILLED.fetch_add(made.len() as u64, Relaxed);
    let refused: Vec<(usize, usize)> = {
        let mut g = lock_pool();
        let p = g.get_or_insert_with(Pool::default);
        // No eviction for a block made ahead: room was made for it.
        made.into_iter()
            .filter(|&(at, cap)| p.give(at, cap, pool_limit(), false) == Given::Full)
            .collect()
    };
    for (at, cap) in refused {
        os_free(at, cap);
    }
}

/// The pool's 10 s figures (and zeroed), for [`times_line`].
pub(super) fn pool_times() -> String {
    let w: [u64; 9] = std::array::from_fn(|i| POOL_WINDOW[i].swap(0, Relaxed));
    format!(
        "pool_miss={}/{:.1}/{:.2} pool_free_here={}/{:.1} pool_worker_free={}/{:.1} pool_prefill={}/{:.1}",
        w[PW_MISS],
        w[PW_MISS_NS] as f64 / 1e6,
        w[PW_MISS_MAX] as f64 / 1e6,
        w[PW_FREE],
        w[PW_FREE_NS] as f64 / 1e6,
        w[PW_WORKER_FREE],
        w[PW_WORKER_FREE_NS] as f64 / 1e6,
        w[PW_PREFILL],
        w[PW_PREFILL_NS] as f64 / 1e6,
    )
}

/// Zero-copy `mips` GPU detile + Vulkan slab pool 10 s figures for [`times_line`].
pub(super) fn mips_gpu_detile_line() -> String {
    let (subs, bytes, cpu_fb) = tex::take_mips_gpu_detile_counts();
    let ways = tex::take_mips_gpu_detile_ways();
    let slab = super::super::global()
        .card
        .get()
        .and_then(|c| c.mips_slab_stats())
        .map(|s| {
            format!(
                " mips_slab={}/{}MB(in_use={}MB,max={}MB,cached={}) slab_hits={} slab_fb={} slab_freed={}",
                s.slabs,
                s.slab_bytes >> 20,
                s.in_use_bytes >> 20,
                s.max_bytes >> 20,
                u8::from(s.host_cached),
                s.alloc_hits,
                s.alloc_fallbacks,
                s.slabs_freed,
            )
        })
        .unwrap_or_default();
    format!(
        "mips_gpu_detile={} gpu_subs={}/{}MB cpu_fb={} ways={}{slab}",
        u8::from(tex::mips_gpu_detile_on()),
        subs,
        bytes >> 20,
        cpu_fb,
        ways,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_pressure_triggers_on_high_commit_with_hysteresis() {
        let marks = (EARLY_LOW_MB, EARLY_HIGH_MB);
        // Plenty of free RAM (5 GB), low commit (20 GB) -> not pressed.
        assert!(!pressed_next_with_commit(false, 5120, 20 * 1024, marks));
        // Plenty of free RAM (5 GB, masked by Windows compression), high commit (26 GB) -> pressed.
        assert!(pressed_next_with_commit(false, 5120, COMMIT_HIGH_MB, marks));
        // Stays pressed while commit is in hysteresis band (24–26 GB).
        assert!(pressed_next_with_commit(true, 5120, 25 * 1024, marks));
        // Clears once both free RAM >= high and commit < low.
        assert!(!pressed_next_with_commit(
            true,
            5120,
            COMMIT_LOW_MB - 1,
            marks
        ));
        // Still pressed if free RAM is below high even when commit is low.
        assert!(pressed_next_with_commit(true, 3500, 20 * 1024, marks));
    }

    #[test]
    fn idle_drain_reclaims_dead_pool_once_slab_is_active() {
        let base = 512 << 20;
        // Switch off or slab pool inactive -> keeps full base limit regardless of idle time.
        assert_eq!(idle_drain_limit(base, false, true, 60_000), base);
        assert_eq!(idle_drain_limit(base, true, false, 60_000), base);
        // Active slab pool, idle < 10 s -> full base limit (also covers fallback recovery).
        assert_eq!(idle_drain_limit(base, true, true, 0), base);
        assert_eq!(
            idle_drain_limit(base, true, true, IDLE_DRAIN_SOFT_MS - 1),
            base
        );
        // Idle 10 s..30 s -> lowered to 32 MiB (never exceeding base limit).
        assert_eq!(
            idle_drain_limit(base, true, true, IDLE_DRAIN_SOFT_MS),
            IDLE_DRAIN_SOFT_BYTES
        );
        assert_eq!(
            idle_drain_limit(base, true, true, IDLE_DRAIN_HARD_MS - 1),
            IDLE_DRAIN_SOFT_BYTES
        );
        assert_eq!(
            idle_drain_limit(16 << 20, true, true, IDLE_DRAIN_SOFT_MS),
            16 << 20
        );
        // Idle >= 30 s -> drained to 0 MiB.
        assert_eq!(idle_drain_limit(base, true, true, IDLE_DRAIN_HARD_MS), 0);
        assert_eq!(idle_drain_limit(base, true, true, 120_000), 0);
    }
}
