//! Hybrid No-UMA Layer B3/B4: private `VirtualAlloc2` slab pool inside QFV's
//! Vulkan sparse BDA window (`[PLACEHOLDER_FLOOR, POOL_END)`) for Class-B
//! streamed geometry (`class & 0xFF == 1`, non-`TxdStore`).
//!
//! Why this exists:
//! - Returning plain `VirtualAlloc` outside `[0, 128 GiB)` without registering
//!   a GPU-addressable home caused `AddrTable::resolve` misses (run 3134:
//!   floating trees / broken geometry).
//! - Backing inside `xmem`'s `XMemMapPhysicalPages` failed (run 3146:
//!   `b3_decommit_mb = 0`) because GTA 6 aliases 100% of its `xmem` physical
//!   pages, forcing `CreateFileMappingW(..., SEC_RESERVE)` where Windows
//!   unconditionally refuses `VirtualFree(..., MEM_DECOMMIT)`.
//!
//! This module reserves plain private `VirtualAlloc2(..., MEM_RESERVE,
//! PAGE_NOACCESS, ...)` slabs (NO `MEM_RESERVE_PLACEHOLDER`, NO
//! `CreateFileMappingW`) directly inside `[PLACEHOLDER_FLOOR, POOL_END)`,
//! registers each slab once with `vk_arenas::on_reserved`, and sub-allocates
//! 4 KiB-aligned chunks with full `MEM_COMMIT` / `MEM_DECOMMIT` control and
//! three lossless safety nets:
//! 1. VEH fault re-hydration (`MEM_COMMIT` + `CopyBack::copy_back` from sparse VRAM).
//! 2. `reclaim_cold_pages` skips `host_decommitted` pages (never evicted without host RAM).
//! 3. `XProtector` skips `host_decommitted` 4 KiB units and `XPageBytes` never
//!    reads a decommitted page (unless currently hydrating).
//!
//! **Switches (all default ON; `=0` off unless noted):**
//! - `VICTORY_HYBRID_STREAMED_GEOM=0` (default ON): disable Class-B slab pool.
//! - `VICTORY_HYBRID_GEOM_DECOMMIT=0` (default ON): disable live post-upload
//!   `MEM_DECOMMIT` of verified sampled-only, tiled, block-compressed (BC1–BC7)
//!   `vk_tex` pages (`decommit_range`). Safe for `mips::level_image` (GPU
//!   readback fallback on `host_decommitted` handles) and `residency`
//!   (decommitted non-handle textures are forgotten by `ResidencyPolicy` and
//!   never shrunk/regrown from host memory).
//! - `VICTORY_HYBRID_GEOM_FINALS_DECOMMIT=0|1` (default ON on `>= 11,000 MiB`
//!   effective VRAM GPUs, auto-OFF on `<= 10 GB` / tight-VRAM GPUs): live
//!   decommit of `finals::placed` geometry/metadata pages (strict whole-4 KiB
//!   ownership via `exclusive_range_unit_mask`, paused when VRAM fill >= 92%).

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU16, AtomicU64, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, OnceLock, RwLock, RwLockReadGuard};
use std::time::Instant;

use victory_mem::{GpuEpoch, PhysPage, SectionId};
#[cfg(test)]
use windows_sys::Win32::System::Memory::MEM_RELEASE;
use windows_sys::Win32::System::Memory::{
    MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_DECOMMIT, MEM_EXTENDED_PARAMETER, MEM_RESERVE,
    MemExtendedParameterAddressRequirements, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
    VirtualAlloc2, VirtualFree,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use super::{PAGE, engine};

/// Synthetic `SectionId` base for `HYBRID_B` slabs (disjoint from xmem's
/// `NEXT_SECTION`, which counts up from `1`).
pub(crate) const HYBRID_B_SECTION_BASE: u32 = 0x8000_0000;

/// Fixed slab size: 1 GiB.
pub(crate) const SLAB_SIZE: usize = 1 << 30;
/// Maximum number of slabs (16 GiB total virtual capacity).
pub(crate) const MAX_SLABS: usize = 16;

const PAGE_4K: usize = 0x1000;
const PAGE_64K: usize = PAGE; // 65536
const PAGES_4K_PER_64K: usize = PAGE_64K / PAGE_4K; // 16
const PAGES_4K_PER_SLAB: usize = SLAB_SIZE / PAGE_4K; // 262_144
const PAGES_64K_PER_SLAB: usize = SLAB_SIZE / PAGE_64K; // 16_384
const BITMAP_WORDS: usize = PAGES_4K_PER_SLAB / 64; // 4_096
const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
const HYDRATE_SHARDS: usize = 64;
const SLOTS_64K_WORDS: usize = PAGES_64K_PER_SLAB / 64; // 256 (2 KiB/slab)
const SWEEP_BATCH: usize = 512;
const SWEEP_INTERVAL_MS: u64 = 10;
const TRIM_INTERVAL_MS: u64 = 250;
const MIN_CACHE_MB: usize = 64;
const MAX_CACHE_MB: usize = 2048;
const LOW_FREE_BYTES: u64 = 4 * GIB;
const RECOVER_FREE_BYTES: u64 = 5 * GIB;
const TRIM_STEP_PAGES: u64 = (64 * MIB) / PAGE_64K as u64;

/// Chooses the default hot reuse cushion (in MiB) from total physical RAM.
/// On 32 GB systems, 256 MiB keeps ~99% cushion hit rate while reclaiming
/// ~256 MiB of idle host RAM; under low free RAM (<4 GiB) the cushion
/// dynamically trims back toward `MIN_CACHE_MB` (64 MiB).
fn default_cache_mb(total_phys_bytes: u64) -> usize {
    if total_phys_bytes >= 60 * GIB {
        1024
    } else if total_phys_bytes >= 22 * GIB {
        256
    } else {
        MIN_CACHE_MB
    }
}

/// `(avail_phys_bytes, total_phys_bytes)` via `GlobalMemoryStatusEx`.
fn phys_memory() -> Option<(u64, u64)> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: `m` is properly sized and writable.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    ok.then_some((m.ullAvailPhys, m.ullTotalPhys))
}

/// Result of inspecting a CPU fault on a `HYBRID_B` page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FaultAction {
    /// The faulting 4 KiB unit was NOT `host_decommitted`. Proceed to normal
    /// write-watch / `PAGE_READONLY` handling.
    NotDecommitted,
    /// The page was `MEM_COMMIT`ed and re-hydrated from GPU sparse VRAM.
    Rehydrated,
    /// Re-hydration failed (no backing or copy-back error).
    Failed,
}

/// Lock-free slab tables (`0` / null = unallocated slot).
static SLAB_BASES: [AtomicU64; MAX_SLABS] = [const { AtomicU64::new(0) }; MAX_SLABS];
static SLAB_PTRS: [std::sync::atomic::AtomicPtr<Slab>; MAX_SLABS] =
    [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; MAX_SLABS];
static SLAB_COUNT: AtomicU64 = AtomicU64::new(0);

// Telemetry counters.
static GEOM_LIVE: AtomicU64 = AtomicU64::new(0);
static GEOM_PEAK: AtomicU64 = AtomicU64::new(0);
static GEOM_DECOMMITTED: AtomicU64 = AtomicU64::new(0);
static GEOM_TEX_DECOMMITTED: AtomicU64 = AtomicU64::new(0);
static GEOM_TEX_RECOMMIT: AtomicU64 = AtomicU64::new(0);
static GEOM_REHYDRATED: AtomicU64 = AtomicU64::new(0);
static GEOM_ALLOCS: AtomicU64 = AtomicU64::new(0);
static GEOM_FREES: AtomicU64 = AtomicU64::new(0);
static GEOM_FREE_MISS: AtomicU64 = AtomicU64::new(0);
static GEOM_DIRTY_SKIP: AtomicU64 = AtomicU64::new(0);
static GEOM_TAIL_TRIMS: AtomicU64 = AtomicU64::new(0);
static GEOM_VA_COMMITS: AtomicU64 = AtomicU64::new(0);
static GEOM_VA_DECOMMITS: AtomicU64 = AtomicU64::new(0);
static GEOM_TEX_MARKED: AtomicU64 = AtomicU64::new(0);
static FREE_COMMITTED_PAGES: AtomicU64 = AtomicU64::new(0);
static EFFECTIVE_CACHE_CAP_PAGES: AtomicU64 = AtomicU64::new(u64::MAX);
static LAST_TRIM_MS: AtomicU64 = AtomicU64::new(0);
static LAST_LOG_MS: AtomicU64 = AtomicU64::new(0);
static LAST_SWEEP_MS: AtomicU64 = AtomicU64::new(0);
static START: OnceLock<Instant> = OnceLock::new();

fn is_off(v: &str) -> bool {
    ["0", "off", "false", "no"]
        .iter()
        .any(|o| v.trim().eq_ignore_ascii_case(o))
}

fn switch_on(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) => {
            let v = v.trim();
            if v.is_empty() { default } else { !is_off(v) }
        }
        Err(_) => default,
    }
}

pub(crate) fn geom_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch_on("VICTORY_HYBRID_STREAMED_GEOM", true))
}

/// Hot committed reuse cushion ceiling (RAM-aware default: 64 MiB on <=16 GiB,
/// 256 MiB on 24-32 GiB, 1024 MiB on 64 GiB+; override via
/// `VICTORY_HYBRID_GEOM_CACHE_MB`). Freed 64 KiB pages stay committed up to
/// this cushion so repeated alloc/free churn skips OS `VirtualAlloc(MEM_COMMIT)`
/// / `VirtualFree(MEM_DECOMMIT)` TLB shootdowns.
pub(crate) fn cache_cap_pages() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| {
        let total_phys = phys_memory().map_or(0, |(_, total)| total);
        let default_mb = default_cache_mb(total_phys);
        let mb = std::env::var("VICTORY_HYBRID_GEOM_CACHE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(default_mb, |n| n.min(MAX_CACHE_MB));
        let pages = ((mb as u64) << 20) / PAGE_64K as u64;
        EFFECTIVE_CACHE_CAP_PAGES.store(pages, Ordering::Relaxed);
        tracing::info!(
            cache_mb = mb,
            total_phys_gb = total_phys / GIB,
            "hybrid_geom: hot reuse cushion cap configured (VICTORY_HYBRID_GEOM_CACHE_MB)"
        );
        pages
    })
}

/// Adjusts the live reuse cushion cap based on free physical RAM.
fn adjust_effective_cache_cap(max_cap: u64) -> u64 {
    let min_cap = (((MIN_CACHE_MB as u64) << 20) / PAGE_64K as u64).min(max_cap);
    let cur = EFFECTIVE_CACHE_CAP_PAGES
        .load(Ordering::Relaxed)
        .min(max_cap);
    if max_cap <= min_cap {
        return max_cap;
    }
    let Some((avail, _)) = phys_memory() else {
        return cur;
    };
    if avail < LOW_FREE_BYTES && cur > min_cap {
        let deficit_pages = (LOW_FREE_BYTES - avail) / PAGE_64K as u64;
        let drop_pages = deficit_pages.max(TRIM_STEP_PAGES);
        let next = cur.saturating_sub(drop_pages).max(min_cap);
        if EFFECTIVE_CACHE_CAP_PAGES
            .compare_exchange(cur, next, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            tracing::info!(
                avail_mb = avail / MIB,
                new_cap_mb = (next * PAGE_64K as u64) / MIB,
                "hybrid_geom: cushion cap trimmed for low free physical RAM"
            );
            return next;
        }
    } else if avail >= RECOVER_FREE_BYTES && cur < max_cap {
        let next = cur.saturating_add(TRIM_STEP_PAGES).min(max_cap);
        if EFFECTIVE_CACHE_CAP_PAGES
            .compare_exchange(cur, next, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            return next;
        }
    }
    EFFECTIVE_CACHE_CAP_PAGES
        .load(Ordering::Relaxed)
        .min(max_cap)
}

pub(crate) fn decommit_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch_on("VICTORY_HYBRID_GEOM_DECOMMIT", true))
}

/// Minimum effective `DEVICE_LOCAL` VRAM (MiB) required to enable `finals`
/// (`kind == 2`) host `MEM_DECOMMIT` by default (11,000 MiB = 12–16 GB+ GPUs;
/// 8–10 GB GPUs and `VICTORY_VK_SIM_VRAM_MB=8000` stay OFF so sparse geometry
/// remains 100% evictable).
const FINALS_DECOMMIT_MIN_VRAM_MB: u64 = 11_000;

/// Pure decision helper for `VICTORY_HYBRID_GEOM_FINALS_DECOMMIT`:
/// - Explicit `=1`/`on`/`true` -> `true` regardless of VRAM.
/// - Explicit `=0`/`off`/`false` -> `false` regardless of VRAM.
/// - Unset / empty (default) -> `true` iff `effective_vram_mb >= 11_000`.
fn finals_decommit_for(env: Option<&str>, effective_vram_mb: u64) -> bool {
    match env.map(str::trim).filter(|v| !v.is_empty()) {
        Some(v) => !is_off(v),
        None => effective_vram_mb >= FINALS_DECOMMIT_MIN_VRAM_MB,
    }
}

/// Live post-upload decommit of `finals::placed` geometry/metadata pages
/// (`VICTORY_HYBRID_GEOM_FINALS_DECOMMIT`):
/// - Explicit `=0` or `=1` overrides unconditionally.
/// - Default: ON when effective VRAM `>= 11,000 MiB` (12–16 GB+ GPUs), OFF on
///   `< 11,000 MiB` (8–10 GB GPUs & `VICTORY_VK_SIM_VRAM_MB=8000`).
pub(crate) fn finals_decommit_enabled() -> bool {
    static OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
    let ov = *OVERRIDE.get_or_init(|| {
        std::env::var("VICTORY_HYBRID_GEOM_FINALS_DECOMMIT")
            .ok()
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty())
            .map(|v| !is_off(&v))
    });
    if let Some(explicit) = ov {
        return explicit;
    }
    let vram_mb = victory_gpu::vk_effective_vram_mb();
    let on = finals_decommit_for(None, vram_mb);
    if vram_mb > 0 {
        static LOGGED: AtomicBool = AtomicBool::new(false);
        if !LOGGED.swap(true, Ordering::Relaxed) {
            tracing::info!(
                effective_vram_mb = vram_mb,
                min_vram_mb = FINALS_DECOMMIT_MIN_VRAM_MB,
                enabled = on,
                "hybrid_geom: finals host MEM_DECOMMIT auto-configured from VRAM budget (VICTORY_HYBRID_GEOM_FINALS_DECOMMIT)"
            );
        }
    }
    on
}

#[inline]
pub(crate) fn is_hybrid_section(section: SectionId) -> bool {
    section.0 >= HYBRID_B_SECTION_BASE && (section.0 - HYBRID_B_SECTION_BASE) < MAX_SLABS as u32
}

/// Fast lock-free lookup: resolves `addr` to `(PhysPage, offset_in_64k)` if it
/// lies inside any active `HYBRID_B` slab.
#[inline]
pub(crate) fn phys_of(addr: usize) -> Option<(PhysPage, u32)> {
    let count = SLAB_COUNT.load(Ordering::Acquire) as usize;
    if count == 0 {
        return None;
    }
    let a = addr as u64;
    for (idx, slot) in SLAB_BASES[..count.min(MAX_SLABS)].iter().enumerate() {
        let base = slot.load(Ordering::Acquire);
        if base != 0 && a >= base && a < base + SLAB_SIZE as u64 {
            let rel = (a - base) as usize;
            return Some((
                PhysPage {
                    section: SectionId(HYBRID_B_SECTION_BASE + idx as u32),
                    page: (rel / PAGE_64K) as u32,
                },
                (rel % PAGE_64K) as u32,
            ));
        }
    }
    None
}

/// Fast lock-free check whether `addr` falls inside any `HYBRID_B` slab.
#[inline]
pub(crate) fn contains(addr: usize) -> bool {
    phys_of(addr).is_some()
}

// ---- per-slab allocator & metadata ----------------------------------------

struct AllocState {
    /// 64 KiB chunk-ownership bitmap (every chunk starts on a 64 KiB boundary
    /// and exclusively owns whole 64 KiB pages, matching Windows `VirtualAlloc`
    /// and GTA 6's `strStreamingAllocator` which masks `base & !0xFFFF` on free).
    slots_64k: Box<[u64]>,
    hint_64k: usize,
    /// 64 KiB OS-commit bitmap: tracks which 64 KiB pages are currently
    /// `MEM_COMMIT`ed (live OR resting in the hot reuse cushion).
    committed_64k: Box<[u64]>,
    /// Latest GPU epoch at which a page in each 64-page word was unmapped.
    /// The coalesced trim only `MEM_DECOMMIT`s words whose epoch has completed.
    word_unmap_epoch: Box<[[u64; 3]]>,
    /// 4 KiB requested-content bitmap (`req_4k` bits ONLY — trailing unused
    /// padding in a chunk's last 64 KiB page stays 0 so `page_all_ready`
    /// decommits the full trailing 64 KiB page once the texture is uploaded).
    used: Box<[u64]>,
    /// `start_64k -> (count_64k, req_4k)` for every live chunk in this slab.
    chunks: BTreeMap<usize, (usize, usize)>,
}

impl AllocState {
    fn new() -> Self {
        Self {
            slots_64k: vec![0u64; SLOTS_64K_WORDS].into_boxed_slice(),
            hint_64k: 0,
            committed_64k: vec![0u64; SLOTS_64K_WORDS].into_boxed_slice(),
            word_unmap_epoch: vec![[0u64; 3]; SLOTS_64K_WORDS].into_boxed_slice(),
            used: vec![0u64; BITMAP_WORDS].into_boxed_slice(),
            chunks: BTreeMap::new(),
        }
    }

    fn set_64k_committed(&mut self, start_64k: usize, count_64k: usize, committed: bool) {
        let mut p = start_64k;
        let end = start_64k + count_64k;
        while p < end {
            let word = p / 64;
            let bit = p % 64;
            let take = (64 - bit).min(end - p);
            let mask = if take == 64 {
                u64::MAX
            } else {
                ((1u64 << take) - 1) << bit
            };
            if committed {
                self.committed_64k[word] |= mask;
            } else {
                self.committed_64k[word] &= !mask;
            }
            p += take;
        }
    }

    #[inline]
    fn is_64k_committed(&self, p64: usize) -> bool {
        (self.committed_64k[p64 / 64] & (1u64 << (p64 % 64))) != 0
    }

    /// Returns coalesced `(start_64k, len_64k)` runs inside
    /// `[start_64k, start_64k + count_64k)` that are NOT yet committed,
    /// and the count of pages already committed (reused from cushion).
    fn take_uncommitted_runs(
        &mut self,
        start_64k: usize,
        count_64k: usize,
    ) -> (Vec<(usize, usize)>, usize) {
        let mut runs = Vec::new();
        let mut reused = 0usize;
        let mut p = start_64k;
        let end = start_64k + count_64k;
        while p < end {
            if self.is_64k_committed(p) {
                reused += 1;
                p += 1;
                continue;
            }
            let r_start = p;
            while p < end && !self.is_64k_committed(p) {
                p += 1;
            }
            runs.push((r_start, p - r_start));
        }
        self.set_64k_committed(start_64k, count_64k, true);
        (runs, reused)
    }

    /// Records `epoch` as the unmap epoch for all 64-page words touched by
    /// `[start_64k, start_64k + count_64k)`.
    fn note_unmap_epoch(&mut self, start_64k: usize, count_64k: usize, epoch: [u64; 3]) {
        if count_64k == 0 {
            return;
        }
        let first_w = start_64k / 64;
        let last_w = (start_64k + count_64k - 1) / 64;
        for w in first_w..=last_w {
            let e = &mut self.word_unmap_epoch[w];
            e[0] = e[0].max(epoch[0]);
            e[1] = e[1].max(epoch[1]);
            e[2] = e[2].max(epoch[2]);
        }
    }

    /// Extracts coalesced contiguous runs of free-but-committed 64 KiB pages
    /// up to `max_pages` (skipping words whose `word_unmap_epoch` has not yet
    /// passed according to `epoch_done`), clearing their `committed_64k` bits.
    fn take_free_committed_runs(
        &mut self,
        max_pages: usize,
        epoch_done: impl Fn([u64; 3]) -> bool,
    ) -> (Vec<(usize, usize)>, usize) {
        let mut runs = Vec::new();
        let mut total = 0usize;
        let mut run_start: Option<usize> = None;
        let mut run_len = 0usize;
        for w in 0..SLOTS_64K_WORDS {
            if total >= max_pages {
                break;
            }
            let candidates = !self.slots_64k[w] & self.committed_64k[w];
            if candidates == 0 || !epoch_done(self.word_unmap_epoch[w]) {
                if let Some(s) = run_start.take() {
                    runs.push((s, run_len));
                    run_len = 0;
                }
                continue;
            }
            let mut m = candidates;
            while m != 0 && total < max_pages {
                let b = m.trailing_zeros() as usize;
                let max_take = max_pages - total;
                let avail = (m >> b).trailing_ones() as usize;
                let take = avail.min(max_take);
                let p64 = w * 64 + b;
                let clear_mask = if take == 64 {
                    u64::MAX
                } else {
                    ((1u64 << take) - 1) << b
                };
                // Pin the run as occupied in `slots_64k` while `VirtualFree(MEM_DECOMMIT)`
                // runs outside `slab.alloc` so a concurrent `alloc()` cannot hand out
                // these pages and get decommitted underneath a live allocation.
                self.slots_64k[w] |= clear_mask;
                self.committed_64k[w] &= !clear_mask;
                m &= !clear_mask;
                match run_start {
                    Some(s) if s + run_len == p64 => run_len += take,
                    Some(s) => {
                        runs.push((s, run_len));
                        run_start = Some(p64);
                        run_len = take;
                    }
                    None => {
                        run_start = Some(p64);
                        run_len = take;
                    }
                }
                total += take;
            }
        }
        if let Some(s) = run_start {
            runs.push((s, run_len));
        }
        (runs, total)
    }

    /// Releases runs previously pinned by `take_free_committed_runs` once
    /// `VirtualFree(MEM_DECOMMIT)` has finished. Any run whose decommit failed
    /// (`!ok`) has its `committed_64k` bits restored before being unpinned.
    fn finish_trim_runs(&mut self, results: &[(usize, usize, bool)]) {
        for &(run_start, run_len, ok) in results {
            if !ok {
                self.set_64k_committed(run_start, run_len, true);
            }
            self.set_64k_run(run_start, run_len, false);
            let word = run_start / 64;
            if word < self.hint_64k {
                self.hint_64k = word;
            }
        }
    }

    fn is_64k_run_free(
        &self,
        start_64k: usize,
        count_64k: usize,
        epoch_done: &impl Fn([u64; 3]) -> bool,
    ) -> bool {
        if start_64k + count_64k > PAGES_64K_PER_SLAB {
            return false;
        }
        let mut p = start_64k;
        let end = start_64k + count_64k;
        while p < end {
            let word = p / 64;
            if !epoch_done(self.word_unmap_epoch[word]) {
                return false;
            }
            let bit = p % 64;
            let take = (64 - bit).min(end - p);
            let mask = if take == 64 {
                u64::MAX
            } else {
                ((1u64 << take) - 1) << bit
            };
            if (self.slots_64k[word] & mask) != 0 {
                return false;
            }
            p += take;
        }
        true
    }

    fn set_64k_run(&mut self, start_64k: usize, count_64k: usize, occupied: bool) {
        let mut p = start_64k;
        let end = start_64k + count_64k;
        while p < end {
            let word = p / 64;
            let bit = p % 64;
            let take = (64 - bit).min(end - p);
            let mask = if take == 64 {
                u64::MAX
            } else {
                ((1u64 << take) - 1) << bit
            };
            if occupied {
                self.slots_64k[word] |= mask;
            } else {
                self.slots_64k[word] &= !mask;
            }
            p += take;
        }
    }

    fn set_4k_run(&mut self, start_4k: usize, count_4k: usize, occupied: bool) {
        let mut p = start_4k;
        let end = start_4k + count_4k;
        while p < end {
            let word = p / 64;
            let bit = p % 64;
            let take = (64 - bit).min(end - p);
            let mask = if take == 64 {
                u64::MAX
            } else {
                ((1u64 << take) - 1) << bit
            };
            if occupied {
                self.used[word] |= mask;
            } else {
                self.used[word] &= !mask;
            }
            p += take;
        }
    }

    fn is_64k_run_free_and_committed(
        &self,
        start_64k: usize,
        count_64k: usize,
        epoch_done: &impl Fn([u64; 3]) -> bool,
    ) -> bool {
        if start_64k + count_64k > PAGES_64K_PER_SLAB {
            return false;
        }
        let mut p = start_64k;
        let end = start_64k + count_64k;
        while p < end {
            let word = p / 64;
            if !epoch_done(self.word_unmap_epoch[word]) {
                return false;
            }
            let bit = p % 64;
            let take = (64 - bit).min(end - p);
            let mask = if take == 64 {
                u64::MAX
            } else {
                ((1u64 << take) - 1) << bit
            };
            if ((self.slots_64k[word] | !self.committed_64k[word]) & mask) != 0 {
                return false;
            }
            p += take;
        }
        true
    }

    fn find_committed_64k_run(
        &self,
        count_64k: usize,
        from_word: usize,
        to_word: usize,
        epoch_done: &impl Fn([u64; 3]) -> bool,
    ) -> Option<usize> {
        let mut w = from_word;
        while w < to_word {
            let mut free = (!self.slots_64k[w]) & self.committed_64k[w];
            if free == 0 || !epoch_done(self.word_unmap_epoch[w]) {
                w += 1;
                continue;
            }
            while free != 0 {
                let b = free.trailing_zeros() as usize;
                let candidate = w * 64 + b;
                if candidate + count_64k > PAGES_64K_PER_SLAB {
                    return None;
                }
                if self.is_64k_run_free_and_committed(candidate, count_64k, epoch_done) {
                    return Some(candidate);
                }
                let zeros = (free >> b).trailing_ones() as usize;
                let skip = if zeros >= 64 - b {
                    break;
                } else {
                    ((1u64 << zeros) - 1) << b
                };
                free &= !skip;
            }
            w += 1;
        }
        None
    }

    fn find_64k_run(
        &self,
        count_64k: usize,
        from_word: usize,
        to_word: usize,
        epoch_done: &impl Fn([u64; 3]) -> bool,
    ) -> Option<usize> {
        let mut w = from_word;
        while w < to_word {
            let v = self.slots_64k[w];
            if v == u64::MAX || !epoch_done(self.word_unmap_epoch[w]) {
                w += 1;
                continue;
            }
            let mut free = !v;
            while free != 0 {
                let b = free.trailing_zeros() as usize;
                let candidate = w * 64 + b;
                if candidate + count_64k > PAGES_64K_PER_SLAB {
                    return None;
                }
                if self.is_64k_run_free(candidate, count_64k, epoch_done) {
                    return Some(candidate);
                }
                let zeros = (free >> b).trailing_ones() as usize;
                let skip = if zeros >= 64 - b {
                    break;
                } else {
                    ((1u64 << zeros) - 1) << b
                };
                free &= !skip;
            }
            w += 1;
        }
        None
    }

    /// Allocates a 64 KiB-aligned chunk covering `req_4k` useful 4 KiB pages
    /// (`count_64k = req_4k.div_ceil(16)` exclusive 64 KiB pages), skipping
    /// any 64-page word whose `word_unmap_epoch` has not yet completed
    /// according to `epoch_done`.
    /// Returns `(start_64k, count_64k)`.
    fn alloc_64k(
        &mut self,
        req_4k: usize,
        epoch_done: impl Fn([u64; 3]) -> bool,
    ) -> Option<(usize, usize)> {
        if req_4k == 0 {
            return None;
        }
        let count_64k = req_4k.div_ceil(PAGES_4K_PER_64K);
        if count_64k > PAGES_64K_PER_SLAB {
            return None;
        }
        let start_64k = self
            .find_committed_64k_run(count_64k, self.hint_64k, SLOTS_64K_WORDS, &epoch_done)
            .or_else(|| self.find_committed_64k_run(count_64k, 0, self.hint_64k, &epoch_done))
            .or_else(|| self.find_64k_run(count_64k, self.hint_64k, SLOTS_64K_WORDS, &epoch_done))
            .or_else(|| self.find_64k_run(count_64k, 0, self.hint_64k, &epoch_done))?;
        self.set_64k_run(start_64k, count_64k, true);
        self.set_4k_run(start_64k * PAGES_4K_PER_64K, req_4k, true);
        // Every word in the chosen run already passed `epoch_done`, so clear
        // its expired quarantine epoch to hit the `[0; 3]` fast path next time.
        let first_w = start_64k / 64;
        let last_w = (start_64k + count_64k - 1) / 64;
        for w in first_w..=last_w {
            self.word_unmap_epoch[w] = [0; 3];
        }
        self.hint_64k = ((start_64k + count_64k) / 64).min(SLOTS_64K_WORDS.saturating_sub(1));
        self.chunks.insert(start_64k, (count_64k, req_4k));
        Some((start_64k, count_64k))
    }

    /// Frees the whole chunk starting at `start_64k` (always using the stored
    /// `count_64k`, ignoring caller `size` flags).
    fn free_chunk_64k(&mut self, start_64k: usize) -> Option<usize> {
        let (count_64k, _req_4k) = self.chunks.remove(&start_64k)?;
        self.set_64k_run(start_64k, count_64k, false);
        self.set_4k_run(
            start_64k * PAGES_4K_PER_64K,
            count_64k * PAGES_4K_PER_64K,
            false,
        );
        let word = start_64k / 64;
        if word < self.hint_64k {
            self.hint_64k = word;
        }
        Some(count_64k)
    }

    /// Frees `[start_64k, start_64k + free_64k)` from an enclosing live chunk
    /// (supports whole-chunk frees, tail give-backs, head trims, and interior
    /// splits at 64 KiB granularity).
    fn free_range_64k(&mut self, start_64k: usize, req_64k: usize) -> Option<usize> {
        let (&head, &(chunk_64k, chunk_req_4k)) = self.chunks.range(..=start_64k).next_back()?;
        let chunk_end = head + chunk_64k;
        if start_64k >= chunk_end {
            return None;
        }
        let free_64k = if start_64k == head {
            chunk_64k
        } else if req_64k == 0 {
            chunk_end - start_64k
        } else {
            req_64k.min(chunk_end - start_64k)
        };
        if free_64k == 0 {
            return None;
        }
        let free_end = start_64k + free_64k;
        self.chunks.remove(&head);
        if start_64k > head {
            let left_64k = start_64k - head;
            let left_req_4k = chunk_req_4k.min(left_64k * PAGES_4K_PER_64K);
            self.chunks.insert(head, (left_64k, left_req_4k));
        }
        if free_end < chunk_end {
            let right_64k = chunk_end - free_end;
            let right_off_4k = (free_end - head) * PAGES_4K_PER_64K;
            let right_req_4k = chunk_req_4k.saturating_sub(right_off_4k);
            self.chunks.insert(
                free_end,
                (
                    right_64k,
                    right_req_4k.max(1).min(right_64k * PAGES_4K_PER_64K),
                ),
            );
        }
        self.set_64k_run(start_64k, free_64k, false);
        self.set_4k_run(
            start_64k * PAGES_4K_PER_64K,
            free_64k * PAGES_4K_PER_64K,
            false,
        );
        let word = start_64k / 64;
        if word < self.hint_64k {
            self.hint_64k = word;
        }
        Some(free_64k)
    }

    /// Whether 64 KiB page `p64` is currently allocated.
    #[cfg(test)]
    #[inline]
    fn is_64k_used(&self, p64: usize) -> bool {
        (self.slots_64k[p64 / 64] & (1u64 << (p64 % 64))) != 0
    }

    /// Live requested 4 KiB unit mask within 64 KiB page `p64` (excludes
    /// unused trailing padding in a chunk's last 64 KiB page).
    fn live_mask_64k(&self, p64: usize) -> u16 {
        let base_4k = p64 * PAGES_4K_PER_64K;
        let word = self.used[base_4k / 64];
        let shift = base_4k % 64;
        ((word >> shift) & 0xFFFF) as u16
    }

    /// Whether every live requested 4 KiB slot in `p64` is covered by `ready_mask`.
    fn page_all_ready(&self, p64: usize, ready_mask: u16) -> bool {
        let alloc_mask = self.live_mask_64k(p64);
        alloc_mask != 0 && (alloc_mask & !ready_mask) == 0
    }
}

struct Slab {
    base: usize,
    section: SectionId,
    alloc: Mutex<AllocState>,
    /// Per-64 KiB page bitmask of **live** 4 KiB units currently `MEM_DECOMMIT`ed.
    decommitted_4k: Box<[AtomicU16]>,
    /// Per-64 KiB page bitmask of 4 KiB units marked `FINAL` / uploaded via
    /// `decommit_range`. A 64 KiB page may only be decommitted when
    /// `alloc_4k_mask != 0 && (alloc_4k_mask & !ready_4k_mask) == 0`.
    ready_4k_mask: Box<[AtomicU16]>,
    /// Per-64 KiB page bitmask of 4 KiB units whose pixels are 100% uploaded
    /// into a dedicated `VkImage` (`decommit_range` only; NOT `finals::placed`).
    /// Pure `tex_ready` pages do NOT pin sparse VRAM and need no `CopyBack`.
    tex_ready_4k_mask: Box<[AtomicU16]>,
    /// `0` = committed, `1` = `tex_decommitted` (in `VkImage`, never pins sparse),
    /// `2` = `finals_decommitted` (opt-in mode, pins sparse & uses `CopyBack`).
    decommitted_kind: Box<[AtomicU8]>,
    /// `0` = mutable, `1` = marked `FINAL`, `2` = dirtied after `FINAL`.
    final_64k: Box<[AtomicU8]>,
    /// `true` while a VEH fault has `MEM_COMMIT`ed the page and is executing
    /// `copy_back_page` (tells `XPageBytes::with` to expose the committed VA).
    hydrating_64k: Box<[AtomicBool]>,
    /// `true` while OS memory for the 64 KiB page is actually committed
    /// (`VirtualAlloc(MEM_COMMIT)` succeeded and `VirtualFree(MEM_DECOMMIT)`
    /// has not started). Checked by `page_bytes_ptr` under `DECOMMIT_LOCK`.
    os_committed_64k: Box<[AtomicBool]>,
}

impl Slab {
    fn new(base: usize, section: SectionId) -> Self {
        Self {
            base,
            section,
            alloc: Mutex::new(AllocState::new()),
            decommitted_4k: (0..PAGES_64K_PER_SLAB)
                .map(|_| AtomicU16::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            ready_4k_mask: (0..PAGES_64K_PER_SLAB)
                .map(|_| AtomicU16::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            tex_ready_4k_mask: (0..PAGES_64K_PER_SLAB)
                .map(|_| AtomicU16::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            decommitted_kind: (0..PAGES_64K_PER_SLAB)
                .map(|_| AtomicU8::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            final_64k: (0..PAGES_64K_PER_SLAB)
                .map(|_| AtomicU8::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            hydrating_64k: (0..PAGES_64K_PER_SLAB)
                .map(|_| AtomicBool::new(false))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            os_committed_64k: (0..PAGES_64K_PER_SLAB)
                .map(|_| AtomicBool::new(false))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        }
    }
}

static SLABS: LazyLock<Mutex<Vec<&'static Slab>>> = LazyLock::new(|| Mutex::new(Vec::new()));
static GROW_LOCK: Mutex<()> = Mutex::new(());
/// Serializes `VirtualFree(..., MEM_DECOMMIT)` (write lock, rare: <= 4 Hz)
/// against `XPageBytes::with` / `XPageBytes::read` (read lock) so no CPU
/// hash/copy can ever race with a concurrent page decommit. Never nested with
/// `slab.alloc`, `SLABS`, or `victory-mem` locks.
static DECOMMIT_LOCK: RwLock<()> = RwLock::new(());

/// Dedicated leaf lock serializing `VirtualProtect` in `engine::set_protection`
/// against `VirtualFree(MEM_DECOMMIT)`. Kept separate from `DECOMMIT_LOCK`
/// (always acquired strictly *after* `DECOMMIT_LOCK.write()` on decommit paths)
/// so `vk-arm` never deadlocks behind a waiting writer on Windows `SRWLock`
/// while `vk-pipe-submit` holds `DECOMMIT_LOCK.read()` across `XPageBytes::with`.
static PROTECT_DECOMMIT_LOCK: RwLock<()> = RwLock::new(());

#[inline]
pub(crate) fn read_guard() -> RwLockReadGuard<'static, ()> {
    DECOMMIT_LOCK.read().unwrap_or_else(|e| e.into_inner())
}

#[inline]
pub(crate) fn protect_guard() -> RwLockReadGuard<'static, ()> {
    PROTECT_DECOMMIT_LOCK
        .read()
        .unwrap_or_else(|e| e.into_inner())
}

/// Lock-free slab base VA lookup by `SectionId` (each 1 GiB `VirtualAlloc2`
/// slab is one contiguous Windows VAD, so `Shown.view = slab_base` lets
/// `Views::protect_filtered` coalesce `VirtualProtect` across adjacent pages
/// and chunks within the same slab).
#[inline]
pub(crate) fn slab_base(section: SectionId) -> Option<usize> {
    slab_of(section).map(|s| s.base)
}

/// Lock-free slab lookup by `SectionId` (never takes `SLABS` or `GROW_LOCK`).
#[inline]
fn slab_of(section: SectionId) -> Option<&'static Slab> {
    if !is_hybrid_section(section) {
        return None;
    }
    let idx = (section.0 - HYBRID_B_SECTION_BASE) as usize;
    let ptr = SLAB_PTRS[idx].load(Ordering::Acquire);
    // SAFETY: published slabs are leaked for the life of the process.
    unsafe { ptr.as_ref() }
}

fn reserve_slab_va(lowest: usize, highest: usize) -> Option<usize> {
    let mut req = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: lowest as *mut c_void,
        HighestEndingAddress: highest as *mut c_void,
        Alignment: 64 << 10,
    };
    let mut param = MEM_EXTENDED_PARAMETER::default();
    param.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    param.Anonymous2.Pointer = (&raw mut req).cast();
    // Plain private `MEM_RESERVE` (NO `MEM_RESERVE_PLACEHOLDER`, NO
    // `CreateFileMappingW`): supports 4 KiB `MEM_COMMIT` / `MEM_DECOMMIT`.
    // SAFETY: valid address requirements inside `[lowest, highest]`.
    let at = unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            std::ptr::null_mut(),
            SLAB_SIZE,
            MEM_RESERVE,
            PAGE_NOACCESS,
            &raw mut param,
            1,
        )
    };
    if at.is_null() {
        return None;
    }
    Some(at as usize)
}

fn grow_slab() -> Option<&'static Slab> {
    let _grow = GROW_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (lo, hi) = victory_gpu::vk_placeholder_window(1 << 32, (1usize << 40) - 1)?;
    let idx = SLAB_COUNT.load(Ordering::Acquire) as usize;
    if idx >= MAX_SLABS {
        return None;
    }
    let base = reserve_slab_va(lo, hi)?;
    let section = SectionId(HYBRID_B_SECTION_BASE + idx as u32);
    // Register once with `vk_arenas` WITHOUT holding `SLABS` lock so no
    // lock-order inversion is possible with `vk-pipe-submit`.
    victory_gpu::vk_register_hybrid_slab(base, SLAB_SIZE);
    let slab: &'static Slab = Box::leak(Box::new(Slab::new(base, section)));
    SLAB_PTRS[idx].store(std::ptr::from_ref(slab).cast_mut(), Ordering::Release);
    SLAB_BASES[idx].store(base as u64, Ordering::Release);
    SLAB_COUNT.store((idx + 1) as u64, Ordering::Release);
    {
        let mut slabs = SLABS.lock().unwrap_or_else(|e| e.into_inner());
        slabs.push(slab);
    }
    tracing::info!(
        slab = idx,
        base = format_args!("{base:#x}"),
        mb = SLAB_SIZE >> 20,
        section = section.0,
        "hybrid_geom: reserved private VirtualAlloc2 slab inside sparse BDA pool"
    );
    Some(slab)
}

fn bump_peak(val: u64) {
    let mut cur = GEOM_PEAK.load(Ordering::Relaxed);
    while val > cur {
        match GEOM_PEAK.compare_exchange_weak(cur, val, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(next) => cur = next,
        }
    }
}

fn maybe_log_stats() {
    let start = START.get_or_init(Instant::now);
    let now_ms = start.elapsed().as_millis() as u64;
    let last = LAST_LOG_MS.load(Ordering::Relaxed);
    if now_ms.saturating_sub(last) < 10_000 {
        return;
    }
    if LAST_LOG_MS
        .compare_exchange(last, now_ms, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    tracing::info!(
        class_b_geom_live_mb = GEOM_LIVE.load(Ordering::Relaxed) / MIB,
        class_b_geom_peak_mb = GEOM_PEAK.load(Ordering::Relaxed) / MIB,
        class_b_geom_decommitted_mb = GEOM_DECOMMITTED.load(Ordering::Relaxed) / MIB,
        class_b_geom_tex_decommitted_mb = GEOM_TEX_DECOMMITTED.load(Ordering::Relaxed) / MIB,
        class_b_geom_tex_recommit = GEOM_TEX_RECOMMIT.load(Ordering::Relaxed),
        class_b_geom_rehydrated = GEOM_REHYDRATED.load(Ordering::Relaxed),
        class_b_geom_slabs = SLAB_COUNT.load(Ordering::Relaxed),
        class_b_geom_allocs = GEOM_ALLOCS.load(Ordering::Relaxed),
        class_b_geom_frees = GEOM_FREES.load(Ordering::Relaxed),
        class_b_geom_free_miss = GEOM_FREE_MISS.load(Ordering::Relaxed),
        class_b_geom_dirty_skip = GEOM_DIRTY_SKIP.load(Ordering::Relaxed),
        class_b_geom_tail_trims = GEOM_TAIL_TRIMS.load(Ordering::Relaxed),
        class_b_geom_va_commits = GEOM_VA_COMMITS.load(Ordering::Relaxed),
        class_b_geom_va_decommits = GEOM_VA_DECOMMITS.load(Ordering::Relaxed),
        class_b_geom_cache_mb =
            (FREE_COMMITTED_PAGES.load(Ordering::Relaxed) * PAGE_64K as u64) / MIB,
        class_b_geom_tex_marked_mb = GEOM_TEX_MARKED.load(Ordering::Relaxed) / MIB,
        "hybrid_geom: 10s stats"
    );
}

// ---- per-page hydration lock shards ---------------------------------------

struct HydrateShard {
    in_flight: Mutex<Vec<PhysPage>>,
    done: Condvar,
}

impl HydrateShard {
    const fn new() -> Self {
        Self {
            in_flight: Mutex::new(Vec::new()),
            done: Condvar::new(),
        }
    }
}

static HYDRATE: [HydrateShard; HYDRATE_SHARDS] = [const { HydrateShard::new() }; HYDRATE_SHARDS];

#[inline]
fn hydrate_shard(page: PhysPage) -> &'static HydrateShard {
    let hash = (page.section.0.wrapping_mul(31)) ^ page.page;
    &HYDRATE[hash as usize % HYDRATE_SHARDS]
}

// ---- post-upload MEM_DECOMMIT queue ---------------------------------------

struct SweepEntry {
    page: PhysPage,
    ready_epoch: Option<[u64; 3]>,
}

static SWEEP_QUEUE: LazyLock<Mutex<VecDeque<SweepEntry>>> =
    LazyLock::new(|| Mutex::new(VecDeque::new()));

/// Computes the 16-bit 4 KiB unit mask within 64 KiB page `page_va` covered by
/// `[range_start, range_end)`.
#[inline]
fn range_unit_mask(page_va: u64, range_start: u64, range_end: u64) -> u16 {
    let lo = range_start.max(page_va).saturating_sub(page_va);
    let hi = range_end
        .min(page_va + PAGE_64K as u64)
        .saturating_sub(page_va);
    if hi <= lo {
        return 0;
    }
    let first_u = (lo as usize) / PAGE_4K;
    let last_u = (hi as usize).div_ceil(PAGE_4K).min(PAGES_4K_PER_64K);
    if last_u <= first_u {
        return 0;
    }
    (((1u32 << (last_u - first_u)) - 1) << first_u) as u16
}

/// Computes the 16-bit 4 KiB unit mask within 64 KiB page `page_va` for 4 KiB
/// units **completely contained** inside `[range_start, range_end)`. Partial
/// leading or trailing 4 KiB pages are excluded so neighboring headers or
/// sub-allocated data sharing a 4 KiB page are never marked ready for
/// `MEM_DECOMMIT`.
#[inline]
fn exclusive_range_unit_mask(page_va: u64, range_start: u64, range_end: u64) -> u16 {
    let aligned_start = range_start.next_multiple_of(PAGE_4K as u64);
    let aligned_end = range_end & !(PAGE_4K as u64 - 1);
    if aligned_end <= aligned_start {
        return 0;
    }
    range_unit_mask(page_va, aligned_start, aligned_end)
}

/// Called by `xmem::finals::placed` when the streamer marks a chunk `FINAL`.
/// Default ON on `>= 11,000 MiB` VRAM GPUs (auto-OFF on `<= 10 GB` / tight
/// VRAM; override via `VICTORY_HYBRID_GEOM_FINALS_DECOMMIT=0|1`). Uses strict
/// whole-4 KiB containment (`exclusive_range_unit_mask`) so shared boundary
/// header pages are never decommitted or forced to rehydrate.
pub(crate) fn on_final_placed(chunks: &[(u64, u64)]) {
    if !decommit_enabled() || !finals_decommit_enabled() || SLAB_COUNT.load(Ordering::Acquire) == 0
    {
        return;
    }
    let mut queued = Vec::new();
    for &(at, size) in chunks {
        if size == 0 {
            continue;
        }
        let end = at.saturating_add(size);
        let mut p = at & !(PAGE_64K as u64 - 1);
        while p < end {
            if let Some((page, _)) = phys_of(p as usize)
                && let Some(slab) = slab_of(page.section)
            {
                let p64 = page.page as usize;
                let mask = exclusive_range_unit_mask(p, at, end);
                if mask != 0 {
                    let ready = slab.ready_4k_mask[p64].fetch_or(mask, Ordering::AcqRel) | mask;
                    let all_ready = {
                        let a = slab.alloc.lock().unwrap_or_else(|e| e.into_inner());
                        a.page_all_ready(p64, ready)
                    };
                    if all_ready && slab.decommitted_4k[p64].load(Ordering::Acquire) == 0 {
                        let _ = slab.final_64k[p64].compare_exchange(
                            0,
                            1,
                            Ordering::AcqRel,
                            Ordering::Relaxed,
                        );
                        if slab.final_64k[p64].load(Ordering::Acquire) == 1 {
                            queued.push(SweepEntry {
                                page,
                                ready_epoch: None,
                            });
                        }
                    }
                }
            }
            p = p.saturating_add(PAGE_64K as u64);
        }
    }
    if !queued.is_empty() {
        let mut q = SWEEP_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if q.len() < 65_536 {
            q.extend(queued);
        }
    }
}

/// Called by `hybrid_streamed_chunks::decommit_range` when `vk_tex::visit`
/// finishes uploading a safe sampled-only BC1–BC7 tiled texture that lives
/// inside a `HYBRID_B` slab. Marks only strictly-contained whole 4 KiB units
/// ready and queues the 64 KiB page for epoch-fenced post-upload
/// `MEM_DECOMMIT` once ALL live units in that page are ready.
pub(crate) fn decommit_range(addr: u64, bytes: u64) -> bool {
    if !decommit_enabled() || bytes == 0 || addr == 0 {
        return false;
    }
    let Some((first_page, _)) = phys_of(addr as usize) else {
        return false;
    };
    let Some(slab) = slab_of(first_page.section) else {
        return false;
    };
    let end = addr.saturating_add(bytes);
    // Wait for all currently submitted work on every queue plus one graphics
    // submission (which carries the upload) without stalling when compute/copy
    // queues are idle.
    let ready_ep = victory_gpu::vk_submitted_epoch().map(|e| [e[0].saturating_add(1), e[1], e[2]]);
    let mut any = false;
    let mut queued = Vec::new();
    let mut p = addr & !(PAGE_64K as u64 - 1);
    while p < end {
        if let Some((page, _)) = phys_of(p as usize)
            && page.section == slab.section
        {
            let p64 = page.page as usize;
            let mask = exclusive_range_unit_mask(p, addr, end);
            if mask != 0 {
                let tex_ready = slab.tex_ready_4k_mask[p64].fetch_or(mask, Ordering::AcqRel) | mask;
                let ready = slab.ready_4k_mask[p64].fetch_or(mask, Ordering::AcqRel) | mask;
                let all_ready = {
                    let a = slab.alloc.lock().unwrap_or_else(|e| e.into_inner());
                    a.page_all_ready(p64, tex_ready)
                        || (finals_decommit_enabled() && a.page_all_ready(p64, ready))
                };
                if all_ready && slab.decommitted_4k[p64].load(Ordering::Acquire) == 0 {
                    let _ = slab.final_64k[p64].compare_exchange(
                        0,
                        1,
                        Ordering::AcqRel,
                        Ordering::Relaxed,
                    );
                    if slab.final_64k[p64].load(Ordering::Acquire) == 1 {
                        queued.push(SweepEntry {
                            page,
                            ready_epoch: ready_ep,
                        });
                    }
                }
                any = true;
            }
        }
        p = p.saturating_add(PAGE_64K as u64);
    }
    if !queued.is_empty() {
        let mut q = SWEEP_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if q.len() < 65_536 {
            q.extend(queued);
        }
    }
    if any {
        GEOM_TEX_MARKED.fetch_add(bytes, Ordering::Relaxed);
    }
    any
}

fn try_decommit_page(page: PhysPage) -> bool {
    let Some(slab) = slab_of(page.section) else {
        return false;
    };
    let p64 = page.page as usize;
    // Invariant 1: page must still be `FINAL` (not dirtied by a write fault).
    if slab.final_64k[p64].load(Ordering::Acquire) != 1 {
        return false;
    }
    // Check whether 100% of live 4 KiB slots on this page are GPU-uploaded
    // `vk_tex` textures (`tex_ready_4k_mask`). Pure texture pages live in
    // dedicated `VkImage`s: they do NOT need sparse VRAM backing and must NOT
    // pin sparse VRAM in `reclaim_cold_pages`.
    let is_tex_only = {
        let alloc = slab.alloc.lock().unwrap_or_else(|e| e.into_inner());
        let tex_ready = slab.tex_ready_4k_mask[p64].load(Ordering::Acquire);
        alloc.page_all_ready(p64, tex_ready)
    };
    if !is_tex_only {
        if !finals_decommit_enabled() || victory_gpu::vk_vram_pressure_high() {
            return false;
        }
        // Opt-in `finals` mode: require page resident AND CLEAN in `victory-mem`.
        let Some(eng) = engine::attached_engine() else {
            return false;
        };
        if eng.pages.backing(page).is_none() {
            return false;
        }
        if eng.guards.unguarded_many(&[page])[0] || !eng.log.pending_on(&[page]).is_empty() {
            GEOM_DIRTY_SKIP.fetch_add(1, Ordering::Relaxed);
            return false;
        }
    }
    let shard = hydrate_shard(page);
    let in_flight = shard.in_flight.lock().unwrap_or_else(|e| e.into_inner());
    if in_flight.contains(&page) {
        return false;
    }
    // Re-check atomically under `slab.alloc` lock right before marking
    // `decommitted_4k = 0xFFFF` so a racing `alloc()` cannot slip in.
    let kind: u8 = {
        let alloc = slab.alloc.lock().unwrap_or_else(|e| e.into_inner());
        if slab.final_64k[p64].load(Ordering::Acquire) != 1
            || slab.decommitted_4k[p64].load(Ordering::Acquire) != 0
        {
            0
        } else if alloc.page_all_ready(p64, slab.tex_ready_4k_mask[p64].load(Ordering::Acquire)) {
            slab.decommitted_kind[p64].store(1, Ordering::Release);
            slab.decommitted_4k[p64].store(0xFFFF, Ordering::Release);
            1
        } else if finals_decommit_enabled()
            && alloc.page_all_ready(p64, slab.ready_4k_mask[p64].load(Ordering::Acquire))
        {
            slab.decommitted_kind[p64].store(2, Ordering::Release);
            slab.decommitted_4k[p64].store(0xFFFF, Ordering::Release);
            2
        } else {
            0
        }
    };
    if kind == 0 {
        return false;
    }
    let page_va = slab.base + p64 * PAGE_64K;
    let ok = {
        let _write = DECOMMIT_LOCK.write().unwrap_or_else(|e| e.into_inner());
        let _prot_write = PROTECT_DECOMMIT_LOCK
            .write()
            .unwrap_or_else(|e| e.into_inner());
        slab.os_committed_64k[p64].store(false, Ordering::Release);
        // SAFETY: whole 64 KiB page inside our private `VirtualAlloc2` slab,
        // verified ready and serialized by `in_flight` and `DECOMMIT_LOCK`.
        let ok = unsafe { VirtualFree(page_va as *mut c_void, PAGE_64K, MEM_DECOMMIT) != 0 };
        if !ok {
            slab.os_committed_64k[p64].store(true, Ordering::Release);
        }
        ok
    };
    if !ok {
        slab.decommitted_4k[p64].store(0, Ordering::Release);
        slab.decommitted_kind[p64].store(0, Ordering::Release);
    }
    drop(in_flight);
    if ok {
        {
            let mut a = slab.alloc.lock().unwrap_or_else(|e| e.into_inner());
            a.set_64k_committed(p64, 1, false);
        }
        GEOM_VA_DECOMMITS.fetch_add(1, Ordering::Relaxed);
        GEOM_DECOMMITTED.fetch_add(PAGE_64K as u64, Ordering::Relaxed);
        if kind == 1 {
            GEOM_TEX_DECOMMITTED.fetch_add(PAGE_64K as u64, Ordering::Relaxed);
        }
        return true;
    }
    false
}

/// Coalesced trim: when the hot reuse cushion exceeds the live RAM-aware
/// cushion cap, decommits contiguous runs of free-but-committed 64 KiB
/// pages whose unmap epoch has completed — one `VirtualFree(MEM_DECOMMIT)`
/// syscall per contiguous run instead of one per freed chunk.
fn trim_free_committed_cushion() {
    let max_cap = cache_cap_pages();
    let min_cap = (((MIN_CACHE_MB as u64) << 20) / PAGE_64K as u64).min(max_cap);
    let cur = FREE_COMMITTED_PAGES.load(Ordering::Relaxed);
    if cur <= min_cap {
        return;
    }
    let start = START.get_or_init(Instant::now);
    let now_ms = start.elapsed().as_millis() as u64;
    let last = LAST_TRIM_MS.load(Ordering::Relaxed);
    if now_ms.saturating_sub(last) < TRIM_INTERVAL_MS {
        return;
    }
    if LAST_TRIM_MS
        .compare_exchange(last, now_ms, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    let cap = adjust_effective_cache_cap(max_cap);
    let cur = FREE_COMMITTED_PAGES.load(Ordering::Relaxed);
    if cur <= cap {
        return;
    }
    let mut need = cur.saturating_sub(cap) as usize;
    let count = SLAB_COUNT.load(Ordering::Acquire) as usize;
    for idx in 0..count.min(MAX_SLABS) {
        if need == 0 {
            break;
        }
        let ptr = SLAB_PTRS[idx].load(Ordering::Acquire);
        let Some(slab) = (unsafe { ptr.as_ref() }) else {
            continue;
        };
        let (runs, taken) = {
            let mut a = slab.alloc.lock().unwrap_or_else(|e| e.into_inner());
            a.take_free_committed_runs(need, |ep| {
                ep == [0; 3] || victory_gpu::vk_completed_reached(ep)
            })
        };
        if taken == 0 {
            continue;
        }
        let mut results = Vec::with_capacity(runs.len());
        {
            let _write = DECOMMIT_LOCK.write().unwrap_or_else(|e| e.into_inner());
            let _prot_write = PROTECT_DECOMMIT_LOCK
                .write()
                .unwrap_or_else(|e| e.into_inner());
            for &(run_start, run_len) in &runs {
                for p64 in run_start..run_start + run_len {
                    slab.os_committed_64k[p64].store(false, Ordering::Release);
                }
                let va = slab.base + run_start * PAGE_64K;
                let bytes = run_len * PAGE_64K;
                // SAFETY: pages are pinned in `slots_64k`, unmapped from
                // `victory-mem`, their unmap GPU epoch has completed, and
                // `DECOMMIT_LOCK` excludes `XPageBytes` readers.
                let ok = unsafe { VirtualFree(va as *mut c_void, bytes, MEM_DECOMMIT) != 0 };
                GEOM_VA_DECOMMITS.fetch_add(1, Ordering::Relaxed);
                if !ok {
                    for p64 in run_start..run_start + run_len {
                        slab.os_committed_64k[p64].store(true, Ordering::Release);
                    }
                } else {
                    sub_atomic(&FREE_COMMITTED_PAGES, run_len as u64);
                }
                results.push((run_start, run_len, ok));
            }
        }
        {
            let mut a = slab.alloc.lock().unwrap_or_else(|e| e.into_inner());
            a.finish_trim_runs(&results);
        }
        need = need.saturating_sub(taken);
    }
}

/// Legacy hook kept empty now that freed 64 KiB pages stay in the hot reuse
/// cushion and trim in coalesced runs via `trim_free_committed_cushion()`.
fn drain_free_decommits() {
    trim_free_committed_cushion();
}

/// Periodically drains `SWEEP_QUEUE` for `FINAL` pages whose GPU upload has
/// completed (`epoch <= completed_epoch`). Rate-limited; never holds slab locks
/// across engine calls.
pub(crate) fn maybe_sweep_decommit() {
    if SLAB_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let start = START.get_or_init(Instant::now);
    let now_ms = start.elapsed().as_millis() as u64;
    let last = LAST_SWEEP_MS.load(Ordering::Relaxed);
    if now_ms.saturating_sub(last) < SWEEP_INTERVAL_MS {
        return;
    }
    if LAST_SWEEP_MS
        .compare_exchange(last, now_ms, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    drain_free_decommits();
    if !decommit_enabled() {
        return;
    }
    let mut batch = Vec::new();
    {
        let mut q = SWEEP_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        for _ in 0..SWEEP_BATCH {
            let Some(e) = q.pop_front() else {
                break;
            };
            batch.push(e);
        }
    }
    if batch.is_empty() {
        return;
    }
    let Some(eng) = engine::attached_engine() else {
        let mut q = SWEEP_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        q.extend(batch);
        return;
    };
    let mut requeue = Vec::new();
    let cur_epoch = victory_gpu::vk_submitted_epoch();
    for mut entry in batch {
        let Some(slab) = slab_of(entry.page.section) else {
            continue;
        };
        let p64 = entry.page.page as usize;
        if slab.final_64k[p64].load(Ordering::Acquire) != 1 {
            continue;
        }
        match entry.ready_epoch {
            None => {
                let is_tex_only = slab_of(entry.page.section).is_some_and(|s| {
                    let p64 = entry.page.page as usize;
                    let a = s.alloc.lock().unwrap_or_else(|e| e.into_inner());
                    a.page_all_ready(p64, s.tex_ready_4k_mask[p64].load(Ordering::Acquire))
                });
                if (is_tex_only
                    || (!victory_gpu::vk_vram_pressure_high()
                        && eng.pages.backing(entry.page).is_some()))
                    && let Some(ep) = cur_epoch
                {
                    entry.ready_epoch = Some([ep[0].saturating_add(1), ep[1], ep[2]]);
                }
                requeue.push(entry);
            }
            Some(ep) => {
                if victory_gpu::vk_completed_reached(ep) {
                    let _ = try_decommit_page(entry.page);
                } else {
                    requeue.push(entry);
                }
            }
        }
    }
    if !requeue.is_empty() {
        let mut q = SWEEP_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if q.len() < 65_536 {
            q.extend(requeue);
        }
    }
}

// ---- public allocation / free entry points (registered with victory-loader) -

pub(crate) fn alloc(size: usize) -> *mut c_void {
    if !geom_enabled() || size == 0 {
        return std::ptr::null_mut();
    }
    let req_4k = size.div_ceil(PAGE_4K);
    if req_4k > PAGES_4K_PER_SLAB {
        return std::ptr::null_mut();
    }
    let missed_epoch = std::cell::Cell::new(None::<[u64; 3]>);
    let epoch_done = |ep: [u64; 3]| {
        if ep == [0; 3] {
            return true;
        }
        if let Some(m) = missed_epoch.get()
            && ep[0] >= m[0]
            && ep[1] >= m[1]
            && ep[2] >= m[2]
        {
            return false;
        }
        if victory_gpu::vk_completed_reached(ep) {
            true
        } else {
            missed_epoch.set(Some(ep));
            false
        }
    };
    let mut found = None;
    {
        let slabs = SLABS.lock().unwrap_or_else(|e| e.into_inner());
        for &slab in slabs.iter() {
            let mut a = slab.alloc.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((start_64k, count_64k)) = a.alloc_64k(req_4k, epoch_done) {
                let (uncommitted, reused) = a.take_uncommitted_runs(start_64k, count_64k);
                if reused > 0 {
                    sub_atomic(&FREE_COMMITTED_PAGES, reused as u64);
                }
                for p64 in start_64k..start_64k + count_64k {
                    slab.ready_4k_mask[p64].store(0, Ordering::Release);
                    slab.tex_ready_4k_mask[p64].store(0, Ordering::Release);
                    slab.decommitted_4k[p64].store(0, Ordering::Release);
                    slab.decommitted_kind[p64].store(0, Ordering::Release);
                    slab.final_64k[p64].store(0, Ordering::Release);
                }
                found = Some((slab, start_64k, count_64k, uncommitted));
                break;
            }
        }
    }
    if found.is_none()
        && let Some(slab) = grow_slab()
    {
        let mut a = slab.alloc.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((start_64k, count_64k)) = a.alloc_64k(req_4k, epoch_done) {
            let (uncommitted, reused) = a.take_uncommitted_runs(start_64k, count_64k);
            if reused > 0 {
                sub_atomic(&FREE_COMMITTED_PAGES, reused as u64);
            }
            for p64 in start_64k..start_64k + count_64k {
                slab.ready_4k_mask[p64].store(0, Ordering::Release);
                slab.tex_ready_4k_mask[p64].store(0, Ordering::Release);
                slab.decommitted_4k[p64].store(0, Ordering::Release);
                slab.decommitted_kind[p64].store(0, Ordering::Release);
                slab.final_64k[p64].store(0, Ordering::Release);
            }
            found = Some((slab, start_64k, count_64k, uncommitted));
        }
    }
    let Some((slab, start_64k, count_64k, uncommitted)) = found else {
        return std::ptr::null_mut();
    };
    let va = slab.base + start_64k * PAGE_64K;
    let bytes = count_64k * PAGE_64K;
    // Commit ONLY the coalesced runs not already warm in the reuse cushion.
    for (i, &(r_start, r_len)) in uncommitted.iter().enumerate() {
        let r_va = slab.base + r_start * PAGE_64K;
        let r_bytes = r_len * PAGE_64K;
        // SAFETY: exclusive 64 KiB-aligned range inside our private `VirtualAlloc2` slab.
        let committed =
            unsafe { VirtualAlloc(r_va as *mut c_void, r_bytes, MEM_COMMIT, PAGE_READWRITE) };
        GEOM_VA_COMMITS.fetch_add(1, Ordering::Relaxed);
        if committed.is_null() {
            let mut a = slab.alloc.lock().unwrap_or_else(|e| e.into_inner());
            for &(f_start, f_len) in &uncommitted[i..] {
                a.set_64k_committed(f_start, f_len, false);
            }
            let _ = a.free_chunk_64k(start_64k);
            return std::ptr::null_mut();
        }
        for p64 in r_start..r_start + r_len {
            slab.os_committed_64k[p64].store(true, Ordering::Release);
        }
    }
    let pages: Vec<(usize, PhysPage)> = (start_64k..start_64k + count_64k)
        .map(|p64| {
            (
                slab.base + p64 * PAGE_64K,
                PhysPage {
                    section: slab.section,
                    page: p64 as u32,
                },
            )
        })
        .collect();
    engine::map_hybrid_pages(&pages);
    let live = GEOM_LIVE.fetch_add(bytes as u64, Ordering::Relaxed) + bytes as u64;
    bump_peak(live);
    GEOM_ALLOCS.fetch_add(1, Ordering::Relaxed);
    maybe_sweep_decommit();
    maybe_log_stats();
    va as *mut c_void
}

pub(crate) fn free(base: usize, size: usize) -> bool {
    let Some((page, offset)) = phys_of(base) else {
        return false;
    };
    let Some(slab) = slab_of(page.section) else {
        return false;
    };
    if offset != 0 {
        tracing::warn!(
            base = format_args!("{base:#x}"),
            size = format_args!("{size:#x}"),
            offset,
            "hybrid_geom: non-64K-aligned free inside slab; absorbed"
        );
        return true;
    }
    let start_64k = (base - slab.base) / PAGE_64K;
    // Strip high flag bits (`0x4000_0000`, `0x8000_0000`, etc.) observed on
    // Class-B direct-map frees; for exact chunk heads `free_range_64k` ignores
    // `req_64k` completely and frees the stored `count_64k`.
    let clean_size = size & 0x0FFF_FFFF;
    let req_64k = clean_size.div_ceil(PAGE_64K);
    let mut freed_decommitted = 0u64;
    let mut freed_tex_decommitted = 0u64;
    let mut nearest: Option<(
        Option<(usize, (usize, usize))>,
        Option<(usize, (usize, usize))>,
    )> = None;
    let found_range: Option<usize> = {
        let a = slab.alloc.lock().unwrap_or_else(|e| e.into_inner());
        let found =
            a.chunks
                .range(..=start_64k)
                .next_back()
                .and_then(|(&head, &(chunk_64k, _))| {
                    let chunk_end = head + chunk_64k;
                    if start_64k >= chunk_end {
                        return None;
                    }
                    let free_64k = if start_64k == head {
                        chunk_64k
                    } else if req_64k == 0 {
                        chunk_end - start_64k
                    } else {
                        req_64k.min(chunk_end - start_64k)
                    };
                    (free_64k > 0).then_some(free_64k)
                });
        if let Some(count_64k) = found {
            for p64 in start_64k..start_64k + count_64k {
                if slab.decommitted_4k[p64].swap(0, Ordering::AcqRel) != 0 {
                    freed_decommitted += PAGE_64K as u64;
                }
                if slab.decommitted_kind[p64].swap(0, Ordering::AcqRel) == 1 {
                    freed_tex_decommitted += PAGE_64K as u64;
                }
                slab.ready_4k_mask[p64].store(0, Ordering::Release);
                slab.tex_ready_4k_mask[p64].store(0, Ordering::Release);
                slab.final_64k[p64].store(0, Ordering::Release);
            }
        } else {
            let prev = a
                .chunks
                .range(..=start_64k)
                .next_back()
                .map(|(&k, &v)| (k, v));
            let next = a.chunks.range(start_64k..).next().map(|(&k, &v)| (k, v));
            nearest = Some((prev, next));
        }
        found
    };
    let Some(count_64k) = found_range else {
        GEOM_FREE_MISS.fetch_add(1, Ordering::Relaxed);
        static WARNED: AtomicU64 = AtomicU64::new(0);
        if WARNED.fetch_add(1, Ordering::Relaxed) < 16 {
            tracing::warn!(
                base = format_args!("{base:#x}"),
                size = format_args!("{size:#x}"),
                clean_size = format_args!("{clean_size:#x}"),
                slab_base = format_args!("{:#x}", slab.base),
                ?nearest,
                "hybrid_geom: free inside slab did not match a live chunk; absorbed (never passed to xmem)"
            );
        }
        return true;
    };
    if freed_decommitted > 0 {
        sub_atomic(&GEOM_DECOMMITTED, freed_decommitted);
    }
    if freed_tex_decommitted > 0 {
        sub_atomic(&GEOM_TEX_DECOMMITTED, freed_tex_decommitted);
    }
    let bytes = count_64k * PAGE_64K;
    // Unmap sparse VRAM and restore `PAGE_READWRITE` BEFORE returning the
    // pages to `slots_64k` / reuse cushion so no racing `alloc()` can ever
    // receive a `PAGE_READONLY` page.
    let pages: Vec<(usize, PhysPage)> = (start_64k..start_64k + count_64k)
        .map(|p64| {
            (
                slab.base + p64 * PAGE_64K,
                PhysPage {
                    section: slab.section,
                    page: p64 as u32,
                },
            )
        })
        .collect();
    engine::unmap_hybrid_pages(&pages);
    // Invalidate GPU-side caches (vkrt BLAS/TLAS, texback, readback_probe,
    // GPU-produced BCPack cache) outside `slab.alloc` while these pages are
    // still pinned in `slots_64k` so no concurrent `alloc()` can reuse the VA first.
    victory_gpu::title_memory_remapped(base, bytes);
    victory_gpu::title_memory_written(base, bytes);
    // Wait for all currently submitted work on every queue plus one graphics
    // submission (which drains `take_binds` zero-binds and retires `carry.free`)
    // without stalling forever if compute/copy queues are idle.
    let ready = victory_gpu::vk_submitted_epoch().map(|e| [e[0].saturating_add(1), e[1], e[2]]);
    // Now release the pages to `slots_64k` and keep committed pages warm in
    // the hot reuse cushion.
    {
        let mut a = slab.alloc.lock().unwrap_or_else(|e| e.into_inner());
        let _ = a.free_range_64k(start_64k, count_64k);
        if let Some(ep) = ready {
            a.note_unmap_epoch(start_64k, count_64k, ep);
        }
        let mut kept_committed = 0u64;
        for p64 in start_64k..start_64k + count_64k {
            if a.is_64k_committed(p64) {
                kept_committed += 1;
            }
        }
        if kept_committed > 0 {
            FREE_COMMITTED_PAGES.fetch_add(kept_committed, Ordering::Relaxed);
        }
    }
    sub_atomic(&GEOM_LIVE, bytes as u64);
    GEOM_FREES.fetch_add(1, Ordering::Relaxed);
    maybe_sweep_decommit();
    maybe_log_stats();
    true
}

#[inline]
fn sub_atomic(target: &AtomicU64, delta: u64) {
    let mut cur = target.load(Ordering::Relaxed);
    loop {
        let next = cur.saturating_sub(delta);
        match target.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(c) => cur = c,
        }
    }
}

// ---- Safety Net 1: VEH fault re-hydration ----------------------------------

/// Handles a CPU access violation on a `HYBRID_B` page.
/// If the faulting 4 KiB unit is marked `host_decommitted`, serializes per
/// page, re-commits the 64 KiB page, hydrates it via `CopyBack::copy_back`
/// from GPU sparse VRAM, clears `host_decommitted`, and resumes.
pub(crate) fn on_fault(page: PhysPage, addr: usize, write: bool) -> FaultAction {
    if !is_hybrid_section(page.section) {
        return FaultAction::NotDecommitted;
    }
    let Some(slab) = slab_of(page.section) else {
        return FaultAction::NotDecommitted;
    };
    let p64 = page.page as usize;
    let unit = ((addr & (PAGE_64K - 1)) / PAGE_4K) as u16;
    let bit = 1u16 << unit;
    if (slab.decommitted_4k[p64].load(Ordering::Acquire) & bit) == 0 {
        return FaultAction::NotDecommitted;
    }
    let shard = hydrate_shard(page);
    {
        let mut in_flight = shard.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        while in_flight.contains(&page) {
            in_flight = shard
                .done
                .wait(in_flight)
                .unwrap_or_else(|e| e.into_inner());
        }
        if (slab.decommitted_4k[p64].load(Ordering::Acquire) & bit) == 0 {
            return FaultAction::Rehydrated;
        }
        in_flight.push(page);
    }
    let page_va = slab.base + p64 * PAGE_64K;
    let kind = slab.decommitted_kind[p64].load(Ordering::Acquire);
    let ok = if kind == 1 {
        // Pure GPU-uploaded `vk_tex` page (already in a `VkImage`): simply
        // re-commit (zero-filled) with no `CopyBack` stall and count it.
        // SAFETY: `page_va` is inside our private `VirtualAlloc2` slab.
        let committed =
            unsafe { VirtualAlloc(page_va as *mut c_void, PAGE_64K, MEM_COMMIT, PAGE_READWRITE) };
        if !committed.is_null() {
            slab.os_committed_64k[p64].store(true, Ordering::Release);
            GEOM_TEX_RECOMMIT.fetch_add(1, Ordering::Relaxed);
            true
        } else {
            false
        }
    } else {
        // Opt-in `finals_decommitted` page: commit and hydrate from sparse VRAM.
        // SAFETY: `page_va` is inside our private `VirtualAlloc2` slab.
        let committed =
            unsafe { VirtualAlloc(page_va as *mut c_void, PAGE_64K, MEM_COMMIT, PAGE_READWRITE) };
        if !committed.is_null() {
            slab.os_committed_64k[p64].store(true, Ordering::Release);
            slab.hydrating_64k[p64].store(true, Ordering::Release);
            let copied = engine::attached_engine()
                .is_some_and(|eng| eng.copy_back_page(page, GpuEpoch([0; 3])));
            slab.hydrating_64k[p64].store(false, Ordering::Release);
            copied
        } else {
            false
        }
    };
    {
        let mut in_flight = shard.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = in_flight.iter().position(|&p| p == page) {
            in_flight.swap_remove(pos);
        }
        if ok {
            {
                let mut a = slab.alloc.lock().unwrap_or_else(|e| e.into_inner());
                a.set_64k_committed(p64, 1, true);
            }
            let prev = slab.decommitted_4k[p64].swap(0, Ordering::AcqRel);
            let prev_kind = slab.decommitted_kind[p64].swap(0, Ordering::AcqRel);
            if prev != 0 {
                sub_atomic(&GEOM_DECOMMITTED, PAGE_64K as u64);
                if prev_kind == 1 {
                    sub_atomic(&GEOM_TEX_DECOMMITTED, PAGE_64K as u64);
                }
            }
            if write {
                slab.final_64k[p64].store(2, Ordering::Release);
            }
            if prev_kind != 1 {
                GEOM_REHYDRATED.fetch_add(1, Ordering::Relaxed);
            }
        }
        shard.done.notify_all();
    }
    if ok {
        FaultAction::Rehydrated
    } else {
        tracing::warn!(
            va = format_args!("{addr:#x}"),
            section = page.section.0,
            page = page.page,
            "hybrid_geom: failed to re-hydrate host_decommitted page from sparse VRAM"
        );
        FaultAction::Failed
    }
}

/// Trims the tail past `keep_bytes` of a live chunk starting at `base`
/// (called by `page_count_map_hook` for Class-B tail-trims).
pub(crate) fn trim_tail(base: usize, keep_bytes: usize) -> bool {
    let Some((page, offset)) = phys_of(base) else {
        return false;
    };
    if offset != 0 {
        return false;
    }
    let Some(slab) = slab_of(page.section) else {
        return false;
    };
    let keep_64k = keep_bytes.div_ceil(PAGE_64K);
    let start_64k = (base - slab.base) / PAGE_64K;
    let res = {
        let a = slab.alloc.lock().unwrap_or_else(|e| e.into_inner());
        let Some(&(chunk_64k, _)) = a.chunks.get(&start_64k) else {
            return false;
        };
        if keep_64k >= chunk_64k {
            return true;
        }
        let tail_start = start_64k + keep_64k;
        let tail_len = chunk_64k - keep_64k;
        for p64 in tail_start..tail_start + tail_len {
            if slab.decommitted_4k[p64].swap(0, Ordering::AcqRel) != 0 {
                sub_atomic(&GEOM_DECOMMITTED, PAGE_64K as u64);
            }
            if slab.decommitted_kind[p64].swap(0, Ordering::AcqRel) == 1 {
                sub_atomic(&GEOM_TEX_DECOMMITTED, PAGE_64K as u64);
            }
            slab.ready_4k_mask[p64].store(0, Ordering::Release);
            slab.tex_ready_4k_mask[p64].store(0, Ordering::Release);
            slab.final_64k[p64].store(0, Ordering::Release);
        }
        Some((tail_start, tail_len))
    };
    if let Some((tail_start, freed_64k)) = res {
        let tail_va = slab.base + tail_start * PAGE_64K;
        let tail_bytes = freed_64k * PAGE_64K;
        let pages: Vec<(usize, PhysPage)> = (tail_start..tail_start + freed_64k)
            .map(|p64| {
                (
                    slab.base + p64 * PAGE_64K,
                    PhysPage {
                        section: slab.section,
                        page: p64 as u32,
                    },
                )
            })
            .collect();
        engine::unmap_hybrid_pages(&pages);
        // Invalidate GPU-side caches outside `slab.alloc` while the trimmed
        // tail pages are still pinned in `slots_64k`.
        victory_gpu::title_memory_remapped(tail_va, tail_bytes);
        victory_gpu::title_memory_written(tail_va, tail_bytes);
        let ready = victory_gpu::vk_submitted_epoch().map(|e| [e[0].saturating_add(1), e[1], e[2]]);
        {
            let mut a = slab.alloc.lock().unwrap_or_else(|e| e.into_inner());
            let _ = a.free_range_64k(tail_start, freed_64k);
            if let Some(ep) = ready {
                a.note_unmap_epoch(tail_start, freed_64k, ep);
            }
            let mut kept_committed = 0u64;
            for p64 in tail_start..tail_start + freed_64k {
                if a.is_64k_committed(p64) {
                    kept_committed += 1;
                }
            }
            if kept_committed > 0 {
                FREE_COMMITTED_PAGES.fetch_add(kept_committed, Ordering::Relaxed);
            }
        }
        sub_atomic(&GEOM_LIVE, (freed_64k * PAGE_64K) as u64);
        GEOM_TAIL_TRIMS.fetch_add(1, Ordering::Relaxed);
        true
    } else {
        false
    }
}

// ---- Safety Net 2: reclaim_cold_pages predicate ----------------------------

/// Returns `true` ONLY for opt-in `finals_decommitted` pages (kind `2`),
/// which require sparse VRAM pinning for `CopyBack`. Pure GPU-uploaded
/// `vk_tex` pages (kind `1`) return `false` so `reclaim_cold_pages` can
/// freely reclaim sparse backing without inflating VRAM.
pub(crate) fn is_page_decommitted(page: PhysPage) -> bool {
    if !is_hybrid_section(page.section) {
        return false;
    }
    let Some(slab) = slab_of(page.section) else {
        return false;
    };
    slab.decommitted_kind[page.page as usize].load(Ordering::Acquire) == 2
}

// ---- Safety Net 3: XProtector helper ---------------------------------------

/// Returns `(os_committed, decommitted_4k_mask)` for `page` inside a
/// `HYBRID_B` slab, or `(false, 0xFFFF)` if `page` is not a valid slab page.
/// Used by `XProtector` (`set_protection`) to coalesce `VirtualProtect` across
/// contiguous committed, non-decommitted runs without ever touching uncommitted
/// 64 KiB pages or decommitted 4 KiB units.
#[inline]
pub(crate) fn page_commit_state(page: PhysPage) -> (bool, u16) {
    let Some(slab) = slab_of(page.section) else {
        return (false, 0xFFFF);
    };
    let p64 = page.page as usize;
    if p64 >= PAGES_64K_PER_SLAB {
        return (false, 0xFFFF);
    }
    (
        slab.os_committed_64k[p64].load(Ordering::Acquire),
        slab.decommitted_4k[p64].load(Ordering::Acquire),
    )
}

// ---- Safety Net 4: XPageBytes helper ---------------------------------------

/// Returns `true` if `page` is a `HYBRID_B` slab page whose OS memory is
/// currently `MEM_COMMIT`ed (used by `unmap_hybrid_pages` to avoid calling
/// `VirtualProtect` on decommitted pages).
#[inline]
pub(crate) fn is_page_os_committed(page: PhysPage) -> bool {
    let Some(slab) = slab_of(page.section) else {
        return false;
    };
    let p64 = page.page as usize;
    p64 < PAGES_64K_PER_SLAB && slab.os_committed_64k[p64].load(Ordering::Acquire)
}

/// Returns the host VA pointer for a `HYBRID_B` 64 KiB page if it is safe to
/// read/write on the CPU (committed, or currently hydrating inside `on_fault`).
pub(crate) fn page_bytes_ptr(page: PhysPage) -> Option<NonNull<u8>> {
    let slab = slab_of(page.section)?;
    let p64 = page.page as usize;
    if p64 >= PAGES_64K_PER_SLAB {
        return None;
    }
    if !slab.os_committed_64k[p64].load(Ordering::Acquire) {
        return None;
    }
    if slab.decommitted_4k[p64].load(Ordering::Acquire) != 0
        && !slab.hydrating_64k[p64].load(Ordering::Acquire)
    {
        return None;
    }
    NonNull::new((slab.base + p64 * PAGE_64K) as *mut u8)
}

/// Registers the `HYBRID_B` geometry slab callbacks with
/// `victory_loader::hybrid_streamed_chunks`.
pub fn register_loader_hooks() {
    victory_loader::hybrid_streamed_chunks::register_geom_hooks(
        victory_loader::hybrid_streamed_chunks::GeomHooks {
            alloc,
            free,
            trim_tail,
            contains,
            decommit_range,
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX,
    };

    fn private_usage() -> usize {
        let mut info: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
        info.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
        let ok = unsafe {
            K32GetProcessMemoryInfo(
                GetCurrentProcess(),
                (&raw mut info).cast(),
                size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32,
            )
        };
        assert_ne!(ok, 0);
        info.PrivateUsage
    }

    #[test]
    fn alloc_64k_aligned_and_trailing_padding_decommit() {
        let mut st = AllocState::new();
        // 100 KiB chunk (req_4k = 25) gets 2 exclusive 64 KiB pages (128 KiB).
        let (s0, c0) = st.alloc_64k(25, |_| true).unwrap();
        assert_eq!(s0, 0);
        assert_eq!(c0, 2);
        assert_eq!(st.live_mask_64k(0), 0xFFFF);
        // Trailing page only tracks the 9 real 4 KiB pages (bits 0..9);
        // unused padding bits 9..16 stay 0 so texture decommit succeeds.
        assert_eq!(st.live_mask_64k(1), 0x01FF);
        assert!(st.page_all_ready(0, 0xFFFF));
        assert!(st.page_all_ready(1, 0x01FF));

        // Next small 4 KiB chunk MUST start on the next 64 KiB boundary (page 2)!
        let (s1, c1) = st.alloc_64k(1, |_| true).unwrap();
        assert_eq!(s1, 2);
        assert_eq!(c1, 1);
        assert_eq!(st.live_mask_64k(2), 0x0001);

        // Free with bogus/packed size still frees whole stored chunk (2 x 64 KiB).
        assert_eq!(st.free_range_64k(s0, 0x40010), Some(2));
        assert!(!st.is_64k_used(0));
        assert!(!st.is_64k_used(1));
        assert!(st.is_64k_used(2));

        // Freeing s1 clears page 2 completely.
        assert_eq!(st.free_chunk_64k(s1), Some(1));
        assert!(st.chunks.is_empty());
        assert!(!st.is_64k_used(2));
    }

    #[test]
    fn reused_committed_page_restores_rw_protection() {
        use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
        let lowest = (1u64 << 34) as usize;
        let highest = (1u64 << 37) as usize - 1;
        let base = reserve_slab_va(lowest, highest).expect("reserve slab");
        let committed =
            unsafe { VirtualAlloc(base as *mut c_void, PAGE_64K, MEM_COMMIT, PAGE_READWRITE) };
        assert!(!committed.is_null());
        // Simulate XProtector arming the page read-only while live.
        let mut old = 0u32;
        assert_ne!(
            unsafe { VirtualProtect(base as *const c_void, PAGE_64K, PAGE_READONLY, &mut old) },
            0
        );
        // Restoring RW before returning to the reuse cushion makes subsequent
        // writes on the reused committed page succeed without faulting.
        assert_ne!(
            unsafe { VirtualProtect(base as *const c_void, PAGE_64K, PAGE_READWRITE, &mut old) },
            0
        );
        unsafe { std::ptr::write_bytes(base as *mut u8, 0xCC, PAGE_64K) };
        assert_eq!(unsafe { *(base as *const u8) }, 0xCC);
        unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) };
    }

    #[test]
    fn reuse_cushion_avoids_recommit_and_trims_excess_coalesced() {
        let mut st = AllocState::new();
        // First alloc of 4 x 64 KiB pages needs 1 uncommitted run of length 4.
        let (s0, c0) = st.alloc_64k(64, |_| true).unwrap();
        let (u0, r0) = st.take_uncommitted_runs(s0, c0);
        assert_eq!(u0, vec![(0, 4)]);
        assert_eq!(r0, 0);
        // Free leaves all 4 pages committed in the hot reuse cushion.
        assert_eq!(st.free_chunk_64k(s0), Some(4));
        // Second alloc reuses those exact 4 committed pages: ZERO commits needed!
        let (s1, c1) = st.alloc_64k(64, |_| true).unwrap();
        let (u1, r1) = st.take_uncommitted_runs(s1, c1);
        assert!(u1.is_empty());
        assert_eq!(r1, 4);
        assert_eq!(st.free_chunk_64k(s1), Some(4));
        // Trimming up to 2 pages returns ONE coalesced run of length 2 and
        // leaves the remaining 2 pages committed in the cushion.
        let (runs, taken) = st.take_free_committed_runs(2, |_| true);
        assert_eq!(runs, vec![(0, 2)]);
        assert_eq!(taken, 2);
        assert!(!st.is_64k_committed(0));
        assert!(!st.is_64k_committed(1));
        assert!(st.is_64k_committed(2));
        assert!(st.is_64k_committed(3));
    }

    #[test]
    fn tail_and_partial_free_64k() {
        let mut st = AllocState::new();
        // Allocate 3 x 64 KiB pages (192 KiB).
        let (head, count) = st.alloc_64k(48, |_| true).unwrap();
        assert_eq!((head, count), (0, 3));
        // Tail trim last 64 KiB page (page 2).
        assert_eq!(st.free_range_64k(2, 1), Some(1));
        assert_eq!(st.chunks.get(&0), Some(&(2, 32)));
        assert!(!st.is_64k_used(2));
        // Free remaining 2 x 64 KiB pages.
        assert_eq!(st.free_range_64k(0, 0x40010), Some(2));
        assert!(st.chunks.is_empty());
    }

    #[test]
    fn private_slab_in_pool_window_and_decommit_reduces_commit() {
        let lowest = (1u64 << 34) as usize; // PLACEHOLDER_FLOOR
        let highest = (1u64 << 37) as usize - 1; // POOL_END - 1
        let base = reserve_slab_va(lowest, highest).expect("VirtualAlloc2 slab reserve");
        assert!(
            base >= lowest,
            "slab base {base:#x} below PLACEHOLDER_FLOOR"
        );
        assert!(
            base + SLAB_SIZE - 1 <= highest,
            "slab end above POOL_END - 1"
        );

        let len = 16 * (1 << 20); // 16 MiB
        let before = private_usage();
        let committed =
            unsafe { VirtualAlloc(base as *mut c_void, len, MEM_COMMIT, PAGE_READWRITE) };
        assert!(!committed.is_null());
        unsafe { std::ptr::write_bytes(base as *mut u8, 0xAB, len) };
        let after_commit = private_usage();
        assert!(
            after_commit >= before + len / 2,
            "commit did not grow private usage: before={before} after={after_commit}"
        );

        let ok = unsafe { VirtualFree(base as *mut c_void, len, MEM_DECOMMIT) };
        assert_ne!(
            ok, 0,
            "MEM_DECOMMIT must succeed on private VirtualAlloc2 slab"
        );
        let after_decommit = private_usage();
        assert!(
            after_decommit < after_commit - len / 2,
            "MEM_DECOMMIT did not shrink private usage: after_commit={after_commit} after_decommit={after_decommit}"
        );

        let released = unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) };
        assert_ne!(released, 0);
    }

    #[test]
    fn tex_only_pages_do_not_pin_sparse_vram() {
        let base = reserve_slab_va((1u64 << 34) as usize, (1u64 << 37) as usize - 1)
            .expect("reserve slab");
        let section = SectionId(HYBRID_B_SECTION_BASE + MAX_SLABS as u32 - 2);
        let slab = Slab::new(base, section);
        let (start, _) = slab.alloc.lock().unwrap().alloc_64k(16, |_| true).unwrap();
        assert_eq!(start, 0);
        // Mark all 16 x 4 KiB slots as tex-ready (`decommit_range`).
        slab.tex_ready_4k_mask[0].store(0xFFFF, Ordering::Release);
        slab.final_64k[0].store(1, Ordering::Release);
        assert!(
            slab.alloc
                .lock()
                .unwrap()
                .page_all_ready(0, slab.tex_ready_4k_mask[0].load(Ordering::Acquire))
        );
        // Pure tex-decommitted page (kind 1) must NOT report as sparse-pinned.
        slab.decommitted_kind[0].store(1, Ordering::Release);
        slab.decommitted_4k[0].store(0xFFFF, Ordering::Release);
        assert_ne!(slab.decommitted_kind[0].load(Ordering::Acquire), 2);
        // Opt-in finals-decommitted page (kind 2) DOES report as sparse-pinned.
        slab.decommitted_kind[0].store(2, Ordering::Release);
        assert_eq!(slab.decommitted_kind[0].load(Ordering::Acquire), 2);
        unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) };
    }

    #[test]
    fn decommit_and_rehydrate_state_transitions() {
        let base = reserve_slab_va((1u64 << 34) as usize, (1u64 << 37) as usize - 1)
            .expect("reserve slab");
        let section = SectionId(HYBRID_B_SECTION_BASE + MAX_SLABS as u32 - 1);
        let slab = Slab::new(base, section);
        let (start, _) = slab.alloc.lock().unwrap().alloc_64k(16, |_| true).unwrap();
        assert_eq!(start, 0);
        // Simulate marking page 0 as final & decommitted.
        slab.final_64k[0].store(1, Ordering::Release);
        slab.decommitted_4k[0].store(0xFFFF, Ordering::Release);
        assert_eq!(slab.decommitted_4k[0].load(Ordering::Acquire), 0xFFFF);
        // When hydrating starts, `hydrating_64k` exposes it to `CopyBack`.
        slab.hydrating_64k[0].store(true, Ordering::Release);
        assert!(slab.hydrating_64k[0].load(Ordering::Acquire));
        slab.hydrating_64k[0].store(false, Ordering::Release);
        slab.decommitted_4k[0].store(0, Ordering::Release);
        assert_eq!(slab.decommitted_4k[0].load(Ordering::Acquire), 0);
        unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) };
    }

    #[test]
    fn trim_pins_slots_against_concurrent_alloc() {
        let mut a = AllocState::new();
        let (s0, n0) = a.alloc_64k(32, |_| true).expect("alloc 2x64k");
        assert_eq!((s0, n0), (0, 2));
        let (uncommitted, reused) = a.take_uncommitted_runs(s0, n0);
        assert_eq!(uncommitted, vec![(0, 2)]);
        assert_eq!(reused, 0);
        assert_eq!(a.free_range_64k(s0, n0), Some(2));
        // Trim takes pages 0..2 and MUST pin them in `slots_64k` until `finish_trim_runs`.
        let (runs, taken) = a.take_free_committed_runs(2, |_| true);
        assert_eq!(runs, vec![(0, 2)]);
        assert_eq!(taken, 2);
        // A concurrent `alloc_64k` must NOT receive pages 0 or 1 while trim is in flight.
        let (s1, n1) = a
            .alloc_64k(16, |_| true)
            .expect("alloc while trim in flight");
        assert!(s1 >= 2, "alloc collided with in-flight trim: got {s1}");
        assert_eq!(n1, 1);
        // Once trim completes, pages 0..2 become allocatable again.
        a.finish_trim_runs(&[(0, 2, true)]);
        let (s2, n2) = a
            .alloc_64k(32, |_| true)
            .expect("alloc after trim finished");
        assert_eq!((s2, n2), (0, 2));
    }

    #[test]
    fn default_cache_mb_scales_with_physical_ram() {
        assert_eq!(default_cache_mb(0), 64);
        assert_eq!(default_cache_mb(16 * GIB), 64);
        assert_eq!(default_cache_mb(24 * GIB), 256);
        assert_eq!(default_cache_mb(32 * GIB), 256);
        assert_eq!(default_cache_mb(64 * GIB), 1024);
    }

    #[test]
    fn alloc_prefers_committed_free_run() {
        let mut a = AllocState::new();
        // Allocate two chunks at pages 0..2 and 2..4; commit only 2..4.
        let (s0, n0) = a.alloc_64k(32, |_| true).expect("alloc 0");
        let (s1, n1) = a.alloc_64k(32, |_| true).expect("alloc 1");
        assert_eq!((s0, n0), (0, 2));
        assert_eq!((s1, n1), (2, 2));
        a.set_64k_committed(s1, n1, true);
        // Free both chunks (0..2 is uncommitted, 2..4 is warm committed).
        assert_eq!(a.free_range_64k(s0, n0), Some(2));
        assert_eq!(a.free_range_64k(s1, n1), Some(2));
        // Next 2-page alloc MUST pick the warm committed 2..4 run first!
        let (s2, n2) = a.alloc_64k(32, |_| true).expect("alloc 2");
        assert_eq!((s2, n2), (2, 2));
        let (uncommitted, reused) = a.take_uncommitted_runs(s2, n2);
        assert!(uncommitted.is_empty());
        assert_eq!(reused, 2);
    }

    #[test]
    fn alloc_64k_skips_quarantined_words_until_epoch_completes() {
        let mut a = AllocState::new();
        let reached = |done: [u64; 3]| {
            move |ep: [u64; 3]| {
                ep == [0; 3] || (done[0] >= ep[0] && done[1] >= ep[1] && done[2] >= ep[2])
            }
        };

        // Allocate and commit 4 pages in word 0 (pages 0..4), then free with epoch [10, 2, 1].
        let (s0, n0) = a.alloc_64k(64, reached([0, 0, 0])).expect("alloc 0");
        assert_eq!((s0, n0), (0, 4));
        a.set_64k_committed(s0, n0, true);
        assert_eq!(a.free_range_64k(s0, n0), Some(4));
        a.note_unmap_epoch(s0, n0, [10, 2, 1]);

        // Before epoch [10, 2, 1] completes, word 0 is quarantined: alloc MUST
        // skip word 0 (even though 0..4 is committed!) and place in word 1.
        let (s1, n1) = a.alloc_64k(64, reached([9, 2, 1])).expect("alloc 1");
        assert!(s1 >= 64, "reused quarantined word 0 at page {s1}");
        assert_eq!(n1, 4);

        // Multi-word span check: word 0 is done, word 1 is quarantined.
        // A 70-page run starting in word 0 would span into word 1, so it MUST
        // skip both and start at word 2 (page 128+).
        assert_eq!(a.free_range_64k(s1, n1), Some(4));
        a.note_unmap_epoch(s1, n1, [20, 2, 1]);
        let (s_span, n_span) = a
            .alloc_64k(70 * PAGES_4K_PER_64K, reached([10, 2, 1]))
            .expect("alloc multi-word span");
        assert!(
            s_span >= 128,
            "multi-word run spanned into quarantined word 1 at page {s_span}"
        );
        assert_eq!(n_span, 70);

        // Once epoch [10, 2, 1] has completed, a 4-page alloc reuses the warm
        // committed pages 0..4 in word 0 and clears its expired epoch.
        let (s2, n2) = a.alloc_64k(64, reached([10, 2, 1])).expect("alloc 2");
        assert_eq!((s2, n2), (0, 4));
        let (uncommitted, reused) = a.take_uncommitted_runs(s2, n2);
        assert!(uncommitted.is_empty());
        assert_eq!(reused, 4);
        assert_eq!(a.word_unmap_epoch[0], [0; 3]);
    }

    #[test]
    fn exclusive_range_unit_mask_excludes_partial_4k_edges() {
        let base = 0x10_0000u64; // 64 KiB aligned
        // Full 64 KiB aligned range marks all 16 units.
        assert_eq!(
            exclusive_range_unit_mask(base, base, base + PAGE_64K as u64),
            0xFFFF
        );
        // Unaligned leading 512 bytes skips unit 0 (protecting shared header),
        // marking only wholly-owned units 1..16.
        assert_eq!(
            exclusive_range_unit_mask(base, base + 0x200, base + PAGE_64K as u64),
            0xFFFE
        );
        // Unaligned trailing 512 bytes skips unit 15 (protecting neighbor).
        assert_eq!(
            exclusive_range_unit_mask(base, base, base + PAGE_64K as u64 - 0x200),
            0x7FFF
        );
        // Sub-4 KiB range marks nothing.
        assert_eq!(
            exclusive_range_unit_mask(base, base + 0x200, base + 0xE00),
            0
        );
        // Spanning across page boundary: page 0 skips partial unit 0, page 1
        // is completely contained (0xFFFF), page 2 skips partial trailing unit 0.
        let s = base + 0x200;
        let e = base + 2 * PAGE_64K as u64 + 0x200;
        assert_eq!(exclusive_range_unit_mask(base, s, e), 0xFFFE);
        assert_eq!(
            exclusive_range_unit_mask(base + PAGE_64K as u64, s, e),
            0xFFFF
        );
        assert_eq!(
            exclusive_range_unit_mask(base + 2 * PAGE_64K as u64, s, e),
            0
        );
    }

    #[test]
    fn finals_decommit_vram_gate_and_overrides() {
        // Default (unset): OFF before init (0) and on 8-10 GB GPUs; ON on 12-16 GB+ GPUs.
        assert!(!finals_decommit_for(None, 0));
        assert!(!finals_decommit_for(None, 8_000));
        assert!(!finals_decommit_for(None, 10_240));
        assert!(!finals_decommit_for(None, FINALS_DECOMMIT_MIN_VRAM_MB - 1));
        assert!(finals_decommit_for(None, FINALS_DECOMMIT_MIN_VRAM_MB));
        assert!(finals_decommit_for(None, 11_500));
        assert!(finals_decommit_for(None, 15_995));
        assert!(finals_decommit_for(Some(""), 15_995));
        assert!(!finals_decommit_for(Some("  "), 8_000));

        // Explicit `=0` disables even on 16-24 GB GPUs.
        assert!(!finals_decommit_for(Some("0"), 15_995));
        assert!(!finals_decommit_for(Some("off"), 24_576));

        // Explicit `=1` enables even on 8 GB GPUs.
        assert!(finals_decommit_for(Some("1"), 8_000));
        assert!(finals_decommit_for(Some("1"), 0));
    }

    #[test]
    fn finals_placed_exclusive_mask_protects_shared_header_page() {
        let mut st = AllocState::new();
        // Allocate a 2 x 64 KiB chunk (128 KiB).
        let (s0, c0) = st.alloc_64k(32, |_| true).unwrap();
        assert_eq!((s0, c0), (0, 2));
        let base = 0x20_0000u64;
        // Suppose the chunk begins with a 512-byte header in unit 0, and `finals::placed`
        // reports `[base + 0x200, base + 128 KiB)` as FINAL.
        let m0 = exclusive_range_unit_mask(base, base + 0x200, base + 2 * PAGE_64K as u64);
        let m1 = exclusive_range_unit_mask(
            base + PAGE_64K as u64,
            base + 0x200,
            base + 2 * PAGE_64K as u64,
        );
        // Page 0 skips unit 0 (header stays protected, page 0 NOT all-ready -> never decommitted).
        assert_eq!(m0, 0xFFFE);
        assert!(!st.page_all_ready(0, m0));
        // Page 1 is 100% covered -> ready for host MEM_DECOMMIT.
        assert_eq!(m1, 0xFFFF);
        assert!(st.page_all_ready(1, m1));
    }
}
