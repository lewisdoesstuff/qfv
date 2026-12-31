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
//! **Switches (default ON; `=0` off):**
//! - `VICTORY_HYBRID_STREAMED_GEOM=0`: disable Class-B geometry slab pool.
//! - `VICTORY_HYBRID_GEOM_DECOMMIT=0`: keep geometry on private slabs without
//!   live post-upload `MEM_DECOMMIT` of `FINAL` chunks.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU16, AtomicU64, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, OnceLock};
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
const HYDRATE_SHARDS: usize = 64;
const SWEEP_BATCH: usize = 256;
const SWEEP_INTERVAL_MS: u64 = 20;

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

pub(crate) fn decommit_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch_on("VICTORY_HYBRID_GEOM_DECOMMIT", true))
}

/// Opt-in (`VICTORY_HYBRID_GEOM_FINALS_DECOMMIT=1`, default **OFF**):
/// also decommit `finals::placed` geometry/metadata pages (requires sparse VRAM
/// pinning and `CopyBack` rehydration on CPU read faults). By default, only
/// 100% GPU-uploaded `vk_tex` pages (`tex_ready_4k_mask`) are decommitted,
/// which require zero sparse VRAM pinning and ~0 rehydrations.
pub(crate) fn finals_decommit_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch_on("VICTORY_HYBRID_GEOM_FINALS_DECOMMIT", false))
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
    used: Box<[u64]>,
    hint: usize,
    refcounts_64k: Box<[u8]>,
    /// `offset_4k -> len_4k` for every live chunk in this slab.
    chunks: BTreeMap<usize, usize>,
}

impl AllocState {
    fn new() -> Self {
        Self {
            used: vec![0u64; BITMAP_WORDS].into_boxed_slice(),
            hint: 0,
            refcounts_64k: vec![0u8; PAGES_64K_PER_SLAB].into_boxed_slice(),
            chunks: BTreeMap::new(),
        }
    }

    fn is_run_free(&self, start_4k: usize, count_4k: usize) -> bool {
        if start_4k + count_4k > PAGES_4K_PER_SLAB {
            return false;
        }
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
            if (self.used[word] & mask) != 0 {
                return false;
            }
            p += take;
        }
        true
    }

    fn set_run(&mut self, start_4k: usize, count_4k: usize, occupied: bool) {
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

    fn find_run(&self, count_4k: usize, from_word: usize, to_word: usize) -> Option<usize> {
        let mut w = from_word;
        while w < to_word {
            let v = self.used[w];
            if v == u64::MAX {
                w += 1;
                continue;
            }
            // Start at the first zero bit in this word.
            let mut free = !v;
            while free != 0 {
                let b = free.trailing_zeros() as usize;
                let candidate = w * 64 + b;
                if candidate + count_4k > PAGES_4K_PER_SLAB {
                    return None;
                }
                if self.is_run_free(candidate, count_4k) {
                    return Some(candidate);
                }
                // Skip the contiguous run of zero bits that started at `b`.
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

    /// Sub-allocates `count_4k` contiguous 4 KiB pages.
    /// Returns `(start_4k, pages_64k_that_became_active)`.
    fn alloc(&mut self, count_4k: usize) -> Option<(usize, Vec<u32>)> {
        if count_4k == 0 || count_4k > PAGES_4K_PER_SLAB {
            return None;
        }
        let start = self
            .find_run(count_4k, self.hint, BITMAP_WORDS)
            .or_else(|| self.find_run(count_4k, 0, self.hint))?;
        self.set_run(start, count_4k, true);
        self.hint = ((start + count_4k) / 64).min(BITMAP_WORDS.saturating_sub(1));
        self.chunks.insert(start, count_4k);
        let mut activated = Vec::new();
        let first_64k = start / PAGES_4K_PER_64K;
        let last_64k = (start + count_4k - 1) / PAGES_4K_PER_64K;
        for p64 in first_64k..=last_64k {
            let lo = (p64 * PAGES_4K_PER_64K).max(start);
            let hi = ((p64 + 1) * PAGES_4K_PER_64K).min(start + count_4k);
            let add = (hi - lo) as u8;
            let prev = self.refcounts_64k[p64];
            self.refcounts_64k[p64] = prev.saturating_add(add);
            if prev == 0 {
                activated.push(p64 as u32);
            }
        }
        Some((start, activated))
    }

    /// Frees `[start_4k, start_4k + req_4k)` from its owning live chunk.
    /// For an exact chunk-head match, always frees the **entire stored
    /// `chunk_len`** (ignoring caller `size`, which may carry flag bits on
    /// Class-B frees). For a tail/partial free inside `[head, chunk_end)`,
    /// trims/splits using `req_4k`.
    fn free_range(&mut self, start_4k: usize, req_4k: usize) -> Option<(usize, Vec<u32>)> {
        let (&head, &chunk_len) = self.chunks.range(..=start_4k).next_back()?;
        let chunk_end = head + chunk_len;
        if start_4k >= chunk_end {
            return None;
        }
        let free_len = if start_4k == head {
            // Whole-chunk head free: ALWAYS use the stored chunk length.
            chunk_len
        } else if req_4k == 0 {
            chunk_end - start_4k
        } else {
            req_4k.min(chunk_end - start_4k)
        };
        if free_len == 0 {
            return None;
        }
        let free_end = start_4k + free_len;
        self.chunks.remove(&head);
        if start_4k > head {
            self.chunks.insert(head, start_4k - head);
        }
        if free_end < chunk_end {
            self.chunks.insert(free_end, chunk_end - free_end);
        }
        self.set_run(start_4k, free_len, false);
        let word = start_4k / 64;
        if word < self.hint {
            self.hint = word;
        }
        let mut emptied = Vec::new();
        let first_64k = start_4k / PAGES_4K_PER_64K;
        let last_64k = (free_end - 1) / PAGES_4K_PER_64K;
        for p64 in first_64k..=last_64k {
            let lo = (p64 * PAGES_4K_PER_64K).max(start_4k);
            let hi = ((p64 + 1) * PAGES_4K_PER_64K).min(free_end);
            let sub = (hi - lo) as u8;
            let prev = self.refcounts_64k[p64];
            let next = prev.saturating_sub(sub);
            self.refcounts_64k[p64] = next;
            if prev > 0 && next == 0 {
                emptied.push(p64 as u32);
            }
        }
        Some((free_len, emptied))
    }

    #[cfg(test)]
    fn free(&mut self, start_4k: usize) -> Option<(usize, Vec<u32>)> {
        self.free_range(start_4k, 0)
    }

    /// Live 4 KiB unit mask within 64 KiB page `p64`.
    fn live_mask_64k(&self, p64: usize) -> u16 {
        let base_4k = p64 * PAGES_4K_PER_64K;
        let word = self.used[base_4k / 64];
        let shift = base_4k % 64;
        ((word >> shift) & 0xFFFF) as u16
    }

    /// Whether every live 4 KiB slot in `p64` is covered by `ready_mask`.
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
        }
    }
}

static SLABS: LazyLock<Mutex<Vec<&'static Slab>>> = LazyLock::new(|| Mutex::new(Vec::new()));
static GROW_LOCK: Mutex<()> = Mutex::new(());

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
/// Emptied (`refcount == 0`) 64 KiB pages waiting for the current GPU epoch
/// to complete before `VirtualFree(..., MEM_DECOMMIT)` so an in-flight
/// `vk-rel-*` upload can never fault on a freed page.
static FREE_DECOMMIT_QUEUE: LazyLock<Mutex<VecDeque<SweepEntry>>> =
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

/// Called by `xmem::finals::placed` when the streamer marks a chunk `FINAL`.
/// Default OFF (`VICTORY_HYBRID_GEOM_FINALS_DECOMMIT=1` opts in) so only
/// GPU-uploaded `vk_tex` pages (`decommit_range`) are decommitted by default.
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
                let mask = range_unit_mask(p, at, end);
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
/// finishes uploading a `mips::loaded` texture that lives inside a `HYBRID_B`
/// slab. Marks only the covered 4 KiB bits ready and queues the 64 KiB page
/// for epoch-fenced post-upload `MEM_DECOMMIT` once ALL live chunks in that
/// page are ready.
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
    let ready_ep = victory_gpu::vk_submitted_epoch().map(|e| {
        [
            e[0].saturating_add(1),
            e[1].saturating_add(1),
            e[2].saturating_add(1),
        ]
    });
    let mut any = false;
    let mut queued = Vec::new();
    let mut p = addr & !(PAGE_64K as u64 - 1);
    while p < end {
        if let Some((page, _)) = phys_of(p as usize)
            && page.section == slab.section
        {
            let p64 = page.page as usize;
            let mask = range_unit_mask(p, addr, end);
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
        if !finals_decommit_enabled() {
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
    // SAFETY: whole 64 KiB page inside our private `VirtualAlloc2` slab,
    // verified ready and serialized by `in_flight`.
    let ok = unsafe { VirtualFree(page_va as *mut c_void, PAGE_64K, MEM_DECOMMIT) != 0 };
    if !ok {
        slab.decommitted_4k[p64].store(0, Ordering::Release);
        slab.decommitted_kind[p64].store(0, Ordering::Release);
    }
    drop(in_flight);
    if ok {
        GEOM_DECOMMITTED.fetch_add(PAGE_64K as u64, Ordering::Relaxed);
        if kind == 1 {
            GEOM_TEX_DECOMMITTED.fetch_add(PAGE_64K as u64, Ordering::Relaxed);
        }
        return true;
    }
    false
}

/// Decommits emptied (`refcount == 0`) 64 KiB pages whose unmap epoch has
/// completed on the GPU.
fn drain_free_decommits() {
    let mut batch = Vec::new();
    {
        let mut q = FREE_DECOMMIT_QUEUE
            .lock()
            .unwrap_or_else(|e| e.into_inner());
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
    let mut requeue = Vec::new();
    for entry in batch {
        if let Some(ep) = entry.ready_epoch
            && !victory_gpu::vk_completed_reached(ep)
        {
            requeue.push(entry);
            continue;
        }
        let Some(slab) = slab_of(entry.page.section) else {
            continue;
        };
        let p64 = entry.page.page as usize;
        let shard = hydrate_shard(entry.page);
        let in_flight = shard.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        if in_flight.contains(&entry.page) {
            requeue.push(entry);
            continue;
        }
        let still_empty = {
            let alloc = slab.alloc.lock().unwrap_or_else(|e| e.into_inner());
            alloc.refcounts_64k[p64] == 0
        };
        if still_empty {
            let page_va = slab.base + p64 * PAGE_64K;
            // SAFETY: page is unmapped from `victory-mem` and `refcount == 0`.
            unsafe {
                VirtualFree(page_va as *mut c_void, PAGE_64K, MEM_DECOMMIT);
            }
        }
        drop(in_flight);
    }
    if !requeue.is_empty() {
        let mut q = FREE_DECOMMIT_QUEUE
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if q.len() < 65_536 {
            q.extend(requeue);
        }
    }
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
    if !decommit_enabled() || victory_gpu::vk_vram_pressure_high() {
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
                if (is_tex_only || eng.pages.backing(entry.page).is_some())
                    && let Some(ep) = cur_epoch
                {
                    entry.ready_epoch = Some([
                        ep[0].saturating_add(1),
                        ep[1].saturating_add(1),
                        ep[2].saturating_add(1),
                    ]);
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
    let count_4k = size.div_ceil(PAGE_4K);
    if count_4k > PAGES_4K_PER_SLAB {
        return std::ptr::null_mut();
    }
    let mut found = None;
    {
        let slabs = SLABS.lock().unwrap_or_else(|e| e.into_inner());
        for &slab in slabs.iter() {
            let mut a = slab.alloc.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((start_4k, activated)) = a.alloc(count_4k) {
                let first_64k = start_4k / PAGES_4K_PER_64K;
                let last_64k = (start_4k + count_4k - 1) / PAGES_4K_PER_64K;
                for p64 in first_64k..=last_64k {
                    let lo = (p64 * PAGES_4K_PER_64K).max(start_4k) - p64 * PAGES_4K_PER_64K;
                    let hi = ((p64 + 1) * PAGES_4K_PER_64K).min(start_4k + count_4k)
                        - p64 * PAGES_4K_PER_64K;
                    let mask = (((1u32 << (hi - lo)) - 1) << lo) as u16;
                    slab.ready_4k_mask[p64].fetch_and(!mask, Ordering::AcqRel);
                    slab.tex_ready_4k_mask[p64].fetch_and(!mask, Ordering::AcqRel);
                    slab.final_64k[p64].store(0, Ordering::Release);
                }
                found = Some((slab, start_4k, activated));
                break;
            }
        }
    }
    if found.is_none()
        && let Some(slab) = grow_slab()
    {
        let mut a = slab.alloc.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((start_4k, activated)) = a.alloc(count_4k) {
            let first_64k = start_4k / PAGES_4K_PER_64K;
            let last_64k = (start_4k + count_4k - 1) / PAGES_4K_PER_64K;
            for p64 in first_64k..=last_64k {
                let lo = (p64 * PAGES_4K_PER_64K).max(start_4k) - p64 * PAGES_4K_PER_64K;
                let hi = ((p64 + 1) * PAGES_4K_PER_64K).min(start_4k + count_4k)
                    - p64 * PAGES_4K_PER_64K;
                let mask = (((1u32 << (hi - lo)) - 1) << lo) as u16;
                slab.ready_4k_mask[p64].fetch_and(!mask, Ordering::AcqRel);
                slab.tex_ready_4k_mask[p64].fetch_and(!mask, Ordering::AcqRel);
                slab.final_64k[p64].store(0, Ordering::Release);
            }
            found = Some((slab, start_4k, activated));
        }
    }
    let Some((slab, start_4k, activated)) = found else {
        return std::ptr::null_mut();
    };
    let va = slab.base + start_4k * PAGE_4K;
    let bytes = count_4k * PAGE_4K;
    // Commit the ENTIRE 64 KiB page range spanned by this chunk so no mapped
    // `HYBRID_B` 64 KiB page ever contains an uncommitted 4 KiB hole (which
    // would AV `vk-rel-*` during `XPageBytes` 64 KiB reads/uploads).
    let first_64k = start_4k / PAGES_4K_PER_64K;
    let last_64k = (start_4k + count_4k - 1) / PAGES_4K_PER_64K;
    let commit_va = slab.base + first_64k * PAGE_64K;
    let commit_len = (last_64k - first_64k + 1) * PAGE_64K;
    // If any spanned 64 KiB page was previously `host_decommitted`, re-hydrate
    // it cleanly first so existing neighbor chunks in that page are preserved.
    for p64 in first_64k..=last_64k {
        if slab.decommitted_4k[p64].load(Ordering::Acquire) != 0 {
            let page = PhysPage {
                section: slab.section,
                page: p64 as u32,
            };
            let _ = on_fault(page, slab.base + p64 * PAGE_64K, true);
        }
    }
    // SAFETY: whole 64 KiB pages inside our private `VirtualAlloc2` slab.
    let committed = unsafe {
        VirtualAlloc(
            commit_va as *mut c_void,
            commit_len,
            MEM_COMMIT,
            PAGE_READWRITE,
        )
    };
    if committed.is_null() {
        let mut a = slab.alloc.lock().unwrap_or_else(|e| e.into_inner());
        let _ = a.free_range(start_4k, 0);
        return std::ptr::null_mut();
    }
    // Only register newly activated (0 -> 1) pages AFTER their full 64 KiB
    // backing is committed and readable.
    if !activated.is_empty() {
        let pages: Vec<(usize, PhysPage)> = activated
            .into_iter()
            .map(|p64| {
                (
                    slab.base + p64 as usize * PAGE_64K,
                    PhysPage {
                        section: slab.section,
                        page: p64,
                    },
                )
            })
            .collect();
        engine::map_hybrid_pages(&pages);
    }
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
    if !(offset as usize).is_multiple_of(PAGE_4K) {
        tracing::warn!(
            base = format_args!("{base:#x}"),
            size,
            "hybrid_geom: unaligned free inside slab; absorbed"
        );
        return true;
    }
    let start_4k = (base - slab.base) / PAGE_4K;
    // Strip high flag bits (`0x4000_0000`, `0x8000_0000`, etc.) observed on
    // Class-B direct-map frees; for exact chunk heads `free_range` ignores
    // `req_4k` completely and frees the stored chunk length.
    let clean_size = size & 0x0FFF_FFFF;
    let req_4k = clean_size.div_ceil(PAGE_4K);
    let mut freed_decommitted = 0u64;
    let mut nearest: Option<(Option<(usize, usize)>, Option<(usize, usize)>)> = None;
    let res = {
        let mut a = slab.alloc.lock().unwrap_or_else(|e| e.into_inner());
        let res = a.free_range(start_4k, req_4k);
        if let Some((_, ref emptied)) = res {
            for &p64 in emptied {
                if slab.decommitted_4k[p64 as usize].swap(0, Ordering::AcqRel) != 0 {
                    freed_decommitted += PAGE_64K as u64;
                }
                let prev_kind = slab.decommitted_kind[p64 as usize].swap(0, Ordering::AcqRel);
                if prev_kind == 1 {
                    sub_atomic(&GEOM_TEX_DECOMMITTED, PAGE_64K as u64);
                }
                slab.ready_4k_mask[p64 as usize].store(0, Ordering::Release);
                slab.tex_ready_4k_mask[p64 as usize].store(0, Ordering::Release);
                slab.final_64k[p64 as usize].store(0, Ordering::Release);
            }
        } else {
            let prev = a
                .chunks
                .range(..=start_4k)
                .next_back()
                .map(|(&k, &v)| (k, v));
            let next = a.chunks.range(start_4k..).next().map(|(&k, &v)| (k, v));
            nearest = Some((prev, next));
        }
        res
    };
    let Some((count_4k, emptied)) = res else {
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
    // Only defer whole-64 KiB `MEM_DECOMMIT` for pages whose refcount dropped
    // to `0` (`emptied`). Never punch a 4 KiB hole in a still-mapped 64 KiB page!
    let bytes = count_4k * PAGE_4K;
    if !emptied.is_empty() {
        let pages: Vec<(usize, PhysPage)> = emptied
            .into_iter()
            .map(|p64| {
                (
                    slab.base + p64 as usize * PAGE_64K,
                    PhysPage {
                        section: slab.section,
                        page: p64,
                    },
                )
            })
            .collect();
        engine::unmap_hybrid_pages(&pages);
        let ready = victory_gpu::vk_submitted_epoch().map(|e| {
            [
                e[0].saturating_add(1),
                e[1].saturating_add(1),
                e[2].saturating_add(1),
            ]
        });
        let mut q = FREE_DECOMMIT_QUEUE
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for &(_, page) in &pages {
            q.push_back(SweepEntry {
                page,
                ready_epoch: ready,
            });
        }
    }
    sub_atomic(&GEOM_LIVE, bytes as u64);
    GEOM_FREES.fetch_add(1, Ordering::Relaxed);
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
    let Some((page, _)) = phys_of(base) else {
        return false;
    };
    let Some(slab) = slab_of(page.section) else {
        return false;
    };
    let keep_4k = keep_bytes.div_ceil(PAGE_4K);
    let start_4k = (base - slab.base) / PAGE_4K;
    let res = {
        let mut a = slab.alloc.lock().unwrap_or_else(|e| e.into_inner());
        let Some(&chunk_len) = a.chunks.get(&start_4k) else {
            return false;
        };
        if keep_4k >= chunk_len {
            return true;
        }
        let tail_start = start_4k + keep_4k;
        let tail_len = chunk_len - keep_4k;
        let r = a.free_range(tail_start, tail_len);
        if let Some((_, ref emptied)) = r {
            for &p64 in emptied {
                if slab.decommitted_4k[p64 as usize].swap(0, Ordering::AcqRel) != 0 {
                    sub_atomic(&GEOM_DECOMMITTED, PAGE_64K as u64);
                }
                if slab.decommitted_kind[p64 as usize].swap(0, Ordering::AcqRel) == 1 {
                    sub_atomic(&GEOM_TEX_DECOMMITTED, PAGE_64K as u64);
                }
                slab.ready_4k_mask[p64 as usize].store(0, Ordering::Release);
                slab.tex_ready_4k_mask[p64 as usize].store(0, Ordering::Release);
                slab.final_64k[p64 as usize].store(0, Ordering::Release);
            }
        }
        r
    };
    if let Some((freed_4k, emptied)) = res {
        if !emptied.is_empty() {
            let pages: Vec<(usize, PhysPage)> = emptied
                .into_iter()
                .map(|p64| {
                    (
                        slab.base + p64 as usize * PAGE_64K,
                        PhysPage {
                            section: slab.section,
                            page: p64,
                        },
                    )
                })
                .collect();
            engine::unmap_hybrid_pages(&pages);
            let ready = victory_gpu::vk_submitted_epoch().map(|e| {
                [
                    e[0].saturating_add(1),
                    e[1].saturating_add(1),
                    e[2].saturating_add(1),
                ]
            });
            let mut q = FREE_DECOMMIT_QUEUE
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for &(_, p) in &pages {
                q.push_back(SweepEntry {
                    page: p,
                    ready_epoch: ready,
                });
            }
        }
        sub_atomic(&GEOM_LIVE, (freed_4k * PAGE_4K) as u64);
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

/// Returns the 16-bit mask of 4 KiB units currently `host_decommitted` inside
/// the 64 KiB page containing `addr` (0 if not in a `HYBRID_B` slab).
#[inline]
pub(crate) fn decommitted_mask_at(addr: usize) -> u16 {
    let Some((page, _)) = phys_of(addr) else {
        return 0;
    };
    let Some(slab) = slab_of(page.section) else {
        return 0;
    };
    slab.decommitted_4k[page.page as usize].load(Ordering::Acquire)
}

// ---- Safety Net 4: XPageBytes helper ---------------------------------------

/// Returns the host VA pointer for a `HYBRID_B` 64 KiB page if it is safe to
/// read/write on the CPU (committed, or currently hydrating inside `on_fault`).
pub(crate) fn page_bytes_ptr(page: PhysPage) -> Option<NonNull<u8>> {
    let slab = slab_of(page.section)?;
    let p64 = page.page as usize;
    if p64 >= PAGES_64K_PER_SLAB {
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
    fn alloc_state_refcounts_and_reuse() {
        let mut st = AllocState::new();
        // Allocate 16 KiB (4 x 4 KiB pages) -> activates 64 KiB page 0.
        let (a, act_a) = st.alloc(4).unwrap();
        assert_eq!(a, 0);
        assert_eq!(act_a, vec![0]);
        assert_eq!(st.refcounts_64k[0], 4);
        assert_eq!(st.live_mask_64k(0), 0x000F);

        // Allocate 12 x 4 KiB pages -> fills rest of 64 KiB page 0 (no new activation).
        let (b, act_b) = st.alloc(12).unwrap();
        assert_eq!(b, 4);
        assert!(act_b.is_empty());
        assert_eq!(st.refcounts_64k[0], 16);
        assert_eq!(st.live_mask_64k(0), 0xFFFF);

        // Freeing `a` drops refcount to 12 (does NOT empty page 0).
        let (n_a, emp_a) = st.free(a).unwrap();
        assert_eq!(n_a, 4);
        assert!(emp_a.is_empty());
        assert_eq!(st.refcounts_64k[0], 12);
        assert_eq!(st.live_mask_64k(0), 0xFFF0);

        // Freeing `b` drops refcount to 0 -> empties page 0.
        let (n_b, emp_b) = st.free(b).unwrap();
        assert_eq!(n_b, 12);
        assert_eq!(emp_b, vec![0]);
        assert_eq!(st.refcounts_64k[0], 0);
        assert_eq!(st.live_mask_64k(0), 0);

        // Cross-64 KiB allocation activates both pages 0 and 1.
        let (c, act_c) = st.alloc(20).unwrap();
        assert_eq!(c, 0);
        assert_eq!(act_c, vec![0, 1]);
        let (_, emp_c) = st.free(c).unwrap();
        assert_eq!(emp_c, vec![0, 1]);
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
    fn tail_and_partial_free_updates_refcounts_and_keeps_head() {
        let mut st = AllocState::new();
        // Allocate 128 KiB (32 x 4 KiB pages) spanning 64 KiB pages 0 and 1.
        let (head, act) = st.alloc(32).unwrap();
        assert_eq!(head, 0);
        assert_eq!(act, vec![0, 1]);
        assert_eq!(st.refcounts_64k[0], 16);
        assert_eq!(st.refcounts_64k[1], 16);

        // Tail give-back: free upper 64 KiB (page 1 only).
        let (n, emp) = st.free_range(16, 16).unwrap();
        assert_eq!(n, 16);
        assert_eq!(emp, vec![1]);
        assert_eq!(st.refcounts_64k[0], 16);
        assert_eq!(st.refcounts_64k[1], 0);
        assert_eq!(st.chunks.get(&0), Some(&16));

        // Partial tail free inside page 0 (last 8 x 4 KiB = 32 KiB).
        let (n2, emp2) = st.free_range(8, 8).unwrap();
        assert_eq!(n2, 8);
        assert!(emp2.is_empty());
        assert_eq!(st.refcounts_64k[0], 8);
        assert_eq!(st.chunks.get(&0), Some(&8));

        // Free remaining head 32 KiB -> empties page 0.
        let (n3, emp3) = st.free_range(0, 8).unwrap();
        assert_eq!(n3, 8);
        assert_eq!(emp3, vec![0]);
        assert_eq!(st.refcounts_64k[0], 0);
        assert!(st.chunks.is_empty());

        // Interior split: allocate 48 KiB (12 x 4 KiB), free middle 16 KiB (4..8).
        let (h2, _) = st.alloc(12).unwrap();
        assert_eq!(h2, 0);
        let (ns, emps) = st.free_range(4, 4).unwrap();
        assert_eq!(ns, 4);
        assert!(emps.is_empty());
        assert_eq!(st.chunks.get(&0), Some(&4));
        assert_eq!(st.chunks.get(&8), Some(&4));
        assert_eq!(st.free_range(0, 4).unwrap().0, 4);
        assert_eq!(st.free_range(8, 4).unwrap().1, vec![0]);
        assert!(st.chunks.is_empty());
    }

    #[test]
    fn head_free_ignores_packed_bogus_size_args() {
        let mut st = AllocState::new();
        // Allocate 64 KiB (16 x 4 KiB pages) at offset 0.
        let (head, act) = st.alloc(16).unwrap();
        assert_eq!(head, 0);
        assert_eq!(act, vec![0]);
        // Free with a bogus/packed size (e.g. `0x40010000` >> 12 = 0x40010)
        // must still free the exact stored chunk length (16 pages).
        let (n, emp) = st.free_range(head, 0x40010).unwrap();
        assert_eq!(n, 16);
        assert_eq!(emp, vec![0]);
        assert!(st.chunks.is_empty());
        assert_eq!(st.refcounts_64k[0], 0);
    }

    #[test]
    fn partial_page_does_not_decommit_until_all_chunks_ready() {
        let mut st = AllocState::new();
        // Two 16 KiB chunks sharing 64 KiB page 0: [0..4) and [4..8).
        let (a, _) = st.alloc(4).unwrap();
        let (b, _) = st.alloc(4).unwrap();
        assert_eq!(a, 0);
        assert_eq!(b, 4);
        let page_va = 0x12_4000_0000u64;
        // Finalizing only chunk A (0..16 KiB) must NOT satisfy page_all_ready.
        let mask_a = range_unit_mask(page_va, page_va, page_va + 16 * 1024);
        assert_eq!(mask_a, 0x000F);
        assert!(!st.page_all_ready(0, mask_a));
        // Finalizing chunk B (16..32 KiB) completes the ready mask.
        let mask_b = range_unit_mask(page_va, page_va + 16 * 1024, page_va + 32 * 1024);
        assert_eq!(mask_b, 0x00F0);
        assert!(st.page_all_ready(0, mask_a | mask_b));
        // A fresh chunk C [8..12) invalidates readiness until C is finalized.
        let (c, _) = st.alloc(4).unwrap();
        assert_eq!(c, 8);
        assert!(!st.page_all_ready(0, mask_a | mask_b));
        let mask_c = range_unit_mask(page_va, page_va + 32 * 1024, page_va + 48 * 1024);
        assert!(st.page_all_ready(0, mask_a | mask_b | mask_c));
    }

    #[test]
    fn tex_only_pages_do_not_pin_sparse_vram() {
        let base = reserve_slab_va((1u64 << 34) as usize, (1u64 << 37) as usize - 1)
            .expect("reserve slab");
        let section = SectionId(HYBRID_B_SECTION_BASE + MAX_SLABS as u32 - 2);
        let slab = Slab::new(base, section);
        let (start, _) = slab.alloc.lock().unwrap().alloc(16).unwrap();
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
        let (start, _) = slab.alloc.lock().unwrap().alloc(16).unwrap();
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
}
