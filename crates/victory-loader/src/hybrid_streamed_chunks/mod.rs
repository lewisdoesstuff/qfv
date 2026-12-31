//! Hybrid No-UMA Layer B3 (Clean): serve CPU-only **Class-A (`Objects`)**
//! streamed chunks — and optionally **`TxdStore` (Texture Dictionary) Class-B**
//! streamed chunks — from plain Windows `VirtualAlloc(..., PAGE_READWRITE)`
//! memory instead of `xmem` / `MEM_WRITE_WATCH` / double-mapped sections.
//!
//! All **non-TxdStore Class-B** chunks (geometry, drawables, fragments,
//! bounds, particles, etc.) pass straight through untouched to the original
//! DStorage/`xmem` allocator so QFV's `vk_arenas` sparse BDA pool stays 100%
//! intact (buildings/roads/cars safe).
//!
//! Reference: `SavageCore/EngineHook` commit `a0f91fcef` (GPL-3.0-or-later):
//! - `crates/enginehook-adapter/src/streamed_chunks/{mod,install,memory,index,page_count}.rs`
//! - `crates/enginehook-adapter/sites/streamed-chunks.toml`
//!
//! **Switches:**
//! - `VICTORY_HYBRID_STREAMED_CHUNKS=0`: disable all hooks (full pass-through).
//! - `VICTORY_HYBRID_STREAMED_TXD=1` (default OFF): route `TxdStore` Class-B
//!   chunks onto plain OS `VirtualAlloc` outside `xmem`. Disabled by default
//!   because non-`mips` `TxdStore` placed textures (volumetric cloud noise maps,
//!   road/puddle detail maps) require `[PLACEHOLDER_FLOOR, POOL_END)` visibility
//!   for `vk_tex` registration; routing them into `hybrid_geom` slabs instead
//!   keeps them off `xmem` double-mapped sections while preserving 100% texture
//!   visibility (`homeless_uploads=0`).

mod index;
mod memory;
mod page_count;

/// Retail `1.0.2.1` executable BLAKE3 prefix (same as `title_hooks::BUILD`).
pub const BUILD: &str = "b99f876b74d4a77f";

/// Verified call-site bytes from retail `game_scarlett_master.exe` (`1.0.2.1`).
pub(crate) struct Site {
    #[cfg_attr(not(test), allow(dead_code))]
    pub name: &'static str,
    pub rva: usize,
    pub bytes: &'static [u8],
}

pub(crate) const SITE_CHUNK_ALLOC_SLAB_MAP: Site = Site {
    name: "chunk_alloc_slab_map",
    rva: 0x501_424d,
    bytes: &[0xe8, 0xde, 0x00, 0x00, 0x00],
};
pub(crate) const SITE_CHUNK_ALLOC_DIRECT_MAP: Site = Site {
    name: "chunk_alloc_direct_map",
    rva: 0x501_42d5,
    bytes: &[0xe8, 0x56, 0x00, 0x00, 0x00],
};
pub(crate) const SITE_SLAB_BLOCK_ALLOC: Site = Site {
    name: "slab_block_alloc",
    rva: 0x259_2012,
    bytes: &[0xe8, 0x19, 0x23, 0xa8, 0x02],
};
pub(crate) const SITE_CHUNK_FREE_SLAB_MAP: Site = Site {
    name: "chunk_free_slab_map",
    rva: 0x4f8_eab8,
    bytes: &[0xe8, 0xa3, 0x00, 0x00, 0x00],
};
pub(crate) const SITE_CHUNK_FREE_DIRECT_MAP: Site = Site {
    name: "chunk_free_direct_map",
    rva: 0x4f8_eb28,
    bytes: &[0xe8, 0x33, 0x00, 0x00, 0x00],
};
pub(crate) const SITE_SLAB_BLOCK_FREE: Site = Site {
    name: "slab_block_free",
    rva: 0x550_a769,
    bytes: &[0xe8, 0xf2, 0x43, 0xa8, 0xff],
};
pub(crate) const SITE_PAGE_COUNT_MAP: Site = Site {
    name: "page_count_map_release",
    rva: 0x4f8_eb51,
    bytes: &[0xe9, 0x4a, 0x00, 0x00, 0x00],
};
pub(crate) const SITE_HEAP_FREE_UNOWNED: Site = Site {
    name: "heap_free_unowned",
    rva: 0x3bea,
    bytes: &[0x48, 0x8d, 0x4c, 0x24, 0x20, 0xe8, 0x2c, 0x65, 0x05, 0x00],
};
pub(crate) const HEAP_FREE_RESUME_RVA: usize = 0x3bf5;
pub(crate) const SITE_MAP_ALLOC: Site = Site {
    name: "map_alloc",
    rva: 0x259_131f,
    bytes: &[0xe8, 0xbc, 0x2e, 0xa8, 0x02],
};

/// Registry & store vtable RVAs (verified against retail `1.0.2.1`).
/// `0x61c_f7c0` is `TxdStore` (slot 3 at `+0x18` is `0x23c5540` = `TxdStore::Place`).
/// Do NOT use `0x630_6520` — that is `ParticleStore`, which holds small constant buffers.
pub(crate) const LOOKUP_RVA: usize = 0x4da_2430;
pub(crate) const REGISTRY_RVA: usize = 0xabc_d200;
pub(crate) const REGISTRY_COUNT_RVA: usize = 0xabc_d208;
pub(crate) const TXD_STORE_VTABLE_RVA: usize = 0x61c_f7c0;

#[cfg(test)]
pub(crate) const ALL_SITES: &[Site] = &[
    SITE_CHUNK_ALLOC_SLAB_MAP,
    SITE_CHUNK_ALLOC_DIRECT_MAP,
    SITE_SLAB_BLOCK_ALLOC,
    SITE_CHUNK_FREE_SLAB_MAP,
    SITE_CHUNK_FREE_DIRECT_MAP,
    SITE_SLAB_BLOCK_FREE,
    SITE_PAGE_COUNT_MAP,
    SITE_HEAP_FREE_UNOWNED,
    SITE_MAP_ALLOC,
];

/// Chunk class managed by this module.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Class {
    /// Class A (virtual): CPU-only objects/metadata.
    Objects,
    /// Class B (physical) of `TxdStore`: texture dictionary bytes uploaded by
    /// `vk_tex` straight from plain `VirtualAlloc` (`SourceAt::InPlace`).
    TxdStaging,
}

/// Which engine ask produced the block.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Kind {
    Chunk,
    SlabBlock,
}

/// Enabled switches for Layer B3.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Enabled {
    pub txd: bool,
    pub geom: bool,
}

/// Callbacks for Class-B geometry chunks served from private `VirtualAlloc2`
/// slabs inside `[PLACEHOLDER_FLOOR, POOL_END)` (`victory-hle::modules::xmem::hybrid_geom`).
#[derive(Clone, Copy)]
pub struct GeomHooks {
    pub alloc: fn(size: usize) -> *mut std::ffi::c_void,
    pub free: fn(base: usize, size: usize) -> bool,
    pub trim_tail: fn(base: usize, keep_bytes: usize) -> bool,
    pub contains: fn(addr: usize) -> bool,
    pub decommit_range: fn(addr: u64, bytes: u64) -> bool,
}

/// Registers the private-slab callbacks for Class-B geometry chunks.
#[cfg(all(windows, target_arch = "x86_64"))]
pub fn register_geom_hooks(hooks: GeomHooks) {
    imp::register_geom_hooks(hooks);
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
pub fn register_geom_hooks(_hooks: GeomHooks) {}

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

impl Enabled {
    pub fn from_env() -> Option<Self> {
        if !switch_on("VICTORY_HYBRID_STREAMED_CHUNKS", true) {
            return None;
        }
        Some(Self {
            txd: switch_on("VICTORY_HYBRID_STREAMED_TXD", false),
            geom: switch_on("VICTORY_HYBRID_STREAMED_GEOM", true),
        })
    }
}

/// Decommits whole exclusively-owned 4 KiB pages inside `[addr, addr + bytes)`
/// if it belongs to a live `TxdStore` Class-B `VirtualAlloc` block booked by
/// this module. Returns `true` if any page was decommitted.
#[cfg(all(windows, target_arch = "x86_64"))]
pub fn decommit_range(addr: u64, bytes: u64) -> bool {
    imp::decommit_range(addr, bytes)
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
pub fn decommit_range(_addr: u64, _bytes: u64) -> bool {
    false
}

/// Installs Layer B3 streamed-chunk hooks into the mapped title image at
/// `base` (`size` bytes).
///
/// # Safety
/// The title's image of `size` bytes is mapped at `base`, its imports are bound,
/// and no title thread runs its code yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install_asked(base: usize, size: usize, hash: &str) -> bool {
    let Some(enabled) = Enabled::from_env() else {
        tracing::info!("hybrid_streamed_chunks: off (VICTORY_HYBRID_STREAMED_CHUNKS=0)");
        return false;
    };
    if !hash.starts_with(BUILD) {
        tracing::info!("hybrid_streamed_chunks: skipped (build mismatch)");
        return false;
    }
    // SAFETY: caller's contract.
    unsafe { imp::install(base, size, enabled) }
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
pub unsafe fn install_asked(_base: usize, _size: usize, _hash: &str) -> bool {
    false
}

#[cfg(all(windows, target_arch = "x86_64"))]
mod imp {
    use std::cell::Cell;
    use std::collections::BTreeMap;
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Condvar, Mutex, OnceLock};
    use std::time::Instant;

    use super::index::Index;
    use super::memory;
    use super::page_count;
    use super::{
        Class, HEAP_FREE_RESUME_RVA, Kind, LOOKUP_RVA, REGISTRY_COUNT_RVA, REGISTRY_RVA,
        SITE_CHUNK_ALLOC_DIRECT_MAP, SITE_CHUNK_ALLOC_SLAB_MAP, SITE_CHUNK_FREE_DIRECT_MAP,
        SITE_CHUNK_FREE_SLAB_MAP, SITE_HEAP_FREE_UNOWNED, SITE_MAP_ALLOC, SITE_PAGE_COUNT_MAP,
        SITE_SLAB_BLOCK_ALLOC, SITE_SLAB_BLOCK_FREE, TXD_STORE_VTABLE_RVA,
    };
    use crate::peng_cpu::patch::{Arena, check_bytes, rel_jump, replace_entry, retarget_call};
    use crate::resolution::{Patched, poke};

    const PAGE: usize = memory::PAGE;
    const SLAB_BLOCK: usize = 0x1000;
    const MIB: u64 = 1 << 20;

    static INDEX: Index = Index::new();
    static TXD_ENABLED: AtomicBool = AtomicBool::new(false);
    static GEOM_ENABLED: AtomicBool = AtomicBool::new(false);
    static GEOM_HOOKS: OnceLock<super::GeomHooks> = OnceLock::new();
    static TXD_STORE_VTABLE: AtomicUsize = AtomicUsize::new(0);

    pub(super) fn register_geom_hooks(hooks: super::GeomHooks) {
        let _ = GEOM_HOOKS.set(hooks);
    }
    static REGISTRY_LOOKUP: AtomicUsize = AtomicUsize::new(0);
    static REGISTRY_TABLE: AtomicUsize = AtomicUsize::new(0);
    static REGISTRY_COUNT: AtomicUsize = AtomicUsize::new(0);

    static ORIG_CHUNK_ALLOC: AtomicUsize = AtomicUsize::new(0);
    static ORIG_CHUNK_FREE: AtomicUsize = AtomicUsize::new(0);
    static ORIG_PAGE_COUNT_MAP: AtomicUsize = AtomicUsize::new(0);
    static ORIG_MAP_ALLOC: AtomicUsize = AtomicUsize::new(0);

    // Telemetry counters.
    static CLASS_A_LIVE: AtomicU64 = AtomicU64::new(0);
    static CLASS_A_PEAK: AtomicU64 = AtomicU64::new(0);
    static TXD_LIVE: AtomicU64 = AtomicU64::new(0);
    static TXD_DECOMMITTED: AtomicU64 = AtomicU64::new(0);
    static TXD_DECOMMIT_CALLS: AtomicU64 = AtomicU64::new(0);
    static TXD_DECOMMIT_MISS: AtomicU64 = AtomicU64::new(0);
    static TXD_MISS_UNINDEXED: AtomicU64 = AtomicU64::new(0);
    static TXD_MISS_NOT_TXD: AtomicU64 = AtomicU64::new(0);
    static TXD_MISS_SLAB: AtomicU64 = AtomicU64::new(0);
    static TXD_MISS_SUBPAGE: AtomicU64 = AtomicU64::new(0);
    static TXD_MISS_ALREADY: AtomicU64 = AtomicU64::new(0);
    static GEOM_DECOMMIT_HITS: AtomicU64 = AtomicU64::new(0);
    static CLASS_B_PASSTHROUGH: AtomicU64 = AtomicU64::new(0);
    static ALLOC_A: AtomicU64 = AtomicU64::new(0);
    static ALLOC_B_TXD: AtomicU64 = AtomicU64::new(0);
    static ALLOC_B_PASS: AtomicU64 = AtomicU64::new(0);
    static FREES: AtomicU64 = AtomicU64::new(0);
    static TAIL_DECOMMIT: AtomicU64 = AtomicU64::new(0);
    static LAST_LOG_MS: AtomicU64 = AtomicU64::new(0);
    static START: OnceLock<Instant> = OnceLock::new();

    thread_local! {
        static CURRENT_STORE: Cell<usize> = const { Cell::new(0) };
    }

    type ChunkAllocFn = unsafe extern "system" fn(usize, u32) -> *mut c_void;
    type ChunkFreeFn = unsafe extern "system" fn(usize, usize, u32);
    type PageCountMapFn = unsafe extern "system" fn(*const u8);
    type MapAllocFn = unsafe extern "system" fn(usize, usize, usize) -> u8;
    type LookupFn = unsafe extern "system" fn(u64, u64, u32) -> usize;

    #[derive(Clone, Debug)]
    pub(super) struct Block {
        pub size: usize,
        pub committed: usize,
        pub class: Class,
        pub kind: Kind,
        pub whole: bool,
        pub decommitted_bytes: usize,
        /// Sorted, non-overlapping `[start, end)` page-aligned ranges already
        /// decommitted inside this block, preventing double-decommit and
        /// double-counted telemetry on overlapping subresource calls.
        pub decommitted_ranges: Vec<(usize, usize)>,
    }

    impl Block {
        fn live_bytes(&self) -> u64 {
            (self.committed * PAGE).saturating_sub(self.decommitted_bytes) as u64
        }

        /// Claims the not-yet-decommitted sub-intervals of `[first, last)`,
        /// merges `[first, last)` into `self.decommitted_ranges`, updates
        /// `self.decommitted_bytes` and `self.whole`, and returns
        /// `((at, bytes) ranges to pass to VirtualFree, newly_claimed_bytes)`.
        fn claim_decommit(&mut self, first: usize, last: usize) -> (Vec<(usize, usize)>, usize) {
            if last <= first {
                return (Vec::new(), 0);
            }
            let mut fresh = Vec::new();
            let mut cur = first;
            for &(a, b) in &self.decommitted_ranges {
                if b <= cur {
                    continue;
                }
                if a >= last {
                    break;
                }
                if a > cur {
                    fresh.push((cur, a - cur));
                }
                cur = cur.max(b);
                if cur >= last {
                    break;
                }
            }
            if cur < last {
                fresh.push((cur, last - cur));
            }
            if fresh.is_empty() {
                return (Vec::new(), 0);
            }
            let mut newly_claimed = 0usize;
            for &(_, len) in &fresh {
                newly_claimed = newly_claimed.saturating_add(len);
            }
            self.whole = false;
            self.decommitted_bytes = self
                .decommitted_bytes
                .saturating_add(newly_claimed)
                .min(self.committed * PAGE);
            // Insert and coalesce [first, last).
            let mut merged = Vec::with_capacity(self.decommitted_ranges.len() + 1);
            let mut ins = Some((first, last));
            for (a, b) in self.decommitted_ranges.drain(..) {
                if let Some((mut nf, mut nl)) = ins {
                    if b < nf {
                        merged.push((a, b));
                    } else if nl < a {
                        merged.push((nf, nl));
                        ins = None;
                        merged.push((a, b));
                    } else {
                        nf = nf.min(a);
                        nl = nl.max(b);
                        ins = Some((nf, nl));
                    }
                } else {
                    merged.push((a, b));
                }
            }
            if let Some(range) = ins {
                merged.push(range);
            }
            self.decommitted_ranges = merged;
            (fresh, newly_claimed)
        }
    }

    #[derive(Default)]
    struct Book {
        live: BTreeMap<usize, Block>,
        leaving: Vec<usize>,
    }

    static BOOK: Mutex<Option<Book>> = Mutex::new(None);
    static RETURNED: Condvar = Condvar::new();

    fn with_book<R>(f: impl FnOnce(&mut Book) -> R) -> R {
        with_book_settled(&[], f)
    }

    fn with_book_settled<R>(bases: &[usize], f: impl FnOnce(&mut Book) -> R) -> R {
        let mut guard = BOOK.lock().unwrap_or_else(|p| p.into_inner());
        while guard
            .as_ref()
            .is_some_and(|b| bases.iter().any(|base| b.leaving.contains(base)))
        {
            guard = RETURNED.wait(guard).unwrap_or_else(|p| p.into_inner());
        }
        let book = guard.get_or_insert_with(Book::default);
        f(book)
    }

    fn return_pages(head: usize, ranges: &[(usize, usize)]) -> bool {
        let mut ok = true;
        for &(at, bytes) in ranges {
            if !memory::decommit(at, bytes) {
                ok = false;
            }
        }
        with_book(|book| {
            if let Some(pos) = book.leaving.iter().position(|&b| b == head) {
                book.leaving.swap_remove(pos);
            }
        });
        RETURNED.notify_all();
        ok
    }

    const fn pages(size: usize) -> usize {
        size.div_ceil(PAGE)
    }

    const fn page_end(base: usize, size: usize) -> usize {
        base + pages(size) * PAGE
    }

    fn bump_peak(peak: &AtomicU64, val: u64) {
        let mut cur = peak.load(Ordering::Relaxed);
        while val > cur {
            match peak.compare_exchange_weak(cur, val, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break,
                Err(next) => cur = next,
            }
        }
    }

    fn add_live(class: Class, bytes: u64) {
        match class {
            Class::Objects => {
                let now = CLASS_A_LIVE.fetch_add(bytes, Ordering::Relaxed) + bytes;
                bump_peak(&CLASS_A_PEAK, now);
            }
            Class::TxdStaging => {
                TXD_LIVE.fetch_add(bytes, Ordering::Relaxed);
            }
        }
    }

    fn sub_live(class: Class, bytes: u64) {
        match class {
            Class::Objects => {
                CLASS_A_LIVE.fetch_sub(
                    bytes.min(CLASS_A_LIVE.load(Ordering::Relaxed)),
                    Ordering::Relaxed,
                );
            }
            Class::TxdStaging => {
                TXD_LIVE.fetch_sub(
                    bytes.min(TXD_LIVE.load(Ordering::Relaxed)),
                    Ordering::Relaxed,
                );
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
        let (cache_hits, os_allocs) = memory::stats();
        tracing::info!(
            class_a_live_mb = CLASS_A_LIVE.load(Ordering::Relaxed) / MIB,
            class_a_peak_mb = CLASS_A_PEAK.load(Ordering::Relaxed) / MIB,
            class_b_txd_live_mb = TXD_LIVE.load(Ordering::Relaxed) / MIB,
            class_b_txd_decommitted_mb = TXD_DECOMMITTED.load(Ordering::Relaxed) / MIB,
            txd_decommit_calls = TXD_DECOMMIT_CALLS.load(Ordering::Relaxed),
            txd_decommit_miss = TXD_DECOMMIT_MISS.load(Ordering::Relaxed),
            txd_miss_unindexed = TXD_MISS_UNINDEXED.load(Ordering::Relaxed),
            txd_miss_not_txd = TXD_MISS_NOT_TXD.load(Ordering::Relaxed),
            txd_miss_slab = TXD_MISS_SLAB.load(Ordering::Relaxed),
            txd_miss_subpage = TXD_MISS_SUBPAGE.load(Ordering::Relaxed),
            txd_miss_already = TXD_MISS_ALREADY.load(Ordering::Relaxed),
            geom_decommit_hits = GEOM_DECOMMIT_HITS.load(Ordering::Relaxed),
            class_b_passthrough_mb = CLASS_B_PASSTHROUGH.load(Ordering::Relaxed) / MIB,
            alloc_a = ALLOC_A.load(Ordering::Relaxed),
            alloc_b_txd = ALLOC_B_TXD.load(Ordering::Relaxed),
            alloc_b_pass = ALLOC_B_PASS.load(Ordering::Relaxed),
            cache_hits,
            os_allocs,
            frees = FREES.load(Ordering::Relaxed),
            tail_decommit_mb = TAIL_DECOMMIT.load(Ordering::Relaxed) / MIB,
            "hybrid_streamed_chunks: 10s stats"
        );
    }

    fn alloc_plain(size: usize, class: Class, kind: Kind) -> *mut c_void {
        if size == 0 {
            return std::ptr::null_mut();
        }
        if kind == Kind::SlabBlock && size != SLAB_BLOCK {
            return std::ptr::null_mut();
        }
        let loaded = if class == Class::TxdStaging && kind == Kind::Chunk {
            size
        } else {
            0
        };
        let Some((base, committed)) = memory::take(pages(size), loaded) else {
            return std::ptr::null_mut();
        };
        let ok = with_book(|book| {
            let end = page_end(base, size);
            if !INDEX.publish_block(base, end, committed * PAGE, class, kind == Kind::SlabBlock) {
                return false;
            }
            book.live.insert(
                base,
                Block {
                    size,
                    committed,
                    class,
                    kind,
                    whole: true,
                    decommitted_bytes: 0,
                    decommitted_ranges: Vec::new(),
                },
            );
            true
        });
        if !ok {
            memory::give(base, committed, true);
            return std::ptr::null_mut();
        }
        add_live(class, (committed * PAGE) as u64);
        match class {
            Class::Objects => {
                ALLOC_A.fetch_add(1, Ordering::Relaxed);
            }
            Class::TxdStaging => {
                ALLOC_B_TXD.fetch_add(1, Ordering::Relaxed);
            }
        }
        maybe_log_stats();
        base as *mut c_void
    }

    unsafe fn call_orig_alloc(size: usize, class: u32) -> *mut c_void {
        let orig = ORIG_CHUNK_ALLOC.load(Ordering::Acquire);
        // SAFETY: verified retail call target.
        unsafe { std::mem::transmute::<usize, ChunkAllocFn>(orig)(size, class) }
    }

    unsafe fn call_orig_free(base: usize, size: usize, class: u32) {
        let orig = ORIG_CHUNK_FREE.load(Ordering::Acquire);
        // SAFETY: verified retail call target.
        unsafe { std::mem::transmute::<usize, ChunkFreeFn>(orig)(base, size, class) };
    }

    unsafe fn call_orig_page_count(map: *const u8) {
        let orig = ORIG_PAGE_COUNT_MAP.load(Ordering::Acquire);
        // SAFETY: verified retail jump target.
        unsafe { std::mem::transmute::<usize, PageCountMapFn>(orig)(map) };
    }

    fn holder(book: &Book, address: usize) -> Option<(usize, usize, usize, Class, Kind)> {
        book.live
            .range(..address)
            .next_back()
            .filter(|(base, block)| address < page_end(**base, block.size))
            .map(|(base, block)| (*base, block.size, block.committed, block.class, block.kind))
    }

    enum ReleaseAction {
        NotOurs,
        Whole {
            base: usize,
            committed: usize,
            whole: bool,
            class: Class,
            live_bytes: u64,
        },
        Tail {
            head: usize,
            ranges: Vec<(usize, usize)>,
            bytes: usize,
            class: Class,
        },
        TailNoDecommit,
    }

    fn release_mine(base: usize, size: usize, kind: Kind) -> ReleaseAction {
        if INDEX.find(base).is_none() {
            return ReleaseAction::NotOurs;
        }
        with_book_settled(&[base], |book| {
            if let Some(block) = book.live.get(&base) {
                if block.kind != kind || pages(block.size) != pages(size) {
                    tracing::warn!(
                        base = format_args!("{base:#x}"),
                        size,
                        booked_size = block.size,
                        ?kind,
                        booked_kind = ?block.kind,
                        "hybrid_streamed_chunks: free shape mismatch; keeping block untouched"
                    );
                    return ReleaseAction::TailNoDecommit;
                }
                let live_bytes = block.live_bytes();
                let committed = block.committed;
                let whole = block.whole;
                let class = block.class;
                book.live.remove(&base);
                INDEX.clear(base, committed * PAGE);
                return ReleaseAction::Whole {
                    base,
                    committed,
                    whole,
                    class,
                    live_bytes,
                };
            }
            let Some((head, block_size, _committed, block_class, block_kind)) = holder(book, base)
            else {
                return ReleaseAction::NotOurs;
            };
            if block_kind != Kind::Chunk || kind != Kind::Chunk {
                return ReleaseAction::TailNoDecommit;
            }
            let end = page_end(head, block_size);
            if size == 0 || base.checked_add(size) != Some(end) {
                tracing::warn!(
                    base = format_args!("{base:#x}"),
                    size,
                    head = format_args!("{head:#x}"),
                    end = format_args!("{end:#x}"),
                    "hybrid_streamed_chunks: inner non-tail free ignored"
                );
                return ReleaseAction::TailNoDecommit;
            }
            let first = base.next_multiple_of(PAGE);
            let new_size = base - head;
            let (ranges, decommit_bytes) = if let Some(live) = book.live.get_mut(&head) {
                live.size = new_size;
                let (ranges, newly) = live.claim_decommit(first, end);
                let span = live.committed * PAGE;
                let new_end = page_end(head, live.size);
                if new_end > head {
                    INDEX.publish_block(head, new_end, span, live.class, false);
                } else {
                    INDEX.clear(head, span);
                }
                (ranges, newly)
            } else {
                (Vec::new(), 0)
            };
            if decommit_bytes == 0 {
                return ReleaseAction::TailNoDecommit;
            }
            book.leaving.push(head);
            ReleaseAction::Tail {
                head,
                ranges,
                bytes: decommit_bytes,
                class: block_class,
            }
        })
    }

    fn finish_release(action: ReleaseAction) -> bool {
        match action {
            ReleaseAction::NotOurs => false,
            ReleaseAction::Whole {
                base,
                committed,
                whole,
                class,
                live_bytes,
            } => {
                memory::give(base, committed, whole);
                sub_live(class, live_bytes);
                FREES.fetch_add(1, Ordering::Relaxed);
                maybe_log_stats();
                true
            }
            ReleaseAction::Tail {
                head,
                ranges,
                bytes,
                class,
            } => {
                return_pages(head, &ranges);
                sub_live(class, bytes as u64);
                TAIL_DECOMMIT.fetch_add(bytes as u64, Ordering::Relaxed);
                FREES.fetch_add(1, Ordering::Relaxed);
                maybe_log_stats();
                true
            }
            ReleaseAction::TailNoDecommit => true,
        }
    }

    pub(super) fn decommit_range(addr: u64, bytes: u64) -> bool {
        TXD_DECOMMIT_CALLS.fetch_add(1, Ordering::Relaxed);
        if bytes == 0 || addr == 0 {
            TXD_DECOMMIT_MISS.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let addr = addr as usize;
        let Some(((_base, _end, class), is_slab)) = INDEX.find_block(addr) else {
            if let Some(hooks) = GEOM_HOOKS.get()
                && (hooks.decommit_range)(addr as u64, bytes)
            {
                GEOM_DECOMMIT_HITS.fetch_add(1, Ordering::Relaxed);
                return true;
            }
            TXD_MISS_UNINDEXED.fetch_add(1, Ordering::Relaxed);
            TXD_DECOMMIT_MISS.fetch_add(1, Ordering::Relaxed);
            return false;
        };
        if class != Class::TxdStaging {
            TXD_MISS_NOT_TXD.fetch_add(1, Ordering::Relaxed);
            TXD_DECOMMIT_MISS.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        if is_slab {
            TXD_MISS_SLAB.fetch_add(1, Ordering::Relaxed);
            TXD_DECOMMIT_MISS.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let Some(req_end) = addr.checked_add(bytes as usize) else {
            TXD_DECOMMIT_MISS.fetch_add(1, Ordering::Relaxed);
            return false;
        };
        let mut subpage = false;
        let mut already = false;
        let planned = with_book(|book| {
            let (&head, block) = book.live.range(..=addr).next_back()?;
            if block.class != Class::TxdStaging || block.kind != Kind::Chunk {
                return None;
            }
            let alloc_end = head + block.committed * PAGE;
            if addr >= alloc_end {
                return None;
            }
            // Round INWARD to whole 4 KiB pages so neighboring textures sharing
            // a leading or trailing boundary page stay untouched.
            let first = addr.next_multiple_of(PAGE);
            let last = req_end.min(alloc_end) & !(PAGE - 1);
            if last <= first {
                subpage = true;
                return None;
            }
            let (ranges, decommit_bytes) = book.live.get_mut(&head)?.claim_decommit(first, last);
            if decommit_bytes == 0 {
                already = true;
                return None;
            }
            book.leaving.push(head);
            Some((head, ranges, decommit_bytes))
        });
        let Some((head, ranges, decommit_bytes)) = planned else {
            if subpage {
                TXD_MISS_SUBPAGE.fetch_add(1, Ordering::Relaxed);
            } else if already {
                TXD_MISS_ALREADY.fetch_add(1, Ordering::Relaxed);
            }
            TXD_DECOMMIT_MISS.fetch_add(1, Ordering::Relaxed);
            return false;
        };
        let ok = return_pages(head, &ranges);
        sub_live(Class::TxdStaging, decommit_bytes as u64);
        TXD_DECOMMITTED.fetch_add(decommit_bytes as u64, Ordering::Relaxed);
        maybe_log_stats();
        ok
    }

    // ---- hooks -------------------------------------------------------------

    unsafe fn resolve_store_vtable(map: usize) -> usize {
        let lookup = REGISTRY_LOOKUP.load(Ordering::Acquire);
        let table_addr = REGISTRY_TABLE.load(Ordering::Acquire);
        let count_addr = REGISTRY_COUNT.load(Ordering::Acquire);
        if map < 8 || lookup == 0 || table_addr == 0 || count_addr == 0 {
            return 0;
        }
        // SAFETY: live streamer record (`record + 8 == map`) and image globals.
        unsafe {
            let id = ((map - 8) as *const u32).read_unaligned();
            if (id & 0x0FFF_FFFF) == 0x0FFF_FFFF {
                return 0;
            }
            let table = (table_addr as *const u64).read_unaligned();
            let count = u64::from((count_addr as *const u16).read_unaligned());
            let module = std::mem::transmute::<usize, LookupFn>(lookup)(table, count, id);
            if module == 0 {
                return 0;
            }
            (module as *const usize).read_unaligned()
        }
    }

    unsafe extern "system" fn chunk_map_alloc_hook(manager: usize, map: usize, out: usize) -> u8 {
        let store = unsafe { resolve_store_vtable(map) };
        struct Restore(usize);
        impl Drop for Restore {
            fn drop(&mut self) {
                CURRENT_STORE.with(|s| s.set(self.0));
            }
        }
        let prev = CURRENT_STORE.with(|s| s.replace(store));
        let _restore = Restore(prev);
        let orig = ORIG_MAP_ALLOC.load(Ordering::Acquire);
        // SAFETY: verified retail call target.
        unsafe { std::mem::transmute::<usize, MapAllocFn>(orig)(manager, map, out) }
    }

    unsafe extern "system" fn chunk_alloc_hook(size: usize, class: u32) -> *mut c_void {
        match class & 0xFF {
            0 => {
                let p = alloc_plain(size, Class::Objects, Kind::Chunk);
                if !p.is_null() {
                    return p;
                }
            }
            1 => {
                if TXD_ENABLED.load(Ordering::Acquire) {
                    let store = CURRENT_STORE.with(Cell::get);
                    let txd = TXD_STORE_VTABLE.load(Ordering::Acquire);
                    if txd != 0 && store == txd {
                        let p = alloc_plain(size, Class::TxdStaging, Kind::Chunk);
                        if !p.is_null() {
                            return p;
                        }
                    }
                }
                if GEOM_ENABLED.load(Ordering::Acquire)
                    && let Some(hooks) = GEOM_HOOKS.get()
                {
                    let p = (hooks.alloc)(size);
                    if !p.is_null() {
                        maybe_log_stats();
                        return p;
                    }
                }
            }
            _ => {}
        }
        ALLOC_B_PASS.fetch_add(1, Ordering::Relaxed);
        CLASS_B_PASSTHROUGH.fetch_add(size as u64, Ordering::Relaxed);
        unsafe { call_orig_alloc(size, class) }
    }

    unsafe extern "system" fn slab_block_alloc_hook(size: usize, class: u32) -> *mut c_void {
        // Only Class-A slab blocks are pure CPU; Class-B slab blocks are shared
        // across all stores (including geometry) and must stay on xmem.
        if (class & 0xFF) == 0 && size == SLAB_BLOCK {
            let p = alloc_plain(size, Class::Objects, Kind::SlabBlock);
            if !p.is_null() {
                return p;
            }
        }
        ALLOC_B_PASS.fetch_add(1, Ordering::Relaxed);
        CLASS_B_PASSTHROUGH.fetch_add(size as u64, Ordering::Relaxed);
        unsafe { call_orig_alloc(size, class) }
    }

    unsafe extern "system" fn chunk_free_hook(base: usize, size: usize, class: u32) {
        if finish_release(release_mine(base, size, Kind::Chunk)) {
            return;
        }
        if let Some(hooks) = GEOM_HOOKS.get()
            && (hooks.free)(base, size)
        {
            FREES.fetch_add(1, Ordering::Relaxed);
            maybe_log_stats();
            return;
        }
        unsafe { call_orig_free(base, size, class) };
    }

    unsafe extern "system" fn slab_block_free_hook(base: usize, size: usize, class: u32) {
        if finish_release(release_mine(base, size, Kind::SlabBlock)) {
            return;
        }
        unsafe { call_orig_free(base, size, class) };
    }

    unsafe extern "system" fn page_count_map_hook(map: *const u8) {
        if map.is_null() {
            unsafe { call_orig_page_count(map) };
            return;
        }
        // SAFETY: live map passed by the engine.
        let read = unsafe { page_count::Map::at(map) };
        let listed = read.listed();
        let any_geom = GEOM_HOOKS.get().is_some_and(|hooks| {
            read.entries[..listed]
                .iter()
                .any(|e| e.base != 0 && (hooks.contains)(e.base))
        });
        if any_geom && let Some(hooks) = GEOM_HOOKS.get() {
            if let Some(plan) = page_count::decode_geom(&read, |base| {
                INDEX.find(base).is_none() && (hooks.contains)(base)
            }) {
                // Validate/apply the tail trim BEFORE freeing any whole entries
                // so a rejected cut never leaves the map half-released.
                let cut_ok = match plan.cut {
                    Some((cut, keep)) => (hooks.trim_tail)(cut.base, keep),
                    None => true,
                };
                if cut_ok {
                    for e in &plan.whole[..plan.whole_count] {
                        if (hooks.free)(e.base, e.size) {
                            FREES.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    maybe_log_stats();
                    return;
                }
            }
            tracing::warn!(
                count_a = read.count_a,
                count_b = read.count_b,
                pages = read.pages,
                "hybrid_streamed_chunks: unexpected/mixed page-count map with geom entries; passing through"
            );
            unsafe { call_orig_page_count(map) };
            return;
        }
        if read.total() > page_count::MAX_ENTRIES {
            let any_ours = read.entries[..listed]
                .iter()
                .any(|e| e.base != 0 && INDEX.find(e.base).is_some());
            if any_ours {
                tracing::warn!(
                    count_a = read.count_a,
                    count_b = read.count_b,
                    pages = read.pages,
                    "hybrid_streamed_chunks: page-count map exceeds MAX_ENTRIES; passing through"
                );
            }
            unsafe { call_orig_page_count(map) };
            return;
        }
        let any_ours = read.entries[..listed]
            .iter()
            .any(|e| e.base != 0 && INDEX.find(e.base).is_some());
        if !any_ours {
            unsafe { call_orig_page_count(map) };
            return;
        }
        let Some(plan) = page_count::decode(&read) else {
            tracing::warn!(
                "hybrid_streamed_chunks: unexpected page-count map shape; passing through"
            );
            unsafe { call_orig_page_count(map) };
            return;
        };
        let mut whole_bases = [0usize; page_count::MAX_ENTRIES - 1];
        for (dst, e) in whole_bases.iter_mut().zip(&plan.whole[..plan.whole_count]) {
            *dst = e.base;
        }
        let mut gone = [(0usize, 0usize, false, Class::Objects, 0u64); page_count::MAX_ENTRIES - 1];
        let cut_res = with_book_settled(&whole_bases[..plan.whole_count], |book| {
            for e in &plan.whole[..plan.whole_count] {
                let b = book.live.get(&e.base)?;
                if b.kind != Kind::Chunk || pages(b.size) != pages(e.size) {
                    return None;
                }
            }
            let cut_block = book.live.get(&plan.cut.base)?;
            if cut_block.kind != Kind::Chunk || pages(cut_block.size) != pages(plan.cut.size) {
                return None;
            }
            let cut_size = cut_block.size;
            let cut_class = cut_block.class;
            let end = page_end(plan.cut.base, cut_size);
            let first = plan.cut.base + plan.keep;
            let (cut_ranges, cut_bytes) = if let Some(live) = book.live.get_mut(&plan.cut.base) {
                live.size = plan.keep;
                let (ranges, newly) = live.claim_decommit(first, end);
                INDEX.publish_block(
                    plan.cut.base,
                    page_end(plan.cut.base, live.size),
                    live.committed * PAGE,
                    live.class,
                    false,
                );
                (ranges, newly)
            } else {
                (Vec::new(), 0)
            };
            for (slot, e) in gone.iter_mut().zip(&plan.whole[..plan.whole_count]) {
                let b = book.live.remove(&e.base)?;
                INDEX.clear(e.base, b.committed * PAGE);
                *slot = (e.base, b.committed, b.whole, b.class, b.live_bytes());
            }
            if cut_bytes > 0 {
                book.leaving.push(plan.cut.base);
            }
            Some((plan.cut.base, cut_ranges, cut_bytes, cut_class))
        });
        let Some((cut_head, cut_ranges, cut_bytes, cut_class)) = cut_res else {
            unsafe { call_orig_page_count(map) };
            return;
        };
        if cut_bytes > 0 {
            return_pages(cut_head, &cut_ranges);
            sub_live(cut_class, cut_bytes as u64);
            TAIL_DECOMMIT.fetch_add(cut_bytes as u64, Ordering::Relaxed);
            FREES.fetch_add(1, Ordering::Relaxed);
        }
        for &(base, committed, whole, class, live_bytes) in &gone[..plan.whole_count] {
            memory::give(base, committed, whole);
            sub_live(class, live_bytes);
            FREES.fetch_add(1, Ordering::Relaxed);
        }
        maybe_log_stats();
    }

    extern "system" fn heap_free_unowned_hook(pointer: usize, _returns: *const usize) {
        // Console free returns cleanly for pointers inside resource chunks
        // (e.g. an in-place `atArray` growing/resetting inside a Class-A chunk).
        let _ = INDEX.find(pointer).is_some()
            || GEOM_HOOKS.get().is_some_and(|h| (h.contains)(pointer));
    }

    fn heap_free_stub(release: usize, hook: usize, resume: usize) -> Vec<u8> {
        let mut code = Vec::with_capacity(56);
        code.extend_from_slice(&[0x48, 0x8d, 0x4c, 0x24, 0x20]); // lea rcx, [rsp+20h]
        code.extend_from_slice(&[0xff, 0x15, 21, 0, 0, 0]); // call [rip+21] -> slot 32
        code.extend_from_slice(&[0x48, 0x89, 0xf1]); // mov rcx, rsi
        code.extend_from_slice(&[0x48, 0x8d, 0x54, 0x24, 0x48]); // lea rdx, [rsp+48h]
        code.extend_from_slice(&[0xff, 0x15, 15, 0, 0, 0]); // call [rip+15] -> slot 40
        code.extend_from_slice(&[0xff, 0x25, 17, 0, 0, 0]); // jmp  [rip+17] -> slot 48
        code.push(0xcc); // int3
        for slot in [release, hook, resume] {
            code.extend_from_slice(&(slot as u64).to_le_bytes());
        }
        code
    }

    fn call_target(at: usize, bytes: &[u8]) -> Option<usize> {
        let rel = i32::from_le_bytes(bytes.get(1..5)?.try_into().ok()?);
        Some((at + 5).wrapping_add_signed(rel as isize))
    }

    fn jump_target(at: usize, bytes: &[u8]) -> Option<usize> {
        let rel = i32::from_le_bytes(bytes.get(1..5)?.try_into().ok()?);
        Some((at + 5).wrapping_add_signed(rel as isize))
    }

    pub(super) unsafe fn install(base: usize, size: usize, enabled: super::Enabled) -> bool {
        // Verify ALL sites before patching anything (all-or-nothing).
        let checks = [
            &SITE_CHUNK_ALLOC_SLAB_MAP,
            &SITE_CHUNK_ALLOC_DIRECT_MAP,
            &SITE_SLAB_BLOCK_ALLOC,
            &SITE_CHUNK_FREE_SLAB_MAP,
            &SITE_CHUNK_FREE_DIRECT_MAP,
            &SITE_SLAB_BLOCK_FREE,
            &SITE_PAGE_COUNT_MAP,
            &SITE_HEAP_FREE_UNOWNED,
            &SITE_MAP_ALLOC,
        ];
        for site in checks {
            if let Err(why) = unsafe { check_bytes(base, size, site.rva, site.bytes) } {
                tracing::warn!(
                    site = site.name,
                    rva = format_args!("{:#x}", site.rva),
                    why,
                    "hybrid_streamed_chunks: byte verification failed; skipped"
                );
                return false;
            }
        }

        let Some(orig_alloc) = call_target(
            base + SITE_CHUNK_ALLOC_SLAB_MAP.rva,
            SITE_CHUNK_ALLOC_SLAB_MAP.bytes,
        ) else {
            return false;
        };
        let Some(orig_free) = call_target(
            base + SITE_CHUNK_FREE_SLAB_MAP.rva,
            SITE_CHUNK_FREE_SLAB_MAP.bytes,
        ) else {
            return false;
        };
        let Some(orig_page_count) =
            jump_target(base + SITE_PAGE_COUNT_MAP.rva, SITE_PAGE_COUNT_MAP.bytes)
        else {
            return false;
        };
        let Some(orig_map_alloc) = call_target(base + SITE_MAP_ALLOC.rva, SITE_MAP_ALLOC.bytes)
        else {
            return false;
        };
        let heap_free_rel = i32::from_le_bytes(
            SITE_HEAP_FREE_UNOWNED.bytes[6..10]
                .try_into()
                .expect("4 bytes"),
        );
        let heap_free_release =
            (base + SITE_HEAP_FREE_UNOWNED.rva + 10).wrapping_add_signed(heap_free_rel as isize);

        ORIG_CHUNK_ALLOC.store(orig_alloc, Ordering::Release);
        ORIG_CHUNK_FREE.store(orig_free, Ordering::Release);
        ORIG_PAGE_COUNT_MAP.store(orig_page_count, Ordering::Release);
        ORIG_MAP_ALLOC.store(orig_map_alloc, Ordering::Release);
        REGISTRY_LOOKUP.store(base + LOOKUP_RVA, Ordering::Release);
        REGISTRY_TABLE.store(base + REGISTRY_RVA, Ordering::Release);
        REGISTRY_COUNT.store(base + REGISTRY_COUNT_RVA, Ordering::Release);
        TXD_STORE_VTABLE.store(base + TXD_STORE_VTABLE_RVA, Ordering::Release);
        TXD_ENABLED.store(enabled.txd, Ordering::Release);
        GEOM_ENABLED.store(enabled.geom, Ordering::Release);

        let Some(mut arena) = Arena::near(base, size) else {
            tracing::warn!("hybrid_streamed_chunks: no executable memory within rel32 reach");
            return false;
        };

        let mut ok = true;
        // SAFETY: all sites verified above; no title thread running yet.
        unsafe {
            ok &= retarget_call(
                base,
                size,
                &mut arena,
                SITE_CHUNK_ALLOC_SLAB_MAP.rva,
                SITE_CHUNK_ALLOC_SLAB_MAP.bytes.try_into().unwrap(),
                chunk_alloc_hook as *const () as usize,
            )
            .is_ok();
            ok &= retarget_call(
                base,
                size,
                &mut arena,
                SITE_CHUNK_ALLOC_DIRECT_MAP.rva,
                SITE_CHUNK_ALLOC_DIRECT_MAP.bytes.try_into().unwrap(),
                chunk_alloc_hook as *const () as usize,
            )
            .is_ok();
            ok &= retarget_call(
                base,
                size,
                &mut arena,
                SITE_SLAB_BLOCK_ALLOC.rva,
                SITE_SLAB_BLOCK_ALLOC.bytes.try_into().unwrap(),
                slab_block_alloc_hook as *const () as usize,
            )
            .is_ok();
            ok &= retarget_call(
                base,
                size,
                &mut arena,
                SITE_CHUNK_FREE_SLAB_MAP.rva,
                SITE_CHUNK_FREE_SLAB_MAP.bytes.try_into().unwrap(),
                chunk_free_hook as *const () as usize,
            )
            .is_ok();
            ok &= retarget_call(
                base,
                size,
                &mut arena,
                SITE_CHUNK_FREE_DIRECT_MAP.rva,
                SITE_CHUNK_FREE_DIRECT_MAP.bytes.try_into().unwrap(),
                chunk_free_hook as *const () as usize,
            )
            .is_ok();
            ok &= retarget_call(
                base,
                size,
                &mut arena,
                SITE_SLAB_BLOCK_FREE.rva,
                SITE_SLAB_BLOCK_FREE.bytes.try_into().unwrap(),
                slab_block_free_hook as *const () as usize,
            )
            .is_ok();
            ok &= replace_entry(
                base,
                size,
                &mut arena,
                SITE_PAGE_COUNT_MAP.rva,
                SITE_PAGE_COUNT_MAP.bytes,
                page_count_map_hook as *const () as usize,
            )
            .is_ok();
            ok &= retarget_call(
                base,
                size,
                &mut arena,
                SITE_MAP_ALLOC.rva,
                SITE_MAP_ALLOC.bytes.try_into().unwrap(),
                chunk_map_alloc_hook as *const () as usize,
            )
            .is_ok();
            let stub_bytes = heap_free_stub(
                heap_free_release,
                heap_free_unowned_hook as *const () as usize,
                base + HEAP_FREE_RESUME_RVA,
            );
            if let Ok(stub_addr) = arena.emit_bytes(&stub_bytes)
                && let Ok(jmp) = rel_jump(base + SITE_HEAP_FREE_UNOWNED.rva, stub_addr)
            {
                ok &= matches!(poke(base + SITE_HEAP_FREE_UNOWNED.rva, &jmp), Patched::Done);
            } else {
                ok = false;
            }
        }

        if let Err(why) = arena.seal() {
            tracing::error!(
                why,
                "hybrid_streamed_chunks: failed to seal trampoline arena"
            );
            return false;
        }
        tracing::info!(
            ok,
            txd_on_plain_va = enabled.txd,
            geom_on_private_slabs = enabled.geom,
            "hybrid_streamed_chunks: Layer B3 installed (SavageCore/EngineHook a0f91fcef, GPL-3.0-or-later); Class-A + TxdStore on plain VirtualAlloc, non-TxdStore Class-B on private VirtualAlloc2 slabs inside sparse pool"
        );
        ok
    }

    #[cfg(test)]
    pub(super) fn test_alloc_release_and_decommit() {
        let p = alloc_plain(256 * 1024, Class::TxdStaging, Kind::Chunk);
        assert!(!p.is_null());
        let base = p as usize;
        // Touch all pages so commit is materialized.
        unsafe { std::ptr::write_bytes(p.cast::<u8>(), 0x5a, 256 * 1024) };
        assert!(INDEX.find(base).is_some());
        // Partial interior range rounds inward to whole 4 KiB pages.
        assert!(decommit_range((base + 123) as u64, 64 * 1024));
        // Calling again on the exact same range must be a no-op (no double-decommit).
        let before = TXD_DECOMMITTED.load(Ordering::Relaxed);
        assert!(!decommit_range((base + 123) as u64, 64 * 1024));
        assert_eq!(TXD_DECOMMITTED.load(Ordering::Relaxed), before);
        // Overlapping range only decommits the newly covered pages.
        assert!(decommit_range((base + 32 * 1024) as u64, 64 * 1024));
        let delta = TXD_DECOMMITTED.load(Ordering::Relaxed) - before;
        assert_eq!(delta, 32 * 1024);
        assert!(finish_release(release_mine(base, 256 * 1024, Kind::Chunk)));
        assert!(INDEX.find(base).is_none());
    }

    #[cfg(test)]
    pub(super) fn test_tail_give_back() {
        let p = alloc_plain(64 * 1024, Class::Objects, Kind::Chunk);
        assert!(!p.is_null());
        let base = p as usize;
        unsafe { std::ptr::write_bytes(p.cast::<u8>(), 0x11, 64 * 1024) };
        // Give back upper 32 KiB tail.
        assert!(finish_release(release_mine(
            base + 32 * 1024,
            32 * 1024,
            Kind::Chunk
        )));
        // Head is still live and indexed; tail is no longer indexed.
        assert!(INDEX.find(base + 16 * 1024).is_some());
        assert!(INDEX.find(base + 48 * 1024).is_none());
        // Give back remaining 32 KiB head.
        assert!(finish_release(release_mine(base, 32 * 1024, Kind::Chunk)));
        assert!(INDEX.find(base).is_none());
    }
}
#[cfg(test)]
mod tests;
