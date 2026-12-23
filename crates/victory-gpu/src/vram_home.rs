//! Home memory under Vulkan: the ring and class C reservations the title's
//! memory calls ask us to place ([`reserve`], [`ring_place`],
//! [`ring_place_cached`], [`ring_place_bar`]), the bounds they leave
//! ([`ring_inside`], [`vk_ring_bounds`]) and the dirty-page hub the ring
//! shares between the descriptor heap's sync and the VRAM shadow's
//! (`RingDirtyHub`). The arenas themselves are `crate::vk_arenas`'s.

#[cfg(windows)]
use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{Acquire, Release},
};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

#[cfg(windows)]
use ash::vk::BufferCopy;

/// Whether the title's bits ask for class C: write-combined, 2 MiB pages
/// without the 64 KiB-page bit, committed at once (`watch`'s rule for
/// lazy copy-back of private memory, plus the commit).
pub fn class_c(protect: u32, kind: u32) -> bool {
    const WRITECOMBINE: u32 = 0x400;
    const PAGES_64K: u32 = 0x2040_0000;
    const MEM_COMMIT: u32 = 0x1000;
    protect & WRITECOMBINE != 0 && kind & PAGES_64K == 0x2000_0000 && kind & MEM_COMMIT != 0
}

/// `VICTORY_RING_HOME` (launch time, on; `=0` off): the 0x8404 ring split
/// off a placeholder is home memory in the PC's memory at its own address
/// (stage 1, P-C; `stage3-section-views-2026-11-30.md` §4). xmem carves the
/// placeholder and asks [`ring_place`].
pub fn ring_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RING_HOME").is_none_or(|v| v != "0"))
}

/// xmem, for a class C reservation ([`class_c`]) of `size` bytes the title
/// lets us place in `[lowest, highest]`: the address of an arena placed
/// for it, or `None` (then reserved as before).
pub fn reserve(size: usize, lowest: usize, highest: usize) -> Option<usize> {
    if crate::vk_arenas::active() {
        return crate::vk_arenas::place_class_c(size, lowest, highest);
    }
    let _ = (size, lowest, highest);
    None
}

/// stage 1's P-C, for xmem: the title's 0x8404 ring `[at, at + size)`, a hole
/// xmem has just carved out of the title's placeholder, made an arena at
/// exactly that address. False if not placed (xmem then puts the
/// placeholder back).
pub fn ring_place(at: usize, size: usize) -> bool {
    if !ring_on() || size == 0 || at % (64 << 10) != 0 || size % (64 << 10) != 0 {
        return false;
    }
    if crate::backend::on() {
        static VK_RING_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*VK_RING_ON.get_or_init(|| std::env::var("VICTORY_VK_RING_HOME").as_deref() != Ok("0"))
        {
            return false;
        }
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        // SAFETY: `xmem::ring` just released the placeholder at `[at, at + size)`.
        // `MEM_WRITE_WATCH` lets `descriptor.rs` watch the shader-visible
        // descriptor heap inside the ring via hardware PTE dirty bits
        // (`GetWriteWatch`) with zero SEH faults!
        let ptr = unsafe {
            VirtualAlloc(
                at as *mut core::ffi::c_void,
                size,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        if ptr as usize != at {
            if !ptr.is_null() {
                // SAFETY: just allocated above.
                unsafe { VirtualFree(ptr, 0, MEM_RELEASE) };
            }
            tracing::warn!(
                at = format_args!("{at:#x}"),
                size,
                got = format_args!("{:#x}", ptr as usize),
                "vk ring home: VirtualAlloc did not land at ring address; as before"
            );
            return false;
        }
        VK_RING[0].store(at, Relaxed);
        VK_RING[1].store(size, Relaxed);
        victory_mem::committed::note_committed(at as u64, size as u64, PAGE_READWRITE);
        init_vk_ring_dirty_hub(at, size);
        crate::vk_arenas::global().on_ring_placed(at, size);
        return true;
    }
    let _ = (at, size);
    false
}

/// Wave 37: Vulkan Class A ring bounds `[at, len]` (zero when not placed).
static VK_RING: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
/// Wave 41: Vulkan Class C `BarArena` ring-tail bounds `[at, len]` (zero when not placed).
static VK_RING_BAR: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
/// Wave 43: Vulkan Class A `InPlace` cached-garlic (`0x2004`) split bounds `[at, len]`.
static VK_RING_CACHED: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

/// Wave 43: place the `0x2004` CPU-cached garlic split `[at, at + size)` as a
/// Class A `InPlace` (`VK_EXT_external_memory_host`, cached PC RAM) arena under Vulkan.
/// Opt-in (`VICTORY_VK_RING_CACHED=1`) because the GPU reads `0x2004` heavily enough
/// that PCIe reads stall `pres_khr_ms` (run 1394).
pub fn ring_place_cached(at: usize, size: usize) -> bool {
    if crate::vk_arenas::active() && std::env::var("VICTORY_VK_RING_CACHED").as_deref() == Ok("1") {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        // SAFETY: `xmem::ring::carve_once` just released the placeholder over `[at, at + size)`.
        let got = unsafe {
            VirtualAlloc(
                at as *const std::ffi::c_void,
                size,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        if got as usize != at {
            tracing::warn!(
                at = format_args!("{at:#x}"),
                size,
                error = %std::io::Error::last_os_error(),
                "vk ring cached (0x2004): VirtualAlloc at exact address failed"
            );
            return false;
        }
        VK_RING_CACHED[0].store(at, Relaxed);
        VK_RING_CACHED[1].store(size, Relaxed);
        victory_mem::committed::note_committed(at as u64, size as u64, PAGE_READWRITE);
        crate::vk_arenas::global().on_ring_placed(at, size);
        return true;
    }
    let _ = (at, size);
    false
}

/// Wave 41: place the `0x8404` ring tail `[at, at + size)` as a Class C `BarArena`
/// (GDDR7 ReBAR VRAM) under Vulkan.
pub fn ring_place_bar(at: usize, size: usize) -> bool {
    if crate::vk_arenas::active()
        && crate::vk_arenas::class_c_on()
        && std::env::var("VICTORY_VK_RING_BAR").as_deref() != Ok("0")
    {
        if crate::vk_arenas::place_ring_bar(at, size) {
            VK_RING_BAR[0].store(at, Relaxed);
            VK_RING_BAR[1].store(size, Relaxed);
            return true;
        }
    }
    let _ = (at, size);
    false
}

/// Wave 39: `(start, end)` of the Vulkan Class A `MEM_WRITE_WATCH` ring, if placed.
pub(crate) fn vk_ring_bounds() -> Option<(usize, usize)> {
    let len = VK_RING[1].load(Relaxed);
    if len == 0 {
        return None;
    }
    let at = VK_RING[0].load(Relaxed);
    Some((at, at.saturating_add(len)))
}

/// Shared `GetWriteWatch` dirty-page hub for the Vulkan `MEM_WRITE_WATCH` ring.
/// Both `descriptor.rs` (descriptor-heap overlap sync) and `vk_arenas::sync_ring_vram`
/// (contiguous VRAM shadow DMA sync) drain OS dirty bits through this hub so neither
/// consumer ever steals `WRITE_WATCH_FLAG_RESET` dirty bits from the other.
#[cfg(windows)]
struct RingDirtyHub {
    base: usize,
    len: usize,
    pages: usize,
    desc_dirty: Vec<u64>,
    vram_dirty: Vec<u64>,
    ww_buf: Vec<usize>,
    /// Upper bound `[base, desc_drained_end)` most recently drained by
    /// `query_vk_ring_desc_dirty`, and when it was drained, so an immediately
    /// following `take_vk_ring_vram_dirty_spans` can skip re-scanning `[0..27 MiB)`.
    /// Set by [`RingDirtyHub::arm`] and [`RingDirtyHub::disarm`] only.
    desc_drained_end: usize,
    desc_drained_at: Option<std::time::Instant>,
    /// The hooks' feed (`VICTORY_VK_HEAP_FEED` / `VICTORY_VK_HEAP_CHECK`;
    /// `crate::heap_feed`), `None` with both off. Its cover (`pool`, `ring`
    /// = this whole ring, or ranges) is what `drain_os_range` need not ask
    /// the kernel about.
    feed: Option<crate::heap_feed::FeedState>,
    /// `VICTORY_VK_DESC_FEED` / `_CHECK` (victory-mem `desc_feed`): inside
    /// the feed's cover the descriptor sync takes exact ranges (`desc_fed`)
    /// and the verifier's rest (`desc_rest`) instead of `desc_dirty` pages.
    desc_fed: Vec<victory_mem::Range>,
    desc_rest: Vec<victory_mem::Range>,
    /// H24 Cut 1 / H26 Part 2: the ring write-watch sequence
    /// (`victory_vk::submit::ring_ww_seq`) the latest whole-ring drain of
    /// the `vk-ring-ww` helper read before its `GetWriteWatch`
    /// ([`ring_prefetch_kick`]; 0: none yet). Only grows.
    prefetched_seq: u64,
}

/// Ranked `Hub` (T2.3 v2, `victory_vk::lockrank`): its holder's thread id is
/// in the pipe's hang dump. Taken under the submitter's `st` (the release's
/// ring sync); nothing that takes a lower rank is called under it.
#[cfg(windows)]
static VK_RING_DIRTY_HUB: victory_vk::lockrank::Ranked<Option<RingDirtyHub>> =
    victory_vk::lockrank::Ranked::new(victory_vk::lockrank::Rank::Hub, None);

/// Whether the hub's `desc_drained_*` hold a drain. Written under the hub's
/// lock only; [`clear_vk_ring_ww_cache`] reads it without: a sync that came
/// before the clear let go of the lock after it wrote `true`, so the clear
/// sees that, and `false` means there is nothing to clear.
#[cfg(windows)]
static DESC_DRAIN_ARMED: AtomicBool = AtomicBool::new(false);

#[cfg(windows)]
const RING_OS_PAGE: usize = 4096;

#[cfg(windows)]
fn init_vk_ring_dirty_hub(at: usize, size: usize) {
    let pages = size.div_ceil(RING_OS_PAGE);
    let words = pages.div_ceil(64);
    let mut g = VK_RING_DIRTY_HUB.lock();
    *g = Some(RingDirtyHub {
        base: at,
        len: size,
        pages,
        desc_dirty: vec![0u64; words],
        vram_dirty: vec![0u64; words],
        ww_buf: vec![0usize; pages.max(1)],
        desc_drained_end: 0,
        desc_drained_at: None,
        feed: crate::heap_feed::FeedState::new(at as u64, size as u64),
        desc_fed: Vec::new(),
        desc_rest: Vec::new(),
        prefetched_seq: 0,
    });
    DESC_DRAIN_ARMED.store(false, Release);
}

#[cfg(windows)]
impl RingDirtyHub {
    /// The descriptor sync just drained `[base, end)`: the next take may
    /// leave that part out.
    fn arm(&mut self, end: usize) {
        self.desc_drained_end = end;
        self.desc_drained_at = Some(std::time::Instant::now());
        DESC_DRAIN_ARMED.store(true, Release);
    }

    /// The next take asks the kernel about the whole ring.
    fn disarm(&mut self) {
        self.desc_drained_end = 0;
        self.desc_drained_at = None;
        DESC_DRAIN_ARMED.store(false, Release);
    }

    fn drain_os_range(&mut self, from: usize, to: usize) {
        let f = (from & !(RING_OS_PAGE - 1)).max(self.base);
        let t = to
            .saturating_add(RING_OS_PAGE - 1)
            .min(self.base.saturating_add(self.len))
            & !(RING_OS_PAGE - 1);
        if f >= t {
            return;
        }
        let Some(mut feed) = self.feed.take() else {
            self.ww_range(f, t, None);
            return;
        };
        // The heap feed (`crate::heap_feed`): the kernel is asked about the
        // parts the plan says (all of it unless the feed covers some), the
        // fed pages are marked, and the check compares.
        let (f, t) = if feed.wants_full() {
            (self.base, self.base + self.len)
        } else {
            (f, t)
        };
        let plan = feed.plan(f as u64, t as u64);
        // The descriptor sync's use of the feed: the page marks this drain
        // makes in the cover are undone below (it takes ranges there).
        let desc_snap = victory_mem::desc_feed::desc_wanted().then(|| self.desc_dirty.clone());
        let mut os = Vec::new();
        for a in &plan.ask {
            let keep = plan.keep_os_pages.then_some(&mut os);
            self.ww_range(a.start as usize, a.end as usize, keep);
        }
        let mut again = Vec::new();
        feed.take(
            &plan,
            (f as u64, t as u64),
            self.pages,
            &mut self.desc_dirty,
            &mut self.vram_dirty,
            |r| again.push(r),
        );
        let lost = !again.is_empty() || feed.last_lost();
        for r in again {
            self.ww_range(r.start as usize, r.end as usize, Some(&mut os));
        }
        if let Some(snap) = desc_snap
            && let Some(split) = feed.desc_split(&plan, &os, lost)
        {
            for c in feed.cover() {
                let p0 = ((c.start - self.base as u64) / RING_OS_PAGE as u64) as usize;
                let p1 =
                    (((c.end - self.base as u64) / RING_OS_PAGE as u64) as usize).min(self.pages);
                victory_mem::desc_feed::restore_bits(&mut self.desc_dirty, &snap, p0, p1);
            }
            self.desc_fed.extend(split.fed);
            self.desc_rest.extend(split.rest);
            for v in [&mut self.desc_fed, &mut self.desc_rest] {
                if v.len() > 4096 {
                    victory_mem::heap_feed::coalesce(v, 0);
                }
            }
        }
        if plan.keep_os_pages {
            feed.note_rest(&os);
            // SAFETY: `[base, base + len)` is the ring's own committed
            // `MEM_WRITE_WATCH` allocation, never let go.
            unsafe { feed.check(&os) };
        }
        feed.report();
        self.feed = Some(feed);
    }

    /// `GetWriteWatch` (with reset) over `[f, t)` (OS-page aligned, inside
    /// the ring): every page written is marked in both bitmaps, and its index
    /// pushed to `os` if given.
    fn ww_range(&mut self, f: usize, t: usize, mut os: Option<&mut Vec<usize>>) {
        use windows_sys::Win32::System::Memory::GetWriteWatch;
        const WRITE_WATCH_FLAG_RESET: u32 = 1;
        if f >= t {
            return;
        }
        let max_pages = (t - f) / RING_OS_PAGE;
        let mut count = max_pages.min(self.ww_buf.len());
        let mut gran = 0u32;
        // SAFETY: `[f, t)` lies inside our `MEM_WRITE_WATCH` ring;
        // `ww_buf` has `pages` slots of `usize` (same layout as `*mut c_void`).
        let rc = unsafe {
            GetWriteWatch(
                WRITE_WATCH_FLAG_RESET,
                f as *const core::ffi::c_void,
                t - f,
                self.ww_buf.as_mut_ptr() as *mut *mut core::ffi::c_void,
                &mut count,
                &mut gran,
            )
        };
        if rc != 0 || count == 0 {
            return;
        }
        let step_pages = (gran as usize).max(RING_OS_PAGE) / RING_OS_PAGE;
        for &pa in &self.ww_buf[..count] {
            if pa < self.base {
                continue;
            }
            let p0 = (pa - self.base) / RING_OS_PAGE;
            let p1 = (p0 + step_pages).min(self.pages);
            for p in p0..p1 {
                let w = p >> 6;
                let bit = 1u64 << (p & 63);
                self.desc_dirty[w] |= bit;
                self.vram_dirty[w] |= bit;
            }
            if let Some(os) = os.as_deref_mut() {
                os.extend(p0..p1);
            }
        }
    }

    fn drain_os(&mut self) {
        self.drain_os_range(self.base, self.base.saturating_add(self.len));
    }
}

/// Wave 119: when `VICTORY_VK_RING_SINGLE_WW` is on (default ON),
/// `sync_heaps_vk`'s `GetWriteWatch` drains the entire `[0..174 MiB)` ring once
/// per ECL (populating both `desc_dirty` and `vram_dirty`), so the immediately
/// following `take_vk_ring_vram_dirty_spans` in the same ECL skips its second
/// kernel `GetWriteWatch` syscall completely.
#[cfg(windows)]
fn ring_single_ww() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_RING_SINGLE_WW").map_or(true, |v| v.trim() != "0"))
}

/// Drains OS write-watch bits and reports dirty ranges overlapping `[o_from, o_to)`
/// to `descriptor.rs`, clearing only `desc_dirty` for those pages (leaving `vram_dirty` intact).
/// When `drain_full` is true (called on ECL entry after the title has closed the
/// command list) and `VICTORY_VK_RING_SINGLE_WW` is enabled, drains the entire
/// ring in one `GetWriteWatch` syscall so `take_vk_ring_vram_dirty_spans` needs
/// no second syscall in the same ECL.
#[cfg(windows)]
/// The written ranges of `[o_from, o_to)` for the descriptor sync, each
/// with its kind ([`DESC_PAGE`], [`DESC_FED`], [`DESC_REST`]).
///
/// T2.3 v2 (`STRUCTURAL-REWRITES-PLAN-2026-12-08` §3.2 A6): the ranges are
/// collected under the hub lock and `on_range` runs after it is dropped.
/// The sync's callback takes the descriptor locks (`VIEWS`, the reverse
/// map), while a release on `vk-pipe-submit` takes the hub under the
/// submitter's lock (its ring sync): calling back under the hub was the
/// reverse order (candidate cycle C1).
pub(crate) fn query_vk_ring_desc_dirty(
    o_from: usize,
    o_to: usize,
    drain_full: bool,
    mut on_range: impl FnMut(usize, usize, u8),
) {
    thread_local! {
        /// The ranges of the last query (kept for their capacity).
        static RANGES: std::cell::Cell<Vec<(usize, usize, u8)>> =
            const { std::cell::Cell::new(Vec::new()) };
    }
    if o_from >= o_to {
        return;
    }
    // Taken out (not borrowed): a callback that queries again starts empty.
    let mut ranges = RANGES.with(std::cell::Cell::take);
    ranges.clear();
    collect_vk_ring_desc_dirty(o_from, o_to, drain_full, &mut ranges);
    for &(from, to, kind) in &ranges {
        on_range(from, to, kind);
    }
    RANGES.with(|r| r.set(ranges));
}

/// [`query_vk_ring_desc_dirty`]'s part under the hub lock: the ranges, in
/// the order the callback was called before v2.
#[cfg(windows)]
fn collect_vk_ring_desc_dirty(
    o_from: usize,
    o_to: usize,
    drain_full: bool,
    out: &mut Vec<(usize, usize, u8)>,
) {
    let mut on_range = |from: usize, to: usize, kind: u8| out.push((from, to, kind));
    let t_lock = std::time::Instant::now();
    let mut g = VK_RING_DIRTY_HUB.lock();
    RING_HUB_WAIT_NS.fetch_add(t_lock.elapsed().as_nanos() as u64, Relaxed);
    let Some(hub) = g.as_mut() else {
        return;
    };
    let ring_end = hub.base.saturating_add(hub.len);
    let t_ww = std::time::Instant::now();
    if drain_full && ring_single_ww() {
        hub.drain_os();
        hub.arm(ring_end);
        RING_WW[RW_DESC_FULL].fetch_add(1, Relaxed);
        RING_WW_NS[RW_DESC_FULL].fetch_add(t_ww.elapsed().as_nanos() as u64, Relaxed);
    } else {
        hub.drain_os_range(o_from, o_to);
        if o_from <= hub.base && o_to > hub.base {
            hub.arm(o_to.min(ring_end) & !(RING_OS_PAGE - 1));
        }
        RING_WW[RW_DESC_RANGE].fetch_add(1, Relaxed);
        RING_WW_NS[RW_DESC_RANGE].fetch_add(t_ww.elapsed().as_nanos() as u64, Relaxed);
    }
    let f = o_from.max(hub.base);
    let t = o_to.min(ring_end);
    if f >= t {
        return;
    }
    let p_start = (f - hub.base) / RING_OS_PAGE;
    let p_end = (t - hub.base).div_ceil(RING_OS_PAGE).min(hub.pages);
    let w_start = p_start >> 6;
    let w_end = p_end.div_ceil(64);
    for w in w_start..w_end {
        let mut mask = !0u64;
        if w == w_start {
            mask &= !0u64 << (p_start & 63);
        }
        if w + 1 == w_end && (p_end & 63) != 0 {
            mask &= (1u64 << (p_end & 63)) - 1;
        }
        let mut bits = hub.desc_dirty[w] & mask;
        if bits == 0 {
            continue;
        }
        hub.desc_dirty[w] &= !bits;
        while bits != 0 {
            let b = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let p = (w << 6) + b;
            let pa = hub.base + p * RING_OS_PAGE;
            let pf = pa.max(f);
            let pt = (pa + RING_OS_PAGE).min(t);
            if pf < pt {
                on_range(pf, pt, DESC_PAGE);
            }
        }
    }
    // The feed's exact ranges (and the verifier's rest) inside `[f, t)`;
    // what lies outside waits for a query over it.
    let within = victory_mem::Range {
        start: f as u64,
        end: t as u64,
    };
    for (v, kind) in [
        (&mut hub.desc_fed, DESC_FED),
        (&mut hub.desc_rest, DESC_REST),
    ] {
        if v.is_empty() {
            continue;
        }
        victory_mem::heap_feed::coalesce(v, 0);
        let inside = victory_mem::desc_feed::intersect(v, &[within]);
        *v = victory_mem::heap_feed::subtract(v, &[within]);
        for r in inside {
            on_range(r.start as usize, r.end as usize, kind);
        }
    }
}

/// vk-take-pin-batch: the ring's write-watch drains by who asked and how
/// (counts and ns since the last [`ring_ww_line`]): the descriptor sync's
/// whole-ring drain (`VICTORY_VK_RING_SINGLE_WW` with the take's narrowing
/// off) or range drain, and the VRAM copy's use of the descriptor drain
/// (no syscall), drain of the rest after it, or whole drain.
#[cfg(windows)]
const RW_DESC_FULL: usize = 0;
#[cfg(windows)]
const RW_DESC_RANGE: usize = 1;
#[cfg(windows)]
const RW_VRAM_CACHED: usize = 2;
#[cfg(windows)]
const RW_VRAM_REST: usize = 3;
#[cfg(windows)]
const RW_VRAM_FULL: usize = 4;
/// H24 Cut 1: the VRAM copy used the `vk-ring-ww` helper's drain (no
/// syscall on `vk-pipe-submit`); counted with the helper's own drain time.
#[cfg(windows)]
const RW_VRAM_PREFETCH: usize = 5;
#[cfg(windows)]
static RING_WW: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
#[cfg(windows)]
static RING_WW_NS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// vk-sync-page-fast: ns the descriptor sync's queries waited for the hub
/// lock (a VRAM copy's whole-ring drain holds it), since the last line.
#[cfg(windows)]
static RING_HUB_WAIT_NS: AtomicU64 = AtomicU64::new(0);

/// The ring drains since the last call, for the descriptor sync's 10 s line:
/// `desc=full/range vram=cached/rest/full`, each `count:ms`.
#[cfg(windows)]
pub(crate) fn ring_ww_line() -> String {
    let c: [u64; 6] = std::array::from_fn(|i| RING_WW[i].swap(0, Relaxed));
    let ms: [f64; 6] = std::array::from_fn(|i| RING_WW_NS[i].swap(0, Relaxed) as f64 / 1e6);
    let hub_wait = RING_HUB_WAIT_NS.swap(0, Relaxed) as f64 / 1e6;
    format!(
        "desc=full {}:{:.0}ms/range {}:{:.0}ms vram=cached {}:{:.0}ms/rest {}:{:.0}ms/full {}:{:.0}ms/prefetch {}:{:.0}ms desc_hub_wait={:.0}ms {}",
        c[0],
        ms[0],
        c[1],
        ms[1],
        c[2],
        ms[2],
        c[3],
        ms[3],
        c[4],
        ms[4],
        c[5],
        ms[5],
        hub_wait,
        prefetch_report()
    )
}

/// H24 Cut 1 (`VICTORY_VK_RING_WW_ASYNC`, on by default; `=0` / `off` off):
/// the VRAM ring copy's whole-ring `GetWriteWatch` (run 2420: 2,000 a 10 s,
/// ~0.45 ms each, ~900 ms on `vk-pipe-submit` inside the release hook) runs
/// on the `vk-ring-ww` helper ([`ring_prefetch_kick`], from the submitter's
/// `set_ring_prefetch_hook`); the hook's take then turns the drained bits
/// into spans with no syscall ([`take_vk_ring_vram_dirty_spans_prefetched`]).
///
/// **H26 Part 2: when the drain starts.** H24 kicked it at the start of the
/// release's memory half, a few µs before the hook's take, so the take
/// waited for nearly all of it (720p: `ring_ww_wait_ms` 1,136 of `ww_ms`
/// 1,159 / 10 s; 4K: 597 of 610). Now each flush is stamped
/// (`victory_vk::submit::ring_ww_seq`) on the title's thread as it goes to
/// the pipe, and the drain starts there ([`RingPrefetch::Early`]): it runs
/// while `vk-pipe-submit` is still busy with the flush before it. A drain
/// covers every list stamped before it read the sequence; the release asks
/// for a drain covering the newest stamp of any list the submitter has
/// ([`RingPrefetch::Release`], `need`), and only kicks one itself when no
/// drain asked for since covers it (a list executed off the pipe).
///
/// **Why it is sound.** A drain only moves the kernel's write-watch bits
/// into both bitmaps (`desc_dirty`, `vram_dirty`); nothing is lost whoever
/// drains, when: the bits stay in `vram_dirty` until a VRAM take turns them
/// into spans. A list is stamped once every ring byte it reads is written
/// (the title writes a list's ring data before it executes the list; the
/// stamp is taken after the flush that carries the list left the title's
/// `ExecuteCommandLists`), and a drain reads the sequence (`SeqCst`) right
/// before its `GetWriteWatch`, under the hub lock: a drain that read at
/// least a list's stamp saw that list's pages, so they were in `vram_dirty`
/// when it finished. The take of a release may skip its own syscall when
/// the hub's latest drain read at least `need`: every page of every list of
/// the pump is then in `vram_dirty`, or was taken by an earlier take whose
/// copy the card runs first (every batch waits for the last ring DMA on the
/// transfer timeline), exactly as before. A page written after the drain
/// is a later take's (its kernel bit stays set). A take whose drain is not
/// done in [`prefetch_wait`] drains itself, as before.
///
/// **Locks.** The helper takes only the hub (a leaf) and the prefetch
/// state's own mutex, never both at once; the take waits on the prefetch
/// state (holding the submitter's `st`, which no hub holder waits for). An
/// early kick (a title thread, maybe under the pipe's lock) takes only the
/// prefetch state's mutex.
#[cfg(windows)]
pub(crate) fn ring_ww_async() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("VICTORY_VK_RING_WW_ASYNC")
                .as_deref()
                .map(str::trim),
            Ok("0") | Ok("off")
        )
    })
}

/// The longest a take waits for its prefetch before draining itself:
/// `VICTORY_VK_RING_WW_WAIT_US`, default 2,000 (was 100 ms: a helper not
/// yet scheduled on a busy CPU held `vk-pipe-submit` 10-25 ms, run 2420).
#[cfg(windows)]
fn prefetch_wait() -> std::time::Duration {
    static W: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
    *W.get_or_init(|| {
        let us = std::env::var("VICTORY_VK_RING_WW_WAIT_US")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(2_000);
        std::time::Duration::from_micros(us)
    })
}

/// The prefetch requests: the last generation asked for and the last one
/// drained (the helper drains the latest asked, so `done` may skip some);
/// the ring write-watch sequence when the last drain was asked for (that
/// drain covers every stamp up to it) and the one the last finished drain
/// read before its `GetWriteWatch`.
#[cfg(windows)]
struct Prefetch {
    req: u64,
    done: u64,
    req_seq: u64,
    done_seq: u64,
}

#[cfg(windows)]
static PREFETCH: std::sync::Mutex<Prefetch> = std::sync::Mutex::new(Prefetch {
    req: 0,
    done: 0,
    req_seq: 0,
    done_seq: 0,
});
#[cfg(windows)]
static PREFETCH_CV: std::sync::Condvar = std::sync::Condvar::new();
/// The ring write-watch sequence the current release's take needs a drain
/// of (0: none; [`RingPrefetch::Release`]'s `need`). Set and taken on the
/// releasing thread, under `st`.
#[cfg(windows)]
static PREFETCH_NEED: AtomicU64 = AtomicU64::new(0);
/// `[release kicks, helper drains, ns in them, takes that used a prefetch,
/// ns takes waited for one, takes whose wait ran out, early kicks (H26),
/// takes whose drain was done already (H26)]` since the last line.
#[cfg(windows)]
static PREFETCH_DIAG: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

#[cfg(windows)]
fn prefetch_lock() -> std::sync::MutexGuard<'static, Prefetch> {
    PREFETCH.lock().unwrap_or_else(|p| p.into_inner())
}

/// The prefetch's part of the ring line (and zeroes it).
#[cfg(windows)]
fn prefetch_report() -> String {
    let d: [u64; 8] = std::array::from_fn(|i| PREFETCH_DIAG[i].swap(0, Relaxed));
    format!(
        "ww_async=on={} kicks={} early_kicks={} drains={} drain_ms={:.0} used={} ready={} ring_ww_wait_ms={:.1} timeouts={} wait_cap_us={}",
        ring_ww_async(),
        d[0],
        d[6],
        d[1],
        d[2] as f64 / 1e6,
        d[3],
        d[7],
        d[4] as f64 / 1e6,
        d[5],
        prefetch_wait().as_micros()
    )
}

/// The `vk-ring-ww` helper, started once; `false` if it could not start.
#[cfg(windows)]
fn prefetch_helper() -> bool {
    static STARTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *STARTED.get_or_init(|| {
        std::thread::Builder::new()
            .name("vk-ring-ww".into())
            .spawn(prefetch_loop)
            .map_err(
                |e| tracing::warn!(error = %e, "vk ring: no vk-ring-ww helper; drains stay inline"),
            )
            .is_ok()
    })
}

#[cfg(windows)]
fn prefetch_loop() {
    // `vk-pipe-submit` waits on this thread: at the gating chain's priority
    // (`VICTORY_VK_SUBMIT_PRIO`, default HIGHEST), not NORMAL under the
    // title's job threads (run 2420: 10-25 ms waits on a busy CPU).
    victory_vk::raise_gating_thread();
    loop {
        // The card-feeding priority (`VICTORY_VK_FEED_PRIO`, vk-record-idle).
        victory_vk::feed_prio::apply(victory_vk::submit_thread_priority());
        let gen_ = {
            let mut g = prefetch_lock();
            while g.req <= g.done {
                g = PREFETCH_CV.wait(g).unwrap_or_else(|p| p.into_inner());
            }
            g.req
        };
        let t = std::time::Instant::now();
        let seq = {
            let mut h = VK_RING_DIRTY_HUB.lock();
            // H26: the sequence first (`SeqCst`), then the kernel's bits:
            // every list stamped up to `seq` wrote its pages before this.
            let seq = victory_vk::submit::ring_ww_seq();
            if let Some(hub) = h.as_mut() {
                hub.drain_os();
                hub.prefetched_seq = hub.prefetched_seq.max(seq);
            }
            seq
        };
        let ns = t.elapsed().as_nanos() as u64;
        PREFETCH_DIAG[1].fetch_add(1, Relaxed);
        PREFETCH_DIAG[2].fetch_add(ns, Relaxed);
        RING_WW[RW_VRAM_PREFETCH].fetch_add(1, Relaxed);
        RING_WW_NS[RW_VRAM_PREFETCH].fetch_add(ns, Relaxed);
        {
            let mut g = prefetch_lock();
            g.done = gen_;
            g.done_seq = g.done_seq.max(seq);
        }
        PREFETCH_CV.notify_all();
    }
}

/// Whether drains go to the helper (on, a ring, the helper running).
#[cfg(windows)]
fn prefetch_active() -> bool {
    ring_ww_async() && VK_RING[1].load(Relaxed) != 0 && prefetch_helper()
}

/// Asks the helper for a drain that covers every stamp up to the sequence
/// now, unless one asked for since covers `need`. Whether it asked.
#[cfg(windows)]
fn prefetch_request(need: u64) -> bool {
    let mut g = prefetch_lock();
    if g.req_seq >= need {
        return false;
    }
    g.req += 1;
    // Read under the lock: a drain asked for later reads a later sequence.
    g.req_seq = victory_vk::submit::ring_ww_seq();
    drop(g);
    PREFETCH_CV.notify_all();
    true
}

/// The submitter's hook (`victory_vk::submit::set_ring_prefetch_hook`):
/// [`RingPrefetch::Early`] as a flush goes to the pipe (a drain for it
/// starts now), [`RingPrefetch::Release`] at the start of each release's
/// memory half (`want` when it syncs the ring; a drain that covers `need`
/// is asked for unless one already is, and noted for the release's take,
/// or none is). Never blocks; takes only the prefetch state's mutex.
#[cfg(windows)]
pub(crate) fn ring_prefetch_kick(k: RingPrefetch) {
    match k {
        RingPrefetch::Early { stamp } => {
            if prefetch_active() && prefetch_request(stamp) {
                PREFETCH_DIAG[6].fetch_add(1, Relaxed);
            }
        }
        RingPrefetch::Release { want, need } => {
            if !want || need == 0 || !prefetch_active() {
                PREFETCH_NEED.store(0, Relaxed);
                return;
            }
            if prefetch_request(need) {
                PREFETCH_DIAG[0].fetch_add(1, Relaxed);
            }
            PREFETCH_NEED.store(need, Relaxed);
        }
    }
}

#[cfg(windows)]
use victory_vk::submit::RingPrefetch;

/// [`take_vk_ring_vram_dirty_spans_for`] for the release hook: waits (at most
/// [`prefetch_wait`]) for a drain that covers this release's `need`, then
/// takes the spans with no syscall of its own; with none asked (or the wait
/// run out), as before. Also returns the ns it waited.
#[cfg(windows)]
pub(crate) fn take_vk_ring_vram_dirty_spans_prefetched() -> (Vec<BufferCopy>, u64) {
    let need = PREFETCH_NEED.swap(0, Relaxed);
    if need == 0 {
        return (take_vk_ring_vram_dirty_spans_for(0), 0);
    }
    let t = std::time::Instant::now();
    let ready = {
        let mut g = prefetch_lock();
        if g.done_seq >= need {
            PREFETCH_DIAG[7].fetch_add(1, Relaxed);
        }
        while g.done_seq < need {
            let left = prefetch_wait().saturating_sub(t.elapsed());
            if left.is_zero() {
                break;
            }
            g = PREFETCH_CV
                .wait_timeout(g, left)
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
        g.done_seq >= need
    };
    let waited = t.elapsed().as_nanos() as u64;
    PREFETCH_DIAG[4].fetch_add(waited, Relaxed);
    if !ready {
        PREFETCH_DIAG[5].fetch_add(1, Relaxed);
    }
    (
        take_vk_ring_vram_dirty_spans_for(if ready { need } else { 0 }),
        waited,
    )
}

/// A whole written page (the write watch's, or outside the feed's cover).
pub(crate) const DESC_PAGE: u8 = 0;
/// An exact range the heap feed announced (`VICTORY_VK_DESC_FEED`).
pub(crate) const DESC_FED: u8 = 1;
/// The verifier's rest: written bytes no held range covers
/// (`VICTORY_VK_DESC_FEED_CHECK`); a record that changed there is reported.
pub(crate) const DESC_REST: u8 = 2;
/// A whole written page (the write watch's) that no descriptor-table hook
/// named (`VICTORY_VK_DESC_RING_HOOK_VERIFY`; `crate::desc_ring_hook`):
/// synced as [`DESC_PAGE`], its changed records counted.
pub(crate) const DESC_MISS: u8 = 3;

/// Clears any cached `RING_SINGLE_WW` drain at the end of an ECL so a held-back
/// graphics ECL can never leave `desc_drained_end` armed for a subsequent ECL
/// on another queue (which would skip `GetWriteWatch` and read stale dynamic
/// ring buffers). Every ECL's end comes here, and a release may hold the hub
/// over a `GetWriteWatch` of the ring: no lock when nothing is armed, as with
/// `VICTORY_VK_DESC_RING_NO_WW` (on), where the sync drains nothing.
#[cfg(windows)]
pub(crate) fn clear_vk_ring_ww_cache() {
    if !DESC_DRAIN_ARMED.load(Acquire) {
        return;
    }
    let mut g = VK_RING_DIRTY_HUB.lock();
    if let Some(hub) = g.as_mut() {
        hub.disarm();
    }
}

/// Drains OS write-watch bits and returns the coalesced dirty spans for the
/// contiguous VRAM ring shadow, clearing `vram_dirty` (leaving `desc_dirty`
/// intact): each as the copy it asks for, at one offset from the ring's base
/// in both buffers.
#[cfg(all(windows, test))]
pub(crate) fn take_vk_ring_vram_dirty_spans() -> Vec<BufferCopy> {
    take_vk_ring_vram_dirty_spans_for(0)
}

/// `take_vk_ring_vram_dirty_spans`; `need` (non-zero): the ring
/// write-watch sequence a whole-ring drain of the `vk-ring-ww` helper must
/// have read for this take (H24 Cut 1 / H26, [`ring_ww_async`]): when the
/// hub's latest one did, the kernel is not asked again.
#[cfg(windows)]
fn take_vk_ring_vram_dirty_spans_for(need: u64) -> Vec<BufferCopy> {
    let mut g = VK_RING_DIRTY_HUB.lock();
    let Some(hub) = g.as_mut() else {
        return Vec::new();
    };
    let skip_desc_ww = {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("VICTORY_VK_RING_SKIP_DESC_WW").map_or(true, |v| v != "0"))
    };
    let end = hub.base.saturating_add(hub.len);
    let t_ww = std::time::Instant::now();
    let path = if need != 0 && hub.prefetched_seq >= need {
        // H24 Cut 1 / H26: the helper drained the whole ring after every
        // list of this pump was stamped (`ring_ww_async`): every page they
        // need is in `vram_dirty` already (or was taken before).
        hub.disarm();
        PREFETCH_DIAG[3].fetch_add(1, Relaxed);
        RW_VRAM_CACHED
    } else if ring_single_ww()
        && hub.desc_drained_end >= end
        && hub
            .desc_drained_at
            .is_some_and(|t| t.elapsed() < std::time::Duration::from_millis(10))
    {
        // Already drained the entire `[0..174 MiB)` ring on this ECL entry in
        // `query_vk_ring_desc_dirty`; consume `vram_dirty` with zero syscall!
        hub.disarm();
        RW_VRAM_CACHED
    } else if skip_desc_ww
        && hub.desc_drained_end > hub.base
        && hub.desc_drained_end < end
        && hub
            .desc_drained_at
            .is_some_and(|t| t.elapsed() < std::time::Duration::from_millis(10))
    {
        let start = hub.desc_drained_end;
        hub.disarm();
        hub.drain_os_range(start, end);
        RW_VRAM_REST
    } else {
        hub.disarm();
        hub.drain_os();
        RW_VRAM_FULL
    };
    RING_WW[path].fetch_add(1, Relaxed);
    RING_WW_NS[path].fetch_add(t_ww.elapsed().as_nanos() as u64, Relaxed);
    // Pages `[from, to)`.
    let span = |from: usize, to: usize| {
        let at = (from * RING_OS_PAGE) as u64;
        BufferCopy {
            src_offset: at,
            dst_offset: at,
            size: ((to - from) * RING_OS_PAGE) as u64,
        }
    };
    let mut spans = Vec::new();
    let mut run_start: Option<usize> = None;
    let mut run_end: usize = 0;
    for (w, slot) in hub.vram_dirty.iter_mut().enumerate() {
        let mut bits = *slot;
        if bits == 0 {
            if let Some(s) = run_start.take() {
                spans.push(span(s, run_end));
            }
            continue;
        }
        *slot = 0;
        // Fast path: all 64 pages in this word are dirty.
        if bits == !0u64 {
            let p0 = w << 6;
            let p1 = (p0 + 64).min(hub.pages);
            match run_start {
                Some(_) if run_end == p0 => run_end = p1,
                Some(s) => {
                    spans.push(span(s, run_end));
                    run_start = Some(p0);
                    run_end = p1;
                }
                None => {
                    run_start = Some(p0);
                    run_end = p1;
                }
            }
            continue;
        }
        while bits != 0 {
            let b = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let p = (w << 6) + b;
            if p >= hub.pages {
                break;
            }
            match run_start {
                Some(_) if run_end == p => run_end = p + 1,
                Some(s) => {
                    spans.push(span(s, run_end));
                    run_start = Some(p);
                    run_end = p + 1;
                }
                None => {
                    run_start = Some(p);
                    run_end = p + 1;
                }
            }
        }
    }
    if let Some(s) = run_start {
        spans.push(span(s, run_end));
    }
    spans
}

/// Tests of the runtime's side (`victory-hle`'s xmem): plain memory
/// `[at, at + len)` stands for the ring's arena ([`ring_inside`] says so);
/// `len` 0 ends it.
#[doc(hidden)]
pub fn ring_home_pretend(at: usize, len: usize) {
    PRETEND[0].store(at, Relaxed);
    PRETEND[1].store(len, Relaxed);
}

static PRETEND: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

/// Whether any of `[at, at + len)` is the ring's arena.
pub fn ring_inside(at: usize, len: usize) -> bool {
    let p = PRETEND[1].load(Relaxed);
    if p != 0 {
        let from = PRETEND[0].load(Relaxed);
        if at < from + p && from < at.saturating_add(len) {
            return true;
        }
    }
    let vlen = VK_RING[1].load(Relaxed);
    if vlen != 0 {
        let from = VK_RING[0].load(Relaxed);
        if at < from + vlen && from < at.saturating_add(len) {
            return true;
        }
    }
    let blen = VK_RING_BAR[1].load(Relaxed);
    if blen != 0 {
        let from = VK_RING_BAR[0].load(Relaxed);
        if at < from + blen && from < at.saturating_add(len) {
            return true;
        }
    }
    let clen = VK_RING_CACHED[1].load(Relaxed);
    if clen != 0 {
        let from = VK_RING_CACHED[0].load(Relaxed);
        if at < from + clen && from < at.saturating_add(len) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Any part of a range in the ring's arena counts, up to its last byte
    /// and no further; a length of 0 ends it. (`xmem`'s tests use the same
    /// stand-in, in their own process.) No allocation has such an address.
    #[test]
    fn serial_ring_inside_is_any_overlap_with_the_arena() {
        let (at, len) = (0x00f0_0000_0000_0000usize, 0x10_0000usize);
        ring_home_pretend(at, len);
        for (from, bytes, inside) in [
            (at, len, true),
            (at + 0x100, 1, true),
            (at + len - 1, 1, true),
            (at + len, 0x1000, false),
            (at - 0x1000, 0x1000, false),
            (at - 0x1000, 0x1001, true),
            (at - 0x1000, len + 0x2000, true),
            // To the end of the address space: no wrap to its start.
            (at - 1, usize::MAX, true),
            (at + len, usize::MAX, false),
        ] {
            assert_eq!(ring_inside(from, bytes), inside, "{from:#x} + {bytes:#x}");
        }
        ring_home_pretend(0, 0);
        assert!(!ring_inside(at, len));
    }

    #[cfg(windows)]
    static SERIAL_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// A `MEM_WRITE_WATCH` allocation that is the hub's ring while it lives
    /// (hold [`SERIAL_LOCK`]), taken once so that it starts clean.
    #[cfg(windows)]
    struct WatchedRing {
        base: usize,
    }

    #[cfg(windows)]
    impl WatchedRing {
        fn new(len: usize) -> WatchedRing {
            use windows_sys::Win32::System::Memory::{
                MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
            };
            const MEM_WRITE_WATCH: u32 = 0x0020_0000;
            // SAFETY: a fresh private allocation, freed when this drops.
            let base = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    len,
                    MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                    PAGE_READWRITE,
                )
            } as usize;
            assert_ne!(base, 0);
            init_vk_ring_dirty_hub(base, len);
            let _ = take_vk_ring_vram_dirty_spans();
            WatchedRing { base }
        }

        /// The pages of `spans`, which ask for each at its own offset.
        fn pages(spans: &[BufferCopy]) -> std::collections::BTreeSet<usize> {
            let mut got = std::collections::BTreeSet::new();
            for s in spans {
                assert_eq!(s.src_offset, s.dst_offset);
                let p = s.src_offset as usize / RING_OS_PAGE;
                got.extend(p..p + s.size as usize / RING_OS_PAGE);
            }
            got
        }

        /// A store to page `p`.
        fn write(&self, p: usize) {
            // SAFETY: the tests name pages inside the allocation only.
            unsafe {
                std::ptr::write_volatile((self.base + p * RING_OS_PAGE + 8) as *mut u64, p as u64)
            };
        }
    }

    #[cfg(windows)]
    impl Drop for WatchedRing {
        fn drop(&mut self) {
            use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
            *VK_RING_DIRTY_HUB.lock() = None;
            // SAFETY: the allocation `new` made; the hub no longer names it.
            unsafe { VirtualFree(self.base as *mut core::ffi::c_void, 0, MEM_RELEASE) };
        }
    }

    /// The copy's take against a model of what it owes, over random writes,
    /// syncs (the overlap, a part of it, or the whole ring), clears and
    /// takes. A take skips what the last sync drained, so it may miss a page
    /// of that part written since; but not once
    /// [`clear_vk_ring_ww_cache`] ran: then it has every page written since
    /// the last take. The sync's own pages are exact
    /// throughout. The clears come from another thread half the time, as the
    /// coalescing worker's do. Process-global hub: `serial_`.
    #[cfg(windows)]
    #[test]
    fn serial_a_ring_take_after_a_clear_has_every_page_written() {
        let _serial = SERIAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use std::collections::BTreeSet;
        const PAGES: usize = 512;
        const OVERLAP: usize = 96;
        let ring = WatchedRing::new(PAGES * RING_OS_PAGE);
        let at = |p: usize| ring.base + p * RING_OS_PAGE;
        let mut seed = 0x51ab_7e11_c0de_0b57u64;
        let mut rnd = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        // Written since the last take, and since the last sync of the page.
        let mut take_owes: BTreeSet<usize> = BTreeSet::new();
        let mut sync_owes: BTreeSet<usize> = BTreeSet::new();
        // The pages below this may be missed by the next take if written
        // since the sync (they are in `late`).
        let mut drained = 0;
        let mut late: BTreeSet<usize> = BTreeSet::new();
        // Written both before and after a sync whose drain the last take
        // relied on: taken then, and the kernel still has the later write.
        let mut again: BTreeSet<usize> = BTreeSet::new();
        let (mut missed, mut exact) = (0, 0);
        for step in 0..4000 {
            match rnd(8) {
                0..4 => {
                    for _ in 0..1 + rnd(12) {
                        let below = if rnd(2) == 0 { OVERLAP } else { PAGES };
                        let p = rnd(below);
                        ring.write(p);
                        take_owes.insert(p);
                        sync_owes.insert(p);
                        late.insert(p);
                    }
                }
                4 => {
                    let full = rnd(2) == 0;
                    let from = if rnd(4) == 0 { rnd(OVERLAP) } else { 0 };
                    let mut got = BTreeSet::new();
                    query_vk_ring_desc_dirty(at(from), at(OVERLAP), full, |f, t, kind| {
                        assert_eq!(kind, DESC_PAGE);
                        got.extend((f - ring.base) / RING_OS_PAGE..(t - ring.base) / RING_OS_PAGE);
                    });
                    let want: BTreeSet<usize> = sync_owes.range(from..OVERLAP).copied().collect();
                    assert_eq!(got, want, "step {step}: the sync's pages");
                    sync_owes.retain(|p| !want.contains(p));
                    // A part that does not begin at the ring's start leaves
                    // the drain before it in force.
                    if full || from == 0 {
                        drained = if full { PAGES } else { OVERLAP };
                        late.clear();
                    }
                }
                5 => {
                    if rnd(2) == 0 {
                        std::thread::scope(|s| {
                            s.spawn(clear_vk_ring_ww_cache);
                        });
                    } else {
                        clear_vk_ring_ww_cache();
                    }
                    drained = 0;
                    assert!(
                        VK_RING_DIRTY_HUB
                            .lock()
                            .as_ref()
                            .unwrap()
                            .desc_drained_at
                            .is_none()
                    );
                }
                _ => {
                    let got = WatchedRing::pages(&take_vk_ring_vram_dirty_spans());
                    for p in &got {
                        assert!(
                            take_owes.contains(p) || again.contains(p),
                            "step {step}: page {p} was not written"
                        );
                    }
                    let left: BTreeSet<usize> = take_owes.difference(&got).copied().collect();
                    for p in &left {
                        assert!(
                            *p < drained && late.contains(p),
                            "step {step}: page {p} not taken (drained below {drained})"
                        );
                    }
                    missed += left.len();
                    exact += usize::from(drained == 0 && !got.is_empty());
                    take_owes = left;
                    again = late.range(..drained).copied().collect();
                    drained = 0;
                }
            }
        }
        // Both kinds of take were seen.
        assert!(missed > 0 && exact > 0, "{missed} missed, {exact} exact");
    }

    /// vk-take-pin-batch: the descriptor sync's range drain (the take
    /// narrowed to the heap's overlap) over a real `MEM_WRITE_WATCH` ring,
    /// then writes after it (the title going on past its ECL), then the VRAM
    /// copy's drain, sometimes at once (its rest-only drain) and sometimes
    /// late (its whole drain). The sync sees exactly the overlap's pages
    /// written since its last drain; the copy sees every page written
    /// before the sync's drain, and any page it skipped (written to the
    /// overlap after that drain) at its next take. Process-global hub:
    /// `serial_`.
    #[cfg(windows)]
    #[test]
    fn serial_vk_ring_desc_range_drain_misses_no_page() {
        let _serial = SERIAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use std::collections::BTreeSet;
        const LEN: usize = 8 << 20;
        const OVERLAP: usize = 1 << 20;
        const P: usize = RING_OS_PAGE;
        let ring = WatchedRing::new(LEN);
        let base = ring.base;
        let mut desc_seen_total = 0usize;
        let mut seed = 0x1234_5678_9abc_def1u64;
        let mut rnd = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let write = |p: usize| {
            // SAFETY: page `p` lies inside the allocation.
            unsafe { std::ptr::write_volatile((base + p * P + 8) as *mut u64, p as u64) };
        };
        let pages = LEN / P;
        let overlap_pages = OVERLAP / P;
        // Overlap pages the copy has not seen yet (written after a drain).
        let mut copy_owes: BTreeSet<usize> = BTreeSet::new();
        // Overlap pages the descriptor drain has not seen yet.
        let mut desc_owes: BTreeSet<usize> = BTreeSet::new();
        for round in 0..60 {
            // The title's writes before its ECL.
            let mut before = BTreeSet::new();
            for _ in 0..rnd(120) {
                let p = if rnd(2) == 0 {
                    rnd(overlap_pages as u64) as usize
                } else {
                    rnd(pages as u64) as usize
                };
                write(p);
                before.insert(p);
            }
            // The ECL's sync: the heap's overlap only.
            let mut got: BTreeSet<usize> = BTreeSet::new();
            query_vk_ring_desc_dirty(base, base + OVERLAP, false, |f, t, kind| {
                assert_eq!(kind, DESC_PAGE);
                assert!(f >= base && t <= base + OVERLAP && f < t);
                for p in (f - base) / P..(t - base).div_ceil(P) {
                    got.insert(p);
                }
            });
            let mut want_desc: BTreeSet<usize> = before
                .iter()
                .copied()
                .filter(|&p| p < overlap_pages)
                .collect();
            want_desc.extend(desc_owes.iter().copied());
            desc_owes.clear();
            assert_eq!(got, want_desc, "round {round}: the sync's pages");
            desc_seen_total += got.len();
            // The title goes on past its ECL.
            let mut after = BTreeSet::new();
            for _ in 0..rnd(20) {
                let p = rnd(pages as u64) as usize;
                write(p);
                after.insert(p);
            }
            // The release's copy: at once, or late.
            if rnd(2) == 0 {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            let copied = WatchedRing::pages(&take_vk_ring_vram_dirty_spans());
            for p in before.iter().chain(copy_owes.iter()) {
                assert!(
                    copied.contains(p),
                    "round {round}: page {p} written before the sync was not copied"
                );
            }
            copy_owes.clear();
            for &p in &after {
                if !copied.contains(&p) {
                    // Only an overlap page written after the sync's drain may
                    // wait for the next take (the rest-only drain).
                    assert!(
                        p < overlap_pages,
                        "round {round}: page {p} past the overlap skipped"
                    );
                    copy_owes.insert(p);
                }
                if p < overlap_pages {
                    desc_owes.insert(p);
                }
            }
        }
        assert!(desc_seen_total > 0);
        // Nothing owed is lost: one more of each sees it.
        let mut got = BTreeSet::new();
        query_vk_ring_desc_dirty(base, base + OVERLAP, false, |f, t, _| {
            for p in (f - base) / P..(t - base).div_ceil(P) {
                got.insert(p);
            }
        });
        assert!(desc_owes.is_subset(&got));
        let copied = WatchedRing::pages(&take_vk_ring_vram_dirty_spans());
        assert!(copy_owes.is_subset(&copied));
    }

    /// H24 Cut 1 / H26 Part 2 over a real `MEM_WRITE_WATCH` ring: each
    /// round the title writes pages for one or two flushes, each stamped
    /// (`ring_ww_stamp`) as it goes to the pipe, most with the early kick;
    /// the title goes on writing (after the stamps), and the release asks
    /// for a drain covering the newest stamp (`need`) and takes, using the
    /// prefetch when it covers that (no syscall of its own). Every page
    /// written before a stamp the take needs is in that take; a page written
    /// after it is in this take or the next. A stamp never taken (a release
    /// that failed before its hook) loses nothing: the next take has its
    /// pages. A release that does not sync the ring (`want` false) takes as
    /// before. `serial_`: the hub and the ring bounds are process-global.
    #[cfg(windows)]
    #[test]
    fn serial_vk_ring_ww_prefetch_misses_no_page() {
        let _serial = SERIAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use std::collections::BTreeSet;
        const LEN: usize = 16 << 20;
        const P: usize = RING_OS_PAGE;
        if !ring_ww_async() {
            eprintln!("VICTORY_VK_RING_WW_ASYNC is off: nothing to test");
            return;
        }
        let ring = WatchedRing::new(LEN);
        let base = ring.base;
        VK_RING[0].store(base, Relaxed);
        VK_RING[1].store(LEN, Relaxed);
        let pages = LEN / P;
        let mut seed = 0x0bad_5eed_1234_5678u64;
        let mut rnd = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let write = |p: usize| {
            // SAFETY: page `p` lies inside the allocation.
            unsafe { std::ptr::write_volatile((base + p * P + 16) as *mut u64, p as u64) };
        };
        let take = |prefetched: bool| -> BTreeSet<usize> {
            let spans = if prefetched {
                take_vk_ring_vram_dirty_spans_prefetched().0
            } else {
                take_vk_ring_vram_dirty_spans()
            };
            WatchedRing::pages(&spans)
        };
        let used0 = PREFETCH_DIAG[3].load(Relaxed);
        let ready0 = PREFETCH_DIAG[7].load(Relaxed);
        // Pages the takes still owe: written before a stamp whose take never
        // came, or after a stamp.
        let mut owed: BTreeSet<usize> = BTreeSet::new();
        let mut kicked_takes = 0u64;
        for round in 0..80 {
            let mut before = BTreeSet::new();
            let mut need = 0;
            // One flush, or two stamped before the release (the pipe ran
            // behind): the pump's need is the newer stamp.
            for _ in 0..1 + rnd(2) {
                for _ in 0..rnd(200) + 1 {
                    let p = rnd(pages as u64) as usize;
                    write(p);
                    before.insert(p);
                }
                need = victory_vk::submit::ring_ww_stamp();
                if rnd(4) != 0 {
                    ring_prefetch_kick(RingPrefetch::Early { stamp: need });
                }
            }
            let mode = rnd(6);
            if mode == 0 {
                // The release failed before its hook: stamped, never taken.
                ring_prefetch_kick(RingPrefetch::Release { want: true, need });
                owed.extend(before);
                continue;
            }
            let want = mode != 1;
            if rnd(3) == 0 {
                // `vk-pipe-submit` still busy with the flush before: the
                // early drain is done by the release.
                std::thread::sleep(std::time::Duration::from_millis(3));
            }
            ring_prefetch_kick(RingPrefetch::Release { want, need });
            // The title goes on past its ECL while the helper drains.
            let mut after = BTreeSet::new();
            for _ in 0..rnd(40) {
                let p = rnd(pages as u64) as usize;
                write(p);
                after.insert(p);
            }
            let got = take(true);
            if want {
                kicked_takes += 1;
            }
            for p in before.iter().chain(owed.iter()) {
                assert!(
                    got.contains(p),
                    "round {round} (want {want}): page {p} written before the kick was not taken"
                );
            }
            owed.clear();
            for p in after {
                if !got.contains(&p) {
                    owed.insert(p);
                }
            }
        }
        // Nothing owed is lost: the next take has it.
        let got = take(false);
        assert!(owed.is_subset(&got), "pages written after a kick were lost");
        assert!(
            PREFETCH_DIAG[3].load(Relaxed) > used0,
            "no take used a prefetch ({kicked_takes} kicked)"
        );
        assert!(
            PREFETCH_DIAG[7].load(Relaxed) > ready0,
            "no take found its early drain done"
        );
        VK_RING[0].store(0, Relaxed);
        VK_RING[1].store(0, Relaxed);
    }

    #[test]
    fn class_c_is_the_watchs_class_c_committed() {
        assert!(class_c(0x2404, 0x2000_3000));
        assert!(!class_c(0x2404, 0x2040_2000));
        assert!(!class_c(0x2004, 0x2000_3000));
        assert!(!class_c(0x2404, 0x2000_2000));
    }
}
