//! Home memory under Vulkan: the ring and class C reservations the title's
//! memory calls ask us to place ([`reserve`], [`ring_place`],
//! [`ring_place_cached`], [`ring_place_bar`]), the bounds they leave
//! ([`ring_inside`], [`vk_ring_bounds`]) and the dirty-page hub the ring
//! shares between the descriptor heap's sync and the VRAM shadow's
//! (`RingDirtyHub`). The arenas themselves are `crate::vk_arenas`'s.

#[cfg(all(windows, feature = "vk"))]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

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
    #[cfg(feature = "vk")]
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
    #[cfg(feature = "vk")]
    if crate::backend::selected() == crate::backend::Backend::Vk {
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
    #[cfg(feature = "vk")]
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
        crate::vk_arenas::global().on_ring_placed(at, size);
        return true;
    }
    let _ = (at, size);
    false
}

/// Wave 41: place the `0x8404` ring tail `[at, at + size)` as a Class C `BarArena`
/// (GDDR7 ReBAR VRAM) under Vulkan.
pub fn ring_place_bar(at: usize, size: usize) -> bool {
    #[cfg(feature = "vk")]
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
#[cfg(all(windows, feature = "vk"))]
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
}

/// Ranked `Hub` (T2.3 v2, `victory_vk::lockrank`): its holder's thread id is
/// in the pipe's hang dump. Taken under the submitter's `st` (the release's
/// ring sync); nothing that takes a lower rank is called under it.
#[cfg(all(windows, feature = "vk"))]
static VK_RING_DIRTY_HUB: victory_vk::lockrank::Ranked<Option<RingDirtyHub>> =
    victory_vk::lockrank::Ranked::new(victory_vk::lockrank::Rank::Hub, None);

#[cfg(all(windows, feature = "vk"))]
const RING_OS_PAGE: usize = 4096;

#[cfg(all(windows, feature = "vk"))]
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
    });
}

#[cfg(all(windows, feature = "vk"))]
impl RingDirtyHub {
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
#[cfg(all(windows, feature = "vk"))]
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
#[cfg(all(windows, feature = "vk"))]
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
#[cfg(all(windows, feature = "vk"))]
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
        hub.desc_drained_end = ring_end;
        hub.desc_drained_at = Some(std::time::Instant::now());
        RING_WW[RW_DESC_FULL].fetch_add(1, Relaxed);
        RING_WW_NS[RW_DESC_FULL].fetch_add(t_ww.elapsed().as_nanos() as u64, Relaxed);
    } else {
        hub.drain_os_range(o_from, o_to);
        if o_from <= hub.base && o_to > hub.base {
            hub.desc_drained_end = o_to.min(ring_end) & !(RING_OS_PAGE - 1);
            hub.desc_drained_at = Some(std::time::Instant::now());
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
#[cfg(all(windows, feature = "vk"))]
const RW_DESC_FULL: usize = 0;
#[cfg(all(windows, feature = "vk"))]
const RW_DESC_RANGE: usize = 1;
#[cfg(all(windows, feature = "vk"))]
const RW_VRAM_CACHED: usize = 2;
#[cfg(all(windows, feature = "vk"))]
const RW_VRAM_REST: usize = 3;
#[cfg(all(windows, feature = "vk"))]
const RW_VRAM_FULL: usize = 4;
#[cfg(all(windows, feature = "vk"))]
static RING_WW: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
#[cfg(all(windows, feature = "vk"))]
static RING_WW_NS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// vk-sync-page-fast: ns the descriptor sync's queries waited for the hub
/// lock (a VRAM copy's whole-ring drain holds it), since the last line.
#[cfg(all(windows, feature = "vk"))]
static RING_HUB_WAIT_NS: AtomicU64 = AtomicU64::new(0);

/// The ring drains since the last call, for the descriptor sync's 10 s line:
/// `desc=full/range vram=cached/rest/full`, each `count:ms`.
#[cfg(all(windows, feature = "vk"))]
pub(crate) fn ring_ww_line() -> String {
    let c: [u64; 5] = std::array::from_fn(|i| RING_WW[i].swap(0, Relaxed));
    let ms: [f64; 5] = std::array::from_fn(|i| RING_WW_NS[i].swap(0, Relaxed) as f64 / 1e6);
    let hub_wait = RING_HUB_WAIT_NS.swap(0, Relaxed) as f64 / 1e6;
    format!(
        "desc=full {}:{:.0}ms/range {}:{:.0}ms vram=cached {}:{:.0}ms/rest {}:{:.0}ms/full {}:{:.0}ms desc_hub_wait={:.0}ms",
        c[0], ms[0], c[1], ms[1], c[2], ms[2], c[3], ms[3], c[4], ms[4], hub_wait
    )
}

/// A whole written page (the write watch's, or outside the feed's cover).
pub(crate) const DESC_PAGE: u8 = 0;
/// An exact range the heap feed announced (`VICTORY_VK_DESC_FEED`).
pub(crate) const DESC_FED: u8 = 1;
/// The verifier's rest: written bytes no held range covers
/// (`VICTORY_VK_DESC_FEED_CHECK`); a record that changed there is reported.
pub(crate) const DESC_REST: u8 = 2;

/// Clears any cached `RING_SINGLE_WW` drain at the end of an ECL so a held-back
/// graphics ECL can never leave `desc_drained_end` armed for a subsequent ECL
/// on another queue (which would skip `GetWriteWatch` and read stale dynamic
/// ring buffers).
#[cfg(all(windows, feature = "vk"))]
pub(crate) fn clear_vk_ring_ww_cache() {
    let mut g = VK_RING_DIRTY_HUB.lock();
    if let Some(hub) = g.as_mut() {
        hub.desc_drained_end = 0;
        hub.desc_drained_at = None;
    }
}

/// Drains OS write-watch bits and returns coalesced `(offset_from_ring_base, byte_len)`
/// dirty spans for the contiguous VRAM ring shadow, clearing `vram_dirty` (leaving `desc_dirty` intact).
#[cfg(all(windows, feature = "vk"))]
pub(crate) fn take_vk_ring_vram_dirty_spans() -> Vec<(u64, u64)> {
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
    let path = if ring_single_ww()
        && hub.desc_drained_end >= end
        && hub
            .desc_drained_at
            .is_some_and(|t| t.elapsed() < std::time::Duration::from_millis(10))
    {
        // Already drained the entire `[0..174 MiB)` ring on this ECL entry in
        // `query_vk_ring_desc_dirty`; consume `vram_dirty` with zero syscall!
        hub.desc_drained_end = 0;
        hub.desc_drained_at = None;
        RW_VRAM_CACHED
    } else if skip_desc_ww
        && hub.desc_drained_end > hub.base
        && hub.desc_drained_end < end
        && hub
            .desc_drained_at
            .is_some_and(|t| t.elapsed() < std::time::Duration::from_micros(250))
    {
        let start = hub.desc_drained_end;
        hub.desc_drained_end = 0;
        hub.desc_drained_at = None;
        hub.drain_os_range(start, end);
        RW_VRAM_REST
    } else {
        hub.desc_drained_end = 0;
        hub.desc_drained_at = None;
        hub.drain_os();
        RW_VRAM_FULL
    };
    RING_WW[path].fetch_add(1, Relaxed);
    RING_WW_NS[path].fetch_add(t_ww.elapsed().as_nanos() as u64, Relaxed);
    let mut spans: Vec<(u64, u64)> = Vec::new();
    let mut run_start: Option<usize> = None;
    let mut run_end: usize = 0;
    for (w, slot) in hub.vram_dirty.iter_mut().enumerate() {
        let mut bits = *slot;
        if bits == 0 {
            if let Some(s) = run_start.take() {
                spans.push((
                    (s * RING_OS_PAGE) as u64,
                    ((run_end - s) * RING_OS_PAGE) as u64,
                ));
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
                    spans.push((
                        (s * RING_OS_PAGE) as u64,
                        ((run_end - s) * RING_OS_PAGE) as u64,
                    ));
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
                    spans.push((
                        (s * RING_OS_PAGE) as u64,
                        ((run_end - s) * RING_OS_PAGE) as u64,
                    ));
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
        spans.push((
            (s * RING_OS_PAGE) as u64,
            ((run_end - s) * RING_OS_PAGE) as u64,
        ));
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

/// MOVNTDQA from `src` (16-aligned) into `dst`, `n` bytes (a multiple of 64).
///
/// # Safety
/// `n` bytes readable at `src` and writable at `dst`.
unsafe fn stream(src: usize, dst: usize, n: usize) {
    if n == 0 {
        return;
    }
    // SAFETY: the caller's.
    unsafe {
        std::arch::asm!(
            "2:",
            "movntdqa xmm0, [{s}]",
            "movntdqa xmm1, [{s} + 16]",
            "movntdqa xmm2, [{s} + 32]",
            "movntdqa xmm3, [{s} + 48]",
            "movdqu [{d}], xmm0",
            "movdqu [{d} + 16], xmm1",
            "movdqu [{d} + 32], xmm2",
            "movdqu [{d} + 48], xmm3",
            "add {s}, 64",
            "add {d}, 64",
            "cmp {s}, {e}",
            "jb 2b",
            s = inout(reg) src => _,
            d = inout(reg) dst => _,
            e = in(reg) src + n,
            out("xmm0") _, out("xmm1") _, out("xmm2") _, out("xmm3") _,
            options(nostack),
        );
    }
}

thread_local! {
    static BOUNCE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// vk-take-pin-batch: the descriptor sync's range drain (the take
    /// narrowed to the heap's overlap) over a real `MEM_WRITE_WATCH` ring,
    /// then writes after it (the title going on past its ECL), then the VRAM
    /// copy's drain, sometimes at once (its rest-only drain) and sometimes
    /// late (its whole drain). The sync sees exactly the overlap's pages
    /// written since its last drain; the copy sees every page written
    /// before the sync's drain, and any page it skipped (written to the
    /// overlap after that drain) at its next take. Process-global hub:
    /// `serial_`.
    #[cfg(all(windows, feature = "vk"))]
    #[test]
    fn serial_vk_ring_desc_range_drain_misses_no_page() {
        use std::collections::BTreeSet;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        const LEN: usize = 8 << 20;
        const OVERLAP: usize = 1 << 20;
        const P: usize = RING_OS_PAGE;
        // SAFETY: a fresh private allocation, freed at the end.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                LEN,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(base, 0);
        init_vk_ring_dirty_hub(base, LEN);
        // Start clean: the commit's own writes, whatever they are, drained.
        let _ = take_vk_ring_vram_dirty_spans();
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
            let mut copied: BTreeSet<usize> = BTreeSet::new();
            for (off, len) in take_vk_ring_vram_dirty_spans() {
                for p in off as usize / P..(off + len) as usize / P {
                    copied.insert(p);
                }
            }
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
        let mut copied = BTreeSet::new();
        for (off, len) in take_vk_ring_vram_dirty_spans() {
            for p in off as usize / P..(off + len) as usize / P {
                copied.insert(p);
            }
        }
        assert!(copy_owes.is_subset(&copied));
        *VK_RING_DIRTY_HUB.lock() = None;
        // SAFETY: the allocation made above; the hub no longer names it.
        unsafe { VirtualFree(base as *mut core::ffi::c_void, 0, MEM_RELEASE) };
    }

    #[test]
    fn class_c_is_the_watchs_class_c_committed() {
        assert!(class_c(0x2404, 0x2000_3000));
        assert!(!class_c(0x2404, 0x2040_2000));
        assert!(!class_c(0x2004, 0x2000_3000));
        assert!(!class_c(0x2404, 0x2000_2000));
    }
}
