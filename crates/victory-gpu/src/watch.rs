//! Which title memory the title wrote since a host copy took it (decision
//! 0007, "Copies of title memory"). The runtime reserves title GPU memory
//! with write watching (`victory-hle` xmem), so the kernel keeps a dirty bit
//! per 4 KiB page; asking for a range's written pages also clears them. Host
//! copies of the same memory can overlap (nested buffers, textures in
//! buffers), so what one asks is kept here for the others: a journal of
//! each page's last write, numbered by the asking.
//!
//! Physical-page views (xmem's sections) cannot be write-watched. There a
//! copy leaves each 64 KiB block it took read-only, and our vectored handler
//! takes the first write to it: it notes the block as written and gives the
//! write access back. The runtime tells us when it maps or unmaps views
//! ([`title_memory_remapped`]), which resets their protection. Blocks found
//! wholly uncommitted are skipped while they remain so; one query can
//! confirm a whole region, including ordinary reservations between views.
//!
//! A physical page can be shown at several addresses (the title's pool
//! view and the GPU heap's mapping of it): it is guarded at all of them,
//! and a write through any counts for all ([`Shown`]); so do the runtime's
//! writes through views of its own (DirectStorage destinations,
//! [`title_pages_written`]).
//!
//! shortcut: a system call writing into a guarded block fails (none is
//! known to).
//!
//! With `VICTORY_LIGHT_REFRESH` a block that is read-only by our hand,
//! unwritten since, and whose earlier writes are all in the journal has a
//! bit ([`PUBLISHED`]): a range whose blocks all have theirs is answered
//! from the journal alone, with no lock of the guards and no kernel call
//! ([`light`]). (Fork 94ed363c, ported onto this tree's guards: a bit is
//! cleared in [`unclean`], which every change that leaves a block not
//! clean goes through before write access is given back.)

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

/// A kernel call, timed for [`lockmeter`] (`k`: 0 VirtualProtect, 1
/// GetWriteWatch, 2 a kernel read).
macro_rules! kernel_timed {
    ($k:expr, $e:expr) => {{
        #[cfg(feature = "diagnostics")]
        let began = std::time::Instant::now();
        let done = $e;
        #[cfg(feature = "diagnostics")]
        crate::watch::lockmeter::kernel($k, began);
        done
    }};
}

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it). Finer units made the checks of the world's
/// big buffers cost more than the copies they saved.
pub(crate) const PAGE: usize = 64 << 10;
/// The kernel's page, the unit of its answers.
const KERNEL_PAGE: usize = 4096;

/// A title-memory range whose changed pages another subsystem needs to read.
pub(crate) struct Tracked {
    start: usize,
    end: usize,
    seen: Mutex<BTreeMap<usize, u64>>,
}

/// Tracks a runtime GPU-memory range, including physical-page views when
/// `views` is true. Other process memory is not tracked.
pub(crate) fn track(start: usize, len: usize, views: bool) -> Option<Tracked> {
    let end = start.checked_add(len)?;
    if len == 0 || writes(start, end, views && guards_allowed()).is_none() {
        return None;
    }
    Some(Tracked {
        start,
        end,
        seen: Mutex::default(),
    })
}

/// Whether view memory may be guarded (made read-only so a fault notes the
/// write). Under `VICTORY_BACKEND=vk` it may not: [`install`] leaves the
/// guard handler out there (xmem's routes faults to the vk memory engine), so
/// a guarded page would crash the title's next write. Heap tracking
/// ([`track`], [`Tracked::take`]; P3, vk-lead 12-02) then asks the kernel's
/// write watch alone, and memory it does not watch is not tracked. D3D12:
/// unchanged (always true).
fn guards_allowed() -> bool {
    crate::backend::selected() != crate::backend::Backend::Vk
}

/// Names the code holding the watch's locks from here to the end of the
/// block (diagnostics: [`lockmeter`]'s split of hold times by site).
macro_rules! lock_site {
    ($site:ident) => {
        #[cfg(feature = "diagnostics")]
        let _lock_site = lockmeter::at(lockmeter::$site);
    };
}

struct Journal {
    /// Numbers the askings; 0 is "never".
    asked: u64,
    /// Page number → the asking that last found it written.
    written: BTreeMap<usize, u64>,
    /// Room for the kernel's answer.
    found: Vec<usize>,
    /// Page ranges asked ahead for a submission's refreshes ([`ask_ahead`])
    /// and the asking that did: `writes` answers for a range inside one
    /// from the journal, without another kernel call.
    ahead: Vec<(usize, usize)>,
    ahead_asked: u64,
    /// The ahead asking stands for a whole submission ([`ask_once`]): no
    /// other ahead asking is made, and `ahead` stays, until
    /// [`ask_once_end`].
    kept: bool,
    /// Per [`BUCKET`] pages: the highest asking in `written` there, so that
    /// "was anything of this range written after asking N" ([`Memo`]) looks
    /// at a few numbers and not at every page.
    bucket: BTreeMap<usize, u64>,
}

static JOURNAL: std::sync::RwLock<Journal> = std::sync::RwLock::new(Journal {
    asked: 0,
    written: BTreeMap::new(),
    found: Vec::new(),
    ahead: Vec::new(),
    ahead_asked: 0,
    kept: false,
    bucket: BTreeMap::new(),
});

/// Pages (and guarded blocks) per bucket of the change maxima: 4 MiB.
const BUCKET: usize = 64;

mod cold;
mod notwatched;

/// Asks the kernel's write watch about pages `[first, last)`, resetting
/// what it finds, leaving out guarded cold chunks ([`cold`]): the
/// addresses written are `j.found[..n]`. `None` if the kernel refused (not
/// write-watched memory of one reservation); a part already asked is noted
/// then, under a new asking. Chunks the walk found cold for long are
/// guarded (with [`cold::on`]), and what was written there between the
/// walk and the guard is asked at once and noted under a new asking.
fn walk(j: &mut Journal, first: usize, last: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let mut anyway = Vec::new();
    let parts = cold::parts(first, last, PAGE, &mut anyway);
    // Lazy copy-back's owned pages walked owned before
    // (`VICTORY_WATCH_SKIP_OWNED`): left out.
    let token = crate::owner::walk_begin();
    let mut owned_anyway = Vec::new();
    let parts = skip_owned(parts, &mut owned_anyway);
    let need = (last - first) * PAGE / KERNEL_PAGE;
    j.found.resize(need.max(j.found.len()), 0);
    let mut total = 0;
    #[cfg(feature = "diagnostics")]
    let _meter = walkmeter::Walk::begin(last - first, &parts);
    for &(a, b) in &parts {
        let mut count = (b - a) * PAGE / KERNEL_PAGE;
        let mut granularity = 0;
        crate::vram_home::asked(a * PAGE, crate::vram_home::Ask::WriteWatch);
        // SAFETY: the answer buffer holds `count` entries past `total`
        // (the parts add up to at most `need`).
        let failed = unsafe {
            kernel_timed!(
                1,
                GetWriteWatch(
                    WRITE_WATCH_FLAG_RESET,
                    (a * PAGE) as *const _,
                    (b - a) * PAGE,
                    j.found[total..].as_mut_ptr().cast(),
                    &mut count,
                    &mut granularity,
                )
            )
        } != 0;
        if failed {
            if total > 0 {
                // Parts before were asked and reset: what they found is
                // noted all the same.
                let pages: Vec<usize> = j.found[..total].iter().map(|&at| at / PAGE).collect();
                note_new(j, &pages);
            }
            return None;
        }
        total += count;
    }
    if skip_owned_on() && crate::owner::on() {
        for &(a, b) in &parts {
            crate::owner::walked(a, b, token);
        }
        // Skippable pages walked anyway (their turn, or verify) and found
        // written: the CPU wrote them with no fault. Counted; walked again.
        if !owned_anyway.is_empty() {
            let mut written: Vec<usize> = j.found[..total].iter().map(|&at| at / PAGE).collect();
            written.sort_unstable();
            written.dedup();
            for &page in &owned_anyway {
                if written.binary_search(&page).is_ok() {
                    OWNED_COUNTS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    crate::owner::walk_unmark(page);
                }
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    notwatched::cold_note(first * PAGE, last * PAGE, &j.found[..total]);
    let turned = cold::walked(first * PAGE, last * PAGE, &j.found[..total], &anyway);
    if cold::on() {
        for chunk in turned {
            let at = chunk << cold::SHIFT;
            let lazy = lazy_region(at, cold::CHUNK);
            cold::turned(lazy);
            if lazy || !cold::guard(chunk) {
                continue;
            }
            // Written between the walk and the guard: the bits are still
            // set; asked now (the chunk is read-only, nothing more comes).
            let mut found = vec![0usize; cold::CHUNK / KERNEL_PAGE];
            let mut count = found.len();
            let mut granularity = 0;
            crate::vram_home::asked(at, crate::vram_home::Ask::WriteWatch);
            // SAFETY: the answer buffer holds `count` entries.
            let ok = unsafe {
                kernel_timed!(
                    1,
                    GetWriteWatch(
                        WRITE_WATCH_FLAG_RESET,
                        at as *const _,
                        cold::CHUNK,
                        found.as_mut_ptr().cast(),
                        &mut count,
                        &mut granularity,
                    )
                )
            } == 0;
            if ok && count > 0 {
                let pages: Vec<usize> = found[..count].iter().map(|&a| a / PAGE).collect();
                note_new(j, &pages);
            }
        }
    }
    Some(total)
}

/// Whether lazy copy-back's owned pages are left out of the write watch's
/// walks once a walk has walked them owned (on by default since bundle2, `VICTORY_WATCH_SKIP_OWNED=0`
/// turns it off; in-run A/B).
///
/// An owned page has no CPU access (lazy copy-back took it away when it
/// claimed the page, `crate::owner`): the CPU cannot write it without a
/// fault, which releases the page first (its word changes, so it is walked
/// again) and then lets the write through, which sets its watch bit. So
/// once a walk has taken what was written before the claim (the walk marks
/// the page with its owner word: [`crate::owner::walked`]), walking it
/// again finds nothing until the word changes. Pages being released, held
/// claims (class C's check after arming) and other addresses of owned
/// pages are always walked. Run 552: 640-744 MB a frame of the walks lay
/// in lazy copy-back's memory unwritten for 64 askings and more.
/// One in [`SKIP_TURN`] of the pages left out is walked anyway, and a write
/// found there is counted as missed; `VICTORY_WATCH_SKIP_OWNED_VERIFY=1`
/// walks them all (counting, not saving).
fn skip_owned_on() -> bool {
    #[cfg(test)]
    if let Some(on) = SKIP_OWNED_TEST.with(std::cell::Cell::get) {
        return on;
    }
    crate::toggled!("VICTORY_WATCH_SKIP_OWNED", on)
}

#[cfg(test)]
thread_local! {
    static SKIP_OWNED_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn skip_owned_verify() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_WATCH_SKIP_OWNED_VERIFY").is_some_and(|v| v == "1")
    })
}

/// One in this many pages a walk could leave out is walked anyway.
const SKIP_TURN: u64 = 16;

/// Since the last frame line: bytes left out, pages walked anyway, writes
/// found in pages that could have been left out (missed).
static OWNED_COUNTS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// `parts` (pages) without the pages [`crate::owner::walk_skips`] allows to
/// leave out; those walked anyway go to `anyway`.
fn skip_owned(parts: Vec<(usize, usize)>, anyway: &mut Vec<usize>) -> Vec<(usize, usize)> {
    use std::sync::atomic::Ordering::Relaxed;
    if !skip_owned_on() || !crate::owner::on() {
        return parts;
    }
    static TURNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let verify = skip_owned_verify();
    let mut out = Vec::with_capacity(parts.len());
    for (a, b) in parts {
        let mut from = a;
        for page in a..b {
            if !crate::owner::walk_skips(page) {
                continue;
            }
            if verify || TURNS.fetch_add(1, Relaxed) % SKIP_TURN == 0 {
                anyway.push(page);
                OWNED_COUNTS[1].fetch_add(1, Relaxed);
                continue;
            }
            #[cfg(feature = "diagnostics")]
            walkmeter::left_out(page > from || page == a);
            if page > from {
                out.push((from, page));
            }
            from = page + 1;
            OWNED_COUNTS[0].fetch_add(PAGE as u64, Relaxed);
        }
        if b > from {
            out.push((from, b));
        }
    }
    out
}

/// Diagnostics (inplace, `inplace/WALKS.md`, run 671): the write watch's
/// walks by where they were asked for: walks, kernel askings (one per part
/// a walk is cut into), their time, pages walked of pages asked; runs of
/// lazy copy-back's owned pages left out (each cuts a walk once more).
#[cfg(feature = "diagnostics")]
pub(crate) mod walkmeter {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    pub(crate) const AHEAD: u8 = 0;
    pub(crate) const LONE: u8 = 1;
    const OTHER: u8 = 2;
    const SITES: usize = 3;
    const NAMES: [&str; SITES] = [
        "a run asked ahead (ask_run)",
        "a range alone, asked once (ask_once)",
        "elsewhere (writes, cold)",
    ];
    /// [site][walks, kernel askings, their ns, pages walked, pages asked about].
    static M: [[AtomicU64; 5]; SITES] = [const { [const { AtomicU64::new(0) }; 5] }; SITES];
    /// Owned runs left out, their pages.
    static HOLES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

    std::thread_local! {
        static SITE: std::cell::Cell<u8> = const { std::cell::Cell::new(OTHER) };
    }

    pub(crate) struct Site(u8);

    /// Walks on this thread are of `site` until dropped.
    pub(crate) fn site(site: u8) -> Site {
        Site(SITE.with(|s| s.replace(site)))
    }

    impl Drop for Site {
        fn drop(&mut self) {
            SITE.with(|s| s.set(self.0));
        }
    }

    /// An owned page left out of a walk (`starts`: the first of a run).
    pub(crate) fn left_out(starts: bool) {
        if starts {
            HOLES[0].fetch_add(1, Relaxed);
        }
        HOLES[1].fetch_add(1, Relaxed);
    }

    pub(crate) struct Walk {
        site: usize,
        began: std::time::Instant,
    }

    impl Walk {
        pub(crate) fn begin(asked: usize, parts: &[(usize, usize)]) -> Walk {
            let site = usize::from(SITE.with(std::cell::Cell::get));
            let m = &M[site];
            m[0].fetch_add(1, Relaxed);
            m[1].fetch_add(parts.len() as u64, Relaxed);
            m[3].fetch_add(parts.iter().map(|&(a, b)| (b - a) as u64).sum(), Relaxed);
            m[4].fetch_add(asked as u64, Relaxed);
            Walk {
                site,
                began: std::time::Instant::now(),
            }
        }
    }

    impl Drop for Walk {
        fn drop(&mut self) {
            M[self.site][2].fetch_add(self.began.elapsed().as_nanos() as u64, Relaxed);
        }
    }

    /// The frame line.
    pub(crate) fn line(frames: f64) {
        if frames <= 0.0 {
            return;
        }
        let f = |n: u64| n as f64 / frames;
        let mb = |pages: u64| pages as f64 * super::PAGE as f64 / (1 << 20) as f64 / frames;
        let parts: Vec<String> = (0..SITES)
            .map(|i| {
                let c = M[i].each_ref().map(|a| a.swap(0, Relaxed));
                format!(
                    "{}: {:.1} walks, {:.1} kernel askings, {:.2} ms, {:.0} MB walked of {:.0} MB asked",
                    NAMES[i],
                    f(c[0]),
                    f(c[1]),
                    c[2] as f64 / 1e6 / frames,
                    mb(c[3]),
                    mb(c[4])
                )
            })
            .collect();
        let h = HOLES.each_ref().map(|a| a.swap(0, Relaxed));
        tracing::info!(
            "write-watch walks per frame by where asked: {}; owned runs left out {:.1} ({:.0} MB)",
            parts.join(" | "),
            f(h[0]),
            mb(h[1])
        );
    }
}

/// The frame line of [`skip_owned_on`].
fn skip_owned_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    if frames <= 0.0 {
        return;
    }
    let [left, anyway, missed] =
        [0, 1, 2].map(|i| OWNED_COUNTS[i].swap(0, Relaxed) as f64 / frames);
    tracing::info!(
        "write-watch walks per frame leaving out lazy copy-back's owned pages (VICTORY_WATCH_SKIP_OWNED={}{}): {:.0} MB left out, \
         {anyway:.0} pages walked anyway, {missed:.2} of them found written (missed)",
        u8::from(skip_owned_on()),
        if skip_owned_verify() { ", verify" } else { "" },
        left / (1 << 20) as f64
    );
}

/// Pages found written outside an asking's own notes: noted under a new
/// asking (as [`wrote`] does; a standing asking moves with it).
fn note_new(j: &mut Journal, pages: &[usize]) {
    lock_site!(NOTE_NEW);
    j.asked += 1;
    let now = j.asked;
    if j.kept || !j.ahead.is_empty() {
        j.ahead_asked = now;
    }
    for &page in pages {
        note(j, page, now);
    }
}

/// Whether `[at, at + len)` lies in memory lazy copy-back may claim (its
/// classes C and D): cold guards leave it alone.
fn lazy_region(at: usize, len: usize) -> bool {
    let end = at.saturating_add(len);
    let overlaps = |m: &BTreeMap<usize, usize>| m.range(..end).any(|(_, &e)| e > at);
    overlaps(&LAZY_KIND.read().unwrap_or_else(|e| e.into_inner()))
        || overlaps(&LAZY_PRIVATE.read().unwrap_or_else(|e| e.into_inner()))
}

/// We are about to write `[at, at + len)` of title memory without a fault
/// (through the kernel): guarded cold chunks there are opened first.
pub(crate) fn cold_open(at: usize, len: usize) {
    cold::open_range(at, len);
}
mod states;

/// Notes page `page` written at asking `now`.
fn note(j: &mut Journal, page: usize, now: u64) {
    crate::r1dirty::mark(page);
    crate::hints::marked(page);
    quiet_moved(page);
    j.written.insert(page, now);
    states::STAMPS.raise(page, now);
    let b = j.bucket.entry(page / BUCKET).or_insert(0);
    *b = (*b).max(now);
}

/// Ranges of one submission closer than this are asked about together:
/// walking the pages between them costs less than another kernel call (a
/// call that resets written pages costs 30-70 microseconds whatever the
/// range).
const AHEAD_GAP: usize = (8 << 20) / PAGE;
/// The most one asking covers (its answer needs 8 bytes per 4 KiB page).
const AHEAD_MAX: usize = (1 << 30) / PAGE;

/// With [`ahead_tight`]: the gap two ranges are asked about together across.
const AHEAD_GAP_TIGHT: usize = (2 << 20) / PAGE;

/// Whether a submission's ranges are asked about together only across gaps
/// of up to 2 MiB, not 8 (`VICTORY_AHEAD_TIGHT`; on by default since run 540, `=0` off; in-run
/// A/B).
///
/// What an asking costs is the span it walks, not the call: on this PC
/// (11-27, GetWriteWatch over committed write-watched memory) 2.7 us a
/// call and 0.86 us a MiB of span, with or without the reset, and nearly
/// the same with pages written. A gap of 8 MiB costs as much as three calls
/// walking it; the gaps between a submission's ranges were walked at every
/// submission (run 518: ask_once 5.0 ms a frame on the submitting thread,
/// 3.5 of it the kernel's walk). Past about 3 MiB two calls cost less.
fn ahead_tight() -> bool {
    crate::toggled!("VICTORY_AHEAD_TIGHT", on)
}

/// Since the last frame line: the askings ahead ([`ask_run`]) that the
/// kernel answered and those it refused (a run over more than one
/// reservation: asked again by halves), the pages they walked, and the
/// pages of the ranges themselves (what was asked for).
static AHEAD_COUNTS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The frame line of [`AHEAD_COUNTS`].
pub(crate) fn ahead_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let [ok, refused, walked, ranges] =
        [0, 1, 2, 3].map(|i| AHEAD_COUNTS[i].swap(0, Relaxed) as f64);
    if frames <= 0.0 || ok + refused == 0.0 {
        return;
    }
    let mb = |pages: f64| pages * PAGE as f64 / (1 << 20) as f64 / frames;
    tracing::info!(
        "write-watch askings ahead per frame (VICTORY_AHEAD_TIGHT={}): {:.1} answered, {:.1} refused (asked again by halves); {:.0} MB walked for {:.0} MB of ranges asked about",
        u8::from(ahead_tight()),
        ok / frames,
        refused / frames,
        mb(walked),
        mb(ranges)
    );
}

/// Asks the kernel about many ranges `(start, end)` at once, before the
/// [`writes`] of each: ranges close together are one asking, and `writes`
/// then answers from the journal until [`ask_ahead_done`]. The world's
/// submissions refresh thousands of host copies (6,664 askings a frame,
/// 456 ms, in run 14). Ranges that are not write-watched, or lie alone, are
/// left to `writes`.
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) {
    let known = views_once().then(|| known_views(ranges));
    ask_ahead_known(ranges, known.as_deref());
}

/// Whether a submission's ranges are looked up in the guards once each,
/// all under one taking of their lock and before the journal's
/// ([`known_views`]), by [`ask_ahead`] and [`ask_once`]
/// (`VICTORY_VIEWS_ONCE`; on by default since run 668, `=0` off; flips
/// with the in-run A/B). Run 668: the submitting thread's guards takings
/// 15,297 -> 561 a frame, `ask_once` + asking ahead -2.7 ms, busy -0.8;
/// wall within noise (clean -0.6 +-0.9), landed as work deleted.
/// Run 666: [`known_view`] took the guards' lock ~15,400 times a frame on
/// the submitting thread (2.8 ms held), up to four times per range a
/// submission, two of them holding the journal alone: most of
/// `ask_ahead`'s 2.6 ms and `ask_once`'s 1.1 ms of the journal a frame.
/// The answer is a hint (a range taken for view memory is left to
/// [`writes`], one that is not is asked of the kernel, which fails on view
/// memory): read a moment earlier it changes what is asked, not what is
/// answered.
fn views_once() -> bool {
    crate::toggled!("VICTORY_VIEWS_ONCE", on)
}

/// [`known_view`] of each range's start: off the light refresh's bits,
/// then the page tracker's bytes ([`tracker_bytes`], no lock), else the
/// guards' sets under one taking of their lock.
fn known_views(ranges: &[(usize, usize)]) -> Vec<bool> {
    lock_site!(LOOKUPS);
    if view_ask() {
        return vec![false; ranges.len()];
    }
    let light = light();
    let mut known: Vec<Option<bool>> = ranges
        .iter()
        .map(|&(start, _)| {
            let first = start / BLOCK;
            (light && PUBLISHED.all(first, first + 1)).then_some(true)
        })
        .collect();
    // With the page tracker's bytes ([`tracker_bytes`], as [`guard_at`]
    // asks): no lock at all.
    if tracker_bytes() {
        let viewed = view_known();
        for (k, &(start, _)) in known.iter_mut().zip(ranges) {
            if k.is_none() {
                let b = states::STATES.get(start / BLOCK);
                *k = Some(
                    b & (states::PROTECTED | states::ABSENT) != 0
                        || (viewed && b & states::VIEWED != 0),
                );
            }
        }
    }
    if known.iter().any(Option::is_none) {
        let g = guards();
        let viewed = view_known();
        for (k, &(start, _)) in known.iter_mut().zip(ranges) {
            if k.is_none() {
                let first = start / BLOCK;
                *k = Some(
                    g.protected.contains(&first)
                        || g.absent.contains(&first)
                        || (viewed && g.viewed.contains(&first)),
                );
            }
        }
    }
    known.into_iter().map(|k| k == Some(true)).collect()
}

/// [`ask_ahead`], with the ranges' [`known_view`] answers already found
/// (`known`, [`views_once`]) or asked range by range (`None`).
fn ask_ahead_known(ranges: &[(usize, usize)], known: Option<&[bool]>) {
    lock_site!(AHEAD);
    let is_view = |i: usize, start: usize| known.map_or_else(|| known_view(start), |k| k[i]);
    // View memory we guard is not write-watched: the asking would fail.
    let mut tagged: Vec<(usize, usize, bool)> = ranges
        .iter()
        .enumerate()
        .filter(|&(i, r)| {
            r.0 < r.1 && !(fast() && is_view(i, r.0)) && !crate::vram_home::touches(r.0, r.1 - r.0)
        })
        .map(|(i, &(start, end))| {
            (
                start / PAGE,
                end.div_ceil(PAGE),
                known.is_some_and(|k| k[i]),
            )
        })
        .collect();
    if tagged.len() < 2 {
        return;
    }
    tagged.sort_unstable();
    let mut pieces: Vec<(usize, usize)> = tagged.iter().map(|&(a, b, _)| (a, b)).collect();
    let mut j = journal();
    let j = &mut *j;
    // The submission's one asking stands ([`ask_once`]): what it does not
    // hold is left to `writes`.
    if j.kept {
        return;
    }
    // View memory the guards hold is left to `writes`, which answers it
    // from the guards ([`known_view`]): the kernel's write watch can only
    // fail there. Asked here with the others, a run holding such a range
    // failed, was asked again by halves down to single ranges, failing
    // each time, and the range then went to `writes` all the same (after
    // triippywhale d0581a55). `VICTORY_VIEW_ASK=1` asks as before.
    #[cfg(feature = "diagnostics")]
    let all = pieces.len();
    if known.is_some() {
        pieces = tagged
            .iter()
            .filter(|t| !t.2)
            .map(|&(a, b, _)| (a, b))
            .collect();
    } else {
        pieces.retain(|&(first, _)| !known_view(first * PAGE));
    }
    #[cfg(feature = "diagnostics")]
    AHEAD_VIEWS.fetch_add(
        (all - pieces.len()) as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    j.asked += 1;
    j.ahead_asked = j.asked;
    quiet_ahead_moved();
    j.ahead.clear();
    // What was asked for: the pages of the ranges, overlaps once.
    {
        let (mut pages, mut end) = (0usize, 0usize);
        for &(a, b) in &pieces {
            let a = a.max(end);
            if b > a {
                pages += b - a;
                end = b;
            }
        }
        AHEAD_COUNTS[3].fetch_add(pages as u64, std::sync::atomic::Ordering::Relaxed);
    }
    let gap = if ahead_tight() {
        AHEAD_GAP_TIGHT
    } else {
        AHEAD_GAP
    };
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len()
            && pieces[k].0 <= last + gap
            && last.max(pieces[k].1) - first <= AHEAD_MAX
        {
            last = last.max(pieces[k].1);
            k += 1;
        }
        ask_run(j, &pieces[i..k]);
        i = k;
    }
}

/// Since the last frame line: the kernel askings that took a millisecond
/// or more, their microseconds, and the longest asking's. An asking walks
/// page tables, some ten microseconds for most ranges; in run 75 the 2,644
/// askings of a frame took 219 ms in the lines where the pass over the
/// heap's views ran long, 25-50 ms in the others. These numbers say
/// whether a few askings wait for something or all of them are slow.
#[cfg(feature = "diagnostics")]
static SLOW: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
fn slow(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if us >= 1000 {
        SLOW[0].fetch_add(1, Relaxed);
        SLOW[1].fetch_add(us, Relaxed);
    }
    SLOW[2].fetch_max(us, Relaxed);
}

/// Since the last frame line: ranges of view memory the guards hold that a
/// submission's askings ahead ([`ask_ahead`], [`ask_once`]) left out. Each
/// was a kernel asking that failed, or several, before.
#[cfg(feature = "diagnostics")]
pub(crate) static AHEAD_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`SLOW`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn slow_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| SLOW[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// The submission's refreshes are done: `writes` asks the kernel again.
pub(crate) fn ask_ahead_done() {
    lock_site!(AHEAD);
    let mut j = journal();
    if !j.kept {
        quiet_ahead_moved();
        j.ahead.clear();
    }
}

/// Whether a submission asks the kernel once, before its first refresh,
/// about every range its lists refresh (`VICTORY_ASK_ONCE=1`; off by
/// default).
///
/// A submission's refreshes are done in groups, between the title's own
/// buffer copies (each copy flushes the refreshes recorded before it), and
/// every group asked the kernel again: 2,644 askings a frame, 70 a
/// submission. With the switch the journal answers all of them from one
/// asking made when the submission starts.
///
/// What changes: memory the title's other threads write while the
/// submission is being prepared is seen by the next submission's asking,
/// not by this one's later groups. What this submission's lists read was
/// written before they were submitted, so before the asking. Our own
/// writes into title memory while preparing are told to the journal
/// ([`wrote`]) or end the asking ([`ask_once_end`]).
pub(crate) fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default since run 81 (with card buffers: 375-450 ms a frame
    // against 573-647, the picture unchanged over four minutes);
    // `VICTORY_ASK_ONCE=0` asks per range, as before.
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_ONCE").is_none_or(|v| v != "0"))
}

/// With [`once`]: asks about `ranges` (everything a submission's lists
/// refresh) as [`ask_ahead`] does, and lets that asking stand until
/// [`ask_once_end`].
pub(crate) fn ask_once(ranges: &[(usize, usize)]) {
    lock_site!(ONCE);
    if !once() {
        return;
    }
    // The light refresh: a few of the holes known by their bits are asked
    // of Windows again, a submission at a time ([`look_at_holes`]).
    if light_kept() {
        look_at_holes(HOLES_A_LOOK);
    }
    // With [`views_once`]: every range looked up once, here (after the
    // holes' look, which can change what the guards know).
    let known = views_once().then(|| known_views(ranges));
    let is_view =
        |i: usize, start: usize| known.as_ref().map_or_else(|| known_view(start), |k| k[i]);
    ask_once_end();
    ask_ahead_known(ranges, known.as_deref());
    let mut j = journal();
    let j = &mut *j;
    if j.ahead.is_empty() {
        // `ask_ahead` asked nothing (fewer than two ranges).
        j.asked += 1;
        j.ahead_asked = j.asked;
    }
    // `ask_ahead` leaves a range that lies alone to `writes`, which asks
    // once per flush: with one asking for the submission that was every
    // such range asked again at each of its 70 flushes (run 76: 2,300
    // askings a frame with the switch on, as without it). They are asked
    // here, once; what is not write-watched stays with `writes`.
    for (i, &(start, end)) in ranges.iter().enumerate() {
        if start >= end {
            continue;
        }
        // View memory the guards hold is not asked about: the asking can
        // only fail there, one failed kernel call for each such copy at
        // every submission, and `writes` answers it from the guards
        // (after triippywhale cc368c7c).
        if is_view(i, start) {
            #[cfg(feature = "diagnostics")]
            AHEAD_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            continue;
        }
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        #[cfg(feature = "diagnostics")]
        let _site = walkmeter::site(walkmeter::LONE);
        if !j.ahead.iter().any(|&(a, b)| a <= first && last <= b)
            && !(fast() && is_view(i, start))
            && ask_kernel(j, first, last)
        {
            j.ahead.push((first, last));
            AHEAD_GREW.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }
    j.kept = !j.ahead.is_empty();
}

/// The submission's one asking stands no longer: its refreshes are done,
/// or title memory was written in a way the journal was not told.
pub(crate) fn ask_once_end() {
    lock_site!(ONCE);
    let mut j = journal();
    if j.kept {
        j.kept = false;
        quiet_ahead_moved();
        j.ahead.clear();
    }
}

/// We wrote title memory `[at, at + len)` while a submission's one asking
/// stands (the title's buffer copies, done at submission): its pages count
/// as written after that asking, so the refreshes that follow copy them.
pub(crate) fn wrote(at: usize, len: usize) {
    lock_site!(WROTE);
    let mut j = journal();
    if !j.kept || len == 0 {
        return;
    }
    j.asked += 1;
    let now = j.asked;
    // The asking that stands moves with it: `asked` and `writes` give it as
    // "now", and a page noted written after "now" stays stale for every
    // copy that takes it (copied at `now`, written at `now + 1`): copied
    // again at every refresh, and a reason to settle flights
    // (fxceless/victory-fork#410).
    j.ahead_asked = now;
    for page in at / PAGE..at.saturating_add(len).div_ceil(PAGE) {
        note(&mut j, page, now);
    }
}

/// We wrote the 64 KiB page numbered `page` of title memory through a
/// view of our own (`crate::inplace::write_own`): no guard was opened and
/// no kernel write-watch bit set, so the journal is told here. The page,
/// and the same physical page at its other title addresses (`others`,
/// page numbers), count as written at a new asking, which every host copy
/// that holds them takes at its next refresh. Returns the asking that had
/// last found `page` written (0: never) and the new one, for the copy
/// that wrote to note itself current.
pub(crate) fn wrote_own(page: usize, others: &[usize]) -> (u64, u64) {
    lock_site!(WROTE_OWN);
    let mut j = journal();
    let j = &mut *j;
    j.asked += 1;
    let now = j.asked;
    // As in [`wrote`]: an asking that stands for a submission, or for a
    // flush, moves with it, or a copy taking the page at the standing
    // asking would find it written "later" at every refresh.
    if j.kept || !j.ahead.is_empty() {
        j.ahead_asked = now;
    }
    // Noted as every other write is ([`note`]): the page's bucket is raised
    // with it, or a [`Memo`] taken before would skip the bucket and hold
    // over a page we wrote (the copy of another address, a window, kept
    // the bytes from before).
    let before = j.written.get(&page).copied().unwrap_or(0);
    note(j, page, now);
    for &other in others {
        if other != page {
            note(j, other, now);
        }
    }
    (before, now)
}

#[cfg(test)]
mod wrote_own_tests {
    use super::*;

    /// A memo taken before our own write of a page, and of its other
    /// address, no longer holds over either; one taken after does.
    #[test]
    fn serial_a_memo_from_before_our_own_write_does_not_hold() {
        use windows_sys::Win32::System::Memory::{MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc};
        // Two pages no other test uses (reserved here, never released: the
        // journal keeps its pages).
        // SAFETY: a plain reservation.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_NOACCESS) }
            as usize;
        assert_ne!(at, 0);
        let (p, q) = (at / PAGE, at / PAGE + 1);
        let asked = journal().asked;
        // Only the journal is looked at: the guards' number is past any.
        let memo = |page: usize, now: u64| Memo {
            from: page * PAGE,
            to: (page + 1) * PAGE,
            now,
            guards: Some(u64::MAX),
        };
        let (old_p, old_q) = (memo(p, asked), memo(q, asked));
        assert!(old_p.holds(p * PAGE, (p + 1) * PAGE), "nothing written yet");
        let (before, now) = wrote_own(p, &[q]);
        // An earlier test's memory at this address may be in the journal
        // (it keeps its pages): written then, if at all, not since.
        assert!(before <= asked, "the asking before is the page's last one");
        assert!(now > asked);
        assert!(!old_p.holds(p * PAGE, (p + 1) * PAGE), "the written page");
        assert!(
            !old_q.holds(q * PAGE, (q + 1) * PAGE),
            "the page's other address"
        );
        assert!(memo(p, now).holds(p * PAGE, (p + 1) * PAGE));
        assert!(memo(q, now).holds(q * PAGE, (q + 1) * PAGE));
        // Written again: its asking before is the first one.
        assert_eq!(wrote_own(p, &[]).0, now);
    }
}

/// One kernel asking for `pieces` (page ranges in order); by halves if it
/// fails, as a run across two reservations or into memory that is not
/// write-watched does. A piece alone is left to [`writes`].
fn ask_run(j: &mut Journal, pieces: &[(usize, usize)]) {
    if pieces.len() < 2 {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    AHEAD_COUNTS[2].fetch_add((last - first) as u64, std::sync::atomic::Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    let _site = walkmeter::site(walkmeter::AHEAD);
    if ask_kernel(j, first, last) {
        AHEAD_COUNTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        j.ahead.push((first, last));
        AHEAD_GREW.store(true, std::sync::atomic::Ordering::SeqCst);
        return;
    }
    AHEAD_COUNTS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run(j, a);
    ask_run(j, b);
}

/// Asks the kernel for the written pages of pages `[first, last)` and notes
/// them in the journal under the ahead asking; false (and nothing changed)
/// if the range is not write-watched memory of one reservation.
fn ask_kernel(j: &mut Journal, first: usize, last: usize) -> bool {
    if notwatched::skip(first * PAGE) {
        return false;
    }
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let Some(count) = walk(j, first, last) else {
        notwatched::failed(first * PAGE);
        return false;
    };
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::WatchUs, started.elapsed().as_micros() as u64);
        slow(started.elapsed().as_micros() as u64);
    }
    let now = j.ahead_asked;
    for k in 0..count {
        let page = j.found[k] / PAGE;
        note(j, page, now);
    }
    true
}

/// Whether `[start, end)` lies in a range asked ahead ([`ask_ahead`],
/// [`ask_once`]) that stands now: its write-watched pages were walked and
/// what was found noted (R1 slice 2, `crate::r1dirty`, relies on it).
pub(crate) fn ahead_covers(start: usize, end: usize) -> bool {
    lock_site!(LOOKUPS);
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let j = journal_read();
    j.ahead.iter().any(|&(a, b)| a <= first && last <= b)
}

/// R1 slice 2's fallback (`inplace/R1.md`, run 684: 430 refreshes a frame
/// fell back): `[start, end)`, write-watched memory, joins the asking that
/// stands ([`ask_once`] for the submission, or [`ask_ahead`] for a batch),
/// asked of the kernel as `ask_once` asks a range that lies alone, so its
/// written pages are noted (and marked) now and [`ahead_covers`] holds for
/// it until that asking ends. The caller has made sure no page of it is
/// guarded view memory or a hole (the asking would fail there).
/// 0: covered now; 1: no asking stands (left to the old way); 2: the
/// kernel did not answer (not write-watched).
pub(crate) fn ahead_join(start: usize, end: usize) -> u8 {
    lock_site!(AHEAD);
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let mut j = journal();
    let j = &mut *j;
    if j.ahead.iter().any(|&(a, b)| a <= first && last <= b) {
        return 0;
    }
    if !j.kept && j.ahead.is_empty() {
        return 1;
    }
    if ask_kernel(j, first, last) {
        j.ahead.push((first, last));
        AHEAD_GREW.store(true, std::sync::atomic::Ordering::SeqCst);
        0
    } else {
        2
    }
}

/// Whether an asking stands now ([`ahead_join`]'s answer 1 otherwise).
pub(crate) fn ahead_stands() -> bool {
    let j = journal_read();
    j.kept || !j.ahead.is_empty()
}

/// What [`writes`] would say of `[start, end)` from the journal alone, if
/// the range lies in one asked ahead ([`ask_ahead`], [`ask_once`]): the
/// pages written since tracking began and the asking that last found each
/// written, with the number of the asking that stands (as [`writes`] gives
/// it). `None` if the kernel would have to be asked.
pub(crate) fn asked(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    lock_site!(LOOKUPS);
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let j = journal_read();
    j.ahead
        .iter()
        .any(|&(a, b)| a <= first && last <= b)
        .then(|| {
            (
                j.ahead_asked,
                j.written
                    .range(first..last)
                    .map(|(&p, &w)| (p, w))
                    .collect(),
            )
        })
}

/// The pages of `[start, end)` (whole pages) as last written, for pages
/// written since tracking began: `(page number, asking)` in page order, and
/// this asking's number, which is higher than any in the list but those the
/// kernel just reported. `None` if the memory is not write-watched (nor,
/// with `guarded`, view memory, which is then guarded).
pub(crate) fn writes(start: usize, end: usize, guarded: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    writes_memo(start, end, guarded).map(|(now, written, _)| (now, written))
}

/// [`writes`], and what a copy that takes every page of `[start, end)` the
/// answer says is stale may remember of it ([`Memo`]): `None` where the
/// answer cannot vouch for later (view memory not all guarded, blocks noted
/// unmapped).
pub(crate) fn writes_memo(
    start: usize,
    end: usize,
    guarded: bool,
) -> Option<(u64, Vec<(usize, u64)>, Option<Memo>)> {
    // The light refresh: its bits kept, and asked or not, as the switch
    // says now.
    let light = if light_kept() {
        1 + u8::from(light())
    } else {
        0
    };
    // Always on: the counts every 65,536 askings that allow for view
    // memory (in turn they are said at each change).
    if guarded && light_mode() == 1 {
        static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if (CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1) % 65_536 == 0 {
            let [bits, locked, filled] = light_asks();
            tracing::info!(
                "refreshes of host copies go the light way (VICTORY_LIGHT_REFRESH=1): of the last 65536 askings that allowed for view memory {bits} were answered by the bits of their blocks and {locked} took the guards' lock (the others were of memory the kernel watches); {filled} holes found filled with nobody telling"
            );
        }
    }
    writes_memo_as(start, end, guarded, light)
}

/// [`writes`] with the light refresh as `light` says ([`light`]), memo and
/// all: 0, as without the switch, no bit is set or asked; 1, the blocks the
/// asking leaves clean get their bits and none is asked (the phase of `alt`
/// without); 2, a range whose blocks all have their bit is answered from
/// the journal.
#[cfg(test)]
fn writes_as(
    start: usize,
    end: usize,
    guarded: bool,
    light: u8,
) -> Option<(u64, Vec<(usize, u64)>)> {
    writes_memo_as(start, end, guarded, light).map(|(now, written, _)| (now, written))
}

thread_local! {
    /// `VICTORY_ALLOC_FREE` (A5): [`writes_memo_as`]'s pages, kept.
    static PAGES: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The journal's pages written in `[first, last)`, with what wrote them:
/// with `VICTORY_ALLOC_FREE` (A5) counted first, so the list is made once
/// at its size, not grown.
fn written_in(j: &Journal, first: usize, last: usize) -> Vec<(usize, u64)> {
    let pairs = j.written.range(first..last).map(|(&p, &w)| (p, w));
    if !crate::alloc_free::on() {
        return pairs.collect();
    }
    let n = j.written.range(first..last).count();
    let mut out = Vec::with_capacity(n);
    out.extend(pairs);
    out
}

/// [`writes_memo`] with the light refresh as `light` says ([`writes_as`]).
fn writes_memo_as(
    start: usize,
    end: usize,
    guarded: bool,
    light: u8,
) -> Option<(u64, Vec<(usize, u64)>, Option<Memo>)> {
    // Home memory (`crate::vram_home`) cannot be watched: the kernel's
    // write watch is not kept there, its pages refuse READONLY (error 87),
    // and every question or protection change walks the arena's 2.2 GB run
    // of pages (3-4 ms each). Not watched: the caller reads it.
    if crate::vram_home::touches(start, end - start) {
        return None;
    }
    lock_site!(WRITES);
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let mut j = journal();
    let j = &mut *j;
    // Asked ahead with the submission's other ranges: the journal has it.
    if j.ahead.iter().any(|&(a, b)| a <= first && last <= b) {
        #[cfg(feature = "diagnostics")]
        lockmeter::seg(lockmeter::SEG_AHEAD, std::time::Instant::now());
        let memo = Memo {
            from: start,
            to: end,
            now: j.asked,
            guards: None,
        };
        return Some((j.ahead_asked, written_in(j, first, last), Some(memo)));
    }
    // The light refresh: every block of the range is read-only by our hand
    // and unwritten since an asking noted it, or a hole noted for good
    // ([`PUBLISHED`]). The guards would find nothing written and this
    // asking would note nothing: its number and the journal as it is are
    // the answer, with the guards' lock not taken and no kernel call. (No
    // memo: the bits answer the next asking as cheaply.)
    if guarded && light == 2 && published(j, first * PAGE, last * PAGE) {
        LIGHT_ASKS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        lockmeter::seg(lockmeter::SEG_LIGHT, std::time::Instant::now());
        j.asked += 1;
        return Some((j.asked, written_in(j, first, last), None));
    }
    let mut count = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // View memory the guards already hold cannot be write-watched: the
    // kernel asking would only fail. Copies of it are flushed many times a
    // frame, each time paying that failed call before the guards answer.
    #[cfg(feature = "diagnostics")]
    let walking = std::time::Instant::now();
    let known_view = guarded && fast() && known_view(first * PAGE);
    // A view the write watch refused before (`VICTORY_WATCH_SKIP_VIEWS`).
    let skipped = !known_view && notwatched::skip(first * PAGE);
    let failed = known_view
        || skipped
        || match walk(j, first, last) {
            Some(n) => {
                count = n;
                false
            }
            None => true,
        };
    #[cfg(feature = "diagnostics")]
    lockmeter::seg(lockmeter::SEG_WALK, walking);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        if known_view || skipped {
            crate::copystat::C::WatchKnownView
        } else {
            crate::copystat::C::WatchFailed
        },
        failed as u64,
    );
    if failed && !known_view && !skipped {
        notwatched::failed(first * PAGE);
        #[cfg(feature = "diagnostics")]
        if guarded {
            failed_asking(first * PAGE, last * PAGE);
        }
    }
    let (guarded, seq) = if failed {
        count = 0;
        if !guarded {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let guarding = std::time::Instant::now();
        let written = guard(first * PAGE, last * PAGE);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(
            crate::copystat::C::GuardUs,
            guarding.elapsed().as_micros() as u64,
        );
        #[cfg(feature = "diagnostics")]
        lockmeter::seg(lockmeter::SEG_GUARD, guarding);
        let g = written?;
        (g.written, g.whole.then_some(g.seq))
    } else {
        (Vec::new(), None)
    };
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::WatchUs, started.elapsed().as_micros() as u64);
        slow(started.elapsed().as_micros() as u64);
    }
    #[cfg(feature = "diagnostics")]
    let noting = std::time::Instant::now();
    j.asked += 1;
    let now = j.asked;
    // `VICTORY_ALLOC_FREE` (A5): the pages in the thread's kept list.
    let alloc_free = crate::alloc_free::on();
    let mut pages: Vec<usize> = if alloc_free {
        PAGES.with(|p| {
            p.try_borrow_mut()
                .map(|mut v| std::mem::take(&mut *v))
                .unwrap_or_default()
        })
    } else {
        Vec::new()
    };
    pages.clear();
    pages.extend(j.found[..count].iter().map(|&at| at / PAGE).chain(guarded));
    for &page in &pages {
        note(j, page, now);
    }
    #[cfg(feature = "diagnostics")]
    lockmeter::seg(lockmeter::SEG_NOTE, noting);
    // The light refresh: the guards were asked, and what they found is
    // noted. The blocks they made clean are known by their bits from now
    // on (the journal's lock is still held: no other asking came between).
    if failed && light != 0 {
        LIGHT_ASKS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        let publishing = std::time::Instant::now();
        publish(j, &pages, first * PAGE, last * PAGE, told());
        #[cfg(feature = "diagnostics")]
        lockmeter::seg(lockmeter::SEG_PUBLISH, publishing);
    }
    if alloc_free {
        PAGES.with(|p| {
            if let Ok(mut kept) = p.try_borrow_mut() {
                *kept = pages;
            }
        });
    }
    // A view that is not all guarded now (blocks unmapped, or refused the
    // guard) is looked at again at every refresh, as before.
    let memo = (!failed || seq.is_some()).then_some(Memo {
        from: start,
        to: end,
        now,
        guards: seq,
    });
    Some((now, written_in(j, first, last), memo))
}

/// Diagnostics: one in 2,048 of the askings the kernel's write watch
/// refused for memory the guards did not know (some 200 a frame in the
/// first rooms, each followed by a question to Windows about the memory):
/// what the memory is and what the guards hold of its first block.
#[cfg(feature = "diagnostics")]
fn failed_asking(start: usize, end: usize) {
    lock_site!(LOOKUPS);
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 2048 != 0 {
        return;
    }
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    crate::vram_home::asked(start, crate::vram_home::Ask::Query);
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(start as *const _, &mut info, size_of_val(&info)) };
    let (protected, clean, absent, viewed) = {
        let g = guards();
        let b = start / BLOCK;
        (
            g.protected.contains(&b),
            g.clean.contains(&b),
            g.absent.contains(&b),
            g.viewed.contains(&b),
        )
    };
    // Shown at other addresses too (this tree's index of views).
    let aliased = aliases_on() && !shown().aliases(start / BLOCK).is_empty();
    tracing::info!(
        "a failed write-watch asking (one in 2048): {start:#x}+{:#x}; Windows says (answered {n}): base {:#x} region {:#x} state {:#x} type {:#x} protect {:#x} allocation protect {:#x}; \
         the guards of its first block: protected {protected} clean {clean} absent {absent} viewed {viewed} aliased {aliased}; is a view: {}",
        end - start,
        info.BaseAddress as usize,
        info.RegionSize,
        info.State,
        info.Type,
        info.Protect,
        info.AllocationProtect,
        is_view(start, end)
    );
}

impl Tracked {
    /// Takes changed pages of `[from, to)`, cut to the tracked range. A
    /// partial page stays changed so a later take can read its other bytes.
    pub(crate) fn take(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return Vec::new();
        }
        let Some((_, pages)) = writes(from, to, guards_allowed()) else {
            return Vec::new();
        };
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for (page, write) in pages {
            if seen.get(&page).is_some_and(|&last| last >= write) {
                continue;
            }
            let (start, end) = ((page * PAGE).max(from), ((page + 1) * PAGE).min(to));
            if start >= end {
                continue;
            }
            // Keep partial pages dirty: the caller has not taken the rest.
            if (page * PAGE).max(self.start) >= from && ((page + 1) * PAGE).min(self.end) <= to {
                seen.insert(page, write);
            }
            match ranges.last_mut() {
                Some((_, last)) if *last == start => *last = end,
                _ => ranges.push((start, end)),
            }
        }
        ranges
    }
}

/// Whether refreshes skip what cannot have changed (`VICTORY_REFRESH_FAST`,
/// on; `=0` as before): a copy remembers ranges it brought up to date
/// ([`Memo`]) and takes them again only when the journal or the guards say
/// something there changed since; and view memory we guard is not asked of
/// the kernel's write watch, which refuses it.
pub(crate) fn fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_FAST").is_none_or(|v| v != "0"))
}

/// What a copy knows of a range it brought up to date ([`writes_memo`]):
/// every byte of `[from, to)` was current at asking `now`, and (for view
/// memory) every block of it guarded and clean at guard change `guards`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Memo {
    pub(crate) from: usize,
    pub(crate) to: usize,
    now: u64,
    /// `None`: write-watched memory, which needs the submission's asking to
    /// stand over the range to be answered from the journal.
    guards: Option<u64>,
}

impl Memo {
    /// Whether `[from, to)` (inside the memo's range) is still current: no
    /// page of it noted written after the memo's asking, no block of it
    /// opened or remapped since, and for write-watched memory the
    /// submission's asking standing over it (else the kernel must be asked,
    /// as [`writes`] would).
    pub(crate) fn holds(&self, from: usize, to: usize) -> bool {
        if from < self.from || to > self.to || from >= to {
            return false;
        }
        let (first, last) = (from / PAGE, to.div_ceil(PAGE));
        {
            let j = journal_read();
            if self.guards.is_none() && !j.ahead.iter().any(|&(a, b)| a <= first && last <= b) {
                return false;
            }
            if changed_after(&j.bucket, &j.written, first, last, self.now) {
                return false;
            }
        }
        if let Some(seq) = self.guards {
            let g = guards();
            let (first, last) = (from / BLOCK, to.div_ceil(BLOCK));
            if changed_after(&g.bucket, &g.changed_at, first, last, seq) {
                return false;
            }
        }
        true
    }
}

/// Whether any unit of `[first, last)` has a number above `after` in `at`
/// (unit -> number), looked up through `bucket` (unit / [`BUCKET`] -> the
/// highest number there).
fn changed_after(
    bucket: &BTreeMap<usize, u64>,
    at: &BTreeMap<usize, u64>,
    first: usize,
    last: usize,
    after: u64,
) -> bool {
    bucket
        .range(first / BUCKET..=(last - 1) / BUCKET)
        .filter(|&(_, &most)| most > after)
        .any(|(&b, _)| {
            at.range((b * BUCKET).max(first)..((b + 1) * BUCKET).min(last))
                .any(|(_, &n)| n > after)
        })
}

/// Guarded blocks of view memory.
const BLOCK: usize = PAGE;

/// `VICTORY_VIEW_ASK=1` (or `VICTORY_GUARD_ASK=1`): view memory is asked
/// of the kernel as other memory ([`known_view`] says no).
fn view_ask() -> bool {
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ASK.get_or_init(|| {
        ["VICTORY_VIEW_ASK", "VICTORY_GUARD_ASK"]
            .iter()
            .any(|n| std::env::var_os(n).is_some_and(|v| v == "1"))
    })
}

/// Whether the block holding `start` is view memory the guards already
/// hold (read-only by our hand, or noted absent): asking the kernel's write
/// watch about it can only fail. `VICTORY_VIEW_ASK=1` (or
/// `VICTORY_GUARD_ASK=1`) asks the kernel anyway, as before.
fn known_view(start: usize) -> bool {
    lock_site!(LOOKUPS);
    if view_ask() {
        return false;
    }
    let first = start / BLOCK;
    // The light refresh: a block known by its bit is read-only by our hand
    // or a hole the guards noted, which is what they are asked below.
    if light() && PUBLISHED.all(first, first + 1) {
        return true;
    }
    let g = guards();
    g.protected.contains(&first)
        || g.absent.contains(&first)
        || (view_known() && g.viewed.contains(&first))
}

struct Guards {
    /// Blocks we made read-only.
    protected: states::Mirrored<{ states::PROTECTED }>,
    /// Of those, the ones not written since a copy took them.
    clean: states::Mirrored<{ states::CLEAN }>,
    /// Blocks already copied as zeros. While they remain wholly uncommitted,
    /// the copy can skip hundreds of MB of failing kernel reads per world frame.
    absent: states::Mirrored<{ states::ABSENT }>,
    /// Counts changes that leave a block not clean (a write opened it, the
    /// runtime remapped it): [`Memo`]s of view memory are against it.
    seq: u64,
    /// `crate::writeback::dirty_on`: blocks of cached garlic made clean with
    /// no guard; the title's write-backs make them not clean again
    /// ([`drain_clwb`]).
    clwb: BTreeSet<usize>,
    /// Block -> the change ([`Guards::seq`]) that last left it not clean.
    changed_at: BTreeMap<usize, u64>,
    /// Per [`BUCKET`] blocks: the highest of `changed_at` there.
    bucket: BTreeMap<usize, u64>,
    /// Block ranges a write through the kernel is under way in
    /// ([`writing`]): not guarded again until it is done, or it fails.
    busy: Vec<(usize, usize, std::time::Instant)>,
    /// Diagnostics: block -> what last left it not clean ([`opened`]).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    why: BTreeMap<usize, u8>,
    /// With [`view_known`]: blocks made read-only at least once since the
    /// runtime last mapped or unmapped them. They are view memory whether
    /// their guard stands now or a write has opened it.
    viewed: states::Mirrored<{ states::VIEWED }>,
    /// Blocks a write opened (a fault, a kernel write, our own) since they
    /// were last guarded; a remap is not a write. Lazy copy-back claims
    /// none of them ([`lazy_refusal`]).
    written_open: BTreeSet<usize>,
    /// With [`absent_once`]: for blocks of `absent`, when ([`guard_ms`])
    /// Windows last said they are uncommitted.
    verified: BTreeMap<usize, u64>,
    /// With the light refresh and notes kept for good ([`told`]): the
    /// blocks of `verified` that [`publish`] has looked at. Those of them
    /// that lie in a placeholder reservation ([`placeholder`]) are known by
    /// their bits ([`PUBLISHED`]) until the runtime tells of them; the
    /// others are answered from their notes, which then grow old
    /// ([`note_life`]).
    holes: BTreeSet<usize>,
}

/// Whether a block once guarded stays known as view memory while its
/// guard is open (`VICTORY_VIEW_KNOWN=1`; off by default).
///
/// A range whose first block the title wrote since the last check has
/// that block neither read-only nor noted absent, so nothing says it is a
/// view: the kernel's write watch is asked and fails, and then Windows is
/// asked what the memory is (`is_view`), a walk of the page tables to the
/// end of the pages that share the first one's state. In runs 222 and 225
/// that was 338-450 failed askings a frame and 6.5-7.8 ms a frame of the
/// submitting thread in `VirtualQuery`. With the switch the block is
/// remembered from the time it was first made read-only until the runtime
/// maps or unmaps it ([`title_memory_remapped`]).
///
/// `VICTORY_VIEW_KNOWN=alt`: twenty seconds with, twenty without, in turn,
/// each change said in the log, for measuring it in one scene. (Blocks
/// noted in one phase are forgotten at a remapping in either.)
fn view_known() -> bool {
    /// 0 off, 1 on, 2 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("VICTORY_VIEW_KNOWN").as_deref() {
        Ok("1") => 1,
        Ok("alt") => 2,
        _ => 0,
    }) {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH
                .get_or_init(std::time::Instant::now)
                .elapsed()
                .as_secs()
                / 20)
                % 2
                == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "view memory stays known while its guard is open from now (VICTORY_VIEW_KNOWN=alt): {}",
                    if on { "ON" } else { "off, as usual" }
                );
            }
            on
        }
    }
}

/// Diagnostics: what left a guarded block not clean (`crate::stale_diag`).
/// The `ALIAS` bit: at another address showing the same pages.
pub(crate) mod opened {
    pub(crate) const FAULT: u8 = 1;
    pub(crate) const KERNEL: u8 = 2;
    pub(crate) const OURS: u8 = 3;
    pub(crate) const SECTION: u8 = 4;
    pub(crate) const KERNEL_DONE: u8 = 5;
    pub(crate) const WRITE_BACK: u8 = 6;
    pub(crate) const REMAP_ABSENT: u8 = 7;
    pub(crate) const REMAP: u8 = 8;
    /// Another address of its pages could not be guarded (`protect_alias`).
    pub(crate) const UNGUARDED: u8 = 9;
    pub(crate) const ALIAS: u8 = 0x10;

    #[cfg(feature = "diagnostics")]
    pub(crate) fn name(why: u8) -> String {
        let base = match why & 0xf {
            0 => "never-clean",
            FAULT => "title-fault",
            KERNEL => "kernel-write",
            OURS => "ours",
            SECTION => "section-write",
            KERNEL_DONE => "kernel-write-done",
            WRITE_BACK => "write-back",
            REMAP_ABSENT => "remap-absent",
            REMAP => "remap",
            UNGUARDED => "unguarded",
            _ => "?",
        };
        if why & ALIAS != 0 {
            format!("alias:{base}")
        } else {
            base.to_string()
        }
    }
}

impl Guards {
    fn busy(&self, block: usize) -> bool {
        self.busy.iter().any(|&(a, b, _)| a <= block && block < b)
    }
}

static GUARDS: Mutex<Guards> = Mutex::new(Guards {
    protected: states::Mirrored::new(),
    clean: states::Mirrored::new(),
    absent: states::Mirrored::new(),
    seq: 0,
    changed_at: BTreeMap::new(),
    bucket: BTreeMap::new(),
    busy: Vec::new(),
    why: BTreeMap::new(),
    viewed: states::Mirrored::new(),
    written_open: BTreeSet::new(),
    clwb: BTreeSet::new(),
    verified: BTreeMap::new(),
    holes: BTreeSet::new(),
});

/// `crate::writeback::dirty_on`: the blocks the title wrote back since the
/// last drain are not clean any more, with every address that shows them;
/// switched off, so is every block left unguarded.
fn drain_clwb(g: &mut Guards) {
    let mut written = Vec::new();
    crate::writeback::take_dirty(|block| written.push(block));
    // Switched off live: every cached-garlic block left to the write-backs
    // (stage 3's hooked blocks stay theirs; that switch is read once).
    if !crate::writeback::dirty_on() {
        written.extend(g.clwb.iter().copied().filter(|&b| clwb_kind(b)));
    }
    for block in written {
        // Only blocks left to the write-backs: a guarded one says it by its
        // fault.
        if !g.clwb.remove(&block) {
            continue;
        }
        if g.clean.remove(&block) {
            unclean(g, block, opened::FAULT);
            if aliases_on() {
                for other in shown().aliases(block) {
                    if g.clean.remove(&other) {
                        unclean(g, other, opened::FAULT | opened::ALIAS);
                    }
                }
            }
        }
    }
}

/// Whether left-unguarded block `block` is the write-backs' (cached garlic),
/// not stage 3's hooks'.
fn clwb_kind(block: usize) -> bool {
    !crate::classhooks::active() || !crate::classhooks::hooked(block) || {
        crate::writeback::dirty_block(block)
    }
}

/// Stage 3's class hooks (`crate::classhooks`): what they noted reaches the
/// guards' "opened" now (S3.1's flush, before it takes what is dirty).
pub(crate) fn drain_hooked() {
    if crate::writeback::dirty_pending() {
        drop(guards());
    }
}

/// Block `block` is no longer clean (opened, or remapped): a change.
fn unclean(g: &mut Guards, block: usize, why: u8) {
    // R1: a look at this page is due (`crate::r1dirty`), whatever opened it.
    crate::r1dirty::mark(block);
    crate::hints::marked(block);
    // The card's copy of a BCPack destination (`VICTORY_VK_GPU_BCPACK_
    // DIRECT`) is stale after a title write, a remap or a write-back. Not
    // for the reasons whose start already dropped it, synchronously
    // ([`writing`]: `KERNEL`, its queued end `KERNEL_DONE`;
    // [`title_memory_written`]: `OURS`): those may be drained after
    // dstorage offered its slot for the very write they report.
    #[cfg(feature = "vk")]
    if !matches!(
        why & !opened::ALIAS,
        opened::OURS | opened::KERNEL | opened::KERNEL_DONE
    ) {
        victory_vk::produced::invalidate((block * BLOCK) as u64, BLOCK as u64);
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::poolcensus::opened(block * BLOCK, why);
    // S3.1: a page on a tile is pushed again.
    #[cfg(windows)]
    crate::s31::dirtied(block * BLOCK, why);
    // The light refresh: not known by its bit from now on ([`PUBLISHED`];
    // nothing to do where no bit was ever set). Before the caller gives
    // write access back.
    unpublish(block);
    // A write, not a remap (what a remap shows is new, not written).
    if !matches!(why & !opened::ALIAS, opened::REMAP | opened::REMAP_ABSENT) {
        g.written_open.insert(block);
        #[cfg(feature = "diagnostics")]
        crate::r1probe::dirtied(block);
    }
    #[cfg(feature = "diagnostics")]
    g.why.insert(block, why);
    #[cfg(not(feature = "diagnostics"))]
    let _ = why;
    g.seq += 1;
    let seq = g.seq;
    g.changed_at.insert(block, seq);
    let b = g.bucket.entry(block / BUCKET).or_insert(0);
    *b = (*b).max(seq);
}

/// Whether `block` is noted absent (a hole the title may fill with no one
/// telling: only an asking finds it, `look_at_holes`). R1 slice 2.
pub(crate) fn block_absent(block: usize) -> bool {
    states::STATES.get(block) & states::ABSENT != 0
}

/// For guarded view memory, whether `block` is open (written since it was
/// last guarded) by its state byte, with no lock; `None` for memory the
/// guards don't know (write-watched). (`crate::r1probe`; R1 slice 2.)
pub(crate) fn block_open(block: usize) -> Option<bool> {
    let b = states::STATES.get(block);
    if b & states::ABSENT != 0 {
        Some(false)
    } else if b & (states::PROTECTED | states::VIEWED) != 0 {
        Some(b & states::CLEAN == 0)
    } else {
        None
    }
}

/// What [`guard`] found of a range of view memory.
struct Guarded {
    /// The pages of blocks written since they were last guarded.
    written: Vec<usize>,
    /// The guards' change count when it looked ([`Guards::seq`]).
    seq: u64,
    /// Whether every block of the range is guarded and clean now.
    whole: bool,
}

/// The journal's lock, to write (metered in diagnostics, [`lockmeter`]).
#[cfg(not(feature = "diagnostics"))]
fn journal() -> JournalWrite<std::sync::RwLockWriteGuard<'static, Journal>> {
    JournalWrite(JOURNAL.write().unwrap_or_else(|e| e.into_inner()))
}

#[cfg(feature = "diagnostics")]
fn journal() -> JournalWrite<lockmeter::Metered<std::sync::RwLockWriteGuard<'static, Journal>>> {
    let began = std::time::Instant::now();
    let guard = JOURNAL.write().unwrap_or_else(|e| e.into_inner());
    JournalWrite(lockmeter::metered(
        guard,
        0,
        began.elapsed().as_nanos() as u64,
    ))
}

/// The journal held to write: as it is let go, ranges asked ahead in the
/// meantime are shown to [`nothing_noted_free`] ([`AHEAD_SEEN`]).
struct JournalWrite<G: std::ops::DerefMut<Target = Journal>>(G);

impl<G: std::ops::DerefMut<Target = Journal>> std::ops::Deref for JournalWrite<G> {
    type Target = Journal;
    fn deref(&self) -> &Journal {
        &self.0
    }
}

impl<G: std::ops::DerefMut<Target = Journal>> std::ops::DerefMut for JournalWrite<G> {
    fn deref_mut(&mut self) -> &mut Journal {
        &mut self.0
    }
}

impl<G: std::ops::DerefMut<Target = Journal>> Drop for JournalWrite<G> {
    fn drop(&mut self) {
        // (Still held: what it shows is what was noted under it.)
        if AHEAD_GREW.swap(false, std::sync::atomic::Ordering::SeqCst) {
            *AHEAD_SEEN.lock().unwrap_or_else(|e| e.into_inner()) =
                Some(std::sync::Arc::from(self.0.ahead.as_slice()));
        }
    }
}

/// `VICTORY_JOURNAL_FREE` (toggled!, on by default; `=0` off):
/// [`nothing_noted`] answers without the journal's lock
/// ([`nothing_noted_free`]). Run 748 (house, release, in-run A/B, 8 clean
/// cycles): victory-submit busy -0.6 +-0.3 ms a frame, at work -0.6 +-0.5,
/// wall -0.5 +-0.6 (within noise); all ~1,750 light checks a frame
/// answered without the lock. Run 726's lock
/// meter (house, diag): the submitting thread waited 3.6 ms a frame for
/// the journal's shared lock in 1,689 takings, 1,495 of them this light
/// check, and the helpers 13.7 ms; the waits are for its holders alone,
/// whose takings hold it across kernel calls (`guard()` 2.2 ms a frame on
/// the submitting thread, 3.2 on the helpers, 2.8 on ours).
fn journal_free() -> bool {
    #[cfg(test)]
    if LOCKED_ONLY.get() {
        return false;
    }
    crate::toggled!("VICTORY_JOURNAL_FREE", on)
}

#[cfg(test)]
thread_local! {
    /// A test asks [`nothing_noted`] under the lock, to compare.
    static LOCKED_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The ranges asked ahead as of the journal's last holder to grow them
/// (`None`: none, or let go since: [`quiet_ahead_moved`]).
static AHEAD_SEEN: std::sync::Mutex<Option<std::sync::Arc<[(usize, usize)]>>> =
    std::sync::Mutex::new(None);
/// A range was asked ahead under the journal's present holder.
static AHEAD_GREW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Since the last line: light checks answered without the lock, and those
/// that went to it after all.
static FREE_COUNTS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`nothing_noted`] with no lock, for pages `[first, last)` taken at
/// `taken` (`None`: ask under the lock). Sound because the answer only
/// ever moves towards "something new" while it is read, except where it
/// is shown to have not moved:
/// - a page's stamp only grows ([`states::STAMPS`]), so stamps read one by
///   one are each at least what a holder before the read had noted;
/// - a block's bit ([`PUBLISHED`]) is set only by [`publish`], under the
///   journal, after the same asking raised the stamps of the pages it found
///   written (a SeqCst bit read after a Release stamp sees the stamp); a
///   bit cleared meanwhile only answers "something" or nothing new later;
/// - a range asked ahead is shown only when its holder lets the journal go,
///   all its notes made ([`JournalWrite`]); ranges are let go behind the
///   mark of [`quiet_ahead_moved`], which also takes them from the reader
///   first; an answer that leaned on a range is dropped if the mark moved
///   while it was read.
fn nothing_noted_free(first: usize, last: usize, taken: &[u64]) -> Option<bool> {
    use std::sync::atomic::Ordering::SeqCst;
    if !journal_flat() {
        return None;
    }
    let mark = QUIET_AHEAD.load(SeqCst);
    let ahead = AHEAD_SEEN.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let covered = ahead
        .as_ref()
        .is_some_and(|a| a.iter().any(|&(a, b)| a <= first && last <= b));
    if !covered && !PUBLISHED.all(first * PAGE / BLOCK, (last * PAGE).div_ceil(BLOCK)) {
        return Some(false);
    }
    let same = states::STAMPS.none_after(first, taken);
    if covered && QUIET_AHEAD.load(SeqCst) != mark {
        return None;
    }
    if same && !covered {
        LIGHT_ASKS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    Some(same)
}

/// With the frame line: [`FREE_COUNTS`] per frame. Nothing while off.
pub(crate) fn free_line(frames: f64) {
    let [free, locked] =
        [0, 1].map(|i| FREE_COUNTS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if free + locked == 0 {
        return;
    }
    tracing::info!(
        "light checks per frame without the journal's lock (VICTORY_JOURNAL_FREE): {:.0}, {:.1} went to the lock",
        free as f64 / frames,
        locked as f64 / frames,
    );
}

/// Whether the journal's askings that only read it share its lock
/// (`VICTORY_JOURNAL_RW`; on by default since run 662 with
/// `VICTORY_WIDE_REFRESH`, `=0` off; flips with the in-run A/B). Run 659:
/// journal waits under the wide refresh 19.6 -> 15.7 ms a frame, wall not
/// worse (-0.3 +-1.1).
/// Run 657: the journal's lock was held 8.7 ms a frame on the submitting
/// thread against 15.9 ms of copies brought up to date, and with
/// `VICTORY_WIDE_REFRESH` the helpers waited 12.9 ms a frame for it, most
/// of it in the light check ([`nothing_noted`]), which only reads. With
/// the switch those askings ([`nothing_noted`], [`asked`], `Memo::holds`,
/// [`stamp`]) hold it to read, side by side; everything that changes the
/// journal holds it alone, as before. Off: every taking holds it alone,
/// as with the mutex it was.
fn journal_rw() -> bool {
    crate::toggled!("VICTORY_JOURNAL_RW", on)
}

/// The journal, to read: shared with other readers with [`journal_rw`],
/// else alone.
enum JournalRead {
    Shared(std::sync::RwLockReadGuard<'static, Journal>),
    Alone(std::sync::RwLockWriteGuard<'static, Journal>),
}

impl std::ops::Deref for JournalRead {
    type Target = Journal;
    fn deref(&self) -> &Journal {
        match self {
            JournalRead::Shared(g) => g,
            JournalRead::Alone(g) => g,
        }
    }
}

#[cfg(not(feature = "diagnostics"))]
fn journal_read() -> JournalRead {
    if journal_rw() {
        JournalRead::Shared(JOURNAL.read().unwrap_or_else(|e| e.into_inner()))
    } else {
        JournalRead::Alone(JOURNAL.write().unwrap_or_else(|e| e.into_inner()))
    }
}

#[cfg(feature = "diagnostics")]
fn journal_read() -> lockmeter::Metered<JournalRead> {
    let began = std::time::Instant::now();
    let (guard, which) = if journal_rw() {
        (
            JournalRead::Shared(JOURNAL.read().unwrap_or_else(|e| e.into_inner())),
            2,
        )
    } else {
        (
            JournalRead::Alone(JOURNAL.write().unwrap_or_else(|e| e.into_inner())),
            0,
        )
    };
    lockmeter::metered(guard, which, began.elapsed().as_nanos() as u64)
}

#[cfg(not(feature = "diagnostics"))]
type GuardsHeld = std::sync::MutexGuard<'static, Guards>;
#[cfg(feature = "diagnostics")]
type GuardsHeld = lockmeter::Metered<std::sync::MutexGuard<'static, Guards>>;

#[cfg_attr(feature = "diagnostics", track_caller)]
/// Runs `f` with the guards' lock held: the read probe
/// (`crate::readback_probe`) changes title pages' protection by the guard
/// bit, and must not do so between a guard's query and its change here.
#[cfg(feature = "diagnostics")]
pub(crate) fn guards_held<R>(f: impl FnOnce() -> R) -> R {
    let _g = guards();
    f()
}

fn guards() -> GuardsHeld {
    #[cfg(feature = "diagnostics")]
    let before = WAITED.with(|w| w.get()[0]);
    let g = locked(&GUARDS, 0);
    #[cfg(feature = "diagnostics")]
    titlemeter::guards_taken(WAITED.with(|w| w.get()[0]).saturating_sub(before));
    #[cfg(feature = "diagnostics")]
    let mut g = lockmeter::metered(g, 1, lockmeter::waited_guards());
    #[cfg(not(feature = "diagnostics"))]
    let mut g = g;
    // Writes told and queued meanwhile (`VICTORY_WRITTEN_QUEUE`,
    // `VICTORY_WRITING_QUEUE`).
    if WRITTEN_QN.load(std::sync::atomic::Ordering::SeqCst) != 0 {
        drain_written(&mut g);
    }
    // The title's write-backs meanwhile (`VICTORY_CLWB_DIRTY`), and with it
    // turned off, every block it left unguarded.
    if crate::writeback::dirty_pending() || (!g.clwb.is_empty() && !crate::writeback::dirty_on()) {
        drain_clwb(&mut g);
    }
    #[cfg(feature = "diagnostics")]
    held::took(&held::GUARDS);
    // With the guard port (`VICTORY_PORT_GUARD`, [`port_guard`]): what faults opened meanwhile.
    if port_guard() {
        drain_faults(&mut g);
    }
    g
}

/// What the runtime's views show, for the guards: a physical page can be
/// shown at several addresses (the title maps its pages into a pool view
/// for the CPU, then has the GPU map the same pages into its tiled heap,
/// `CopyPageMappingsBatchX`), and a write through one address changes what
/// all of them show.
///
/// The guards protected only the address a copy asked about. A texture in
/// the GPU's heap was guarded there while the title wrote its pages through
/// the pool view, which faults into nothing: the texture counted as
/// unwritten, and only the hash every eighth frame (`crate::texture`) took
/// the new contents. The boot movie's frames (planes written by the CPU
/// decoder each frame) showed up to eight frames late, plane by plane on
/// different frames. So a block is guarded at every address that shows it,
/// and a write through any of them counts for all of them.
/// `VICTORY_GUARD_ALIASES=0` guards the asked address only, as before.
struct Shown {
    /// Views by address: bytes, the section, the offset in it.
    views: BTreeMap<usize, (usize, usize, u64)>,
    /// Views of up to `SMALL` blocks (the GPU heap's mappings are one page
    /// each), by section block (section, offset / BLOCK): the blocks that
    /// show it.
    small: BTreeMap<(usize, u64), Vec<usize>>,
    /// Larger views (the pool's), by section: first section block, blocks,
    /// first address block. Few, and kept whole: indexing them block by
    /// block cost a pass over every page of a pool view at each remapping,
    /// under the runtime's remapping lock (run 65: texture refreshes waited
    /// 24 ms a frame for it, against 2.5).
    big: std::collections::HashMap<usize, Vec<(u64, usize, usize)>>,
}

/// Views of up to this many blocks are indexed block by block.
const SMALL: usize = 16;

/// Addresses of one page past which its views are guarded each by itself
/// (from the fork's 8dd30ab): the title shows one filler page wherever its
/// tiled heap has nothing, at thousands of addresses, and looking through
/// them all at every guard and write cost more than the page is worth.
pub(crate) const MANY_VIEWS: usize = 64;

static SHOWN: std::sync::LazyLock<Mutex<Shown>> = std::sync::LazyLock::new(|| {
    Mutex::new(Shown {
        views: BTreeMap::new(),
        small: BTreeMap::new(),
        big: std::collections::HashMap::new(),
    })
});

#[cfg_attr(feature = "diagnostics", track_caller)]
fn shown() -> std::sync::MutexGuard<'static, Shown> {
    let s = locked(&*SHOWN, 1);
    #[cfg(feature = "diagnostics")]
    held::took(&held::SHOWN);
    s
}

thread_local! {
    /// This thread's time waiting for the guards' and the shown views'
    /// locks, in nanoseconds ([`lock_waits`]).
    static WAITED: std::cell::Cell<[u64; 2]> = const { std::cell::Cell::new([0; 2]) };
}

/// Takes `lock`, counting a wait for it against `which` of [`WAITED`].
fn locked<T>(lock: &'static Mutex<T>, which: usize) -> std::sync::MutexGuard<'static, T> {
    match lock.try_lock() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let since = std::time::Instant::now();
            let g = lock.lock().unwrap_or_else(|e| e.into_inner());
            let waited = since.elapsed().as_nanos() as u64;
            WAITED.with(|w| {
                let mut t = w.get();
                t[which] += waited;
                w.set(t);
            });
            g
        }
    }
}

/// Diagnostics: the title's threads' guard faults and their waits for the
/// guards' lock, which our refreshes, askings and re-arming hold too
/// (AvatarManz's port 6 found 29 ms a frame of such waits on theirs).
#[cfg(feature = "diagnostics")]
pub(crate) mod fault_waits {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// Faults handled, their time in the handler, faults that waited for
    /// the guards' lock, and the time they waited (ns), since the last line.
    /// Then, with the guard port ([`port_guard`]), faults opened under their block's
    /// claim and their waits for a claim or the shown views' lock (ns).
    static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
    /// The longest wait since the last line (ns).
    static LONGEST: AtomicU64 = AtomicU64::new(0);

    pub(crate) fn waited(ns: u64) {
        if ns > 0 {
            COUNTS[2].fetch_add(1, Relaxed);
            COUNTS[3].fetch_add(ns, Relaxed);
            LONGEST.fetch_max(ns, Relaxed);
        }
    }

    pub(crate) fn fast(waited_ns: u64) {
        COUNTS[4].fetch_add(1, Relaxed);
        COUNTS[5].fetch_add(waited_ns, Relaxed);
        LONGEST.fetch_max(waited_ns, Relaxed);
    }

    pub(crate) fn handled(ns: u64) {
        COUNTS[0].fetch_add(1, Relaxed);
        COUNTS[1].fetch_add(ns, Relaxed);
    }

    /// Of [`fast`]'s waits, the one for the block's claim (held by another
    /// thread's arming, opening or claim), and the longest of those.
    static CLAIM: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

    pub(crate) fn claim(ns: u64) {
        if ns > 0 {
            CLAIM[0].fetch_add(1, Relaxed);
            CLAIM[1].fetch_add(ns, Relaxed);
            CLAIM[2].fetch_max(ns, Relaxed);
        }
    }

    /// Per frame.
    pub(crate) fn line(frames: f64) {
        let [n, ns, waits, waited, fast, fast_waited] =
            [0, 1, 2, 3, 4, 5].map(|i| COUNTS[i].swap(0, Relaxed) as f64);
        let longest = LONGEST.swap(0, Relaxed) as f64;
        let [claims, claim_ns, claim_most] = [0, 1, 2].map(|i| CLAIM[i].swap(0, Relaxed) as f64);
        tracing::info!(
            "guard faults of the title's threads per frame: {:.0}, {:.2} ms in the handler; {:.0} waited for the guards' lock, \
             {:.2} ms in all; {:.0} taken under the block's claim (VICTORY_PORT_GUARD), {:.2} ms waiting for a claim or the \
             views' lock (longest wait {:.2} ms since the last line); of that, {:.1} faults waited for the block's claim, {:.2} ms \
             (longest {:.2} ms)",
            n / frames,
            ns / frames / 1e6,
            waits / frames,
            waited / frames / 1e6,
            fast / frames,
            fast_waited / frames / 1e6,
            longest / 1e6,
            claims / frames,
            claim_ns / frames / 1e6,
            claim_most / 1e6
        );
    }
}

/// Nanoseconds this thread has waited for the guards' lock and for the
/// shown views' lock since it started (DirectStorage's debug summary
/// subtracts two of these around a request).
pub fn lock_waits() -> [u64; 2] {
    WAITED.with(std::cell::Cell::get)
}

fn aliases_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GUARD_ALIASES").is_none_or(|v| v != "0"))
}

impl Shown {
    /// The section block `block` shows, if a view of the runtime's holds it.
    fn section_block(&self, block: usize) -> Option<(usize, u64)> {
        let at = block * BLOCK;
        let (&base, &(_, section, offset)) = self
            .views
            .range(..=at)
            .next_back()
            .filter(|(base, view)| *base + view.0 > at)?;
        Some((section, (offset + (at - base) as u64) / BLOCK as u64))
    }

    /// Every address that shows section blocks `[first, last)` of
    /// `section`, as runs: (first address block, first section block,
    /// blocks).
    fn runs(&self, section: usize, first: u64, last: u64) -> Vec<(usize, u64, usize)> {
        let mut runs: Vec<(usize, u64, usize)> = self
            .small
            .range((section, first)..(section, last))
            .filter(|(_, blocks)| blocks.len() <= MANY_VIEWS)
            .flat_map(|(&(_, k), blocks)| blocks.iter().map(move |&b| (b, k, 1)))
            .collect();
        for &(o, n, b) in self.big.get(&section).into_iter().flatten() {
            let (lo, hi) = (o.max(first), (o + n as u64).min(last));
            if lo < hi {
                runs.push((b + (lo - o) as usize, lo, (hi - lo) as usize));
            }
        }
        runs
    }

    /// The other blocks that show what `block` shows.
    fn aliases(&self, block: usize) -> Vec<usize> {
        let Some((section, k)) = self.section_block(block) else {
            return Vec::new();
        };
        self.runs(section, k, k + 1)
            .into_iter()
            .map(|(b, _, _)| b)
            .filter(|&b| b != block)
            .collect()
    }

    /// The blocks outside `[first, last)` that show what its blocks show.
    fn aliases_of_range(&self, first: usize, last: usize) -> Vec<usize> {
        self.aliases_of_range_from(first, last)
            .into_iter()
            .map(|(other, _)| other)
            .collect()
    }

    /// [`Shown::aliases_of_range`], each with the block of `[first, last)`
    /// whose pages it shows.
    fn aliases_of_range_from(&self, first: usize, last: usize) -> Vec<(usize, usize)> {
        let (start, end) = (first * BLOCK, last.saturating_mul(BLOCK));
        let head = self
            .views
            .range(..=start)
            .next_back()
            .filter(|(base, view)| *base + view.0 > start)
            .map(|(&b, &v)| (b, v));
        let rest = self
            .views
            .range(start.saturating_add(1)..end)
            .map(|(&b, &v)| (b, v));
        let mut out = Vec::new();
        for (base, (len, section, offset)) in head.into_iter().chain(rest) {
            let (lo, hi) = (base.max(start), (base + len).min(end));
            if lo >= hi {
                continue;
            }
            let k0 = (offset + (lo - base) as u64) / BLOCK as u64;
            let k1 = (offset + (hi - base) as u64).div_ceil(BLOCK as u64);
            // Views start at whole blocks of the address space and of the
            // section, so section block `k` is shown here at this block.
            let here = |k: u64| base / BLOCK + (k - offset / BLOCK as u64) as usize;
            for (b, k, n) in self.runs(section, k0, k1) {
                out.extend(
                    (0..n)
                        .map(|i| (b + i, here(k + i as u64)))
                        .filter(|(x, _)| !(first..last).contains(x)),
                );
            }
        }
        out
    }

    fn add(&mut self, at: usize, len: usize, section: usize, offset: u64) {
        self.views.insert(at, (len, section, offset));
        let (n, first) = (len.div_ceil(BLOCK), offset / BLOCK as u64);
        if n <= SMALL {
            for k in 0..n {
                self.small
                    .entry((section, first + k as u64))
                    .or_default()
                    .push(at / BLOCK + k);
            }
        } else {
            self.big
                .entry(section)
                .or_default()
                .push((first, n, at / BLOCK));
        }
    }

    /// Forgets the views that touch `[at, at + len)`.
    fn forget(&mut self, at: usize, len: usize) {
        let end = at.saturating_add(len);
        let first = self
            .views
            .range(..=at)
            .next_back()
            .filter(|(base, view)| *base + view.0 > at)
            .map(|(base, _)| *base);
        let gone: Vec<usize> = first
            .into_iter()
            .chain(self.views.range(at.saturating_add(1)..end).map(|(b, _)| *b))
            .collect();
        for base in gone {
            let Some((len, section, offset)) = self.views.remove(&base) else {
                continue;
            };
            let (n, first) = (len.div_ceil(BLOCK), offset / BLOCK as u64);
            if n <= SMALL {
                for k in 0..n {
                    let key = (section, first + k as u64);
                    if let Some(blocks) = self.small.get_mut(&key) {
                        blocks.retain(|&b| b != base / BLOCK + k);
                        if blocks.is_empty() {
                            self.small.remove(&key);
                        }
                    }
                }
            } else if let Some(views) = self.big.get_mut(&section) {
                views.retain(|&(_, _, b)| b != base / BLOCK);
                if views.is_empty() {
                    self.big.remove(&section);
                }
            }
        }
    }
}

/// The addresses (64 KiB pages) of every title view that shows the page of
/// `at`, that page among them, for a write through a view of our own
/// (`crate::inplace::write_own`). `None`: the views are not looked at
/// (`VICTORY_GUARD_ALIASES=0`), `at` is in no view the guards know, or the
/// page is shown in more than [`MANY_VIEWS`] places.
pub(crate) fn views_of_page(at: usize) -> Option<Vec<usize>> {
    if !aliases_on() {
        return None;
    }
    let block = at / BLOCK;
    let s = shown();
    s.section_block(block)?;
    let mut all = s.aliases(block);
    if all.len() >= MANY_VIEWS {
        return None;
    }
    all.push(block);
    Some(all.into_iter().map(|b| b * BLOCK).collect())
}

/// The runtime mapped `[at, at + len)` as a view of `section` from `offset`
/// on (after [`title_memory_remapped`] of the range). Where the view shows
/// pages that are guarded at another address, it is guarded too: a write
/// through it is one to them.
pub(crate) fn view_mapped(at: usize, len: usize, section: usize, offset: u64) {
    lock_site!(TITLE);
    if !aliases_on() {
        return;
    }
    let (own, n, first) = (at / BLOCK, len.div_ceil(BLOCK), offset / BLOCK as u64);
    let others: Vec<(usize, u64, usize)> = {
        let mut s = shown();
        s.add(at, len, section, offset);
        s.runs(section, first, first + n as u64)
            .into_iter()
            .filter(|&(b, _, _)| !(own..own + n).contains(&b))
            .collect()
    };
    if others.is_empty() {
        return;
    }
    let mut g = guards();
    for (b, k, count) in others {
        // The other address's guarded blocks: guarded here too.
        let guarded: Vec<usize> = g.protected.range(b..b + count).copied().collect();
        for other in guarded {
            let mine = own + (k - first) as usize + (other - b);
            match protect_alias(&mut g, mine) {
                AliasGuard::Guarded => {
                    #[cfg(feature = "diagnostics")]
                    ALIASES[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                AliasGuard::Failed => unguarded_alias(&mut g, other),
                AliasGuard::Already | AliasGuard::Busy => {}
            }
        }
    }
}

/// The runtime wrote bytes `[offset, offset + len)` of `section` through a
/// view of its own (DirectStorage destinations): no guard faulted, so the
/// addresses that show those pages count as written.
pub fn title_pages_written(section: usize, offset: u64, len: usize) {
    lock_site!(TITLE);
    // A known write (`crate::known_writes`): the physical pages.
    #[cfg(windows)]
    crate::known_writes::note_pages(
        section,
        offset as usize,
        len,
        crate::known_writes::Kind::View,
    );
    if len == 0 || !aliases_on() {
        return;
    }
    let runs = {
        let s = shown();
        let first = offset / BLOCK as u64;
        s.runs(section, first, (offset + len as u64).div_ceil(BLOCK as u64))
    };
    if runs.is_empty() {
        return;
    }
    #[cfg(feature = "diagnostics")]
    let _site = titlemeter::enter(titlemeter::PAGES_WRITTEN);
    let runs: Vec<(usize, usize)> = runs.into_iter().map(|(b, _, count)| (b, count)).collect();
    if writing_queue() {
        // [`writing_queue`]: bits now, the rest at the next taker.
        for &(b, count) in &runs {
            for block in b..b + count {
                unpublish(block);
            }
        }
        tell(Told::Pages(runs));
        #[cfg(feature = "diagnostics")]
        titlemeter::QUEUED[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return;
    }
    let mut g = guards();
    pages_written(&mut g, &runs);
}

/// Blocks `runs` (first, count) written through a view of the runtime's own
/// ([`title_pages_written`]), under the guards' lock.
fn pages_written(g: &mut Guards, runs: &[(usize, usize)]) {
    for &(b, count) in runs {
        let clean: Vec<usize> = g.clean.range(b..b + count).copied().collect();
        for block in clean {
            g.clean.remove(&block);
            unclean(g, block, opened::SECTION | opened::ALIAS);
        }
    }
}

/// Guards `block`, another address of pages a copy has just taken through
/// its own address, so that a write through it faults too; true if it was
/// not guarded and now is. It is not noted clean (from the fork's
/// 8dd30ab): a copy of this address may not have taken the pages since
/// they were last written here, and noted clean it would not be told so.
/// Its next check reports it written once, then notes it clean.
fn protect_alias(g: &mut Guards, block: usize) -> AliasGuard {
    use windows_sys::Win32::System::Memory::PAGE_READONLY;
    if let Some(decided) = alias_decided(g, block) {
        return decided;
    }
    let _claim = Claims::of([block]);
    let mut old = 0;
    // SAFETY: title view memory; only its protection changes.
    let done = unsafe { vp((block * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old) != 0 };
    if done {
        alias_armed(g, block);
        AliasGuard::Guarded
    } else {
        AliasGuard::Failed
    }
}

/// What [`protect_alias`] does for `block` without a call to Windows, if
/// anything: already guarded or owned, or busy.
fn alias_decided(g: &Guards, block: usize) -> Option<AliasGuard> {
    if g.protected.contains(&block) {
        return Some(AliasGuard::Already);
    }
    // Owned by lazy copy-back (here or at another address): no access
    // there already.
    if crate::owner::on() && crate::owner::owned(block) {
        return Some(AliasGuard::Already);
    }
    // The end of the write under way there takes every address of its
    // pages again (`Writing`'s drop).
    if g.busy(block) {
        return Some(AliasGuard::Busy);
    }
    #[cfg(test)]
    if REFUSE.with(|r| r.borrow().contains(&block)) {
        return Some(AliasGuard::Failed);
    }
    None
}

/// `block`, an address of pages just taken again, is read-only now.
fn alias_armed(g: &mut Guards, block: usize) {
    if port_guard() {
        ARMED.set(block);
    }
    g.protected.insert(block);
    g.written_open.remove(&block);
    if view_known() {
        g.viewed.insert(block);
    }
}

/// `VICTORY_GUARD_ALIAS_RUNS` (off; flips with the in-run A/B): the other
/// addresses of blocks just taken again are guarded by runs of adjacent
/// blocks, one `VirtualProtect` a run, instead of one a block (run 568:
/// `protect_alias` 0.95 ms a frame of the guards' 4.4, nearly all of it the
/// kernel call). A run Windows refuses is done block by block, as before.
fn alias_runs() -> bool {
    crate::toggled!("VICTORY_GUARD_ALIAS_RUNS")
}

/// [`guard_aliases`] by runs ([`alias_runs`]): what each of `blocks`
/// (in order, distinct) came to.
fn protect_alias_runs(g: &mut Guards, blocks: &[usize]) -> Vec<AliasGuard> {
    use windows_sys::Win32::System::Memory::PAGE_READONLY;
    let mut done: Vec<Option<AliasGuard>> = blocks.iter().map(|&b| alias_decided(g, b)).collect();
    let mut i = 0;
    while i < blocks.len() {
        if done[i].is_some() {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < blocks.len() && done[j].is_none() && blocks[j] == blocks[j - 1] + 1 {
            j += 1;
        }
        let (from, to) = (blocks[i], blocks[j - 1] + 1);
        let whole = {
            let _claims = Claims::of(from..to);
            let mut old = 0;
            // SAFETY: title view memory; only its protection changes.
            unsafe {
                vp(
                    (from * BLOCK) as *const _,
                    (to - from) * BLOCK,
                    PAGE_READONLY,
                    &mut old,
                ) != 0
            }
        };
        #[cfg(feature = "diagnostics")]
        ALIAS_RUNS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        for k in i..j {
            done[k] = Some(if whole {
                alias_armed(g, blocks[k]);
                AliasGuard::Guarded
            } else {
                // Refused as a whole: block by block, as before.
                protect_alias(g, blocks[k])
            });
        }
        #[cfg(feature = "diagnostics")]
        ALIAS_RUNS[1].fetch_add((j - i) as u64, std::sync::atomic::Ordering::Relaxed);
        i = j;
    }
    done.into_iter()
        .map(|d| d.unwrap_or(AliasGuard::Already))
        .collect()
}

/// [`alias_runs`]: `VirtualProtect` calls for runs, and the blocks in them.
#[cfg(feature = "diagnostics")]
pub(crate) static ALIAS_RUNS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What [`protect_alias`] did.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum AliasGuard {
    Guarded,
    Already,
    Busy,
    /// Windows would not make it read-only: a write through it is not seen.
    Failed,
}

#[cfg(test)]
thread_local! {
    /// Tests: blocks whose protection [`protect_alias`] is made to fail.
    static REFUSE: std::cell::RefCell<std::collections::HashSet<usize>> =
        std::cell::RefCell::default();
}

/// Block `block`, held clean, shows pages that another address shows
/// unguarded ([`AliasGuard::Failed`]): a write there is not seen, so it is
/// not clean. It is taken again at each check until every address can be
/// guarded (upstream #2455's case).
fn unguarded_alias(g: &mut Guards, block: usize) {
    #[cfg(feature = "diagnostics")]
    ALIASES[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if g.clean.remove(&block) {
        unclean(g, block, opened::UNGUARDED | opened::ALIAS);
    }
}

/// Guards the blocks that show what `written` show (blocks just taken
/// again, all of them guarded): a write through any address is seen. A
/// block of `written` with an address that cannot be guarded is left not
/// clean ([`unguarded_alias`]).
fn guard_aliases(g: &mut Guards, written: &[usize]) {
    if written.is_empty() || !aliases_on() {
        return;
    }
    let others: Vec<(usize, usize)> = {
        let s = shown();
        if s.views.is_empty() {
            return;
        }
        // By runs of consecutive blocks (`written` is in order): a first
        // asking takes thousands of blocks at once.
        let mut others = Vec::new();
        let mut i = 0;
        while i < written.len() {
            let mut j = i + 1;
            while j < written.len() && written[j] == written[j - 1] + 1 {
                j += 1;
            }
            others.extend(s.aliases_of_range_from(written[i], written[j - 1] + 1));
            i = j;
        }
        others
    };
    let by_runs: Option<(Vec<usize>, Vec<AliasGuard>)> = alias_runs().then(|| {
        let mut blocks: Vec<usize> = others.iter().map(|&(o, _)| o).collect();
        blocks.sort_unstable();
        blocks.dedup();
        let got = protect_alias_runs(g, &blocks);
        (blocks, got)
    });
    for (other, source) in others {
        let got = match &by_runs {
            Some((blocks, got)) => blocks
                .binary_search(&other)
                .map_or(AliasGuard::Already, |at| got[at]),
            None => protect_alias(g, other),
        };
        match got {
            AliasGuard::Guarded => {
                #[cfg(feature = "diagnostics")]
                ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            AliasGuard::Failed => unguarded_alias(g, source),
            AliasGuard::Already | AliasGuard::Busy => {}
        }
    }
}

/// `VirtualProtect`, counted for the title threads' meter ([`titlemeter`]).
///
/// # Safety
/// As `VirtualProtect`.
#[inline]
unsafe fn vp(at: *const std::ffi::c_void, len: usize, protect: u32, old: *mut u32) -> i32 {
    let began = std::time::Instant::now();
    crate::vram_home::asked_range(at, len, crate::vram_home::Ask::Protect);
    // SAFETY: the caller's.
    let done = unsafe { windows_sys::Win32::System::Memory::VirtualProtect(at, len, protect, old) };
    crate::writeback::protected(at as usize, len, protect, began.elapsed().as_nanos() as u64);
    #[cfg(feature = "diagnostics")]
    {
        titlemeter::vp(began);
        lockmeter::kernel(0, began);
        // A protection set again takes the read probe's guard bit off: it
        // puts it back on its samples there.
        if done != 0 {
            crate::readback_probe::reprotected(at as usize, len);
        }
    }
    done
}

/// Diagnostics (inplace, `inplace/TITLE-GUARDS.md`): on threads not ours
/// (the title's, and the runtime's that call in for it: DirectStorage
/// completions, the mapping calls), per place they come in at: calls, time
/// there, the guards' lock waited for, `VirtualProtect` calls and time.
#[cfg(feature = "diagnostics")]
pub(crate) mod titlemeter {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    pub(crate) const FAULT_FAST: u8 = 0;
    pub(crate) const FAULT_SLOW: u8 = 1;
    pub(crate) const WRITTEN: u8 = 2;
    pub(crate) const REMAPPED: u8 = 3;
    pub(crate) const COMMITTED: u8 = 4;
    pub(crate) const RESERVED: u8 = 5;
    pub(crate) const MAPPING_WAIT: u8 = 6;
    pub(crate) const OTHER: u8 = 7;
    pub(crate) const WRITING: u8 = 8;
    pub(crate) const WRITING_DONE: u8 = 9;
    pub(crate) const PAGES_WRITTEN: u8 = 10;
    const SITES: usize = 11;
    const NAMES: [&str; SITES] = [
        "guard fault, port's fast way",
        "guard fault, under the lock",
        "DirectStorage write (title_memory_written)",
        "remapped",
        "committed",
        "reserved",
        "waiting to change a mapping (MAPPING)",
        "guards' lock taken elsewhere",
        "before a kernel write (writing)",
        "after a kernel write (Writing's drop)",
        "written through a view (title_pages_written)",
    ];
    /// [site][calls, ns there, guards' lock waited ns, VirtualProtect calls, its ns].
    static M: [[AtomicU64; 5]; SITES] = [const { [const { AtomicU64::new(0) }; 5] }; SITES];
    /// Told writes queued for the next taker of the guards' lock: DirectStorage
    /// writes (`VICTORY_WRITTEN_QUEUE`), all kinds drained, kernel writes'
    /// ends and writes through a view (`VICTORY_WRITING_QUEUE`).
    pub(crate) static QUEUED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

    std::thread_local! {
        /// 2: not known yet; 1: a thread not ours; 0: ours.
        static TITLE: std::cell::Cell<u8> = const { std::cell::Cell::new(2) };
        static SITE: std::cell::Cell<u8> = const { std::cell::Cell::new(u8::MAX) };
        static VP: std::cell::Cell<[u64; 2]> = const { std::cell::Cell::new([0; 2]) };
    }

    fn title() -> bool {
        TITLE.with(|t| {
            if t.get() == 2 {
                let thread = std::thread::current();
                let name = thread.name().unwrap_or("");
                t.set(u8::from(
                    !(name.starts_with("victory") || name.starts_with("guard ")),
                ));
            }
            t.get() == 1
        })
    }

    pub(crate) fn vp(began: std::time::Instant) {
        let ns = began.elapsed().as_nanos() as u64;
        VP.with(|v| {
            let mut x = v.get();
            x[0] += 1;
            x[1] += ns;
            v.set(x);
        });
    }

    fn waited() -> u64 {
        super::WAITED.with(|w| w.get()[0])
    }

    /// `VirtualProtect` calls on this thread so far (any thread).
    pub(crate) fn vp_calls() -> u64 {
        VP.with(|v| v.get()[0])
    }

    pub(crate) struct Site {
        site: u8,
        prev: u8,
        since: std::time::Instant,
        wait: u64,
        vp: [u64; 2],
    }

    /// A title-side call comes in at `site` (nothing on our threads).
    pub(crate) fn enter(site: u8) -> Option<Site> {
        if !title() {
            return None;
        }
        Some(Site {
            site,
            prev: SITE.with(|s| s.replace(site)),
            since: std::time::Instant::now(),
            wait: waited(),
            vp: VP.with(std::cell::Cell::get),
        })
    }

    impl Site {
        /// The call turned out to be of `site` after all.
        pub(crate) fn retag(&mut self, site: u8) {
            self.site = site;
            SITE.with(|s| s.set(site));
        }
    }

    impl Drop for Site {
        fn drop(&mut self) {
            SITE.with(|s| s.set(self.prev));
            let vp = VP.with(std::cell::Cell::get);
            let m = &M[usize::from(self.site)];
            m[0].fetch_add(1, Relaxed);
            m[1].fetch_add(self.since.elapsed().as_nanos() as u64, Relaxed);
            m[2].fetch_add(waited().saturating_sub(self.wait), Relaxed);
            m[3].fetch_add(vp[0] - self.vp[0], Relaxed);
            m[4].fetch_add(vp[1] - self.vp[1], Relaxed);
        }
    }

    /// The guards' lock taken by a thread not ours outside every site,
    /// after `waited` ns.
    pub(crate) fn guards_taken(waited: u64) {
        if title() && SITE.with(std::cell::Cell::get) == u8::MAX {
            let m = &M[usize::from(OTHER)];
            m[0].fetch_add(1, Relaxed);
            m[2].fetch_add(waited, Relaxed);
        }
    }

    /// The frame line.
    pub(crate) fn line(frames: f64) {
        if frames <= 0.0 {
            return;
        }
        let ms = |ns: u64| ns as f64 / 1e6 / frames;
        let parts: Vec<String> = (0..SITES)
            .filter_map(|i| {
                let c = M[i].each_ref().map(|a| a.swap(0, Relaxed));
                (c[0] > 0).then(|| {
                    format!(
                        "{}: {:.1} calls, {:.2} ms there, {:.2} ms waiting for the guards' lock, VirtualProtect {:.1} calls {:.2} ms",
                        NAMES[i],
                        c[0] as f64 / frames,
                        ms(c[1]),
                        ms(c[2]),
                        c[3] as f64 / frames,
                        ms(c[4])
                    )
                })
            })
            .collect();
        let q = QUEUED.each_ref().map(|a| a.swap(0, Relaxed));
        tracing::info!(
            "title threads in the watch per frame, by where they came in: {}; DirectStorage writes queued (VICTORY_WRITTEN_QUEUE) {:.1}, kernel writes' ends queued {:.1} and writes through a view {:.1} (VICTORY_WRITING_QUEUE), drained {:.1}",
            if parts.is_empty() {
                "none".to_string()
            } else {
                parts.join(" | ")
            },
            q[0] as f64 / frames,
            q[2] as f64 / frames,
            q[3] as f64 / frames,
            q[1] as f64 / frames
        );
    }
}

/// Whether the block `page` is read-only by our hand and unwritten since a
/// copy took it (diagnostics of `VICTORY_BACK_OWN_CHECK`).
pub(crate) fn clean(page: usize) -> bool {
    lock_site!(LOOKUPS);
    guards().clean.contains(&page)
}

/// The asking that last found the 64 KiB page numbered `page` written (0:
/// never). Read only, for `crate::backreads`.
#[cfg(feature = "diagnostics")]
pub(crate) fn stamp(page: usize) -> u64 {
    lock_site!(LOOKUPS);
    journal_read().written.get(&page).copied().unwrap_or(0)
}

/// `VICTORY_LIGHT_REFRESH`: 0 off, 1 on, 2 in turn ([`light`]).
fn light_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_LIGHT_REFRESH").as_deref() {
        // On by default since base30 (`0` off).
        Ok("0") => 0,
        Ok("alt") => 2,
        _ => u8::from(!cfg!(test)),
    })
}

/// Whether the bits of the light refresh are kept ([`PUBLISHED`]): with
/// the switch on, and in both phases of `alt`, so that the phase that asks
/// them finds them true whatever was written in the phase before.
fn light_kept() -> bool {
    light_mode() != 0
}

/// Whether an asking about view memory is answered from the bits of its
/// blocks where they can answer (`VICTORY_LIGHT_REFRESH`; on by
/// default since base30, `0` off; off in this crate's tests).
///
/// A frame asks the guards about view memory 2,000 to 3,700 times, 4.5 to
/// 9.4 GB of it, to hear for 98-99 % that nothing was written; every such
/// asking takes the guards' lock, which the title's threads wait for in
/// their write faults, and reads the range's clean blocks off the set:
/// 22.8 ms a frame of the submitting thread in the rooms, 44.5 ms outdoors
/// (run 275). With the switch a range whose blocks all have their bit
/// ([`PUBLISHED`]) is answered from the journal alone ([`writes`],
/// [`nothing_new`]), and its first block is known for view memory without
/// the lock ([`known_view`]).
///
/// What changes in the answers: nothing. A range is known by its bits
/// exactly while the guards would find it all clean, or clean but for
/// holes noted for good ([`told`]); only who is asked changes.
///
/// `VICTORY_LIGHT_REFRESH=alt`: twenty seconds with, twenty without, in
/// turn, each change said in the log with the counts of the phase before.
/// The bits are kept in both phases ([`light_kept`]) and asked in one.
/// (After avatarmanz/VIctory-7900XTX 2aa8134b and 74045e46, by hand.)
pub(crate) fn light() -> bool {
    match light_mode() {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH
                .get_or_init(std::time::Instant::now)
                .elapsed()
                .as_secs()
                / 20)
                % 2
                == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                let [bits, locked, filled] = light_asks();
                tracing::info!(
                    "refreshes of host copies go the light way from now (VICTORY_LIGHT_REFRESH=alt): {}; since the change before: {bits} askings of view memory answered by the bits of their blocks, {locked} that took the guards' lock, {filled} holes found filled with nobody telling",
                    if on {
                        "ON"
                    } else {
                        "off, as usual (the bits are kept)"
                    }
                );
            }
            on
        }
    }
}

/// Since they were last taken ([`light_asks`]), with the light refresh
/// kept: askings of view memory answered by the bits of their blocks,
/// askings that went to the guards, and holes known by their bits that
/// Windows said were filled with nobody telling ([`look_at_holes`]).
static LIGHT_ASKS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// [`LIGHT_ASKS`], taken.
fn light_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| LIGHT_ASKS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// The words of a piece of [`Bits`]: the bits of 4 GiB.
const BITS_WORDS: usize = 1 << 10;
/// The pieces of [`Bits`]: 128 TiB, what a process has.
const BITS_PIECES: usize = 1 << 15;

/// A bit per 64 KiB block of the address space, read and cleared with no
/// lock; in pieces made when first needed and never let go.
struct Bits([std::sync::atomic::AtomicPtr<BitsPiece>; BITS_PIECES]);

/// The bits of 4 GiB.
type BitsPiece = [std::sync::atomic::AtomicU64; BITS_WORDS];

impl Bits {
    const fn new() -> Bits {
        Bits([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; BITS_PIECES])
    }

    /// The piece that holds word `word`, if it was ever made.
    fn piece(&self, word: usize) -> Option<&BitsPiece> {
        let piece = self
            .0
            .get(word / BITS_WORDS)?
            .load(std::sync::atomic::Ordering::Acquire);
        // SAFETY: null, or a piece made by `set`, which is never freed.
        unsafe { piece.as_ref() }
    }

    /// Sets `block`'s bit (nothing past the address space).
    fn set(&self, block: usize) {
        self.test_and_set(block);
    }

    /// Whether `block`'s bit is set.
    fn get(&self, block: usize) -> bool {
        let word = block / 64;
        self.piece(word).is_some_and(|piece| {
            piece[word % BITS_WORDS].load(std::sync::atomic::Ordering::SeqCst)
                & (1u64 << (block % 64))
                != 0
        })
    }

    /// Sets `block`'s bit; whether it was set already (nothing past the
    /// address space: false).
    fn test_and_set(&self, block: usize) -> bool {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, SeqCst};
        let word = block / 64;
        let Some(place) = self.0.get(word / BITS_WORDS) else {
            return false;
        };
        if place.load(Acquire).is_null() {
            let made: *mut BitsPiece = Box::into_raw(Box::new(
                [const { std::sync::atomic::AtomicU64::new(0) }; BITS_WORDS],
            ));
            if place
                .compare_exchange(std::ptr::null_mut(), made, AcqRel, Acquire)
                .is_err()
            {
                // SAFETY: made above and shown to nobody: another thread's
                // piece is in the place.
                drop(unsafe { Box::from_raw(made) });
            }
        }
        self.piece(word).is_some_and(|piece| {
            piece[word % BITS_WORDS].fetch_or(1u64 << (block % 64), SeqCst) & (1u64 << (block % 64))
                != 0
        })
    }

    /// Clears `block`'s bit: ahead of what makes the block writable, and
    /// seen by whoever looks after it.
    fn clear(&self, block: usize) {
        let word = block / 64;
        if let Some(piece) = self.piece(word) {
            piece[word % BITS_WORDS]
                .fetch_and(!(1u64 << (block % 64)), std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// Whether the bits of all of `[first, last)` are set (not so of none).
    fn all(&self, first: usize, last: usize) -> bool {
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            let Some(piece) = self.piece(word) else {
                return false;
            };
            if piece[word % BITS_WORDS].load(std::sync::atomic::Ordering::SeqCst) & mask != mask {
                return false;
            }
            block = until;
        }
        first < last
    }
}

/// The blocks an asking can answer for from the journal alone. A block has
/// its bit only while both of these hold: it is read-only by our hand and
/// noted clean (`Guards::clean`), or it is a hole noted for good that lies
/// in a placeholder reservation (`Guards::holes`); and the journal holds
/// every write to it that an asking found.
///
/// Why that is so. A bit is set in one place, [`publish`]: by the asking
/// that found the block written and had it made clean, after it noted that
/// in the journal and with the journal's lock still held, under the
/// guards' lock, and only if the block is clean at that moment. It is
/// cleared under the guards' lock before the block's write access is given
/// back (`open_here`, which the write fault's handler, [`writing`],
/// [`title_memory_written`] and [`views_mapped`] all go through), and when
/// the runtime tells that what the block shows is new
/// ([`title_memory_remapped`], [`title_memory_committed`]). Clearing does
/// nothing where no bit was ever set, so it is not behind the switch.
///
/// Who asks the bits holds the journal's lock from before the look until
/// it has read the journal ([`published`]), and nobody sets a bit without
/// that lock: a block opened and guarded again between the look and the
/// reading cannot have its bit back in time to be taken for unwritten. A
/// write that comes while the bits are looked at is no different from one
/// that comes just after an asking: its block's bit is gone, and the next
/// asking goes to the guards and finds the block open.
///
/// Our own stores through a view of our own (`crate::inplace::write_own`)
/// open no guard and take no bit: they are noted in the journal
/// ([`wrote_own`]), which is where an asking answered by the bits looks.
static PUBLISHED: Bits = Bits::new();

/// Whether the title's write faults on guarded blocks are taken without
/// the guards' lock (`VICTORY_PORT_GUARD`; on by default since run 369,
/// `0` off: 90.2 ms by wall against 95.8, the title's ~37 ms a frame of
/// waits for the lock gone, `inplace/GUARD-WAITS.md` §5). After
/// AvatarManz's port 6, re-made for our guards.
///
/// In run 344, 290-303 of the 400-429 guard faults a frame waited for the
/// guards' lock, which refreshes, askings and re-arming hold for long
/// stretches: 43-49 ms a frame summed over the title's threads
/// (`inplace/GUARD-WAITS.md`). With the switch:
///
/// - Every change of a guarded block's protection, by us, happens under a
///   claim of the block ([`CLAIMS`], [`Claims`]): guarding it
///   ([`protect`], [`protect_alias`]), opening it ([`open`]), lazy
///   copy-back's arming and disarming, and the fault below. [`ARMED`]
///   mirrors `Guards::protected` bit by bit, changed under the claim.
/// - The fault takes the block's claim alone. If the block is armed and
///   read-only, it clears the bit, clears the light refresh's bits of the
///   block and of every address that shows it ([`PUBLISHED`]: before
///   write access is given back, as [`open`] does), notes the block in
///   [`FAULTS`] and [`FAULTED`], and makes it read-write. The guards' own
///   sets learn of it when their lock is next taken ([`guards`] →
///   [`drain_faults`]), before anyone reads them.
/// - Whoever holds the guards' lock may meet a block opened since it took
///   the lock but not yet in its sets: that is a write just after what it
///   decided, as when the fault used to wait for it. Where a decision would
///   stand beyond the lock, it is taken under the claim and looks at the
///   bits: [`publish`] sets a block's light bit only if it is armed and
///   has no fault waiting; lazy copy-back arms no block with one.
///
/// Claims are taken by one thread at a time holding the guards' lock (in
/// block order), and by faults one block each. A fault takes the shown
/// views' lock under its claim; nobody takes a claim with that lock held.
pub(crate) fn port_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PORT_GUARD").is_none_or(|v| v != "0"))
}

/// With [`port_guard`]: blocks made read-only by our hand (as
/// `Guards::protected`), changed under the block's claim.
static ARMED: Bits = Bits::new();
/// With [`port_guard`]: claims of blocks whose protection is being changed.
static CLAIMS: Bits = Bits::new();
/// With [`port_guard`]: blocks a fault opened that the guards' sets have
/// not taken in yet (in [`FAULTS`] too, changed with its lock held).
static FAULTED: Bits = Bits::new();
/// With [`port_guard`]: the blocks of [`FAULTED`], in order, and how many.
static FAULTS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
static FAULTS_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `VICTORY_GUARD_RUN_OPEN` (toggled!, live, off; run 729's "other" row): a
/// fault in a guarded block outside cached garlic also opens the armed
/// blocks just after it, up to [`run_open_blocks`], of the same protection,
/// with the same one `VirtualProtect`. The title writes such memory (WC,
/// 0x8404 and 0x4: 1,538 and 1,910 faults a second at the house)
/// front to back, so the next fault is likely the next block. The cost: a
/// block opened ahead that is not written counts as written (its copy
/// refreshes). Counted on the write-backs line.
pub(crate) fn run_open() -> bool {
    #[cfg(test)]
    if TEST_RUN_OPEN.load(std::sync::atomic::Ordering::Relaxed) {
        return true;
    }
    crate::toggled!("VICTORY_GUARD_RUN_OPEN")
}

/// Tests: [`run_open`] whatever the environment.
#[cfg(test)]
static TEST_RUN_OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// How many blocks [`run_open`] opens ahead at most:
/// `VICTORY_GUARD_RUN_OPEN_BLOCKS` (read once), 4 by default.
pub(crate) fn run_open_blocks() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_GUARD_RUN_OPEN_BLOCKS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4)
            .min(64)
    })
}

/// Claims `block`; the nanoseconds waited for it.
fn claim(block: usize) -> u64 {
    if !CLAIMS.test_and_set(block) {
        return 0;
    }
    let since = std::time::Instant::now();
    let mut spins = 0u32;
    while CLAIMS.test_and_set(block) {
        spins += 1;
        if spins < 64 {
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
    since.elapsed().as_nanos() as u64
}

/// Claims of blocks ([`claim`]), let go when dropped; none without
/// [`port_guard`].
struct Claims(Vec<usize>);

impl Claims {
    fn of(blocks: impl IntoIterator<Item = usize>) -> Claims {
        if !port_guard() {
            return Claims(Vec::new());
        }
        let mut all: Vec<usize> = blocks.into_iter().collect();
        all.sort_unstable();
        all.dedup();
        for &block in &all {
            claim(block);
        }
        Claims(all)
    }
}

impl Drop for Claims {
    fn drop(&mut self) {
        for &block in &self.0 {
            CLAIMS.clear(block);
        }
    }
}

/// With [`port_guard`]: the guards' sets take in the blocks faults opened
/// since they last looked ([`FAULTS`]), as [`open`] would have: no longer
/// guarded (unless guarded again since: then not clean), and every address
/// that shows them not clean either.
fn drain_faults(g: &mut Guards) {
    if FAULTS_N.load(std::sync::atomic::Ordering::SeqCst) == 0 {
        return;
    }
    let taken = {
        let mut f = FAULTS.lock().unwrap_or_else(|e| e.into_inner());
        for &block in f.iter() {
            FAULTED.clear(block);
        }
        FAULTS_N.store(0, std::sync::atomic::Ordering::SeqCst);
        std::mem::take(&mut *f)
    };
    let others: Vec<Vec<usize>> = if aliases_on() {
        let s = shown();
        taken.iter().map(|&block| s.aliases(block)).collect()
    } else {
        Vec::new()
    };
    for (i, &block) in taken.iter().enumerate() {
        for &other in others.get(i).into_iter().flatten() {
            if g.clean.remove(&other) {
                #[cfg(feature = "diagnostics")]
                ALIASES[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            unclean(g, other, opened::FAULT | opened::ALIAS);
        }
        if !ARMED.get(block) {
            g.protected.remove(&block);
        }
        g.clean.remove(&block);
        unclean(g, block, opened::FAULT);
    }
}

/// What [`fast_open`] did.
enum Fast {
    /// Opened the block.
    Opened,
    /// The page is writable now (another fault opened it): make the access again.
    Retry,
    /// Not ours to say: the locked way.
    Slow,
}

/// With [`port_guard`]: the write fault at `at` opens its block under the
/// block's claim alone. Also the nanoseconds it waited for the claim and
/// for the shown views' lock.
fn fast_open(at: usize) -> (Fast, u64) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    let block = at / BLOCK;
    let mut waited = claim(block);
    #[cfg(feature = "diagnostics")]
    fault_waits::claim(waited);
    // Armed under its claim: read-only by our hand, unless lazy copy-back
    // owns it (no access then; its own handler had the first word). Windows
    // is not asked: `VirtualQuery` walks the page tables to the end of the
    // pages that share this one's state, a long way in a guarded view
    // (run 359: 90 us a fault in the handler, against ~55 with the lock).
    let out = if ARMED.get(block) && !(crate::owner::on() && crate::owner::owned(block)) {
        ARMED.clear(block);
        // The light refresh's bits, before write access is given back
        // (as `open` and `unclean` do), here and wherever the block is shown.
        if aliases_on() {
            let before = lock_waits()[1];
            let aliases = shown().aliases(block);
            waited += lock_waits()[1] - before;
            for other in aliases {
                unpublish(other);
                crate::r1dirty::mark(other);
            }
        }
        unpublish(block);
        // R1 (`crate::r1dirty`): marked now, before the write lands. The
        // queued fault reaches `unclean` only at the next drain, after a
        // copy in R1 may already have taken its marks.
        crate::r1dirty::mark(block);
        // `run_open`: the armed blocks just after, of the same protection,
        // each claimed (in block order, after this one: a claim held by
        // another ends the run) and taken as this one is.
        let mut ahead: Vec<usize> = Vec::new();
        if run_open() {
            let bucket = crate::writeback::bucket_at(at);
            if bucket != 0 {
                for next in block + 1..=block + run_open_blocks() {
                    if CLAIMS.test_and_set(next) {
                        break;
                    }
                    let take = ARMED.get(next)
                        && !(crate::owner::on() && crate::owner::owned(next))
                        && crate::writeback::bucket_at(next * BLOCK) == bucket;
                    if !take {
                        CLAIMS.clear(next);
                        break;
                    }
                    ARMED.clear(next);
                    if aliases_on() {
                        let before = lock_waits()[1];
                        let aliases = shown().aliases(next);
                        waited += lock_waits()[1] - before;
                        for other in aliases {
                            unpublish(other);
                            crate::r1dirty::mark(other);
                        }
                    }
                    unpublish(next);
                    crate::r1dirty::mark(next);
                    ahead.push(next);
                }
            }
        }
        {
            let mut f = FAULTS.lock().unwrap_or_else(|e| e.into_inner());
            f.push(block);
            FAULTED.set(block);
            for &next in &ahead {
                f.push(next);
                FAULTED.set(next);
            }
            FAULTS_N.store(f.len(), std::sync::atomic::Ordering::SeqCst);
        }
        let mut old = 0;
        // SAFETY: blocks we made read-only (this one and the run after it).
        // One call fails if the run crosses views; then one a block.
        let done = unsafe {
            vp(
                (block * BLOCK) as *const _,
                (1 + ahead.len()) * BLOCK,
                PAGE_READWRITE,
                &mut old,
            )
        };
        if done == 0 && !ahead.is_empty() {
            for b in std::iter::once(block).chain(ahead.iter().copied()) {
                // SAFETY: as above, one block.
                unsafe { vp((b * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) };
            }
        }
        if !ahead.is_empty() {
            use std::sync::atomic::Ordering::Relaxed;
            crate::writeback::RUN_OPEN[0].fetch_add(1, Relaxed);
            crate::writeback::RUN_OPEN[1].fetch_add(ahead.len() as u64, Relaxed);
            for &next in &ahead {
                CLAIMS.clear(next);
            }
        }
        Fast::Opened
    } else {
        // Not armed: opened by another fault already (writable now), or
        // not ours. Asked of Windows, rarely.
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        crate::vram_home::asked(at, crate::vram_home::Ask::Query);
        // SAFETY: a valid out pointer of the right size.
        let asked = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) } != 0
            && info.State == MEM_COMMIT;
        if asked && info.Protect == PAGE_READWRITE {
            Fast::Retry
        } else {
            Fast::Slow
        }
    };
    CLAIMS.clear(block);
    (out, waited)
}

/// An asking of view memory `[start, end)` found the pages `written` (page
/// numbers) written, had the guards make their blocks read-only and clean
/// ([`guard`]) and has noted them in the journal, whose lock it holds
/// still (`_noted`): the blocks of them that are clean now are known by
/// their bits from here on ([`PUBLISHED`]). With `holes` ([`told`]), so
/// are the blocks of the range noted uncommitted for good that lie in a
/// placeholder reservation; Windows is asked that once for each
/// ([`placeholder`]).
///
/// The blocks an asking leaves clean that have no bit yet are the ones it
/// reports written: every other clean block was left clean by an asking
/// before it, which did this.
fn publish(_noted: &Journal, written: &[usize], start: usize, end: usize, holes: bool) {
    let mut g = guards();
    let g = &mut *g;
    for &page in written {
        let block = page * PAGE / BLOCK;
        // (Not one that a write has opened since the guards were asked,
        // nor one that could not be made read-only, nor one left to the
        // title's write-backs: those are asked of the guards each time.)
        if g.clean.contains(&block) && !g.clwb.contains(&block) {
            if port_guard() {
                // A fault may have opened it since the lock was taken.
                let _claim = Claims::of([block]);
                if ARMED.get(block) && !FAULTED.get(block) {
                    PUBLISHED.set(block);
                }
            } else {
                PUBLISHED.set(block);
            }
        }
    }
    if !holes {
        return;
    }
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    // The notes of the range not looked at yet. Both sets are read in
    // block order, and every block of `holes` has a note.
    let fresh: Vec<usize> = {
        let mut looked = g.holes.range(first..last).copied().peekable();
        g.verified
            .range(first..last)
            .map(|(&block, _)| block)
            .filter(|&block| {
                while looked.next_if(|&hole| hole < block).is_some() {}
                looked.next_if_eq(&block).is_none()
            })
            .collect()
    };
    for block in fresh {
        g.holes.insert(block);
        // (Asked now, not when the note was made: a view the runtime is
        // mapping there, and has not told of yet, is no placeholder.)
        if g.absent.contains(&block) && placeholder(block) {
            PUBLISHED.set(block);
        }
    }
}

/// Whether every block of `[start, end)` has its bit ([`PUBLISHED`]): what
/// [`writes`] would answer of the range is in the journal. `_held`: the
/// journal's lock, which the caller holds from before this look until it
/// has read the journal (no bit is set meanwhile: [`publish`]).
fn published(_held: &Journal, start: usize, end: usize) -> bool {
    PUBLISHED.all(start / BLOCK, end.div_ceil(BLOCK))
}

/// Whether a block noted uncommitted stays noted until the runtime tells
/// of it (`VICTORY_ABSENT_ONCE=1` with `VICTORY_ABSENT_MS=told`): then, and
/// only then, can such a block be known by its bit ([`publish`]). With
/// notes that grow old, or none, every asking of a range that holds a hole
/// goes to the guards, which put the question to Windows as they do.
fn told() -> bool {
    absent_mode() == 1 && absent_keep_ms() == u64::MAX
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    /// The kernel's question about a process's memory, `(process, address,
    /// class of the answer, answer out, its room, bytes answered out)`: an
    /// NTSTATUS, negative when it cannot answer. It changes nothing.
    fn NtQueryVirtualMemory(
        process: *mut std::ffi::c_void,
        at: *const std::ffi::c_void,
        class: u32,
        out: *mut std::ffi::c_void,
        len: usize,
        returned: *mut usize,
    ) -> i32;
}

/// Whether `block` lies in a placeholder reservation: memory in which pages
/// come to be only by mapping a view, or making an allocation, in its
/// place, which the runtime does and tells of ([`title_memory_remapped`],
/// [`title_memory_committed`]). An ordinary reservation can be committed
/// by anybody, and free memory taken by anybody, with no word to us:
/// `VirtualQuery` does not tell the three apart, this question does.
fn placeholder(block: usize) -> bool {
    /// `MEMORY_REGION_INFORMATION` (ntddk); only the kinds are read.
    #[repr(C)]
    #[derive(Default)]
    #[allow(dead_code)]
    struct Region {
        allocation_base: usize,
        allocation_protect: u32,
        region_type: u32,
        region_size: usize,
        commit_size: usize,
        partition_id: usize,
        node_preference: usize,
    }
    // (`MemoryRegionInformationEx`; class 3 answers with the kind of memory
    // in that word, not the flags.)
    const MEMORY_REGION_INFORMATION_EX: u32 = 7;
    const PLACEHOLDER_RESERVATION: u32 = 1 << 8;
    let mut region = Region::default();
    crate::vram_home::asked(block * BLOCK, crate::vram_home::Ask::Query);
    // SAFETY: the answer's room and its size; the kernel checks the address.
    let status = unsafe {
        NtQueryVirtualMemory(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            (block * BLOCK) as *const _,
            MEMORY_REGION_INFORMATION_EX,
            (&raw mut region).cast(),
            size_of::<Region>(),
            std::ptr::null_mut(),
        )
    };
    status >= 0 && region.region_type & PLACEHOLDER_RESERVATION != 0
}

/// The note that `block` is uncommitted is gone, or is true no longer: the
/// block is not known by its bit any more ([`publish`]).
fn forget_hole(g: &mut Guards, block: usize) {
    if g.holes.remove(&block) {
        unpublish(block);
    }
}

/// How long a note kept for good lives for a hole that lies in no
/// placeholder reservation ([`note_life`]), in milliseconds.
const UNSURE_MS: u64 = 100;

/// How long the note that `block` is uncommitted lives, of `keep`
/// ([`absent_once`]). With the light refresh a note kept for good is kept
/// so only where pages cannot come to be without the runtime's word: in a
/// placeholder reservation, whose holes are known by their bits. A hole
/// that [`publish`] looked at and found in an ordinary reservation or in
/// free memory, which anybody can commit or take with no word to us, is
/// asked of Windows again when its note is [`UNSURE_MS`] old. (Without the
/// light refresh no hole is looked at, and `keep` stands.)
fn note_life(g: &Guards, block: usize, keep: u64) -> u64 {
    if keep == u64::MAX && g.holes.contains(&block) && !PUBLISHED.all(block, block + 1) {
        UNSURE_MS
    } else {
        keep
    }
}

/// Holes asked of Windows again at each submission ([`look_at_holes`]): a
/// question is a microsecond or so, and the submitting thread is the
/// frame's limit.
const HOLES_A_LOOK: usize = 16;

/// With the light refresh: `most` of the holes known by their bits are
/// asked of Windows again, the next ones each time and round again, in
/// case one was filled with nobody telling ([`title_memory_remapped`],
/// [`title_memory_committed`]), which this title is not known to do. One
/// that was loses its bit and its note, so that the next asking of it goes
/// to the guards, which find it; counted, and said once. One whose
/// reservation is a placeholder no longer (let go, or made anew) loses its
/// bit and keeps its note.
///
/// Not while the runtime changes a mapping: a view it has mapped and not
/// told of yet is no hole filled behind our back, and forgotten here it
/// could be made read-only before the runtime's word, which forgets the
/// guard and leaves the protection.
fn look_at_holes(most: usize) {
    lock_site!(HOLES);
    static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let Some(_still) = title_memory_reading_now() else {
        return;
    };
    let part: Vec<usize> = {
        let g = guards();
        if g.holes.is_empty() {
            return;
        }
        let from = FROM.load(std::sync::atomic::Ordering::Relaxed);
        let part: Vec<usize> = g.holes.range(from..).take(most).copied().collect();
        FROM.store(
            part.last().map_or(0, |last| last + 1),
            std::sync::atomic::Ordering::Relaxed,
        );
        part
    };
    for block in part {
        // (Not the ones looked at that lie in no placeholder: they have no
        // bit, and their notes are the guards' to keep.)
        if !PUBLISHED.all(block, block + 1) {
            continue;
        }
        let filled = block >= uncommitted_end(block);
        if !filled && placeholder(block) {
            continue;
        }
        let mut g = guards();
        // (Told of since the part was taken: forgotten already.)
        if !g.holes.contains(&block) {
            continue;
        }
        unpublish(block);
        if filled {
            g.holes.remove(&block);
            g.verified.remove(&block);
            LIGHT_ASKS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    address = format_args!("{:#x}", block * BLOCK),
                    "a hole of view memory was filled with nobody telling: host copies of it held old bytes until now (VICTORY_LIGHT_REFRESH; said once, counted with the light refresh's askings)"
                );
            });
        }
    }
}

/// Whether nothing of `[start, end)` was written that a copy does not
/// hold, known with nothing asked of the guards or the kernel: `copied` is
/// the copy's note, for each page from page `base` on, of the asking after
/// which it last took the page (0: never), as `crate::shadow` keeps it.
/// True only if [`writes`] would answer from the journal (the range was
/// asked ahead, or its blocks are known by their bits) and the answer would
/// have the copy take no page. `false` if something would have to be
/// asked, and always without the light refresh ([`light`]).
pub(crate) fn nothing_new(start: usize, end: usize, base: usize, copied: &[u64]) -> bool {
    light() && nothing_noted(start, end, base, copied)
}

/// Whether a copy keeps the ranges [`nothing_new`] found nothing new in,
/// and answers a range inside one of them again with no lock and no walk
/// while nothing that answer read has changed ([`quiet_mark`];
/// `VICTORY_QUIET`, on by default since run 540, `=0` off).
///
/// A submission refreshes the same copies over and over: at every title
/// buffer copy and before every dispatch that writes one (run 283's
/// profile: ~24,000 refreshes a frame on the submitting thread, most of
/// them finding nothing new). Each such answer takes the journal's lock
/// and walks its pages over the range (`nothing_noted`: 3.1 ms a frame).
///
/// What changes in the answers: nothing. The answer depends on the
/// journal's pages in the range, the bits of the range's blocks, the
/// ranges asked ahead, and the copy's notes of when it took each page. The
/// first three move a mark ([`quiet_mark`]) before they change in a way
/// that could turn "nothing new" into "something" (a page noted written, a
/// bit cleared, the ranges asked ahead let go), and the copy moves its own
/// before any note of its goes back to an earlier asking (`crate::shadow`).
/// A range kept with its marks is answered "nothing new" only while both
/// are as they were; otherwise it is asked as before. An answer read while
/// a mark moves is the one the asking would have had a moment earlier, as
/// with the lock.
pub(crate) fn quiet() -> bool {
    // (Flippable in the in-run A/B: the marks move whether it is on or not,
    // so answers kept while on stay true while off.)
    crate::toggled!("VICTORY_QUIET", on)
}

/// The marks of [`quiet`]: one per [`BUCKET`] of pages (hashed: buckets
/// that share one are only asked of the journal more often), moved before
/// a page there is noted written or a bit there is cleared.
const QUIET_SLOTS: usize = 4096;
static QUIET_MARKS: [std::sync::atomic::AtomicU64; QUIET_SLOTS] =
    [const { std::sync::atomic::AtomicU64::new(0) }; QUIET_SLOTS];
/// Moved before the ranges asked ahead are let go.
static QUIET_AHEAD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The most buckets a kept range may cover (one mark read for each, at
/// every answer).
const QUIET_MOST: usize = 1024;

/// Page `page` is about to be noted written.
fn quiet_moved(page: usize) {
    QUIET_MARKS[(page / BUCKET) % QUIET_SLOTS].fetch_add(1, std::sync::atomic::Ordering::SeqCst);
}

/// The ranges asked ahead are about to be let go.
fn quiet_ahead_moved() {
    // (`VICTORY_JOURNAL_FREE`: taken from the lock-free reader first.
    // Every caller holds the journal to write, as `AHEAD_GREW`'s setters
    // do: inplace's review, 2026-11-29.)
    *AHEAD_SEEN.lock().unwrap_or_else(|e| e.into_inner()) = None;
    AHEAD_GREW.store(false, std::sync::atomic::Ordering::SeqCst);
    QUIET_AHEAD.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
}

/// Clears `block`'s bit ([`PUBLISHED`]), its mark moved first ([`quiet`]).
fn unpublish(block: usize) {
    quiet_moved(block * BLOCK / PAGE);
    PUBLISHED.clear(block);
}

/// What [`quiet`] keeps with a range `[start, end)` found to hold nothing
/// new: the mark of the ranges asked ahead, and the sum of its buckets'
/// marks (marks only grow: the same sum is the same marks). `None` for a
/// range too wide to keep.
pub(crate) fn quiet_mark(start: usize, end: usize) -> Option<(u64, u64)> {
    use std::sync::atomic::Ordering::SeqCst;
    if start >= end {
        return None;
    }
    let (first, last) = (start / PAGE / BUCKET, (end.div_ceil(PAGE) - 1) / BUCKET);
    if last - first >= QUIET_MOST {
        return None;
    }
    let ahead = QUIET_AHEAD.load(SeqCst);
    let sum = (first..=last).fold(0u64, |sum, b| {
        sum.wrapping_add(QUIET_MARKS[b % QUIET_SLOTS].load(SeqCst))
    });
    Some((ahead, sum))
}

/// `VICTORY_JOURNAL_FLAT` (on by default since run 584, `=0` off; flips with
/// the in-run A/B; run 584: -2.4 +-1.3 ms wall, 4 of 4): [`nothing_noted`]
/// reads the pages' last writes off a flat array ([`states::STAMPS`]) under
/// the journal's lock, not by walking the journal's tree over the range
/// (run 568: `nothing_new` 2.8 ms a frame on the submitting thread, most of
/// it the tree's search and steps).
fn journal_flat() -> bool {
    crate::toggled!("VICTORY_JOURNAL_FLAT", on)
}

/// [`nothing_new`], whatever the switch says.
fn nothing_noted(start: usize, end: usize, base: usize, copied: &[u64]) -> bool {
    lock_site!(LOOKUPS);
    if start >= end {
        return false;
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let Some(taken) = first
        .checked_sub(base)
        .and_then(|from| copied.get(from..last - base))
    else {
        return false;
    };
    // A page never taken is taken at the next refresh (so is, at every
    // refresh, a page the copy's refreshes only ever hold in part).
    if taken.contains(&0) {
        return false;
    }
    if journal_free() {
        if let Some(same) = nothing_noted_free(first, last, taken) {
            FREE_COUNTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return same;
        }
        FREE_COUNTS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let j = journal_read();
    // The bits first, then the journal, both under its lock ([`published`]).
    let by_bits = !j.ahead.iter().any(|&(a, b)| a <= first && last <= b);
    if by_bits && !published(&j, first * PAGE, last * PAGE) {
        return false;
    }
    let same = if journal_flat() {
        states::STAMPS.none_after(first, taken)
    } else {
        j.written
            .range(first..last)
            .all(|(&page, &write)| write <= taken[page - first])
    };
    if same && by_bits {
        LIGHT_ASKS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    same
}

/// `VICTORY_ABSENT_ONCE`: 0 off, 1 on, 2 in turn ([`absent_once`]).
fn absent_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_ABSENT_ONCE").as_deref() {
        // On by default since base30 (`0` off).
        Ok("0") => 0,
        Ok("alt") => 2,
        _ => u8::from(!cfg!(test)),
    })
}

/// Whether a block of view memory that Windows said is uncommitted is not
/// asked about again for [`absent_keep_ms`] (`VICTORY_ABSENT_ONCE`; on
/// by default since base30, `0` off; off in this crate's tests).
///
/// A block noted absent is never "clean", so a range that holds one is
/// walked block by block at every asking, and every such block is a
/// question to Windows (`uncommitted_end`): the title's unmapped pages are
/// placeholders of 64 KiB each, so one question answers for one block. The
/// profile of run 249 has 5.7 ms a frame of the submitting thread in
/// `VirtualQuery` under [`guard`], with the guards' lock held, which the
/// title's threads wait for in their write faults.
///
/// What the runtime maps there it tells ([`title_memory_remapped`]), and
/// that forgets the block and its note at once, with or without the
/// switch. What changes: memory that appears at such an address without
/// the runtime's word (a commit that is not a page mapping) is seen up to
/// [`absent_keep_ms`] later than before; until then its copy holds zeros,
/// as it did while nothing was there.
///
/// `VICTORY_ABSENT_ONCE=alt`: twenty seconds with, twenty without, in
/// turn, each change said in the log with the counts of the phase before.
fn absent_once() -> bool {
    match absent_mode() {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH
                .get_or_init(std::time::Instant::now)
                .elapsed()
                .as_secs()
                / 20)
                % 2
                == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                let [asked, kept] = absent_looks();
                tracing::info!(
                    "blocks of view memory found uncommitted are asked of Windows again only after {} ms from now (VICTORY_ABSENT_ONCE=alt): {}; since the change before: {asked} questions to Windows about such blocks, {kept} blocks answered from their note",
                    absent_keep_ms(),
                    if on {
                        "ON"
                    } else {
                        "off, at every asking as usual"
                    }
                );
            }
            on
        }
    }
}

/// How long a block found uncommitted is not asked about again
/// ([`absent_once`]): `VICTORY_ABSENT_MS`, 100 by default (about a frame),
/// 1 to 1000.
fn absent_keep_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(
        || match std::env::var("VICTORY_ABSENT_MS").as_deref().map(str::trim) {
            // Until the runtime tells of the block ([`title_memory_remapped`],
            // [`title_memory_committed`]): no question to Windows at all for a
            // block noted uncommitted. Run 279 with 100 ms: 600,000 to 690,000
            // questions in twenty seconds without the notes, and still 357,000
            // to 604,000 with them, because a frame is as long as a note lives.
            Ok("told") => u64::MAX,
            Ok(v) => v.parse::<u64>().map_or(100, |n| n.clamp(1, 1000)),
            // `told` by default since base30 (with the light refresh).
            Err(_) => u64::MAX,
        },
    )
}

/// Since they were last taken ([`absent_looks`]): questions to Windows
/// about blocks noted absent, and such blocks answered from their note
/// ([`absent_once`]). Counted with the switch off too.
static ABSENT_LOOKS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`ABSENT_LOOKS`], taken.
fn absent_looks() -> [u64; 2] {
    [0, 1].map(|i| ABSENT_LOOKS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Milliseconds since the guards' first asking: the clock of
/// [`absent_once`]'s notes.
fn guard_ms() -> u64 {
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    EPOCH
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
}

/// Diagnostics (inplace, `inplace/GUARD-CORE.md`, run 669): what a
/// [`guard_at`] call spends, by thread kind (as `lockmeter`): the guards'
/// lock waited for, the tracker's check, the look (with questions to
/// Windows about absent blocks), making runs read-only (`VirtualProtect`
/// calls, runs, blocks), the other addresses guarded.
#[cfg(feature = "diagnostics")]
pub(crate) mod guardmeter {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    const KINDS: usize = 4;
    const NAMES: [&str; KINDS] = ["submit", "helpers", "ours", "title"];
    /// [kind][calls, ns, lock wait ns, verify ns, look ns, read-only ns,
    /// read-only VirtualProtect calls, blocks made read-only, runs, aliases
    /// ns, alias VirtualProtect calls, questions to Windows, blocks asked].
    static M: [[AtomicU64; 13]; KINDS] = [const { [const { AtomicU64::new(0) }; 13] }; KINDS];

    pub(crate) struct Call {
        kind: usize,
        began: std::time::Instant,
        at: std::time::Instant,
        wait: u64,
        protect_ns: u64,
    }

    impl Call {
        pub(crate) fn begin(start: usize, end: usize) -> Call {
            let kind = super::lockmeter::kind().min(KINDS - 1);
            M[kind][12].fetch_add(
                (end.div_ceil(super::BLOCK) - start / super::BLOCK) as u64,
                Relaxed,
            );
            let now = std::time::Instant::now();
            Call {
                kind,
                began: now,
                at: now,
                wait: super::WAITED.with(|w| w.get()[0]),
                protect_ns: 0,
            }
        }

        fn lap(&mut self) -> u64 {
            let now = std::time::Instant::now();
            let ns = now.duration_since(self.at).as_nanos() as u64;
            self.at = now;
            ns
        }

        pub(crate) fn locked(&mut self) {
            let waited = super::WAITED.with(|w| w.get()[0]).saturating_sub(self.wait);
            M[self.kind][2].fetch_add(waited, Relaxed);
            self.lap();
        }

        pub(crate) fn verified(&mut self) {
            let ns = self.lap();
            M[self.kind][3].fetch_add(ns, Relaxed);
        }

        pub(crate) fn queried(&mut self) {
            M[self.kind][11].fetch_add(1, Relaxed);
        }

        /// Before a run is made read-only: the time and this thread's
        /// `VirtualProtect` calls.
        pub(crate) fn protecting(&self) -> (std::time::Instant, u64) {
            (std::time::Instant::now(), super::titlemeter::vp_calls())
        }

        pub(crate) fn protected(&mut self, (t, vp): (std::time::Instant, u64), blocks: usize) {
            let ns = t.elapsed().as_nanos() as u64;
            self.protect_ns += ns;
            let m = &M[self.kind];
            m[5].fetch_add(ns, Relaxed);
            m[6].fetch_add(super::titlemeter::vp_calls() - vp, Relaxed);
            m[7].fetch_add(blocks as u64, Relaxed);
            m[8].fetch_add(1, Relaxed);
        }

        /// The look done (its time without the runs made read-only).
        pub(crate) fn looped(&mut self) {
            let ns = self.lap().saturating_sub(self.protect_ns);
            M[self.kind][4].fetch_add(ns, Relaxed);
        }

        pub(crate) fn aliased(&mut self) {
            let vp = super::titlemeter::vp_calls();
            let ns = self.lap();
            M[self.kind][9].fetch_add(ns, Relaxed);
            // (VirtualProtect calls of the aliases: counted by the
            // difference since the look, see `vp_since`.)
            ALIAS_VP.with(|a| {
                M[self.kind][10].fetch_add(vp - a.get(), Relaxed);
            });
        }
    }

    std::thread_local! {
        /// This thread's `VirtualProtect` calls when the aliases began.
        static ALIAS_VP: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    }

    /// The aliases begin on this thread.
    pub(crate) fn aliases_begin() {
        ALIAS_VP.with(|a| a.set(super::titlemeter::vp_calls()));
    }

    impl Drop for Call {
        fn drop(&mut self) {
            M[self.kind][0].fetch_add(1, Relaxed);
            M[self.kind][1].fetch_add(self.began.elapsed().as_nanos() as u64, Relaxed);
        }
    }

    /// The frame line.
    pub(crate) fn line(frames: f64) {
        if frames <= 0.0 {
            return;
        }
        let f = |n: u64| n as f64 / frames;
        let ms = |ns: u64| ns as f64 / 1e6 / frames;
        let parts: Vec<String> = (0..KINDS)
            .filter_map(|k| {
                let c = M[k].each_ref().map(|a| a.swap(0, Relaxed));
                (c[0] > 0).then(|| {
                    format!(
                        "{}: {:.1} calls {:.2} ms (lock wait {:.2}, verify {:.2}, look {:.2} with {:.1} questions to Windows, read-only {:.2} ms in {:.1} VirtualProtect for {:.1} runs {:.0} blocks, aliases {:.2} ms {:.1} VirtualProtect; {:.0} blocks asked)",
                        NAMES[k],
                        f(c[0]),
                        ms(c[1]),
                        ms(c[2]),
                        ms(c[3]),
                        ms(c[4]),
                        f(c[11]),
                        ms(c[5]),
                        f(c[6]),
                        f(c[8]),
                        f(c[7]),
                        ms(c[9]),
                        f(c[10]),
                        f(c[12])
                    )
                })
            })
            .collect();
        tracing::info!(
            "guard() per frame by thread: {}",
            if parts.is_empty() {
                "none".to_string()
            } else {
                parts.join(" | ")
            }
        );
    }
}

/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them. `None` if the memory is not a view.
fn guard(start: usize, end: usize) -> Option<Guarded> {
    budget!(GuardAll);
    // Home memory cannot be guarded (see `writes_memo_as`).
    if crate::vram_home::touches(start, end - start) {
        return None;
    }
    let keep = if absent_once() { absent_keep_ms() } else { 0 };
    let guarded = guard_at(start, end, if keep != 0 { guard_ms() } else { 0 }, keep);
    // Always on: the counts every 65,536 askings (in turn they are said
    // at each change).
    if absent_mode() == 1 {
        static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if (CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1) % 65_536 == 0 {
            let [asked, kept] = absent_looks();
            tracing::info!(
                "blocks of view memory found uncommitted are asked of Windows again only after {} ms (VICTORY_ABSENT_ONCE=1): in the last 65536 askings {asked} questions to Windows about such blocks, {kept} blocks answered from their note",
                absent_keep_ms()
            );
        }
    }
    guarded
}

/// Page tracker step 3 (`inplace/PAGE-TRACKER.md`; `VICTORY_TRACKER_BYTES`,
/// on by default since run 540, `=0` off; flips with the in-run A/B): [`guard_at`] reads the
/// blocks' state bytes ([`states::STATES`]) instead of the guards' sets: the
/// question whether a range is a known view with no lock taken (it was a
/// lock of its own, and a `VirtualQuery` when not known), and the range's
/// clean blocks off a flat array instead of the tree. The bytes mirror the
/// sets (step 2's verify: 0 disagreements is the gate).
fn tracker_bytes() -> bool {
    crate::toggled!("VICTORY_TRACKER_BYTES", on)
}

/// [`guard`] at the moment `now` ([`guard_ms`]). `keep`: for how many
/// milliseconds a block Windows said is uncommitted is not asked about
/// again ([`absent_once`]); 0: it is asked about at every asking.
fn guard_at(start: usize, end: usize, now: u64, keep: u64) -> Option<Guarded> {
    // A range whose first block the guards hold already (read-only by our
    // hand, or noted absent) is a view: no question to Windows. The
    // question walks the page tables to the end of the pages that share the
    // first one's state, and a guarded view is one long run of read-only
    // pages: 0.6 ms for the title's 174 MB heap, 16 times a frame, and most
    // of the 68 ms a frame of "guards" (run 58).
    // `VICTORY_GUARD_ASK=1` asks every time, as before.
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let known =
        !*ASK.get_or_init(|| std::env::var_os("VICTORY_GUARD_ASK").is_some_and(|v| v == "1")) && {
            let first = start / BLOCK;
            if tracker_bytes() {
                // From the block's byte, with no lock (page tracker step 3).
                let b = states::STATES.get(first);
                b & (states::PROTECTED | states::ABSENT) != 0
                    || (view_known() && b & states::VIEWED != 0)
            } else {
                let g = guards();
                g.protected.contains(&first)
                    || g.absent.contains(&first)
                    || (view_known() && g.viewed.contains(&first))
            }
        };
    if !known && !is_view(start, end) {
        return None;
    }
    install();
    #[cfg(feature = "diagnostics")]
    let mut meter = guardmeter::Call::begin(start, end);
    let mut g = {
        budget!(GuardLock);
        guards()
    };
    #[cfg(feature = "diagnostics")]
    meter.locked();
    let mut written = Vec::new();
    let mut run: Option<usize> = None;
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    // The range's clean blocks, in order: read off the set in one pass,
    // not looked up one block at a time. A frame asks about some 10 GB of
    // view memory, 150,000 blocks, nearly all clean: the lookups were most
    // of the 60-90 ms a frame of "guards" (run 54). What the loop adds to
    // the set meanwhile is the block it stands at or ones before it.
    states::verify(first, last, &g.protected, &g.clean, &g.absent, &g.viewed);
    #[cfg(feature = "diagnostics")]
    meter.verified();
    let clean: Vec<usize> = {
        budget!(GuardClean);
        if tracker_bytes() {
            // Off the blocks' bytes, a flat array, instead of the set's tree.
            (first..last)
                .filter(|&b| states::STATES.get(b) & states::CLEAN != 0)
                .collect()
        } else {
            g.clean.range(first..last).copied().collect()
        }
    };
    if clean.len() == last - first {
        // Nothing written, mapped or new since the range was last taken.
        return Some(Guarded {
            written,
            seq: g.seq,
            whole: true,
        });
    }
    let mut next_clean = 0;
    let mut uncommitted_until = first;
    let mut taken = Vec::new();
    let walk = budget_span!(GuardWalk);
    for block in first..=last {
        while next_clean < clean.len() && clean[next_clean] < block {
            next_clean += 1;
        }
        let is_clean = next_clean < clean.len() && clean[next_clean] == block;
        let mut open = block < last && !is_clean;
        if open && g.absent.contains(&block) {
            // Found uncommitted a moment ago ([`absent_once`]): Windows is
            // not asked again yet. What the runtime maps there it tells,
            // and that takes the block out of `absent` and its note away.
            // (With the light refresh, kept for good only in a placeholder
            // reservation: [`note_life`].)
            let life = note_life(&g, block, keep);
            let noted = life != 0
                && g.verified
                    .get(&block)
                    .is_some_and(|&at| now < at.saturating_add(life));
            if noted {
                ABSENT_LOOKS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                open = false;
            } else {
                // Ordinary commits need no runtime mapping notification. Reuse
                // this asking's query for the following blocks in the same region.
                if block >= uncommitted_until {
                    #[cfg(feature = "diagnostics")]
                    meter.queried();
                    ABSENT_LOOKS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    uncommitted_until = uncommitted_end(block);
                }
                open = block >= uncommitted_until;
                if open {
                    g.absent.remove(&block);
                    g.verified.remove(&block);
                    forget_hole(&mut g, block);
                } else if keep != 0 {
                    g.verified.insert(block, now);
                }
            }
        }
        if open {
            written.extend(block * BLOCK / PAGE..(block + 1) * BLOCK / PAGE);
            taken.push(block);
            if g.protected.contains(&block) {
                // Written through the runtime, still read-only.
                g.clean.insert(block);
            } else {
                run.get_or_insert(block);
                continue;
            }
        }
        if let Some(from) = run.take() {
            #[cfg(feature = "diagnostics")]
            let protecting = meter.protecting();
            protect(&mut g, from, block);
            #[cfg(feature = "diagnostics")]
            meter.protected(protecting, block - from);
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        meter.looped();
        guardmeter::aliases_begin();
    }
    drop(walk);
    {
        budget!(GuardAliases);
        guard_aliases(&mut g, &taken);
    }
    #[cfg(feature = "diagnostics")]
    meter.aliased();
    let whole = if tracker_bytes() {
        states::STATES.all(first, last, states::CLEAN)
    } else {
        g.clean.range(first..last).count() == last - first
    };
    Some(Guarded {
        written,
        seq: g.seq,
        whole,
    })
}

/// For diagnostics (`crate::stale_diag`): of `block`, what last left it not
/// clean ([`opened`]), whether it is guarded, clean, absent, in a kernel
/// write under way, and the blocks that show the same pages elsewhere.
#[cfg(feature = "diagnostics")]
pub(crate) fn block_story(block: usize) -> (u8, bool, bool, bool, bool, Vec<usize>) {
    let aliases = if aliases_on() {
        shown().aliases(block)
    } else {
        Vec::new()
    };
    let g = guards();
    (
        g.why.get(&block).copied().unwrap_or(0),
        g.protected.contains(&block),
        g.clean.contains(&block),
        g.absent.contains(&block),
        g.busy(block),
        aliases,
    )
}

/// For diagnostics: whether `at`'s block is guarded (read-only by our
/// hand), clean (not written since a copy took it), and noted absent.
#[cfg(feature = "diagnostics")]
pub(crate) fn guard_state(at: usize) -> (bool, bool, bool) {
    let g = guards();
    let block = at / BLOCK;
    (
        g.protected.contains(&block),
        g.clean.contains(&block),
        g.absent.contains(&block),
    )
}

/// Diagnostics (`VICTORY_GUARD_WATCHDOG=1`): who last took the guards' and the views' locks, and a
/// thread that says (every two seconds) which of this module's locks stays
/// taken across two looks, and which kernel writes ([`writing`]) have been
/// under way for five seconds or more.
#[cfg(feature = "diagnostics")]
mod held {
    use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, Ordering::Relaxed};

    pub(super) struct Taker {
        at: AtomicPtr<std::panic::Location<'static>>,
        thread: AtomicU32,
    }

    pub(super) static GUARDS: Taker = Taker {
        at: AtomicPtr::new(std::ptr::null_mut()),
        thread: AtomicU32::new(0),
    };
    pub(super) static SHOWN: Taker = Taker {
        at: AtomicPtr::new(std::ptr::null_mut()),
        thread: AtomicU32::new(0),
    };

    #[track_caller]
    pub(super) fn took(t: &Taker) {
        let at = std::panic::Location::caller();
        t.at.store(std::ptr::from_ref(at).cast_mut(), Relaxed);
        // SAFETY: a plain query.
        t.thread.store(
            unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() },
            Relaxed,
        );
        start();
    }

    fn who(t: &Taker) -> String {
        let at = t.at.load(Relaxed);
        // SAFETY: only ever a `&'static Location`.
        let at = unsafe { at.as_ref() }.map_or("-".to_string(), |l| l.to_string());
        format!("last taken at {at} by thread {}", t.thread.load(Relaxed))
    }

    static LINES: AtomicU64 = AtomicU64::new(0);

    fn start() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            // Opt-in: the locks are taken thousands of times a frame, so
            // two looks that find one taken can be chance (run 55).
            if std::env::var_os("VICTORY_GUARD_WATCHDOG").is_none_or(|v| v != "1") {
                return;
            }
            let _ = std::thread::Builder::new()
                .name("guard watchdog".into())
                .spawn(watch);
        });
    }

    fn watch() {
        let mut held = [0u32; 4];
        loop {
            std::thread::sleep(std::time::Duration::from_secs(2));
            let taken = [
                super::GUARDS.try_lock().is_err(),
                super::SHOWN.try_lock().is_err(),
                super::JOURNAL.try_write().is_err(),
                super::MAPPING.try_read().is_err(),
            ];
            for (i, name) in ["guards", "shown views", "journal", "mapping"]
                .iter()
                .enumerate()
            {
                held[i] = if taken[i] { held[i] + 1 } else { 0 };
                if held[i] >= 2 && LINES.fetch_add(1, Relaxed) < 300 {
                    let who = match i {
                        0 => who(&GUARDS),
                        1 => who(&SHOWN),
                        _ => String::new(),
                    };
                    tracing::warn!(
                        looks = held[i],
                        "guard watchdog: the {name} lock stays taken; {who}"
                    );
                }
            }
            if let Ok(g) = super::GUARDS.try_lock() {
                for &(a, b, since) in &g.busy {
                    let age = since.elapsed().as_secs();
                    if age >= 5 && LINES.fetch_add(1, Relaxed) < 300 {
                        tracing::warn!(
                            "guard watchdog: a kernel write to blocks {:#x}..{:#x} ({} blocks) under way for {age} s",
                            a * super::BLOCK,
                            b.saturating_mul(super::BLOCK),
                            b - a
                        );
                    }
                }
            }
        }
    }
}

/// Whether `[start, end)` is view memory. The title's views lie in
/// placeholders, mapped and unmapped block by block as it streams, so a
/// range can begin in a block that is not mapped right now: the first
/// pages of the range that are there decide. A range with nothing there
/// counts as a view (its blocks are noted absent, and looked at again when
/// the runtime maps them).
///
/// Looking at the first address only took such a range for "not a view":
/// its copy was marked not watched for good and copied whole at every
/// refresh, around its unmapped pages (run 54: 300 such ranges, 570 MB
/// copied a frame for them, 255 copies a frame reading around holes).
/// `VICTORY_GUARD_HOLES=0` looks at the first address only, as before.
fn is_view(start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    static HOLES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let holes =
        *HOLES.get_or_init(|| std::env::var_os("VICTORY_GUARD_HOLES").is_none_or(|v| v != "0"));
    let mut at = start;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        crate::vram_home::asked(at, crate::vram_home::Ask::Query);
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            return false;
        }
        if info.Type == MEM_MAPPED {
            return true;
        }
        // Committed memory that is no view (the title's heaps, ours), or
        // the answer as it was before.
        if info.State == MEM_COMMIT || !holes {
            return false;
        }
        // A hole (a placeholder, or free): on to what follows it.
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at || next >= end {
            return true;
        }
        at = next;
    }
}

/// Diagnostics: blocks guarded because another address of their pages is
/// guarded, blocks made not clean by a write through another address of
/// their pages, views guarded as they were mapped, and blocks left not
/// clean because another address of their pages could not be guarded;
/// since the start.
#[cfg(feature = "diagnostics")]
pub(crate) static ALIASES: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Makes blocks `[from, to)` read-only and notes them guarded and clean;
/// block by block if they span views, leaving out any that fail, and
/// noting those not committed (unmapped) absent.
fn protect(g: &mut Guards, from: usize, to: usize) {
    budget!(GuardProtect);
    use windows_sys::Win32::System::Memory::PAGE_READONLY;
    let set = |from: usize, to: usize| {
        let mut old = 0;
        // SAFETY: title view memory; only its protection changes.
        unsafe {
            vp(
                (from * BLOCK) as *const _,
                (to - from) * BLOCK,
                PAGE_READONLY,
                &mut old,
            ) != 0
        }
    };
    let note = |g: &mut Guards, from: usize, to: usize| {
        if port_guard() {
            for block in from..to {
                ARMED.set(block);
            }
        }
        let gone: Vec<usize> = g.written_open.range(from..to).copied().collect();
        for b in gone {
            g.written_open.remove(&b);
        }
        g.protected.extend(from..to);
        g.clean.extend(from..to);
        if view_known() {
            g.viewed.extend(from..to);
        }
    };
    // `crate::writeback::dirty_on`: cached garlic is made clean with no
    // guard (but one block in 16, the verify); the title's write-backs make
    // it not clean again ([`drain_clwb`]). So are blocks of stage 3's class
    // a hook has noted (`crate::classhooks`, one in 16 kept guarded). The
    // rest of the run as below.
    let clwb = crate::writeback::dirty_on();
    let hooks = crate::classhooks::active();
    if (clwb || hooks) && !g.busy.iter().any(|&(a, b, _)| a < to && from < b) {
        let mut rest: Vec<(usize, usize)> = Vec::new();
        for block in from..to {
            let left = (clwb && crate::writeback::dirty_block(block))
                || (hooks && crate::classhooks::left_block(block));
            if left && !(crate::owner::on() && crate::owner::owned(block)) {
                if hooks && !clwb_kind(block) {
                    crate::classhooks::LEFT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                g.written_open.remove(&block);
                g.clean.insert(block);
                if view_known() {
                    g.viewed.insert(block);
                }
                g.clwb.insert(block);
            } else {
                match rest.last_mut() {
                    Some(r) if r.1 == block => r.1 = block + 1,
                    _ => rest.push((block, block + 1)),
                }
            }
        }
        if rest.len() != 1 || rest[0] != (from, to) {
            for (a, b) in rest {
                protect(g, a, b);
            }
            return;
        }
    }
    // With the guard port (`VICTORY_PORT_GUARD`, [`port_guard`]): the blocks are claimed while their
    // protection changes (after the split above: its parts claim their own), and armed with it.
    let _claims = Claims::of(from..to);
    // Blocks the kernel is writing ([`writing`]) stay open (and not clean:
    // they are taken again at the next asking).
    let busy = g.busy.iter().any(|&(a, b, _)| a < to && from < b);
    // Blocks lazy copy-back owns keep no access (read-only would let the
    // title read stale bytes): taken one by one, and left alone.
    let owned = crate::owner::on() && crate::owner::owned_in(from * BLOCK, (to - from) * BLOCK);
    if !busy && !owned && set(from, to) {
        note(g, from, to);
        return;
    }
    for block in from..to {
        if g.busy(block) || owned && crate::owner::owned(block) {
            continue;
        }
        if set(block, block + 1) {
            note(g, block, block + 1);
        } else {
            #[cfg(feature = "diagnostics")]
            let error = std::io::Error::last_os_error();
            if block < uncommitted_end(block) {
                g.absent.insert(block);
            } else {
                // Diagnostics: a committed block that will not be made
                // read-only is reported written at every asking and never
                // known to the guards (one in 1,024 said).
                #[cfg(feature = "diagnostics")]
                {
                    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 1024 == 0 {
                        tracing::info!(
                            "a block of title memory could not be made read-only (one in 1024): {:#x}: {error}",
                            block * BLOCK
                        );
                    }
                }
            }
        }
    }
}

/// The end (exclusive) of the whole uncommitted blocks starting at `block`.
fn uncommitted_end(block: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    crate::vram_home::asked(block * BLOCK, crate::vram_home::Ask::Query);
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
    if n != 0 && matches!(info.State, MEM_RESERVE | MEM_FREE) {
        (info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK
    } else {
        block
    }
}

/// Gives write access back to the guarded blocks of `[start, end)` and
/// notes them written; how many were guarded.
fn open(g: &mut Guards, start: usize, end: usize, why: u8) -> usize {
    use windows_sys::Win32::System::Memory::PAGE_READWRITE;
    let lazy = crate::owner::on();
    // Blocks lazy copy-back owns stay without access: their release, not
    // this, gives it back.
    let blocks: Vec<usize> = g
        .protected
        .range(start / BLOCK..end.div_ceil(BLOCK))
        .copied()
        .filter(|&b| !lazy || !crate::owner::owned(b))
        .collect();
    // What the blocks show is written wherever else it is shown too (they
    // stay guarded there: the next copy of those addresses takes them).
    // Told before any of the blocks is writable: with the light refresh an
    // asking of another address by its bits takes no lock, and must not
    // find it clean while a write through these can land.
    if !blocks.is_empty() && aliases_on() {
        let s = shown();
        for &block in &blocks {
            for other in s.aliases(block) {
                if g.clean.remove(&other) {
                    #[cfg(feature = "diagnostics")]
                    ALIASES[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                unclean(g, other, why | opened::ALIAS);
            }
        }
    }
    for &block in &blocks {
        let _claim = Claims::of([block]);
        if port_guard() {
            ARMED.clear(block);
        }
        g.protected.remove(&block);
        g.clean.remove(&block);
        unclean(g, block, why);
        let mut old = 0;
        // SAFETY: a block we made read-only.
        unsafe { vp((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) };
    }
    blocks.len()
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler): opens its guarded blocks.
/// The runtime calls it (as `kernel_will_write`) before the title's kernel
/// reads into its own memory.
///
/// Until what it returns is dropped (after the write), the blocks are not
/// guarded again, here or at another address that shows them: a copy that
/// asks meanwhile would make the kernel's write fail (run 41: a
/// DirectStorage read into the title's pool view failed with
/// `ERROR_INVALID_USER_BUFFER` once a copy of the GPU heap's address of
/// the same pages guarded it again, and the title stopped on an assertion).
/// When it is dropped they count as written, there and at those addresses.
pub fn writing(at: usize, len: usize) -> Writing {
    lock_site!(TITLE);
    // As in [`title_memory_written`]: a write is coming there.
    #[cfg(feature = "vk")]
    victory_vk::produced::invalidate(at as u64, len as u64);
    #[cfg(feature = "diagnostics")]
    let _site = titlemeter::enter(titlemeter::WRITING);
    // A guarded cold chunk the kernel writes: opened first (the kernel's
    // write would fail on a read-only page).
    cold::open_range(at, len);
    // Lazy copy-back (R3): pages the kernel writes whole are given back
    // with nothing fetched, pages it writes in part are fetched first.
    if crate::owner::on() && crate::owner::owned_in(at, len) {
        crate::owner::before_kernel_write(at, len);
    }
    // The length is the title's (`fread`'s size times count, saturated).
    let end = at.saturating_add(len);
    let blocks = (at / BLOCK, end.div_ceil(BLOCK));
    let _opened = {
        let mut g = guards();
        if len > 0 {
            g.busy.push((blocks.0, blocks.1, std::time::Instant::now()));
        }
        open(&mut g, at, end, opened::KERNEL)
    };
    #[cfg(feature = "diagnostics")]
    crate::write_sites::kernel_writing(at, len, _opened * BLOCK);
    #[cfg(feature = "diagnostics")]
    crate::readback_probe::kernel_writing(at, len);
    // A placed texture there changes with no descriptor written.
    crate::descriptor::host::remapped(at, len);
    Writing {
        blocks: (len > 0).then_some(blocks),
        // Under vk the guards are the engine's: opened and held there too
        // (WP-M20e); ended when this is dropped.
        vk: crate::kernel_writes::begin(&[(at, len)]),
    }
}

/// Before a kernel write that has no D3D12 side to open (`ReadFileEx`, which
/// the host's guards never saw): only the vk engine hears of it (WP-M20e).
pub fn writing_vk_only(at: usize, len: usize) -> Writing {
    Writing {
        blocks: None,
        vk: crate::kernel_writes::begin(&[(at, len)]),
    }
}

/// Before a `ReadFileScatter`: the kernel writes each of `segments` (the
/// addresses of its `page`-sized pieces, `len` bytes in all, the last piece
/// short). Only the vk engine hears of it (WP-M20e).
pub fn writing_scatter(segments: &[usize], page: usize, len: usize) -> Writing {
    let spans: Vec<(usize, usize)> = segments
        .iter()
        .enumerate()
        .map(|(i, &at)| (at, page.min(len.saturating_sub(i * page))))
        .collect();
    Writing {
        blocks: None,
        vk: crate::kernel_writes::begin(&spans),
    }
}

/// A write through the kernel under way ([`writing`]).
#[must_use = "the write is under way until this is dropped"]
pub struct Writing {
    blocks: Option<(usize, usize)>,
    /// The vk engine's part (WP-M20e), ended when this is dropped or, for an
    /// overlapped read, when the read completes ([`Writing::keep_until_complete`]).
    vk: Option<crate::kernel_writes::VkWrite>,
}

impl Writing {
    /// For an overlapped read that returned pending: the D3D12 side ends now
    /// (as it always did) and the vk engine's side stays until the
    /// `OVERLAPPED` at `overlapped` has completed (`kernel_writes`): the
    /// kernel writes after the call returns, and the units must stay open and
    /// unannounced until then.
    pub fn keep_until_complete(mut self, overlapped: usize) {
        if let Some(vk) = self.vk.take() {
            vk.keep(overlapped);
        }
    }
}

impl Drop for Writing {
    fn drop(&mut self) {
        let Some((first, last)) = self.blocks else {
            return;
        };
        // A saturated `fread` length: at most 1 GiB is taken as written.
        crate::known_writes::note(
            first * BLOCK,
            (last - first).min((1 << 30) / BLOCK) * BLOCK,
            crate::known_writes::Kind::Kernel,
        );
        #[cfg(feature = "diagnostics")]
        let _site = titlemeter::enter(titlemeter::WRITING_DONE);
        // What shows the written blocks elsewhere (a long range, as a
        // saturated `fread` length makes, is not looked through).
        const MOST: usize = (1 << 30) / BLOCK;
        let others: Vec<usize> = if aliases_on() && last - first <= MOST {
            let s = shown();
            s.aliases_of_range(first, last)
        } else {
            Vec::new()
        };
        if writing_queue() {
            // The port's road ([`writing_queue`]): bits now, the rest at
            // the next taker of the guards' lock.
            for &block in &others {
                unpublish(block);
            }
            for block in first..last {
                unpublish(block);
            }
            tell(Told::Done(first, last, others));
            #[cfg(feature = "diagnostics")]
            titlemeter::QUEUED[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        let mut g = guards();
        writing_done(&mut g, first, last, others);
    }
}

/// The end of a kernel write over blocks `[first, last)`, shown also at the
/// blocks `others` ([`Writing`]'s drop), under the guards' lock.
fn writing_done(g: &mut Guards, first: usize, last: usize, others: Vec<usize>) {
    if let Some(i) = g.busy.iter().position(|&(a, b, _)| (a, b) == (first, last)) {
        g.busy.swap_remove(i);
    }
    // Taken by a copy while the write went on: taken again.
    let taken: Vec<usize> = g.clean.range(first..last).copied().collect();
    let own = taken.len();
    for (i, block) in taken.into_iter().chain(others).enumerate() {
        g.clean.remove(&block);
        let alias = if i < own { 0 } else { opened::ALIAS };
        unclean(g, block, opened::KERNEL_DONE | alias);
    }
}

/// Whether the end of a kernel write ([`Writing`]'s drop) and a write
/// through a view of the runtime's own ([`title_pages_written`]) are taken
/// in by the next taker of the guards' lock instead of on the thread that
/// tells of them (`VICTORY_WRITING_QUEUE`, on by default since run 663, `=0`
/// off; inplace, after run 661: the title's threads waited 2.8 ms a frame in the clean world,
/// 11 ms in all, for the guards' lock outside the places then metered,
/// which were these and [`writing`]). As [`written_queue`]: the blocks'
/// bits go at once ([`unpublish`]), so no light answer holds them current,
/// and every other question about the blocks (`busy`, `clean`) takes the
/// guards' lock, which takes the queue in first ([`guards`]); so nobody
/// sees a difference but the thread that no longer waits. The start of a
/// kernel write ([`writing`]) stays on the lock: its blocks must be open
/// and marked busy before the kernel writes (run 41). Run 663 (in-run
/// A/B): the title's threads' wait for the guards' lock 9.1 -> 2.1 ms a
/// frame in the clean world (14.9 -> 3.0 in all), `title_pages_written`'s
/// share 6.2 -> 0.3; wall -0.8 +-1.4 ms clean, captures unchanged.
fn writing_queue() -> bool {
    crate::toggled!("VICTORY_WRITING_QUEUE", on)
}

/// The runtime's writer of title memory through another mapping of the
/// same physical pages ([`set_title_alias_writer`]).
static ALIAS: std::sync::OnceLock<fn(usize, &[u8]) -> bool> = std::sync::OnceLock::new();

/// The runtime can write title memory `[at, at + data.len())` through
/// another mapping of the physical pages its views show (xmem's sections):
/// `write` does that, or returns false (memory that is no view, or not all
/// of it). Such a write opens no guard, so a title write to the same block
/// still faults ([`write_back`]). It must not call back into this crate
/// with its own locks held. Set once, by the runtime, at start.
pub fn set_title_alias_writer(write: fn(usize, &[u8]) -> bool) {
    let _ = ALIAS.set(write);
}

/// Whether [`write_back`] writes view memory through the runtime's other
/// mapping (`VICTORY_WRITE_BACK_ALIAS=0` writes as before: the guards are
/// opened and the next refresh copies the blocks again).
fn alias_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WRITE_BACK_ALIAS").is_none_or(|v| v != "0"))
}

/// What [`write_back`] did.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum WriteBack {
    /// Written through the runtime's other mapping, the guards of its
    /// blocks shut before and after and no write to them taken in between:
    /// no title write reached those blocks meanwhile. The journal notes
    /// the pages written at asking `.0` (other copies of the memory take
    /// the bytes at their next refresh); `.1` is, per page, the asking that
    /// last found it written before (0: never). A copy that holds these
    /// bytes and had copied each page at or after that asking is current
    /// at `.0` ([`current_after_write_back`]).
    Clean(u64, Vec<(usize, u64)>),
    /// Written as before: the guards were opened (or the memory is
    /// write-watched), and the next asking finds the pages written.
    Plain,
}

/// Our own write of `data` into title memory at `at`: the copy-back of
/// what shaders wrote, by a host copy that holds the same bytes there.
///
/// View memory whose blocks are guarded and clean is written through the
/// runtime's other mapping ([`set_title_alias_writer`]), so the guards stay
/// shut. Then, with the journal and the guards locked, the blocks are
/// looked at again: a title write in between faulted and opened its block
/// (and a remapping dropped it), so blocks still guarded and clean saw no
/// other write. Those pages are noted written now, for the other copies of
/// the memory, and the writing copy may count itself current
/// ([`WriteBack::Clean`]). Anything else is written as before.
///
/// The other mapping is written with no lock of ours held: the runtime
/// takes its own lock there, and holds it when it tells us of a remapping
/// (which takes the guards' lock).
pub(crate) fn write_back(at: usize, data: &[u8]) -> WriteBack {
    lock_site!(WRITE_BACK);
    let len = data.len();
    if len == 0 {
        return WriteBack::Plain;
    }
    // Lazy copy-back: another copy may own pages here (it claimed them for
    // an earlier submission). They come back first, so these newer bytes
    // land on theirs and are not overwritten by a later release.
    crate::owner::before_our_write(at, len);
    let blocks = at / BLOCK..at.saturating_add(len).div_ceil(BLOCK);
    let shut = |g: &Guards| {
        blocks
            .clone()
            .all(|b| g.protected.contains(&b) && g.clean.contains(&b))
    };
    let alias = ALIAS.get().filter(|_| alias_on());
    // The guards' lock is let go before the runtime is called.
    let shut_before = alias.is_some() && {
        let g = guards();
        shut(&g)
    };
    if let Some(write) = alias
        && shut_before
        && write(at, data)
    {
        // A placed texture there changes with no descriptor written (as
        // `writing` says).
        crate::descriptor::host::remapped(at, len);
        // A known write (`crate::known_writes`): our copy-back through the
        // section's alias, which no guard sees (runs 777-781: textures
        // changed with no fault and no other note).
        #[cfg(windows)]
        crate::known_writes::note(at, len, crate::known_writes::Kind::CopyBack);
        let mut j = journal();
        let mut g = guards();
        let clean = shut(&g);
        // Other addresses that show these pages show our bytes too: there
        // they count as written (the writing copy's own blocks stay clean).
        if aliases_on() {
            let s = shown();
            for block in blocks.clone() {
                for other in s.aliases(block) {
                    if !blocks.contains(&other) {
                        g.clean.remove(&other);
                        unclean(&mut g, other, opened::WRITE_BACK | opened::ALIAS);
                    }
                }
            }
        }
        j.asked += 1;
        let now = j.asked;
        let pages = at / PAGE..at.saturating_add(len).div_ceil(PAGE);
        let before: Vec<(usize, u64)> = pages
            .clone()
            .map(|p| (p, j.written.get(&p).copied().unwrap_or(0)))
            .collect();
        for page in pages {
            note(&mut j, page, now);
        }
        drop(g);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(
            if clean {
                crate::copystat::C::WriteBackClean
            } else {
                crate::copystat::C::WriteBackRaced
            },
            len as u64,
        );
        return if clean {
            WriteBack::Clean(now, before)
        } else {
            WriteBack::Plain
        };
    }
    let _writing = writing(at, len);
    crate::host::write_mapped(at as *mut u8, data.as_ptr(), len);
    WriteBack::Plain
}

thread_local! {
    /// [`owner_write`] writes through the view itself (a release under the
    /// runtime's own lock: [`title_memory_remapped`]).
    static RAW_WRITE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The runtime reserved `[at, at + len)` for the title with protection
/// `protect` and allocation type `kind` as the title asked (console bits
/// included). Lazy copy-back takes only memory that is write-combined
/// (`PAGE_WRITECOMBINE`, 0x400) and a 64 KiB-page placeholder (shown from
/// sections): the card's buffers (inplace/S4.md §2, class D). The title
/// frees reservations with the host's own call, unseen: a new reservation
/// replaces what was noted at its addresses.
pub fn title_memory_reserved(at: usize, len: usize, protect: u32, kind: u32) {
    #[cfg(feature = "diagnostics")]
    let _site = titlemeter::enter(titlemeter::RESERVED);
    const WRITECOMBINE: u32 = 0x400;
    const PAGES_64K: u32 = 0x2040_0000;
    const MEM_COMMIT: u32 = 0x1000;
    if len == 0 {
        return;
    }
    // WP-M10 (body phase): under vk, `vk_arenas::on_reserved(at, len, protect, kind)` goes here.
    // (Done: the branch below. The marker stays: the gate compares watch.rs's tail with its base.)
    #[cfg(feature = "vk")]
    if crate::vk_arenas::active() {
        crate::vk_arenas::on_reserved(at, len, protect, kind);
    }
    crate::hints::reserved(at, len, protect, kind);
    crate::writeback::reservation(at, len, protect);
    // Views the write watch refused there are gone, and cold guards.
    notwatched::changed(at, len);
    cold::changed(at, len);
    let end = at.saturating_add(len);
    let mut kinds = LAZY_KIND.write().unwrap_or_else(|e| e.into_inner());
    let stale: Vec<usize> = kinds
        .range(..end)
        .filter(|(_, e)| **e > at)
        .map(|(&s, _)| s)
        .collect();
    for s in stale {
        kinds.remove(&s);
    }
    if protect & WRITECOMBINE != 0 && kind & PAGES_64K == PAGES_64K && kind & MEM_COMMIT == 0 {
        kinds.insert(at, end);
    }
    drop(kinds);
    // Class C ([`lazy_private_mode`]): write-combined, 2 MiB pages, no
    // 64 KiB-page bit.
    if lazy_private_mode() != 0 {
        let mut private = LAZY_PRIVATE.write().unwrap_or_else(|e| e.into_inner());
        let stale: Vec<usize> = private
            .range(..end)
            .filter(|(_, e)| **e > at)
            .map(|(&s, _)| s)
            .collect();
        for s in stale {
            private.remove(&s);
        }
        // Home memory (`crate::vram_home`) has no copy to take it.
        if protect & WRITECOMBINE != 0
            && kind & PAGES_64K == 0x2000_0000
            && !crate::vram_home::touches(at, len)
        {
            private.insert(at, end);
        }
    }
}

/// Whether lazy copy-back also takes class C (`VICTORY_LAZY_PRIVATE`): 0
/// off (`=0`), 1 on (the default), 2 on with the check (`=verify`, [`lazy_verify`]).
///
/// Class C is the title's write-combined private memory of 2 MiB pages
/// (protection 0x2400 with the console's write-combined bit, type
/// 0x20000000 without the 64 KiB-page bit): CPU-written every frame (the
/// kernel's write watch finds ~14,000 4 KiB pages a frame) and GPU-written,
/// and most of our copy-back (census run 380: ~6,900 4 KiB pages a frame).
/// The two sides keep apart: of the 22,632 4 KiB pages the GPU wrote, 1.1 %
/// were written by the title after (3.9 % of 64 KiB pages;
/// `inplace/CARD-PLACEMENT.md` §3). So what shaders write there can stay on
/// the card until the title touches it, as for class D.
///
/// Private memory has no other mapping: a release writes the fetched bytes
/// through the title's own address, opened for the write ([`owner_write`]).
/// And no guard says whether the title wrote a block since the copy took
/// it: the claim asks the kernel's write watch after the blocks lost their
/// access, and gives back (nothing fetched) every page written since the
/// copy last took it (`Host::claim_lazy`).
pub(crate) fn lazy_private_mode() -> u8 {
    #[cfg(test)]
    if LAZY_PRIVATE_FORCE.load(std::sync::atomic::Ordering::SeqCst) {
        return 2;
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_LAZY_PRIVATE").as_deref() {
        Ok("0") => 0,
        Ok("verify") | Ok("2") => 2,
        // On (runs 398, 404); tests turn it on themselves.
        _ => u8::from(!cfg!(test)),
    })
}

/// Tests: class C taken, with the check.
#[cfg(test)]
pub(crate) static LAZY_PRIVATE_FORCE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Class C reservations ([`lazy_private_mode`]), start -> end.
static LAZY_PRIVATE: std::sync::RwLock<BTreeMap<usize, usize>> =
    std::sync::RwLock::new(BTreeMap::new());

/// Whether the block at `at` lies in a class C reservation lazy copy-back
/// may take ([`lazy_private_mode`]).
pub(crate) fn lazy_private_at(at: usize) -> bool {
    lazy_private_mode() != 0
        && LAZY_PRIVATE
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .range(..=at)
            .next_back()
            .is_some_and(|(_, &end)| at + BLOCK <= end)
}

/// With `VICTORY_LAZY_PRIVATE=verify`: one block in sixteen of class C has
/// a hash of its title bytes taken when it is claimed; when its release
/// writes the fetched bytes the title bytes are hashed again, and must not
/// have changed (no write may land on a block without access). Counts:
/// checked, differed.
pub(crate) mod lazy_verify {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    static HASHES: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);
    pub(crate) static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

    pub(crate) fn hash(bytes: &[u8]) -> u64 {
        // FNV-1a over 8 bytes at a time.
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for c in bytes.chunks(8) {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            h ^= u64::from_le_bytes(w);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    /// Block `block` is claimed now with these title bytes.
    pub(crate) fn claimed(block: usize, bytes: &[u8]) {
        let mut m = HASHES.lock().unwrap_or_else(|e| e.into_inner());
        m.get_or_insert_with(HashMap::new)
            .insert(block, hash(bytes));
        COUNTS[0].fetch_add(1, Relaxed);
    }

    /// The claim of `block` is given back with nothing fetched.
    pub(crate) fn forget(block: usize) {
        if let Some(m) = HASHES.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            m.remove(&block);
        }
    }

    /// The release of `block` is about to write it: its title bytes are
    /// `bytes` now.
    pub(crate) fn releasing(block: usize, bytes: &[u8]) {
        let was = HASHES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
            .and_then(|m| m.remove(&block));
        if let Some(was) = was {
            COUNTS[1].fetch_add(1, Relaxed);
            if was != hash(bytes) {
                let n = COUNTS[2].fetch_add(1, Relaxed) + 1;
                if n <= 32 || n.is_power_of_two() {
                    tracing::error!(
                        block = format_args!("{:#x}", block * super::BLOCK),
                        n,
                        "lazy copy-back of private memory (VICTORY_LAZY_PRIVATE=verify): title bytes changed while the block was \
                         claimed without access: a write the claim did not see would be lost"
                    );
                }
            }
        }
    }

    pub(crate) fn line() {
        let [claimed, checked, differed] = [0, 1, 2].map(|i| COUNTS[i].load(Relaxed));
        tracing::info!(
            "lazy copy-back of private memory, verified since the start: {claimed} blocks hashed at their claim, {checked} \
             checked at their release, {differed} changed (must be 0)"
        );
    }
}

/// Write-combined placeholder reservations, start -> end
/// ([`title_memory_reserved`]).
static LAZY_KIND: std::sync::RwLock<BTreeMap<usize, usize>> =
    std::sync::RwLock::new(BTreeMap::new());

/// Whether `[a, b)` lies wholly inside one entry of the lazy kinds (the
/// write-combined placeholder reservations, or class C's private ranges
/// when on): `crate::owner::reclaim_owned`'s first condition, stricter than
/// [`lazy_candidates`]' "a block in kind" (inplace's review, 12-01).
pub(crate) fn lazy_kind_covers(a: usize, b: usize) -> bool {
    let inside =
        |m: &BTreeMap<usize, usize>| m.range(..=a).next_back().is_some_and(|(_, &end)| b <= end);
    inside(&LAZY_KIND.read().unwrap_or_else(|e| e.into_inner()))
        || lazy_private_mode() != 0
            && inside(&LAZY_PRIVATE.read().unwrap_or_else(|e| e.into_inner()))
}

/// Addresses beyond which a block is not claimed (each is armed and
/// disarmed with it).
const LAZY_MANY: usize = 16;

/// Why blocks of the right kind were or were not claimable, since the last
/// frame line ([`lazy_line`]).
#[derive(Clone, Copy)]
enum Lazy {
    /// Guarded clean at every address.
    Guarded,
    /// Never guarded at any address (no copy asked about it yet).
    Never,
    /// A kernel write is under way there.
    Busy,
    /// Guarded once, then written by the CPU (open now).
    Written,
    /// Guarded but not clean.
    NotClean,
    /// Shown at more than [`LAZY_MANY`] addresses.
    Many,
    /// Its arming failed (an address would not lose its access).
    ArmFailed,
    /// Of the claimable: shown at more than one address.
    Aliased,
    /// Demoted (released by the title or our copies too often): left to
    /// the eager way before a claim is tried.
    Demoted,
    /// Of the claimable: class C's private memory ([`lazy_private_mode`]).
    Private,
}

const LAZY_KINDS: usize = 10;
static LAZY_COUNTS: [std::sync::atomic::AtomicU64; LAZY_KINDS] =
    [const { std::sync::atomic::AtomicU64::new(0) }; LAZY_KINDS];

fn lazy_count(k: Lazy) {
    LAZY_COUNTS[k as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The frame line of [`lazy_candidates`]'s answers, per frame.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn lazy_line(frames: f64) {
    #[cfg(feature = "diagnostics")]
    {
        guardmeter::line(frames);
        walkmeter::line(frames);
    }
    #[cfg(feature = "diagnostics")]
    titlemeter::line(frames);
    remap_line(frames);
    crate::c4table::line(frames);
    crate::s31::line(frames);
    crate::vram_home::line(frames);
    notwatched::line(frames);
    cold::line(frames);
    skip_owned_line(frames);
    ahead_line(frames);
    states::line();
    if !crate::owner::on() || frames <= 0.0 {
        return;
    }
    let t = |k: Lazy| {
        LAZY_COUNTS[k as usize].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames
    };
    tracing::info!(
        "lazy copy-back's blocks of write-combined view memory per frame: claimable {:.1} guarded clean, {:.1} never guarded ({:.1} of them shown at more than one address); not: {:.1} a kernel write under way, {:.1} written by the CPU since guarded, {:.1} guarded but not clean, {:.1} shown at more than {LAZY_MANY} addresses, {:.1} arming failed, {:.1} demoted; of the claimable {:.1} class C's private memory (VICTORY_LAZY_PRIVATE)",
        t(Lazy::Guarded),
        t(Lazy::Never),
        t(Lazy::Aliased),
        t(Lazy::Busy),
        t(Lazy::Written),
        t(Lazy::NotClean),
        t(Lazy::Many),
        t(Lazy::ArmFailed),
        t(Lazy::Demoted),
        t(Lazy::Private),
    );
    if lazy_private_mode() == 2 {
        lazy_verify::line();
    }
}

/// Whether `block` and its other addresses `aliases` may be claimed now,
/// under the guards' lock: no kernel write under way, and at every address
/// either guarded clean (no CPU write since) or never guarded at all (no
/// copy asked yet; the title has not been seen to write it). `None` if so,
/// else why not.
fn lazy_refusal(g: &Guards, block: usize, aliases: &[usize]) -> Option<Lazy> {
    if aliases.len() > LAZY_MANY {
        return Some(Lazy::Many);
    }
    let mut guarded = false;
    let mut clean = false;
    let mut never = false;
    for &b in std::iter::once(&block).chain(aliases) {
        if g.busy(b) {
            return Some(Lazy::Busy);
        }
        if g.protected.contains(&b) {
            // An address guarded for another's sake (`guard_aliases`) is
            // not noted clean; a write there opens it (and the others).
            guarded = true;
            clean |= g.clean.contains(&b);
        } else if g.written_open.contains(&b) {
            return Some(Lazy::Written);
        } else {
            never = true;
        }
    }
    // Guarded at one address and open at another: the open one may be
    // written unseen.
    if guarded && never {
        return Some(Lazy::Written);
    }
    // Guarded, but none of its addresses clean: a write was seen.
    if guarded && !clean {
        return Some(Lazy::NotClean);
    }
    None
}

/// The runs of whole blocks in `[a, b)` (block-aligned) that lazy
/// copy-back may claim now: in a write-combined placeholder reservation
/// ([`title_memory_reserved`]) and claimable at every address that shows
/// them ([`lazy_refusal`]); or owned already (a claim by the same copy
/// moves on).
pub(crate) fn lazy_candidates(a: usize, b: usize) -> Vec<(usize, usize)> {
    lock_site!(LOOKUPS);
    let kinds = LAZY_KIND.read().unwrap_or_else(|e| e.into_inner());
    let private = |block: usize| lazy_private_at(block * BLOCK);
    let in_kind = |block: usize| {
        let at = block * BLOCK;
        kinds
            .range(..=at)
            .next_back()
            .is_some_and(|(_, &end)| at + BLOCK <= end)
            || private(block)
    };
    let mut out: Vec<(usize, usize)> = Vec::new();
    let blocks = a / BLOCK..b / BLOCK;
    if !blocks.clone().any(in_kind) {
        return out;
    }
    let g = guards();
    let s = aliases_on().then(shown);
    for block in blocks {
        // (Stage 3's moved class has no eager way to be demoted to.)
        if in_kind(block)
            && !crate::owner::owned(block)
            && crate::owner::demoted(block)
            && !crate::s31::in_class((block * BLOCK) as u64)
        {
            lazy_count(Lazy::Demoted);
            continue;
        }
        // Class C: private memory, no guard and no other address. Only a
        // kernel write under way keeps it from a claim here; whether the
        // title wrote it since the copy took it is asked after the arming
        // (`Host::claim_lazy`).
        let ok = crate::owner::owned(block)
            || private(block) && {
                if g.busy(block) {
                    lazy_count(Lazy::Busy);
                    false
                } else {
                    lazy_count(Lazy::Private);
                    true
                }
            }
            || !private(block) && in_kind(block) && {
                let aliases = s.as_ref().map(|s| s.aliases(block)).unwrap_or_default();
                match lazy_refusal(&g, block, &aliases) {
                    Some(why) => {
                        lazy_count(why);
                        false
                    }
                    None => {
                        lazy_count(if g.protected.contains(&block) {
                            Lazy::Guarded
                        } else {
                            Lazy::Never
                        });
                        if !aliases.is_empty() {
                            lazy_count(Lazy::Aliased);
                        }
                        true
                    }
                }
            };
        if !ok {
            continue;
        }
        let (lo, hi) = (block * BLOCK, (block + 1) * BLOCK);
        // Runs of one kind (class C's are asked again after the arming).
        match out.last_mut() {
            Some(last) if last.1 == lo && private(block) == private(block - 1) => last.1 = hi,
            _ => out.push((lo, hi)),
        }
    }
    out
}

/// Asks the kernel's write watch now for the pages of `[start, end)` (whole
/// pages) and notes what it found in the journal under a new asking: the
/// journal's last write of each page written since tracking began. Unlike
/// [`writes`] it never answers from an asking ahead: what came after that
/// asking is wanted. `None` if the memory is not write-watched.
pub(crate) fn written_now(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    lock_site!(WRITTEN_NOW);
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    if notwatched::skip(first * PAGE) {
        return None;
    }
    let mut j = journal();
    let j = &mut *j;
    let Some(count) = walk(j, first, last) else {
        notwatched::failed(first * PAGE);
        return None;
    };
    j.asked += 1;
    let now = j.asked;
    for k in 0..count {
        let page = j.found[k] / PAGE;
        note(j, page, now);
    }
    Some((
        now,
        j.written
            .range(first..last)
            .map(|(&p, &w)| (p, w))
            .collect(),
    ))
}

/// Class C's check after a claim of `[ca, cb)` (whole blocks) has taken
/// their access ([`lazy_private_mode`]): the kernel's write watch is asked
/// now, and each page `held` (newly claimed by
/// [`crate::owner::claim_held`]) is settled: kept if the copy took the
/// title's last write of it (`took(page, last write)`), else given back
/// with nothing fetched and returned, to go the eager way. Memory the
/// kernel does not watch is all given back. Called with no lock held: a
/// release of a held page (a title fault, a refresh) waits for this.
///
/// A never-touched (demand-zero) 4 KiB page that is read and then loses
/// its access is reported written (ww2.py): such a page is given back.
/// Class C pages are written every frame, so in the game that is rare.
pub(crate) fn lazy_private_given_back(
    ca: usize,
    cb: usize,
    held: &[usize],
    took: impl Fn(usize, u64) -> bool,
) -> Vec<usize> {
    if held.is_empty() {
        return Vec::new();
    }
    let written = written_now(ca, cb);
    let mut back = Vec::new();
    for &page in held {
        let current = written.as_ref().is_some_and(|(_, w)| {
            let last = w
                .binary_search_by_key(&page, |&(p, _)| p)
                .map_or(0, |k| w[k].1);
            took(page, last)
        });
        crate::owner::settle(page, current);
        if !current {
            lazy_verify::forget(page);
            back.push(page);
        }
    }
    back
}

/// Sets `[at, at + len)` to `protect`, as one call.
fn set_protection(at: usize, len: usize, protect: u32) -> bool {
    let mut old = 0;
    // SAFETY: title view memory; only its protection changes.
    unsafe { vp(at as *const _, len, protect, &mut old) != 0 }
}

/// Blocks lazy copy-back armed: owned block -> every address of it (the
/// block first), each with whether it was guarded (read-only) before.
static LAZY_ARMED: std::sync::LazyLock<
    Mutex<std::collections::HashMap<usize, Vec<(usize, bool)>>>,
> = std::sync::LazyLock::new(Mutex::default);

/// The protection an address of an owned block goes back to.
fn lazy_restore(guarded: bool) -> u32 {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE};
    if guarded {
        PAGE_READONLY
    } else {
        PAGE_READWRITE
    }
}

/// Lazy copy-back's arming: blocks `[at, at + len)` lose all access at
/// every address that shows them, under the guards' lock, if each is
/// still claimable ([`lazy_refusal`]). The other addresses are told to
/// the owner first, so a fault there finds the block. False, with nothing
/// changed, otherwise.
pub(crate) fn owner_arm(at: usize, len: usize) -> bool {
    lock_site!(WRITE_BACK);
    use windows_sys::Win32::System::Memory::PAGE_NOACCESS;
    let g = guards();
    let s = aliases_on().then(shown);
    let mut plan: Vec<(usize, Vec<(usize, bool)>)> = Vec::new();
    for block in at / BLOCK..(at + len).div_ceil(BLOCK) {
        let aliases = s.as_ref().map(|s| s.aliases(block)).unwrap_or_default();
        if lazy_refusal(&g, block, &aliases).is_some() {
            return false;
        }
        let shows: Vec<(usize, bool)> = std::iter::once(block)
            .chain(aliases)
            .map(|b| (b, g.protected.contains(&b)))
            .collect();
        plan.push((block, shows));
    }
    drop(s);
    // With the guard port (`VICTORY_PORT_GUARD`, [`port_guard`]): claimed while their protection changes;
    // a block a fault opened that the guards have not taken in is written
    // (as `lazy_refusal` refuses).
    let _claims = Claims::of(
        plan.iter()
            .flat_map(|(_, shows)| shows.iter().map(|&(b, _)| b)),
    );
    if port_guard()
        && plan
            .iter()
            .any(|(_, shows)| shows.iter().any(|&(b, _)| FAULTED.get(b)))
    {
        return false;
    }
    for (block, shows) in &plan {
        for &(b, _) in &shows[1..] {
            crate::owner::add_alias(b, *block);
        }
    }
    // Noted before any address loses its access: a title touch then
    // releases the block at once, and its disarming must find what each
    // address had (else it gave back read-only: a private block of class C
    // was left read-only with no guard over it, and the title's next write
    // faulted for ever).
    LAZY_ARMED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .extend(plan.iter().cloned());
    let mut done: Vec<(usize, bool)> = Vec::new();
    let mut failed = false;
    'arm: for (_, shows) in &plan {
        for &(b, guarded) in shows {
            if !set_protection(b * BLOCK, BLOCK, PAGE_NOACCESS) {
                failed = true;
                break 'arm;
            }
            done.push((b, guarded));
        }
    }
    if failed {
        for (b, guarded) in done {
            let _ = set_protection(b * BLOCK, BLOCK, lazy_restore(guarded));
        }
        let mut armed = LAZY_ARMED.lock().unwrap_or_else(|e| e.into_inner());
        for (block, _) in &plan {
            crate::owner::remove_aliases_of(*block);
            armed.remove(block);
        }
        lazy_count(Lazy::ArmFailed);
        return false;
    }
    drop(g);
    true
}

/// Lazy copy-back's disarming: every address of blocks `[at, at + len)`
/// gets back what it had (read-only where it was guarded: a title write
/// then opens it as usual), and the other addresses are forgotten.
pub(crate) fn owner_disarm(at: usize, len: usize) {
    lock_site!(WRITE_BACK);
    let _g = guards();
    let mut armed = LAZY_ARMED.lock().unwrap_or_else(|e| e.into_inner());
    for block in at / BLOCK..(at + len).div_ceil(BLOCK) {
        // (Not armed by `owner_arm`: a guarded view's block goes back
        // read-only, class C's private memory, never guarded, read-write.)
        let shows = armed
            .remove(&block)
            .unwrap_or_else(|| vec![(block, !lazy_private_at(block * BLOCK))]);
        let _claims = Claims::of(shows.iter().map(|&(b, _)| b));
        for (b, guarded) in shows {
            let _ = set_protection(b * BLOCK, BLOCK, lazy_restore(guarded));
        }
        crate::owner::remove_aliases_of(block);
    }
}

/// The other addresses of owned block `block` (armed with it).
fn lazy_aliases(block: usize) -> Vec<usize> {
    LAZY_ARMED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&block)
        .map(|shows| shows.iter().skip(1).map(|&(b, _)| b).collect())
        .unwrap_or_default()
}

/// Lazy copy-back's write of fetched bytes into title memory at `at`, with
/// the blocks still without access: through the runtime's other mapping of
/// the section, or (under a remap, or if that mapping will not) through the
/// view, opened for the write. The journal notes the pages written, at
/// every address that shows them, so the copies that ask take them.
pub(crate) fn owner_write(at: usize, data: &[u8]) {
    lock_site!(WRITE_BACK);
    use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, PAGE_READWRITE};
    let len = data.len();
    let raw = RAW_WRITE.with(std::cell::Cell::get);
    let aliased = !raw && ALIAS.get().is_some_and(|write| write(at, data));
    if !aliased && set_protection(at, len, PAGE_READWRITE) {
        // `VICTORY_LAZY_PRIVATE=verify`: the title bytes must be as the
        // claim left them.
        if lazy_private_mode() == 2 {
            for block in at / BLOCK..(at + len).div_ceil(BLOCK) {
                let (a, b) = ((block * BLOCK).max(at), ((block + 1) * BLOCK).min(at + len));
                if b - a == BLOCK {
                    // SAFETY: opened just above, ours until the access goes back.
                    let now = unsafe { std::slice::from_raw_parts(a as *const u8, BLOCK) };
                    lazy_verify::releasing(block, now);
                }
            }
        }
        // SAFETY: title view memory just opened for this write; no one
        // else writes it while it is owned (every access faults to the
        // release, which waits for this one).
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), at as *mut u8, len) };
        let _ = set_protection(at, len, PAGE_NOACCESS);
    }
    let mut pages: Vec<usize> = Vec::new();
    for block in at / BLOCK..at.saturating_add(len).div_ceil(BLOCK) {
        pages.push(block * BLOCK / PAGE);
        pages.extend(lazy_aliases(block).into_iter().map(|b| b * BLOCK / PAGE));
    }
    let mut j = journal();
    j.asked += 1;
    let now = j.asked;
    for page in pages {
        note(&mut j, page, now);
    }
}

/// Lazy copy-back's delivery after a release: a placed texture there
/// changes (the journal was told in [`owner_write`]).
pub(crate) fn owner_written(at: usize, len: usize) {
    crate::known_writes::note(at, len, crate::known_writes::Kind::CopyBack);
    crate::descriptor::host::remapped(at, len);
}

/// After [`WriteBack::Clean`]`(now, before)`: whether a copy whose page was
/// last copied at asking `copied` (0: never) is current for it at `now`.
/// It is if it had copied the page since the last write found before
/// ours; the bytes we wrote it holds already.
pub(crate) fn current_after_write_back(copied: u64, before: u64) -> bool {
    copied != 0 && copied >= before
}

/// What `VICTORY_PAGE_WRITES` asks to be done with a write the guards do
/// not see once its bytes are there ([`title_memory_written`]), as bits:
/// 1, the guarded blocks under it are opened and count as written (host
/// copies of buffers and textures read through tables take them again);
/// 2, the placed textures picked by index that lie under it are due again;
/// 4, both also for reads to plain addresses when they have finished.
/// Unset or `guards`: bit 1 alone. `0`: nothing, counted only (the default
/// until run 199). `1`: bits 1 and 2. `slots`: bit 2 alone. `all`:
/// everything.
/// (Bit 1 by default: in every run 10,000 to 50,000 guarded blocks of host
/// copies lay under such writes and kept the bytes from before; runs 197
/// and 198 opened them, 9,766 and 10,796 blocks, with nothing worse for
/// it. Bit 2 makes texture slots due and is the one that flooded the
/// queue in an earlier form: still asked for by name.)
pub(crate) fn page_writes() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("VICTORY_PAGE_WRITES")
            .as_deref()
            .map(str::trim)
        {
            Ok("0") => 0,
            Ok("1") => 3,
            Ok("slots") => 2,
            Ok("all") => 7,
            _ => 1,
        }
    })
}

/// Since the start: writes into physical pages through the runtime's own
/// views that landed at addresses the title has mapped (one for each run
/// of addresses); their bytes; guarded blocks that lay under them (host
/// copies that would otherwise keep the bytes from before); reads to
/// plain addresses that finished.
pub(crate) static WRITTEN: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The bytes of a write the guards do not see are there: title memory
/// `[at, at + len)`. `pages`: DirectStorage wrote them into physical pages
/// through a view of the runtime's own, and this is an address where the
/// title has those pages mapped (no title address faulted, nothing was
/// mapped or unmapped; the shortcut this file's header names). Otherwise a
/// read to a plain address has finished, of which [`writing`] was told
/// before it began.
///
/// Upstream's c75fdba does the same for its trackers (its `Writing` marks
/// the pages once more when dropped; page destinations are reported at
/// each address showing them). Here it is counted always and acted on as
/// [`page_writes`] says. Called without the runtime's page-table lock;
/// takes the guards' lock, then, alone, the lock of the ranges kept for
/// the texture pass.
pub fn title_memory_written(at: usize, len: usize, pages: bool) {
    lock_site!(TITLE);
    use std::sync::atomic::Ordering::Relaxed;
    if len == 0 {
        return;
    }
    // The card's copy of a BCPack destination (`VICTORY_VK_GPU_BCPACK_
    // DIRECT`) no longer matches: dstorage offers its slot only after this
    // call for its own write.
    #[cfg(feature = "vk")]
    victory_vk::produced::invalidate(at as u64, len as u64);
    #[cfg(feature = "diagnostics")]
    let _site = titlemeter::enter(titlemeter::WRITTEN);
    crate::known_writes::note(
        at,
        len,
        if pages {
            crate::known_writes::Kind::StoragePages
        } else {
            crate::known_writes::Kind::Storage
        },
    );
    let mode = page_writes();
    let end = at.saturating_add(len);
    if pages {
        WRITTEN[0].fetch_add(1, Relaxed);
        WRITTEN[1].fetch_add(len as u64, Relaxed);
    } else {
        WRITTEN[3].fetch_add(1, Relaxed);
        if mode & 4 == 0 {
            return;
        }
    }
    if written_queue() {
        // The port's road ([`written_queue`]): the blocks' bits go now,
        // their mark moved first, so nothing answers from them; the
        // opening waits for the next taker of the guards' lock.
        for block in at / BLOCK..end.div_ceil(BLOCK) {
            unpublish(block);
        }
        tell(Told::Written(at, end, pages));
        #[cfg(feature = "diagnostics")]
        titlemeter::QUEUED[0].fetch_add(1, Relaxed);
    } else {
        let mut g = guards();
        written_open(&mut g, at, end, pages, mode);
    }
    // A placed texture there changed with no descriptor written.
    crate::descriptor::host::page_written(at, len);
}

/// Whether a DirectStorage write's guarded blocks are opened by the next
/// taker of the guards' lock instead of on the thread that tells of it
/// (`VICTORY_WRITTEN_QUEUE`, on by default since run 661, `=0` off; inplace,
/// after run 657: the title's threads, the runtime's DirectStorage
/// completions among them, waited ~7.6 ms a frame for the guards' lock).
/// Run 661 (in-run A/B): this site's lock wait 2.32 -> 0.09 ms a frame (all
/// phases), 0.67 -> 0.00 (clean), its VirtualProtect calls 102 -> 1.8; wall
/// +0.1 +-1.8 ms clean, captures unchanged. As the guard port does
/// with faults: the blocks' bits are cleared at once ([`unpublish`]: their
/// marks move first), so no light answer holds them current; every other
/// question about them takes the guards' lock, which drains the queue
/// first ([`guards`]). Until then the blocks stay read-only: a title write
/// there faults and is opened the fault's way.
fn written_queue() -> bool {
    crate::toggled!("VICTORY_WRITTEN_QUEUE", on)
}

/// [`written_queue`]: writes told and not yet opened (start, end, pages),
/// and how many (read without the lock; set under it).
static WRITTEN_Q: Mutex<Vec<Told>> = Mutex::new(Vec::new());

/// A write told and queued for the next taker of the guards' lock.
enum Told {
    /// [`title_memory_written`] (start, end, pages): [`written_open`].
    Written(usize, usize, bool),
    /// [`Writing`]'s drop (first block, end block, other addresses):
    /// [`writing_done`].
    Done(usize, usize, Vec<usize>),
    /// [`title_pages_written`]'s runs of blocks: [`pages_written`].
    Pages(Vec<(usize, usize)>),
}

/// Queues `told` ([`WRITTEN_Q`]).
fn tell(told: Told) {
    let mut q = WRITTEN_Q.lock().unwrap_or_else(|e| e.into_inner());
    q.push(told);
    WRITTEN_QN.store(q.len(), std::sync::atomic::Ordering::SeqCst);
}
static WRITTEN_QN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// [`written_queue`]'s queue opened, under the guards' lock.
fn drain_written(g: &mut Guards) {
    let taken = {
        let mut q = WRITTEN_Q.lock().unwrap_or_else(|e| e.into_inner());
        WRITTEN_QN.store(0, std::sync::atomic::Ordering::SeqCst);
        std::mem::take(&mut *q)
    };
    let mode = page_writes();
    for told in taken {
        match told {
            Told::Written(at, end, pages) => written_open(g, at, end, pages, mode),
            Told::Done(first, last, others) => writing_done(g, first, last, others),
            Told::Pages(runs) => pages_written(g, &runs),
        }
        #[cfg(feature = "diagnostics")]
        titlemeter::QUEUED[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// A DirectStorage write's guarded blocks opened ([`title_memory_written`]).
fn written_open(g: &mut Guards, at: usize, end: usize, pages: bool, mode: u8) {
    let guarded = g.protected.range(at / BLOCK..end.div_ceil(BLOCK)).count() as u64;
    if pages {
        WRITTEN[2].fetch_add(guarded, std::sync::atomic::Ordering::Relaxed);
    }
    if mode & 1 != 0 && guarded != 0 {
        open(g, at, end, opened::OURS);
    }
}

/// Held shared by a read of title memory in place, and alone by the runtime
/// while it changes what title memory shows.
///
/// The runtime does not change a mapping in one step. To unmap one page of
/// a view it unmaps the whole view and maps what stays again
/// (`xmem.rs` `unmap`), and a view it maps is a reservation until the next
/// call commits it (`map`, then `commit`). For that moment pages the title
/// never gave up are "reserved, never committed", and a thread reading
/// them in place takes an access violation: run 71 in `Layout::detile`,
/// run 74 in the hash before it, both under `Staging::refresh_now`, which
/// had asked whether the texture was all mapped and been told yes. Asking
/// cannot help; not changing the mapping while such a read is under way
/// does.
static MAPPING: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// What the runtime holds while it changes what title memory shows
/// ([`title_memory_remapping`]).
pub struct Remapping(
    #[allow(dead_code)] std::sync::RwLockWriteGuard<'static, ()>,
    std::time::Instant,
);

impl Drop for Remapping {
    fn drop(&mut self) {
        // From asking for the lock until it is let go (the frame log).
        crate::framelog::add(
            crate::framelog::T::RemapUs,
            self.1.elapsed().as_micros() as u64,
        );
    }
}

/// C4-1 (inplace/C4-PROBE.md): what a page table of title memory in one
/// reserved buffer would have to follow. The runtime says each change of
/// physical pages it makes: `pages` 64 KiB pages changed at title address
/// `at` (unmapped and mapped again, or mapped, or unmapped), in `runs`
/// runs of consecutive pages (each a tile range of one UpdateTileMappings
/// region). And each reservation's end, for the highest title address.
/// Counters only; the line is `remap_line`.
pub fn title_memory_remap_counted(at: usize, pages: usize, runs: usize, mapped: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    crate::c4table::remapped(at, pages, mapped);
    let c = &REMAP_COUNTS;
    c[0].fetch_add(1, Relaxed);
    c[1].fetch_add(pages as u64, Relaxed);
    c[2].fetch_add(runs as u64, Relaxed);
    let bucket = match pages {
        0..=1 => 3,
        2..=16 => 4,
        17..=256 => 5,
        _ => 6,
    };
    c[bucket].fetch_add(1, Relaxed);
    c[7].fetch_max(pages as u64, Relaxed);
    HIGHEST.fetch_max((at + pages * PAGE) as u64, Relaxed);
}

/// A reservation of title memory ends at `end` ([`title_memory_remap_counted`]).
pub fn title_memory_reserved_to(end: usize) {
    HIGHEST.fetch_max(end as u64, std::sync::atomic::Ordering::Relaxed);
}

/// Since the last line: changes, pages, runs, changes of 1 / 2-16 / 17-256
/// / more pages, the most pages in one.
static REMAP_COUNTS: [std::sync::atomic::AtomicU64; 8] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 8];
/// The highest title address mapped or reserved since the start.
static HIGHEST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The frame line of [`title_memory_remap_counted`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn remap_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    let seconds = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let now = std::time::Instant::now();
        let s = last.map_or(0.0, |t| now.duration_since(t).as_secs_f64());
        *last = Some(now);
        s
    };
    let c = REMAP_COUNTS.each_ref().map(|c| c.swap(0, Relaxed));
    let high = HIGHEST.load(Relaxed);
    if frames <= 0.0 || seconds <= 0.0 {
        return;
    }
    tracing::info!(
        "title page changes (C4-1) per frame: {:.1} calls, {:.1} pages of 64 KiB in {:.1} runs ({:.0} calls/s, {:.0} pages/s); calls of 1 / 2-16 / 17-256 / more pages: {} / {} / {} / {}, the most {} pages; highest title address so far {:#x} (2^{:.1})",
        c[0] as f64 / frames,
        c[1] as f64 / frames,
        c[2] as f64 / frames,
        c[0] as f64 / seconds,
        c[1] as f64 / seconds,
        c[3],
        c[4],
        c[5],
        c[6],
        c[7],
        high,
        (high.max(1) as f64).log2()
    );
}

/// The runtime is about to map, unmap or move physical pages of title
/// memory: until what it returns is dropped, no read of title memory in
/// place is under way and none begins ([`title_memory_reading`]). Taken
/// around the whole change, the unmapping and the mapping again.
pub fn title_memory_remapping() -> Remapping {
    let asked = std::time::Instant::now();
    #[cfg(feature = "diagnostics")]
    let site = titlemeter::enter(titlemeter::MAPPING_WAIT);
    let held = MAPPING.write().unwrap_or_else(|e| e.into_inner());
    #[cfg(feature = "diagnostics")]
    drop(site);
    crate::framelog::add(crate::framelog::T::Remaps, 1);
    crate::framelog::add(
        crate::framelog::T::RemapWaitUs,
        asked.elapsed().as_micros() as u64,
    );
    Remapping(held, asked)
}

/// What a read of title memory in place holds ([`title_memory_reading`]).
pub struct Reading(#[allow(dead_code)] std::sync::RwLockReadGuard<'static, ()>);

/// For reading title memory in place: until what it returns is dropped,
/// the runtime changes no mapping, so memory found mapped stays mapped.
/// Not to be taken twice by one thread, nor held across anything that
/// maps title memory.
pub fn title_memory_reading() -> Reading {
    Reading(MAPPING.read().unwrap_or_else(|e| e.into_inner()))
}

/// [`title_memory_reading`] if it can be had at once: `None` while the
/// runtime changes a mapping (or waits to), for a caller that has another
/// way to read and would rather not wait.
pub fn title_memory_reading_now() -> Option<Reading> {
    match MAPPING.try_read() {
        Ok(guard) => Some(Reading(guard)),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(Reading(e.into_inner())),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// The runtime committed title memory `[at, at + len)` for the title
/// (`XMemVirtualAlloc` with a commit): what [`absent_once`] noted about its
/// blocks is forgotten, so the next asking puts the question to Windows
/// again, as every asking did before the notes. With `VICTORY_ABSENT_MS=told`
/// this and [`title_memory_remapped`] are the only ways a block noted
/// uncommitted is asked about again.
pub fn title_memory_committed(at: usize, len: usize) {
    // WP-M10 (body phase): under vk, `vk_arenas::on_committed(at, len)` goes here.
    // (Done: the branch below. The marker stays: the gate compares watch.rs's tail with its base.)
    #[cfg(feature = "vk")]
    if crate::vk_arenas::active() {
        crate::vk_arenas::on_committed(at, len);
    }
    crate::hints::committed(at, len);
    lock_site!(TITLE);
    if len == 0 || absent_mode() == 0 {
        return;
    }
    #[cfg(feature = "diagnostics")]
    let _site = titlemeter::enter(titlemeter::COMMITTED);
    let mut g = guards();
    if g.verified.is_empty() {
        return;
    }
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    let noted: Vec<usize> = g
        .verified
        .range(first..last)
        .map(|(&block, _)| block)
        .collect();
    for block in noted {
        g.verified.remove(&block);
        forget_hole(&mut g, block);
    }
}

/// The runtime mapped or unmapped title memory `[at, at + len)`: what it
/// shows is new and read-write, so it is no longer guarded (nor known
/// unmapped).
pub fn title_memory_remapped(at: usize, len: usize) {
    if crate::page_cache::on() {
        crate::page_cache::forget(at, len);
    }
    crate::known_writes::note(at, len, crate::known_writes::Kind::Remap);
    // R1 (`crate::r1dirty`): what the whole range shows is new, written or
    // not (the title maps streamed pages into its tiled heap): looked at by
    // every copy in R1 there.
    crate::r1dirty::remapped(at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    lock_site!(TITLE);
    #[cfg(feature = "diagnostics")]
    let _site = titlemeter::enter(titlemeter::REMAPPED);
    // What the write watch refused there may be watched memory now; cold
    // guards there are gone with what they guarded.
    notwatched::changed(at, len);
    cold::changed(at, len);
    // Lazy copy-back (R6): owned pages there come back first. On an unmap
    // the view still shows them (the runtime tells us before it unmaps)
    // and holds its own lock, so they are written through the view, not
    // through the runtime's other mapping.
    if crate::owner::on() && crate::owner::owned_in(at, len) {
        RAW_WRITE.with(|r| r.set(true));
        crate::owner::release(at, len, crate::owner::Release::Remap);
        RAW_WRITE.with(|r| r.set(false));
    }
    // Textures there must ask again whether their memory is all there.
    crate::texture_present::remapped(at, len);
    #[cfg(feature = "diagnostics")]
    crate::write_sites::remapped(at, len);
    #[cfg(feature = "diagnostics")]
    crate::readback_probe::remapped(at, len);
    // Stored pages followed there end (`VICTORY_BACK_READS`): counted only.
    #[cfg(feature = "diagnostics")]
    crate::backreads::remapped(at, len);
    // Texture read-backs into it (`VICTORY_TEXTURE_BACK`) no longer land there.
    crate::texback::remapped(at, len);
    // A placed texture there arrives, goes or changes with no descriptor
    // written.
    crate::descriptor::host::remapped(at, len);
    // `VICTORY_RECORD_TEXTURES`: entries there left null are made again.
    crate::record_textures::remapped(at as u64, len as u64);
    // `VICTORY_VK_HW_RT`: evict acceleration structures keyed in unmapped/remapped memory.
    crate::vkrt::title_memory_freed(at as u64, len as u64);
    // The views the runtime told us of there are no longer what it shows.
    crate::inplace::views_gone(at, len);
    // And nothing stays in place over it.
    crate::inplace::title_memory_freeing(at, len);
    if aliases_on() {
        shown().forget(at, len);
    }
    let mut g = guards();
    let range = at / BLOCK..at.saturating_add(len).div_ceil(BLOCK);
    let absent: Vec<usize> = g.absent.range(range.clone()).copied().collect();
    for block in absent {
        g.absent.remove(&block);
        g.verified.remove(&block);
        forget_hole(&mut g, block);
        unclean(&mut g, block, opened::REMAP_ABSENT);
    }
    let blocks: Vec<usize> = g.protected.range(range.clone()).copied().collect();
    for block in blocks {
        if port_guard() {
            let _claim = Claims::of([block]);
            ARMED.clear(block);
        }
        g.protected.remove(&block);
        g.clean.remove(&block);
        unclean(&mut g, block, opened::REMAP);
    }
    // What the range shows is new: what wrote the old is forgotten.
    let written: Vec<usize> = g.written_open.range(range).copied().collect();
    for block in written {
        g.written_open.remove(&block);
    }
    if view_known() {
        // The runtime calls this for two things only (`xmem`: `map` and
        // `unmap`): a range it has just mapped a section's pages into,
        // and a view it is about to make a placeholder again. Either way
        // what stands there is view memory or a hole in it, which is what
        // `is_view` would answer for a range that begins there; and the
        // write watch's asking can only fail there. The title remaps some
        // 83 times a frame, and each time the blocks were forgotten, so
        // that the next asking about each range went to the kernel twice
        // (run 235: 266 to 565 failed askings a frame with the blocks
        // remembered from their guards alone, no fewer than without).
        g.viewed
            .extend(at / BLOCK..at.saturating_add(len).div_ceil(BLOCK));
        return;
    }
    // What the range shows is new: no longer known to be a view.
    let viewed: Vec<usize> = g
        .viewed
        .range(at / BLOCK..at.saturating_add(len).div_ceil(BLOCK))
        .copied()
        .collect();
    for block in viewed {
        g.viewed.remove(&block);
    }
}

/// The handler that takes writes to guarded blocks: opens the block and
/// notes it written. Also called by `crate::safe_copy`'s handler for a
/// write fault in our own copy routine.
///
/// # Safety
/// `info` is the exception being dispatched.
pub(crate) unsafe extern "system" fn on_write(
    info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS,
) -> i32 {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
    };
    // SAFETY: the system passes the exception being dispatched.
    let r = unsafe { &*(*info).ExceptionRecord };
    const WRITE: usize = 1;
    // Lazy copy-back (R1): a read or write of a page whose current bytes
    // are on the card (at any address that shows it) fetches them, then
    // the access is made again.
    if r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS
        && r.NumberParameters >= 2
        && crate::owner::on()
        && crate::owner::on_fault(r.ExceptionInformation[1])
    {
        #[cfg(feature = "diagnostics")]
        crate::hints::fetched(
            r.ExceptionInformation[1] / PAGE * PAGE,
            PAGE,
            r.ExceptionInformation[0] == WRITE,
            false,
        );
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
        || r.NumberParameters < 2
        || r.ExceptionInformation[0] != WRITE
    {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let at = r.ExceptionInformation[1];
    // A guarded cold chunk of write-watched memory (`VICTORY_COLD_GUARD`):
    // opened; the write, made again, sets its watch bit.
    if cold::on_fault(at) {
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    // A write-site sample's read-only page (diagnostics).
    #[cfg(feature = "diagnostics")]
    // SAFETY: the exception being dispatched.
    if unsafe { crate::write_sites::sampled_fault(info, at) } {
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    #[cfg(feature = "diagnostics")]
    let fault_began = std::time::Instant::now();
    #[cfg(feature = "diagnostics")]
    let mut _site = titlemeter::enter(titlemeter::FAULT_FAST);
    // With the guard port (`VICTORY_PORT_GUARD`, [`port_guard`]): under the block's claim, not the lock.
    if port_guard() {
        let (fast, _waited) = fast_open(at);
        match fast {
            Fast::Opened => {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GuardFaults, 1);
                    // SAFETY: the exception being dispatched.
                    unsafe { crate::write_sites::guard_fault(info, at, BLOCK) };
                    fault_waits::fast(_waited);
                    fault_waits::handled(fault_began.elapsed().as_nanos() as u64);
                }
                crate::framelog::add(crate::framelog::T::GuardFaults, 1);
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            Fast::Retry => return EXCEPTION_CONTINUE_EXECUTION,
            Fast::Slow => {}
        }
    }
    #[cfg(feature = "diagnostics")]
    if let Some(site) = _site.as_mut() {
        site.retag(titlemeter::FAULT_SLOW);
    }
    // Held across both checks: another thread may have opened the block
    // since this one faulted, and a copy may have guarded it again since
    // (then it is ours again, not read-only for some other reason).
    #[cfg(feature = "diagnostics")]
    let waited_before = lock_waits()[0];
    let mut g = guards();
    #[cfg(feature = "diagnostics")]
    fault_waits::waited(lock_waits()[0] - waited_before);
    if open(&mut g, at, at + 1, opened::FAULT) != 0 {
        drop(g);
        #[cfg(feature = "diagnostics")]
        {
            crate::copystat::add(crate::copystat::C::GuardFaults, 1);
            // SAFETY: the exception being dispatched.
            unsafe { crate::write_sites::guard_fault(info, at, BLOCK) };
        }
        crate::framelog::add(crate::framelog::T::GuardFaults, 1);
        #[cfg(feature = "diagnostics")]
        fault_waits::handled(fault_began.elapsed().as_nanos() as u64);
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if writable(at) {
        EXCEPTION_CONTINUE_EXECUTION
    } else {
        EXCEPTION_CONTINUE_SEARCH
    }
}

/// [`on_write`], its time and the guard faults it took counted by the
/// protection of the title's reservation (`crate::writeback::faulted`).
///
/// # Safety
/// As [`on_write`].
unsafe extern "system" fn on_write_timed(
    info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS,
) -> i32 {
    use windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_CONTINUE_EXECUTION;
    // The census's count of every write to mixed pages (diagnostics): its
    // single steps and its own read-only pages, ahead of the guards.
    #[cfg(all(windows, feature = "diagnostics"))]
    // SAFETY: the exception being dispatched.
    if let Some(r) = unsafe { crate::poolcensus::rearm::before(info) } {
        return r;
    }
    let began = std::time::Instant::now();
    // SAFETY: the caller's.
    let r = unsafe { on_write(info) };
    if r == EXCEPTION_CONTINUE_EXECUTION {
        // SAFETY: the exception being dispatched.
        let rec = unsafe { &*(*info).ExceptionRecord };
        if rec.NumberParameters >= 2 {
            crate::writeback::faulted(
                rec.ExceptionInformation[1],
                began.elapsed().as_nanos() as u64,
            );
            // Stage 3's class hooks' coverage check (kept-guarded blocks).
            if crate::classhooks::active() {
                // SAFETY: the exception being dispatched.
                let rip = unsafe { (*(*info).ContextRecord).Rip } as usize;
                crate::classhooks::faulted(rec.ExceptionInformation[1], rip);
            }
            // SAFETY: the exception being dispatched.
            #[cfg(all(windows, feature = "diagnostics"))]
            crate::poolcensus::fault(rec.ExceptionInformation[1], unsafe {
                &*(*info).ContextRecord
            });
            #[cfg(all(windows, feature = "diagnostics"))]
            if rec.ExceptionInformation[0] == 1 {
                // SAFETY: the exception being dispatched.
                crate::poolcensus::rearm::after(rec.ExceptionInformation[1], unsafe {
                    &mut *(*info).ContextRecord
                });
            }
        }
    }
    r
}

/// Registers the handler that takes writes to guarded blocks ([`on_write`]),
/// once, ahead of the crash reporter's.
pub(crate) fn install() {
    use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler;
    // VICTORY_BACKEND=vk: xmem's handler routes faults to the vk memory
    // engine (S6, WP-M7); two handlers must not both see them. D3D12: unchanged.
    if crate::backend::selected() == crate::backend::Backend::Vk {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    #[cfg(feature = "diagnostics")]
    crate::write_sites::init();
    // The switch is read here, not first in the handler (`unclean` clears
    // bits whatever it says, but `open`'s callers may ask it): reading the
    // environment allocates.
    light_kept();
    port_guard();
    // SAFETY: the handler only touches our guard state and protections.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_write_timed));
    });
}

/// Whether `at` is committed read-write memory now.
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    crate::vram_home::asked(at, crate::vram_home::Ask::Query);
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

/// Tests that stand or end the journal's asking, or read the light
/// refresh's counts, take turns (`memo_tests`, `tests`' light tests): an
/// asking one test stands is ended by another's.
#[cfg(test)]
pub(crate) fn journal_turn() -> std::sync::MutexGuard<'static, ()> {
    static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());
    TURN.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod memo_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// [`super::guard`]'s pages, as these tests look at them.
    fn guard(start: usize, end: usize) -> Option<Vec<usize>> {
        super::guard(start, end).map(|g| g.written)
    }
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    #[test]
    fn serial_written_pages_are_reported_to_every_asker() {
        let _turn = super::journal_turn();
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        let (start, end) = (p, p + 4 * PAGE);
        // Memory another test freed here may have left pages in the
        // journal (it keeps them; saying a page was written when it was
        // not only costs a copy): what it says now is set aside.
        let (_, before) = writes(start, end, false).expect("watched");
        let new = |v: Vec<(usize, u64)>| -> Vec<(usize, u64)> {
            v.into_iter().filter(|w| !before.contains(w)).collect()
        };
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE + 8) as *mut u8).write(1) };
        let (now, after) = writes(start, end, false).expect("watched");
        assert_eq!(new(after), [(p / PAGE + 1, now)]);
        // Another asker after the kernel's bit was cleared still sees it.
        let (later, again) = writes(p + PAGE, p + 2 * PAGE, false).expect("watched");
        assert!(later > now);
        assert_eq!(new(again), [(p / PAGE + 1, now)]);
        let mut plain = vec![0u8; PAGE];
        assert!(
            writes(
                plain.as_mut_ptr() as usize,
                plain.as_ptr() as usize + PAGE,
                true
            )
            .is_none()
        );
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// `VICTORY_CLWB_DIRTY`: blocks of cached garlic (0x2004) are made
    /// clean with no guard but one in 16; a write is seen only once the
    /// title writes it back (or, in a verify block, by its fault); switched
    /// off, every block left unguarded is taken as written.
    #[test]
    fn serial_cached_garlic_is_written_when_the_title_writes_it_back() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFileEx,
        };
        const N: usize = 32;
        // SAFETY: a pagefile section of N blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (N * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            // Under the write-backs' table's span (2^37), as the title's
            // memory is.
            (1..64usize)
                .map(|i| {
                    MapViewOfFileEx(
                        section,
                        FILE_MAP_WRITE,
                        0,
                        0,
                        N * BLOCK,
                        (i << 31) as *const _,
                    )
                    .Value as usize
                })
                .find(|&v| v != 0)
                .unwrap_or(0)
        };
        assert_ne!(view, 0);
        assert!(view + N * BLOCK < 1 << 37);
        let end = view + N * BLOCK;
        crate::writeback::reservation(view, N * BLOCK, 0x2004);
        crate::writeback::TEST_DIRTY.store(true, Relaxed);
        // Off again whatever happens: later tests must not run with it.
        struct Off;
        impl Drop for Off {
            fn drop(&mut self) {
                crate::writeback::TEST_DIRTY.store(false, std::sync::atomic::Ordering::Relaxed);
            }
        }
        let _off = Off;
        let written = |g: Option<Vec<usize>>| g.unwrap_or_default();
        // The first asking takes every block, and leaves them clean.
        assert!(!written(guard(view, end)).is_empty());
        assert!(written(guard(view, end)).is_empty());
        let block = |i: usize| view / BLOCK + i;
        let plain = (0..N).find(|&i| block(i) % 16 != 0).unwrap();
        let verify = (0..N).find(|&i| block(i) % 16 == 0).unwrap();
        let at = |i: usize| view + i * BLOCK + 256;
        // A write to a block left to the write-backs takes no fault, and is
        // not seen until it is written back.
        // SAFETY: inside our view.
        unsafe { (at(plain) as *mut u8).write_volatile(7) };
        assert!(written(guard(view, end)).is_empty());
        crate::writeback::note(at(plain), 64);
        assert_eq!(
            written(guard(view, end)),
            (block(plain) * BLOCK / PAGE..(block(plain) + 1) * BLOCK / PAGE).collect::<Vec<_>>()
        );
        // A verify block stays guarded: its write faults and is seen.
        // SAFETY: inside our view.
        unsafe { (at(verify) as *mut u8).write_volatile(9) };
        assert_eq!(
            written(guard(view, end)),
            (block(verify) * BLOCK / PAGE..(block(verify) + 1) * BLOCK / PAGE).collect::<Vec<_>>()
        );
        // Switched off: every block left unguarded is taken as written.
        crate::writeback::TEST_DIRTY.store(false, Relaxed);
        let all = written(guard(view, end));
        assert!(all.contains(&(block(plain) * BLOCK / PAGE)));
        assert!(!all.contains(&(block(verify) * BLOCK / PAGE)));
        assert!(written(guard(view, end)).is_empty());
        // SAFETY: our view.
        unsafe {
            windows_sys::Win32::System::Memory::UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                },
            )
        };
        title_memory_remapped(view, N * BLOCK);
    }

    /// `VICTORY_GUARD_RUN_OPEN`: a write to a guarded block of 0x8404
    /// memory opens the armed blocks after it too (up to 4), and they all
    /// count as written; cached garlic opens its block alone.
    #[test]
    fn serial_a_fault_opens_the_guarded_run_after_it() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        const N: usize = 16;
        // SAFETY: a pagefile section of N blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (N * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, N * BLOCK).Value as usize
        };
        assert_ne!(view, 0);
        let end = view + N * BLOCK;
        // The first half WC execute-read, the second cached garlic.
        crate::writeback::reservation(view, 8 * BLOCK, 0x8404);
        crate::writeback::reservation(view + 8 * BLOCK, 8 * BLOCK, 0x2004);
        TEST_RUN_OPEN.store(true, Relaxed);
        struct Off;
        impl Drop for Off {
            fn drop(&mut self) {
                TEST_RUN_OPEN.store(false, std::sync::atomic::Ordering::Relaxed);
            }
        }
        let _off = Off;
        assert!(guard(view, end).is_some());
        assert_eq!(guard(view, end), Some(vec![]));
        let page = view / PAGE;
        // SAFETY: inside our view.
        unsafe { ((view + BLOCK + 8) as *mut u8).write_volatile(1) };
        // Blocks 2-5 were opened with block 1: written to with no fault.
        for i in 2..=5 {
            assert!(writable(view + i * BLOCK), "block {i}");
        }
        assert!(!writable(view + 6 * BLOCK));
        // SAFETY: inside our view.
        unsafe { ((view + 9 * BLOCK) as *mut u8).write_volatile(1) };
        assert!(!writable(view + 10 * BLOCK));
        assert_eq!(
            guard(view, end),
            Some(vec![
                page + 1,
                page + 2,
                page + 3,
                page + 4,
                page + 5,
                page + 9
            ])
        );
        TEST_RUN_OPEN.store(false, Relaxed);
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                },
            )
        };
        title_memory_remapped(view, N * BLOCK);
    }

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as written.
    #[test]
    fn serial_kernel_reads_into_guarded_blocks_after_opening() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK).Value as usize
        };
        assert_ne!(view, 0);
        assert!(guard(view, view + 2 * BLOCK).is_some()); // now read-only
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        // `ReadFile` inside: the kernel writes the view.
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our view, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(
            !read(&mut file),
            "the kernel does not fault into our handler"
        );
        let _writing = writing(view + 100, 13);
        assert!(read(&mut file));
        // SAFETY: the bytes just read.
        let landed = unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) };
        assert_eq!(landed, b"from the disk");
        assert_eq!(
            guard(view, view + 2 * BLOCK),
            Some((view / PAGE..view / PAGE + 1).collect())
        );
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                },
            )
        };
        title_memory_remapped(view, 2 * BLOCK);
    }

    #[test]
    fn serial_writes_in_partly_committed_view_blocks_are_reported() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            SEC_RESERVE, UnmapViewOfFile,
        };

        const SIZE: usize = 3 * BLOCK;
        struct View(MEMORY_MAPPED_VIEW_ADDRESS);
        impl Drop for View {
            fn drop(&mut self) {
                title_memory_remapped(self.0.Value as usize, SIZE);
                // SAFETY: our view is still mapped.
                unsafe { UnmapViewOfFile(self.0) };
            }
        }
        // SAFETY: a new reserved pagefile section. The view holds its own
        // reference after we close the handle, including on assertion failure.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_RESERVE,
                0,
                SIZE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
            CloseHandle(section);
            assert!(!view.Value.is_null());
            View(view)
        };
        let start = view.0.Value as usize;
        let commit = |at: usize, len| {
            // SAFETY: these pages belong to our reserved view.
            let committed = unsafe { VirtualAlloc(at as _, len, MEM_COMMIT, PAGE_READWRITE) };
            assert_eq!(committed as usize, at);
        };
        let early = start + BLOCK + 3 * KERNEL_PAGE;
        let late = start + 2 * BLOCK + 3 * KERNEL_PAGE;
        commit(start, BLOCK);
        commit(early, KERNEL_PAGE);
        let refresh = || guard(start, start + SIZE).unwrap();
        assert_eq!(refresh(), [start / PAGE, early / PAGE, late / PAGE]);
        // The last block is still entirely reserved.
        assert!(!refresh().contains(&(late / PAGE)));

        commit(late, KERNEL_PAGE); // Ordinary commit, without a runtime mapping notification.
        for at in [early, late] {
            assert!(writable(at));
            // SAFETY: each address is inside its committed read-write page.
            unsafe { (at as *mut u8).write_volatile(1) };
        }
        assert_eq!(refresh(), [early / PAGE, late / PAGE]);
    }

    /// A range of view memory whose first block is not mapped is a view
    /// all the same: its blocks are reported once, then the ones written
    /// or mapped since.
    #[test]
    fn serial_a_range_that_begins_in_an_unmapped_block_is_guarded() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of three; the middle block is mapped first.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (3 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        // Nothing mapped at all: a view with every block absent.
        assert!(is_view(p, p + 3 * BLOCK));
        let middle = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        // The range begins in the placeholder, its middle block is a view.
        assert!(is_view(p, p + 3 * BLOCK));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(
            guard(p, p + 3 * BLOCK),
            Some(Vec::new()),
            "nothing written since"
        );
        // SAFETY: inside the mapped middle block.
        unsafe { ((p + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        let first = map(0);
        title_memory_remapped(p, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(0).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // Memory of ours that is no view stays none.
        let mut local = [0u8; 16];
        let at = local.as_mut_ptr() as usize;
        assert!(!is_view(at, at + local.len()));
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), middle, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(p, 3 * BLOCK);
    }

    /// Physical pages shown at two addresses (the title's pool view and the
    /// GPU heap's mapping of the same pages): a copy guards the heap's
    /// address, the title writes through the pool's. Each such write is
    /// reported at the copy's next asking, also through a pool view mapped
    /// after the guarding, and so is a write through a view of the
    /// runtime's own (DirectStorage destinations). The boot movie's planes
    /// were written that way and their host copies kept old frames.
    #[test]
    fn serial_a_write_through_another_view_of_the_pages_is_seen() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            UnmapViewOfFile,
        };
        // More blocks than `SMALL`: the pool's view is indexed whole, the
        // heap's views (one block each, as the GPU maps them) by block.
        const BLOCKS: usize = SMALL + 4;
        const SIZE: usize = BLOCKS * BLOCK;
        // SAFETY: a new committed pagefile section of two blocks.
        let section = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                SIZE as u32,
                std::ptr::null(),
            )
        };
        assert!(!section.is_null());
        // Views of the whole section, told to the guards as the runtime does:
        // whole (the pool's) or block by block (the heap's).
        let map = |by_block: bool| {
            // SAFETY: our section; the view is unmapped below.
            let view = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE) };
            let at = view.Value as usize;
            assert_ne!(at, 0);
            title_memory_remapped(at, SIZE);
            if by_block {
                for k in 0..BLOCKS {
                    let (a, o) = (at + k * BLOCK, (k * BLOCK) as u64);
                    crate::inplace::title_memory_view(a, BLOCK, section as usize, o);
                }
            } else {
                crate::inplace::title_memory_view(at, SIZE, section as usize, 0);
            }
            at
        };
        let unmap = |at: usize| {
            title_memory_remapped(at, SIZE);
            // SAFETY: a view mapped above.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: at as *mut _,
                })
            };
        };
        let pages = |at: usize, block: usize| -> Vec<usize> {
            ((at + block * BLOCK) / PAGE..(at + (block + 1) * BLOCK) / PAGE).collect()
        };
        let heap = map(true);
        let pool = map(false);
        let all: Vec<usize> = (0..BLOCKS).flat_map(|b| pages(heap, b)).collect();
        assert_eq!(guard(heap, heap + SIZE), Some(all));
        assert_eq!(guard(heap, heap + SIZE), Some(Vec::new()));
        // SAFETY: inside the pool view (guarded, so this faults once into
        // the handler, which gives write access back).
        unsafe { ((pool + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert_eq!(guard(heap, heap + SIZE), Some(pages(heap, 1)));
        assert_eq!(guard(heap, heap + SIZE), Some(Vec::new()));
        // SAFETY: as above; the pool's block is guarded again.
        unsafe { ((pool + BLOCK + 16) as *mut u8).write_volatile(2) };
        assert_eq!(guard(heap, heap + SIZE), Some(pages(heap, 1)));
        // SAFETY: the heap's address shows the pool's write.
        assert_eq!(
            unsafe { ((heap + BLOCK + 16) as *const u8).read_volatile() },
            2
        );

        // The pool view is mapped again elsewhere while the heap is
        // guarded: the new view is guarded at once.
        unmap(pool);
        let pool = map(false);
        // SAFETY: inside the new pool view.
        unsafe { ((pool + 8) as *mut u8).write_volatile(3) };
        assert_eq!(guard(heap, heap + SIZE), Some(pages(heap, 0)));
        assert_eq!(guard(heap, heap + SIZE), Some(Vec::new()));

        // Written through a view no title address is (the runtime's).
        title_pages_written(section as usize, BLOCK as u64 + 4, 4);
        assert_eq!(guard(heap, heap + SIZE), Some(pages(heap, 1)));

        // A kernel write into the pool view under way (a file read): a copy
        // of the heap's address that asks meanwhile does not guard the
        // pool's block again (the kernel's write would fail), and the
        // block counts as written once the write is done.
        let kernel = writing(pool + 8, 4);
        assert!(writable(pool + 8));
        assert_eq!(guard(heap, heap + SIZE), Some(pages(heap, 0)));
        assert!(writable(pool + 8), "guarded again under the kernel's write");
        drop(kernel);
        assert_eq!(guard(heap, heap + SIZE), Some(pages(heap, 0)));
        assert!(!writable(pool + 8), "guarded again once the write is done");
        assert_eq!(guard(heap, heap + SIZE), Some(Vec::new()));

        // Forgotten with the views: nothing is left to look up.
        unmap(pool);
        unmap(heap);
        let s = shown();
        assert!(!s.small.keys().any(|&(at, _)| at == section as usize));
        assert!(!s.big.contains_key(&(section as usize)));
        drop(s);
        // SAFETY: our handle; the views are gone.
        unsafe { CloseHandle(section) };
    }

    /// Blocks of a placeholder between views are reported once, then not
    /// again (they cannot be guarded) until the runtime maps them.
    #[test]
    fn serial_unmapped_blocks_are_reported_once_until_mapped() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of two; block 0 shows the section's first block, as the
        // runtime maps physical pages.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let first = map(0);
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(
            guard(p, p + 3 * BLOCK),
            Some(Vec::new()),
            "nothing written since"
        );
        let second = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), second, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(p, 3 * BLOCK);
    }

    /// A pagefile section mapped twice: two views of the same physical
    /// pages, the second left for the test; the section handle, the two
    /// addresses.
    pub(super) fn two_views(bytes: usize) -> (usize, usize, usize) {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile,
        };
        // SAFETY: a fresh pagefile section, mapped twice; the views keep
        // the section alive and the handle is closed by the caller.
        unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                bytes as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let one = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            let two = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            assert_ne!(one, 0);
            assert_ne!(two, 0);
            crate::inplace::title_memory_view(one, bytes, section as usize, 0);
            crate::inplace::title_memory_view(two, bytes, section as usize, 0);
            (section as usize, one, two)
        }
    }

    /// The section of [`two_views`] is closed and its views unmapped; the
    /// guard is told they are gone first.
    pub(super) fn drop_views(section: usize, views: &[usize], bytes: usize) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        for &view in views {
            title_memory_remapped(view, bytes);
            // SAFETY: a view of the section mapped by `two_views`.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                })
            };
        }
        // SAFETY: the section's last reference.
        unsafe { CloseHandle(section as *mut std::ffi::c_void) };
    }

    /// The title wrote the pages of a guarded texture through another view
    /// of them: the fault at that view is the guard's to see, and the
    /// guarded view's next check reports the pages written.
    #[test]
    fn serial_a_write_through_another_view_is_reported_at_the_guarded_one() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        // The first check takes it in (and every view of its pages).
        assert_eq!(
            guard(guarded, guarded + SIZE),
            Some(vec![pages(0), pages(1)])
        );
        assert_eq!(
            guard(guarded, guarded + SIZE),
            Some(Vec::new()),
            "nothing written yet"
        );
        // Writing through the other view faults into the handler, which
        // opens that view and the guarded one: the next check sees it.
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((other + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A view of guarded pages is mapped anew. In the fork's 8dd30ab the
    /// guarded view checked its pages again; here the new view is guarded as
    /// it is mapped (inside the runtime's mapping call, before any thread
    /// can write through it), so the guarded view stays clean, and a write
    /// through the new view is reported there.
    #[test]
    fn serial_a_view_mapped_beside_a_guarded_one_is_guarded_at_once() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(
            guard(guarded, guarded + SIZE),
            Some(vec![pages(0), pages(1)])
        );
        assert_eq!(
            guard(guarded, guarded + SIZE),
            Some(Vec::new()),
            "nothing written yet"
        );
        title_memory_remapped(other, SIZE);
        crate::inplace::title_memory_view(other, SIZE, section, 0);
        assert!(
            !writable(other + 8),
            "the new view is guarded as it is mapped"
        );
        assert_eq!(
            guard(guarded, guarded + SIZE),
            Some(Vec::new()),
            "the pages did not change"
        );
        // SAFETY: the new view, read-write once the handler has opened it.
        unsafe { ((other + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// Another view of the pages cannot be made read-only (upstream
    /// #2455's case, `VirtualProtect` failing there; not a write under
    /// way, which `Writing`'s drop covers): a write through it would not be
    /// seen, so the checked view is not noted clean, and its pages are
    /// reported again at each check until the other view can be guarded.
    #[test]
    fn serial_a_view_that_cannot_be_guarded_leaves_its_pages_not_clean() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        REFUSE.with(|r| r.borrow_mut().insert((other + BLOCK) / BLOCK));
        assert_eq!(
            guard(guarded, guarded + SIZE),
            Some(vec![pages(0), pages(1)])
        );
        assert!(writable(other + BLOCK + 8), "the other view stays open");
        // A write through it faults nowhere; the check still takes the block.
        // SAFETY: the second view, read-write.
        unsafe { ((other + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(
            guard(guarded, guarded + SIZE),
            Some(vec![pages(1)]),
            "block 1 is not noted clean while another view of it is open"
        );
        // The other view can be guarded now: block 1 is taken once more and
        // then clean.
        REFUSE.with(|r| r.borrow_mut().clear());
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert!(!writable(other + BLOCK + 8), "guarded now");
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// [`protect_alias_runs`]: adjacent blocks go read-only in one call; a
    /// refused block breaks the run and comes back failed; the others are
    /// guarded and noted so.
    #[test]
    fn serial_alias_runs_guard_adjacent_blocks_and_report_each() {
        const SIZE: usize = 4 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let b = other / BLOCK;
        REFUSE.with(|r| r.borrow_mut().insert(b + 1));
        let got = {
            let mut g = guards();
            protect_alias_runs(&mut g, &[b, b + 1, b + 2, b + 3])
        };
        REFUSE.with(|r| r.borrow_mut().clear());
        assert_eq!(
            got,
            vec![
                AliasGuard::Guarded,
                AliasGuard::Failed,
                AliasGuard::Guarded,
                AliasGuard::Guarded
            ]
        );
        assert!(!writable(other + 8));
        assert!(writable(other + BLOCK + 8), "the refused block stays open");
        assert!(!writable(other + 2 * BLOCK + 8));
        assert!(!writable(other + 3 * BLOCK + 8));
        {
            let g = guards();
            assert!(g.protected.contains(&b) && g.protected.contains(&(b + 3)));
            assert!(!g.protected.contains(&(b + 1)));
        }
        let again = {
            let mut g = guards();
            protect_alias_runs(&mut g, &[b, b + 2])
        };
        assert_eq!(again, vec![AliasGuard::Already, AliasGuard::Already]);
        drop_views(section, &[guarded, other], SIZE);
    }

    /// The same when the other view is mapped anew and cannot be guarded
    /// as it is mapped.
    #[test]
    fn serial_a_view_mapped_that_cannot_be_guarded_leaves_its_pages_not_clean() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(
            guard(guarded, guarded + SIZE),
            Some(vec![pages(0), pages(1)])
        );
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        title_memory_remapped(other, SIZE);
        // Mapped anew: read-write, as a fresh view is.
        {
            use windows_sys::Win32::System::Memory::PAGE_READWRITE;
            let mut old = 0;
            // SAFETY: the test's own view.
            assert!(unsafe { vp(other as *const _, SIZE, PAGE_READWRITE, &mut old) } != 0);
        }
        REFUSE.with(|r| r.borrow_mut().insert(other / BLOCK));
        crate::inplace::title_memory_view(other, SIZE, section, 0);
        assert!(writable(other + 8), "block 0 of the new view stays open");
        assert!(!writable(other + BLOCK + 8), "block 1 is guarded");
        // Block 0 is reported (and, refused again, not noted clean).
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0)]));
        REFUSE.with(|r| r.borrow_mut().clear());
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A write of the runtime's own, told at one view of the pages
    /// (`writing`): the other views' next checks report the pages written.
    #[test]
    fn serial_a_write_told_at_one_view_is_reported_at_the_others() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(
            guard(guarded, guarded + SIZE),
            Some(vec![pages(0), pages(1)])
        );
        assert_eq!(
            guard(guarded, guarded + SIZE),
            Some(Vec::new()),
            "nothing written yet"
        );
        drop(writing(other + BLOCK, BLOCK));
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        // Half a page and the next: both blocks, not just the first's.
        drop(writing(other + BLOCK / 2, BLOCK));
        assert_eq!(
            guard(guarded, guarded + SIZE),
            Some(vec![pages(0), pages(1)])
        );
        drop_views(section, &[guarded, other], SIZE);
    }

    /// Both views of the pages are checked, each for a copy of its own
    /// (the title shows one physical page at several addresses, and each
    /// address has its host copy): a write through either is reported at
    /// both, whichever is checked first. Guarding the pages for the first
    /// view's check must not note the second view clean, or its copy would
    /// keep the bytes from before the write.
    #[test]
    fn serial_a_write_is_reported_at_every_checked_view() {
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages = |view: usize, block: usize| (view + block * BLOCK) / PAGE;
        assert_eq!(
            guard(one, one + SIZE),
            Some(vec![pages(one, 0), pages(one, 1)])
        );
        assert_eq!(
            guard(two, two + SIZE),
            Some(vec![pages(two, 0), pages(two, 1)]),
            "the second view's first check"
        );
        assert_eq!(
            guard(one, one + SIZE),
            Some(Vec::new()),
            "nothing written yet"
        );
        assert_eq!(
            guard(two, two + SIZE),
            Some(Vec::new()),
            "nothing written yet"
        );
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((two + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 1)]));
        assert_eq!(
            guard(two, two + SIZE),
            Some(vec![pages(two, 1)]),
            "written through this view, checked second"
        );
        // SAFETY: the first view, as above.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0)]));
        assert_eq!(
            guard(one, one + SIZE),
            Some(vec![pages(one, 0)]),
            "written through this view, checked second"
        );
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()));
        drop_views(section, &[one, two], SIZE);
    }

    /// A page shown in more than `MANY_VIEWS` views is guarded at each by
    /// itself: the others stay writable, and nothing looks through them all.
    #[test]
    fn serial_a_page_of_many_views_is_guarded_one_view_at_a_time() {
        let (section, one, two) = two_views(BLOCK);
        let filler = one + (1 << 45);
        for n in 0..MANY_VIEWS {
            crate::inplace::title_memory_view(filler + n * BLOCK, BLOCK, section, 0);
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        assert!(writable(two), "another view of it is left alone");
        // SAFETY: the guarded view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        title_memory_remapped(filler, MANY_VIEWS * BLOCK);
        drop_views(section, &[one, two], BLOCK);
    }

    /// A write or mapping that runs past the end of the address space (a
    /// title's `fread` with a huge count) covers up to the end; the sum used
    /// to overflow. Up there no test has guarded blocks.
    #[test]
    fn serial_ranges_past_the_address_space_end_do_not_overflow() {
        let top = usize::MAX - 16;
        drop(writing(top, PAGE));
        title_memory_remapped(top, usize::MAX);
    }

    /// Threads write guarded blocks while other askings guard blocks of
    /// the same view again and again (with the guard port, [`port_guard`], the
    /// faults take the blocks' claims, not the guards' lock): no fault goes
    /// unhandled, and each write is reported by the first asking after it.
    #[test]
    fn serial_writes_racing_the_guards_are_reported_by_the_next_asking() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        const BLOCKS: usize = 16;
        const HALF: usize = BLOCKS / 2;
        // SAFETY: a pagefile section, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (BLOCKS * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, BLOCKS * BLOCK).Value as usize
        };
        assert_ne!(view, 0);
        assert!(guard(view, view + BLOCKS * BLOCK).is_some());
        let stop = Arc::new(AtomicBool::new(false));
        // The second half: written all the time by three threads, and
        // asked about and guarded again all the time by a fourth.
        let mut busy: Vec<std::thread::JoinHandle<()>> = (0..3)
            .map(|t| {
                let stop = stop.clone();
                std::thread::spawn(move || {
                    let mut i = 0usize;
                    while !stop.load(Ordering::Relaxed) {
                        let at = view + (HALF + (i + t) % HALF) * BLOCK + t * 64;
                        // SAFETY: our view; a guard's fault is taken by the handler.
                        unsafe { (at as *mut u64).write_volatile(i as u64) };
                        i += 1;
                    }
                })
            })
            .collect();
        busy.push({
            let stop = stop.clone();
            std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    let _ = guard(view + HALF * BLOCK, view + BLOCKS * BLOCK);
                }
            })
        });
        // The first half: one write a round, by another thread, between
        // two askings.
        for round in 0..400usize {
            let _ = guard(view, view + HALF * BLOCK);
            let block = round % HALF;
            let at = view + block * BLOCK + 8 * (round % 7);
            std::thread::scope(|s| {
                s.spawn(|| {
                    // SAFETY: our view, guarded.
                    unsafe { (at as *mut u64).write_volatile(round as u64) };
                });
            });
            let written = guard(view, view + HALF * BLOCK).expect("view memory");
            assert!(
                written.contains(&((view + block * BLOCK) / PAGE)),
                "round {round}: block {block} was written and not reported: {written:?}"
            );
            // SAFETY: our view.
            assert_eq!(unsafe { (at as *const u64).read_volatile() }, round as u64);
        }
        stop.store(true, Ordering::Relaxed);
        for t in busy {
            t.join().unwrap();
        }
        // Nothing written since the last asking of the first half.
        assert_eq!(guard(view, view + HALF * BLOCK), Some(Vec::new()));
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                },
            )
        };
        title_memory_remapped(view, BLOCKS * BLOCK);
    }
}

#[cfg(test)]
mod mapping_tests {
    use super::{title_memory_reading, title_memory_remapping};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    /// A change of mapping waits for a read in place that is under way, and
    /// a read in place waits for a change of mapping.
    #[test]
    fn serial_reads_in_place_and_remappings_wait_for_each_other() {
        // A reader holds; the change does not begin until it lets go.
        let changed = Arc::new(AtomicBool::new(false));
        let reading = title_memory_reading();
        let (began, wait) = mpsc::channel();
        let change = {
            let changed = changed.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _changing = title_memory_remapping();
                changed.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(
            !changed.load(Ordering::SeqCst),
            "the mapping changed under a read in place"
        );
        drop(reading);
        change.join().unwrap();
        assert!(changed.load(Ordering::SeqCst));
        // A change holds; the read does not begin until it is done.
        let read = Arc::new(AtomicBool::new(false));
        let changing = title_memory_remapping();
        let (began, wait) = mpsc::channel();
        let reader = {
            let read = read.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _reading = title_memory_reading();
                read.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(
            !read.load(Ordering::SeqCst),
            "a read in place began during a change of mapping"
        );
        drop(changing);
        reader.join().unwrap();
        assert!(read.load(Ordering::SeqCst));
    }
}

/// Our copy-back written through another mapping (`write_back`): the copy
/// that wrote stays current, other copies of the memory see the page
/// written, and a title write to the block, before, between or after, is
/// never lost.
#[cfg(test)]
mod write_back_tests {
    use super::*;
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
        PAGE_READWRITE, UnmapViewOfFile,
    };

    /// Test views: (title address, bytes, our other mapping, whether the
    /// writer makes a title write to the block just after ours).
    static VIEWS: Mutex<Vec<(usize, usize, usize, bool)>> = Mutex::new(Vec::new());

    fn alias_writer(at: usize, data: &[u8]) -> bool {
        let found = VIEWS
            .lock()
            .unwrap()
            .iter()
            .copied()
            .find(|v| v.0 <= at && at + data.len() <= v.0 + v.1);
        let Some((view, _, alias, race)) = found else {
            return false;
        };
        // SAFETY: inside our test mapping of the same section.
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                (alias + at - view) as *mut u8,
                data.len(),
            );
        }
        if race {
            // The title writes the same block between our write and the
            // look at the guards: through its own address, so it faults.
            // SAFETY: inside the title view.
            unsafe { ((at & !(BLOCK - 1)) as *mut u8).add(8).write_volatile(0x5a) };
        }
        true
    }

    /// A section of two blocks shown twice: at the "title" view, and at our
    /// other mapping. Unmapped and forgotten on drop.
    struct Twice {
        view: usize,
        alias: usize,
    }

    impl Twice {
        fn new(race: bool) -> Twice {
            set_title_alias_writer(alias_writer);
            // SAFETY: a fresh pagefile section mapped twice; the views keep
            // it alive after the handle is closed.
            let (view, alias) = unsafe {
                let section = CreateFileMappingW(
                    -1isize as _,
                    std::ptr::null(),
                    PAGE_READWRITE,
                    0,
                    (2 * BLOCK) as u32,
                    std::ptr::null(),
                );
                assert!(!section.is_null());
                let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK).Value as usize;
                let alias = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK).Value as usize;
                CloseHandle(section);
                (view, alias)
            };
            assert!(view != 0 && alias != 0);
            VIEWS.lock().unwrap().push((view, 2 * BLOCK, alias, race));
            Twice { view, alias }
        }

        /// The journal's answer for the whole section, as a refresh asks it:
        /// (this asking, the asking that last found each page written).
        fn ask(&self) -> (u64, Vec<(usize, u64)>) {
            writes(self.view, self.view + 2 * BLOCK, true).expect("view memory")
        }
    }

    impl Drop for Twice {
        fn drop(&mut self) {
            VIEWS.lock().unwrap().retain(|v| v.0 != self.view);
            title_memory_remapped(self.view, 2 * BLOCK);
            // SAFETY: our two views.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: self.view as *mut _,
                });
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: self.alias as *mut _,
                });
            }
        }
    }

    /// Whether a copy that last copied `page` at `copied` is stale after
    /// the asking `answer`, as `Shadow::copy_stale` decides.
    fn stale(answer: &(u64, Vec<(usize, u64)>), page: usize, copied: u64) -> bool {
        let write = answer.1.iter().find(|w| w.0 == page).map_or(0, |w| w.1);
        copied == 0 || write > copied
    }

    #[test]
    fn serial_the_writing_copy_stays_current_and_others_see_the_page_written() {
        let t = Twice::new(false);
        let page = t.view / PAGE;
        // Both copies take the section; its blocks are guarded and clean.
        let first = t.ask();
        let (mut a, b) = (first.0, first.0);
        assert!(!stale(&t.ask(), page, a) && !stale(&t.ask(), page, b));
        // Copy A copies back what shaders wrote.
        let WriteBack::Clean(now, before) = write_back(t.view + 100, b"from the GPU") else {
            panic!("the guards were shut and nothing else wrote");
        };
        // SAFETY: the title view.
        let landed = unsafe { std::slice::from_raw_parts((t.view + 100) as *const u8, 12) };
        assert_eq!(landed, b"from the GPU");
        assert_eq!(before.len(), 1);
        assert!(current_after_write_back(a, before[0].1));
        a = now;
        // The guard stayed shut: our write opened nothing.
        assert!(guards().clean.contains(&(t.view / BLOCK)));
        let answer = t.ask();
        assert!(!stale(&answer, page, a), "the writing copy holds the bytes");
        assert!(
            stale(&answer, page, b),
            "another copy of the memory takes them"
        );
        // A title write after ours still faults and is found.
        // SAFETY: the title view.
        unsafe { ((t.view + 5000) as *mut u8).write_volatile(1) };
        let answer = t.ask();
        assert!(
            stale(&answer, page, a),
            "a title write after ours is not lost"
        );
        // The other block was written by no one.
        assert!(!stale(&answer, page + 1, first.0));
    }

    #[test]
    fn serial_a_title_write_between_ours_and_the_look_is_not_lost() {
        let t = Twice::new(true);
        let page = t.view / PAGE;
        let first = t.ask();
        let a = first.0;
        // The writer makes a title write to the block right after ours.
        assert_eq!(write_back(t.view + 100, b"from the GPU"), WriteBack::Plain);
        let answer = t.ask();
        assert!(
            stale(&answer, page, a),
            "the writing copy copies the block again"
        );
        // SAFETY: the title view: both writes are there.
        let block = unsafe { std::slice::from_raw_parts(t.view as *const u8, 112) };
        assert_eq!(block[8], 0x5a);
        assert_eq!(&block[100..112], b"from the GPU");
    }

    #[test]
    fn serial_a_title_write_before_ours_is_not_lost() {
        let t = Twice::new(false);
        let page = t.view / PAGE;
        let first = t.ask();
        let a = first.0;
        // The title writes the block first: it is open, so we write as
        // before (the guards' way), and the refresh copies it.
        // SAFETY: the title view.
        unsafe { ((t.view + 8) as *mut u8).write_volatile(0x5a) };
        assert_eq!(write_back(t.view + 100, b"from the GPU"), WriteBack::Plain);
        assert!(stale(&t.ask(), page, a));
    }

    #[test]
    fn serial_a_copy_that_was_stale_before_stays_stale() {
        // Copied at asking 5, the page last found written at 7: our bytes
        // do not make the rest of the page current.
        assert!(!current_after_write_back(5, 7));
        assert!(current_after_write_back(7, 7));
        assert!(!current_after_write_back(0, 0), "never copied");
    }

    /// Lazy copy-back on the real guards and fault handler (S4 wiring):
    /// watch's arming, disarming, writing and delivery, a fake card.
    mod lazy {
        use super::*;
        use crate::owner::{self, Owner};
        use windows_sys::Win32::System::Memory::{
            MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, VirtualQuery,
        };

        /// The fake card's byte.
        const CARD: u8 = 0xc4;
        static FETCHES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

        fn wait(_: u64) {}

        fn fetch(_: Owner, _: usize, out: &mut [u8]) -> bool {
            FETCHES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            out.fill(CARD);
            true
        }

        fn fetches() -> usize {
            FETCHES.load(std::sync::atomic::Ordering::SeqCst)
        }

        /// The hooks set, the tests one at a time.
        fn hooks() -> std::sync::MutexGuard<'static, ()> {
            let serial = owner::TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
            owner::force_on();
            owner::forget_demotions();
            owner::set_hooks(owner::Hooks {
                wait,
                fetch,
                write: owner_write,
                arm: owner_arm,
                disarm: owner_disarm,
                written: owner_written,
            });
            install();
            serial
        }

        /// A section of two blocks reserved write-combined as a
        /// placeholder, guarded clean.
        fn rig() -> (std::sync::MutexGuard<'static, ()>, Twice) {
            let serial = hooks();
            let t = Twice::new(false);
            title_memory_reserved(t.view, 2 * BLOCK, 0x404, 0x2040_2000);
            t.ask();
            (serial, t)
        }

        fn protection(at: usize) -> u32 {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
            info.Protect
        }

        fn claim_at(at: usize, blocks: usize) -> owner::Claimed {
            owner::claim(
                at,
                blocks * BLOCK,
                Owner {
                    copy: 0x5a4e,
                    submission: 9,
                },
            )
        }

        /// [`claim_at`] as class C claims: new pages held until settled.
        fn claim_held_at(at: usize, blocks: usize) -> owner::Claimed {
            owner::claim_held(
                at,
                blocks * BLOCK,
                Owner {
                    copy: 0x5a4e,
                    submission: 9,
                },
            )
        }

        fn claim(t: &Twice, blocks: usize) -> owner::Claimed {
            claim_at(t.view, blocks)
        }

        /// Class C (`VICTORY_LAZY_PRIVATE`): write-watched private memory
        /// reserved write-combined with 2 MiB pages, its kernel bits
        /// cleared as a refresh leaves them. Kept allocated: the journal
        /// keeps its pages, and a later allocation at these addresses
        /// would find them written.
        struct Private {
            at: usize,
            len: usize,
        }

        impl Private {
            fn new(blocks: usize) -> Private {
                use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, VirtualAlloc};
                const MEM_WRITE_WATCH: u32 = 0x20_0000;
                LAZY_PRIVATE_FORCE.store(true, std::sync::atomic::Ordering::SeqCst);
                let len = blocks * BLOCK;
                // SAFETY: a fresh allocation of ours.
                let at = unsafe {
                    VirtualAlloc(
                        std::ptr::null(),
                        len,
                        MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                        PAGE_READWRITE,
                    )
                } as usize;
                assert!(at != 0 && at % BLOCK == 0);
                title_memory_reserved(at, len, 0x2404, 0x2000_3000);
                assert!(written_now(at, at + len).is_some());
                Private { at, len }
            }

            /// A refresh: the asking number the copy took everything at.
            fn refresh(&self) -> u64 {
                written_now(self.at, self.at + self.len)
                    .expect("write-watched")
                    .0
            }
        }

        impl Drop for Private {
            fn drop(&mut self) {
                owner::release(self.at, self.len, owner::Release::Shutdown);
                LAZY_PRIVATE_FORCE.store(false, std::sync::atomic::Ordering::SeqCst);
            }
        }

        fn poke(at: usize, v: u8) {
            // SAFETY: test memory of ours; a fault there is handled.
            unsafe { (at as *mut u8).write_volatile(v) };
        }

        fn peek(at: usize) -> u8 {
            // SAFETY: as `poke`.
            unsafe { (at as *const u8).read_volatile() }
        }

        #[test]
        fn serial_class_c_blocks_are_candidates_and_other_private_memory_is_not() {
            let _s = hooks();
            let c = Private::new(2);
            assert_eq!(
                lazy_candidates(c.at, c.at + 2 * BLOCK),
                vec![(c.at, c.at + 2 * BLOCK)]
            );
            // Not write-combined: not class C.
            let other = Private::new(1);
            title_memory_reserved(other.at, BLOCK, 0x4, 0x2000_3000);
            assert_eq!(lazy_candidates(other.at, other.at + BLOCK), vec![]);
        }

        /// `VICTORY_WATCH_SKIP_OWNED` on this thread while it lives.
        struct SkipOwned;

        impl SkipOwned {
            fn on() -> SkipOwned {
                crate::watch::SKIP_OWNED_TEST.with(|t| t.set(Some(true)));
                SkipOwned
            }
        }

        impl Drop for SkipOwned {
            fn drop(&mut self) {
                crate::watch::SKIP_OWNED_TEST.with(|t| t.set(None));
            }
        }

        /// Whether the last asking of `c` found page `page` written.
        fn found_now(c: &Private, page: usize) -> bool {
            let (now, written) = written_now(c.at, c.at + c.len).expect("write-watched");
            written.iter().any(|&(p, w)| p == page && w == now)
        }

        fn left_out() -> u64 {
            crate::watch::OWNED_COUNTS[0].load(std::sync::atomic::Ordering::SeqCst)
        }

        /// An owned page is walked once after its claim (marked), then left
        /// out; a title write faults it released (walked again) and the
        /// next asking finds the write.
        #[test]
        fn serial_an_owned_page_walked_once_is_left_out_until_a_write_releases_it() {
            let _s = hooks();
            let _on = SkipOwned::on();
            let c = Private::new(2);
            c.refresh();
            claim_at(c.at, 2);
            let page = c.at / PAGE;
            assert!(!owner::walk_skips(page), "not walked since the claim");
            c.refresh();
            assert!(owner::walk_skips(page), "walked owned: marked");
            let before = left_out();
            c.refresh();
            assert!(left_out() > before, "left out of the walk");
            poke(c.at + 10, 0x22);
            assert!(!owner::owned(page), "the fault released it");
            assert!(!owner::walk_skips(page));
            assert!(found_now(&c, page), "the write is found");
        }

        /// A write made before the claim (the page still read-write) is
        /// found by the first asking after the claim: the page is not left
        /// out before a walk has walked it owned.
        #[test]
        fn serial_a_write_before_the_claim_is_found_after_it() {
            let _s = hooks();
            let _on = SkipOwned::on();
            let c = Private::new(2);
            c.refresh();
            poke(c.at + BLOCK + 3, 0x33);
            claim_at(c.at, 2);
            let page = (c.at + BLOCK) / PAGE;
            assert!(owner::owned(page));
            assert!(
                found_now(&c, page),
                "found by the first asking after the claim"
            );
        }

        /// A walk during which a claim began marks nothing; a held claim
        /// (class C, checked after arming) is always walked; a release
        /// (here our copy's) and a claim again make a page walked again.
        #[test]
        fn serial_claims_during_a_walk_held_claims_and_releases_are_walked() {
            let _s = hooks();
            let _on = SkipOwned::on();
            let c = Private::new(2);
            c.refresh();
            let token = owner::walk_begin();
            claim_at(c.at, 1);
            let page = c.at / PAGE;
            owner::walked(page, page + 1, token);
            assert!(!owner::walk_skips(page), "a claim began during the walk");
            c.refresh();
            assert!(owner::walk_skips(page));
            owner::release(c.at, BLOCK, owner::Release::OurCopy);
            assert!(!owner::walk_skips(page), "released: walked again");
            claim_at(c.at, 1);
            assert!(!owner::walk_skips(page), "claimed again: not walked since");
            let held = claim_held_at(c.at + BLOCK, 1);
            assert_eq!(held.held, vec![page + 1]);
            c.refresh();
            assert!(!owner::walk_skips(page + 1), "held: always walked");
            assert!(owner::walk_skips(page));
            for &h in &held.held {
                owner::settle(h, true);
            }
        }

        /// A page the title wrote after the copy took it, before the claim
        /// took its access: given back untouched, nothing fetched; the
        /// other page stays claimed and is fetched on a touch.
        #[test]
        fn serial_a_class_c_page_written_after_the_copy_took_it_is_given_back_untouched() {
            let _s = hooks();
            let c = Private::new(2);
            let took = c.refresh();
            poke(c.at + BLOCK + 40, 0x11);
            let claimed = claim_held_at(c.at, 2);
            assert_eq!(claimed.held, vec![c.at / PAGE, c.at / PAGE + 1]);
            let back =
                lazy_private_given_back(c.at, c.at + 2 * BLOCK, &claimed.held, |_, w| w <= took);
            assert_eq!(back, vec![(c.at + BLOCK) / PAGE]);
            assert!(!owner::owned((c.at + BLOCK) / PAGE));
            assert_eq!(protection(c.at + BLOCK), PAGE_READWRITE);
            let before = fetches();
            assert_eq!(peek(c.at + BLOCK + 40), 0x11, "the title's byte");
            assert_eq!(fetches(), before, "nothing fetched");
            assert_eq!(protection(c.at), PAGE_NOACCESS);
            assert_eq!(peek(c.at + 5), CARD, "the claimed page, fetched");
            // Claimed again, kept, then claimed for the next flight: owned
            // already (its bytes on the card only), not held, never given
            // back.
            let took = c.refresh();
            let first = claim_held_at(c.at, 1);
            assert_eq!(first.held, vec![c.at / PAGE]);
            assert!(
                lazy_private_given_back(c.at, c.at + BLOCK, &first.held, |_, w| w <= took)
                    .is_empty()
            );
            let again = claim_held_at(c.at, 1);
            assert_eq!((again.reclaimed, again.held.len()), (1, 0));
            assert!(owner::owned(c.at / PAGE));
        }

        /// A title write to a claimed class C page faults, the card's bytes
        /// are fetched, and the write lands on them; with the check, the
        /// title bytes hashed at the claim are found unchanged.
        #[test]
        fn serial_a_title_write_to_a_claimed_class_c_page_lands_on_the_fetched_bytes() {
            let _s = hooks();
            let c = Private::new(1);
            // Every 4 KiB page touched first: a never-touched page that the
            // hash reads is reported written once its access goes (ww2.py).
            for k in 0..BLOCK / KERNEL_PAGE {
                poke(c.at + k * KERNEL_PAGE, 0);
            }
            poke(c.at + 3, 0x33);
            let took = c.refresh();
            let mut bytes = vec![0u8; BLOCK];
            assert!(crate::host::read_into(c.at as *const u8, &mut bytes));
            lazy_verify::claimed(c.at / BLOCK, &bytes);
            let counts =
                |i: usize| lazy_verify::COUNTS[i].load(std::sync::atomic::Ordering::SeqCst);
            let (checked, differed) = (counts(1), counts(2));
            let claimed = claim_held_at(c.at, 1);
            assert_eq!(claimed.pages, 1);
            let seen = std::cell::RefCell::new(Vec::new());
            let back = lazy_private_given_back(c.at, c.at + BLOCK, &claimed.held, |page, w| {
                seen.borrow_mut().push((page, w));
                w <= took
            });
            assert!(
                back.is_empty(),
                "given back {back:?}: took {took}, the check saw {:?}",
                seen.borrow()
            );
            std::thread::scope(|s| {
                s.spawn(|| poke(c.at + 100, 0x44));
            });
            assert_eq!(peek(c.at + 100), 0x44, "the title's write");
            assert_eq!(peek(c.at + 101), CARD, "on the fetched bytes");
            assert_eq!(peek(c.at + 3), CARD);
            assert_eq!((counts(1), counts(2)), (checked + 1, differed));
        }

        /// Title threads write class C memory all the time while it is
        /// taken by refreshes, claimed, checked and touched: every title
        /// write survives (a write the check missed would be overwritten by
        /// the card's bytes at its fetch).
        #[test]
        fn serial_title_writes_racing_class_c_claims_are_never_lost() {
            use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::SeqCst};
            let _s = hooks();
            const BLOCKS: usize = 8;
            let c = Private::new(BLOCKS);
            let (at, len) = (c.at, c.len);
            // 0 paused, 1 writing; the writer's acknowledged phase; writes done.
            let phase = AtomicU8::new(0);
            let seen = AtomicU8::new(0);
            let done = AtomicU64::new(0);
            let value = AtomicU8::new(1);
            let stop = AtomicBool::new(false);
            let written: Mutex<std::collections::HashMap<usize, u8>> = Mutex::default();
            // Where each side is, for the watchdog: the main thread's step
            // (round * 16 + step), the writer's last address and whether it
            // is inside a write.
            let step = AtomicU64::new(0);
            let in_write = AtomicU64::new(0);
            let finished = AtomicBool::new(false);
            std::thread::scope(|s| {
                s.spawn(|| {
                    for _ in 0..200 {
                        if finished.load(SeqCst) {
                            return;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(100));
                    }
                    let blocks: Vec<String> = (0..BLOCKS)
                        .map(|b| {
                            let a = at + b * BLOCK;
                            format!("{b}: owned {} prot {:#x}", owner::owned(a / PAGE), protection(a))
                        })
                        .collect();
                    eprintln!(
                        "watchdog: stuck after 20 s: main at step {:#x} (round {}), writer phase {} seen {} done {} in a write at {:#x}; blocks {}",
                        step.load(SeqCst),
                        step.load(SeqCst) / 16,
                        phase.load(SeqCst),
                        seen.load(SeqCst),
                        done.load(SeqCst),
                        in_write.load(SeqCst),
                        blocks.join(", ")
                    );
                    std::process::exit(3);
                });
                s.spawn(|| {
                    let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
                    while !stop.load(SeqCst) {
                        let p = phase.load(SeqCst);
                        seen.store(p, SeqCst);
                        if p == 0 {
                            std::thread::yield_now();
                            continue;
                        }
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        let a = at + (x as usize % len);
                        let v = value.load(SeqCst);
                        in_write.store(a as u64, SeqCst);
                        poke(a, v);
                        in_write.store(0, SeqCst);
                        written.lock().unwrap().insert(a, v);
                        done.fetch_add(1, SeqCst);
                    }
                });
                let pause = || {
                    phase.store(0, SeqCst);
                    while seen.load(SeqCst) != 0 {
                        std::thread::yield_now();
                    }
                };
                let run_for = |n: u64| {
                    let until = done.load(SeqCst) + n;
                    phase.store(1, SeqCst);
                    while done.load(SeqCst) < until {
                        std::thread::yield_now();
                    }
                };
                for round in 0..60u8 {
                    let at_step = |k: u64| step.store(u64::from(round) * 16 + k, SeqCst);
                    at_step(1);
                    pause();
                    at_step(2);
                    let took = c.refresh();
                    written.lock().unwrap().clear();
                    value.store(round % 100 + 1, SeqCst);
                    // Writes between the copy's take and the arming, then
                    // during the claim and its check, then on claimed pages.
                    run_for(u64::from(round % 7) * 3);
                    at_step(3);
                    let claimed = claim_held_at(at, BLOCKS);
                    at_step(4);
                    lazy_private_given_back(at, at + len, &claimed.held, |_, w| w <= took);
                    at_step(5);
                    run_for(50);
                    at_step(6);
                    pause();
                    at_step(7);
                    for (&a, &v) in written.lock().unwrap().iter() {
                        assert_eq!(
                            peek(a),
                            v,
                            "round {round}: a title write at {a:#x} was lost"
                        );
                    }
                    at_step(8);
                    owner::release(at, len, owner::Release::Shutdown);
                }
                stop.store(true, SeqCst);
                finished.store(true, SeqCst);
            });
        }

        #[test]
        fn serial_claimable_blocks_are_guarded_clean_or_never_guarded() {
            let _s = hooks();
            // Never guarded (no copy asked yet): claimable.
            let fresh = Twice::new(false);
            title_memory_reserved(fresh.view, 2 * BLOCK, 0x404, 0x2040_2000);
            assert_eq!(
                lazy_candidates(fresh.view, fresh.view + 2 * BLOCK),
                vec![(fresh.view, fresh.view + 2 * BLOCK)]
            );
            // Guarded clean: claimable; written since: not.
            fresh.ask();
            // SAFETY: the title view; the handler opens the block.
            unsafe { ((fresh.view + BLOCK + 8) as *mut u8).write_volatile(1) };
            assert_eq!(
                lazy_candidates(fresh.view, fresh.view + 2 * BLOCK),
                vec![(fresh.view, fresh.view + BLOCK)]
            );
            // Not reserved write-combined: none.
            let other = Twice::new(false);
            title_memory_reserved(other.view, 2 * BLOCK, 0x4, 0x2040_2000);
            other.ask();
            assert_eq!(lazy_candidates(other.view, other.view + 2 * BLOCK), vec![]);
        }

        /// A demoted block is not offered for a claim again.
        #[test]
        fn serial_a_demoted_block_is_no_candidate() {
            let (_s, t) = rig();
            for _ in 0..owner::DEMOTE {
                assert_eq!(claim(&t, 1).pages, 1);
                // SAFETY: the title view; the handler fetches it.
                unsafe { (t.view as *const u8).read_volatile() };
            }
            assert_eq!(
                lazy_candidates(t.view, t.view + 2 * BLOCK),
                vec![(t.view + BLOCK, t.view + 2 * BLOCK)]
            );
        }

        #[test]
        fn serial_the_guards_leave_a_claimed_block_without_access() {
            let (_s, t) = rig();
            assert_eq!(claim(&t, 2).pages, 2);
            assert_eq!(protection(t.view), PAGE_NOACCESS);
            // A refresh's asking guards the range again: no read-only.
            t.ask();
            assert_eq!(protection(t.view), PAGE_NOACCESS);
            assert_eq!(protection(t.view + BLOCK), PAGE_NOACCESS);
            owner::release(t.view, 2 * BLOCK, owner::Release::Shutdown);
            assert_eq!(protection(t.view), PAGE_READONLY);
        }

        /// `VICTORY_CLAIM_QUICK` (inplace's review, 12-01): a range the copy
        /// owns whole is claimed again in one pass only while it lies inside
        /// one lazy kind. Once the title reserves the memory again, not
        /// write-combined, the quick way refuses it and the old way offers
        /// nothing: its flights' writes go the eager way.
        #[test]
        fn serial_owned_blocks_outside_a_lazy_kind_are_not_claimed_again_quickly() {
            let (_s, t) = rig();
            assert_eq!(claim(&t, 2).pages, 2);
            let again = |submission| Owner {
                copy: 0x5a4e,
                submission,
            };
            assert!(lazy_kind_covers(t.view, t.view + 2 * BLOCK));
            let c = owner::reclaim_owned(t.view, 2 * BLOCK, again(10)).expect("owned, in kind");
            assert_eq!((c.reclaimed, c.eager.len()), (2, 0));
            title_memory_reserved(t.view, 2 * BLOCK, 0x4, 0x2040_2000);
            assert!(!lazy_kind_covers(t.view, t.view + 2 * BLOCK));
            assert_eq!(owner::reclaim_owned(t.view, 2 * BLOCK, again(11)), None);
            assert_eq!(lazy_candidates(t.view, t.view + 2 * BLOCK), vec![]);
            owner::release(t.view, 2 * BLOCK, owner::Release::Shutdown);
        }

        #[test]
        fn serial_a_never_guarded_block_goes_back_to_read_write() {
            let _s = hooks();
            let t = Twice::new(false);
            title_memory_reserved(t.view, 2 * BLOCK, 0x404, 0x2040_2000);
            assert_eq!(claim(&t, 1).pages, 1);
            assert_eq!(protection(t.view), PAGE_NOACCESS);
            // SAFETY: the title view; the handler fetches it.
            assert_eq!(unsafe { (t.view as *const u8).read_volatile() }, CARD);
            assert_eq!(protection(t.view), PAGE_READWRITE);
        }

        #[test]
        fn serial_a_title_read_of_a_claimed_block_fetches_it_through_the_handler() {
            let (_s, t) = rig();
            claim(&t, 2);
            let before = fetches();
            // SAFETY: the title view; the handler gives the access back.
            let byte = unsafe { ((t.view + 100) as *const u8).read_volatile() };
            assert_eq!(byte, CARD);
            assert_eq!(fetches(), before + 1);
            assert!(!owner::owned(t.view / BLOCK));
            assert!(owner::owned(t.view / BLOCK + 1), "the other block stays");
            assert_eq!(protection(t.view), PAGE_READONLY);
            // The journal says the page was written (copies that ask take it).
            let (_, pages) = t.ask();
            assert!(pages.iter().any(|&(p, _)| p == t.view / PAGE));
            owner::release(t.view, 2 * BLOCK, owner::Release::Shutdown);
        }

        #[test]
        fn serial_a_title_write_to_a_claimed_block_lands_on_the_fetched_bytes() {
            let (_s, t) = rig();
            claim(&t, 1);
            // SAFETY: the title view; faults twice (owned, then guarded).
            unsafe { ((t.view + 8) as *mut u8).write_volatile(0x11) };
            // SAFETY: the title view, open now.
            let block = unsafe { std::slice::from_raw_parts(t.view as *const u8, 16) };
            assert_eq!(block[8], 0x11);
            assert_eq!(block[9], CARD);
            assert!(!owner::owned(t.view / BLOCK));
        }

        #[test]
        fn serial_a_kernel_write_of_a_whole_claimed_block_drops_it_unfetched() {
            let (_s, t) = rig();
            claim(&t, 2);
            let before = fetches();
            drop(writing(t.view, BLOCK));
            assert_eq!(fetches(), before);
            assert!(!owner::owned(t.view / BLOCK));
            assert!(owner::owned(t.view / BLOCK + 1));
            owner::release(t.view, 2 * BLOCK, owner::Release::Shutdown);
        }

        #[test]
        fn serial_an_unmap_releases_through_the_view() {
            let (_s, t) = rig();
            claim(&t, 1);
            title_memory_remapped(t.view, 2 * BLOCK);
            assert!(!owner::owned(t.view / BLOCK));
            // SAFETY: the title view (still mapped in the test).
            assert_eq!(unsafe { (t.view as *const u8).read_volatile() }, CARD);
        }

        /// A block shown at two addresses (the pool's view and a buffer's,
        /// as class D is): both lose their access, and a read at the other
        /// address fetches once and gives both back.
        #[test]
        fn serial_a_block_shown_twice_is_claimed_at_both_and_read_through_either() {
            let _s = hooks();
            let (section, one, two) = super::super::tests::two_views(2 * BLOCK);
            title_memory_reserved(one, 2 * BLOCK, 0x404, 0x2040_2000);
            title_memory_reserved(two, 2 * BLOCK, 0x404, 0x2040_2000);
            assert!(guard(one, one + 2 * BLOCK).is_some());
            assert_eq!(
                lazy_candidates(one, one + 2 * BLOCK),
                vec![(one, one + 2 * BLOCK)]
            );
            assert_eq!(claim_at(one, 1).pages, 1);
            assert_eq!(protection(one), PAGE_NOACCESS);
            assert_eq!(protection(two), PAGE_NOACCESS);
            assert!(owner::owned(two / BLOCK), "the other address is owned too");
            // The other address's block is not claimed again on its own.
            assert_eq!(claim_at(two, 1).pages, 0);
            let before = fetches();
            // SAFETY: the second view; the handler fetches the block.
            assert_eq!(unsafe { ((two + 64) as *const u8).read_volatile() }, CARD);
            assert_eq!(fetches(), before + 1);
            assert!(!owner::owned(one / BLOCK));
            assert!(!owner::owned(two / BLOCK));
            assert_eq!(protection(one), PAGE_READONLY);
            assert_eq!(protection(two), PAGE_READONLY);
            super::super::tests::drop_views(section, &[one, two], 2 * BLOCK);
        }
    }
}

/// The light refresh's tests (fork 94ed363c), on this tree's guards.
#[cfg(test)]
mod light_tests {
    use super::tests::{drop_views, two_views};
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    /// The tests of the light refresh take turns: they read its counts,
    /// which no other test moves (the switch is not set in tests, so
    /// [`writes`] itself keeps no bits and asks none).
    fn light_turn() -> std::sync::MutexGuard<'static, ()> {
        super::journal_turn()
    }

    /// Askings answered by the bits, and askings that went to the guards.
    fn light_counts() -> [u64; 2] {
        [0, 1].map(|i| LIGHT_ASKS[i].load(std::sync::atomic::Ordering::Relaxed))
    }

    /// Whether `[start, end)` is known by its bits.
    fn known(start: usize, end: usize) -> bool {
        published(&journal(), start, end)
    }

    /// The pages of an answer of [`writes`] written after the asking `since`.
    fn since(since: u64, written: Vec<(usize, u64)>) -> Vec<usize> {
        written
            .into_iter()
            .filter(|w| w.1 > since)
            .map(|w| w.0)
            .collect()
    }

    /// The asking that makes blocks clean gives them their bits; the next
    /// one is answered by them, and the guards are not asked. A write takes
    /// the written block's bit, through the guarded view or through another
    /// view of the same pages, and the next asking reports it.
    #[test]
    fn serial_a_range_is_known_by_its_bits_until_a_write() {
        let _turn = light_turn();
        const SIZE: usize = 3 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages = |block: usize| (one + block * BLOCK) / PAGE;
        assert!(!known(one, one + SIZE), "nothing asked yet");
        // The first asking takes every block in, read-only and clean.
        let (first, all) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert_eq!(
            all,
            [(pages(0), first), (pages(1), first), (pages(2), first)]
        );
        assert!(known(one, one + SIZE), "made clean and noted");
        // The second is answered by the bits.
        let before = light_counts();
        let (second, written) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert!(second > first);
        assert!(since(first, written).is_empty(), "nothing written");
        assert_eq!(
            light_counts(),
            [before[0] + 1, before[1]],
            "the guards were not asked"
        );
        // A write to the guarded view faults: the handler takes the bit.
        // SAFETY: the first view, read-write once the handler has opened it.
        unsafe { ((one + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert!(!known(one, one + SIZE));
        assert!(
            known(one, one + BLOCK) && known(one + 2 * BLOCK, one + SIZE),
            "the blocks beside it keep theirs"
        );
        let before = light_counts();
        let (third, written) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert_eq!(since(second, written), [pages(1)]);
        assert_eq!(
            light_counts(),
            [before[0], before[1] + 1],
            "the guards were asked"
        );
        assert!(known(one, one + SIZE), "guarded again and noted");
        // A write through the other view of the same pages takes it too.
        // SAFETY: the second view, as above.
        unsafe { ((two + 2 * BLOCK + 8) as *mut u8).write_volatile(1) };
        assert!(
            !known(one + 2 * BLOCK, one + SIZE),
            "written through another view"
        );
        assert!(known(one, one + 2 * BLOCK));
        let (fourth, written) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert_eq!(since(third, written), [pages(2)]);
        // A write of ours that is told of (`writing`) does as well.
        drop(writing(one + 8, 8));
        assert!(!known(one, one + BLOCK));
        let (_, written) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert_eq!(since(fourth, written), [pages(0)]);
        assert!(known(one, one + SIZE));
        // What the runtime maps anew is not known.
        title_memory_remapped(one + BLOCK, BLOCK);
        assert!(!known(one + BLOCK, one + 2 * BLOCK));
        drop_views(section, &[one, two], SIZE);
    }

    /// `VICTORY_LIGHT_REFRESH=alt`: in the phase without, the bits are not
    /// asked, and they are kept: what is written in that phase, asked about
    /// in it or not, is reported by the first asking of the phase with.
    /// With the switch off no bit is ever set.
    #[test]
    fn serial_bits_kept_through_a_phase_that_does_not_ask_them_are_true_in_the_next() {
        let _turn = light_turn();
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages = |block: usize| (one + block * BLOCK) / PAGE;
        // With: taken in, then known by its bits.
        let (first, _) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert!(known(one, one + SIZE));
        // Without: the bits are there and are not asked.
        let before = light_counts();
        let (second, written) = writes_as(one, one + SIZE, true, 1).expect("a view");
        assert!(since(first, written).is_empty());
        assert_eq!(
            light_counts(),
            [before[0], before[1] + 1],
            "without: the guards answer"
        );
        // Written in the phase without: the fault takes the bit all the
        // same, and that phase's asking gives it back.
        // SAFETY: the first view, read-write once the handler has opened it.
        unsafe { ((one + 8) as *mut u8).write_volatile(1) };
        assert!(!known(one, one + BLOCK));
        let (third, written) = writes_as(one, one + SIZE, true, 1).expect("a view");
        assert_eq!(since(second, written), [pages(0)]);
        assert!(known(one, one + SIZE));
        // Written again in the phase without, through the other view, and
        // not asked about until the phase with: its first asking goes to
        // the guards and reports it.
        // SAFETY: the second view, as above.
        unsafe { ((two + BLOCK + 8) as *mut u8).write_volatile(1) };
        let before = light_counts();
        let (fourth, written) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert_eq!(
            since(third, written),
            [pages(1)],
            "a bit from before the phase without was trusted"
        );
        assert_eq!(light_counts(), [before[0], before[1] + 1]);
        let before = light_counts();
        let (fifth, written) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert!(since(fourth, written).is_empty());
        assert_eq!(light_counts(), [before[0] + 1, before[1]]);
        // The switch off: a write still takes the bit, the asking sets none
        // and counts nothing.
        // SAFETY: the first view, as above.
        unsafe { ((one + 8) as *mut u8).write_volatile(2) };
        let before = light_counts();
        let (_, written) = writes_as(one, one + SIZE, true, 0).expect("a view");
        assert_eq!(since(fifth, written), [pages(0)]);
        assert_eq!(light_counts(), before);
        assert!(!known(one, one + BLOCK), "off: no bit is set");
        drop_views(section, &[one, two], SIZE);
    }

    /// A range with unmapped blocks is not known by its bits while its
    /// holes are asked about at every asking. Noted for good, a hole that
    /// lies in a placeholder is; then nothing is asked until the runtime
    /// tells of the block, or the look at the holes finds it filled. A
    /// hole in an ordinary reservation is never known by a bit, and its
    /// note grows old.
    #[test]
    fn serial_holes_are_known_by_their_bits_only_when_noted_for_good() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let _turn = light_turn();
        // SAFETY: a fresh placeholder of four blocks and a pagefile
        // section of four, as the runtime maps physical pages.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                4 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (4 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let pages = |block: usize| (p + block * BLOCK) / PAGE;
        let (from, to) = (p, p + 4 * BLOCK);
        let first = map(0);
        assert!(
            placeholder(p / BLOCK + 1) && placeholder(p / BLOCK + 3),
            "what is left of the placeholder"
        );
        assert!(!placeholder(p / BLOCK), "a view is none");
        // The first asking takes every block; blocks 1 to 3 are unmapped.
        let (one, all) = writes_as(from, to, true, 2).expect("a view");
        assert_eq!(
            since(one - 1, all),
            [pages(0), pages(1), pages(2), pages(3)]
        );
        assert!(known(p, p + BLOCK) && !known(from, to));
        // Their notes are not for good (no switch says so here): each
        // asking goes to the guards, which ask Windows.
        let before = light_counts();
        let (two, written) = writes_as(from, to, true, 2).expect("a view");
        assert!(since(one, written).is_empty());
        assert_eq!(light_counts(), [before[0], before[1] + 1]);
        assert!(!known(from, to), "a hole not noted for good has no bit");
        // Noted for good, as with `VICTORY_ABSENT_MS=told`, and looked at
        // as the asking after the notes does.
        assert_eq!(
            guard_at(from, to, 1, u64::MAX).map(|g| g.written),
            Some(Vec::new())
        );
        publish(&journal(), &[], from, to, true);
        assert!(known(from, to), "holes in a placeholder, noted for good");
        let before = light_counts();
        let (three, written) = writes_as(from, to, true, 2).expect("a view");
        assert!(since(two, written).is_empty());
        assert_eq!(
            light_counts(),
            [before[0] + 1, before[1]],
            "answered by the bits, holes and all"
        );
        // Mapped without a word: not seen, as with the notes alone ...
        let second = map(1);
        let (four, written) = writes_as(from, to, true, 2).expect("a view");
        assert!(
            since(three, written).is_empty(),
            "nothing is asked about a hole known by its bit"
        );
        // ... until the look at the holes comes by (it goes round, and
        // waits its turn while another test changes a mapping).
        for _ in 0..2000 {
            if !known(p + BLOCK, p + 2 * BLOCK) {
                break;
            }
            look_at_holes(usize::MAX);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(!known(p + BLOCK, p + 2 * BLOCK), "found filled");
        assert!(
            known(p + 2 * BLOCK, to),
            "the holes beside it are holes still"
        );
        let (five, written) = writes_as(from, to, true, 2).expect("a view");
        assert_eq!(since(four, written), [pages(1)]);
        assert!(known(from, to));
        // Mapped and told, as the runtime does: the bit goes at once.
        let third = map(2);
        title_memory_remapped(p + 2 * BLOCK, BLOCK);
        assert!(!known(p + 2 * BLOCK, p + 3 * BLOCK));
        let (_, written) = writes_as(from, to, true, 2).expect("a view");
        assert_eq!(since(five, written), [pages(2)]);
        // A hole in an ordinary reservation, noted for good all the same:
        // anybody can commit it with no word to us, so it gets no bit.
        // SAFETY: a fresh reservation of one block, released below.
        let plain =
            unsafe { VirtualAlloc(std::ptr::null(), BLOCK, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(plain, 0);
        assert!(!placeholder(plain / BLOCK));
        assert_eq!(
            guard_at(plain, plain + BLOCK, 1, u64::MAX).map(|g| g.written),
            Some(vec![plain / PAGE])
        );
        assert_eq!(
            guard_at(plain, plain + BLOCK, 2, u64::MAX).map(|g| g.written),
            Some(Vec::new()),
            "noted"
        );
        publish(&journal(), &[], plain, plain + BLOCK, true);
        assert!(!known(plain, plain + BLOCK));
        // Nor does its note live for good: committed with no word, it is
        // found when the note is old.
        // SAFETY: the reservation made above.
        let committed =
            unsafe { VirtualAlloc(plain as *const _, BLOCK, MEM_COMMIT, PAGE_READWRITE) };
        assert_eq!(committed as usize, plain);
        assert_eq!(
            guard_at(plain, plain + BLOCK, 50, u64::MAX).map(|g| g.written),
            Some(Vec::new()),
            "the note is 48 ms old"
        );
        assert_eq!(
            guard_at(plain, plain + BLOCK, 2 + UNSURE_MS, u64::MAX).map(|g| g.written),
            Some(vec![plain / PAGE]),
            "the note is old"
        );
        title_memory_remapped(plain, BLOCK);
        // SAFETY: our views, placeholder and reservation.
        unsafe {
            VirtualFree(plain as *mut _, 0, MEM_RELEASE);
            for view in [first, second, third] {
                UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER);
            }
            for block in 0..4 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(p, 4 * BLOCK);
    }

    /// A copy has nothing new to take of a range known by its bits when it
    /// took every page of it after the page's last noted write, and that is
    /// known with nothing asked.
    #[test]
    fn serial_a_copy_that_holds_every_noted_write_has_nothing_new() {
        let _turn = light_turn();
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let base = one / PAGE;
        assert!(
            !nothing_noted(one, one + SIZE, base, &[1, 1]),
            "never asked about: something would have to be asked"
        );
        let (first, _) = writes_as(one, one + SIZE, true, 2).expect("a view");
        let before = light_counts();
        assert!(
            nothing_noted(one, one + SIZE, base, &[first, first]),
            "both pages taken at the asking that found them"
        );
        assert_eq!(light_counts(), [before[0] + 1, before[1]]);
        assert!(
            !nothing_noted(one, one + SIZE, base, &[first, first - 1]),
            "a page taken before its write was found"
        );
        assert!(
            !nothing_noted(one, one + SIZE, base, &[first, 0]),
            "a page never taken"
        );
        assert!(
            !nothing_noted(one, one + SIZE, base + 1, &[first, first]),
            "a range the copy's notes do not hold"
        );
        assert!(!nothing_noted(one, one + SIZE, base, &[first]));
        assert!(!nothing_noted(one, one, base, &[first, first]), "no range");
        // Written: the block's bit is gone, and something must be asked.
        // SAFETY: the first view, read-write once the handler has opened it.
        unsafe { ((one + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert!(!nothing_noted(one, one + SIZE, base, &[first, first]));
        assert!(
            nothing_noted(one, one + BLOCK, base, &[first, first]),
            "the block beside it is as it was"
        );
        let (second, _) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert!(
            !nothing_noted(one, one + SIZE, base, &[first, first]),
            "the journal has the write"
        );
        assert!(nothing_noted(one, one + SIZE, base, &[first, second]));
        drop_views(section, &[one, two], SIZE);
    }

    /// `VICTORY_JOURNAL_FREE`: the light check without the journal's lock
    /// answers as the one under it, by the bits and by a range asked ahead
    /// (shown once its holder lets the journal go, and taken back when
    /// the ranges asked ahead are let go), or leaves it to the lock.
    #[test]
    fn serial_the_light_check_without_the_lock_answers_as_with_it() {
        let _turn = light_turn();
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let base = one / PAGE;
        let both = |start: usize, end: usize, base: usize, copied: &[u64]| {
            LOCKED_ONLY.set(true);
            let locked = nothing_noted(start, end, base, copied);
            LOCKED_ONLY.set(false);
            let (first, last) = (start / PAGE, end.div_ceil(PAGE));
            if start < end
                && let Some(taken) = first
                    .checked_sub(base)
                    .and_then(|from| copied.get(from..last - base))
                && !taken.contains(&0)
                && let Some(free) = nothing_noted_free(first, last, taken)
            {
                assert_eq!(free, locked, "{start:#x}..{end:#x} {copied:?}");
            }
            locked
        };
        assert!(!both(one, one + SIZE, base, &[1, 1]));
        let (first, _) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert!(both(one, one + SIZE, base, &[first, first]));
        assert!(!both(one, one + SIZE, base, &[first, first - 1]));
        // SAFETY: the first view, read-write once the handler has opened it.
        unsafe { ((one + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert!(!both(one, one + SIZE, base, &[first, first]));
        assert!(both(one, one + BLOCK, base, &[first, first]));
        let (second, _) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert!(!both(one, one + SIZE, base, &[first, first]));
        assert!(both(one, one + SIZE, base, &[first, second]));
        // Asked ahead: shown once the holder lets the journal go.
        let (a, b) = (one / PAGE, (one + SIZE) / PAGE);
        {
            let mut j = journal();
            j.ahead.push((a, b));
            AHEAD_GREW.store(true, std::sync::atomic::Ordering::SeqCst);
            j.kept = true;
            assert!(
                AHEAD_SEEN
                    .lock()
                    .unwrap()
                    .as_ref()
                    .is_none_or(|r| !r.iter().any(|&(x, y)| x <= a && b <= y)),
                "not shown while held"
            );
        }
        assert!(
            AHEAD_SEEN
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|r| r.contains(&(a, b))),
            "shown once let go"
        );
        assert!(both(one, one + SIZE, base, &[first, second]));
        assert!(!both(one, one + SIZE, base, &[first, second - 1]));
        ask_once_end();
        assert!(AHEAD_SEEN.lock().unwrap().is_none(), "taken back");
        assert!(both(one, one + SIZE, base, &[first, second]));
        drop_views(section, &[one, two], SIZE);
    }

    /// The marks a copy keeps with a range it found nothing new in move
    /// with whatever could make something new there: a write (its bit
    /// cleared), an asking that notes it, the ranges asked ahead let go.
    #[test]
    fn serial_a_quiet_mark_moves_with_what_could_make_something_new() {
        let _turn = light_turn();
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let base = one / PAGE;
        let (first, _) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert!(nothing_noted(one, one + SIZE, base, &[first, first]));
        let mark = quiet_mark(one, one + SIZE).expect("a narrow range");
        assert_eq!(quiet_mark(one, one), None, "no range");
        // SAFETY: the first view, read-write once the handler has opened it.
        unsafe { ((one + BLOCK + 8) as *mut u8).write_volatile(1) };
        let written = quiet_mark(one, one + SIZE).expect("a narrow range");
        assert_ne!(written.1, mark.1, "a bit cleared moves the bucket's mark");
        assert!(!nothing_noted(one, one + SIZE, base, &[first, first]));
        let _ = writes_as(one, one + SIZE, true, 2).expect("a view");
        let noted = quiet_mark(one, one + SIZE).expect("a narrow range");
        assert_ne!(noted.1, written.1, "a page noted written moves it");
        journal().kept = true;
        ask_once_end();
        assert_ne!(
            quiet_mark(one, one + SIZE).expect("a narrow range").0,
            noted.0,
            "the ranges asked ahead let go"
        );
        drop_views(section, &[one, two], SIZE);
    }

    /// A range's bits are all of its blocks', whatever lies beside them.
    #[test]
    fn serial_bits_of_ranges() {
        static BITS: Bits = Bits::new();
        let blocks = [
            0usize,
            1,
            63,
            64,
            65,
            127,
            128,
            200,
            65535,
            65536,
            65537,
            1 << 20,
            (1 << 31) - 1,
        ];
        for &b in &blocks {
            assert!(!BITS.all(b, b + 1));
            BITS.set(b);
            assert!(BITS.all(b, b + 1));
        }
        assert!(BITS.all(0, 2) && BITS.all(63, 66) && BITS.all(127, 129) && BITS.all(65535, 65538));
        assert!(!BITS.all(0, 3) && !BITS.all(62, 64) && !BITS.all(65534, 65536) && !BITS.all(5, 5));
        for b in 300..700 {
            BITS.set(b);
        }
        assert!(BITS.all(300, 700) && !BITS.all(299, 700) && !BITS.all(300, 701));
        BITS.clear(511);
        assert!(!BITS.all(300, 700) && BITS.all(300, 511) && BITS.all(512, 700));
        BITS.set(1 << 40);
        BITS.clear(1 << 40);
        assert!(
            !BITS.all(1 << 40, (1 << 40) + 1),
            "outside the address space"
        );
    }
}

/// Diagnostics: the journal's and the guards' locks and the kernel calls of
/// the watch, by kind of thread (sizing NEXT-STRUCTURAL 2(a): run 627's
/// copies ran ~2x slower four at a time). Per thread kind: the locks'
/// takings, time waiting and time held; VirtualProtect, GetWriteWatch and
/// kernel reads, calls and time; copies brought up to date, calls and time.
#[cfg(feature = "diagnostics")]
pub(crate) mod lockmeter {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// Thread kinds: the submitting thread, the wide helpers, our other
    /// threads, the title's.
    const KINDS: usize = 4;
    const NAMES: [&str; KINDS] = ["submit", "helpers", "ours", "title"];

    /// [kind][lock: the journal alone, the guards, the journal shared
    /// (`VICTORY_JOURNAL_RW`)][takings, wait ns, hold ns].
    static LOCKS: [[[AtomicU64; 3]; 3]; KINDS] =
        [const { [const { [const { AtomicU64::new(0) }; 3] }; 3] }; KINDS];
    /// [kind][call: VirtualProtect, GetWriteWatch, kernel read][calls, ns].
    static KERNEL: [[[AtomicU64; 2]; 3]; KINDS] =
        [const { [const { [const { AtomicU64::new(0) }; 2] }; 3] }; KINDS];
    /// [kind][calls, ns] of `Batch::update`.
    static UPDATES: [[AtomicU64; 2]; KINDS] = [const { [const { AtomicU64::new(0) }; 2] }; KINDS];

    /// Where a lock is taken (`lock_site!`); 0: anywhere else.
    pub(crate) const WRITES: u8 = 1;
    pub(crate) const AHEAD: u8 = 2;
    pub(crate) const ONCE: u8 = 3;
    pub(crate) const WROTE: u8 = 4;
    pub(crate) const WROTE_OWN: u8 = 5;
    pub(crate) const NOTE_NEW: u8 = 6;
    pub(crate) const WRITTEN_NOW: u8 = 7;
    pub(crate) const WRITE_BACK: u8 = 8;
    pub(crate) const HOLES: u8 = 9;
    pub(crate) const TITLE: u8 = 10;
    pub(crate) const LOOKUPS: u8 = 11;
    const SITES: usize = 12;
    const SITE_NAMES: [&str; SITES] = [
        "other",
        "writes",
        "ask_ahead",
        "ask_once",
        "wrote",
        "wrote_own",
        "note_new",
        "written_now",
        "write_back/owner",
        "look_at_holes",
        "title calls",
        "lookups",
    ];
    /// [kind][lock as in `LOCKS`][site][takings, hold ns].
    static BY_SITE: [[[[AtomicU64; 2]; SITES]; 3]; KINDS] =
        [const { [const { [const { [const { AtomicU64::new(0) }; 2] }; SITES] }; 3] }; KINDS];

    /// Parts of `writes_memo_as`: answered from the ranges asked ahead, by
    /// the light refresh's bits (both counted only), then the kernel's walk
    /// (with the known-view and skip looks), the guards' asking, noting,
    /// publishing.
    pub(crate) const SEG_AHEAD: usize = 0;
    pub(crate) const SEG_LIGHT: usize = 1;
    pub(crate) const SEG_WALK: usize = 2;
    pub(crate) const SEG_GUARD: usize = 3;
    pub(crate) const SEG_NOTE: usize = 4;
    pub(crate) const SEG_PUBLISH: usize = 5;
    const SEGS: usize = 6;
    const SEG_NAMES: [&str; SEGS] = ["from ahead", "light", "walk", "guard()", "note", "publish"];
    /// [kind][part][calls, ns].
    static SEG: [[[AtomicU64; 2]; SEGS]; KINDS] =
        [const { [const { [const { AtomicU64::new(0) }; 2] }; SEGS] }; KINDS];

    std::thread_local! {
        static KIND: std::cell::Cell<u8> = const { std::cell::Cell::new(u8::MAX) };
        static SITE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    }

    /// The site set by `lock_site!`, put back when dropped.
    pub(crate) struct At(u8);

    pub(crate) fn at(site: u8) -> At {
        At(SITE.with(|s| s.replace(site)))
    }

    impl Drop for At {
        fn drop(&mut self) {
            SITE.with(|s| s.set(self.0));
        }
    }

    /// A part (`SEG_*`) of `writes_memo_as` that began at `began`.
    pub(crate) fn seg(part: usize, began: std::time::Instant) {
        let c = &SEG[kind()][part];
        c[0].fetch_add(1, Relaxed);
        c[1].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
    }

    pub(crate) fn kind() -> usize {
        KIND.with(|k| {
            if k.get() == u8::MAX {
                let thread = std::thread::current();
                let name = thread.name().unwrap_or("");
                k.set(if name == "victory-submit" {
                    0
                } else if name.starts_with("victory-wide-") {
                    1
                } else if name.starts_with("victory-") || name.starts_with("guard ") {
                    2
                } else {
                    3
                });
            }
            usize::from(k.get())
        })
    }

    /// A lock held (`G`: its guard), its time counted when dropped.
    pub(crate) struct Metered<G: std::ops::Deref> {
        guard: G,
        lock: usize,
        site: u8,
        since: std::time::Instant,
    }

    impl<G: std::ops::Deref> std::ops::Deref for Metered<G> {
        type Target = G::Target;
        fn deref(&self) -> &G::Target {
            &self.guard
        }
    }

    impl<G: std::ops::DerefMut> std::ops::DerefMut for Metered<G> {
        fn deref_mut(&mut self) -> &mut G::Target {
            &mut self.guard
        }
    }

    impl<G: std::ops::Deref> Drop for Metered<G> {
        fn drop(&mut self) {
            let held = self.since.elapsed().as_nanos() as u64;
            let k = kind();
            LOCKS[k][self.lock][2].fetch_add(held, Relaxed);
            let c = &BY_SITE[k][self.lock][usize::from(self.site)];
            c[0].fetch_add(1, Relaxed);
            c[1].fetch_add(held, Relaxed);
        }
    }

    /// `lock` taken, `waited` ns spent waiting for it.
    pub(crate) fn metered<G: std::ops::Deref>(guard: G, lock: usize, waited: u64) -> Metered<G> {
        let c = &LOCKS[kind()][lock];
        c[0].fetch_add(1, Relaxed);
        c[1].fetch_add(waited, Relaxed);
        Metered {
            guard,
            lock,
            site: SITE.with(|s| s.get()),
            since: std::time::Instant::now(),
        }
    }

    /// The guards' lock's wait just counted by `super::locked` on this
    /// thread (its per-thread total, taken as it grew).
    pub(crate) fn waited_guards() -> u64 {
        std::thread_local! {
            static SEEN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        }
        let now = super::WAITED.with(|w| w.get()[0]);
        SEEN.with(|s| {
            let before = s.replace(now);
            now.saturating_sub(before)
        })
    }

    /// A kernel call (`k`) that began at `began`.
    pub(crate) fn kernel(k: usize, began: std::time::Instant) {
        let c = &KERNEL[kind()][k];
        c[0].fetch_add(1, Relaxed);
        c[1].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
    }

    /// A copy brought up to date (`host::Batch::update`) that began at
    /// `began`.
    pub(crate) fn update(began: std::time::Instant) {
        let c = &UPDATES[kind()];
        c[0].fetch_add(1, Relaxed);
        c[1].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
    }

    /// With the frame line: per kind of thread, per frame over `frames`.
    pub(crate) fn line(frames: f64) {
        let ms = |a: &AtomicU64| a.swap(0, Relaxed) as f64 / 1e6 / frames;
        let n = |a: &AtomicU64| a.swap(0, Relaxed) as f64 / frames;
        let mut parts = Vec::new();
        for k in 0..KINDS {
            let [j, g, r] = &LOCKS[k];
            let [vp, ww, kr] = &KERNEL[k];
            let u = &UPDATES[k];
            parts.push(format!(
                "{}: journal {:.0} takings, {:.2} ms waiting, {:.2} held; journal shared {:.0}, {:.2} waiting, {:.2} held; guards {:.0}, {:.2} waiting, {:.2} held; VirtualProtect {:.0}, {:.2} ms; GetWriteWatch {:.0}, {:.2} ms; kernel reads {:.0}, {:.2} ms; copies brought up to date {:.0}, {:.2} ms",
                NAMES[k],
                n(&j[0]),
                ms(&j[1]),
                ms(&j[2]),
                n(&r[0]),
                ms(&r[1]),
                ms(&r[2]),
                n(&g[0]),
                ms(&g[1]),
                ms(&g[2]),
                n(&vp[0]),
                ms(&vp[1]),
                n(&ww[0]),
                ms(&ww[1]),
                n(&kr[0]),
                ms(&kr[1]),
                n(&u[0]),
                ms(&u[1]),
            ));
        }
        tracing::info!(
            "the watch's locks and kernel calls per frame (VICTORY_WIDE_REFRESH={}, VICTORY_JOURNAL_RW={}), by thread: {}",
            u8::from(crate::host::wide_refresh()),
            u8::from(super::journal_rw()),
            parts.join(" | ")
        );
        // Hold times by site, and writes_memo_as's parts.
        let mut parts = Vec::new();
        for k in 0..KINDS {
            let mut locks = Vec::new();
            for (l, name) in [(0, "journal alone"), (1, "guards"), (2, "journal shared")] {
                let sites: Vec<String> = (0..SITES)
                    .filter_map(|s| {
                        let c = &BY_SITE[k][l][s];
                        let (t, h) = (n(&c[0]), ms(&c[1]));
                        (t > 0.0).then(|| format!("{} {t:.0} {h:.2} ms", SITE_NAMES[s]))
                    })
                    .collect();
                if !sites.is_empty() {
                    locks.push(format!("{name}: {}", sites.join(", ")));
                }
            }
            let segs: Vec<String> = (0..SEGS)
                .filter_map(|p| {
                    let c = &SEG[k][p];
                    let (t, h) = (n(&c[0]), ms(&c[1]));
                    (t > 0.0).then(|| format!("{} {t:.0} {h:.2} ms", SEG_NAMES[p]))
                })
                .collect();
            if !segs.is_empty() {
                locks.push(format!("writes' parts: {}", segs.join(", ")));
            }
            if !locks.is_empty() {
                parts.push(format!("{}: {}", NAMES[k], locks.join("; ")));
            }
        }
        tracing::info!(
            "the watch's locks held by site per frame (takings, ms held): {}",
            parts.join(" | ")
        );
    }
}
