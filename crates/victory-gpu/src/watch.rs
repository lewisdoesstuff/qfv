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

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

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
    if len == 0 || writes(start, end, views).is_none() {
        return None;
    }
    Some(Tracked {
        start,
        end,
        seen: Mutex::default(),
    })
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

static JOURNAL: Mutex<Journal> = Mutex::new(Journal {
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

/// Notes page `page` written at asking `now`.
fn note(j: &mut Journal, page: usize, now: u64) {
    j.written.insert(page, now);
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

/// Asks the kernel about many ranges `(start, end)` at once, before the
/// [`writes`] of each: ranges close together are one asking, and `writes`
/// then answers from the journal until [`ask_ahead_done`]. The world's
/// submissions refresh thousands of host copies (6,664 askings a frame,
/// 456 ms, in run 14). Ranges that are not write-watched, or lie alone, are
/// left to `writes`.
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) {
    // View memory we guard is not write-watched: the asking would fail.
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|r| r.0 < r.1 && !(fast() && known_view(r.0)))
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .collect();
    if pieces.len() < 2 {
        return;
    }
    pieces.sort_unstable();
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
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
    pieces.retain(|&(first, _)| !known_view(first * PAGE));
    #[cfg(feature = "diagnostics")]
    AHEAD_VIEWS.fetch_add(
        (all - pieces.len()) as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    j.asked += 1;
    j.ahead_asked = j.asked;
    j.ahead.clear();
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len()
            && pieces[k].0 <= last + AHEAD_GAP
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
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    if !j.kept {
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
    if !once() {
        return;
    }
    ask_once_end();
    ask_ahead(ranges);
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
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
    for &(start, end) in ranges {
        if start >= end {
            continue;
        }
        // View memory the guards hold is not asked about: the asking can
        // only fail there, one failed kernel call for each such copy at
        // every submission, and `writes` answers it from the guards
        // (after triippywhale cc368c7c).
        if known_view(start) {
            #[cfg(feature = "diagnostics")]
            AHEAD_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            continue;
        }
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        if !j.ahead.iter().any(|&(a, b)| a <= first && last <= b)
            && !(fast() && known_view(start))
            && ask_kernel(j, first, last)
        {
            j.ahead.push((first, last));
        }
    }
    j.kept = !j.ahead.is_empty();
}

/// The submission's one asking stands no longer: its refreshes are done,
/// or title memory was written in a way the journal was not told.
pub(crate) fn ask_once_end() {
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    if j.kept {
        j.kept = false;
        j.ahead.clear();
    }
}

/// We wrote title memory `[at, at + len)` while a submission's one asking
/// stands (the title's buffer copies, done at submission): its pages count
/// as written after that asking, so the refreshes that follow copy them.
pub(crate) fn wrote(at: usize, len: usize) {
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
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
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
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
    fn a_memo_from_before_our_own_write_does_not_hold() {
        use windows_sys::Win32::System::Memory::{MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc};
        // Two pages no other test uses (reserved here, never released: the
        // journal keeps its pages).
        // SAFETY: a plain reservation.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_NOACCESS) }
            as usize;
        assert_ne!(at, 0);
        let (p, q) = (at / PAGE, at / PAGE + 1);
        let asked = JOURNAL.lock().unwrap_or_else(|e| e.into_inner()).asked;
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
    if ask_kernel(j, first, last) {
        j.ahead.push((first, last));
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run(j, a);
    ask_run(j, b);
}

/// Asks the kernel for the written pages of pages `[first, last)` and notes
/// them in the journal under the ahead asking; false (and nothing changed)
/// if the range is not write-watched memory of one reservation.
fn ask_kernel(j: &mut Journal, first: usize, last: usize) -> bool {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let mut count = (last - first) * PAGE / KERNEL_PAGE;
    j.found.resize(count.max(j.found.len()), 0);
    let mut granularity = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: the answer buffer holds `count` entries.
    let failed = unsafe {
        GetWriteWatch(
            WRITE_WATCH_FLAG_RESET,
            (first * PAGE) as *const _,
            (last - first) * PAGE,
            j.found.as_mut_ptr().cast(),
            &mut count,
            &mut granularity,
        )
    } != 0;
    if failed {
        return false;
    }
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

/// What [`writes`] would say of `[start, end)` from the journal alone, if
/// the range lies in one asked ahead ([`ask_ahead`], [`ask_once`]): the
/// pages written since tracking began and the asking that last found each
/// written, with the number of the asking that stands (as [`writes`] gives
/// it). `None` if the kernel would have to be asked.
pub(crate) fn asked(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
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
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    let j = &mut *j;
    // Asked ahead with the submission's other ranges: the journal has it.
    if j.ahead.iter().any(|&(a, b)| a <= first && last <= b) {
        let memo = Memo {
            from: start,
            to: end,
            now: j.asked,
            guards: None,
        };
        return Some((
            j.ahead_asked,
            j.written
                .range(first..last)
                .map(|(&p, &w)| (p, w))
                .collect(),
            Some(memo),
        ));
    }
    let mut count = (last - first) * PAGE / KERNEL_PAGE;
    j.found.resize(count.max(j.found.len()), 0);
    let mut granularity = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // View memory the guards already hold cannot be write-watched: the
    // kernel asking would only fail. Copies of it are flushed many times a
    // frame, each time paying that failed call before the guards answer.
    let known_view = guarded && fast() && known_view(first * PAGE);
    // SAFETY: the answer buffer holds `count` entries.
    let failed = known_view
        || unsafe {
            GetWriteWatch(
                WRITE_WATCH_FLAG_RESET,
                (first * PAGE) as *const _,
                (last - first) * PAGE,
                j.found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        } != 0;
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        if known_view {
            crate::copystat::C::WatchKnownView
        } else {
            crate::copystat::C::WatchFailed
        },
        failed as u64,
    );
    #[cfg(feature = "diagnostics")]
    if failed && !known_view && guarded {
        failed_asking(first * PAGE, last * PAGE);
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
    j.asked += 1;
    let now = j.asked;
    let pages = j.found[..count].iter().map(|&at| at / PAGE).chain(guarded);
    for page in pages.collect::<Vec<_>>() {
        note(j, page, now);
    }
    // A view that is not all guarded now (blocks unmapped, or refused the
    // guard) is looked at again at every refresh, as before.
    let memo = (!failed || seq.is_some()).then_some(Memo {
        from: start,
        to: end,
        now,
        guards: seq,
    });
    Some((
        now,
        j.written
            .range(first..last)
            .map(|(&p, &w)| (p, w))
            .collect(),
        memo,
    ))
}

/// Diagnostics: one in 2,048 of the askings the kernel's write watch
/// refused for memory the guards did not know (some 200 a frame in the
/// first rooms, each followed by a question to Windows about the memory):
/// what the memory is and what the guards hold of its first block.
#[cfg(feature = "diagnostics")]
fn failed_asking(start: usize, end: usize) {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 2048 != 0 {
        return;
    }
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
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
        let Some((_, pages)) = writes(from, to, true) else {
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
            let j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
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

/// Whether the block holding `start` is view memory the guards already
/// hold (read-only by our hand, or noted absent): asking the kernel's write
/// watch about it can only fail. `VICTORY_VIEW_ASK=1` (or
/// `VICTORY_GUARD_ASK=1`) asks the kernel anyway, as before.
fn known_view(start: usize) -> bool {
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let ask = *ASK.get_or_init(|| {
        ["VICTORY_VIEW_ASK", "VICTORY_GUARD_ASK"]
            .iter()
            .any(|n| std::env::var_os(n).is_some_and(|v| v == "1"))
    });
    if ask {
        return false;
    }
    let g = guards();
    let first = start / BLOCK;
    g.protected.contains(&first)
        || g.absent.contains(&first)
        || (view_known() && g.viewed.contains(&first))
}

struct Guards {
    /// Blocks we made read-only.
    protected: BTreeSet<usize>,
    /// Of those, the ones not written since a copy took them.
    clean: BTreeSet<usize>,
    /// Blocks already copied as zeros. While they remain wholly uncommitted,
    /// the copy can skip hundreds of MB of failing kernel reads per world frame.
    absent: BTreeSet<usize>,
    /// Counts changes that leave a block not clean (a write opened it, the
    /// runtime remapped it): [`Memo`]s of view memory are against it.
    seq: u64,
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
    viewed: BTreeSet<usize>,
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
    protected: BTreeSet::new(),
    clean: BTreeSet::new(),
    absent: BTreeSet::new(),
    seq: 0,
    changed_at: BTreeMap::new(),
    bucket: BTreeMap::new(),
    busy: Vec::new(),
    why: BTreeMap::new(),
    viewed: BTreeSet::new(),
});

/// Block `block` is no longer clean (opened, or remapped): a change.
fn unclean(g: &mut Guards, block: usize, why: u8) {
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

/// What [`guard`] found of a range of view memory.
struct Guarded {
    /// The pages of blocks written since they were last guarded.
    written: Vec<usize>,
    /// The guards' change count when it looked ([`Guards::seq`]).
    seq: u64,
    /// Whether every block of the range is guarded and clean now.
    whole: bool,
}

#[cfg_attr(feature = "diagnostics", track_caller)]
fn guards() -> std::sync::MutexGuard<'static, Guards> {
    let g = locked(&GUARDS, 0);
    #[cfg(feature = "diagnostics")]
    held::took(&held::GUARDS);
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
    let mut g = guards();
    for (b, _, count) in runs {
        let clean: Vec<usize> = g.clean.range(b..b + count).copied().collect();
        for block in clean {
            g.clean.remove(&block);
            unclean(&mut g, block, opened::SECTION | opened::ALIAS);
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
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    if g.protected.contains(&block) {
        return AliasGuard::Already;
    }
    // The end of the write under way there takes every address of its
    // pages again (`Writing`'s drop).
    if g.busy(block) {
        return AliasGuard::Busy;
    }
    #[cfg(test)]
    if REFUSE.with(|r| r.borrow().contains(&block)) {
        return AliasGuard::Failed;
    }
    let mut old = 0;
    // SAFETY: title view memory; only its protection changes.
    let done =
        unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old) != 0 };
    if done {
        g.protected.insert(block);
        if view_known() {
            g.viewed.insert(block);
        }
        AliasGuard::Guarded
    } else {
        AliasGuard::Failed
    }
}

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
    for (other, source) in others {
        match protect_alias(g, other) {
            AliasGuard::Guarded => {
                #[cfg(feature = "diagnostics")]
                ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            AliasGuard::Failed => unguarded_alias(g, source),
            AliasGuard::Already | AliasGuard::Busy => {}
        }
    }
}

/// Whether the block `page` is read-only by our hand and unwritten since a
/// copy took it (diagnostics of `VICTORY_BACK_OWN_CHECK`).
pub(crate) fn clean(page: usize) -> bool {
    guards().clean.contains(&page)
}

/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them. `None` if the memory is not a view.
fn guard(start: usize, end: usize) -> Option<Guarded> {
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
            let g = guards();
            let first = start / BLOCK;
            g.protected.contains(&first)
                || g.absent.contains(&first)
                || (view_known() && g.viewed.contains(&first))
        };
    if !known && !is_view(start, end) {
        return None;
    }
    install();
    let mut g = guards();
    let mut written = Vec::new();
    let mut run: Option<usize> = None;
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    // The range's clean blocks, in order: read off the set in one pass,
    // not looked up one block at a time. A frame asks about some 10 GB of
    // view memory, 150,000 blocks, nearly all clean: the lookups were most
    // of the 60-90 ms a frame of "guards" (run 54). What the loop adds to
    // the set meanwhile is the block it stands at or ones before it.
    let clean: Vec<usize> = g.clean.range(first..last).copied().collect();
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
    for block in first..=last {
        while next_clean < clean.len() && clean[next_clean] < block {
            next_clean += 1;
        }
        let is_clean = next_clean < clean.len() && clean[next_clean] == block;
        let mut open = block < last && !is_clean;
        if open && g.absent.contains(&block) {
            // Ordinary commits need no runtime mapping notification. Reuse
            // this asking's query for the following blocks in the same region.
            if block >= uncommitted_until {
                uncommitted_until = uncommitted_end(block);
            }
            open = block >= uncommitted_until;
            if open {
                g.absent.remove(&block);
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
            protect(&mut g, from, block);
        }
    }
    guard_aliases(&mut g, &taken);
    let whole = g.clean.range(first..last).count() == last - first;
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
                super::JOURNAL.try_lock().is_err(),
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
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    let set = |from: usize, to: usize| {
        let mut old = 0;
        // SAFETY: title view memory; only its protection changes.
        unsafe {
            VirtualProtect(
                (from * BLOCK) as *const _,
                (to - from) * BLOCK,
                PAGE_READONLY,
                &mut old,
            ) != 0
        }
    };
    let note = |g: &mut Guards, from: usize, to: usize| {
        g.protected.extend(from..to);
        g.clean.extend(from..to);
        if view_known() {
            g.viewed.extend(from..to);
        }
    };
    // Blocks the kernel is writing ([`writing`]) stay open (and not clean:
    // they are taken again at the next asking).
    let busy = g.busy.iter().any(|&(a, b, _)| a < to && from < b);
    if !busy && set(from, to) {
        note(g, from, to);
        return;
    }
    for block in from..to {
        if g.busy(block) {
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
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    let blocks: Vec<usize> = g
        .protected
        .range(start / BLOCK..end.div_ceil(BLOCK))
        .copied()
        .collect();
    for &block in &blocks {
        g.protected.remove(&block);
        g.clean.remove(&block);
        unclean(g, block, why);
        let mut old = 0;
        // SAFETY: a block we made read-only.
        unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) };
    }
    // What the blocks show is written wherever else it is shown too (they
    // stay guarded there: the next copy of those addresses takes them).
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
    // A placed texture there changes with no descriptor written.
    crate::descriptor::host::remapped(at, len);
    Writing {
        blocks: (len > 0).then_some(blocks),
    }
}

/// A write through the kernel under way ([`writing`]).
#[must_use = "the write is under way until this is dropped"]
pub struct Writing {
    blocks: Option<(usize, usize)>,
}

impl Drop for Writing {
    fn drop(&mut self) {
        let Some((first, last)) = self.blocks else {
            return;
        };
        // What shows the written blocks elsewhere (a long range, as a
        // saturated `fread` length makes, is not looked through).
        const MOST: usize = (1 << 30) / BLOCK;
        let others: Vec<usize> = if aliases_on() && last - first <= MOST {
            let s = shown();
            s.aliases_of_range(first, last)
        } else {
            Vec::new()
        };
        let mut g = guards();
        if let Some(i) = g.busy.iter().position(|&(a, b, _)| (a, b) == (first, last)) {
            g.busy.swap_remove(i);
        }
        // Taken by a copy while the write went on: taken again.
        let taken: Vec<usize> = g.clean.range(first..last).copied().collect();
        let own = taken.len();
        for (i, block) in taken.into_iter().chain(others).enumerate() {
            g.clean.remove(&block);
            let alias = if i < own { 0 } else { opened::ALIAS };
            unclean(&mut g, block, opened::KERNEL_DONE | alias);
        }
    }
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
    let len = data.len();
    if len == 0 {
        return WriteBack::Plain;
    }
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
        let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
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
    use std::sync::atomic::Ordering::Relaxed;
    if len == 0 {
        return;
    }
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
    {
        let mut g = guards();
        let guarded = g.protected.range(at / BLOCK..end.div_ceil(BLOCK)).count() as u64;
        if pages {
            WRITTEN[2].fetch_add(guarded, Relaxed);
        }
        if mode & 1 != 0 && guarded != 0 {
            open(&mut g, at, end, opened::OURS);
        }
    }
    // A placed texture there changed with no descriptor written.
    crate::descriptor::host::page_written(at, len);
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

/// The runtime is about to map, unmap or move physical pages of title
/// memory: until what it returns is dropped, no read of title memory in
/// place is under way and none begins ([`title_memory_reading`]). Taken
/// around the whole change, the unmapping and the mapping again.
pub fn title_memory_remapping() -> Remapping {
    let asked = std::time::Instant::now();
    let held = MAPPING.write().unwrap_or_else(|e| e.into_inner());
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

/// The runtime mapped or unmapped title memory `[at, at + len)`: what it
/// shows is new and read-write, so it is no longer guarded (nor known
/// unmapped).
pub fn title_memory_remapped(at: usize, len: usize) {
    // Textures there must ask again whether their memory is all there.
    crate::texture_present::remapped(at, len);
    #[cfg(feature = "diagnostics")]
    crate::write_sites::remapped(at, len);
    // A placed texture there arrives, goes or changes with no descriptor
    // written.
    crate::descriptor::host::remapped(at, len);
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
        unclean(&mut g, block, opened::REMAP_ABSENT);
    }
    let blocks: Vec<usize> = g.protected.range(range).copied().collect();
    for block in blocks {
        g.protected.remove(&block);
        g.clean.remove(&block);
        unclean(&mut g, block, opened::REMAP);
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
    if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
        || r.NumberParameters < 2
        || r.ExceptionInformation[0] != WRITE
    {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let at = r.ExceptionInformation[1];
    // A write-site sample's read-only page (diagnostics).
    #[cfg(feature = "diagnostics")]
    // SAFETY: the exception being dispatched.
    if unsafe { crate::write_sites::sampled_fault(info, at) } {
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    // Held across both checks: another thread may have opened the block
    // since this one faulted, and a copy may have guarded it again since
    // (then it is ours again, not read-only for some other reason).
    let mut g = guards();
    if open(&mut g, at, at + 1, opened::FAULT) != 0 {
        drop(g);
        #[cfg(feature = "diagnostics")]
        {
            crate::copystat::add(crate::copystat::C::GuardFaults, 1);
            // SAFETY: the exception being dispatched.
            unsafe { crate::write_sites::guard_fault(info, at, BLOCK) };
        }
        crate::framelog::add(crate::framelog::T::GuardFaults, 1);
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if writable(at) {
        EXCEPTION_CONTINUE_EXECUTION
    } else {
        EXCEPTION_CONTINUE_SEARCH
    }
}

/// Registers the handler that takes writes to guarded blocks ([`on_write`]),
/// once, ahead of the crash reporter's.
pub(crate) fn install() {
    use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler;
    static ONCE: std::sync::Once = std::sync::Once::new();
    #[cfg(feature = "diagnostics")]
    crate::write_sites::init();
    // SAFETY: the handler only touches our guard state and protections.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_write));
    });
}

/// Whether `at` is committed read-write memory now.
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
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
    fn written_pages_are_reported_to_every_asker() {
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
        let (_, before) = writes(start, end, false).expect("watched");
        assert!(before.is_empty());
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE + 8) as *mut u8).write(1) };
        let (now, after) = writes(start, end, false).expect("watched");
        assert_eq!(after, [(p / PAGE + 1, now)]);
        // Another asker after the kernel's bit was cleared still sees it.
        let (later, again) = writes(p + PAGE, p + 2 * PAGE, false).expect("watched");
        assert!(later > now);
        assert_eq!(again, [(p / PAGE + 1, now)]);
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

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as written.
    #[test]
    fn kernel_reads_into_guarded_blocks_after_opening() {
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
    fn writes_in_partly_committed_view_blocks_are_reported() {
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
    fn a_range_that_begins_in_an_unmapped_block_is_guarded() {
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
    fn a_write_through_another_view_of_the_pages_is_seen() {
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
    fn unmapped_blocks_are_reported_once_until_mapped() {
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
    fn two_views(bytes: usize) -> (usize, usize, usize) {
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
    fn drop_views(section: usize, views: &[usize], bytes: usize) {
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
    fn a_write_through_another_view_is_reported_at_the_guarded_one() {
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
    fn a_view_mapped_beside_a_guarded_one_is_guarded_at_once() {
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
    fn a_view_that_cannot_be_guarded_leaves_its_pages_not_clean() {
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

    /// The same when the other view is mapped anew and cannot be guarded
    /// as it is mapped.
    #[test]
    fn a_view_mapped_that_cannot_be_guarded_leaves_its_pages_not_clean() {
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
            use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
            let mut old = 0;
            // SAFETY: the test's own view.
            assert!(
                unsafe { VirtualProtect(other as *const _, SIZE, PAGE_READWRITE, &mut old) } != 0
            );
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
    fn a_write_told_at_one_view_is_reported_at_the_others() {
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
    fn a_write_is_reported_at_every_checked_view() {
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
    fn a_page_of_many_views_is_guarded_one_view_at_a_time() {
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
    fn ranges_past_the_address_space_end_do_not_overflow() {
        let top = usize::MAX - 16;
        drop(writing(top, PAGE));
        title_memory_remapped(top, usize::MAX);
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
    fn reads_in_place_and_remappings_wait_for_each_other() {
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
    fn the_writing_copy_stays_current_and_others_see_the_page_written() {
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
    fn a_title_write_between_ours_and_the_look_is_not_lost() {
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
    fn a_title_write_before_ours_is_not_lost() {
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
    fn a_copy_that_was_stale_before_stays_stale() {
        // Copied at asking 5, the page last found written at 7: our bytes
        // do not make the rest of the page current.
        assert!(!current_after_write_back(5, 7));
        assert!(current_after_write_back(7, 7));
        assert!(!current_after_write_back(0, 0), "never copied");
    }
}
