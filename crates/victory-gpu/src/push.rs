//! S3.2 of stage 3 (`stage3-section-views-2026-11-30.md` §5a): known
//! writers push. Writes from writers we know of (`crate::known_writes`:
//! DirectStorage, kernel reads, our descriptor records, the runtime's
//! momentary views, copy-back, the layout library) are queued here by
//! physical page (`Key`: section and page, S3.1's tile key) as they are
//! noted. The submission pushes the queue, each page once, through S3.1's
//! tile push, before it asks the write watch anything ([`drain`]). Copy-back
//! is marked current instead of pushed: its bytes came from the tile.
//!
//! `VICTORY_S32` (toggled!, off; and S3.1's side installed): while off,
//! nothing is queued, and the writers' pages go today's way (their guards
//! opened, the asking finds them). Counters, per frame: pages and MB
//! pushed by kind, pages with no tile (never named to the card: nothing to
//! push), pages marked current, and writes outside any section view (left
//! to today's path).
//!
//! The tile side is S3.1's ([`Backend`]): a page's push, false if it has no
//! tile; its "current" mark (the journal stamp it was pushed at, which
//! S3.1's refresh compares with the guards' written stamp, so the watch is
//! not asked about it).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use crate::known_writes::{KINDS, Kind};

/// A physical page: section (its handle, as `crate::inplace` names it), and
/// page number in it.
pub(crate) type Key = (usize, usize);

/// The page size the keys count in.
pub(crate) const PAGE: usize = 64 * 1024;

/// S3.1's side of a page.
pub(crate) trait Backend: Send + Sync {
    /// Pushes the page whole to its tile; false if it has none.
    fn push_page(&self, key: Key) -> bool;
    /// The page is current on its tile as it is now (copy-back).
    fn mark_current(&self, key: Key);
}

static BACKEND: OnceLock<&'static dyn Backend> = OnceLock::new();

/// A side other than S3.1's, installed once (tests).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn install(backend: &'static dyn Backend) -> bool {
    BACKEND.set(backend).is_ok()
}

/// S3.1's side (`crate::s31`): its tiles by (section handle, page).
struct S31;

impl Backend for S31 {
    fn push_page(&self, key: Key) -> bool {
        crate::s31::push_page((key.0, key.1 as u64))
    }
    fn mark_current(&self, key: Key) {
        crate::s31::mark_current((key.0, key.1 as u64));
    }
}

/// The side installed, else S3.1's while it is on (`VICTORY_S31=1`).
fn backend() -> Option<&'static dyn Backend> {
    static S: S31 = S31;
    BACKEND
        .get()
        .copied()
        .or_else(|| crate::s31::on().then_some(&S as &'static dyn Backend))
}

#[cfg(test)]
thread_local! {
    /// Tests: on for this thread, whatever the switch says.
    pub(crate) static TEST_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether writers' pages are queued (`VICTORY_S32`, toggled!, off; needs
/// S3.1 on, `VICTORY_S31=1` with C4-3).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if TEST_ON.with(std::cell::Cell::get) {
        return BACKEND.get().is_some();
    }
    // On by default (stage 3's landing, runs 824-830); `=0` turns it off.
    if !crate::toggled!("VICTORY_S32", on) {
        return false;
    }
    let on = backend().is_some();
    static TOLD: std::sync::Once = std::sync::Once::new();
    TOLD.call_once(|| {
        if on {
            tracing::info!("S3.2 on (VICTORY_S32): known writers' pages pushed to S3.1's tiles");
        } else {
            tracing::warn!("S3.2 (VICTORY_S32) needs S3.1 (VICTORY_S31=1, with C4-3): off");
        }
    });
    on
}

/// Pages told since the last drain (with the kind that told them first in
/// the frame's order), and pages to mark current.
struct Queue {
    pages: Vec<(Key, Kind)>,
    current: Vec<Key>,
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue {
    pages: Vec::new(),
    current: Vec::new(),
});

const K: usize = KINDS.len();
/// Since the last frame line: per kind, pages told, pages pushed, pages
/// with no tile; writes outside any section view; pages marked current;
/// drains.
static COUNTS: [[AtomicU64; 3]; K] = [const { [const { AtomicU64::new(0) }; 3] }; K];
static OUTSIDE: AtomicU64 = AtomicU64::new(0);
static CURRENT: AtomicU64 = AtomicU64::new(0);
static DRAINS: AtomicU64 = AtomicU64::new(0);

/// `crate::known_writes`: bytes `[byte, byte + len)` of section `section`
/// were written by `kind`.
pub(crate) fn queued(section: usize, byte: usize, len: usize, kind: Kind) {
    if len == 0 || !this_thread() {
        return;
    }
    let (first, last) = (byte / PAGE, byte.saturating_add(len).div_ceil(PAGE));
    COUNTS[kind as usize][0].fetch_add((last - first) as u64, Relaxed);
    let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    for page in first..last {
        if matches!(kind, Kind::CopyBack) {
            q.current.push((section, page));
        } else {
            q.pages.push(((section, page), kind));
        }
    }
}

/// `crate::known_writes`: a write by `kind` that no section view shows
/// (left to today's path).
pub(crate) fn outside(_kind: Kind) {
    if this_thread() {
        OUTSIDE.fetch_add(1, Relaxed);
    }
}

/// Tests share this module's queue and counts and the installed side:
/// only a thread that turned it on (`TEST_ON`) takes part, so a test of
/// another module that writes memory beside the push test's thread
/// changes nothing it counts (the suite runs in parallel). Always true
/// outside tests.
#[inline(always)]
fn this_thread() -> bool {
    #[cfg(test)]
    {
        TEST_ON.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        true
    }
}

/// What a drain did.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Drained {
    /// Pages pushed, pages that had no tile, pages marked current.
    pub(crate) pushed: u64,
    pub(crate) untiled: u64,
    pub(crate) current: u64,
}

/// At a submission's preparation, before it asks the watch: every queued
/// page pushed once (deduplicated; the first kind to tell it is counted),
/// and the current ones marked. A page both written and current is pushed
/// (the push sends what is there now, which includes the copy-back).
pub(crate) fn drain() -> Drained {
    let Some(backend) = backend().filter(|_| this_thread() && on()) else {
        return Drained::default();
    };
    let (mut pages, mut current) = {
        let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        (std::mem::take(&mut q.pages), std::mem::take(&mut q.current))
    };
    if pages.is_empty() && current.is_empty() {
        return Drained::default();
    }
    DRAINS.fetch_add(1, Relaxed);
    let started = std::time::Instant::now();
    // By key, the first teller kept (a stable sort keeps the told order).
    pages.sort_by_key(|&(k, _)| k);
    pages.dedup_by_key(|&mut (k, _)| k);
    current.sort_unstable();
    current.dedup();
    current.retain(|k| pages.binary_search_by_key(k, |&(p, _)| p).is_err());
    let mut d = Drained::default();
    for (key, kind) in pages {
        if backend.push_page(key) {
            d.pushed += 1;
            COUNTS[kind as usize][1].fetch_add(1, Relaxed);
        } else {
            d.untiled += 1;
            COUNTS[kind as usize][2].fetch_add(1, Relaxed);
        }
    }
    for key in current {
        backend.mark_current(key);
        d.current += 1;
    }
    CURRENT.fetch_add(d.current, Relaxed);
    DRAIN_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    d
}

/// The drains' microseconds since the last line.
static DRAIN_US: AtomicU64 = AtomicU64::new(0);

/// With the frame line: per kind, pages told and MB pushed a frame, and
/// pages with no tile; writes outside section views. Nothing while quiet.
pub(crate) fn line(frames: f64) {
    let c: Vec<[u64; 3]> = COUNTS
        .iter()
        .map(|w| [0, 1, 2].map(|i| w[i].swap(0, Relaxed)))
        .collect();
    let outside = OUTSIDE.swap(0, Relaxed);
    let current = CURRENT.swap(0, Relaxed);
    let drains = DRAINS.swap(0, Relaxed);
    let drain_ms = DRAIN_US.swap(0, Relaxed) as f64 / 1000.0 / frames;
    // S3.1's pushes for the guards' asking: due for it alone, due already.
    let asked = crate::s31::asked();
    if c.iter().all(|w| w[0] == 0) && outside == 0 && asked == [0, 0] {
        return;
    }
    let mb = |pages: u64| (pages * PAGE as u64) as f64 / 1048576.0 / frames;
    let pushed: u64 = c.iter().map(|w| w[1]).sum();
    let text: Vec<String> = (0..K)
        .filter(|&i| c[i][0] != 0)
        .map(|i| {
            format!(
                "{} {:.1} told, {:.2} MB pushed, {:.1} with no tile",
                KINDS[i],
                c[i][0] as f64 / frames,
                mb(c[i][1]),
                c[i][2] as f64 / frames
            )
        })
        .collect();
    tracing::info!(
        "known writers' pages per frame (VICTORY_S32): {}; {:.1} marked current; {:.1} writes outside section views; {:.1} drains, {:.3} ms; pushed {:.2} MB for known writers against {:.2} MB asked (the guards' asking alone; {:.2} MB it found due already)",
        text.join("; "),
        current as f64 / frames,
        outside as f64 / frames,
        drains as f64 / frames,
        drain_ms,
        mb(pushed),
        mb(asked[0]),
        mb(asked[1])
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex as M;

    /// S3.1's side as a test sees it: pages with an odd number have a tile.
    struct Fake {
        pushed: M<Vec<Key>>,
        current: M<Vec<Key>>,
    }

    impl Backend for Fake {
        fn push_page(&self, key: Key) -> bool {
            self.pushed.lock().unwrap().push(key);
            key.1 % 2 == 1
        }
        fn mark_current(&self, key: Key) {
            self.current.lock().unwrap().push(key);
        }
    }

    static FAKE: Fake = Fake {
        pushed: M::new(Vec::new()),
        current: M::new(Vec::new()),
    };

    /// Through the shared feed: pages told twice are pushed once; a page
    /// with no tile is counted, not pushed; copy-back is marked current
    /// unless the page is also pushed; a remap queues nothing; a write no
    /// section view shows is left alone.
    #[test]
    fn known_writers_pages_are_pushed_once_and_copy_back_marked_current() {
        install(&FAKE);
        TEST_ON.with(|t| t.set(true));
        assert!(on() && crate::known_writes::on());
        let _ = drain();
        FAKE.pushed.lock().unwrap().clear();
        FAKE.current.lock().unwrap().clear();
        let before: Vec<u64> = COUNTS.iter().map(|w| w[1].load(Relaxed)).collect();
        const S: usize = 0x5ec;
        crate::known_writes::note_pages(S, 3 * PAGE, 2 * PAGE, Kind::View); // 3, 4
        crate::known_writes::note_pages(S, 3 * PAGE + 100, PAGE, Kind::Storage); // 3, 4 again
        crate::known_writes::note_pages(S, 7 * PAGE, 10, Kind::Record); // 7
        crate::known_writes::note_pages(S, 5 * PAGE, PAGE, Kind::CopyBack); // 5: current
        crate::known_writes::note_pages(S, 4 * PAGE, 1, Kind::CopyBack); // 4: pushed already
        crate::known_writes::note_pages(S, 9 * PAGE, 1, Kind::Remap); // nothing
        crate::known_writes::title_page_unmapped(S, 11 * PAGE); // 11
        let outside = OUTSIDE.load(Relaxed);
        // An address in no section view (tests register none).
        crate::known_writes::note(0x7_0000_0000, 10, Kind::Kernel);
        assert_eq!(OUTSIDE.load(Relaxed), outside + 1);
        let d = drain();
        assert_eq!(
            *FAKE.pushed.lock().unwrap(),
            vec![(S, 3), (S, 4), (S, 7), (S, 11)]
        );
        assert_eq!(*FAKE.current.lock().unwrap(), vec![(S, 5)]);
        assert_eq!(
            d,
            Drained {
                pushed: 3,
                untiled: 1,
                current: 1
            }
        );
        let pushed = |k: Kind| COUNTS[k as usize][1].load(Relaxed) - before[k as usize];
        assert_eq!(pushed(Kind::View), 1, "page 3, told first by the view");
        assert_eq!(pushed(Kind::Record), 1);
        assert_eq!(pushed(Kind::Storage), 0, "told second");
        assert_eq!(pushed(Kind::Unmap), 1, "page 11");
        assert_eq!(drain(), Drained::default(), "drained");
        line(1.0);
        assert_eq!(OUTSIDE.load(Relaxed), 0, "the line takes the counts");
        TEST_ON.with(|t| t.set(false));
    }
}
