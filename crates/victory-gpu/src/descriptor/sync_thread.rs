//! The heap sync on a thread of its own (`VICTORY_SYNC_THREAD`; on by
//! default since run 637, `=0` off: the submit worker does all of it, as
//! before). 637's in-run A/B (mission1, 9 clean cycles): wall -2.4 +-1.4 ms,
//! on beat off 8/9, p90 -7.9, p99 -16.8; victory-submit busy 56.5 -> 50.0
//! ms a frame, its sync 13.9 -> 9.1; the sync's time over both threads
//! ~14 -> ~23 ms (passes every 4 ms look at ~11 pages a frame again for the
//! same submission, and the worker waits ~2.8 ms for the thread's lock).
//!
//! [`super::sync_heaps`] looks at the pages of the title's placed
//! shader-visible heaps that the write watch says changed, and mirrors the
//! records that are not the ones last seen there. It ran on the submit
//! worker before each submission: 12.7 ms a frame of the worker in profile
//! s4d-prof (run 283), and 13-16 ms a frame by its own clock in ref4 (run
//! 278). The worker sets the frame there (`frametime-2026-11-26.md`).
//!
//! With the switch, a thread of ours ("victory-heap-sync") takes the
//! changed pages from the watch every few milliseconds
//! (`VICTORY_SYNC_THREAD_MS`, 4 by default) and looks at them while the
//! lists record, [`CHUNK`] pages at a time. Before each submission the worker
//! catches up ([`catch_up`]): it takes from the watch what changed since,
//! and looks at those pages and at any the thread took and has not looked
//! at yet.
//!
//! Why a record the title writes after the thread passed its slot is still
//! caught before the submission that reads it:
//! - A page is taken from the watch before it is read. A write after the
//!   taking shows as a new write of that page, so the next taking (the
//!   thread's or the worker's) takes the page again.
//! - Pages taken and not yet looked at wait in [`PENDING`], where the worker
//!   finds them.
//! - Taking pages and looking at them happen only under [`WORK`]. So when
//!   the worker holds it, no page is half done: everything taken before it
//!   is either looked at or in `PENDING`, and the worker does the rest. (A
//!   page looked at twice at once could mirror an older record over a newer
//!   one.)
//!
//! The worker waits for [`WORK`] at most as long as the thread takes over
//! one chunk.

use super::{SHADER_HEAPS, SYNCED, look_at_page};
use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// Whether the heap sync has a thread of its own (`VICTORY_SYNC_THREAD`, on
/// by default; `=0` off; flips with the in-run A/B: the thread rests while it is off, and the
/// worker's whole sync then runs under [`WORK`], what the thread took first,
/// [`hold_if_started`]).
pub(super) fn on() -> bool {
    crate::toggled!("VICTORY_SYNC_THREAD", on)
}

/// Whether the thread was ever started ([`start`]).
static RUNS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The worker's sync with the switch off: if the thread was ever started,
/// [`WORK`] held for the sync (so the thread, finishing a pass begun before
/// the flip, looks at no page at the same time) and the pages it took and
/// has not looked at looked at first. `None` if it never ran: the sync as
/// without the switch.
pub(super) fn hold_if_started() -> Option<std::sync::MutexGuard<'static, ()>> {
    if !RUNS.load(Relaxed) {
        return None;
    }
    let work = WORK.lock().unwrap_or_else(|e| e.into_inner());
    let pages: Vec<Page> = PENDING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .drain(..)
        .collect();
    if !pages.is_empty() {
        let (read, looked, mirrored) = look(&pages, &mut Vec::new());
        count(read, looked, mirrored, 0);
    }
    Some(work)
}

/// The submission the worker catches up for next ([`catch_up`]), and the
/// one each page was last looked at for (heap, page): a page looked at
/// twice for one submission is work the worker alone would have done once.
static EPOCH: AtomicU64 = AtomicU64::new(0);
static LAST_LOOK: Mutex<Option<std::collections::HashMap<(usize, usize), u64>>> = Mutex::new(None);

/// Milliseconds the thread rests between its passes
/// (`VICTORY_SYNC_THREAD_MS`, 4 if not given).
fn rest() -> Duration {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    Duration::from_millis(*MS.get_or_init(|| {
        std::env::var("VICTORY_SYNC_THREAD_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(4u64)
            .max(1)
    }))
}

/// Pages the thread looks at under one holding of [`WORK`].
const CHUNK: usize = 8;

/// A changed range taken from the watch: the heap (its address as
/// registered, and its first byte) and the range `[from, to)`, in one page.
type Page = (usize, u64, usize, usize);

/// Pages taken from the watch and not looked at yet.
static PENDING: Mutex<VecDeque<Page>> = Mutex::new(VecDeque::new());

/// Held while pages are taken from the watch or looked at.
static WORK: Mutex<()> = Mutex::new(());

/// Since the last line: the thread's passes, pages, records mirrored, and
/// nanoseconds at work and waiting for [`WORK`]; the worker's catch-ups,
/// pages, records mirrored, and nanoseconds in all and waiting for `WORK`;
/// pages looked at again for the same submission ([`EPOCH`]).
static STATS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];

fn since(began: Instant) -> u64 {
    began.elapsed().as_nanos() as u64
}

/// Takes the changed pages of every heap from the watch, into [`PENDING`]
/// (under [`WORK`]).
fn take_all() {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut taken: Vec<Page> = Vec::new();
    for &(start, end, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const super::Heap) };
        let (Some(Some(_)), Some(written), Some(_)) = (
            heap.host.get(),
            &heap.written,
            super::increment(heap.desc.kind),
        ) else {
            continue;
        };
        for (range_from, range_end) in written.take(start as usize, end as usize) {
            let mut page = range_from & !(crate::watch::PAGE - 1);
            while page < range_end {
                taken.push((
                    at,
                    start,
                    page.max(range_from),
                    (page + crate::watch::PAGE).min(range_end),
                ));
                page += crate::watch::PAGE;
            }
        }
    }
    drop(heaps);
    if !taken.is_empty() {
        PENDING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extend(taken);
    }
}

/// Looks at `pages` (under [`WORK`]): the pages read, records looked at
/// and records mirrored. A page of a heap gone since it was taken is passed
/// over.
fn look(pages: &[Page], page_bytes: &mut Vec<u8>) -> (u64, u64, u64) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let (mut read, mut looked, mut mirrored) = (0, 0, 0);
    let epoch = EPOCH.load(Relaxed);
    let mut again = 0;
    {
        let mut last = LAST_LOOK.lock().unwrap_or_else(|e| e.into_inner());
        let last = last.get_or_insert_with(Default::default);
        for &(at, _, from, _) in pages {
            if last.insert((at, from & !(crate::watch::PAGE - 1)), epoch) == Some(epoch) {
                again += 1;
            }
        }
    }
    STATS[10].fetch_add(again, Relaxed);
    for &(at, start, from, to) in pages {
        if !heaps.iter().any(|&(s, _, h)| h == at && s == start) {
            continue;
        }
        // SAFETY: registered (just checked), so live.
        let heap = unsafe { &*(at as *const super::Heap) };
        let (Some(Some(host)), Some(step)) = (heap.host.get(), super::increment(heap.desc.kind))
        else {
            continue;
        };
        if let Some((seen, made)) =
            look_at_page(heap, host, (start, u64::from(step)), (from, to), page_bytes)
        {
            read += 1;
            looked += seen;
            mirrored += made;
        }
    }
    (read, looked, mirrored)
}

/// Counts toward the sync line (`super::SYNCED`): pages, records looked
/// at, records mirrored, microseconds (the worker's only).
fn count(pages: u64, looked: u64, mirrored: u64, micros: u64) {
    for (c, n) in SYNCED.iter().zip([pages, looked, mirrored, micros]) {
        c.fetch_add(n, Relaxed);
    }
}

/// One pass of the thread: what changed taken, then looked at a chunk at a
/// time.
fn pass(page_bytes: &mut Vec<u8>) {
    budget!(SyncPass);
    let began = Instant::now();
    let mut waited = 0;
    {
        let at = Instant::now();
        let _work = WORK.lock().unwrap_or_else(|e| e.into_inner());
        waited += since(at);
        take_all();
    }
    let (mut pages, mut mirrored) = (0, 0);
    loop {
        let at = Instant::now();
        let _work = WORK.lock().unwrap_or_else(|e| e.into_inner());
        waited += since(at);
        let chunk: Vec<Page> = {
            let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
            let n = pending.len().min(CHUNK);
            pending.drain(..n).collect()
        };
        if chunk.is_empty() {
            break;
        }
        let (read, looked, made) = look(&chunk, page_bytes);
        count(read, looked, made, 0);
        pages += read;
        mirrored += made;
    }
    for (i, n) in [1, pages, mirrored, since(began) - waited, waited]
        .into_iter()
        .enumerate()
    {
        STATS[i].fetch_add(n, Relaxed);
    }
}

/// The thread, started with the first catch-up.
fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        // Tests drive the thread's part themselves ([`pass`], [`take_now`]).
        if cfg!(test) {
            return;
        }
        let spawned = std::thread::Builder::new()
            .name("victory-heap-sync".into())
            .spawn(|| {
                let mut page_bytes: Vec<u8> = Vec::new();
                loop {
                    std::thread::sleep(rest());
                    // Off (an A/B phase): the worker does all of it.
                    if on() {
                        pass(&mut page_bytes);
                    }
                }
            });
        if spawned.is_ok() {
            RUNS.store(true, Relaxed);
        }
        match spawned {
            Ok(_) => tracing::info!(
                "the heap sync has a thread of its own (VICTORY_SYNC_THREAD, =0 off): changed heap pages are looked at every {} ms while the lists record, the rest before each submission",
                rest().as_millis()
            ),
            Err(e) => tracing::warn!(
                "the heap sync's thread could not be started ({e}): the worker does all of it"
            ),
        }
    });
}

/// Tests: the thread's taking alone, as a pass that is stopped before it
/// looks at anything.
#[cfg(test)]
pub(super) fn take_now() {
    RUNS.store(true, Relaxed);
    let _work = WORK.lock().unwrap_or_else(|e| e.into_inner());
    take_all();
}

/// Tests: pages looked at again for the same submission, since the start
/// of the count (not taken).
#[cfg(test)]
pub(super) fn again_now() -> u64 {
    STATS[10].load(Relaxed)
}

/// Tests: one pass of the thread.
#[cfg(test)]
pub(super) fn pass_now() {
    RUNS.store(true, Relaxed);
    pass(&mut Vec::new());
}

/// Before a submission (the worker): what changed since the thread's last
/// taking, and what it took and has not looked at, looked at now.
pub(super) fn catch_up() {
    budget!(SyncCatchUp);
    start();
    let began = Instant::now();
    let _work = WORK.lock().unwrap_or_else(|e| e.into_inner());
    let waited = since(began);
    take_all();
    let pages: Vec<Page> = PENDING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .drain(..)
        .collect();
    let mut page_bytes: Vec<u8> = Vec::new();
    let (read, looked, mirrored) = look(&pages, &mut page_bytes);
    let took = since(began);
    count(read, looked, mirrored, took / 1000);
    for (i, n) in [1, read, mirrored, took, waited].into_iter().enumerate() {
        STATS[5 + i].fetch_add(n, Relaxed);
    }
    // The next submission's looks.
    EPOCH.fetch_add(1, Relaxed);
}

/// With the frame line: what the thread and the worker's catch-ups did per
/// frame over `frames`.
pub(super) fn line(frames: f64) {
    if !RUNS.load(Relaxed) {
        return;
    }
    let s: Vec<f64> = STATS
        .iter()
        .map(|c| c.swap(0, Relaxed) as f64 / frames)
        .collect();
    tracing::info!(
        "the heap sync's thread (VICTORY_SYNC_THREAD={}) per frame: {:.1} passes, {:.1} pages, {:.0} records mirrored, {:.2} ms at work, {:.2} ms waiting for the worker; the worker's catch-ups: {:.1}, {:.1} pages, {:.0} records mirrored, {:.2} ms in all, {:.2} ms of it waiting for the thread; {:.1} pages looked at again for the same submission; the sync in all (thread at work + catch-ups) {:.2} ms",
        u8::from(on()),
        s[0],
        s[1],
        s[2],
        s[3] / 1e6,
        s[4] / 1e6,
        s[5],
        s[6],
        s[7],
        s[8] / 1e6,
        s[9] / 1e6,
        s[10],
        (s[3] + s[8]) / 1e6,
    );
}
