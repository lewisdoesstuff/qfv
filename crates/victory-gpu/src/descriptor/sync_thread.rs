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
//!
//! `VICTORY_SYNC_SHARE` (on by default since run 649, `=0` off; flips with
//! the in-run A/B; 649: wall -1.8 +-2.0 clean, -2.2 +-2.0 all 10 cycles,
//! catch-up 10.8 -> 7.4 ms a frame, its wait 4.5 -> 1.1): the
//! worker no longer waits for the thread's chunk (643: 3.3-6.0 ms a frame
//! over ~4.2 catch-ups, ~185 us a page, chunks of 8). The thread and the
//! worker both hold [`WORK`] to read, and claim pending pages one at a time
//! ([`claim`]); a page being looked at is claimed by no one else (so never
//! looked at twice at once), and the worker's catch-up ends when no page is
//! pending or being looked at, so it waits at most for the one page the
//! thread has in hand. Takings hold [`TAKE`], so one the worker's catch-up
//! began after has its pages in [`PENDING`] when the catch-up looks; the
//! thread takes nothing while a catch-up runs ([`CATCHING`]), so the
//! catch-up ends. The ways without the switch hold `WORK` to write and so
//! exclude it.

use super::{SHADER_HEAPS, SYNCED, look_at_page};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

/// Whether the heap sync has a thread of its own (`VICTORY_SYNC_THREAD`, on
/// by default; `=0` off; flips with the in-run A/B: the thread rests while it is off, and the
/// worker's whole sync then runs under [`WORK`], what the thread took first,
/// [`hold_if_started`]).
pub(super) fn on() -> bool {
    crate::toggled!("VICTORY_SYNC_THREAD", on)
}

/// Whether the thread and the worker share the pending pages one at a time
/// (`VICTORY_SYNC_SHARE`; on by default, `=0` off; flips with the in-run
/// A/B; see the module's note).
fn share() -> bool {
    crate::toggled!("VICTORY_SYNC_SHARE", on)
}

/// Whether the thread was ever started ([`start`]).
static RUNS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The worker's sync with the switch off: if the thread was ever started,
/// [`WORK`] held for the sync (so the thread, finishing a pass begun before
/// the flip, looks at no page at the same time) and the pages it took and
/// has not looked at looked at first. `None` if it never ran: the sync as
/// without the switch.
pub(super) fn hold_if_started() -> Option<std::sync::RwLockWriteGuard<'static, ()>> {
    if !RUNS.load(Relaxed) {
        return None;
    }
    let work = WORK.write().unwrap_or_else(|e| e.into_inner());
    let pages: Vec<Page> = PENDING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pages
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

/// Pages taken from the watch and not looked at yet, and (with
/// [`share`]) the pages (heap, page) being looked at now.
struct Queue {
    pages: VecDeque<Page>,
    busy: Vec<(usize, usize)>,
}

static PENDING: Mutex<Queue> = Mutex::new(Queue {
    pages: VecDeque::new(),
    busy: Vec::new(),
});

/// Told when a page claimed is looked at ([`release`]).
static DONE: Condvar = Condvar::new();

/// Held while pages are taken from the watch or looked at: to write by the
/// ways without [`share`], to read by the ways with it.
static WORK: RwLock<()> = RwLock::new(());

/// With [`share`]: held while pages are taken from the watch and put in
/// [`PENDING`].
static TAKE: Mutex<()> = Mutex::new(());

/// With [`share`]: catch-ups running (the thread takes nothing meanwhile).
static CATCHING: AtomicU32 = AtomicU32::new(0);

/// A page's (heap, page) for [`Queue::busy`].
fn key(page: &Page) -> (usize, usize) {
    (page.0, page.2 & !(crate::watch::PAGE - 1))
}

/// The first pending page not being looked at elsewhere, now claimed.
fn claim(queue: &mut Queue) -> Option<Page> {
    let i = queue
        .pages
        .iter()
        .position(|p| !queue.busy.contains(&key(p)))?;
    let page = queue.pages.remove(i)?;
    queue.busy.push(key(&page));
    Some(page)
}

/// A page [`claim`]ed, looked at.
fn release(page: &Page) {
    {
        let mut queue = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        let k = key(page);
        if let Some(i) = queue.busy.iter().position(|b| *b == k) {
            queue.busy.swap_remove(i);
        }
    }
    DONE.notify_all();
}

/// Since the last line: the thread's passes, pages, records mirrored, and
/// nanoseconds at work and waiting for [`WORK`]; the worker's catch-ups,
/// pages, records mirrored, and nanoseconds in all and waiting for `WORK`;
/// pages looked at again for the same submission ([`EPOCH`]); the
/// worker's waits for a page the thread had in hand ([`share`]).
static STATS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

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
            .pages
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
        let _work = WORK.write().unwrap_or_else(|e| e.into_inner());
        waited += since(at);
        take_all();
    }
    let (mut pages, mut mirrored) = (0, 0);
    loop {
        let at = Instant::now();
        let _work = WORK.write().unwrap_or_else(|e| e.into_inner());
        waited += since(at);
        let chunk: Vec<Page> = {
            let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
            let n = pending.pages.len().min(CHUNK);
            pending.pages.drain(..n).collect()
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

/// One pass of the thread with [`share`]: what changed taken (unless a
/// catch-up runs), then pending pages looked at one at a time.
fn pass_shared(page_bytes: &mut Vec<u8>) {
    budget!(SyncPass);
    let began = Instant::now();
    let mut waited = 0;
    {
        let at = Instant::now();
        let _work = WORK.read().unwrap_or_else(|e| e.into_inner());
        let _take = TAKE.lock().unwrap_or_else(|e| e.into_inner());
        waited += since(at);
        if CATCHING.load(Relaxed) == 0 {
            take_all();
        }
    }
    let (mut pages, mut mirrored) = (0, 0);
    loop {
        let at = Instant::now();
        let _work = WORK.read().unwrap_or_else(|e| e.into_inner());
        waited += since(at);
        let claimed = claim(&mut PENDING.lock().unwrap_or_else(|e| e.into_inner()));
        let Some(page) = claimed else {
            break;
        };
        let (read, looked, made) = look(std::slice::from_ref(&page), page_bytes);
        release(&page);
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

/// The worker's catch-up with [`share`]: what changed since taken, then
/// pending pages looked at one at a time beside the thread, until none is
/// pending or being looked at. The pages read, records looked at, records
/// mirrored, and nanoseconds waiting for the thread.
fn catch_up_shared(page_bytes: &mut Vec<u8>) -> (u64, u64, u64, u64) {
    let began = Instant::now();
    let _work = WORK.read().unwrap_or_else(|e| e.into_inner());
    CATCHING.fetch_add(1, Relaxed);
    {
        let _take = TAKE.lock().unwrap_or_else(|e| e.into_inner());
        take_all();
    }
    let mut waited = since(began);
    let (mut read, mut looked, mut mirrored) = (0, 0, 0);
    loop {
        let claimed = {
            let mut queue = PENDING.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(page) = claim(&mut queue) {
                    break Some(page);
                }
                if queue.pages.is_empty() && queue.busy.is_empty() {
                    break None;
                }
                // A page the thread has in hand.
                STATS[11].fetch_add(1, Relaxed);
                let at = Instant::now();
                queue = DONE.wait(queue).unwrap_or_else(|e| e.into_inner());
                waited += since(at);
            }
        };
        let Some(page) = claimed else {
            break;
        };
        let (r, l, m) = look(std::slice::from_ref(&page), page_bytes);
        release(&page);
        read += r;
        looked += l;
        mirrored += m;
    }
    CATCHING.fetch_sub(1, Relaxed);
    (read, looked, mirrored, waited)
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
                super::host::record_views::note_sync_thread();
                let mut page_bytes: Vec<u8> = Vec::new();
                loop {
                    std::thread::sleep(rest());
                    // Off (an A/B phase): the worker does all of it.
                    if on() {
                        if share() {
                            pass_shared(&mut page_bytes);
                        } else {
                            pass(&mut page_bytes);
                        }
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
    let _work = WORK.write().unwrap_or_else(|e| e.into_inner());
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

/// Tests: one pass of the thread with [`share`].
#[cfg(test)]
pub(super) fn pass_shared_now() {
    RUNS.store(true, Relaxed);
    pass_shared(&mut Vec::new());
}

/// Tests: the worker's catch-up with [`share`] (no epoch counted).
#[cfg(test)]
pub(super) fn catch_up_shared_now() {
    RUNS.store(true, Relaxed);
    catch_up_shared(&mut Vec::new());
}

/// Before a submission (the worker): what changed since the thread's last
/// taking, and what it took and has not looked at, looked at now.
pub(super) fn catch_up() {
    budget!(SyncCatchUp);
    start();
    let began = Instant::now();
    let mut page_bytes: Vec<u8> = Vec::new();
    let (read, looked, mirrored, waited) = if share() {
        catch_up_shared(&mut page_bytes)
    } else {
        let _work = WORK.write().unwrap_or_else(|e| e.into_inner());
        let waited = since(began);
        take_all();
        let pages: Vec<Page> = PENDING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pages
            .drain(..)
            .collect();
        let (read, looked, mirrored) = look(&pages, &mut page_bytes);
        (read, looked, mirrored, waited)
    };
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
        "the heap sync's thread (VICTORY_SYNC_THREAD={}) per frame: {:.1} passes, {:.1} pages, {:.0} records mirrored, {:.2} ms at work, {:.2} ms waiting for the worker; the worker's catch-ups: {:.1}, {:.1} pages, {:.0} records mirrored, {:.2} ms in all, {:.2} ms of it waiting for the thread; {:.1} pages looked at again for the same submission; the sync in all (thread at work + catch-ups) {:.2} ms; VICTORY_SYNC_SHARE={}: {:.1} waits for a page the thread had in hand",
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
        u8::from(share()),
        s[11],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A page is claimed by one at a time: a second range of a page being
    /// looked at waits, the next page does not.
    #[test]
    fn a_page_being_looked_at_is_claimed_by_no_one_else() {
        let page = crate::watch::PAGE;
        let mut queue = Queue {
            pages: VecDeque::from([(1, 0, 0, 16), (1, 0, 32, 48), (1, 0, page, page + 16)]),
            busy: Vec::new(),
        };
        assert_eq!(claim(&mut queue), Some((1, 0, 0, 16)));
        assert_eq!(claim(&mut queue), Some((1, 0, page, page + 16)));
        assert_eq!(claim(&mut queue), None);
        queue.busy.retain(|&b| b != (1, 0));
        assert_eq!(claim(&mut queue), Some((1, 0, 32, 48)));
        assert!(queue.pages.is_empty());
    }

    /// The worker's catch-up with the switch ends only when the page the
    /// thread has in hand is looked at.
    #[test]
    fn the_shared_catch_up_waits_for_the_page_in_hand() {
        // A heap never registered: looking at its page passes over it.
        let in_hand: Page = (usize::MAX - 64, 0, 0, 16);
        PENDING.lock().unwrap().busy.push(key(&in_hand));
        let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let worker = {
            let done = done.clone();
            std::thread::spawn(move || {
                catch_up_shared(&mut Vec::new());
                done.store(true, Relaxed);
            })
        };
        std::thread::sleep(Duration::from_millis(100));
        assert!(
            !done.load(Relaxed),
            "the catch-up ended with a page in hand"
        );
        release(&in_hand);
        worker.join().unwrap();
        assert!(done.load(Relaxed));
        assert!(PENDING.lock().unwrap().busy.is_empty());
    }
}
