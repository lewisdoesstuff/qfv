//! Storage workers for reads that have waited too long
//! (`VICTORY_DSTORAGE_LATE`, on unless `0`; flips in-run by A/B lap).
//!
//! **Why.** The title streams in bursts of 2,000 to 4,000 reads, and to
//! inflate one takes about 0.3 s of a processor. The workers run below the
//! title's job threads (`super::below_normal`), which keep every processor
//! of a 6-core PC busy, so most of a burst waited for the moments in which
//! they leave one (12-23, 5600X, 1080p drive: 160-200 ms from Submit to the
//! start in the mean and 1-2 s for the last ones; 0.2-1 s in the mean and up
//! to 4.6 s after a jump of the camera), and cars, signs and lamps stood
//! there unfinished meanwhile. With all the workers at the title's level
//! (`VICTORY_DSTORAGE_PRIORITY=2`) the mean was 60 ms, but each burst took
//! four processors from the title at once, and p90 of the frames rose by
//! 2 ms.
//!
//! **What.** These workers run above the others and sleep until a read has waited for a while, each one longer than the one
//! before ([`LATE_MS`]). Then they run reads, in the scheduler's order like
//! the others, until none waits that long. So a long queue gets more
//! processors than a short one, and a read that comes alone never meets
//! them. They count against the bound on decodes
//! (`super::active_max`) but do not wait for it: the workers that fill the
//! bound may be the ones without a processor.
//!
//! **Their level** (`VICTORY_DSTORAGE_LATE_PRIO`, `1` unless set; an in-run
//! comparison flips between 1, on, and 2, off). Up to v0.4.1 it was that of
//! the title's job threads and of the threads that record its command lists
//! (`THREAD_PRIORITY_HIGHEST`, `2`): a burst was sure of a processor, and took
//! it from the recording that the frame waits for. One below, it goes before
//! all but those.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::{Lanes, Scheduler, prof, run};

/// `VICTORY_DSTORAGE_HOL_RESCUE` (on unless `0`): prevents a `below_normal`
/// normal worker holding `lane.running.first()` or `lane.flushing = true` from
/// being starved for seconds by the title's prio-10 threads and `dstorage late`
/// (prio-9) after `ceiling::raise` drops back to `-1` and clears Windows' wake
/// boost. Boosts normal workers to [`level`] during `settle()`, when starting
/// an already-late read, or once a running read exceeds [`RESCUE_MS`].
pub(super) fn hol_rescue_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_DSTORAGE_HOL_RESCUE").map_or(true, |v| v.trim() != "0")
    })
}

/// How old a read running on a normal (`below_normal`) worker may get before
/// worker 0 boosts that worker to [`level`] (`+1`) so it does not head-of-line
/// block `flush_statuses` behind it.
const RESCUE_MS: u64 = 80;
/// How old a read running on a normal worker may get before worker 0 escalates
/// it to [`urgent_level`] (`+2`, matching the title's threads) so a 6-core CPU
/// pegged at priority 10 cannot starve a streaming burst for seconds.
const URGENT_RESCUE_MS: u64 = 250;

/// Monotonic origin for `NormalWorker::submitted_us`.
static EPOCH: OnceLock<Instant> = OnceLock::new();

fn since_epoch_us(t: Instant) -> u64 {
    let origin = *EPOCH.get_or_init(Instant::now);
    (t.saturating_duration_since(origin).as_micros() as u64).max(1)
}

fn now_epoch_us() -> u64 {
    since_epoch_us(Instant::now())
}

struct NormalWorker {
    /// Real duplicated thread `HANDLE` (Windows), or 0 if unavailable.
    handle: usize,
    /// `since_epoch_us(job.submitted)` while running a job, 0 when idle.
    submitted_us: AtomicU64,
    /// Raised to [`level`] (by `settle`, a late start, or `rescue_stalled`).
    boosted: AtomicBool,
}

static NORMAL_WORKERS: Mutex<Vec<Arc<NormalWorker>>> = Mutex::new(Vec::new());
static RESCUED: AtomicU64 = AtomicU64::new(0);
static SETTLE_BOOSTS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static THIS_NORMAL: RefCell<Option<Arc<NormalWorker>>> = const { RefCell::new(None) };
}

/// Registers the calling normal (`below_normal`) worker thread so
/// [`rescue_stalled`] and [`boost_for_settle`] can lift it when it holds the
/// head of a queue.
pub(super) fn register_normal_worker() {
    let _ = EPOCH.get_or_init(Instant::now);
    #[cfg(windows)]
    let handle = {
        use windows_sys::Win32::Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE};
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentThread};
        let mut dup: HANDLE = std::ptr::null_mut();
        // SAFETY: duplicating our own thread pseudo-handle into this process.
        let ok = unsafe {
            let proc = GetCurrentProcess();
            DuplicateHandle(
                proc,
                GetCurrentThread(),
                proc,
                &raw mut dup,
                0,
                0,
                DUPLICATE_SAME_ACCESS,
            )
        };
        if ok != 0 { dup as usize } else { 0 }
    };
    #[cfg(not(windows))]
    let handle = 0usize;
    let slot = Arc::new(NormalWorker {
        handle,
        submitted_us: AtomicU64::new(0),
        boosted: AtomicBool::new(false),
    });
    NORMAL_WORKERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(Arc::clone(&slot));
    THIS_NORMAL.with_borrow_mut(|cell| *cell = Some(slot));
}

/// Guard held across a job on a worker outside `Scheduler`'s lock (`Ceiling`
/// depth == 0): records `submitted` for [`rescue_stalled`], boosts immediately
/// if the job is already late, or restores the worker's base priority if a
/// previous job/settle boosted it.
pub(super) struct NormalJobGuard(Option<Arc<NormalWorker>>);

impl NormalJobGuard {
    pub(super) fn start(submitted: Instant) -> NormalJobGuard {
        if !hol_rescue_on() {
            return NormalJobGuard(None);
        }
        let slot = THIS_NORMAL.with_borrow(|c| c.clone());
        let Some(slot) = slot else {
            return NormalJobGuard(None);
        };
        slot.submitted_us
            .store(since_epoch_us(submitted), Ordering::Release);
        let base = super::worker_base_level();
        let want = level();
        if base < want {
            if submitted.elapsed() >= Duration::from_millis(LATE_MS[0]) {
                if !slot.boosted.swap(true, Ordering::AcqRel) {
                    set_level(want);
                }
            } else if slot.boosted.swap(false, Ordering::AcqRel) {
                set_level(base);
            }
        }
        NormalJobGuard(Some(slot))
    }
}

impl Drop for NormalJobGuard {
    fn drop(&mut self) {
        if let Some(slot) = &self.0 {
            slot.submitted_us.store(0, Ordering::Release);
        }
    }
}

/// Raises a normal worker to [`level`] while it holds `lane.flushing = true`
/// inside `Scheduler::settle` (called right after `drop(lanes)`, when `Ceiling`
/// depth == 0). No-op on `late` workers and title threads.
pub(super) fn boost_for_settle() {
    if !hol_rescue_on() {
        return;
    }
    let base = super::worker_base_level();
    let want = level();
    if base >= want {
        return;
    }
    THIS_NORMAL.with_borrow(|c| {
        let Some(slot) = c.as_ref() else {
            return;
        };
        if !slot.boosted.swap(true, Ordering::AcqRel) {
            set_level(want);
            SETTLE_BOOSTS.fetch_add(1, Relaxed);
        }
    });
}

/// Scans normal workers and boosts any whose in-flight read has been waiting
/// longer than [`RESCUE_MS`] so `dstorage late` cannot starve the worker
/// holding `lane.running.first()`.
fn rescue_stalled() {
    rescue_stalled_at(now_epoch_us());
}

fn rescue_stalled_at(now: u64) {
    if !hol_rescue_on() || !victory_gpu::dstorage_late() {
        return;
    }
    let base = super::worker_base_level();
    let want_soft = level();
    let want_urgent = urgent_level();
    if base >= want_urgent {
        return;
    }
    let workers = NORMAL_WORKERS.lock().unwrap_or_else(|e| e.into_inner());
    for w in workers.iter() {
        let since = w.submitted_us.load(Ordering::Acquire);
        if since == 0 {
            continue;
        }
        let age_us = now.saturating_sub(since);
        let want = if age_us >= URGENT_RESCUE_MS * 1000 {
            want_urgent
        } else if age_us >= RESCUE_MS * 1000 {
            want_soft
        } else {
            continue;
        };
        if w.handle == 0 || (want <= want_soft && w.boosted.load(Ordering::Acquire)) {
            continue;
        }
        #[cfg(windows)]
        {
            use windows_sys::Win32::Foundation::HANDLE;
            use windows_sys::Win32::System::Threading::{GetThreadPriority, SetThreadPriority};
            const THREAD_PRIORITY_ERROR_RETURN: i32 = i32::MAX;
            // SAFETY: real thread handle duplicated for this process's worker
            // thread, which lives for the duration of the process.
            unsafe {
                let cur = GetThreadPriority(w.handle as HANDLE);
                if cur != THREAD_PRIORITY_ERROR_RETURN
                    && cur < want
                    && SetThreadPriority(w.handle as HANDLE, want) != 0
                {
                    w.boosted.store(true, Ordering::Release);
                    RESCUED.fetch_add(1, Relaxed);
                }
            }
        }
    }
}

/// How long after the title's Submit a read is late, for each worker. The
/// first two (50 / 150 ms) run at [`level`] (`+1`) so normal frames stay
/// protected; the last two (250 / 500 ms) escalate to [`urgent_level`] (`+2`,
/// matching the title's threads) so a driving burst cannot starve to 1–2.7 s
/// behind 10+ busy cores on a 6-core CPU.
const LATE_MS: [u64; MOST] = [50, 150, 250, 500];
/// First late worker index that escalates to [`urgent_level`].
const URGENT_FROM: usize = 2;
/// Workers at most.
const MOST: usize = 4;
/// The shortest sleep between two looks: also when a late read finds no room
/// in the staging buffer.
const AGAIN: Duration = Duration::from_millis(2);

/// Their level relative to the process's (`VICTORY_DSTORAGE_LATE_PRIO`).
const PRIO: &str = "VICTORY_DSTORAGE_LATE_PRIO";

/// `VICTORY_DSTORAGE_LATE_URGENT` (on unless `0`): allows workers `2..MOST`
/// (aged >= 250 / 500 ms) and >= 250 ms `hol_rescue` to escalate to
/// `THREAD_PRIORITY_HIGHEST` (`+2`), matching the title's threads, so severe
/// driving bursts do not stall the streaming ring for seconds.
fn urgent_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_DSTORAGE_LATE_URGENT").map_or(true, |v| v.trim() != "0")
    })
}

/// Priority for severe stalls (`workers[2..]` and `>= 250 ms` HOL rescue).
fn urgent_level() -> i32 {
    let base = level();
    if urgent_on() && base >= 1 { 2 } else { base }
}

/// Priority for late worker `i`.
fn worker_level(i: usize) -> i32 {
    if i >= URGENT_FROM {
        urgent_level()
    } else {
        level()
    }
}

/// [`PRIO`]'s reading: `THREAD_PRIORITY_NORMAL` to `THREAD_PRIORITY_HIGHEST`,
/// `THREAD_PRIORITY_ABOVE_NORMAL` unless it is one of them.
fn level_from(value: Option<&str>) -> i32 {
    match value.map(str::trim) {
        Some("0") => 0,
        Some("2") => 2,
        _ => 1,
    }
}

/// The workers' level now.
fn level() -> i32 {
    static ASKED: OnceLock<i32> = OnceLock::new();
    match victory_gpu::ab_switched(PRIO) {
        Some(on) => level_from(Some(if on { "1" } else { "2" })),
        None => *ASKED.get_or_init(|| level_from(std::env::var(PRIO).ok().as_deref())),
    }
}

/// Reads each worker ran since the 10 s line.
static TAKEN: [AtomicU64; MOST] = [const { AtomicU64::new(0) }; MOST];

/// How many reads each worker ran since the last call, as `a/b/c/d`, and the
/// workers' level.
pub(super) fn taken() -> String {
    let taken = TAKEN.each_ref().map(|t| t.swap(0, Relaxed).to_string());
    let rescued = RESCUED.swap(0, Relaxed);
    let settles = SETTLE_BOOSTS.swap(0, Relaxed);
    format!(
        "{} late_prio={:+} hol_rescued={} settle_boosts={}",
        taken.join("/"),
        level(),
        rescued,
        settles
    )
}

/// Starts them: as many as may decode at once.
pub(super) fn start(scheduler: &'static Scheduler) {
    use victory_mem::cpu::{Pool, threads};
    let n = match threads(Pool::DstorageActiveMax) {
        0 => MOST,
        n => n.min(MOST),
    };
    for i in 0..n {
        if let Err(e) = std::thread::Builder::new()
            .name(format!("dstorage late {i}"))
            .spawn(move || work(scheduler, i))
        {
            tracing::warn!("dstorage: no worker {i} for late reads: {e}");
        }
    }
}

/// How long until a read submitted at `oldest` is `late`, at `now`: zero if
/// it is, and half of `late` if none waits (no Submit has to wake these
/// workers).
fn left(oldest: Option<Instant>, now: Instant, late: Duration) -> Duration {
    oldest.map_or(late / 2, |at| {
        late.saturating_sub(now.saturating_duration_since(at))
    })
}

impl Lanes {
    /// When the read that waits longest was submitted.
    fn oldest(&self) -> Option<Instant> {
        self.lanes
            .values()
            .filter_map(|l| l.read_at.front().copied())
            .min()
    }
}

/// The calling worker at `level`.
fn set_level(level: i32) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
        // SAFETY: a plain call on our own thread's pseudo-handle.
        unsafe { SetThreadPriority(GetCurrentThread(), level) };
    }
    #[cfg(not(windows))]
    let _ = level;
}

/// Worker `i`.
fn work(scheduler: &'static Scheduler, i: usize) {
    let mut at = None;
    prof::worker();
    let late = Duration::from_millis(LATE_MS[i]);
    loop {
        // (Before the lock, which raises the thread while it is held.)
        let want = worker_level(i);
        if at != Some(want) {
            set_level(want);
            at = Some(want);
        }
        if i == 0 {
            rescue_stalled();
        }
        let mut lanes = scheduler.lock();
        let mut wait = late / 2;
        while victory_gpu::dstorage_late() {
            wait = left(lanes.oldest(), Instant::now(), late);
            if !wait.is_zero() {
                break;
            }
            let Some(job) = lanes.start() else {
                break;
            };
            TAKEN[i].fetch_add(1, Relaxed);
            lanes = run(scheduler, lanes, job);
            if i == 0 {
                rescue_stalled();
            }
        }
        drop(lanes);
        std::thread::sleep(wait.clamp(AGAIN, late / 2));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_level_is_below_the_recording_threads_unless_asked() {
        for (value, level) in [
            (None, 1),
            (Some(""), 1),
            (Some("1"), 1),
            (Some(" 2 "), 2),
            (Some("0"), 0),
            (Some("15"), 1),
        ] {
            assert_eq!(level_from(value), level, "{value:?}");
        }
    }

    #[test]
    fn a_read_is_late_after_its_workers_time() {
        let now = Instant::now();
        let ms = Duration::from_millis;
        let ago = |t| Some(now - ms(t));
        assert_eq!(left(None, now, ms(50)), ms(25));
        assert_eq!(left(ago(0), now, ms(50)), ms(50));
        assert_eq!(left(ago(20), now, ms(50)), ms(30));
        assert_eq!(left(ago(50), now, ms(50)), Duration::ZERO);
        assert_eq!(left(ago(50), now, ms(200)), ms(150));
        assert_eq!(left(ago(5000), now, ms(800)), Duration::ZERO);
    }

    #[test]
    fn urgent_escalation_only_lifts_severe_late_workers() {
        assert_eq!(worker_level(0), level());
        assert_eq!(worker_level(1), level());
        assert_eq!(worker_level(2), urgent_level());
        assert_eq!(worker_level(3), urgent_level());
        if urgent_on() && level() >= 1 {
            assert_eq!(worker_level(2), 2);
        }
    }

    #[test]
    fn hol_rescue_lifts_stalled_normal_worker_and_restores_on_fresh_job() {
        let _ = EPOCH.get_or_init(Instant::now);
        let handle = std::thread::spawn(|| {
            super::super::below_normal();
            register_normal_worker();
            let base = super::super::worker_base_level();
            let want = level();
            if base >= want {
                return;
            }
            let g1 = NormalJobGuard::start(Instant::now());
            let slot = THIS_NORMAL.with_borrow(|c| c.clone()).unwrap();
            assert!(!slot.boosted.load(Ordering::Acquire));
            let since = slot.submitted_us.load(Ordering::Acquire);
            assert_ne!(since, 0);
            rescue_stalled_at(since + (RESCUE_MS + 20) * 1000);
            assert!(
                slot.boosted.load(Ordering::Acquire),
                "stalled worker rescued"
            );
            drop(g1);
            assert_eq!(slot.submitted_us.load(Ordering::Acquire), 0);
            let g2 = NormalJobGuard::start(Instant::now());
            assert!(
                !slot.boosted.load(Ordering::Acquire),
                "restored on fresh job"
            );
            boost_for_settle();
            assert!(slot.boosted.load(Ordering::Acquire), "boosted for settle");
            drop(g2);
        });
        handle.join().unwrap();
    }
}
