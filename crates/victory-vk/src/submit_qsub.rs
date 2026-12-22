//! H24 (`VICTORY_VK_QSUB_ASYNC`, on by default; `=0` / `off` off): the
//! release's `vkQueueSubmit2` calls (title batches and the VRAM ring's DMA
//! on the copy lane) run on their own `vk-qsub` thread, in the order the
//! submitter decided them, while `vk-pipe-submit` goes on to the next
//! release's memory half (run 2420: ~5,000 calls / 10 s, ~0.28 ms each,
//! ~4-5 ms a frame of `vk-pipe-submit`'s serial work).
//!
//! **Why it is sound** (the submitter's invariants, `submit.rs`):
//! - **One FIFO, one thread.** Jobs are pushed only under the submitter's
//!   lock `st`, in exactly the order the synchronous code called
//!   `vkQueueSubmit2`, and one thread submits them in that order on every
//!   queue. Every timeline value is signalled by a submission made after
//!   that of every value it waits on (a wait names a value already in the
//!   FIFO ahead of it, or one Vulkan has), so there is never a wait before
//!   its signal, on one queue or across queues, and each timeline's values
//!   are submitted in increasing order, as before.
//! - **`State::sent` means "in the FIFO".** Every reader of it either goes
//!   through the FIFO (later releases, the ring DMA), waits on the host
//!   (`vkWaitSemaphores` may wait for a value not yet submitted: the
//!   worker submits it without the submitter or the title, so the wait
//!   ends by itself), or **drains** the FIFO first under `st` before it
//!   touches a queue itself: the sparse binds inside `MemRelease::before`
//!   (their `reserve`), `run_item` (copy-backs), `with_queue`, `with_idle`.
//!   Under `st` nothing new is pushed, so a drain ends.
//! - **Locks.** The worker takes only the lanes' queue locks (`gfx_queue`,
//!   the compute and transfer queues' leaf locks) and the present queue's,
//!   never `st`; no thread holds a lane lock while it waits for the FIFO or
//!   for a value in it. So draining under `st` cannot deadlock.
//! - **Lifetimes.** Command buffers and scratch pools are recycled through
//!   `Retire` once their value has completed, which needs their submission:
//!   nothing a queued job names is freed or reset before it runs.
//! - **Flips.** A flip goes to the `vk-present` thread through the FIFO,
//!   right behind the submission that signals its binary semaphore, so a
//!   present never waits on a semaphore whose signal is not yet submitted.
//!   H26: the flip is announced to the present queue when it is pushed
//!   here (`wait_presents_issued` counts it) and abandoned if dropped.
//! - **Failures.** A failed submission is parked here and folded into
//!   `st.failed` by the next pump or drain; every later job is dropped
//!   unsubmitted (it may wait on the failed one), as the synchronous path
//!   failed the submitter for good.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};
#[cfg(test)]
use std::time::Duration;
use std::time::Instant;

/// Whether the release's submissions go to the `vk-qsub` thread
/// (`VICTORY_VK_QSUB_ASYNC`, read once; tests force it per submitter).
pub(crate) fn qsub_async_env() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("VICTORY_VK_QSUB_ASYNC")
                .as_deref()
                .map(str::trim),
            Ok("0") | Ok("off")
        )
    })
}

/// H29 (`VICTORY_VK_QSUB_COALESCE`, on by default; `=0` / `off` off): the
/// worker takes the jobs queued right behind the one in hand that go to the
/// same queue (up to [`COALESCE_MAX`], never past another queue's job or a
/// flip) and gives them to Vulkan in **one** `vkQueueSubmit2` whose submit
/// infos are theirs, in FIFO order (run 2420: ~4,400 calls / 10 s, ~13 a
/// frame, ~0.24 ms each).
///
/// **Why it is sound.** The infos of one call are submitted in their order
/// on that one queue, exactly as the separate calls were: each info's waits
/// name values signalled by an earlier info of the call or by a submission
/// made before it (the FIFO's order, module notes), so there is still never
/// a wait before its signal, and every timeline's values are still
/// submitted in increasing order. Only jobs already queued are joined: the
/// first job in hand never waits for a later one. Nothing else reads a job
/// before it is submitted (drains wait for the whole FIFO), and a failed
/// call fails the jobs it carried, as the first failure of a run of
/// separate calls failed every job after it.
pub(crate) fn qsub_coalesce_max() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        match std::env::var("VICTORY_VK_QSUB_COALESCE")
            .as_deref()
            .map(str::trim)
        {
            Ok("0") | Ok("off") => 1,
            _ => COALESCE_MAX,
        }
    })
}

/// The most jobs one coalesced `vkQueueSubmit2` carries.
pub(crate) const COALESCE_MAX: usize = 16;

/// H29: `[calls that carried more than one job, jobs those calls carried]`
/// (the 10 s line's `joined=`).
pub(crate) static QSUB_JOINED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The 10 s line's counters: `[jobs, submits, flips, drains, ns drained,
/// ns in vkQueueSubmit2 (all jobs), ns waiting for the lane locks, peak
/// depth, jobs dropped after a failure]`.
pub(crate) static QSUB_DIAG: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
/// `VICTORY_VK_QSUB_BINDS`: sparse binds made on the thread (the 10 s line's
/// `binds=`).
pub(crate) static QSUB_BINDS: AtomicU64 = AtomicU64::new(0);
pub(crate) const D_JOBS: usize = 0;
pub(crate) const D_SUBMITS: usize = 1;
pub(crate) const D_FLIPS: usize = 2;
pub(crate) const D_DRAINS: usize = 3;
pub(crate) const D_DRAIN_NS: usize = 4;
pub(crate) const D_CALL_NS: usize = 5;
pub(crate) const D_LOCK_NS: usize = 6;
pub(crate) const D_PEAK: usize = 7;
pub(crate) const D_DROPPED: usize = 8;

/// H26 (Part 3), the drains by call site: the sparse binds' `reserve`
/// inside the memory half, `run_item` (copy-backs and other items),
/// `drain_presents` (`with_idle`, `with_queue` on graphics), `with_queue`,
/// a pump's flips with no present thread, anything else. `[drains, ns]`.
pub(crate) const DS_BIND: usize = 0;
pub(crate) const DS_ITEM: usize = 1;
pub(crate) const DS_PRESENTS: usize = 2;
pub(crate) const DS_QUEUE: usize = 3;
pub(crate) const DS_PUMP: usize = 4;
#[cfg(test)]
pub(crate) const DS_OTHER: usize = 5;
/// H35a: a bind that is no remap, drained only to the last job on the
/// transfer queue or timeline (`submit::bind_drain_part`).
pub(crate) const DS_BIND_PART: usize = 6;
const DS_NAMES: [&str; 7] = [
    "bind",
    "item",
    "presents",
    "queue",
    "pump",
    "other",
    "bind_part",
];
static DRAIN_SITES: [[AtomicU64; 2]; 7] = [const { [const { AtomicU64::new(0) }; 2] }; 7];
/// H35a: bind drains [`QsubQueue::drain_to`] found with nothing to wait for
/// (the transfer jobs had run; the whole drain would have waited).
static BIND_PART_FREE: AtomicU64 = AtomicU64::new(0);

/// The 10 s line's text (and zeroes the counters).
pub(crate) fn take_report(on: bool) -> String {
    let by: Vec<String> = DRAIN_SITES
        .iter()
        .zip(DS_NAMES)
        .map(|(c, name)| {
            let n = c[0].swap(0, Ordering::Relaxed);
            let ns = c[1].swap(0, Ordering::Relaxed);
            format!("{name}:{n}:{:.1}ms", ns as f64 / 1e6)
        })
        .collect();
    let d: [u64; 9] = std::array::from_fn(|i| QSUB_DIAG[i].swap(0, Ordering::Relaxed));
    let j: [u64; 2] = std::array::from_fn(|i| QSUB_JOINED[i].swap(0, Ordering::Relaxed));
    format!(
        "on={on} jobs={} submits={} flips={} drains={} drain_ms={:.1} call_ms={:.0} lock_ms={:.1} peak={} dropped={} joined={}/{} drains_by={} bind_part_free={} binds={} qsub_binds={}",
        d[D_JOBS],
        d[D_SUBMITS],
        d[D_FLIPS],
        d[D_DRAINS],
        d[D_DRAIN_NS] as f64 / 1e6,
        d[D_CALL_NS] as f64 / 1e6,
        d[D_LOCK_NS] as f64 / 1e6,
        d[D_PEAK],
        d[D_DROPPED],
        j[0],
        j[1],
        by.join("/"),
        BIND_PART_FREE.swap(0, Ordering::Relaxed),
        QSUB_BINDS.swap(0, Ordering::Relaxed),
        crate::mem::sparse::qsub_binds_on()
    )
}

struct QState<T> {
    items: VecDeque<T>,
    /// Jobs pushed, and jobs finished (run or dropped). Sequence numbers
    /// are 1-based: job `n` is finished once `done >= n`.
    pushed: u64,
    done: u64,
    stop: bool,
    /// The worker has exited (stopped or panicked): nobody waits on it.
    dead: bool,
    /// A job failed: every later one is dropped (`run`).
    failed: bool,
    /// The first failure, until the submitter takes it.
    parked: Option<String>,
}

/// The FIFO between the submitter (pushes under `st`) and `vk-qsub`.
pub(crate) struct QsubQueue<T> {
    st: Mutex<QState<T>>,
    cv: Condvar,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

impl<T> QsubQueue<T> {
    pub(crate) fn new() -> QsubQueue<T> {
        QsubQueue {
            st: Mutex::new(QState {
                items: VecDeque::new(),
                pushed: 0,
                done: 0,
                stop: false,
                dead: false,
                failed: false,
                parked: None,
            }),
            cv: Condvar::new(),
        }
    }

    /// Queues one job (never blocks). Returns its sequence number. A job
    /// pushed to a dead worker is dropped at once (counted finished).
    pub(crate) fn push(&self, job: T) -> u64 {
        let mut g = lock(&self.st);
        g.pushed += 1;
        let n = g.pushed;
        if g.dead {
            g.done = g.pushed;
            QSUB_DIAG[D_DROPPED].fetch_add(1, Ordering::Relaxed);
            drop(g);
            drop(job);
            self.cv.notify_all();
            return n;
        }
        g.items.push_back(job);
        QSUB_DIAG[D_JOBS].fetch_add(1, Ordering::Relaxed);
        QSUB_DIAG[D_PEAK].fetch_max(g.items.len() as u64, Ordering::Relaxed);
        drop(g);
        self.cv.notify_all();
        n
    }

    /// Pushed and not yet finished.
    pub(crate) fn backlog(&self) -> u64 {
        let g = lock(&self.st);
        g.pushed - g.done
    }

    /// Blocks until job `seq` (and so every job before it) has finished, or
    /// the worker is gone, or `limit` ran out. Returns the ns waited. (H26:
    /// the title's hand-off counts announced flips instead.)
    #[cfg(test)]
    pub(crate) fn wait_seq(&self, seq: u64, limit: Duration) -> u64 {
        let t0 = Instant::now();
        let mut g = lock(&self.st);
        while g.done < seq && !g.dead {
            let left = limit.saturating_sub(t0.elapsed());
            if left.is_zero() {
                break;
            }
            g = self
                .cv
                .wait_timeout(g, left)
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
        t0.elapsed().as_nanos() as u64
    }

    /// Blocks until every pushed job has finished (or the worker is gone).
    /// No limit: the caller (under `st`) is about to use a queue itself. The
    /// worker takes no lock the caller may hold, so this always ends.
    /// Returns the ns waited (0 when nothing was queued).
    #[cfg(test)]
    pub(crate) fn drain(&self) -> u64 {
        self.drain_at(DS_OTHER)
    }

    /// [`drain`](Self::drain) from call site `site` (`DS_*`, the 10 s
    /// line's `drains_by`).
    pub(crate) fn drain_at(&self, site: usize) -> u64 {
        let mut g = lock(&self.st);
        if g.done >= g.pushed || g.dead {
            return 0;
        }
        let t0 = Instant::now();
        while g.done < g.pushed && !g.dead {
            g = self.cv.wait(g).unwrap_or_else(|p| p.into_inner());
        }
        drop(g);
        let ns = t0.elapsed().as_nanos() as u64;
        QSUB_DIAG[D_DRAINS].fetch_add(1, Ordering::Relaxed);
        QSUB_DIAG[D_DRAIN_NS].fetch_add(ns, Ordering::Relaxed);
        if let Some(c) = DRAIN_SITES.get(site) {
            c[0].fetch_add(1, Ordering::Relaxed);
            c[1].fetch_add(ns, Ordering::Relaxed);
        }
        ns
    }

    /// H35a: blocks until job `seq` (and every job before it) has finished
    /// (or the worker is gone); the jobs behind it may still be queued.
    /// Counted under call site `site`. Returns the ns waited (0 when it had
    /// run; counted as free when jobs were still queued behind it).
    pub(crate) fn drain_to(&self, seq: u64, site: usize) -> u64 {
        let mut g = lock(&self.st);
        if g.done >= seq || g.dead {
            if g.done < g.pushed && !g.dead {
                BIND_PART_FREE.fetch_add(1, Ordering::Relaxed);
            }
            return 0;
        }
        let t0 = Instant::now();
        while g.done < seq && !g.dead {
            g = self.cv.wait(g).unwrap_or_else(|p| p.into_inner());
        }
        drop(g);
        let ns = t0.elapsed().as_nanos() as u64;
        QSUB_DIAG[D_DRAINS].fetch_add(1, Ordering::Relaxed);
        QSUB_DIAG[D_DRAIN_NS].fetch_add(ns, Ordering::Relaxed);
        if let Some(c) = DRAIN_SITES.get(site) {
            c[0].fetch_add(1, Ordering::Relaxed);
            c[1].fetch_add(ns, Ordering::Relaxed);
        }
        ns
    }

    /// The first failure, once.
    pub(crate) fn take_failed(&self) -> Option<String> {
        lock(&self.st).parked.take()
    }

    /// Snapshot of any parked failure without consuming it (diagnostics / hang dump).
    pub(crate) fn peek_failed(&self) -> Option<String> {
        lock(&self.st).parked.clone()
    }

    /// The worker runs what is queued, then exits.
    pub(crate) fn stop(&self) {
        lock(&self.st).stop = true;
        self.cv.notify_all();
    }

    /// The worker's next job (FIFO) and, behind it (H29), the queued jobs
    /// `join` accepts (each against the one before it), up to `max` in all;
    /// and whether an earlier one failed. Never waits for a job beyond the
    /// first. `None` once stopped and empty.
    fn pop_run(&self, max: usize, join: &impl Fn(&T, &T) -> bool) -> Option<(Vec<T>, bool)> {
        let mut g = lock(&self.st);
        loop {
            if let Some(first) = g.items.pop_front() {
                let mut run = vec![first];
                if !g.failed {
                    while run.len() < max {
                        let Some(next) = g.items.front() else { break };
                        if !join(run.last().expect("non-empty"), next) {
                            break;
                        }
                        run.push(g.items.pop_front().expect("front was Some"));
                    }
                }
                return Some((run, g.failed));
            }
            if g.stop {
                return None;
            }
            g = self.cv.wait(g).unwrap_or_else(|p| p.into_inner());
        }
    }

    /// `n` jobs finished (one run's: a coalesced call carries several).
    fn finish_n(&self, n: u64, failed: Option<String>) {
        let mut g = lock(&self.st);
        g.done += n;
        if let Some(e) = failed {
            g.failed = true;
            g.parked.get_or_insert(e);
        }
        drop(g);
        self.cv.notify_all();
    }

    fn mark_dead(&self) {
        let mut g = lock(&self.st);
        g.dead = true;
        // Whatever is left is dropped unsubmitted: counted, so nobody waits.
        let left = g.items.len() as u64;
        g.items.clear();
        g.done = g.pushed;
        g.failed = true;
        // A clean stop (nothing left) parks nothing.
        if left > 0 || !g.stop {
            g.parked
                .get_or_insert_with(|| "the vk-qsub thread is gone".into());
        }
        QSUB_DIAG[D_DROPPED].fetch_add(left, Ordering::Relaxed);
        drop(g);
        self.cv.notify_all();
    }
}

/// The `vk-qsub` thread's loop: each job in order through `submit`. After a
/// failure every later job is dropped unsubmitted. Exits once stopped and
/// empty; a panic in `submit` marks the queue dead (waiters go on).
#[cfg(test)]
pub(crate) fn run<T>(q: &QsubQueue<T>, mut submit: impl FnMut(T) -> Result<(), String>) {
    run_coalesced(
        q,
        1,
        |_: &T, _: &T| false,
        |mut jobs| submit(jobs.pop().expect("a run holds a job")),
    )
}

/// H29 ([`qsub_coalesce_max`]): [`run`], taking each job with the queued
/// ones right behind it that `join` accepts (each against the one before
/// it), at most `max` together, through `submit_many` (FIFO order kept
/// inside the run). A run that fails fails every job it carried; after a
/// failure every later job is dropped unsubmitted, as in [`run`].
pub(crate) fn run_coalesced<T>(
    q: &QsubQueue<T>,
    max: usize,
    join: impl Fn(&T, &T) -> bool,
    mut submit_many: impl FnMut(Vec<T>) -> Result<(), String>,
) {
    struct Dead<'a, T>(&'a QsubQueue<T>);
    impl<T> Drop for Dead<'_, T> {
        fn drop(&mut self) {
            self.0.mark_dead();
        }
    }
    let _dead = Dead(q);
    let max = max.max(1);
    while let Some((jobs, failed)) = q.pop_run(max, &join) {
        let n = jobs.len() as u64;
        if failed {
            drop(jobs);
            QSUB_DIAG[D_DROPPED].fetch_add(n, Ordering::Relaxed);
            q.finish_n(n, None);
            continue;
        }
        if n > 1 {
            QSUB_JOINED[0].fetch_add(1, Ordering::Relaxed);
            QSUB_JOINED[1].fetch_add(n, Ordering::Relaxed);
        }
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| submit_many(jobs)));
        match r {
            Ok(r) => q.finish_n(n, r.err()),
            Err(p) => {
                q.finish_n(n, Some("the vk-qsub thread panicked".into()));
                std::panic::resume_unwind(p);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    // H35a: `drain_to` waits for its job and those before it only; the jobs
    // behind it stay queued, and a job already run costs no wait.
    #[test]
    fn vk_cpu_h35a_qsub_drain_to_waits_for_its_job_only() {
        let q = Arc::new(QsubQueue::<u64>::new());
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let (w, g) = (q.clone(), gate.clone());
        let worker = std::thread::spawn(move || {
            run(&w, |n| {
                // Job 3 stands until the gate opens (a submit stuck behind
                // a present's queue lock).
                if n == 3 {
                    let (m, cv) = &*g;
                    let mut open = lock(m);
                    while !*open {
                        open = cv.wait(open).unwrap();
                    }
                }
                Ok(())
            });
        });
        for n in 1..=4 {
            q.push(n);
        }
        // Job 2 runs; 3 stands: drain_to(2) returns, 3 and 4 still queued.
        q.drain_to(2, DS_OTHER);
        assert!(q.backlog() >= 2, "the jobs behind stay queued");
        // A job already run: no wait.
        assert_eq!(q.drain_to(1, DS_OTHER), 0);
        let (m, cv) = &*gate;
        *lock(m) = true;
        cv.notify_all();
        q.drain_to(4, DS_OTHER);
        assert_eq!(q.backlog(), 0);
        q.stop();
        worker.join().unwrap();
        // Once the worker is gone nothing waits.
        assert_eq!(q.drain_to(99, DS_OTHER), 0);
    }

    // H29: a run joins only the queued jobs `join` accepts, in order, up to
    // `max`; a job that does not join starts the next run; the first job
    // never waits for one behind it.
    #[test]
    fn vk_cpu_h29_qsub_coalesce_joins_adjacent_jobs_in_order() {
        let q = Arc::new(QsubQueue::<(u8, u64)>::new());
        // Queue 0: jobs 1-3, queue 1: job 4, queue 0: jobs 5-9 (max 3).
        for (lane, n) in [
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 4),
            (0, 5),
            (0, 6),
            (0, 7),
            (0, 8),
            (0, 9),
        ] {
            q.push((lane, n));
        }
        q.stop();
        let runs = Arc::new(Mutex::new(Vec::<Vec<u64>>::new()));
        let r = runs.clone();
        run_coalesced(
            &q,
            3,
            |a: &(u8, u64), b: &(u8, u64)| a.0 == b.0,
            move |jobs| {
                r.lock().unwrap().push(jobs.iter().map(|j| j.1).collect());
                Ok(())
            },
        );
        assert_eq!(
            *runs.lock().unwrap(),
            vec![vec![1, 2, 3], vec![4], vec![5, 6, 7], vec![8, 9]]
        );
        assert_eq!(q.backlog(), 0);
        assert_eq!(q.take_failed(), None);
    }

    // H29: a failed run fails its jobs; every later job is dropped, and a
    // drain still ends.
    #[test]
    fn vk_cpu_h29_qsub_coalesce_a_failed_run_drops_the_rest() {
        let q = Arc::new(QsubQueue::<u64>::new());
        for n in 1..=6 {
            q.push(n);
        }
        q.stop();
        let seen = Arc::new(Mutex::new(Vec::<Vec<u64>>::new()));
        let s = seen.clone();
        run_coalesced(
            &q,
            2,
            |_: &u64, _: &u64| true,
            move |jobs| {
                let first = jobs[0];
                s.lock().unwrap().push(jobs);
                if first == 3 {
                    Err("run 3-4 failed".into())
                } else {
                    Ok(())
                }
            },
        );
        assert_eq!(*seen.lock().unwrap(), vec![vec![1, 2], vec![3, 4]]);
        assert_eq!(q.take_failed().as_deref(), Some("run 3-4 failed"));
        assert_eq!(q.backlog(), 0);
        q.drain();
    }

    // H29: with the worker running, jobs pushed while it is busy are joined;
    // the pushes' order is kept across runs.
    #[test]
    fn vk_cpu_h29_qsub_coalesce_keeps_push_order_with_a_live_worker() {
        let q = Arc::new(QsubQueue::<u64>::new());
        let log = Arc::new(Mutex::new(Vec::<u64>::new()));
        let w = {
            let (q, log) = (q.clone(), log.clone());
            std::thread::spawn(move || {
                run_coalesced(
                    &q,
                    COALESCE_MAX,
                    |_: &u64, _: &u64| true,
                    |jobs| {
                        std::thread::sleep(Duration::from_micros(200));
                        log.lock().unwrap().extend(jobs);
                        Ok(())
                    },
                )
            })
        };
        for n in 1..=300 {
            q.push(n);
        }
        q.drain();
        assert_eq!(*log.lock().unwrap(), (1..=300).collect::<Vec<_>>());
        q.stop();
        w.join().unwrap();
    }

    fn spawn(
        q: &Arc<QsubQueue<u64>>,
        log: &Arc<Mutex<Vec<u64>>>,
        each: Duration,
        fail_at: Option<u64>,
    ) -> std::thread::JoinHandle<()> {
        let (q, log) = (q.clone(), log.clone());
        std::thread::spawn(move || {
            run(&q, |n| {
                std::thread::sleep(each);
                log.lock().unwrap().push(n);
                if Some(n) == fail_at {
                    Err(format!("job {n} failed"))
                } else {
                    Ok(())
                }
            })
        })
    }

    // Jobs leave in push order, also when several threads push (each push
    // stands for one release under `st`, so pushes are already ordered).
    #[test]
    fn vk_cpu_qsub_keeps_push_order() {
        let q = Arc::new(QsubQueue::new());
        let log = Arc::new(Mutex::new(Vec::new()));
        let w = spawn(&q, &log, Duration::from_micros(50), None);
        let st = Arc::new(Mutex::new(0u64));
        let pushers: Vec<_> = (0..4)
            .map(|_| {
                let (q, st) = (q.clone(), st.clone());
                std::thread::spawn(move || {
                    for _ in 0..50 {
                        let mut s = st.lock().unwrap();
                        *s += 1;
                        let n = q.push(*s);
                        assert_eq!(n, *s, "sequence numbers follow the pushes");
                    }
                })
            })
            .collect();
        for p in pushers {
            p.join().unwrap();
        }
        q.drain();
        assert_eq!(*log.lock().unwrap(), (1..=200).collect::<Vec<_>>());
        assert_eq!(q.backlog(), 0);
        q.stop();
        w.join().unwrap();
    }

    // `drain` under the pushers' lock returns only once the job in the
    // worker's hand has finished; nothing new comes meanwhile.
    #[test]
    fn vk_cpu_qsub_drain_covers_the_job_in_hand() {
        let q = Arc::new(QsubQueue::new());
        let log = Arc::new(Mutex::new(Vec::new()));
        let w = spawn(&q, &log, Duration::from_millis(15), None);
        let st = Mutex::new(());
        for n in 1..=3 {
            q.push(n);
        }
        std::thread::sleep(Duration::from_millis(5));
        {
            let _st = st.lock().unwrap();
            let ns = q.drain();
            assert!(ns > 0);
            assert_eq!(*log.lock().unwrap(), vec![1, 2, 3]);
            assert_eq!(q.backlog(), 0);
        }
        // Nothing queued: no wait.
        assert_eq!(q.drain(), 0);
        q.stop();
        w.join().unwrap();
    }

    // `wait_seq` waits for that job only (later ones may still be queued),
    // and is bounded.
    #[test]
    fn vk_cpu_qsub_wait_seq_waits_up_to_its_job() {
        let q = Arc::new(QsubQueue::new());
        let log = Arc::new(Mutex::new(Vec::new()));
        let w = spawn(&q, &log, Duration::from_millis(10), None);
        let mut seq = 0;
        for n in 1..=6 {
            let s = q.push(n);
            if n == 2 {
                seq = s;
            }
        }
        q.wait_seq(seq, Duration::from_secs(5));
        let ran = log.lock().unwrap().clone();
        assert!(ran.len() >= 2 && ran[..2] == [1, 2], "{ran:?}");
        assert!(ran.len() < 6, "did not wait for the whole queue: {ran:?}");
        // Bounded: a job far ahead returns after the limit.
        let ns = q.wait_seq(1_000, Duration::from_millis(20));
        assert!(ns < 2_000_000_000);
        q.drain();
        q.stop();
        w.join().unwrap();
    }

    // A failure is parked once, and every later job is dropped unsubmitted
    // (it may wait on the failed one); the drain still ends.
    #[test]
    fn vk_cpu_qsub_a_failure_drops_the_rest() {
        let q = Arc::new(QsubQueue::new());
        let log = Arc::new(Mutex::new(Vec::new()));
        let w = spawn(&q, &log, Duration::from_micros(100), Some(2));
        for n in 1..=5 {
            q.push(n);
        }
        q.drain();
        assert_eq!(
            *log.lock().unwrap(),
            vec![1, 2],
            "jobs after the failure ran"
        );
        assert_eq!(q.take_failed().as_deref(), Some("job 2 failed"));
        assert_eq!(q.take_failed(), None);
        assert_eq!(q.backlog(), 0);
        q.stop();
        w.join().unwrap();
    }

    // A worker that is gone (panicked) never leaves a drain or a wait
    // waiting, and later pushes are dropped at once.
    #[test]
    fn vk_cpu_qsub_gone_never_blocks() {
        let q = Arc::new(QsubQueue::<u64>::new());
        let w = {
            let q = q.clone();
            std::thread::spawn(move || {
                run(&q, |n| {
                    if n == 1 {
                        panic!("driver");
                    }
                    Ok(())
                })
            })
        };
        for n in 1..=3 {
            q.push(n);
        }
        assert!(w.join().is_err());
        q.drain();
        assert_eq!(q.backlog(), 0);
        assert!(q.take_failed().is_some());
        let s = q.push(9);
        assert!(q.wait_seq(s, Duration::from_secs(5)) < 1_000_000_000);
        assert_eq!(q.backlog(), 0);
    }

    // Stop runs what is queued, then the worker exits.
    #[test]
    fn vk_cpu_qsub_stop_runs_the_rest() {
        let q = Arc::new(QsubQueue::new());
        let log = Arc::new(Mutex::new(Vec::new()));
        for n in 1..=4 {
            q.push(n);
        }
        q.stop();
        let w = spawn(&q, &log, Duration::from_micros(50), None);
        w.join().unwrap();
        assert_eq!(*log.lock().unwrap(), vec![1, 2, 3, 4]);
        assert_eq!(q.backlog(), 0);
        assert_eq!(q.take_failed(), None, "a clean stop parks nothing");
    }
}
