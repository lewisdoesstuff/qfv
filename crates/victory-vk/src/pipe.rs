//! T2.3: a bounded pipelined submit queue (`MASTER-60FPS-PLAN-2026-12-08.md`
//! §4 T2.3; the glue is `victory-gpu`'s `vkq::coalesce::pipe`).
//!
//! One worker thread runs jobs in push order. A *flush* job (a coalesced
//! `ExecuteCommandLists` batch: `release`, `vkQueueSubmit2`, `after`) may be
//! in flight at most `depth` at a time (1 in the glue): pushing another
//! waits until the previous one has finished, so the title runs at most one
//! flush ahead and nothing piles up across frames (the old
//! `VICTORY_VK_ASYNC_SUBMIT` FIFO ran unbounded ahead: run 1581, +1.4 GB).
//! A *light* job (a queue `Signal` that must stay behind the flushes given
//! before it) never waits for room.
//!
//! [`PipeQueue::drain`] is the barrier: it returns once every job pushed
//! before the call has run. A job that fails or panics does not stop the
//! worker; its error is kept and handed to the next `push` or `drain`
//! caller (to log). Called on the worker itself (a job's nested call),
//! `push` runs the job inline and `drain` returns at once, so the worker
//! never waits for itself. Dropping the queue runs what is queued, then
//! joins the worker.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{JoinHandle, ThreadId};
use std::time::Instant;

/// A job: `Err` is logged by whoever next pushes or drains.
pub type PipeJob = Box<dyn FnOnce() -> Result<(), String> + Send>;

/// Cumulative counters (the glue logs differences every 10 s).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipeStats {
    /// Flush jobs pushed.
    pub flushes: u64,
    /// Light jobs pushed.
    pub light: u64,
    /// Flush jobs that had to wait for room (depth reached).
    pub waited: u64,
    /// Drains called, and those that found work to wait for.
    pub drains: u64,
    pub drained: u64,
    /// ns pushers waited for room (the depth bound).
    pub wait_ns: u64,
    /// ns drainers waited.
    pub drain_ns: u64,
    /// ns the worker spent running jobs.
    pub worker_ns: u64,
    /// Jobs that returned `Err` or panicked.
    pub errors: u64,
    /// Jobs run inline (pushed from the worker itself).
    pub inline: u64,
}

struct St {
    jobs: VecDeque<(PipeJob, bool)>,
    /// Flush jobs queued or running.
    heavy_out: usize,
    /// Jobs pushed and jobs finished (`drain` waits on these).
    pushed: u64,
    done: u64,
    closed: bool,
    /// The first failure not yet handed to a caller.
    failed: Option<String>,
    stats: PipeStats,
}

struct Inner {
    st: Mutex<St>,
    /// Signalled when a job finishes (room, drains) and when one is pushed.
    cv: Condvar,
    depth: usize,
}

impl Inner {
    fn lock(&self) -> MutexGuard<'_, St> {
        self.st.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The queue and its worker thread.
pub struct PipeQueue {
    inner: Arc<Inner>,
    worker: Option<JoinHandle<()>>,
    worker_id: ThreadId,
}

impl PipeQueue {
    /// A worker thread named `name`; `setup` runs on it first (thread-local
    /// state of the glue). `depth`: flush jobs in flight at most (>= 1).
    pub fn new(
        name: &str,
        depth: usize,
        setup: impl FnOnce() + Send + 'static,
    ) -> std::io::Result<PipeQueue> {
        let inner = Arc::new(Inner {
            st: Mutex::new(St {
                jobs: VecDeque::new(),
                heavy_out: 0,
                pushed: 0,
                done: 0,
                closed: false,
                failed: None,
                stats: PipeStats::default(),
            }),
            cv: Condvar::new(),
            depth: depth.max(1),
        });
        let w = inner.clone();
        let worker = std::thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                setup();
                work(&w);
            })?;
        let worker_id = worker.thread().id();
        Ok(PipeQueue {
            inner,
            worker: Some(worker),
            worker_id,
        })
    }

    fn on_worker(&self) -> bool {
        std::thread::current().id() == self.worker_id
    }

    /// Pushes a flush job: waits first while `depth` flush jobs are queued
    /// or running. Returns an earlier job's failure not yet reported.
    pub fn push_flush(&self, job: PipeJob) -> Option<String> {
        self.push(job, true)
    }

    /// Pushes a light job (never waits for room). Returns an earlier job's
    /// failure not yet reported.
    pub fn push_light(&self, job: PipeJob) -> Option<String> {
        self.push(job, false)
    }

    fn push(&self, job: PipeJob, heavy: bool) -> Option<String> {
        if self.on_worker() {
            // A nested call from a running job: it is part of that job.
            let r = run_one(job);
            let mut st = self.inner.lock();
            st.stats.inline += 1;
            if let Err(e) = r {
                st.stats.errors += 1;
                st.failed.get_or_insert(e);
            }
            return st.failed.take();
        }
        let mut st = self.inner.lock();
        if heavy {
            st.stats.flushes += 1;
            if st.heavy_out >= self.inner.depth {
                st.stats.waited += 1;
                let t = Instant::now();
                while st.heavy_out >= self.inner.depth {
                    st = self.inner.cv.wait(st).unwrap_or_else(|e| e.into_inner());
                }
                st.stats.wait_ns += t.elapsed().as_nanos() as u64;
            }
            st.heavy_out += 1;
        } else {
            st.stats.light += 1;
        }
        st.pushed += 1;
        st.jobs.push_back((job, heavy));
        let failed = st.failed.take();
        drop(st);
        self.inner.cv.notify_all();
        failed
    }

    /// Returns once every job pushed before this call has run (at once on
    /// the worker). Returns an earlier job's failure not yet reported.
    pub fn drain(&self) -> Option<String> {
        if self.on_worker() {
            return None;
        }
        let mut st = self.inner.lock();
        st.stats.drains += 1;
        let target = st.pushed;
        if st.done < target {
            st.stats.drained += 1;
            let t = Instant::now();
            while st.done < target {
                st = self.inner.cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            st.stats.drain_ns += t.elapsed().as_nanos() as u64;
        }
        st.failed.take()
    }

    /// Jobs queued or running (lock-free callers use it only as a hint).
    pub fn outstanding(&self) -> u64 {
        let st = self.inner.lock();
        st.pushed - st.done
    }

    /// Whether the calling thread is the worker.
    pub fn is_worker(&self) -> bool {
        self.on_worker()
    }

    pub fn stats(&self) -> PipeStats {
        self.inner.lock().stats
    }
}

impl Drop for PipeQueue {
    /// Runs what is queued, then joins the worker.
    fn drop(&mut self) {
        self.inner.lock().closed = true;
        self.inner.cv.notify_all();
        if let Some(w) = self.worker.take()
            && !self.on_worker()
        {
            let _ = w.join();
        }
    }
}

fn run_one(job: PipeJob) -> Result<(), String> {
    match catch_unwind(AssertUnwindSafe(job)) {
        Ok(r) => r,
        Err(p) => Err(p
            .downcast_ref::<&str>()
            .map(|s| (*s).to_string())
            .or_else(|| p.downcast_ref::<String>().cloned())
            .map_or_else(
                || "a pipelined submit job panicked".to_string(),
                |s| format!("a pipelined submit job panicked: {s}"),
            )),
    }
}

fn work(inner: &Inner) {
    loop {
        let (job, heavy) = {
            let mut st = inner.lock();
            loop {
                if let Some(j) = st.jobs.pop_front() {
                    break j;
                }
                if st.closed {
                    return;
                }
                st = inner.cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        };
        let t = Instant::now();
        let r = run_one(job);
        let ns = t.elapsed().as_nanos() as u64;
        let mut st = inner.lock();
        st.stats.worker_ns += ns;
        if let Err(e) = r {
            st.stats.errors += 1;
            st.failed.get_or_insert(e);
        }
        if heavy {
            st.heavy_out -= 1;
        }
        st.done += 1;
        drop(st);
        inner.cv.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::time::Duration;

    use super::*;

    fn q(depth: usize) -> PipeQueue {
        PipeQueue::new("pipe-test", depth, || {}).unwrap()
    }

    /// A job that blocks until `rx` gets a message, noting `n` in `log`.
    fn gated(log: &Arc<Mutex<Vec<u32>>>, n: u32, rx: mpsc::Receiver<()>) -> PipeJob {
        let log = log.clone();
        Box::new(move || {
            let _ = rx.recv_timeout(Duration::from_secs(10));
            log.lock().unwrap().push(n);
            Ok(())
        })
    }

    fn note(log: &Arc<Mutex<Vec<u32>>>, n: u32) -> PipeJob {
        let log = log.clone();
        Box::new(move || {
            log.lock().unwrap().push(n);
            Ok(())
        })
    }

    #[test]
    fn jobs_run_in_push_order() {
        let p = q(1);
        let log = Arc::new(Mutex::new(Vec::new()));
        for i in 0..20 {
            if i % 3 == 0 {
                p.push_light(note(&log, i));
            } else {
                p.push_flush(note(&log, i));
            }
        }
        assert_eq!(p.drain(), None);
        assert_eq!(*log.lock().unwrap(), (0..20).collect::<Vec<_>>());
        let s = p.stats();
        assert_eq!(s.flushes + s.light, 20);
        assert_eq!(p.outstanding(), 0);
    }

    #[test]
    fn a_second_flush_waits_for_the_first() {
        let p = Arc::new(q(1));
        let log = Arc::new(Mutex::new(Vec::new()));
        let (tx1, rx1) = mpsc::channel();
        p.push_flush(gated(&log, 1, rx1));
        // Light jobs never wait for room.
        p.push_light(note(&log, 2));
        let pushed = Arc::new(AtomicBool::new(false));
        let (p2, l2, f2) = (p.clone(), log.clone(), pushed.clone());
        let t = std::thread::spawn(move || {
            p2.push_flush(note(&l2, 3));
            f2.store(true, Ordering::SeqCst);
        });
        std::thread::sleep(Duration::from_millis(100));
        assert!(
            !pushed.load(Ordering::SeqCst),
            "the second flush got in while the first was in flight"
        );
        tx1.send(()).unwrap();
        t.join().unwrap();
        assert!(pushed.load(Ordering::SeqCst));
        p.drain();
        assert_eq!(*log.lock().unwrap(), vec![1, 2, 3]);
        let s = p.stats();
        assert_eq!(s.waited, 1);
        assert!(s.wait_ns > 50_000_000, "wait_ns {}", s.wait_ns);
    }

    #[test]
    fn depth_two_lets_two_in() {
        let p = q(2);
        let log = Arc::new(Mutex::new(Vec::new()));
        let (tx1, rx1) = mpsc::channel();
        let (tx2, rx2) = mpsc::channel();
        p.push_flush(gated(&log, 1, rx1));
        p.push_flush(gated(&log, 2, rx2));
        assert_eq!(p.stats().waited, 0);
        tx1.send(()).unwrap();
        tx2.send(()).unwrap();
        p.drain();
        assert_eq!(*log.lock().unwrap(), vec![1, 2]);
    }

    #[test]
    fn drain_waits_for_everything_pushed_before_it() {
        let p = q(1);
        let ran = Arc::new(AtomicUsize::new(0));
        for _ in 0..5 {
            let r = ran.clone();
            p.push_flush(Box::new(move || {
                std::thread::sleep(Duration::from_millis(5));
                r.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }));
            let r = ran.clone();
            p.push_light(Box::new(move || {
                r.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }));
        }
        p.drain();
        assert_eq!(ran.load(Ordering::SeqCst), 10);
        let s = p.stats();
        assert_eq!((s.drains, s.drained), (1, 1));
        // An idle drain does not count as one that waited.
        p.drain();
        assert_eq!(p.stats().drained, 1);
    }

    #[test]
    fn errors_and_panics_are_reported_once_and_the_worker_lives_on() {
        let p = q(1);
        assert_eq!(p.push_flush(Box::new(|| Err("first".into()))), None);
        // The second push waits for room, so it may be the one that finds
        // the first failure; each failure is reported once, in order.
        let mut said = Vec::new();
        said.extend(p.push_flush(Box::new(|| Err("second".into()))));
        said.extend(p.drain());
        assert_eq!(said, vec!["first".to_string(), "second".to_string()]);
        assert_eq!(p.drain(), None);
        // Two failures before anyone looks: the first is kept.
        let (tx, rx) = mpsc::channel::<()>();
        p.push_light(Box::new(move || {
            let _ = rx.recv_timeout(Duration::from_secs(10));
            Err("third".into())
        }));
        p.push_light(Box::new(|| Err("fourth".into())));
        tx.send(()).unwrap();
        assert_eq!(p.drain().as_deref(), Some("third"));
        assert_eq!(p.drain(), None);
        p.push_flush(Box::new(|| panic!("boom")));
        let e = p.drain().expect("the panic is reported");
        assert!(e.contains("boom"), "{e}");
        let log = Arc::new(Mutex::new(Vec::new()));
        p.push_flush(note(&log, 7));
        assert_eq!(p.drain(), None);
        assert_eq!(*log.lock().unwrap(), vec![7]);
        assert_eq!(p.stats().errors, 5);
    }

    #[test]
    fn a_failure_is_handed_to_the_next_push() {
        let p = q(1);
        p.push_flush(Box::new(|| Err("bad".into())));
        p.drain_quiet();
        // `drain_quiet` left the error for the next caller.
        let log = Arc::new(Mutex::new(Vec::new()));
        assert_eq!(p.push_flush(note(&log, 1)).as_deref(), Some("bad"));
        assert_eq!(p.drain(), None);
    }

    #[test]
    fn nested_calls_on_the_worker_run_inline_and_never_wait() {
        let p = Arc::new(q(1));
        let log = Arc::new(Mutex::new(Vec::new()));
        let (p2, l2) = (p.clone(), log.clone());
        p.push_flush(Box::new(move || {
            l2.lock().unwrap().push(1);
            // A flush from inside a flush (depth is full): inline.
            p2.push_flush(note(&l2, 2));
            assert_eq!(p2.drain(), None);
            assert!(p2.is_worker());
            l2.lock().unwrap().push(3);
            Ok(())
        }));
        p.push_flush(note(&log, 4));
        p.drain();
        assert_eq!(*log.lock().unwrap(), vec![1, 2, 3, 4]);
        assert_eq!(p.stats().inline, 1);
        // The job holds a clone of the queue only while it runs.
        drop(p);
    }

    #[test]
    fn drop_runs_what_is_queued_then_joins() {
        let log = Arc::new(Mutex::new(Vec::new()));
        {
            let p = q(4);
            for i in 0..4 {
                let l = log.clone();
                p.push_flush(Box::new(move || {
                    std::thread::sleep(Duration::from_millis(2));
                    l.lock().unwrap().push(i);
                    Ok(())
                }));
            }
        }
        assert_eq!(*log.lock().unwrap(), vec![0, 1, 2, 3]);
    }

    #[test]
    fn setup_runs_on_the_worker_before_any_job() {
        thread_local! {
            static MARK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }
        let p = PipeQueue::new("pipe-test", 1, || MARK.with(|m| m.set(true))).unwrap();
        let (tx, rx) = mpsc::channel();
        p.push_flush(Box::new(move || {
            tx.send(MARK.with(|m| m.get())).unwrap();
            Ok(())
        }));
        assert!(rx.recv_timeout(Duration::from_secs(5)).unwrap());
        assert!(!MARK.with(|m| m.get()), "the caller's thread is not marked");
    }

    #[test]
    fn many_pushers_keep_depth_one() {
        let p = Arc::new(q(1));
        let live = Arc::new(AtomicUsize::new(0));
        let most = Arc::new(AtomicUsize::new(0));
        let mut ts = Vec::new();
        for _ in 0..4 {
            let (p, live, most) = (p.clone(), live.clone(), most.clone());
            ts.push(std::thread::spawn(move || {
                for _ in 0..25 {
                    let (live, most) = (live.clone(), most.clone());
                    p.push_flush(Box::new(move || {
                        let n = live.fetch_add(1, Ordering::SeqCst) + 1;
                        most.fetch_max(n, Ordering::SeqCst);
                        std::thread::sleep(Duration::from_micros(200));
                        live.fetch_sub(1, Ordering::SeqCst);
                        Ok(())
                    }));
                }
            }));
        }
        for t in ts {
            t.join().unwrap();
        }
        p.drain();
        assert_eq!(most.load(Ordering::SeqCst), 1);
        assert_eq!(p.stats().flushes, 100);
        assert_eq!(p.outstanding(), 0);
    }

    impl PipeQueue {
        /// Test helper: waits like `drain` but leaves a failure in place.
        fn drain_quiet(&self) {
            let mut st = self.inner.lock();
            let target = st.pushed;
            while st.done < target {
                st = self.inner.cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        }
    }
}
