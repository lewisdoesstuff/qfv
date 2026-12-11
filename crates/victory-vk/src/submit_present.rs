//! T1.4 (`VICTORY_VK_PRESENT_THREAD=1`, default off; only with
//! `VICTORY_VK_ASYNC_SUBMIT=0`): `vkQueuePresentKHR` on its own `vk-present`
//! thread, so the driver's frame-latency block leaves the title's thread.
//!
//! - **Order.** The submitter pushes each flip here under its lock `st`, in
//!   the order its batches went to Vulkan (`Shared::pump`), so presents are
//!   issued in submission order whichever thread pumped them. Pushing never
//!   blocks.
//! - **Run-ahead of one.** `Backend::present` (through
//!   `Submitter::wait_presents_issued`) waits before its acquire until every
//!   queued present has returned from `vkQueuePresentKHR`: acquire and
//!   present both need the swapchain externally synchronised, and the
//!   previous present's out-of-date result must be seen first. So the title
//!   leaves flip N in the thread's hands and blocks at flip N+1 only if N is
//!   still un-issued (unlike async submit's unbounded run-ahead, run 1581).
//! - **Drain.** Anything that touches the swapchain or idles the device
//!   (`with_idle`, `with_queue`) takes `st` (no new pushes), drains here
//!   (every pushed present issued and returned), then takes `gfx_queue`.
//! - **Locks.** The `vk-present` thread takes only `gfx_queue` (a leaf) and
//!   this queue's own lock, never `st`, so draining under `st` cannot
//!   deadlock. A failure is parked here and folded into `st.failed` by the
//!   next pump.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// `VICTORY_VK_PRESENT_THREAD=1` and `VICTORY_VK_ASYNC_SUBMIT=0` (with the
/// async submit thread on, presents already leave the title's thread).
pub(crate) fn present_thread_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        // On by default (Stage 0 cleanup, runs 2072..2089); `=0` off.
        let asked = std::env::var("VICTORY_VK_PRESENT_THREAD").map_or(true, |v| v == "1");
        // The async submit thread is off unless `VICTORY_VK_ASYNC_SUBMIT=1`
        // (Stage 0 cleanup; `victory-gpu`'s `vkq::async_submit_on`).
        let sync = !std::env::var("VICTORY_VK_ASYNC_SUBMIT").is_ok_and(|v| v != "0");
        if asked && sync {
            tracing::info!("vk: present thread on (VICTORY_VK_PRESENT_THREAD=1)");
        } else if asked {
            tracing::info!(
                "vk: VICTORY_VK_PRESENT_THREAD=1 ignored: only with VICTORY_VK_ASYNC_SUBMIT=0"
            );
        }
        asked && sync
    })
}

struct PqState<T> {
    items: VecDeque<T>,
    /// Items pushed, and items whose present returned (taken items included
    /// in neither `items` nor `issued` are in the thread's hand).
    pushed: u64,
    issued: u64,
    stop: bool,
    /// The worker has exited (stopped or panicked): nobody waits on it.
    dead: bool,
    failed: Option<String>,
}

/// The FIFO between the submitter and the `vk-present` thread.
pub(crate) struct PresentQueue<T> {
    st: Mutex<PqState<T>>,
    cv: Condvar,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

impl<T> PresentQueue<T> {
    pub(crate) fn new() -> PresentQueue<T> {
        PresentQueue {
            st: Mutex::new(PqState {
                items: VecDeque::new(),
                pushed: 0,
                issued: 0,
                stop: false,
                dead: false,
                failed: None,
            }),
            cv: Condvar::new(),
        }
    }

    /// Queues one present (never blocks). Returns its sequence number (1-based).
    pub(crate) fn push(&self, item: T) -> u64 {
        let mut g = lock(&self.st);
        g.items.push_back(item);
        g.pushed += 1;
        let n = g.pushed;
        drop(g);
        self.cv.notify_all();
        n
    }

    /// Pushed and not yet returned from the driver.
    pub(crate) fn unissued(&self) -> u64 {
        let g = lock(&self.st);
        g.pushed - g.issued
    }

    /// Blocks while more than `ahead` presents are un-issued (the title's
    /// hand-off wait). Returns the ns waited. Stops waiting if the worker is
    /// gone, or after `limit` (then the caller just goes on).
    pub(crate) fn wait_ahead(&self, ahead: u64, limit: Duration) -> u64 {
        let t0 = Instant::now();
        let mut g = lock(&self.st);
        while g.pushed - g.issued > ahead && !g.dead {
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

    /// Blocks until every pushed present has returned from the driver (or
    /// the worker is gone). No limit: a present still in hand may name the
    /// swapchain the caller is about to re-make. The worker takes no lock
    /// the caller may hold (`st`), so this always ends.
    pub(crate) fn drain(&self) {
        let mut g = lock(&self.st);
        while g.issued < g.pushed && !g.dead {
            g = self.cv.wait(g).unwrap_or_else(|p| p.into_inner());
        }
    }

    /// The worker's next item (FIFO); `None` once stopped and empty.
    fn pop(&self) -> Option<T> {
        let mut g = lock(&self.st);
        loop {
            if let Some(it) = g.items.pop_front() {
                return Some(it);
            }
            if g.stop {
                return None;
            }
            g = self.cv.wait(g).unwrap_or_else(|p| p.into_inner());
        }
    }

    fn done(&self, failed: Option<String>) {
        let mut g = lock(&self.st);
        g.issued += 1;
        if let Some(e) = failed {
            g.failed.get_or_insert(e);
        }
        drop(g);
        self.cv.notify_all();
    }

    /// A present's failure (device lost), once.
    pub(crate) fn take_failed(&self) -> Option<String> {
        lock(&self.st).failed.take()
    }

    /// The worker presents what is queued, then exits.
    pub(crate) fn stop(&self) {
        lock(&self.st).stop = true;
        self.cv.notify_all();
    }

    fn mark_dead(&self) {
        let mut g = lock(&self.st);
        g.dead = true;
        // Whatever is left is dropped un-presented: count it so nobody waits.
        let left = g.items.len() as u64;
        g.items.clear();
        g.issued = g.pushed.min(g.issued + left);
        drop(g);
        self.cv.notify_all();
    }
}

/// The `vk-present` thread's loop: each item in order through `present`
/// (which takes `gfx_queue` around `vkQueuePresentKHR`). Exits once stopped
/// and empty; a panic in `present` marks the queue dead (waiters go on).
pub(crate) fn run<T>(q: &PresentQueue<T>, mut present: impl FnMut(T) -> Result<(), String>) {
    struct Dead<'a, T>(&'a PresentQueue<T>);
    impl<T> Drop for Dead<'_, T> {
        fn drop(&mut self) {
            self.0.mark_dead();
        }
    }
    let _dead = Dead(q);
    while let Some(it) = q.pop() {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| present(it)));
        match r {
            Ok(r) => q.done(r.err()),
            Err(p) => {
                q.done(Some("the present thread panicked".into()));
                std::panic::resume_unwind(p);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn spawn(
        q: &Arc<PresentQueue<u64>>,
        log: &Arc<Mutex<Vec<u64>>>,
        gfx: &Arc<Mutex<()>>,
        each: Duration,
    ) -> std::thread::JoinHandle<()> {
        let (q, log, gfx) = (q.clone(), log.clone(), gfx.clone());
        std::thread::spawn(move || {
            run(&q, |n| {
                let _g = gfx.lock().unwrap();
                std::thread::sleep(each);
                log.lock().unwrap().push(n);
                Ok(())
            })
        })
    }

    // Presents leave in push order, also when several threads push (each
    // push stands for one pump under `st`, so pushes are already ordered).
    #[test]
    fn vk_cpu_present_thread_keeps_push_order() {
        let q = Arc::new(PresentQueue::new());
        let log = Arc::new(Mutex::new(Vec::new()));
        let gfx = Arc::new(Mutex::new(()));
        let w = spawn(&q, &log, &gfx, Duration::from_micros(200));
        let st = Arc::new(Mutex::new(0u64));
        let pushers: Vec<_> = (0..4)
            .map(|_| {
                let (q, st) = (q.clone(), st.clone());
                std::thread::spawn(move || {
                    for _ in 0..25 {
                        let mut s = st.lock().unwrap();
                        *s += 1;
                        q.push(*s);
                    }
                })
            })
            .collect();
        for p in pushers {
            p.join().unwrap();
        }
        q.drain();
        assert_eq!(*log.lock().unwrap(), (1..=100).collect::<Vec<_>>());
        q.stop();
        w.join().unwrap();
    }

    // The title runs at most one present ahead: flip N waits (before its
    // acquire, `wait_ahead(0)`) until flip N-1 has returned from the driver,
    // then leaves N in the thread's hands.
    #[test]
    fn vk_cpu_present_thread_bounds_run_ahead_to_one() {
        let q = Arc::new(PresentQueue::new());
        let log = Arc::new(Mutex::new(Vec::new()));
        let gfx = Arc::new(Mutex::new(()));
        let w = spawn(&q, &log, &gfx, Duration::from_millis(3));
        let mut waited = 0;
        for n in 1..=10u64 {
            waited += q.wait_ahead(0, Duration::from_secs(5));
            assert_eq!(q.unissued(), 0, "frame {n}: N-1 not issued");
            assert_eq!(*log.lock().unwrap(), (1..n).collect::<Vec<_>>());
            q.push(n);
            assert!(q.unissued() <= 1, "frame {n}: {} un-issued", q.unissued());
        }
        // The driver block (3 ms) is paid by the title only where the
        // previous present is still in hand: some wait happened.
        assert!(waited > 0);
        q.drain();
        assert_eq!(q.unissued(), 0);
        q.stop();
        w.join().unwrap();
    }

    // `drain` returns only once the present in the thread's hand has
    // returned, and a swapchain re-make after it (taking `gfx_queue`) sees
    // every present issued; with `st` held meanwhile nothing new is pushed.
    #[test]
    fn vk_cpu_present_thread_drain_covers_the_present_in_hand() {
        let q = Arc::new(PresentQueue::new());
        let log = Arc::new(Mutex::new(Vec::new()));
        let gfx = Arc::new(Mutex::new(()));
        let w = spawn(&q, &log, &gfx, Duration::from_millis(20));
        let st = Mutex::new(());
        for n in 1..=3 {
            q.push(n);
        }
        // Let the thread take item 1 into its hand.
        std::thread::sleep(Duration::from_millis(5));
        {
            // `with_idle`: st, drain, gfx_queue.
            let _st = st.lock().unwrap();
            q.drain();
            let _gq = gfx.lock().unwrap();
            assert_eq!(*log.lock().unwrap(), vec![1, 2, 3]);
            assert_eq!(q.unissued(), 0);
        }
        q.stop();
        w.join().unwrap();
    }

    // A failed present is parked for the submitter (folded into `failed`
    // at its next pump) and later presents still run.
    #[test]
    fn vk_cpu_present_thread_parks_a_failure() {
        let q = Arc::new(PresentQueue::<u64>::new());
        let ran = Arc::new(AtomicU64::new(0));
        let w = {
            let (q, ran) = (q.clone(), ran.clone());
            std::thread::spawn(move || {
                run(&q, |n| {
                    ran.fetch_add(1, Ordering::Relaxed);
                    if n == 2 { Err("lost".into()) } else { Ok(()) }
                })
            })
        };
        for n in 1..=3 {
            q.push(n);
        }
        q.drain();
        assert_eq!(ran.load(Ordering::Relaxed), 3);
        assert_eq!(q.take_failed().as_deref(), Some("lost"));
        assert_eq!(q.take_failed(), None);
        q.stop();
        w.join().unwrap();
    }

    // A worker that is gone (panicked) never leaves a drain or a hand-off
    // waiting.
    #[test]
    fn vk_cpu_present_thread_gone_never_blocks() {
        let q = Arc::new(PresentQueue::<u64>::new());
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
        assert_eq!(q.unissued(), 0);
        assert!(q.wait_ahead(0, Duration::from_secs(5)) < 1_000_000_000);
        assert!(q.take_failed().is_some());
    }

    // The hand-off wait is bounded: a present stuck in the driver past the
    // limit returns `unissued() > 0` (the flip is skipped, no acquire).
    #[test]
    fn vk_cpu_present_thread_hand_off_wait_is_bounded() {
        let q = Arc::new(PresentQueue::new());
        let log = Arc::new(Mutex::new(Vec::new()));
        let gfx = Arc::new(Mutex::new(()));
        let w = spawn(&q, &log, &gfx, Duration::from_millis(300));
        q.push(1);
        let ns = q.wait_ahead(0, Duration::from_millis(20));
        assert!(ns < 250_000_000, "waited {ns} ns");
        assert_eq!(q.unissued(), 1);
        q.drain();
        assert_eq!(q.unissued(), 0);
        q.stop();
        w.join().unwrap();
    }

    // Stop presents what is queued, then the worker exits.
    #[test]
    fn vk_cpu_present_thread_stop_presents_the_rest() {
        let q = Arc::new(PresentQueue::new());
        let log = Arc::new(Mutex::new(Vec::new()));
        let gfx = Arc::new(Mutex::new(()));
        for n in 1..=4 {
            q.push(n);
        }
        q.stop();
        let w = spawn(&q, &log, &gfx, Duration::from_micros(100));
        w.join().unwrap();
        assert_eq!(*log.lock().unwrap(), vec![1, 2, 3, 4]);
        assert_eq!(q.unissued(), 0);
    }
}
