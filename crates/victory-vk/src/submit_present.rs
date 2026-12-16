//! T1.4 (always on): `vkQueuePresentKHR` on its own `vk-present`
//! thread, so the driver's frame-latency block leaves the title's thread.
//!
//! - **Order.** The submitter pushes each flip here under its lock `st`, in
//!   the order its batches went to Vulkan (`Shared::pump`), so presents are
//!   issued in submission order whichever thread pumped them. Pushing never
//!   blocks.
//! - **Bounded run-ahead.** `Backend::present` (through
//!   `Submitter::wait_presents_issued`) waits before its acquire until at
//!   most `ahead` flips are announced and not yet returned from
//!   `vkQueuePresentKHR` (unlike async submit's unbounded run-ahead, run
//!   1581). `ahead` is 0 with `VICTORY_VK_PRESENT_WAIT_BEFORE_KHR=0` (the
//!   old run-ahead of one), else what the swapchain's spare images allow
//!   (`Swapchain::present_ahead`, 1 with 5 images). A flip is *announced*
//!   when the submitter hands it on (into the `vk-qsub` FIFO, or here), so
//!   one still in that FIFO counts; a flip the FIFO drops is *abandoned*.
//! - **Wait before the driver (H26).** The thread waits for the flip's blit
//!   on the host (`vkWaitSemaphores`, no lock held) before it calls
//!   `vkQueuePresentKHR`, so the call finds `done` signalled and returns at
//!   once instead of blocking in the driver for the rest of the frame
//!   (4K: 22 ms a flip, run of e9910beea). Acquire and present both need
//!   the swapchain externally synchronised: both take the submitter's
//!   `swapchain` leaf lock around the driver call only.
//! - **Drain.** Anything that touches the swapchain or idles the device
//!   (`with_idle`, `with_queue`) takes `st` (no new pushes), drains here
//!   (every pushed present issued and returned), then takes `gfx_queue`.
//! - **Locks.** The `vk-present` thread takes only the `swapchain` leaf lock,
//!   then `gfx_queue` (the last leaf), and this queue's own lock, never
//!   `st`, so draining under `st` cannot deadlock. A failure is parked here
//!   and folded into `st.failed` by the next pump.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Always on since the Stage 0 cleanup (runs 2072..2089).
pub(crate) fn present_thread_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        tracing::info!("vk: present thread on");
        true
    })
}

struct PqState<T> {
    items: VecDeque<T>,
    /// Items pushed, and items whose present returned (taken items included
    /// in neither `items` nor `issued` are in the thread's hand).
    pushed: u64,
    issued: u64,
    /// H26: flips announced ([`PresentQueue::announce`]) and not yet pushed
    /// or abandoned: still in the `vk-qsub` FIFO.
    announced: u64,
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
                announced: 0,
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

    /// H26: a flip on its way here (into the `vk-qsub` FIFO): it counts as
    /// un-issued from now on, until [`push_announced`](Self::push_announced)
    /// hands it over or [`abandon`](Self::abandon) drops it.
    pub(crate) fn announce(&self) {
        lock(&self.st).announced += 1;
    }

    /// [`push`](Self::push) of a flip [`announce`](Self::announce)d earlier.
    pub(crate) fn push_announced(&self, item: T) -> u64 {
        let mut g = lock(&self.st);
        g.announced = g.announced.saturating_sub(1);
        g.items.push_back(item);
        g.pushed += 1;
        let n = g.pushed;
        drop(g);
        self.cv.notify_all();
        n
    }

    /// An announced flip that never comes (the `vk-qsub` FIFO dropped it
    /// after a failure, or its worker is gone): nobody waits for it.
    pub(crate) fn abandon(&self) {
        let mut g = lock(&self.st);
        g.announced = g.announced.saturating_sub(1);
        drop(g);
        self.cv.notify_all();
    }

    /// Announced or pushed, and not yet returned from the driver.
    pub(crate) fn unissued(&self) -> u64 {
        let g = lock(&self.st);
        g.pushed - g.issued + g.announced
    }

    /// Blocks while more than `ahead` presents are un-issued (announced
    /// included; the title's hand-off wait). Returns the ns waited. Stops
    /// waiting if the worker is gone, or after `limit` (then the caller just
    /// goes on).
    pub(crate) fn wait_ahead(&self, ahead: u64, limit: Duration) -> u64 {
        let t0 = Instant::now();
        let mut g = lock(&self.st);
        while g.pushed - g.issued + g.announced > ahead && !g.dead {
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

    // H26: with `ahead = 1` the title leaves flip N in the thread's hands
    // while N-1 is still there (the thread waits for its blit, as the
    // present's wait before the driver does): it never waits as long as
    // only one is un-issued, and never has more than two.
    #[test]
    fn vk_cpu_present_thread_run_ahead_of_k_lets_the_title_go_on() {
        let q = Arc::new(PresentQueue::new());
        let log = Arc::new(Mutex::new(Vec::new()));
        let gfx = Arc::new(Mutex::new(()));
        let w = spawn(&q, &log, &gfx, Duration::from_millis(3));
        let mut went_on = 0;
        for n in 1..=10u64 {
            let before = q.unissued();
            q.wait_ahead(1, Duration::from_secs(5));
            let left = q.unissued();
            assert!(left <= 1, "frame {n}: {left} un-issued after the hand-off");
            if before == 1 && left == 1 {
                went_on += 1;
            }
            q.push(n);
            assert!(q.unissued() <= 2, "frame {n}: {} un-issued", q.unissued());
        }
        // Each present takes 3 ms and the title none: from the second frame
        // on it finds the previous one still in hand and goes on.
        assert!(went_on > 0, "the title never ran a flip ahead");
        q.drain();
        assert_eq!(*log.lock().unwrap(), (1..=10).collect::<Vec<_>>());
        q.stop();
        w.join().unwrap();
    }

    // H26: an announced flip (still in the `vk-qsub` FIFO) counts as
    // un-issued for the hand-off; pushing it hands it to the thread, and
    // abandoning it (the FIFO dropped it) releases the waiter.
    #[test]
    fn vk_cpu_present_thread_counts_announced_and_abandoned_flips() {
        let q = Arc::new(PresentQueue::new());
        let log = Arc::new(Mutex::new(Vec::new()));
        let gfx = Arc::new(Mutex::new(()));
        let w = spawn(&q, &log, &gfx, Duration::from_micros(100));
        q.announce();
        q.announce();
        assert_eq!(q.unissued(), 2);
        let ns = q.wait_ahead(1, Duration::from_millis(20));
        assert!(ns >= 15_000_000, "waited only {ns} ns for two announced");
        assert_eq!(q.unissued(), 2);
        q.push_announced(1);
        q.drain();
        assert_eq!(*log.lock().unwrap(), vec![1]);
        assert_eq!(q.unissued(), 1, "the other is still announced");
        q.abandon();
        assert!(q.wait_ahead(0, Duration::from_secs(5)) < 1_000_000_000);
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
