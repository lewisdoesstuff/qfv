//! vk-wave4: the dead-queue drain off the title's threads (`vk-dead-drain`;
//! `VICTORY_VK_DEAD_ASYNC=0` turns it off and the title entries drain as
//! before).
//!
//! Run 1757 (canal-fast): the title entry's `drain_dead_ms` span was
//! 1,586-2,044 ms a 10 s window in the pans (~6-7 ms a frame) on the
//! `ExecuteCommandLists` / `Create*` threads. Every never-released texture
//! the drain retires (the superseded ones `retire_drops` lets go of, the
//! ones dropped without a Release) reads `submitted()`, the submitter's
//! `st`, and `TexCard::retire` reads it again: with `vk-pipe-submit` holding
//! `st` across a release, each read waited behind it. Then `forget_source`,
//! `unguard_source`, the retire (views, heap, arena, the retire queue) and
//! the table's map operations.
//!
//! None of that has to happen on the title's thread. With the drainer on:
//!
//! - [`Textures::drain_dead`] (every title entry, Release, `Create*`, the
//!   residency step) only wakes the drainer when the queue is not empty: one
//!   atomic swap, and a lock and a notify only when it was not already woken;
//! - [`Textures::retire_drops`] still takes its few textures out of `ready`
//!   on the title entry (`s.ready` stays the title's), but hands their Arcs
//!   to the drainer, so even the drop that pushes them on the dead queue runs
//!   off the title's thread;
//! - the drainer drops those Arcs, then drains the queue in the usual
//!   batches ([`dead_batch`]) until it is empty, and sleeps.
//!
//! **Locks.** The drainer holds nothing of ours when it calls the drain,
//! exactly as a title entry did (no backend lock is held at a title entry
//! point), so it takes the same locks in the same order: `q` (a leaf, for
//! the swap out), then the card's calls with nothing held (`st` alone for
//! `submitted()`; views, heap, the arena and the retire queue in
//! `tex::retire`; `residency` in `retire_replaced`), then `table` alone for
//! the id lookups. It never waits on the pipe queue (I2 holds trivially: it
//! holds no lock while it blocks), and it is not a mutating step (I1): the
//! drain was already a light step that overlaps a release on
//! `vk-pipe-submit` and the `Create*` threads. Its own `state` lock is a
//! leaf: held to take the hand-over and the wake flag, never across a drop
//! or a drain.
//!
//! **Drops off the title thread.** An Arc handed over may still be held by a
//! list; its drop is then just a count, and the list's final drop queues the
//! image as before (the drainer drains it on the next wake).
//!
//! **Shutdown and tests.** [`Textures::stop_dead_drain`] stops the thread,
//! drops what it was handed and drains everything synchronously
//! ([`Textures::drain_dead_all`]). The drainer holds a `Weak` of the table,
//! so a table that goes away ends it too.

use std::sync::Condvar;
use std::sync::atomic::Ordering::Release;

use super::*;

/// `VICTORY_VK_DEAD_ASYNC` (read once; default on, `0` off).
pub(super) fn on_from_env() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on_from(std::env::var("VICTORY_VK_DEAD_ASYNC").ok().as_deref()))
}

/// The switch's value: on unless it is `0`.
pub(super) fn on_from(v: Option<&str>) -> bool {
    v.is_none_or(|v| v.trim() != "0")
}

/// The longest the drainer sleeps without a wake: a missed wake (there is
/// none by construction) could strand the queue for at most this long.
const IDLE_CHECK: Duration = Duration::from_millis(50);

/// What the title side hands the drainer (under [`Shared::state`]).
#[derive(Default)]
struct State {
    /// The drainer is to look at the queue.
    wake: bool,
    /// The drainer is to exit.
    stop: bool,
    /// Arcs to drop off the title's thread ([`Textures::retire_drops`]).
    drops: Vec<Arc<VkTexture>>,
}

/// The state the title side and the thread share.
#[derive(Default)]
struct Shared {
    /// A wake is pending: a title entry sets it, and only the one that
    /// flips it takes `state` and notifies. The drainer swaps it back
    /// (`AcqRel`) before it drains, so a push before a wake it absorbed is
    /// seen by that drain, and a later wake flips it again.
    kicked: AtomicBool,
    state: Mutex<State>,
    cv: Condvar,
    // ---- counters (the 10 s line) ----
    wakes: AtomicU64,
    passes: AtomicU64,
    drained: AtomicU64,
    dropped: AtomicU64,
    busy_ns: AtomicU64,
}

/// The drainer (a field of [`Textures`]): off until [`Textures::start_dead_drain`].
#[derive(Default)]
pub(super) struct Drainer {
    /// The thread runs and takes the drains (set once by `start`, cleared
    /// by `stop`).
    running: AtomicBool,
    shared: Arc<Shared>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

/// The drainer's counters: (wakes, passes, retired or replaced images
/// drained, Arcs dropped, busy ms).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct DrainerCounts {
    pub wakes: u64,
    pub passes: u64,
    pub drained: u64,
    pub dropped: u64,
    pub busy_ms: f64,
}

impl Drainer {
    /// Whether the drains go to the thread.
    #[inline]
    pub(super) fn running(&self) -> bool {
        self.running.load(Acquire)
    }

    /// Wakes the thread (cheap when it is already woken).
    #[inline]
    pub(super) fn kick(&self) {
        let s = &self.shared;
        if !s.kicked.swap(true, AcqRel) {
            lock(&s.state).wake = true;
            s.cv.notify_one();
        }
    }

    /// Hands `gone` to the thread to drop, and wakes it.
    pub(super) fn drop_later(&self, gone: Vec<Arc<VkTexture>>) {
        if gone.is_empty() {
            return;
        }
        let s = &self.shared;
        {
            let mut st = lock(&s.state);
            st.drops.extend(gone);
            st.wake = true;
        }
        s.kicked.store(true, Release);
        s.cv.notify_one();
    }

    pub(super) fn counts(&self) -> DrainerCounts {
        let s = &self.shared;
        DrainerCounts {
            wakes: s.wakes.load(Relaxed),
            passes: s.passes.load(Relaxed),
            drained: s.drained.load(Relaxed),
            dropped: s.dropped.load(Relaxed),
            busy_ms: s.busy_ns.load(Relaxed) as f64 / 1e6,
        }
    }
}

impl Drop for Drainer {
    /// Tells a running thread to exit (no join: the last Arc of the table
    /// may drop on the drainer itself, which holds a `Weak` upgraded for a
    /// pass).
    fn drop(&mut self) {
        lock(&self.shared.state).stop = true;
        self.shared.cv.notify_one();
    }
}

/// The thread's loop.
fn run(shared: Arc<Shared>, table: Weak<Textures>) {
    loop {
        victory_mem::ceiling::helper(0);
        let drops = {
            let mut st = lock(&shared.state);
            while !st.wake && !st.stop && st.drops.is_empty() {
                let (g, timeout) = shared
                    .cv
                    .wait_timeout(st, IDLE_CHECK)
                    .unwrap_or_else(|e| e.into_inner());
                st = g;
                if timeout.timed_out() {
                    break;
                }
            }
            if st.stop {
                return;
            }
            st.wake = false;
            std::mem::take(&mut st.drops)
        };
        // Before the drain: a push that came before a wake this absorbs is
        // in the queue the drain reads (the swap reads the wake's flip).
        shared.kicked.swap(false, AcqRel);
        let t0 = std::time::Instant::now();
        if !drops.is_empty() {
            shared.dropped.fetch_add(drops.len() as u64, Relaxed);
            // The drop pushes the images whose last Arc this was on the
            // dead queue (a leaf lock); the drain below retires them.
            drop(drops);
        }
        let Some(t) = table.upgrade() else {
            return;
        };
        if t.dead_depth_now() == 0 {
            continue;
        }
        shared.wakes.fetch_add(1, Relaxed);
        loop {
            let (_, taken) = t.drain_dead_batch(dead_batch());
            if taken == 0 {
                break;
            }
            shared.passes.fetch_add(1, Relaxed);
            shared.drained.fetch_add(taken as u64, Relaxed);
        }
        drop(t);
        shared
            .busy_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    }
}

impl Textures {
    /// Starts `vk-dead-drain` (once; `false` if it runs already or cannot
    /// start): from here on [`Self::drain_dead`] wakes it instead of
    /// draining, and [`Self::retire_drops`] hands it the Arcs.
    pub(crate) fn start_dead_drain(self: &Arc<Self>) -> bool {
        let mut th = lock(&self.drainer.thread);
        if th.is_some() {
            return false;
        }
        let shared = self.drainer.shared.clone();
        lock(&shared.state).stop = false;
        let weak = Arc::downgrade(self);
        match std::thread::Builder::new()
            .name("vk-dead-drain".into())
            .spawn(move || run(shared, weak))
        {
            Ok(h) => {
                *th = Some(h);
                self.drainer.running.store(true, Release);
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "vk_tex: no vk-dead-drain thread; the title entries drain");
                false
            }
        }
    }

    /// Stops `vk-dead-drain` (joins it), drops what it was handed and
    /// drains the whole queue here (shutdown, tests). Returns the textures
    /// that drain retired.
    #[allow(dead_code)]
    pub(crate) fn stop_dead_drain(&self) -> usize {
        self.drainer.running.store(false, Release);
        let h = lock(&self.drainer.thread).take();
        if let Some(h) = h {
            lock(&self.drainer.shared.state).stop = true;
            self.drainer.shared.cv.notify_one();
            let _ = h.join();
        }
        let drops = std::mem::take(&mut lock(&self.drainer.shared.state).drops);
        drop(drops);
        self.drain_dead_all()
    }

    /// The drainer's counters.
    pub(crate) fn dead_drain_counts(&self) -> DrainerCounts {
        self.drainer.counts()
    }

    /// Images in the dead queue now (textures' and replaced ones).
    #[inline]
    pub(super) fn dead_depth_now(&self) -> u64 {
        self.dead.depth.load(Relaxed) + self.dead.depth_replaced.load(Relaxed)
    }
}
