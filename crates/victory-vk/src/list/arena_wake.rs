//! When the arena reset thread is woken (`VICTORY_VK_ARENA_WAKE_TRIM`, on;
//! `=0`: at every arena that comes back, as before).
//!
//! **Why.** The last holder of a list gives its arena back, which for a list
//! that is recorded again and again is the title's render coordinator in
//! `Reset`. A reset takes the thread some microseconds, so it was asleep again
//! at nearly every return, and each cost the coordinator a wake: half of what a
//! warm `Reset` took.
//!
//! **What.** The thread is woken only while it sleeps, and only when there is
//! cause: fewer than [`LOW`] arenas are ready, or [`BATCH`] wait. Woken, it
//! resets all that wait. A checkout that takes the ready ones below [`LOW`]
//! asks as well, so what was left waiting is reset before it is needed.
//!
//! **No wake is lost.** `asleep` changes only under the lock of the waiting
//! arenas: the thread sets it when it has found none and holds that lock until
//! the wait has let go of it. The counts are read without the locks. Both sides
//! change theirs first and then read the other's (`SeqCst`), so of a return and
//! a checkout at the same time one at least sees both. And an arena that waits
//! is never out of reach: a checkout that finds none ready takes it and resets
//! it itself.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

/// Ready arenas below which every one that waits is reset at once.
pub(super) const LOW: usize = 4;
/// Waiting arenas that are worth a wake with enough ready.
pub(super) const BATCH: usize = 8;

/// What decides a wake.
pub(super) struct Wake {
    trim: bool,
    batch: usize,
    ready: AtomicUsize,
    waiting: AtomicUsize,
    /// The thread is in its wait, or about to be. Under the waiting arenas' lock.
    asleep: AtomicBool,
}

impl Wake {
    pub(super) fn from_env() -> Wake {
        let batch = if super::reset_batch_opt() { 16 } else { BATCH };
        Wake {
            trim: super::env_on("VICTORY_VK_ARENA_WAKE_TRIM"),
            batch,
            ready: AtomicUsize::new(0),
            waiting: AtomicUsize::new(0),
            asleep: AtomicBool::new(false),
        }
    }

    #[cfg(test)]
    pub(super) fn new(trim: bool) -> Wake {
        Wake {
            trim,
            batch: BATCH,
            ready: AtomicUsize::new(0),
            waiting: AtomicUsize::new(0),
            asleep: AtomicBool::new(false),
        }
    }

    /// `n` arenas are ready now (under their lock).
    pub(super) fn ready(&self, n: usize) {
        self.ready.store(n, SeqCst);
    }

    /// `n` arenas wait now (under their lock).
    pub(super) fn waiting(&self, n: usize) {
        self.waiting.store(n, SeqCst);
    }

    fn cause(&self) -> bool {
        let n = self.waiting.load(SeqCst);
        n >= self.batch || (n != 0 && self.ready.load(SeqCst) < LOW)
    }

    /// An arena came back (under the waiting ones' lock, [`Wake::waiting`]
    /// told): whether to wake the thread. Yes at most once for each sleep.
    pub(super) fn returned(&self) -> bool {
        !self.trim || (self.cause() && self.asleep.swap(false, SeqCst))
    }

    /// A ready arena was taken: whether to ask [`Wake::returned`], which wants
    /// the waiting ones' lock.
    pub(super) fn taken(&self) -> bool {
        self.trim && self.cause() && self.asleep.load(SeqCst)
    }

    /// The thread goes to sleep (`true`) or is back (under the waiting ones' lock).
    pub(super) fn sleeps(&self, yes: bool) {
        self.asleep.store(yes, SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_the_reset_thread_is_woken_once_a_sleep_and_only_with_cause() {
        let w = Wake::new(true);
        w.ready(LOW);
        w.waiting(1);
        assert!(!w.returned(), "awake");
        w.sleeps(true);
        assert!(!w.returned() && !w.taken(), "enough ready, one waiting");
        w.ready(LOW - 1);
        assert!(w.taken(), "a checkout took the ready ones below the mark");
        assert!(w.returned());
        assert!(!w.returned() && !w.taken(), "it is on its way");
        w.sleeps(false);
        w.sleeps(true);
        w.ready(LOW * 4);
        w.waiting(BATCH - 1);
        assert!(!w.returned());
        w.waiting(BATCH);
        assert!(w.returned());
        w.sleeps(true);
        w.waiting(0);
        w.ready(0);
        assert!(!w.returned() && !w.taken(), "nothing to reset");
        let old = Wake::new(false);
        assert!(old.returned() && !old.taken(), "as before: every return");
    }
}
