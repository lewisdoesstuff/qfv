//! What may be let go of only once no list in flight, or being recorded now,
//! can still read it: each item waits some frames, then for the card to reach
//! everything submitted by then.
//!
//! The frames cover the lists recorded now, which are not submitted yet and so
//! have no epoch; the epoch covers the card's delay behind them.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::{Mutex, MutexGuard, TryLockError};

use victory_mem::GpuEpoch;

struct Late<T> {
    item: T,
    /// The frame clock when it was let go of.
    frame: u64,
    /// What was submitted once the clock had passed `frame` by the wait: the
    /// card must reach it.
    epoch: Option<GpuEpoch>,
}

pub(crate) struct Queue<T> {
    /// In the order they came.
    q: Mutex<VecDeque<Late<T>>>,
    /// Their number, read without the lock.
    n: AtomicUsize,
}

impl<T> Queue<T> {
    pub(crate) const fn new() -> Queue<T> {
        Queue {
            q: Mutex::new(VecDeque::new()),
            n: AtomicUsize::new(0),
        }
    }

    /// The items waiting.
    pub(crate) fn len(&self) -> usize {
        self.n.load(Acquire)
    }

    fn lock(&self) -> MutexGuard<'_, VecDeque<Late<T>>> {
        self.q.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `item` is let go of in `frame`. Returns the items waiting now.
    pub(crate) fn push(&self, item: T, frame: u64) -> usize {
        let mut q = self.lock();
        q.push_back(Late {
            item,
            frame,
            epoch: None,
        });
        self.n.store(q.len(), Release);
        q.len()
    }

    /// The items that have waited `frames` frames (one at the least) and then
    /// for the card, in the order they came. `submitted` is asked at most once,
    /// `done` is what the card has reached; both without the queue's lock, which
    /// title threads take. Nothing while another thread is here.
    pub(crate) fn take_done(
        &self,
        now: u64,
        frames: u64,
        submitted: impl Fn() -> GpuEpoch,
        done: impl Fn() -> GpuEpoch,
    ) -> Vec<T> {
        if self.len() == 0 {
            return Vec::new();
        }
        let waited = |e: &Late<T>| now >= e.frame.saturating_add(frames.max(1));
        let new = {
            let Some(q) = self.try_lock() else {
                return Vec::new();
            };
            if !q.front().is_some_and(waited) {
                return Vec::new();
            }
            q.iter()
                .take_while(|e| waited(e))
                .any(|e| e.epoch.is_none())
        };
        // (One that comes from here on is of this frame at the earliest: it has
        // not waited, and does not get this epoch.)
        let upto = new.then(submitted);
        let done = done();
        let Some(mut q) = self.try_lock() else {
            return Vec::new();
        };
        if upto.is_some() {
            for e in q.iter_mut().take_while(|e| waited(e)) {
                e.epoch = e.epoch.or(upto);
            }
        }
        let n = q
            .iter()
            .take_while(|e| e.epoch.is_some_and(|ep| ep.passed(&done)))
            .count();
        let out = q.drain(..n).map(|e| e.item).collect();
        self.n.store(q.len(), Release);
        out
    }

    fn try_lock(&self) -> Option<MutexGuard<'_, VecDeque<Late<T>>>> {
        match self.q.try_lock() {
            Ok(q) => Some(q),
            Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    /// The `n` that have waited longest, done or not.
    pub(crate) fn take_oldest(&self, n: usize) -> Vec<T> {
        let mut q = self.lock();
        let n = n.min(q.len());
        let out = q.drain(..n).map(|e| e.item).collect();
        self.n.store(q.len(), Release);
        out
    }

    /// Takes out what `f` picks (a test's own items).
    #[cfg(test)]
    pub(crate) fn take_if(&self, f: impl Fn(&T) -> bool) -> Vec<T> {
        let mut q = self.lock();
        let (mine, rest): (VecDeque<_>, VecDeque<_>) = std::mem::take(&mut *q)
            .into_iter()
            .partition(|e| f(&e.item));
        *q = rest;
        self.n.store(q.len(), Release);
        mine.into_iter().map(|e| e.item).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e(n: u64) -> GpuEpoch {
        GpuEpoch([n, 0, 0])
    }

    /// An item leaves only after its frames and then after the card reached
    /// what was submitted at their end, not what was when it came.
    #[test]
    fn an_item_waits_its_frames_and_then_for_the_card() {
        let q = Queue::new();
        assert_eq!(q.push('a', 10), 1);
        assert_eq!(q.push('b', 11), 2);
        let take = |now, submitted, done| q.take_done(now, 3, || e(submitted), || e(done));
        // The card is idle, but lists of these frames may still be recorded.
        assert!(take(10, 5, 5).is_empty());
        assert!(take(12, 7, 7).is_empty());
        // Three frames on: what is submitted now has to be done.
        assert!(take(13, 9, 8).is_empty());
        assert!(take(13, 20, 8).is_empty(), "its epoch stays 9");
        assert_eq!(take(13, 20, 9), ['a']);
        assert_eq!(q.len(), 1);
        assert!(take(20, 30, 29).is_empty());
        assert_eq!(take(20, 40, 30), ['b']);
        assert!(take(99, 99, 99).is_empty());
    }

    #[test]
    fn the_oldest_leave_first_when_asked_for() {
        let q = Queue::new();
        for i in 0..5 {
            q.push(i, 0);
        }
        assert_eq!(q.take_oldest(2), [0, 1]);
        assert_eq!(q.take_if(|&i| i == 3), [3]);
        assert_eq!(q.take_oldest(9), [2, 4]);
        assert_eq!((q.len(), q.take_oldest(1).len()), (0, 0));
    }
}
