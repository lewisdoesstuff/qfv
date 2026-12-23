//! Counters that many threads add to.
//!
//! One shared `AtomicU64` that every descriptor call adds to moves its cache
//! line from core to core at each of them. [`Sharded`] and [`ShardedSet`]
//! keep 16 parts, each on cache lines of its own, and give every thread one
//! of them, so an add is nearly always to a line this core holds already.
//!
//! Invariant: nothing is lost. A take swaps each part to 0, so every add is
//! in exactly one take, as with a single counter. A take is not one moment
//! for all parts, which the 10 s lines (its only readers) do not need.
//!
//! `crate::hot_count` keeps a thread's adds to itself until there are 256 of
//! them; these counts are never short, for lines whose numbers are compared
//! with each other.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

/// The parts of a counter.
const PARTS: usize = 16;

/// A counter added to from many threads: one cache line each of 16 parts.
pub(crate) struct Sharded([Padded; PARTS]);

#[repr(align(64))]
struct Padded(AtomicU64);

impl Sharded {
    pub(crate) const fn new() -> Self {
        Sharded([const { Padded(AtomicU64::new(0)) }; PARTS])
    }

    /// Adds `n` to this thread's part.
    #[inline]
    pub(crate) fn add(&self, n: u64) {
        self.0[part()].0.fetch_add(n, Relaxed);
    }

    /// The sum since the last take.
    pub(crate) fn take(&self) -> u64 {
        self.0.iter().map(|p| p.0.swap(0, Relaxed)).sum()
    }
}

/// `N` counters added to from many threads. A thread's counters lie together,
/// so adding to several of them in turn touches few lines.
pub(crate) struct ShardedSet<const N: usize>([PaddedSet<N>; PARTS]);

#[repr(align(64))]
struct PaddedSet<const N: usize>([AtomicU64; N]);

impl<const N: usize> ShardedSet<N> {
    pub(crate) const fn new() -> Self {
        ShardedSet([const { PaddedSet([const { AtomicU64::new(0) }; N]) }; PARTS])
    }

    /// Adds `n` to counter `i` in this thread's part.
    #[inline]
    pub(crate) fn add(&self, i: usize, n: u64) {
        self.0[part()].0[i].fetch_add(n, Relaxed);
    }

    /// Each counter's sum since the last take.
    pub(crate) fn take(&self) -> [u64; N] {
        let mut sums = [0u64; N];
        for part in &self.0 {
            for (sum, c) in sums.iter_mut().zip(&part.0) {
                *sum += c.swap(0, Relaxed);
            }
        }
        sums
    }
}

/// This thread's part, the same for every counter (0 while the thread's
/// locals go away).
#[inline]
fn part() -> usize {
    std::thread_local! {
        static PART: usize = {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            NEXT.fetch_add(1, Relaxed) % PARTS
        };
    }
    PART.try_with(|p| *p).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every add is in exactly one take, however the takes fall between them.
    #[test]
    fn a_take_loses_and_repeats_nothing() {
        let c = Sharded::new();
        let taken = std::thread::scope(|s| {
            let adders: Vec<_> = (0..24u64)
                .map(|t| {
                    let c = &c;
                    s.spawn(move || {
                        for i in 0..1000 {
                            c.add(t + i % 3);
                        }
                    })
                })
                .collect();
            let mut taken = 0;
            while adders.iter().any(|a| !a.is_finished()) {
                taken += c.take();
            }
            taken
        });
        let want: u64 = (0..24u64)
            .map(|t| (0..1000).map(|i| t + i % 3).sum::<u64>())
            .sum();
        assert_eq!(taken + c.take(), want);
        assert_eq!(c.take(), 0);
    }

    /// The counters of a set are told apart, from any thread.
    #[test]
    fn a_set_keeps_its_counters_apart() {
        let c = ShardedSet::<11>::new();
        std::thread::scope(|s| {
            for _ in 0..20 {
                s.spawn(|| {
                    for i in 0..11 {
                        c.add(i, i as u64 + 1);
                    }
                });
            }
        });
        assert_eq!(c.take(), std::array::from_fn(|i| 20 * (i as u64 + 1)));
        assert_eq!(c.take(), [0; 11]);
    }

    /// The parts share no cache line.
    #[test]
    fn each_part_has_lines_of_its_own() {
        assert_eq!(size_of::<Sharded>(), PARTS * 64);
        assert_eq!(align_of::<Sharded>(), 64);
        assert_eq!(size_of::<ShardedSet<11>>(), PARTS * 128);
        assert_eq!(align_of::<ShardedSet<11>>(), 64);
    }
}
