//! Page-mapping calls under the vk backend (`VICTORY_BACKEND=vk`, P2c,
//! `victory-notes/vk/p2-design-2026-12-02.md` D1).
//!
//! `CopyPageMappingsBatchX` changes the engine's page table at the call (xmem
//! feeds `Engine::map`), and the binds go out at the next release. A list the
//! title submitted before the call and the submitter still holds is released
//! after it, so it sees the new mapping (the console orders the change on the
//! queue). Q09 option B (the map as a queue item) waits for data: this counts
//! the calls that land while the calling title queue holds work, and logs the
//! first few. A nonzero count at the house is the trigger.
//!
//! The counting is a pure type ([`Tally`]) so it is tested without a card;
//! `queue.rs` feeds the global one.

use std::sync::atomic::{AtomicU64, Ordering};

/// How many "remap while held" events are logged.
const SAID_AT_MOST: u64 = 8;

/// Counters of the page-mapping calls (the house report logs them).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    /// `CopyPageMappingsBatchX` calls.
    pub calls: u64,
    /// Calls made while the calling queue held work (the Q09 trigger).
    pub calls_held: u64,
    /// Pages mapped (kinds 0 and 1: a run of pool pages, one page repeated).
    pub pages_mapped: u64,
    /// Pages unmapped (kind 2).
    pub pages_unmapped: u64,
}

/// What a call maps and unmaps, in 64 KiB pages.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Pages {
    pub mapped: u64,
    pub unmapped: u64,
}

impl Pages {
    /// Adds one range of the title's batch: `kind` 0 maps `count` pool pages
    /// from `start` on, 1 maps pool page `start` `count` times, 2 unmaps, 3
    /// leaves them. A map that is not inside the pool (`pool_pages`) fails in
    /// the mapper, so it is not counted.
    pub(crate) fn add(&mut self, kind: u32, start: u32, count: u32, pool_pages: u32) {
        let inside = |pages: u32| start.checked_add(pages).is_some_and(|e| e <= pool_pages);
        match kind {
            0 if inside(count) => self.mapped += u64::from(count),
            1 if inside(1) => self.mapped += u64::from(count),
            2 => self.unmapped += u64::from(count),
            _ => {}
        }
    }
}

/// The counters, atomically.
#[derive(Default)]
pub(crate) struct Tally {
    calls: AtomicU64,
    calls_held: AtomicU64,
    pages_mapped: AtomicU64,
    pages_unmapped: AtomicU64,
}

impl Tally {
    pub(crate) const fn new() -> Tally {
        Tally {
            calls: AtomicU64::new(0),
            calls_held: AtomicU64::new(0),
            pages_mapped: AtomicU64::new(0),
            pages_unmapped: AtomicU64::new(0),
        }
    }

    /// One call, made while the calling queue did (`held`) or did not hold
    /// work. Returns the number of this held event if it is one of the first
    /// few (the caller logs those).
    pub(crate) fn note(&self, held: bool, pages: Pages) -> Option<u64> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.pages_mapped.fetch_add(pages.mapped, Ordering::Relaxed);
        self.pages_unmapped
            .fetch_add(pages.unmapped, Ordering::Relaxed);
        if !held {
            return None;
        }
        let n = self.calls_held.fetch_add(1, Ordering::Relaxed) + 1;
        (n <= SAID_AT_MOST).then_some(n)
    }

    pub(crate) fn counters(&self) -> Counters {
        Counters {
            calls: self.calls.load(Ordering::Relaxed),
            calls_held: self.calls_held.load(Ordering::Relaxed),
            pages_mapped: self.pages_mapped.load(Ordering::Relaxed),
            pages_unmapped: self.pages_unmapped.load(Ordering::Relaxed),
        }
    }
}

static TALLY: Tally = Tally::new();

/// A page-mapping call on `queue`, `held` as read before the map work.
pub(crate) fn note_page_call(queue: victory_vk::submit::QueueKind, held: bool, pages: Pages) {
    if let Some(n) = TALLY.note(held, pages) {
        tracing::info!(
            n,
            ?queue,
            mapped = pages.mapped,
            unmapped = pages.unmapped,
            "vk: a page mapping while the queue holds work (Q09 option B's trigger)"
        );
    }
}

/// The counters of the process (the house report).
pub fn counters() -> Counters {
    TALLY.counters()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_call_is_counted_and_a_held_one_twice() {
        let t = Tally::new();
        assert_eq!(t.counters(), Counters::default());
        assert_eq!(
            t.note(
                false,
                Pages {
                    mapped: 3,
                    unmapped: 1
                }
            ),
            None
        );
        assert_eq!(
            t.note(
                true,
                Pages {
                    mapped: 2,
                    unmapped: 0
                }
            ),
            Some(1)
        );
        assert_eq!(
            t.counters(),
            Counters {
                calls: 2,
                calls_held: 1,
                pages_mapped: 5,
                pages_unmapped: 1,
            }
        );
    }

    #[test]
    fn only_the_first_eight_held_calls_are_logged() {
        let t = Tally::new();
        let said: Vec<Option<u64>> = (0..10).map(|_| t.note(true, Pages::default())).collect();
        let want: Vec<Option<u64>> = (1..=8).map(Some).chain([None, None]).collect();
        assert_eq!(said, want);
        // A call that is not held never says anything, and never counts as
        // held.
        assert_eq!(t.note(false, Pages::default()), None);
        assert_eq!(t.counters().calls, 11);
        assert_eq!(t.counters().calls_held, 10);
    }

    #[test]
    fn ranges_count_as_the_mapper_takes_them() {
        let mut p = Pages::default();
        p.add(0, 0, 4, 8); // 4 pool pages from 0: mapped
        p.add(1, 7, 16, 8); // pool page 7, 16 times: mapped
        p.add(2, 0, 3, 8); // unmapped (start is not used)
        p.add(3, 0, 9, 8); // left as they are
        p.add(0, 6, 4, 8); // runs past the pool: fails in the mapper
        p.add(1, 8, 2, 8); // page 8 is not in the pool
        p.add(0, u32::MAX, 2, 8); // overflow
        p.add(9, 0, 5, 8); // not a kind
        assert_eq!(
            p,
            Pages {
                mapped: 20,
                unmapped: 3
            }
        );
    }
}
