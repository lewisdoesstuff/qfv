//! The hot set: the few 64 KiB pages written so often that naming each
//! write costs more than moving the page every submission (S3.3: 168
//! pages). Pages in the set are moved whole at each drain, unguarded and
//! unlogged; pages leave it when they go quiet.

use crate::Range;

/// The hot set's default size (pages).
pub const DEFAULT_PAGES: usize = 168;

pub struct HotSet {
    // (implementation: WP-M3; a small open-addressed set + per-page counts)
}

impl HotSet {
    /// A set of at most `pages` pages.
    pub fn new(pages: usize) -> HotSet {
        todo!("WP-M3")
    }

    /// Counts a logged write to `page` (a [`crate::PAGE`]-aligned address);
    /// returns true if the page is (now) in the set.
    pub fn touch(&mut self, page: u64) -> bool {
        todo!("WP-M3")
    }

    pub fn contains(&self, page: u64) -> bool {
        todo!("WP-M3")
    }

    /// Ends a submission: pages with no write in the last `quiet` drains
    /// leave the set. Returns the pages that left.
    pub fn end_drain(&mut self, quiet: u32) -> Vec<u64> {
        todo!("WP-M3")
    }

    /// The pages to move whole this drain, coalesced into ranges.
    pub fn ranges(&self) -> Vec<Range> {
        todo!("WP-M3")
    }

    pub fn len(&self) -> usize {
        todo!("WP-M3")
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PAGE;

    #[test]
    #[ignore = "WP-M3: not built yet"]
    fn a_page_written_every_drain_joins_and_leaves_when_quiet() {
        let mut h = HotSet::new(4);
        for _ in 0..16 {
            h.touch(5 * PAGE);
            h.end_drain(8);
        }
        assert!(h.contains(5 * PAGE));
        for _ in 0..8 {
            h.end_drain(8);
        }
        assert!(!h.contains(5 * PAGE));
    }

    #[test]
    #[ignore = "WP-M3: not built yet"]
    fn never_more_than_its_size() {
        let mut h = HotSet::new(4);
        for d in 0..32 {
            for p in 0..10 {
                h.touch(p * PAGE);
            }
            h.end_drain(8);
            assert!(h.len() <= 4, "drain {d}");
        }
        assert_eq!(
            h.ranges().iter().map(|r| r.len()).sum::<u64>(),
            h.len() as u64 * PAGE
        );
    }
}
