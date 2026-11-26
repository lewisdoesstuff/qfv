//! The notes of title bytes sent up to a copy in the card's memory, kept
//! until every fetch still to be merged came after them (`Card::sent`,
//! `crate::shadow::card_dirty`, `Shadow::card_merge_relay`), indexed by the
//! copy's 64 KiB pages.
//!
//! Why: since base17 the guards see streamed pages written at their other
//! addresses, and a merge under flights sends each changed run of such a
//! page on its own: 96,000-265,000 runs a frame (runs 123, 142). Each run is
//! a note. The relay's merge of every fetched piece looked through all of a
//! copy's notes (and all its runs not yet sent), under the locks that the
//! submitting thread takes to note runs (`card_changed`) and to send them
//! (`card_dirty`); and `card_dirty` went through all of them again at every
//! submission to drop the old ones. Here a piece looks only at the notes of
//! its pages, and old notes go in the order they were sent.

use std::collections::{HashMap, VecDeque};

use crate::watch::PAGE;

/// Notes (from, to, send number) of one copy (offsets in the copy).
#[derive(Default)]
pub(crate) struct SentNotes {
    /// Per page: the notes that touch it, in the order they were sent.
    pages: HashMap<usize, Vec<(usize, usize, u64)>>,
    /// Send numbers in order, with the pages their notes went to.
    order: VecDeque<(u64, Vec<usize>)>,
    /// Masked pages sent (`crate::merge_mask`), in send order.
    masked: VecDeque<(u64, crate::merge_mask::Masked)>,
}

impl SentNotes {
    fn keys(from: usize, to: usize) -> std::ops::RangeInclusive<usize> {
        from / PAGE..=(to.max(from + 1) - 1) / PAGE
    }

    /// Notes `ranges`, sent as send `sent_as` (higher than any before).
    pub(crate) fn push(&mut self, ranges: &[(usize, usize)], sent_as: u64) {
        if ranges.is_empty() {
            return;
        }
        let mut touched = Vec::new();
        for &(a, b) in ranges {
            for key in Self::keys(a, b) {
                let v = self.pages.entry(key).or_default();
                v.push((a, b, sent_as));
                if touched.last() != Some(&key) && !touched.contains(&key) {
                    touched.push(key);
                }
            }
        }
        self.order.push_back((sent_as, touched));
    }

    /// Notes masked pages, sent as send `sent_as`.
    pub(crate) fn push_masked(&mut self, masked: &[crate::merge_mask::Masked], sent_as: u64) {
        self.masked
            .extend(masked.iter().map(|m| (sent_as, m.clone())));
    }

    /// The masked pages sent after send `fetched_after` that touch
    /// `[from, to)`.
    pub(crate) fn masked_touching(
        &self,
        fetched_after: u64,
        from: usize,
        to: usize,
    ) -> Vec<crate::merge_mask::Masked> {
        self.masked
            .iter()
            .filter(|(n, m)| *n > fetched_after && m.touches(from, to))
            .map(|(_, m)| m.clone())
            .collect()
    }

    /// Whether it holds no notes.
    pub(crate) fn is_empty(&self) -> bool {
        self.order.is_empty() && self.masked.is_empty()
    }

    /// Drops the notes of sends at or before `fetched`.
    pub(crate) fn prune(&mut self, fetched: u64) {
        while self.masked.front().is_some_and(|m| m.0 <= fetched) {
            self.masked.pop_front();
        }
        while self.order.front().is_some_and(|f| f.0 <= fetched) {
            let Some((_, keys)) = self.order.pop_front() else {
                break;
            };
            for key in keys {
                if let Some(v) = self.pages.get_mut(&key) {
                    // In send order: the old ones are a prefix.
                    let old = v.partition_point(|s| s.2 <= fetched);
                    v.drain(..old);
                    if v.is_empty() {
                        self.pages.remove(&key);
                    }
                }
            }
        }
    }

    /// The notes that touch `[from, to)`, each once (the caller filters by
    /// send number).
    ///
    /// Only those: this runs for every piece the relay merges, and a copy
    /// of more (all of a copy's notes, as the unindexed form of this made,
    /// `VICTORY_SENT_INDEX=0`, retired) was a fresh allocation of megabytes
    /// each time: runs 163 and 165, 300,000-1,300,000 page faults a frame,
    /// the relay 449 ms late.
    pub(crate) fn touching(&self, from: usize, to: usize) -> Vec<(usize, usize, u64)> {
        let mut out: Vec<(usize, usize, u64)> = Vec::new();
        let keys = Self::keys(from, to);
        let first = *keys.start();
        for key in keys {
            if let Some(v) = self.pages.get(&key) {
                // A note over several pages is in each: taken at the first
                // of them that this asks about.
                out.extend(
                    v.iter()
                        .copied()
                        .filter(|s| s.0 < to && s.1 > from && (key == first || s.0 / PAGE == key)),
                );
            }
        }
        out
    }
}

impl From<Vec<(usize, usize, u64)>> for SentNotes {
    fn from(notes: Vec<(usize, usize, u64)>) -> SentNotes {
        let mut s = SentNotes::default();
        for (a, b, n) in notes {
            s.push(&[(a, b)], n);
        }
        s
    }
}

/// The runs of `dirty` that touch `[from, to)`; `sorted`: they are in order
/// and apart (as `card_changed` keeps them while runs come in order), so a
/// binary search finds them.
pub(crate) fn dirty_touching(
    dirty: &[(usize, usize)],
    sorted: bool,
    from: usize,
    to: usize,
) -> Vec<(usize, usize)> {
    if sorted {
        let at = dirty.partition_point(|r| r.1 <= from);
        dirty[at..]
            .iter()
            .copied()
            .take_while(|r| r.0 < to)
            .collect()
    } else {
        dirty
            .iter()
            .copied()
            .filter(|&(a, b)| a < to && b > from)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(
        notes: &[(usize, usize, u64)],
        fetched: u64,
        from: usize,
        to: usize,
    ) -> Vec<(usize, usize, u64)> {
        let mut v: Vec<_> = notes
            .iter()
            .copied()
            .filter(|s| s.2 > fetched && s.0 < to && s.1 > from)
            .collect();
        v.sort_unstable();
        v
    }

    /// Against the flat list: every query and every prune gives the same
    /// notes, including notes over several pages and queries over several.
    #[test]
    fn the_index_answers_as_the_flat_list() {
        let mut notes = Vec::new();
        let mut s = SentNotes::default();
        let mut seed = 0x1234_5678u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as usize
        };
        for send in 1..=40u64 {
            let mut batch = Vec::new();
            for _ in 0..next() % 30 {
                let a = next() % (8 * PAGE);
                let b = a + 1 + next() % (if next() % 8 == 0 { 3 * PAGE } else { 64 });
                batch.push((a, b));
                notes.push((a, b, send));
            }
            s.push(&batch, send);
            if send % 7 == 0 {
                let fetched = send - 5;
                s.prune(fetched);
                notes.retain(|n| n.2 > fetched);
            }
            for _ in 0..20 {
                let from = next() % (9 * PAGE);
                let to = from + 1 + next() % (2 * PAGE);
                let fetched = send.saturating_sub(next() as u64 % 10);
                let touching = s.touching(from, to);
                assert!(
                    touching.iter().all(|n| n.0 < to && n.1 > from),
                    "only notes in the range"
                );
                let mut got: Vec<_> = touching.into_iter().filter(|n| n.2 > fetched).collect();
                got.sort_unstable();
                got.dedup();
                assert_eq!(
                    got,
                    flat(&notes, fetched, from, to),
                    "send {send}, {from:#x}..{to:#x}"
                );
            }
        }
    }

    #[test]
    fn dirty_runs_found_by_search_as_by_scan() {
        let dirty: Vec<(usize, usize)> = (0..500).map(|i| (i * 100 + 7, i * 100 + 40)).collect();
        for (from, to) in [
            (0, 8),
            (40, 107),
            (39, 41),
            (1000, 1007),
            (49_950, 60_000),
            (5, 5_000),
        ] {
            assert_eq!(
                dirty_touching(&dirty, true, from, to),
                dirty_touching(&dirty, false, from, to)
            );
        }
    }
}
