//! The range table: every home, by title address, with exact per-arena
//! counters. The one place "what is this address?" is answered (rule 3:
//! never `VirtualQuery` on a path that runs per frame).

use crate::{Class, Home, Kind, Range};

/// An arena: one backing object (a class C piece, a sparse pool buffer, an
/// imported host range).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArenaId(pub u32);

/// Exact counters of one arena (bytes, not estimates).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArenaCounters {
    /// Bytes of title address space with a home in the arena.
    pub mapped: u64,
    /// Bytes of the arena's backing committed (card or PC memory).
    pub committed: u64,
    /// Bytes moved into the arena from producer writes, all time.
    pub written: u64,
    /// Lookups answered for the arena, all time (counted per thread and
    /// summed here off the hot path; never a shared atomic per lookup, G1).
    pub lookups: u64,
}

/// What [`RangeTable::insert`] refuses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TableError {
    /// The range overlaps a home already in the table (one home per address).
    Overlap { new: Range, existing: Range },
    /// An empty range.
    Empty,
}

/// Title address → home, as a sorted set of disjoint ranges.
///
/// The virtual map (layer 1): it changes only when an arena or a section
/// placeholder is made or goes (64 KiB page maps go to `PageTable`), so
/// readers use an immutable snapshot: the owner clones the current table,
/// edits the clone and publishes it as a new `Arc<RangeTable>`
/// (`Engine::edit_ranges`); recording and writing threads read the current
/// one with no lock (review G1: no `RwLock` and no shared atomic per
/// lookup). Lookups take `&self` and touch no shared state.
///
/// **Counters survive republishing** (review re-2, G1/WP-02): `mapped` is
/// computed from the entries of the snapshot asked; `committed`, `written`
/// and `lookups` live in one counter bank shared (`Arc`) by every clone, so
/// a count made through an old snapshot is not lost. Updating the bank never
/// takes a lock a lookup could wait on.
#[derive(Clone, Debug, Default)]
pub struct RangeTable {
    // (implementation: WP-M1; entries: a sorted Vec<(Range, Home)>;
    //  bank: Arc<CounterBank> shared by clones)
}

impl RangeTable {
    pub fn new() -> RangeTable {
        todo!("WP-M1")
    }

    /// Number of homes.
    pub fn len(&self) -> usize {
        todo!("WP-M1")
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Adds a home for `range`. Refuses overlap (one home per address).
    pub fn insert(&mut self, range: Range, home: Home) -> Result<(), TableError> {
        todo!("WP-M1")
    }

    /// Removes every home inside `range` (cutting homes that straddle its
    /// ends); returns the removed parts.
    pub fn remove(&mut self, range: Range) -> Vec<(Range, Home)> {
        todo!("WP-M1")
    }

    /// The home of `addr`, with the whole range that home covers.
    pub fn lookup(&self, addr: u64) -> Option<(Range, Home)> {
        todo!("WP-M1")
    }

    /// The homes overlapping `range`, in address order, each clipped to it.
    pub fn overlapping(&self, range: Range) -> Vec<(Range, Home)> {
        todo!("WP-M1")
    }

    /// The class of `addr` (a lookup that keeps only the class).
    pub fn class_of(&self, addr: u64) -> Option<Class> {
        self.lookup(addr).map(|(_, h)| h.class)
    }

    /// The kind of `addr`.
    pub fn kind_of(&self, addr: u64) -> Option<Kind> {
        self.lookup(addr).map(|(_, h)| h.kind)
    }

    /// One arena's counters.
    pub fn counters(&self, arena: ArenaId) -> ArenaCounters {
        todo!("WP-M1")
    }

    /// Every arena's counters (for the frame log and `vram_meter`).
    pub fn all_counters(&self) -> Vec<(ArenaId, ArenaCounters)> {
        todo!("WP-M1")
    }

    /// Counts bytes moved into `arena` (the write log's drain calls it).
    pub fn note_written(&self, arena: ArenaId, bytes: u64) {
        todo!("WP-M1")
    }

    /// Adds `n` lookups of `arena`, counted per thread by the reader (e.g.
    /// `AddrTable`'s thread-local tally) and merged here off the hot path.
    pub fn note_lookups(&self, arena: ArenaId, n: u64) {
        todo!("WP-M1")
    }

    /// Sets the bytes of `arena`'s backing committed now (the backend's
    /// allocator knows; e.g. backed class B pages × 64 KiB).
    pub fn set_committed(&self, arena: ArenaId, bytes: u64) {
        todo!("WP-M1")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn home(arena: u32, class: Class) -> Home {
        let kind = match class {
            Class::InPlace => Kind::PcCached,
            Class::Section => Kind::CardOnly,
            Class::CardArena => Kind::CardMapped,
        };
        Home {
            class,
            kind,
            arena: ArenaId(arena),
            offset: 0,
        }
    }

    #[test]
    #[ignore = "WP-M1: not built yet"]
    fn one_home_per_address() {
        let mut t = RangeTable::new();
        t.insert(
            Range::new(0x1000_0000, 0x20_0000),
            home(1, Class::CardArena),
        )
        .unwrap();
        assert!(matches!(
            t.insert(Range::new(0x1010_0000, 0x1_0000), home(2, Class::Section)),
            Err(TableError::Overlap { .. })
        ));
        assert_eq!(t.class_of(0x1000_0000), Some(Class::CardArena));
        assert_eq!(t.class_of(0x1020_0000), None);
    }

    #[test]
    #[ignore = "WP-M1: not built yet"]
    fn remove_cuts_straddling_homes_and_counters_stay_exact() {
        let mut t = RangeTable::new();
        t.insert(Range::new(0, 0x30_000), home(1, Class::InPlace))
            .unwrap();
        let gone = t.remove(Range::new(0x10_000, 0x10_000));
        assert_eq!(gone.len(), 1);
        assert_eq!(gone[0].0, Range::new(0x10_000, 0x10_000));
        assert!(t.lookup(0x18_000).is_none());
        assert_eq!(
            t.lookup(0x28_000).unwrap().0,
            Range::new(0x20_000, 0x10_000)
        );
        assert_eq!(t.counters(ArenaId(1)).mapped, 0x20_000);
    }

    #[test]
    #[ignore = "WP-M1: not built yet"]
    fn units_never_straddle_a_kind_boundary() {
        let mut t = RangeTable::new();
        t.insert(Range::new(0, 0x10_000), home(1, Class::CardArena))
            .unwrap();
        let pc = home(2, Class::InPlace); // a class A import right after class C
        t.insert(Range::new(0x10_000, 0x10_000), pc).unwrap();
        let u = crate::units(&t, Range::new(0x8_000, 0x10_000)).unwrap();
        assert_eq!(u.len(), 2);
        assert_eq!(u[0].range, Range::new(0x8_000, 0x8_000));
        assert_eq!(u[1].range, Range::new(0x10_000, 0x8_000));
        assert_eq!(
            crate::units(&t, Range::new(0x18_000, 0x10_000)),
            Err(Range::new(0x20_000, 0x8_000))
        );
    }

    #[test]
    #[ignore = "WP-M1: not built yet"]
    fn a_clone_is_a_snapshot_but_shares_the_counter_bank() {
        let mut t = RangeTable::new();
        t.insert(Range::new(0, 0x10_000), home(1, Class::InPlace))
            .unwrap();
        let old = t.clone();
        t.insert(Range::new(0x10_000, 0x10_000), home(1, Class::InPlace))
            .unwrap();
        assert!(old.lookup(0x18_000).is_none()); // the snapshot didn't change
        assert_eq!(old.counters(ArenaId(1)).mapped, 0x10_000);
        assert_eq!(t.counters(ArenaId(1)).mapped, 0x20_000);
        old.note_written(ArenaId(1), 100); // counted through the old snapshot
        old.note_lookups(ArenaId(1), 7);
        t.set_committed(ArenaId(1), 0x10_000);
        let c = t.counters(ArenaId(1));
        assert_eq!((c.written, c.lookups, c.committed), (100, 7, 0x10_000));
        assert_eq!(old.counters(ArenaId(1)).written, 100);
    }

    #[test]
    #[ignore = "WP-M1: not built yet"]
    fn overlapping_clips_and_keeps_address_order() {
        let mut t = RangeTable::new();
        t.insert(Range::new(0x30_000, 0x10_000), home(3, Class::Section))
            .unwrap();
        t.insert(Range::new(0x10_000, 0x10_000), home(1, Class::InPlace))
            .unwrap();
        let o = t.overlapping(Range::new(0x18_000, 0x20_000));
        assert_eq!(o.len(), 2);
        assert_eq!(o[0].0, Range::new(0x18_000, 0x8_000));
        assert_eq!(o[1].0, Range::new(0x30_000, 0x8_000));
        assert_eq!(o[1].1.arena, ArenaId(3));
    }

    /// 100k random inserts and removes against a naive byte-page model
    /// (WP-M1's own test).
    #[test]
    #[ignore = "WP-M1: not built yet"]
    fn random_inserts_and_removes_match_a_naive_model() {
        const G: u64 = 0x1000; // model granule
        let mut t = RangeTable::new();
        let mut model: Vec<Option<u32>> = vec![None; 1024]; // granule → arena
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut rnd = |m: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % m
        };
        for step in 0..100_000u32 {
            let start = rnd(1000);
            let len = 1 + rnd(24);
            let r = Range::new(start * G, len * G);
            let span = start as usize..(start + len) as usize;
            if rnd(2) == 0 {
                let arena = 1 + rnd(5) as u32;
                let free = model[span.clone()].iter().all(Option::is_none);
                let got = t.insert(r, home(arena, Class::InPlace));
                assert_eq!(got.is_ok(), free, "insert at step {step}");
                if free {
                    model[span].iter_mut().for_each(|g| *g = Some(arena));
                }
            } else {
                let gone = t.remove(r);
                let want: u64 =
                    model[span.clone()].iter().filter(|g| g.is_some()).count() as u64 * G;
                assert_eq!(gone.iter().map(|(r, _)| r.len()).sum::<u64>(), want);
                model[span].iter_mut().for_each(|g| *g = None);
            }
            let probe = rnd(1024);
            assert_eq!(
                t.lookup(probe * G).map(|(_, h)| h.arena.0),
                model[probe as usize],
                "lookup at step {step}"
            );
        }
        for a in 1..=5u32 {
            let want = model.iter().filter(|g| **g == Some(a)).count() as u64 * G;
            assert_eq!(t.counters(ArenaId(a)).mapped, want);
        }
    }
}
