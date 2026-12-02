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
/// readers use an immutable snapshot: the owner publishes a new
/// `Arc<RangeTable>` on change and recording threads read the current one
/// with no lock (review G1: no `RwLock` and no shared atomic per lookup).
/// This type does no locking of its own.
#[derive(Debug, Default)]
pub struct RangeTable {
    // (implementation: WP-M1; a sorted Vec<(Range, Home)> or a B-tree)
}

impl RangeTable {
    pub fn new() -> RangeTable {
        todo!("WP-M1")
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
}
