//! The range table: every home, by title address, with exact per-arena
//! counters. The one place "what is this address?" is answered (rule 3:
//! never `VirtualQuery` on a path that runs per frame).

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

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
///
/// **Home offsets follow the range.** A home's `offset` is the offset of its
/// range's *start*, so every part this table returns or keeps after a cut
/// ([`remove`](RangeTable::remove), [`overlapping`](RangeTable::overlapping),
/// [`crate::units`]) carries the home with `offset` moved by the distance
/// from the original start. `lookup` returns the whole entry, unmoved.
#[derive(Clone, Debug, Default)]
pub struct RangeTable {
    /// Sorted by `start`, pairwise disjoint, none empty.
    entries: Vec<(Range, Home)>,
    /// `committed`/`written`/`lookups`, shared by every clone.
    bank: Arc<CounterBank>,
}

/// One arena's atomic counters in the bank.
#[derive(Debug, Default)]
struct Slot {
    committed: AtomicU64,
    written: AtomicU64,
    lookups: AtomicU64,
}

/// The counters that survive republishing. The mutex guards only the
/// arena → slot map and is taken by writers of the bank (`note_*`,
/// `set_committed`) and by `counters` readers; `lookup` never touches the
/// bank. The counts themselves are atomics.
#[derive(Debug, Default)]
struct CounterBank {
    slots: Mutex<HashMap<ArenaId, Arc<Slot>>>,
}

impl CounterBank {
    fn lock(&self) -> MutexGuard<'_, HashMap<ArenaId, Arc<Slot>>> {
        self.slots.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The slot of `arena`, made if it is new.
    fn slot(&self, arena: ArenaId) -> Arc<Slot> {
        self.lock().entry(arena).or_default().clone()
    }
}

/// `home` for the part of an entry that starts `by` bytes after the entry's
/// own start.
fn moved(home: Home, by: u64) -> Home {
    Home {
        offset: home.offset + by,
        ..home
    }
}

impl RangeTable {
    pub fn new() -> RangeTable {
        RangeTable::default()
    }

    /// Number of homes.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Every home, sorted by start and pairwise disjoint (borrowed: a diff
    /// of two snapshots walks these without copying, XLAT-2's epochs).
    pub fn entries(&self) -> &[(Range, Home)] {
        &self.entries
    }

    /// Adds a home for `range`. Refuses overlap (one home per address).
    pub fn insert(&mut self, range: Range, home: Home) -> Result<(), TableError> {
        if range.is_empty() {
            return Err(TableError::Empty);
        }
        // The first entry that ends after `range` starts; it is the only
        // candidate to overlap (entries are disjoint and sorted).
        let at = self.entries.partition_point(|(r, _)| r.end <= range.start);
        if let Some((existing, _)) = self.entries.get(at) {
            if existing.start < range.end {
                return Err(TableError::Overlap {
                    new: range,
                    existing: *existing,
                });
            }
        }
        self.entries.insert(at, (range, home));
        Ok(())
    }

    /// Removes every home inside `range` (cutting homes that straddle its
    /// ends); returns the removed parts.
    ///
    /// Each kept part keeps its `Home` with `offset` moved by the cut (the
    /// right-hand part of a straddling home starts later in the arena); each
    /// returned part likewise carries the offset of its own start.
    pub fn remove(&mut self, range: Range) -> Vec<(Range, Home)> {
        let mut gone = Vec::new();
        if range.is_empty() {
            return gone;
        }
        let lo = self.entries.partition_point(|(r, _)| r.end <= range.start);
        let hi = lo + self.entries[lo..].partition_point(|(r, _)| r.start < range.end);
        if lo == hi {
            return gone;
        }
        // At most two parts survive: the left of the first, the right of
        // the last.
        let mut kept: Vec<(Range, Home)> = Vec::with_capacity(2);
        for &(r, h) in &self.entries[lo..hi] {
            let cut = Range {
                start: r.start.max(range.start),
                end: r.end.min(range.end),
            };
            if r.start < cut.start {
                kept.push((
                    Range {
                        start: r.start,
                        end: cut.start,
                    },
                    h,
                ));
            }
            gone.push((cut, moved(h, cut.start - r.start)));
            if cut.end < r.end {
                kept.push((
                    Range {
                        start: cut.end,
                        end: r.end,
                    },
                    moved(h, cut.end - r.start),
                ));
            }
        }
        self.entries.splice(lo..hi, kept);
        gone
    }

    /// The home of `addr`, with the whole range that home covers.
    pub fn lookup(&self, addr: u64) -> Option<(Range, Home)> {
        let after = self.entries.partition_point(|(r, _)| r.start <= addr);
        let (r, h) = *self.entries.get(after.checked_sub(1)?)?;
        r.contains(addr).then_some((r, h))
    }

    /// The homes overlapping `range`, in address order, each clipped to it
    /// (with the home's `offset` moved to the clipped part's start).
    pub fn overlapping(&self, range: Range) -> Vec<(Range, Home)> {
        if range.is_empty() {
            return Vec::new();
        }
        let lo = self.entries.partition_point(|(r, _)| r.end <= range.start);
        self.entries[lo..]
            .iter()
            .take_while(|(r, _)| r.start < range.end)
            .map(|&(r, h)| {
                let part = Range {
                    start: r.start.max(range.start),
                    end: r.end.min(range.end),
                };
                (part, moved(h, part.start - r.start))
            })
            .collect()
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
    ///
    /// `mapped` is summed over this snapshot's entries (a walk of the table:
    /// for the frame log, not for a per-draw path).
    pub fn counters(&self, arena: ArenaId) -> ArenaCounters {
        let mapped = self
            .entries
            .iter()
            .filter(|(_, h)| h.arena == arena)
            .map(|(r, _)| r.len())
            .sum();
        let mut c = ArenaCounters {
            mapped,
            ..ArenaCounters::default()
        };
        if let Some(slot) = self.bank.lock().get(&arena) {
            c.committed = slot.committed.load(Ordering::Relaxed);
            c.written = slot.written.load(Ordering::Relaxed);
            c.lookups = slot.lookups.load(Ordering::Relaxed);
        }
        c
    }

    /// Every arena's counters (for the frame log and `vram_meter`): each
    /// arena that has a home in this snapshot or any count in the bank, by
    /// arena id.
    pub fn all_counters(&self) -> Vec<(ArenaId, ArenaCounters)> {
        let mut all: BTreeMap<ArenaId, ArenaCounters> = BTreeMap::new();
        for (r, h) in &self.entries {
            all.entry(h.arena).or_default().mapped += r.len();
        }
        for (arena, slot) in self.bank.lock().iter() {
            let c = all.entry(*arena).or_default();
            c.committed = slot.committed.load(Ordering::Relaxed);
            c.written = slot.written.load(Ordering::Relaxed);
            c.lookups = slot.lookups.load(Ordering::Relaxed);
        }
        all.into_iter().collect()
    }

    /// Counts bytes moved into `arena` (the write log's drain calls it).
    pub fn note_written(&self, arena: ArenaId, bytes: u64) {
        self.bank
            .slot(arena)
            .written
            .fetch_add(bytes, Ordering::Relaxed);
    }

    /// Adds `n` lookups of `arena`, counted per thread by the reader (e.g.
    /// `AddrTable`'s thread-local tally) and merged here off the hot path.
    pub fn note_lookups(&self, arena: ArenaId, n: u64) {
        self.bank
            .slot(arena)
            .lookups
            .fetch_add(n, Ordering::Relaxed);
    }

    /// Sets the bytes of `arena`'s backing committed now (the backend's
    /// allocator knows; e.g. backed class B pages × 64 KiB).
    pub fn set_committed(&self, arena: ArenaId, bytes: u64) {
        self.bank
            .slot(arena)
            .committed
            .store(bytes, Ordering::Relaxed);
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

    #[test]
    fn cut_parts_carry_the_offset_of_their_own_start() {
        let mut t = RangeTable::new();
        let mut h = home(1, Class::InPlace);
        h.offset = 0x100_000;
        t.insert(Range::new(0x40_000, 0x30_000), h).unwrap();
        let gone = t.remove(Range::new(0x50_000, 0x10_000));
        assert_eq!(gone[0].1.offset, 0x110_000);
        assert_eq!(t.lookup(0x40_000).unwrap().1.offset, 0x100_000);
        assert_eq!(t.lookup(0x60_000).unwrap().1.offset, 0x120_000);
        let o = t.overlapping(Range::new(0x68_000, 0x4_000));
        assert_eq!(o[0].0, Range::new(0x68_000, 0x4_000));
        assert_eq!(o[0].1.offset, 0x128_000);
        let u = crate::units(&t, Range::new(0x44_000, 0x4_000)).unwrap();
        assert_eq!(u[0].home.offset, 0x104_000);
    }

    #[test]
    fn units_reports_a_gap_in_the_middle_and_empty_ranges() {
        let mut t = RangeTable::new();
        t.insert(Range::new(0, 0x10_000), home(1, Class::InPlace))
            .unwrap();
        t.insert(Range::new(0x30_000, 0x10_000), home(2, Class::InPlace))
            .unwrap();
        assert_eq!(
            crate::units(&t, Range::new(0x8_000, 0x40_000)),
            Err(Range::new(0x10_000, 0x20_000))
        );
        assert_eq!(
            crate::units(&t, Range::new(0x20_000, 0x20_000)),
            Err(Range::new(0x20_000, 0x10_000))
        );
        assert_eq!(crate::units(&t, Range::new(0x5_000, 0)), Ok(vec![]));
        assert_eq!(
            t.insert(Range::new(0x50_000, 0), home(3, Class::InPlace)),
            Err(TableError::Empty)
        );
        assert!(t.remove(Range::new(0x10_000, 0x20_000)).is_empty());
    }

    #[test]
    fn all_counters_lists_arenas_by_id_with_bank_only_arenas() {
        let mut t = RangeTable::new();
        t.insert(Range::new(0, 0x10_000), home(5, Class::InPlace))
            .unwrap();
        t.insert(Range::new(0x10_000, 0x8_000), home(2, Class::InPlace))
            .unwrap();
        t.note_written(ArenaId(9), 4);
        let all = t.all_counters();
        let ids: Vec<u32> = all.iter().map(|(a, _)| a.0).collect();
        assert_eq!(ids, vec![2, 5, 9]);
        assert_eq!(all[0].1.mapped, 0x8_000);
        assert_eq!(all[2].1.written, 4);
        assert_eq!(all[2].1.mapped, 0);
    }

    /// 100k random inserts and removes against a naive byte-page model
    /// (WP-M1's own test).
    #[test]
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
