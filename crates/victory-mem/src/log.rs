//! The producer write log: the only way a class B ([`crate::Class::Section`])
//! home learns its bytes changed. Producers name what they wrote, exactly;
//! the backend drains the log at submission and moves those units, nothing
//! else. No write-watch, no guard faults, no "is it current?" re-checks.

use crate::{Range, RangeTable, Unit};

/// Who wrote.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Producer {
    /// A DirectStorage request completed into title memory.
    DirectStorage,
    /// xmem mapped physical pages at an address (the pages' current bytes
    /// now show there).
    XmemMap,
    /// xmem unmapped a range (its homes go; nothing is moved).
    XmemUnmap,
    /// `CopyPageMappings`-style remap: pages moved between addresses, in
    /// queue order.
    XmemRemap,
    /// A write-back hook at a title write site (the title's own CPU writes,
    /// named by the hook).
    TitleHook(u16),
    /// Our own HLE code wrote title memory.
    Hle,
    /// The card wrote it (a shader or copy whose destination is a section):
    /// recorded so a later CPU reader knows to fetch, never moved to the card.
    Card,
}

/// One producer write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Write {
    pub range: Range,
    pub producer: Producer,
    /// The log's sequence number (total order of writes).
    pub seq: u64,
}

/// A drained batch: units to move, coalesced, in address order, with the
/// sequence number they are current up to.
#[derive(Debug, Default)]
pub struct Drained {
    pub units: Vec<Unit>,
    /// Writes whose range had no home (reported, never guessed at).
    pub homeless: Vec<Write>,
    /// Every write with `seq <= upto` is in `units` (or `homeless`).
    pub upto: u64,
}

/// A multi-producer log. `record` is called on title and HLE threads and
/// must stay cheap (one atomic plus a per-thread buffer push); `drain` is
/// called by the submitting thread.
pub struct WriteLog {
    // (implementation: WP-M2; per-thread buffers + a global sequence)
}

impl WriteLog {
    pub fn new() -> WriteLog {
        todo!("WP-M2")
    }

    /// Notes one write; returns its sequence number.
    pub fn record(&self, range: Range, producer: Producer) -> u64 {
        todo!("WP-M2")
    }

    /// Takes every write recorded so far, cuts each into units against
    /// `table` (rule 1: title-buffer units, no kind straddle), drops
    /// [`Producer::Card`] and [`Producer::XmemUnmap`] writes from the move
    /// list, and coalesces adjacent units of the same home.
    ///
    /// Aliases: a section's physical pages may show at several title
    /// addresses (0x2404 views: up to 9). Those addresses share one home
    /// (same arena and offset), so a write through any alias is one unit,
    /// moved once: units are deduplicated by home, not by address.
    pub fn drain(&self, table: &RangeTable) -> Drained {
        todo!("WP-M2")
    }

    /// The last sequence number handed out.
    pub fn seq(&self) -> u64 {
        todo!("WP-M2")
    }
}

impl Default for WriteLog {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ArenaId, Class, Home, Kind};

    fn table() -> RangeTable {
        let mut t = RangeTable::new();
        let home = Home {
            class: Class::Section,
            kind: Kind::CardOnly,
            arena: ArenaId(7),
            offset: 0,
        };
        t.insert(Range::new(0x4000_0000, 0x100_0000), home).unwrap();
        t
    }

    #[test]
    #[ignore = "WP-M2: not built yet"]
    fn drain_coalesces_adjacent_writes_and_keeps_order() {
        let log = WriteLog::new();
        let t = table();
        let a = log.record(Range::new(0x4000_0000, 0x1_0000), Producer::DirectStorage);
        let b = log.record(Range::new(0x4001_0000, 0x1_0000), Producer::XmemMap);
        assert!(b > a);
        let d = log.drain(&t);
        assert_eq!(d.units.len(), 1);
        assert_eq!(d.units[0].range, Range::new(0x4000_0000, 0x2_0000));
        assert_eq!(d.upto, b);
        assert!(log.drain(&t).units.is_empty());
    }

    #[test]
    #[ignore = "WP-M2: not built yet"]
    fn card_writes_and_unmaps_are_not_moved_and_homeless_writes_are_reported() {
        let log = WriteLog::new();
        let t = table();
        log.record(Range::new(0x4000_0000, 0x1_0000), Producer::Card);
        log.record(Range::new(0x4002_0000, 0x1_0000), Producer::XmemUnmap);
        log.record(Range::new(0x9000_0000, 0x1_0000), Producer::Hle);
        let d = log.drain(&t);
        assert!(d.units.is_empty());
        assert_eq!(d.homeless.len(), 1);
    }

    #[test]
    #[ignore = "WP-M2: not built yet"]
    fn record_from_many_threads_loses_nothing() {
        let log = std::sync::Arc::new(WriteLog::new());
        let t = table();
        let hs: Vec<_> = (0..8u64)
            .map(|i| {
                let log = log.clone();
                std::thread::spawn(move || {
                    for j in 0..1000u64 {
                        log.record(
                            Range::new(0x4000_0000 + (i * 1000 + j) * 0x100, 0x100),
                            Producer::TitleHook(1),
                        );
                    }
                })
            })
            .collect();
        hs.into_iter().for_each(|h| h.join().unwrap());
        let d = log.drain(&t);
        assert_eq!(
            d.units.iter().map(|u| u.range.len()).sum::<u64>(),
            8000 * 0x100
        );
    }
}
