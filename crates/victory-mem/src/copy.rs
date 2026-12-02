//! Copy policy (rule 2): every copy names its exact range; a copy whose
//! source is card or uncached memory is refused unless it is bounded and
//! its range was written by a producer the reader needs. Whole-buffer
//! "just in case" copies are what made the old path slow.

use crate::{Kind, Range, RangeTable, Unit};

/// Largest copy out of card/uncached memory one request may make (a frame's
/// worth at ~76 MB/s CPU read speed is ~1 MiB; larger needs a card copy).
pub const MAX_SLOW_READ: u64 = 0x10_0000;

/// What a copy is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Purpose {
    /// Moving producer writes to their home (the write log's drain).
    Drain,
    /// A CPU reader (title or HLE) needs card-written bytes.
    CpuRead,
    /// Staging for a texture upload or detile.
    Staging,
}

/// A planned copy: the units to move, all bounded and of one kind each.
#[derive(Debug, PartialEq, Eq)]
pub struct CopyPlan {
    pub units: Vec<Unit>,
    /// Bytes read from card or uncached memory by the CPU.
    pub slow_read: u64,
}

/// Why a copy is refused.
#[derive(Debug, PartialEq, Eq)]
pub enum Refused {
    /// The source range has no home.
    Homeless(Range),
    /// The CPU would read more than [`MAX_SLOW_READ`] from card or
    /// uncached memory: do it on the card or name a smaller range.
    SlowReadTooBig { range: Range, bytes: u64 },
    /// An unbounded request (a whole arena or buffer with no producer
    /// range behind it).
    Unbounded(Range),
}

/// Plans a copy of `src` for `purpose`. `written`: whether a producer
/// write covers `src` (a CPU read of card memory nothing wrote is refused
/// as [`Refused::Unbounded`]).
pub fn plan(
    table: &RangeTable,
    src: Range,
    purpose: Purpose,
    written: bool,
) -> Result<CopyPlan, Refused> {
    todo!("WP-M3")
}

/// Whether the CPU reading `kind` is a slow read (card or write-combined).
pub const fn slow_for_cpu(kind: Kind) -> bool {
    matches!(kind, Kind::CardMapped | Kind::CardOnly)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ArenaId, Class, Home};

    #[test]
    #[ignore = "WP-M3: not built yet"]
    fn big_or_unwritten_reads_of_card_memory_are_refused() {
        let mut t = RangeTable::new();
        let card = Home {
            class: Class::CardArena,
            kind: Kind::CardMapped,
            arena: ArenaId(1),
            offset: 0,
        };
        t.insert(Range::new(0, 0x100_0000), card).unwrap();
        assert!(matches!(
            plan(&t, Range::new(0, 0x100_0000), Purpose::CpuRead, true),
            Err(Refused::SlowReadTooBig { .. })
        ));
        assert!(matches!(
            plan(&t, Range::new(0, 0x1000), Purpose::CpuRead, false),
            Err(Refused::Unbounded(_))
        ));
        let ok = plan(&t, Range::new(0, 0x1000), Purpose::CpuRead, true).unwrap();
        assert_eq!(ok.slow_read, 0x1000);
    }
}
