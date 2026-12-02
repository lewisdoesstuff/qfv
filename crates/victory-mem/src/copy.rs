//! Copy policy (rule 2): every copy names its exact range, cut at homes; a
//! CPU read of card or uncached memory is refused unless it is bounded and
//! something wrote its range. Whole-buffer "just in case" copies are what
//! made the old path slow (Option E: one 4 MB buffer from uncached memory
//! ~100 ms; `redesign/inplace-classc-option-e-2026-12-02.md`).
//!
//! Wired to ownership (review re-2 C-new-2.4): for class B the page tables
//! answer "did the card write this?", so a CPU read of class B returns the
//! card-owned runs to fetch through [`OwnershipTable::acquire_for_cpu`]
//! (a card copy into the cached staging ring, never a CPU read of card
//! memory). Owner: vk-mem + Sonnet (WP-M3).

use crate::own::{Owner, OwnershipTable};
use crate::page::PageTable;
use crate::{Class, Kind, PAGE, PhysRange, Range, RangeTable, Unit, units};

/// Largest copy out of card/uncached memory one request may make (a frame's
/// worth at ~76 MB/s CPU read speed is ~1 MiB; larger needs a card copy).
pub const MAX_SLOW_READ: u64 = 0x10_0000;

/// What a copy is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Purpose {
    /// A CPU reader (title or HLE) needs the current bytes of `src` in
    /// title memory.
    CpuRead,
    /// Staging for a texture upload or detile: the CPU reads `src` to fill
    /// the staging ring.
    Staging,
}

/// A planned copy.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct CopyPlan {
    /// Units the CPU reads directly, each in one home of one kind (class A
    /// and C; class B units are listed for `Staging`, whose source is the
    /// title's CPU bytes, but never for `CpuRead`, which reads title bytes
    /// in place).
    pub units: Vec<Unit>,
    /// Bytes of `units` read from card or uncached memory by the CPU.
    pub slow_read: u64,
    /// Class B runs the card owns: acquire them
    /// (`OwnershipTable::acquire_for_cpu`) before the read.
    pub fetch: Vec<PhysRange>,
}

/// Why a copy is refused.
#[derive(Debug, PartialEq, Eq)]
pub enum Refused {
    /// Part of the source range has no home, or is class B with no page
    /// mapped.
    Homeless(Range),
    /// The CPU would read more than [`MAX_SLOW_READ`] from card or
    /// uncached memory: do it on the card or name a smaller range.
    SlowReadTooBig { range: Range, bytes: u64 },
    /// A CPU read of class C bytes nothing is known to have written (no
    /// producer or card write behind it): an "in case" copy.
    Unbounded(Range),
}

/// Plans a copy of `src` for `purpose`.
///
/// - Class A (cached PC memory): read in place; never slow.
/// - Class C (card memory at the title's address): a slow CPU read,
///   bounded by [`MAX_SLOW_READ`] summed over the plan, and only if
///   `written` (the caller knows a producer or card write covers `src`;
///   class C has no page ownership).
/// - Class B: for `CpuRead`, the runs on card-owned (or Mixed, Fetching)
///   pages go in `fetch` and nothing else is copied (CPU-owned bytes are
///   current in place); for `Staging`, the units are the title's CPU bytes,
///   after the same `fetch`.
pub fn plan(
    table: &RangeTable,
    pages: &PageTable,
    own: &OwnershipTable,
    src: Range,
    purpose: Purpose,
    written: bool,
) -> Result<CopyPlan, Refused> {
    let mut plan = CopyPlan::default();
    let parts = units(table, src).map_err(Refused::Homeless)?;
    for unit in parts {
        match unit.home.class {
            // A: the title's own cached pages, read in place.
            Class::InPlace => {
                plan.slow_read += slow_bytes(&unit);
                plan.units.push(unit);
            }
            // C: a slow read of card memory, only when something wrote it.
            Class::CardArena => {
                if !written {
                    return Err(Refused::Unbounded(unit.range));
                }
                plan.slow_read += slow_bytes(&unit);
                plan.units.push(unit);
            }
            // B: the title's CPU bytes are current unless the card owns the
            // page; those runs are fetched (a card copy), never read.
            Class::Section => {
                if let Some(gap) = class_b_runs(pages, own, &unit, &mut plan.fetch) {
                    return Err(Refused::Homeless(gap));
                }
                if purpose == Purpose::Staging {
                    plan.units.push(unit);
                }
            }
        }
    }
    if plan.slow_read > MAX_SLOW_READ {
        return Err(Refused::SlowReadTooBig {
            range: src,
            bytes: plan.slow_read,
        });
    }
    Ok(plan)
}

/// The bytes of `unit` the CPU reads from card or uncached memory.
fn slow_bytes(unit: &Unit) -> u64 {
    if slow_for_cpu(unit.home.kind) {
        unit.range.len()
    } else {
        0
    }
}

/// Walks the class B `unit` by physical page: card-owned runs go to
/// `fetch`. Returns the first stretch with no page mapped, if any (a part of
/// the unit outside the page table's window counts as unmapped).
fn class_b_runs(
    pages: &PageTable,
    own: &OwnershipTable,
    unit: &Unit,
    fetch: &mut Vec<PhysRange>,
) -> Option<Range> {
    let mut next = unit.range.start; // everything before it was seen
    let mut homeless: Option<Range> = None;
    let mut note_gap = |start: u64, end: u64| {
        if start >= end {
            return;
        }
        match &mut homeless {
            None => homeless = Some(Range { start, end }),
            Some(h) if h.end == start => h.end = end,
            Some(_) => {}
        }
    };
    pages.for_each_run(unit.range, |va, run| {
        let start = va.max(unit.range.start);
        note_gap(next, start); // a skipped stretch before this piece
        let end = (va + PAGE).min(unit.range.end);
        match run {
            None => note_gap(start, end),
            Some(r) if card_owned(own.owner(r.page)) => fetch.push(r),
            Some(_) => {}
        }
        next = end;
    });
    note_gap(next, unit.range.end); // a stretch after the last piece
    homeless
}

/// Whether the CPU reading `kind` is a slow read (card or write-combined).
pub const fn slow_for_cpu(kind: Kind) -> bool {
    matches!(kind, Kind::CardMapped | Kind::CardOnly)
}

/// Whether `o` means the title bytes of the page are stale.
pub const fn card_owned(o: Owner) -> bool {
    !matches!(o, Owner::Cpu)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page::Backing;
    use crate::{ArenaId, Class, GpuEpoch, Home, PhysPage, SectionId};

    const POOL: Range = Range::new(1 << 34, 1 << 30);

    struct W {
        t: RangeTable,
        pages: PageTable,
        own: OwnershipTable,
    }

    fn world() -> W {
        let mut t = RangeTable::new();
        let h = |class, kind, arena| Home {
            class,
            kind,
            arena: ArenaId(arena),
            offset: 0,
        };
        t.insert(
            Range::new(0, 0x100_0000),
            h(Class::CardArena, Kind::CardMapped, 1),
        )
        .unwrap();
        t.insert(
            Range::new(0x100_0000, 0x10_0000),
            h(Class::InPlace, Kind::PcCached, 2),
        )
        .unwrap();
        t.insert(POOL, h(Class::Section, Kind::CardOnly, 3))
            .unwrap();
        let pages = PageTable::new(POOL);
        for i in 0..2u32 {
            let p = PhysPage {
                section: SectionId(1),
                page: i,
            };
            pages.map(POOL.start + u64::from(i) * crate::PAGE, p);
            pages.set_backing(p, Backing { block: 0, page: i });
        }
        W {
            t,
            pages,
            own: OwnershipTable::new(),
        }
    }

    #[test]
    fn big_or_unwritten_reads_of_card_memory_are_refused() {
        let w = world();
        let go = |r, written| plan(&w.t, &w.pages, &w.own, r, Purpose::CpuRead, written);
        assert!(matches!(
            go(Range::new(0, 0x100_0000), true),
            Err(Refused::SlowReadTooBig { .. })
        ));
        assert!(matches!(
            go(Range::new(0, 0x1000), false),
            Err(Refused::Unbounded(_))
        ));
        let ok = go(Range::new(0, 0x1000), true).unwrap();
        assert_eq!(ok.slow_read, 0x1000);
        assert!(ok.fetch.is_empty());
    }

    #[test]
    fn class_a_reads_in_place_and_a_straddle_is_cut_at_the_kind_boundary() {
        let w = world();
        let p = plan(
            &w.t,
            &w.pages,
            &w.own,
            Range::new(0xFF_F000, 0x2000),
            Purpose::CpuRead,
            true,
        )
        .unwrap();
        assert_eq!(p.slow_read, 0x1000); // only the class C half is slow
        assert_eq!(p.units.len(), 2);
        assert_eq!(p.units[0].range, Range::new(0xFF_F000, 0x1000));
        assert_eq!(p.units[1].home.kind, Kind::PcCached);
    }

    #[test]
    fn class_b_reads_fetch_only_card_owned_runs() {
        let w = world();
        w.own.note_gpu_write(
            &[PhysRange {
                page: PhysPage {
                    section: SectionId(1),
                    page: 1,
                },
                offset: 0,
                len: 4,
            }],
            GpuEpoch([3, 0, 0]),
        );
        let p = plan(
            &w.t,
            &w.pages,
            &w.own,
            Range::new(POOL.start + 0xFF00, 0x200),
            Purpose::CpuRead,
            false,
        )
        .unwrap();
        assert!(p.units.is_empty());
        assert_eq!(p.slow_read, 0);
        assert_eq!(
            p.fetch,
            vec![PhysRange {
                page: PhysPage {
                    section: SectionId(1),
                    page: 1
                },
                offset: 0,
                len: 0x100
            }]
        );
        assert!(matches!(
            plan(
                &w.t,
                &w.pages,
                &w.own,
                Range::new(POOL.start + 5 * crate::PAGE, 4),
                Purpose::CpuRead,
                false
            ),
            Err(Refused::Homeless(_))
        ));
    }
}
