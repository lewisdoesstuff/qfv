//! The producer write log: the only way the card learns title bytes
//! changed. Producers name what they wrote. The submission drains the log
//! once and moves those bytes, nothing else: no "is it current?"
//! questions. Owner: vk-mem + Sonnet (WP-M2).
//!
//! **Record time** ([`WriteLog::record`], on the producer's thread):
//! - the write is cut at homes through the caller's [`RangeTable`]
//!   snapshot (a lookup, no lock);
//! - class B parts are resolved to **physical pages now**, through the
//!   lock-free [`PageTable::for_each_run`], because the title maps pages into
//!   the 0x801 range for a moment and unmaps them (274 maps, 289 unmaps a
//!   second): resolving at drain time would lose those writes (review A2);
//! - class A and C parts are kept as virtual ranges: their home is the
//!   title's bytes, so nothing moves, but textures over them are
//!   invalidated (review A4, re-2 C-new-1.1);
//! - parts with no home, or class B parts with no page mapped, are kept as
//!   homeless (reported, never guessed at).
//!
//! **Cost** (run 727 lost 30 ms of wall to one mutex): `record` appends to a
//! per-thread buffer (a thread-local slot; its lock is taken only by its
//! own thread and, briefly, by `drain`/`pending_on`) and takes one global
//! sequence number (`fetch_add`). No global lock, no allocation in the
//! steady state, no hashing.
//!
//! **Drain** (submitting thread): swaps every thread's buffer, then
//! - class B runs on **backed** pages become pushes, deduped and coalesced
//!   by physical page (aliases are one page, so a write through any of them
//!   is pushed once), exact and inexact kept apart (`own::plan_push` filters
//!   them); runs on unbacked pages are dropped (a page backed later is
//!   filled from its current bytes);
//! - every part is looked up in the [`TextureIndex`] (class B: at each
//!   alias of its physical page) and the dirty bytes are reported per
//!   texture, merged;
//! - bytes moved are counted on the arena (`RangeTable::note_written`).

use crate::page::PageTable;
use crate::table::RangeTable;
use crate::texidx::TextureIndex;
use crate::{PhysPage, PhysRange, Range, TextureId};

/// Who wrote.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Producer {
    /// A DirectStorage request completed into title memory.
    DirectStorage,
    /// xmem mapped physical pages at an address (their current bytes show there).
    XmemMap,
    /// xmem unmapped a momentary view: the page may have been written through it.
    XmemUnmap,
    /// `CopyPageMappings`-style remap, in queue order.
    XmemRemap,
    /// A write hook at a title write site (exact range).
    TitleHook(u16),
    /// A write guard fired on a title page (the whole guarded page may have
    /// been written; stage3's once-only guard). Inexact.
    Guard,
    /// Our own HLE code wrote title memory (exact range).
    Hle,
}

impl Producer {
    /// Whether the producer gives exact byte ranges (a write of an inexact
    /// producer never overwrites card-owned bytes; see `own`).
    pub const fn exact(self) -> bool {
        matches!(
            self,
            Producer::DirectStorage | Producer::TitleHook(_) | Producer::Hle
        )
    }
}

/// A drained batch, current up to `upto`.
///
/// `upto` is the sequence number read when the drain began: every write
/// numbered up to it is in this batch. Later writes may be in it too (a
/// thread takes its number and appends under its own buffer lock, so a
/// write is never half in).
#[derive(Debug, Default)]
pub struct Drained {
    /// Class B runs to push to card backing (backed pages only): the
    /// maximal runs of written bytes, per page and exactness (overlapping
    /// and touching writes merge; a gap is **never** bridged here, run 498:
    /// only `own::plan_push` may bridge, on CPU-owned pages). Sorted by
    /// page, then exact before inexact, then offset.
    pub pushes: Vec<(PhysRange, bool)>,
    /// Textures whose bytes a write touched (any class): title virtual
    /// ranges, per texture merged when they overlap or lie under 4 KiB
    /// apart, sorted by `TextureId` then address.
    pub dirty_textures: Vec<(TextureId, Range)>,
    /// Writes with no home, or class B writes with no page mapped.
    pub homeless: Vec<(Range, Producer)>,
    /// Every write with sequence number `<= upto` is in this batch.
    pub upto: u64,
}

/// A multi-producer log. See the module doc for costs.
pub struct WriteLog {
    // (implementation: WP-M2)
}

impl WriteLog {
    pub fn new() -> WriteLog {
        todo!("WP-M2")
    }

    /// Notes one write of title virtual `range` (any thread). Class B parts
    /// are resolved to physical pages now, through `pages`; `ranges` is the
    /// caller's current snapshot. Returns the write's sequence number.
    pub fn record(
        &self,
        ranges: &RangeTable,
        pages: &PageTable,
        range: Range,
        producer: Producer,
    ) -> u64 {
        todo!("WP-M2")
    }

    /// Notes a write already known by physical page (xmem knows the
    /// section page it is mapping or unmapping).
    pub fn record_phys(&self, runs: &[PhysRange], producer: Producer) -> u64 {
        todo!("WP-M2")
    }

    /// Takes every write so far (see the module doc).
    pub fn drain(
        &self,
        ranges: &RangeTable,
        pages: &PageTable,
        textures: &TextureIndex,
    ) -> Drained {
        todo!("WP-M2")
    }

    /// The class B runs logged on `pages` and not yet drained, with
    /// exactness, without draining them (any thread; for
    /// `OwnershipTable::acquire_for_cpu`: they are pushed before a page's
    /// copy-back so the copy-back can't overwrite them). Cost: the logged
    /// entries, not the pages.
    pub fn pending_on(&self, pages: &[PhysPage]) -> Vec<(PhysRange, bool)> {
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
    use crate::page::Backing;
    use crate::{ArenaId, Class, Home, Kind, SectionId};

    const POOL: Range = Range::new(1 << 34, 1 << 30);
    const A: u64 = 1 << 34;
    const CLASS_A: Range = Range::new(0x1_0000_0000, 0x10_0000);
    const CLASS_C: Range = Range::new(0x2_0000_0000, 0x10_0000);

    fn ph(page: u32) -> PhysPage {
        PhysPage {
            section: SectionId(1),
            page,
        }
    }

    struct World {
        ranges: RangeTable,
        pages: PageTable,
        tex: TextureIndex,
    }

    /// Class A, class C and a class B placeholder over the whole pool
    /// window; phys page 0 mapped at A and A + 16 MiB (an alias) and backed;
    /// phys page 1 mapped at A + 64 KiB, not backed.
    fn world() -> World {
        let mut ranges = RangeTable::new();
        let h = |class, kind, arena| Home {
            class,
            kind,
            arena: ArenaId(arena),
            offset: 0,
        };
        ranges
            .insert(CLASS_A, h(Class::InPlace, Kind::PcCached, 1))
            .unwrap();
        ranges
            .insert(CLASS_C, h(Class::CardArena, Kind::CardMapped, 2))
            .unwrap();
        ranges
            .insert(POOL, h(Class::Section, Kind::CardOnly, 3))
            .unwrap();
        let pages = PageTable::new(POOL);
        pages.map(A, ph(0));
        pages.map(A + 0x100_0000, ph(0));
        pages.map(A + 0x1_0000, ph(1));
        pages.set_backing(ph(0), Backing { block: 0, page: 0 });
        pages.take_binds();
        World {
            ranges,
            pages,
            tex: TextureIndex::new(),
        }
    }

    impl World {
        fn rec(&self, log: &WriteLog, r: Range, p: Producer) -> u64 {
            log.record(&self.ranges, &self.pages, r, p)
        }
        fn drain(&self, log: &WriteLog) -> Drained {
            log.drain(&self.ranges, &self.pages, &self.tex)
        }
    }

    #[test]
    #[ignore = "WP-M2: not built yet"]
    fn writes_through_two_aliases_push_one_page() {
        let log = WriteLog::new();
        let w = world();
        w.rec(&log, Range::new(A, 0x100), Producer::Hle);
        w.rec(&log, Range::new(A + 0x100_0100, 0x100), Producer::Hle);
        let d = w.drain(&log);
        assert_eq!(
            d.pushes,
            vec![(
                PhysRange {
                    page: ph(0),
                    offset: 0,
                    len: 0x200
                },
                true
            )]
        );
        assert_eq!(d.upto, 2);
        assert_eq!(w.ranges.counters(ArenaId(3)).written, 0x200);
    }

    #[test]
    #[ignore = "WP-M2: not built yet"]
    fn a_write_through_a_momentary_view_survives_its_unmap() {
        let log = WriteLog::new();
        let w = world();
        w.pages.map(A + 0x10_0000, ph(0));
        w.rec(
            &log,
            Range::new(A + 0x10_0000, 0x40),
            Producer::TitleHook(3),
        );
        w.pages.unmap(A + 0x10_0000);
        let d = w.drain(&log);
        assert_eq!(d.pushes.len(), 1);
        assert!(d.homeless.is_empty());
    }

    #[test]
    #[ignore = "WP-M2: not built yet"]
    fn unbacked_pages_push_nothing_and_holes_are_homeless() {
        let log = WriteLog::new();
        let w = world();
        w.rec(&log, Range::new(A + 0x1_0000, 0x40), Producer::Hle); // unbacked
        w.rec(&log, Range::new(A + 0x5_0000, 0x40), Producer::Hle); // unmapped
        w.rec(&log, Range::new(0x10, 0x40), Producer::DirectStorage); // no home
        let d = w.drain(&log);
        assert!(d.pushes.is_empty());
        assert_eq!(
            d.homeless,
            vec![
                (Range::new(A + 0x5_0000, 0x40), Producer::Hle),
                (Range::new(0x10, 0x40), Producer::DirectStorage),
            ]
        );
    }

    #[test]
    #[ignore = "WP-M2: not built yet"]
    fn exact_and_inexact_runs_stay_apart() {
        let log = WriteLog::new();
        let w = world();
        w.rec(&log, Range::new(A + 0x20, 0x10), Producer::TitleHook(1));
        w.rec(&log, Range::new(A, 0x1_0000), Producer::Guard);
        w.rec(&log, Range::new(A + 0x80, 0x10), Producer::Hle);
        let d = w.drain(&log);
        let run = |offset, len| PhysRange {
            page: ph(0),
            offset,
            len,
        };
        assert_eq!(
            d.pushes,
            vec![
                (run(0x20, 0x10), true), // the gap 0x30..0x80 is not bridged
                (run(0x80, 0x10), true),
                (run(0, 0x1_0000), false),
            ]
        );
    }

    #[test]
    #[ignore = "WP-M2: not built yet"]
    fn class_a_and_c_writes_dirty_their_textures_and_push_nothing() {
        let log = WriteLog::new();
        let w = world();
        w.tex.watch(TextureId(1), Range::new(CLASS_A.start, 0x1000));
        w.tex
            .watch(TextureId(2), Range::new(CLASS_C.start + 0x8000, 0x1000));
        w.rec(&log, Range::new(CLASS_A.start + 0x10, 0x10), Producer::Hle);
        w.rec(&log, Range::new(CLASS_A.start + 0x30, 0x10), Producer::Hle);
        w.rec(
            &log,
            Range::new(CLASS_C.start + 0x7F00, 0x200),
            Producer::DirectStorage,
        );
        let d = w.drain(&log);
        assert!(d.pushes.is_empty());
        assert!(d.homeless.is_empty());
        assert_eq!(
            d.dirty_textures,
            vec![
                (TextureId(1), Range::new(CLASS_A.start + 0x10, 0x30)),
                (TextureId(2), Range::new(CLASS_C.start + 0x8000, 0x100)),
            ]
        );
    }

    #[test]
    #[ignore = "WP-M2: not built yet"]
    fn a_class_b_write_through_any_alias_dirties_the_texture_at_another() {
        let log = WriteLog::new();
        let w = world();
        // The texture lies at the alias A + 16 MiB; the write goes through a
        // momentary view of the same physical page, already unmapped.
        w.tex
            .watch(TextureId(7), Range::new(A + 0x100_0000, 0x1_0000));
        w.pages.map(A + 0x20_0000, ph(0));
        w.rec(
            &log,
            Range::new(A + 0x20_0040, 0x20),
            Producer::DirectStorage,
        );
        w.pages.unmap(A + 0x20_0000);
        let d = w.drain(&log);
        assert_eq!(
            d.dirty_textures,
            vec![(TextureId(7), Range::new(A + 0x100_0040, 0x20))]
        );
    }

    #[test]
    #[ignore = "WP-M2: not built yet"]
    fn pending_on_sees_undrained_runs_without_taking_them() {
        let log = WriteLog::new();
        let w = world();
        w.rec(&log, Range::new(A + 0x10, 0x10), Producer::Hle);
        log.record_phys(
            &[PhysRange {
                page: ph(1),
                offset: 0,
                len: 0x1_0000,
            }],
            Producer::XmemUnmap,
        );
        let p = log.pending_on(&[ph(0)]);
        assert_eq!(
            p,
            vec![(
                PhysRange {
                    page: ph(0),
                    offset: 0x10,
                    len: 0x10
                },
                true
            )]
        );
        assert_eq!(w.drain(&log).pushes.len(), 1); // still there to drain
        assert!(log.pending_on(&[ph(0)]).is_empty());
    }

    #[test]
    #[ignore = "WP-M2: not built yet"]
    fn record_from_many_threads_loses_nothing() {
        let log = std::sync::Arc::new(WriteLog::new());
        let w = std::sync::Arc::new(world());
        let hs: Vec<_> = (0..8u64)
            .map(|i| {
                let (log, w) = (log.clone(), w.clone());
                std::thread::spawn(move || {
                    for j in 0..100u64 {
                        w.rec(
                            &log,
                            Range::new(A + (i * 100 + j) * 0x40, 0x40),
                            Producer::Hle,
                        );
                    }
                })
            })
            .collect();
        hs.into_iter().for_each(|h| h.join().unwrap());
        assert_eq!(log.seq(), 800);
        let d = w.drain(&log);
        assert_eq!(d.upto, 800);
        // 800 touching writes on one page: one run, nothing lost.
        assert_eq!(d.pushes.len(), 1);
        assert_eq!(d.pushes[0].0.offset, 0);
        assert_eq!(u64::from(d.pushes[0].0.len), 800 * 0x40);
    }

    #[test]
    #[ignore = "WP-M2: not built yet"]
    fn records_during_a_drain_land_in_this_drain_or_the_next() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let log = std::sync::Arc::new(WriteLog::new());
        let w = std::sync::Arc::new(world());
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let writer = {
            let (log, w, stop) = (log.clone(), w.clone(), stop.clone());
            std::thread::spawn(move || {
                let mut n = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    w.rec(&log, Range::new(A + (n % 512) * 0x80, 0x80), Producer::Hle);
                    n += 1;
                }
                n
            })
        };
        let mut upto = 0;
        for _ in 0..200 {
            let d = w.drain(&log);
            assert!(d.upto >= upto, "upto went back");
            upto = d.upto;
        }
        stop.store(true, Ordering::Relaxed);
        let n = writer.join().unwrap();
        let last = w.drain(&log);
        // Once the writer has stopped, one drain is current to its last write.
        assert_eq!(last.upto, n);
        assert!(w.drain(&log).pushes.is_empty());
    }

    /// 1M records from 8 threads; prints ns per record (numbers only count
    /// on Windows; WP-M2's bench).
    #[test]
    #[ignore = "WP-M2 bench: run by name"]
    fn bench_record_8_threads() {
        let log = std::sync::Arc::new(WriteLog::new());
        let w = std::sync::Arc::new(world());
        let t0 = std::time::Instant::now();
        let hs: Vec<_> = (0..8u64)
            .map(|i| {
                let (log, w) = (log.clone(), w.clone());
                std::thread::spawn(move || {
                    for j in 0..125_000u64 {
                        let at = if j % 2 == 0 { A } else { CLASS_A.start };
                        w.rec(
                            &log,
                            Range::new(at + ((i + j) % 1024) * 0x40, 0x40),
                            Producer::Hle,
                        );
                    }
                })
            })
            .collect();
        hs.into_iter().for_each(|h| h.join().unwrap());
        let ns = t0.elapsed().as_nanos() as f64 * 8.0 / 1e6;
        eprintln!("record: {ns:.1} thread-ns per record (8 threads, 1M)");
        assert_eq!(log.seq(), 1_000_000);
    }
}
