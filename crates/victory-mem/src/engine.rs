//! The memory engine as one object: the tables plus the order they must be
//! used in at a submission. **Proposed seam** (vk-mem → vk-lead, 12-02):
//! the backend holds one `Engine` instead of `Mutex<PageTable>`,
//! `Mutex<OwnershipTable>` and a `WriteLog` side by side (review re-2
//! C-new-1.2), and calls the few entry points below. The ordering rules
//! then live here, where CPU tests check them, not in `submit.rs`.
//! Owner: vk-mem (WP-M5).
//!
//! **A submission** (submitting thread, in submission order):
//! 1. [`begin_submission`](Engine::begin_submission)`(frame, named)`:
//!    names the lists' `Recorded::named` ranges (so a list executed twice,
//!    or recorded before an earlier submission's take, is covered; see
//!    `PageTable::take_newly_named`), drains the write log, filters the
//!    pushes through ownership (push before claim, run 942; inexact never
//!    over card bytes, run 498), then takes the newly named pages.
//! 2. The backend backs `plan.back` (allocate; fill from current title bytes
//!    or zero) and reports each with [`backed`](Engine::backed).
//! 3. [`take_binds`](Engine::take_binds): the sparse binds, in order (new
//!    backing at every alias, alias binds from xmem maps, zero binds from
//!    reclaim).
//! 4. The backend records: pushes, fills, binds, prelude, then the lists.
//! 5. [`end_submission`](Engine::end_submission)`(gpu_writes, epoch)`: the
//!    lists' card-written ranges are claimed from `epoch` (resolved to
//!    physical pages now: the sparse binds follow the page table in
//!    submission order, so "now" is what the card will write through).
//!
//! **Writers** (any thread): [`record`](Engine::record) and
//! [`record_phys`](Engine::record_phys). **xmem** (any thread):
//! [`map`](Engine::map), [`unmap`](Engine::unmap),
//! [`drop_section`](Engine::drop_section), [`edit_ranges`](Engine::edit_ranges).
//! **Descriptors** (title threads): [`pin`](Engine::pin)/[`unpin`](Engine::unpin)
//! as heap records over class B are written and overwritten.
//! **CPU readers** (any thread): [`acquire_for_cpu`](Engine::acquire_for_cpu),
//! then the backend's copy-back, then `owners.finish_cpu_acquire`.
//! **Budget** (submitting thread, between submissions):
//! [`reclaim_sections`](Engine::reclaim_sections).
//!
//! **Snapshots.** [`ranges`](Engine::ranges) returns the current
//! `Arc<RangeTable>`. Each thread caches the last snapshot it saw with its
//! generation; a call reads one shared generation counter (a load, never a
//! store, so no cache line bounces between threads) and takes the publish
//! lock only when the generation moved (arena or placeholder made or gone).

use std::sync::Arc;

use crate::log::{Producer, WriteLog};
use crate::own::{CopyBackPlan, OwnershipTable, PushPlan};
use crate::page::{Backing, Bind, PageTable};
use crate::table::RangeTable;
use crate::texidx::TextureIndex;
use crate::{GpuEpoch, PhysPage, PhysRange, Range, SectionId, TextureId};

/// What the backend does at the start of a submission.
#[derive(Debug, Default)]
pub struct SubmissionPlan {
    /// CPU → card pushes (backed class B pages), and refused runs.
    pub push: PushPlan,
    /// Physical pages to back (then `Engine::backed`).
    pub back: Vec<PhysPage>,
    /// Texture bytes to re-upload (title virtual ranges).
    pub dirty_textures: Vec<(TextureId, Range)>,
    /// Writes with no home (reported).
    pub homeless: Vec<(Range, Producer)>,
    /// Named class B pages with nothing mapped (reported).
    pub unmapped_named: u32,
    /// The write log is drained up to this sequence number.
    pub upto: u64,
}

pub struct Engine {
    pub pages: PageTable,
    pub log: WriteLog,
    pub owners: OwnershipTable,
    pub textures: TextureIndex,
    // (implementation: WP-M5: the master RangeTable behind a Mutex, the
    //  published Arc and its generation counter; per-thread snapshot cache)
}

impl Engine {
    /// An engine whose class B page table covers `pool` (the sparse pool's
    /// title window).
    pub fn new(pool: Range) -> Engine {
        todo!("WP-M5")
    }

    // ---- the virtual map --------------------------------------------------

    /// The current snapshot (see the module doc for its cost).
    pub fn ranges(&self) -> Arc<RangeTable> {
        todo!("WP-M5")
    }

    /// Edits the virtual map (clone, edit, publish): arena or placeholder
    /// made or gone. Serialised; readers keep their snapshot until their
    /// next `ranges()`.
    pub fn edit_ranges<R>(&self, f: impl FnOnce(&mut RangeTable) -> R) -> R {
        todo!("WP-M5")
    }

    // ---- writers and xmem -------------------------------------------------

    /// A producer wrote title `range` (resolved now; see `WriteLog::record`).
    pub fn record(&self, range: Range, producer: Producer) -> u64 {
        todo!("WP-M5")
    }

    pub fn record_phys(&self, runs: &[PhysRange], producer: Producer) -> u64 {
        todo!("WP-M5")
    }

    pub fn map(&self, va: u64, phys: PhysPage) -> Option<PhysPage> {
        self.pages.map(va, phys)
    }

    pub fn unmap(&self, va: u64) -> Option<PhysPage> {
        self.pages.unmap(va)
    }

    /// xmem freed a section: page table and ownership forget it; returns the
    /// backing for the backend to free (after the binds this queues and
    /// after the last submission that could read it).
    pub fn drop_section(&self, s: SectionId) -> Vec<(PhysPage, Backing)> {
        todo!("WP-M5")
    }

    // ---- names --------------------------------------------------------------

    /// A per-use name (record time hint; the submission names again).
    pub fn name(&self, range: Range) {
        self.pages.name(range)
    }

    /// A heap record now names `range` (class B part pinned; others
    /// ignored).
    pub fn pin(&self, range: Range) {
        self.pages.pin(range)
    }

    /// The heap record that named `range` was overwritten or freed.
    pub fn unpin(&self, range: Range) {
        self.pages.unpin(range)
    }

    // ---- the submission ---------------------------------------------------

    /// Step 1 (module doc).
    pub fn begin_submission(&self, frame: u32, named: &[Range]) -> SubmissionPlan {
        todo!("WP-M5")
    }

    /// Step 2: `phys` got backing `b`.
    pub fn backed(&self, phys: PhysPage, b: Backing) {
        self.pages.set_backing(phys, b)
    }

    /// Step 3.
    pub fn take_binds(&self) -> Vec<Bind> {
        self.pages.take_binds()
    }

    /// Step 5: the submission's card-written title ranges, claimed from
    /// `epoch` (class B parts; class A and C need no claim).
    pub fn end_submission(&self, gpu_writes: &[Range], epoch: GpuEpoch) {
        todo!("WP-M5")
    }

    // ---- CPU readers --------------------------------------------------------

    /// A CPU reader needs title `range` current (see
    /// `OwnershipTable::acquire_for_cpu`; class A and C parts need nothing
    /// here).
    pub fn acquire_for_cpu(&self, range: Range, overwrite: bool) -> CopyBackPlan {
        todo!("WP-M5")
    }

    // ---- budget -------------------------------------------------------------

    /// Under pressure: up to `limit` cold pages (not named for `frames`
    /// frames, never pinned). CPU-owned ones lose their backing now
    /// (returned, to free after the zero binds this queues); card-owned ones
    /// are returned in the second list for a copy-back first.
    pub fn reclaim_sections(
        &self,
        now: u32,
        frames: u32,
        limit: usize,
    ) -> (Vec<(PhysPage, Backing)>, Vec<PhysPage>) {
        todo!("WP-M5")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ArenaId, Class, Home, Kind, PAGE};

    const POOL: Range = Range::new(1 << 34, 1 << 30);
    const A: u64 = 1 << 34;

    fn engine() -> Engine {
        let e = Engine::new(POOL);
        e.edit_ranges(|t| {
            t.insert(
                POOL,
                Home {
                    class: Class::Section,
                    kind: Kind::CardOnly,
                    arena: ArenaId(1),
                    offset: 0,
                },
            )
            .unwrap()
        });
        e
    }
    fn pg(page: u32) -> PhysPage {
        PhysPage {
            section: SectionId(1),
            page,
        }
    }

    #[test]
    #[ignore = "WP-M5: not built yet"]
    fn a_submission_backs_named_pages_and_binds_every_alias() {
        let e = engine();
        e.map(A, pg(0));
        e.map(A + PAGE, pg(0));
        e.record(Range::new(A, 0x10), Producer::Hle); // unbacked: no push
        let plan = e.begin_submission(1, &[Range::new(A, 4)]);
        assert_eq!(plan.back, vec![pg(0)]);
        assert!(plan.push.runs.is_empty());
        e.backed(pg(0), Backing { block: 0, page: 9 });
        assert_eq!(e.take_binds().len(), 2);
        // Next submission: the write is pushed, the page is not backed again.
        e.record(Range::new(A + PAGE + 8, 8), Producer::Hle);
        let plan = e.begin_submission(2, &[Range::new(A, 4)]);
        assert!(plan.back.is_empty());
        assert_eq!(plan.push.runs.len(), 1);
    }

    #[test]
    #[ignore = "WP-M5: not built yet"]
    fn push_goes_before_the_claim_of_the_same_submission() {
        let e = engine();
        e.map(A, pg(0));
        e.begin_submission(1, &[Range::new(A, 4)]);
        e.backed(pg(0), Backing { block: 0, page: 0 });
        e.take_binds();
        // An inexact CPU write, then a submission whose list writes the page:
        // the push is planned while the page is still CPU-owned (run 942).
        e.record(Range::new(A, PAGE), Producer::Guard);
        let plan = e.begin_submission(2, &[]);
        assert_eq!(plan.push.runs.len(), 1);
        assert!(plan.push.refused.is_empty());
        e.end_submission(&[Range::new(A, 0x100)], GpuEpoch([2, 0, 0]));
        // Now the card owns it: the same inexact write is refused.
        e.record(Range::new(A, PAGE), Producer::Guard);
        let plan = e.begin_submission(3, &[]);
        assert_eq!(plan.push.refused.len(), 1);
        let c = e.acquire_for_cpu(Range::new(A + 0x10, 4), false);
        assert_eq!(
            (c.fetch.clone(), c.after),
            (vec![pg(0)], GpuEpoch([2, 0, 0]))
        );
    }

    #[test]
    #[ignore = "WP-M5: not built yet"]
    fn a_list_executed_again_keeps_its_pages_backed() {
        let e = engine();
        e.map(A, pg(0));
        let named = [Range::new(A, 4)];
        e.begin_submission(1, &named);
        e.backed(pg(0), Backing { block: 0, page: 0 });
        e.take_binds();
        for f in 2..100 {
            e.begin_submission(f, &named); // the same list, executed again
        }
        let (now, later) = e.reclaim_sections(100, 30, 10);
        assert!(now.is_empty() && later.is_empty());
        let (now, _) = e.reclaim_sections(200, 30, 10);
        assert_eq!(now.len(), 1);
        assert_eq!(e.take_binds(), vec![Bind { va: A, to: None }]);
        // Named again: backed again.
        assert_eq!(e.begin_submission(201, &named).back, vec![pg(0)]);
    }

    #[test]
    #[ignore = "WP-M5: not built yet"]
    fn ranges_snapshots_update_after_an_edit() {
        let e = engine();
        let before = e.ranges();
        e.edit_ranges(|t| {
            t.insert(
                Range::new(0x1000_0000, 0x10_0000),
                Home {
                    class: Class::InPlace,
                    kind: Kind::PcCached,
                    arena: ArenaId(2),
                    offset: 0,
                },
            )
            .unwrap()
        });
        assert!(before.lookup(0x1000_0000).is_none());
        let after = e.ranges();
        assert!(after.lookup(0x1000_0000).is_some());
        let t = {
            let e = Arc::new(e);
            let e2 = e.clone();
            std::thread::spawn(move || e2.ranges().lookup(0x1000_0000).is_some())
        };
        assert!(t.join().unwrap());
    }

    #[test]
    #[ignore = "WP-M5: not built yet"]
    fn a_dropped_section_is_forgotten_everywhere() {
        let e = engine();
        e.map(A, pg(3));
        e.begin_submission(1, &[Range::new(A, 4)]);
        e.backed(pg(3), Backing { block: 0, page: 3 });
        e.take_binds();
        e.end_submission(&[Range::new(A, 4)], GpuEpoch([1, 0, 0]));
        let gone = e.drop_section(SectionId(1));
        assert_eq!(gone, vec![(pg(3), Backing { block: 0, page: 3 })]);
        assert_eq!(e.owners.owner(pg(3)), crate::own::Owner::Cpu);
        assert_eq!(e.pages.phys_at(A), None);
    }
}
