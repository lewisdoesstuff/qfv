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
//! 2. The backend allocates backing for `plan.back` and reports each page
//!    with [`backed`](Engine::backed).
//! 3. [`arm`](Engine::arm): write guards go on the newly backed pages and
//!    back on the pushed units that aren't hot (WP-M6), through the
//!    registered [`Protector`]. **This comes before any byte is copied**:
//!    a store after the copy has read its bytes must fault, or it is lost.
//!    A store between the arm and the copy is in the copy and also logged:
//!    pushed twice, harmless.
//! 4. The backend copies: fills of `plan.back` from current title bytes (or
//!    zero), and the pushes. Each push of whole guard units asks
//!    `guards.changed(run, bytes)` first and drops same-value units.
//! 5. [`take_binds`](Engine::take_binds): the sparse binds, in order (new
//!    backing at every alias, alias binds from xmem maps, zero binds from
//!    reclaim).
//! 6. The backend records: pushes, fills, binds, prelude, then the lists.
//! 7. [`end_submission`](Engine::end_submission)`(gpu_writes, epoch)`: the
//!    lists' card-written ranges are claimed from `epoch` (resolved to
//!    physical pages now: the sparse binds follow the page table in
//!    submission order, so "now" is what the card will write through), and
//!    claimed pages become no-access.
//!
//! **CPU touches** (title threads, WP-M6): xmem's fault handler resolves the
//! faulting address to a physical page and calls
//! [`on_touch`](Engine::on_touch), which opens a write-guarded unit (and
//! logs it), or fetches a card-owned page through the registered
//! [`CopyBackExec`] and waits. Without a registered protector (tests,
//! Linux), nothing is guarded and `on_touch` answers `NotOurs`.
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

pub use crate::guard::{CopyBackExec, Touch};
use crate::guard::{GuardOp, GuardTable};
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

/// Sets protections on every CPU view of physical pages (xmem in
/// victory-hle registers it; WP-M6h). Called on the submitting thread
/// (`arm`, `end_submission`) and on faulting threads (`on_touch`).
pub trait Protector: Send + Sync {
    fn protect(&self, ops: &[GuardOp]);
}

pub struct Engine {
    pub pages: PageTable,
    pub log: WriteLog,
    pub owners: OwnershipTable,
    pub textures: TextureIndex,
    pub guards: GuardTable,
    // (implementation: WP-M5: the master RangeTable behind a Mutex, the
    //  published Arc and its generation counter; per-thread snapshot cache;
    //  OnceLock<Box<dyn Protector>>, OnceLock<Box<dyn CopyBackExec>>; the
    //  pages backed and the hot runs since the last arm)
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

    /// Step 3: arms the guards for this submission's backed pages and
    /// pushed units (through the protector; a no-op without one). The hot
    /// units it leaves open are added to the next `begin_submission`'s
    /// pushes as `Producer::Guard` runs.
    pub fn arm(&self, plan: &SubmissionPlan) {
        todo!("WP-M6")
    }

    /// Step 5.
    pub fn take_binds(&self) -> Vec<Bind> {
        self.pages.take_binds()
    }

    /// Step 7: the submission's card-written title ranges, claimed from
    /// `epoch` (class B parts; class A and C need no claim). Claimed pages
    /// become no-access (through the protector).
    pub fn end_submission(&self, gpu_writes: &[Range], epoch: GpuEpoch) {
        todo!("WP-M5")
    }

    // ---- CPU touches (WP-M6) ------------------------------------------------

    /// Registers xmem's protector. Once; guards are off until then.
    pub fn set_protector(&self, p: Box<dyn Protector>) {
        todo!("WP-M6")
    }

    /// Registers the backend's copy-back (S9). Once.
    pub fn set_copy_back(&self, c: Box<dyn CopyBackExec>) {
        todo!("WP-M6")
    }

    /// A CPU touch of `page` at `offset` faulted (xmem's handler, title
    /// thread). Write to a guarded unit: logs the unit as `Producer::Guard`,
    /// opens it, returns `Opened`. Touch of a card-owned page: acquires it,
    /// runs the copy-back, finishes the acquire, write-guards the page and
    /// returns `Fetch` with the plan it ran (or `Wait`, after waiting for
    /// another thread's fetch). Either way the protections are already set
    /// when this returns: the handler only resumes the thread (or passes
    /// the fault on for `NotOurs`).
    pub fn on_touch(&self, page: PhysPage, offset: u32, write: bool) -> Touch {
        todo!("WP-M6")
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

    use crate::guard::{GuardOp, Protect};
    use std::sync::Mutex;

    /// Records every protection change, in order.
    #[derive(Default)]
    struct Log(Mutex<Vec<GuardOp>>);
    struct P(Arc<Log>);
    impl Protector for P {
        fn protect(&self, ops: &[GuardOp]) {
            self.0.0.lock().unwrap().extend_from_slice(ops);
        }
    }
    /// A copy-back that records the plans it ran.
    struct C(Arc<Mutex<Vec<CopyBackPlan>>>);
    impl CopyBackExec for C {
        fn copy_back(&self, plan: &CopyBackPlan) -> bool {
            self.0.lock().unwrap().push(CopyBackPlan {
                fetch: plan.fetch.clone(),
                after: plan.after,
                push_first: plan.push_first.clone(),
                wait: plan.wait.clone(),
            });
            true
        }
    }

    fn guarded() -> (Engine, Arc<Log>, Arc<Mutex<Vec<CopyBackPlan>>>) {
        let e = engine();
        let log = Arc::new(Log::default());
        let runs = Arc::new(Mutex::new(Vec::new()));
        e.set_protector(Box::new(P(log.clone())));
        e.set_copy_back(Box::new(C(runs.clone())));
        (e, log, runs)
    }

    /// One submission that backs `pg(0)` at A.
    fn back_page_0(e: &Engine) {
        e.map(A, pg(0));
        let plan = e.begin_submission(1, &[Range::new(A, 4)]);
        e.backed(pg(0), Backing { block: 0, page: 0 });
        e.arm(&plan);
        e.take_binds();
    }

    #[test]
    #[ignore = "WP-M6: not built yet"]
    fn a_store_to_a_backed_page_faults_once_and_is_pushed_next_submission() {
        let (e, ops, _) = guarded();
        back_page_0(&e);
        assert_eq!(
            ops.0.lock().unwrap().last(),
            Some(&GuardOp {
                page: pg(0),
                units: 0xFFFF,
                to: Protect::WriteGuard
            })
        );
        assert!(matches!(e.on_touch(pg(0), 0x3008, true), Touch::Opened(_)));
        let plan = e.begin_submission(2, &[]);
        assert_eq!(
            plan.push.runs,
            vec![PhysRange {
                page: pg(0),
                offset: 0x3000,
                len: 0x1000
            }]
        );
        e.arm(&plan); // re-armed before the push's bytes are read
        assert_eq!(
            ops.0.lock().unwrap().last(),
            Some(&GuardOp {
                page: pg(0),
                units: 1 << 3,
                to: Protect::WriteGuard
            })
        );
        assert_eq!(e.guards.counters().write_faults, 1);
    }

    #[test]
    #[ignore = "WP-M6: not built yet"]
    fn a_touch_of_a_claimed_page_fetches_through_the_backend_and_write_guards() {
        let (e, ops, runs) = guarded();
        back_page_0(&e);
        e.end_submission(&[Range::new(A, 0x40)], GpuEpoch([7, 0, 0]));
        assert_eq!(
            ops.0.lock().unwrap().last().map(|o| o.to),
            Some(Protect::NoAccess)
        );
        match e.on_touch(pg(0), 0x10, false) {
            Touch::Fetch(p) => {
                assert_eq!((p.fetch, p.after), (vec![pg(0)], GpuEpoch([7, 0, 0])))
            }
            t => panic!("{t:?}"),
        }
        assert_eq!(runs.lock().unwrap().len(), 1);
        assert_eq!(e.owners.owner(pg(0)), crate::own::Owner::Cpu);
        assert_eq!(e.guards.protection(pg(0)), Protect::WriteGuard);
        // Not guarded by us at all: passed on.
        assert_eq!(e.on_touch(pg(9), 0, true), Touch::NotOurs);
    }

    #[test]
    #[ignore = "WP-M6: not built yet"]
    fn without_a_protector_nothing_is_guarded() {
        let e = engine();
        back_page_0(&e);
        assert_eq!(e.guards.counters().guarded_pages, 0);
        assert_eq!(e.on_touch(pg(0), 0, true), Touch::NotOurs);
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
