//! W41-2 (`VICTORY_VK_CLAIM_4K`): a card claim owns the 4 KiB units its
//! write ranges cover, not the whole 64 KiB page. Run 2345: the card wrote
//! units 14..15 of a page (`+0xe000, 0x1eb0`), the whole page went no-access,
//! and the title read another unit of it every frame (`fault_out=1
//! chg_out=0`), ~20 ms a stall waiting for the card.
//!
//! The ownership table, the guard table and the engine's claim, fault,
//! push, kernel-write and watch paths, with the switch forced per engine.

use super::*;
use crate::guard::{GuardOp, Hit, Protect};
use crate::own::{ALL_UNITS, Owner, claim_page_units};
use crate::{ArenaId, Class, Home, Kind};
use std::sync::Mutex as StdMutex;

const POOL: Range = Range::new(1 << 34, 1 << 30);
const A: u64 = 1 << 34;
const E1: GpuEpoch = GpuEpoch([1, 0, 0]);
const E5: GpuEpoch = GpuEpoch([5, 2, 0]);

fn pg(page: u32) -> PhysPage {
    PhysPage {
        section: SectionId(1),
        page,
    }
}

fn run(page: u32, offset: u32, len: u32) -> PhysRange {
    PhysRange {
        page: pg(page),
        offset,
        len,
    }
}

fn op(page: u32, units: u16, to: Protect) -> GuardOp {
    GuardOp {
        page: pg(page),
        units,
        to,
    }
}

/// Records every protection change, in order.
#[derive(Default)]
struct Ops(StdMutex<Vec<GuardOp>>);
struct P(Arc<Ops>);
impl Protector for P {
    fn protect(&self, ops: &[GuardOp]) {
        self.0.0.lock().unwrap().extend_from_slice(ops);
    }
}
impl Ops {
    fn take(&self) -> Vec<GuardOp> {
        std::mem::take(&mut *self.0.lock().unwrap())
    }
}

/// What each copy-back was asked to do: its pages, their card units, and
/// the CPU runs it keeps.
type Ran = (Vec<PhysPage>, Vec<u16>, Vec<PhysRange>);
#[derive(Default)]
struct Fetches(StdMutex<Vec<Ran>>);
struct C(Arc<Fetches>);
impl CopyBackExec for C {
    fn copy_back(&self, plan: &CopyBackPlan) -> bool {
        self.0
            .0
            .lock()
            .unwrap()
            .push((plan.fetch.clone(), plan.units.clone(), plan.keep.clone()));
        true
    }
}
impl Fetches {
    fn take(&self) -> Vec<Ran> {
        std::mem::take(&mut *self.0.lock().unwrap())
    }
}

/// An engine with a recording protector and copy-back, 4 KiB claims `on`,
/// pages `0..n` mapped at `A + i * PAGE`, backed and armed in one
/// submission (write-guarded, CPU-owned). The arm's ops are dropped.
fn rig(on: bool, n: u32) -> (Engine, Arc<Ops>, Arc<Fetches>) {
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
    let ops = Arc::new(Ops::default());
    let fetches = Arc::new(Fetches::default());
    e.set_protector(Box::new(P(ops.clone())));
    e.set_copy_back(Box::new(C(fetches.clone())));
    e.force_claim_4k(on);
    for i in 0..n {
        e.map(A + u64::from(i) * PAGE, pg(i));
    }
    let named: Vec<Range> = (0..n)
        .map(|i| Range::new(A + u64::from(i) * PAGE, 4))
        .collect();
    let plan = e.begin_submission(1, &named);
    for i in 0..n {
        e.backed(pg(i), Backing { block: 0, page: i });
    }
    e.arm(&plan);
    e.take_binds();
    ops.take();
    (e, ops, fetches)
}

/// Run 2345's claim: units 14..15 of page 0.
fn hot_buffer() -> Range {
    Range::new(A + 0xe000, 0x1eb0)
}

// ---- units of a claim ---------------------------------------------------------

#[test]
fn claim_units_are_the_4k_units_each_page_is_written_in() {
    // Run 2345's buffer: units 14 and 15.
    assert_eq!(
        claim_page_units(&[run(0, 0xe000, 0x1eb0)], true),
        vec![(pg(0), 0xC000)]
    );
    // Two runs on a page union; pages come sorted, one entry each.
    assert_eq!(
        claim_page_units(
            &[
                run(3, 0xe000, 0x2000),
                run(1, 0xfff, 2),
                run(3, 0xc000, 0x10)
            ],
            true
        ),
        vec![(pg(1), 0b11), (pg(3), 0xD000)]
    );
    // Off: whole pages.
    assert_eq!(
        claim_page_units(&[run(0, 0xe000, 0x1eb0), run(0, 0, 0)], false),
        vec![(pg(0), ALL_UNITS)]
    );
}

// ---- the guard table ------------------------------------------------------------

#[test]
fn a_claim_of_units_14_and_15_leaves_units_0_to_13_readable() {
    let g = crate::guard::GuardTable::new();
    g.after_push(&[pg(1)], &[]);
    assert_eq!(
        g.claimed_units(&[(pg(1), 0xC000)]),
        vec![op(1, 0xC000, Protect::NoAccess)],
        "units 14..15 only, not 0xFFFF"
    );
    assert_eq!(g.tracked_units(pg(1)), Some((Protect::WriteGuard, 0x3FFF)));
    assert_eq!(g.part_units(pg(1)), 0xC000);
    assert_eq!(g.no_access_units(pg(1)), 0xC000);
    // Units 0..13: a read is no fault of ours, a write the usual guard.
    for u in 0..14 {
        assert_eq!(
            g.on_touch(pg(1), u * 0x1000 + 8, false),
            Hit::NotOurs,
            "unit {u}"
        );
    }
    assert_eq!(
        g.on_touch(pg(1), 0x10, true),
        Hit::Opened(op(1, 1, Protect::Open))
    );
    // Units 14..15: any touch fetches.
    assert_eq!(g.on_touch(pg(1), 0xe010, false), Hit::NoAccess);
    assert_eq!(g.on_touch(pg(1), 0xfff8, true), Hit::NoAccess);
    // A push into a claimed unit (an exact run of a mixed page) never
    // re-arms it; the open unit 0 is re-armed.
    let (ops, _) = g.after_push(&[], &[run(1, 0, 0x1000), run(1, 0xe000, 0x40)]);
    assert_eq!(ops, vec![op(1, 1, Protect::WriteGuard)]);
    assert_eq!(g.part_units(pg(1)), 0xC000);
    // The fetch arms the claimed units; the rest is as it was.
    assert_eq!(
        g.finish_fetch(&[pg(1)]),
        vec![op(1, 0xC000, Protect::WriteGuard)]
    );
    assert_eq!(g.tracked_units(pg(1)), Some((Protect::WriteGuard, 0xFFFF)));
    assert_eq!(g.part_units(pg(1)), 0);
    assert_eq!(g.counters().fetch_faults, 1);
}

#[test]
fn a_claim_that_leaves_no_unit_or_a_page_we_do_not_guard_is_claimed_whole() {
    let g = crate::guard::GuardTable::new();
    // Never backed (no guard state to keep): whole.
    assert_eq!(
        g.claimed_units(&[(pg(9), 0xC000)]),
        vec![op(9, 0xFFFF, Protect::NoAccess)]
    );
    // Two claims that cover the page between them: the second makes it whole.
    g.after_push(&[pg(2)], &[]);
    assert_eq!(
        g.claimed_units(&[(pg(2), 0x00FF)]),
        vec![op(2, 0x00FF, Protect::NoAccess)]
    );
    assert_eq!(
        g.claimed_units(&[(pg(2), 0xFF00)]),
        vec![op(2, 0xFFFF, Protect::NoAccess)]
    );
    assert_eq!(g.protection(pg(2)), Protect::NoAccess);
    assert_eq!(g.part_units(pg(2)), 0);
    g.check_no_access_mirror();
    // The fetch of a whole page arms it whole.
    assert_eq!(
        g.finish_fetch(&[pg(2)]),
        vec![op(2, 0xFFFF, Protect::WriteGuard)]
    );
}

#[test]
fn a_hot_unit_outside_the_claim_stays_hot_and_is_pushed() {
    let g = crate::guard::GuardTable::new();
    g.after_push(&[pg(1)], &[]);
    for _ in 0..crate::guard::HOT_HITS {
        assert!(matches!(g.on_touch(pg(1), 0, true), Hit::Opened(_)));
        g.after_push(&[], &[run(1, 0, 0x1000)]);
    }
    assert_eq!(g.counters().hot_units, 1);
    g.claimed_units(&[(pg(1), 0xC000)]);
    assert_eq!(g.counters().hot_units, 1, "unit 0 is not the card's");
    let (_, hot) = g.after_push(&[], &[]);
    assert_eq!(hot, vec![run(1, 0, 0x1000)]);
    // A claim of the hot unit itself ends it there.
    g.claimed_units(&[(pg(1), 0x0001)]);
    assert_eq!(g.counters().hot_units, 0);
    assert_eq!(g.part_units(pg(1)), 0xC001);
}

#[test]
fn steady_claims_of_units_are_told_from_new_ones() {
    let g = crate::guard::GuardTable::new();
    g.after_push(&[pg(1), pg(2)], &[]);
    g.claimed_units(&[(pg(1), 0xC000), (pg(2), 0xFFFF)]);
    assert_eq!(
        g.claimed_steady_many(&[
            (pg(1), 0xC000),
            (pg(1), 0x4000),
            (pg(1), 0xE000),
            (pg(2), 0x0001),
            (pg(3), 0x0001),
        ]),
        vec![true, true, false, true, false]
    );
}

// ---- the ownership table ------------------------------------------------------

#[test]
fn two_claims_on_one_page_union_their_units_and_take_the_max_epoch() {
    let o = crate::own::OwnershipTable::new();
    o.note_gpu_write_units(&[(pg(1), 0x3000)], E5);
    o.note_gpu_write_units(&[(pg(1), 0xC000)], E1);
    assert_eq!(o.card_units(pg(1)), 0xF000);
    assert_eq!(o.owner(pg(1)), Owner::Gpu(E5));
    assert_eq!(o.counters().partial, 1);
    // A whole claim makes it whole again.
    o.note_gpu_write(&[run(1, 0, 4)], E1);
    assert_eq!(o.card_units(pg(1)), ALL_UNITS);
    assert_eq!(o.counters().partial, 0);
    assert_eq!(o.card_units(pg(7)), 0, "CPU-owned");
}

#[test]
fn a_reader_of_units_the_card_does_not_own_needs_no_copy_back() {
    let o = crate::own::OwnershipTable::new();
    let log = crate::log::WriteLog::new();
    o.note_gpu_write_units(&[(pg(1), 0xC000)], E5);
    assert!(
        o.acquire_for_cpu(&[run(1, 0x10, 4), run(1, 0xd000, 0x1000)], false, &log)
            .is_empty()
    );
    assert_eq!(o.owner(pg(1)), Owner::Gpu(E5));
    // A reader of unit 14 fetches every unit the card owns, and only those.
    let p = o.acquire_for_cpu(&[run(1, 0xe010, 4)], false, &log);
    assert_eq!(
        (p.fetch.clone(), p.units.clone(), p.after),
        (vec![pg(1)], vec![0xC000], E5)
    );
    assert_eq!(o.owner(pg(1)), Owner::Fetching(E5));
    // While it is fetching, a reader of unit 0 still needs nothing; one of
    // unit 15 waits.
    assert!(o.acquire_for_cpu(&[run(1, 0, 8)], false, &log).is_empty());
    assert_eq!(
        o.acquire_for_cpu(&[run(1, 0xf000, 8)], false, &log).wait,
        vec![pg(1)]
    );
    o.finish_cpu_acquire(&p.fetch);
    assert_eq!((o.owner(pg(1)), o.card_units(pg(1))), (Owner::Cpu, 0));
    assert_eq!(o.counters().partial, 0);
}

#[test]
fn a_page_claimed_again_while_it_is_fetching_keeps_both_claims() {
    let o = crate::own::OwnershipTable::new();
    let log = crate::log::WriteLog::new();
    o.note_gpu_write_units(&[(pg(1), 0xC000)], E1);
    let p = o.acquire_for_cpu(&[run(1, 0xe000, 4)], false, &log);
    o.note_gpu_write_units(&[(pg(1), 0x0003)], E5);
    o.finish_cpu_acquire(&p.fetch);
    assert_eq!(o.owner(pg(1)), Owner::Gpu(E5));
    assert_eq!(o.card_units(pg(1)), 0xC003);
}

#[test]
fn pushes_outside_the_cards_units_go_and_inside_them_follow_the_card_rules() {
    let o = crate::own::OwnershipTable::new();
    o.note_gpu_write_units(&[(pg(1), 0xC000)], E1);
    // An inexact unit 0 (a guard fault's): pushed, as on a CPU page.
    let p = o.plan_push(&[(run(1, 0, 0x1000), false)]);
    assert_eq!((p.runs, p.refused), (vec![run(1, 0, 0x1000)], vec![]));
    assert_eq!(o.owner(pg(1)), Owner::Gpu(E1), "not mixed");
    // An inexact run over units 13..14: unit 13 goes, unit 14 is refused.
    let p = o.plan_push(&[(run(1, 0xd000, 0x2000), false)]);
    assert_eq!(p.runs, vec![run(1, 0xd000, 0x1000)]);
    assert_eq!(p.refused, vec![run(1, 0xe000, 0x1000)]);
    assert_eq!(o.counters().refused, 1);
    // An exact one over the same units: both pieces go; the page is mixed.
    let p = o.plan_push(&[(run(1, 0xdf00, 0x200), true)]);
    assert_eq!(p.runs, vec![run(1, 0xdf00, 0x100), run(1, 0xe000, 0x100)]);
    assert_eq!(o.owner(pg(1)), Owner::Mixed(E1));
    // The refused piece is kept by the page's next copy-back.
    let log = crate::log::WriteLog::new();
    let c = o.acquire_for_cpu(&[run(1, 0xe000, 4)], false, &log);
    assert_eq!(c.keep, vec![run(1, 0xe000, 0x1000)]);
    // Only runs touching the card's units are card-owned.
    o.note_gpu_write_units(&[(pg(2), 0x0F00)], E1);
    let mut runs = vec![
        run(2, 0, 0x100),
        run(2, 0x8ff0, 0x20),
        run(2, 0xc000, 4),
        run(3, 0, 4),
    ];
    o.retain_card_owned(&mut runs);
    assert_eq!(runs, vec![run(2, 0x8ff0, 0x20)]);
}

#[test]
fn a_steady_claim_of_owned_units_is_renewed_in_place() {
    let o = crate::own::OwnershipTable::new();
    o.note_gpu_write_units(&[(pg(1), 0xC000), (pg(2), 0xC000)], E1);
    // Unit 14 of page 1 again: renewed. Unit 0 of page 2 too: the full claim.
    let rest = o.renew_gpu_claims_units(&[pg(1), pg(2)], &[0x4000, 0xC001], &[true, true], E5);
    assert_eq!(rest, vec![pg(2)]);
    assert_eq!(o.owner(pg(1)), Owner::Gpu(E5));
    assert_eq!(o.owner(pg(2)), Owner::Gpu(E1));
    assert_eq!(o.card_units(pg(1)), 0xC000);
    // The old whole-page renew never renews a page the card owns part of.
    assert_eq!(o.renew_gpu_claims(&[pg(1)], &[true], E5), vec![pg(1)]);
    o.drop_section(SectionId(1));
    assert_eq!((o.card_units(pg(1)), o.counters().partial), (0, 0));
}

// ---- the engine ---------------------------------------------------------------------

#[test]
fn engine_claim_of_units_14_and_15_is_no_access_there_only() {
    let (e, ops, fetches) = rig(true, 2);
    e.end_submission(&[hot_buffer()], E1);
    assert_eq!(ops.take(), vec![op(0, 0xC000, Protect::NoAccess)]);
    assert_eq!(e.owners.card_units(pg(0)), 0xC000);
    assert_eq!(e.owners.owner(pg(0)), Owner::Gpu(E1));
    // A read of unit 3 is not a fault; a write to unit 0 is an ordinary
    // write fault: logged, opened, no copy-back.
    assert_eq!(e.on_touch(pg(0), 0x3010, false), Touch::NotOurs);
    assert!(matches!(e.on_touch(pg(0), 0x0008, true), Touch::Opened(_)));
    assert!(fetches.take().is_empty());
    // The next submission pushes unit 0 (not refused); the page stays the
    // card's with the same units.
    let plan = e.begin_submission(2, &[]);
    assert_eq!(plan.push.runs, vec![run(0, 0, 0x1000)]);
    assert!(plan.push.refused.is_empty());
    assert_eq!(e.owners.owner(pg(0)), Owner::Gpu(E1));
    e.arm(&plan);
    assert_eq!(
        ops.take(),
        vec![op(0, 1, Protect::Open), op(0, 1, Protect::WriteGuard)]
    );
    // A touch of unit 14 copies back units 14..15 only, and the page is the
    // CPU's again, write-guarded whole.
    let Touch::Fetch(p) = e.on_touch(pg(0), 0xe010, false) else {
        panic!("a touch of a claimed unit fetches");
    };
    assert_eq!(
        (p.fetch.clone(), p.units.clone()),
        (vec![pg(0)], vec![0xC000])
    );
    assert_eq!(fetches.take().len(), 1);
    assert_eq!(e.owners.owner(pg(0)), Owner::Cpu);
    assert_eq!(e.owners.card_units(pg(0)), 0);
    assert_eq!(ops.take(), vec![op(0, 0xC000, Protect::WriteGuard)]);
    assert_eq!(
        e.guards.tracked_units(pg(0)),
        Some((Protect::WriteGuard, 0xFFFF))
    );
    assert_eq!(e.guards.part_units(pg(0)), 0);
}

#[test]
fn engine_cpu_writes_to_other_units_are_kept_by_the_copy_back() {
    let (e, _ops, fetches) = rig(true, 1);
    // A store into unit 0 (logged, not pushed yet) and one into unit 14,
    // then the card claims units 14..15 in the same submission.
    assert!(matches!(e.on_touch(pg(0), 0x0008, true), Touch::Opened(_)));
    assert!(matches!(e.on_touch(pg(0), 0xe008, true), Touch::Opened(_)));
    e.end_submission(&[hot_buffer()], E1);
    let Touch::Fetch(p) = e.on_touch(pg(0), 0xe010, false) else {
        panic!("fetch");
    };
    // The copy-back writes units 14..15 only and keeps the title's unpushed
    // store into unit 14 (unit 0 it never writes).
    assert_eq!(p.units, vec![0xC000]);
    assert!(p.keep.contains(&run(0, 0xe000, 0x1000)));
    assert_eq!(fetches.take().len(), 1);
    // Both stores still go to the card at the next submission.
    let plan = e.begin_submission(2, &[]);
    assert_eq!(
        plan.push.runs,
        vec![run(0, 0, 0x1000), run(0, 0xe000, 0x1000)]
    );
}

#[test]
fn engine_sequential_claims_union_and_a_steady_one_changes_nothing() {
    let (e, ops, _) = rig(true, 1);
    e.end_submission(&[Range::new(A + 0xc000, 0x2000)], E1);
    assert_eq!(ops.take(), vec![op(0, 0x3000, Protect::NoAccess)]);
    e.end_submission(&[hot_buffer()], E5);
    assert_eq!(ops.take(), vec![op(0, 0xC000, Protect::NoAccess)]);
    assert_eq!(e.owners.card_units(pg(0)), 0xF000);
    assert_eq!(e.owners.owner(pg(0)), Owner::Gpu(GpuEpoch([5, 2, 0])));
    // The same units again (both claim paths): only the epoch moves.
    let later = GpuEpoch([7, 2, 0]);
    e.claim_runs_old(&[run(0, 0xe000, 0x100)], later, &[]);
    e.claim_runs_opt(&[run(0, 0xc000, 0x100)], None, GpuEpoch([8, 2, 0]), &[]);
    assert!(ops.take().is_empty());
    assert_eq!(e.owners.card_units(pg(0)), 0xF000);
    assert_eq!(e.owners.owner(pg(0)), Owner::Gpu(GpuEpoch([8, 2, 0])));
}

#[test]
fn engine_claim_across_a_page_border_takes_a_unit_on_each_page() {
    let (e, ops, _) = rig(true, 2);
    e.end_submission(&[Range::new(A + 0xf800, 0x1000)], E1);
    assert_eq!(
        ops.take(),
        vec![
            op(0, 0x8000, Protect::NoAccess),
            op(1, 0x0001, Protect::NoAccess)
        ]
    );
    assert_eq!(e.owners.card_units(pg(0)), 0x8000);
    assert_eq!(e.owners.card_units(pg(1)), 0x0001);
}

#[test]
fn engine_claim_4k_off_claims_whole_pages() {
    for old in [false, true] {
        let (e, ops, _) = rig(false, 1);
        if old {
            e.claim_runs_old(&[run(0, 0xe000, 0x1eb0)], E1, &[]);
        } else {
            e.end_submission(&[hot_buffer()], E1);
        }
        assert_eq!(ops.take(), vec![op(0, 0xFFFF, Protect::NoAccess)]);
        assert_eq!(e.owners.card_units(pg(0)), ALL_UNITS);
        assert_eq!(e.guards.protection(pg(0)), Protect::NoAccess);
        // Any unit fetches.
        assert!(matches!(e.on_touch(pg(0), 0x10, false), Touch::Fetch(_)));
    }
}

#[test]
fn engine_kernel_write_fetches_only_the_card_units_it_covers() {
    let (e, ops, fetches) = rig(true, 1);
    e.end_submission(&[hot_buffer()], E1);
    ops.take();
    // A kernel write into units 0..1: no copy-back, the units open.
    let w = e.kernel_will_write(Range::new(A + 0x100, 0x1000));
    assert!(fetches.take().is_empty());
    assert_eq!(ops.take(), vec![op(0, 0b11, Protect::Open)]);
    assert_eq!(e.owners.card_units(pg(0)), 0xC000);
    e.kernel_wrote(w);
    // One into unit 15: the card's units come back first.
    let w = e.kernel_will_write(Range::new(A + 0xf000, 0x10));
    assert_eq!(fetches.take().len(), 1);
    assert_eq!(e.owners.owner(pg(0)), Owner::Cpu);
    assert!(ops.take().contains(&op(0, 0x8000, Protect::Open)));
    e.kernel_wrote(w);
}

#[test]
fn engine_a_cpu_watch_over_a_partly_claimed_page_makes_it_whole() {
    let (e, ops, fetches) = rig(true, 1);
    e.end_submission(&[hot_buffer()], E1);
    ops.take();
    let w = e.watch_cpu(Range::new(A, 0x1000));
    assert!(ops.take().contains(&op(0, 0x3FFF, Protect::NoAccess)));
    assert_eq!(e.guards.protection(pg(0)), Protect::NoAccess);
    assert_eq!(e.guards.part_units(pg(0)), 0);
    e.guards.check_no_access_mirror();
    // A touch of unit 0 now fetches, still the card's units only.
    let Touch::Fetch(p) = e.on_touch(pg(0), 0x10, false) else {
        panic!("fetch");
    };
    assert_eq!(p.units, vec![0xC000]);
    assert_eq!(fetches.take().len(), 1);
    assert_eq!(e.guards.protection(pg(0)), Protect::WriteGuard);
    // A claim of part of a watched page is whole.
    e.end_submission(&[hot_buffer()], E5);
    assert!(ops.take().contains(&op(0, 0xFFFF, Protect::NoAccess)));
    e.unwatch_cpu(w);
}
