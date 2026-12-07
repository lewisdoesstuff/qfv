//! The final class through the guard table (`final_class.rs`): upload →
//! final → no re-arm, no hot → generation ends on claim, re-upload, fetch,
//! re-back and forget.

use crate::guard::{GuardOp, GuardTable, Hit, Protect, UNIT};
use crate::{PhysPage, PhysRange, SectionId};

fn pg(page: u32) -> PhysPage {
    PhysPage {
        section: SectionId(7),
        page,
    }
}

fn units(page: u32, first: u32, n: u32) -> PhysRange {
    PhysRange {
        page: pg(page),
        offset: first * UNIT,
        len: n * UNIT,
    }
}

/// A backed page; `n` units of it written by the kernel (opened, ended) and
/// marked final-pending.
fn streamed(g: &GuardTable, page: u32, first: u32, n: u32) {
    g.after_push(&[pg(page)], &[]);
    let (_ops, pins) = g.kernel_open(&[units(page, first, n)]);
    g.kernel_done(&pins);
    assert_eq!(g.mark_final_pending(&[units(page, first, n)]), u64::from(n));
}

#[test]
fn upload_then_final_skips_the_rearm() {
    let g = GuardTable::new();
    streamed(&g, 1, 2, 3);
    // The push of the streamed units: they are final, nothing re-armed.
    let (ops, hot) = g.after_push(&[], &[units(1, 2, 3)]);
    assert!(ops.is_empty(), "no VirtualProtect for final units: {ops:?}");
    assert!(hot.is_empty());
    let c = g.counters();
    assert_eq!((c.final_units, c.final_made), (3, 3));
    assert_eq!(g.final_masks(&[pg(1)]), vec![0b1_1100]);
    // A store into a non-final unit opens it; a push of a run over both
    // re-arms only the non-final one.
    assert!(matches!(g.on_touch(pg(1), 0, true), Hit::Opened(_)));
    let (ops, _) = g.after_push(&[], &[units(1, 0, 8)]);
    assert_eq!(
        ops,
        vec![GuardOp {
            page: pg(1),
            units: 0b1,
            to: Protect::WriteGuard
        }],
        "only the non-final unit of the run is armed"
    );
    assert_eq!(g.final_masks(&[pg(1)]), vec![0b1_1100]);
    // A unit not marked (unit 0) still faults as before.
    assert!(matches!(g.on_touch(pg(1), 0, true), Hit::Opened(_)));
}

#[test]
fn pending_units_wait_for_their_push() {
    let g = GuardTable::new();
    streamed(&g, 1, 0, 2);
    // A push of other units: not final yet.
    g.after_push(&[], &[units(1, 5, 1)]);
    assert_eq!(g.counters().final_units, 0);
    // A push of one of the two.
    g.after_push(&[], &[units(1, 1, 1)]);
    assert_eq!(g.final_masks(&[pg(1)]), vec![0b10]);
}

#[test]
fn partial_units_and_unbacked_pages_are_not_final() {
    let g = GuardTable::new();
    // Not backed: nothing marked.
    assert_eq!(g.mark_final_pending(&[units(9, 0, 1)]), 0);
    g.after_push(&[pg(2)], &[]);
    // A ragged run: only the whole unit inside it.
    let ragged = PhysRange {
        page: pg(2),
        offset: 0x800,
        len: 0x2000,
    };
    assert_eq!(g.mark_final_pending(&[ragged]), 1);
}

#[test]
fn claim_ends_the_generation_and_the_page_is_relocked() {
    let g = GuardTable::new();
    streamed(&g, 1, 0, 4);
    g.after_push(&[], &[units(1, 0, 4)]);
    assert_eq!(g.counters().final_units, 4);
    let ops = g.claimed(&[pg(1)]);
    assert_eq!(ops[0].to, Protect::NoAccess);
    let c = g.counters();
    assert_eq!((c.final_units, c.final_ended), (0, 4));
    assert_eq!(g.final_masks(&[pg(1)]), vec![0]);
    // Fetched back: guarded as any page, nothing final.
    let ops = g.finish_fetch(&[pg(1)]);
    assert_eq!(ops[0].units, u16::MAX);
    assert_eq!(g.final_masks(&[pg(1)]), vec![0]);
}

#[test]
fn reupload_ends_and_restarts_the_generation() {
    let g = GuardTable::new();
    streamed(&g, 1, 0, 2);
    g.after_push(&[], &[units(1, 0, 2)]);
    assert_eq!(g.final_masks(&[pg(1)]), vec![0b11]);
    // The kernel writes unit 1 again: it leaves the class.
    let (_ops, pins) = g.kernel_open(&[units(1, 1, 1)]);
    assert_eq!(g.final_masks(&[pg(1)]), vec![0b01]);
    g.kernel_done(&pins);
    // Its new upload completes and is pushed: final again.
    g.mark_final_pending(&[units(1, 1, 1)]);
    let (ops, _) = g.after_push(&[], &[units(1, 1, 1)]);
    assert!(ops.is_empty());
    assert_eq!(g.final_masks(&[pg(1)]), vec![0b11]);
}

#[test]
fn backing_again_or_forgetting_frees_the_class() {
    let g = GuardTable::new();
    streamed(&g, 1, 0, 1);
    streamed(&g, 2, 0, 1);
    g.after_push(&[], &[units(1, 0, 1), units(2, 0, 1)]);
    assert_eq!(g.counters().final_units, 2);
    // Backed again (a new backing): all armed, nothing final.
    let (ops, _) = g.after_push(&[pg(1)], &[]);
    assert_eq!(ops[0].units, u16::MAX);
    // Forgotten (freed or remapped).
    g.forget(&[pg(2)]);
    let c = g.counters();
    assert_eq!((c.final_units, c.final_ended), (0, 2));
}

#[test]
fn a_page_the_title_stored_into_lately_is_not_made_final() {
    let g = GuardTable::new();
    g.after_push(&[pg(1)], &[]);
    // Unit 0 faults in two submissions: hot.
    for _ in 0..2 {
        g.on_touch(pg(1), 0, true);
        g.after_push(&[], &[units(1, 0, 1)]);
    }
    assert_eq!(g.counters().hot_units, 1);
    // A kernel write over units 0 and 5 of that page: neither is made final
    // (run 1625: one violation; a title that stores into a page is no
    // write-once page).
    let (_ops, pins) = g.kernel_open(&[units(1, 0, 1), units(1, 5, 1)]);
    g.kernel_done(&pins);
    assert_eq!(g.mark_final_pending(&[units(1, 0, 1), units(1, 5, 1)]), 0);
    g.after_push(&[], &[units(1, 0, 1), units(1, 5, 1)]);
    let c = g.counters();
    assert_eq!((c.final_units, c.final_skipped_faulted), (0, 2));
    // Another page, never stored into: final as usual.
    streamed(&g, 2, 0, 1);
    g.after_push(&[], &[units(2, 0, 1)]);
    assert_eq!(g.counters().final_units, 1);
}

#[test]
fn a_known_write_ends_the_generation_of_what_it_touches() {
    let g = GuardTable::new();
    streamed(&g, 1, 2, 3);
    g.after_push(&[], &[units(1, 2, 3)]);
    assert_eq!(g.final_masks(&[pg(1)]), vec![0b1_1100]);
    // A DirectStorage write through a view (no kernel open) over part of
    // unit 3: its generation ends, the others stay final.
    let n = g.end_final_runs(&[PhysRange {
        page: pg(1),
        offset: 3 * UNIT + 0x10,
        len: 0x20,
    }]);
    assert_eq!(n, 1);
    assert_eq!(g.final_masks(&[pg(1)]), vec![0b1_0100]);
    let c = g.counters();
    assert_eq!((c.final_units, c.final_known_ended), (2, 1));
    // Nothing final there: nothing to end.
    assert_eq!(g.end_final_runs(&[units(1, 9, 1)]), 0);
}

#[test]
fn unfinal_rearms_the_unit() {
    let g = GuardTable::new();
    streamed(&g, 1, 3, 1);
    g.after_push(&[], &[units(1, 3, 1)]);
    let ops = g.unfinal(pg(1), 1 << 3);
    assert_eq!(
        ops,
        vec![GuardOp {
            page: pg(1),
            units: 1 << 3,
            to: Protect::WriteGuard
        }]
    );
    assert_eq!(g.counters().final_units, 0);
    // The next store faults again.
    assert!(matches!(g.on_touch(pg(1), 3 * UNIT, true), Hit::Opened(_)));
    // Unfinal of a unit not final: nothing.
    assert!(g.unfinal(pg(1), 1 << 3).is_empty());
}

#[test]
fn a_store_faulting_on_an_armed_final_unit_ends_it() {
    let g = GuardTable::new();
    g.after_push(&[pg(1)], &[]);
    // Streamed through another view: the unit was never opened, so it is
    // still armed when it becomes final.
    g.mark_final_pending(&[units(1, 4, 1)]);
    let (ops, _) = g.after_push(&[], &[units(1, 4, 1)]);
    assert!(ops.is_empty());
    assert_eq!(g.final_masks(&[pg(1)]), vec![1 << 4]);
    assert!(matches!(
        g.on_touch(pg(1), 4 * UNIT + 8, true),
        Hit::Opened(_)
    ));
    let c = g.counters();
    assert_eq!((c.final_units, c.final_faults), (0, 1));
    // Pushed, it is re-armed as any unit.
    let (ops, _) = g.after_push(&[], &[units(1, 4, 1)]);
    assert_eq!(ops[0].units, 1 << 4);
}

/// Run 1626: a DirectStorage write through a view of our own (no guard to
/// fault, recorded only at its batched notify, ~50 ms later) over units
/// that were final. Announced before its bytes land, it ends their
/// generation there, so the verifier never compares them mid-write.
#[test]
fn a_view_write_ends_the_generation_before_its_bytes_land() {
    let g = GuardTable::new();
    streamed(&g, 1, 0, 4);
    g.after_push(&[], &[units(1, 0, 4)]);
    assert_eq!(g.final_masks(&[pg(1)]), vec![0b1111]);
    // Part of unit 2 and all of unit 3, as a 4 KiB-unaligned request.
    let n = g.view_will_write(&[PhysRange {
        page: pg(1),
        offset: 2 * UNIT + 0x100,
        len: 2 * UNIT - 0x100,
    }]);
    assert_eq!(n, 2);
    assert_eq!(g.final_masks(&[pg(1)]), vec![0b0011]);
    let c = g.counters();
    assert_eq!((c.final_units, c.final_view_ended), (2, 2));
    // The notify, later: nothing final left there to end.
    assert_eq!(g.end_final_runs(&[units(1, 2, 2)]), 0);
    // Its push re-arms them as any unit (they are not final again: only a
    // kernel write's end marks units).
    let (ops, _) = g.after_push(&[], &[units(1, 2, 2)]);
    assert_eq!(
        ops,
        vec![GuardOp {
            page: pg(1),
            units: 0b1100,
            to: Protect::WriteGuard
        }]
    );
    assert_eq!(g.final_masks(&[pg(1)]), vec![0b0011]);
    // Pending units end too (a view write between a kernel write's end and
    // its push).
    let (_ops, pins) = g.kernel_open(&[units(1, 6, 1)]);
    g.kernel_done(&pins);
    assert_eq!(g.mark_final_pending(&[units(1, 6, 1)]), 1);
    assert_eq!(g.view_will_write(&[units(1, 6, 1)]), 1);
    g.after_push(&[], &[units(1, 6, 1)]);
    assert_eq!(g.final_masks(&[pg(1)]), vec![0b0011]);
    // Pages the table does not know: nothing.
    assert_eq!(g.view_will_write(&[units(9, 0, 16)]), 0);
}

/// Two kernel writes over one unit at once: the first to end must not make
/// it final while the second is still filling it.
#[test]
fn a_unit_another_kernel_write_holds_is_not_made_final() {
    let g = GuardTable::new();
    g.after_push(&[pg(1)], &[]);
    let (_ops, first) = g.kernel_open(&[units(1, 0, 2)]);
    let (_ops, second) = g.kernel_open(&[units(1, 1, 2)]);
    g.kernel_done(&first);
    // Unit 1 is still being written by the second: only unit 0 is marked.
    assert_eq!(g.mark_final_pending(&[units(1, 0, 2)]), 1);
    assert_eq!(g.counters().final_skipped_pinned, 1);
    g.kernel_done(&second);
    assert_eq!(g.mark_final_pending(&[units(1, 1, 2)]), 2);
    g.after_push(&[], &[units(1, 0, 3)]);
    assert_eq!(g.final_masks(&[pg(1)]), vec![0b111]);
}
