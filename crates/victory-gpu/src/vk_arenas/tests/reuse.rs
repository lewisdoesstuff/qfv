//! Addresses reused, and arena ids that are not.

use super::*;

// ---- 5. reuse is free ----

#[test]
fn reuse_over_an_imported_class_a_arena_removes_it_and_retires_the_import() {
    let (a, card) = attached();
    reserve_committed(&a, A, 16 * MIB);
    card.resolve(A, 4).unwrap();
    let old = card.lookup(A).unwrap().1.arena;
    // The title freed it (unseen) and reserved there again.
    a.on_reserved(A as usize, (16 * MIB) as usize, 0x4, A_RESERVE);
    assert_eq!(card.lookup(A), None, "the old home is gone");
    assert_eq!(card.count(|o| *o == Op::RemoveArena(old)), 1);
    assert_eq!(card.remove_errors.load(Relaxed), 0);
    assert_eq!(card.retired(), vec![(1, EPOCH)]);
    assert_no_stale_arenas(&card, &[A]);
}

#[test]
fn reuse_over_a_class_a_home_that_was_never_imported_needs_no_remove_arena() {
    // `Backend::remove_arena` errs for an arena with no object.
    let (a, card) = attached();
    reserve_committed(&a, A, 16 * MIB);
    a.on_reserved(A as usize, (16 * MIB) as usize, 0x4, A_RESERVE);
    assert_eq!(card.lookup(A), None);
    assert_eq!(card.count(|o| matches!(o, Op::RemoveArena(_))), 0);
    assert_eq!(card.remove_errors.load(Relaxed), 0);
    assert!(card.retired().is_empty());
}

#[test]
fn reuse_over_a_placeholder_never_removes_the_pool_arena() {
    // The pool arena is the backend's and shared by every placeholder.
    let w = PLACEHOLDER_FLOOR + 0x1_0000_0000;
    let (a, card) = attached();
    reserve_placeholder(&a, w, 64 * MIB);
    reserve_placeholder(&a, w + 128 * MIB, 64 * MIB);
    // The first placeholder's address is reserved again, as class A.
    reserve_committed(&a, w, 64 * MIB);
    let (r, h) = card.lookup(w).unwrap();
    assert_eq!((r, h.class), (Range::new(w, 64 * MIB), Class::InPlace));
    assert_eq!(card.count(|o| matches!(o, Op::RemoveArena(_))), 0);
    assert_eq!(card.remove_errors.load(Relaxed), 0);
    assert!(card.retired().is_empty());
    // The other placeholder still resolves through the pool.
    assert_eq!(
        card.resolve(w + 128 * MIB, 4).map(|r| r.arena),
        Ok(SPARSE_ARENA)
    );
    // And the first one's placeholder home is gone, not just shadowed.
    assert_eq!(card.engine.ranges().len(), 2);
}

#[test]
fn reuse_over_a_class_c_arena_removes_it_and_retires_the_bar_arena() {
    let (a, card) = attached();
    let at = a
        .place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1)
        .unwrap() as u64;
    let id = card.lookup(at).unwrap().1.arena;
    // xmem's notices for the placement confirm it (see the test of that name);
    // only then does a later reservation there mean the title freed it.
    a.on_reserved(at as usize, (64 * MIB) as usize, C_PROTECT, C_KIND);
    a.on_committed(at as usize, (64 * MIB) as usize);
    assert_eq!(card.count(|o| matches!(o, Op::RemoveArena(_))), 0);
    a.on_reserved(at as usize, (64 * MIB) as usize, 0x4, A_RESERVE);
    assert_eq!(card.lookup(at), None);
    assert_eq!(card.count(|o| *o == Op::RemoveArena(id)), 1);
    assert_eq!(card.retired(), vec![(1, EPOCH)]);
    assert_eq!(card.remove_errors.load(Relaxed), 0);
    assert!(card.registered_ids().is_empty());
}

#[test]
fn a_reservation_that_overlaps_part_of_an_old_home_removes_the_whole_home() {
    // A new reservation can only land in released address space, so the
    // old reservation is gone entirely, not just the overlapped part.
    let w = PLACEHOLDER_FLOOR + 0x1_0000_0000;
    let (a, card) = attached();
    reserve_committed(&a, w, 16 * MIB);
    card.resolve(w, 4).unwrap();
    // The new one covers the old one's second half and beyond.
    reserve_placeholder(&a, w + 8 * MIB, 32 * MIB);
    assert_eq!(card.lookup(w), None, "the first half is not left behind");
    assert_eq!(card.lookup(w + 4 * MIB), None);
    assert_eq!(
        card.lookup(w + 8 * MIB).unwrap().1,
        section_home(w + 8 * MIB)
    );
    assert_eq!(card.count(|o| matches!(o, Op::RemoveArena(_))), 1);
    assert_eq!(card.retired().len(), 1);
    assert_no_stale_arenas(&card, &[w, w + 8 * MIB]);
}

#[test]
fn a_reservation_over_several_old_homes_removes_every_one() {
    let (a, card) = attached();
    reserve_committed(&a, A, 16 * MIB);
    reserve_committed(&a, A + 16 * MIB, 16 * MIB);
    reserve_committed(&a, A + 64 * MIB, 16 * MIB); // beyond the new range
    card.resolve(A, 4).unwrap();
    card.resolve(A + 16 * MIB, 4).unwrap();
    a.on_reserved((A + 8 * MIB) as usize, (16 * MIB) as usize, 0x4, A_RESERVE);
    assert_eq!(card.lookup(A), None);
    assert_eq!(card.lookup(A + 16 * MIB), None);
    assert!(card.lookup(A + 64 * MIB).is_some(), "untouched");
    assert_eq!(card.count(|o| matches!(o, Op::RemoveArena(_))), 2);
    assert_eq!(card.retired().len(), 2);
    assert_eq!(card.remove_errors.load(Relaxed), 0);
    assert_no_stale_arenas(&card, &[A, A + 16 * MIB, A + 64 * MIB]);
}

// ---- 6. arena ids ----

#[test]
fn arena_ids_count_up_from_one() {
    let mut ids = Ids::new();
    assert_eq!(
        [ids.next(), ids.next(), ids.next()],
        [ArenaId(1), ArenaId(2), ArenaId(3)]
    );
}

#[test]
fn arena_ids_stop_before_the_reserved_ones() {
    // SPARSE_ARENA is u32::MAX - 1 and the bar probe is u32::MAX: the last
    // id handed out is u32::MAX - 2.
    let mut ids = Ids::starting_at(u32::MAX - 3);
    assert_eq!(ids.next(), ArenaId(u32::MAX - 3));
    assert_eq!(ids.next(), ArenaId(u32::MAX - 2));
}

#[test]
fn arena_ids_assert_rather_than_reach_the_reserved_ones() {
    let mut ids = Ids::starting_at(u32::MAX - 2);
    assert_eq!(ids.next(), ArenaId(u32::MAX - 2));
    // The next would be u32::MAX - 1 = SPARSE_ARENA: a panic, not an id.
    // (Checked after a good id, so a `todo!()` can't pass for the assert.)
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| ids.next()));
    assert!(r.is_err(), "handed out {:?}", r.ok());
}

#[test]
fn homes_take_ids_from_one_and_ids_are_not_reused() {
    let (a, card) = attached();
    // A placeholder uses the pool arena: no id taken.
    reserve_placeholder(&a, P, 64 * MIB);
    let c = a
        .place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1)
        .unwrap() as u64;
    reserve_committed(&a, A, 16 * MIB);
    reserve_committed(&a, A2, 16 * MIB);
    let id = |at| card.lookup(at).unwrap().1.arena;
    assert_eq!([id(c), id(A), id(A2)], [ArenaId(1), ArenaId(2), ArenaId(3)]);
    // Free and reserve again at the same address: a fresh id, never 2.
    reserve_committed(&a, A, 16 * MIB);
    assert_eq!(id(A), ArenaId(4));
}

#[test]
fn the_glue_asserts_when_ids_run_out() {
    let card = FakeCard::new();
    let a = Arc::new(Arenas::with_ids(Ids::starting_at(u32::MAX - 3)));
    a.attach(card.clone());
    reserve_committed(&a, A, 16 * MIB);
    reserve_committed(&a, A2, 16 * MIB);
    let id = |at| card.lookup(at).unwrap().1.arena;
    assert_eq!(
        [id(A), id(A2)],
        [ArenaId(u32::MAX - 3), ArenaId(u32::MAX - 2)]
    );
    // The third would be SPARSE_ARENA: the glue asserts (a panic), and
    // hands no home out under a reserved id.
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        reserve_committed(&a, 0x4_0000_0000, 16 * MIB)
    }));
    assert!(r.is_err());
    assert!(
        card.lookup(0x4_0000_0000)
            .is_none_or(|(_, h)| h.arena.0 < u32::MAX - 1)
    );
}
