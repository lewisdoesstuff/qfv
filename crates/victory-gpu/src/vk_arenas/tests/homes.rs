//! Reservations recorded and replayed, placeholders and the ring.

use super::*;

// ---- 1. record from process start, replay on attach ----

#[test]
fn recording_keeps_the_reservation_and_its_merged_committed_runs() {
    // Spec 1: every reservation (at, len, protect, kind, committed runs)
    // from process start, with no engine.
    let a = Arenas::new();
    a.on_reserved(A as usize, (64 * MIB) as usize, A_PROTECT, A_RESERVE);
    a.on_committed(A as usize, MIB as usize);
    a.on_committed((A + MIB) as usize, MIB as usize);
    a.on_committed((A + 4 * MIB) as usize, MIB as usize);
    assert_eq!(
        a.reservation(A as usize),
        Some(Reservation {
            at: A,
            len: 64 * MIB,
            protect: A_PROTECT,
            kind: A_RESERVE,
            // The first two commits touch: one run.
            committed: vec![Range::new(A, 2 * MIB), Range::new(A + 4 * MIB, MIB)],
        })
    );
    assert_eq!(a.reservation((A + MIB) as usize), None, "keyed by start");
}

#[test]
fn a_new_reservation_replaces_the_records_it_overlaps() {
    // The title frees unseen; a new reservation "replaces what was noted at
    // its addresses" (watch.rs), whole records, even before any engine.
    let a = Arenas::new();
    a.on_reserved(A as usize, (16 * MIB) as usize, A_PROTECT, A_RESERVE);
    a.on_committed(A as usize, MIB as usize);
    a.on_reserved(A2 as usize, (16 * MIB) as usize, A_PROTECT, A_RESERVE);
    // The same address again: the old record and its commits are gone.
    a.on_reserved(A as usize, (8 * MIB) as usize, A_PROTECT, A_RESERVE);
    let r = a.reservation(A as usize).unwrap();
    assert_eq!((r.len, r.committed.len()), (8 * MIB, 0));
    // A different start that overlaps its tail: the old record goes whole.
    a.on_reserved(
        (A + 4 * MIB) as usize,
        (16 * MIB) as usize,
        A_PROTECT,
        A_RESERVE,
    );
    assert_eq!(a.reservation(A as usize), None);
    assert!(a.reservation((A + 4 * MIB) as usize).is_some());
    // The unrelated one is untouched.
    assert!(a.reservation(A2 as usize).is_some());
}

#[test]
fn replay_on_attach_homes_what_was_reserved_before_the_engine() {
    // "Hooks fire late": reservations made before the engine exist after
    // attach. Nothing is imported by a replay (class A is lazy).
    let card = FakeCard::new();
    let a = Arc::new(Arenas::new());
    a.on_reserved(
        P as usize,
        (64 * MIB) as usize,
        PLACEHOLDER_PROTECT,
        PLACEHOLDER,
    );
    reserve_committed(&a, A, 16 * MIB);
    assert!(
        card.engine.ranges().is_empty(),
        "no engine edits before attach"
    );
    assert!(!card.hooked.load(Relaxed));
    assert_eq!(
        a.counters(),
        Counters::default(),
        "nothing counted before attach"
    );

    a.attach(card.clone());
    assert!(card.hooked.load(Relaxed), "attach sets the unbound hook");
    let (r, h) = card.lookup(P).unwrap();
    assert_eq!((r, h), (Range::new(P, 64 * MIB), section_home(P)));
    let (r, h) = card.lookup(A).unwrap();
    assert_eq!(r, Range::new(A, 16 * MIB));
    assert_eq!(
        (h.class, h.kind, h.offset),
        (Class::InPlace, Kind::PcCached, 0)
    );
    assert_ne!(h.arena, SPARSE_ARENA);
    assert_eq!(
        card.resolve_plain(A, 4),
        Err(Miss::Unbound(h.arena, A)),
        "a home with no Vulkan object"
    );
    assert!(card.imports().is_empty() && card.bars().is_empty());
}

#[test]
fn class_c_bits_that_were_never_placed_replay_as_class_a() {
    // A class C reservation made before the engine could not be placed (the
    // memory exists already): the glue treats it as class A.
    let card = FakeCard::new();
    let a = Arc::new(Arenas::new());
    a.on_reserved(A as usize, (64 * MIB) as usize, C_PROTECT, C_KIND);
    a.on_committed(A as usize, (64 * MIB) as usize);
    a.attach(card.clone());
    let (r, h) = card.lookup(A).unwrap();
    assert_eq!(r, Range::new(A, 64 * MIB));
    // Class only: the memory is write-combined, so whether its `Kind` is
    // `PcCached` is vk-mem's call (copy::plan refuses unbounded copies from
    // uncached memory by kind).
    assert_eq!(h.class, Class::InPlace);
    assert!(card.bars().is_empty());
}

#[test]
fn place_class_c_before_attach_is_none() {
    // No card, no engine: nothing to place with. xmem reserves as usual.
    let a = Arenas::new();
    assert_eq!(
        a.place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1),
        None
    );
    // WP-M24: the exit is no longer silent; it is the only counter that moves.
    assert_eq!(
        a.counters(),
        Counters {
            class_c_no_card: 1,
            ..Counters::default()
        }
    );
}

// ---- 2. class B: placeholders and the ring ----

#[test]
fn a_placeholder_is_a_class_b_home_at_its_pool_offset() {
    let (a, card) = attached();
    reserve_placeholder(&a, P, 256 * MIB);
    let (r, h) = card.lookup(P).unwrap();
    assert_eq!(r, Range::new(P, 256 * MIB));
    assert_eq!(h, section_home(P));
    // Through the pool buffer by virtual offset, whatever the page maps.
    let got = card.resolve(P + 0x1_2340, 0x100).unwrap();
    assert_eq!(got.arena, SPARSE_ARENA);
    assert_eq!(got.offset, P + 0x1_2340 - POOL_BASE);
    assert_eq!(got.address, SPARSE_ADDR + P + 0x1_2340 - POOL_BASE);
    assert_eq!(got.room, 256 * MIB - 0x1_2340);
    // The pool arena is the backend's: nothing made, registered or hooked.
    assert!(card.ops().is_empty());
    assert_eq!(card.snap().resolve(P, 4).map(|r| r.arena), Ok(SPARSE_ARENA));
}

#[test]
fn adjacent_placeholders_get_one_home_each() {
    let (a, card) = attached();
    reserve_placeholder(&a, P, 64 * MIB);
    reserve_placeholder(&a, P + 64 * MIB, 64 * MIB);
    assert_eq!(card.lookup(P).unwrap().0, Range::new(P, 64 * MIB));
    assert_eq!(
        card.lookup(P + 64 * MIB).unwrap().0,
        Range::new(P + 64 * MIB, 64 * MIB)
    );
    assert_eq!(card.engine.ranges().len(), 2);
    assert_eq!(
        card.lookup(P + 64 * MIB).unwrap().1,
        section_home(P + 64 * MIB)
    );
}

#[test]
fn the_ring_is_class_b_and_a_split_needs_no_home_of_its_own() {
    // Q2: the 0x8404 ring stays class B under vk. xmem returns early for a
    // split of a placeholder (`MEM_REPLACE_PLACEHOLDER`), so the glue is
    // never told: the ring's addresses resolve through the placeholder's
    // single home.
    let (a, card) = attached();
    reserve_placeholder(&a, P, 256 * MIB);
    let ring = P + 64 * MIB;
    let got = card.resolve(ring, 27 * MIB).unwrap();
    assert_eq!((got.arena, got.offset), (SPARSE_ARENA, ring - POOL_BASE));
    assert_eq!(card.engine.ranges().len(), 1);
    // A reservation that itself carries the ring's bits is a placeholder
    // like any other.
    let r2 = P + 512 * MIB;
    a.on_reserved(r2 as usize, (27 * MIB) as usize, RING_PROTECT, PLACEHOLDER);
    assert_eq!(card.lookup(r2).unwrap().1, section_home(r2));
    assert!(card.ops().is_empty(), "no card calls for class B");
}

#[test]
fn the_placeholder_floor_is_two_to_the_34() {
    // Q3, for xmem to apply under vk (its range starts at 2^32, the pool at
    // 2^34): lowest raised, highest capped to the window's last byte.
    let top = (1usize << 37) - 1;
    assert_eq!(
        placeholder_window(1 << 32, (1 << 40) - 1),
        Some((1 << 34, top))
    );
    // Inside the window: unchanged.
    assert_eq!(
        placeholder_window(1 << 35, (1 << 36) - 1),
        Some((1 << 35, (1 << 36) - 1))
    );
    // C4's cap already at the window's top: unchanged.
    assert_eq!(placeholder_window(1 << 32, top), Some((1 << 34, top)));
    // 32-bit memory (0..4 GiB) is not moved: xmem leaves it where Windows
    // puts it (below 4 GiB, inside the pool window since WP-M15, so homed).
    assert_eq!(placeholder_window(0, u32::MAX as usize), None);
    assert_eq!(placeholder_window(1 << 37, (1 << 40) - 1), None);
}

#[test]
fn a_placeholder_outside_the_pool_window_gets_no_home_and_is_counted() {
    // Q3: loud when the window runs out. A placeholder xmem reports at or
    // above the top (2^37), or across it, has no class B home (its offset
    // would not be in the pool) and is a window-full event; none is homed.
    // (Since WP-M15 the window starts at 0: one below 2^34 is homed.)
    let (a, card) = attached();
    reserve_placeholder(&a, POOL_END, 64 * MIB);
    reserve_placeholder(&a, POOL_END - MIB, 2 * MIB);
    assert!(card.engine.ranges().is_empty());
    let c = a.counters();
    assert_eq!((c.window_full, c.placeholder_bytes), (2, 0));
    reserve_placeholder(&a, 1 << 33, 64 * MIB);
    assert_eq!(card.lookup(1 << 33).unwrap().1, section_home(1 << 33));
    assert_eq!(a.counters().window_full, 2);
    a.on_reserved(1 << 33, (64 * MIB) as usize, 0x4, A_RESERVE); // gone again
    // One in the window still works afterwards.
    reserve_placeholder(&a, P, 64 * MIB);
    assert_eq!(card.lookup(P).unwrap().1, section_home(P));
    assert_eq!(a.counters().placeholder_bytes, 64 * MIB);
}

#[test]
fn a_placeholder_the_os_refused_for_want_of_room_is_counted() {
    // xmem's `VirtualAlloc2` returned null for a placeholder in the window.
    // (Whether that also panics is up to the call site: the spec says
    // "assert and log loudly"; here only the count is pinned.)
    let (a, card) = attached();
    a.placeholder_refused((256 * MIB) as usize);
    a.placeholder_refused((64 * MIB) as usize);
    let c = a.counters();
    assert_eq!((c.window_full, c.placeholder_bytes), (2, 0));
    assert!(card.engine.ranges().is_empty());
}
