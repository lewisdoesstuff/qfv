//! Placeholders below 4 GiB, and one home per address in the wider window.

use super::*;

// ---- WP-M15: placeholders below 4 GiB (rung 0, run 1113) ----
//
// The title's 32-bit graphics heap (XMem flags 7, `address_range` gives it
// `[0, 4 GiB)`) is one 185 MiB host placeholder reserved with kind 0x42000
// (`MEM_RESERVE | MEM_RESERVE_PLACEHOLDER`, no 64 KiB-page bits) and protect
// 0x1; run 1113 had its 0x8404 ring split at 0x5bb30000, so (the ring sits
// 11 MiB into it, run 905's layout) the heap at 0x5b030000.
// Run 1113 logged it Homeless: the glue did not call it a placeholder (no
// `PAGES_64K`) and the pool started at 2^34. Design:
// victory-notes/vk/mem-M15-low-placeholders.md (option b: the pool window
// is `[0, 2^37)`, `POOL_BASE` 0, and a host placeholder is class B whatever
// its page bits).

/// The title's kind and protect for that reservation.
const HEAP32_KIND: u32 = 0x4_2000;
const HEAP32_PROTECT: u32 = 0x1;
/// Run 1113's reservation and the ring's split in it.
const HEAP32: u64 = 0x5b03_0000;
const HEAP32_LEN: u64 = 185 * MIB;
const HEAP32_RING: u64 = 0x5bb3_0000;

/// A pool offset (a function, so an address below `POOL_BASE` fails at run
/// time, not as a compile-time overflow).
fn pool_offset(va: u64) -> u64 {
    va - POOL_BASE
}

#[test]
fn wp_m15_the_32bit_graphics_heap_is_a_class_b_home_through_resolve() {
    let (a, card) = attached();
    a.on_reserved(
        HEAP32 as usize,
        HEAP32_LEN as usize,
        HEAP32_PROTECT,
        HEAP32_KIND,
    );
    // The addresses run 1113 logged as homeless: the ring's base, and card
    // addresses (descriptors, root views) inside the heap.
    let (r, h) = card
        .lookup(HEAP32_RING)
        .expect("the ring's base has no home (run 1113: Homeless(0x5bb30000))");
    assert_eq!(r, Range::new(HEAP32, HEAP32_LEN));
    assert_eq!(h, section_home(HEAP32));
    for addr in [HEAP32_RING, 0x5bb6_ff80, 0x5bb8_ff80, 0x5bc0_ff80] {
        let got = card
            .resolve(addr, 0x80)
            .unwrap_or_else(|m| panic!("{addr:#x}: {m:?}"));
        assert_eq!(got.arena, SPARSE_ARENA);
        assert_eq!(got.offset, pool_offset(addr));
        assert_eq!(got.address, SPARSE_ADDR + pool_offset(addr));
    }
    let c = a.counters();
    assert_eq!((c.window_full, c.placeholder_bytes), (0, HEAP32_LEN));
    assert!(card.ops().is_empty(), "class B: no card calls");
}

#[test]
fn wp_m15_a_64k_placeholder_below_4gib_is_homed_not_window_full() {
    // A fixed-base or 32-bit placeholder with the 64 KiB-page bits, anywhere
    // under 4 GiB: homed like one in the pool, nothing counted as full.
    let (a, card) = attached();
    let at = 0x2000_0000u64;
    reserve_placeholder(&a, at, 64 * MIB);
    assert_eq!(card.lookup(at).expect("no home").1, section_home(at));
    let c = a.counters();
    assert_eq!((c.window_full, c.placeholder_bytes), (0, 64 * MIB));
}

#[test]
fn wp_m15_a_host_placeholder_without_64k_bits_is_class_b_wherever_it_is() {
    // Kind 0x42000 above 4 GiB and inside the old pool window too: the
    // classification is `MEM_RESERVE_PLACEHOLDER`, not the page bits.
    let (a, card) = attached();
    a.on_reserved(P as usize, (64 * MIB) as usize, HEAP32_PROTECT, HEAP32_KIND);
    assert_eq!(card.lookup(P).expect("no home").1, section_home(P));
    assert_eq!(a.counters().placeholder_bytes, 64 * MIB);
}

#[test]
fn wp_m15_class_a_below_4gib_stays_class_a() {
    // Guard for the fix: committed private memory under 4 GiB is still the
    // title's own (class A, imported lazily), never a pool page.
    let (a, card) = attached();
    let at = 0x1000_0000u64;
    reserve_committed(&a, at, 4 * MIB);
    let h = card.lookup(at).expect("class A home").1;
    assert_eq!(h.class, Class::InPlace);
    assert_ne!(h.arena, SPARSE_ARENA);
    assert_eq!(a.counters().placeholder_bytes, 0);
}

#[test]
fn wp_m15_the_engine_maps_backs_binds_and_claims_a_page_below_4gib() {
    // Map, push and claim on a page of the heap (the engine half of rung 0's
    // finding): the page table must cover the low addresses, or the page is
    // "outside the window" and the card reads nothing there.
    use victory_mem::{Backing, Owner, PhysPage, SectionId};
    let (a, card) = attached();
    a.on_reserved(
        HEAP32 as usize,
        HEAP32_LEN as usize,
        HEAP32_PROTECT,
        HEAP32_KIND,
    );
    let e = &card.engine;
    assert!(
        e.pages.window().contains(HEAP32_RING),
        "page table window {:?} does not cover {HEAP32_RING:#x}",
        e.pages.window()
    );
    let page = PhysPage {
        section: SectionId(7),
        page: 3,
    };
    let va = HEAP32_RING;
    assert_eq!(e.map(va, page), None);
    assert_eq!(e.pages.phys_at(va), Some(page), "mapped");
    // The card names it: the page is to be backed, and bound at its address.
    let named = Range::new(va, 0x40);
    let plan = e.begin_submission(1, &[named]);
    assert_eq!(plan.back, vec![page], "named: to be backed");
    assert_eq!(plan.unmapped_named, 0);
    let backing = Backing { block: 0, page: 5 };
    e.backed(page, backing);
    let binds = e.take_binds();
    assert!(
        binds.iter().any(|b| b.va == va && b.to == Some(backing)),
        "a bind at {va:#x}: {binds:?}"
    );
    // A CPU write after the first release is pushed (the page is backed)...
    e.record(Range::new(va + 0x100, 0x20), victory_mem::Producer::Hle);
    let plan = e.begin_submission(2, &[named]);
    assert!(
        plan.push.runs.iter().any(|r| r.page == page),
        "pushed: {:?}",
        plan.push
    );
    // ...and the card's write is claimed.
    e.end_submission(&[named], EPOCH);
    assert_eq!(e.owners.owner(page), Owner::Gpu(EPOCH));
}

// ---- WP-M15: one home per address, in the widened window ----
//
// The pool window now covers the low 16 GiB, where class A homes and class C
// bar arenas (placed below 2^34 first) also live. A new reservation can only
// land in address space the title freed (unseen), so what it overlaps is
// removed whole (WP-M10's reuse rule); these pin that for class B against
// A and C, both ways round.

/// The class of the home at `addr`, if any.
fn class_at(card: &FakeCard, addr: u64) -> Option<Class> {
    card.lookup(addr).map(|(_, h)| h.class)
}

/// A placeholder like the title's 32-bit heap (kind 0x42000) or one with the
/// 64 KiB bits: both are class B.
fn reserve_heap32(a: &Arenas, at: u64, len: u64) {
    a.on_reserved(at as usize, len as usize, HEAP32_PROTECT, HEAP32_KIND);
}

#[test]
fn a_class_b_home_never_stays_under_a_class_a_or_c_reservation_over_it() {
    let low = 4 * GIB;
    for how in ["a64k", "heap32"] {
        let place = |a: &Arenas, at: u64, len: u64| match how {
            "a64k" => reserve_placeholder(a, at, len),
            _ => reserve_heap32(a, at, len),
        };
        // Class A over the middle of a placeholder.
        let (a, card) = attached();
        place(&a, low, 256 * MIB);
        assert_eq!(class_at(&card, low), Some(Class::Section));
        reserve_committed(&a, low + 64 * MIB, 16 * MIB);
        assert_eq!(
            class_at(&card, low + 64 * MIB),
            Some(Class::InPlace),
            "{how}"
        );
        for gone in [low, low + 32 * MIB, low + 200 * MIB] {
            assert_eq!(class_at(&card, gone), None, "{how}: {gone:#x}");
        }
        let got = card.resolve(low + 64 * MIB + 0x100, 16).unwrap();
        assert_ne!(got.arena, SPARSE_ARENA, "{how}");
        assert_eq!(a.counters().placeholder_bytes, 0, "{how}");
        assert_eq!(card.engine.ranges().len(), 1, "{how}");

        // Class C over the start of a placeholder.
        let (a, card) = attached();
        place(&a, low, 256 * MIB);
        let at = a
            .place_class_c((64 * MIB) as usize, low as usize, (1usize << 37) - 1)
            .unwrap() as u64;
        assert_eq!(at, low, "the fake places at the lowest address asked");
        assert_eq!(class_at(&card, low), Some(Class::CardArena), "{how}");
        assert_eq!(class_at(&card, low + 128 * MIB), None, "{how}: the rest");
        let id = card.lookup(low).unwrap().1.arena;
        assert_ne!(id, SPARSE_ARENA);
        let got = card.resolve(low + 0x2000, 16).unwrap();
        assert_eq!((got.arena, got.offset), (id, 0x2000), "{how}");
        assert_eq!(a.counters().placeholder_bytes, 0, "{how}");
        // The pool arena was never touched by the removal.
        assert_eq!(card.count(|o| matches!(o, Op::RemoveArena(_))), 0);
        assert!(matches!(
            card.snap().resolve(low + 128 * MIB, 4),
            Err(Miss::Homeless(_))
        ));

        // The other way round: class A (imported), then a placeholder over
        // its tail.
        let (a, card) = attached();
        reserve_committed(&a, low, 64 * MIB);
        let id = card.resolve(low, 4).unwrap().arena;
        assert_eq!(card.registered_ids(), vec![id]);
        place(&a, low + 32 * MIB, 128 * MIB);
        assert_eq!(
            class_at(&card, low + 32 * MIB),
            Some(Class::Section),
            "{how}"
        );
        assert_eq!(class_at(&card, low), None, "{how}: the A home went whole");
        assert_eq!(card.count(|o| *o == Op::RemoveArena(id)), 1, "{how}");
        assert!(card.registered_ids().is_empty(), "{how}");
        let got = card.resolve(low + 40 * MIB, 16).unwrap();
        assert_eq!(got.arena, SPARSE_ARENA, "{how}");
        assert_eq!(got.offset, pool_offset(low + 40 * MIB), "{how}");

        // Class C, then a placeholder over its tail.
        let (a, card) = attached();
        let at = a
            .place_class_c((64 * MIB) as usize, low as usize, (1usize << 37) - 1)
            .unwrap() as u64;
        let id = card.lookup(at).unwrap().1.arena;
        a.on_reserved(at as usize, (64 * MIB) as usize, C_PROTECT, C_KIND); // confirmed
        place(&a, at + 32 * MIB, 128 * MIB);
        assert_eq!(
            class_at(&card, at + 32 * MIB),
            Some(Class::Section),
            "{how}"
        );
        assert_eq!(class_at(&card, at), None, "{how}: the C home went whole");
        assert_eq!(card.count(|o| *o == Op::RemoveArena(id)), 1, "{how}");
        assert_eq!(card.retired().len(), 1, "{how}");
        assert!(card.registered_ids().is_empty(), "{how}");
    }
}

#[test]
fn class_c_over_class_b_homes_leaves_no_page_table_entries_and_no_reachable_bound_pages() {
    // The title unmaps a placeholder's views before it can free the range
    // (a host placeholder with views can't be released; xmem's unmap calls
    // `Engine::unmap`), so by the time a class C arena is placed over it the
    // engine has no entry there. What `unmap` leaves is the *binding*: the
    // backed page stays bound in the pool buffer at offset `va` (a ghost,
    // reclaimed when its backing goes). That is harmless: pool offsets are
    // reached only through a home of `SPARSE_ARENA` with `offset = va`,
    // and the class C home's arena is the bar arena, so nothing the card is
    // handed can name those pool bytes; the glue queues no bind of its own.
    use victory_mem::{Backing, PhysPage, SectionId};
    let (a, card) = attached();
    let e = &card.engine;
    let low = 4 * GIB;
    reserve_heap32(&a, low, 256 * MIB);
    let pages = [
        (
            low + 0x10000,
            PhysPage {
                section: SectionId(5),
                page: 0,
            },
        ),
        (
            low + 0x20000,
            PhysPage {
                section: SectionId(5),
                page: 1,
            },
        ),
    ];
    for &(va, p) in &pages {
        assert_eq!(e.map(va, p), None);
        assert_eq!(e.pages.phys_at(va), Some(p));
    }
    // Both pages named, backed and bound.
    let named: Vec<Range> = pages.iter().map(|&(va, _)| Range::new(va, 0x40)).collect();
    let plan = e.begin_submission(1, &named);
    assert_eq!(plan.back.len(), 2);
    for (i, p) in plan.back.iter().enumerate() {
        e.backed(
            *p,
            Backing {
                block: 0,
                page: i as u32,
            },
        );
    }
    assert_eq!(e.take_binds().len(), 2);
    // The title unmaps (seen by xmem), frees, and class C is placed there.
    for &(va, p) in &pages {
        assert_eq!(e.unmap(va), Some(p));
    }
    let at = a
        .place_class_c((64 * MIB) as usize, low as usize, (1usize << 37) - 1)
        .unwrap() as u64;
    assert_eq!(at, low);
    for &(va, _) in &pages {
        assert_eq!(e.pages.phys_at(va), None, "no entry under the new home");
        let r = card.resolve(va, 16).unwrap();
        assert_ne!(r.arena, SPARSE_ARENA, "not through the pool");
    }
    // The removal queued no bind (nothing to flush for a home that went).
    assert!(e.take_binds().is_empty());
    assert_eq!(a.counters().placeholder_bytes, 0);
}
