//! Class C: placements, and each way one gives up.

use super::*;

// ---- 3. class C ----

#[test]
fn class_c_is_a_bar_arena_home_at_the_placed_address() {
    let (a, card) = attached();
    let (lowest, highest) = (4 * GIB as usize, (1usize << 37) - 1);
    let at = a
        .place_class_c((64 * MIB) as usize, lowest, highest)
        .expect("placed") as u64;
    // The search stayed in the title's window, and placed what it found.
    let Some(Op::Target {
        len,
        lowest: lo,
        highest: hi,
    }) = card.ops().into_iter().next()
    else {
        panic!("the first call is the target search: {:?}", card.ops());
    };
    assert_eq!(len, 64 * MIB);
    assert!(
        lo >= lowest as u64 && hi <= highest as u64 + 1,
        "{lo:#x}..{hi:#x}"
    );
    assert!(at >= lo && at + 64 * MIB <= hi);
    assert_eq!(at % (64 << 10), 0);
    let bars = card.bars();
    assert_eq!(bars.len(), 1);
    let (id, bar_at, bar_len) = bars[0];
    assert_eq!((bar_at, bar_len), (at, 64 * MIB));
    // Registered, and homed: one CardArena home covering the arena.
    assert_eq!(card.registered_ids(), vec![id]);
    assert_eq!(
        card.lookup(at).unwrap(),
        (
            Range::new(at, 64 * MIB),
            Home {
                class: Class::CardArena,
                kind: Kind::CardMapped,
                arena: id,
                offset: 0
            }
        )
    );
    let got = card.resolve(at + 0x2000, 16).unwrap();
    assert_eq!((got.arena, got.offset), (id, 0x2000));
    let c = a.counters();
    assert_eq!((c.bar_arenas, c.bar_bytes), (1, 64 * MIB));
}

#[test]
fn the_notices_xmem_sends_after_a_class_c_placement_confirm_it() {
    // The trap: xmem calls `vram_home_reserve`, then `title_memory_reserved`
    // at the same address with class C bits, then commits. Reuse removal
    // must not delete the arena just placed.
    let (a, card) = attached();
    let at = a
        .place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1)
        .unwrap() as u64;
    let before = card.lookup(at).unwrap();
    a.on_reserved(at as usize, (64 * MIB) as usize, C_PROTECT, C_KIND);
    a.on_committed(at as usize, (64 * MIB) as usize);
    assert_eq!(
        card.lookup(at).unwrap(),
        before,
        "one CardArena home, unchanged"
    );
    assert_eq!(card.engine.ranges().len(), 1);
    assert_eq!(card.count(|o| matches!(o, Op::RemoveArena(_))), 0);
    assert_eq!(card.count(|o| matches!(o, Op::AddArena(_))), 1);
    assert_eq!(card.bars().len(), 1);
    assert!(card.imports().is_empty(), "never also class A");
    assert!(card.retired().is_empty());
    assert_eq!(
        a.reservation(at as usize).map(|r| (r.protect, r.kind)),
        Some((C_PROTECT, C_KIND))
    );
}

#[test]
fn class_c_below_min_placed_is_none_and_the_reservation_is_class_a() {
    let (a, card) = attached();
    assert_eq!(
        a.place_class_c((16 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1),
        None
    );
    assert!(card.bars().is_empty());
    assert_eq!(a.counters().bar_arenas, 0);
    // xmem reserves as usual and tells us: class A, lazy.
    let at = 0x7_0000_0000u64;
    a.on_reserved(at as usize, (16 * MIB) as usize, C_PROTECT, C_KIND);
    a.on_committed(at as usize, (16 * MIB) as usize);
    let (r, h) = card.lookup(at).unwrap();
    assert_eq!(r, Range::new(at, 16 * MIB));
    // Class only (see the replay test): the kind of write-combined memory
    // served as class A is vk-mem's call.
    assert_eq!((h.class, h.offset), (Class::InPlace, 0));
    assert_eq!(card.resolve_plain(at, 4), Err(Miss::Unbound(h.arena, at)));
    // The boundary itself places.
    assert!(
        a.place_class_c(MIN_PLACED as usize, 4 * GIB as usize, (1usize << 37) - 1)
            .is_some()
    );
}

// ---- WP-M22c: class C placements and each way one gives up ----

const C_ASK: usize = (64 * MIB) as usize;
const C_FROM: usize = (4 * GIB) as usize;
const C_TO: usize = (1usize << 37) - 1;

/// A placement that is made counts; each way it gives up counts under its own
/// name, and the others stay at zero.
#[test]
fn m22c_class_c_placements_and_refusals_are_counted_each_under_its_own_name() {
    let (a, card) = attached();
    let c = |a: &Arenas| {
        let k = a.counters();
        [
            k.class_c_placed,
            k.class_c_no_target,
            k.class_c_bar_refused,
            k.class_c_home_refused,
            k.class_c_too_small,
        ]
    };
    assert_eq!(c(&a), [0; 5]);
    // Placed.
    assert!(a.place_class_c(C_ASK, C_FROM, C_TO).is_some());
    assert_eq!(c(&a), [1, 0, 0, 0, 0]);
    // No free range in the window.
    card.no_target.store(true, Relaxed);
    assert_eq!(a.place_class_c(C_ASK, C_FROM, C_TO), None);
    assert_eq!(c(&a), [1, 1, 0, 0, 0]);
    // A target, but the card's placement misses (the driver's cache case).
    card.no_target.store(false, Relaxed);
    card.fail_bar.store(true, Relaxed);
    assert_eq!(a.place_class_c(C_ASK, C_FROM, C_TO), None);
    assert_eq!(a.place_class_c(C_ASK, C_FROM, C_TO), None);
    assert_eq!(c(&a), [1, 1, 2, 0, 0]);
    // Under MIN_PLACED: the title's small reservation is class A by size.
    card.fail_bar.store(false, Relaxed);
    assert_eq!(a.place_class_c((16 * MIB) as usize, C_FROM, C_TO), None);
    assert_eq!(c(&a), [1, 1, 2, 0, 1]);
    // The range table refuses the home (something else already homes the
    // target): the arena just made is let go.
    let (a2, card2) = attached();
    card2
        .engine()
        .edit_ranges(|t| {
            t.insert(
                Range::new(4 * GIB, 64 * MIB),
                Home {
                    class: Class::InPlace,
                    kind: Kind::PcCached,
                    arena: ArenaId(777),
                    offset: 0,
                },
            )
        })
        .unwrap();
    assert_eq!(a2.place_class_c(C_ASK, C_FROM, C_TO), None);
    let k = a2.counters();
    assert_eq!(
        (k.class_c_placed, k.class_c_home_refused, k.bar_arenas),
        (0, 1, 0)
    );
    // A refusal is not a placement: the glue's live counts did not move.
    assert_eq!(a.counters().bar_arenas, 1);
}

// ---- WP-M24: class C is class A under vk unless VICTORY_VK_CLASS_C=1 ----

/// Only `1` opts in; unset, `0`, empty and anything else leave class C as
/// class A.
#[test]
fn m24_the_class_c_knob_is_off_unless_it_says_1() {
    for off in [
        None,
        Some(""),
        Some("0"),
        Some("2"),
        Some("true"),
        Some("on"),
    ] {
        assert!(!parse_class_c(off), "{off:?}");
    }
    assert!(parse_class_c(Some("1")));
    assert!(parse_class_c(Some(" 1 ")));
}

/// Knob off (the default): the reservation is declined and counted, the card
/// is never asked (no target search, no placement), nothing else moves, and
/// the one info line is taken at the first decline only.
#[test]
fn m24_knob_off_declines_counts_and_never_asks_the_card() {
    let (a, card) = attached();
    assert!(!a.class_c_declined_logged.load(Relaxed));
    assert_eq!(a.reserve_class_c(false, C_ASK, C_FROM, C_TO), None);
    assert!(
        a.class_c_declined_logged.load(Relaxed),
        "the first decline is logged"
    );
    assert_eq!(a.reserve_class_c(false, C_ASK, C_FROM, C_TO), None);
    assert_eq!(
        a.reserve_class_c(false, (16 * MIB) as usize, C_FROM, C_TO),
        None
    );
    assert_eq!(
        a.counters(),
        Counters {
            class_c_declined: 3,
            ..Counters::default()
        }
    );
    assert!(
        card.ops().is_empty(),
        "the card was asked: {:?}",
        card.ops()
    );
    assert!(card.bars().is_empty());
}

/// Declined with no card yet too: that is the knob's doing, not the missing
/// card's, so `no_card` stays 0.
#[test]
fn m24_knob_off_before_attach_is_declined_not_no_card() {
    let a = Arenas::new();
    assert_eq!(a.reserve_class_c(false, C_ASK, C_FROM, C_TO), None);
    let k = a.counters();
    assert_eq!((k.class_c_declined, k.class_c_no_card), (1, 0));
}

/// Knob on, no card attached yet: the reservation stays class A, and the exit
/// is counted (not silent).
#[test]
fn m24_knob_on_without_a_card_is_none_and_counted_as_no_card() {
    let a = Arenas::new();
    assert_eq!(a.reserve_class_c(true, C_ASK, C_FROM, C_TO), None);
    assert_eq!(a.reserve_class_c(true, C_ASK, C_FROM, C_TO), None);
    assert_eq!(
        a.counters(),
        Counters {
            class_c_no_card: 2,
            ..Counters::default()
        }
    );
}

/// Knob on with a card: today's path, placed, and neither M24 counter moves.
#[test]
fn m24_knob_on_with_a_card_places_as_before() {
    let (a, card) = attached();
    let at = a
        .reserve_class_c(true, C_ASK, C_FROM, C_TO)
        .expect("placed");
    assert_eq!(card.bars(), [(ArenaId(1), at as u64, C_ASK as u64)]);
    let k = a.counters();
    assert_eq!(
        (
            k.class_c_placed,
            k.class_c_declined,
            k.class_c_no_card,
            k.bar_arenas
        ),
        (1, 0, 0, 1)
    );
}

/// The first few refusals of a kind are logged in full, then one in a
/// thousand.
#[test]
fn m22c_refusals_are_logged_for_the_first_few_then_every_thousandth() {
    let logged: Vec<u64> = (1..=3000).filter(|&n| logged_in_full(n)).collect();
    assert_eq!(
        logged,
        [1, 2, 3, 4, 5, 6, 7, 8, 1000, 2000, 3000],
        "the first {REFUSAL_LOGGED}, then every {REFUSAL_EVERY}th"
    );
}

#[test]
fn class_c_that_cannot_be_placed_leaves_nothing_behind() {
    let (a, card) = attached();
    // No free target in the window.
    card.no_target.store(true, Relaxed);
    assert_eq!(
        a.place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1),
        None
    );
    assert!(card.bars().is_empty());
    // A target, but the placement misses (no ReBAR, or it landed elsewhere).
    card.no_target.store(false, Relaxed);
    card.fail_bar.store(true, Relaxed);
    assert_eq!(
        a.place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1),
        None
    );
    assert_eq!(card.bars().len(), 1, "one attempt");
    assert!(card.engine.ranges().is_empty(), "no home");
    assert!(card.registered_ids().is_empty(), "nothing registered");
    assert_eq!(
        card.count(|o| matches!(o, Op::AddArena(_) | Op::RemoveArena(_))),
        0
    );
    let c = a.counters();
    assert_eq!((c.bar_arenas, c.bar_bytes), (0, 0));
}
