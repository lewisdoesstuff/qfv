//! The 0x8404 ring placed inside a placeholder: whole as class A or as a
//! VRAM copy (`on_ring_placed`), or its tail as class C (`place_ring_bar`).

use super::*;

/// The model's unit of address space, half of what a class C placement
/// takes at least.
const UNIT: u64 = 16 * MIB;
const UNITS: u64 = 24;

/// Who has a unit of the placeholder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Has {
    Placeholder,
    /// A ring's range `from..to` (units), and its class.
    Ring(u64, u64, Class),
    /// Left over of a ring that another one was placed over.
    Nothing,
}

fn unit(n: u64) -> u64 {
    P + n * UNIT
}

/// Every unit has the home the model says, no arena is left behind, and
/// the counters are the sums.
fn assert_homes(a: &Arenas, card: &FakeCard, model: &[Has]) {
    for (n, has) in model.iter().enumerate() {
        // Its last byte, so that no home is too short either.
        for at in [unit(n as u64), unit(n as u64 + 1) - 1] {
            match (has, card.lookup(at)) {
                (Has::Nothing, None) => {}
                (Has::Placeholder, Some((r, h))) => assert_eq!(h, section_home(r.start)),
                (Has::Ring(from, to, class), Some((r, h))) => {
                    assert_eq!(r, Range::new(unit(*from), (to - from) * UNIT));
                    assert_eq!((h.class, h.offset), (*class, 0));
                }
                (has, got) => panic!("unit {n}: {has:?}, but {got:?}"),
            }
        }
    }
    let probes: Vec<u64> = (0..UNITS).map(unit).collect();
    assert_no_stale_arenas(card, &probes);
    let bytes = |f: &dyn Fn(&Has) -> bool| model.iter().filter(|h| f(h)).count() as u64 * UNIT;
    let c = a.counters();
    assert_eq!(c.placeholder_bytes, bytes(&|h| *h == Has::Placeholder));
    let bar = |h: &Has| matches!(h, Has::Ring(_, _, Class::CardArena));
    assert_eq!(c.bar_bytes, bytes(&bar));
}

/// `from..to` goes to `has`; a ring any of it was goes whole.
fn place(model: &mut [Has], from: u64, to: u64, has: Has) {
    for n in from..to {
        if let Has::Ring(f, t, _) = model[n as usize] {
            model[f as usize..t as usize].fill(Has::Nothing);
        }
    }
    model[from as usize..to as usize].fill(has);
}

/// Rings placed at random over a placeholder and over each other, as class A
/// and as class C, with the card refusing some: what is left of the
/// placeholder keeps its home, a refusal changes nothing, and no arena of a
/// ring that went is left.
#[test]
fn a_ring_takes_its_own_range_of_a_placeholder_and_no_more() {
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 20) % n
    };
    let mut refused = 0;
    for _ in 0..40 {
        let (a, card) = attached();
        reserve_placeholder(&a, P, UNITS * UNIT);
        let mut model = [Has::Placeholder; UNITS as usize];
        assert_homes(&a, &card, &model);
        for _ in 0..12 {
            let from = rnd(UNITS - 1);
            let to = from + 1 + rnd((UNITS - from).min(8));
            let (at, len) = (unit(from), (to - from) * UNIT);
            if rnd(2) == 0 {
                a.on_ring_placed(at as usize, len as usize);
                place(&mut model, from, to, Has::Ring(from, to, Class::InPlace));
                // Named by the card now and then: imported, so that the
                // next ring over it has an object to let go of.
                if rnd(2) == 0 {
                    assert!(card.resolve(at, 4096).is_ok());
                }
            } else {
                card.fail_bar.store(rnd(3) == 0, Relaxed);
                let (ops, before) = (card.registered_ids(), a.counters());
                let placed = a.place_ring_bar(at, len);
                let may = len >= MIN_PLACED && !card.fail_bar.load(Relaxed);
                assert_eq!(placed, may);
                if placed {
                    place(&mut model, from, to, Has::Ring(from, to, Class::CardArena));
                } else {
                    refused += 1;
                    assert_eq!((card.registered_ids(), a.counters()), (ops, before));
                }
            }
            assert_homes(&a, &card, &model);
        }
        assert_eq!(card.remove_errors.load(Relaxed), 0);
        assert_eq!(card.lock_violations.load(Relaxed), 0);
    }
    assert!(refused > 20, "{refused}");
}

/// Before the card is attached: a ring recorded as class A gets its home,
/// beside what is left of the placeholder, at the attach; a class C tail is
/// refused, and the placeholder stays whole.
#[test]
fn a_ring_placed_before_the_card_is_homed_at_the_attach() {
    let a = Arc::new(Arenas::new());
    reserve_placeholder(&a, P, UNITS * UNIT);
    assert!(!a.place_ring_bar(unit(8), 4 * UNIT), "no card to place it");
    let whole = a.reservation(P as usize).expect("as it was");
    assert_eq!(whole.len, UNITS * UNIT);
    a.on_ring_placed(unit(4) as usize, (3 * UNIT) as usize);
    // An empty range is no ring.
    a.on_ring_placed(unit(20) as usize, 0);
    let card = FakeCard::new();
    a.attach(card.clone());
    let mut model = [Has::Placeholder; UNITS as usize];
    place(&mut model, 4, 7, Has::Ring(4, 7, Class::InPlace));
    assert_homes(&a, &card, &model);
}

/// With the card's VRAM copy of the ring the range is in place too, under
/// the copy's arena, and the shaders' address of it is the copy's.
/// `serial_`: the copy is the process's (set once, by this test alone).
#[test]
fn serial_a_ring_with_a_vram_copy_is_homed_at_the_copy() {
    let (a, card) = attached();
    card.ring_vram.store(true, Relaxed);
    reserve_placeholder(&a, P, UNITS * UNIT);
    a.on_ring_placed(unit(4) as usize, (3 * UNIT) as usize);
    let (r, h) = card.lookup(unit(5)).expect("a home");
    assert_eq!(r, Range::new(unit(4), 3 * UNIT));
    assert_eq!((h.class, h.kind), (Class::InPlace, Kind::PcCached));
    let copy = card.registered.lock().unwrap()[&h.arena];
    assert_eq!(copy.size, 3 * UNIT);
    assert_eq!(
        ring_vram_at(),
        Some((unit(4), 3 * UNIT, copy.address)),
        "what the shaders read"
    );
    for n in [0, 3, 7, UNITS - 1] {
        let (r, h) = card.lookup(unit(n)).expect("the placeholder's rest");
        assert_eq!(h, section_home(r.start));
    }
    // It is bound: no import of the range when it is named.
    assert!(card.resolve(unit(5), 4096).is_ok());
    assert!(card.imports().is_empty());
}
