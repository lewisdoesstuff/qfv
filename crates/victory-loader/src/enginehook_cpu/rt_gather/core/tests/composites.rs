use super::*;
use crate::enginehook_cpu::rt_gather::core::entry::tests::{Fake, MODEL, S};
use crate::enginehook_cpu::rt_gather::core::mem::Sparse;
use std::cell::RefCell;

/// A memory that notes what it is asked for and what is read.
#[derive(Default)]
struct Noted {
    m: Sparse,
    asked: RefCell<Vec<u64>>,
    read: RefCell<Vec<u64>>,
}

impl Memory for Noted {
    fn bytes<const N: usize>(&self, at: u64) -> [u8; N] {
        self.read.borrow_mut().push(at);
        self.m.bytes(at)
    }
    fn ask(&self, at: u64) {
        self.asked.borrow_mut().push(at);
    }
}

impl Noted {
    fn asked(&self, at: u64) -> bool {
        self.asked.borrow().contains(&at)
    }
    /// Anything asked or read of the 1000h bytes at `at`.
    fn touched(&self, at: u64) -> bool {
        self.asked
            .borrow()
            .iter()
            .chain(self.read.borrow().iter())
            .any(|a| (at..at + 0x1000).contains(a))
    }
}

const E: u64 = 0x40_0000;
const SHAPE: u64 = 0x41_0000;
const LIST: u64 = 0x42_0000;
const COMPONENT: u64 = 0x43_0000;
/// Parts, what they stand for, and the models behind it: a page each.
const PART: u64 = 0x50_0000;
const INNER: u64 = 0x51_0000;
const INNER_MODEL: u64 = 0x52_0000;
const PIECES_AT: u64 = 0x60_0000;

fn composite(entity: u64, asked: u32) -> (u64, Look) {
    (
        entity,
        Look::Given(Given {
            arm: Unported::Composite,
            record: 0,
            asked,
            flags: 0,
            entity,
            cell: u32::MAX,
            radius: 0,
            a6: 0,
            a7: 0,
            high_125: false,
        }),
    )
}

/// A model whose list of level `l` has a vector and two pieces at
/// `PIECES_AT + page + 100h * l`.
fn model(m: &mut Sparse, model: u64, page: u64) {
    for l in 0..4u64 {
        let list = PIECES_AT + page + 0x100 * l;
        m.put_u64(model + 0x50 + 8 * l, list)
            .put_u64(list, list + 0x20)
            .put_u16(list + 8, 2);
        m.put_u64(list + 0x20, list + 0x40)
            .put_u64(list + 0x28, list + 0x80);
    }
}

/// The parts of the scene: 0 has its model loaded; 1 is of another type;
/// 2 is without its bit; 3 is not loaded; 4 is not drawn, says its class.
/// Every one but 3 has something that holds a model.
const DRAWN: u64 = PART;
const TYPE_4: u64 = PART + 0x1000;
const NO_BIT: u64 = PART + 0x2000;
const NOT_LOADED: u64 = PART + 0x3000;
const NOT_DRAWN: u64 = PART + 0x4000;
const POISON: u64 = 0xDEAD_0000;

/// One composite of two components, with a hole between them and one
/// between the second one's parts.
fn scene() -> (Noted, Fake) {
    let mut m = Sparse::default();
    m.put_u32(S + 0x330, 100);
    m.put_u64(E + ent::MODEL, MODEL)
        .put_u32(E + at::COUNT, 3)
        .put_u64(E + at::LIST, LIST);
    m.put_u64(LIST, COMPONENT)
        .put_u64(LIST + 0x10, COMPONENT + 0x1000);
    m.put_u32(COMPONENT + 0x14, 2)
        .put_u64(COMPONENT + 0x18, DRAWN)
        .put_u64(COMPONENT + 0x20, TYPE_4);
    m.put_u32(COMPONENT + 0x1014, 4)
        .put_u64(COMPONENT + 0x1018, NO_BIT)
        .put_u64(COMPONENT + 0x1028, NOT_LOADED)
        .put_u64(COMPONENT + 0x1030, NOT_DRAWN);
    for part in [DRAWN, TYPE_4, NOT_LOADED, NOT_DRAWN] {
        m.put_u8(part + at::FLAGS_5E.0, 0x10);
    }
    m.put_u64(INNER + at::INNER, INNER_MODEL)
        .put_u64(INNER + 0x1000 + at::INNER, INNER_MODEL + 0x1000);
    model(&mut m, INNER_MODEL, 0);
    model(&mut m, INNER_MODEL + 0x1000, 0x1000);
    let title = Fake {
        shape: SHAPE,
        parts: vec![(DRAWN, 0), (TYPE_4, 4), (NO_BIT, 0), (NOT_LOADED, 0)],
        part_models: vec![
            (DRAWN, false, INNER),
            (DRAWN, true, INNER + 0x1000),
            (TYPE_4, false, POISON),
            (NO_BIT, false, POISON),
            (NOT_DRAWN, false, POISON),
        ],
        ..Fake::default()
    };
    (
        Noted {
            m,
            ..Noted::default()
        },
        title,
    )
}

#[test]
fn a_composites_chain_is_asked_for_down_to_the_pieces_of_its_level() {
    let (m, t) = scene();
    assert_eq!(group(&m, &t, S, &[composite(E, 2)]), 1);
    for at in [
        SHAPE + 0xC,
        E + 0x854,
        E + 0xB60,
        LIST,
        COMPONENT + 0x14,
        COMPONENT + 0x1014,
        DRAWN,
        DRAWN + 0x5E,
        TYPE_4 + 0x29C,
        NOT_LOADED + 0x29C,
    ] {
        assert!(m.asked(at), "{at:x}");
    }
    // Level 2 takes the second list.
    let list = PIECES_AT + 0x100;
    for at in [
        INNER + 0x18,
        INNER_MODEL + 0x50,
        list,
        list + 0x20,
        list + 0x40,
        list + 0x70,
        list + 0x80,
        list + 0xB0,
    ] {
        assert!(m.asked(at), "{at:x}");
    }
    assert!(
        !m.asked(list - 0x100) && !m.asked(list + 0x100) && !m.touched(PIECES_AT + 0x1000),
        "another level's, the far model's"
    );
    assert!(!m.touched(POISON) && !m.touched(0));
}

#[test]
fn a_part_is_followed_only_after_the_titles_tests_of_it_in_its_order() {
    let (m, t) = scene();
    group(&m, &t, S, &[composite(E, 2)]);
    let asked = t.part_asked.lock().unwrap();
    assert_eq!(
        *asked,
        [
            ("drawn", DRAWN),
            ("type", DRAWN),
            ("model", DRAWN),
            ("drawn", TYPE_4),
            ("type", TYPE_4),
            ("drawn", NOT_LOADED),
            ("type", NOT_LOADED),
            ("model", NOT_LOADED),
            ("drawn", NOT_DRAWN)
        ]
    );
    // Of a part whose class is not asked for its model, no byte but the
    // one of its bit is read.
    let read = m.read.borrow();
    for part in [TYPE_4, NO_BIT, NOT_DRAWN, DRAWN, NOT_LOADED] {
        assert!(
            read.iter()
                .filter(|at| (part..part + 0x1000).contains(*at))
                .eq([&(part + 0x5E)]),
            "{part:x}"
        );
    }
}

#[test]
fn level_3_takes_the_far_model_and_its_first_list_and_level_0_stops_at_the_parts() {
    let (m, t) = scene();
    group(&m, &t, S, &[composite(E, 3)]);
    assert!(m.asked(PIECES_AT + 0x1000) && !m.asked(PIECES_AT + 0x1100) && !m.touched(PIECES_AT));
    let (m, t) = scene();
    group(&m, &t, S, &[composite(E, 0)]);
    assert!(m.asked(DRAWN + 0x5E) && !m.touched(INNER) && !m.touched(PIECES_AT));
    assert!(t.part_asked.lock().unwrap().is_empty());
}

#[test]
fn nothing_is_followed_of_a_composite_the_title_does_nothing_for() {
    let untouched = |m: &Noted, t: &Fake| {
        group(m, t, S, &[composite(E, 2)]);
        assert!(!m.touched(LIST) && !m.touched(COMPONENT) && !m.touched(0));
    };
    let (mut m, t) = scene();
    m.m.put_u64(E + ent::MODEL, 0);
    untouched(&m, &t);
    let (m, t) = scene();
    untouched(&m, &Fake { shape: 0, ..t });
    let (mut m, t) = scene();
    m.m.put_u32(SHAPE + 0xC, u32::MAX);
    untouched(&m, &t);
    let (mut m, t) = scene();
    m.m.put_u32(E + at::COUNT, 0).put_u64(E + at::LIST, 0);
    untouched(&m, &t);
}

#[test]
fn a_group_ends_after_its_last_composite_and_counts_the_records_between() {
    let (m, t) = scene();
    let mut entities = vec![(1, Look::Nothing), composite(E, 2)];
    assert_eq!(group(&m, &t, S, &entities), 2);
    entities.extend([
        (2, Look::Nothing),
        composite(E, 2),
        composite(E, 2),
        composite(E, 2),
        composite(0xBAD_0000, 2),
    ]);
    assert_eq!(group(&m, &t, S, &entities), 6);
    assert!(!m.touched(0xBAD_0000));
    assert!(is_one(&entities[1].1) && !is_one(&entities[0].1));
}

#[test]
fn more_parts_than_a_group_follows_are_left_and_nothing_else_changes() {
    let (mut m, t) = scene();
    m.m.put_u32(E + at::COUNT, 1)
        .put_u32(COMPONENT + 0x14, 1000);
    for i in 0..1000 {
        m.m.put_u64(COMPONENT + 0x18 + 8 * i, PART + 0x1_0000 * (i + 1));
    }
    assert_eq!(group(&m, &t, S, &[composite(E, 2)]), 1);
    assert!(
        m.asked(PART + 0x1_0000 * PARTS as u64) && !m.asked(PART + 0x1_0000 * (PARTS as u64 + 1))
    );
}
