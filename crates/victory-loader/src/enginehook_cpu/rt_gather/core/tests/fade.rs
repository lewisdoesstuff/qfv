use super::*;
use crate::enginehook_cpu::rt_gather::core::entry::tests::Fake;
use crate::enginehook_cpu::rt_gather::core::mem::Sparse;
use crate::enginehook_cpu::rt_gather::core::title::{Elsewhere, Title, unanswered};

const FADES: Fades = Fades {
    slot: 0x178,
    slot_first: 0x180,
    shared: 0x11,
    shared_first: 0x12,
    own: 0x21,
    own_first: 0x22,
    copies: 0x9000,
    one: 0x8000,
    step: 0x8010,
    pick: 0x8020,
};
const ENTITY: u64 = 0x1000;
/// A thread that records, and one of the game's.
const RECORDS: u32 = 4;
const GAME: u32 = 1;

/// An entity whose class has `getter` and `first`; the two copies hold
/// other numbers: 2, 3, 5 and so on in the render's, those and 100 in
/// the game's.
fn scene(getter: u64, first: u64) -> Sparse {
    let mut m = Sparse::default();
    m.put_u64(ENTITY, 0x2000)
        .put_u64(0x2000 + 0x178, getter)
        .put_u64(0x2000 + 0x180, first);
    for (at, value) in [
        (0x00, 2.0),
        (0x08, 3.0),
        (0x0C, 5.0),
        (0x10, 7.0),
        (0x1C, 11.0),
        (0x2C, 13.0),
        (0x30, 17.0),
        (0x34, 19.0),
    ] {
        m.put_f32(0x9100 + at, value)
            .put_f32(0x9080 + at, value + 100.0);
    }
    m.put_f32(0x8000, 1.0)
        .put_f32(0x8010, 0.5)
        .put_f32(0x8020, -1.0)
        .put_f32(0x8024, -2.0);
    m.put_u32(ENTITY + 0x2B4, 10).put_f32(ENTITY + 0x2C0, 4.0);
    m
}

fn with(m: &mut Sparse, flags_33c: u8, flags_2d0: u8) -> [f32; 4] {
    m.put_u8(ENTITY + 0x33C, flags_33c)
        .put_u8(ENTITY + 0x2D0, flags_2d0);
    fade(m, &FADES, RECORDS, ENTITY).unwrap()
}

#[test]
fn the_first_getter_takes_its_arm_by_the_entitys_flags() {
    let mut m = scene(0x11, 0x12);
    // No flag: the first constant times the distance; the step; 1.0.
    assert_eq!(with(&mut m, 0, 0), [20.0, 20.5, -2.0, 1.0]);
    assert_eq!(with(&mut m, 0, 2), [20.0, 20.5, -1.0, 1.0]);
    // Bit 1 alone: 17 * 3; the factor's 13.
    assert_eq!(with(&mut m, 0x02, 0), [510.0, 510.5, -2.0, 13.0]);
    // Bit 1 beside bit 3 or 4 leaves the first number; bit 4 brings 11.
    assert_eq!(with(&mut m, 0x0A, 0), [20.0, 20.5, -2.0, 13.0]);
    assert_eq!(with(&mut m, 0x12, 0), [20.0, 20.5, -2.0, 143.0]);
    // Bit 2: 19 * 5; the factor's 17 * 3. Bit 1 wins for the factor.
    assert_eq!(with(&mut m, 0x04, 0), [950.0, 950.5, -2.0, 51.0]);
    assert_eq!(with(&mut m, 0x14, 0), [950.0, 950.5, -2.0, 561.0]);
    assert_eq!(with(&mut m, 0x06, 0), [510.0, 510.5, -2.0, 13.0]);
}

#[test]
fn the_second_getter_takes_the_entitys_own_number() {
    let mut m = scene(0x21, 0x22);
    assert_eq!(with(&mut m, 0, 0), [56.0, 140.0, 0.0, 0.0]);
    m.put_u8(ENTITY + 0x2FC, 1);
    assert_eq!(with(&mut m, 0, 0), [8.0, 20.0, 0.0, 0.0]);
    // The slot asked first is the class's own, whichever the getter.
    let mut mixed = scene(0x21, 0x12);
    assert_eq!(with(&mut mixed, 0, 0), [8.0, 20.0, 0.0, 0.0]);
}

#[test]
fn the_kind_picks_the_copy_and_another_getter_has_no_answer() {
    let m = scene(0x11, 0x12);
    let first = |kind| fade(&m, &FADES, kind, ENTITY).unwrap()[0];
    assert_eq!([0, GAME, 0x18].map(first), [1020.0; 3]);
    assert_eq!([2, RECORDS, 0x20, 0x21].map(first), [20.0; 4]);
    assert_eq!(fade(&scene(0x31, 0x12), &FADES, RECORDS, ENTITY), None);
    assert_eq!(fade(&scene(0x11, 0x32), &FADES, RECORDS, ENTITY), None);
}

#[test]
fn a_helper_answers_for_the_walk_threads_kind_and_notes_what_it_cannot() {
    let with = Fake {
        fade_of: Some([1.0, 2.0, 3.0, 0.0]),
        ..Fake::default()
    };
    let helper = Elsewhere::new(&with, RECORDS);
    assert_eq!(
        (helper.fade(ENTITY), helper.unanswered(true)),
        ([1.0, 2.0, 3.0, 4.0], 0)
    );
    let without = Fake::default();
    let helper = Elsewhere::new(&without, RECORDS);
    assert_eq!(
        (helper.fade(ENTITY), helper.unanswered(true)),
        ([0.0; 4], unanswered::FADE)
    );
}
