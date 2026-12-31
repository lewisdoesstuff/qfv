use super::*;
use crate::enginehook_cpu::rt_gather::core::entry::tests::{E, Fake, MODEL, S, general, scene};
use crate::enginehook_cpu::rt_gather::core::mem::Sparse;
use crate::enginehook_cpu::rt_gather::core::place::place;

pub(crate) const LIST: u64 = 0x5_0000;
pub(crate) const PIECES: u64 = 0x8_0000;

/// Gives level 0 of the model `n` pieces, each with `masks` at 34h.
pub(crate) fn with_pieces(m: &mut Sparse, n: u16, masks: u8) {
    m.put_u64(LIST, PIECES).put_u16(LIST + 8, n);
    for j in 0..u64::from(n) {
        let p = PIECES + 0x1000 + 0x100 * j;
        m.put_u64(PIECES + 8 * j, p)
            .put_u8(p + 0x34, masks)
            .put_u16(p + 0x36, 3);
    }
}

fn run(m: &Sparse, t: &Fake) -> Prep {
    let e = general(m, t);
    let w = World::test();
    prep(m, t, &w, S, &e, &place(m, t, &w, &e), false).expect("an entity with something to do")
}

#[test]
fn the_height_gives_key_tag_and_half() {
    let mut t = Fake::default();
    t.matrix[3] = [0.0, 0.0, 2.6, 0.0];
    let mut m = scene(5, 0);
    with_pieces(&mut m, 2, 0);
    let p = run(&m, &t);
    assert_eq!((p.count, p.pieces), (2, LIST));
    assert_eq!(p.v5b4, 10, "2.6 * 4 toward zero");
    let h = mix32(10);
    assert_eq!((p.v518, p.tag), (h >> 7, h as u8 & 0x7F));
    assert_eq!(p.half, 0x4133, "2.6 as a half float, toward zero");
    assert_eq!((p.v5a8, p.v67c, p.touch), (u32::MAX, 0, None));
}

#[test]
fn a_live_table_gives_its_id_and_a_touch() {
    const R: u64 = 0x9_0000;
    let t = Fake::default();
    let mut m = scene(4, 0);
    with_pieces(&mut m, 1, 0);
    m.put_u64(E + 0x320, R)
        .put_u32(R + 0x1C, 1)
        .put_u64(R + 0x20, R + 0x100);
    m.put_u64(R + 0x100, R + 0x200)
        .put_u32(R + 0x200, 0x1234_5678);
    let p = run(&m, &t);
    assert_eq!((p.v5a8, p.v67c), (0x34_5678, 2));
    assert_eq!(
        p.touch,
        Some(Touch {
            table: R + 0x100,
            second_form: false
        })
    );
    m.put_u32(R + 0x200, u32::MAX);
    assert_eq!(run(&m, &t).touch, None, "a table without an id is not live");
}

#[test]
fn kinds_18_and_19_use_their_own_fields_unless_the_scene_tags() {
    let t = Fake::default();
    let mut m = scene(0x12, 0);
    with_pieces(&mut m, 1, 0);
    m.put_u64(E + 0x1E0, 0xAAAA).put_u16(E + 0x11C, 1);
    let p = run(&m, &t);
    assert_eq!((p.v530, p.v530_asked), (0xAAAA, false));
    m.put_u8(S + 0xE9, 1);
    let p = run(&m, &t);
    assert_eq!(
        (p.v530, p.v530_asked, p.tagged, p.tag_row),
        (0xAAAA, false, true, true)
    );
}

#[test]
fn the_record_is_left_to_the_commit_when_the_entity_can_have_one() {
    let t = Fake::default();
    let mut m = scene(5, 0);
    with_pieces(&mut m, 1, 0);
    m.put_u16(E + 0x11C, 0xFFFF);
    assert!(!run(&m, &t).v530_asked);
    m.put_u8(E + 0x127, 0x10);
    assert!(run(&m, &t).v530_asked);
}

#[test]
fn the_shape_follows_the_switch() {
    let mut t = Fake {
        shape: 0x111,
        shape_other: 0x222,
        ..Fake::default()
    };
    let mut m = scene(5, 0);
    with_pieces(&mut m, 1, 0);
    assert_eq!(run(&m, &t).shape, 0x222);
    t.shape_switch = true;
    assert_eq!(run(&m, &t).shape, 0x111);
    t.shape = 0;
    assert_eq!(run(&m, &t).shape, 0x222);
}

#[test]
fn the_models_tests_need_the_entitys_bits_and_the_scenes_bytes() {
    let t = Fake {
        model_test_a: true,
        model_test_b: 9,
        ..Fake::default()
    };
    let mut m = scene(5, 0);
    with_pieces(&mut m, 1, 0);
    let v528 = m.u64(MODEL + 0x10);
    m.put_u16(v528 + 0x18, 2)
        .put_u8(S + 0x311, 1)
        .put_u8(S + 0x40F, 1)
        .put_u8(S + 0x11A, 1);
    m.put_u64(
        crate::enginehook_cpu::rt_gather::core::entry::tests::L + 8,
        1 << 0x11,
    );
    let p = run(&m, &t);
    assert_eq!(
        (p.v5e4, p.v5e0),
        (false, 0),
        "the entity's own bits are clear"
    );
    m.put_u8(E + 0x127, 0x80).put_u8(E + 0x126, 8);
    let p = run(&m, &t);
    assert_eq!((p.v5e4, p.v5e0), (true, 9));
    m.put_u8(S + 0x11A, 0);
    assert!(
        !run(&m, &t).v5e4,
        "the record's bits miss the scene's second mask"
    );
}

#[test]
fn pieces_of_lower_levels_are_counted_from_the_attached_records_level() {
    const A: u64 = 0xA_0000;
    let t = Fake::default();
    let mut m = scene(5, 2);
    for (level, n) in [(0u64, 3u16), (1, 2), (2, 1)] {
        let list = LIST + 0x100 * level;
        let ptrs = PIECES + 0x100 * level;
        m.put_u64(list, ptrs).put_u16(list + 8, n);
        for j in 0..u64::from(n) {
            let p = PIECES + 0x1000 * (level + 1) + 0x100 * j;
            m.put_u64(ptrs + 8 * j, p).put_u8(p + 0x34, 0x20);
        }
    }
    m.put_u64(E + 0x110, A)
        .put_u64(A + 0x18, A + 0x100)
        .put_u64(A + 0x100, 1 << 0x36);
    assert_eq!(
        run(&m, &t).counted,
        2,
        "level 1 only: the record starts there"
    );
    m.put_u64(A + 0x100, 0);
    assert_eq!(run(&m, &t).counted, 5);
}
