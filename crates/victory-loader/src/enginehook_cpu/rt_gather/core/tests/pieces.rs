use super::*;
use crate::enginehook_cpu::rt_gather::core::entry::tests::{E, Fake, L, S, general, scene};
use crate::enginehook_cpu::rt_gather::core::mem::Sparse;
use crate::enginehook_cpu::rt_gather::core::place::place;
use crate::enginehook_cpu::rt_gather::core::prep::prep;
use crate::enginehook_cpu::rt_gather::core::prep::tests::{PIECES, with_pieces};

fn floats(b: [u8; 16]) -> [f32; 4] {
    X::from_bytes(b).get()
}

fn look(
    m: &Sparse,
    t: &Fake,
) -> (
    crate::enginehook_cpu::rt_gather::core::entry::Entry,
    Prep,
    Vec<Piece>,
) {
    let e = general(m, t);
    let w = World::test();
    let pl = place(m, t, &w, &e);
    let pr = prep(m, t, &w, S, &e, &pl, false).unwrap();
    let mut out = Vec::new();
    pieces(m, &w, S, &e, &pl, &pr, false, &mut out);
    (e, pr, out)
}

fn identity() -> Fake {
    let mut t = Fake::default();
    t.bounds = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [5.0, 6.0, 7.0, 0.0],
    ];
    t
}

#[test]
fn a_piece_outside_the_scenes_mask_is_left_out_but_counted() {
    const A: u64 = 0xA_0000;
    let t = identity();
    let mut m = scene(5, 0);
    with_pieces(&mut m, 3, 0x21);
    m.put_u8(PIECES + 0x1000 + 0x34, 0x20);
    m.put_u32(S + 0xF0, 0x100)
        .put_u32(S + 0xF4, 1)
        .put_u32(S + 0xF8, 1);
    m.put_u64(E + 0x110, A).put_u64(A + 0x18, A + 0x100);
    let (_, _, out) = look(&m, &t);
    assert_eq!(out.len(), 2);
    assert_eq!((out[0].counted, out[1].counted), (1, 2));
    assert!(out[0].counts);
    assert_eq!(out[0].v318, 2);
    let c = out[0].calls[0].unwrap();
    assert_eq!((c.which, c.a3, c.a5, c.a6), (0, 0x60, 0, true));
    assert_eq!(out[0].calls[1..], [None, None]);
}

#[test]
fn the_three_calls_follow_the_scenes_switches() {
    let t = Fake {
        model_test_b: 9,
        ..identity()
    };
    let mut m = scene(1, 3);
    m.put_u8(
        E + crate::enginehook_cpu::rt_gather::core::entry::ent::FLAGS_B16,
        8,
    );
    m.put_u64(
        crate::enginehook_cpu::rt_gather::core::entry::tests::MODEL + 0x50 + 0x18,
        crate::enginehook_cpu::rt_gather::core::prep::tests::LIST,
    );
    with_pieces(&mut m, 1, 1);
    m.put_u32(S + 0xF0, 0x100)
        .put_u32(S + 0xFC, 1)
        .put_u32(S + 0x100, 1);
    let (e, _, out) = look(&m, &t);
    assert!(e.kind1);
    assert_eq!(out[0].calls[0], None, "the first needs both of its dwords");
    assert_eq!(
        out[0].calls[1], None,
        "the second needs the scene's byte or the model's answer"
    );
    assert_eq!(
        out[0].calls[2],
        Some(Call::new(2, 0x80, Fourth::Zero, 0, false))
    );
    m.put_u8(S + 0x310, 1);
    let (_, _, out) = look(&m, &t);
    assert_eq!(
        out[0].calls[1],
        Some(Call::new(1, 0x80, Fourth::Zero, 0, false))
    );
}

#[test]
fn a_shape_row_turns_the_entitys_rows() {
    const SHAPE: u64 = 0xB_0000;
    let t = Fake {
        shape_other: SHAPE,
        ..identity()
    };
    let mut m = scene(5, 0);
    with_pieces(&mut m, 2, 1);
    m.put_u32(S + 0xF0, 0x100);
    m.put_u8(PIECES + 0x1000 + 0x33, 1)
        .put_u8(PIECES + 0x1100 + 0x33, 2);
    m.put_u64(SHAPE, SHAPE + 0x100).put_u32(SHAPE + 8, 2);
    let b = SHAPE + 0x100 + 0x30;
    for (k, v) in [
        2.0f32, 0.0, 0.0, 10.0, 0.0, 3.0, 0.0, 20.0, 0.0, 0.0, 4.0, 30.0,
    ]
    .into_iter()
    .enumerate()
    {
        m.put_f32(b + 4 * k as u64, v);
    }
    let (_, _, out) = look(&m, &t);
    assert_eq!(floats(out[0].rows[0]), [2.0, 0.0, 0.0, 0.0]);
    assert_eq!(floats(out[0].rows[1]), [0.0, 3.0, 0.0, 0.0]);
    assert_eq!(floats(out[0].rows[2]), [0.0, 0.0, 4.0, 0.0]);
    assert_eq!(floats(out[0].rows[3])[..3], [15.0, 26.0, 37.0]);
    assert_eq!(
        floats(out[1].rows[3])[..3],
        [5.0, 6.0, 7.0],
        "no row for this piece: the entity's own"
    );
}

#[test]
fn the_geometry_arguments_follow_the_closure() {
    let t = identity();
    let mut m = scene(4, 0);
    with_pieces(&mut m, 1, 1);
    m.put_u32(S + 0xF0, 0x100)
        .put_u32(S + 0xF4, 1)
        .put_u32(S + 0xF8, 1);
    m.put_u64(L + 8, 1 << 56 | 5 << 58 | 1 << 56)
        .put_u32(L + 0x14, 0xABCD)
        .put_u8(E + 0x12A, 2);
    let (e, pr, out) = look(&m, &t);
    let g = geometry(&m, &e, &pr, &out[0], &out[0].calls[0].unwrap(), 0);
    assert_eq!(
        g.flags,
        0x42 << 16,
        "a built kind owns its geometry; the record's bit 56 is flag 2"
    );
    assert_eq!((g.bit56, g.a20, g.a21, g.a18), (1, 5, 0xABCD, 1));
    assert_eq!((g.attached, g.counted, g.v318, g.which), (0, 0, 2, 0));
    m.put_u8(E + 0x125, 4);
    let (e, pr, out) = look(&m, &t);
    assert_eq!(
        geometry(&m, &e, &pr, &out[0], &out[0].calls[0].unwrap(), 0).flags,
        0x43 << 16
    );
}

#[test]
fn the_instance_arguments_follow_the_closure() {
    let t = identity();
    let mut m = scene(5, 0);
    with_pieces(&mut m, 1, 1);
    m.put_u32(S + 0xF0, 0x100)
        .put_u32(S + 0xF4, 1)
        .put_u32(S + 0xF8, 1);
    let p = PIECES + 0x1000;
    m.put_u8(p + 0x30, 1);
    let (e, _, out) = look(&m, &t);
    let i = instance(&m, S, &e, &out[0], &out[0].calls[0].unwrap());
    assert_eq!(
        i,
        Instance {
            mask: 0x60,
            a6: 0,
            a8: Fourth::Zero,
            a10: 1,
            a11: 0
        }
    );
    assert_eq!(instance_mask(0x40, i.mask), 0x10);
    assert_eq!(instance_mask(0, i.mask), 0x60);
    m.put_u8(p + 0x35, 1);
    m.put_u64(L + 8, 0x25 << 6 | 2 << 56)
        .put_f32(S + 0x2B0 + 0x124, 1.5);
    let (e, _, out) = look(&m, &t);
    let i = instance(&m, S, &e, &out[0], &out[0].calls[0].unwrap());
    assert_eq!(
        (i.mask, i.a10, i.a11),
        (0x25, 0, 1),
        "radius 2.0 against the limit 1.5"
    );
}
