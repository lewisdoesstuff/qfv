use super::*;
use crate::enginehook_cpu::rt_gather::core::entry::tests::Fake;
use crate::enginehook_cpu::rt_gather::core::mem::Sparse;

const B: u64 = 0xB_0000;
const PICTURE: u64 = 0xB_8000;

fn record() -> Sparse {
    let mut m = Sparse::default();
    m.put_u32(B + 0x8C, 7)
        .put_v4(B + 0x40, [1.0, 2.0, 3.0, 9.0])
        .put_f32(B + 0x50, 2.0)
        .put_u8(B + 0x25, 2)
        .put_u16(B + 0x28, 0x33);
    m
}

fn st() -> Strands {
    Strands {
        merged: true,
        body: B,
        width: 0.0,
    }
}

#[test]
fn a_body_without_a_picture_id_is_nothing_and_without_a_record_has_square_sides() {
    let (mut m, mut t) = (record(), Fake::default());
    let b = body(&m, &t, &st()).unwrap();
    assert_eq!(
        (b.sides, b.size, b.turn, b.own_frame, b.number),
        ([1.0, 1.0], 2.0, 2, false, 0x33)
    );
    t.body_picture = PICTURE;
    m.put_u32(PICTURE + 0x38, 256 << 16 | 64);
    assert_eq!(body(&m, &t, &st()).unwrap().sides, [0.25, 1.0]);
    m.put_u32(PICTURE + 0x38, 64 << 16 | 256);
    assert_eq!(body(&m, &t, &st()).unwrap().sides, [1.0, 0.25]);
    m.put_u32(B + 0x8C, u32::MAX);
    assert_eq!(body(&m, &t, &st()), None);
}

/// Rows along the axes with lengths 2, 4 and 8, placed at (10, 20, 30).
const PLAIN: [V4; 4] = [
    [2.0, 0.0, 0.0, 5.0],
    [0.0, 4.0, 0.0, 6.0],
    [0.0, 0.0, 8.0, 7.0],
    [10.0, 20.0, 30.0, 1.0],
];

fn close(a: [f32; 3], b: [f32; 3]) -> bool {
    a.iter()
        .zip(b)
        .all(|(x, y)| (x - y).abs() <= 1.0e-3 * y.abs().max(1.0))
}

#[test]
fn the_frame_has_unit_rows_and_carries_the_point() {
    let f = frame(PLAIN, [1.0, 2.0, 3.0, 99.0]);
    let diagonal = [f[0][0], f[1][1], f[2][2]];
    assert!(close(diagonal, [1.0; 3]), "{f:?}");
    assert_eq!((f[0][1], f[0][3], f[1][0], f[2][3]), (0.0, 0.0, 0.0, 0.0));
    // The point through the rows: 2*1 + 10, 4*2 + 20, 8*3 + 30.
    assert_eq!(f[3], [12.0, 28.0, 54.0, 1.0]);
}

#[test]
fn the_three_scales_follow_the_bodys_long_axis() {
    let b = |turn| Body {
        record: 0,
        place: [0.0; 4],
        size: 2.0,
        turn,
        own_frame: true,
        number: 0,
        sides: [1.0, 0.5],
    };
    // Sizes 3 and 5: first = 3 * 2 * 1 = 6, second = 5 * 2 * 0.5 = 5.
    let diagonal = |turn| {
        let r = rows_apart(&b(turn), PLAIN, (3.0, 5.0));
        [r[0][0], r[1][1], r[2][2]]
    };
    assert!(close(diagonal(0), [5.0, 6.0, 6.0]));
    assert!(close(diagonal(1), [6.0, 5.0, 6.0]));
    assert!(close(diagonal(2), [6.0, 6.0, 5.0]));
    let r = rows_apart(&b(2), PLAIN, (3.0, 5.0));
    assert_eq!(
        r[3],
        [10.0, 20.0, 30.0, 1.0],
        "the body's place is the origin here"
    );
    assert_eq!((r[0][1], r[1][0], r[2][3]), (0.0, 0.0, 0.0));
    // With a frame of its own and axis-aligned rows the body's own
    // instance has the same rows.
    assert_eq!(rows_within(&b(2), PLAIN, (3.0, 5.0)), r);
}

#[test]
fn a_body_whose_long_axis_is_the_second_is_turned_a_quarter() {
    let t = quarter_turn();
    assert!(
        t[0][0].abs() < 1.0e-6 && t[1][1].abs() < 1.0e-6 && t[0][0].to_bits() == t[1][1].to_bits()
    );
    assert!(
        (t[0][1] - 1.0).abs() < 1.0e-6 && (t[1][0] + 1.0).abs() < 1.0e-6,
        "{t:?}"
    );
    assert_eq!((t[0][2], t[1][2], t[2]), (0.0, 0.0, [0.0, 0.0, 1.0]));
    // The first two scales change places, one with its sign turned.
    let b = |turn| Body {
        record: 0,
        place: [0.0; 4],
        size: 2.0,
        turn,
        own_frame: true,
        number: 0,
        sides: [1.0, 0.5],
    };
    let (plain, turned) = (
        rows_within(&b(0), PLAIN, (3.0, 5.0)),
        rows_within(&b(1), PLAIN, (3.0, 5.0)),
    );
    assert_ne!(plain, turned);
    assert_eq!(
        turned[2],
        rows_within(
            &Body {
                turn: 1,
                own_frame: true,
                ..b(2)
            },
            PLAIN,
            (3.0, 5.0)
        )[2]
    );
    assert_eq!(turned[3], rows_apart(&b(1), PLAIN, (3.0, 5.0))[3]);
}

#[test]
fn inside_the_reach_a_body_without_a_frame_asks_the_title() {
    let (t, w) = (Fake::default(), World::test());
    let b = Body {
        record: 0,
        place: [1.0, 2.0, 3.0, 9.0],
        size: 2.0,
        turn: 2,
        own_frame: false,
        number: 0x33,
        sides: [1.0, 0.5],
    };
    let plain = PLAIN.map(|r| X::from(r).bytes());
    let got = rows(&t, &w, &b, plain, (3.0, 5.0), true).map(|r| X::from_bytes(r).get());
    assert_eq!(
        got,
        [
            PLAIN[3],
            w.body_axis,
            b.place,
            [2.0 + 1.0 + 0.5 + 3.0 + 5.0, 2.0, 51.0, 0.0]
        ]
    );
    let apart = rows(&t, &w, &b, plain, (3.0, 5.0), false).map(|r| X::from_bytes(r).get());
    assert_eq!(apart, rows_apart(&b, PLAIN, (3.0, 5.0)));
}
