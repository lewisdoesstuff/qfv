use super::*;
use crate::enginehook_cpu::rt_gather::core::entry::tests::{E, Fake, S, general, scene};
use crate::enginehook_cpu::rt_gather::core::mem::Sparse;

const BODY: u64 = 0xF_0000;

fn head() -> Head {
    let mut h = crate::enginehook_cpu::rt_gather::core::head::head(
        &Sparse::default(),
        &Fake::default(),
        &World::test(),
        S,
    );
    (h.x13, h.v4e8, h.v4ec) = (1000.0, 10.0, 0.5);
    h
}

fn reach(v660: f32) -> Reach {
    Reach {
        v5c0: 0.1,
        v660,
        v5ac: 0.0,
        v5b0: 0.0,
    }
}

/// Live strands with a body whose box is 100 away from the test camera
/// along x, width 2, size 20.
fn live() -> Sparse {
    let mut m = scene(6, 0);
    m.put_u8(E + 0x2A8, 2)
        .put_u64(E + 0x220, BODY)
        .put_u16(BODY + 0x98, 1)
        .put_u64(BODY + 0x90, 0x1234);
    m.put_v4(BODY + 0xA0, [110.0, -1.0, -1.0, 0.0])
        .put_v4(BODY + 0xB0, [120.0, 1.0, 1.0, 0.0]);
    m.put_f32(E + 0x25C, 2.0)
        .put_f32(E + 0x32C, 10.0)
        .put_f32(E + 0x330, 4.0);
    m.put_u64(E + 0x320, 0xBBBB);
    m
}

fn run(m: &Sparse, v660: f32) -> Option<Strands> {
    let t = Fake::default();
    strands(m, &World::test(), &head(), &reach(v660), S, &general(m, &t))
}

#[test]
fn the_distance_to_a_box_is_zero_inside_and_close_to_the_true_one_outside() {
    let d = box_distance(
        [10.0, 0.0, 0.0, 99.0],
        [110.0, -1.0, -1.0, 5.0],
        [120.0, 1.0, 1.0, 7.0],
    );
    assert!((d - 100.0).abs() < 1.0e-3, "{d}");
    assert_eq!(
        box_distance(
            [115.0, 0.0, 0.0, 0.0],
            [110.0, -1.0, -1.0, 0.0],
            [120.0, 1.0, 1.0, 0.0]
        ),
        0.0
    );
    let corner = box_distance(
        [0.0, 0.0, 0.0, 0.0],
        [3.0, 4.0, 12.0, 0.0],
        [5.0, 6.0, 14.0, 0.0],
    );
    assert!((corner - 13.0).abs() < 1.0e-4, "{corner}");
}

#[test]
fn strands_need_to_be_live_and_to_have_a_list() {
    let mut m = live();
    assert!(run(&m, 0.0).is_some());
    m.put_u8(E + 0x2A8, 0);
    assert_eq!(run(&m, 0.0), None);
    let mut m = live();
    m.put_u16(BODY + 0x98, 0);
    assert_eq!(run(&m, 0.0), None);
    m.put_u16(BODY + 0x98, 1).put_u64(BODY + 0x90, 0);
    assert_eq!(run(&m, 0.0), None);
    // With its own list the body's is not asked.
    m.put_u8(E + 0x33D, 0x10).put_u64(E + 0x298, 0x77);
    assert_eq!(
        run(&m, 5.0),
        Some(Strands {
            merged: false,
            body: 0,
            width: 2.0
        })
    );
}

#[test]
fn without_a_positive_angle_nothing_is_measured() {
    let m = live();
    assert_eq!(
        run(&m, 0.0),
        Some(Strands {
            merged: false,
            body: 0,
            width: 0.0
        })
    );
}

#[test]
fn far_or_small_strands_are_left_out() {
    let m = live();
    // 100 away, threshold 0.1: 10 against size 10 * 2 = 20.
    assert_eq!(
        run(&m, 5.0),
        Some(Strands {
            merged: false,
            body: 0,
            width: 2.0
        })
    );
    let mut small = live();
    small.put_f32(E + 0x32C, 4.0);
    assert_eq!(run(&small, 5.0), None, "10 against 4 * 2");
    let t = Fake::default();
    let mut h = head();
    h.x13 = 50.0;
    assert_eq!(
        strands(&m, &World::test(), &h, &reach(5.0), S, &general(&m, &t)),
        None,
        "past the scene's reach"
    );
}

#[test]
fn a_scene_that_merges_takes_the_body_when_the_strands_are_small_enough() {
    let mut m = live();
    m.put_u8(S + 0x40A, 1)
        .put_u8(E + 0x2D0, 8)
        .put_u8(E + 0x33C, 0x40);
    assert_eq!(
        run(&m, 5.0),
        Some(Strands {
            merged: true,
            body: 0xBBBB,
            width: 2.0
        }),
        "the entity's own bit"
    );
    m.put_u8(E + 0x33C, 0);
    assert_eq!(
        run(&m, 5.0).map(|s| s.merged),
        Some(false),
        "the entity does not allow it"
    );
    // Without the bit: only when 100 * 0.5 = 50 is more than the size 20.
    let t = Fake::default();
    m.put_u8(E + 0x2D0, 0)
        .put_u8(E + 0x33C, 0x40)
        .put_u8(E + 0x125, 0x80);
    let e = general(&m, &t);
    let w = World::test();
    assert_eq!(
        strands(&m, &w, &head(), &reach(5.0), S, &e).map(|s| s.merged),
        Some(true)
    );
    let mut near = head();
    near.v4ec = 0.1;
    assert_eq!(
        strands(&m, &w, &near, &reach(5.0), S, &e).map(|s| s.merged),
        Some(false)
    );
    near.v4e8 = 30.0;
    assert_eq!(
        strands(&m, &w, &near, &reach(5.0), S, &e).map(|s| s.merged),
        Some(true),
        "a wide angle always merges"
    );
}
