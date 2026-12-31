use super::*;
use crate::enginehook_cpu::rt_gather::core::entry::ent;
use crate::enginehook_cpu::rt_gather::core::entry::tests::{E, Fake, L, S, general, scene};
use crate::enginehook_cpu::rt_gather::core::head::Tangent;
use crate::enginehook_cpu::rt_gather::core::mem::Sparse;

fn floats(b: [u8; 16]) -> [f32; 4] {
    X::from_bytes(b).get()
}

/// A packed place: three floats and the two cell numbers.
fn packed(x: f32, y: f32, z: f32, cells: [i16; 2]) -> [f32; 4] {
    let last = u32::from(cells[0] as u16) | u32::from(cells[1] as u16) << 16;
    [x, y, z, f32::from_bits(last)]
}

fn head() -> Head {
    let mut m = Sparse::default();
    m.put_u8(S, 0);
    let mut h =
        crate::enginehook_cpu::rt_gather::core::head::head(&m, &Fake::default(), &World::test(), S);
    (h.v500, h.v238, h.v578) = (1.0, 2.0, 3.0);
    (h.x12, h.x10, h.x8) = (4.0, 5.0, 6.0);
    (h.v57c, h.x6, h.x9) = (7.0, 8.0, 9.0);
    h
}

#[test]
fn the_thresholds_follow_the_entitys_two_flags() {
    let t = Fake::default();
    let h = head();
    let mut m = scene(5, 0);
    let plain = reach(&m, &t, &h, S, &general(&m, &t));
    assert_eq!(
        plain,
        Reach {
            v5c0: 6.0,
            v660: 5.0,
            v5ac: 4.0,
            v5b0: 4.0
        }
    );
    m.put_u8(E + ent::FLAGS_125, 0x80);
    let high = reach(&m, &t, &h, S, &general(&m, &t));
    assert_eq!(
        high,
        Reach {
            v5c0: 3.0,
            v660: 2.0,
            v5ac: 1.0,
            v5b0: 1.0
        }
    );
    m.put_u8(E + ent::FLAGS_129, 0x40);
    let flagged = reach(&m, &t, &h, S, &general(&m, &t));
    assert_eq!(
        flagged,
        Reach {
            v5c0: 9.0,
            v660: 8.0,
            v5ac: 7.0,
            v5b0: 7.0
        }
    );
}

#[test]
fn a_child_scene_can_only_lower_the_last_threshold() {
    const CHILD: u64 = 0x7_0000;
    let t = Fake::default();
    let h = head();
    let mut m = scene(5, 0);
    m.put_u8(E + ent::FLAGS_125, 0x80)
        .put_u64(S + 0xE0, CHILD)
        .put_f32(CHILD + 0x2B0 + 0x24, 20.0);
    let e = general(&m, &t);
    assert_eq!(
        reach(&m, &t, &h, S, &e).v5b0,
        1.0,
        "the record does not ask for the child"
    );
    m.put_u64(L + 8, 0x8000);
    let e = general(&m, &t);
    let a = t.tan(RADIANS * 20.0);
    let r = reach(&m, &t, &h, S, &e);
    assert_eq!((r.v5ac, r.v5b0), (1.0, a * a));
}

#[test]
fn the_bounds_place_is_brought_to_the_cameras_cell() {
    let mut t = Fake::default();
    let mut w = World::test();
    w.camera_cell = X::from(packed(50.0, 60.0, 0.0, [1, 1])).bytes();
    t.bounds = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 2.0],
        packed(100.0, 200.0, 5.0, [2, -1]),
    ];
    let m = scene(5, 0);
    let p = place(&m, &t, &w, &general(&m, &t));
    let v198 = floats(p.v198);
    assert_eq!(v198[..3], [50.0, 140.0 - 8192.0 + 4096.0, 5.0]);
    assert_eq!(
        v198[3].to_bits(),
        0xFFFF_0001,
        "one cell east, one cell south"
    );
    assert_eq!(floats(p.v248)[..3], [50.0 + 4096.0, 140.0 - 8192.0, 5.0]);
    // The scale of each lane: one plus the fourth lane of row 1, of row 1,
    // of row 2, of row 1.
    assert_eq!(floats(p.v5d8), [2.0, 0.0, 0.0, 0.0]);
    assert_eq!(floats(p.v678), [0.0, 2.0, 0.0, 2.0]);
    assert_eq!(floats(p.v258), [0.0, 0.0, 3.0, 4.0]);
}

#[test]
fn strands_get_the_images_identity_and_no_place() {
    let t = Fake::default();
    let m = scene(6, 0);
    let e = general(&m, &t);
    assert!(e.strands);
    let p = place(&m, &t, &World::test(), &e);
    assert_eq!(floats(p.v5d8), [1.0, 0.0, 0.0, 0.0]);
    assert_eq!(floats(p.v678), [0.0, 1.0, 0.0, 0.0]);
    assert_eq!(p.v258[..8], 0i64.to_le_bytes());
    assert_eq!(p.v258[8..], 0x3F80_0000i64.to_le_bytes());
    assert_eq!(p.v248, [0; 16]);
}

#[test]
fn a_built_kind_uses_the_frame_it_keeps() {
    let t = Fake::default();
    let mut m = scene(4, 0);
    let at = E + 0x150;
    m.put_u8(E + 0x1A0, 1)
        .put_v4(at, [2.0, 0.0, 0.0, 0.0])
        .put_v4(at + 0x10, [0.0, 2.0, 0.0, 0.5])
        .put_v4(at + 0x20, [0.0, 0.0, 2.0, 1.0])
        .put_v4(at + 0x30, packed(10.0, 20.0, 30.0, [1, 0]));
    let e = general(&m, &t);
    assert!(e.built);
    let p = place(&m, &t, &World::test(), &e);
    // Scales: 1.5 from row 1 for lanes 0, 1 and 3, 2.0 from row 2 for lane 2.
    assert_eq!(floats(p.v5d8), [3.0, 0.0, 0.0, 0.0]);
    assert_eq!(floats(p.v678), [0.0, 3.0, 0.0, 0.75]);
    assert_eq!(floats(p.v258), [0.0, 0.0, 4.0, 1.5]);
    // One cell out, brought back by the image's "back" value, then out again.
    assert_eq!(floats(p.v248)[..3], [10.0 + 4096.0, 20.0, 30.0]);
}

#[test]
fn near_needs_the_scenes_switch_the_reach_and_the_entitys_bits() {
    let mut m = Sparse::default();
    m.put_u8(E + 0x138, 5)
        .put_u8(E + 0x125, 0x80)
        .put_u8(E + 0x12C, 1);
    assert!(near_test(&m, E, 0, 2.0, 5.0, 1, 3.0));
    assert!(!near_test(&m, E, 0, 2.0, 5.0, 0, 3.0), "switched off");
    assert!(!near_test(&m, E, 0, 2.0, 5.5, 1, 3.0), "out of reach");
    assert!(!near_test(&m, E, 0, 2.0, f32::NAN, 1, 3.0), "no distance");
    assert!(
        !near_test(&m, E, 2, 2.0, 5.0, 1, 3.0),
        "the record's low bits"
    );
    for kind in [2u8, 12, 14, 26] {
        m.put_u8(E + 0x138, kind);
        assert!(!near_test(&m, E, 0, 2.0, 5.0, 1, 3.0), "kind {kind}");
    }
    m.put_u8(E + 0x138, 6);
    assert!(
        near_test(&m, E, 0, 2.0, 99.0, 1, 3.0),
        "strands are near at any distance"
    );
    m.put_u8(E + 0x12C, 0);
    assert!(!near_test(&m, E, 0, 2.0, 5.0, 1, 3.0));
}

#[test]
fn the_child_scene_is_asked_when_the_record_says_so() {
    const CHILD: u64 = 0x7_0000;
    let t = Fake::default();
    let mut m = scene(5, 0);
    m.put_u8(E + ent::FLAGS_125, 0x80)
        .put_u8(E + 0x12C, 1)
        .put_u64(S + 0xE0, CHILD);
    m.put_u8(CHILD + 0x2B0 + 0x44, 1)
        .put_f32(CHILD + 0x2B0 + 0x48, 1000.0);
    assert!(!near(&m, S, &general(&m, &t)).0);
    m.put_u64(L + 8, 0x8000);
    let e = general(&m, &t);
    assert_eq!(near(&m, S, &e), (true, e.distance2.sqrt()));
}
