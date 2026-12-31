use super::*;
use crate::enginehook_cpu::rt_gather::core::entry::tests::{E, Fake, L, general, scene};
use crate::enginehook_cpu::rt_gather::core::mem::Sparse;

pub(crate) const SPOTS: u64 = 0xD_0000;
const RECORD: u64 = 0xE_0000;
const MODELS: u64 = 0xE_1000;

/// A kind 9 entity that stands in `count` places, `first` of them for the
/// first list.
pub(crate) fn standing(count: u32, first: u32) -> Sparse {
    let mut m = scene(9, 0);
    m.put_u64(E + 0x150, SPOTS)
        .put_u32(E + 0x160, first)
        .put_u32(E + 0x164, count);
    for i in 0..u64::from(count) {
        let b = SPOTS + 0x80 * i;
        for k in 0..12u64 {
            m.put_f32(b + 4 * k, (100 * i + k) as f32);
        }
        m.put_u32(b + 0x64, 0);
    }
    m
}

#[test]
fn an_entity_that_stands_nowhere_is_nothing() {
    let t = Fake::default();
    let mut m = scene(9, 0);
    assert_eq!(second_list(&m, &t, &general(&m, &t)), None);
    m.put_u32(E + 0x164, 2);
    assert_eq!(
        second_list(&m, &t, &general(&m, &t)),
        None,
        "a count without places"
    );
    m.put_u64(E + 0x150, SPOTS);
    assert_eq!(second_list(&m, &t, &general(&m, &t)), Some(0));
}

#[test]
fn the_second_list_is_the_second_models_at_the_level_or_at_level_0() {
    let t = Fake {
        kind9_record: RECORD,
        ..Fake::default()
    };
    let mut m = standing(3, 1);
    m.put_u64(L + 8, 2 << 3);
    m.put_u8(E + 0x168, 2)
        .put_u16(RECORD + 0xD8, 2)
        .put_u64(RECORD + 0x18, MODELS);
    let model = MODELS + 2 * 0x110;
    m.put_u64(model + 0x50, 0xAAA0);
    assert_eq!(
        second_list(&m, &t, &general(&m, &t)),
        Some(0xAAA0),
        "level 2 is empty: level 0"
    );
    m.put_u64(model + 0x50 + 16, 0xAAA2);
    assert_eq!(second_list(&m, &t, &general(&m, &t)), Some(0xAAA2));
    m.put_u16(RECORD + 0xD8, 0xFFFF);
    assert_eq!(second_list(&m, &t, &general(&m, &t)), Some(0));
    m.put_u16(RECORD + 0xD8, 2).put_u32(E + 0x160, 3);
    assert_eq!(
        second_list(&m, &t, &general(&m, &t)),
        Some(0),
        "every place is of the first list"
    );
    m.put_u32(E + 0x160, 1).put_u8(E + 0x168, 0);
    assert_eq!(
        second_list(&m, &t, &general(&m, &t)),
        Some(0),
        "the flag is clear"
    );
}

#[test]
fn a_place_gives_three_rows_and_its_place_from_the_camera() {
    let t = Fake::default();
    let m = standing(2, 1);
    let mut out = Vec::new();
    spots(&m, &World::test(), &general(&m, &t), &mut out);
    assert_eq!(out.len(), 2);
    assert_eq!(
        (out[0].index, out[0].second, out[1].index, out[1].second),
        (0, false, 1, true)
    );
    let f = |b: [u8; 16]| X::from_bytes(b).get();
    assert_eq!(f(out[1].rows[0]), [100.0, 101.0, 102.0, 100.0]);
    assert_eq!(f(out[1].rows[1]), [104.0, 105.0, 106.0, 104.0]);
    assert_eq!(f(out[1].rows[2]), [108.0, 109.0, 110.0, 108.0]);
    assert_eq!(f(out[1].rows[3])[..3], [103.0, 107.0, 111.0]);
}

#[test]
fn the_mask_is_the_records_or_40h() {
    assert_eq!(spot_mask(0), 0x40);
    assert_eq!(spot_mask(0x25 << 6 | 7), 0x25);
}
