use super::*;
use crate::enginehook_cpu::rt_gather::core::entry::ent;
use crate::enginehook_cpu::rt_gather::core::entry::tests::{Fake, MODEL, S};
use crate::enginehook_cpu::rt_gather::core::mem::Sparse;
use crate::enginehook_cpu::rt_gather::core::walk::look_all;
use crate::enginehook_cpu::rt_gather::core::world::World;

const E0: u64 = 0x40_0000;
const P0: u64 = 0x8_1000;

/// Two ordinary entities with two pieces each.
fn scene() -> Sparse {
    let mut m = Sparse::default();
    m.put_u32(S + 0xAC, 2).put_u64(S + 0xB0, 0x30_0000);
    m.put_u32(S + 0xF0, 0x100)
        .put_u32(S + 0xF4, 1)
        .put_u32(S + 0xF8, 1);
    for i in 0..2u64 {
        let (record, e) = (0x30_0000 + 0x18 * i, E0 + 0x1000 * i);
        m.put_u64(record, e)
            .put_u32(e + ent::FRAME, 77)
            .put_u64(e + ent::MODEL, MODEL)
            .put_u8(e + ent::KIND, 5);
    }
    m.put_u64(MODEL + 0x10, 0x5555)
        .put_u64(MODEL + 0x50, 0x5_0000);
    m.put_u64(0x5_0000, 0x8_0000).put_u16(0x5_0000 + 8, 2);
    for j in 0..2 {
        m.put_u64(0x8_0000 + 8 * j, P0 + 0x100 * j)
            .put_u8(P0 + 0x100 * j + 0x34, 1);
    }
    m
}

fn looks(m: &Sparse) -> Looks {
    let mut looks = Looks::default();
    look_all(
        m,
        &Fake::default(),
        &World::test(),
        S,
        16,
        &mut looks,
        |_, _, _| {},
    );
    looks
}

fn names(found: &Again) -> Vec<&'static str> {
    found.changed.iter().map(|(name, _)| *name).collect()
}

#[test]
fn a_second_look_of_unchanged_records_is_equal() {
    let m = scene();
    let found = again(&looks(&m), &looks(&m));
    assert_eq!((found.records, found.equal), (2, 2));
    assert!(found.changed.is_empty() && found.first.is_empty());
}

#[test]
fn what_changed_between_the_looks_is_named_field_by_field() {
    let m = scene();
    let before = looks(&m);
    assert!(matches!(before.entities[1].1, Look::Entity(_)));

    // The second entity leaves the frame: another arm.
    let mut gone = scene();
    gone.put_u32(E0 + 0x1000 + ent::FRAME, 76);
    let found = again(&before, &looks(&gone));
    assert_eq!(
        (found.equal, names(&found)),
        (1, vec!["arm-entity-to-nothing"])
    );
    assert_eq!(found.first, [(E0 + 0x1000, 5, "arm-entity-to-nothing")]);

    // A piece's count of parts: both entities, which share the model.
    let mut piece = scene();
    piece.put_u16(P0 + 0x36, 9);
    let found = again(&before, &looks(&piece));
    assert_eq!(
        (found.equal, found.changed.clone()),
        (0, vec![("piece-parts", 2)])
    );

    // The model's field: the entry of both.
    let mut model = scene();
    model.put_u64(MODEL + 0x10, 0x6666);
    let found = again(&before, &looks(&model));
    assert_eq!(found.changed, [("entry-model-field-10", 2)]);

    // A record less: the lists themselves changed.
    let mut short = scene();
    short.put_u32(S + 0xAC, 1);
    let found = again(&before, &looks(&short));
    assert_eq!((found.lists_changed, found.records), (1, 0));
}

#[test]
fn a_strands_rows_that_turned_are_no_change_of_the_look() {
    // The look keeps no rows: the commit takes them at its own moment.
    let m = crate::enginehook_cpu::rt_gather::core::compare::tests::strands_scene();
    let before = looks(&m);
    let mut turned = crate::enginehook_cpu::rt_gather::core::compare::tests::strands_scene();
    turned.put_f32(
        crate::enginehook_cpu::rt_gather::core::tail::tests::LIST,
        77.0,
    );
    let found = again(&before, &looks(&turned));
    assert!(names(&found).is_empty());
}

#[test]
fn the_sums_keep_the_first_changed_records() {
    let m = scene();
    let before = looks(&m);
    let mut gone = scene();
    gone.put_u32(E0 + ent::FRAME, 76);
    let one = again(&before, &looks(&gone));
    let mut sum = Again::default();
    for _ in 0..KEPT + 3 {
        sum.add(one.clone());
    }
    assert_eq!(
        (sum.records, sum.changed.clone(), sum.first.len()),
        (
            2 * (KEPT as u32 + 3),
            vec![("arm-entity-to-nothing", KEPT as u32 + 3)],
            KEPT
        )
    );
}

#[test]
fn the_entitys_byte_129_is_named_bit_by_bit() {
    let m = scene();
    let mut turned = scene();
    turned.put_u8(E0 + 0x129, 0x41);
    let found = again(&looks(&m), &looks(&turned));
    assert_eq!(found.equal, 1);
    assert!(
        names(&found).starts_with(&["entry-byte-129-bit-01", "entry-byte-129-bit-40-used"]),
        "{:?}",
        names(&found)
    );
}

#[test]
fn the_entry_values_are_compared_by_their_bits() {
    let mut w = World::test();
    w.camera[3] = f32::NAN;
    let mut out = Vec::new();
    world(&w, &{ w }, &mut out);
    assert!(out.is_empty(), "no number is equal to itself: {out:?}");
    let mut moved = w;
    moved.camera[0] = 11.0;
    moved.frame = 78;
    world(&w, &moved, &mut out);
    assert_eq!(out, ["entry-value-frame", "entry-value-camera"]);
}
