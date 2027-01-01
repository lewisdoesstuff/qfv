use super::*;
use crate::enginehook_cpu::rt_gather::core::entry::ent;
use crate::enginehook_cpu::rt_gather::core::entry::tests::{E, Fake, MODEL, S};
use crate::enginehook_cpu::rt_gather::core::mem::Sparse;
use crate::enginehook_cpu::rt_gather::core::tail::Site;
use crate::enginehook_cpu::rt_gather::core::walk::look_all;

const E0: u64 = 0x40_0000;
const P0: u64 = 0x8_1000;
const G: u64 = 0x50_0000;

/// Three records: an ordinary entity, a kind a function of the title
/// does, an ordinary entity. Two pieces each; the scene asks for the first and the third call.
fn scene() -> Sparse {
    let mut m = Sparse::default();
    m.put_u32(S + 0xAC, 3).put_u64(S + 0xB0, 0x30_0000);
    m.put_u32(S + 0xF0, 0x100)
        .put_u32(S + 0xF4, 1)
        .put_u32(S + 0xF8, 1)
        .put_u32(S + 0x100, 1);
    for (i, kind) in [5u8, 0x19, 5].into_iter().enumerate() {
        let (record, e) = (0x30_0000 + 0x18 * i as u64, E0 + 0x1000 * i as u64);
        m.put_u64(record, e)
            .put_u32(e + ent::FRAME, 77)
            .put_u64(e + ent::MODEL, MODEL)
            .put_u8(e + ent::KIND, kind);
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

fn looks(m: &Sparse, t: &Fake) -> Looks {
    let mut looks = Looks::default();
    look_all(m, t, &World::test(), S, 16, &mut looks, |_, _, _| {});
    looks
}

/// The call the title would make if it agreed with the look.
fn theirs(
    m: &Sparse,
    looks: &Looks,
    at: usize,
    piece: usize,
    which: usize,
) -> (SeenGeometry, SeenInstance) {
    let Look::Entity(seen) = &looks.entities[at].1 else {
        panic!("not an entity")
    };
    let p = looks.pieces_of(seen)[piece];
    let call = p.calls[which].unwrap();
    let i = instance(m, S, &seen.entry, &p, &call);
    (
        SeenGeometry {
            entity: seen.entry.entity,
            piece: p.piece,
            args: geometry(m, &seen.entry, &seen.prep, &p, &call, 0),
        },
        SeenInstance {
            record: seen.entry.record,
            geometry: G,
            rows: p.rows,
            a6: i.a6,
            mask: instance_mask(m.u32(G), i.mask),
            a8: 0,
            a9: 0,
            a10: i.a10,
            a11: i.a11,
            a12: 0,
            a13: 0,
        },
    )
}

#[test]
fn a_walk_that_agrees_has_no_difference() {
    let (m, t, w) = (scene(), Fake::default(), World::test());
    let looks = looks(&m, &t);
    let mut check = Check::new(&looks, S, &w);
    for at in [0, 2] {
        if at == 2 {
            // The second record is of a kind one of the title's functions does.
            let Look::Given(g) = looks.entities[1].1 else {
                panic!("{:?}", looks.entities[1].1)
            };
            check.given(
                &m,
                Unported::Kind25,
                &SeenCall {
                    record: g.record,
                    a3: 0,
                    a4: 0,
                    a5: 0,
                    a6: 0,
                    a7: 0,
                    a8: 0,
                },
            );
        }
        for piece in 0..2 {
            for which in [0, 2] {
                let (g, i) = theirs(&m, &looks, at, piece, which);
                check.geometry(&m, &g);
                check.instance(&m, &i);
            }
        }
    }
    let tally = check.finish(&m);
    assert_eq!(
        (
            tally.general,
            tally.nothing,
            tally.given[arm(Unported::Kind25)],
            tally.same_given[arm(Unported::Kind25)]
        ),
        (2, 0, 1, 1)
    );
    assert_eq!(
        (
            tally.same_geometry,
            tally.same_instance,
            tally.total_different
        ),
        (8, 8, 0)
    );
}

#[test]
fn a_closure_call_for_a_record_the_title_function_does_is_a_difference() {
    let (m, t, w) = (scene(), Fake::default(), World::test());
    let looks = looks(&m, &t);
    let mut check = Check::new(&looks, S, &w);
    let (mut g, i) = theirs(&m, &looks, 0, 0, 0);
    g.entity = E0 + 0x1000;
    check.geometry(&m, &g);
    check.instance(&m, &i);
    let what: Vec<_> = check.tally.first.iter().map(|d| d.what).collect();
    assert_eq!(what, ["call-title-only", "instance-title-only"]);
    // The title's function is not called either, or for another arm.
    let Look::Given(g) = looks.entities[1].1 else {
        panic!("{:?}", looks.entities[1].1)
    };
    let mut check = Check::new(&looks, S, &w);
    check.given(
        &m,
        Unported::Kind8,
        &SeenCall {
            record: g.record,
            a3: 0,
            a4: 0,
            a5: 0,
            a6: 0,
            a7: 0,
            a8: 0,
        },
    );
    let tally = check.finish(&m);
    assert!(
        tally.first.iter().any(|d| d.what == "given-title-only")
            && tally.first.iter().any(|d| d.what == "given-ours-only")
    );
}

#[test]
fn a_simple_models_call_is_held_to_the_grid_at_the_call() {
    use crate::enginehook_cpu::rt_gather::core::entry::Given;
    let (mut m, w) = (Sparse::default(), World::test());
    let (record, entity, table) = (0xE_0000u64, 0xE_8000u64, 0xE_9000u64);
    m.put_u64(record, entity)
        .put_u64(S + 0xD0, table)
        .put_f32(table + 8 * 2, 1.0);
    let g = Given {
        arm: Unported::SimpleModel,
        record,
        asked: 1,
        flags: 0,
        entity,
        cell: 2,
        radius: 3.0f32.to_bits(),
        a6: 1,
        a7: 1,
        high_125: true,
    };
    let looks = Looks {
        entities: vec![(entity, Look::Given(g))],
        ..Looks::default()
    };
    let call = SeenCall {
        record,
        a3: 0,
        a4: 1,
        a5: 0,
        a6: 1,
        a7: 1,
        a8: 0,
    };
    let mut check = Check::new(&looks, S, &w);
    check.given(&m, Unported::SimpleModel, &call);
    let tally = check.finish(&m);
    assert_eq!(
        (
            tally.same_given[arm(Unported::SimpleModel)],
            tally.total_different
        ),
        (1, 0),
        "larger than its cell holds"
    );
    // The cell holds a larger one: the title does not call, and a call is
    // a difference.
    m.put_f32(table + 8 * 2, 4.0);
    let tally = Check::new(&looks, S, &w).finish(&m);
    assert_eq!((tally.simple_passed, tally.total_different), (1, 0));
    let mut check = Check::new(&looks, S, &w);
    check.given(&m, Unported::SimpleModel, &call);
    assert_eq!(check.tally.first[0].what, "given-not-due");
    // With the record's bit 15 it calls with the last argument set.
    let asks = Looks {
        entities: vec![(entity, Look::Given(Given { flags: 0x8000, ..g }))],
        ..Looks::default()
    };
    let mut check = Check::new(&asks, S, &w);
    check.given(&m, Unported::SimpleModel, &SeenCall { a8: 1, ..call });
    assert_eq!(
        (
            check.tally.same_given[arm(Unported::SimpleModel)],
            check.tally.total_different
        ),
        (1, 0)
    );
}

#[test]
fn the_composite_functions_level_follows_the_scenes_count_at_the_call() {
    use crate::enginehook_cpu::rt_gather::core::entry::{Given, composite_level};
    let mut m = Sparse::default();
    let g = Given {
        arm: Unported::Composite,
        record: 0,
        asked: 1,
        flags: 0x8000,
        entity: 0,
        cell: u32::MAX,
        radius: 0,
        a6: 0,
        a7: 0,
        high_125: false,
    };
    m.put_u32(S + 0x110, 4).put_u32(S + 0x330, 4);
    assert_eq!(composite_level(&m, S, &g), 2, "the scene is at its limit");
    assert_eq!(
        composite_level(&m, S, &Given { asked: 5, ..g }),
        5,
        "from 3 up the asked level"
    );
    m.put_u32(S + 0x330, 5);
    assert_eq!(composite_level(&m, S, &g), 1);
    m.put_u64(S + 0xE0, 0x9_0000)
        .put_u32(0x9_0000 + 0x110, 7)
        .put_u32(0x9_0000 + 0x330, 7);
    assert_eq!(
        composite_level(&m, S, &g),
        2,
        "a record with bit 15 goes by the child scene"
    );
    assert_eq!(composite_level(&m, S, &Given { flags: 0, ..g }), 1);
}

#[test]
fn a_different_value_is_named_with_both_sides() {
    let (m, t, w) = (scene(), Fake::default(), World::test());
    let looks = looks(&m, &t);
    let mut check = Check::new(&looks, S, &w);
    let (mut g, mut i) = theirs(&m, &looks, 0, 0, 0);
    g.args.flags ^= 1 << 16;
    i.rows[3][0] ^= 1;
    i.mask = 0x11;
    check.geometry(&m, &g);
    check.instance(&m, &i);
    let what: Vec<_> = check
        .tally
        .first
        .iter()
        .map(|d| (d.what, d.ours, d.theirs))
        .collect();
    assert_eq!(what[0], ("geometry-flags", 0, 1 << 16));
    assert_eq!(what[1], ("instance-mask", 0x60, 0x11));
    assert_eq!(what[2].0, "instance-row3-low");
    assert_eq!(
        (
            check.tally.same_geometry,
            check.tally.same_instance,
            check.tally.different[5]
        ),
        (0, 0, 3)
    );
}

#[test]
fn a_call_of_the_titles_alone_and_a_missing_one_are_differences() {
    let (m, t, w) = (scene(), Fake::default(), World::test());
    let looks = looks(&m, &t);
    let mut check = Check::new(&looks, S, &w);
    let (mut g, _) = theirs(&m, &looks, 0, 0, 0);
    g.args.which = 1;
    check.geometry(&m, &g);
    assert_eq!(check.tally.first[0].what, "call-title-only");
    g.entity = 0x1234;
    check.geometry(&m, &g);
    assert_eq!(
        (check.tally.first[1].what, check.tally.first[1].kind),
        ("call-title-only", 0xFF)
    );
    let tally = check.finish(&m);
    assert_eq!(
        tally.total_different,
        2 + 8 + 1,
        "and the eight calls nobody made, and the title's function not called"
    );
}

#[test]
fn a_height_is_read_from_the_titles_table_and_a_full_table_cuts_the_call() {
    const A: u64 = 0xA_0000;
    let t = Fake {
        model_test_a: true,
        ..Fake::default()
    };
    let w = World::test();
    let mut m = scene();
    let v528 = m.u64(MODEL + 0x10);
    m.put_u16(v528 + 0x18, 1)
        .put_u8(S + 0x311, 1)
        .put_u8(S + 0x11A, 1);
    for i in 0..3 {
        let e = E0 + 0x1000 * i;
        m.put_u8(e + 0x127, 0x80)
            .put_u64(0x30_0000 + 0x18 * i + 8, 1 << 0x11);
        m.put_u64(e + 0x110, A)
            .put_u64(A + 0x18, A + 0x100)
            .put_u16(e + 0x11C, 0xFFFF);
    }
    for j in 0..2 {
        m.put_u8(P0 + 0x100 * j + 0x34, 0x21);
    }
    let looks = looks(&m, &t);
    // The table knows height 0 as entry 9.
    crate::enginehook_cpu::rt_gather::core::heights::tests::put(&mut m, w.heights, 0, 0, 9);
    let mut check = Check::new(&looks, S, &w);
    let (g, mut i) = theirs(&m, &looks, 0, 0, 2);
    i.a8 = 9;
    i.a6 = 4;
    let (g0, i0) = theirs(&m, &looks, 0, 0, 0);
    check.geometry(&m, &g0);
    check.instance(&m, &i0);
    check.geometry(&m, &g);
    check.instance(&m, &i);
    assert_eq!(
        (
            check.tally.same_geometry,
            check.tally.same_instance,
            check.tally.total_different
        ),
        (2, 2, 0)
    );

    // A full table without the height: the third call of each piece is cut
    // and the count the next piece hands on is one less.
    m.put_u32(w.heights, 0).put_u16(w.heights_count, 0x1D);
    let mut check = Check::new(&looks, S, &w);
    check.geometry(&m, &g0);
    let (mut g1, _) = theirs(&m, &looks, 0, 1, 0);
    assert_eq!(g1.args.counted, 1);
    g1.args.counted = 0;
    check.geometry(&m, &g1);
    assert_eq!(
        (
            check.tally.cut,
            check.tally.same_geometry,
            check.tally.total_different
        ),
        (1, 2, 0)
    );
}

/// A kind 9 entity in three places (one of the first list), one piece.
fn kind9_scene() -> Sparse {
    let mut m = crate::enginehook_cpu::rt_gather::core::kind9::tests::standing(3, 1);
    m.put_u32(S + 0xAC, 1).put_u64(
        S + 0xB0,
        crate::enginehook_cpu::rt_gather::core::entry::tests::L,
    );
    m.put_u32(S + 0xF0, 0x100)
        .put_u32(S + 0xF4, 1)
        .put_u32(S + 0xF8, 1);
    m.put_u64(MODEL + 0x50, 0x5_0000)
        .put_u64(0x5_0000, 0x8_0000)
        .put_u16(0x5_0000 + 8, 1);
    m.put_u64(0x8_0000, P0).put_u8(P0 + 0x34, 1);
    m
}

fn spot_call(looks: &Looks, index: usize) -> SeenInstance {
    let Look::Entity(seen) = &looks.entities[0].1 else {
        panic!("not an entity")
    };
    let spot = looks.spots_of(seen)[index];
    SeenInstance {
        record: seen.entry.record,
        geometry: G,
        rows: spot.rows,
        a6: 0,
        mask: 0x40,
        a8: spot.index,
        a9: 0,
        a10: 0,
        a11: 0,
        a12: 0,
        a13: 0,
    }
}

#[test]
fn kind_nine_gets_an_instance_for_each_place_of_the_pieces_list() {
    let (m, t, w) = (kind9_scene(), Fake::default(), World::test());
    let looks = looks(&m, &t);
    let (g, _) = theirs(&m, &looks, 0, 0, 0);
    let mut check = Check::new(&looks, S, &w);
    check.geometry(&m, &g);
    check.geometry_answer(&m, G);
    check.spot(&m, &spot_call(&looks, 0));
    let tally = check.finish(&m);
    assert_eq!(
        (tally.same_geometry, tally.same_spot, tally.total_different),
        (1, 1, 0),
        "the other two places are of the second list"
    );

    // Without a geometry the title adds nothing, and nothing is expected.
    let mut check = Check::new(&looks, S, &w);
    check.geometry(&m, &g);
    check.geometry_answer(&m, 0);
    assert_eq!(check.finish(&m).total_different, 0);

    // A place the title leaves out, one it adds alone, a changed row.
    let mut check = Check::new(&looks, S, &w);
    check.geometry(&m, &g);
    check.geometry_answer(&m, G);
    let mut wrong = spot_call(&looks, 0);
    wrong.rows[0][0] ^= 1;
    check.spot(&m, &wrong);
    check.spot(&m, &spot_call(&looks, 1));
    let what: Vec<_> = check.tally.first.iter().map(|d| d.what).collect();
    assert_eq!(what, ["spot-row0-low", "spot-title-only"]);
    let mut check = Check::new(&looks, S, &w);
    check.geometry(&m, &g);
    check.geometry_answer(&m, G);
    assert_eq!(check.finish(&m).first[0].what, "spot-ours-only");
}

/// Strands with a list of their own (three strands), one piece.
pub(crate) fn strands_scene() -> Sparse {
    let mut m = crate::enginehook_cpu::rt_gather::core::tail::tests::three();
    m.put_u32(S + 0xAC, 1)
        .put_u64(
            S + 0xB0,
            crate::enginehook_cpu::rt_gather::core::entry::tests::L,
        )
        .put_f32(S + 0x394, 1000.0);
    m.put_u32(S + 0xF0, 0x100)
        .put_u32(S + 0xF4, 1)
        .put_u32(S + 0xF8, 1);
    m.put_u64(MODEL + 0x50, 0x5_0000)
        .put_u64(0x5_0000, 0x8_0000)
        .put_u16(0x5_0000 + 8, 1);
    m.put_u64(0x8_0000, P0).put_u8(P0 + 0x34, 1);
    m
}

fn strand_call(looks: &Looks, index: usize) -> SeenInstance {
    let Look::Entity(seen) = &looks.entities[0].1 else {
        panic!("not an entity")
    };
    let s = looks.strands_of(seen)[index];
    let (m, w) = (strands_scene(), World::test());
    let [r0, r1, r2] = crate::enginehook_cpu::rt_gather::core::tail::rows_now(&m, &s);
    let rows = [
        r0,
        r1,
        r2,
        crate::enginehook_cpu::rt_gather::core::tail::place_now(&m, &w, &s),
    ];
    SeenInstance {
        record: seen.entry.record,
        geometry: G,
        rows,
        a6: 0,
        mask: s.mask,
        a8: s.index,
        a9: s.a9,
        a10: 0,
        a11: s.a11,
        a12: 0,
        a13: 0,
    }
}

#[test]
fn strands_get_an_instance_for_each_strand_after_the_piece() {
    let (m, t, w) = (strands_scene(), Fake::default(), World::test());
    let looks = looks(&m, &t);
    let (g, _) = theirs(&m, &looks, 0, 0, 0);
    let mut check = Check::new(&looks, S, &w);
    check.geometry(&m, &g);
    check.geometry_answer(&m, G);
    for i in 0..3 {
        check.strand(&m, &strand_call(&looks, i));
    }
    let tally = check.finish(&m);
    assert_eq!(
        (
            tally.same_geometry,
            tally.same_strand,
            tally.total_different
        ),
        (1, 3, 0)
    );

    // Without a geometry nothing follows.
    let mut check = Check::new(&looks, S, &w);
    check.geometry(&m, &g);
    check.geometry_answer(&m, 0);
    assert_eq!(check.finish(&m).total_different, 0);

    // One the title passes over, a changed argument, one left at the end.
    let mut check = Check::new(&looks, S, &w);
    check.geometry(&m, &g);
    check.geometry_answer(&m, G);
    let mut wrong = strand_call(&looks, 1);
    wrong.a9 ^= 1;
    check.strand(&m, &wrong);
    check.strand(&m, &strand_call(&looks, 0));
    let tally = check.finish(&m);
    let what: Vec<_> = tally.first.iter().map(|d| d.what).collect();
    assert_eq!(
        what,
        [
            "strand-ours-only",
            "strand-a9",
            "strand-title-only",
            "strand-ours-only"
        ]
    );

    // The record's rows turn after the look: the same when the title read
    // what the record holds at its call, a difference when it did not.
    let mut later = strands_scene();
    later.put_f32(
        crate::enginehook_cpu::rt_gather::core::tail::tests::LIST,
        77.0,
    );
    let mut theirs_now = strand_call(&looks, 0);
    theirs_now.rows[0][..4].copy_from_slice(&77.0f32.to_le_bytes());
    let mut check = Check::new(&looks, S, &w);
    check.geometry(&m, &g);
    check.geometry_answer(&m, G);
    check.strand(&later, &theirs_now);
    assert_eq!(
        (check.tally.same_strand, check.tally.total_different),
        (1, 0)
    );

    // The place moves too: the same when the title's place is the
    // record's at its call less the camera, a difference when it is not.
    let mut moved = strands_scene();
    let x = moved.f32(crate::enginehook_cpu::rt_gather::core::tail::tests::LIST + 0x0C) + 0.5;
    moved.put_f32(
        crate::enginehook_cpu::rt_gather::core::tail::tests::LIST + 0x0C,
        x,
    );
    let mut theirs_moved = strand_call(&looks, 0);
    theirs_moved.rows[0][12..].copy_from_slice(&x.to_le_bytes());
    theirs_moved.rows[3][..4].copy_from_slice(&(x - w.camera[0]).to_le_bytes());
    let mut check = Check::new(&looks, S, &w);
    check.geometry(&m, &g);
    check.geometry_answer(&m, G);
    check.strand(&moved, &theirs_moved);
    assert_eq!(
        (check.tally.same_strand, check.tally.total_different),
        (1, 0)
    );
    theirs_moved.rows[3][0] ^= 1;
    let mut check = Check::new(&looks, S, &w);
    check.geometry(&m, &g);
    check.geometry_answer(&m, G);
    check.strand(&moved, &theirs_moved);
    assert_eq!(
        (check.tally.same_strand, check.finish(&moved).first[0].what),
        (0, "strand-row3-low")
    );
    let mut check = Check::new(&looks, S, &w);
    check.geometry(&m, &g);
    check.geometry_answer(&m, G);
    check.strand(&m, &theirs_now);
    assert_eq!(check.tally.first[0].what, "strand-row0-low");

    // With no geometry call before it, the title's instance stands alone.
    let mut check = Check::new(&looks, S, &w);
    check.strand(&m, &strand_call(&looks, 0));
    assert_eq!(check.finish(&m).first[0].what, "strand-title-only");
}

/// Strands taken as a merged body: the body's list holds three strands,
/// the first two inside the body's reach, the third outside. One piece.
pub(crate) fn body_scene() -> Sparse {
    const RECORD: u64 = 0xF_0000;
    const MERGED: u64 = 0xF_1000;
    let mut m = crate::enginehook_cpu::rt_gather::core::tail::tests::three();
    let e = crate::enginehook_cpu::rt_gather::core::entry::tests::E;
    m.put_u8(e + 0x33D, 0)
        .put_u64(e + 0x220, RECORD)
        .put_u16(RECORD + 0x98, 1)
        .put_u64(
            RECORD + 0x90,
            crate::enginehook_cpu::rt_gather::core::tail::tests::LIST,
        );
    m.put_v4(RECORD + 0xA0, [110.0, -1.0, -1.0, 0.0])
        .put_v4(RECORD + 0xB0, [120.0, 1.0, 1.0, 0.0]);
    m.put_f32(e + 0x32C, 10.0)
        .put_u8(e + 0x2D0, 8)
        .put_u8(e + 0x33C, 0x40)
        .put_u64(e + 0x320, MERGED);
    m.put_u32(MERGED + 0x8C, 7)
        .put_f32(MERGED + 0x50, 2.0)
        .put_f32(MERGED + 0x58, 50.0)
        .put_u8(MERGED + 0x25, 2);
    m.put_u32(S + 0xAC, 1).put_u64(
        S + 0xB0,
        crate::enginehook_cpu::rt_gather::core::entry::tests::L,
    );
    m.put_f32(S + 0x394, 1000.0)
        .put_f32(S + 0x2F0, 1000.0)
        .put_u32(S + 0x448, 0x57F)
        .put_f32(S + 0x2D8, 1.0);
    m.put_u8(S + 0x40A, 7).put_f32(S + 0x404, 10.0);
    m.put_u32(S + 0xF0, 0x100)
        .put_u32(S + 0xF4, 1)
        .put_u32(S + 0xF8, 1);
    m.put_u64(MODEL + 0x50, 0x5_0000)
        .put_u64(0x5_0000, 0x8_0000)
        .put_u16(0x5_0000 + 8, 1);
    m.put_u64(0x8_0000, P0).put_u8(P0 + 0x34, 1);
    m
}

fn body_call(looks: &Looks, index: usize) -> (bool, SeenInstance) {
    let Look::Entity(seen) = &looks.entities[0].1 else {
        panic!("not an entity")
    };
    let s = looks.strands_of(seen)[index];
    let within = s.site == Site::Within;
    let (a6, a13) = if within { (6, 1) } else { (4, 0) };
    let rows = crate::enginehook_cpu::rt_gather::core::tail::body_rows_now(
        &body_scene(),
        &Fake::default(),
        &World::test(),
        looks.body_of(seen).expect("a body"),
        &s,
    );
    (
        within,
        SeenInstance {
            record: seen.entry.record,
            geometry: G,
            rows,
            a6,
            mask: s.mask,
            a8: s.index,
            a9: s.a9,
            a10: 0,
            a11: 0,
            a12: 0,
            a13,
        },
    )
}

#[test]
fn a_merged_bodys_strands_get_the_bodys_geometry_inside_its_reach_and_the_entitys_outside() {
    let (m, t, w) = (body_scene(), Fake::default(), World::test());
    let looks = looks(&m, &t);
    let Look::Entity(seen) = &looks.entities[0].1 else {
        panic!("not an entity: {:?}", looks.entities[0].1)
    };
    assert!(seen.merged && looks.body_of(seen).is_some());
    let sites: Vec<_> = looks
        .strands_of(seen)
        .iter()
        .map(|s| (s.index, s.site, s.mask))
        .collect();
    assert_eq!(
        sites,
        [
            (0, Site::Within, 0x20),
            (1, Site::Within, 0x20),
            (2, Site::Within, 0x20),
            (2, Site::Apart, 0x40)
        ]
    );
    // The third is between the reach's two edges: it gets both.
    assert!(
        looks.pieces_of(seen).iter().all(|p| p.calls == [None; 3]),
        "a merged entity's pieces get no call"
    );

    let mut check = Check::new(&looks, S, &w);
    for i in 0..4 {
        let (within, call) = body_call(&looks, i);
        check.body(&m, &t, within, 0x1800, &call);
    }
    let tally = check.finish(&m);
    assert_eq!(
        (
            tally.same_body,
            tally.total_different,
            tally.rounds_without_geometry
        ),
        ([3, 1], 0, 0)
    );

    // The title has no geometry for the entity: the round is counted, the
    // strand is no difference. A strand of the body's own that is passed
    // over is one.
    let mut check = Check::new(&looks, S, &w);
    let (within, call) = body_call(&looks, 1);
    check.body(&m, &t, within, 0x1800, &call);
    let tally = check.finish(&m);
    assert_eq!(
        (tally.same_body, tally.rounds_without_geometry),
        ([1, 0], 1)
    );
    assert_eq!(
        tally
            .first
            .iter()
            .map(|d| (d.what, d.which))
            .collect::<Vec<_>>(),
        [("body-within-ours-only", 0), ("body-within-ours-only", 2)]
    );

    // No instance at all: the strands of the body's own are missed.
    let tally = Check::new(&looks, S, &w).finish(&m);
    assert_eq!(
        (tally.total_different, tally.rounds_without_geometry),
        (3, 1)
    );

    // The list of strands in bodies is full: the sixth argument is 5.
    let mut full = body_scene();
    full.put_u16(w.strand_count, 0x7FFF);
    let mut check = Check::new(&looks, S, &w);
    let (within, call) = body_call(&looks, 0);
    check.body(&full, &t, within, 0x1800, &call);
    assert_eq!(check.tally.first[0].what, "body-a6");

    // An instance for an entity the look does not have.
    let mut check = Check::new(&looks, S, &w);
    let mut stray = body_call(&looks, 0).1;
    stray.record = 0x5_0000;
    check.body(&m, &t, true, 0x1800, &stray);
    assert_eq!(check.tally.first[0].what, "body-within-title-only");
}

#[test]
fn the_scenes_own_instance_is_held_to_the_empty_slots_at_the_titles_call() {
    let (mut m, t, w) = (scene(), Fake::default(), World::test());
    let (record, counts) = (0xE_0000u64, 0xE_1000u64);
    m.put_u32(S + 0x10C, 2)
        .put_u64(S + 0x38, counts)
        .put_u32(counts, 4);
    m.put_u64(record + 8, 0xC000_0000_0000_0000 | ((0b10 << 17) + 0x38))
        .put_u64(record + 0x10, 0xFFFF_FFFF_FF00_0000);
    let looks = looks(&m, &t);
    let call = SeenInstance {
        record,
        geometry: w.scene_geometry,
        rows: [[0; 16]; 4],
        a6: 0,
        mask: 0x40,
        a8: 0,
        a9: 0,
        a10: 0,
        a11: 0,
        a12: 0,
        a13: 0,
    };
    let mut check = Check::new(&looks, S, &w);
    check.scene_instance(&m, &call);
    assert_eq!(
        (check.tally.same_scene, check.tally.total_different),
        (1, 0)
    );
    check.scene_instance(&m, &SeenInstance { mask: 0x60, ..call });
    assert_eq!(
        check.tally.first.last().map(|d| d.what),
        Some("scene-instance-mask")
    );
    m.put_u32(counts + 4, 1);
    check.scene_instance(&m, &call);
    assert_eq!(
        check.tally.first.last().map(|d| d.what),
        Some("scene-instance-title-only"),
        "no slot is empty"
    );
}

#[test]
fn an_entity_listed_twice_is_matched_record_by_record() {
    let (mut m, t, w) = (scene(), Fake::default(), World::test());
    // The second record is the first entity again.
    m.put_u64(0x30_0000 + 0x18, E0);
    let looks = looks(&m, &t);
    let mut check = Check::new(&looks, S, &w);
    for at in [0, 1, 2] {
        for piece in 0..2 {
            for which in [0, 2] {
                let (g, i) = theirs(&m, &looks, at, piece, which);
                check.geometry(&m, &g);
                check.instance(&m, &i);
            }
        }
    }
    let tally = check.finish(&m);
    assert_eq!(
        (
            tally.same_geometry,
            tally.same_instance,
            tally.total_different
        ),
        (12, 12, 0)
    );
    assert_eq!(tally.listed_again, 1);
}

#[test]
fn an_entity_with_parts_of_its_own_keeps_the_strands_its_first_pass_did_not_give_away() {
    let (mut m, t) = (strands_scene(), Fake::default());
    let levels = 0xD_C000;
    m.put_u16(E + 0x14, 0x8000)
        .put_u8(E + 0x33D, 0x14)
        .put_u8(S + 0x313, 1);
    m.put_u64(E + 0x350, levels)
        .put_u8(levels, 0xFF)
        .put_u8(levels + 1, 0)
        .put_u8(levels + 2, 0xFF);
    let looks = looks(&m, &t);
    let Look::Entity(seen) = &looks.entities[0].1 else {
        panic!("{:?}", looks.entities[0].1)
    };
    let numbers: Vec<u32> = looks.strands_of(seen).iter().map(|s| s.index).collect();
    assert_eq!((numbers, looks.parts_given), (vec![0, 2], 1));
    // The strand given away: the title's call for it, argument by argument.
    let ours = looks.part_calls[0];
    assert_eq!((ours.index, ours.level), (1, 0));
    let call = SeenCall {
        record: ours.record,
        a3: 0,
        a4: 0,
        a5: 1,
        a6: ours.a6,
        a7: ours.a7,
        a8: 0,
    };
    let w = World::test();
    let mut check = Check::new(&looks, S, &w);
    check.part(&m, &call);
    assert_eq!((check.tally.same_part, check.tally.total_different), (1, 0));
    check.part(&m, &call);
    assert_eq!(check.tally.first[0].what, "part-title-only");
    let mut check = Check::new(&looks, S, &w);
    check.part(&m, &SeenCall { a4: 2, ..call });
    assert_eq!(check.tally.first[0].what, "part-level");
    let missed = Check::new(&looks, S, &w).finish(&m);
    assert!(
        missed
            .first
            .iter()
            .any(|d| d.what == "part-ours-only" && d.which == 1)
    );
    assert_eq!(
        seen.entry.distance2,
        300.0 * 300.0,
        "the first pass leaves the last strand's distance"
    );
}

/// The strands scene with the entity near: the scene's switch, a reach
/// that takes the first strand only, the entity's two bits.
fn near_strands_scene() -> Sparse {
    let mut m = strands_scene();
    m.put_u8(S + 0x2F4, 1)
        .put_f32(S + 0x2F8, 150.0)
        .put_u8(E + ent::FLAGS_125, 0x80)
        .put_u8(E + 0x12C, 1);
    m
}

#[test]
fn the_near_function_is_asked_for_a_strand_and_may_take_it() {
    let (m, t, w) = (near_strands_scene(), Fake::default(), World::test());
    let looks = looks(&m, &t);
    let Look::Entity(seen) = &looks.entities[0].1 else {
        panic!("not an entity")
    };
    assert_eq!(
        looks
            .asks_of(seen)
            .iter()
            .map(|a| a.index)
            .collect::<Vec<_>>(),
        [0]
    );
    assert!(
        looks.near_calls.is_empty(),
        "an entity with strands is not asked for whole"
    );
    let strands = looks.strands_of(seen);
    assert_eq!(strands[0].index, 0);
    let (g, _) = theirs(&m, &looks, 0, 0, 0);
    let call = SeenNear {
        record: seen.entry.record,
        a3: 0,
        a4: seen.entry.level,
        a5: 0,
        a6: u32::MAX,
        out: Some(u32::MAX),
        a8: 0,
    };
    let instance = |i: usize| SeenInstance {
        a6: 4,
        ..strand_call(&looks, i)
    };
    let begin = || {
        let mut check = Check::new(&looks, S, &w);
        check.geometry(&m, &g);
        check.geometry_answer(&m, G);
        check
    };

    // Not taken: the strand's instance follows.
    let mut check = begin();
    check.near_strand(&m, &call);
    check.near_answer(&m, false);
    (0..strands.len()).for_each(|i| check.strand(&m, &instance(i)));
    let tally = check.finish(&m);
    assert_eq!(
        (tally.same_near, tally.near_strands, tally.total_different),
        ([0, 1], 0, 0),
        "{:?}",
        tally.first
    );

    // Taken: no instance of it, and the rest follow.
    let mut check = begin();
    check.near_strand(&m, &call);
    check.near_answer(&m, true);
    (1..strands.len()).for_each(|i| check.strand(&m, &instance(i)));
    let tally = check.finish(&m);
    assert_eq!(
        (tally.same_near, tally.near_strands, tally.total_different),
        ([0, 1], 1, 0),
        "{:?}",
        tally.first
    );

    // Not taken and no instance; not asked at all; asked with another level.
    let mut check = begin();
    check.near_strand(&m, &call);
    check.near_answer(&m, false);
    (1..strands.len()).for_each(|i| check.strand(&m, &instance(i)));
    assert_eq!(
        check
            .finish(&m)
            .first
            .iter()
            .map(|d| d.what)
            .collect::<Vec<_>>(),
        ["strand-ours-only"]
    );
    let mut check = begin();
    (0..strands.len()).for_each(|i| check.strand(&m, &instance(i)));
    assert_eq!(
        check
            .finish(&m)
            .first
            .iter()
            .map(|d| d.what)
            .collect::<Vec<_>>(),
        ["near-strand-ours-only"]
    );
    let mut check = begin();
    check.near_strand(
        &m,
        &SeenNear {
            a4: call.a4 + 1,
            ..call
        },
    );
    check.near_strand(&m, &SeenNear { a5: 2, ..call });
    assert_eq!(
        check.tally.first.iter().map(|d| d.what).collect::<Vec<_>>(),
        ["near-strand-level", "near-strand-title-only"]
    );

    // The walk's sixth argument: the title's word as it was before the
    // round's first call that moved it.
    let mut moved = near_strands_scene();
    moved.put_u16(w.build_word, 7);
    let mut check = begin();
    check.near_strand(&moved, &call);
    moved.put_u16(w.build_word, 8);
    check.near_answer(&moved, true);
    assert_eq!(check.strands.map(|c| c.first), Some(7));
}

#[test]
fn the_near_function_is_asked_for_a_whole_entity_and_may_take_it() {
    let (mut m, t, w) = (scene(), Fake::default(), World::test());
    m.put_u8(S + 0x2F4, 1)
        .put_f32(S + 0x2F8, 1.0e6)
        .put_u8(E0 + ent::FLAGS_125, 0x80)
        .put_u8(E0 + 0x12C, 1);
    let looks = looks(&m, &t);
    assert_eq!(looks.near_calls.len(), 1);
    let ours = looks.near_calls[0];
    assert_eq!(ours.record, 0x30_0000);
    let call = SeenNear {
        record: ours.record,
        a3: 0,
        a4: ours.level,
        a5: 0xFFFF,
        a6: u32::MAX,
        out: None,
        a8: 0,
    };

    // Taken: nothing more is expected of the record.
    let mut check = Check::new(&looks, S, &w);
    check.near_entity(&m, &call);
    check.near_answer(&m, true);
    let tally = check.finish(&m);
    assert_eq!(
        (tally.near_asked, tally.same_near, tally.near_taken),
        (1, [1, 0], 1)
    );
    assert!(
        tally.first.iter().all(|d| d.entity != E0),
        "{:?}",
        tally.first
    );

    // Not asked; asked for a record the look has not; asked with an index.
    let tally = Check::new(&looks, S, &w).finish(&m);
    assert!(
        tally
            .first
            .iter()
            .any(|d| d.what == "near-ours-only" && d.entity == E0)
    );
    let mut check = Check::new(&looks, S, &w);
    check.near_entity(
        &m,
        &SeenNear {
            record: 0x30_0000 + 0x30,
            ..call
        },
    );
    check.near_entity(&m, &SeenNear { a5: 3, ..call });
    assert_eq!(
        check.tally.first.iter().map(|d| d.what).collect::<Vec<_>>(),
        ["near-title-only", "near-index"]
    );
}

#[test]
fn the_last_function_is_held_to_the_scenes_switch_and_size() {
    let (mut m, t, w) = (scene(), Fake::default(), World::test());
    let looks = looks(&m, &t);
    let mut check = Check::new(&looks, S, &w);
    check.tail(&m);
    assert_eq!(
        check.tally.first.last().map(|d| d.what),
        Some("tail-title-only")
    );
    m.put_u8(S + 0x11C, 1).put_f32(S + 0x3C8, 2.0);
    let mut check = Check::new(&looks, S, &w);
    check.tail(&m);
    assert_eq!((check.tally.same_tail, check.tally.total_different), (1, 0));
    check.tail(&m);
    assert_eq!(
        check.tally.first.last().map(|d| d.what),
        Some("tail-title-only"),
        "a second call"
    );
    let tally = Check::new(&looks, S, &w).finish(&m);
    assert!(tally.first.iter().any(|d| d.what == "tail-ours-only"));
}

#[test]
fn the_titles_row_is_asked_for_a_tagged_kind_18_entity_and_may_refuse_it() {
    let (mut m, t, w) = (scene(), Fake::default(), World::test());
    m.put_u8(E0 + ent::KIND, 0x12)
        .put_u8(S + 0xE9, 1)
        .put_u64(E0 + 0x4C0, 0xBEEF)
        .put_u32(E0 + 0x768, 3);
    let looks = looks(&m, &t);
    // Refused: nothing more is expected of the record.
    let mut check = Check::new(&looks, S, &w);
    check.tagged(&m, E0, 0xBEEF, 3);
    check.tagged_answer(false);
    let tally = check.finish(&m);
    assert_eq!(tally.tagged, [1, 1, 1]);
    assert!(
        tally.first.iter().all(|d| d.entity != E0),
        "{:?}",
        tally.first
    );
    // Not asked at all, and asked with another count.
    let tally = Check::new(&looks, S, &w).finish(&m);
    assert!(
        tally
            .first
            .iter()
            .any(|d| d.what == "tagged-ours-only" && d.entity == E0)
    );
    let mut check = Check::new(&looks, S, &w);
    check.tagged(&m, E0, 0xBEEF, 4);
    check.tagged(&m, 0x1234, 0, 0);
    assert_eq!(
        check.tally.first.iter().map(|d| d.what).collect::<Vec<_>>(),
        ["tagged-count", "tagged-title-only"]
    );
}
