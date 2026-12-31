use super::*;
use crate::enginehook_cpu::rt_gather::core::entry::tests::{E, Fake, L, S, general, scene};
use crate::enginehook_cpu::rt_gather::core::mem::Sparse;

pub(crate) const LIST: u64 = 0xD_0000;
const BITS: u64 = 0xD_8000;
const BODY: u64 = 0xD_9000;
const TABLE: u64 = 0xD_A000;

/// Live strands with a list of their own: three, 100, 200 and 300 away
/// from the test camera along x, each of size 8 (widest 4, width 2).
pub(crate) fn three() -> Sparse {
    let mut m = scene(6, 0);
    m.put_u8(E + 0x2A8, 2)
        .put_u8(E + 0x33D, 0x10)
        .put_u64(E + 0x298, LIST)
        .put_u32(E + 0x228, 3)
        .put_f32(E + 0x25C, 2.0);
    for i in 0..3u64 {
        let r = LIST + 0x40 * i;
        m.put_f32(r, 1.0 + i as f32)
            .put_f32(r + 0x0C, 110.0 + 100.0 * i as f32)
            .put_f32(r + 0x1C, 0.0)
            .put_f32(r + 0x2C, 0.0);
        m.put_f32(r + 0x30, 0.5).put_f32(r + 0x38, 0.25);
    }
    m
}

fn head() -> Head {
    let mut h = crate::enginehook_cpu::rt_gather::core::head::head(
        &Sparse::default(),
        &Fake::default(),
        &World::test(),
        S,
    );
    (h.x7, h.v4f0, h.v4fc) = (1.0e6, 1.0e6, 1.0e6);
    h
}

fn run_asks(
    m: &Sparse,
    t: &Fake,
    h: &Head,
    reach: &Reach,
    st: &Strands,
    near: bool,
) -> (Vec<Strand>, Vec<Ask>) {
    let (mut out, mut asks) = (Vec::new(), Vec::new());
    each(
        m,
        t,
        &World::test(),
        h,
        reach,
        S,
        &general(m, t),
        st,
        near,
        None,
        None,
        &mut out,
        &mut asks,
    );
    (out, asks)
}

fn run(m: &Sparse, t: &Fake, h: &Head, reach: &Reach, st: &Strands, near: bool) -> Vec<Strand> {
    run_asks(m, t, h, reach, st, near).0
}

const NO_REACH: Reach = Reach {
    v5c0: 0.0,
    v660: 0.0,
    v5ac: 0.0,
    v5b0: 0.0,
};
const APART: Strands = Strands {
    merged: false,
    body: 0,
    width: 0.0,
};

fn numbers(out: &[Strand]) -> Vec<u32> {
    out.iter().map(|s| s.index).collect()
}

#[test]
fn every_strand_that_is_not_hidden_gets_its_rows_and_the_records_bits() {
    let (mut m, t) = (three(), Fake::default());
    m.put_u64(L + 8, 5 << 17);
    let out = run(&m, &t, &head(), &NO_REACH, &APART, false);
    assert_eq!(numbers(&out), [0, 1, 2]);
    let s = &out[1];
    assert_eq!(
        (s.mask, s.a9, s.a11, s.cell, s.size),
        (0x60, 5, 0, u32::MAX, 8.0)
    );
    assert_eq!(rows_now(&m, s)[0], m.bytes::<16>(LIST + 0x40));

    m.put_u64(E + 0x2E0, BITS)
        .put_u32(E + 0x2EC, 2)
        .put_u32(BITS, 0b110);
    assert_eq!(
        numbers(&run(&m, &t, &head(), &NO_REACH, &APART, false)),
        [0, 2],
        "the set is two strands long"
    );
    m.put_u64(L + 8, 5 << 17 | 0x21 << 6);
    assert_eq!(
        run(&m, &t, &head(), &NO_REACH, &APART, false)[0].mask,
        0x21,
        "the record's own mask"
    );
}

#[test]
fn a_far_strand_needs_the_scenes_switch_and_passes_its_fade() {
    let (mut m, mut t, mut h) = (
        three(),
        Fake {
            fade: [1000.0, 2000.0, 0.0, 1.0],
            ..Fake::default()
        },
        head(),
    );
    h.x7 = 2.0e4;
    assert_eq!(
        numbers(&run(&m, &t, &h, &NO_REACH, &APART, false)),
        [0],
        "the others are far and the entity does not fade"
    );
    m.put_u8(E + 0x33C, 2);
    assert_eq!(
        numbers(&run(&m, &t, &h, &NO_REACH, &APART, false)),
        [0],
        "the scene's switch is off"
    );
    m.put_u8(S + 0xEA, 1)
        .put_u8(S + 0x118, 0x80)
        .put_u64(L + 8, 5 << 17 | 2 << 56);
    let out = run(&m, &t, &h, &NO_REACH, &APART, false);
    assert_eq!(numbers(&out), [0, 1, 2]);
    assert_eq!(
        (out[0].a9, out[2].a9),
        (5, 0x80),
        "near: the record's bits; far: the scene's mask"
    );
    assert_eq!(out[0].a11, 1, "big, and the record lets it be marked");
    h.v4fc = 5.0e3;
    assert_eq!(
        run(&m, &t, &h, &NO_REACH, &APART, false)[0].a9,
        5 | 0x80,
        "past the limit the scene's mask is added"
    );
    h.x7 = 1.0e6;
    // A fade that ends at 100: the strands 200 and 300 away are faded out.
    t.fade = [50.0, 100.0, 0.0, 1.0];
    assert_eq!(numbers(&run(&m, &t, &h, &NO_REACH, &APART, false)), [0]);
}

#[test]
fn a_merged_body_in_reach_sets_the_mask() {
    let (mut m, t) = (three(), Fake::default());
    m.put_f32(BODY + 0x58, 50.0).put_f32(S + 0x404, 50.0);
    let st = Strands {
        body: BODY,
        ..APART
    };
    // Reach 50 times the widest 4: 200. Strand 2 is beyond it.
    let out = run(&m, &t, &head(), &NO_REACH, &st, false);
    assert_eq!(
        (numbers(&out), out[0].mask, out[1].mask),
        (vec![0, 1], 0x40, 0x40)
    );
    m.put_u8(E + 0x2D0, 8);
    let out = run(&m, &t, &head(), &NO_REACH, &st, false);
    assert_eq!(
        out.iter().map(|s| (s.index, s.mask)).collect::<Vec<_>>(),
        [(0, 0x20), (1, 0x20), (2, 0x60)]
    );
    m.put_f32(S + 0x404, 0.0);
    assert_eq!(
        numbers(&run(&m, &t, &head(), &NO_REACH, &st, false)),
        [2],
        "without a limit the body takes what it reaches"
    );
}

#[test]
fn a_strand_has_a_cell_when_the_scene_has_a_grid() {
    let (mut m, t, mut h) = (three(), Fake::default(), head());
    m.put_u8(E + 0x125, 0x80)
        .put_f32(S + 0x2FC, 100.0)
        .put_u32(S + 0xCC, 50)
        .put_u64(S + 0xD0, TABLE);
    (h.v5a0, h.v348) = (8, 4);
    let out = run(&m, &t, &h, &NO_REACH, &APART, false);
    assert_eq!(
        (out[0].cell, out[1].cell),
        (5 * 8 + 4, u32::MAX),
        "strand 1 falls outside the table"
    );
    m.put_f32(TABLE + 44 * 8, 9.0);
    assert_eq!(cell_taken(&m, S, &out[0]), 1);
    m.put_f32(TABLE + 44 * 8, 7.0);
    assert_eq!(
        (cell_taken(&m, S, &out[0]), cell_taken(&m, S, &out[1])),
        (0, 0)
    );
}

#[test]
fn near_strands_are_asked_for_and_thin_ones_dropped() {
    let (m, t, mut h) = (three(), Fake::default(), head());
    h.v4f8 = 2.0e4;
    let (out, asks) = run_asks(&m, &t, &h, &NO_REACH, &APART, true);
    assert_eq!(numbers(&out), [0, 1, 2]);
    assert_eq!(
        asks,
        [Ask {
            index: 0,
            cell: out[0].cell,
            size: 8.0
        }]
    );
    assert!(run_asks(&m, &t, &h, &NO_REACH, &APART, false).1.is_empty());
    // Asked for even when no instance would follow: too far for one.
    h.x7 = 1.0;
    let (out, asks) = run_asks(&m, &t, &h, &NO_REACH, &APART, true);
    assert_eq!((numbers(&out), asks.len()), (vec![], 1));
    h.x7 = 1.0e6;
    let (out, asks) = run_asks(
        &m,
        &t,
        &h,
        &Reach {
            v5b0: 1.0,
            ..NO_REACH
        },
        &APART,
        true,
    );
    assert_eq!(
        (numbers(&out), asks.len()),
        (vec![1, 2], 0),
        "too small for the near test: dropped"
    );
    // With a width: 4 squared against the distance squared times the reach.
    let st = Strands {
        width: 1.0,
        ..APART
    };
    assert_eq!(
        numbers(&run(
            &m,
            &t,
            &h,
            &Reach {
                v5ac: 1.0e-3,
                ..NO_REACH
            },
            &st,
            false
        )),
        [0]
    );
}
