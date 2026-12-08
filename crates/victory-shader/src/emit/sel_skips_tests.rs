//! Selective skips ([`super::sel_skips`]): only the skips around a console wave64 program's
//! cross-lane code are left out; the others still branch around code no lane runs.

use std::collections::HashSet;

use super::sel_skips;
use super::validator;
use super::wave64_tests::{lowered, native};
use crate::{ir, structure};

const BIT_PER_LANE: [u32; 3] = [
    0x7E0A_0281, // v_mov_b32 v5, 1
    0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
    0x340E_0B06, // v_lshlrev_b32 v7, v6, v5
];
/// `if (v0 < s1) { store v0 at dword 1 }`: a skip around code with no cross-lane operation.
const PLAIN: [u32; 6] = [
    0x7D88_0001, // v_cmp_gt_u32 vcc, s1, v0
    0xBE8E_246A, // s_and_saveexec_b64 s[14:15], vcc
    0xBF88_0002, // s_cbranch_execz past the store
    0x38 << 26 | 0x1C << 18 | 4,
    0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0 offset:4
    0xBEFE_040E,          // s_mov_b64 exec, s[14:15]
];

/// The wave OR of v7 into s7, stored at dword 0.
fn or_and_store() -> Vec<u32> {
    let mut w = super::wave::WAVE_OR_V7_TO_S7.to_vec();
    w.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    w
}

fn execz_blocks(p: &ir::Program) -> Vec<usize> {
    let mut b: Vec<usize> = (0..p.blocks.len())
        .filter(|&b| {
            p.blocks[b]
                .insts
                .last()
                .is_some_and(|i| i.name() == "s_cbranch_execz")
        })
        .collect();
    b.sort_by_key(|&b| p.blocks[b].offset);
    b
}

/// Selective skips on `body`: the skips left out, the skips the translated form keeps, and
/// the skips the deep form keeps.
fn run(body: &[u32]) -> (ir::Program, Vec<usize>, usize, usize) {
    let native = native(body);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let (shader, out) = sel_skips::select(&p, false, |q| {
        Some(lowered(&native, q, &HashSet::new()).map(|s| (s, None)))
    })
    .expect("a selective form translates");
    let q = ir::without_skips_at(&p, &out).expect("a skip left out");
    // still a structured program, and DXIL the validator takes (when it is present)
    structure::structure(&q).expect("structure");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.0.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let deep = ir::without_skips(&p, true).expect("the deep form");
    (p, out, execz_blocks(&q).len(), execz_blocks(&deep).len())
}

#[test]
fn only_the_skip_around_a_wave_reduction_is_left_out() {
    // a plain skip, then `if (v0 < s0) { wave OR; store }`
    let mut body = PLAIN.to_vec();
    body.extend_from_slice(&BIT_PER_LANE);
    body.extend_from_slice(&[
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | 23,
    ]);
    body.extend(or_and_store());
    body.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    let (p, out, kept, deep_kept) = run(&body);
    let branches = execz_blocks(&p);
    assert_eq!(branches.len(), 2);
    // the reduction's skip is left out; the plain one stays (the deep form takes both)
    assert_eq!(out, vec![branches[1]]);
    assert_eq!(kept, 1);
    assert_eq!(deep_kept, 0);
}

#[test]
fn an_outer_skip_around_a_wave_reduction_goes_and_an_inner_plain_one_stays() {
    // `if (v0 < s0) { if (v0 < s1) { store }; wave OR; store }`
    let mut body = BIT_PER_LANE.to_vec();
    body.extend_from_slice(&[
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | 29,
    ]);
    body.extend_from_slice(&PLAIN);
    body.extend(or_and_store());
    body.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    let (p, out, kept, deep_kept) = run(&body);
    let branches = execz_blocks(&p);
    assert_eq!(branches.len(), 2);
    assert_eq!(out, vec![branches[0]]);
    assert_eq!(kept, 1);
    assert_eq!(deep_kept, 0);
}

#[test]
fn a_program_without_cross_lane_code_keeps_every_skip() {
    let native = native(&PLAIN);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let (_, out) = sel_skips::select(&p, false, |q| {
        Some(lowered(&native, q, &HashSet::new()).map(|s| (s, None)))
    })
    .expect("translates");
    assert!(out.is_empty());
}

#[test]
fn skips_around_names_enclosing_skips_only() {
    // regions: skip 1 holds blocks 2..4, skip 3 holds block 4 (nested), skip 6 holds 7
    let r = |b: usize, inside: &[usize]| {
        let mut v = vec![false; 9];
        for &x in inside {
            v[x] = true;
        }
        (b, v)
    };
    let regions = [r(1, &[2, 3, 4]), r(3, &[4]), r(6, &[7])];
    assert_eq!(sel_skips::around(&regions, &[], &[4]), vec![1, 3]);
    assert_eq!(sel_skips::around(&regions, &[], &[2]), vec![1]);
    assert_eq!(sel_skips::around(&regions, &[1], &[4]), vec![3]);
    assert!(sel_skips::around(&regions, &[], &[5, 8]).is_empty());
}
