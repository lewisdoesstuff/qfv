//! A console wave64 program with a wave reduction and a loop up to a number behind one
//! `s_cbranch_execz` (`ir::idle_loops`): a wave without a lane in EXEC does not come to the loop.

use std::time::{Duration, Instant};

use super::test_host::{Dispatch, Host, View, check_spirv};
use super::wave64_tests::native;
use super::*;
use crate::ir::idle_loops::TEST_ON;

/// `if (v0 < s0) { store the wave's OR of 1 << (v0 >> 1); i = 0; do { v8 = step(v8); i += 1 }
/// while (i != s1) }`. With s0 = 0 no lane is in it, and with s1 = 0 the loop would go on until i wraps.
fn program() -> NativeProgram {
    let mut inside = super::wave::WAVE_OR_V7_TO_S7.to_vec();
    inside.extend([
        0x7E02_0207, // v_mov_b32 v1, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 1 << 8, // buffer_store_dword v1, off, s[8:11], 0
        0xBE94_0380,                   // s_mov_b32 s20, 0
        0x7E2C_0508,                   // v_readfirstlane_b32 s22, v8
        0x9016_8116,                   // s_lshr_b32 s22, s22, 1
        0x3A10_1016,                   // v_xor_b32 v8, s22, v8
        0x4A10_1308,                   // v_add_nc_u32 v8, v8, v9
        0x8014_8114,                   // s_add_u32 s20, s20, 1
        0xBF07_0114,                   // s_cmp_lg_u32 s20, s1
        0xBF85_FFF9,                   // s_cbranch_scc1 -7
        0x38 << 26 | 0x1C << 18 | 4,
        0x80 << 24 | 2 << 16 | 8 << 8, // buffer_store_dword v8, off, s[8:11], 0 offset:4
    ]);
    let mut words = vec![
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5
        0x7E10_0280, // v_mov_b32 v8, 0
        0x7E12_0283, // v_mov_b32 v9, 3
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | inside.len() as u32,
    ];
    words.extend(inside);
    words.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    native(&words)
}

/// What a round makes of v8, by way of the first lane (so the two host waves meet in the loop, and
/// no driver takes it apart): nothing a compiler has a formula for.
fn step(v: u32) -> u32 {
    (v ^ v >> 1).wrapping_add(3)
}

/// The program as the translator gives it to a card with waves of 32 lanes, with the rule `on` or
/// not, and whether it runs two console lanes to a thread.
fn translated(on: bool) -> (HostShader, bool) {
    let native = program();
    let bytes = crate::dxbc::build(&[]);
    let c = Container::parse(&bytes).unwrap();
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    TEST_ON.set(Some(on));
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let r = emit(&c, &native, &p, &st, &io, &res);
    lower::TEST_HOST_WAVE.set(was);
    TEST_ON.set(None);
    let paired = lower::LAST_BARRIERS.with_borrow(|l| l.0);
    (r.unwrap(), paired)
}

/// Without the skip, the two host waves of the console's meet inside it. With it they cannot: the
/// program takes the exact form, where the branch is the wave's.
#[test]
fn a_loop_an_idle_wave_would_not_leave_asks_for_the_exact_form() {
    for on in [false, true] {
        let (shader, paired) = translated(on);
        check_spirv(&shader);
        assert_eq!(paired, on);
    }
}

#[test]
fn gpu_an_idle_wave_does_not_go_round_a_scalar_loop() {
    let Some(host) = Host::new() else { return };
    // (should it go round: a limit the card can take, and far more time than the test allows)
    TEST_LOOP_LIMIT.set(Some(1 << 20));
    let (shader, _) = translated(true);
    TEST_LOOP_LIMIT.set(None);
    let Some(program) = host.waved_pipeline(&shader) else {
        return;
    };
    let run = |below: u32, rounds: u32, groups: u32| {
        let mut user_data = vec![0u32; shader.user_data_dwords() as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, d @ 0..=1) = (u.root, u.slot, u.dword) {
                user_data[u.index as usize] = [below, rounds][d as usize];
            }
        }
        let start = Instant::now();
        let out = host.dispatch(
            &program,
            &Dispatch {
                user_data: &user_data,
                views: &[View::RawUav(2)],
                groups: [groups, 1, 1],
                ..Default::default()
            },
        );
        (out[0].clone(), start.elapsed())
    };
    for (below, or) in [(64, u32::MAX), (40, 0x000F_FFFF), (1, 1)] {
        let v = (0..5).fold(0, |v, _| step(v));
        assert_eq!(run(below, 5, 1).0, [or, v], "{below} lanes in the loop");
    }
    let (out, took) = run(0, 0, 4096);
    eprintln!("4096 idle waves: {took:?}");
    assert_eq!(out, [0, 0]);
    assert!(took < Duration::from_millis(250), "{took:?}");
}
