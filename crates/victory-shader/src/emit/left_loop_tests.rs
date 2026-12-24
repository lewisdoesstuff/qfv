//! Loops the lanes leave one by one in the middle, from console code to the card: a register
//! written at the loop's top keeps, in each lane, what that lane's last round gave it.
//!
//! At the top of a program all lanes run, so the loop's lane mask starts as "all": a pass that
//! took this for every round gave the lanes that had left what later rounds wrote.

use super::compute_pair_tests::{Asm, Form, ROW, native, paired_as, run, store};

/// `n = 0; loop { x = lane + n; if n >= lane % 8 { leave } x += 1 (or not); n += 1 } store x`,
/// left by `s_cbranch_execz`. `meet`: with something in the loop that needs the wave.
fn program(again: bool, meet: bool) -> Vec<u32> {
    let mut a = Asm::new();
    a.w(&[
        0x360A_0087, // v_and_b32 v5, 7, v0
        0x7E0C_0280, // v_mov_b32 v6, 0
        0x7E0E_0280, // v_mov_b32 v7, 0
        0xBE82_0380, // s_mov_b32 s2, 0
        0xBE80_047E, // s_mov_b64 s[0:1], exec
    ]);
    let (top, done) = (a.label(), a.label());
    a.here(top);
    a.w(&[0x4A0C_0002]); // v_add_nc_u32 v6, s2, v0
    if meet {
        a.w(&[
            0x7E26_0506, // v_readfirstlane_b32 s19, v6
            0x4A0E_0E13, // v_add_nc_u32 v7, s19, v7
        ]);
    }
    a.w(&[0x7DA2_0A02]); // v_cmpx_lt_u32 exec, s2, v5
    a.branch(0xBF88_0000, done); // s_cbranch_execz done
    if again {
        a.w(&[0x4A0C_0C81]); // v_add_nc_u32 v6, 1, v6
    }
    a.w(&[0x8102_8102]); // s_add_i32 s2, s2, 1
    a.branch(0xBF82_0000, top); // s_branch top
    a.here(done);
    a.w(&[0xBEFE_0400, ROW]); // s_mov_b64 exec, s[0:1]
    a.w(&store(6, 0));
    a.done()
}

fn right(out: &[u32]) {
    let got: Vec<u32> = out.chunks(4).map(|t| t[0]).collect();
    let want: Vec<u32> = (0..got.len() as u32).map(|t| t + (t & 7)).collect();
    assert_eq!(got, want);
}

const WAYS: [(bool, bool); 4] = [(false, false), (false, true), (true, false), (true, true)];

/// A console wave of 64 lanes, two of them to a thread.
#[test]
fn gpu_lanes_that_left_a_loop_keep_their_registers() {
    for form in [Form::Both, Form::Turns] {
        for (again, meet) in WAYS {
            let shader = paired_as(&native(&program(again, meet), 64, 0), form).unwrap();
            let Some(out) = run(&shader, 64 * 4) else {
                return;
            };
            right(&out);
        }
    }
}

/// One of 32, with the loop's branch each lane's own, and with it taken by the whole wave.
#[test]
fn gpu_lanes_of_a_wave32_that_left_a_loop_keep_their_registers() {
    for (again, meet) in WAYS {
        let mut words = program(again, meet);
        for w in &mut words {
            *w = match *w {
                0xBE80_047E => 0xBE80_037E, // s_mov_b32 s0, exec_lo
                0xBEFE_0400 => 0xBEFE_0300, // s_mov_b32 exec_lo, s0
                w => w,
            };
        }
        let mut n = native(&words, 32, 0);
        n.wave64 = false;
        let p = crate::ir::build(&n.code, false, n.vgprs).unwrap();
        let all: std::collections::HashSet<usize> = (0..p.blocks.len()).collect();
        for wide in [std::collections::HashSet::new(), all] {
            let shader = super::wave64_tests::lowered(&n, &p, &wide).unwrap();
            let Some(out) = run(&shader, 32 * 4) else {
                return;
            };
            right(&out);
        }
    }
}
