//! Shared memory in a thread group of one wave (`lower::regions::WaveLds`): the console's lanes
//! run in step and its compiler leaves the barriers out, so the lanes here wait for each other.
//!
//! The module interpreter runs one wave lane after lane, each as far as nothing holds it
//! ([`wave_interp`]): what another lane wrote is there only behind a wait. (Two lanes a thread:
//! `pair_turns_tests`, whose made-up programs share memory too.)

use super::bitcode::wave_interp::{self, Ended};
use super::compute_pair_tests::{Asm, ROW, native, store};
use super::test_host::{Host, View, root_layout, spirv};
use super::{HostShader, lower, structure};
use crate::native::{NativeProgram, StageIo};
use crate::{io, ir, resource};

const VCC: u32 = 106;
const EXEC: u32 = 126;

fn vop2(op: u32, d: u32, a: u32, b: u32) -> u32 {
    op << 25 | d << 17 | b << 9 | a
}
const ADD: u32 = 0x25;
const SUB: u32 = 0x26;
const AND: u32 = 0x1B;
const XOR: u32 = 0x1D;
const SHL: u32 = 0x1A;

/// An inline constant.
const fn k(x: u32) -> u32 {
    128 + x
}
/// `v<d> = shared[v<at> + slot * 32]` (a dword's number, in lanes).
fn read(d: u32, at: u32, slot: u32) -> [u32; 3] {
    [
        vop2(SHL, 7, k(2), at),
        0xD8D8_0000 | (slot * 128),
        d << 24 | 7,
    ]
}
fn write(at: u32, slot: u32, x: u32) -> [u32; 3] {
    [
        vop2(SHL, 7, k(2), at),
        0xD834_0000 | (slot * 128),
        x << 8 | 7,
    ]
}

/// A wave32 program of one wave of 32 threads (v0: the thread), which stores v1..v4.
fn program(f: impl FnOnce(&mut Asm)) -> NativeProgram {
    let mut a = Asm::new();
    for v in 1..5 {
        a.w(&[0x7E00_0200 | v << 17 | k(0)]); // v_mov_b32 v<v>, 0
    }
    f(&mut a);
    a.w(&[ROW]);
    for v in 1..5 {
        a.w(&store(v, 4 * (v - 1)));
    }
    NativeProgram {
        wave64: false,
        ..native(&a.done(), 32, 1024)
    }
}

/// `f` under `v<a> != 0`, branched round.
fn only(a: &mut Asm, v: u32, f: impl FnOnce(&mut Asm)) {
    let skip = a.label();
    a.w(&[
        0x7C00_0000 | 0xC5 << 17 | v << 9 | k(0), // v_cmp_ne_u32 vcc, 0, v<v>
        0xBE80_0300 | 16 << 16 | EXEC,            // s_mov_b32 s16, exec_lo
        0x877E_0000 | VCC << 8 | EXEC,            // s_and_b32 exec_lo, exec_lo, vcc_lo
    ]);
    a.branch(0xBF88_0000, skip); // s_cbranch_execz
    f(a);
    a.here(skip);
    a.w(&[0xBE80_0300 | EXEC << 16 | 16]);
}

/// `native` lowered as it is; the waits of the wave it has, and the group barriers.
fn lowered(native: &NativeProgram) -> (HostShader, usize, usize) {
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, native).unwrap();
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let l = lower::lower(&lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        geometry: None,
    });
    lower::TEST_HOST_WAVE.set(was);
    let l = l.unwrap();
    let shader = HostShader {
        stage: native.stage,
        dxil: l.dxil,
        user_data: l.user_data,
        samplers: l.samplers,
        static_samplers: Vec::new(),
        root_cbvs: l.root_cbvs,
        root_srvs: l.root_srvs,
        root_uavs: l.root_uavs,
        root_indexed_views: res.root_indexed_views.clone(),
        record_srvs: Vec::new(),
        half_views: Vec::new(),
    };
    let waits = |words: &[u32]| {
        // (`OpControlBarrier`: its execution scope's constant is 3, a subgroup, or 2)
        let of = |x: u32| {
            let mut at = 5;
            let mut found = 0;
            let mut scope = std::collections::HashMap::new();
            while at < words.len() {
                let (op, n) = (words[at] & 0xFFFF, (words[at] >> 16) as usize);
                if op == 43 {
                    scope.insert(words[at + 2], words[at + 3]);
                }
                found += usize::from(op == 224 && scope[&words[at + 1]] == x);
                at += n;
            }
            found
        };
        (of(3), of(2))
    };
    let words = spirv(&shader, &root_layout(&shader)).unwrap().0;
    let (wave, group) = waits(&words);
    (shader, wave, group)
}

/// What [`program`] stores, lane by lane, run on the CPU.
fn run(native: &NativeProgram) -> Vec<[u32; 4]> {
    wave_interp::SEEDS.with(|s| *s.borrow_mut() = (vec![1], 100_000));
    wave_interp::WHOLE_GROUP.set(true);
    wave_interp::APART.set(true);
    lowered(native);
    wave_interp::SEEDS.with(|s| *s.borrow_mut() = (Vec::new(), 0));
    wave_interp::WHOLE_GROUP.set(false);
    wave_interp::APART.set(false);
    let runs = wave_interp::LAST.with(|l| std::mem::take(&mut *l.borrow_mut()));
    let [run] = &runs[..] else {
        panic!("{} runs", runs.len())
    };
    assert_eq!(run.ended, Ended::Returned);
    let mut out = vec![[0; 4]; 32];
    for (_, a) in run.writes.iter().flatten() {
        let at = a[2] as usize / 4;
        out[at / 4][at % 4] = a[4] as u32;
    }
    out
}

/// Every lane writes its number, reads its neighbour's, and in a branch the lanes of odd numbers
/// write what they read and their neighbours' again; then all read what those wrote.
fn neighbours() -> NativeProgram {
    program(|a| {
        a.w(&write(0, 1, 1)); // slot 1: 0
        a.w(&write(0, 0, 0)); // slot 0: the lane's number
        a.w(&[vop2(XOR, 5, k(1), 0)]);
        a.w(&read(1, 5, 0));
        a.w(&[vop2(AND, 6, k(1), 0)]);
        only(a, 6, |a| {
            a.w(&[vop2(ADD, 8, k(10), 1)]);
            a.w(&write(0, 1, 8)); // slot 1 of an odd lane: neighbour + 10
            a.w(&[vop2(ADD, 9, k(2), 0), vop2(AND, 9, k(31), 9)]);
            a.w(&read(2, 9, 1)); // of the next odd lane, written in this very branch
        });
        a.w(&[vop2(SUB, 5, k(31), 0)]);
        a.w(&read(3, 5, 1));
    })
}

fn neighbours_give() -> Vec<[u32; 4]> {
    let slot1 = |l: u32| if l & 1 == 1 { (l ^ 1) + 10 } else { 0 };
    (0..32)
        .map(|l| {
            let two = if l & 1 == 1 { slot1((l + 2) & 31) } else { 0 };
            [l ^ 1, two, slot1(31 - l), 0]
        })
        .collect()
}

#[test]
fn lanes_wait_for_what_others_write() {
    assert_eq!(run(&neighbours()), neighbours_give());
}

/// The same on the card.
#[test]
fn gpu_lanes_wait_for_what_others_write() {
    let Some(host) = Host::new() else { return };
    let (shader, waits, _) = lowered(&neighbours());
    assert!(waits > 0);
    let Some(program) = host.waved_pipeline(&shader) else {
        return;
    };
    let out = host.run(&program, &[], &[View::RawUav(4 * 32)]);
    let want: Vec<u32> = neighbours_give().concat();
    assert_eq!(out[0], want);
}

/// One wait between the writes and all the reads; none among accesses of one kind that cannot
/// meet, nor in a program that only writes its own.
#[test]
fn waits_that_order_nothing_go() {
    let waits = |f: fn(&mut Asm)| {
        let (_, wave, group) = lowered(&program(f));
        assert_eq!(group, 0);
        wave
    };
    let once = waits(|a| {
        a.w(&write(0, 0, 0));
        for v in 1..5 {
            a.w(&[vop2(ADD, 5, k(v), 0), vop2(AND, 5, k(31), 5)]);
            a.w(&read(v, 5, 0));
        }
    });
    assert_eq!(once, 1);
    let reads = waits(|a| {
        for v in 1..5 {
            a.w(&read(v, 0, v - 1));
        }
    });
    assert_eq!(reads, 0);
}

/// A group of two waves has the title's barriers, and gets no waits.
#[test]
fn a_group_of_several_waves_has_its_own_barriers() {
    let mut two = program(|a| {
        a.w(&write(0, 0, 0));
        a.w(&[0xBF8A_0000]); // s_barrier
        a.w(&read(1, 0, 0));
    });
    let StageIo::Cs(cs) = &mut two.io else {
        unreachable!()
    };
    cs.threads = [64, 1, 1];
    let (_, wave, group) = lowered(&two);
    assert_eq!((wave, group), (0, 1));
}
