//! Console wave64 compute programs in groups of several console waves on a host of 32-lane
//! waves, with LDS accessed or the halves exchanging inside a loop. Where the loop's exit is
//! the same in the whole group (a count in a root constant), the split form (each console
//! wave two host waves, a group barrier before each LDS access) keeps it. Where each lane
//! leaves after its own count and the wave goes round while lanes are left (`s_andn2_b64`
//! of EXEC, `s_cbranch_scc1`: the same in the lanes of one console wave, not in the console
//! waves of the group), a group barrier in the loop is met a different number of times by
//! the group's waves: the split form refuses ([`lower::group_all`]) and two console lanes per
//! host thread take the program, with no barrier in the loop.
//!
//! The programs are ours (the console compiler's shape of a per-lane loop); none is a title's.

use super::bitcode::wave_interp;
use super::compute_pair_tests::{Asm, ROW, S_WAITCNT_LGKM, native, store};
use super::{HostShader, lower};
use crate::native::{NativeProgram, StageIo};
use crate::{ShaderError, io, ir, resource, structure};

const S_BARRIER: u32 = 0xBF8A_0000;
const S_CBRANCH_SCC1: u32 = 0xBF85_0000;

/// What the loop body does ([`program`]).
#[derive(Clone, Copy, PartialEq)]
enum Body {
    /// `hist[i] += 1` in LDS (`ds_add_u32`).
    LdsAdd,
    /// Stores the number of lanes still looping (`s_bcnt1_i32_b64` of EXEC, which takes both
    /// halves of the console wave).
    LanesLeft,
}

/// Zeroes `hist[t]` in LDS and meets the group, then loops: `per_lane`, thread t goes round
/// `t % 8 + 1` times (its lanes leave as they finish, the wave goes round while some are
/// left), else `s<bound>` times in every thread (`s_cmp_lt_u32`; s2 is a root constant, s0
/// the saved EXEC's low dword). After the loop the group meets, reads `hist[t]`, adds a row
/// neighbour's (`ds_swizzle`: console lane order) and stores it.
fn program(per_lane: bool, body: Body) -> Vec<u32> {
    program_to(per_lane, body, 2)
}

fn program_to(per_lane: bool, body: Body, bound: u32) -> Vec<u32> {
    let mut a = Asm::new();
    a.w(&[
        ROW,         // v_lshlrev_b32 v15, 4, v0
        0x340A_0082, // v_lshlrev_b32 v5, 2, v0          hist[t]
        0x7E02_0280, // v_mov_b32 v1, 0
        0xD834_0000,
        0x0000_0105, // ds_write_b32 v5, v1
        S_WAITCNT_LGKM,
        S_BARRIER,
        0x7E12_0281, // v_mov_b32 v9, 1
        0xBE80_047E, // s_mov_b64 s[0:1], exec
    ]);
    let top = a.label();
    let body_words: &[u32] = match body {
        Body::LdsAdd => &[
            0xD800_0000,
            0x0000_0908, // ds_add_u32 v8, v9            hist[i] += 1
        ],
        Body::LanesLeft => &[
            0xBE94_107E, // s_bcnt1_i32_b64 s20, exec      lanes left
            0x7E14_0214, // v_mov_b32 v10, s20
            0xE070_1000,
            0x8002_0A0F, // buffer_store_dword v10, v15, s[8:11], 0 offen
        ],
    };
    if per_lane {
        a.w(&[
            0x360C_0087, // v_and_b32 v6, 7, v0
            0x4A0C_0C81, // v_add_nc_u32 v6, 1, v6          n = t % 8 + 1
            0x7E0E_0280, // v_mov_b32 v7, 0                 i
            0xBE86_047E, // s_mov_b64 s[6:7], exec          lanes still looping
        ]);
        a.here(top);
        a.w(&[0x3410_0E82]); // v_lshlrev_b32 v8, 2, v7
        a.w(body_words);
        a.w(&[
            0x4A0E_0E81, // v_add_nc_u32 v7, 1, v7
            0xBE90_047E, // s_mov_b64 s[16:17], exec
            0x7DA4_0D07, // v_cmpx_eq_u32 exec, v7, v6      lanes done
            0x8A86_7E06, // s_andn2_b64 s[6:7], s[6:7], exec
            0x87FE_0610, // s_and_b64 exec, s[16:17], s[6:7]  (SCC: some lane left)
        ]);
    } else {
        a.w(&[0xBE92_0380]); // s_mov_b32 s18, 0              i
        a.here(top);
        a.w(&[
            0x8F10_8212, // s_lshl_b32 s16, s18, 2
            0x7E10_0210, // v_mov_b32 v8, s16
        ]);
        a.w(body_words);
        a.w(&[
            0x8112_8112,              // s_add_i32 s18, s18, 1
            0xBF0A_0012 | bound << 8, // s_cmp_lt_u32 s18, s<bound>
        ]);
    }
    a.branch(S_CBRANCH_SCC1, top);
    a.w(&[
        0xBEFE_0400, // s_mov_b64 exec, s[0:1]
        S_WAITCNT_LGKM,
        S_BARRIER,
        0xD8D8_0000,
        0x0600_0005, // ds_read_b32 v6, v5
        S_WAITCNT_LGKM,
        0xD8D4_001E,
        0x0A00_0006, // ds_swizzle_b32 v10, v6 offset:30
        S_WAITCNT_LGKM,
        0x4A0C_0D0A, // v_add_nc_u32 v6, v10, v6
    ]);
    a.w(&store(6, 0));
    a.done()
}

/// Per IR block: whether it lies on a cycle of the program's control flow.
fn in_loops(p: &ir::Program) -> Vec<bool> {
    let n = p.blocks.len();
    (0..n)
        .map(|b| {
            let mut seen = vec![false; n];
            let mut stack = p.blocks[b].exit.successors();
            while let Some(x) = stack.pop() {
                if x == b {
                    return true;
                }
                if !std::mem::replace(&mut seen[x], true) {
                    stack.extend(p.blocks[x].exit.successors());
                }
            }
            false
        })
        .collect()
}

fn parts(native: &NativeProgram) -> (ir::Program, structure::Structured) {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    (p, st)
}

/// The program lowered as it is (no retry), for a host of 32-lane waves: its wave size, and
/// the IR blocks of its group barriers.
fn split(native: &NativeProgram) -> Result<(Option<u32>, Vec<usize>), ShaderError> {
    let (p, st) = parts(native);
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let lowered = lower::lower(&lower::Parts {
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
    let lowered = lowered?;
    Ok((lowered.wave_size, lower::LAST_BARRIERS.take().1))
}

/// The whole translation (`emit`, with its retries) for a host of 32-lane waves: the shader,
/// whether its last lowering took two console lanes per host thread, and the IR blocks of
/// that lowering's group barriers.
fn translate(native: &NativeProgram) -> (HostShader, bool, Vec<usize>) {
    let (p, st) = parts(native);
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, native).expect("io::raise");
    let bytes = crate::dxbc::build(&[]);
    let c = crate::dxbc::Container::parse(&bytes).expect("container");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let shader = super::emit(&c, native, &p, &st, &io, &res);
    lower::TEST_HOST_WAVE.set(was);
    let (paired, blocks) = lower::LAST_BARRIERS.take();
    (shader.expect("translated"), paired, blocks)
}

#[test]
fn lds_in_a_loop_each_lane_leaves_on_its_own_count_takes_no_barrier_inside() {
    let native = native(&program(true, Body::LdsAdd), 256, 1024);
    let (p, st) = parts(&native);
    let StageIo::Cs(cs) = native.io else {
        unreachable!()
    };
    let loops = in_loops(&p);
    let g = lower::group_all::group_all(&p, &st, &cs).expect("no indirect exit");
    let lds_blocks: Vec<usize> = (0..p.blocks.len())
        .filter(|&b| p.blocks[b].insts.iter().any(|i| i.name() == "ds_add_u32"))
        .collect();
    assert!(!lds_blocks.is_empty());
    for &b in &lds_blocks {
        assert!(loops[b], "the add is in the loop");
        assert!(g.looped[b] && !g.all[b], "block {b}: {g:?}");
    }
    // Because the structurer turns the loop's EXEC exit into a per-lane
    // self-loop branch, `all_lane_blocks` must also mark the loop block false
    // so split-form wave64-on-wave32 exchanges cannot land inside it.
    let lane = lower::all_lane_blocks(&st).expect("no indirect exit");
    assert!(lds_blocks.iter().all(|&b| !lane[b]), "{lane:?}");

    // the split form keeps 64-lane waves (which the host refuses: the retries go on)
    let (wave, _) = split(&native).expect("lowered");
    assert_eq!(wave, Some(64));
    // two console lanes per host thread: the title's two barriers, none in the loop
    let (_, paired, barriers) = translate(&native);
    assert!(paired);
    assert_eq!(barriers.len(), 2, "{barriers:?}");
    assert!(barriers.iter().all(|&b| !loops[b]), "{barriers:?}");
}

#[test]
fn lds_in_a_loop_the_whole_group_leaves_together_keeps_the_split_form() {
    let native = native(&program(false, Body::LdsAdd), 256, 1024);
    let (p, st) = parts(&native);
    let StageIo::Cs(cs) = native.io else {
        unreachable!()
    };
    let loops = in_loops(&p);
    let g = lower::group_all::group_all(&p, &st, &cs).expect("no indirect exit");
    assert!(g.all.iter().all(|&a| a), "{g:?}");
    assert!(g.looped.iter().all(|&l| !l), "{g:?}");

    let (wave, barriers) = split(&native).expect("lowered");
    assert_eq!(wave, Some(32));
    // a meeting before the add inside the loop: every thread goes round as often
    assert!(barriers.iter().any(|&b| loops[b]), "{barriers:?}");
    let (_, paired, _) = translate(&native);
    assert!(!paired);

    // the same loop counted to a number made of EXEC (an SCC branch too): each console wave
    // its own count
    let native = native_of_exec_bound();
    let (p, st) = parts(&native);
    let g = lower::group_all::group_all(&p, &st, &cs).expect("no indirect exit");
    let add = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.iter().any(|i| i.name() == "ds_add_u32"))
        .expect("the add");
    assert!(g.looped[add] && !g.all[add], "{g:?}");
    let (_, paired, _) = translate(&native);
    assert!(paired);
}

fn native_of_exec_bound() -> NativeProgram {
    native(&program_to(false, Body::LdsAdd, 0), 256, 1024)
}

#[test]
fn an_exchange_in_a_loop_each_lane_leaves_on_its_own_count_is_refused() {
    // One console wave per group: the un-widened split form refuses to put an
    // exchange inside a per-lane self-loop (otherwise one host wave could exit
    // before the other and deadlock at the barrier); full `translate` widens
    // the branch or pairs lanes so both halves stay together.
    let one = native(&program(true, Body::LanesLeft), 64, 1024);
    assert!(
        matches!(
            split(&one),
            Err(ShaderError::Unsupported { what, .. }) if lower::needs_every_lane(what)
        ),
        "{:?}",
        split(&one)
    );
    let (_, _, _) = translate(&one);
    // four: the exchange's barriers would pair across iterations
    let four = native(&program(true, Body::LanesLeft), 256, 1024);
    let r = split(&four);
    assert!(
        matches!(
            &r,
            Err(ShaderError::Unsupported { what, .. })
                if *what == lower::PARTED_SYNC || lower::needs_every_lane(what)
        ),
        "{r:?}"
    );
    let (p, _) = parts(&four);
    let loops = in_loops(&p);
    let (_, paired, barriers) = translate(&four);
    assert!(paired);
    assert!(barriers.iter().all(|&b| !loops[b]), "{barriers:?}");
}

#[test]
fn both_forms_of_a_group_store_the_same() {
    let native = native(&program(false, Body::LdsAdd), 256, 1024);
    wave_interp::WHOLE_GROUP.set(true);
    // (in debug, use 4 seeds starting at 4 so at least 2 finish cleanly without burning 20k steps on 0..4)
    let seeds: Vec<u64> = if cfg!(debug_assertions) {
        (4..8).collect()
    } else {
        (0..8).collect()
    };
    let n_seeds = seeds.len();
    wave_interp::SEEDS.with(|s| *s.borrow_mut() = (seeds, 20_000));
    let [split, pairs] = [None, Some("always")].map(|mode| {
        super::TEST_PAIRS.set(mode);
        let (_, paired, _) = translate(&native);
        super::TEST_PAIRS.set(None);
        assert_eq!(paired, mode.is_some());
        wave_interp::LAST.with(|l| std::mem::take(&mut *l.borrow_mut()))
    });
    wave_interp::SEEDS.with(|s| *s.borrow_mut() = (Vec::new(), 0));
    wave_interp::WHOLE_GROUP.set(false);
    assert_eq!((split.len(), pairs.len()), (n_seeds, n_seeds));
    assert_eq!((split[0].writes.len(), pairs[0].writes.len()), (256, 128));
    // (the loop's bound is a made-up root constant: some are too long to follow)
    let done = |r: &wave_interp::WaveRun| r.ended != wave_interp::Ended::Steps;
    let mut same = 0;
    for (seed, (a, b)) in pairs.iter().zip(&split).enumerate() {
        assert_eq!(done(a), done(b), "seed {seed}");
        if done(a) {
            // one store in each of the 256 lanes, and the sums in shared memory
            let (writes, shared) = wave_interp::same_writes(a, b).expect("both forms alike");
            assert_eq!(writes, 256, "seed {seed}");
            assert!(shared > 0, "seed {seed}");
            same += 1;
        }
    }
    assert!(same > 1, "{same} runs finished");
}
