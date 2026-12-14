//! A pixel loop whose back edge is a latch block of its own (`Branch(cond, latch, exit)`,
//! the latch a plain `Jump` to the header) leaves at the iteration limit through its
//! natural exit, not through the abort block's discard (demote). PS_TexturedDeferred's
//! wet-puddle march (b84cabb9284b5ecc, `0x6D98-0x6E80`) has this shape: a lane demoted
//! after early depth wrote its depth and no colour (the black wet shoreline, run 2271).

use super::container::SigElement;
use super::lower::nan_scrub::TEST_SPIRV;
use super::*;
use crate::emit_spirv::SpirvLayout;
use crate::native::StageIo;
use crate::structure::LaneExit;

/// `SPI_PS_INPUT_ADDR`: PERSP_CENTER.
const PERSP_CENTER: u32 = 1 << 1;

const OP_KILL: u32 = 252;
const OP_TERMINATE_INVOCATION: u32 = 4416;
const OP_DEMOTE_TO_HELPER_INVOCATION: u32 = 5380;

fn target() -> SigElement {
    SigElement {
        name: "SV_Target".into(),
        index: 0,
        kind: 16,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 15,
        half: false,
    }
}

/// The march's control flow: the loop mask in s2, the lanes of the
/// iteration in s3, a lane leaving where `4.0 < v2` (its counter-free
/// form here: v2 counts up by 1). The latch (`s_and_b32 exec_lo, s3, s2`)
/// sits before the header and is reached only from the branch at its end.
fn latch_loop() -> Vec<u32> {
    vec![
        0xBE80_037E, // 0: s_mov_b32 s0, exec_lo
        0x7E04_0280, // 1: v_mov_b32 v2, 0
        0xBE82_037E, // 2: s_mov_b32 s2, exec_lo
        0xBF82_0001, // 3: s_branch 5 (header)
        0x877E_0203, // 4: latch: s_and_b32 exec_lo, s3, s2
        0x0604_04F2, // 5: header: v_add_f32 v2, 1.0, v2
        0xBE83_037E, // 6: s_mov_b32 s3, exec_lo
        0x7C22_04F6, // 7: v_cmpx_lt_f32 exec_lo, 4.0, v2
        0x8A02_7E02, // 8: s_andn2_b32 s2, s2, exec_lo
        0xBF85_FFFA, // 9: s_cbranch_scc1 4 (latch)
        0xBEFE_0300, // 10: exit: s_mov_b32 exec_lo, s0
        0xF800_180F,
        0x0202_0202, // 11: exp mrt0 v2, v2, v2, v2 done vm
        0xBF81_0000, // 13: s_endpgm
    ]
}

fn native(words: &[u32]) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![],
            input_addr: PERSP_CENTER,
            db_shader_control: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// The direct SPIR-V of a pixel program (the vk route's lowering).
fn spirv(native: &NativeProgram) -> Vec<u32> {
    let isg1 = container::signature(&[], true);
    let osg1 = container::signature(&[target()], false);
    let bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
    let c = Container::parse(&bytes).unwrap();
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, None).unwrap();
    let io = io::raise(&p, native).unwrap();
    let st = structure::structure(&p).unwrap();
    TEST_SPIRV.with(|s| *s.borrow_mut() = Some((SpirvLayout::default(), None)));
    let r = emit(&c, native, &p, &st, &io, &res);
    let words = TEST_SPIRV.with(|s| s.borrow_mut().take().and_then(|(_, out)| out));
    r.unwrap_or_else(|e| panic!("lowering: {e}"));
    words
        .expect("the SPIR-V capture ran")
        .unwrap_or_else(|e| panic!("SPIR-V: {e}"))
}

/// How many instructions of each opcode in `ops` the module `words` has.
fn counts(words: &[u32], ops: &[u32]) -> Vec<usize> {
    let mut n = vec![0; ops.len()];
    let mut i = 5;
    while i < words.len() {
        let (len, op) = ((words[i] >> 16) as usize, words[i] & 0xFFFF);
        if let Some(k) = ops.iter().position(|&o| o == op) {
            n[k] += 1;
        }
        i += len.max(1);
    }
    n
}

/// The program's structure is the march's: the branch at its end goes to
/// the latch or out, and the latch jumps back to the header.
#[test]
fn the_test_loop_has_a_latch_block_of_its_own() {
    let n = native(&latch_loop());
    let p = ir::build(&n.patched_code(), n.wave64, n.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let at = |offset: usize| {
        p.blocks
            .iter()
            .position(|b| b.offset == offset)
            .unwrap_or_else(|| panic!("a block at {offset:#x}"))
    };
    let (latch, header, exit) = (at(16), at(20), at(40));
    assert_eq!(st.exits[latch], LaneExit::Jump(header));
    let branches = st
        .exits
        .iter()
        .filter(|e| match **e {
            LaneExit::Branch {
                taken, not_taken, ..
            } => [taken, not_taken] == [latch, exit] || [taken, not_taken] == [exit, latch],
            _ => false,
        })
        .count();
    assert_eq!(branches, 1, "{:?}", st.exits);
}

/// At the iteration limit a lane leaves through the loop's exit: the
/// program discards (demotes) nowhere.
#[test]
fn a_latch_loop_at_its_limit_leaves_through_its_exit_without_a_discard() {
    let words = spirv(&native(&latch_loop()));
    crate::emit_spirv::tests::validate_spirv_structure(&words).unwrap();
    assert_eq!(
        counts(
            &words,
            &[
                OP_DEMOTE_TO_HELPER_INVOCATION,
                OP_KILL,
                OP_TERMINATE_INVOCATION
            ]
        ),
        [0, 0, 0]
    );
}

/// [`latch_loop`] whose lanes never leave by themselves (`-1.0 > v2` never
/// holds): only the iteration limit ends the loop.
fn endless_latch_loop() -> Vec<u32> {
    let mut words = latch_loop();
    words[7] = 0x7C28_04F3; // v_cmpx_gt_f32 exec_lo, -1.0, v2
    words
}

/// Run on the module interpreter with an explicit cap (`TEST_LOOP_LIMIT=128`):
/// the lane stopped by the limit goes on after the loop and exports the count
/// it reached (the pixel keeps its colour), and nothing discards.
#[test]
fn a_lane_stopped_by_the_limit_at_a_latch_exports_its_colour() {
    use super::bitcode::interp::{LAST, SEEDS};
    let n = native(&endless_latch_loop());
    let isg1 = container::signature(&[], true);
    let osg1 = container::signature(&[target()], false);
    let bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
    let c = Container::parse(&bytes).unwrap();
    let p = ir::build(&n.patched_code(), n.wave64, n.vgprs).unwrap();
    let res = resource::track(&p, &n.layout, n.stage, None).unwrap();
    let io = io::raise(&p, &n).unwrap();
    let st = structure::structure(&p).unwrap();
    TEST_LOOP_LIMIT.with(|l| l.set(Some(128)));
    SEEDS.with(|s| *s.borrow_mut() = vec![0, 1]);
    let r = emit(&c, &n, &p, &st, &io, &res);
    SEEDS.with(|s| s.borrow_mut().clear());
    TEST_LOOP_LIMIT.with(|l| l.set(None));
    r.unwrap();
    let runs = LAST.with(|l| std::mem::take(&mut *l.borrow_mut()));
    assert_eq!(runs.len(), 2);
    for run in runs {
        assert_eq!(run.ended, "ret", "{run:?}");
        assert!(
            !run.effects.iter().any(|(what, _)| what.contains("discard")),
            "{run:?}"
        );
        let colours: Vec<f32> = run
            .effects
            .iter()
            .filter(|(what, _)| what.contains("storeOutput"))
            .map(|(_, args)| f32::from_bits(*args.last().unwrap() as u32))
            .collect();
        assert_eq!(colours.len(), 4, "{run:?}");
        // v2 counts 1, 2, ... once an iteration: the explicit 128 cap.
        for c in colours {
            assert!((127.0..=129.0).contains(&c), "{c}: {run:?}");
        }
    }
}

/// By default (`loop_limit() == 0`), a finite loop runs uncapped and emits no
/// loop-guard discard or cap truncation.
#[test]
fn default_loop_limit_runs_uncapped_without_counter_cap() {
    use super::bitcode::interp::{LAST, SEEDS};
    let n = native(&latch_loop());
    let isg1 = container::signature(&[], true);
    let osg1 = container::signature(&[target()], false);
    let bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
    let c = Container::parse(&bytes).unwrap();
    let p = ir::build(&n.patched_code(), n.wave64, n.vgprs).unwrap();
    let res = resource::track(&p, &n.layout, n.stage, None).unwrap();
    let io = io::raise(&p, &n).unwrap();
    let st = structure::structure(&p).unwrap();
    assert_eq!(loop_limit(), 0);
    SEEDS.with(|s| *s.borrow_mut() = vec![0]);
    let r = emit(&c, &n, &p, &st, &io, &res);
    SEEDS.with(|s| s.borrow_mut().clear());
    r.unwrap();
    let runs = LAST.with(|l| std::mem::take(&mut *l.borrow_mut()));
    assert_eq!(runs.len(), 1);
    let colours: Vec<f32> = runs[0]
        .effects
        .iter()
        .filter(|(what, _)| what.contains("storeOutput"))
        .map(|(_, args)| f32::from_bits(*args.last().unwrap() as u32))
        .collect();
    assert_eq!(colours, vec![5.0, 5.0, 5.0, 5.0]);
}
