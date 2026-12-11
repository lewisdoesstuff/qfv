//! Wave 13B: `VICTORY_SHADER_NAN_SCRUB` (`lower/nan_scrub.rs`). Off (unset or `0`), the
//! translation, the direct SPIR-V and the cache settings are byte-identical; on, a pixel
//! program's float colours and a float image store go through the bit test (an integer
//! `>=` on the masked bits and a select of 0), in DXIL and in the direct SPIR-V alike.

use super::container::SigElement;
use super::lower::nan_scrub::{TEST_ON, TEST_SPIRV};
use super::*;
use crate::emit_spirv::SpirvLayout;
use crate::native::{ComputeIo, RootParam, StageIo};
use crate::{ResourceType, UsedResource};

/// `SPI_PS_INPUT_ADDR`: PERSP_CENTER.
const PERSP_CENTER: u32 = 1 << 1;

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

fn table() -> RootParam {
    RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data: 0,
        slot: 0,
    }
}

/// A pixel program exporting a level query's results as its colour (values the clean-up
/// cannot fold, `lod_tests`): the image at entry 0 of the table at s0, an immediate sampler.
fn colour_program() -> NativeProgram {
    let words: [u32; 18] = [
        0xBE81_0380, // s_mov_b32 s1, 0
        0xF40C_0200,
        0xFA00_0000, // s_load_dwordx8 s[8:15], s[0:1], 0
        0xBE90_0380, // s_mov_b32 s16, 0
        0xBE91_03FF,
        0x00C0_0000, // s_mov_b32 s17, 0x00c00000
        0xBE92_03FF,
        0x1850_0000, // s_mov_b32 s18, 0x18500000
        0xBE93_0380, // s_mov_b32 s19, 0
        0x7E04_02F0, // v_mov_b32 v2, 0.5
        0x7E06_02F0, // v_mov_b32 v3, 0.5
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xF180_0308,
        0x0082_0602, // image_get_lod v[6:7], v[2:3], s[8:15], s[16:19] dmask:0x3 dim:2D
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xF800_180F,
        0x0706_0706, // exp mrt0 v6, v7, v6, v7 done vm
        0xBF81_0000, // s_endpgm
    ];
    NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 8,
        layout: vec![table()],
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

/// A compute program storing a float made from its thread id to all four channels of the
/// 2D image at entry 0 of the table at s0.
fn image_store_program() -> NativeProgram {
    let words: [u32; 13] = [
        0xBE81_0380, // s_mov_b32 s1, 0
        0xF40C_0200,
        0xFA00_0000, // s_load_dwordx8 s[8:15], s[0:1], 0
        0x7E08_0D00, // v_cvt_f32_u32 v4, v0
        0x7E0A_0304, // v_mov_b32 v5, v4
        0x7E0C_0304, // v_mov_b32 v6, v4
        0x7E0E_0304, // v_mov_b32 v7, v4
        0x7E04_0300, // v_mov_b32 v2, v0
        0x7E06_0300, // v_mov_b32 v3, v0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xF020_0F08,
        0x0002_0402, // image_store v[4:7], v[2:3], s[8:15] dmask:0xf dim:2D
        0xBF81_0000, // s_endpgm
    ];
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![table()],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2,
            threads: [32, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// What a translation of `native` gave, with the switch as `scrub` says (`None`: as the
/// environment has it, unset in tests): the DXIL, the direct SPIR-V (the same lowering
/// written by `emit_spirv::emit_shader`) and the cache settings.
fn translate(native: &NativeProgram, scrub: Option<bool>) -> (Vec<u8>, Vec<u32>, String) {
    let bytes = if native.stage == HwStage::Ps {
        let isg1 = container::signature(&[], true);
        let osg1 = container::signature(&[target()], false);
        crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)])
    } else {
        crate::dxbc::build(&[])
    };
    let c = Container::parse(&bytes).unwrap();
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, None).unwrap();
    let io = io::raise(&p, native).unwrap();
    let st = structure::structure(&p).unwrap();
    TEST_ON.set(scrub);
    let settings = translation_settings();
    let host =
        emit(&c, native, &p, &st, &io, &res).unwrap_or_else(|e| panic!("{scrub:?}: DXIL: {e}"));
    let dxil = host.dxil;
    // The program's immediate samplers at heap slots of their own, as the host gives them.
    let layout = SpirvLayout {
        static_samplers: (0..host.samplers.len() as u32).map(|i| (i, i)).collect(),
        ..Default::default()
    };
    TEST_SPIRV.with(|s| *s.borrow_mut() = Some((layout, None)));
    let spirv = emit(&c, native, &p, &st, &io, &res);
    let words = TEST_SPIRV.with(|s| s.borrow_mut().take().and_then(|(_, out)| out));
    TEST_ON.set(None);
    spirv.unwrap_or_else(|e| panic!("{scrub:?}: SPIR-V lowering: {e}"));
    let words = words
        .expect("the SPIR-V capture ran")
        .unwrap_or_else(|e| panic!("{scrub:?}: SPIR-V: {e}"));
    (dxil, words, settings)
}

/// SPIR-V opcodes the bit test is made of.
const OP_BITCAST: u32 = 124;
const OP_UGREATER_THAN_EQUAL: u32 = 174;
const OP_SELECT: u32 = 169;
const OP_BITWISE_AND: u32 = 199;

/// How many instructions of each opcode in `ops` the module `words` has.
fn spirv_counts(words: &[u32], ops: &[u32]) -> Vec<usize> {
    let mut counts = vec![0; ops.len()];
    let mut i = 5;
    while i < words.len() {
        let (len, op) = ((words[i] >> 16) as usize, words[i] & 0xFFFF);
        if let Some(k) = ops.iter().position(|&o| o == op) {
            counts[k] += 1;
        }
        i += len.max(1);
    }
    counts
}

/// The four opcodes' counts.
fn scrub_ops(words: &[u32]) -> Vec<usize> {
    spirv_counts(
        words,
        &[
            OP_BITCAST,
            OP_BITWISE_AND,
            OP_UGREATER_THAN_EQUAL,
            OP_SELECT,
        ],
    )
}

/// Off (unset and `=0`): nothing in the settings, byte-identical DXIL and SPIR-V. On: the
/// settings say so (the shader cache keys on them), and both forms differ.
fn check(what: &str, native: &NativeProgram) -> (Vec<usize>, Vec<usize>) {
    let (dxil_env, spv_env, set_env) = translate(native, None);
    let (dxil_off, spv_off, set_off) = translate(native, Some(false));
    let (dxil_on, spv_on, set_on) = translate(native, Some(true));
    assert!(!set_env.contains("nan-scrub"), "{what}: {set_env}");
    assert_eq!(set_off, set_env, "{what}: =0 keeps the cache settings");
    assert_eq!(dxil_off, dxil_env, "{what}: =0 DXIL byte-identical");
    assert_eq!(spv_off, spv_env, "{what}: =0 SPIR-V byte-identical");
    assert_eq!(
        set_on,
        format!("{set_off} nan-scrub=1"),
        "{what}: on is keyed apart"
    );
    assert_ne!(dxil_on, dxil_off, "{what}: on changes the DXIL");
    assert_ne!(spv_on, spv_off, "{what}: on changes the SPIR-V");
    (scrub_ops(&spv_off), scrub_ops(&spv_on))
}

#[test]
fn nan_scrub_off_is_byte_identical_and_on_scrubs_colour_exports() {
    let (off, on) = check("colour", &colour_program());
    // Two distinct channel values (v6, v7): at least one bit test each, as integer
    // compares and selects (no float compare a host may fold).
    for (k, name) in ["bitcast", "and", "uge", "select"].iter().enumerate() {
        assert!(
            on[k] >= off[k] + 2,
            "colour {name}: {} off, {} on",
            off[k],
            on[k]
        );
    }
}

#[test]
fn nan_scrub_off_is_byte_identical_and_on_scrubs_float_image_stores() {
    let (off, on) = check("image store", &image_store_program());
    // One distinct value in four channels: at least one bit test.
    for (k, name) in ["bitcast", "and", "uge", "select"].iter().enumerate() {
        assert!(
            on[k] > off[k],
            "image store {name}: {} off, {} on",
            off[k],
            on[k]
        );
    }
}

/// A compute program with no float image store and no colour: nothing to scrub, the same
/// code on or off (only the settings differ).
#[test]
fn nan_scrub_leaves_programs_without_colours_or_image_stores() {
    let mut native = image_store_program();
    // Drop the store (keep `s_endpgm`).
    let mut words: Vec<u32> = native
        .code
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    words.drain(9..12);
    native.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    native.used.clear();
    let (dxil_off, spv_off, _) = translate(&native, Some(false));
    let (dxil_on, spv_on, _) = translate(&native, Some(true));
    assert_eq!(dxil_on, dxil_off);
    assert_eq!(spv_on, spv_off);
}
