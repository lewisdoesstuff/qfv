//! `VICTORY_MESH_COUNTS` (`lower/mesh_counts.rs`): a mesh program that ends as the title's do
//! (the counts as scalars, the allocation request from thread 0 inside a branch, 1 and 1 with
//! a culled primitive for counts out of range) draws exactly its primitives with its own
//! counts, as with the declared maxima; and the counts it passes are its own.
//!
//! The program is ours, hand-assembled around the title's own epilogue.

use super::HostShader;
use super::review::{Item, test_set};
use super::test_host::{Draw, Host, Operand, calls, check_spirv, white};
use crate::native::{HwStage, NativeProgram, StageIo};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// Target width and height.
const SIZE: (u32, u32) = (32, 16);
/// Groups drawn; group 4's counts are out of range (no primitives).
const GROUPS: u32 = 6;

/// Primitives of group `g`: 4, 12, 20 or 28; none for group 4.
fn prims(g: u32) -> u32 {
    if g == 4 { 0 } else { 4 + 8 * (g & 3) }
}

/// A wave64 mesh program of 128 threads, two console waves: group `g` (v5 of the first lane,
/// times 128) has [`prims`] primitives and 64 more vertices; thread `t` < 32 of row `c`
/// (thread 32 c + t) is corner `c` of primitive `t`, whose vertices are t, 32 + t and 64 + t: a
/// right triangle of legs 1.5 pixels at pixel (t, 2 g), which covers that pixel's center alone.
/// The counts and exports are the title's own epilogue (`MS_VS_CascadeShadows_*`,
/// db875f50a166bd91 from 0x374), which reads the vertex count from s22, the primitive count
/// from s28, the primitive from v5 and the position from v1-v4.
fn program() -> NativeProgram {
    let mut words: Vec<u32> = vec![
        0xBEFE_04C1, // s_mov_b64 exec, -1
        0xD765_0000,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v0, -1, 0
        0xD766_0000,
        0x0002_00C1, // v_mbcnt_hi_u32_b32 v0, -1, v0
        0x9381_FF03,
        0x0004_0018, // s_bfe_u32 s1, s3, 0x40018 (the wave)
        0xD746_0000,
        0x0401_0C01, // v_lshl_add_u32 v0, s1, 6, v0 (the thread)
        0x7E00_0505, // v_readfirstlane_b32 s0, v5
        0x900C_8700, // s_lshr_b32 s12, s0, 7 (the group)
        0x871C_830C, // s_and_b32 s28, s12, 3
        0x8F1C_831C, // s_lshl_b32 s28, s28, 3
        0x811C_841C, // s_add_i32 s28, s28, 4
        0xBF06_840C, // s_cmp_eq_u32 s12, 4
        0x851C_1C80, // s_cselect_b32 s28, 0, s28
        0x8116_C01C, // s_add_i32 s22, s28, 64
        0x3610_009F, // v_and_b32 v8, 31, v0 (t)
        0x2C0E_0085, // v_lshrrev_b32 v7, 5, v0 (c)
        0x7D84_0E81, // v_cmp_eq_u32 vcc, 1, v7
        0xD501_0009,
        0x01A9_0680, // v_cndmask_b32 v9, 0, 3, vcc
        0x3414_1081, // v_lshlrev_b32 v10, 1, v8
        0x4A14_130A, // v_add_nc_u32 v10, v10, v9 (2 x)
        0x7D84_0E82, // v_cmp_eq_u32 vcc, 2, v7
        0xD501_0009,
        0x01A9_0680, // v_cndmask_b32 v9, 0, 3, vcc
        0x8F0D_820C, // s_lshl_b32 s13, s12, 2
        0x4A16_120D, // v_add_nc_u32 v11, s13, v9 (2 y)
        0x7E14_0D0A, // v_cvt_f32_u32 v10, v10
        0x7E16_0D0B, // v_cvt_f32_u32 v11, v11
        0x1002_14FF,
        0x3D00_0000, // v_mul_f32 v1, 1/32, v10
        0x0602_02F3, // v_add_f32 v1, -1.0, v1
        0x1004_16FF,
        0xBD80_0000, // v_mul_f32 v2, -1/16, v11
        0x0604_04F2, // v_add_f32 v2, 1.0, v2
        0x7E06_02F0, // v_mov_b32 v3, 0.5
        0x7E08_02F2, // v_mov_b32 v4, 1.0
        0x160A_10FF,
        0x0010_0401, // v_mul_u32_u24 v5, 0x100401, v8
        0x4A0A_0AFF,
        0x0400_8000, // v_add_nc_u32 v5, 32 << 10 | 64 << 20, v5
    ];
    // The title's epilogue, as it is.
    words.extend([
        0xBF06_8016, // s_cmp_eq_u32 s22, 0
        0xB00E_0080, // s_movk_i32 s14, 0x80
        0x8580_807E,
        0xBF06_801C,
        0x8582_807E,
        0xBF0A_160E,
        0x8584_807E,
        0xBF0A_1C0E,
        0x8586_807E,
        0x8880_0200,
        0x8882_0604,
        0x8880_0002,
        0xD501_0006,
        0x0001_0280,
        0x7E00_0506,
        0x8700_0081,
        0xBF06_8100,
        0xBE80_047E,
        0x8582_807E,
        0xD501_0006,
        0x0009_0216,
        0xD501_0007,
        0x0009_021C,
        0x8984_C102,
        0x7E0C_0506,
        0x7E0E_0507,
        0x7DA4_0080, // v_cmpx_eq_u32 exec, 0, v0
        0xBF88_000D, // s_cbranch_execz
        0x8F07_8C07,
        0x8AEA_027E,
        0x8806_0607,
        0xBEFC_0306, // s_mov_b32 m0, s6
        0xBF90_0009, // s_sendmsg MSG_GS_ALLOC_REQ
        0xBF8C_0000,
        0xBF87_0006,
        0xBF8A_0000,
        0x7E0C_7081,
        0xF800_08C0,
        0x0000_0000,
        0xF800_0941,
        0x0000_0006,
        0xBF8C_FF0F,
        0xBEFE_0400,
        0xBF8A_0000,
        0x7D88_001C,
        0x8780_046A,
        0xBE86_2400,
        0xBF88_0012,
        0xD548_0006,
        0x0229_1505,
        0xD548_0007,
        0x0229_2905,
        0x3610_0AFF,
        0x0000_03FF,
        0x7D86_0C16,
        0xD4C3_0002,
        0x0002_0E16,
        0xD4C3_0000,
        0x0002_1016,
        0x8882_026A,
        0x8880_0200,
        0xD501_0005,
        0x0001_FF05,
        0x8000_0000,
        0xF800_0941,
        0x0000_0005, // exp prim, v5
        0xBF8C_FF0F,
        0xBEFE_0406,
        0x7D88_0016,
        0x8780_046A,
        0xBE80_2400,
        0xBF88_0002,
        0xF800_08CF,
        0x0403_0201, // exp pos0, v1, v2, v3, v4 done
        S_ENDPGM,
    ]);
    NativeProgram {
        stage: HwStage::Ms,
        wave64: true,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Ms(crate::native::MeshIo {
            outputs: vec![],
            clip_cntl: 0,
            threads: 128,
            max_vertices: 128,
            max_primitives: 128,
            topology: 2,
            lds_bytes: 0,
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// [`program`] translated with its own counts (`on`) or the declared maxima.
fn translated(on: bool) -> HostShader {
    use super::container::{SigElement, signature};
    use crate::dxbc::{Container, FourCC};
    let native = program();
    let position = SigElement {
        name: "SV_Position".into(),
        index: 0,
        kind: 3,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 15,
        half: false,
    };
    let osg1 = signature(&[position], false);
    let psg1 = signature(&[], false);
    let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1), (FourCC::PSG1, &psg1)]);
    let c = Container::parse(&bytes).expect("container");
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    let _set = test_set(Item::MeshCounts, Some(on));
    let shader = super::emit(&c, &native, &p, &st, &io, &res).expect("translated");
    check_spirv(&shader);
    shader
}

#[test]
fn mesh_programs_pass_their_own_counts() {
    let counts = |on| calls(&translated(on), "setMeshOutputCounts");
    let maximum = [168, 128, 128].map(Operand::Int).to_vec();
    let (maxima, own) = (counts(false), counts(true));
    assert_eq!(maxima, std::slice::from_ref(&maximum));
    assert_eq!(own.len(), 1);
    assert_ne!(own[0], maximum);
}

#[test]
fn gpu_mesh_programs_with_their_own_counts_draw_the_same() {
    let Some(host) = Host::new() else { return };
    let (w, h) = SIZE;
    // Pixel (t, 2 g) for each primitive t of each group g, nothing else.
    let mut want = vec![false; (w * h) as usize];
    for g in 0..GROUPS {
        for t in 0..prims(g) {
            want[(2 * g * w + t) as usize] = true;
        }
    }
    let rows = |d: &[bool]| -> Vec<String> {
        d.chunks(w as usize)
            .map(|r| r.iter().map(|&x| if x { '#' } else { '.' }).collect())
            .collect()
    };
    let ps = white();
    for on in [false, true] {
        let texels = host.draw(&[&translated(on), &ps], &Draw::MeshGroups(GROUPS), SIZE);
        let got: Vec<bool> = texels.iter().map(|t| t[3] != 0.0).collect();
        assert_eq!(rows(&got), rows(&want), "own counts {on}");
    }
}
