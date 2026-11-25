//! A sampler the code picks from immediate ones by control flow (the
//! title's `PS_TexturedLit` and deferred programs: clamp or wrap
//! addressing on a uniform branch), lowered to DXIL and validated by
//! `dxil.dll` when present.

use super::{lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

/// Clamp to the last texel on x, y and z (`0x92`) or wrap (0): the two
/// immediate samplers the title picks between.
const CLAMP: [u32; 4] = [0x92, 0x00C0_0000, 0x1850_0000, 0];
const WRAP: [u32; 4] = [0, 0x00C0_0000, 0x1850_0000, 0];

/// Thread group 0 samples with `CLAMP`, the others with `WRAP`: the image
/// at entry 0 of the table at s0 at (lane, lane), stored to the buffer at
/// dword 16 of the table, at lane * 4.
const CHOSEN_SAMPLER_WAVE32: &[u32] = &[
    0xBE84_0300, // s_mov_b32 s4, s0
    0xBE85_0380, // s_mov_b32 s5, 0
    0xF40C_0302,
    0xFA00_0000, // s_load_dwordx8 s[12:19], s[4:5], 0x0
    0xF408_0A02,
    0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
    0x7E04_0D00, // v_cvt_f32_u32 v2, v0
    0x7E06_0302, // v_mov_b32 v3, v2
    0x3420_0082, // v_lshlrev_b32 v16, 2, v0
    0xBF06_8002, // s_cmp_eq_u32 s2, 0
    0xBF85_0007, // s_cbranch_scc1 -> clamp
    0xBE88_0380, // s_mov_b32 s8, 0
    0xBE89_03FF,
    0x00C0_0000, // s_mov_b32 s9, 0x00c00000
    0xBE8A_03FF,
    0x1850_0000, // s_mov_b32 s10, 0x18500000
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xBF82_0006, // s_branch -> join
    0xB008_0092, // clamp: s_movk_i32 s8, 0x92
    0xBE89_03FF,
    0x00C0_0000, // s_mov_b32 s9, 0x00c00000
    0xBE8A_03FF,
    0x1850_0000, // s_mov_b32 s10, 0x18500000
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xBF8C_C07F, // join: s_waitcnt lgkmcnt(0)
    0xF09C_0F08,
    0x0043_0C02, // image_sample_lz v[12:15], v[2:3], s[12:19], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xE070_1000,
    0x800A_0C10, // buffer_store_dword v12, v16, s[40:43], 0 offen
    0xBF81_0000, // s_endpgm
];

#[test]
fn a_sampler_chosen_by_control_flow_samples_through_each() {
    let words = CHOSEN_SAMPLER_WAVE32;
    let range = |kind, table_offset_dwords, dwords| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords,
        user_data: 0,
        slot: 0,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![
            range(ResourceType::Srv, 0, 8),
            range(ResourceType::Uav, 16, 4),
        ],
        // Two user SGPRs, then the group id x in s2.
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1 | 1 << 7,
            threads: [32, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    let lowered = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        geometry: None,
    })
    .expect("lower");
    // Each choice is a static sampler of its own (D3D12 takes no range of
    // them), the wrap one met first on the join's arms.
    assert_eq!(lowered.samplers, vec![WRAP, CLAMP]);
    assert_eq!(lowered.nonuniform_handles, 0);
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut lowered.dxil.clone())
            .expect("DXIL validation failed");
    } else {
        eprintln!("no dxil.dll; validation skipped");
    }
}
