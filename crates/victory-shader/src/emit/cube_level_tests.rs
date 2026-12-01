//! The level a cube sample with explicit gradients reads (`image_sample_d`,
//! `image_sample_d_cl` on a cube), run on the host GPU and WARP.
//!
//! The console's cube face coordinates run over one unit of the face (s
//! and t in [1, 2]), and the gradients are changes of those. The level is
//! log2 of the longer gradient in texels of level 0, and with `_cl` not
//! below the shader's minimum: level = max(log2(max(|ds/dx|, |ds/dy|) *
//! size), clamp). The lowering samples that level directly.
//!
//! Every level of the test cube holds its own number, and the sampler
//! filters linearly between levels, so the red channel each lane reads is
//! the level the hardware took.

use windows::Win32::Graphics::Direct3D12::*;

use super::host::{Dispatch, Host, Root, View};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

/// Face size and levels of the test cube.
const SIZE: u32 = 16;
const LEVELS: u32 = 5;

/// A wave32 program of 32 lanes. Lane `l` samples the middle of face +x
/// (s = t = 1.5, face 0) with gradient (2^(l/8) / SIZE, 0) along x and
/// (0, 2^(l/8) / SIZE) along y, so the level it should read is l / 8. With
/// `clamp`, `image_sample_d_cl` with a minimum level of 2.0. The red
/// channel goes to the buffer at dword 16 of the views table, at lane * 4.
fn program(clamp: bool) -> Vec<u32> {
    let mut w = vec![
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xBE86_0301, // s_mov_b32 s6, s1
        0xBE87_0380, // s_mov_b32 s7, 0
        0xF40C_0302,
        0xFA00_0000, // s_load_dwordx8 s[12:19], s[4:5], 0x0
        0xF408_0203,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[6:7], 0x0
        0xF408_0A02,
        0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
        0x7E02_0D00, // v_cvt_f32_u32 v1, v0
        0x1002_02FF,
        0x3E00_0000, // v_mul_f32 v1, 0.125, v1
        0x7E04_4B01, // v_exp_f32 v2, v1 (2^x)
        0x1004_04FF,
        0x3D80_0000, // v_mul_f32 v2, 1/16, v2
        0x7E06_0280, // v_mov_b32 v3, 0
        0x7E08_0280, // v_mov_b32 v4, 0
        0x7E0A_0302, // v_mov_b32 v5, v2
        0x7E0C_02FF,
        0x3FC0_0000, // v_mov_b32 v6, 1.5
        0x7E0E_02FF,
        0x3FC0_0000, // v_mov_b32 v7, 1.5
        0x7E10_0280, // v_mov_b32 v8, 0 (face +x)
        0x7E12_02F4, // v_mov_b32 v9, 2.0 (the minimum level, with _cl)
        0x3420_0082, // v_lshlrev_b32 v16, 2, v0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    ];
    // image_sample_d[_cl] v[12:15], v[2:9], s[12:19], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_CUBE
    let opcode: u32 = if clamp { 0x23 } else { 0x22 };
    w.extend([0xF000_0000 | opcode << 18 | 0xF << 8 | 3 << 3, 0x0043_0C02]);
    w.extend([
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE070_1000,
        0x800A_0C10, // buffer_store_dword v12, v16, s[40:43], 0 offen
        0xBF81_0000, // s_endpgm
    ]);
    w
}

/// Lowers `words` as a compute program with the views table at s0 (the
/// cube at entry 0, a raw UAV at entry 2) and the samplers table at s1.
fn build(words: &[u32]) -> HostShader {
    let table = |user_data: u8| RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot: user_data,
    };
    let range = |kind, table_offset_dwords, dwords, user_data| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords,
        user_data,
        slot: user_data,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![table(0), table(1)],
        used: vec![
            range(ResourceType::Srv, 0, 8, 0),
            range(ResourceType::Uav, 16, 4, 0),
            range(ResourceType::Sampler, 0, 4, 1),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1,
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
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: Vec::new(),
        record_srvs: Vec::new(),
        half_views: Vec::new(),
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone())
            .expect("DXIL validation failed");
    } else {
        eprintln!("no dxil.dll; validation skipped");
    }
    shader
}

/// The level each of the 32 lanes read, per device that ran (hardware,
/// WARP; each skipped without a device).
fn levels_read(shader: &HostShader) -> Vec<(&'static str, Vec<f32>)> {
    // Level k of every face holds k in red.
    let texels: Vec<[f32; 4]> = (0..6)
        .flat_map(|_| {
            (0..LEVELS).flat_map(|k| {
                let n = ((SIZE >> k).max(1) * (SIZE >> k).max(1)) as usize;
                std::iter::repeat_n([k as f32, 0.0, 0.0, 1.0], n)
            })
        })
        .collect();
    let filler = [[0.0f32; 4]];
    let views = [
        View::CubeLevels(SIZE, LEVELS, &texels),
        View::Texture(1, 1, &filler),
        View::RawUav(32),
    ];
    // Point within a level, linear between levels: the level shows as is.
    let sampler = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_POINT_MIP_LINEAR,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        MaxLOD: f32::MAX,
        ..Default::default()
    };
    let samplers = [sampler];
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::new();
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let (root, pso) = host
            .compute_pipeline(shader)
            .unwrap_or_else(|e| panic!("{label}: compute_pipeline failed: {e}"));
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let words = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &views,
                    samplers: &samplers,
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
        out.push((label, words[0].iter().map(|&w| f32::from_bits(w)).collect()));
    }
    out
}

/// Each lane's level against `want`, within the hardware's level precision
/// (D3D: at least 6 fraction bits; 1/32 here).
fn check(label: &str, read: &[f32], want: impl Fn(usize) -> f32) {
    for (lane, &got) in read.iter().enumerate() {
        let want = want(lane);
        assert!(
            (got - want).abs() <= 1.0 / 32.0,
            "{label}: lane {lane} read level {got}, want {want} (all: {read:?})"
        );
    }
}

#[test]
fn gpu_a_cube_sample_with_gradients_reads_log2_of_their_length_in_texels() {
    let shader = build(&program(false));
    for (label, read) in levels_read(&shader) {
        // log2(2^(l/8) / 16 * 16) = l / 8; the factor 1/ln 2 the lowering
        // once applied made it 1.44 * l / 8.
        check(label, &read, |lane| lane as f32 / 8.0);
    }
}

#[test]
fn gpu_a_cube_sample_with_gradients_keeps_its_minimum_level() {
    let shader = build(&program(true));
    for (label, read) in levels_read(&shader) {
        check(label, &read, |lane| (lane as f32 / 8.0).max(2.0));
    }
}
