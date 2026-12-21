//! Renderer port 5 (`VICTORY_PORT_CBV=1`, `lower/raw_cbv.rs`): a table's constant buffer read
//! as raw bytes through a raw view in its slot gives the dwords the constant buffer read gives
//! through a constant buffer view, on WARP and on the hardware adapter.

use super::host::{Dispatch, Host, Root, Stride, View};
use super::shader::CONSTANTS_RAW_HERE;
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_LGKM: u32 = 0xBF8C_C07F;

/// The loads: dwords, first SGPR, byte offset in the constant buffer.
pub(super) const LOADS: [(u32, u32, u32); 4] =
    [(16, 16, 0x10), (4, 32, 0x40), (2, 36, 0x58), (1, 38, 0x9C)];

/// `s_buffer_load_dword*` of `dwords` into s`sdata`.. from the view in s[12:15] at `offset`.
fn s_buffer_load(dwords: u32, sdata: u32, offset: u32) -> [u32; 2] {
    let op = match dwords {
        1 => 0x08,
        2 => 0x09,
        4 => 0x0A,
        8 => 0x0B,
        _ => 0x0C,
    };
    [0x3D << 26 | op << 18 | sdata << 6 | 6, 125 << 25 | offset]
}

/// One thread: the [`LOADS`] from the constant buffer at table slot 1, each dword stored to
/// the raw UAV at slot 0 in turn.
pub(super) fn program() -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0 (the UAV)
        0x3D << 26 | 0x02 << 18 | 12 << 6 | 2,
        125 << 25 | 0x20, // s_load_dwordx4 s[12:15], s[4:5], 0x20 (the constant buffer)
        S_WAITCNT_LGKM,
    ];
    for (dwords, sdata, offset) in LOADS {
        words.extend(s_buffer_load(dwords, sdata, offset));
    }
    words.push(S_WAITCNT_LGKM);
    let mut n = 0;
    for (dwords, sdata, _) in LOADS {
        for k in 0..dwords {
            words.push(0x7E02_0200 | (sdata + k)); // v_mov_b32 v1, s(sdata + k)
            words.extend([
                0x38 << 26 | 0x1C << 18 | (4 * n),
                0x80 << 24 | 2 << 16 | 1 << 8,
            ]);
            n += 1;
        }
    }
    words.push(S_ENDPGM);
    let entry = |kind, offset, register| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: offset,
        lower_bound: register,
        stride: 0,
        dwords: 4,
        user_data: 4,
        slot: 1,
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![
            entry(ResourceType::Uav, 0, 0),
            entry(ResourceType::Cbv, 8, 0),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `native` lowered with `VICTORY_PORT_CBV` mode `mode` (0 off, 1 raw, 2 aligned), validated by `dxil.dll` when present.
pub(super) fn lowered(native: &NativeProgram, mode: u8) -> HostShader {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, native).expect("io::raise");
    CONSTANTS_RAW_HERE.set(Some(mode));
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
    CONSTANTS_RAW_HERE.set(None);
    let lowered = lowered.expect("lower");
    let shader = HostShader {
        stage: native.stage,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
        record_srvs: Vec::new(),
        half_views: Vec::new(),
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    shader
}

#[test]
fn gpu_table_constant_buffers_read_as_raw_bytes_give_what_they_did() {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let native = program();
    let (before, after) = (lowered(&native, 0), lowered(&native, 1));
    assert_ne!(
        before.dxil, after.dxil,
        "the switch changes the translation"
    );
    let data: Vec<u32> = (0..64u32)
        .map(|i| 0x0101_0101u32.wrapping_mul(i + 3) ^ 0x4000_0000)
        .collect();
    let mut want = Vec::new();
    for (dwords, _, offset) in LOADS {
        want.extend((0..dwords).map(|k| data[(offset / 4 + k) as usize]));
    }
    let mut ran = Vec::new();
    for (label, warp) in [("warp", true), ("hardware", false)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        for (raw, shader) in [(false, &before), (true, &after)] {
            let (root, pso) = host
                .compute_pipeline(shader)
                .unwrap_or_else(|e| panic!("compute_pipeline: {e}"));
            let ud = vec![0u32; shader.user_data_dwords().max(4) as usize];
            let constants = if raw {
                View::Buffer {
                    data: &data,
                    stride: Stride::Raw,
                }
            } else {
                View::Cbv(&data)
            };
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(ud))],
                        views: &[View::RawUav(want.len() as u32), constants],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
            assert_eq!(out[0], want, "{label}: raw {raw}");
        }
        ran.push(label);
    }
    assert!(!ran.is_empty(), "no SM 6.6 device");
}

/// `VICTORY_PORT_CBV=aligned`: the constant buffer view starts rows early (the host's on 256
/// bytes below the title's address), the shader adds the rows `t<SLOT_CBV_ROWS>` gives for its
/// slot, and reads the dwords it read without the switch from a view at their own place.
#[test]
fn gpu_aligned_constant_buffers_read_from_rows_early_give_what_they_did() {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let native = program();
    let (before, after) = (lowered(&native, 0), lowered(&native, 2));
    assert!(
        after.root_srvs.contains(&super::SLOT_CBV_ROWS),
        "{:?}",
        after.root_srvs
    );
    let data: Vec<u32> = (0..64u32)
        .map(|i| 0x0202_0303u32.wrapping_mul(i + 5) ^ 0x2000_0000)
        .collect();
    let mut want = Vec::new();
    for (dwords, _, offset) in LOADS {
        want.extend((0..dwords).map(|k| data[(offset / 4 + k) as usize]));
    }
    let mut ran = Vec::new();
    for (label, warp) in [("warp", true), ("hardware", false)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        // Rows early 0 (without the switch), then every row offset 0-15 with it.
        let cases = std::iter::once((&before, 0u32)).chain((0..16).map(|e| (&after, e)));
        for (shader, early) in cases {
            let mut view: Vec<u32> = (0..4 * early).map(|i| 0xdead_0000 | i).collect();
            view.extend(&data);
            let (root, pso) = host
                .compute_pipeline(shader)
                .unwrap_or_else(|e| panic!("compute_pipeline: {e}"));
            let ud = vec![0u32; shader.user_data_dwords().max(4) as usize];
            let mut roots = vec![(0, Root::Constants(ud))];
            if !std::ptr::eq(shader, &before) {
                // Slot 1 holds the constant buffer.
                roots.push((
                    1,
                    Root::View {
                        srv: true,
                        data: vec![0, early, 0, 0],
                    },
                ));
            }
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots,
                        views: &[View::RawUav(want.len() as u32), View::Cbv(&view)],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
            assert_eq!(out[0], want, "{label}: rows early {early}");
        }
        ran.push(label);
    }
    assert!(!ran.is_empty(), "no SM 6.6 device");
}

/// The other ways a constant buffer is read: `s_buffer_load` at an offset in an SGPR (`soffset`,
/// the dword-at-a-time `cbuffer_dword` lowering) and a per-lane `buffer_load` through the
/// constant buffer's descriptor (an indexed array). Stores what each read, in order.
fn program_dynamic() -> NativeProgram {
    let mut native = program();
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0 (the UAV)
        0x3D << 26 | 0x02 << 18 | 12 << 6 | 2,
        125 << 25 | 0x20, // s_load_dwordx4 s[12:15], s[4:5], 0x20 (the constant buffer)
        S_WAITCNT_LGKM,
        // s_buffer_load_dword s16, s[12:15], s0 (soffset s0, offset 0)
        0x3D << 26 | 0x08 << 18 | 16 << 6 | 6,
        0,
        // s_buffer_load_dwordx4 s[20:23], s[12:15], s0 offset:0x10
        0x3D << 26 | 0x0A << 18 | 20 << 6 | 6,
        0x10,
        // buffer_load_dword v2, off, s[12:15], 0 offset:0x24
        0x38 << 26 | 0x0C << 18 | 0x24,
        0x80 << 24 | 3 << 16 | 2 << 8,
        // buffer_load_dword v3, off, s[12:15], 0 offset:0x34
        0x38 << 26 | 0x0C << 18 | 0x34,
        0x80 << 24 | 3 << 16 | 3 << 8,
        0xBF8C_0000, // s_waitcnt 0
    ];
    let mut n = 0;
    for sreg in [16, 20, 21, 22, 23] {
        words.push(0x7E02_0200 | sreg); // v_mov_b32 v1, s(sreg)
        words.extend([
            0x38 << 26 | 0x1C << 18 | (4 * n),
            0x80 << 24 | 2 << 16 | 1 << 8,
        ]);
        n += 1;
    }
    for vreg in [2u32, 3] {
        words.extend([
            0x38 << 26 | 0x1C << 18 | (4 * n),
            0x80 << 24 | 2 << 16 | vreg << 8,
        ]);
        n += 1;
    }
    words.push(S_ENDPGM);
    native.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    native
}

/// `VICTORY_PORT_CBV=aligned` on the other read forms ([`program_dynamic`]): at every row offset
/// 0-15 the reads give what they gave without the switch from a view at the bytes' own place,
/// on WARP and on the hardware adapter.
#[test]
fn gpu_aligned_constant_buffers_read_every_way_at_every_row_offset() {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let native = program_dynamic();
    let (before, after) = (lowered(&native, 0), lowered(&native, 2));
    assert!(after.root_srvs.contains(&super::SLOT_CBV_ROWS));
    let data: Vec<u32> = (0..64u32)
        .map(|i| 0x0303_0505u32.wrapping_mul(i + 7) ^ 0x1000_0000)
        .collect();
    let soffset = 0x8u32;
    let want: Vec<u32> = [
        soffset,
        soffset + 0x10,
        soffset + 0x14,
        soffset + 0x18,
        soffset + 0x1C,
        0x24,
        0x34,
    ]
    .iter()
    .map(|&b| data[(b / 4) as usize])
    .collect();
    let mut ran = Vec::new();
    for (label, warp) in [("warp", true), ("hardware", false)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let cases = std::iter::once((&before, 0u32)).chain((0..16).map(|e| (&after, e)));
        for (shader, early) in cases {
            let mut view: Vec<u32> = (0..4 * early).map(|i| 0xbeef_0000 | i).collect();
            view.extend(&data);
            let (root, pso) = host
                .compute_pipeline(shader)
                .unwrap_or_else(|e| panic!("compute_pipeline: {e}"));
            let mut ud = vec![0u32; shader.user_data_dwords().max(4) as usize];
            for u in &shader.user_data {
                if u.root == RootType::Constants && u.dword == 0 {
                    ud[u.index as usize] = soffset;
                }
            }
            let mut roots = vec![(0, Root::Constants(ud))];
            if !std::ptr::eq(shader, &before) {
                roots.push((
                    1,
                    Root::View {
                        srv: true,
                        data: vec![0, early, 0, 0],
                    },
                ));
            }
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots,
                        views: &[View::RawUav(want.len() as u32), View::Cbv(&view)],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
            assert_eq!(out[0], want, "{label}: rows early {early}");
        }
        ran.push(label);
    }
    assert!(!ran.is_empty(), "no SM 6.6 device");
}
