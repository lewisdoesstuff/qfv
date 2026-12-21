//! The translator-review items (`review.rs`) on hand-assembled programs.
//!
//! - `VICTORY_WIDE_SCALAR_LOADS`: `s_buffer_load_dword{,x2,x4,x8,x16}` from a raw view read
//!   four dwords at a time give the dwords one load each gives, also where the view ends inside
//!   a load (those past the end read 0, one by one), on WARP and on the hardware adapter.
//! - The two low bits of an `s_buffer_load`'s immediate offset and of its `soffset` are dropped
//!   each on its own before they are added (from upstream PR #2438), wide or not.

use super::host::{Dispatch, Host, Root, Stride, View};
use super::review::{Item, test_set};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_LGKM: u32 = 0xBF8C_C07F;

/// `s_buffer_load_dword*` of `dwords` into s`sdata`.. from the view in s[12:15], at byte
/// `offset`.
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

/// The loads of the test program: dwords, first SGPR, byte offset in the view.
const LOADS: [(u32, u32, u32); 5] = [
    (16, 16, 4),
    (8, 32, 0x48),
    (4, 40, 0x70),
    (2, 44, 0x84),
    (1, 46, 0x8C),
];

/// One thread: the [`LOADS`] from the raw SRV at table slot 1, each dword stored to the raw UAV
/// at slot 0 in turn.
fn program() -> NativeProgram {
    let mut loads = Vec::new();
    for (dwords, sdata, offset) in LOADS {
        loads.extend(s_buffer_load(dwords, sdata, offset));
    }
    let stored: Vec<(u32, u32)> = LOADS.iter().map(|&(d, s, _)| (s, d)).collect();
    program_of(&loads, &stored)
}

/// One thread: `loads` (from the raw SRV at table slot 1, in s[12:15]; s0 is the first
/// root constant), then the dwords of each (first SGPR, count) of `stored` stored to the raw
/// UAV at slot 0 in turn.
fn program_of(loads: &[u32], stored: &[(u32, u32)]) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0 (the UAV)
        0x3D << 26 | 0x02 << 18 | 12 << 6 | 2,
        125 << 25 | 0x20, // s_load_dwordx4 s[12:15], s[4:5], 0x20 (the SRV)
        S_WAITCNT_LGKM,
    ];
    words.extend(loads);
    words.push(S_WAITCNT_LGKM);
    let mut n = 0;
    for &(sdata, dwords) in stored {
        for k in 0..dwords {
            words.push(0x7E02_0200 | (sdata + k)); // v_mov_b32 v1, s(sdata + k)
            // buffer_store_dword v1, off, s[8:11], 0 offset:4n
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
            entry(ResourceType::Srv, 8, 1),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `native` lowered with the review item `item` on or off, validated by `dxil.dll` when
/// present.
fn lowered(native: &NativeProgram, item: Item, on: bool) -> HostShader {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, native).expect("io::raise");
    let _set = test_set(item, Some(on));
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
    })
    .expect("lower");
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

/// The masks of the program's `rawBufferLoad`s, sorted, from DXC's disassembly (none without
/// DXC).
fn load_masks(shader: &HostShader) -> Option<Vec<u32>> {
    let mut dxc = super::dxc::Dxc::load(super::dxc::Dxc::default_path().as_deref()).ok()?;
    let text = dxc.disassemble(&shader.dxil).ok()?;
    let mut masks: Vec<u32> = text
        .lines()
        .filter(|l| l.contains("@dx.op.rawBufferLoad"))
        .filter_map(|l| l.split(", i8 ").nth(1)?.split(',').next()?.parse().ok())
        .collect();
    masks.sort_unstable();
    Some(masks)
}

#[test]
fn wide_scalar_loads_are_four_dwords_a_load() {
    let native = program();
    let (Some(each), Some(wide)) = (
        load_masks(&lowered(&native, Item::WideScalarLoads, false)),
        load_masks(&lowered(&native, Item::WideScalarLoads, true)),
    ) else {
        eprintln!("no dxcompiler.dll; the loads not counted");
        return;
    };
    assert_eq!(each, vec![1; 31]);
    // 16 + 8 + 4 dwords in 7 loads of four, then 2 and 1.
    let mut want = vec![15; 7];
    want.extend([1, 3]);
    want.sort_unstable();
    assert_eq!(wide, want);
}

#[test]
fn gpu_wide_and_dword_scalar_loads_read_the_same() {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let native = program();
    let forms = [false, true].map(|on| (on, lowered(&native, Item::WideScalarLoads, on)));
    let mut ran = Vec::new();
    for (label, warp) in [("warp", true), ("hardware", false)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let mut runs = 0;
        // The whole view, and views ending inside each load (and inside one of the four-dword
        // parts of the long ones) and on a dword boundary.
        for len in [40u32, 37, 36, 35, 34, 30, 22, 21, 19, 18, 12, 9, 2, 1] {
            let data: Vec<u32> = (0..len).map(|i| 0x1000 + i).collect();
            let mut want = Vec::new();
            for (dwords, _, offset) in LOADS {
                for k in 0..dwords {
                    let at = offset / 4 + k;
                    want.push(if at < len { 0x1000 + at } else { 0 });
                }
            }
            for (on, shader) in &forms {
                let (root, pso) = host
                    .compute_pipeline(shader)
                    .unwrap_or_else(|e| panic!("compute_pipeline: {e}"));
                let ud = vec![0u32; shader.user_data_dwords().max(4) as usize];
                let out = host
                    .dispatch(
                        &root,
                        &pso,
                        &Dispatch {
                            roots: vec![(0, Root::Constants(ud))],
                            views: &[
                                View::RawUav(want.len() as u32),
                                View::Buffer {
                                    data: &data,
                                    stride: Stride::Raw,
                                },
                            ],
                            samplers: &[],
                            groups: [1, 1, 1],
                        },
                    )
                    .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
                assert_eq!(out[0], want, "{label}: view of {len} dwords, wide {on}");
                runs += 1;
            }
        }
        ran.push(format!("{label} {runs} runs"));
    }
    assert!(!ran.is_empty(), "no SM 6.6 device");
    eprintln!("wide and dword scalar loads the same: {}", ran.join(", "));
}

#[test]
fn gpu_scalar_load_offsets_drop_their_low_bits_each_on_its_own() {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    // s_buffer_load_dword s16, s[12:15], s0 offset:3; s17 at offset:7; s[20:23] at offset:7.
    let loads = [0xF420_0406, 3, 0xF420_0446, 7, 0xF428_0506, 7];
    let native = program_of(&loads, &[(16, 1), (17, 1), (20, 4)]);
    let data: Vec<u32> = (0..8).map(|i| 0x1000 + i).collect();
    let mut ran = Vec::new();
    for (label, warp) in [("warp", true), ("hardware", false)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        for on in [false, true] {
            let shader = lowered(&native, Item::WideScalarLoads, on);
            let (root, pso) = host
                .compute_pipeline(&shader)
                .unwrap_or_else(|e| panic!("compute_pipeline: {e}"));
            // soffset 3: bytes 0, 4 and 4.. (not 4, 8: 3 + 3, 3 + 7); soffset 7: 4, 8, 8..
            for (soffset, first) in [(3u32, [0, 1, 1]), (7, [1, 2, 2])] {
                let mut ud = vec![0u32; shader.user_data_dwords().max(4) as usize];
                for u in &shader.user_data {
                    if u.root == RootType::Constants && u.dword == 0 {
                        ud[u.index as usize] = soffset;
                    }
                }
                let out = host
                    .dispatch(
                        &root,
                        &pso,
                        &Dispatch {
                            roots: vec![(0, Root::Constants(ud))],
                            views: &[
                                View::RawUav(6),
                                View::Buffer {
                                    data: &data,
                                    stride: Stride::Raw,
                                },
                            ],
                            samplers: &[],
                            groups: [1, 1, 1],
                        },
                    )
                    .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
                let mut want = vec![0x1000 + first[0], 0x1000 + first[1]];
                want.extend((0..4).map(|k| 0x1000 + first[2] + k));
                assert_eq!(out[0], want, "{label}: soffset {soffset}, wide {on}");
            }
        }
        ran.push(label);
    }
    assert!(!ran.is_empty(), "no SM 6.6 device");
}
