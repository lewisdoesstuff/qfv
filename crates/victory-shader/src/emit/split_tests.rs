//! `VICTORY_SPLIT_WIDE_STORES` (`lower/split.rs`): `buffer_store_dwordx{2,3,4}` lowered as one
//! wide `rawBufferStore`, as one store per dword, and regrouped across the wave write the same
//! memory: for lanes that store and lanes that don't, whole and partial waves, elements in a
//! row (where the regrouped stores run) and apart, offsets that are and aren't 16-byte aligned,
//! and stores that end past the view (the dwords in bounds written, the rest dropped). Run on
//! WARP and on the hardware adapter when there is one.
//!
//! The programs are ours, hand-assembled.

use super::host::{Dispatch, Host, Root, View};
use super::lower::split::{Split, TEST_SPLIT};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_LGKM: u32 = 0xBF8C_C07F;

/// VOP2 `op vdst, src0, vsrc1`.
const fn vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (op as u32 & 0x3F) << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}
const V_MUL_U32_U24: u8 = 0x0B;
const V_AND_B32: u8 = 0x1B;
const V_ADD_NC_U32: u8 = 0x25;
/// An inline constant 0..=64.
const fn k(n: u16) -> u16 {
    128 + n
}

/// `buffer_store_dword{,x2,x3,x4} v2.., v15, s[8:11], 0 offen offset:offset`.
fn store(dwords: u32, offset: u32) -> [u32; 2] {
    let op = match dwords {
        1 => 0x1C,
        2 => 0x1D,
        3 => 0x1F,
        _ => 0x1E,
    };
    [0x38 << 26 | op << 18 | 1 << 12 | offset, 0x8002_020F]
}

/// The shape of a test program.
#[derive(Clone, Copy, Debug)]
struct Case {
    threads: u32,
    dwords: u32,
    /// Bytes from one thread's element to the next.
    stride: u32,
    offset: u32,
    /// Only threads with t & 5 != 0 store.
    some: bool,
}

/// One wave32 group: thread t stores `dwords` dwords t+1, t+2, ... at byte `stride` t +
/// `offset` of the raw UAV in s[8:11].
fn program(c: Case) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
        S_WAITCNT_LGKM,
        vop2(V_MUL_U32_U24, 15, k(c.stride as u16), 0), // v15 = stride t
    ];
    for d in 0..4u8 {
        words.push(vop2(V_ADD_NC_U32, 2 + d, k(u16::from(d) + 1), 0)); // v2+d = t + 1 + d
    }
    if c.some {
        words.push(vop2(V_AND_B32, 6, k(5), 0)); // v6 = t & 5
        words.push(0x3E << 25 | 0xD5 << 17 | 6 << 9 | 128); // v_cmpx_ne_u32 exec, 0, v6
    }
    words.extend_from_slice(&store(c.dwords, c.offset));
    words.push(S_ENDPGM);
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
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
            threads: [c.threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `native` lowered with wide stores in the form `split`, validated by `dxil.dll` when present.
fn lowered(native: &NativeProgram, split: Split) -> HostShader {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, native).expect("io::raise");
    let was = TEST_SPLIT.replace(Some(split));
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
    TEST_SPLIT.set(was);
    let lowered = lowered.expect("lower");
    let shader = HostShader {
        stage: HwStage::Cs,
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

/// The masks of the program's `rawBufferStore`s (in order) and its count of `waveReadLaneAt`s, from DXC's
/// disassembly (none without DXC).
fn stores(shader: &HostShader) -> Option<(Vec<u32>, usize)> {
    let mut dxc = super::dxc::Dxc::load(super::dxc::Dxc::default_path().as_deref()).ok()?;
    let text = dxc.disassemble(&shader.dxil).ok()?;
    let mut masks: Vec<u32> = text
        .lines()
        .filter(|l| l.contains("call void @dx.op.rawBufferStore"))
        .filter_map(|l| l.split(", i8 ").nth(1)?.split(',').next()?.parse().ok())
        .collect();
    masks.sort_unstable();
    let reads = text
        .lines()
        .filter(|l| l.contains("call i32 @dx.op.waveReadLaneAt"))
        .count();
    Some((masks, reads))
}

/// What the console leaves in a buffer of `buffer` dwords under a view of `view`: each
/// storing thread's dwords at their places, those at or past the view's end dropped.
fn expected(c: Case, buffer: u32, view: u32) -> Vec<u32> {
    let mut out = vec![0u32; buffer as usize];
    for t in 0..c.threads {
        if c.some && t & 5 == 0 {
            continue;
        }
        for d in 0..c.dwords {
            let at = (c.stride * t + c.offset) / 4 + d;
            if at < view {
                out[at as usize] = t + 1 + d;
            }
        }
    }
    out
}

/// Runs `shader`'s pipeline once on `host` over a raw buffer of `buffer` dwords viewed as its
/// first `view`: the whole buffer after.
fn run(
    host: &Host,
    shader: &HostShader,
    pipeline: &(
        windows::Win32::Graphics::Direct3D12::ID3D12RootSignature,
        windows::Win32::Graphics::Direct3D12::ID3D12PipelineState,
    ),
    buffer: u32,
    view: u32,
) -> Vec<u32> {
    let ud = vec![0u32; shader.user_data_dwords().max(4) as usize];
    let out = host
        .dispatch(
            &pipeline.0,
            &pipeline.1,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUavPart(buffer, view)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    out.into_iter().next().expect("the UAV")
}

#[test]
fn split_stores_are_dword_stores() {
    for dwords in 1..=4 {
        let native = program(Case {
            threads: 64,
            dwords,
            stride: 4 * dwords,
            offset: 4,
            some: true,
        });
        let (Some(wide), Some(each), Some(wave)) = (
            stores(&lowered(&native, Split::Wide)),
            stores(&lowered(&native, Split::Dwords)),
            stores(&lowered(&native, Split::Wave)),
        ) else {
            eprintln!("no dxcompiler.dll; the stores not counted");
            return;
        };
        let n = dwords as usize;
        let all = (1 << dwords) - 1;
        assert_eq!(wide, (vec![all], 0), "{dwords} dwords, wide");
        assert_eq!(each, (vec![1; n], 0), "{dwords} dwords, one store each");
        if dwords == 1 {
            assert_eq!(wave, (vec![1], 0), "one dword, the wave's form");
        } else {
            // n regrouped stores of n reads each, then the wide store where they don't fit.
            let mut want = vec![1; n];
            want.push(all);
            assert_eq!(wave, (want, n * n), "{dwords} dwords, the wave's form");
        }
    }
}

#[test]
fn gpu_split_and_wide_stores_write_the_same_memory() {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut ran = Vec::new();
    for (label, warp) in [("warp", true), ("hardware", false)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let mut cases = 0;
        for threads in [64, 40] {
            for dwords in 2..=4 {
                let strides: &[u32] = if dwords == 4 {
                    &[16]
                } else {
                    &[4 * dwords, 16]
                };
                for &stride in strides {
                    for offset in [0, 4, 8] {
                        for some in [false, true] {
                            let c = Case {
                                threads,
                                dwords,
                                stride,
                                offset,
                                some,
                            };
                            let native = program(c);
                            let forms = [Split::Wide, Split::Dwords, Split::Wave].map(|s| {
                                let shader = lowered(&native, s);
                                let pipeline = host
                                    .compute_pipeline(&shader)
                                    .unwrap_or_else(|e| panic!("compute_pipeline: {e}"));
                                (s, shader, pipeline)
                            });
                            let buffer = 4 * threads + 8;
                            // The whole buffer viewed; the view ending inside a late thread's
                            // element, past its first dword or two; and on a dword no store
                            // starts at.
                            let late = (stride * (threads - 4) + offset) / 4;
                            for view in [buffer, late + 1, late + 2, late + 7] {
                                let want = expected(c, buffer, view);
                                for (form, shader, pipeline) in &forms {
                                    let got = run(&host, shader, pipeline, buffer, view);
                                    assert_eq!(
                                        got, want,
                                        "{label}: {c:?}, view of {view} dwords, {form:?}"
                                    );
                                    cases += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        ran.push(format!("{label} {cases} runs"));
    }
    assert!(!ran.is_empty(), "no SM 6.6 device");
    eprintln!(
        "wide, dword and regrouped stores the same: {}",
        ran.join(", ")
    );
}
