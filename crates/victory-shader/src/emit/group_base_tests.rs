//! A translated compute program run in parts ([`super::group_base`]): its
//! group id x is the host's plus the first group the host sets with the
//! part, so each group stores where it does on the console. A hand-assembled
//! program, ours; on the default adapter (`VICTORY_WARP=1`: the software
//! one).

use super::host::{Dispatch, Host, Root, View};
use super::{HostShader, USER_GROUP_BASE, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_LGKM: u32 = 0xBF8C_C07F;

/// A wave32 program of one thread a group: root constants in s0..s3, the
/// table of its raw UAV in s4, the group id x in s5 (`rsrc2` bit 7). It
/// stores the group id x at dword `id - s0` of the UAV.
fn program() -> NativeProgram {
    let words = [
        0xBE86_0304, // s_mov_b32 s6, s4
        0xBE87_0380, // s_mov_b32 s7, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 3,
        125 << 25, // s_load_dwordx4 s[8:11], s[6:7], 0
        S_WAITCNT_LGKM,
        0x7E00_0205, // v_mov_b32 v0, s5
        0x4E02_0000, // v_subrev_nc_u32 v1, s0, v0
        0x341E_0282, // v_lshlrev_b32 v15, 2, v1
        0xE070_1000,
        0x8002_000F, // buffer_store_dword v0, v15, s[8:11], 0 offen
        S_ENDPGM,
    ];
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
            rsrc2: 5 << 1 | 1 << 7, // 5 user SGPRs, then the group id x
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn lowered(native: &NativeProgram) -> HostShader {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, native).expect("io::raise");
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
    })
    .expect("lower");
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: l.dxil,
        user_data: l.user_data,
        samplers: l.samplers,
        static_samplers: Vec::new(),
        root_cbvs: l.root_cbvs,
        root_srvs: l.root_srvs,
        root_uavs: l.root_uavs,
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

/// The program asks the host for its first group, once.
#[test]
fn a_program_reading_its_group_id_asks_for_its_first_group() {
    let shader = lowered(&program());
    let asked: Vec<_> = shader
        .user_data
        .iter()
        .filter(|u| u.root == RootType::Other(USER_GROUP_BASE))
        .collect();
    assert_eq!(asked.len(), 1, "{:?}", shader.user_data);
}

/// Four groups run as a part whose first group is `base`: group g stores
/// `base + g` at dword g (`s0` = `base`), for a direct dispatch (0), the
/// second part of a split one (65,535) and one past the second (131,070).
#[test]
fn gpu_groups_of_a_part_see_their_console_ids() {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let shader = lowered(&program());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 device; not run");
        return;
    };
    let (root, pso) = host.compute_pipeline(&shader).expect("compute pipeline");
    for base in [0u32, 65_535, 131_070] {
        let mut ud = vec![0u32; shader.user_data_dwords() as usize];
        for u in &shader.user_data {
            ud[u.index as usize] = match u.root {
                RootType::Constants => [base, 0, 0, 0][u.dword as usize],
                RootType::Table => 0,
                RootType::Other(USER_GROUP_BASE) => base,
                other => panic!("unexpected user data {other:?}"),
            };
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(4)],
                    samplers: &[],
                    groups: [4, 1, 1],
                },
            )
            .expect("dispatch");
        let want: Vec<u32> = (0..4).map(|g| base + g).collect();
        assert_eq!(out[0][..4], want[..], "first group {base}");
    }
}
