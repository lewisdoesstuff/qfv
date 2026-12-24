//! Tests of the tracing over hand-assembled programs, waterfall loops among them.

use super::*;
use crate::native::RootType::*;

const S_ENDPGM: u32 = 0xBF81_0000;

fn track_words(words: &[u32], layout: &[RootParam], stage: HwStage) -> Resources {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = crate::ir::build(&code, false, 256).unwrap();
    track(&p, layout, stage, lanes(&p).as_ref()).unwrap()
}

/// `p` as one lane runs it, if it structures.
fn lanes(p: &Program) -> Option<Structured> {
    crate::structure::structure(p).ok()
}

fn param(root: RootType, user_data: u8, sgprs: u32) -> RootParam {
    RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot: 0,
    }
}

fn at(param: usize, offset: u32) -> Address {
    Address {
        param,
        offset,
        dynamic: None,
    }
}

#[test]
fn table_descriptors_are_loaded_from_their_range() {
    let r = track_words(
        &[
            0xBE82_0309, // s_mov_b32 s2, s9
            0xBE89_0380, // s_mov_b32 s9, 0
            0xBE83_0380, // s_mov_b32 s3, 0
            0xF408_0204,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[8:9], null
            0xF40C_0001,
            0xFA00_0000, // s_load_dwordx8 s[0:7], s[2:3], null
            0xF080_0F08,
            0x0040_0002, // image_sample v[0:3], v[2:3], s[0:7], s[8:11]
            S_ENDPGM,
        ],
        &[param(Table, 8, 1), param(Table, 9, 1)],
        HwStage::Ps,
    );
    assert_eq!(r.scalar, [((0, 3), at(0, 0)), ((0, 4), at(1, 0))]);
    let roles: Vec<_> = r.descriptors.iter().map(|d| (d.role, &d.source)).collect();
    assert_eq!(
        roles,
        [
            (
                Role::Resource,
                &Source::Loaded {
                    load: (0, 4),
                    first: 0
                }
            ),
            (
                Role::Sampler,
                &Source::Loaded {
                    load: (0, 3),
                    first: 0
                }
            ),
        ]
    );
}

#[test]
fn root_descriptors_are_built_in_code() {
    let r = track_words(
        &[
            0x8801_FF0B,
            0x0010_0000, // s_or_b32 s1, s11, 0x100000
            0xBE80_030A, // s_mov_b32 s0, s10
            0xBE82_03C1, // s_mov_b32 s2, -1
            0xBE83_03FF,
            0x1101_4FAC, // s_mov_b32 s3, 0x11014fac
            0xF430_0000,
            0xFA00_0000, // s_buffer_load_dwordx16 s[0:15], s[0:3], null
            S_ENDPGM,
        ],
        &[param(Descriptor, 10, 2)],
        HwStage::Vs,
    );
    assert_eq!(
        r.descriptors[0].source,
        Source::Built {
            address: at(0, 0),
            bits: 0x10_0000,
            words: [u32::MAX, 0x1101_4FAC]
        }
    );
    assert_eq!(
        r.params.iter().map(|p| (p.1, p.2)).collect::<Vec<_>>(),
        [(0, 0), (0, 1)]
    );
}

#[test]
fn heap_indices_from_root_constants_in_a_merged_stage() {
    // User data starts at s8: the constant (index 6) is s14, the heap
    // (index 10) s18.
    let code = [
        0x8F08_850E, // s_lshl_b32 s8, s14, 5
        0xBE93_0380, // s_mov_b32 s19, 0
        0xF408_0209,
        0x1000_0000, // s_load_dwordx4 s[8:11], s[18:19], s8
        0xE000_2000,
        0x8002_0400, // buffer_load_format_x v4, v0, s[8:11], 0 idxen
        S_ENDPGM,
    ];
    let r = track_words(
        &code,
        &[param(Constants, 6, 1), param(ResourceHeap, 10, 1)],
        HwStage::Ms,
    );
    let index = r.params.iter().find(|p| p.1 == 0).unwrap().0;
    let shift = r.scalar[0].1.dynamic.unwrap();
    assert_eq!(r.scalar[0].1.param, 1);
    // The computed term is the shifted constant, not the constant itself.
    assert_ne!(shift, index);
    assert_eq!(
        r.descriptors[0].source,
        Source::Loaded {
            load: (0, 2),
            first: 0
        }
    );
    assert!(r.root_indexed_views.is_empty());
    let table = RootParam {
        slot: 7,
        ..param(Table, 10, 1)
    };
    let indexed = track_words(&code, &[param(Constants, 6, 1), table], HwStage::Ms);
    assert_eq!(
        indexed.root_indexed_views,
        [RootIndexedView {
            table_slot: 7,
            constant_slot: 0,
            constant_dword: 0,
            byte_offset: 0,
            shift: 5,
        }]
    );
    let nonconstant = track_words(&code, &[param(Table, 6, 1), table], HwStage::Ms);
    assert!(nonconstant.root_indexed_views.is_empty());
}

#[test]
fn spilled_sgprs_are_followed_through_vgpr_lanes() {
    let r = track_words(
        &[
            0xD761_0000,
            0x0001_0609, // v_writelane_b32 v0, s9, 3
            0xD760_0002,
            0x0001_0700, // v_readlane_b32 s2, v0, 3
            0xBE83_0380, // s_mov_b32 s3, 0
            0xF40C_0001,
            0xFA00_0020, // s_load_dwordx8 s[0:7], s[2:3], 0x20
            S_ENDPGM,
        ],
        &[param(Table, 9, 1)],
        HwStage::Ps,
    );
    assert_eq!(r.scalar, [((0, 3), at(0, 0x20))]);
}

#[test]
fn descriptors_joined_by_control_flow_are_traced_per_edge() {
    let r = track_words(
        &[
            0xBE82_0309, // s_mov_b32 s2, s9
            0xBE83_0380, // s_mov_b32 s3, 0
            0xBF06_8001, // s_cmp_eq_u32 s1, 0
            0xBF85_0003, // s_cbranch_scc1 -> 0x1c
            0xF408_0001,
            0xFA00_0000, // s_load_dwordx4 s[0:3], s[2:3], null
            0xBF82_0002, // s_branch -> 0x24
            0xF408_0001,
            0xFA00_0010, // 0x1c: s_load_dwordx4 s[0:3], s[2:3], 0x10
            0xF420_0100,
            0xFA00_0000, // 0x24: s_buffer_load_dword s4, s[0:3], null
            S_ENDPGM,
        ],
        &[param(Table, 9, 1)],
        HwStage::Ps,
    );
    let Source::Phi { args, .. } = &r.descriptors[0].source else {
        panic!("{:?}", r.descriptors)
    };
    let offsets: Vec<_> = args
        .iter()
        .map(|a| match a {
            Source::Loaded { load, .. } => r.scalar.iter().find(|s| s.0 == *load).unwrap().1.offset,
            a => panic!("{a:?}"),
        })
        .collect();
    assert_eq!(offsets.len(), 2);
    assert!(
        offsets.contains(&0) && offsets.contains(&0x10),
        "{offsets:?}"
    );
}

/// Two paths add an index to one table in the code and meet before one load
/// (hair `CS_InterpolateStrands`): the join is the computed term, counted
/// from the `s_getpc_b64`.
#[test]
fn two_paths_into_one_code_table_load() {
    let r = track_words(
        &[
            0xBE82_1F00, // 0x00: s_getpc_b64 s[2:3]
            0x8002_FF02,
            0x0000_0040, // s_add_u32 s2, s2, 0x40
            0x8203_8003, // s_addc_u32 s3, s3, 0
            0xBF06_8001, // 0x10: s_cmp_eq_u32 s1, 0
            0xBF85_0005, // 0x14: s_cbranch_scc1 -> 0x2c
            0xD70F_0457,
            0x0000_054A, // 0x18: v_add_co_u32 v87, s4, v74, s2
            0xD528_0458,
            0x0010_0680, // v_add_co_ci_u32 v88, s4, 0, s3, s4
            0xBF82_0004, // 0x28: s_branch -> 0x3c
            0xD70F_0457,
            0x0000_054B, // 0x2c: v_add_co_u32 v87, s4, v75, s2
            0xD528_0458,
            0x0010_0680, // v_add_co_ci_u32 v88, s4, 0, s3, s4
            0xDC34_8000,
            0x577D_0057, // 0x3c: global_load_dwordx2 v[87:88], v[87:88], null
            S_ENDPGM,
        ],
        &[],
        HwStage::Cs,
    );
    assert_eq!(r.scalar.len(), 1);
    let a = r.scalar[0].1;
    assert_eq!((a.param, a.offset), (CODE, 0));
    assert!(
        a.dynamic.is_some(),
        "the join is the computed term, the byte in the code"
    );
}

/// An address into a table in the code computed per lane and taken from
/// the first lane (`avgLuminanceCompute` `ColorDownsample`): the per-lane
/// sum carries the `s_getpc_b64` base, so the first-lane read is looked
/// through and the lane's index is the computed term. (A first-lane read
/// of an index alone stays the computed term itself; see
/// `the_console_waterfall_over_a_first_lane_offset_is_one`.)
#[test]
fn a_code_table_address_taken_from_the_first_lane() {
    let r = track_words(
        &[
            0xBE82_1F00, // 0x00: s_getpc_b64 s[2:3]
            0xD70F_0457,
            0x0000_054A, // v_add_co_u32 v87, s4, v74, s2
            0xD528_0458,
            0x0010_0680, // v_add_co_ci_u32 v88, s4, 0, s3, s4
            0x7E0C_0557, // v_readfirstlane_b32 s6, v87
            0x7E0E_0558, // v_readfirstlane_b32 s7, v88
            0xF400_0203,
            0xFA00_0000, // s_load_dword s8, s[6:7], 0x0
            S_ENDPGM,
        ],
        &[],
        HwStage::Cs,
    );
    assert_eq!(r.scalar.len(), 1);
    let a = r.scalar[0].1;
    assert_eq!((a.param, a.offset), (CODE, 4));
    assert!(a.dynamic.is_some(), "the lane's index is the computed term");
}

#[test]
fn a_descriptor_kept_per_lane_is_its_load_and_needs_no_waterfall() {
    // The console compiler's way with a descriptor it joins per lane:
    // the dwords go to VGPRs and come back from the first lane. Every
    // lane holds the one load's dwords, so the descriptor is that load
    // (`lane_copied`), and no waterfall is asked for.
    let mut words = vec![
        0xBE82_0309, // s_mov_b32 s2, s9
        0xBE83_0380, // s_mov_b32 s3, 0
        0xF40C_0001,
        0xFA00_0000, // s_load_dwordx8 s[0:7], s[2:3], null
    ];
    // v_mov_b32 v10.., s0..; v_readfirstlane_b32 s16.., v10..
    words.extend((0..8).map(|k| 0x7E00_0200 | (10 + k) << 17 | k));
    words.extend((0..8).map(|k| 0x7E00_0400 | (16 + k) << 17 | (0x100 + 10 + k)));
    words.extend([
        0xF000_1700,
        0x0004_0D06, // image_load v[13:15], v6, s[16:23]
        S_ENDPGM,
    ]);
    let r = track_words(&words, &[param(Table, 9, 1)], HwStage::Ps);
    let load = (0, 2);
    assert_eq!(r.scalar, [(load, at(0, 0))]);
    let sources: Vec<_> = r.descriptors.iter().map(|d| &d.source).collect();
    assert_eq!(sources, [&Source::Loaded { load, first: 0 }]);
    assert_eq!(r.lane_copied, [load]);
    assert_eq!(r.waterfall, Waterfall::default());
}

#[test]
fn loads_at_one_first_lane_offset_have_one_address() {
    // Two loads of the table entry at the offset v4 holds, each with
    // its own first-lane read, as the console compiler loads a
    // descriptor again wherever it needs it: one address, by which
    // lowering knows them for the same descriptor.
    let r = track_words(
        &[
            0xBE82_0309, // s_mov_b32 s2, s9
            0xBE83_0380, // s_mov_b32 s3, 0
            0x7E08_0504, // v_readfirstlane_b32 s4, v4
            0xF40C_0201,
            0x0800_0000, // s_load_dwordx8 s[8:15], s[2:3], s4
            0x7E0A_0504, // v_readfirstlane_b32 s5, v4
            0xF40C_0401,
            0x0A00_0000, // s_load_dwordx8 s[16:23], s[2:3], s5
            0xF000_1700,
            0x0004_0D06, // image_load v[13:15], v6, s[16:23]
            S_ENDPGM,
        ],
        &[param(Table, 9, 1)],
        HwStage::Ps,
    );
    let [(_, a), (_, b)] = r.scalar[..] else {
        panic!("{:?}", r.scalar)
    };
    assert_eq!(a, b);
    assert_eq!((a.param, a.offset), (0, 0));
    assert!(
        a.dynamic.is_some(),
        "the lane's offset is the computed term"
    );
}

#[test]
fn descriptors_selected_by_scc_are_traced_per_outcome() {
    // Two buffer descriptors loaded from the table at s9 and one
    // picked with s_cselect_b64 per half, as the compiler makes a
    // conditional choice of resources without a branch.
    let r = track_words(
        &[
            0xBE8C_0309, // s_mov_b32 s12, s9
            0xBE8D_0380, // s_mov_b32 s13, 0
            0xF408_0006,
            0xFA00_0000, // s_load_dwordx4 s[0:3], s[12:13], null
            0xF408_0106,
            0xFA00_0010, // s_load_dwordx4 s[4:7], s[12:13], 0x10
            0xBF06_800E, // s_cmp_eq_u32 s14, 0
            0x8588_0400, // s_cselect_b64 s[8:9], s[0:1], s[4:5]
            0x858A_0602, // s_cselect_b64 s[10:11], s[2:3], s[6:7]
            0xF420_0404,
            0xFA00_0000, // s_buffer_load_dword s16, s[8:11], null
            S_ENDPGM,
        ],
        &[param(Table, 9, 1)],
        HwStage::Ps,
    );
    let Source::Select { args, .. } = &r.descriptors[0].source else {
        panic!("{:?}", r.descriptors)
    };
    // SCC set picks the first operand.
    assert_eq!(
        args[..],
        [
            Source::Loaded {
                load: (0, 2),
                first: 0
            },
            Source::Loaded {
                load: (0, 3),
                first: 0
            },
        ]
    );
    assert_eq!(r.scalar, [((0, 2), at(0, 0)), ((0, 3), at(0, 0x10))]);
}

#[test]
fn a_selection_that_mixes_two_descriptors_fails() {
    // The high half picked from the first load whatever SCC is: when
    // clear, the descriptor is half of one load and half of the other.
    let code: Vec<u8> = [
        0xBE8C_0309, // s_mov_b32 s12, s9
        0xBE8D_0380, // s_mov_b32 s13, 0
        0xF408_0006,
        0xFA00_0000, // s_load_dwordx4 s[0:3], s[12:13], null
        0xF408_0106,
        0xFA00_0010, // s_load_dwordx4 s[4:7], s[12:13], 0x10
        0xBF06_800E, // s_cmp_eq_u32 s14, 0
        0x8588_0400, // s_cselect_b64 s[8:9], s[0:1], s[4:5]
        0x858A_0202, // s_cselect_b64 s[10:11], s[2:3], s[2:3]
        0xF420_0404,
        0xFA00_0000, // s_buffer_load_dword s16, s[8:11], null
        S_ENDPGM,
    ]
    .iter()
    .flat_map(|w: &u32| w.to_le_bytes())
    .collect();
    let p = crate::ir::build(&code, false, 256).unwrap();
    let err = track(&p, &[param(Table, 9, 1)], HwStage::Ps, lanes(&p).as_ref()).unwrap_err();
    assert_eq!(
        err,
        ShaderError::Unsupported {
            offset: 36,
            what: "a descriptor changed after loading"
        }
    );
}

#[test]
fn untraceable_addresses_fail_with_a_reason() {
    let code: Vec<u8> = [0xF408_0001, 0xFA00_0000, S_ENDPGM] // s_load_dwordx4 s[0:3], s[2:3]
        .iter()
        .flat_map(|w: &u32| w.to_le_bytes())
        .collect();
    let p = crate::ir::build(&code, false, 256).unwrap();
    let err = track(&p, &[param(Table, 9, 1)], HwStage::Ps, lanes(&p).as_ref()).unwrap_err();
    assert_eq!(
        err,
        ShaderError::Unsupported {
            offset: 0,
            what: "an address in an SGPR that is no root parameter"
        }
    );
}

/// A waterfall loop over an image descriptor each lane loads from the
/// table at s0 (wave32, assembled with llvm-mc for gfx1030): lane i
/// reads entry i with two `global_load_dwordx4`, the loop reads the
/// first active lane's descriptor into s[12:19], samples with the lanes
/// whose descriptor it is, and repeats for the others. The sampler comes
/// from the table at s1; the result goes to LDS so the sample is needed.
pub(crate) const WATERFALL_FETCHED_WAVE32: &[u32] = &[
    0xBE84_0300, // s_mov_b32 s4, s0
    0xBE85_0380, // s_mov_b32 s5, 0
    0xBE86_0301, // s_mov_b32 s6, s1
    0xBE87_0380, // s_mov_b32 s7, 0
    0x3402_0085, // v_lshlrev_b32 v1, 5, v0
    0xDC38_8000,
    0x0404_0001, // global_load_dwordx4 v[4:7], v1, s[4:5]
    0xDC38_8010,
    0x0804_0001, // global_load_dwordx4 v[8:11], v1, s[4:5] offset:16
    0xF408_0203,
    0xFA00_0000, // s_load_dwordx4 s[8:11], s[6:7], 0x0
    0x7E04_0D00, // v_cvt_f32_u32 v2, v0
    0x7E06_0302, // v_mov_b32 v3, v2
    0xBF8C_0070, // s_waitcnt vmcnt(0) lgkmcnt(0)
    0xBE94_037E, // s_mov_b32 s20, exec_lo
    0x7E18_0504, // 0x3c: v_readfirstlane_b32 s12, v4
    0x7E1A_0505, // v_readfirstlane_b32 s13, v5
    0x7E1C_0506, // v_readfirstlane_b32 s14, v6
    0x7E1E_0507, // v_readfirstlane_b32 s15, v7
    0x7E20_0508, // v_readfirstlane_b32 s16, v8
    0x7E22_0509, // v_readfirstlane_b32 s17, v9
    0x7E24_050A, // v_readfirstlane_b32 s18, v10
    0x7E26_050B, // v_readfirstlane_b32 s19, v11
    0xD4E2_0015,
    0x0002_080C, // v_cmp_eq_u64_e64 s21, s[12:13], v[4:5]
    0xD4E2_0016,
    0x0002_0C0E, // v_cmp_eq_u64_e64 s22, s[14:15], v[6:7]
    0x8715_1615, // s_and_b32 s21, s21, s22
    0xD4E2_0016,
    0x0002_1010, // v_cmp_eq_u64_e64 s22, s[16:17], v[8:9]
    0x8715_1615, // s_and_b32 s21, s21, s22
    0xD4E2_0016,
    0x0002_1412, // v_cmp_eq_u64_e64 s22, s[18:19], v[10:11]
    0x8715_1615, // s_and_b32 s21, s21, s22
    0xBE95_3C15, // s_and_saveexec_b32 s21, s21
    0xBF80_0000, // s_nop 0
    0xF09C_0F08,
    0x0043_0C02, // image_sample_lz v[12:15], v[2:3], s[12:19], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x897E_157E, // s_xor_b32 exec_lo, exec_lo, s21
    0xBF89_FFE6, // s_cbranch_execnz -> 0x3c
    0xBEFE_0314, // s_mov_b32 exec_lo, s20
    0xD834_0000,
    0x0000_0C00, // ds_write_b32 v0, v12
    0xBF81_0000, // s_endpgm
];

/// [`WATERFALL_FETCHED_WAVE32`] in wave64: 64-bit lane masks.
pub(crate) const WATERFALL_FETCHED_WAVE64: &[u32] = &[
    0xBE84_0300, // s_mov_b32 s4, s0
    0xBE85_0380, // s_mov_b32 s5, 0
    0xBE86_0301, // s_mov_b32 s6, s1
    0xBE87_0380, // s_mov_b32 s7, 0
    0x3402_0085, // v_lshlrev_b32 v1, 5, v0
    0xDC38_8000,
    0x0404_0001, // global_load_dwordx4 v[4:7], v1, s[4:5]
    0xDC38_8010,
    0x0804_0001, // global_load_dwordx4 v[8:11], v1, s[4:5] offset:16
    0xF408_0203,
    0xFA00_0000, // s_load_dwordx4 s[8:11], s[6:7], 0x0
    0x7E04_0D00, // v_cvt_f32_u32 v2, v0
    0x7E06_0302, // v_mov_b32 v3, v2
    0xBF8C_0070, // s_waitcnt vmcnt(0) lgkmcnt(0)
    0xBE94_047E, // s_mov_b64 s[20:21], exec
    0x7E18_0504, // 0x3c: v_readfirstlane_b32 s12, v4
    0x7E1A_0505, // v_readfirstlane_b32 s13, v5
    0x7E1C_0506, // v_readfirstlane_b32 s14, v6
    0x7E1E_0507, // v_readfirstlane_b32 s15, v7
    0x7E20_0508, // v_readfirstlane_b32 s16, v8
    0x7E22_0509, // v_readfirstlane_b32 s17, v9
    0x7E24_050A, // v_readfirstlane_b32 s18, v10
    0x7E26_050B, // v_readfirstlane_b32 s19, v11
    0xD4E2_0016,
    0x0002_080C, // v_cmp_eq_u64_e64 s[22:23], s[12:13], v[4:5]
    0xD4E2_0018,
    0x0002_0C0E, // v_cmp_eq_u64_e64 s[24:25], s[14:15], v[6:7]
    0x8796_1816, // s_and_b64 s[22:23], s[22:23], s[24:25]
    0xD4E2_0018,
    0x0002_1010, // v_cmp_eq_u64_e64 s[24:25], s[16:17], v[8:9]
    0x8796_1816, // s_and_b64 s[22:23], s[22:23], s[24:25]
    0xD4E2_0018,
    0x0002_1412, // v_cmp_eq_u64_e64 s[24:25], s[18:19], v[10:11]
    0x8796_1816, // s_and_b64 s[22:23], s[22:23], s[24:25]
    0xBE96_2416, // s_and_saveexec_b64 s[22:23], s[22:23]
    0xBF80_0000, // s_nop 0
    0xF09C_0F08,
    0x0043_0C02, // image_sample_lz v[12:15], v[2:3], s[12:19], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x89FE_167E, // s_xor_b64 exec, exec, s[22:23]
    0xBF89_FFE6, // s_cbranch_execnz -> 0x3c
    0xBEFE_0414, // s_mov_b64 exec, s[20:21]
    0xD834_0000,
    0x0000_0C00, // ds_write_b32 v0, v12
    0xBF81_0000, // s_endpgm
];

/// The same waterfall over one of two image descriptors loaded from the
/// table at s0, picked per lane by `v_cndmask_b32` (lanes below 16 take
/// the first).
pub(crate) const WATERFALL_PICKED_WAVE32: &[u32] = &[
    0xBE84_0300, // s_mov_b32 s4, s0
    0xBE85_0380, // s_mov_b32 s5, 0
    0xBE86_0301, // s_mov_b32 s6, s1
    0xBE87_0380, // s_mov_b32 s7, 0
    0xF40C_0602,
    0xFA00_0000, // s_load_dwordx8 s[24:31], s[4:5], 0x0
    0xF40C_0802,
    0xFA00_0020, // s_load_dwordx8 s[32:39], s[4:5], 0x20
    0xF408_0203,
    0xFA00_0000, // s_load_dwordx4 s[8:11], s[6:7], 0x0
    0x7E04_0D00, // v_cvt_f32_u32 v2, v0
    0x7E06_0302, // v_mov_b32 v3, v2
    0x7D88_0090, // v_cmp_gt_u32 vcc_lo, 16, v0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x7E08_0218, // v_mov_b32 v4, s24
    0x0208_0820, // v_cndmask_b32 v4, s32, v4, vcc_lo
    0x7E0A_0219, // v_mov_b32 v5, s25
    0x020A_0A21, // v_cndmask_b32 v5, s33, v5, vcc_lo
    0x7E0C_021A, // v_mov_b32 v6, s26
    0x020C_0C22, // v_cndmask_b32 v6, s34, v6, vcc_lo
    0x7E0E_021B, // v_mov_b32 v7, s27
    0x020E_0E23, // v_cndmask_b32 v7, s35, v7, vcc_lo
    0x7E10_021C, // v_mov_b32 v8, s28
    0x0210_1024, // v_cndmask_b32 v8, s36, v8, vcc_lo
    0x7E12_021D, // v_mov_b32 v9, s29
    0x0212_1225, // v_cndmask_b32 v9, s37, v9, vcc_lo
    0x7E14_021E, // v_mov_b32 v10, s30
    0x0214_1426, // v_cndmask_b32 v10, s38, v10, vcc_lo
    0x7E16_021F, // v_mov_b32 v11, s31
    0x0216_1627, // v_cndmask_b32 v11, s39, v11, vcc_lo
    0xBE94_037E, // s_mov_b32 s20, exec_lo
    0x7E18_0504, // 0x7c: v_readfirstlane_b32 s12, v4
    0x7E1A_0505, // v_readfirstlane_b32 s13, v5
    0x7E1C_0506, // v_readfirstlane_b32 s14, v6
    0x7E1E_0507, // v_readfirstlane_b32 s15, v7
    0x7E20_0508, // v_readfirstlane_b32 s16, v8
    0x7E22_0509, // v_readfirstlane_b32 s17, v9
    0x7E24_050A, // v_readfirstlane_b32 s18, v10
    0x7E26_050B, // v_readfirstlane_b32 s19, v11
    0xD4E2_0015,
    0x0002_080C, // v_cmp_eq_u64_e64 s21, s[12:13], v[4:5]
    0xD4E2_0016,
    0x0002_0C0E, // v_cmp_eq_u64_e64 s22, s[14:15], v[6:7]
    0x8715_1615, // s_and_b32 s21, s21, s22
    0xD4E2_0016,
    0x0002_1010, // v_cmp_eq_u64_e64 s22, s[16:17], v[8:9]
    0x8715_1615, // s_and_b32 s21, s21, s22
    0xD4E2_0016,
    0x0002_1412, // v_cmp_eq_u64_e64 s22, s[18:19], v[10:11]
    0x8715_1615, // s_and_b32 s21, s21, s22
    0xBE95_3C15, // s_and_saveexec_b32 s21, s21
    0xBF80_0000, // s_nop 0
    0xF09C_0F08,
    0x0043_0C02, // image_sample_lz v[12:15], v[2:3], s[12:19], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x897E_157E, // s_xor_b32 exec_lo, exec_lo, s21
    0xBF89_FFE6, // s_cbranch_execnz -> 0x7c
    0xBEFE_0314, // s_mov_b32 exec_lo, s20
    0xD834_0000,
    0x0000_0C00, // ds_write_b32 v0, v12
    0xBF81_0000, // s_endpgm
];

/// The waterfall loop of [`WATERFALL_PICKED_WAVE32`] over one of two
/// image descriptors loaded from the table at s0, chosen by control flow
/// as the compiler lowers an if/else on a per-lane condition: lanes below
/// 16 move the first into v[4:11], the others the second, each arm
/// skipped when no lane takes it. The sample goes to the buffer at dword
/// 16 of the table, at lane * 4.
pub(crate) const WATERFALL_JOINED_WAVE32: &[u32] = &[
    0xBE84_0300, // s_mov_b32 s4, s0
    0xBE85_0380, // s_mov_b32 s5, 0
    0xBE86_0301, // s_mov_b32 s6, s1
    0xBE87_0380, // s_mov_b32 s7, 0
    0xF40C_0602,
    0xFA00_0000, // s_load_dwordx8 s[24:31], s[4:5], 0x0
    0xF40C_0802,
    0xFA00_0020, // s_load_dwordx8 s[32:39], s[4:5], 0x20
    0xF408_0203,
    0xFA00_0000, // s_load_dwordx4 s[8:11], s[6:7], 0x0
    0xF408_0A02,
    0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
    0x7E04_0D00, // v_cvt_f32_u32 v2, v0
    0x7E06_0302, // v_mov_b32 v3, v2
    0x3420_0082, // v_lshlrev_b32 v16, 2, v0
    0x7D88_0090, // v_cmp_gt_u32 vcc_lo, 16, v0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xBE94_3C6A, // s_and_saveexec_b32 s20, vcc_lo
    0x8914_147E, // s_xor_b32 s20, exec_lo, s20
    0xBF88_0008, // s_cbranch_execz -> 0x70
    0x7E08_0218, // v_mov_b32 v4, s24
    0x7E0A_0219, // v_mov_b32 v5, s25
    0x7E0C_021A, // v_mov_b32 v6, s26
    0x7E0E_021B, // v_mov_b32 v7, s27
    0x7E10_021C, // v_mov_b32 v8, s28
    0x7E12_021D, // v_mov_b32 v9, s29
    0x7E14_021E, // v_mov_b32 v10, s30
    0x7E16_021F, // v_mov_b32 v11, s31
    0xBE94_3D14, // 0x70: s_or_saveexec_b32 s20, s20
    0x897E_147E, // s_xor_b32 exec_lo, exec_lo, s20
    0xBF88_0008, // s_cbranch_execz -> 0x9c
    0x7E08_0220, // v_mov_b32 v4, s32
    0x7E0A_0221, // v_mov_b32 v5, s33
    0x7E0C_0222, // v_mov_b32 v6, s34
    0x7E0E_0223, // v_mov_b32 v7, s35
    0x7E10_0224, // v_mov_b32 v8, s36
    0x7E12_0225, // v_mov_b32 v9, s37
    0x7E14_0226, // v_mov_b32 v10, s38
    0x7E16_0227, // v_mov_b32 v11, s39
    0x887E_147E, // 0x9c: s_or_b32 exec_lo, exec_lo, s20
    0xBE97_037E, // s_mov_b32 s23, exec_lo
    0x7E18_0504, // 0xa4: v_readfirstlane_b32 s12, v4
    0x7E1A_0505, // v_readfirstlane_b32 s13, v5
    0x7E1C_0506, // v_readfirstlane_b32 s14, v6
    0x7E1E_0507, // v_readfirstlane_b32 s15, v7
    0x7E20_0508, // v_readfirstlane_b32 s16, v8
    0x7E22_0509, // v_readfirstlane_b32 s17, v9
    0x7E24_050A, // v_readfirstlane_b32 s18, v10
    0x7E26_050B, // v_readfirstlane_b32 s19, v11
    0xD4E2_0015,
    0x0002_080C, // v_cmp_eq_u64_e64 s21, s[12:13], v[4:5]
    0xD4E2_0016,
    0x0002_0C0E, // v_cmp_eq_u64_e64 s22, s[14:15], v[6:7]
    0x8715_1615, // s_and_b32 s21, s21, s22
    0xD4E2_0016,
    0x0002_1010, // v_cmp_eq_u64_e64 s22, s[16:17], v[8:9]
    0x8715_1615, // s_and_b32 s21, s21, s22
    0xD4E2_0016,
    0x0002_1412, // v_cmp_eq_u64_e64 s22, s[18:19], v[10:11]
    0x8715_1615, // s_and_b32 s21, s21, s22
    0xBE95_3C15, // s_and_saveexec_b32 s21, s21
    0xBF80_0000, // s_nop 0
    0xF09C_0F08,
    0x0043_0C02, // image_sample_lz v[12:15], v[2:3], s[12:19], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x897E_157E, // s_xor_b32 exec_lo, exec_lo, s21
    0xBF89_FFE6, // s_cbranch_execnz -> 0xa4
    0xBEFE_0317, // s_mov_b32 exec_lo, s23
    0xE070_1000,
    0x800A_0C10, // buffer_store_dword v12, v16, s[40:43], 0 offen
    0xBF81_0000, // s_endpgm
];

/// The console compiler's waterfall (the title's ray-tracing
/// resolve and others): each lane holds its entry's byte offset in the
/// table at s0 (v7 = (lane & 1) * 32); the loop reads the first active
/// lane's offset, narrows EXEC to the lanes with the same one
/// (`v_cmpx_eq_u32`), loads that entry with `s_load_dwordx8` and samples,
/// then drops those lanes (`s_andn2_wrexec_b32`). The sample goes to the
/// buffer at dword 16 of the table, at lane * 4.
pub(crate) const WATERFALL_INDEXED_WAVE32: &[u32] = &[
    0xBE84_0300, // s_mov_b32 s4, s0
    0xBE85_0380, // s_mov_b32 s5, 0
    0xBE86_0301, // s_mov_b32 s6, s1
    0xBE87_0380, // s_mov_b32 s7, 0
    0xF408_0203,
    0xFA00_0000, // s_load_dwordx4 s[8:11], s[6:7], 0x0
    0xF408_0A02,
    0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
    0x7E04_0D00, // v_cvt_f32_u32 v2, v0
    0x7E06_0302, // v_mov_b32 v3, v2
    0x3420_0082, // v_lshlrev_b32 v16, 2, v0
    0x360E_0081, // v_and_b32 v7, 1, v0
    0x340E_0E85, // v_lshlrev_b32 v7, 5, v7
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xBE97_037E, // s_mov_b32 s23, exec_lo
    0xBE95_037E, // s_mov_b32 s21, exec_lo
    0x7E28_0507, // 0x40: v_readfirstlane_b32 s20, v7
    0x7DA4_0E14, // v_cmpx_eq_u32 exec_lo, s20, v7
    0xF40C_0302,
    0x2800_0000, // s_load_dwordx8 s[12:19], s[4:5], s20
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF09C_0F08,
    0x0043_0C02, // image_sample_lz v[12:15], v[2:3], s[12:19], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xBE95_4715, // s_andn2_wrexec_b32 s21, s21
    0xBF89_FFF6, // s_cbranch_execnz -> 0x40
    0xBEFE_0317, // s_mov_b32 exec_lo, s23
    0xE070_1000,
    0x800A_0C10, // buffer_store_dword v12, v16, s[40:43], 0 offen
    0xBF81_0000, // s_endpgm
];

#[test]
fn the_console_waterfall_over_a_first_lane_offset_is_one() {
    let r = waterfall(WATERFALL_INDEXED_WAVE32, false).unwrap();
    let image = r
        .descriptors
        .iter()
        .find(|d| d.role == Role::Resource)
        .unwrap();
    let Source::Loaded { load, first: 0 } = image.source else {
        panic!("{:?}", image.source)
    };
    let (_, address) = r.scalar.iter().find(|s| s.0 == load).unwrap();
    assert!(address.dynamic.is_some(), "{address:?}");
    assert_eq!(r.waterfall.compares.len(), 1);
    assert_eq!(r.waterfall.reads.len(), 1);
    assert_eq!(r.waterfall.loads, [load]);
}

/// The console compiler's two waterfall loops, one in the other, for an
/// image and a sampler that are both per lane (the title's
/// ray-tracing resolve): each lane holds its image entry's byte offset
/// in the table at s0 (v7 = (lane & 1) * 32) and its sampler entry's in
/// the table at s1 (v8 = ((lane >> 1) & 1) * 16). The outer loop reads
/// the first remaining lane's sampler offset and narrows EXEC to the
/// lanes with the same; the inner loop does the same with the image
/// offset, loads both entries and samples; the latch gives EXEC back to
/// the outer loop's lanes and drops them. The sample goes to the buffer
/// at dword 16 of the image table, at lane * 4.
pub(crate) const WATERFALL_NESTED_WAVE32: &[u32] = &[
    0xBE84_0300, // s_mov_b32 s4, s0
    0xBE85_0380, // s_mov_b32 s5, 0
    0xBE86_0301, // s_mov_b32 s6, s1
    0xBE87_0380, // s_mov_b32 s7, 0
    0xF408_0A02,
    0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
    0x7E04_0D00, // v_cvt_f32_u32 v2, v0
    0x7E06_0302, // v_mov_b32 v3, v2
    0x3420_0082, // v_lshlrev_b32 v16, 2, v0
    0x360E_0081, // v_and_b32 v7, 1, v0
    0x340E_0E85, // v_lshlrev_b32 v7, 5, v7
    0x2C10_0081, // v_lshrrev_b32 v8, 1, v0
    0x3610_1081, // v_and_b32 v8, 1, v8
    0x3410_1084, // v_lshlrev_b32 v8, 4, v8
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xBE97_037E, // s_mov_b32 s23, exec_lo
    0xBE98_037E, // s_mov_b32 s24, exec_lo
    0x7E36_0508, // 0x44: v_readfirstlane_b32 s27, v8
    0x7DA4_101B, // v_cmpx_eq_u32 exec_lo, s27, v8
    0xBE99_037E, // s_mov_b32 s25, exec_lo
    0xBE9A_037E, // s_mov_b32 s26, exec_lo
    0x7E28_0507, // 0x54: v_readfirstlane_b32 s20, v7
    0x7DA4_0E14, // v_cmpx_eq_u32 exec_lo, s20, v7
    0xF408_0203,
    0x3600_0000, // s_load_dwordx4 s[8:11], s[6:7], s27
    0xF40C_0302,
    0x2800_0000, // s_load_dwordx8 s[12:19], s[4:5], s20
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF09C_0F08,
    0x0043_0C02, // image_sample_lz v[12:15], v[2:3], s[12:19], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xBE9A_471A, // s_andn2_wrexec_b32 s26, s26
    0xBF89_FFF4, // s_cbranch_execnz -> 0x54
    0xBEFE_0319, // s_mov_b32 exec_lo, s25
    0xBE98_4718, // s_andn2_wrexec_b32 s24, s24
    0xBF89_FFED, // s_cbranch_execnz -> 0x44
    0xBEFE_0317, // s_mov_b32 exec_lo, s23
    0xE070_1000,
    0x800A_0C10, // buffer_store_dword v12, v16, s[40:43], 0 offen
    0xBF81_0000, // s_endpgm
];

#[test]
fn the_console_waterfalls_over_an_image_and_a_sampler_offset_are_one() {
    let r = waterfall(WATERFALL_NESTED_WAVE32, false).unwrap();
    assert_eq!(r.waterfall.compares.len(), 2, "{:?}", r.waterfall);
    assert_eq!(r.waterfall.reads.len(), 2);
    assert_eq!(r.waterfall.loads.len(), 2);
}

/// [`WATERFALL_JOINED_WAVE32`] with other sources on each path: lanes
/// below 16 load table entry (lane & 1) with two `global_load_dwordx4`,
/// the others pick per lane with `v_cndmask_b32` (lanes below 24 the
/// first entry, the rest the second).
pub(crate) const WATERFALL_JOINED_MIXED_WAVE32: &[u32] = &[
    0xBE84_0300, // s_mov_b32 s4, s0
    0xBE85_0380, // s_mov_b32 s5, 0
    0xBE86_0301, // s_mov_b32 s6, s1
    0xBE87_0380, // s_mov_b32 s7, 0
    0xF40C_0602,
    0xFA00_0000, // s_load_dwordx8 s[24:31], s[4:5], 0x0
    0xF40C_0802,
    0xFA00_0020, // s_load_dwordx8 s[32:39], s[4:5], 0x20
    0xF408_0203,
    0xFA00_0000, // s_load_dwordx4 s[8:11], s[6:7], 0x0
    0xF408_0A02,
    0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
    0x7E04_0D00, // v_cvt_f32_u32 v2, v0
    0x7E06_0302, // v_mov_b32 v3, v2
    0x3420_0082, // v_lshlrev_b32 v16, 2, v0
    0x3602_0081, // v_and_b32 v1, 1, v0
    0x3402_0285, // v_lshlrev_b32 v1, 5, v1
    0x7D88_0090, // v_cmp_gt_u32 vcc_lo, 16, v0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xBE94_3C6A, // s_and_saveexec_b32 s20, vcc_lo
    0x8914_147E, // s_xor_b32 s20, exec_lo, s20
    0xBF88_0004, // s_cbranch_execz -> 0x68
    0xDC38_8000,
    0x0404_0001, // global_load_dwordx4 v[4:7], v1, s[4:5]
    0xDC38_8010,
    0x0804_0001, // global_load_dwordx4 v[8:11], v1, s[4:5] offset:16
    0xBE94_3D14, // 0x68: s_or_saveexec_b32 s20, s20
    0x897E_147E, // s_xor_b32 exec_lo, exec_lo, s20
    0xBF88_0011, // s_cbranch_execz -> 0xb8
    0x7D88_0098, // v_cmp_gt_u32 vcc_lo, 24, v0
    0x7E08_0218, // v_mov_b32 v4, s24
    0x0208_0820, // v_cndmask_b32 v4, s32, v4, vcc_lo
    0x7E0A_0219, // v_mov_b32 v5, s25
    0x020A_0A21, // v_cndmask_b32 v5, s33, v5, vcc_lo
    0x7E0C_021A, // v_mov_b32 v6, s26
    0x020C_0C22, // v_cndmask_b32 v6, s34, v6, vcc_lo
    0x7E0E_021B, // v_mov_b32 v7, s27
    0x020E_0E23, // v_cndmask_b32 v7, s35, v7, vcc_lo
    0x7E10_021C, // v_mov_b32 v8, s28
    0x0210_1024, // v_cndmask_b32 v8, s36, v8, vcc_lo
    0x7E12_021D, // v_mov_b32 v9, s29
    0x0212_1225, // v_cndmask_b32 v9, s37, v9, vcc_lo
    0x7E14_021E, // v_mov_b32 v10, s30
    0x0214_1426, // v_cndmask_b32 v10, s38, v10, vcc_lo
    0x7E16_021F, // v_mov_b32 v11, s31
    0x0216_1627, // v_cndmask_b32 v11, s39, v11, vcc_lo
    0x887E_147E, // 0xb8: s_or_b32 exec_lo, exec_lo, s20
    0xBE97_037E, // s_mov_b32 s23, exec_lo
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x7E18_0504, // 0xc4: v_readfirstlane_b32 s12, v4
    0x7E1A_0505, // v_readfirstlane_b32 s13, v5
    0x7E1C_0506, // v_readfirstlane_b32 s14, v6
    0x7E1E_0507, // v_readfirstlane_b32 s15, v7
    0x7E20_0508, // v_readfirstlane_b32 s16, v8
    0x7E22_0509, // v_readfirstlane_b32 s17, v9
    0x7E24_050A, // v_readfirstlane_b32 s18, v10
    0x7E26_050B, // v_readfirstlane_b32 s19, v11
    0xD4E2_0015,
    0x0002_080C, // v_cmp_eq_u64_e64 s21, s[12:13], v[4:5]
    0xD4E2_0016,
    0x0002_0C0E, // v_cmp_eq_u64_e64 s22, s[14:15], v[6:7]
    0x8715_1615, // s_and_b32 s21, s21, s22
    0xD4E2_0016,
    0x0002_1010, // v_cmp_eq_u64_e64 s22, s[16:17], v[8:9]
    0x8715_1615, // s_and_b32 s21, s21, s22
    0xD4E2_0016,
    0x0002_1412, // v_cmp_eq_u64_e64 s22, s[18:19], v[10:11]
    0x8715_1615, // s_and_b32 s21, s21, s22
    0xBE95_3C15, // s_and_saveexec_b32 s21, s21
    0xBF80_0000, // s_nop 0
    0xF09C_0F08,
    0x0043_0C02, // image_sample_lz v[12:15], v[2:3], s[12:19], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x897E_157E, // s_xor_b32 exec_lo, exec_lo, s21
    0xBF89_FFE6, // s_cbranch_execnz -> 0xc4
    0xBEFE_0317, // s_mov_b32 exec_lo, s23
    0xE070_1000,
    0x800A_0C10, // buffer_store_dword v12, v16, s[40:43], 0 offen
    0xBF81_0000, // s_endpgm
];

/// A waterfall loop whose descriptor changes on each pass: v[4:11] holds
/// the first table entry on entry and the second after every pass, so
/// the first lane's dwords are phis of the loop header.
pub(crate) const WATERFALL_LOOPED_WAVE32: &[u32] = &[
    0xBE84_0300, // s_mov_b32 s4, s0
    0xBE85_0380, // s_mov_b32 s5, 0
    0xBE86_0301, // s_mov_b32 s6, s1
    0xBE87_0380, // s_mov_b32 s7, 0
    0xF40C_0602,
    0xFA00_0000, // s_load_dwordx8 s[24:31], s[4:5], 0x0
    0xF40C_0802,
    0xFA00_0020, // s_load_dwordx8 s[32:39], s[4:5], 0x20
    0xF408_0203,
    0xFA00_0000, // s_load_dwordx4 s[8:11], s[6:7], 0x0
    0xF408_0A02,
    0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
    0x7E04_0D00, // v_cvt_f32_u32 v2, v0
    0x7E06_0302, // v_mov_b32 v3, v2
    0x3420_0082, // v_lshlrev_b32 v16, 2, v0
    0x7E08_0218, // v_mov_b32 v4, s24
    0x7E0A_0219, // v_mov_b32 v5, s25
    0x7E0C_021A, // v_mov_b32 v6, s26
    0x7E0E_021B, // v_mov_b32 v7, s27
    0x7E10_021C, // v_mov_b32 v8, s28
    0x7E12_021D, // v_mov_b32 v9, s29
    0x7E14_021E, // v_mov_b32 v10, s30
    0x7E16_021F, // v_mov_b32 v11, s31
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xBE97_037E, // s_mov_b32 s23, exec_lo
    0x7E18_0504, // 0x64: v_readfirstlane_b32 s12, v4
    0x7E1A_0505, // v_readfirstlane_b32 s13, v5
    0x7E1C_0506, // v_readfirstlane_b32 s14, v6
    0x7E1E_0507, // v_readfirstlane_b32 s15, v7
    0x7E20_0508, // v_readfirstlane_b32 s16, v8
    0x7E22_0509, // v_readfirstlane_b32 s17, v9
    0x7E24_050A, // v_readfirstlane_b32 s18, v10
    0x7E26_050B, // v_readfirstlane_b32 s19, v11
    0xD4E2_0015,
    0x0002_080C, // v_cmp_eq_u64_e64 s21, s[12:13], v[4:5]
    0xD4E2_0016,
    0x0002_0C0E, // v_cmp_eq_u64_e64 s22, s[14:15], v[6:7]
    0x8715_1615, // s_and_b32 s21, s21, s22
    0xD4E2_0016,
    0x0002_1010, // v_cmp_eq_u64_e64 s22, s[16:17], v[8:9]
    0x8715_1615, // s_and_b32 s21, s21, s22
    0xD4E2_0016,
    0x0002_1412, // v_cmp_eq_u64_e64 s22, s[18:19], v[10:11]
    0x8715_1615, // s_and_b32 s21, s21, s22
    0xBE95_3C15, // s_and_saveexec_b32 s21, s21
    0xBF80_0000, // s_nop 0
    0xF09C_0F08,
    0x0043_0C02, // image_sample_lz v[12:15], v[2:3], s[12:19], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x897E_157E, // s_xor_b32 exec_lo, exec_lo, s21
    0x7E08_0220, // v_mov_b32 v4, s32
    0x7E0A_0221, // v_mov_b32 v5, s33
    0x7E0C_0222, // v_mov_b32 v6, s34
    0x7E0E_0223, // v_mov_b32 v7, s35
    0x7E10_0224, // v_mov_b32 v8, s36
    0x7E12_0225, // v_mov_b32 v9, s37
    0x7E14_0226, // v_mov_b32 v10, s38
    0x7E16_0227, // v_mov_b32 v11, s39
    0xBF89_FFDE, // s_cbranch_execnz -> 0x64
    0xBEFE_0317, // s_mov_b32 exec_lo, s23
    0xE070_1000,
    0x800A_0C10, // buffer_store_dword v12, v16, s[40:43], 0 offen
    0xBF81_0000, // s_endpgm
];

/// A waterfall loop over one of two buffer descriptors (four dwords)
/// loaded from the table at s0, chosen by nested if/else: lanes below 16
/// move the first into v[4:7], lanes from 16 to 23 the second, and the
/// others keep what v[4:7] held. Only lanes below 24 (the same mask)
/// run the loop, which loads dword `lane` of the chosen buffer, and
/// store it to the buffer at dword 16 of the table.
pub(crate) const WATERFALL_JOINED_BUFFER_WAVE32: &[u32] = &[
    0xBE84_0300, // s_mov_b32 s4, s0
    0xBE85_0380, // s_mov_b32 s5, 0
    0xF408_0602,
    0xFA00_0000, // s_load_dwordx4 s[24:27], s[4:5], 0x0
    0xF408_0802,
    0xFA00_0020, // s_load_dwordx4 s[32:35], s[4:5], 0x20
    0xF408_0A02,
    0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
    0x3420_0082, // v_lshlrev_b32 v16, 2, v0
    0xD4C4_001E,
    0x0002_0098, // v_cmp_gt_u32_e64 s30, 24, v0
    0x7D88_0090, // v_cmp_gt_u32 vcc_lo, 16, v0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xBE94_3C6A, // s_and_saveexec_b32 s20, vcc_lo
    0x8914_147E, // s_xor_b32 s20, exec_lo, s20
    0xBF88_0004, // s_cbranch_execz -> 0x50
    0x7E08_0218, // 0x40: v_mov_b32 v4, s24
    0x7E0A_0219, // v_mov_b32 v5, s25
    0x7E0C_021A, // v_mov_b32 v6, s26
    0x7E0E_021B, // v_mov_b32 v7, s27
    0xBE94_3D14, // 0x50: s_or_saveexec_b32 s20, s20
    0x897E_147E, // s_xor_b32 exec_lo, exec_lo, s20
    0xBF88_0007, // s_cbranch_execz -> 0x78
    0xBE9F_3C1E, // s_and_saveexec_b32 s31, s30
    0xBF88_0004, // s_cbranch_execz -> 0x74
    0x7E08_0220, // 0x64: v_mov_b32 v4, s32
    0x7E0A_0221, // v_mov_b32 v5, s33
    0x7E0C_0222, // v_mov_b32 v6, s34
    0x7E0E_0223, // v_mov_b32 v7, s35
    0x887E_1F7E, // 0x74: s_or_b32 exec_lo, exec_lo, s31
    0x887E_147E, // 0x78: s_or_b32 exec_lo, exec_lo, s20
    0xBE97_3C1E, // s_and_saveexec_b32 s23, s30
    0xBF88_0013, // s_cbranch_execz -> 0xd0
    0xBE9D_037E, // s_mov_b32 s29, exec_lo
    0x7E18_0504, // 0x88: v_readfirstlane_b32 s12, v4
    0x7E1A_0505, // v_readfirstlane_b32 s13, v5
    0x7E1C_0506, // v_readfirstlane_b32 s14, v6
    0x7E1E_0507, // v_readfirstlane_b32 s15, v7
    0xD4E2_0015,
    0x0002_080C, // v_cmp_eq_u64_e64 s21, s[12:13], v[4:5]
    0xD4E2_0016,
    0x0002_0C0E, // v_cmp_eq_u64_e64 s22, s[14:15], v[6:7]
    0x8715_1615, // s_and_b32 s21, s21, s22
    0xBE95_3C15, // s_and_saveexec_b32 s21, s21
    0xE030_1000,
    0x8003_0C10, // buffer_load_dword v12, v16, s[12:15], 0 offen
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x897E_157E, // s_xor_b32 exec_lo, exec_lo, s21
    0xBF89_FFF1, // s_cbranch_execnz -> 0x88
    0xBEFE_031D, // s_mov_b32 exec_lo, s29
    0xE070_1000,
    0x800A_0C10, // buffer_store_dword v12, v16, s[40:43], 0 offen
    0x887E_177E, // 0xd0: s_or_b32 exec_lo, exec_lo, s23
    0xBF81_0000, // s_endpgm
];

fn waterfall(words: &[u32], wave64: bool) -> Result<Resources, ShaderError> {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = crate::ir::build(&code, wave64, 256).unwrap();
    let layout = [param(Table, 0, 1), param(Table, 1, 1)];
    track(&p, &layout, HwStage::Cs, lanes(&p).as_ref())
}

#[test]
fn descriptors_read_from_the_first_lane_of_per_lane_loads_are_traced_to_them() {
    for (words, wave64) in [
        (WATERFALL_FETCHED_WAVE32, false),
        (WATERFALL_FETCHED_WAVE64, true),
    ] {
        let r = waterfall(words, wave64).unwrap();
        let image = r
            .descriptors
            .iter()
            .find(|d| d.role == Role::Resource)
            .unwrap();
        let Source::Fetched { load, first: 0 } = image.source else {
            panic!("{:?}", image.source)
        };
        // The first of the two loads: entry v0 * 32 of the table at s0.
        let a = r.scalar.iter().find(|s| s.0 == load).unwrap().1;
        assert_eq!((a.param, a.offset), (0, 0));
        assert!(a.dynamic.is_some());
        // The sampler is the same for every lane.
        let sampler = r.descriptors.iter().find(|d| d.role == Role::Sampler);
        assert!(matches!(
            sampler.unwrap().source,
            Source::Loaded { first: 0, .. }
        ));
        // Four 64-bit compares of the first lane's dwords with the lane's
        // own; the eight reads become the lane's own dwords.
        assert_eq!(r.waterfall.compares.len(), 4);
        assert_eq!(r.waterfall.reads.len(), 8);
    }
}

#[test]
fn descriptors_read_from_the_first_lane_of_a_per_lane_choice_are_traced_per_lane() {
    let r = waterfall(WATERFALL_PICKED_WAVE32, false).unwrap();
    let image = &r.descriptors[0];
    let Source::Lanes { args, .. } = &image.source else {
        panic!("{:?}", image.source)
    };
    // Lanes with their bit set take the first load (offset 0), the
    // others the second (0x20).
    let offsets: Vec<u32> = args
        .iter()
        .map(|a| match *a {
            Source::Loaded { load, first: 0 } => {
                r.scalar.iter().find(|s| s.0 == load).unwrap().1.offset
            }
            ref a => panic!("{a:?}"),
        })
        .collect();
    assert_eq!(offsets, [0, 0x20]);
    assert_eq!(r.waterfall.compares.len(), 4);
}

#[test]
fn a_first_lane_read_outside_a_loop_is_no_waterfall() {
    // The waterfall without its back edge: the s_cbranch_execnz is an
    // s_nop, so lanes the first one does not match never get a pass.
    let mut words = WATERFALL_FETCHED_WAVE32.to_vec();
    let back = words.iter().position(|&w| w == 0xBF89_FFE6).unwrap();
    words[back] = 0xBF80_0000;
    let err = waterfall(&words, false).unwrap_err();
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "a descriptor read from the first lane outside a waterfall loop",
                ..
            }
        ),
        "{err:?}"
    );
}

/// Why resource tracking refuses `words`.
fn refusal(words: &[u32], wave64: bool) -> &'static str {
    match waterfall(words, wave64) {
        Err(ShaderError::Unsupported { what, .. }) => what,
        other => panic!("not refused: {other:?}"),
    }
}

const NO_LOOP: &str = "a descriptor read from the first lane outside a waterfall loop";
const NOT_SELECTED: &str = "a waterfall loop whose compares do not select the access's lanes";
const BAD_RETRY: &str = "a waterfall loop whose retry does not keep the lanes still waiting";
const SPLIT: &str = "a waterfall loop nested in another or split over blocks";

/// The index of `word` in `words`.
fn word_at(words: &[u32], word: u32) -> usize {
    words.iter().position(|&w| w == word).unwrap()
}

#[test]
fn a_first_lane_read_without_its_compare_is_no_waterfall() {
    // The loop without the compare of dwords 0 and 1: nothing makes
    // the first lane's dwords the lane's own there.
    let mut words = WATERFALL_FETCHED_WAVE32.to_vec();
    let cmp = word_at(&words, 0x0002_080C);
    words[cmp - 1..=cmp].copy_from_slice(&[0xBF80_0000, 0xBF80_0000]);
    assert_eq!(refusal(&words, false), NOT_SELECTED);
}

#[test]
fn a_compare_that_does_not_mask_the_access_is_no_waterfall() {
    // The compares are all there, but their result never narrows EXEC:
    // every lane samples with the first lane's descriptor (reported by
    // ifBars on upstream PR #566).
    let mut words = WATERFALL_JOINED_WAVE32.to_vec();
    let save = word_at(&words, 0xBE95_3C15);
    words[save] = 0xBE95_037E; // s_mov_b32 s21, exec_lo
    assert_eq!(refusal(&words, false), NOT_SELECTED);
}

#[test]
fn an_access_under_a_further_mask_is_no_waterfall() {
    // The access runs for the matching lanes that VCC also holds, yet
    // the retry removes every matching lane.
    let mut words = WATERFALL_JOINED_WAVE32.to_vec();
    let nop = word_at(&words, 0xBE95_3C15) + 1;
    assert_eq!(words[nop], 0xBF80_0000);
    words[nop] = 0x877E_6A7E; // s_and_b32 exec_lo, exec_lo, vcc_lo
    assert_eq!(refusal(&words, false), NOT_SELECTED);
}

#[test]
fn a_loop_that_drops_unmatched_lanes_is_no_waterfall() {
    let mut words = WATERFALL_JOINED_WAVE32.to_vec();
    let retry = word_at(&words, 0x897E_157E);
    words[retry] = 0xBEFE_0380; // s_mov_b32 exec_lo, 0
    assert_eq!(refusal(&words, false), BAD_RETRY);
}

#[test]
fn a_retry_that_keeps_other_lanes_than_those_waiting_is_no_waterfall() {
    // The retry keeps the lanes of VCC that did not just sample, not
    // the waiting ones: lanes 16 and up never sample on the console.
    let mut words = WATERFALL_JOINED_WAVE32.to_vec();
    let retry = word_at(&words, 0x897E_157E);
    words[retry] = 0x8A7E_7E6A; // s_andn2_b32 exec_lo, vcc_lo, exec_lo
    assert_eq!(refusal(&words, false), BAD_RETRY);
}

#[test]
fn a_wave64_retry_of_one_half_is_no_waterfall() {
    // Only the low half of EXEC loses the lanes just served.
    let mut words = WATERFALL_FETCHED_WAVE64.to_vec();
    let retry = word_at(&words, 0x89FE_167E);
    words[retry] = 0x897E_167E; // s_xor_b32 exec_lo, exec_lo, s22
    assert_eq!(refusal(&words, true), BAD_RETRY);
}

#[test]
fn a_descriptor_used_after_exec_is_restored_is_no_waterfall() {
    let mut words = WATERFALL_JOINED_WAVE32.to_vec();
    let sample = word_at(&words, 0xF09C_0F08);
    let restore = word_at(&words, 0xBEFE_0317);
    let image = [words[sample], words[sample + 1]];
    words[sample..sample + 2].fill(0xBF80_0000); // Keep the branch offsets.
    words.splice(restore + 1..restore + 1, image);
    assert_eq!(refusal(&words, false), NO_LOOP);
}

#[test]
fn a_wave64_access_with_exec_hi_overwritten_is_no_waterfall() {
    let mut words = WATERFALL_FETCHED_WAVE64.to_vec();
    let save = word_at(&words, 0xBE96_2416);
    words[save + 1] = 0xBEFF_03C1; // s_mov_b32 exec_hi, -1
    assert_eq!(refusal(&words, true), NOT_SELECTED);
}

/// The waterfall with `v_cmpx_eq` narrowing EXEC itself, and the retry
/// as `todo & !EXEC` (`folded`: in one `s_andn2_wrexec`), as LLVM's
/// AMDGPU backend writes it for GFX10 and later.
pub(crate) fn cmpx_waterfall(wave64: bool, folded: bool) -> Vec<u32> {
    let (base, todo, restore): (&[u32], u32, u32) = if wave64 {
        (WATERFALL_FETCHED_WAVE64, 0xBE94_047E, 0xBEFE_0414)
    } else {
        (WATERFALL_JOINED_WAVE32, 0xBE97_037E, 0xBEFE_0317)
    };
    let reads = word_at(base, 0x7E18_0504);
    let sample = word_at(base, 0xF09C_0F08);
    let mut w = base[..=word_at(base, todo)].to_vec();
    // s_mov_b32 s21, exec_lo / s_mov_b64 s[22:23], exec
    w.push(if wave64 { 0xBE96_047E } else { 0xBE95_037E });
    w.extend(&base[reads..reads + 8]); // v_readfirstlane_b32 s12..s19
    w.extend([
        0x7DE4_080C, // v_cmpx_eq_u64 s[12:13], v[4:5]
        0x7DE4_0C0E, // v_cmpx_eq_u64 s[14:15], v[6:7]
        0x7DE4_1010, // v_cmpx_eq_u64 s[16:17], v[8:9]
        0x7DE4_1412, // v_cmpx_eq_u64 s[18:19], v[10:11]
    ]);
    w.extend(&base[sample..sample + 2]); // image_sample_lz
    match (wave64, folded) {
        // s_andn2_wrexec_b32 s21, s21; s_cbranch_execnz
        (false, true) => w.extend([0xBE95_4715, 0xBF89_FFF0]),
        // s_andn2_b32 s21, s21, exec_lo; s_mov_b32 exec_lo, s21
        (false, false) => w.extend([0x8A15_7E15, 0xBEFE_0315, 0xBF89_FFEF]),
        // s_andn2_wrexec_b64 s[22:23], s[22:23]
        (true, true) => w.extend([0xBE96_3A16, 0xBF89_FFF0]),
        // s_andn2_b64 s[22:23], s[22:23], exec; s_mov_b64 exec, s[22:23]
        (true, false) => w.extend([0x8A96_7E16, 0xBEFE_0416, 0xBF89_FFEF]),
    }
    w.extend(&base[word_at(base, restore)..]);
    w
}

#[test]
fn a_waterfall_narrowed_by_v_cmpx_is_one() {
    for wave64 in [false, true] {
        for folded in [false, true] {
            let r = waterfall(&cmpx_waterfall(wave64, folded), wave64)
                .unwrap_or_else(|e| panic!("wave64 {wave64} folded {folded}: {e:?}"));
            assert_eq!(r.waterfall.compares.len(), 4, "{wave64} {folded}");
            assert_eq!(r.waterfall.reads.len(), 8, "{wave64} {folded}");
        }
    }
}

#[test]
fn a_v_cmpx_waterfall_whose_retry_drops_lanes_is_none() {
    let mut words = cmpx_waterfall(false, false);
    let retry = word_at(&words, 0x8A15_7E15);
    words[retry] = 0x8A15_7E6A; // s_andn2_b32 s21, vcc_lo, exec_lo
    assert_eq!(refusal(&words, false), BAD_RETRY);
}

#[test]
fn a_waterfall_nested_in_another_is_refused_by_name() {
    // An image whose resource and sampler are both per lane, with one
    // loop per operand, the one for the sampler inside the one for the
    // resource (what the SelectionDAG legalisation in LLVM would give).
    // The console gives each lane its own pair. Refused for now: the
    // access of the inner loop reads the first-lane dwords of the outer
    // loop, which another block holds.
    let words = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xBE86_0301, // s_mov_b32 s6, s1
        0xBE87_0380, // s_mov_b32 s7, 0
        0xF408_0A02,
        0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
        0x7E04_0D00, // v_cvt_f32_u32 v2, v0
        0x7E06_0302, // v_mov_b32 v3, v2
        0x3420_0082, // v_lshlrev_b32 v16, 2, v0
        0x3602_0081, // v_and_b32 v1, 1, v0
        0x3402_0285, // v_lshlrev_b32 v1, 5, v1
        0x3622_0080, // v_and_b32 v17, 0, v0
        0x3422_2284, // v_lshlrev_b32 v17, 4, v17
        0xDC38_8000,
        0x0404_0001, // global_load_dwordx4 v[4:7], v1, s[4:5]
        0xDC38_8010,
        0x0804_0001, // global_load_dwordx4 v[8:11], v1, s[4:5] offset:16
        0xDC38_8000,
        0x1406_0011, // global_load_dwordx4 v[20:23], v17, s[6:7]
        0xBF8C_0070, // s_waitcnt vmcnt(0) lgkmcnt(0)
        0xBE94_037E, // s_mov_b32 s20, exec_lo
        // L1, the loop over the resource:
        0x7E18_0504, // v_readfirstlane_b32 s12, v4
        0x7E1A_0505,
        0x7E1C_0506,
        0x7E1E_0507,
        0x7E20_0508,
        0x7E22_0509,
        0x7E24_050A,
        0x7E26_050B, // v_readfirstlane_b32 s19, v11
        0xD4E2_0015,
        0x0002_080C, // v_cmp_eq_u64_e64 s21, s[12:13], v[4:5]
        0xD4E2_0016,
        0x0002_0C0E, // v_cmp_eq_u64_e64 s22, s[14:15], v[6:7]
        0x8715_1615, // s_and_b32 s21, s21, s22
        0xD4E2_0016,
        0x0002_1010, // v_cmp_eq_u64_e64 s22, s[16:17], v[8:9]
        0x8715_1615, // s_and_b32 s21, s21, s22
        0xD4E2_0016,
        0x0002_1412, // v_cmp_eq_u64_e64 s22, s[18:19], v[10:11]
        0x8715_1615, // s_and_b32 s21, s21, s22
        0xBE95_3C15, // s_and_saveexec_b32 s21, s21
        0xBE9A_037E, // s_mov_b32 s26, exec_lo
        // L2, the loop over the sampler:
        0x7E10_0514, // v_readfirstlane_b32 s8, v20
        0x7E12_0515, // v_readfirstlane_b32 s9, v21
        0x7E14_0516, // v_readfirstlane_b32 s10, v22
        0x7E16_0517, // v_readfirstlane_b32 s11, v23
        0xD4E2_0018,
        0x0002_2808, // v_cmp_eq_u64_e64 s24, s[8:9], v[20:21]
        0xD4E2_0019,
        0x0002_2C0A, // v_cmp_eq_u64_e64 s25, s[10:11], v[22:23]
        0x8718_1918, // s_and_b32 s24, s24, s25
        0xBE98_3C18, // s_and_saveexec_b32 s24, s24
        0xF09C_0F08,
        0x0043_0C02, // image_sample_lz v[12:15], v[2:3], s[12:19], s[8:11]
        0x897E_187E, // s_xor_b32 exec_lo, exec_lo, s24
        0xBF89_FFF2, // s_cbranch_execnz L2
        0xBEFE_031A, // s_mov_b32 exec_lo, s26
        0x897E_157E, // s_xor_b32 exec_lo, exec_lo, s21
        0xBF89_FFDA, // s_cbranch_execnz L1
        0xBEFE_0314, // s_mov_b32 exec_lo, s20
        0xE070_1000,
        0x800A_0C10, // buffer_store_dword v12, v16, s[40:43], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    assert_eq!(refusal(&words, false), SPLIT);
}

#[test]
fn descriptors_read_from_the_first_lane_of_lds_fail_naming_it() {
    // The waterfall over descriptors each lane read from LDS:
    // ds_read_b128 v[4:7], v1 and ds_read_b128 v[8:11], v1 offset:16
    // in place of the global loads.
    let mut words = WATERFALL_FETCHED_WAVE32.to_vec();
    words[5..9].copy_from_slice(&[0xDBFC_0000, 0x0400_0001, 0xDBFC_0010, 0x0800_0001]);
    let err = waterfall(&words, false).unwrap_err();
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "a descriptor read from the first lane of an LDS read",
                ..
            }
        ),
        "{err:?}"
    );
}

/// The block of `p` at byte `offset`.
fn block_at(words: &[u32], offset: usize) -> usize {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = crate::ir::build(&code, false, 256).unwrap();
    p.blocks.iter().position(|b| b.offset == offset).unwrap()
}

/// The table offset of what the scalar load of `s` reads.
fn table_offset(r: &Resources, s: &Source) -> u32 {
    match *s {
        Source::Loaded { load, first: 0 } => {
            r.scalar.iter().find(|x| x.0 == load).unwrap().1.offset
        }
        ref s => panic!("{s:?}"),
    }
}

#[test]
fn descriptors_read_from_the_first_lane_of_an_if_else_join_are_traced_per_path() {
    let words = WATERFALL_JOINED_WAVE32;
    let r = waterfall(words, false).unwrap();
    let image = r
        .descriptors
        .iter()
        .find(|d| matches!(d.source, Source::LanePhi { .. }))
        .unwrap();
    // The join after the else arm: lanes that ran it (lanes from 16 on)
    // take the second entry (0x20); the others come through the flow
    // block, whose join gives lanes that ran the then arm the first one
    // (0). No lane that skipped the then arm comes that way, so the
    // dwords they held before (the inputs) are not traced.
    let Source::LanePhi { block, args } = &image.source else {
        unreachable!()
    };
    assert_eq!(*block, block_at(words, 0x9c));
    let [Some(flow), Some(other)] = &args[..] else {
        panic!("{args:?}")
    };
    assert_eq!(table_offset(&r, other), 0x20);
    let Source::LanePhi { block, args } = flow else {
        panic!("{flow:?}")
    };
    assert_eq!(*block, block_at(words, 0x70));
    let [None, Some(then)] = &args[..] else {
        panic!("{args:?}")
    };
    assert_eq!(table_offset(&r, then), 0);
    // The loop's compares are of the joined dwords; still recognised.
    assert_eq!(r.waterfall.compares.len(), 4);
    assert_eq!(r.waterfall.reads.len(), 8);
    // Without the lanes' paths the join is refused.
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = crate::ir::build(&code, false, 256).unwrap();
    let layout = [param(Table, 0, 1), param(Table, 1, 1)];
    let err = track(&p, &layout, HwStage::Cs, None).unwrap_err();
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "a descriptor read from the first lane of a phi, without the lanes' paths",
                ..
            }
        ),
        "{err:?}"
    );
}

#[test]
fn descriptors_joined_from_a_per_lane_load_and_a_per_lane_choice_are_traced_per_path() {
    let words = WATERFALL_JOINED_MIXED_WAVE32;
    let r = waterfall(words, false).unwrap();
    let image = r
        .descriptors
        .iter()
        .find(|d| matches!(d.source, Source::LanePhi { .. }))
        .unwrap();
    let Source::LanePhi { block, args } = &image.source else {
        unreachable!()
    };
    assert_eq!(*block, block_at(words, 0xb8));
    let [
        Some(Source::LanePhi { args: flow, .. }),
        Some(Source::Lanes { args: picked, .. }),
    ] = &args[..]
    else {
        panic!("{args:?}")
    };
    // The then arm loads each lane's entry from the table at s0.
    let [None, Some(Source::Fetched { load, first: 0 })] = flow[..] else {
        panic!("{flow:?}")
    };
    let a = r.scalar.iter().find(|s| s.0 == load).unwrap().1;
    assert_eq!((a.param, a.offset), (0, 0));
    assert!(a.dynamic.is_some());
    // The else arm picks the first entry where vcc is set.
    let offsets: Vec<u32> = picked.iter().map(|s| table_offset(&r, s)).collect();
    assert_eq!(offsets, [0, 0x20]);
    assert_eq!(r.waterfall.compares.len(), 4);
}

#[test]
fn a_descriptor_read_from_the_first_lane_of_a_loop_phi_fails_naming_it() {
    let err = waterfall(WATERFALL_LOOPED_WAVE32, false).unwrap_err();
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "a descriptor read from the first lane of a phi at a loop header",
                ..
            }
        ),
        "{err:?}"
    );
}

#[test]
fn a_per_lane_descriptor_some_lanes_do_not_write_fails() {
    // The else arm of WATERFALL_JOINED_WAVE32 not skipped (its
    // s_cbranch_execz an s_nop): it runs with EXEC clear in the lanes
    // of the then arm, which keep the first entry; the second is not
    // every lane's.
    let mut words = WATERFALL_JOINED_WAVE32.to_vec();
    let skip = words.iter().rposition(|&w| w == 0xBF88_0008).unwrap();
    words[skip] = 0xBF80_0000;
    let err = waterfall(&words, false).unwrap_err();
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "a per-lane descriptor written where some lanes may keep the old one",
                ..
            }
        ),
        "{err:?}"
    );
}

#[test]
fn a_buffer_descriptor_joined_per_lane_is_traced_on_the_paths_of_lanes_that_load() {
    let words = WATERFALL_JOINED_BUFFER_WAVE32;
    let r = waterfall(words, false).unwrap();
    let buffer = r
        .descriptors
        .iter()
        .find(|d| matches!(d.source, Source::LanePhi { .. }))
        .unwrap();
    // The outer join: lanes from the else arm's inner join, or (below
    // 16) through the flow block.
    let Source::LanePhi { block, args } = &buffer.source else {
        unreachable!()
    };
    assert_eq!(*block, block_at(words, 0x78));
    let [
        Some(Source::LanePhi { args: flow, .. }),
        Some(Source::LanePhi {
            block: inner,
            args: nested,
        }),
    ] = &args[..]
    else {
        panic!("{args:?}")
    };
    let [None, Some(then)] = &flow[..] else {
        panic!("{flow:?}")
    };
    assert_eq!(table_offset(&r, then), 0);
    // Lanes from 24 on skip the inner arm and keep the inputs, but do
    // not load: that edge is not traced.
    assert_eq!(*inner, block_at(words, 0x74));
    let [None, Some(other)] = &nested[..] else {
        panic!("{nested:?}")
    };
    assert_eq!(table_offset(&r, other), 0x20);
    assert_eq!(r.waterfall.compares.len(), 2);
    assert_eq!(r.waterfall.reads.len(), 4);
}
