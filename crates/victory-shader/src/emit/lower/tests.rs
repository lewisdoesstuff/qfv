use super::smem::{Numeric, buffer_format, half_shift};
use super::{Lowered, Parts, lower};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

#[test]
fn packed_pixel_inputs_find_their_second_row() {
    use super::super::container::SigElement;
    use super::inputs::half_input_partners;
    use crate::native::{PsInput, Usage};
    let entry = |row, row2, pack2| PsInput {
        usage: Usage::Generic,
        row,
        mask: 0xF,
        attr: row,
        flat: false,
        fp16: true,
        pack2,
        row2,
    };
    let element = |row| SigElement {
        name: "TEXCOORD".into(),
        index: row,
        kind: 0,
        comp: 9,
        interp: 2,
        row: Some(row),
        col: 0,
        cols: 4,
        usage: 0,
        half: true,
    };
    // Rows 0 and 3 pack and leave their second row out; 5 names its
    // own (6). Unnamed 16-bit rows: 1, 4, 6, 7.
    let io = StageIo::Ps {
        inputs: vec![entry(0, 0, true), entry(3, 3, true), entry(5, 6, true)],
        input_addr: 0,
        db_shader_control: 0,
        patches: vec![],
    };
    let sig: Vec<_> = [0, 1, 3, 4, 5, 6, 7].map(element).into();
    let p = half_input_partners(&io, &sig);
    assert_eq!(p.get(&0), Some(&1));
    assert_eq!(p.get(&3), Some(&4));
    assert_eq!(p.get(&5), None);
}

/// The packed pedestrian layouts of the title: an element
/// behind another one in its register follows in the first parameter
/// with a dword left, and is not a half of its register's row.
#[test]
fn packed_elements_behind_another_take_the_first_free_dword() {
    use super::super::container::SigElement;
    use super::packed_half;
    let element = |index, row, col, cols| SigElement {
        name: "TEXCOORD".into(),
        index,
        kind: 0,
        comp: 9,
        interp: 2,
        row: Some(row),
        col,
        cols,
        usage: 0,
        half: true,
    };
    // MS_VS_PedTransformPreSkinD_Packed 005fe88ec1bdc0c7 and its pixel
    // shader 93667197d3d05e1c: TEXCOORD6 is one value at register 4
    // column 3; parameter 3 (rows 6 and 7) carries it in dword 3.
    let sig = vec![
        element(1, 2, 0, 4),
        element(2, 3, 0, 4),
        element(4, 4, 0, 3),
        element(6, 4, 3, 1),
        element(3, 5, 0, 4),
        element(5, 6, 0, 4),
        element(7, 7, 0, 2),
        element(9, 9, 0, 3),
        element(11, 10, 0, 3),
        element(15, 12, 0, 4),
    ];
    let packs = [
        (2, Some(3)),
        (4, Some(5)),
        (6, Some(7)),
        (9, Some(10)),
        (12, None),
    ];
    let at = |a, h| packed_half(&sig, &packs, a, h);
    // Parameter 2: TEXCOORD4's three values, a zero half, TEXCOORD3.
    assert_eq!(at(4, 2), Some((4, 2)));
    assert_eq!(at(4, 3), None);
    assert_eq!(at(4, 4), Some((5, 0)));
    assert_eq!(at(4, 7), Some((5, 3)));
    // Parameter 3: TEXCOORD5, TEXCOORD7, then TEXCOORD6 alone.
    assert_eq!(at(6, 3), Some((6, 3)));
    assert_eq!(at(6, 5), Some((7, 1)));
    assert_eq!(at(6, 6), Some((4, 3)));
    assert_eq!(at(6, 7), None);
    // Parameters without such an element are as before.
    assert_eq!(at(9, 3), None);
    assert_eq!(at(9, 4), Some((10, 0)));
    assert_eq!(at(12, 3), Some((12, 3)));
    assert_eq!(at(12, 4), None);
    // The common layout (29805d23a495cdf8): TEXCOORD7 is two values at
    // register 1 columns 2-3; parameter 0 is TEXCOORD0, TEXCOORD1,
    // TEXCOORD7.
    let sig = vec![
        element(0, 1, 0, 2),
        element(7, 1, 2, 2),
        element(1, 2, 0, 4),
        element(2, 3, 0, 4),
        element(4, 4, 0, 3),
    ];
    let packs = [(3, Some(4)), (1, Some(2))];
    let at = |a, h| packed_half(&sig, &packs, a, h);
    assert_eq!(at(1, 1), Some((1, 1)));
    assert_eq!(at(1, 2), Some((2, 0)));
    assert_eq!(at(1, 5), Some((2, 3)));
    assert_eq!(at(1, 6), Some((1, 2)));
    assert_eq!(at(1, 7), Some((1, 3)));
    assert_eq!(at(3, 6), Some((4, 2)));
    assert_eq!(at(3, 7), None);
    // A row no element holds gives nothing, as before.
    assert_eq!(packed_half(&sig, &[(8, None)], 8, 0), None);
}

/// Whether a synthetic compute program translates with these input registers.
fn lowers(words: &[u32], rsrc2: u32) -> Result<(), crate::ShaderError> {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 256,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2,
            threads: [1, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, false, 256).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
        geometry: None,
    })
    .map(|_| ())
}

/// Lowers a compute program with the root parameters `layout` (in user
/// SGPRs from s0 on) and the used resources `used`.
fn lower_with(
    words: &[u32],
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
) -> Result<Lowered, crate::ShaderError> {
    lower_wave(words, layout, used, false)
}

/// [`lower_with`] in wave64 if `wave64`.
fn lower_wave(
    words: &[u32],
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
    wave64: bool,
) -> Result<Lowered, crate::ShaderError> {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let sgprs: u32 = layout.iter().map(|p| p.sgprs).sum();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 256,
        layout,
        used,
        io: StageIo::Cs(ComputeIo {
            // The layout's user SGPRs (at least two), 512 bytes of LDS.
            rsrc2: 1 << 15 | sgprs.max(2) << 1,
            threads: [1, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, wave64, 256).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native).unwrap();
    lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
        geometry: None,
    })
}

/// Root parameter `slot` in user SGPRs from `user_data` on.
fn root(root: RootType, user_data: u8, slot: u8) -> RootParam {
    RootParam {
        root,
        table_offset_dwords: 0,
        sgprs: if root == RootType::Descriptor { 2 } else { 1 },
        base_register: 0,
        user_data,
        slot,
    }
}

#[test]
fn buffer_cache_invalidations_lower_as_no_ops() {
    // MUBUF opcode 0x071/0x072 with no data operand: the title asks the
    // host to invalidate its cached view of a buffer.
    assert!(
        lowers(&[0xE1C4_0000, 0, S_ENDPGM], 0).is_ok(),
        "buffer_gl0_inv"
    );
    assert!(
        lowers(&[0xE1C8_0000, 0, S_ENDPGM], 0).is_ok(),
        "buffer_gl1_inv"
    );
}

#[test]
fn a_scalar_carry_chain_reaches_the_select() {
    // The high dword of a 64-bit add or subtract, then a select on the
    // carry (borrow) the high half leaves in SCC, and a branch on it
    // (only code with an effect needs its operands).
    let add = [
        0xBE80_03C1, // s_mov_b32 s0, -1
        0xBE81_0380, // s_mov_b32 s1, 0
        0x8000_8100, // s_add_u32 s0, s0, 1
        0x8201_8001, // s_addc_u32 s1, s1, 0
        0x8502_0001, // s_cselect_b32 s2, s1, s0
        0xBF07_8002, // s_cmp_lg_u32 s2, 0
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE83_0380, // s_mov_b32 s3, 0
        S_ENDPGM,
    ];
    let sub = [
        0xBE80_0380, // s_mov_b32 s0, 0
        0xBE81_0380, // s_mov_b32 s1, 0
        0x8080_8100, // s_sub_u32 s0, s0, 1
        0x8281_8001, // s_subb_u32 s1, s1, 0
        0x8502_0001, // s_cselect_b32 s2, s1, s0
        0xBF07_8002, // s_cmp_lg_u32 s2, 0
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE83_0380, // s_mov_b32 s3, 0
        S_ENDPGM,
    ];

    for words in [add, sub] {
        lowers(&words, 0).unwrap();
    }
}

fn perm_features(selector: u32) -> u64 {
    // Synthetic compute shader:
    // v0 is the thread ID and can supply a dynamic selector.
    // Store the result in LDS to keep the permutation live.
    let words = [
        0x7E02_02FFu32,
        0x817F_34AB,
        0x7E04_02FF,
        0xFE01_56CD,
        0xD744_0003,
        257 | (258 << 9) | (selector << 18),
        0x3408_0082,
        0xD834_0000,
        0x0000_0304,
        S_ENDPGM,
    ];

    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();

    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 256,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 15,
            threads: [64, 1, 1],
        }),
        code,
    };

    let p = ir::build(&native.code, false, 256).unwrap();

    assert!(
        p.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| i.name() == "v_perm_b32")
    );

    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();

    let io = io::raise(&p, &native).unwrap();

    let emitted = lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
        geometry: None,
    })
    .unwrap();

    let container = crate::Container::parse(&emitted.dxil).unwrap();

    let features = container.part(crate::FourCC::SFI0).unwrap();

    u64::from_le_bytes(features.data.try_into().unwrap())
}

#[test]
fn perm_constant_selector_needs_no_int64() {
    assert_eq!(perm_features(128) & 0x8000, 0);
}

#[test]
fn perm_dynamic_selector_needs_no_int64() {
    assert_eq!(
        perm_features(256) & 0x8000,
        0,
        "dynamic v_perm_b32 must not require INT64"
    );
}

#[test]
fn a_descriptor_selected_by_scc_picks_its_heap_index() {
    // Two buffer descriptors loaded from the table at s0, one picked by
    // a root constant (s1) with s_cselect_b64 per half, and loaded
    // through by index and stored to LDS so the load is needed.
    let words = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], null
        0xF408_0302,
        0xFA00_0010, // s_load_dwordx4 s[12:15], s[4:5], 0x10
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0x8590_0C08, // s_cselect_b64 s[16:17], s[8:9], s[12:13]
        0x8592_0E0A, // s_cselect_b64 s[18:19], s[10:11], s[14:15]
        0xE030_2000,
        0x8004_0100, // buffer_load_dword v1, v0, s[16:19], 0 idxen
        0xD834_0000,
        0x0000_0100, // ds_write_b32 v0, v1
        S_ENDPGM,
    ];
    let layout = || vec![root(RootType::Table, 0, 0), root(RootType::Constants, 1, 1)];
    // Both are structured buffers of dwords in the table's range.
    let used = || {
        vec![UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 4,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }]
    };
    lower_with(&words, layout(), used()).unwrap();
}

/// Tables of 2D textures at s0 and samplers at s1.
fn texture_tables() -> (Vec<RootParam>, Vec<UsedResource>) {
    let range = |kind, user_data, slot| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: if kind == ResourceType::Sampler { 4 } else { 8 },
        user_data,
        slot,
    };
    (
        vec![root(RootType::Table, 0, 0), root(RootType::Table, 1, 1)],
        vec![
            range(ResourceType::Srv, 0, 0),
            range(ResourceType::Sampler, 1, 1),
        ],
    )
}

#[test]
fn waterfall_loops_over_per_lane_descriptors_sample_with_each_lanes_own() {
    use crate::resource::tests::{
        WATERFALL_FETCHED_WAVE32, WATERFALL_FETCHED_WAVE64, WATERFALL_PICKED_WAVE32,
    };
    for (words, wave64) in [
        (WATERFALL_FETCHED_WAVE32, false),
        (WATERFALL_FETCHED_WAVE64, true),
        (WATERFALL_PICKED_WAVE32, false),
    ] {
        let (layout, used) = texture_tables();
        let l = lower_wave(words, layout, used, wave64).unwrap();
        // The loop's reads of the first lane became each lane's own
        // dwords: no wave operation is left.
        assert_eq!(l.nonuniform_handles, 1);
        assert!(!l.wave_ops);
    }
}

/// `VICTORY_SLOT_VIEW`: a descriptor each lane fetches from a table (a
/// global load, not a scalar one) is found through the host's table too:
/// its title slot otherwise names a host slot that is an entry of another
/// record (run 544/548: no clouds, no waves).
#[test]
fn slot_view_finds_per_lane_fetched_views_through_the_table() {
    use crate::resource::tests::WATERFALL_FETCHED_WAVE32;
    let lowered = |on: bool| {
        super::slot_view::TEST_ON.with(|c| c.set(on));
        let (layout, used) = texture_tables();
        let l = lower_wave(WATERFALL_FETCHED_WAVE32, layout, used, false).unwrap();
        super::slot_view::TEST_ON.with(|c| c.set(false));
        l
    };
    let (off, on) = (lowered(false), lowered(true));
    assert_eq!(on.nonuniform_handles, 1);
    assert!(
        !off.root_srvs.contains(&crate::emit::shader::SLOT_STRIDES),
        "off, nothing reads the table: {:?}",
        off.root_srvs
    );
    assert!(
        on.root_srvs.contains(&crate::emit::shader::SLOT_STRIDES),
        "the per-lane view reads the table: {:?}",
        on.root_srvs
    );
}

/// `VICTORY_SLOT_VIEW_KEEP`: the table is still read (its view declared),
/// but the code differs from the lookup's.
#[test]
fn slot_view_keep_reads_the_table_and_uses_the_slot() {
    use crate::resource::tests::WATERFALL_FETCHED_WAVE32;
    let lowered = |keep: bool| {
        super::slot_view::TEST_ON.with(|c| c.set(true));
        super::slot_view::TEST_KEEP.with(|c| c.set(keep));
        let (layout, used) = texture_tables();
        let l = lower_wave(WATERFALL_FETCHED_WAVE32, layout, used, false).unwrap();
        super::slot_view::TEST_ON.with(|c| c.set(false));
        super::slot_view::TEST_KEEP.with(|c| c.set(false));
        l
    };
    let (on, keep) = (lowered(false), lowered(true));
    assert_ne!(on.dxil, keep.dxil);
    assert!(keep.root_srvs.contains(&crate::emit::shader::SLOT_STRIDES));
}

/// [`texture_tables`] with a raw buffer UAV at dword 16 of the first.
pub(crate) fn texture_and_uav_tables() -> (Vec<RootParam>, Vec<UsedResource>) {
    let (layout, mut used) = texture_tables();
    used.push(UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 16,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 0,
        slot: 0,
    });
    (layout, used)
}

#[test]
fn waterfall_loops_over_descriptors_joined_per_lane_sample_with_each_lanes_own() {
    use crate::resource::tests::{WATERFALL_JOINED_MIXED_WAVE32, WATERFALL_JOINED_WAVE32};
    for words in [WATERFALL_JOINED_WAVE32, WATERFALL_JOINED_MIXED_WAVE32] {
        let (layout, used) = texture_and_uav_tables();
        let l = lower_wave(words, layout, used, false).unwrap();
        // One image handle, from the join's per-lane heap index.
        assert_eq!(l.nonuniform_handles, 1);
        assert!(!l.wave_ops);
    }
}

#[test]
fn scalar_bit_tests_lower() {
    // Each tests one bit of a constant into SCC and branches on it (only
    // code with an effect needs its operands).
    let tail = [
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE84_0380, // s_mov_b32 s4, 0
        S_ENDPGM,
    ];
    let bit_tests: [&[u32]; 4] = [
        &[0xBE81_0387, 0xBF0C_8301], // s_mov_b32 s1, 7; s_bitcmp0_b32 s1, 3
        &[0xBE81_0387, 0xBF0D_8301], // s_mov_b32 s1, 7; s_bitcmp1_b32 s1, 3
        &[
            0xBE80_0387, // s_mov_b32 s0, 7
            0xBE81_0380, // s_mov_b32 s1, 0
            0xBF0E_8300, // s_bitcmp0_b64 s[0:1], 3
        ],
        &[
            0xBE80_0387, // s_mov_b32 s0, 7
            0xBE81_0380, // s_mov_b32 s1, 0
            0xBF0F_8300, // s_bitcmp1_b64 s[0:1], 3
        ],
    ];
    for head in bit_tests {
        let words: Vec<u32> = head.iter().chain(&tail).copied().collect();
        lowers(&words, 0).unwrap();
    }
}

#[test]
#[ignore = "ours marks joins read through joins only with VICTORY_STRICT_JOINS (40 programs stop otherwise)"]
fn a_missing_value_stays_missing_through_two_live_joins() {
    let mut words = [
        0xF490_0180,
        0,           // s_memtime s[6:7]
        0xBF06_8000, // s_cmp_eq_u32 s0, 0 (s0 = group id X)
        0xBF85_0001, // skip the first overwrite
        0xBE86_0380, // s_mov_b32 s6, 0
        0xBF06_8101, // s_cmp_eq_u32 s1, 1 (s1 = group id Y)
        0xBF85_0001, // skip the second overwrite
        0xBE86_0381, // s_mov_b32 s6, 1
        0xBF07_8006, // s_cmp_lg_u32 s6, 0
        0xBF85_0001, // use the result to branch
        0xBE83_0380,
        S_ENDPGM,
    ];
    let group_ids_xy = 3 << 7;
    // Compare to a direct read so future timestamp support works in both cases.
    let refusal = |code: &[u32]| match lowers(code, group_ids_xy) {
        Ok(()) => None,
        Err(crate::ShaderError::Unsupported { what, .. }) => Some(what),
        Err(error) => panic!("{error}"),
    };
    let direct = [&words[..2], &words[8..]].concat();
    assert_eq!(refusal(&words), refusal(&direct));
    words[8] = 0xBF07_8000; // read the group id instead; the timestamp is dead
    lowers(&words, group_ids_xy).expect("dead timestamp");
}

#[test]
fn buffer_formats_by_number() {
    // The numbers the disassembler names 8_8_8_8_UNORM, 16_16_SNORM,
    // 2_10_10_10_UNORM, 16_FLOAT, 32_32_32_32_FLOAT.
    assert_eq!(buffer_format(56), Some((&[8, 8, 8, 8][..], Numeric::Unorm)));
    assert_eq!(buffer_format(24), Some((&[16, 16][..], Numeric::Snorm)));
    assert_eq!(
        buffer_format(50),
        Some((&[10, 10, 10, 2][..], Numeric::Unorm))
    );
    assert_eq!(buffer_format(13), Some((&[16][..], Numeric::Float)));
    assert_eq!(
        buffer_format(77),
        Some((&[32, 32, 32, 32][..], Numeric::Float))
    );
    // Invalid, past the table.
    assert_eq!(buffer_format(0), None);
    assert_eq!(buffer_format(78), None);
}

#[test]
fn packed_buffer_formats_by_number() {
    // LLVM's `UfmtGFX10`: 10_11_11 is 30-36, 11_11_10 37-43,
    // 10_10_10_2 44-49. Channels from the lowest bits: R11G11B10_FLOAT
    // is 10_11_11 (Mesa), 10_10_10_2 has the 2-bit channel first.
    assert_eq!(buffer_format(30), Some((&[11, 11, 10][..], Numeric::Unorm)));
    assert_eq!(buffer_format(36), Some((&[11, 11, 10][..], Numeric::Float)));
    assert_eq!(buffer_format(37), Some((&[10, 11, 11][..], Numeric::Unorm)));
    assert_eq!(buffer_format(43), Some((&[10, 11, 11][..], Numeric::Float)));
    assert_eq!(
        buffer_format(44),
        Some((&[2, 10, 10, 10][..], Numeric::Unorm))
    );
    assert_eq!(
        buffer_format(45),
        Some((&[2, 10, 10, 10][..], Numeric::Snorm))
    );
    assert_eq!(
        buffer_format(46),
        Some((&[2, 10, 10, 10][..], Numeric::Uscaled))
    );
    assert_eq!(
        buffer_format(47),
        Some((&[2, 10, 10, 10][..], Numeric::Sscaled))
    );
    assert_eq!(
        buffer_format(48),
        Some((&[2, 10, 10, 10][..], Numeric::Uint))
    );
    assert_eq!(
        buffer_format(49),
        Some((&[2, 10, 10, 10][..], Numeric::Sint))
    );
}

/// A half's value (sign, 5-bit exponent biased 15, 10-bit mantissa), as
/// `legacyF16ToF32` widens it.
fn half(h: u32) -> f32 {
    let (s, e, m) = ((h >> 15) & 1, (h >> 10) & 31, h & 1023);
    let v = match e {
        0 => m as f32 * 2f32.powi(-24),
        31 if m == 0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1024 + m) as f32 * 2f32.powi(e as i32 - 25),
    };
    if s == 1 { -v } else { v }
}

#[test]
fn small_floats_widen_as_halves() {
    // Unsigned 11- and 10-bit floats: a 5-bit exponent biased 15 over a
    // 6- or 5-bit mantissa, no sign; values from the D3D/GL spec.
    let f11 = |x: u32| half(x << half_shift(11));
    let f10 = |x: u32| half(x << half_shift(10));
    assert_eq!(f11(0), 0.0);
    assert_eq!(f11(0x001), 2f32.powi(-20)); // smallest denormal
    assert_eq!(f11(0x03F), 63.0 * 2f32.powi(-20)); // largest denormal
    assert_eq!(f11(0x040), 2f32.powi(-14)); // smallest normal
    assert_eq!(f11(0x3C0), 1.0);
    assert_eq!(f11(0x3E0), 1.5);
    assert_eq!(f11(0x7BF), 65024.0); // largest
    assert_eq!(f11(0x7C0), f32::INFINITY);
    assert!(f11(0x7C1).is_nan());
    assert_eq!(f10(0x001), 2f32.powi(-19));
    assert_eq!(f10(0x020), 2f32.powi(-14));
    assert_eq!(f10(0x1E0), 1.0);
    assert_eq!(f10(0x3DF), 64512.0);
    assert_eq!(f10(0x3E0), f32::INFINITY);
    assert!(f10(0x3FF).is_nan());
    // A 16-bit float is a half already, sign included.
    assert_eq!(half(0xBC00 << half_shift(16)), -1.0);
}

/// `VICTORY_SLOT_VIEW` (`slot_view.rs`): a buffer the code picks from the
/// view heap, or reads through a table, is found through the host's table
/// (one more raw load from the strides SRV).
#[test]
fn slot_view_finds_heap_and_table_views_through_the_table() {
    // A buffer descriptor loaded from the heap (or a table) at s0, loaded
    // through by index and stored to LDS so the load is needed.
    let words = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], null
        0xE030_2000,
        0x8002_0100, // buffer_load_dword v1, v0, s[8:11], 0 idxen
        0xD834_0000,
        0x0000_0100, // ds_write_b32 v0, v1
        S_ENDPGM,
    ];
    let table_used = || {
        vec![UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 4,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }]
    };
    let lowered = |root_type: RootType, on: bool| {
        super::slot_view::TEST_ON.with(|c| c.set(on));
        let used = if root_type == RootType::Table {
            table_used()
        } else {
            vec![]
        };
        let l = lower_with(&words, vec![root(root_type, 0, 0)], used).unwrap();
        super::slot_view::TEST_ON.with(|c| c.set(false));
        l
    };
    let (off, on) = (
        lowered(RootType::ResourceHeap, false),
        lowered(RootType::ResourceHeap, true),
    );
    assert_ne!(off.dxil, on.dxil, "the heap-picked view reads the table");
    assert!(
        on.root_srvs.contains(&crate::emit::shader::SLOT_STRIDES),
        "the table is in the strides SRV: {:?}",
        on.root_srvs
    );
    let (off, on) = (
        lowered(RootType::Table, false),
        lowered(RootType::Table, true),
    );
    assert_ne!(off.dxil, on.dxil, "a table's view reads the table too");
    assert!(on.root_srvs.contains(&crate::emit::shader::SLOT_STRIDES));
}

fn lower_lds_spirv(words: &[u32], rsrc2: u32, bounds: bool) -> Vec<u32> {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2,
            threads: [32, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, false, 16).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    super::lds::TEST_BOUNDS.with(|c| c.set(Some(bounds)));
    let (lowered, spv) =
        crate::emit_spirv::capture_for_test(&crate::emit_spirv::SpirvLayout::default(), || {
            lower(&Parts {
                native: &native,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
                inputs: vec![],
                outputs: vec![],
                prims: vec![],
                mesh_stride: 0,
                geometry: None,
            })
        });
    super::lds::TEST_BOUNDS.with(|c| c.set(None));
    lowered.unwrap();
    spv.unwrap().0
}

fn count_spv_op(words: &[u32], op: u16) -> usize {
    let mut i = 5;
    let mut n = 0;
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        assert!(len > 0 && i + len <= words.len());
        if (words[i] & 0xFFFF) as u16 == op {
            n += 1;
        }
        i += len;
    }
    n
}

#[test]
fn lds_bounds_static_in_bounds_zero_overhead() {
    // v_mov_b32 v0, 0; v_mov_b32 v1, 7; ds_write_b32 v0, v1; ds_read_b32 v2, v0;
    // ds_write_b32 v0, v2 offset:4; s_endpgm
    let words = [
        0x7E00_0280,
        0x7E02_0287,
        0xD834_0000,
        0x0000_0100,
        0xD8D8_0000,
        0x0200_0000,
        0xD834_0004,
        0x0000_0200,
        S_ENDPGM,
    ];
    let on = lower_lds_spirv(&words, 1 << 15, true);
    let off = lower_lds_spirv(&words, 1 << 15, false);
    assert_eq!(
        count_spv_op(&on, 176 /* OpULessThan */),
        count_spv_op(&off, 176)
    );
    assert_eq!(
        count_spv_op(&on, 247 /* OpSelectionMerge */),
        count_spv_op(&off, 247)
    );
    assert!(count_spv_op(&on, 62 /* OpStore */) >= 2);
}

#[test]
fn lds_bounds_static_oob_dropped() {
    // rsrc2 = 1 << 15 => 512 B (128 dwords). Byte offset 512 is OOB.
    // v_mov_b32 v0, 512; v_mov_b32 v1, 7; ds_write_b32 v0, v1; ds_read_b32 v2, v0;
    // v_mov_b32 v3, 0; ds_write_b32 v3, v2; s_endpgm
    let words = [
        0x7E00_02FF,
        512,
        0x7E02_0287,
        0xD834_0000,
        0x0000_0100,
        0xD8D8_0000,
        0x0200_0000,
        0x7E06_0280,
        0xD834_0000,
        0x0000_0203,
        S_ENDPGM,
    ];
    let on = lower_lds_spirv(&words, 1 << 15, true);
    let off = lower_lds_spirv(&words, 1 << 15, false);
    // OOB write and OOB read are dropped (only the in-bounds write of 0 to v3=0 remains).
    assert_eq!(count_spv_op(&on, 62 /* OpStore */), 1);
    assert_eq!(count_spv_op(&on, 61 /* OpLoad */), 0);
    assert_eq!(count_spv_op(&off, 62 /* OpStore */), 2);
    assert!(count_spv_op(&off, 61 /* OpLoad */) >= 1);
}

#[test]
fn lds_bounds_dynamic_load_store_and_atomic_guarded() {
    // Dynamic v0 (thread id):
    // ds_write_b32 v0, v1; ds_read_b32 v2, v0; ds_write_b32 v0, v2 offset:4;
    // ds_add_u32 v0, v1; s_endpgm
    let words = [
        0xD834_0000,
        0x0000_0100, // ds_write_b32 v0, v1
        0xD8D8_0000,
        0x0200_0000, // ds_read_b32 v2, v0
        0xD834_0004,
        0x0000_0200, // ds_write_b32 v0, v2 offset:4
        0xD800_0000,
        0x0000_0100, // ds_add_u32 v0, v1
        S_ENDPGM,
    ];
    // With a large LDS (32 KiB = 8192 dwords), `LocalInvocationId.x` (0..63) is statically
    // proven in bounds by `ssa::known`, eliminating every bounds check, guard, and select.
    let proven_on = lower_lds_spirv(&words, 1 << 15, true);
    let proven_off = lower_lds_spirv(&words, 1 << 15, false);
    assert_eq!(
        count_spv_op(&proven_on, 176 /* OpULessThan */),
        count_spv_op(&proven_off, 176)
    );
    assert_eq!(
        count_spv_op(&proven_on, 247 /* OpSelectionMerge */),
        count_spv_op(&proven_off, 247)
    );
    assert_eq!(
        count_spv_op(&proven_on, 169 /* OpSelect */),
        count_spv_op(&proven_off, 169)
    );

    // With an unbounded dynamic address (v1 = s0, WorkgroupId.x) and 32 KiB LDS, every
    // dynamic load, store, and atomic keeps its exact bounds guard.
    let unbounded = [
        0x7E02_0200, // v_mov_b32 v1, s0
        0xD834_0000,
        0x0000_0201, // ds_write_b32 v1, v2
        0xD8D8_0000,
        0x0200_0001, // ds_read_b32 v2, v1
        0xD834_0004,
        0x0000_0201, // ds_write_b32 v1, v2 offset:4
        0xD800_0000,
        0x0000_0201, // ds_add_u32 v1, v2
        S_ENDPGM,
    ];
    let on = lower_lds_spirv(&unbounded, (1 << 15) | (1 << 7), true);
    let off = lower_lds_spirv(&unbounded, (1 << 15) | (1 << 7), false);
    // 4 dynamic LDS accesses at two offsets (v0+0 shared by write/read/atomic via GVN, plus v0+4).
    assert_eq!(
        count_spv_op(&on, 176 /* OpULessThan */),
        count_spv_op(&off, 176) + 2
    );
    // Writes and atomic are guarded with OpSelectionMerge; read is branchless (clamped index + select 0).
    assert!(count_spv_op(&on, 247 /* OpSelectionMerge */) >= count_spv_op(&off, 247) + 2);
    // Read adds 2 OpSelect (clamp index + select 0 on OOB).
    assert!(count_spv_op(&on, 169 /* OpSelect */) >= count_spv_op(&off, 169) + 2);
}

#[test]
fn lds_read_coalesce_b64_b128_and_read2() {
    // Dynamic v0:
    // ds_read_b128 v[4:7], v0
    // ds_read_b64 v[8:9], v0 offset:16
    // ds_read2_b32 v[10:11], v0 offset0:2 offset1:3
    // ds_write_b32 v0, v4 offset:0
    // ds_write_b32 v0, v8 offset:4
    // ds_write_b32 v0, v10 offset:8
    // s_endpgm
    let words = [
        0xDBFC_0000,
        0x0400_0000, // ds_read_b128 v[4:7], v0
        0xD9D8_0010,
        0x0800_0000, // ds_read_b64 v[8:9], v0 offset:16
        0xD8DC_0302,
        0x0A00_0000, // ds_read2_b32 v[10:11], v0 offset0:2 offset1:3
        0xD834_0000,
        0x0000_0400, // ds_write_b32 v0, v4
        0xD834_0004,
        0x0000_0500, // ds_write_b32 v0, v5 offset:4
        0xD834_0008,
        0x0000_0600, // ds_write_b32 v0, v6 offset:8
        0xD834_000C,
        0x0000_0700, // ds_write_b32 v0, v7 offset:12
        0xD834_0010,
        0x0000_0800, // ds_write_b32 v0, v8 offset:16
        0xD834_0014,
        0x0000_0900, // ds_write_b32 v0, v9 offset:20
        0xD834_0018,
        0x0000_0A00, // ds_write_b32 v0, v10 offset:24
        0xD834_001C,
        0x0000_0B00, // ds_write_b32 v0, v11 offset:28
        S_ENDPGM,
    ];
    // With a large LDS (32 KiB), `LocalInvocationId.x` (0..63) proves all three reads in bounds,
    // so `ssa::passes` collapses every coalesced OpSelectionMerge diamond and OpPhi.
    crate::emit_spirv::options::TEST_LDS_READ_COALESCE.set(Some(true));
    let proven_on = lower_lds_spirv(&words, 1 << 15, true);
    crate::emit_spirv::options::TEST_LDS_READ_COALESCE.set(Some(false));
    let proven_off = lower_lds_spirv(&words, 1 << 15, true);
    crate::emit_spirv::options::TEST_LDS_READ_COALESCE.set(None);
    assert_eq!(count_spv_op(&proven_on, 247 /* OpSelectionMerge */), 0);
    assert_eq!(count_spv_op(&proven_off, 247 /* OpSelectionMerge */), 0);
    assert_eq!(count_spv_op(&proven_on, 245 /* OpPhi */), 0);

    // With an unbounded dynamic address (v1 = s0, WorkgroupId.x) and 32 KiB LDS,
    // coalesced reads retain their OpSelectionMerge fast/slow diamonds and OpPhi nodes.
    let unbounded = [
        0x7E02_0200, // v_mov_b32 v1, s0
        0xDBFC_0000,
        0x0400_0001, // ds_read_b128 v[4:7], v1
        0xD9D8_0010,
        0x0800_0001, // ds_read_b64 v[8:9], v1 offset:16
        0xD8DC_0302,
        0x0A00_0001, // ds_read2_b32 v[10:11], v1 offset0:2 offset1:3
        0xD834_0000,
        0x0000_0401, // ds_write_b32 v1, v4
        0xD834_0004,
        0x0000_0501, // ds_write_b32 v1, v5 offset:4
        0xD834_0008,
        0x0000_0601, // ds_write_b32 v1, v6 offset:8
        0xD834_000C,
        0x0000_0701, // ds_write_b32 v1, v7 offset:12
        0xD834_0010,
        0x0000_0801, // ds_write_b32 v1, v8 offset:16
        0xD834_0014,
        0x0000_0901, // ds_write_b32 v1, v9 offset:20
        0xD834_0018,
        0x0000_0A01, // ds_write_b32 v1, v10 offset:24
        0xD834_001C,
        0x0000_0B01, // ds_write_b32 v1, v11 offset:28
        S_ENDPGM,
    ];
    crate::emit_spirv::options::TEST_LDS_READ_COALESCE.set(Some(true));
    let on = lower_lds_spirv(&unbounded, (1 << 15) | (1 << 7), true);
    crate::emit_spirv::options::TEST_LDS_READ_COALESCE.set(Some(false));
    let off = lower_lds_spirv(&unbounded, (1 << 15) | (1 << 7), true);
    crate::emit_spirv::options::TEST_LDS_READ_COALESCE.set(None);

    // Coalesced reads emit 1 OpSelectionMerge diamond per multi-dword read (3 total)
    // with fast contiguous loads + slow clamped fallback for partial-OOB/wrap.
    assert!(
        count_spv_op(&on, 247 /* OpSelectionMerge */) >= count_spv_op(&off, 247) + 3,
        "expected >= 3 added OpSelectionMerge diamonds: on={}, off={}",
        count_spv_op(&on, 247),
        count_spv_op(&off, 247)
    );
    // And each coalesced read adds OpPhi nodes in its merge block.
    assert!(
        count_spv_op(&on, 245 /* OpPhi */) >= count_spv_op(&off, 245) + 8,
        "expected >= 8 added OpPhi nodes (4+2+2): on={}, off={}",
        count_spv_op(&on, 245),
        count_spv_op(&off, 245)
    );
    // Slow path still retains exact per-dword bounds checking (partial-OOB = 0, 32-bit wrap).
    assert!(count_spv_op(&on, 169 /* OpSelect */) >= count_spv_op(&off, 169));
}

#[test]
fn lds_read_coalesce_guarded_with_f32_old_reg() {
    // Regression test for Wave 9A (#3334):
    // v4 holds a Value::F32 (from v_add_f32), then exec is narrowed (guard = Some(g)),
    // then ds_read_b128 v[4:7], v0 runs under that guard.
    // `old` for v4 MUST be resolved/bitcast in `head` BEFORE `begin_guarded(guard)`,
    // otherwise the BitCast lands inside `join` and violates SSA dominance for the outer OpPhi.
    let words = [
        0x0608_0300, // v_add_f32 v4, v0, v1
        0x7D88_008A, // v_cmp_gt_u32 vcc, 10, v0 (true for lanes 0..9, false for 10..31)
        0xBE94_3C6A, // s_and_saveexec_b32 s20, vcc_lo
        0xDBFC_0000,
        0x0400_0000, // ds_read_b128 v[4:7], v0
        0xD834_0000,
        0x0000_0400, // ds_write_b32 v0, v4
        0xD834_0004,
        0x0000_0500, // ds_write_b32 v0, v5 offset:4
        0xD834_0008,
        0x0000_0600, // ds_write_b32 v0, v6 offset:8
        0xD834_000C,
        0x0000_0700, // ds_write_b32 v0, v7 offset:12
        0xBEFE_0314, // s_mov_b32 exec_lo, s20
        S_ENDPGM,
    ];
    crate::emit_spirv::options::TEST_LDS_READ_COALESCE.set(Some(true));
    let on = lower_lds_spirv(&words, 1 << 15, true);
    crate::emit_spirv::options::TEST_LDS_READ_COALESCE.set(None);
    assert!(count_spv_op(&on, 247 /* OpSelectionMerge */) >= 2);
    assert!(count_spv_op(&on, 245 /* OpPhi */) >= 4);
}
