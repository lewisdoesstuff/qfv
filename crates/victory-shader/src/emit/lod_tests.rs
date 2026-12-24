//! `image_get_lod` on an array: `calculateLOD` takes the coordinates
//! without the slice, which is undef. The title's `PS_DeferredTextured_AlphaClip`,
//! `PS_MirrorReflectionDeferredTextured_AlphaClip` and
//! `PS_VfxVBuffer_AlphaClip` query a 2D array's level this way.

use super::container::SigElement;
use super::test_host::{Operand, calls, check_spirv};
use super::*;
use crate::native::{RootParam, StageIo};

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

/// A pixel program: the image at entry 0 of the table at s0, an immediate
/// sampler, `image_get_lod` at (0.5, 0.5[, slice 1.0]) with `dim`, both
/// results exported.
fn lod_program(dim: u32) -> Vec<u32> {
    vec![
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
        0x7E08_02F2, // v_mov_b32 v4, 1.0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        // image_get_lod v[6:7], v[2:4], s[8:15], s[16:19] dmask:0x3 dim:<dim>
        0xF180_0300 | dim << 3,
        0x0082_0602,
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xF800_180F,
        0x0706_0706, // exp mrt0 v6, v7, v6, v7 done vm
        0xBF81_0000, // s_endpgm
    ]
}

fn translate(words: &[u32]) -> HostShader {
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 8,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![],
            input_addr: PERSP_CENTER,
            db_shader_control: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let isg1 = container::signature(&[], true);
    let osg1 = container::signature(&[target()], false);
    let bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
    let c = Container::parse(&bytes).unwrap();
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, None).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let st = structure::structure(&p).unwrap();
    emit(&c, &native, &p, &st, &io, &res).unwrap()
}

#[test]
fn an_arrays_level_query_leaves_the_slice_undef() {
    // SQ_RSRC_IMG_2D, _1D_ARRAY, _2D_ARRAY.
    for (dim, coordinates) in [(1, 2), (4, 1), (5, 2)] {
        let shader = translate(&lod_program(dim));
        check_spirv(&shader);
        // (operands: the opcode, handle, sampler, three coordinates, clamped)
        for level in calls(&shader, "calculateLOD") {
            assert_eq!(level.len(), 7);
            for (k, c) in level[3..6].iter().enumerate() {
                assert_eq!(*c == Operand::Undef, k >= coordinates, "{dim}: {level:?}");
            }
        }
    }
}
