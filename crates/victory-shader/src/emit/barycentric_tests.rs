//! Barycentrics read as values, and interpolation written out over the vertices.

use super::container::SigElement;
use super::*;
use crate::native::{PsInput, StageIo, Usage};

/// `SPI_PS_INPUT_ADDR` bits: PERSP_CENTER, LINEAR_CENTER.
const PERSP_CENTER: u32 = 1 << 1;
const LINEAR_CENTER: u32 = 1 << 5;

/// `exp mrt0, v<r>, v<r>, v<r>, v<r> done vm`.
fn exp_mrt0(r: u32) -> [u32; 2] {
    [0xF800_180F, r * 0x0101_0101]
}

/// VOP2 `v_add_f32 v<dst>, v<a>, v<b>`.
fn v_add_f32(dst: u32, a: u32, b: u32) -> u32 {
    3 << 25 | dst << 17 | b << 9 | (256 + a)
}

fn element(name: &str, kind: u8, row: u32) -> SigElement {
    SigElement {
        name: name.into(),
        index: 0,
        kind,
        comp: 9,
        interp: 0,
        row: Some(row),
        col: 0,
        cols: 4,
        usage: 0,
        half: false,
    }
}

/// Translates a pixel program with the input VGPRs `input_addr`
/// enables and one float4 TEXCOORD0 attribute (attr 0, row 0).
fn pixel(words: &[u32], input_addr: u32) -> Result<HostShader, ShaderError> {
    pixel_inputs(words, input_addr, false)
}

/// As [`pixel`], with TEXCOORD0 16-bit (`fp16`) or 32-bit.
fn pixel_inputs(words: &[u32], input_addr: u32, fp16: bool) -> Result<HostShader, ShaderError> {
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![PsInput {
                usage: Usage::Generic,
                row: 0,
                mask: 0b1111,
                attr: 0,
                flat: false,
                fp16,
                pack2: false,
                row2: 0,
            }],
            input_addr,
            db_shader_control: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let mut target = element("SV_Target", 16, 0);
    target.usage = 15;
    let mut texcoord = element("TEXCOORD", 0, 0);
    texcoord.half = fp16;
    let isg1 = container::signature(&[texcoord], true);
    let osg1 = container::signature(&[target], false);
    let bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
    let c = Container::parse(&bytes).unwrap();
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
    let res = resource::track(&p, &native.layout, native.stage, None)?;
    let io = io::raise(&p, &native)?;
    let st = structure::structure(&p)?;
    emit(&c, &native, &p, &st, &io, &res)
}

/// The translation's `SFI0` features and `ISG1` rows.
fn parts(shader: &HostShader) -> (u64, Vec<SigElement>) {
    let c = Container::parse(&shader.dxil).unwrap();
    let sfi0 = c.part(FourCC::SFI0).unwrap().data.try_into().unwrap();
    (
        u64::from_le_bytes(sfi0),
        signature(c.part(FourCC::ISG1).unwrap().data).unwrap(),
    )
}

fn validate(shader: &HostShader) {
    #[cfg(windows)]
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone()).unwrap();
    }
    let _ = shader;
}

/// Custom interpolation reads I and J (v0, v1 with PERSP_CENTER) as
/// plain floats: they are channels y and z of `SV_Barycentrics`, the
/// weights of vertices 1 and 2.
#[test]
fn barycentrics_read_as_values_are_sv_barycentrics() {
    let [e0, e1] = exp_mrt0(2);
    let words = [v_add_f32(2, 0, 1), e0, e1, 0xBF81_0000];
    let shader = pixel(&words, PERSP_CENTER).unwrap();
    let (features, inputs) = parts(&shader);
    assert_ne!(features & 0x2_0000, 0, "no Barycentrics feature");
    let bary: Vec<_> = inputs.iter().filter(|e| e.kind == 28).collect();
    assert_eq!(bary.len(), 1, "{inputs:?}");
    assert_eq!((bary[0].index, bary[0].col, bary[0].cols), (0, 0, 3));
    // Not packed: the validator wants packing location -1.
    assert_eq!(bary[0].row, None);
    // Only y and z (I and J) are read.
    let isg1 = Container::parse(&shader.dxil).unwrap();
    let isg1 = isg1.part(FourCC::ISG1).unwrap().data;
    let rw: Vec<u8> = (0..2).map(|k| isg1[8 + 32 * k + 25]).collect();
    assert!(rw.contains(&0b110), "{rw:?}");
    validate(&shader);
}

/// Two kinds of barycentrics read directly: one element per mode.
#[test]
fn two_barycentric_modes_get_two_elements() {
    // v0-v1 perspective i, j; v2-v3 linear i, j.
    let [e0, e1] = exp_mrt0(4);
    let words = [v_add_f32(4, 0, 3), e0, e1, 0xBF81_0000];
    let shader = pixel(&words, PERSP_CENTER | LINEAR_CENTER).unwrap();
    let (_, inputs) = parts(&shader);
    let mut indices: Vec<u32> = inputs
        .iter()
        .filter(|e| e.kind == 28)
        .map(|e| e.index)
        .collect();
    indices.sort();
    assert_eq!(indices, [0, 1], "{inputs:?}");
    validate(&shader);
}

/// I and J only fed to `v_interp_*` stay host interpolation: no
/// barycentrics are declared.
#[test]
fn interpolation_alone_declares_no_barycentrics() {
    let [e0, e1] = exp_mrt0(2);
    let words = [
        0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
        0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
        e0,
        e1,
        0xBF81_0000,
    ];
    let shader = pixel(&words, PERSP_CENTER).unwrap();
    let (features, inputs) = parts(&shader);
    assert_eq!(features & 0x2_0000, 0);
    assert!(inputs.iter().all(|e| e.kind != 28), "{inputs:?}");
    validate(&shader);
}

/// Both: the attribute is interpolated and J is used as a value.
#[test]
fn interpolation_and_a_barycentric_value_together() {
    let [e0, e1] = exp_mrt0(3);
    let words = [
        0xC808_0000,        // v_interp_p1_f32 v2, v0, attr0.x
        0xC809_0001,        // v_interp_p2_f32 v2, v1, attr0.x
        v_add_f32(3, 2, 1), // v3 = attribute + j
        e0,
        e1,
        0xBF81_0000,
    ];
    let shader = pixel(&words, PERSP_CENTER).unwrap();
    let (features, inputs) = parts(&shader);
    assert_ne!(features & 0x2_0000, 0);
    assert_eq!(inputs.iter().filter(|e| e.kind == 28).count(), 1);
    validate(&shader);
}
/// The `PSV0` interpolation mode of TEXCOORD0 (row 0, x-w, float).
fn texcoord_mode(shader: &HostShader) -> u8 {
    let c = Container::parse(&shader.dxil).unwrap();
    let psv = c.part(FourCC::PSV0).unwrap().data;
    let row = [1, 0, 0x44, 0, 3];
    let at = psv.windows(5).position(|w| w == row).unwrap();
    psv[at + 5]
}

const S_ENDPGM: u32 = 0xBF81_0000;

/// An interpolation whose i is computed (`v_mul_f32 v3, 0.5, v0`) reads
/// the attribute's vertices: TEXCOORD0 becomes constant, read with
/// `attributeAtVertex`; i and j are `SV_Barycentrics` values.
#[test]
fn computed_barycentrics_read_the_vertices() {
    let [e0, e1] = exp_mrt0(2);
    let words = [
        0x1006_00F0, // v_mul_f32 v3, 0.5, v0
        0xC808_0003, // v_interp_p1_f32 v2, v3, attr0.x
        0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
        e0,
        e1,
        S_ENDPGM,
    ];
    let shader = pixel(&words, PERSP_CENTER).unwrap();
    let (features, inputs) = parts(&shader);
    assert_ne!(features & 0x2_0000, 0, "no Barycentrics feature");
    assert_eq!(inputs.iter().filter(|e| e.kind == 28).count(), 1);
    assert_eq!(texcoord_mode(&shader), 1);
    validate(&shader);
}

/// Weights from constants alone: the vertices, no `SV_Barycentrics`.
#[test]
fn constant_weights_need_no_barycentrics() {
    let [e0, e1] = exp_mrt0(2);
    let words = [
        0x7E06_02F0, // v_mov_b32 v3, 0.5
        0xC808_0003, // v_interp_p1_f32 v2, v3, attr0.x
        0xC809_0003, // v_interp_p2_f32 v2, v3, attr0.x
        e0,
        e1,
        S_ENDPGM,
    ];
    let shader = pixel(&words, PERSP_CENTER).unwrap();
    let (features, inputs) = parts(&shader);
    assert_ne!(features & 0x2_0000, 0, "no Barycentrics feature");
    assert!(inputs.iter().all(|e| e.kind != 28), "{inputs:?}");
    assert_eq!(texcoord_mode(&shader), 1);
    validate(&shader);
}

/// The same attribute interpolated with the loaded i and j and with a
/// computed j: both from its vertices, the first weighed with
/// `SV_Barycentrics`.
#[test]
fn computed_and_loaded_barycentrics_on_one_attribute() {
    let [e0, e1] = exp_mrt0(2);
    let words = [
        0xC810_0100, // v_interp_p1_f32 v4, v0, attr0.y
        0xC811_0101, // v_interp_p2_f32 v4, v1, attr0.y
        0x1006_02F0, // v_mul_f32 v3, 0.5, v1
        0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
        0xC809_0003, // v_interp_p2_f32 v2, v3, attr0.x
        v_add_f32(2, 2, 4),
        e0,
        e1,
        S_ENDPGM,
    ];
    let shader = pixel(&words, PERSP_CENTER).unwrap();
    let (_, inputs) = parts(&shader);
    assert_eq!(inputs.iter().filter(|e| e.kind == 28).count(), 1);
    assert_eq!(texcoord_mode(&shader), 1);
    validate(&shader);
}

/// A 16-bit interpolation's first half (`v_interp_p1ll_f16`) leaves its
/// f32 result in a register the second half does not write; the compiler
/// then reuses that register for an f16 (`v_fma_mixlo_f16`), keeping the
/// dead high half. PS_DeferredTextured and the vehicle-livery deferred
/// programs do this: the kept half must not stop the program.
#[test]
fn half_write_over_a_first_half_of_an_interpolation() {
    let [e0, e1] = exp_mrt0(2);
    let words = [
        0xD742_0008,
        0x0002_0000, // v_interp_p1ll_f16 v8, v0, attr0.x
        0xD75A_0009,
        0x0422_0200, // v_interp_p2_f16 v9, v1, attr0.x, v8
        0xCC21_0008,
        0x0A01_E509, // v_fma_mixlo_f16 v8, sel_lo(v9), 1.0, 0
        0x7E04_1708, // v_cvt_f32_f16 v2, v8
        e0,
        e1,
        S_ENDPGM,
    ];
    let shader = pixel_inputs(&words, PERSP_CENTER, true).unwrap();
    validate(&shader);
    // A first half read whole: since the fork's a803c87 merge
    // (`VICTORY_FIRST_HALF`, on unless `=0`) it is read as data, and the
    // program translates.
    let [e0, e1] = exp_mrt0(8);
    let words = [
        0xD742_0008,
        0x0002_0000, // v_interp_p1ll_f16 v8, v0, attr0.x
        0xD75A_0009,
        0x0422_0200, // v_interp_p2_f16 v9, v1, attr0.x, v8
        e0,
        e1,
        S_ENDPGM,
    ];
    if std::env::var_os("VICTORY_FIRST_HALF").is_none_or(|v| v != "0") {
        validate(&pixel_inputs(&words, PERSP_CENTER, true).unwrap());
    } else {
        assert!(pixel_inputs(&words, PERSP_CENTER, true).is_err());
    }
}

/// `v_interp_p2_f16` with op_sel[3] (VOP3 bit 14) writes the high half of
/// its destination and keeps the low half (dagorhir 2a22c234): the low
/// half read after it is not the interpolation, so the two translate
/// differently, and both validate.
#[test]
fn interp_p2_f16_op_sel_writes_the_high_half() {
    let [e0, e1] = exp_mrt0(2);
    let program = |opsel_hi_dst: bool| {
        [
            0xD742_0008,
            0x0002_0000, // v_interp_p1ll_f16 v8, v0, attr0.x
            0xD75A_0009 | if opsel_hi_dst { 0x4000 } else { 0 },
            0x0422_0200, // v_interp_p2_f16 v9, v1, attr0.x, v8 [op_sel:[0,0,0,1]]
            0x7E04_1709, // v_cvt_f32_f16 v2, v9 (the low half)
            e0,
            e1,
            S_ENDPGM,
        ]
    };
    let low = pixel_inputs(&program(false), PERSP_CENTER, true).unwrap();
    let high = pixel_inputs(&program(true), PERSP_CENTER, true).unwrap();
    validate(&low);
    validate(&high);
    assert_ne!(
        low.dxil, high.dxil,
        "op_sel[3] must change where the result goes"
    );
}

/// P10 of an attribute the program interpolates is P1 - P0.
#[test]
fn p10_of_an_interpolated_attribute() {
    let [e0, e1] = exp_mrt0(2);
    let words = [
        0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
        0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
        0xC812_0000, // v_interp_mov_f32 v4, p10, attr0.x
        v_add_f32(2, 2, 4),
        e0,
        e1,
        S_ENDPGM,
    ];
    let shader = pixel(&words, PERSP_CENTER).unwrap();
    assert_eq!(texcoord_mode(&shader), 1);
    validate(&shader);
    // Alone, what the hardware holds is not known.
    let [e0, e1] = exp_mrt0(4);
    let words = [0xC812_0000, e0, e1, S_ENDPGM];
    assert!(pixel(&words, PERSP_CENTER).is_err());
}
