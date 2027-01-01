//! A pixel shader's reads within its quad reach helper lanes
//! (`quad_helpers.rs`): a derivative taken by hand across the quad, at a
//! triangle's edge, is the same as inside it.

use super::bitcode::{Attr, Term};
use super::container::SigElement;
use super::shader::Shader;
use super::test_host::{Draw, Host, bare, calls};
use super::*;
use crate::native::StageIo;

/// `SPI_PS_INPUT_ADDR`: POS_X_FLOAT (v0 is the pixel's x).
const POS_X: u32 = 1 << 8;

pub(super) fn element(name: &str, kind: u8, interp: u8, usage: u8) -> SigElement {
    SigElement {
        name: name.into(),
        index: 0,
        kind,
        comp: 9,
        interp,
        row: Some(0),
        col: 0,
        cols: 4,
        usage,
        half: false,
    }
}

/// How [`program`] reads the other lanes of its quad.
#[derive(Clone, Copy, Debug, PartialEq)]
enum How {
    /// `ds_swizzle_b32` in quad mode.
    Swizzle,
    /// DPP `quad_perm`.
    QuadPerm,
    /// DPP8, each half of the eight picking in itself.
    Dpp8,
}

const HOWS: [How; 3] = [How::Swizzle, How::QuadPerm, How::Dpp8];

/// v2 = v0 of the quad's lane 0, v3 = v0 of its lane 1, v4 = v3 - v2: the
/// coarse x derivative of the pixel's x, 1 in every pixel, the lanes read
/// as `how` says. Exports v4, v0, v2, v3.
fn program(how: How) -> Vec<u32> {
    let mut words = Vec::new();
    for (dst, pattern) in [(2u32, 0x00u32), (3, 0x55)] {
        match how {
            How::Swizzle => {
                // ds_swizzle_b32 v<dst>, v0 offset:0x80<pattern> (quad mode)
                words.push(0xD800_0000 | 0x35 << 18 | 0x80 << 8 | pattern);
                words.push(dst << 24);
            }
            How::QuadPerm => {
                // v_mov_b32_dpp v<dst>, v0 quad_perm:<pattern> row_mask:0xf bank_mask:0xf
                words.push(0x7E00_0000 | dst << 17 | 1 << 9 | 0xFA);
                words.push(0xFF00_0000 | pattern << 8);
            }
            How::Dpp8 => {
                // v_mov_b32_dpp8 v<dst>, v0 dpp8:[...]: lane i of the eight
                // picks lane (i & 4) + (pattern's lane), its own quad's.
                let pick = pattern & 3;
                let sel = (0..8u32).fold(0, |s, lane| s | ((lane & 4) + pick) << (3 * lane));
                words.push(0x7E00_0000 | dst << 17 | 1 << 9 | 0xE9);
                words.push(sel << 8);
            }
        }
    }
    if how == How::Swizzle {
        words.push(0xBF8C_C07F); // s_waitcnt lgkmcnt(0)
    }
    words.push(4 << 25 | 4 << 17 | 2 << 9 | (256 + 3)); // v_sub_f32 v4, v3, v2
    words.extend([0xF800_180F, 0x0302_0004]); // exp mrt0 v4, v0, v2, v3 done vm
    words.push(0xBF81_0000); // s_endpgm
    words
}

fn translate(words: &[u32]) -> HostShader {
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![],
            input_addr: POS_X,
            db_shader_control: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let isg1 = container::signature(&[element("SV_Position", 3, 4, 1)], true);
    let osg1 = container::signature(&[element("SV_Target", 16, 0, 15)], false);
    let bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
    let c = Container::parse(&bytes).unwrap();
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, None).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let st = structure::structure(&p).unwrap();
    emit(&c, &native, &p, &st, &io, &res).unwrap()
}

/// A vertex shader that passes its float4 position through.
pub(super) fn pass_through_vs() -> HostShader {
    let mut vs = Shader::new(false);
    vs.inputs = vec![element("POSITION", 0, 0, 15)];
    vs.outputs = vec![element("SV_Position", 3, 4, 15)];
    let b = vs.entry;
    for col in 0..4 {
        let args = [vs.m.i32(0), vs.m.i32(0), vs.m.i8(col), vs.m.undef(vs.t.i32)];
        let v = vs.op(b, "loadInput.f32", Attr::ReadNone, vs.t.f32, 4, &args);
        let args = [vs.m.i32(0), vs.m.i32(0), vs.m.i8(col), v];
        vs.op(b, "storeOutput.f32", Attr::NoUnwind, vs.t.void, 5, &args);
    }
    vs.m.terminate(b, Term::Ret);
    bare(HwStage::Vs, vs)
}

/// Draws the program over a triangle whose long edge crosses quads
/// diagonally, with the switch `on`; the covered texels and, of them, the
/// ones whose derivative is not 1.
fn draw(host: &Host, vs: &HostShader, how: How, on: bool) -> (usize, Vec<String>) {
    let was = quad_helpers::TEST.replace(Some(on));
    let ps = translate(&program(how));
    quad_helpers::TEST.set(was);
    let vertices = [
        -1.0, -1.0, 0.5, 1.0, //
        -1.0, 1.0, 0.5, 1.0, //
        1.0, -1.0, 0.5, 1.0f32,
    ];
    let size = 16u32;
    let texels = host.draw(&[vs, &ps], &Draw::Triangle(&vertices), (size, size));
    let mut covered = 0;
    let mut wrong = Vec::new();
    for (i, t) in texels.iter().enumerate() {
        // Uncovered texels keep the clear (x 0); covered ones hold x + 0.5.
        if t[1] == 0.0 {
            continue;
        }
        covered += 1;
        let x = (i as u32 % size) as f32 + 0.5;
        assert_eq!(t[1], x, "texel {i}: the pixel's own x");
        if t[0] != 1.0 {
            wrong.push(format!("texel {i}: {t:?}"));
        }
    }
    (covered, wrong)
}

/// With the switch, a pixel shader's quad permutations read through quad
/// operations; without it, through wave reads, as before.
#[test]
fn a_pixel_shaders_quad_reads_are_quad_operations() {
    for how in HOWS {
        let was = quad_helpers::TEST.replace(Some(true));
        let on = translate(&program(how));
        quad_helpers::TEST.set(Some(false));
        let off = translate(&program(how));
        quad_helpers::TEST.set(was);
        let [on, off] =
            [&on, &off].map(|s| ["quadReadLaneAt", "waveReadLaneAt"].map(|op| calls(s, op).len()));
        assert!(on[0] > 0 && on[1] == 0, "{how:?}: {on:?}");
        assert!(off[1] > 0 && off[0] == 0, "{how:?}: {off:?}");
    }
}

/// Drawn, the derivative is 1 in every pixel, at the edge too.
#[test]
fn gpu_a_quads_derivative_at_a_triangles_edge_reads_its_helper_lanes() {
    let vs = pass_through_vs();
    let Some(host) = Host::new() else { return };
    for how in HOWS {
        let (covered, wrong) = draw(&host, &vs, how, true);
        assert!(covered > 100, "{how:?}: only {covered} texels drawn");
        assert!(wrong.is_empty(), "{how:?}: {}", wrong.join("\n"));
        let (_, before) = draw(&host, &vs, how, false);
        eprintln!(
            "{how:?}: {} of {covered} texels wrong through wave reads",
            before.len()
        );
    }
}

/// Constant quad-mode `ds_swizzle_b32` patterns emit direct ops instead of 4× broadcast + select.
#[test]
fn quad_swizzle_fast_emits_single_op_for_broadcast_swap_identity() {
    let single = |pattern: u32| {
        let words = vec![
            0xD800_0000 | 0x35 << 18 | 0x80 << 8 | pattern, // ds_swizzle_b32 v2, v0 offset:0x80<pattern>
            2 << 24,
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xF800_180F,
            0x0202_0202, // exp mrt0 v2, v2, v2, v2 done vm
            0xBF81_0000, // s_endpgm
        ];
        translate(&words)
    };
    let was_h = quad_helpers::TEST.replace(Some(true));
    let was_f = crate::emit_spirv::options::TEST_QUAD_SWIZZLE_FAST.replace(Some(true));
    for pat in [0x00u32, 0x55, 0xAA, 0xFF] {
        let s = single(pat);
        assert_eq!(
            calls(&s, "quadReadLaneAt").len(),
            1,
            "broadcast 0x80{pat:02X} must emit 1 quadReadLaneAt"
        );
        assert_eq!(calls(&s, "quadOp").len(), 0);
    }
    for pat in [0xB1u32, 0x4E, 0x1B] {
        let s = single(pat);
        assert_eq!(
            calls(&s, "quadOp").len(),
            1,
            "swap 0x80{pat:02X} must emit 1 quadOp"
        );
        assert_eq!(calls(&s, "quadReadLaneAt").len(), 0);
    }
    let id = single(0xE4);
    assert_eq!(calls(&id, "quadReadLaneAt").len(), 0);
    assert_eq!(calls(&id, "quadOp").len(), 0);
    // Arbitrary pattern falls back to quad_pick (4× quadReadLaneAt).
    let arb = single(0x12);
    assert_eq!(calls(&arb, "quadReadLaneAt").len(), 4);
    crate::emit_spirv::options::TEST_QUAD_SWIZZLE_FAST.set(was_f);
    quad_helpers::TEST.set(was_h);
}
