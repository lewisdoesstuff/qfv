//! Interpolation modes and element order: a vertex shader's outputs against the console's `PSV0`.

use super::container::{self, Psv, SigElement};
use super::*;
use crate::native::{StageIo, Usage, VsOutput};

fn element(name: &str, index: u32, kind: u8, comp: u8, row: u32, col: u8) -> SigElement {
    SigElement {
        name: name.into(),
        index,
        kind,
        comp,
        interp: 0,
        row: Some(row),
        col,
        cols: if kind == 3 { 4 } else { 1 },
        usage: 0,
        half: false,
    }
}

/// The console's vertex outputs: a nointerpolation float in column 1 of
/// row 0 (element 0) and an integer in column 0 (element 1), as the
/// title packs them; the position in row 1.
fn outputs() -> Vec<SigElement> {
    let mut flat = element("TEXCOORD", 2, 0, 9, 0, 1);
    flat.interp = 1;
    let mut int = element("TEXCOORD", 14, 0, 5, 0, 0);
    int.interp = 1;
    let mut pos = element("SV_Position", 0, 3, 9, 1, 0);
    pos.interp = 4;
    vec![flat, int, pos]
}

/// The console's `PSV0` for a vertex program with `outputs`.
fn psv(outputs: &[SigElement]) -> Vec<u8> {
    container::psv(&Psv {
        stage: 1,
        flag: true,
        inputs: &[],
        outputs,
        prims: &[],
        mesh: None,
        geometry: None,
        bindings: &[],
        threads: [0; 3],
        wave_size: None,
        entry_name: false,
    })
}

/// Translates a vertex program exporting v1 to row 0 (x, y) and v4 to
/// the position, with the console's `OSG1` of [`outputs`] and, with
/// `modes`, its `PSV0`.
fn vertex(modes: bool) -> HostShader {
    let words: &[u32] = &[
        0xF800_08CF,
        0x0404_0404, // exp pos0 v4, v4, v4, v4 done
        0xF800_0203,
        0x0101_0101, // exp param0 v1, v1, off, off
        0xBF81_0000, // s_endpgm
    ];
    let native = NativeProgram {
        stage: HwStage::Vs,
        wave64: false,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Vs {
            inputs: vec![],
            outputs: vec![VsOutput {
                usage: Usage::Generic,
                row: 0,
                param: 0,
                fp16: false,
                pack2: false,
            }],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let mut els = outputs();
    let osg1 = container::signature(&els, false);
    let psv0 = psv(&els);
    let mut parts = vec![(FourCC::OSG1, &osg1[..])];
    if modes {
        parts.push((FourCC::PSV0, &psv0[..]));
    }
    let bytes = crate::dxbc::build(&parts);
    let c = Container::parse(&bytes).unwrap();
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, None).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let st = structure::structure(&p).unwrap();
    els.clear();
    emit(&c, &native, &p, &st, &io, &res).unwrap()
}

/// The modes the console's `PSV0` declares are read back per element.
#[test]
fn console_modes_come_from_psv0() {
    let els = outputs();
    let modes = console_modes(&psv(&els)).unwrap();
    assert!(modes[0].is_empty() && modes[2].is_empty());
    for e in &els {
        assert_eq!(console_mode(&modes[1], e), Some(e.interp), "{}", e.name);
    }
    let mut other = els[0].clone();
    other.index = 3;
    assert_eq!(console_mode(&modes[1], &other), None);
}

/// A float the console declares nointerpolation, packed into a row
/// with an integer, keeps the console's mode: as linear (the default
/// for floats) the validator refused the row.
#[test]
fn a_vertex_output_takes_the_consoles_mode() {
    let shader = vertex(true);
    let c = Container::parse(&shader.dxil).unwrap();
    let modes = console_modes(c.part(FourCC::PSV0).unwrap().data).unwrap();
    let flat = &outputs()[0];
    assert_eq!(console_mode(&modes[1], flat), Some(1));
    #[cfg(windows)]
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone()).unwrap();
        // Without the console's modes the row mixes two.
        let e = v.validate(&mut vertex(false).dxil.clone()).unwrap_err();
        assert!(e.contains("interpolation mode"), "{e}");
    }
}

/// Elements sharing a register follow in element order in `OSG1`
/// (by their names' offsets, as the validator sorts them), not by
/// column.
#[test]
fn rows_sharing_a_register_follow_element_order() {
    let part = container::signature(&outputs(), false);
    let rows = signature(&part).unwrap();
    let names: Vec<(u32, u8)> = rows.iter().map(|e| (e.index, e.col)).collect();
    assert_eq!(names, vec![(2, 1), (14, 0), (0, 0)]);
}

/// An unread element takes the mode of the read ones packed into its
/// row; one in a row whose read elements disagree, or that no element
/// reads, keeps its own.
#[test]
fn unread_elements_take_their_rows_mode() {
    let mut weighed = element("TEXCOORD", 1, 0, 9, 2, 0);
    weighed.cols = 3;
    weighed.interp = 1;
    weighed.usage = 0b111;
    let mut unread = element("TEXCOORD", 4, 0, 9, 2, 3);
    unread.interp = 2;
    let mut alone = element("TEXCOORD", 5, 0, 9, 3, 0);
    alone.interp = 2;
    let mut els = vec![weighed, unread, alone];
    container::settle_row_modes(&mut els);
    assert_eq!(els.iter().map(|e| e.interp).collect::<Vec<_>>(), [1, 1, 2]);
}
