//! The host's own float forms (`VICTORY_HOST_FLOAT`) against the spelled out ones, and what a
//! host does with denormals.

use super::*;
use crate::emit::test_host::{root_layout, spirv};

/// A probe, not a check (run with `--ignored --nocapture`): what each host
/// does with 32-bit denormals in translated code. The console flushes them
/// on input and output (`float_mode` 192 in every program header the GDK's
/// disassembler shows; the notes' picture/rdna2-compare-2026-11-30.md), so
/// it gives 0 for every case here. A program names no denormal mode unless it
/// has the bare forms ([`crate::emit_spirv::options::module_float_controls`]),
/// which leaves the host free to keep them.
#[test]
#[ignore = "a probe of the host's denormal mode: prints, asserts nothing"]
fn host_denormals_probe() {
    let two_30 = 2f32.powi(30).to_bits();
    // Each case gives a non-zero result if denormals are kept.
    let products = [
        // a denormal operand times a normal one (kept: a normal product)
        [0x007F_FFFF, two_30, 0, 0],
        [0x0000_0001, two_30, 0, 0],
        // two normals whose product is denormal (kept: 0x0040_0000)
        [0x0080_0000, 0.5f32.to_bits(), 0, 0],
    ];
    let sums = [
        // a denormal and zero (kept: the denormal)
        [0x007F_FFFF, 0, 0, 0],
        // two denormals (kept: their sum, denormal or the least normal)
        [0x0040_0000, 0x0000_0001, 0, 0],
        [0x0040_0000, 0x0040_0000, 0, 0],
    ];
    let ops = [
        ("v_mul_f32", 0x108, &products),
        ("v_mul_legacy_f32", 0x107, &products),
        ("v_add_f32", 0x103, &sums),
    ];
    for (name, op, cases) in ops {
        let shader = build_valu_cs(&vop3(op, 0, vgpr(1), vgpr(2), vgpr(3)));
        run_cases(&shader, cases, |i, inp, got| {
            let flushed = got & 0x7FFF_FFFF == 0;
            println!(
                "denormals: {name} case {i} ({:#010x}, {:#010x}) = {got:#010x}: {}",
                inp[0],
                inp[1],
                if flushed {
                    "flushed, as the console"
                } else {
                    "kept (the console gives 0)"
                }
            );
        });
    }
}

/// A zero against a denormal of its sign: the bare forms store a denormal that a min/max or
/// select passed through (Vulkan lets those keep one even under `DenormFlushToZero`); the next
/// float operation of a flushing module takes it as that zero.
fn stored_denormal(w: u32, i: u32) -> bool {
    let den = |b: u32| b & 0x7F80_0000 == 0;
    (w ^ i) & 0x8000_0000 == 0 && den(w) && den(i)
}

/// On this machine's card (NVIDIA), each `VICTORY_HOST_FLOAT` form gives, to
/// the bit, what the spelled-out form gives (NaNs: any NaN), over every pair
/// of a set of numbers chosen for the edges: both zeros, products that round
/// to a zero from factors that are not 0, values below the normal range,
/// infinities and NaN. Adapted from foxhound 03ab73969's test of its forms.
/// The bare forms declare the float controls the card has, as in the game; a
/// [`stored_denormal`] is as good as the zero.
#[test]
fn gpu_host_float_forms_give_the_spelled_out_bits() {
    use crate::emit::lower::host_float::{LEGACY, MAX_MIN, MED3};
    use crate::emit_spirv::options::TEST_FLOAT_CONTROLS;
    const ONE: u16 = 242;
    const MINUS_ONE: u16 = 243;
    const ZERO: u16 = 128;
    let Some(controls) = Host::new().map(|h| h.float_controls()) else {
        return;
    };
    let (a, b, c) = (vgpr(1), vgpr(2), vgpr(3));
    let saturated = vop3_mod(0x110, 5, vgpr(1), vgpr(1), 0, 0, 0, 0, true);
    let two = |x: [u32; 2], y: [u32; 2]| [x, y].concat();
    let bodies: [(&str, Vec<u32>, u32); 16] = [
        ("max", vop3(0x110, 0, a, b, 0).to_vec(), MAX_MIN),
        ("min", vop3(0x10F, 0, a, b, 0).to_vec(), MAX_MIN),
        ("max3", vop3(0x154, 0, a, b, c).to_vec(), MAX_MIN),
        ("min3", vop3(0x151, 0, a, b, c).to_vec(), MAX_MIN),
        ("max by 0", vop3(0x110, 0, a, ZERO, 0).to_vec(), MAX_MIN),
        (
            "min of -a and b",
            vop3_mod(0x10F, 0, a, b, 0, 0, 1, 0, false).to_vec(),
            MAX_MIN,
        ),
        ("med3 0 1", vop3(0x157, 0, a, ZERO, ONE).to_vec(), MED3),
        ("med3 1 0", vop3(0x157, 0, ONE, a, ZERO).to_vec(), MED3),
        (
            "med3 1 -1",
            vop3(0x157, 0, ONE, MINUS_ONE, a).to_vec(),
            MED3,
        ),
        ("mul_legacy", vop3(0x107, 0, a, b, 0).to_vec(), LEGACY),
        (
            "mul_legacy by itself",
            vop3(0x107, 0, a, a, 0).to_vec(),
            LEGACY,
        ),
        (
            "mul_legacy by a constant",
            vop3(0x107, 0, a, MINUS_ONE, 0).to_vec(),
            LEGACY,
        ),
        (
            "mul_legacy of a saturated",
            two(saturated, vop3(0x107, 0, vgpr(5), b, 0)),
            LEGACY,
        ),
        ("mad_legacy", vop3(0x140, 0, a, b, c).to_vec(), LEGACY),
        (
            "max of a mul_legacy",
            two(vop3(0x107, 5, a, b, 0), vop3(0x110, 0, vgpr(5), c, 0)),
            LEGACY | MAX_MIN,
        ),
        (
            "min3 of a mul_legacy",
            two(vop3(0x107, 5, a, b, 0), vop3(0x151, 0, vgpr(5), c, a)),
            LEGACY | MAX_MIN,
        ),
    ];
    let numbers = [
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        0.3,
        -2.5e-7,
        3e38,
        -3e38,
        1e-30,
        -1e-30,
        1e-40,
        -1e-40,
        1e-20,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let mut cases = Vec::new();
    for (i, x) in numbers.iter().enumerate() {
        for (j, y) in numbers.iter().enumerate() {
            let z = numbers[(3 * i + j) % numbers.len()];
            cases.push([x.to_bits(), y.to_bits(), z.to_bits(), 0]);
        }
    }
    let mut wrong = Vec::new();
    let mut same_dxil = Vec::new();
    for (name, body, bits) in bodies {
        let mut got: Vec<Vec<u32>> = Vec::new();
        let mut written = Vec::new();
        for bits in [0, bits] {
            lower::TEST_HOST_FLOAT.set(Some(bits));
            let shader = build_valu_cs(&body);
            lower::TEST_HOST_FLOAT.set(None);
            written.push(shader.dxil.clone());
            let mut all = Vec::new();
            TEST_FLOAT_CONTROLS.set(Some(controls));
            run_cases(&shader, &cases, |_, _, r| all.push(r));
            TEST_FLOAT_CONTROLS.set(None);
            got.push(all);
        }
        if written[0] == written[1] {
            same_dxil.push(name);
        }
        for (case, (&was, &is)) in cases.iter().zip(got[0].iter().zip(&got[1])) {
            let (x, y) = (f32::from_bits(was), f32::from_bits(is));
            if !(was == is || x.is_nan() && y.is_nan() || stored_denormal(was, is)) {
                wrong.push(format!(
                    "{name} (bits {bits}) of {:?}: {x} ({was:#x}), now {y} ({is:#x})",
                    case.map(f32::from_bits)
                ));
            }
        }
    }
    // (A form may be the spelled-out one, as `mul_legacy by a constant`.)
    eprintln!("written as before: {same_dxil:?}");
    assert!(
        wrong.is_empty(),
        "{} cases differ:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// Wave 21A: how much of that the modules' float controls do. This runs each
/// `host_float` form, alone and inside the expressions a driver rewrites (a minimum then a
/// maximum, the reciprocal, root or logarithm of a maximum, chains of them), as the direct
/// emitter writes it, on the card: the spelled-out form (bits 0) against the bare forms,
/// with each of the modules' float controls the card has (`options::module_float_controls`:
/// `SignedZeroInfNanPreserve 32`, `DenormFlushToZero 32`). With all it has, every case must give
/// the spelled-out bits; each arm's differences are printed (`W21A-<arm>`). Without
/// `DenormFlushToZero`, NVIDIA keeps f32 denormals in some min/max chains (RTX 5070 Ti and
/// RTX 3070 Ti, 12-11: `max(min(1e-40, 1), 0)` gives 1e-40, the console 0), as in run 2084.
#[test]
fn gpu_host_float_forms_give_the_spelled_out_bits_on_the_direct_path() {
    use crate::emit::lower::host_float::{MAX_MIN, MED3};
    use crate::emit_spirv::options::{FTZ_F32, PRESERVE_F32, TEST_FLOAT_CONTROLS};
    const ONE: u16 = 242;
    const MINUS_ONE: u16 = 243;
    const ZERO: u16 = 128;
    const MAX: u16 = 0x110;
    const MIN: u16 = 0x10F;
    const MUL: u16 = 0x108;
    const SUB: u16 = 0x104;
    const RCP: u16 = 0x1AA;
    const RSQ: u16 = 0x1AE;
    const SQRT: u16 = 0x1B3;
    const LOG: u16 = 0x1A7;
    let Some(host) = Host::new() else { return };
    let (a, b, c) = (vgpr(1), vgpr(2), vgpr(3));
    let (t, u) = (vgpr(5), vgpr(6));
    // -0 as a source: +0 negated.
    let max_neg_zero = |d: u8, x: u16| vop3_mod(MAX, d, x, ZERO, 0, 0, 0b010, 0, false);
    let cat = |parts: &[[u32; 2]]| parts.concat();
    let bodies: Vec<(&str, Vec<u32>)> = vec![
        ("max", cat(&[vop3(MAX, 0, a, b, 0)])),
        ("min", cat(&[vop3(MIN, 0, a, b, 0)])),
        ("max3", cat(&[vop3(0x154, 0, a, b, c)])),
        ("min3", cat(&[vop3(0x151, 0, a, b, c)])),
        ("max by 0", cat(&[vop3(MAX, 0, a, ZERO, 0)])),
        ("max by -0", cat(&[max_neg_zero(0, a)])),
        (
            "min of -a and b",
            cat(&[vop3_mod(MIN, 0, a, b, 0, 0, 1, 0, false)]),
        ),
        (
            "max of -a and a",
            cat(&[vop3_mod(MAX, 0, a, a, 0, 0, 1, 0, false)]),
        ),
        ("med3 0 1", cat(&[vop3(0x157, 0, a, ZERO, ONE)])),
        ("med3 1 -1", cat(&[vop3(0x157, 0, ONE, MINUS_ONE, a)])),
        // Chains a driver may fuse (to a saturate, a clamp, one min/max).
        (
            "max(min(a,1),0)",
            cat(&[vop3(MIN, 5, a, ONE, 0), vop3(MAX, 0, t, ZERO, 0)]),
        ),
        (
            "min(max(a,0),1)",
            cat(&[vop3(MAX, 5, a, ZERO, 0), vop3(MIN, 0, t, ONE, 0)]),
        ),
        (
            "max(max(a,b),c)",
            cat(&[vop3(MAX, 5, a, b, 0), vop3(MAX, 0, t, c, 0)]),
        ),
        (
            "min(max(a,b),c)",
            cat(&[vop3(MAX, 5, a, b, 0), vop3(MIN, 0, t, c, 0)]),
        ),
        (
            "max(a*b,0)",
            cat(&[vop3(MUL, 5, a, b, 0), vop3(MAX, 0, t, ZERO, 0)]),
        ),
        (
            "max(a*b,-0)",
            cat(&[vop3(MUL, 5, a, b, 0), max_neg_zero(0, t)]),
        ),
        // A chain's result in arithmetic: a denormal the chain kept meets the multiply (the
        // console's float mode flushes it there; `DenormFlushToZero 32` must too).
        (
            "max(min(a,1),0)*b",
            cat(&[
                vop3(MIN, 5, a, ONE, 0),
                vop3(MAX, 5, t, ZERO, 0),
                vop3(MUL, 0, t, b, 0),
            ]),
        ),
        (
            "min(max(a,b),c)*b",
            cat(&[
                vop3(MAX, 5, a, b, 0),
                vop3(MIN, 5, t, c, 0),
                vop3(MUL, 0, t, b, 0),
            ]),
        ),
        (
            "max(min(a,1),0)+b",
            cat(&[
                vop3(MIN, 5, a, ONE, 0),
                vop3(MAX, 5, t, ZERO, 0),
                vop3(0x103, 0, t, b, 0),
            ]),
        ),
        (
            "max(a,b)-min(a,b)",
            cat(&[
                vop3(MAX, 5, a, b, 0),
                vop3(MIN, 6, a, b, 0),
                vop3(SUB, 0, t, u, 0),
            ]),
        ),
        // A zero's sign decides these (1/±0 = ±inf, sqrt(-0) = -0).
        (
            "rcp(max(a,b))",
            cat(&[vop3(MAX, 5, a, b, 0), vop3(RCP, 0, t, 0, 0)]),
        ),
        (
            "rcp(min(a,b))",
            cat(&[vop3(MIN, 5, a, b, 0), vop3(RCP, 0, t, 0, 0)]),
        ),
        (
            "rcp(max(a,0))",
            cat(&[vop3(MAX, 5, a, ZERO, 0), vop3(RCP, 0, t, 0, 0)]),
        ),
        (
            "rcp(max(a,-0))",
            cat(&[max_neg_zero(5, a), vop3(RCP, 0, t, 0, 0)]),
        ),
        (
            "rsq(max(a,b))",
            cat(&[vop3(MAX, 5, a, b, 0), vop3(RSQ, 0, t, 0, 0)]),
        ),
        (
            "sqrt(max(a,0))",
            cat(&[vop3(MAX, 5, a, ZERO, 0), vop3(SQRT, 0, t, 0, 0)]),
        ),
        (
            "log(max(a,b))",
            cat(&[vop3(MAX, 5, a, b, 0), vop3(LOG, 0, t, 0, 0)]),
        ),
        (
            "rcp(max(max(max(a,b),c),-0))",
            cat(&[
                vop3(MAX, 5, a, b, 0),
                vop3(MAX, 5, t, c, 0),
                max_neg_zero(5, t),
                vop3(RCP, 0, t, 0, 0),
            ]),
        ),
        (
            "rcp(min(max(a,0),1)*b)",
            cat(&[
                vop3(MAX, 5, a, ZERO, 0),
                vop3(MIN, 5, t, ONE, 0),
                vop3(MUL, 5, t, b, 0),
                vop3(RCP, 0, t, 0, 0),
            ]),
        ),
        (
            "rcp(med3(a,0,1)*b)",
            cat(&[
                vop3(0x157, 5, a, ZERO, ONE),
                vop3(MUL, 5, t, b, 0),
                vop3(RCP, 0, t, 0, 0),
            ]),
        ),
    ];
    let numbers = [
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        0.3,
        -2.5e-7,
        3e38,
        -3e38,
        1e-30,
        -1e-30,
        1e-40,
        -1e-40,
        1e-20,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let mut cases = Vec::new();
    for (i, x) in numbers.iter().enumerate() {
        for (j, y) in numbers.iter().enumerate() {
            let z = numbers[(3 * i + j) % numbers.len()];
            cases.push([x.to_bits(), y.to_bits(), z.to_bits(), 0]);
        }
    }
    // The float controls a module declares, as `options` bits.
    let declared = |words: &[u32]| {
        let mode = |m: u32| {
            words
                .windows(3)
                .any(|w| w[0] == (4 << 16 | 16) && w[2] == m)
        };
        (if mode(4461) { PRESERVE_F32 } else { 0 }) | if mode(4460) { FTZ_F32 } else { 0 }
    };
    let run = |bits: u32, controls: u32, body: &[u32]| -> (Vec<u32>, u32) {
        lower::TEST_HOST_FLOAT.set(Some(bits));
        let shader = build_valu_cs(body);
        lower::TEST_HOST_FLOAT.set(None);
        TEST_FLOAT_CONTROLS.set(Some(controls));
        let (words, _) = spirv(&shader, &root_layout(&shader)).expect("SPIR-V");
        let program = host.compute_pipeline(&shader);
        TEST_FLOAT_CONTROLS.set(None);
        let out = cases
            .iter()
            .map(|&inputs| {
                let ud = user_data(&shader, inputs);
                host.run(&program, &ud, &[View::RawUav(1)])[0][0]
            })
            .collect();
        (out, declared(&words))
    };
    let differ = |name: &str, arm: &str, was: &[u32], is: &[u32], into: &mut Vec<String>| {
        for (case, (&w, &i)) in cases.iter().zip(was.iter().zip(is)) {
            let (x, y) = (f32::from_bits(w), f32::from_bits(i));
            if !(w == i || x.is_nan() && y.is_nan()) {
                let kind = if stored_denormal(w, i) {
                    "stored-denormal"
                } else {
                    "REAL"
                };
                into.push(format!(
                    "{arm} {kind} {name} of {:?}: {x} ({w:#x}), now {y} ({i:#x})",
                    case.map(f32::from_bits)
                ));
            }
        }
    };
    // (a module may declare only what the card has)
    let all = host.float_controls();
    let arms: Vec<(&str, u32)> = [
        ("W21A-NONE", 0),
        ("W21A-SZINP", PRESERVE_F32),
        ("W21A-FTZ", FTZ_F32),
        ("W21A-BOTH", PRESERVE_F32 | FTZ_F32),
    ]
    .into_iter()
    .filter(|&(_, controls)| controls & !all == 0)
    .collect();
    let mut diffs: Vec<Vec<String>> = vec![Vec::new(); arms.len()];
    for (name, body) in &bodies {
        let (spelled, m0) = run(0, all, body);
        assert_eq!(
            m0, 0,
            "{name}: the spelled-out form declares no float controls"
        );
        for (i, &(arm, controls)) in arms.iter().enumerate() {
            let (bare, m) = run(MAX_MIN | MED3, controls, body);
            assert_eq!(m, controls, "{name}: {arm} declares its float controls");
            differ(name, arm, &spelled, &bare, &mut diffs[i]);
        }
    }
    for ((arm, _), d) in arms.iter().zip(&diffs) {
        let real = d.iter().filter(|l| l.contains(" REAL ")).count();
        eprintln!(
            "{arm}: {} cases differ ({real} real, {} stored denormals)\n{}",
            d.len(),
            d.len() - real,
            d.join("\n")
        );
    }
    let last = diffs.last().expect("an arm");
    let real = last.iter().filter(|l| l.contains(" REAL ")).count();
    assert_eq!(real, 0, "cases differ with every float control of the card");
}
