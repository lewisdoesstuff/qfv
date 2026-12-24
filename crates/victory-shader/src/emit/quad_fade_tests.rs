//! The translator's pixel programs with pixels of each quad left out
//! (`victory_vk::shader::quad_fade`): on the card, who is drawn, and what a pixel left out leaves
//! behind.

use victory_vk::shader::quad_fade;

use super::bitcode::{Attr, Bin, Term};
use super::quad_tests::{element, pass_through_vs};
use super::shader::{Shader, flags};
use super::test_host::{Host, bare, root_layout, spirv, white};
use super::*;

/// Writes the pixel's x, y, the change of the square of its x across the quad (its hand-made
/// derivative) and one. `early`: with the depth test before it runs.
fn program(early: bool) -> HostShader {
    let mut s = Shader::new(true);
    s.inputs = vec![element("SV_Position", 3, 4, 3)];
    s.outputs = vec![element("SV_Target", 16, 0, 15)];
    if early {
        s.flags |= flags::EARLY_DEPTH_STENCIL;
    }
    let (i32t, f32t, void) = (s.t.i32, s.t.f32, s.t.void);
    let b = s.entry;
    let zero = s.m.i32(0);
    let mut out = Vec::new();
    for col in 0..2 {
        let args = [zero, zero, s.m.i8(col), s.m.undef(i32t)];
        out.push(s.op(b, "loadInput.f32", Attr::ReadNone, f32t, 4, &args));
    }
    let square = s.m.bin(b, Bin::Mul, out[0], out[0]);
    out.push(s.op(b, "unary.f32", Attr::ReadNone, f32t, 83, &[square]));
    out.push(s.m.f32(1f32.to_bits()));
    for (col, v) in out.into_iter().enumerate() {
        let args = [zero, zero, s.m.i8(col as u8), v];
        s.op(b, "storeOutput.f32", Attr::NoUnwind, void, 5, &args);
    }
    s.m.terminate(b, Term::Ret);
    bare(HwStage::Ps, s)
}

fn words(s: &HostShader) -> Vec<u32> {
    spirv(s, &root_layout(s)).unwrap().0
}

fn ops(words: &[u32]) -> Vec<(u32, &[u32])> {
    let mut at = 5;
    let mut out = Vec::new();
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        out.push((words[at] & 0xFFFF, &words[at + 1..at + n]));
        at += n;
    }
    out
}

const EXECUTION_MODE: u32 = 16;
const EARLY_FRAGMENT_TESTS: u32 = 9;

/// The form of a translated program is a valid module, tests its depth late, and changes nothing
/// of the program but its first block's place.
#[test]
fn the_form_with_a_mask_is_the_program_a_block_later() {
    let early = |w: &[u32]| {
        ops(w)
            .iter()
            .any(|(op, w)| *op == EXECUTION_MODE && w[1] == EARLY_FRAGMENT_TESTS)
    };
    for asks_early in [false, true] {
        let plain = words(&program(asks_early));
        assert_eq!(early(&plain), asks_early);
        let form = quad_fade::masked(&plain, 0, true).unwrap();
        crate::emit_spirv::tests::validate_spirv_structure(&form).unwrap();
        assert!(!early(&form));
        let count = |w: &[u32], op: u32| ops(w).iter().filter(|o| o.0 == op).count();
        for op in [62, 61] {
            // Stores as they were; loads: the pixel's place once more, and the mask.
            assert_eq!(
                count(&form, op),
                count(&plain, op) + usize::from(op == 61) * 2
            );
        }
        assert_eq!(count(&form, 5380), 1);
    }
}

/// One that writes memory keeps its early test, or has no form where the pipeline writes depth: it
/// would write for hidden pixels too.
#[test]
fn a_program_that_writes_memory_keeps_its_early_test() {
    let mut s = Shader::new(true);
    s.outputs = vec![element("SV_Target", 16, 0, 15)];
    s.flags |= flags::EARLY_DEPTH_STENCIL;
    let uav = s.root_uav_handle(0);
    let (b, i32t, void) = (s.entry, s.t.i32, s.t.void);
    let (zero, four, undef) = (s.m.i32(0), s.m.i32(4), s.m.undef(i32t));
    let one = s.m.i8(1);
    let args = [uav, zero, undef, four, undef, undef, undef, one, four];
    s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
    s.m.terminate(b, Term::Ret);
    let shader = HostShader {
        root_uavs: vec![0],
        ..bare(HwStage::Ps, s)
    };
    let plain = words(&shader);
    let form = quad_fade::masked(&plain, 8, false).unwrap();
    crate::emit_spirv::tests::validate_spirv_structure(&form).unwrap();
    assert!(
        ops(&form)
            .iter()
            .any(|(op, w)| *op == EXECUTION_MODE && w[1] == EARLY_FRAGMENT_TESTS)
    );
    assert_eq!(
        quad_fade::masked(&plain, 8, true),
        Err(quad_fade::Refused::WritesMemory)
    );
}

const SIZE: u32 = 16;

/// Every set of a quad's pixels: those in it are drawn, with their derivatives as ever; the others
/// show what is behind, so they wrote no depth either.
#[test]
fn gpu_the_pixels_a_mask_leaves_out_write_no_colour_and_no_depth() {
    let Some(host) = Host::new() else { return };
    let vs = pass_through_vs();
    let behind = [&vs, &white()];
    for early in [false, true] {
        let ps = program(early);
        for pixels in 0..=quad_fade::ALL_PIXELS {
            let out = host.draw_masked(&[&vs, &ps], pixels, &behind, SIZE);
            for (i, texel) in out.iter().enumerate() {
                let (x, y) = (i as u32 % SIZE, i as u32 / SIZE);
                let left = pixels >> (x % 2 + 2 * (y % 2)) & 1 != 0;
                // The square's change over the quad: (x0 + 1.5)^2 - (x0 + 0.5)^2.
                let change = 2.0 * (x & !1) as f32 + 2.0;
                let want = if left {
                    [x as f32 + 0.5, y as f32 + 0.5, change, 1.0]
                } else {
                    [1.0; 4]
                };
                assert_eq!(*texel, want, "({x}, {y}) of {pixels:#06b}, early {early}");
            }
        }
    }
    // Two halves of a cross-fade cover each pixel once: the title's table and its complement.
    for mask in [0xFFFFu64, 0x0000_FFFF_FFFF_0000, 0xFFFF_0000_FFFF_FFFF] {
        assert_eq!(
            quad_fade::pixels(mask, 1) ^ quad_fade::pixels(!mask, 1),
            quad_fade::ALL_PIXELS
        );
    }
}

/// A pipeline without a pixel program (a shadow map's): depth where the mask says, nothing else.
#[test]
fn gpu_a_depth_only_draw_has_its_mask_too() {
    let Some(host) = Host::new() else { return };
    let vs = pass_through_vs();
    let behind = [&vs, &white()];
    for pixels in 0..=quad_fade::ALL_PIXELS {
        let out = host.draw_masked(&[&vs], pixels, &behind, SIZE);
        for (i, texel) in out.iter().enumerate() {
            let (x, y) = (i as u32 % SIZE, i as u32 / SIZE);
            let left = pixels >> (x % 2 + 2 * (y % 2)) & 1 != 0;
            // Behind the depth just written nothing shows.
            let want = if left { [0.0; 4] } else { [1.0; 4] };
            assert_eq!(*texel, want, "({x}, {y}) of {pixels:#06b}");
        }
    }
}
