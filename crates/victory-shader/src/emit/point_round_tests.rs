//! Which texel a point sample is of, just below an edge between two (`lower/point_round.rs`).

use super::cube_level_tests::build;
use super::lower::point_round::{TEST_ON, rounds};
use super::sampler::StaticSampler;
use super::test_host::{Dispatch, Host, Sampler, View, calls};
use super::*;

/// The immediate sampler of the title's point samples, clamping: bit 27 of the first word clear.
const POINT: [u32; 4] = [0x92, 0x00C0_0000, 0x1400_0000, 0];
const TRUNC: u32 = 1 << 27;
/// A width whose reciprocal is no number of a float's.
const WIDTH: u32 = 37;

/// Lane n of 32 samples a texture `width` wide at `(n - below) / width`, level `level` (none:
/// `image_sample_lz`), through sampler `words`, and stores red at dword n. `below` 0: at
/// `n * (1 / width)`, as the title's code has it.
fn program(words: [u32; 4], width: u32, below: f32, level: Option<u32>) -> HostShader {
    let part = (1.0 / width as f32).to_bits();
    let mut w = vec![
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF40C_0302,
        0xFA00_0000, // s_load_dwordx8 s[12:19], s[4:5], 0x0
        0xF408_0A02,
        0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
        0x7E04_0D00, // v_cvt_f32_u32 v2, v0
        0x0604_04FF,
        (-below).to_bits(), // v_add_f32 v2, -below, v2
        0x1004_04FF,
        part,        // v_mul_f32 v2, 1/width, v2
        0x7E06_02F0, // v_mov_b32 v3, 0.5
        0x7E08_0280 + level.unwrap_or(0),
        0x7E08_0D04, // v_mov_b32 v4, level; v_cvt_f32_u32 v4, v4
        0x3420_0082, // v_lshlrev_b32 v16, 2, v0
    ];
    for (k, x) in words.into_iter().enumerate() {
        w.extend([0xBE80_03FF | (8 + k as u32) << 16, x]); // s_mov_b32 s<8+k>, x
    }
    // image_sample_lz (image_sample_l) v[12:15], v[2:3] (v[2:4]), s[12:19], s[8:11] dmask:0xf dim:2d
    let opcode = if level.is_some() { 0x24 } else { 0x27 };
    w.extend([
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xF000_0000 | opcode << 18 | 0xF << 8 | 1 << 3,
        0x0043_0C02,
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE070_1000,
        0x800A_0C10, // buffer_store_dword v12, v16, s[40:43], 0 offen
        0xBF81_0000, // s_endpgm
    ]);
    build(&w)
}

fn with_rule<T>(on: bool, f: impl FnOnce() -> T) -> T {
    TEST_ON.set(Some(on));
    let r = f();
    TEST_ON.set(None);
    r
}

#[test]
fn a_point_sampler_rounds_unless_its_words_say_cut() {
    assert!(rounds(&POINT));
    assert!(!rounds(&[POINT[0] | TRUNC, POINT[1], POINT[2], 0]));
    // Linear in a level, or between levels.
    for bits in [1 << 20, 1 << 22, 2 << 26] {
        assert!(!rounds(&[
            POINT[0],
            POINT[1],
            POINT[2] & !(3 << 26) | bits,
            0
        ]));
    }
    // The host's sampler is the same either way: the code does it.
    let host = |w0| StaticSampler::from_words([w0, POINT[1], POINT[2], 0]);
    assert_eq!(host(POINT[0]), host(POINT[0] | TRUNC));
}

#[test]
fn only_a_sample_that_rounds_asks_for_the_textures_size() {
    let sizes = |on: bool, words: [u32; 4], level| {
        let shader = with_rule(on, || program(words, WIDTH, 0.0, level));
        calls(&shader, "getDimensions").len()
    };
    let cut = [POINT[0] | TRUNC, POINT[1], POINT[2], 0];
    for level in [None, Some(1)] {
        assert_eq!(sizes(true, POINT, level), 1);
        assert_eq!(sizes(false, POINT, level), 0);
        assert_eq!(sizes(true, cut, level), 0);
    }
}

#[test]
fn gpu_a_point_sample_just_below_an_edge_reads_the_consoles_texel() {
    let Some(host) = Host::new() else { return };
    // Texel n of level k holds n + 100 k.
    let texels: Vec<[f32; 4]> = (0..3)
        .flat_map(|k| (0..WIDTH >> k).map(move |n| [(n + 100 * k) as f32, 0.0, 0.0, 1.0]))
        .collect();
    let filler = [[0.0f32; 4]];
    let read = |shader: &HostShader| -> Vec<f32> {
        let d = Dispatch {
            views: &[
                View::TextureLevels(WIDTH, 1, 3, &texels),
                View::Texture(1, 1, &filler),
                View::RawUav(32),
            ],
            samplers: &[Sampler::Point],
            ..Default::default()
        };
        let out = host.dispatch(&host.compute_pipeline(shader), &d);
        out[0].iter().map(|&w| f32::from_bits(w)).collect()
    };
    let cut = [POINT[0] | TRUNC, POINT[1], POINT[2], 0];
    // A little less than half of 1/256 texel below the edge, and a little more.
    let (near, far) = (1.0 / 600.0, 1.0 / 400.0);
    for level in [None, Some(1), Some(2)] {
        let k = level.unwrap_or(0);
        let width = WIDTH >> k;
        let lanes = 32.min(width);
        let texel = |n: u32| (n.min(width - 1) + 100 * k) as f32;
        let check = |words, below, less: u32, what: &str| {
            let out = read(&program(words, width, below, level));
            for n in 1..lanes {
                let got = out[n as usize];
                assert_eq!(got, texel(n - less), "{what}, level {level:?}, edge {n}");
            }
        };
        check(POINT, near, 0, "rounded, near");
        check(POINT, far, 1, "rounded, far");
        check(cut, near, 1, "cut, near");
        check(cut, far, 1, "cut, far");
        with_rule(false, || check(POINT, near, 1, "without the rule, near"));
        // The corners as the title names them: all right with the rule.
        check(POINT, 0.0, 0, "corners");
        let plain = with_rule(false, || program(POINT, width, 0.0, level));
        let out = read(&plain);
        let off = (1..lanes).filter(|&n| out[n as usize] != texel(n)).count();
        eprintln!(
            "level {level:?}: {off} of {} corners wrong without the rule",
            lanes - 1
        );
    }
}
