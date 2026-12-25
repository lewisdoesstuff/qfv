//! Loops in pixel programs that go on until a lane reads its own value from the first one, and
//! the helper lanes in them.

use super::bitcode::{Attr, Bin, Cast, Term, V, pred};
use super::quad_tests::{element, pass_through_vs};
use super::shader::{Shader, flags};
use super::test_host::{Draw, Host, bare, root_layout, spirv};
use super::*;
use crate::emit_spirv::options::TEST_RECONVERGE;

/// Which pixels are killed before the loop, by their place.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kill {
    None,
    /// Every other one, as on a chess board.
    Odd,
    /// All but the first of each quad.
    ButFirst,
}

/// Rounds after which a lane has not left the loop of [`waterfall`] and never will: it leaves then,
/// so that the test fails and the card lives.
const STUCK: u32 = 1 << 16;

/// A pixel program with a loop that a lane leaves when its own value is the first lane's (each
/// pixel's is its own). Writes the rounds the pixel took, the most any lane of its quad took, the
/// x of the pixel as the loop's last round gave it across the quad (its derivative), and one.
fn waterfall(kill: Kill) -> Shader {
    let mut s = Shader::new(true);
    s.inputs = vec![element("SV_Position", 3, 4, 3)];
    s.outputs = vec![element("SV_Target", 16, 0, 15)];
    s.flags |= flags::WAVE_OPS;
    let (i32t, f32t, void) = (s.t.i32, s.t.f32, s.t.void);
    let (e, l, x) = (s.entry, s.m.new_block(), s.m.new_block());
    let (zero, one) = (s.m.i32(0), s.m.i32(1));
    let mut place = Vec::new();
    for col in 0..2 {
        let args = [zero, zero, s.m.i8(col), s.m.undef(i32t)];
        let v = s.op(e, "loadInput.f32", Attr::ReadNone, f32t, 4, &args);
        place.push(s.m.cast(e, Cast::FpToUi, v, i32t));
    }
    let width = s.m.i32(64);
    let row = s.m.bin(e, Bin::Mul, place[1], width);
    let own = s.m.bin(e, Bin::Add, row, place[0]);
    let odd = |s: &mut Shader, v: V| s.m.bin(e, Bin::And, v, one);
    let killed = match kill {
        Kill::None => None,
        Kill::Odd => {
            let sum = s.m.bin(e, Bin::Add, place[0], place[1]);
            Some(odd(&mut s, sum))
        }
        Kill::ButFirst => {
            let either = s.m.bin(e, Bin::Or, place[0], place[1]);
            Some(odd(&mut s, either))
        }
    };
    if let Some(k) = killed {
        let k = s.m.cmp(e, pred::NE, k, zero);
        s.op(e, "discard", Attr::NoUnwind, void, 82, &[k]);
    }
    s.m.terminate(e, Term::Br(l));
    let n = s.m.phi(l, i32t);
    let first = s.op(
        l,
        "waveReadLaneFirst.i32",
        Attr::NoUnwind,
        i32t,
        118,
        &[own],
    );
    let next = s.m.bin(l, Bin::Add, n, one);
    let stuck = s.m.i32(STUCK);
    let stuck = s.m.cmp(l, pred::EQ, next, stuck);
    let out = s.m.cmp(l, pred::EQ, own, first);
    let out = s.m.bin(l, Bin::Or, out, stuck);
    s.m.terminate(l, Term::CondBr(out, x, l));
    s.m.set_phi(n, vec![(zero, e), (next, l)]);
    let mut lanes = Vec::new();
    let mut most = zero;
    for q in 0..4 {
        let q = s.m.i32(q);
        let mut read = |v: V| s.op(x, "quadReadLaneAt.i32", Attr::NoUnwind, i32t, 122, &[v, q]);
        let rounds = read(next);
        lanes.push(read(place[0]));
        let more = s.m.cmp(x, pred::IUGT, rounds, most);
        most = s.m.select(x, more, rounds, most);
    }
    let across = s.m.bin(x, Bin::Sub, lanes[1], lanes[0]);
    for (col, v) in [next, most, across, one].into_iter().enumerate() {
        let v = s.m.cast(x, Cast::UiToFp, v, f32t);
        let args = [zero, zero, s.m.i8(col as u8), v];
        s.op(x, "storeOutput.f32", Attr::NoUnwind, void, 5, &args);
    }
    s.m.terminate(x, Term::Ret);
    s
}

fn words(s: Shader) -> Vec<u32> {
    let shader = bare(HwStage::Ps, s);
    spirv(&shader, &root_layout(&shader)).unwrap().0
}

/// `MaximallyReconvergesKHR` is declared where a pixel's loop asks other lanes, and only there.
#[test]
fn a_pixel_loop_that_asks_other_lanes_keeps_its_helpers() {
    let modes = |words: &[u32]| {
        let mut at = 5;
        let mut found = Vec::new();
        while at < words.len() {
            let (n, op) = ((words[at] >> 16) as usize, words[at] & 0xFFFF);
            if op == 16 {
                found.push(words[at + 2]);
            }
            at += n;
        }
        found
    };
    const RECONVERGES: u32 = 6023;
    for on in [false, true] {
        TEST_RECONVERGE.set(Some(on));
        let has = modes(&words(waterfall(Kill::None))).contains(&RECONVERGES);
        assert_eq!(has, on);
        // No loop.
        let plain = test_host::white();
        let plain = spirv(&plain, &root_layout(&plain)).unwrap().0;
        assert!(!modes(&plain).contains(&RECONVERGES));
        // A compute program has no helper lanes.
        let mut cs = waterfall(Kill::None);
        cs.pixel = false;
        assert!(cs.m.loops_ask_other_lanes());
    }
    TEST_RECONVERGE.set(None);
}

/// Small triangles, most of whose quads have helper lanes: every lane leaves the loop, helpers
/// too, in no more rounds than the subgroup has lanes, with the quad whole after it.
#[test]
fn gpu_helper_lanes_leave_a_first_lane_loop() {
    let Some(host) = Host::new() else { return };
    let vs = pass_through_vs();
    let draw = |ps: &HostShader, t: u32| {
        let at = |x: f32, y: f32| [x / 8.0 - 1.0, y / 8.0 - 1.0, 0.5, 1.0];
        let (x, y) = (1.0 + (t % 8) as f32 * 1.3, 1.0 + (t / 8) as f32 * 1.1);
        let corners = [at(x, y), at(x + 2.7, y + 0.4), at(x + 0.6, y + 3.1)].concat();
        let texels = host.draw(&[&vs, ps], &Draw::Triangle(&corners), (16, 16));
        texels.into_iter().filter(|t| t[3] == 1.0)
    };
    for on in [false, true] {
        TEST_RECONVERGE.set(Some(on));
        for kill in [Kill::None, Kill::Odd, Kill::ButFirst] {
            let ps = bare(HwStage::Ps, waterfall(kill));
            let mut rounds = std::collections::BTreeMap::new();
            let mut drawn = 0;
            for texel in (0..64).flat_map(|t| draw(&ps, t)) {
                assert_eq!(texel[2], 1.0, "the quad after the loop: {texel:?}");
                *rounds
                    .entry((texel[0] as u32, texel[1] as u32))
                    .or_insert(0) += 1;
                drawn += 1;
            }
            eprintln!("reconverge {on}, killed {kill:?}: (rounds, most of the quad) {rounds:?}");
            assert!(drawn > 50, "{drawn}");
            // (a subgroup has 128 lanes at most, and 32 on NVIDIA's cards)
            assert!(rounds.keys().all(|r| r.1 <= 128), "{rounds:?}");
        }
    }
    TEST_RECONVERGE.set(None);
}
