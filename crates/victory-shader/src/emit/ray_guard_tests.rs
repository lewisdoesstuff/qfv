//! Rays Vulkan has no meaning for miss (`emit_spirv::rayquery`).

use super::bitcode::{Attr, Bin, Cast, Term, V, pred};
use super::shader::{SLOT_TLAS_BASE, Shader, rq_op};
use super::test_host::{Host, Triangles, check_spirv};
use super::*;
use crate::emit_spirv::options::TEST_RAY_GUARD;

/// Dwords a ray is given by (origin, least T, direction, greatest T) and answered in (status, T,
/// rounds of the query's loop).
const RAY: usize = 8;
const ANSWER: usize = 3;

/// A thread for each ray, that asks which triangle is nearest, without committing to those that are
/// not opaque, in `limit` rounds of the query's loop (0: as many as it takes).
fn program(limit: u32) -> Shader {
    let mut s = Shader::new(false);
    s.threads = Some([64, 1, 1]);
    let e = s.entry;
    let (i32t, f32t, void, res) = (s.t.i32, s.t.f32, s.t.void, s.t.res_ret);
    let tlas = s.root_tlas_handle(SLOT_TLAS_BASE);
    let rays = s.root_srv_handle(1);
    let out = s.root_uav_handle(0);
    let k = |s: &mut Shader, n: u32| s.m.i32(n);
    let (zero, one, four) = (k(&mut s, 0), k(&mut s, 1), k(&mut s, 4));
    let undef = s.m.undef(i32t);
    let me = s.op(e, "threadId.i32", Attr::ReadNone, i32t, 93, &[zero]);
    let size = k(&mut s, 4 * RAY as u32);
    let from = s.m.bin(e, Bin::Mul, me, size);
    let mut ray: Vec<V> = Vec::new();
    for half in 0..2 {
        let at = k(&mut s, 16 * half);
        let at = s.m.bin(e, Bin::Add, from, at);
        let all = s.m.i8(15);
        let args = [rays, at, undef, all, four];
        let r = s.op(e, "rawBufferLoad.f32", Attr::ReadOnly, res, 139, &args);
        ray.extend((0..4).map(|n| s.m.extract(e, r, n)));
    }
    let rq = s.allocate_ray_query(e, 0);
    let mask = k(&mut s, 0xFF);
    let (origin, dir) = ([ray[0], ray[1], ray[2]], [ray[4], ray[5], ray[6]]);
    s.ray_query_trace_inline(e, rq, tlas, zero, mask, origin, ray[3], dir, ray[7]);
    let (head, body, done) = (s.m.new_block(), s.m.new_block(), s.m.new_block());
    s.m.terminate(e, Term::Br(head));
    // (counted without a counter a pass would share: from one of the ray's numbers and back)
    let start = s.m.cast(e, Cast::Bitcast, ray[0], i32t);
    let n = s.m.phi(head, i32t);
    let mut more = s.ray_query_proceed(head, rq);
    if limit != 0 {
        more = lower::rayquery::query_rounds(&mut s, head, (e, body), more, limit);
    }
    s.m.terminate(head, Term::CondBr(more, body, done));
    let next = s.m.bin(body, Bin::Add, n, one);
    s.m.terminate(body, Term::Br(head));
    s.m.set_phi(n, vec![(start, e), (next, body)]);
    let status = s.ray_query_state_i32(done, rq, rq_op::COMMITTED_STATUS);
    let t = s.ray_query_state_f32(done, rq, rq_op::COMMITTED_RAY_T);
    let hit = s.m.cmp(done, pred::NE, status, zero);
    let none = s.m.f32(0);
    let t = s.m.select(done, hit, t, none);
    let t = s.m.cast(done, Cast::Bitcast, t, i32t);
    let rounds = s.m.bin(done, Bin::Sub, n, start);
    let size = k(&mut s, 4 * ANSWER as u32);
    let to = s.m.bin(done, Bin::Mul, me, size);
    let three = s.m.i8(7);
    let args = [out, to, undef, status, t, rounds, undef, three, four];
    s.op(done, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
    s.m.terminate(done, Term::Ret);
    let _ = f32t;
    s
}

fn finished(limit: u32) -> HostShader {
    HostShader {
        root_srvs: vec![1, SLOT_TLAS_BASE],
        root_uavs: vec![0],
        ..test_host::bare(HwStage::Cs, program(limit))
    }
}

/// (status, T, rounds) of each ray.
fn ask(host: &Host, there: Triangles, rays: &[[f32; RAY]]) -> Option<Vec<(u32, f32, u32)>> {
    ask_limited(host, there, rays, 0)
}

fn ask_limited(
    host: &Host,
    there: Triangles,
    rays: &[[f32; RAY]],
    limit: u32,
) -> Option<Vec<(u32, f32, u32)>> {
    let mut words = rays.as_flattened().iter().map(|x| x.to_bits());
    let words: Vec<u32> = (0..64 * RAY).map(|_| words.next().unwrap_or(0)).collect();
    let out = host.trace(&finished(limit), there, &words, 64 * ANSWER)?;
    let answers = out.chunks_exact(ANSWER).take(rays.len());
    Some(
        answers
            .map(|a| (a[0], f32::from_bits(a[1]), a[2]))
            .collect(),
    )
}

const ONE: Triangles = Triangles {
    count: 1,
    opaque: true,
};
/// Up at the triangle at z = 0, from two below it.
const UP: [f32; RAY] = [0.25, 0.25, -2.0, 0.001, 0.0, 0.0, 1.0, 100.0];

#[test]
fn the_guard_is_part_of_a_query_unless_it_is_off() {
    let selects = |words: &[u32]| {
        let mut at = 5;
        let mut n = 0;
        while at < words.len() {
            n += usize::from(words[at] & 0xFFFF == 169);
            at += (words[at] >> 16) as usize;
        }
        n
    };
    let size = |on: bool| {
        TEST_RAY_GUARD.set(Some(on));
        let shader = finished(0);
        check_spirv(&shader);
        let (words, _) = test_host::spirv(&shader, &test_host::root_layout(&shader)).unwrap();
        TEST_RAY_GUARD.set(None);
        selects(&words)
    };
    // One for each number of the ray, one for the mask, and one for a T of -0.
    assert_eq!(size(true), size(false) + RAY + 2);
}

#[test]
fn gpu_a_ray_without_a_meaning_misses() {
    let Some(host) = Host::new() else { return };
    let with = |k: usize, x: f32| {
        let mut ray = UP;
        ray[k] = x;
        ray
    };
    let good = [
        UP,
        with(3, 0.0),
        with(3, -0.0),
        with(7, f32::INFINITY),
        with(7, f32::MAX),
        with(3, 2.0),
    ];
    let Some(out) = ask(&host, ONE, &good) else {
        return;
    };
    for (ray, a) in good.iter().zip(&out) {
        let on_its_start = ray[3] == 2.0;
        assert!(on_its_start || a.0 == 1 && a.1 == 2.0, "{ray:?}: {a:?}");
    }
    let mut bad: Vec<[f32; RAY]> = Vec::new();
    for k in 0..RAY {
        bad.push(with(k, f32::NAN));
        bad.push(with(k, f32::from_bits(0xFFC0_0001)));
        bad.push(with(k, f32::NEG_INFINITY));
        if k != 7 {
            bad.push(with(k, f32::INFINITY));
        }
    }
    // Ends below zero, and the wrong way round: the triangle is at 2.
    bad.extend([with(3, -1.0), with(7, -1.0), with(3, 200.0)]);
    let mut turned = UP;
    (turned[3], turned[7]) = (3.0, 1.0);
    bad.push(turned);
    assert!(bad.len() <= 64);
    let out = ask(&host, ONE, &bad).unwrap();
    for (ray, a) in bad.iter().zip(&out) {
        assert_eq!((a.0, a.2), (0, 0), "{ray:?}: {a:?}");
    }
    // Ends that meet are a range, if an empty one.
    let mut point = UP;
    (point[3], point[7]) = (1.0, 1.0);
    assert_eq!(ask(&host, ONE, &[point]).unwrap()[0].0, 0);
}

/// Sixteen triangles that nobody commits to: the query's loop goes round for each, or as often as
/// `VICTORY_SHADER_LOOP_LIMIT` allows.
#[test]
fn gpu_a_ray_querys_loop_ends_at_a_limit_that_is_set() {
    assert_eq!(loop_limit(), 0, "none unless it is set");
    check_spirv(&finished(5));
    let Some(host) = Host::new() else { return };
    let there = Triangles {
        count: 16,
        opaque: false,
    };
    for (limit, rounds) in [(0, 16), (1, 1), (5, 5), (16, 16), (100, 16)] {
        let Some(out) = ask_limited(&host, there, &[UP], limit) else {
            return;
        };
        assert_eq!((out[0].0, out[0].2), (0, rounds), "limit {limit}");
    }
}
