//! The decoder's loops over whole blocks, in lanes: the same operations on the
//! same values in the same order as the plain ones ([`super::imdct_half_tables`],
//! [`super::window_overlap`], [`super::to_i16`]), so the same samples bit for
//! bit. Nothing here is fused into one rounding, for that reason.
//!
//! `VICTORY_XMA_SIMD` (on; `=0`: the plain ones).

use std::sync::OnceLock;

use super::{FRAME_SAMPLES, FftPlan, Twiddles, fft_plan, twiddles};

/// Whether decoders use these.
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_XMA_SIMD").map_or(true, |v| v.trim() != "0"))
}

const LANES: usize = 4;

/// Four numbers worked on together: an array, or a register where there is AVX.
/// (Of arrays alone the compiler makes single numbers and does not always find
/// the lanes again: the transform then took as long as the plain one.)
trait Lane: Copy {
    fn of(v: [f64; LANES]) -> Self;
    fn all(v: f64) -> Self;
    fn array(self) -> [f64; LANES];
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn mul(self, o: Self) -> Self;
    fn transposed(x: [Self; LANES]) -> [Self; LANES];
}

impl Lane for [f64; LANES] {
    #[inline(always)]
    fn of(v: [f64; LANES]) -> Self {
        v
    }
    #[inline(always)]
    fn all(v: f64) -> Self {
        [v; LANES]
    }
    #[inline(always)]
    fn array(self) -> [f64; LANES] {
        self
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        std::array::from_fn(|i| self[i] + o[i])
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        std::array::from_fn(|i| self[i] - o[i])
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        std::array::from_fn(|i| self[i] * o[i])
    }
    #[inline(always)]
    fn transposed(x: [Self; LANES]) -> [Self; LANES] {
        std::array::from_fn(|r| std::array::from_fn(|c| x[c][r]))
    }
}

/// A register. Made and used only by the bodies [`with_avx2`] runs where the
/// processor has AVX2, which is what each call below relies on.
#[cfg(target_arch = "x86_64")]
mod avx {
    use std::arch::x86_64::*;

    use super::{LANES, Lane};

    #[derive(Clone, Copy)]
    pub(super) struct Ymm(__m256d);

    impl Lane for Ymm {
        #[inline(always)]
        fn of(v: [f64; LANES]) -> Self {
            // SAFETY: AVX is there ([`Ymm`]); four numbers are read.
            Ymm(unsafe { _mm256_loadu_pd(v.as_ptr()) })
        }
        #[inline(always)]
        fn all(v: f64) -> Self {
            // SAFETY: AVX is there ([`Ymm`]).
            Ymm(unsafe { _mm256_set1_pd(v) })
        }
        #[inline(always)]
        fn array(self) -> [f64; LANES] {
            let mut v = [0.0; LANES];
            // SAFETY: AVX is there ([`Ymm`]); four numbers are written.
            unsafe { _mm256_storeu_pd(v.as_mut_ptr(), self.0) };
            v
        }
        #[inline(always)]
        fn add(self, o: Self) -> Self {
            // SAFETY: AVX is there ([`Ymm`]).
            Ymm(unsafe { _mm256_add_pd(self.0, o.0) })
        }
        #[inline(always)]
        fn sub(self, o: Self) -> Self {
            // SAFETY: AVX is there ([`Ymm`]).
            Ymm(unsafe { _mm256_sub_pd(self.0, o.0) })
        }
        #[inline(always)]
        fn mul(self, o: Self) -> Self {
            // SAFETY: AVX is there ([`Ymm`]).
            Ymm(unsafe { _mm256_mul_pd(self.0, o.0) })
        }
        #[inline(always)]
        fn transposed([a, b, c, d]: [Self; LANES]) -> [Self; LANES] {
            // SAFETY: AVX is there ([`Ymm`]).
            unsafe {
                let (ab0, ab1) = (_mm256_unpacklo_pd(a.0, b.0), _mm256_unpackhi_pd(a.0, b.0));
                let (cd0, cd1) = (_mm256_unpacklo_pd(c.0, d.0), _mm256_unpackhi_pd(c.0, d.0));
                [
                    Ymm(_mm256_permute2f128_pd::<0x20>(ab0, cd0)),
                    Ymm(_mm256_permute2f128_pd::<0x20>(ab1, cd1)),
                    Ymm(_mm256_permute2f128_pd::<0x31>(ab0, cd0)),
                    Ymm(_mm256_permute2f128_pd::<0x31>(ab1, cd1)),
                ]
            }
        }
    }
}

/// A function compiled for AVX2 too, and called so where there is AVX2; `V` in
/// its body is the [`Lane`] of either.
macro_rules! with_avx2 {
    ($(#[$doc:meta])* fn $name:ident($($arg:ident: $ty:ty),*) $body:block) => {
        $(#[$doc])*
        pub(super) fn $name($($arg: $ty),*) {
            #[inline(always)]
            fn body<V: Lane>($($arg: $ty),*) $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2")]
                fn avx2($($arg: $ty),*) {
                    body::<avx::Ymm>($($arg),*);
                }
                if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: the processor has AVX2.
                    return unsafe { avx2($($arg),*) };
                }
            }
            body::<[f64; LANES]>($($arg),*);
        }
    };
}

/// A butterfly's twiddled half and the results: `(a + bw, a - bw)`.
#[inline(always)]
fn cross<V: Lane>(a: [V; 2], b: [V; 2], w: [V; 2]) -> [[V; 2]; 2] {
    let tr = b[0].mul(w[0]).sub(b[1].mul(w[1]));
    let ti = b[0].mul(w[1]).add(b[1].mul(w[0]));
    [[a[0].add(tr), a[1].add(ti)], [a[0].sub(tr), a[1].sub(ti)]]
}

type Four = [f64; LANES];

/// [`super::fft`] after its swaps.
#[inline(always)]
fn stages<V: Lane>(re: &mut [Four], im: &mut [Four], plan: &FftPlan) {
    // Blocks of 2 and of 4 points, four of the latter side by side.
    let w = |i: usize| [V::all(plan.tw_re[i]), V::all(plan.tw_im[i])];
    let (one, w0, w1) = (w(0), w(1), w(2));
    for (re, im) in re
        .as_chunks_mut::<LANES>()
        .0
        .iter_mut()
        .zip(im.as_chunks_mut::<LANES>().0)
    {
        let (r, i) = (V::transposed(re.map(V::of)), V::transposed(im.map(V::of)));
        let [a, b] = cross([r[0], i[0]], [r[1], i[1]], one);
        let [c, d] = cross([r[2], i[2]], [r[3], i[3]], one);
        let [a, c] = cross(a, c, w0);
        let [b, d] = cross(b, d, w1);
        *re = V::transposed([a[0], b[0], c[0], d[0]]).map(V::array);
        *im = V::transposed([a[1], b[1], c[1], d[1]]).map(V::array);
    }
    // Blocks of `2 * half` lanes.
    let (points, mut half) = (re.len(), 1);
    while half < points {
        let from = half * LANES - 1;
        let wr = &plan.tw_re[from..].as_chunks::<LANES>().0[..half];
        let wi = &plan.tw_im[from..].as_chunks::<LANES>().0[..half];
        for (re, im) in re
            .chunks_exact_mut(2 * half)
            .zip(im.chunks_exact_mut(2 * half))
        {
            let ((ra, rb), (ia, ib)) = (re.split_at_mut(half), im.split_at_mut(half));
            let (rb, ia, ib) = (&mut rb[..half], &mut ia[..half], &mut ib[..half]);
            for k in 0..half {
                let two = |r: Four, i: Four| [V::of(r), V::of(i)];
                let [a, b] = cross(two(ra[k], ia[k]), two(rb[k], ib[k]), two(wr[k], wi[k]));
                [ra[k], ia[k]] = a.map(V::array);
                [rb[k], ib[k]] = b.map(V::array);
            }
        }
        half *= 2;
    }
}

with_avx2! {
    /// [`super::imdct_half`] for the subframe sizes, with their tables.
    fn imdct(input: &[f32], out: &mut [f32], scale: f32, plan: &FftPlan, t: &Twiddles) {
        let n = input.len();
        let m = n / 2;
        let (mut re, mut im) = ([[0f64; LANES]; 64], [[0f64; LANES]; 64]);
        let (re, im) = (&mut re[..m / LANES], &mut im[..m / LANES]);
        // Input `2k` and, from the end, `n - 1 - 2k`.
        let (ahead, back) = (input.as_chunks::<8>().0, input.as_rchunks::<8>().1);
        let turn = |t: &[Vec<f64>; 2], k: usize| -> [V; 2] {
            t.each_ref().map(|v| V::of(v.as_chunks::<LANES>().0[k]))
        };
        for (k, ((re, im), (x, y))) in re
            .iter_mut()
            .zip(im.iter_mut())
            .zip(ahead.iter().zip(back.iter().rev()))
            .enumerate()
        {
            let a = V::of([x[0], x[2], x[4], x[6]].map(f64::from));
            let b = V::of([y[7], y[5], y[3], y[1]].map(f64::from));
            let [s, c] = turn(&t.pre, k);
            *re = a.mul(c).sub(b.mul(s)).array();
            *im = a.mul(s).add(b.mul(c)).array();
        }
        let (flat_re, flat_im) = (re.as_flattened_mut(), im.as_flattened_mut());
        for &(i, j) in &plan.swaps {
            flat_re.swap(i as usize, j as usize);
            flat_im.swap(i as usize, j as usize);
        }
        stages::<V>(re, im, plan);
        // Output `n - 1 - 2k` and `2k`: each eight samples have four of either.
        let lanes = m / LANES;
        let mut ends = [([0f32; LANES], [0f32; LANES]); 64];
        for (k, (r, i)) in re.iter().zip(im.iter()).enumerate() {
            let [s, c] = turn(&t.post, k);
            let (r, i) = (V::of(*r), V::of(*i));
            let wr = r.mul(c).sub(i.mul(s)).array();
            let wi = r.mul(s).add(i.mul(c)).array();
            ends[k] = (
                wr.map(|v| (v as f32) * scale),
                wi.map(|v| -(v as f32) * scale),
            );
        }
        for (k, out) in out[..n].as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let (even, odd) = (ends[k].1, ends[lanes - 1 - k].0);
            *out = [
                even[0], odd[3], even[1], odd[2], even[2], odd[1], even[3], odd[0],
            ];
        }
    }
}

/// [`imdct`] if there are tables for its size; false (nothing done) if not.
pub(super) fn imdct_half(input: &[f32], out: &mut [f32], scale: f32) -> bool {
    let (Some(t), Some(plan)) = (twiddles(input.len()), fft_plan(input.len() / 2)) else {
        return false;
    };
    imdct(input, out, scale, plan, t);
    true
}

with_avx2! {
    /// [`super::window_overlap`].
    fn window_overlap(block: &mut [f32], window: &[f32]) {
        let half = block.len() / 2;
        let (head, tail) = block.split_at_mut(half);
        let (rise, fall) = window[..2 * half].split_at(half);
        let (heads, tails) = (head.as_chunks_mut::<8>().0, tail.as_rchunks_mut::<8>().1);
        let (rises, falls) = (rise.as_chunks::<8>().0, fall.as_rchunks::<8>().1);
        for ((a, b), (wi, wj)) in heads
            .iter_mut()
            .zip(tails.iter_mut().rev())
            .zip(rises.iter().zip(falls.iter().rev()))
        {
            let s1: [f32; 8] = std::array::from_fn(|k| b[7 - k]);
            let wj: [f32; 8] = std::array::from_fn(|k| wj[7 - k]);
            let s0 = *a;
            *a = std::array::from_fn(|k| s0[k] * wj[k] - s1[k] * wi[k]);
            let j: [f32; 8] = std::array::from_fn(|k| s0[k] * wi[k] + s1[k] * wj[k]);
            *b = std::array::from_fn(|k| j[7 - k]);
        }
    }
}

/// [`super::to_i16`] by itself. Adding just less than a half and cutting off
/// is how the compiler rounds a half away from zero where it can; elsewhere it
/// calls the library for each sample.
#[inline(always)]
fn sample(v: f32) -> i16 {
    const HALF: f32 = 0.5f32.next_down();
    let v = v * 32768.0;
    // (Kept inside `i32` first; what is no number is 0.)
    #[allow(clippy::eq_op)]
    let v = if v == v { v } else { 0.0 };
    let v = if v < 40_000.0 { v } else { 40_000.0 };
    let v = if v > -40_000.0 { v } else { -40_000.0 };
    let v = v + HALF.copysign(v);
    // SAFETY: a number within -40001 and 40001.
    let v = unsafe { v.to_int_unchecked::<i32>() };
    v.clamp(-32768, 32767) as i16
}

with_avx2! {
    /// One frame of each of `from`, interleaved.
    fn samples(from: &[&[f32; FRAME_SAMPLES]], out: &mut [i16]) {
        match from {
            [a] => {
                for (out, v) in out.iter_mut().zip(*a) {
                    *out = sample(*v);
                }
            }
            [a, b] => {
                for (out, (a, b)) in out.as_chunks_mut::<2>().0.iter_mut().zip(a.iter().zip(*b)) {
                    *out = [sample(*a), sample(*b)];
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(seed: &mut u64) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }

    #[test]
    fn blocks_are_the_plain_ones_bit_for_bit() {
        let mut seed = 0x1234_5678_9abc_def0;
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for round in 0..60 {
            for n in [128usize, 256, 512] {
                // Every third is sparse, as most coefficients are.
                let input: Vec<f32> = (0..n)
                    .map(|i| {
                        let v = noise(&mut seed) * 1000.0;
                        if round % 3 == 0 && i % 7 != 0 { 0.0 } else { v }
                    })
                    .collect();
                let scale = 2.0 / n as f32 / 32768.0 * (round + 1) as f32;
                let (mut plain, mut lanes) = (vec![0f32; n], vec![0f32; n]);
                super::super::imdct_half(&input, &mut plain, scale);
                assert!(imdct_half(&input, &mut lanes, scale));
                assert_eq!(bits(&plain), bits(&lanes), "{n} coefficients");
                let window = &super::super::windows()[n.trailing_zeros() as usize - 7];
                super::super::window_overlap(&mut plain, window);
                window_overlap(&mut lanes, window);
                assert_eq!(bits(&plain), bits(&lanes), "window of {n}");
            }
        }
        assert!(!imdct_half(&[0.0; 64], &mut [0.0; 64], 1.0));
    }

    /// Every sort of value a sample can have: around each half, at and past the
    /// ends, and what is no number.
    #[test]
    fn samples_round_as_before() {
        let mut seed = 0x0dd_ba11;
        let mut values = vec![
            f32::NAN,
            -f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            f32::MIN,
            0.0,
            -0.0,
            f32::MIN_POSITIVE,
        ];
        let step = if cfg!(debug_assertions) { 16 } else { 1 };
        for i in (-65_600..=65_600i32).step_by(step) {
            let v = i as f32 / 2.0 / 32768.0;
            values.extend([v, v.next_up(), v.next_down()]);
        }
        let n = if cfg!(debug_assertions) {
            10_000
        } else {
            200_000
        };
        values.extend((0..n).map(|_| noise(&mut seed) * 1.5));
        for v in values {
            assert_eq!(sample(v), super::super::to_i16(v), "{v:?}");
        }
    }

    /// Microseconds a block of 512, plain and in lanes (`--ignored --nocapture`).
    #[test]
    #[ignore = "a measurement"]
    fn speed() {
        let mut seed = 77;
        let input: Vec<f32> = (0..512).map(|_| noise(&mut seed) * 1000.0).collect();
        let (mut block, mut scratch) = (vec![0f32; 512], (Vec::new(), Vec::new()));
        let mut pcm = vec![0i16; 512];
        let window = &super::super::windows()[2];
        let mut best = [f64::MAX; 6];
        for _ in 0..5000 {
            let mut time = |i: usize, f: &mut dyn FnMut()| {
                let at = std::time::Instant::now();
                f();
                best[i] = best[i].min(at.elapsed().as_secs_f64() * 1e6);
            };
            time(0, &mut || {
                super::super::imdct_half_tables(&input, &mut block, 1e-7, &mut scratch);
            });
            time(1, &mut || assert!(imdct_half(&input, &mut block, 1e-7)));
            time(2, &mut || super::super::window_overlap(&mut block, window));
            time(3, &mut || window_overlap(&mut block, window));
            time(4, &mut || {
                for (out, v) in pcm.iter_mut().zip(&block) {
                    *out = super::super::to_i16(*v);
                }
            });
            time(5, &mut || {
                samples(&[block.first_chunk().unwrap()], &mut pcm)
            });
        }
        println!(
            "transform {:.2} {:.2}, window {:.2} {:.2}, samples {:.2} {:.2}",
            best[0], best[1], best[2], best[3], best[4], best[5]
        );
    }
}
