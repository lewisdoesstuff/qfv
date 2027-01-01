//! Partitioned frequency-domain convolution for mono 1024-frame `chad.dll`
//! audio DSP streams (phone calls, in-world TVs/speakers, and reverb).
//!
//! Ported from upstream GPL-3.0-or-later implementations (`81e97992e` by
//! NotBalkanus / Yve / VKtory, gain ramping from `33742c55a` / capibawa and
//! mothercore).
//!
//! Each impulse response passed to `XDspActivate` is a sequence of 2048-float
//! blocks: the unscaled 2048-point FFT of a 2048-sample window of the response
//! (window `k` covers samples `(k - 1) * 1024 .. (k + 1) * 1024`, zero-padded
//! before 0), bins `0..1024` interleaved `(re, im)` with `im[0] == 0` (Nyquist
//! omitted). A trailing block starting with `0xFFFF_ACE1` is the hardware
//! schedule trailer and is ignored.
//!
//! Zero-padding a 1024-sample input block to 2048 samples and multiplying by
//! window `k` yields that block's contribution `k` blocks later in the second
//! half of the 2048-point inverse FFT (`IFFT(sum_k X[t-k] * H[k]) / 2048`).

pub(super) const N: usize = 2048;
pub(super) const B: usize = 1024;
/// Half-size complex FFT length (`N / 2`) for real-to-complex / complex-to-real
/// transforms (Wave H14c): packs 2048 real samples as 1024 complex samples so
/// forward and inverse transforms do half the butterfly stages and stay L1-resident.
const M: usize = N / 2;
const TRAILER: u32 = 0xFFFF_ACE1;

/// Precomputed radix-2 complex FFT tables (`M = 1024` for real-to-complex
/// 2048-point convolution, plus `N = 2048` full-length twiddles for unpack/repack
/// and tests) with contiguous per-stage twiddles for AVX2/FMA 8-wide butterflies.
struct Fft {
    cos: Vec<f32>,
    sin: Vec<f32>,
    /// Per-stage contiguous twiddles for `M = 1024` (`half = 1, 2, ..., M/2`).
    stage_cos_m: Vec<f32>,
    stage_sin_fwd_m: Vec<f32>,
    stage_sin_inv_m: Vec<f32>,
    rev_m: Vec<u16>,
    /// Per-stage contiguous twiddles for `N = 2048` (`half = 1, 2, ..., N/2`),
    /// retained for test verification and `layout()`.
    #[cfg(test)]
    stage_cos: Vec<f32>,
    #[cfg(test)]
    stage_sin_fwd: Vec<f32>,
    #[cfg(test)]
    stage_sin_inv: Vec<f32>,
    #[cfg(test)]
    rev: Vec<u16>,
}

fn fft() -> &'static Fft {
    static FFT: std::sync::OnceLock<Fft> = std::sync::OnceLock::new();
    FFT.get_or_init(|| {
        let bits_m = M.trailing_zeros();
        let rev_m = (0..M)
            .map(|i| (i.reverse_bits() >> (usize::BITS - bits_m)) as u16)
            .collect();
        let (cos, sin): (Vec<f32>, Vec<f32>) = (0..N / 2)
            .map(|k| {
                let a = -2.0 * std::f64::consts::PI * k as f64 / N as f64;
                (a.cos() as f32, a.sin() as f32)
            })
            .unzip();
        let mut stage_cos_m = Vec::with_capacity(M - 1);
        let mut stage_sin_fwd_m = Vec::with_capacity(M - 1);
        let mut stage_sin_inv_m = Vec::with_capacity(M - 1);
        let mut len = 2;
        while len <= M {
            let half = len / 2;
            let step = N / len; // M / len * 2 = N / len into N-point cos/sin
            for k in 0..half {
                stage_cos_m.push(cos[k * step]);
                stage_sin_fwd_m.push(sin[k * step]);
                stage_sin_inv_m.push(-sin[k * step]);
            }
            len *= 2;
        }
        #[cfg(test)]
        let (rev, stage_cos, stage_sin_fwd, stage_sin_inv) = {
            let bits = N.trailing_zeros();
            let rev = (0..N)
                .map(|i| (i.reverse_bits() >> (usize::BITS - bits)) as u16)
                .collect();
            let mut stage_cos = Vec::with_capacity(N - 1);
            let mut stage_sin_fwd = Vec::with_capacity(N - 1);
            let mut stage_sin_inv = Vec::with_capacity(N - 1);
            let mut len = 2;
            while len <= N {
                let half = len / 2;
                let step = N / len;
                for k in 0..half {
                    stage_cos.push(cos[k * step]);
                    stage_sin_fwd.push(sin[k * step]);
                    stage_sin_inv.push(-sin[k * step]);
                }
                len *= 2;
            }
            (rev, stage_cos, stage_sin_fwd, stage_sin_inv)
        };
        Fft {
            cos,
            sin,
            stage_cos_m,
            stage_sin_fwd_m,
            stage_sin_inv_m,
            rev_m,
            #[cfg(test)]
            stage_cos,
            #[cfg(test)]
            stage_sin_fwd,
            #[cfg(test)]
            stage_sin_inv,
            #[cfg(test)]
            rev,
        }
    })
}

impl Fft {
    /// Wave H14c: real-to-complex forward 2048-point FFT of a 1024-sample real
    /// input (zero-padded to 2048) via a single 1024-point complex FFT.
    /// Produces bins `0..1024` matching the full 2048-point complex FFT.
    fn run_real_fwd(&self, input: &[f32], out_re: &mut [f32; B], out_im: &mut [f32; B]) {
        let mut z_re = [0f32; M];
        let mut z_im = [0f32; M];
        for k in 0..(B / 2) {
            let a = input[2 * k];
            let b = input[2 * k + 1];
            z_re[k] = if a.is_finite() { a } else { 0.0 };
            z_im[k] = if b.is_finite() { b } else { 0.0 };
        }
        self.run_m(&mut z_re, &mut z_im, false);
        out_re[0] = z_re[0] + z_im[0];
        out_im[0] = 0.0;
        let half = M / 2;
        out_re[half] = z_re[half];
        out_im[half] = -z_im[half];
        for k in 1..half {
            let m = M - k;
            let (z1r, z1i) = (z_re[k], z_im[k]);
            let (z2r, z2i) = (z_re[m], z_im[m]);
            let er = 0.5 * (z1r + z2r);
            let ei = 0.5 * (z1i - z2i);
            let or = 0.5 * (z1i + z2i);
            let oi = 0.5 * (z2r - z1r);
            let (wr, wi) = (self.cos[k], self.sin[k]);
            let tr = or * wr - oi * wi;
            let ti = or * wi + oi * wr;
            out_re[k] = er + tr;
            out_im[k] = ei + ti;
            out_re[m] = er - tr;
            out_im[m] = ti - ei;
        }
    }

    /// Wave H14c: complex-to-real inverse 2048-point FFT from bins `0..1024`
    /// (with conjugate symmetry and Nyquist = 0), writing the unscaled upper
    /// half (`1024..2048`) directly into `out` via a single 1024-point IFFT.
    fn run_real_inv_upper(&self, yr: &[f32; B], yi: &[f32; B], out: &mut [f32; B]) {
        let (z_re, z_im) = self.run_real_inv(yr, yi);
        for j in 0..(B / 2) {
            out[2 * j] = z_re[M / 2 + j];
            out[2 * j + 1] = z_im[M / 2 + j];
        }
    }

    /// The whole of that inverse transform: its even samples, and its odd ones.
    fn run_real_inv(&self, yr: &[f32; B], yi: &[f32; B]) -> ([f32; M], [f32; M]) {
        let mut z_re = [0f32; M];
        let mut z_im = [0f32; M];
        z_re[0] = yr[0];
        z_im[0] = yr[0];
        let half = M / 2;
        z_re[half] = 2.0 * yr[half];
        z_im[half] = -2.0 * yi[half];
        for k in 1..half {
            let m = M - k;
            let (y1r, y1i) = (yr[k], yi[k]);
            let (y2r, y2i) = (yr[m], yi[m]);
            let er = y1r + y2r;
            let ei = y1i - y2i;
            let tr = y1r - y2r;
            let ti = y1i + y2i;
            // conj(W_N^k) = cos[k] - i * sin[k]
            let (wr, wi) = (self.cos[k], -self.sin[k]);
            let or = tr * wr - ti * wi;
            let oi = tr * wi + ti * wr;
            z_re[k] = er - oi;
            z_im[k] = ei + or;
            z_re[m] = er + oi;
            z_im[m] = or - ei;
        }
        self.run_m(&mut z_re, &mut z_im, true);
        (z_re, z_im)
    }

    /// In-place unscaled complex radix-2 `M = 1024`-point FFT.
    fn run_m(&self, re: &mut [f32; M], im: &mut [f32; M], inverse: bool) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if avx2_fma() {
            // SAFETY: checked `avx2_fma()` above.
            unsafe {
                Self::run_avx2_slice(
                    re,
                    im,
                    &self.rev_m,
                    &self.stage_cos_m,
                    if inverse {
                        &self.stage_sin_inv_m
                    } else {
                        &self.stage_sin_fwd_m
                    },
                    inverse,
                );
            }
            return;
        }
        self.run_scalar_m(re, im, inverse);
    }

    fn run_scalar_m(&self, re: &mut [f32; M], im: &mut [f32; M], inverse: bool) {
        for i in 0..M {
            let j = self.rev_m[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let sign = if inverse { -1.0 } else { 1.0 };
        let mut len = 2;
        while len <= M {
            let half = len / 2;
            let step = N / len;
            for start in (0..M).step_by(len) {
                for k in 0..half {
                    let (wr, wi) = (self.cos[k * step], sign * self.sin[k * step]);
                    let (a, b) = (start + k, start + k + half);
                    let (br, bi) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                    re[b] = re[a] - br;
                    im[b] = im[a] - bi;
                    re[a] += br;
                    im[a] += bi;
                }
            }
            len *= 2;
        }
    }

    /// In-place unscaled complex radix-2 2048-point FFT (used by tests).
    #[cfg(test)]
    fn run(&self, re: &mut [f32; N], im: &mut [f32; N], inverse: bool) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if avx2_fma() {
            // SAFETY: checked `avx2_fma()` above.
            unsafe { self.run_avx2(re, im, inverse) };
            return;
        }
        self.run_scalar(re, im, inverse);
    }

    #[cfg(test)]
    fn run_scalar(&self, re: &mut [f32; N], im: &mut [f32; N], inverse: bool) {
        for i in 0..N {
            let j = self.rev[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let sign = if inverse { -1.0 } else { 1.0 };
        let mut len = 2;
        while len <= N {
            let half = len / 2;
            let step = N / len;
            for start in (0..N).step_by(len) {
                for k in 0..half {
                    let (wr, wi) = (self.cos[k * step], sign * self.sin[k * step]);
                    let (a, b) = (start + k, start + k + half);
                    let (br, bi) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                    re[b] = re[a] - br;
                    im[b] = im[a] - bi;
                    re[a] += br;
                    im[a] += bi;
                }
            }
            len *= 2;
        }
    }

    #[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn run_avx2(&self, re: &mut [f32; N], im: &mut [f32; N], inverse: bool) {
        // SAFETY: `avx2` + `fma` enabled, lengths match `N`.
        unsafe {
            Self::run_avx2_slice(
                re,
                im,
                &self.rev,
                &self.stage_cos,
                if inverse {
                    &self.stage_sin_inv
                } else {
                    &self.stage_sin_fwd
                },
                inverse,
            );
        }
    }

    /// Wave H2e + Wave H14c: AVX2+FMA 8-wide butterfly FFT for any power-of-two
    /// size `n >= 16` (`1024` or `2048`) with contiguous precomputed twiddles.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn run_avx2_slice(
        re: &mut [f32],
        im: &mut [f32],
        rev: &[u16],
        stage_cos: &[f32],
        stage_sin: &[f32],
        inverse: bool,
    ) {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;

        let n = re.len();
        debug_assert_eq!(im.len(), n);
        debug_assert_eq!(rev.len(), n);
        debug_assert!(n.is_power_of_two() && n >= 16);

        for i in 0..n {
            let j = rev[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let sign = if inverse { -1.0f32 } else { 1.0f32 };
        // Stage 1 (len = 2, half = 1, w = (1, 0)): pure add/sub.
        for start in (0..n).step_by(2) {
            let (ar, ai) = (re[start], im[start]);
            let (br, bi) = (re[start + 1], im[start + 1]);
            re[start] = ar + br;
            im[start] = ai + bi;
            re[start + 1] = ar - br;
            im[start + 1] = ai - bi;
        }
        // Stage 2 (len = 4, half = 2, w = (1, 0), (0, -sign)): no multiplies.
        for start in (0..n).step_by(4) {
            let (ar0, ai0) = (re[start], im[start]);
            let (br0, bi0) = (re[start + 2], im[start + 2]);
            re[start] = ar0 + br0;
            im[start] = ai0 + bi0;
            re[start + 2] = ar0 - br0;
            im[start + 2] = ai0 - bi0;

            let (ar1, ai1) = (re[start + 1], im[start + 1]);
            let (xr1, xi1) = (re[start + 3], im[start + 3]);
            // w = (0, -sign): (xr + i*xi)*(0 - i*sign) = (xi*sign) + i*(-xr*sign)
            let br1 = xi1 * sign;
            let bi1 = -xr1 * sign;
            re[start + 1] = ar1 + br1;
            im[start + 1] = ai1 + bi1;
            re[start + 3] = ar1 - br1;
            im[start + 3] = ai1 - bi1;
        }
        // Stage 3 (len = 8, half = 4).
        {
            let wc = &stage_cos[3..7];
            let ws = &stage_sin[3..7];
            for start in (0..n).step_by(8) {
                for k in 0..4 {
                    let (wr, wi) = (wc[k], ws[k]);
                    let (a, b) = (start + k, start + k + 4);
                    let (br, bi) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                    re[b] = re[a] - br;
                    im[b] = im[a] - bi;
                    re[a] += br;
                    im[a] += bi;
                }
            }
        }
        // Stages 4.. (len = 16..=n, half = 8..=n/2): 8-wide AVX2+FMA.
        // SAFETY: `avx2` + `fma` are enabled by `target_feature`, `half` is a
        // multiple of 8, `tw_off + half <= n - 1`, and `start + k + half + 8 <= n`.
        unsafe {
            let mut len = 16;
            while len <= n {
                let half = len / 2;
                let tw_off = half - 1;
                let wc_ptr = stage_cos.as_ptr().add(tw_off);
                let ws_ptr = stage_sin.as_ptr().add(tw_off);
                let re_ptr = re.as_mut_ptr();
                let im_ptr = im.as_mut_ptr();
                let mut start = 0;
                while start < n {
                    let mut k = 0;
                    while k < half {
                        let wr = _mm256_loadu_ps(wc_ptr.add(k));
                        let wi = _mm256_loadu_ps(ws_ptr.add(k));
                        let a_off = start + k;
                        let b_off = a_off + half;
                        let ar = _mm256_loadu_ps(re_ptr.add(a_off));
                        let ai = _mm256_loadu_ps(im_ptr.add(a_off));
                        let xr = _mm256_loadu_ps(re_ptr.add(b_off));
                        let xi = _mm256_loadu_ps(im_ptr.add(b_off));
                        // br = xr * wr - xi * wi; bi = xr * wi + xi * wr
                        let br = _mm256_fmsub_ps(xr, wr, _mm256_mul_ps(xi, wi));
                        let bi = _mm256_fmadd_ps(xr, wi, _mm256_mul_ps(xi, wr));
                        _mm256_storeu_ps(re_ptr.add(a_off), _mm256_add_ps(ar, br));
                        _mm256_storeu_ps(im_ptr.add(a_off), _mm256_add_ps(ai, bi));
                        _mm256_storeu_ps(re_ptr.add(b_off), _mm256_sub_ps(ar, br));
                        _mm256_storeu_ps(im_ptr.add(b_off), _mm256_sub_ps(ai, bi));
                        k += 8;
                    }
                    start += len;
                }
                len *= 2;
            }
        }
    }
}

/// Wave H8a: 32-bin register-blocked chunk size (4 AVX2 vectors per component,
/// 8 YMM accumulators kept in registers across all active IR partitions — zero
/// per-partition `yr`/`yi` memory traffic). Each chunk pair `[re0..31, im0..31]`
/// is 64 floats (256 bytes = 4 cache lines), so both `x_chunks[c]` and
/// `h_chunks[c]` stay 100% L2-resident with contiguous sequential access.
pub(super) const CHUNK: usize = 32;
const CHUNKS: usize = B / CHUNK;
pub(super) const CHUNK_PAIR: usize = CHUNK * 2;

/// One mono 1024-frame convolution stream's state.
pub(super) struct Convolver {
    /// Active (nonzero) IR partition indices.
    h_active: Vec<usize>,
    /// Impulse response partitions transposed into chunk-major contiguous
    /// interleaved `[re0..31, im0..31]` order for active partitions only:
    /// `h_chunks[c][j * CHUNK_PAIR .. (j + 1) * CHUNK_PAIR]` holds partition
    /// `h_active[j]` for bins `c * CHUNK .. (c + 1) * CHUNK`.
    h_chunks: [Vec<f32>; CHUNKS],
    parts: usize,
    /// Ring buffer of the last `parts` input spectra in matching chunk-major
    /// interleaved `[re0..31, im0..31]` order; `head` is the newest.
    x_chunks: [Vec<f32>; CHUNKS],
    x_nonzero: Vec<bool>,
    head: usize,
    /// Consecutive silent input blocks; once `>= parts`, output is zero without
    /// running any FFT or MAC.
    quiet: usize,
}

impl Convolver {
    /// Parses an impulse response in the console DSP layout. Returns `None` if
    /// `ir` is empty or not a multiple of `N` floats.
    pub(super) fn new(ir: &[f32]) -> Option<Self> {
        if ir.is_empty() || !ir.len().is_multiple_of(N) {
            return None;
        }
        let mut blocks = ir.len() / N;
        if ir[(blocks - 1) * N].to_bits() == TRAILER {
            blocks -= 1;
        }
        // Trailing all-zero windows contribute nothing.
        while blocks > 0 && ir[(blocks - 1) * N..blocks * N].iter().all(|&v| v == 0.0) {
            blocks -= 1;
        }
        let parts = blocks.max(1);
        let mut h_active = Vec::with_capacity(blocks);
        let mut h_chunks: [Vec<f32>; CHUNKS] = std::array::from_fn(|_| Vec::new());
        let mut bad = 0usize;
        let mut tmp_re = [0f32; B];
        let mut tmp_im = [0f32; B];
        for k in 0..blocks {
            let block = &ir[k * N..(k + 1) * N];
            let mut nz = false;
            for bin in 0..B {
                let (r, i) = (block[2 * bin], block[2 * bin + 1]);
                let rf = if r.is_finite() {
                    r
                } else {
                    bad += 1;
                    0.0
                };
                let imf = if i.is_finite() {
                    i
                } else {
                    bad += 1;
                    0.0
                };
                tmp_re[bin] = rf;
                tmp_im[bin] = imf;
                nz |= rf != 0.0 || imf != 0.0;
            }
            if nz {
                h_active.push(k);
                for c in 0..CHUNKS {
                    let base = c * CHUNK;
                    h_chunks[c].extend_from_slice(&tmp_re[base..base + CHUNK]);
                    h_chunks[c].extend_from_slice(&tmp_im[base..base + CHUNK]);
                }
            }
        }
        if bad > 0 {
            tracing::warn!(
                bad,
                total = ir.len(),
                "audio DSP: zeroed non-finite words in convolution impulse response"
            );
        }
        Some(Self {
            h_active,
            h_chunks,
            parts,
            x_chunks: std::array::from_fn(|_| vec![0f32; parts * CHUNK_PAIR]),
            x_nonzero: vec![false; parts],
            head: 0,
            quiet: usize::MAX,
        })
    }

    /// Processes one 1024-sample block, ramping gain linearly from `gains[0]`
    /// to `gains[1]` across the block.
    pub(super) fn process(&mut self, input: &[f32], output: &mut [f32], gains: [f32; 2]) {
        debug_assert_eq!(input.len(), B);
        debug_assert_eq!(output.len(), B);

        let silent = input.iter().all(|&v| v == 0.0 || !v.is_finite());
        self.quiet = if silent {
            self.quiet.saturating_add(1)
        } else {
            0
        };
        self.head = (self.head + 1) % self.parts;
        let slot = self.head * CHUNK_PAIR;
        if silent {
            self.x_nonzero[self.head] = false;
            if self.quiet >= self.parts {
                output.fill(0.0);
                return;
            }
        } else {
            let mut re = [0f32; B];
            let mut im = [0f32; B];
            fft().run_real_fwd(input, &mut re, &mut im);
            for c in 0..CHUNKS {
                let base = c * CHUNK;
                let dst = &mut self.x_chunks[c][slot..slot + CHUNK_PAIR];
                dst[..CHUNK].copy_from_slice(&re[base..base + CHUNK]);
                dst[CHUNK..].copy_from_slice(&im[base..base + CHUNK]);
            }
            self.x_nonzero[self.head] = true;
        }

        let g0 = if gains[0].is_finite() { gains[0] } else { 0.0 };
        let g1 = if gains[1].is_finite() { gains[1] } else { g0 };
        if g0 == 0.0 && g1 == 0.0 {
            output.fill(0.0);
            return;
        }

        // Accumulate sum_k X[t - k] * H[k] over lower half bins 0..B.
        // Wave H8a: 32-bin register-blocked chunk-major MAC keeps all 8 YMM
        // accumulators in registers across all active partitions, eliminating
        // per-partition `yr`/`yi` loads/stores and 4 KiB strided ring jumps.
        let mut yr = [0f32; B];
        let mut yi = [0f32; B];
        let parts = self.parts;
        let head = self.head;
        for c in 0..CHUNKS {
            let base = c * CHUNK;
            mac_chunk32(
                &mut yr[base..base + CHUNK],
                &mut yi[base..base + CHUNK],
                &self.x_chunks[c],
                &self.h_chunks[c],
                &self.h_active,
                &self.x_nonzero,
                head,
                parts,
            );
        }

        // Wave H14c: real-to-complex 1024-point inverse FFT directly into
        // `raw_out` (upper half `1024..2048`), skipping the 2048-point mirror.
        yi[0] = 0.0;
        let mut raw_out = [0f32; B];
        fft().run_real_inv_upper(&yr, &yi, &mut raw_out);

        let inv_n = 1.0 / (N as f32);
        if g0 == g1 {
            let scale = g0 * inv_n;
            for (o, &v) in output.iter_mut().zip(&raw_out) {
                *o = v * scale;
            }
        } else {
            let step = (g1 - g0) / (B as f32);
            for (i, (o, &v)) in output.iter_mut().zip(&raw_out).enumerate() {
                *o = v * (g0 + i as f32 * step) * inv_n;
            }
        }
    }
}

/// The windows of an impulse response in the console's layout as samples, as
/// [`Convolver`] takes them: non-finite words are zeros, silent windows at the end
/// left out. `None` as [`Convolver::new`].
pub(super) fn windows(ir: &[f32]) -> Option<Vec<[f32; N]>> {
    if ir.is_empty() || !ir.len().is_multiple_of(N) {
        return None;
    }
    let mut blocks = ir.as_chunks::<N>().0;
    if let [rest @ .., last] = blocks
        && last[0].to_bits() == TRAILER
    {
        blocks = rest;
    }
    while let [rest @ .., last] = blocks
        && last.iter().all(|&v| v == 0.0)
    {
        blocks = rest;
    }
    let finite = |v: f32| if v.is_finite() { v } else { 0.0 };
    let samples = blocks.iter().map(|block| {
        let (mut re, mut im) = ([0f32; B], [0f32; B]);
        for (bin, [r, i]) in block.as_chunks::<2>().0.iter().enumerate() {
            (re[bin], im[bin]) = (finite(*r), finite(*i));
        }
        im[0] = 0.0;
        let (even, odd) = fft().run_real_inv(&re, &im);
        let mut out = [0f32; N];
        for (out, (e, o)) in out
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(even.iter().zip(&odd))
        {
            *out = [e / N as f32, o / N as f32];
        }
        out
    });
    Some(samples.collect())
}

/// A command's gains, as [`Convolver::process`] takes them.
pub(super) fn finite_gains([g0, g1]: [f32; 2]) -> [f32; 2] {
    let g0 = if g0.is_finite() { g0 } else { 0.0 };
    [g0, if g1.is_finite() { g1 } else { g0 }]
}

/// A gain from `g0` to `g1` over the block.
pub(super) fn ramp(block: &mut [f32; B], g0: f32, g1: f32) {
    let step = (g1 - g0) / B as f32;
    for (i, v) in block.iter_mut().enumerate() {
        *v *= g0 + i as f32 * step;
    }
}

/// Register-blocked 32-bin complex multiply-accumulate across all active IR
/// partitions: `yr += sum_k (xr * hr - xi * hi)`, `yi += sum_k (xr * hi + xi * hr)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn mac_chunk32(
    yr: &mut [f32],
    yi: &mut [f32],
    x_chunk: &[f32],
    h_chunk: &[f32],
    h_active: &[usize],
    x_nonzero: &[bool],
    head: usize,
    parts: usize,
) {
    debug_assert_eq!(yr.len(), CHUNK);
    debug_assert_eq!(yi.len(), CHUNK);
    debug_assert_eq!(x_chunk.len(), parts * CHUNK_PAIR);
    debug_assert_eq!(h_chunk.len(), h_active.len() * CHUNK_PAIR);
    debug_assert_eq!(x_nonzero.len(), parts);
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    {
        // SAFETY: AVX2 and FMA are enabled at compile time, and all slice
        // lengths match `CHUNK`, `parts`, and `h_active.len()`.
        unsafe {
            mac_chunk32_avx2(yr, yi, x_chunk, h_chunk, h_active, x_nonzero, head, parts);
        }
        return;
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(all(target_feature = "avx2", target_feature = "fma"))
    ))]
    if avx2_fma() {
        // SAFETY: `avx2_fma()` verified both AVX2 and FMA at runtime, and all
        // slice lengths match `CHUNK`, `parts`, and `h_active.len()`.
        unsafe {
            mac_chunk32_avx2(yr, yi, x_chunk, h_chunk, h_active, x_nonzero, head, parts);
        }
        return;
    }
    #[cfg(not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "avx2",
        target_feature = "fma"
    )))]
    mac_chunk32_scalar(yr, yi, x_chunk, h_chunk, h_active, x_nonzero, head, parts);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) fn avx2_fma() -> bool {
    static AVX2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVX2.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    })
}

#[cfg_attr(
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "avx2",
        target_feature = "fma"
    ),
    allow(dead_code)
)]
#[allow(clippy::too_many_arguments)]
fn mac_chunk32_scalar(
    yr: &mut [f32],
    yi: &mut [f32],
    x_chunk: &[f32],
    h_chunk: &[f32],
    h_active: &[usize],
    x_nonzero: &[bool],
    head: usize,
    parts: usize,
) {
    for (j, &k) in h_active.iter().enumerate() {
        let x_idx = if head >= k {
            head - k
        } else {
            head + parts - k
        };
        if !x_nonzero[x_idx] {
            continue;
        }
        let x = x_idx * CHUNK_PAIR;
        let h = j * CHUNK_PAIR;
        let xr = &x_chunk[x..x + CHUNK];
        let xi = &x_chunk[x + CHUNK..x + CHUNK_PAIR];
        let hr = &h_chunk[h..h + CHUNK];
        let hi = &h_chunk[h + CHUNK..h + CHUNK_PAIR];
        for bin in 0..CHUNK {
            yr[bin] += xr[bin] * hr[bin] - xi[bin] * hi[bin];
            yi[bin] += xr[bin] * hi[bin] + xi[bin] * hr[bin];
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn mac_chunk32_avx2(
    yr: &mut [f32],
    yi: &mut [f32],
    x_chunk: &[f32],
    h_chunk: &[f32],
    h_active: &[usize],
    x_nonzero: &[bool],
    head: usize,
    parts: usize,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let x_base = x_chunk.as_ptr();
    let h_base = h_chunk.as_ptr();
    let n_act = h_active.len();
    let act_p = h_active.as_ptr();
    let nz_p = x_nonzero.as_ptr();
    // SAFETY: `yr` and `yi` have length `CHUNK == 32`, `x_chunk` has length
    // `parts * CHUNK_PAIR`, `h_chunk` has length `n_act * CHUNK_PAIR`, and
    // every `k` in `h_active` satisfies `k < parts`.
    unsafe {
        let mut yr0 = _mm256_setzero_ps();
        let mut yr1 = _mm256_setzero_ps();
        let mut yr2 = _mm256_setzero_ps();
        let mut yr3 = _mm256_setzero_ps();
        let mut yi0 = _mm256_setzero_ps();
        let mut yi1 = _mm256_setzero_ps();
        let mut yi2 = _mm256_setzero_ps();
        let mut yi3 = _mm256_setzero_ps();

        // Prime the first 4 active partitions for both `x_chunk` and `h_chunk`.
        let prime = n_act.min(4);
        let mut p = 0usize;
        while p < prime {
            let pk = *act_p.add(p);
            let px_idx = if head >= pk {
                head - pk
            } else {
                head + parts - pk
            };
            if *nz_p.add(px_idx) {
                let px = x_base.add(px_idx * CHUNK_PAIR).cast::<i8>();
                _mm_prefetch::<_MM_HINT_T0>(px);
                _mm_prefetch::<_MM_HINT_T0>(px.add(64));
                _mm_prefetch::<_MM_HINT_T0>(px.add(128));
                _mm_prefetch::<_MM_HINT_T0>(px.add(192));
                let ph = h_base.add(p * CHUNK_PAIR).cast::<i8>();
                _mm_prefetch::<_MM_HINT_T0>(ph);
                _mm_prefetch::<_MM_HINT_T0>(ph.add(64));
                _mm_prefetch::<_MM_HINT_T0>(ph.add(128));
                _mm_prefetch::<_MM_HINT_T0>(ph.add(192));
            }
            p += 1;
        }

        let mut j = 0usize;
        while j < n_act {
            // Each chunk pair is 64 floats = 256 bytes = 4 cache lines
            // (offsets 0, 64, 128, 192). Prefetch both `x_chunk` and `h_chunk`
            // 6 partitions ahead with NTA so non-linear ring jumps and large IR
            // chunks stay fed without polluting L3.
            let pf = j + 6;
            if pf < n_act {
                let pk = *act_p.add(pf);
                let px_idx = if head >= pk {
                    head - pk
                } else {
                    head + parts - pk
                };
                if *nz_p.add(px_idx) {
                    let px = x_base.add(px_idx * CHUNK_PAIR).cast::<i8>();
                    _mm_prefetch::<_MM_HINT_T0>(px);
                    _mm_prefetch::<_MM_HINT_T0>(px.add(64));
                    _mm_prefetch::<_MM_HINT_T0>(px.add(128));
                    _mm_prefetch::<_MM_HINT_T0>(px.add(192));
                    let ph = h_base.add(pf * CHUNK_PAIR).cast::<i8>();
                    _mm_prefetch::<_MM_HINT_T0>(ph);
                    _mm_prefetch::<_MM_HINT_T0>(ph.add(64));
                    _mm_prefetch::<_MM_HINT_T0>(ph.add(128));
                    _mm_prefetch::<_MM_HINT_T0>(ph.add(192));
                }
            }
            let k = *act_p.add(j);
            let x_idx = if head >= k {
                head - k
            } else {
                head + parts - k
            };
            if *nz_p.add(x_idx) {
                let xp = x_base.add(x_idx * CHUNK_PAIR);
                let hp = h_base.add(j * CHUNK_PAIR);

                let xr0 = _mm256_loadu_ps(xp);
                let xi0 = _mm256_loadu_ps(xp.add(32));
                let hr0 = _mm256_loadu_ps(hp);
                let hi0 = _mm256_loadu_ps(hp.add(32));
                yr0 = _mm256_fmadd_ps(xr0, hr0, _mm256_fnmadd_ps(xi0, hi0, yr0));
                yi0 = _mm256_fmadd_ps(xr0, hi0, _mm256_fmadd_ps(xi0, hr0, yi0));

                let xr1 = _mm256_loadu_ps(xp.add(8));
                let xi1 = _mm256_loadu_ps(xp.add(40));
                let hr1 = _mm256_loadu_ps(hp.add(8));
                let hi1 = _mm256_loadu_ps(hp.add(40));
                yr1 = _mm256_fmadd_ps(xr1, hr1, _mm256_fnmadd_ps(xi1, hi1, yr1));
                yi1 = _mm256_fmadd_ps(xr1, hi1, _mm256_fmadd_ps(xi1, hr1, yi1));

                let xr2 = _mm256_loadu_ps(xp.add(16));
                let xi2 = _mm256_loadu_ps(xp.add(48));
                let hr2 = _mm256_loadu_ps(hp.add(16));
                let hi2 = _mm256_loadu_ps(hp.add(48));
                yr2 = _mm256_fmadd_ps(xr2, hr2, _mm256_fnmadd_ps(xi2, hi2, yr2));
                yi2 = _mm256_fmadd_ps(xr2, hi2, _mm256_fmadd_ps(xi2, hr2, yi2));

                let xr3 = _mm256_loadu_ps(xp.add(24));
                let xi3 = _mm256_loadu_ps(xp.add(56));
                let hr3 = _mm256_loadu_ps(hp.add(24));
                let hi3 = _mm256_loadu_ps(hp.add(56));
                yr3 = _mm256_fmadd_ps(xr3, hr3, _mm256_fnmadd_ps(xi3, hi3, yr3));
                yi3 = _mm256_fmadd_ps(xr3, hi3, _mm256_fmadd_ps(xi3, hr3, yi3));
            }
            j += 1;
        }

        let yr_p = yr.as_mut_ptr();
        let yi_p = yi.as_mut_ptr();
        _mm256_storeu_ps(yr_p, yr0);
        _mm256_storeu_ps(yr_p.add(8), yr1);
        _mm256_storeu_ps(yr_p.add(16), yr2);
        _mm256_storeu_ps(yr_p.add(24), yr3);
        _mm256_storeu_ps(yi_p, yi0);
        _mm256_storeu_ps(yi_p.add(8), yi1);
        _mm256_storeu_ps(yi_p.add(16), yi2);
        _mm256_storeu_ps(yi_p.add(24), yi3);
    }
}

/// Multiply-accumulate over pre-filtered `(x_idx, h_idx)` active pairs for a
/// 32-bin chunk: avoids repeating silence checks and ring-wraparound math for
/// every chunk of `Bank::multiply`.
pub(super) fn mac_chunk32_pairs(
    yr: &mut [f32],
    yi: &mut [f32],
    x_chunk: &[f32],
    h_chunk: &[f32],
    pairs: &[(u32, u32)],
) {
    debug_assert_eq!(yr.len(), CHUNK);
    debug_assert_eq!(yi.len(), CHUNK);
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    {
        // SAFETY: AVX2 and FMA are enabled at compile time, and caller ensures
        // every `(x_idx, h_idx)` in `pairs` is in bounds.
        unsafe {
            mac_chunk32_pairs_avx2(yr, yi, x_chunk, h_chunk, pairs);
        }
        return;
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(all(target_feature = "avx2", target_feature = "fma"))
    ))]
    if avx2_fma() {
        // SAFETY: `avx2_fma()` verified both AVX2 and FMA at runtime.
        unsafe {
            mac_chunk32_pairs_avx2(yr, yi, x_chunk, h_chunk, pairs);
        }
        return;
    }
    #[cfg(not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "avx2",
        target_feature = "fma"
    )))]
    mac_chunk32_pairs_scalar(yr, yi, x_chunk, h_chunk, pairs);
}

#[cfg_attr(
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "avx2",
        target_feature = "fma"
    ),
    allow(dead_code)
)]
fn mac_chunk32_pairs_scalar(
    yr: &mut [f32],
    yi: &mut [f32],
    x_chunk: &[f32],
    h_chunk: &[f32],
    pairs: &[(u32, u32)],
) {
    for &(x_idx, h_idx) in pairs {
        let x = x_idx as usize * CHUNK_PAIR;
        let h = h_idx as usize * CHUNK_PAIR;
        let xr = &x_chunk[x..x + CHUNK];
        let xi = &x_chunk[x + CHUNK..x + CHUNK_PAIR];
        let hr = &h_chunk[h..h + CHUNK];
        let hi = &h_chunk[h + CHUNK..h + CHUNK_PAIR];
        for bin in 0..CHUNK {
            yr[bin] += xr[bin] * hr[bin] - xi[bin] * hi[bin];
            yi[bin] += xr[bin] * hi[bin] + xi[bin] * hr[bin];
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn mac_chunk32_pairs_avx2(
    yr: &mut [f32],
    yi: &mut [f32],
    x_chunk: &[f32],
    h_chunk: &[f32],
    pairs: &[(u32, u32)],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn prefetch_pair(x_base: *const f32, h_base: *const f32, x_idx: u32, h_idx: u32) {
        unsafe {
            let px = x_base.add(x_idx as usize * CHUNK_PAIR).cast::<i8>();
            _mm_prefetch::<_MM_HINT_T0>(px);
            _mm_prefetch::<_MM_HINT_T0>(px.add(64));
            _mm_prefetch::<_MM_HINT_T0>(px.add(128));
            _mm_prefetch::<_MM_HINT_T0>(px.add(192));
            let ph = h_base.add(h_idx as usize * CHUNK_PAIR).cast::<i8>();
            _mm_prefetch::<_MM_HINT_NTA>(ph);
            _mm_prefetch::<_MM_HINT_NTA>(ph.add(64));
            _mm_prefetch::<_MM_HINT_NTA>(ph.add(128));
            _mm_prefetch::<_MM_HINT_NTA>(ph.add(192));
        }
    }

    let x_base = x_chunk.as_ptr();
    let h_base = h_chunk.as_ptr();
    let n = pairs.len();
    // SAFETY: caller guarantees `yr`/`yi` are length `CHUNK` and every pair is in bounds.
    unsafe {
        let mut yr0 = _mm256_setzero_ps();
        let mut yr1 = _mm256_setzero_ps();
        let mut yr2 = _mm256_setzero_ps();
        let mut yr3 = _mm256_setzero_ps();
        let mut yi0 = _mm256_setzero_ps();
        let mut yi1 = _mm256_setzero_ps();
        let mut yi2 = _mm256_setzero_ps();
        let mut yi3 = _mm256_setzero_ps();

        let prime = n.min(4);
        for &(x_idx, h_idx) in &pairs[..prime] {
            prefetch_pair(x_base, h_base, x_idx, h_idx);
        }

        for (i, &(x_idx, h_idx)) in pairs.iter().enumerate() {
            if let Some(&(px, ph)) = pairs.get(i + 4) {
                prefetch_pair(x_base, h_base, px, ph);
            }
            let xp = x_base.add(x_idx as usize * CHUNK_PAIR);
            let hp = h_base.add(h_idx as usize * CHUNK_PAIR);

            let xr0 = _mm256_loadu_ps(xp);
            let xi0 = _mm256_loadu_ps(xp.add(32));
            let hr0 = _mm256_loadu_ps(hp);
            let hi0 = _mm256_loadu_ps(hp.add(32));
            yr0 = _mm256_fmadd_ps(xr0, hr0, _mm256_fnmadd_ps(xi0, hi0, yr0));
            yi0 = _mm256_fmadd_ps(xr0, hi0, _mm256_fmadd_ps(xi0, hr0, yi0));

            let xr1 = _mm256_loadu_ps(xp.add(8));
            let xi1 = _mm256_loadu_ps(xp.add(40));
            let hr1 = _mm256_loadu_ps(hp.add(8));
            let hi1 = _mm256_loadu_ps(hp.add(40));
            yr1 = _mm256_fmadd_ps(xr1, hr1, _mm256_fnmadd_ps(xi1, hi1, yr1));
            yi1 = _mm256_fmadd_ps(xr1, hi1, _mm256_fmadd_ps(xi1, hr1, yi1));

            let xr2 = _mm256_loadu_ps(xp.add(16));
            let xi2 = _mm256_loadu_ps(xp.add(48));
            let hr2 = _mm256_loadu_ps(hp.add(16));
            let hi2 = _mm256_loadu_ps(hp.add(48));
            yr2 = _mm256_fmadd_ps(xr2, hr2, _mm256_fnmadd_ps(xi2, hi2, yr2));
            yi2 = _mm256_fmadd_ps(xr2, hi2, _mm256_fmadd_ps(xi2, hr2, yi2));

            let xr3 = _mm256_loadu_ps(xp.add(24));
            let xi3 = _mm256_loadu_ps(xp.add(56));
            let hr3 = _mm256_loadu_ps(hp.add(24));
            let hi3 = _mm256_loadu_ps(hp.add(56));
            yr3 = _mm256_fmadd_ps(xr3, hr3, _mm256_fnmadd_ps(xi3, hi3, yr3));
            yi3 = _mm256_fmadd_ps(xr3, hi3, _mm256_fmadd_ps(xi3, hr3, yi3));
        }

        let yr_p = yr.as_mut_ptr();
        let yi_p = yi.as_mut_ptr();
        _mm256_storeu_ps(yr_p, yr0);
        _mm256_storeu_ps(yr_p.add(8), yr1);
        _mm256_storeu_ps(yr_p.add(16), yr2);
        _mm256_storeu_ps(yr_p.add(24), yr3);
        _mm256_storeu_ps(yi_p, yi0);
        _mm256_storeu_ps(yi_p.add(8), yi1);
        _mm256_storeu_ps(yi_p.add(16), yi2);
        _mm256_storeu_ps(yi_p.add(24), yi3);
    }
}

/// Builds an impulse response in the console DSP layout from time-domain samples.
#[cfg(test)]
pub(super) fn layout(ir: &[f32]) -> Vec<f32> {
    let blocks = ir.len().div_ceil(B) + 1;
    let mut out = vec![0f32; (blocks + 1) * N];
    for k in 0..blocks {
        let mut re = [0f32; N];
        let mut im = [0f32; N];
        for (i, r) in re.iter_mut().enumerate() {
            let t = (k * B + i) as isize - B as isize;
            if t >= 0 && (t as usize) < ir.len() {
                *r = ir[t as usize];
            }
        }
        fft().run(&mut re, &mut im, false);
        for bin in 0..B {
            out[k * N + 2 * bin] = re[bin];
            out[k * N + 2 * bin + 1] = if bin == 0 { 0.0 } else { im[bin] };
        }
    }
    out[blocks * N] = f32::from_bits(TRAILER);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_a_direct_convolution_across_blocks() {
        let ir: Vec<f32> = (0..2500)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 400.0 * (-(i as f32) / 900.0).exp())
            .collect();
        let mut c = Convolver::new(&layout(&ir)).unwrap();
        let input: Vec<f32> = (0..B * 5)
            .map(|i| ((i * 13 % 29) as f32 - 14.0) / 20.0)
            .collect();
        let mut got = vec![0f32; B * 5];
        for (i, o) in input.chunks(B).zip(got.chunks_mut(B)) {
            c.process(i, o, [1.0, 1.0]);
        }
        for n in 0..B * 5 {
            let want: f32 = (0..=n)
                .filter(|&m| n - m < ir.len())
                .map(|m| input[m] * ir[n - m])
                .sum();
            assert!(
                (got[n] - want).abs() < 2e-3,
                "sample {n}: {} vs {want}",
                got[n]
            );
        }
    }

    #[test]
    fn a_silent_ring_gives_silence() {
        let mut c = Convolver::new(&layout(&[1.0, 0.5])).unwrap();
        let mut out = vec![1f32; B];
        for _ in 0..4 {
            c.process(&[0.0; B], &mut out, [1.0, 1.0]);
        }
        assert!(out.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn linear_gain_ramp_scales_from_begin_to_end() {
        let mut c = Convolver::new(&layout(&[1.0])).unwrap();
        let input = [1.0f32; B];
        let mut out = [0.0f32; B];
        c.process(&input, &mut out, [1.0, 0.0]);
        assert!((out[0] - 1.0).abs() < 1e-3, "start {}", out[0]);
        assert!((out[B / 2] - 0.5).abs() < 1e-3, "mid {}", out[B / 2]);
        assert!(out[B - 1].abs() < 2e-3, "end {}", out[B - 1]);
    }

    #[test]
    fn non_finite_inputs_and_ir_do_not_poison_output() {
        let mut ir = layout(&[1.0]);
        ir[0] = f32::NAN;
        ir[3] = f32::INFINITY;
        let mut c = Convolver::new(&ir).unwrap();
        let mut input = [0.25f32; B];
        input[7] = f32::NAN;
        let mut out = [0.0f32; B];
        c.process(&input, &mut out, [1.0, 1.0]);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn avx2_mac_matches_scalar() {
        if !avx2_fma() {
            return;
        }
        let parts = 12usize;
        let head = 5usize;
        let h_active = vec![0, 2, 3, 5, 7, 9, 11];
        let x_nonzero = vec![
            true, false, true, true, false, true, true, true, false, true, true, true,
        ];
        let x_chunk: Vec<f32> = (0..parts * CHUNK_PAIR)
            .map(|i| ((i * 7 + 13) % 97) as f32 * 0.01 - 0.5)
            .collect();
        let h_chunk: Vec<f32> = (0..h_active.len() * CHUNK_PAIR)
            .map(|i| ((i * 11 + 5) % 89) as f32 * 0.02 - 0.9)
            .collect();
        let mut yr1 = [0f32; CHUNK];
        let mut yi1 = [0f32; CHUNK];
        let mut yr2 = [0f32; CHUNK];
        let mut yi2 = [0f32; CHUNK];
        mac_chunk32_scalar(
            &mut yr1, &mut yi1, &x_chunk, &h_chunk, &h_active, &x_nonzero, head, parts,
        );
        // SAFETY: checked `avx2_fma()` above.
        unsafe {
            mac_chunk32_avx2(
                &mut yr2, &mut yi2, &x_chunk, &h_chunk, &h_active, &x_nonzero, head, parts,
            );
        }
        for bin in 0..CHUNK {
            assert!(
                (yr1[bin] - yr2[bin]).abs() < 1e-4 * yr1[bin].abs().max(1.0),
                "yr bin {bin}"
            );
            assert!(
                (yi1[bin] - yi2[bin]).abs() < 1e-4 * yi1[bin].abs().max(1.0),
                "yi bin {bin}"
            );
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn avx2_fft_matches_scalar_forward_and_inverse() {
        if !avx2_fma() {
            return;
        }
        let f = fft();
        for &inverse in &[false, true] {
            let mut re1: [f32; N] = std::array::from_fn(|i| ((i * 17 % 101) as f32 - 50.0) * 0.01);
            let mut im1: [f32; N] = std::array::from_fn(|i| ((i * 23 % 97) as f32 - 48.0) * 0.01);
            let mut re2 = re1;
            let mut im2 = im1;
            f.run_scalar(&mut re1, &mut im1, inverse);
            // SAFETY: checked `avx2_fma()` above.
            unsafe { f.run_avx2(&mut re2, &mut im2, inverse) };
            for i in 0..N {
                assert!(
                    (re1[i] - re2[i]).abs() < 1e-3 * re1[i].abs().max(1.0),
                    "inv={inverse} re[{i}]: {} vs {}",
                    re1[i],
                    re2[i]
                );
                assert!(
                    (im1[i] - im2[i]).abs() < 1e-3 * im1[i].abs().max(1.0),
                    "inv={inverse} im[{i}]: {} vs {}",
                    im1[i],
                    im2[i]
                );
            }
        }
    }

    #[test]
    fn mac_chunk32_pairs_matches_mac_chunk32() {
        let parts = 16usize;
        let head = 5usize;
        let h_active = vec![0usize, 2, 5, 7, 11, 15];
        let x_nonzero = vec![
            true, false, true, true, false, true, false, true, true, false, true, false, true,
            true, false, true,
        ];
        let x_chunk: Vec<f32> = (0..parts * CHUNK_PAIR)
            .map(|i| ((i * 19 % 89) as f32 - 44.0) * 0.05)
            .collect();
        let h_chunk: Vec<f32> = (0..h_active.len() * CHUNK_PAIR)
            .map(|i| ((i * 31 % 79) as f32 - 39.0) * 0.04)
            .collect();

        let mut yr1 = [0f32; CHUNK];
        let mut yi1 = [0f32; CHUNK];
        mac_chunk32(
            &mut yr1, &mut yi1, &x_chunk, &h_chunk, &h_active, &x_nonzero, head, parts,
        );

        let pairs: Vec<(u32, u32)> = h_active
            .iter()
            .enumerate()
            .filter_map(|(h_idx, &d)| {
                let x_idx = if head >= d {
                    head - d
                } else {
                    head + parts - d
                };
                x_nonzero[x_idx].then_some((x_idx as u32, h_idx as u32))
            })
            .collect();
        let mut yr2 = [0f32; CHUNK];
        let mut yi2 = [0f32; CHUNK];
        mac_chunk32_pairs(&mut yr2, &mut yi2, &x_chunk, &h_chunk, &pairs);

        for bin in 0..CHUNK {
            assert_eq!(yr1[bin].to_bits(), yr2[bin].to_bits(), "yr bin {bin}");
            assert_eq!(yi1[bin].to_bits(), yi2[bin].to_bits(), "yi bin {bin}");
        }
    }
}
