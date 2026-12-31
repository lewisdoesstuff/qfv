//! The numbers of a strand's tests, sixteen strands at a time.
//!
//! A strand's distance, its sizes and, for an entity whose strands fade,
//! the product its fade test compares are chains of divisions and a
//! square root. One strand at a time, a test that goes the unexpected
//! way waits for its whole chain; here the chains of sixteen strands run
//! side by side before any test is made.
//!
//! Three forms of the same arithmetic, lane by lane the same operations
//! in the same order with the same fused forms: [`plain`], one strand at
//! a time, the reference of the tests; `half`, eight lanes in 256-bit
//! registers (AVX2 and FMA); `wide`, sixteen lanes in 512-bit registers
//! (AVX-512F). The form is chosen once, by what the processor has.

use std::sync::OnceLock;

use crate::enginehook_cpu::rt_gather::core::sse;
use crate::enginehook_cpu::rt_gather::core::strands::root;
use crate::enginehook_cpu::rt_gather::core::tail::EDGE;

/// Strands in a batch.
pub const N: usize = 16;

/// What the batch's strands hold, and what is made of it.
#[repr(C, align(64))]
#[derive(Clone, Debug, PartialEq)]
pub struct Batch {
    /// A strand's place (its rows' fourth numbers).
    pub x: [f32; N],
    pub y: [f32; N],
    pub z: [f32; N],
    /// Its two sizes as its record holds them (the divisors).
    pub s0: [f32; N],
    pub s1: [f32; N],
    /// Its height, for the fade; 0 without one.
    pub height: [f32; N],
    /// The square of its distance from the camera.
    pub d2: [f32; N],
    /// The larger of its two sizes, and that times the entity's width.
    pub widest: [f32; N],
    pub size: [f32; N],
    /// The product the fade test compares with 1; made only when the
    /// entity's strands fade.
    pub fade: [f32; N],
}

impl Default for Batch {
    fn default() -> Self {
        Self {
            x: [0.0; N],
            y: [0.0; N],
            z: [0.0; N],
            s0: [1.0; N],
            s1: [1.0; N],
            height: [0.0; N],
            d2: [0.0; N],
            widest: [0.0; N],
            size: [0.0; N],
            fade: [0.0; N],
        }
    }
}

/// What is the same for all strands of an entity.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Same {
    pub camera: [f32; 3],
    /// The entity's width.
    pub width: f32,
    /// The entity's strands fade: `fade` is made.
    pub fades: bool,
    /// The head's numbers of the fade.
    pub v338: f32,
    pub v570: f32,
    pub v4f4: f32,
    pub x14: f32,
    pub v574: f32,
    /// The entity's fade: its near edge, the inverse of its span, and
    /// its third and fourth numbers.
    pub near: f32,
    pub inverse: f32,
    pub fade2: f32,
    pub fade3: f32,
}

/// One form of the arithmetic.
pub type Form = fn(&Same, &mut Batch);

/// One strand at a time: the walk's own operations, the reference.
pub fn plain(c: &Same, b: &mut Batch) {
    for i in 0..N {
        let sq = |camera: f32, place: f32| {
            let d = camera - place;
            d * d
        };
        let d2 =
            (sq(c.camera[0], b.x[i]) + sq(c.camera[1], b.y[i])) + (sq(c.camera[2], b.z[i]) + 0.0);
        let widest = sse::max(1.0 / b.s0[i], 1.0 / b.s1[i]);
        let size = widest * c.width;
        (b.d2[i], b.widest[i], b.size[i]) = (d2, widest, size);
        if c.fades {
            let wide = if size < c.v338 {
                c.v338
            } else {
                sse::min(c.v570, size)
            };
            let q = root(d2) / sse::fma(c.v4f4, c.x14 * wide, c.v574);
            let a = sse::fma(c.near - q, c.inverse, 1.0);
            let a = sse::zero_if_less(a, 0.0, sse::min(1.0, a));
            let top = b.height[i] * c.fade3;
            let from = sse::min(top - c.fade2, top + EDGE);
            let f = (q - from) / (top - from);
            let f = sse::zero_if_less(f, 0.0, sse::min(1.0, f));
            b.fade[i] = f * a;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use core::arch::x86_64::*;

    use super::{Batch, EDGE, N, Same};

    /// The body of a form: `$w` lanes a step in registers of type `$v`.
    /// `$lt_zero(a, b, v)`: 0 where `a < b`, else `v`. `$lt_pick(a, b,
    /// x, y)`: `x` where `a < b`, else `y`. `$le_keep(a, b, v)`: `v`
    /// where `a <= b`, else 0. All ordered: false for a NaN.
    macro_rules! form {
        ($c:ident, $b:ident, $w:expr, $set1:ident, $load:ident, $store:ident, $add:ident, $sub:ident, $mul:ident, $div:ident,
         $max:ident, $min:ident, $fmadd:ident, $rsqrt:ident, $lt_zero:ident, $lt_pick:ident, $le_keep:ident) => {{
            let (one, zero) = ($set1(1.0), $set1(0.0));
            let mut i = 0;
            while i < N {
                // SAFETY: `i + $w <= N`: whole lanes of the batch's rows.
                unsafe {
                    let sq = |camera: f32, place: &[f32; N]| {
                        let d = $sub($set1(camera), $load(place.as_ptr().add(i)));
                        $mul(d, d)
                    };
                    let d2 = $add(
                        $add(sq($c.camera[0], &$b.x), sq($c.camera[1], &$b.y)),
                        $add(sq($c.camera[2], &$b.z), zero),
                    );
                    let widest = $max(
                        $div(one, $load($b.s0.as_ptr().add(i))),
                        $div(one, $load($b.s1.as_ptr().add(i))),
                    );
                    let size = $mul(widest, $set1($c.width));
                    $store($b.d2.as_mut_ptr().add(i), d2);
                    $store($b.widest.as_mut_ptr().add(i), widest);
                    $store($b.size.as_mut_ptr().add(i), size);
                    if $c.fades {
                        let v338 = $set1($c.v338);
                        let wide = $lt_pick(size, v338, v338, $min($set1($c.v570), size));
                        // The root: the estimate of the reciprocal root,
                        // refined once, times the number; 0 below the
                        // smallest normal number.
                        let y = $rsqrt(d2);
                        let refined =
                            $fmadd($fmadd($mul($mul(y, y), d2), $set1(-0.5), $set1(0.5)), y, y);
                        let root = $le_keep($set1(f32::MIN_POSITIVE), d2, $mul(refined, d2));
                        let q = $div(
                            root,
                            $fmadd($set1($c.v4f4), $mul($set1($c.x14), wide), $set1($c.v574)),
                        );
                        let a = $fmadd($sub($set1($c.near), q), $set1($c.inverse), one);
                        let a = $lt_zero(a, zero, $min(one, a));
                        let top = $mul($load($b.height.as_ptr().add(i)), $set1($c.fade3));
                        let from = $min($sub(top, $set1($c.fade2)), $add(top, $set1(EDGE)));
                        let f = $div($sub(q, from), $sub(top, from));
                        let f = $lt_zero(f, zero, $min(one, f));
                        $store($b.fade.as_mut_ptr().add(i), $mul(f, a));
                    }
                }
                i += $w;
            }
        }};
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn lt_zero_8(a: __m256, b: __m256, v: __m256) -> __m256 {
        _mm256_andnot_ps(_mm256_cmp_ps::<_CMP_LT_OS>(a, b), v)
    }
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn lt_pick_8(a: __m256, b: __m256, x: __m256, y: __m256) -> __m256 {
        _mm256_blendv_ps(y, x, _mm256_cmp_ps::<_CMP_LT_OS>(a, b))
    }
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn le_keep_8(a: __m256, b: __m256, v: __m256) -> __m256 {
        _mm256_and_ps(_mm256_cmp_ps::<_CMP_LE_OS>(a, b), v)
    }

    /// Eight lanes a step.
    ///
    /// # Safety
    /// The processor has AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn half(c: &Same, b: &mut Batch) {
        form!(
            c,
            b,
            8,
            _mm256_set1_ps,
            _mm256_loadu_ps,
            _mm256_storeu_ps,
            _mm256_add_ps,
            _mm256_sub_ps,
            _mm256_mul_ps,
            _mm256_div_ps,
            _mm256_max_ps,
            _mm256_min_ps,
            _mm256_fmadd_ps,
            _mm256_rsqrt_ps,
            lt_zero_8,
            lt_pick_8,
            le_keep_8
        )
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl")]
    fn lt_zero_16(a: __m512, b: __m512, v: __m512) -> __m512 {
        _mm512_mask_blend_ps(
            _mm512_cmp_ps_mask::<_CMP_LT_OS>(a, b),
            v,
            _mm512_setzero_ps(),
        )
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512vl")]
    fn lt_pick_16(a: __m512, b: __m512, x: __m512, y: __m512) -> __m512 {
        _mm512_mask_blend_ps(_mm512_cmp_ps_mask::<_CMP_LT_OS>(a, b), y, x)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512vl")]
    fn le_keep_16(a: __m512, b: __m512, v: __m512) -> __m512 {
        _mm512_maskz_mov_ps(_mm512_cmp_ps_mask::<_CMP_LE_OS>(a, b), v)
    }
    /// The estimate of the reciprocal root as the 128- and 256-bit
    /// instruction makes it, half by half: the 512-bit instruction is
    /// another estimate, with other bits.
    #[inline]
    #[target_feature(enable = "avx512f,avx512vl")]
    fn rsqrt_16(v: __m512) -> __m512 {
        let low = _mm256_rsqrt_ps(_mm512_castps512_ps256(v));
        let high = _mm256_rsqrt_ps(_mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(
            _mm512_castps_pd(v),
        )));
        _mm512_castpd_ps(_mm512_insertf64x4::<1>(
            _mm512_castps_pd(_mm512_castps256_ps512(low)),
            _mm256_castps_pd(high),
        ))
    }

    /// Zeroes what only AVX-512 has: registers 16 to 31 and the mask
    /// registers, so that a thread which ran this has no more state for
    /// the system to save at a switch than before.
    #[inline]
    #[target_feature(enable = "avx512f,avx512vl")]
    fn rest() {
        // SAFETY: registers only, all declared as written.
        unsafe {
            core::arch::asm!(
                "vpxord xmm16, xmm16, xmm16", "vpxord xmm17, xmm17, xmm17", "vpxord xmm18, xmm18, xmm18", "vpxord xmm19, xmm19, xmm19",
                "vpxord xmm20, xmm20, xmm20", "vpxord xmm21, xmm21, xmm21", "vpxord xmm22, xmm22, xmm22", "vpxord xmm23, xmm23, xmm23",
                "vpxord xmm24, xmm24, xmm24", "vpxord xmm25, xmm25, xmm25", "vpxord xmm26, xmm26, xmm26", "vpxord xmm27, xmm27, xmm27",
                "vpxord xmm28, xmm28, xmm28", "vpxord xmm29, xmm29, xmm29", "vpxord xmm30, xmm30, xmm30", "vpxord xmm31, xmm31, xmm31",
                "kxorw k0, k0, k0", "kxorw k1, k1, k1", "kxorw k2, k2, k2", "kxorw k3, k3, k3",
                "kxorw k4, k4, k4", "kxorw k5, k5, k5", "kxorw k6, k6, k6", "kxorw k7, k7, k7",
                out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _, out("zmm20") _, out("zmm21") _, out("zmm22") _, out("zmm23") _,
                out("zmm24") _, out("zmm25") _, out("zmm26") _, out("zmm27") _, out("zmm28") _, out("zmm29") _, out("zmm30") _, out("zmm31") _,
                out("k0") _, out("k1") _, out("k2") _, out("k3") _, out("k4") _, out("k5") _, out("k6") _, out("k7") _,
                options(nomem, nostack, preserves_flags),
            );
        }
    }

    /// Sixteen lanes a step.
    ///
    /// # Safety
    /// The processor has AVX-512F and VL.
    #[target_feature(enable = "avx512f,avx512vl")]
    pub unsafe fn wide(c: &Same, b: &mut Batch) {
        form!(
            c,
            b,
            16,
            _mm512_set1_ps,
            _mm512_loadu_ps,
            _mm512_storeu_ps,
            _mm512_add_ps,
            _mm512_sub_ps,
            _mm512_mul_ps,
            _mm512_div_ps,
            _mm512_max_ps,
            _mm512_min_ps,
            _mm512_fmadd_ps,
            rsqrt_16,
            lt_zero_16,
            lt_pick_16,
            le_keep_16
        );
        rest();
    }
}

/// Eight lanes a step, on a processor that has AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
fn half(c: &Same, b: &mut Batch) {
    // SAFETY: handed out by `forms` only where the processor has both.
    unsafe { x86::half(c, b) }
}

/// Sixteen lanes a step, on a processor that has AVX-512F and VL.
#[cfg(target_arch = "x86_64")]
fn wide(c: &Same, b: &mut Batch) {
    // SAFETY: handed out by `forms` only where the processor has both.
    unsafe { x86::wide(c, b) }
}

/// The forms this processor can run, the widest first, with their names.
pub fn forms() -> Vec<(&'static str, Form)> {
    let mut all: Vec<(&'static str, Form)> = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vl")
        {
            all.push(("avx512", wide));
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            all.push(("avx2-fma", half));
        }
    }
    all.push(("plain", plain));
    all
}

/// The form of this process: the widest the processor can run, chosen at
/// the first call and kept.
pub fn form() -> (&'static str, Form) {
    static CHOSEN: OnceLock<(&'static str, Form)> = OnceLock::new();
    *CHOSEN.get_or_init(|| forms()[0])
}

/// Whether this processor runs one of the forms in lanes: the plain one is
/// the tests' reference, never a walk's.
pub fn fits() -> bool {
    forms().len() > 1
}

#[cfg(test)]
#[path = "tests/lanes.rs"]
mod tests;
