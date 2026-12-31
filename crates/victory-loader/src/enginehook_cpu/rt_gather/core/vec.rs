//! The processor's own packed instructions, one function each, for the
//! stretches of the walk whose bits depend on them (packed positions, the
//! approximate reciprocal). Named after the instruction they are.
//!
//! The walk is the title's, and the title's code is x86-64 with AVX2, FMA,
//! F16C, and SSE4.1. `rt_gather::install` verifies those features at runtime
//! before redirecting the walk; on `-Ctarget-cpu=x86-64-v3` builds these
//! `#[target_feature]` helpers inline to single instructions.

use core::arch::x86_64::*;

use crate::enginehook_cpu::rt_gather::core::sse::v4::V4;

#[target_feature(enable = "fma")]
unsafe fn fmadd_ps(a: __m128, b: __m128, c: __m128) -> __m128 {
    _mm_fmadd_ps(a, b, c)
}

#[target_feature(enable = "fma")]
unsafe fn fnmadd_ps(a: __m128, b: __m128, c: __m128) -> __m128 {
    _mm_fnmadd_ps(a, b, c)
}

#[target_feature(enable = "sse4.1")]
unsafe fn round_trunc_ps(a: __m128) -> __m128 {
    _mm_round_ps::<3>(a)
}

#[target_feature(enable = "sse4.1")]
unsafe fn blend_ps<const IMM: i32>(a: __m128, b: __m128) -> __m128 {
    _mm_blend_ps::<IMM>(a, b)
}

#[target_feature(enable = "sse4.1")]
unsafe fn insert_ps_30(a: __m128, b: __m128) -> __m128 {
    _mm_insert_ps::<0x30>(a, b)
}

#[target_feature(enable = "f16c")]
unsafe fn cvtps_ph_trunc(x: f32) -> u16 {
    _mm_extract_epi16::<0>(_mm_cvtps_ph::<3>(_mm_set_ss(x))) as u16
}

#[target_feature(enable = "f16c")]
unsafe fn cvtph_ps_ss(h: u16) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(h))))
}

/// Four floats in a register; the same bits read as integers where the
/// title does.
#[derive(Clone, Copy)]
pub struct X(pub __m128);

impl X {
    #[inline(always)]
    pub fn from(v: V4) -> Self {
        // SAFETY: plain load of 16 bytes from a local array.
        Self(unsafe { _mm_loadu_ps(v.as_ptr()) })
    }
    #[inline(always)]
    pub fn from_bytes(b: [u8; 16]) -> Self {
        // SAFETY: plain load of 16 bytes from a local array.
        Self(unsafe { _mm_castsi128_ps(_mm_loadu_si128(b.as_ptr().cast())) })
    }
    #[inline(always)]
    pub fn splat(x: f32) -> Self {
        // SAFETY: register-only instruction available at this processor level.
        Self(unsafe { _mm_set1_ps(x) })
    }
    #[inline(always)]
    pub fn zero() -> Self {
        Self::splat(0.0)
    }
    #[inline(always)]
    pub fn get(self) -> V4 {
        let mut v = [0.0; 4];
        // SAFETY: plain store of 16 bytes into a local array.
        unsafe { _mm_storeu_ps(v.as_mut_ptr(), self.0) };
        v
    }
    #[inline(always)]
    pub fn bytes(self) -> [u8; 16] {
        let mut v = [0u8; 16];
        // SAFETY: plain store of 16 bytes into a local array.
        unsafe { _mm_storeu_si128(v.as_mut_ptr().cast(), _mm_castps_si128(self.0)) };
        v
    }
}

macro_rules! reg {
    ($($(#[$doc:meta])* fn $name:ident($($arg:ident),*) = $body:expr;)*) => {$(
        $(#[$doc])*
        #[inline(always)]
        pub fn $name($($arg: X),*) -> X {
            // SAFETY: register-only instructions of this processor level.
            X(unsafe { $body })
        }
    )*};
}

reg! {
    fn add(a, b) = _mm_add_ps(a.0, b.0);
    fn sub(a, b) = _mm_sub_ps(a.0, b.0);
    fn mul(a, b) = _mm_mul_ps(a.0, b.0);
    /// `a * b + c`, one rounding.
    fn fmadd(a, b, c) = fmadd_ps(a.0, b.0, c.0);
    /// `-(a * b) + c`, one rounding.
    fn fnmadd(a, b, c) = fnmadd_ps(a.0, b.0, c.0);
    /// `maxps a, b`: `b` where either is NaN.
    fn max(a, b) = _mm_max_ps(a.0, b.0);
    /// `andps` with the mask that clears the sign.
    fn abs(a) = _mm_and_ps(a.0, _mm_castsi128_ps(_mm_set1_epi32(0x7FFF_FFFF)));
    /// `rcpps`: the processor's approximate reciprocal.
    fn rcp(a) = _mm_rcp_ps(a.0);
    /// `roundps` mode 3: toward zero.
    fn trunc(a) = round_trunc_ps(a.0);
    /// `psubw`: the eight 16-bit lanes subtracted.
    fn sub_words(a, b) = _mm_castsi128_ps(_mm_sub_epi16(_mm_castps_si128(a.0), _mm_castps_si128(b.0)));
    /// `punpckhwd a, a; psrad 16; cvtdq2ps; shufpd 3`: the four upper
    /// 16-bit lanes as signed numbers, the upper two of them in all lanes.
    fn upper_words(a) = {
        let i = _mm_castps_si128(a.0);
        let f = _mm_cvtepi32_ps(_mm_srai_epi32::<16>(_mm_unpackhi_epi16(i, i)));
        _mm_castpd_ps(_mm_shuffle_pd::<3>(_mm_castps_pd(f), _mm_castps_pd(f)))
    };
    /// `cvttps2dq; packssdw x, x`: truncated, then saturated to 16 bits.
    fn trunc_words(a) = {
        let i = _mm_cvttps_epi32(a.0);
        _mm_castsi128_ps(_mm_packs_epi32(i, i))
    };
}

/// `blendps a, b, imm`: lane `i` from `b` where bit `i` of `IMM` is set.
#[inline(always)]
pub fn blend<const IMM: i32>(a: X, b: X) -> X {
    // SAFETY: guarded at install time by `is_x86_feature_detected!("sse4.1")`.
    X(unsafe { blend_ps::<IMM>(a.0, b.0) })
}

/// `shufps a, b, imm`.
#[inline(always)]
pub fn shuf<const IMM: i32>(a: X, b: X) -> X {
    // SAFETY: register-only instruction of this processor level.
    X(unsafe { _mm_shuffle_ps::<IMM>(a.0, b.0) })
}

/// `insertps a, b, 30h`: lane 3 of `a` becomes lane 0 of `b`.
#[inline(always)]
pub fn lane3_from_lane0(a: X, b: X) -> X {
    // SAFETY: guarded at install time by `is_x86_feature_detected!("sse4.1")`.
    X(unsafe { insert_ps_30(a.0, b.0) })
}

/// `cvtps2ph` with mode 3 (toward zero), the first lane.
#[inline(always)]
pub fn half(x: f32) -> u16 {
    // SAFETY: guarded at install time by `is_x86_feature_detected!("f16c")`.
    unsafe { cvtps_ph_trunc(x) }
}

/// `cvtph2ps`, the first lane: a half float made single.
#[inline(always)]
pub fn unhalf(h: u16) -> f32 {
    // SAFETY: guarded at install time by `is_x86_feature_detected!("f16c")`.
    unsafe { cvtph_ps_ss(h) }
}

/// `rsqrtss`: the processor's approximate reciprocal square root.
#[inline(always)]
pub fn rsqrt(x: f32) -> f32 {
    // SAFETY: register-only instructions of this processor level.
    unsafe { _mm_cvtss_f32(_mm_rsqrt_ss(_mm_set_ss(x))) }
}

/// `sqrtss`.
#[inline(always)]
pub fn sqrt(x: f32) -> f32 {
    x.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_upper_words_are_signed_and_repeated() {
        let mut b = [0u8; 16];
        b[8..10].copy_from_slice(&3i16.to_le_bytes());
        b[10..12].copy_from_slice(&(-4i16).to_le_bytes());
        b[12..14].copy_from_slice(&5i16.to_le_bytes());
        b[14..16].copy_from_slice(&(-6i16).to_le_bytes());
        assert_eq!(upper_words(X::from_bytes(b)).get(), [5.0, -6.0, 5.0, -6.0]);
    }

    #[test]
    fn truncated_words_saturate() {
        let w = trunc_words(X::from([2.9, -70000.0, 40000.0, -1.5])).bytes();
        let word = |i: usize| i16::from_le_bytes([w[2 * i], w[2 * i + 1]]);
        assert_eq!(
            [word(0), word(1), word(2), word(3)],
            [2, i16::MIN, i16::MAX, -1]
        );
        assert_eq!([word(4), word(5)], [2, i16::MIN]);
    }

    #[test]
    fn shuffles_and_blends_pick_the_instructions_lanes() {
        let a = X::from([0.0, 1.0, 2.0, 3.0]);
        let b = X::from([4.0, 5.0, 6.0, 7.0]);
        assert_eq!(shuf::<0x33>(a, b).get(), [3.0, 0.0, 7.0, 4.0]);
        assert_eq!(shuf::<0x8F>(a, b).get(), [3.0, 3.0, 4.0, 6.0]);
        assert_eq!(blend::<3>(a, b).get(), [4.0, 5.0, 2.0, 3.0]);
        assert_eq!(lane3_from_lane0(a, b).get(), [0.0, 1.0, 2.0, 4.0]);
    }
}
