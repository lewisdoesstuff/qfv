//! Float operations with the exact results of the processor's scalar and
//! packed instructions the title's walk uses. Equal bits are the aim, so
//! each helper states the instruction it stands for; none is "close".

/// `minss a, b`: `a` when `a < b`, else `b` (so `b` when either is NaN).
#[inline(always)]
pub fn min(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

/// `maxss a, b`: `a` when `a > b`, else `b` (so `b` when either is NaN).
#[inline(always)]
pub fn max(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// `cmpltss a, b` then `andnps mask, v`: 0.0 when `a < b`, else `v`.
#[inline(always)]
pub fn zero_if_less(a: f32, b: f32, v: f32) -> f32 {
    if a < b { 0.0 } else { v }
}

/// `cvttss2si r64, x`: truncation; out of range or NaN is the integer
/// indefinite, `i64::MIN`.
#[inline(always)]
pub fn trunc_i64(x: f32) -> i64 {
    if x.is_nan() || x >= 9.223_372e18 || x < -9.223_372e18 {
        i64::MIN
    } else {
        x as i64
    }
}

/// `cvttsd2si r64, x`.
#[inline(always)]
#[allow(clippy::excessive_precision)]
pub fn trunc_i64_f64(x: f64) -> i64 {
    if x.is_nan() || x >= 9.223_372_036_854_775_8e18 || x < -9.223_372_036_854_775_8e18 {
        i64::MIN
    } else {
        x as i64
    }
}

/// `cvttss2si r32, x` / `cvttps2dq`: truncation; out of range or NaN is
/// `i32::MIN`.
#[inline(always)]
pub fn trunc_i32(x: f32) -> i32 {
    if x.is_nan() || x >= 2_147_483_648.0 || x < -2_147_483_648.0 {
        i32::MIN
    } else {
        x as i32
    }
}

/// `roundss/roundps` with mode 3 (toward zero), exceptions masked or not.
#[inline(always)]
pub fn round_toward_zero(x: f32) -> f32 {
    x.trunc()
}

/// `roundps` with mode 2 (toward positive infinity).
#[inline(always)]
pub fn round_up(x: f32) -> f32 {
    x.ceil()
}

/// `vfmadd231ss acc, a, b`: `a * b + acc`, one rounding.
#[inline(always)]
pub fn fma(a: f32, b: f32, acc: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "fma")]
        unsafe fn fmadd_ss(a: f32, b: f32, acc: f32) -> f32 {
            use core::arch::x86_64::{_mm_cvtss_f32, _mm_fmadd_ss, _mm_set_ss};
            _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(acc)))
        }
        // SAFETY: guarded at install time by `is_x86_feature_detected!("fma")`;
        // matches hardware `vfmadd213ps` NaN bits even when compiled without
        // `-Ctarget-cpu=x86-64-v3`.
        unsafe { fmadd_ss(a, b, acc) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        a.mul_add(b, acc)
    }
}

/// Lane-wise helpers over four floats.
pub mod v4 {
    use std::array::from_fn;

    pub type V4 = [f32; 4];

    #[inline(always)]
    pub fn splat(x: f32) -> V4 {
        [x; 4]
    }
    #[inline(always)]
    pub fn add(a: V4, b: V4) -> V4 {
        from_fn(|i| a[i] + b[i])
    }
    #[inline(always)]
    pub fn sub(a: V4, b: V4) -> V4 {
        from_fn(|i| a[i] - b[i])
    }
    #[inline(always)]
    pub fn mul(a: V4, b: V4) -> V4 {
        from_fn(|i| a[i] * b[i])
    }
    /// `a * b + acc` per lane, one rounding each.
    #[inline(always)]
    pub fn fma(a: V4, b: V4, acc: V4) -> V4 {
        from_fn(|i| a[i].mul_add(b[i], acc[i]))
    }
    /// `shufps dst=a, src=b, imm`: lanes 0-1 picked from `a`, 2-3 from `b`.
    #[inline(always)]
    pub fn shuf(a: V4, b: V4, imm: u8) -> V4 {
        let i = imm as usize;
        [a[i & 3], a[(i >> 2) & 3], b[(i >> 4) & 3], b[(i >> 6) & 3]]
    }
    /// `blendps a, b, imm`: lane `i` from `b` where bit `i` of `imm` is set.
    #[inline(always)]
    pub fn blend(a: V4, b: V4, imm: u8) -> V4 {
        from_fn(|i| if imm >> i & 1 != 0 { b[i] } else { a[i] })
    }
    /// `haddps a, a`.
    #[inline(always)]
    pub fn hadd(a: V4) -> V4 {
        [a[0] + a[1], a[2] + a[3], a[0] + a[1], a[2] + a[3]]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn min_and_max_answer_the_second_operand_for_nan() {
        assert_eq!(min(f32::NAN, 2.0), 2.0);
        assert!(min(2.0, f32::NAN).is_nan());
        assert_eq!(max(f32::NAN, 2.0), 2.0);
        assert!(max(2.0, f32::NAN).is_nan());
        assert_eq!(min(1.0, 2.0), 1.0);
        assert_eq!(max(1.0, 2.0), 2.0);
        // Equal operands (and the two zeros) answer the second one.
        assert!(min(0.0, -0.0).is_sign_negative());
        assert!(max(-0.0, 0.0).is_sign_positive());
    }

    #[test]
    fn truncations_answer_the_indefinite_out_of_range() {
        assert_eq!(trunc_i32(f32::NAN), i32::MIN);
        assert_eq!(trunc_i32(3.0e9), i32::MIN);
        assert_eq!(trunc_i32(-1.9), -1);
        assert_eq!(trunc_i64(1.0e19), i64::MIN);
        assert_eq!(trunc_i64(-7.5), -7);
        assert_eq!(trunc_i64_f64(f64::INFINITY), i64::MIN);
    }

    #[test]
    fn the_packed_helpers_pick_the_lanes_of_the_instruction() {
        let a = [0.0, 1.0, 2.0, 3.0];
        let b = [4.0, 5.0, 6.0, 7.0];
        assert_eq!(v4::shuf(a, b, 0x33), [3.0, 0.0, 7.0, 4.0]);
        assert_eq!(v4::shuf(a, a, 0xE1), [1.0, 0.0, 2.0, 3.0]);
        assert_eq!(v4::blend(a, b, 8), [0.0, 1.0, 2.0, 7.0]);
        assert_eq!(v4::hadd(a), [1.0, 5.0, 1.0, 5.0]);
    }
}
