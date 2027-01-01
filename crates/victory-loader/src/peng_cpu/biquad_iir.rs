//! uProf-guided pipelined 2-lane SIMD replacement for GTA 6
//! `0x04dccdd0..0x04dccec4` (244 B scalar 2-stage cascaded biquad IIR leaf,
//! `2,715` ops / `0.25%` proc in IBS #3255, `L1M=0.1%, L2M=0.0%, T2R=71.1`).
//!
//! Retail executes 256 samples of two identical Direct-Form II Transposed
//! biquad stages serially in scalar `ss` FMA instructions. Because stage 2
//! consumes stage 1's output, pipelining stage 1 one sample ahead runs both
//! stages simultaneously in 2-lane `xmm` FMA instructions with **bit-exact**
//! parity and exact state writeback.

use std::arch::x86_64::*;

/// Start RVA of retail `biquad_iir`.
pub(crate) const FN_START: usize = 0x04DC_CDD0;
/// End RVA (exclusive) of retail `biquad_iir` (244 bytes).
pub(crate) const FN_END: usize = 0x04DC_CEC4;
/// Exact BLAKE3 digest of retail `1.0.2.1` `0x04dccdd0..0x04dccec4`.
pub(crate) const FN_BLAKE3: &str =
    "0369840ea8019bf0f6b5eb9bc6389af45a1293b717417d70b6939134b1f4ae67";
/// First 5 entry bytes verified before patching.
pub(crate) const FN_ENTRY: [u8; 5] = [0x48, 0x83, 0xEC, 0x68, 0xC5];

/// Fixed block length (`cmp edx, 0x100`).
pub(crate) const BLOCK_LEN: usize = 256;

/// Pipelined 2-lane AVX/FMA cascaded biquad filter (bit-exact with scalar DF2T).
///
/// # Safety
/// `buf` must point to 256 writable `f32` samples and `state` to 4 writable `f32`s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn biquad_iir_simd(
    buf: *mut f32,
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    state: *mut [f32; 4],
) {
    // SAFETY: caller guarantees valid `buf[0..256]` and `state[0..4]`.
    unsafe {
        let st = *state;
        let vb0 = _mm_set1_ps(b0);
        let vb1 = _mm_set1_ps(b1);
        let vb2 = _mm_set1_ps(b2);
        let va1 = _mm_set1_ps(a1);
        let va2 = _mm_set1_ps(a2);

        // Prologue: advance stage 1 on sample 0.
        let x0 = *buf;
        let mut prev_y1 = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(x0), vb0, _mm_set_ss(st[0])));
        let s1_p = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(x0), vb1, _mm_set_ss(st[1])));
        let s0_0 = _mm_cvtss_f32(_mm_fnmadd_ss(_mm_set_ss(prev_y1), va1, _mm_set_ss(s1_p)));
        let s1_0 = _mm_cvtss_f32(_mm_fmsub_ss(
            _mm_set_ss(b2),
            _mm_set_ss(x0),
            _mm_mul_ss(_mm_set_ss(prev_y1), va2),
        ));

        // Pack lanes: lane 0 = stage 1 state, lane 1 = stage 2 state.
        let mut sa = _mm_set_ps(0.0, 0.0, st[2], s0_0);
        let mut sb = _mm_set_ps(0.0, 0.0, st[3], s1_0);

        // Main loop: run stage 1(buf[i]) and stage 2(prev_y1) in parallel!
        for i in 1..BLOCK_LEN {
            let x = *buf.add(i);
            let u = _mm_set_ps(0.0, 0.0, prev_y1, x);
            let y = _mm_fmadd_ps(u, vb0, sa);
            let t = _mm_fmadd_ps(u, vb1, sb);
            let y_a2 = _mm_mul_ps(y, va2);
            sa = _mm_fnmadd_ps(y, va1, t);
            sb = _mm_fmsub_ps(vb2, u, y_a2);

            // Store stage 2 output for sample i - 1; feed stage 1 output to next iter.
            let y2_prev = _mm_cvtss_f32(_mm_shuffle_ps(y, y, 0x01));
            *buf.add(i - 1) = y2_prev;
            prev_y1 = _mm_cvtss_f32(y);
        }

        // Epilogue: finish stage 2 on sample 255.
        let mut out_sa = [0.0f32; 4];
        let mut out_sb = [0.0f32; 4];
        _mm_storeu_ps(out_sa.as_mut_ptr(), sa);
        _mm_storeu_ps(out_sb.as_mut_ptr(), sb);

        let y2_last = _mm_cvtss_f32(_mm_fmadd_ss(
            _mm_set_ss(prev_y1),
            vb0,
            _mm_set_ss(out_sa[1]),
        ));
        let s3_p = _mm_cvtss_f32(_mm_fmadd_ss(
            _mm_set_ss(prev_y1),
            vb1,
            _mm_set_ss(out_sb[1]),
        ));
        let s2_last = _mm_cvtss_f32(_mm_fnmadd_ss(_mm_set_ss(y2_last), va1, _mm_set_ss(s3_p)));
        let s3_last = _mm_cvtss_f32(_mm_fmsub_ss(
            _mm_set_ss(b2),
            _mm_set_ss(prev_y1),
            _mm_mul_ss(_mm_set_ss(y2_last), va2),
        ));
        *buf.add(BLOCK_LEN - 1) = y2_last;
        *state = [out_sa[0], out_sb[0], s2_last, s3_last];
    }
}

/// Win64 ABI entry point installed at `0x04dccdd0`.
#[cfg(all(windows, target_arch = "x86_64"))]
unsafe extern "system" fn biquad_iir_hook(
    buf: *mut f32,
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    state: *mut [f32; 4],
) {
    // SAFETY: CPU feature checked at install time; caller matches retail ABI.
    unsafe { biquad_iir_simd(buf, b0, b1, b2, a1, a2, state) }
}

/// Verifies retail `1.0.2.1` BLAKE3 digest + entry bytes and redirects
/// `0x04dccdd0` to `biquad_iir_hook`.
///
/// # Safety
/// The retail image is mapped at `base` for `size` bytes and no title thread runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install(
    base: usize,
    size: usize,
    arena: &mut super::patch::Arena,
) -> Result<(), &'static str> {
    if !std::arch::is_x86_feature_detected!("avx2") || !std::arch::is_x86_feature_detected!("fma") {
        return Err("AVX2+FMA not available");
    }
    // SAFETY: caller's promise.
    unsafe {
        super::patch::check_blake3(base, size, FN_START, FN_END, FN_BLAKE3)?;
        super::patch::replace_entry(
            base,
            size,
            arena,
            FN_START,
            &FN_ENTRY,
            biquad_iir_hook as *const () as usize,
        )?;
    }
    tracing::info!("peng_cpu biquad_iir: replaced 0x04dccdd0 with 2-lane pipelined FMA");
    Ok(())
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::*;

    /// Exact scalar reference matching retail `0x04dcce30..0x04dcce84`.
    fn ref_biquad_iir(
        buf: &mut [f32; BLOCK_LEN],
        b0: f32,
        b1: f32,
        b2: f32,
        a1: f32,
        a2: f32,
        state: &mut [f32; 4],
    ) {
        let mut s0 = state[0];
        let mut s1 = state[1];
        let mut s2 = state[2];
        let mut s3 = state[3];
        for x in buf.iter_mut() {
            let inp = *x;
            let y1 = inp.mul_add(b0, s0);
            let s1p = inp.mul_add(b1, s1);
            let y2 = y1.mul_add(b0, s2);
            let s3p = y1.mul_add(b1, s3);
            s0 = (-y1).mul_add(a1, s1p);
            s1 = b2.mul_add(inp, -(y1 * a2));
            s2 = (-y2).mul_add(a1, s3p);
            s3 = b2.mul_add(y1, -(y2 * a2));
            *x = y2;
        }
        *state = [s0, s1, s2, s3];
    }

    #[test]
    fn biquad_iir_bit_exact_across_filters_and_blocks() {
        if !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("fma")
        {
            return;
        }
        let filters: &[(f32, f32, f32, f32, f32)] = &[
            // Lowpass
            (0.06745527, 0.13491055, 0.06745527, -1.1429805, 0.4128016),
            // Highpass
            (0.8005924, -1.6011848, 0.8005924, -1.5610181, 0.6413515),
            // Notch
            (0.95, -1.5, 0.95, -1.5, 0.9),
            // Zero coeffs
            (0.0, 0.0, 0.0, 0.0, 0.0),
        ];
        for &(b0, b1, b2, a1, a2) in filters {
            let mut st_ref = [0.1f32, -0.2, 0.05, -0.03];
            let mut st_got = st_ref;
            for block in 0..3 {
                let mut ref_buf = [0.0f32; BLOCK_LEN];
                for (i, s) in ref_buf.iter_mut().enumerate() {
                    *s = if block == 0 && i == 0 {
                        1.0
                    } else {
                        ((i as f32 + block as f32 * 256.0) * 0.07).sin() * 0.5
                    };
                }
                let mut got_buf = ref_buf;
                ref_biquad_iir(&mut ref_buf, b0, b1, b2, a1, a2, &mut st_ref);
                // SAFETY: valid fixed-size buffers.
                unsafe {
                    biquad_iir_simd(got_buf.as_mut_ptr(), b0, b1, b2, a1, a2, &mut st_got);
                }
                for i in 0..BLOCK_LEN {
                    assert_eq!(
                        got_buf[i].to_bits(),
                        ref_buf[i].to_bits(),
                        "sample mismatch block={block} i={i}: got={} want={}",
                        got_buf[i],
                        ref_buf[i]
                    );
                }
                for k in 0..4 {
                    assert_eq!(
                        st_got[k].to_bits(),
                        st_ref[k].to_bits(),
                        "state mismatch block={block} k={k}: got={} want={}",
                        st_got[k],
                        st_ref[k]
                    );
                }
            }
        }
    }
}
