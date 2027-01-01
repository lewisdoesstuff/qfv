//! uProf-guided in-place AVX2 loop patch for GTA 6 `0x04835cd9..0x04835d07`
//! (inside `0x048355b0`, pure AVX2 leaf, `1,787` ops in IBS #3265, **72.5%**
//! in the single loop `0x04835c5a..0x04835d01`).
//!
//! Retail runs:
//! - `vpslld ymm0, ymm0, 0x1f` + `vpsrad ymm0, ymm0, 0x1f` — completely DEAD
//!   because `vcmpltps` already produces `0xFFFFFFFF` / `0x00000000` masks!
//! - `vpor xmm1, xmm1, xmm0` + `vextracti128 xmm0, ymm0, 1` + `vpor xmm1, xmm0, xmm1`
//!   on EVERY iteration instead of accumulating `vpor ymm1, ymm1, ymm0` inside
//!   the loop and doing a single `vextracti128 + vpor` at exit (`ymm1` is
//!   zeroed by `vxorps xmm1, xmm1, xmm1` at `0x04835b85`, which zero-extends
//!   to all 256 bits).
//!
//! Fits completely **in-place** (36 B inside 46 B, zero trampoline overhead).

#[cfg(test)]
pub(crate) const LOOP_TOP_RVA: usize = 0x0483_5C5A;
pub(crate) const INIT_ZERO_RVA: usize = 0x0483_5B85;
pub(crate) const INIT_ZERO_BYTES: [u8; 4] = [0xC5, 0xF0, 0x57, 0xC9]; // vxorps xmm1, xmm1, xmm1

pub(crate) const PATCH_RVA: usize = 0x0483_5CD9;
pub(crate) const PATCH_ORIGINAL: [u8; 46] = [
    0xC5, 0xFD, 0x72, 0xF0, 0x1F, // vpslld ymm0, ymm0, 0x1f
    0xC5, 0xFD, 0x72, 0xE0, 0x1F, // vpsrad ymm0, ymm0, 0x1f
    0xC5, 0xFD, 0xDB, 0x84, 0x3C, 0x60, 0x03, 0x00, 0x00, // vpand ymm0, ymm0, [rsp+rdi+0x360]
    0x48, 0x83, 0xC7, 0x20, // add rdi, 0x20
    0xC5, 0xF1, 0xEB, 0xC8, // vpor xmm1, xmm1, xmm0
    0xC4, 0xE3, 0x7D, 0x39, 0xC0, 0x01, // vextracti128 xmm0, ymm0, 1
    0xC5, 0xF9, 0xEB, 0xC9, // vpor xmm1, xmm0, xmm1
    0x4C, 0x39, 0xCB, // cmp rbx, r9
    0x0F, 0x8C, 0x53, 0xFF, 0xFF, 0xFF, // jl 0x04835c5a
];

pub(crate) const PATCH_REPLACEMENT: [u8; 46] = [
    0xC5, 0xFD, 0xDB, 0x84, 0x3C, 0x60, 0x03, 0x00, 0x00, // vpand ymm0, ymm0, [rsp+rdi+0x360]
    0x48, 0x83, 0xC7, 0x20, // add rdi, 0x20
    0xC5, 0xF5, 0xEB, 0xC8, // vpor ymm1, ymm1, ymm0
    0x4C, 0x39, 0xCB, // cmp rbx, r9
    0x0F, 0x8C, 0x67, 0xFF, 0xFF, 0xFF, // jl 0x04835c5a
    0xC4, 0xE3, 0x7D, 0x39, 0xC8, 0x01, // vextracti128 xmm0, ymm1, 1
    0xC5, 0xF1, 0xEB, 0xC8, // vpor xmm1, xmm1, xmm0
    0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, // nop (8 B)
    0x66, 0x90, // nop (2 B)
];

/// Verifies local-site bytes and writes the in-place AVX2 loop patch.
///
/// # Safety
/// The retail image is mapped at `base` for `size` bytes and no title thread runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install(base: usize, size: usize) -> Result<(), &'static str> {
    // SAFETY: caller's promise.
    unsafe {
        super::patch::check_bytes(base, size, INIT_ZERO_RVA, &INIT_ZERO_BYTES)?;
        super::patch::write_in_place(base, size, PATCH_RVA, &PATCH_ORIGINAL, &PATCH_REPLACEMENT)?;
    }
    tracing::info!(
        "peng_cpu dead_shift_hoist: killed dead vpslld/vpsrad + hoisted vextracti128 at 0x04835cd9"
    );
    Ok(())
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn dead_shift_hoist_jl_target_is_exact() {
        // `jl rel32` starts at offset 20 and is 6 bytes long -> next IP = PATCH_RVA + 26.
        let disp = i32::from_le_bytes(PATCH_REPLACEMENT[22..26].try_into().unwrap());
        let target = (PATCH_RVA + 26) as i64 + disp as i64;
        assert_eq!(target as usize, LOOP_TOP_RVA);
    }

    #[test]
    fn dead_shift_hoist_accumulates_ymm_bit_exact() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        use std::arch::x86_64::*;

        // Compare original per-iteration fold vs hoisted exit fold across random masks.
        unsafe {
            let mut acc_ref = _mm_setzero_si128();
            let mut acc_got = _mm256_setzero_si256();
            for iter in 0u32..16 {
                let mut words = [0u32; 8];
                for lane in 0..8 {
                    let cmp_true = ((iter * 13 + lane as u32 * 7) % 3) == 0;
                    words[lane] = if cmp_true { 0xFFFF_FFFF } else { 0 };
                }
                let mask = _mm256_loadu_si256(words.as_ptr().cast());
                let payload = _mm256_setr_epi32(
                    (iter * 8) as i32,
                    (iter * 8 + 1) as i32,
                    (iter * 8 + 2) as i32,
                    (iter * 8 + 3) as i32,
                    (iter * 8 + 4) as i32,
                    (iter * 8 + 5) as i32,
                    (iter * 8 + 6) as i32,
                    (iter * 8 + 7) as i32,
                );

                // Original: vpslld/vpsrad 0x1f + vpand + per-iter fold into xmm1.
                let shifted = _mm256_srai_epi32(_mm256_slli_epi32(mask, 31), 31);
                let masked_ref = _mm256_and_si256(shifted, payload);
                acc_ref = _mm_or_si128(acc_ref, _mm256_castsi256_si128(masked_ref));
                acc_ref = _mm_or_si128(acc_ref, _mm256_extracti128_si256(masked_ref, 1));

                // Patched: no shifts + vpand + ymm OR inside loop.
                let masked_got = _mm256_and_si256(mask, payload);
                acc_got = _mm256_or_si256(acc_got, masked_got);
            }
            // Exit fold.
            let got_lo = _mm_or_si128(
                _mm256_castsi256_si128(acc_got),
                _mm256_extracti128_si256(acc_got, 1),
            );
            let mut r = [0u32; 4];
            let mut g = [0u32; 4];
            _mm_storeu_si128(r.as_mut_ptr().cast(), acc_ref);
            _mm_storeu_si128(g.as_mut_ptr().cast(), got_lo);
            assert_eq!(g, r);
        }
    }
}
