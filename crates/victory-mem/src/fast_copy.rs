//! Fast AVX2 and non-temporal (streaming) memory copy helpers.
//!
//! MSVC's `vcruntime140.dll` switches `memcpy` to ERMS `rep movsb` for copies
//! between ~8 KiB and ~1.5 MiB. On AMD Zen 3 (5600X) — and especially when
//! copying into write-combined (WC) Vulkan staging memory — `rep movsb` stalls
//! badly (uProf `3128`: `vcruntime140.dll!0x18001bc5b` was #1 overall hotspot at
//! `24,275` cycles / IPC `0.060`, with `vk-rel` hitting IPC `0.007–0.016`).
//!
//! - [`copy_fast_avx2`]: unrolled 4x32B AVX2 `vmovdqu` load/store for normal
//!   cached RAM destinations where the CPU may read `dst` again soon.
//! - [`copy_fast_wc_nt`]: 32B-aligned unrolled 4x32B AVX2 `vmovntdq`
//!   non-temporal stores + `_mm_sfence()` for write-combined / GPU staging
//!   destinations where the CPU will not read `dst` back.
//!
//! Controlled by `VICTORY_AVX2_MEMCPY` (default ON; `=0` / `off` / `false` /
//! `no` falls back to `std::ptr::copy_nonoverlapping`).

use std::sync::atomic::{AtomicU8, Ordering};

/// Copies smaller than this use `std::ptr::copy_nonoverlapping` directly
/// (they do not hit MSVC's `rep movsb` path, and avoid dispatch overhead).
pub const MIN_AVX2_BYTES: usize = 256;

/// 0 = uninitialized, 1 = disabled or no AVX2, 2 = enabled with AVX2.
static MODE: AtomicU8 = AtomicU8::new(0);

fn env_enabled() -> bool {
    !std::env::var("VICTORY_AVX2_MEMCPY").is_ok_and(|v| {
        let v = v.trim();
        ["0", "off", "false", "no"]
            .iter()
            .any(|o| v.eq_ignore_ascii_case(o))
    })
}

#[inline]
fn avx2_active() -> bool {
    match MODE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => {
            #[cfg(target_arch = "x86_64")]
            let on = env_enabled() && std::arch::is_x86_feature_detected!("avx2");
            #[cfg(not(target_arch = "x86_64"))]
            let on = false;
            MODE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

/// Fast non-overlapping copy into **normal cached RAM** using unrolled 4x32B
/// AVX2 `vmovdqu` loads/stores (bypassing MSVC ERMS `rep movsb`).
///
/// Falls back to `std::ptr::copy_nonoverlapping` for `len < MIN_AVX2_BYTES`,
/// non-x86_64, CPUs without AVX2, or `VICTORY_AVX2_MEMCPY=0`.
///
/// # Safety
/// Same contract as `std::ptr::copy_nonoverlapping`: `src` must be valid for
/// reads of `len` bytes, `dst` must be valid for writes of `len` bytes, and
/// the two regions must not overlap.
#[inline]
pub unsafe fn copy_fast_avx2(dst: *mut u8, src: *const u8, len: usize) {
    if len >= MIN_AVX2_BYTES && avx2_active() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: AVX2 was verified by `avx2_active()`, and the caller ensures
        // valid non-overlapping ranges of `len` bytes.
        unsafe {
            copy_avx2_cached(dst, src, len);
            return;
        }
    }
    // SAFETY: caller's contract.
    unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
}

/// Fast non-overlapping copy into **write-combined / GPU staging memory** using
/// 32-byte-aligned unrolled 4x32B AVX2 `vmovntdq` non-temporal stores followed
/// by `_mm_sfence()`.
///
/// Handles arbitrary `dst` alignment by copying the short misaligned head with
/// `copy_nonoverlapping`. Only use for WC / GPU-consumed destinations where
/// the CPU will not read `dst` back soon.
///
/// Falls back to `std::ptr::copy_nonoverlapping` for `len < MIN_AVX2_BYTES`,
/// non-x86_64, CPUs without AVX2, or `VICTORY_AVX2_MEMCPY=0`.
///
/// # Safety
/// Same contract as `std::ptr::copy_nonoverlapping`.
#[inline]
pub unsafe fn copy_fast_wc_nt(dst: *mut u8, src: *const u8, len: usize) {
    if len >= MIN_AVX2_BYTES && avx2_active() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: AVX2 was verified by `avx2_active()`, and the caller ensures
        // valid non-overlapping ranges of `len` bytes.
        unsafe {
            copy_avx2_nt(dst, src, len);
            return;
        }
    }
    // SAFETY: caller's contract.
    unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
}

/// Safe slice wrapper around [`copy_fast_avx2`].
#[inline]
pub fn copy_slice_avx2(dst: &mut [u8], src: &[u8]) {
    assert_eq!(
        dst.len(),
        src.len(),
        "copy_slice_avx2: length mismatch ({} != {})",
        dst.len(),
        src.len()
    );
    // SAFETY: distinct Rust references of equal length cannot overlap.
    unsafe { copy_fast_avx2(dst.as_mut_ptr(), src.as_ptr(), src.len()) };
}

/// Safe slice wrapper around [`copy_fast_wc_nt`].
#[inline]
pub fn copy_slice_wc_nt(dst: &mut [u8], src: &[u8]) {
    assert_eq!(
        dst.len(),
        src.len(),
        "copy_slice_wc_nt: length mismatch ({} != {})",
        dst.len(),
        src.len()
    );
    // SAFETY: distinct Rust references of equal length cannot overlap.
    unsafe { copy_fast_wc_nt(dst.as_mut_ptr(), src.as_ptr(), src.len()) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_avx2_cached(dst: *mut u8, src: *const u8, len: usize) {
    use std::arch::x86_64::{_mm256_loadu_si256, _mm256_storeu_si256};

    let mut i = 0usize;
    let body_128 = len & !127;
    while i < body_128 {
        // SAFETY: `i + 128 <= len`, valid non-overlapping ranges.
        unsafe {
            let s = src.add(i);
            let d = dst.add(i);
            let v0 = _mm256_loadu_si256(s.cast());
            let v1 = _mm256_loadu_si256(s.add(32).cast());
            let v2 = _mm256_loadu_si256(s.add(64).cast());
            let v3 = _mm256_loadu_si256(s.add(96).cast());
            _mm256_storeu_si256(d.cast(), v0);
            _mm256_storeu_si256(d.add(32).cast(), v1);
            _mm256_storeu_si256(d.add(64).cast(), v2);
            _mm256_storeu_si256(d.add(96).cast(), v3);
        }
        i += 128;
    }
    let body_32 = len & !31;
    while i < body_32 {
        // SAFETY: `i + 32 <= len`.
        unsafe {
            let v = _mm256_loadu_si256(src.add(i).cast());
            _mm256_storeu_si256(dst.add(i).cast(), v);
        }
        i += 32;
    }
    if i < len {
        // `len >= MIN_AVX2_BYTES >= 32`: copy the last 32 bytes (overlapping
        // the already-copied bytes cleanly because src and dst do not overlap
        // each other).
        // SAFETY: `len >= 32`, valid non-overlapping ranges.
        unsafe {
            let tail_off = len - 32;
            let v = _mm256_loadu_si256(src.add(tail_off).cast());
            _mm256_storeu_si256(dst.add(tail_off).cast(), v);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_avx2_nt(dst: *mut u8, src: *const u8, len: usize) {
    use std::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm_sfence, _mm256_loadu_si256, _mm256_stream_si256,
    };

    let head = ((32 - (dst as usize & 31)) & 31).min(len);
    if head > 0 {
        // SAFETY: `head <= len`, valid non-overlapping ranges.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, head) };
    }
    let mut s = unsafe { src.add(head) };
    let mut d = unsafe { dst.add(head) };
    let mut rem = len - head;

    while rem >= 128 {
        // SAFETY: `d` is 32-byte aligned and `rem >= 128`.
        unsafe {
            if rem >= 640 {
                _mm_prefetch::<_MM_HINT_T0>(s.add(512).cast());
                _mm_prefetch::<_MM_HINT_T0>(s.add(576).cast());
            }
            let v0 = _mm256_loadu_si256(s.cast());
            let v1 = _mm256_loadu_si256(s.add(32).cast());
            let v2 = _mm256_loadu_si256(s.add(64).cast());
            let v3 = _mm256_loadu_si256(s.add(96).cast());
            _mm256_stream_si256(d.cast(), v0);
            _mm256_stream_si256(d.add(32).cast(), v1);
            _mm256_stream_si256(d.add(64).cast(), v2);
            _mm256_stream_si256(d.add(96).cast(), v3);
            s = s.add(128);
            d = d.add(128);
        }
        rem -= 128;
    }
    while rem >= 32 {
        // SAFETY: `d` is 32-byte aligned and `rem >= 32`.
        unsafe {
            let v = _mm256_loadu_si256(s.cast());
            _mm256_stream_si256(d.cast(), v);
            s = s.add(32);
            d = d.add(32);
        }
        rem -= 32;
    }
    if rem > 0 {
        // SAFETY: `rem < 32` remaining valid non-overlapping bytes.
        unsafe { std::ptr::copy_nonoverlapping(s, d, rem) };
    }
    // Order all weakly-ordered NT stores before subsequent GPU/host reads.
    _mm_sfence();
}

#[cfg(test)]
mod tests {
    use super::*;

    const GUARD: u8 = 0xA5;

    fn make_pattern(len: usize) -> Vec<u8> {
        let mut x = 0x9e37_79b9_7f4a_7c15_u64;
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x & 0xff) as u8
            })
            .collect()
    }

    fn verify_copy(
        copy_fn: unsafe fn(*mut u8, *const u8, usize),
        len: usize,
        d_off: usize,
        s_off: usize,
    ) {
        let pat = make_pattern(len);
        // Pad with 64 bytes on both sides for alignment shifts and guard checks.
        let mut src_buf = vec![0x5Au8; len + 128];
        let mut dst_buf = vec![GUARD; len + 128];
        src_buf[64..64 + len].copy_from_slice(&pat);
        // Shift source start to align + s_off, dst start to align + d_off.
        let s_base = (src_buf.as_ptr() as usize + 63) & !63;
        let d_base = (dst_buf.as_ptr() as usize + 63) & !63;
        let s_idx = s_base - src_buf.as_ptr() as usize + s_off;
        let d_idx = d_base - dst_buf.as_ptr() as usize + d_off;
        if s_idx + len > src_buf.len() || d_idx + len > dst_buf.len() {
            return;
        }
        src_buf[s_idx..s_idx + len].copy_from_slice(&pat);

        // SAFETY: both slices are disjoint and inside their allocations.
        unsafe {
            copy_fn(
                dst_buf.as_mut_ptr().add(d_idx),
                src_buf.as_ptr().add(s_idx),
                len,
            );
        }

        assert_eq!(
            &dst_buf[d_idx..d_idx + len],
            &pat[..],
            "data mismatch for len={len} d_off={d_off} s_off={s_off}"
        );
        assert!(
            dst_buf[..d_idx].iter().all(|&b| b == GUARD),
            "leading guard overwritten for len={len} d_off={d_off} s_off={s_off}"
        );
        assert!(
            dst_buf[d_idx + len..].iter().all(|&b| b == GUARD),
            "trailing guard overwritten for len={len} d_off={d_off} s_off={s_off}"
        );
    }

    #[test]
    fn fast_copy_avx2_and_nt_exact_across_alignments_and_sizes() {
        let sizes = [
            0, 1, 7, 15, 16, 31, 32, 33, 63, 64, 127, 128, 255, 256, 257, 383, 384, 385, 511, 512,
            4095, 4096, 8192, 65536, 262_144,
        ];
        let offsets = [0, 1, 7, 15, 16, 31];
        for &len in &sizes {
            for &d_off in &offsets {
                for &s_off in &offsets {
                    verify_copy(copy_fast_avx2, len, d_off, s_off);
                    verify_copy(copy_fast_wc_nt, len, d_off, s_off);
                }
            }
        }
    }

    #[test]
    fn fast_copy_avx2_and_nt_large_sizes() {
        for &len in &[1_048_576usize, 1_572_864, 2_097_152] {
            for &off in &[0usize, 13, 31] {
                verify_copy(copy_fast_avx2, len, off, 0);
                verify_copy(copy_fast_wc_nt, len, off, 7);
            }
        }
    }

    #[test]
    fn fast_copy_slice_wrappers_match() {
        let src = make_pattern(65539);
        let mut dst1 = vec![0u8; src.len()];
        let mut dst2 = vec![0u8; src.len()];
        copy_slice_avx2(&mut dst1, &src);
        copy_slice_wc_nt(&mut dst2, &src);
        assert_eq!(dst1, src);
        assert_eq!(dst2, src);
    }
}
