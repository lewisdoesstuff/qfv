//! Byte kernels over title memory and host copies: where two buffers first
//! and last differ, the runs where they differ, the merge of shader writes
//! into title memory, whether a buffer is all zero, and the hash that tells
//! whether a texture's memory changed.
//!
//! Each kernel has a scalar version (the loops these replace, kept as they
//! were) and an AVX2 version picked at run time (`is_x86_feature_detected`;
//! this PC's Zen 3 has AVX2 but not AVX-512). `VICTORY_SIMD=0` keeps the
//! scalar ones and blake3 for textures, as before. Both give the same
//! results: the tests compare them over unaligned starts, tails and page
//! boundaries.
//!
//! Measured on the 5600X (`cargo test --release -p victory-gpu -- --ignored
//! --nocapture bytes_bench`): with data in the cache the AVX2 compares run
//! 2-3.4x the scalar ones, but over buffers in memory (the usual case for
//! host copies) both run at memory speed, ~11-12 GB/s. The hash is the
//! clear win: XXH3-128 at ~17 GB/s against blake3's ~4 GB/s, and the
//! texture refresh hashes ~20 MB a frame.

use std::sync::atomic::{AtomicU8, Ordering};

/// 0 not decided yet, 1 scalar, 2 AVX2.
static LEVEL: AtomicU8 = AtomicU8::new(0);

/// Whether the AVX2 kernels run: the CPU has AVX2 and `VICTORY_SIMD` is
/// not `0`.
#[inline]
pub(crate) fn avx2() -> bool {
    match LEVEL.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = detect();
            LEVEL.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

#[cold]
fn detect() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::env::var_os("VICTORY_SIMD").is_none_or(|v| v != "0")
            && std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// The merge of what shaders wrote: where `new` (the card's bytes) differs
/// from `old` (what the copy held before the submission) the byte is the
/// card's, else title memory's. `title` takes the result, and so does
/// `new`. Whether `title` changed. The three are of one length.
///
/// Unused since the fork's 8dd30ab merge: the copy-back's main path now
/// keeps the title's byte where the title and the card both changed it
/// (`shadow::back_piece`, PalmVIDev e0b70476), which this merge does not.
#[allow(dead_code)]
pub(crate) fn merge_keep_new(title: &mut [u8], new: &mut [u8], old: &[u8]) -> bool {
    let n = title.len();
    assert!(new.len() == n && old.len() == n);
    // One pointer reads and writes `new`.
    let new = new.as_mut_ptr();
    // SAFETY: three slices of `n` bytes, `title` apart from the others;
    // each byte of `new` is read before it is written.
    unsafe { merge(title.as_mut_ptr(), new, old.as_ptr(), new, n, false) }
}

/// `keep` takes the card's bytes (`keep_new`) or the merged ones.
///
/// # Safety
/// `title`, `new`, `old` and `keep` are valid for `n` bytes; `title` is
/// apart from the others, and `keep` is `new`, `old` or apart from all.
unsafe fn merge(
    title: *mut u8,
    new: *const u8,
    old: *const u8,
    keep: *mut u8,
    n: usize,
    keep_new: bool,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if avx2() {
        // SAFETY: the CPU has AVX2; the caller's promises.
        return unsafe {
            if keep_new {
                x86::merge::<true>(title, new, old, keep, n)
            } else {
                x86::merge::<false>(title, new, old, keep, n)
            }
        };
    }
    // SAFETY: the caller's promises.
    unsafe { scalar::merge(title, new, old, keep, n, keep_new) }
}

/// The loops the AVX2 kernels replace, as they were.
pub(crate) mod scalar {

    /// Without a branch, so the loop runs many bytes at a time.
    ///
    /// # Safety
    /// As [`super::merge`].
    pub(crate) unsafe fn merge(
        title: *mut u8,
        new: *const u8,
        old: *const u8,
        keep: *mut u8,
        n: usize,
        keep_new: bool,
    ) -> bool {
        let mut differs = 0u8;
        for i in 0..n {
            // SAFETY: `i < n`; each byte is read before it is written.
            unsafe {
                let (t, g, o) = (*title.add(i), *new.add(i), *old.add(i));
                let wrote = if g != o { 0xffu8 } else { 0 };
                let merged = (t & !wrote) | (g & wrote);
                differs |= merged ^ t;
                *title.add(i) = merged;
                *keep.add(i) = if keep_new { g } else { merged };
            }
        }
        differs != 0
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    /// # Safety
    /// As [`super::merge`], and the CPU has AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn merge<const KEEP_NEW: bool>(
        title: *mut u8,
        new: *const u8,
        old: *const u8,
        keep: *mut u8,
        n: usize,
    ) -> bool {
        let mut acc = _mm256_setzero_si256();
        let mut i = 0;
        // SAFETY: every access is inside the `n` bytes of each; each byte
        // is read before it is written.
        unsafe {
            while i + 32 <= n {
                let t = _mm256_loadu_si256(title.add(i).cast());
                let g = _mm256_loadu_si256(new.add(i).cast());
                let o = _mm256_loadu_si256(old.add(i).cast());
                // Where the card's byte is what it was, the title's stays.
                let merged = _mm256_blendv_epi8(g, t, _mm256_cmpeq_epi8(g, o));
                acc = _mm256_or_si256(acc, _mm256_xor_si256(merged, t));
                _mm256_storeu_si256(title.add(i).cast(), merged);
                _mm256_storeu_si256(keep.add(i).cast(), if KEEP_NEW { g } else { merged });
                i += 32;
            }
            let tail = super::scalar::merge(
                title.add(i),
                new.add(i),
                old.add(i),
                keep.add(i),
                n - i,
                KEEP_NEW,
            );
            _mm256_testz_si256(acc, acc) == 0 || tail
        }
    }
}

#[cfg(test)]
mod tests;
