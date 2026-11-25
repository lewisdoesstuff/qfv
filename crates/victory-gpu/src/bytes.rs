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

/// Where `a` and `b` first differ (over the shorter length).
pub(crate) fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    if avx2() {
        // SAFETY: the CPU has AVX2.
        return unsafe { x86::first_difference(a, b) };
    }
    scalar::first_difference(a, b)
}

/// Where `a` and `b` last differ (over the shorter length).
pub(crate) fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    if avx2() {
        // SAFETY: the CPU has AVX2.
        return unsafe { x86::last_difference(a, b) };
    }
    scalar::last_difference(a, b)
}

/// The runs of bytes where `now` differs from `was` (over the shorter
/// length), as (offset, bytes) in order: every differing byte is in a run
/// and no equal byte is.
pub(crate) fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if avx2() {
        // SAFETY: the CPU has AVX2.
        return unsafe { x86::changed_runs(now, was) };
    }
    scalar::changed_runs(now, was)
}

/// Whether every byte of `bytes` is zero.
pub(crate) fn all_zero(bytes: &[u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if avx2() {
        // SAFETY: the CPU has AVX2.
        return unsafe { x86::all_zero(bytes) };
    }
    bytes.iter().all(|&b| b == 0)
}

/// Whether texture memory is hashed with XXH3-128 (`VICTORY_SIMD` not `0`)
/// and not blake3.
fn fast_hash() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SIMD").is_none_or(|v| v != "0"))
}

/// A hash of `bytes` that tells whether they changed since the last look:
/// XXH3-128, or with `VICTORY_SIMD=0` the first 16 bytes of blake3 (as
/// before). Not for anything an adversary picks: title memory is not.
pub(crate) fn content_hash(bytes: &[u8]) -> u128 {
    if fast_hash() {
        twox_hash::XxHash3_128::oneshot(bytes)
    } else {
        let full = blake3::hash(bytes);
        let mut first = [0u8; 16];
        first.copy_from_slice(&full.as_bytes()[..16]);
        u128::from_le_bytes(first)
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

/// As [`merge_keep_new`], but the reference (`old`) takes the result and
/// the card's bytes (`new`) stay as they are.
pub(crate) fn merge_keep_old(title: &mut [u8], new: &[u8], old: &mut [u8]) -> bool {
    let n = title.len();
    assert!(new.len() == n && old.len() == n);
    let old = old.as_mut_ptr();
    // SAFETY: as in `merge_keep_new`.
    unsafe { merge(title.as_mut_ptr(), new.as_ptr(), old, old, n, false) }
}

/// As [`merge_keep_old`], but the reference (`old`) takes the card's bytes
/// (`new`), not the result: what the card held when last looked at.
pub(crate) fn merge_take_new(title: &mut [u8], new: &[u8], old: &mut [u8]) -> bool {
    let n = title.len();
    assert!(new.len() == n && old.len() == n);
    let old = old.as_mut_ptr();
    // SAFETY: as in `merge_keep_new`.
    unsafe { merge(title.as_mut_ptr(), new.as_ptr(), old, old, n, true) }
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
    /// Where `a` and `b` first differ, compared eight bytes at a time.
    pub(crate) fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
        let whole = a.len().min(b.len()) / 8 * 8;
        let from = a[..whole]
            .as_chunks::<8>()
            .0
            .iter()
            .zip(b[..whole].chunks_exact(8))
            .position(|(x, y)| x != y)
            .map_or(whole, |word| word * 8);
        a[from..]
            .iter()
            .zip(&b[from..])
            .position(|(x, y)| x != y)
            .map(|i| from + i)
    }

    /// Where `a` and `b` last differ.
    pub(crate) fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
        let whole = a.len().min(b.len()) / 8 * 8;
        if let Some(i) = a[whole..]
            .iter()
            .zip(&b[whole..])
            .rposition(|(x, y)| x != y)
        {
            return Some(whole + i);
        }
        let word = a[..whole]
            .as_chunks::<8>()
            .0
            .iter()
            .zip(b[..whole].chunks_exact(8))
            .rposition(|(x, y)| x != y)?
            * 8;
        a[word..word + 8]
            .iter()
            .zip(&b[word..word + 8])
            .rposition(|(x, y)| x != y)
            .map(|i| word + i)
    }

    pub(crate) fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
        let n = now.len().min(was.len());
        let mut runs = Vec::new();
        let mut i = 0;
        while i < n {
            // Equal bytes, eight at a time while they last.
            while i + 8 <= n && now[i..i + 8] == was[i..i + 8] {
                i += 8;
            }
            while i < n && now[i] == was[i] {
                i += 1;
            }
            if i >= n {
                break;
            }
            let first = i;
            while i < n && now[i] != was[i] {
                i += 1;
            }
            runs.push((first, i - first));
        }
        runs
    }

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

    /// 32 bits, one per byte of the 32 at `a` and `b`: set where they differ.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn differ(a: *const u8, b: *const u8) -> u32 {
        // SAFETY: the caller's 32 bytes at each.
        unsafe {
            let x = _mm256_loadu_si256(a.cast());
            let y = _mm256_loadu_si256(b.cast());
            !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(x, y)) as u32)
        }
    }

    /// Whether the 128 bytes at `a` and `b` are equal.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn same128(a: *const u8, b: *const u8) -> bool {
        // SAFETY: the caller's 128 bytes at each.
        unsafe {
            let x = |k: usize| {
                _mm256_xor_si256(
                    _mm256_loadu_si256(a.add(k).cast()),
                    _mm256_loadu_si256(b.add(k).cast()),
                )
            };
            let any = _mm256_or_si256(_mm256_or_si256(x(0), x(32)), _mm256_or_si256(x(64), x(96)));
            _mm256_testz_si256(any, any) != 0
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
        let n = a.len().min(b.len());
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut i = 0;
        // SAFETY: every load is inside the first `n` bytes of both.
        unsafe {
            while i + 128 <= n && same128(pa.add(i), pb.add(i)) {
                i += 128;
            }
            while i + 32 <= n {
                let m = differ(pa.add(i), pb.add(i));
                if m != 0 {
                    return Some(i + m.trailing_zeros() as usize);
                }
                i += 32;
            }
        }
        (i..n).find(|&k| a[k] != b[k])
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
        let n = a.len().min(b.len());
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut end = n;
        // SAFETY: every load is inside the first `n` bytes of both.
        unsafe {
            while end >= 128 && same128(pa.add(end - 128), pb.add(end - 128)) {
                end -= 128;
            }
            while end >= 32 {
                let m = differ(pa.add(end - 32), pb.add(end - 32));
                if m != 0 {
                    return Some(end - 32 + 31 - m.leading_zeros() as usize);
                }
                end -= 32;
            }
        }
        (0..end).rev().find(|&k| a[k] != b[k])
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
        let n = now.len().min(was.len());
        let (pa, pb) = (now.as_ptr(), was.as_ptr());
        let mut runs = Vec::new();
        // The start of the run being walked, if in one.
        let mut open: Option<usize> = None;
        let mut i = 0;
        // SAFETY: every load is inside the first `n` bytes of both.
        unsafe {
            while i + 32 <= n {
                if open.is_none() {
                    // Equal bytes, 128 at a time while they last.
                    while i + 128 <= n && same128(pa.add(i), pb.add(i)) {
                        i += 128;
                    }
                    if i + 32 > n {
                        break;
                    }
                }
                let m = differ(pa.add(i), pb.add(i));
                let before = u32::from(open.is_some());
                // Bit k is set where byte k starts a run (differs, and the
                // byte before does not) or ends one (equal, and the byte
                // before differs).
                let edges = m ^ ((m << 1) | before);
                let mut e = edges;
                while e != 0 {
                    let k = i + e.trailing_zeros() as usize;
                    e &= e - 1;
                    match open.take() {
                        None => open = Some(k),
                        Some(s) => runs.push((s, k - s)),
                    }
                }
                i += 32;
            }
        }
        for k in i..n {
            match (now[k] != was[k], open) {
                (true, None) => open = Some(k),
                (false, Some(s)) => {
                    runs.push((s, k - s));
                    open = None;
                }
                _ => {}
            }
        }
        if let Some(s) = open {
            runs.push((s, n - s));
        }
        runs
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn all_zero(bytes: &[u8]) -> bool {
        let n = bytes.len();
        let p = bytes.as_ptr();
        let mut i = 0;
        // SAFETY: every load is inside `bytes`.
        unsafe {
            while i + 128 <= n {
                let x = |k: usize| _mm256_loadu_si256(p.add(i + k).cast());
                let any =
                    _mm256_or_si256(_mm256_or_si256(x(0), x(32)), _mm256_or_si256(x(64), x(96)));
                if _mm256_testz_si256(any, any) == 0 {
                    return false;
                }
                i += 128;
            }
            while i + 32 <= n {
                let x = _mm256_loadu_si256(p.add(i).cast());
                if _mm256_testz_si256(x, x) == 0 {
                    return false;
                }
                i += 32;
            }
        }
        bytes[i..].iter().all(|&b| b == 0)
    }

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
