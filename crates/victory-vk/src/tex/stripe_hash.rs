//! Content hashes of title texture bytes for the re-upload skip
//! (vk-reup-killer, 12-09).
//!
//! Run 1762 / WPR 1763: the submit thread's busiest function was
//! `prepare_upload_ring_hashed`'s hashing closure (381 samples), then the
//! copy of the same bytes into the ring (`memcpy`, 294). Every hashed
//! re-upload that missed read its bytes twice: once to hash, once to copy.
//!
//! This module hashes 64 KiB **stripes** (a subresource cut at its 64 KiB
//! virtual pages: the same cut as a class B source's pieces, so class A and
//! class B give the same digest for the same bytes) with an XXH3-shaped
//! accumulator that runs at memory speed (AVX2 when the CPU has it, a
//! scalar twin that computes the same value otherwise), and can **hash while
//! it copies** ([`copy_hash`]): one read of the title's bytes serves both
//! the staging copy and the digest.
//!
//! The digest only has to tell "the same bytes as the image's last upload"
//! from "other bytes" inside one process; it is never stored. It is not
//! cryptographic: an accidental 64-bit collision is the only way a changed
//! subresource could be skipped.

use victory_mem::{PAGE, Range};

/// Bytes a lane step consumes (4 lanes of 8 bytes).
const STRIPE: usize = 32;
/// Lane steps between scrambles of the accumulators.
const STEPS_PER_BLOCK: usize = 16;

const P32_1: u64 = 0x9E37_79B1;
const P32_2: u64 = 0x85EB_CA77;
const P32_3: u64 = 0xC2B2_AE3D;
const P64_1: u64 = 0x9E37_79B1_85EB_CA87;
const P64_2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const P64_3: u64 = 0x1656_67B1_9E37_79F9;
const P64_4: u64 = 0x85EB_CA77_C2B2_AE63;

const INIT: [u64; 4] = [P32_3, P64_1, P64_2, P64_3];

const fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

const fn keys<const N: usize>(seed: u64) -> [u64; N] {
    let mut out = [0u64; N];
    let mut i = 0;
    while i < N {
        out[i] = splitmix(seed.wrapping_add((i as u64).wrapping_mul(0x632B_E59B_D9B4_E019)));
        i += 1;
    }
    out
}

/// One key per lane per step of a block: a step's position in its block
/// changes what its bytes add (two blocks' steps swapped give another
/// digest).
const LANE_KEYS: [u64; STEPS_PER_BLOCK * 4] = keys(0x5EED_0001);
const SCRAMBLE_KEYS: [u64; 4] = keys(0x5EED_0002);
const TAIL_KEYS: [u64; 4] = keys(0x5EED_0003);
const FOLD_KEYS: [u64; 4] = keys(0x5EED_0004);

#[inline(always)]
fn fold(a: u64, b: u64) -> u64 {
    let p = u128::from(a) * u128::from(b);
    (p as u64) ^ ((p >> 64) as u64)
}

#[inline(always)]
fn finish(acc: [u64; 4], len: u64) -> u64 {
    let mut h = len.wrapping_mul(P64_1);
    h = h.wrapping_add(fold(acc[0] ^ FOLD_KEYS[0], acc[1] ^ FOLD_KEYS[1]));
    h = h.wrapping_add(fold(acc[2] ^ FOLD_KEYS[2], acc[3] ^ FOLD_KEYS[3]));
    h ^= h >> 37;
    h = h.wrapping_mul(P64_3);
    h ^= h >> 32;
    h
}

// ---- scalar ----

#[inline(always)]
fn step_scalar(acc: &mut [u64; 4], x: [u64; 4], key: &[u64]) {
    for j in 0..4 {
        let k = x[j] ^ key[j];
        acc[j] = acc[j]
            .wrapping_add((k & 0xFFFF_FFFF).wrapping_mul(k >> 32))
            .wrapping_add(x[j ^ 1]);
    }
}

#[inline(always)]
fn scramble_scalar(acc: &mut [u64; 4]) {
    for j in 0..4 {
        let a = acc[j] ^ (acc[j] >> 47) ^ SCRAMBLE_KEYS[j];
        acc[j] = a.wrapping_mul(P32_1);
    }
}

/// # Safety
/// `src` is readable for `len` bytes; `dst`, when not null, writable for
/// `len` bytes and not overlapping `src`.
unsafe fn run_scalar(src: *const u8, dst: *mut u8, len: usize) -> u64 {
    let mut acc = INIT;
    let steps = len / STRIPE;
    let load = |at: usize| -> [u64; 4] {
        let mut x = [0u64; 4];
        for (j, w) in x.iter_mut().enumerate() {
            // SAFETY: `at + 32 <= len` for every step read.
            *w = u64::from_le(unsafe { (src.add(at + j * 8) as *const u64).read_unaligned() });
        }
        x
    };
    for s in 0..steps {
        let at = s * STRIPE;
        let x = load(at);
        if !dst.is_null() {
            // SAFETY: the caller's contract; `at + 32 <= len`.
            unsafe { std::ptr::copy_nonoverlapping(src.add(at), dst.add(at), STRIPE) };
        }
        let b = s % STEPS_PER_BLOCK;
        step_scalar(&mut acc, x, &LANE_KEYS[b * 4..b * 4 + 4]);
        if b == STEPS_PER_BLOCK - 1 {
            scramble_scalar(&mut acc);
        }
    }
    // SAFETY: the caller's contract.
    unsafe { tail(src, dst, len, steps, &mut acc, step_scalar) };
    finish(acc, len as u64)
}

/// The bytes after the last whole step: copied as they are; hashed as the
/// last 32 bytes of the input (overlapping the last step), or zero-padded
/// when the input is shorter than one step.
///
/// # Safety
/// As [`run_scalar`].
#[inline(always)]
unsafe fn tail(
    src: *const u8,
    dst: *mut u8,
    len: usize,
    steps: usize,
    acc: &mut [u64; 4],
    step: fn(&mut [u64; 4], [u64; 4], &[u64]),
) {
    let done = steps * STRIPE;
    if done == len {
        return;
    }
    if !dst.is_null() {
        // SAFETY: the caller's contract; `done < len`.
        unsafe { std::ptr::copy_nonoverlapping(src.add(done), dst.add(done), len - done) };
    }
    let mut last = [0u8; STRIPE];
    if len >= STRIPE {
        // SAFETY: `len - 32 .. len` is inside the source.
        unsafe { std::ptr::copy_nonoverlapping(src.add(len - STRIPE), last.as_mut_ptr(), STRIPE) };
    } else {
        // SAFETY: `0 .. len` is the source.
        unsafe { std::ptr::copy_nonoverlapping(src, last.as_mut_ptr(), len) };
    }
    let mut x = [0u64; 4];
    for (j, w) in x.iter_mut().enumerate() {
        *w = u64::from_le_bytes(last[j * 8..j * 8 + 8].try_into().unwrap_or([0; 8]));
    }
    step(acc, x, &TAIL_KEYS);
}

// ---- AVX2 ----

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    /// # Safety
    /// The CPU has AVX2; as [`run_scalar`] for the pointers.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn run(src: *const u8, dst: *mut u8, len: usize) -> u64 {
        // SAFETY (whole body): loads and stores stay inside `0..len` of the
        // caller's ranges; AVX2 is present (the caller's contract).
        unsafe {
            let steps = len / STRIPE;
            let mut acc = _mm256_loadu_si256(INIT.as_ptr() as *const __m256i);
            let skey = _mm256_loadu_si256(SCRAMBLE_KEYS.as_ptr() as *const __m256i);
            let prime = _mm256_set1_epi64x(P32_1 as i64);
            let copy = !dst.is_null();
            let mut s = 0;
            while s < steps {
                let block = (steps - s).min(STEPS_PER_BLOCK);
                for b in 0..block {
                    let at = (s + b) * STRIPE;
                    let x = _mm256_loadu_si256(src.add(at) as *const __m256i);
                    if copy {
                        _mm256_storeu_si256(dst.add(at) as *mut __m256i, x);
                    }
                    let key = _mm256_loadu_si256(LANE_KEYS.as_ptr().add(b * 4) as *const __m256i);
                    let k = _mm256_xor_si256(x, key);
                    let prod = _mm256_mul_epu32(k, _mm256_srli_epi64::<32>(k));
                    let swapped = _mm256_shuffle_epi32::<0b01_00_11_10>(x);
                    acc = _mm256_add_epi64(acc, _mm256_add_epi64(prod, swapped));
                }
                if block == STEPS_PER_BLOCK {
                    let a = _mm256_xor_si256(acc, _mm256_srli_epi64::<47>(acc));
                    let a = _mm256_xor_si256(a, skey);
                    let lo = _mm256_mul_epu32(a, prime);
                    let hi = _mm256_mul_epu32(_mm256_srli_epi64::<32>(a), prime);
                    acc = _mm256_add_epi64(lo, _mm256_slli_epi64::<32>(hi));
                }
                s += block;
            }
            let mut out = [0u64; 4];
            _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, acc);
            tail(src, dst, len, steps, &mut out, step_scalar);
            finish(out, len as u64)
        }
    }
}

#[inline]
fn have_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// # Safety
/// As [`run_scalar`].
#[inline]
unsafe fn run(src: *const u8, dst: *mut u8, len: usize) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if have_avx2() {
        // SAFETY: AVX2 checked; the caller's contract for the pointers.
        return unsafe { avx2::run(src, dst, len) };
    }
    // SAFETY: the caller's contract.
    unsafe { run_scalar(src, dst, len) }
}

/// The hash of `bytes` (one stripe).
#[inline]
pub fn hash(bytes: &[u8]) -> u64 {
    // SAFETY: the slice; no copy.
    unsafe { run(bytes.as_ptr(), std::ptr::null_mut(), bytes.len()) }
}

/// Copies `len` bytes from `src` to `dst` and returns [`hash`] of them,
/// reading the source once. `dst` may be write-combined memory (the
/// staging ring in VRAM): it is only written, never read.
///
/// # Safety
/// `src` readable and `dst` writable for `len` bytes; they do not overlap;
/// nothing else writes `dst` meanwhile.
#[inline]
pub unsafe fn copy_hash(dst: *mut u8, src: *const u8, len: usize) -> u64 {
    if len == 0 {
        return hash(&[]);
    }
    // SAFETY: the caller's contract; `dst` is not null for `len > 0`.
    unsafe { run(src, dst, len) }
}

/// The scalar path on its own (tests: it must agree with the AVX2 one).
#[doc(hidden)]
pub fn hash_scalar(bytes: &[u8]) -> u64 {
    // SAFETY: the slice; no copy.
    unsafe { run_scalar(bytes.as_ptr(), std::ptr::null_mut(), bytes.len()) }
}

/// A subresource's digest from its stripes' hashes, in address order.
#[inline]
pub fn combine(len: u64, stripes: impl IntoIterator<Item = u64>) -> u64 {
    let mut acc = 0x9E37_79B9_7F4A_7C15u64 ^ len.wrapping_mul(P64_4);
    let mut n = 0u64;
    for h in stripes {
        acc = (acc ^ h).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        acc ^= acc >> 31;
        n += 1;
    }
    (acc ^ n.wrapping_mul(P32_2)).wrapping_mul(P64_2) ^ (acc >> 29)
}

/// `range` cut at its 64 KiB virtual pages: `(start, len)` of each stripe,
/// ascending. The same cut as a class B source's pieces.
pub fn stripes(range: Range) -> impl Iterator<Item = (u64, usize)> {
    let mut at = range.start;
    std::iter::from_fn(move || {
        if at >= range.end {
            return None;
        }
        let page_end = (at & !(PAGE - 1)).saturating_add(PAGE);
        let end = page_end.min(range.end);
        let out = (at, (end - at) as usize);
        at = end;
        Some(out)
    })
}

/// Stripe `i` of `range` ([`stripes`]) without walking them: `(start, len)`.
pub fn stripe_at(range: Range, i: usize) -> (u64, usize) {
    let start = if i == 0 {
        range.start
    } else {
        (range.start & !(PAGE - 1)) + i as u64 * PAGE
    };
    let end = ((start & !(PAGE - 1)) + PAGE).min(range.end);
    (start, (end - start) as usize)
}

/// How many stripes [`stripes`] gives for `range`.
pub fn stripe_count(range: Range) -> usize {
    if range.end <= range.start {
        return 0;
    }
    let first = range.start / PAGE;
    let last = (range.end - 1) / PAGE;
    (last - first + 1) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(n: usize, seed: u64) -> Vec<u8> {
        let mut x = seed;
        (0..n)
            .map(|_| {
                x = splitmix(x);
                x as u8
            })
            .collect()
    }

    #[test]
    fn vk_cpu_stripe_hash_scalar_and_simd_agree_at_every_length_and_offset() {
        let data = bytes(4096 + 64, 7);
        for off in [0usize, 1, 3, 8, 31] {
            for len in (0..1200).chain([2047, 2048, 2049, 4096]) {
                let s = &data[off..off + len];
                assert_eq!(hash(s), hash_scalar(s), "len {len} off {off}");
            }
        }
    }

    #[test]
    fn vk_cpu_copy_hash_copies_exactly_and_hashes_as_hash() {
        let data = bytes(70_000, 11);
        for (off, len) in [
            (0, 0),
            (0, 5),
            (1, 31),
            (3, 32),
            (5, 33),
            (7, 1000),
            (0, 65_536),
            (9, 69_000),
        ] {
            let src = &data[off..off + len];
            let mut dst = vec![0xAAu8; len + 16];
            // SAFETY: `dst` holds `len + 16` bytes; different allocations.
            let h = unsafe { copy_hash(dst.as_mut_ptr().add(3), src.as_ptr(), len) };
            assert_eq!(h, hash(src), "len {len}");
            assert_eq!(&dst[3..3 + len], src, "copied bytes, len {len}");
            assert!(dst[..3].iter().all(|&b| b == 0xAA), "nothing before");
            assert!(dst[3 + len..].iter().all(|&b| b == 0xAA), "nothing after");
        }
    }

    #[test]
    fn vk_cpu_stripe_hash_sees_every_single_bit_flip() {
        for len in [1usize, 31, 32, 33, 512, 513, 4096, 65_536] {
            let base = bytes(len, len as u64);
            let h0 = hash(&base);
            // Every byte for short inputs; a spread of bytes for long ones.
            let positions: Vec<usize> = if len <= 4096 {
                (0..len).collect()
            } else {
                (0..len).step_by(97).chain([len - 1]).collect()
            };
            for p in positions {
                for bit in [0u8, 3, 7] {
                    let mut v = base.clone();
                    v[p] ^= 1 << bit;
                    assert_ne!(hash(&v), h0, "len {len} byte {p} bit {bit}");
                    assert_eq!(hash_scalar(&v), hash(&v));
                }
            }
        }
    }

    #[test]
    fn vk_cpu_stripe_hash_sees_moved_bytes_and_lengths() {
        let base = bytes(4096, 3);
        let h0 = hash(&base);
        // Two 32-byte steps swapped: inside a block, across blocks.
        for (a, b) in [(0usize, 1usize), (0, 16), (3, 40), (5, 127)] {
            let mut v = base.clone();
            let (x, y) = (a * 32, b * 32);
            for i in 0..32 {
                v.swap(x + i, y + i);
            }
            assert_ne!(hash(&v), h0, "steps {a} and {b} swapped");
        }
        // Two 8-byte words of one step swapped.
        let mut v = base.clone();
        for i in 0..8 {
            v.swap(i, 8 + i);
        }
        assert_ne!(hash(&v), h0);
        // Zeros of different lengths.
        let zeros: Vec<u64> = (0..200).map(|n| hash(&vec![0u8; n])).collect();
        let mut sorted = zeros.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), zeros.len(), "every length of zeros differs");
    }

    #[test]
    fn vk_cpu_stripe_hash_has_no_collisions_over_many_random_stripes() {
        let mut seen = std::collections::HashSet::new();
        for i in 0..20_000u64 {
            assert!(seen.insert(hash(&bytes(256, i))), "collision at {i}");
        }
    }

    #[test]
    fn vk_cpu_stripes_cut_at_pages_like_class_b_pieces() {
        let r = Range {
            start: 3 * PAGE + 100,
            end: 6 * PAGE + 5,
        };
        let v: Vec<_> = stripes(r).collect();
        assert_eq!(
            v,
            vec![
                (3 * PAGE + 100, (PAGE - 100) as usize),
                (4 * PAGE, PAGE as usize),
                (5 * PAGE, PAGE as usize),
                (6 * PAGE, 5),
            ]
        );
        assert_eq!(stripe_count(r), 4);
        for (i, s) in v.iter().enumerate() {
            assert_eq!(stripe_at(r, i), *s);
        }
        let one = Range {
            start: PAGE,
            end: 2 * PAGE,
        };
        assert_eq!(
            stripes(one).collect::<Vec<_>>(),
            vec![(PAGE, PAGE as usize)]
        );
        assert_eq!(stripe_count(one), 1);
        let empty = Range { start: 5, end: 5 };
        assert_eq!(stripes(empty).count(), 0);
        assert_eq!(stripe_count(empty), 0);
    }

    #[test]
    fn vk_cpu_combine_depends_on_order_and_count() {
        let a = combine(100, [1, 2, 3]);
        assert_ne!(a, combine(100, [2, 1, 3]));
        assert_ne!(a, combine(100, [1, 2]));
        assert_ne!(a, combine(101, [1, 2, 3]));
        assert_eq!(a, combine(100, vec![1, 2, 3]));
    }
}
