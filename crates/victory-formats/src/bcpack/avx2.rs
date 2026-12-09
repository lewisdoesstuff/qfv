//! The lane schedule ([`super::lanes`]) with AVX2: all 16 lanes of a round
//! in two vectors of 8, byte for byte the reference's result.
//!
//! The scalar fast path ([`super::scalar_lanes`]) runs about 75 instructions
//! a lane step, and its rounds end in loops whose trip counts depend on the
//! data (which lanes step, get a byte, deliver), so the processor cannot run
//! ahead into the next round. Here a round has no branch that depends on
//! the data except the rare ones (a fragment header or end, the last block):
//!
//! - The payload step (take the latched byte below 2^24, count it, decide
//!   whether the lane needs another) is a few vector selects.
//! - The symbol: a lane's model only changes at a fragment header, so each
//!   lane keeps its model's bucket starts, frequencies and 32-bit
//!   reciprocals as columns ([`Columns`], [`Cols`]); the bucket is the last
//!   whose start is at or below the slot, found by 8 compares and selects
//!   across all lanes at once (no table lookup per symbol). The quotient
//!   inside the bucket is the reference's exact reciprocal multiply; a
//!   frequency of 1 (reciprocal 2^32) is stored as 2^32 - 1 and corrected by
//!   one step (remainder at or above the frequency: one more).
//! - The byte hand-out: a lane's rank among the lanes that want a byte is a
//!   popcount of the lower set bits; the first `min(8, left in the input)`
//!   ranks get the next bytes, each its rank's byte (one permute).
//! - Delivered symbols are blended into `records` (16 or 32 bytes at once).

use super::{BUCKETS, Error, LOW, MODELS, ROUND_BYTES, Tables};
use std::arch::x86_64::*;

/// One model's buckets as the vector decoder holds them: first slot,
/// frequency and reciprocal per bucket. Bucket 0 (symbol 0, slots 1 ..
/// f[0] - 1) starts at 1 with frequency f[0] - 1 and reciprocal 0;
/// unused buckets start at 65536, past every slot. Reciprocals are
/// ceil(2^32 / f), and 2^32 - 1 for f = 1.
#[derive(Clone, Copy)]
pub(super) struct Columns {
    s: [u32; BUCKETS],
    f: [u32; BUCKETS],
    r: [u32; BUCKETS],
}

pub(super) fn columns(
    freq: &[[u32; BUCKETS]; MODELS],
    start: &[[u32; BUCKETS + 1]; MODELS],
    recip: &[[u64; BUCKETS]; MODELS],
) -> Box<[Columns; MODELS]> {
    let models: Vec<Columns> = (0..MODELS)
        .map(|m| {
            let mut c = Columns {
                s: [1 << 16; BUCKETS],
                f: [0; BUCKETS],
                r: [0; BUCKETS],
            };
            c.s[0] = 1;
            c.f[0] = freq[m][0].wrapping_sub(1);
            for k in 1..BUCKETS {
                if start[m][k] >= 1 << 16 {
                    continue;
                }
                c.s[k] = start[m][k];
                c.f[k] = freq[m][k];
                // ceil(2^32 / f) <= 2^31 for f >= 2.
                c.r[k] = if freq[m][k] == 1 {
                    u32::MAX
                } else {
                    recip[m][k] as u32
                };
            }
            c
        })
        .collect();
    match models.into_boxed_slice().try_into() {
        Ok(c) => c,
        Err(_) => unreachable!("one entry per model"),
    }
}

/// Whether this processor runs [`lanes`].
pub(super) fn available() -> bool {
    std::is_x86_feature_detected!("avx2")
}

/// [`super::lanes`] over a slice, 1-16 lanes, 1 or 2 symbols per lane per
/// block. The caller checks [`available`].
pub(super) fn lanes(
    t: &Tables,
    widths: &[u8],
    per: usize,
    blocks: usize,
    src: &[u8],
    records: &mut [u8],
) -> Result<(), Error> {
    assert!(available(), "AVX2");
    // SAFETY: AVX2 is present (checked above).
    unsafe { lanes_avx2(t, widths, per, blocks, src, records) }
}

/// Each lane's model columns, transposed: `s[k][j]` is lane `j`'s bucket
/// `k` start, and so on.
#[repr(C, align(32))]
struct Cols {
    s: [[u32; 16]; BUCKETS],
    f: [[u32; 16]; BUCKETS],
    r: [[u32; 16]; BUCKETS],
}

impl Cols {
    fn set(&mut self, j: usize, c: &Columns) {
        for k in 0..BUCKETS {
            self.s[k][j] = c.s[k];
            self.f[k][j] = c.f[k];
            self.r[k][j] = c.r[k];
        }
    }
}

/// Lane flags as all-ones or zero dwords, per vector half.
type V = [__m256i; 2];

#[inline(always)]
fn mask8(v: __m256i) -> u32 {
    // SAFETY (target feature): only called from `lanes_avx2`.
    unsafe { _mm256_movemask_ps(_mm256_castsi256_ps(v)) as u32 }
}

#[inline(always)]
fn mask16(v: &V) -> u32 {
    mask8(v[0]) | mask8(v[1]) << 8
}

#[inline(always)]
fn spill(v: &V) -> [u32; 16] {
    let mut a = [0u32; 16];
    // SAFETY: 64 bytes written into a 64-byte array.
    unsafe {
        _mm256_storeu_si256(a.as_mut_ptr().cast(), v[0]);
        _mm256_storeu_si256(a.as_mut_ptr().add(8).cast(), v[1]);
    }
    a
}

#[inline(always)]
fn fill(a: &[u32; 16]) -> V {
    // SAFETY: 64 bytes read from a 64-byte array.
    unsafe {
        [
            _mm256_loadu_si256(a.as_ptr().cast()),
            _mm256_loadu_si256(a.as_ptr().add(8).cast()),
        ]
    }
}

#[inline(always)]
fn row(a: &[u32; 16], h: usize) -> __m256i {
    // SAFETY: lanes 8h..8h+8 of a 16-lane row (h is 0 or 1).
    unsafe { _mm256_load_si256(a.as_ptr().add(8 * (h & 1)).cast()) }
}

#[target_feature(enable = "avx2")]
fn mulhi_epu32(a: __m256i, b: __m256i) -> __m256i {
    let even = _mm256_mul_epu32(a, b);
    let odd = _mm256_mul_epu32(_mm256_srli_epi64(a, 32), _mm256_srli_epi64(b, 32));
    _mm256_blend_epi32(_mm256_srli_epi64(even, 32), odd, 0b1010_1010)
}

/// Per dword, the set bits of a value below 2^16.
#[target_feature(enable = "avx2")]
fn popcount16(v: __m256i) -> __m256i {
    let nibbles = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let low = _mm256_set1_epi8(0x0f);
    let c = _mm256_add_epi8(
        _mm256_shuffle_epi8(nibbles, _mm256_and_si256(v, low)),
        _mm256_shuffle_epi8(nibbles, _mm256_and_si256(_mm256_srli_epi16(v, 4), low)),
    );
    // Bytes 2 and 3 are zero.
    _mm256_and_si256(
        _mm256_add_epi32(c, _mm256_srli_epi32(c, 8)),
        _mm256_set1_epi32(0xff),
    )
}

/// The lanes of half `h` whose bit is set in `m`.
#[target_feature(enable = "avx2")]
fn expand(m: u32, h: usize) -> __m256i {
    let bits = if h == 0 {
        _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128)
    } else {
        _mm256_setr_epi32(256, 512, 1024, 2048, 4096, 8192, 16384, 32768)
    };
    _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(m as i32), bits), bits)
}

/// 16 dwords below 256 (or 0 / -1 masks) as 16 bytes, lane order.
#[target_feature(enable = "avx2")]
fn bytes16(v: &V, signed: bool) -> __m128i {
    let w = if signed {
        _mm256_packs_epi32(v[0], v[1])
    } else {
        _mm256_packus_epi32(v[0], v[1])
    };
    let w = _mm256_permute4x64_epi64(w, 0b11_01_10_00);
    let (lo, hi) = (_mm256_castsi256_si128(w), _mm256_extracti128_si256(w, 1));
    if signed {
        _mm_packs_epi16(lo, hi)
    } else {
        _mm_packus_epi16(lo, hi)
    }
}

/// # Safety
/// The processor has AVX2.
#[target_feature(enable = "avx2")]
unsafe fn lanes_avx2(
    t: &Tables,
    widths: &[u8],
    per: usize,
    blocks: usize,
    src: &[u8],
    records: &mut [u8],
) -> Result<(), Error> {
    let n = widths.len();
    assert!(
        (1..=16).contains(&n) && (1..=2).contains(&per),
        "a lane layout"
    );
    let stride = n * per;
    if records.len() < blocks * stride {
        return Err(Error("records do not match the block count"));
    }
    let models = &*t.columns;
    let mut cols = Cols {
        s: [[0; 16]; BUCKETS],
        f: [[0; 16]; BUCKETS],
        r: [[0; 16]; BUCKETS],
    };
    for j in 0..16 {
        cols.set(j, &models[0]);
    }
    let mut width = [0u8; 16];
    width[..n].copy_from_slice(widths);
    let mut phase = [0u8; 16];
    let mut long = 0u32;
    let zero = _mm256_setzero_si256();
    let ones = _mm256_set1_epi32(-1);
    let low_v = _mm256_set1_epi32(LOW as i32);
    let one = _mm256_set1_epi32(1);
    let seven = _mm256_set1_epi32(7);
    let slot_mask = _mm256_set1_epi32(0xffff);
    let base: [__m256i; BUCKETS] = std::array::from_fn(|k| _mm256_set1_epi32((1 << k) >> 1));
    let lower = [
        _mm256_setr_epi32(0, 1, 3, 7, 15, 31, 63, 127),
        _mm256_setr_epi32(255, 511, 1023, 2047, 4095, 8191, 16383, 32767),
    ];
    let full = (1u32 << n) - 1;
    let mut x: V = [zero; 2];
    let mut left: V = [zero; 2];
    let mut latch: V = [zero; 2];
    let mut sym: V = [zero; 2];
    let mut has: V = [zero; 2];
    let mut need: V = [expand(full, 0), expand(full, 1)];
    let mut out: V = [zero; 2];
    let mut stalled: V = [zero; 2];
    let mut payload: V = [zero; 2];
    let mut keep: V = [ones; 2];
    let (mut pos, mut done, mut idle, mut next) = (0usize, 0u32, 0u32, 0usize);
    while pos < blocks * per {
        // The step of every lane not stalled.
        let (mut headers, mut ends) = (0u32, 0u32);
        for h in 0..2 {
            let pay = _mm256_andnot_si256(stalled[h], payload[h]);
            headers |= mask8(_mm256_andnot_si256(
                stalled[h],
                _mm256_andnot_si256(payload[h], has[h]),
            )) << (8 * h);
            let x0 = x[h];
            let below = _mm256_cmpeq_epi32(_mm256_srli_epi32(x0, 24), zero);
            let take = _mm256_and_si256(_mm256_and_si256(pay, has[h]), below);
            let xt = _mm256_blendv_epi8(
                x0,
                _mm256_or_si256(_mm256_slli_epi32(x0, 8), latch[h]),
                take,
            );
            // `take` is -1 where taken.
            let l = _mm256_add_epi32(left[h], take);
            let hv = _mm256_andnot_si256(take, has[h]);
            let low = _mm256_cmpeq_epi32(_mm256_min_epu32(xt, low_v), xt);
            let lz = _mm256_cmpeq_epi32(l, zero);
            // Out of payload at or below 2^24: the fragment ends, and a byte
            // read in this step does not reach the carried state.
            let end = _mm256_and_si256(_mm256_and_si256(pay, low), lz);
            ends |= mask8(end) << (8 * h);
            let dec = _mm256_andnot_si256(low, pay);
            let x1 = _mm256_blendv_epi8(xt, _mm256_and_si256(x0, keep[h]), end);
            let wants = _mm256_andnot_si256(hv, _mm256_or_si256(_mm256_xor_si256(lz, ones), low));
            need[h] = _mm256_blendv_epi8(need[h], wants, pay);
            payload[h] = _mm256_andnot_si256(end, payload[h]);
            left[h] = l;
            has[h] = hv;
            // The symbol (every lane; kept where the state is above 2^24).
            let slot = _mm256_and_si256(x1, slot_mask);
            let slot1 = _mm256_add_epi32(slot, one);
            let mut s = row(&cols.s[0], h);
            let mut f = row(&cols.f[0], h);
            let mut r = row(&cols.r[0], h);
            let mut b = zero;
            let mut upper = zero;
            for k in 1..BUCKETS {
                let sk = row(&cols.s[k], h);
                // Starts ascend: the last bucket starting at or below the slot.
                let m = _mm256_cmpgt_epi32(slot1, sk);
                if k == 1 {
                    upper = m;
                }
                s = _mm256_blendv_epi8(s, sk, m);
                f = _mm256_blendv_epi8(f, row(&cols.f[k], h), m);
                r = _mm256_blendv_epi8(r, row(&cols.r[k], h), m);
                b = _mm256_blendv_epi8(b, base[k], m);
            }
            let offset = _mm256_sub_epi32(slot, s);
            let q = mulhi_epu32(offset, r);
            let rem = _mm256_sub_epi32(offset, _mm256_mullo_epi32(q, f));
            // Frequency 1: one short (see the module notes).
            let fix = _mm256_and_si256(upper, _mm256_cmpeq_epi32(_mm256_max_epu32(rem, f), rem));
            let q = _mm256_sub_epi32(q, fix);
            let rem = _mm256_sub_epi32(rem, _mm256_and_si256(f, fix));
            let nx = _mm256_add_epi32(_mm256_mullo_epi32(_mm256_srli_epi32(x1, 16), f), rem);
            x[h] = _mm256_blendv_epi8(x1, nx, dec);
            sym[h] = _mm256_blendv_epi8(sym[h], _mm256_add_epi32(b, q), dec);
            out[h] = _mm256_or_si256(out[h], dec);
        }
        while ends != 0 {
            let j = ends.trailing_zeros() as usize & 15;
            ends &= ends - 1;
            phase[j] = 0;
        }
        if headers != 0 {
            // Header, length and length-high bytes: a few per fragment.
            let (mut hs, mut nd, mut py, mut lf, mut kp) = (
                spill(&has),
                spill(&need),
                spill(&payload),
                spill(&left),
                spill(&keep),
            );
            let lt = spill(&latch);
            while headers != 0 {
                let j = headers.trailing_zeros() as usize & 15;
                headers &= headers - 1;
                let bit = 1u32 << j;
                hs[j] = 0;
                nd[j] = !0;
                let byte = lt[j];
                match phase[j] {
                    0 => {
                        let group = u32::from(width[j]).wrapping_sub(byte >> 6);
                        let model = group.wrapping_mul(16).wrapping_add(byte & 15) as usize;
                        cols.set(j, &models[model & (MODELS - 1)]);
                        kp[j] = if byte & 0x10 != 0 { 0 } else { !0 };
                        long = long & !bit | u32::from(byte & 0x20 != 0) << j;
                        lf[j] = 0;
                        phase[j] = 1;
                    }
                    1 if long & bit != 0 => {
                        lf[j] = byte;
                        phase[j] = 2;
                    }
                    1 => {
                        lf[j] = byte + 1;
                        phase[j] = 3;
                        py[j] = !0;
                    }
                    _ => {
                        lf[j] = (byte << 8 | lf[j]).wrapping_add(257);
                        phase[j] = 3;
                        py[j] = !0;
                    }
                }
            }
            (has, need, payload, left, keep) =
                (fill(&hs), fill(&nd), fill(&py), fill(&lf), fill(&kp));
        }
        // Bytes to the lanes that want one, in lane order, at most 8.
        let waiting = mask16(&out) & done;
        let want = mask16(&need) & !waiting;
        let budget = ROUND_BYTES.min(src.len() - next);
        let chunk = match src.get(next..next + ROUND_BYTES) {
            Some(c) => c.try_into().unwrap_or([0; ROUND_BYTES]),
            None => {
                let mut c = [0u8; ROUND_BYTES];
                c[..budget].copy_from_slice(&src[next..next + budget]);
                c
            }
        };
        let chunk = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(i64::from_le_bytes(chunk)));
        let want_v = _mm256_set1_epi32(want as i32);
        let budget_v = _mm256_set1_epi32(budget as i32);
        // A lane after the eighth byte saw the budget spent.
        let spent = if budget == ROUND_BYTES { ones } else { zero };
        let mut delivering: V = [zero; 2];
        for h in 0..2 {
            let rank = popcount16(_mm256_and_si256(want_v, lower[h]));
            let granted = _mm256_and_si256(expand(want, h), _mm256_cmpgt_epi32(budget_v, rank));
            latch[h] =
                _mm256_blendv_epi8(latch[h], _mm256_permutevar8x32_epi32(chunk, rank), granted);
            has[h] = _mm256_or_si256(has[h], granted);
            let starved = _mm256_and_si256(
                _mm256_and_si256(need[h], _mm256_cmpgt_epi32(rank, seven)),
                spent,
            );
            let stall = _mm256_or_si256(_mm256_and_si256(out[h], expand(done, h)), starved);
            stalled[h] = stall;
            delivering[h] = _mm256_andnot_si256(stall, out[h]);
            out[h] = _mm256_and_si256(out[h], stall);
        }
        let taken = (want.count_ones() as usize).min(budget);
        next += taken;
        let delivered = mask16(&delivering);
        if delivered != 0 {
            // Each lane's symbol at its place in the block: lane j at j * per
            // + (pos % per) from the block's first record byte.
            let first = pos / per * stride;
            let k = pos % per;
            let syms = bytes16(&sym, false);
            let mask = bytes16(&delivering, true);
            if per == 1 && first + 16 <= records.len() {
                let at = records[first..first + 16].as_mut_ptr();
                // SAFETY: 16 bytes inside `records` (checked above).
                unsafe {
                    let old = _mm_loadu_si128(at.cast());
                    _mm_storeu_si128(at.cast(), _mm_blendv_epi8(old, syms, mask));
                }
            } else if per == 2 && first + 32 <= records.len() {
                let z = _mm_setzero_si128();
                // The odd position of the block: the mask on the odd bytes.
                let odd = _mm_set1_epi8(-(k as i8));
                let m_lo =
                    _mm_blendv_epi8(_mm_unpacklo_epi8(mask, z), _mm_unpacklo_epi8(z, mask), odd);
                let m_hi =
                    _mm_blendv_epi8(_mm_unpackhi_epi8(mask, z), _mm_unpackhi_epi8(z, mask), odd);
                let at = records[first..first + 32].as_mut_ptr();
                // SAFETY: 32 bytes inside `records` (checked above).
                unsafe {
                    let old_lo = _mm_loadu_si128(at.cast());
                    let old_hi = _mm_loadu_si128(at.add(16).cast());
                    _mm_storeu_si128(
                        at.cast(),
                        _mm_blendv_epi8(old_lo, _mm_unpacklo_epi8(syms, syms), m_lo),
                    );
                    _mm_storeu_si128(
                        at.add(16).cast(),
                        _mm_blendv_epi8(old_hi, _mm_unpackhi_epi8(syms, syms), m_hi),
                    );
                }
            } else {
                let mut sb = [0u8; 16];
                // SAFETY: 16 bytes into a 16-byte array.
                unsafe { _mm_storeu_si128(sb.as_mut_ptr().cast(), syms) };
                let mut d = delivered;
                while d != 0 {
                    let j = d.trailing_zeros() as usize & 15;
                    d &= d - 1;
                    records[first + j * per + k] = sb[j];
                }
            }
        }
        done |= delivered;
        let complete = done == full;
        pos += usize::from(complete);
        done = if complete { 0 } else { done };
        // Nothing read and nothing delivered for a few rounds: no lane can go on.
        idle = if taken > 0 || delivered != 0 || complete {
            0
        } else {
            idle + 1
        };
        if idle > 3 {
            return Err(Error("the stream ends early or is corrupt"));
        }
    }
    Ok(())
}
