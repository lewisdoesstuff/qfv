//! uProf-guided AVX2/FMA replacement for GTA 6 `0x04da09d0..0x04da0c9b`
//! (715 B leaf compute function, `2,744` ops / `0.26%` proc in IBS #3255,
//! `L1M=0.1%, L2M=0.0%, T2R=37.9`).
//!
//! Signature:
//! `extern "system" fn(mode: u32, query: *const [f32; 4], list: *const List, out: *mut [f32; 4]) -> i32`
//!
//! The retail loop performs a 7-instruction 3×4 SSE transpose on every
//! iteration to compute 3 dot products against `query.xyz`. This replacement
//! eliminates the transpose completely, computing the exact same FMA dot
//! products directly and processing two items per iteration in mode 0/2 while
//! skipping the rare update branch (`99.9%` not taken).

use std::arch::x86_64::*;

/// Start RVA of retail `dot_search`.
pub(crate) const FN_START: usize = 0x04DA_09D0;
/// End RVA (exclusive) of retail `dot_search` (715 bytes).
pub(crate) const FN_END: usize = 0x04DA_0C9B;
/// Exact BLAKE3 digest of retail `1.0.2.1` `0x04da09d0..0x04da0c9b`.
pub(crate) const FN_BLAKE3: &str =
    "be60a2f151d0cfd3bbdac8f66a45df083689424829eeea72804f88672ad4e90b";
/// First 5 entry bytes verified before patching.
pub(crate) const FN_ENTRY: [u8; 5] = [0x56, 0x57, 0x48, 0x83, 0xEC];

#[repr(C)]
pub(crate) struct List {
    pub _header: u32,
    pub count: i32,
    pub data: *const [[f32; 4]; 3],
}

/// Exact x86 `vminss`/`vminps` semantics: if `a < b` return `a`, else `b`.
/// (Differs from `f32::min` for NaN and `-0.0` vs `+0.0`.)
#[inline(always)]
fn vminss(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

/// Exact FMA dot product matching retail `vmulps` + `2x vfmadd213ps` order:
/// `q.z * v.z + (q.y * v.y + q.x * v.x)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot3_fma(q: [f32; 4], v: [f32; 4]) -> f32 {
    let p = _mm_mul_ss(_mm_set_ss(q[0]), _mm_set_ss(v[0]));
    let p = _mm_fmadd_ss(_mm_set_ss(q[1]), _mm_set_ss(v[1]), p);
    let p = _mm_fmadd_ss(_mm_set_ss(q[2]), _mm_set_ss(v[2]), p);
    _mm_cvtss_f32(p)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot3_triple(q: [f32; 4], item: &[[f32; 4]; 3]) -> [f32; 4] {
    // SAFETY: target_feature enabled by caller.
    unsafe {
        [
            dot3_fma(q, item[0]),
            dot3_fma(q, item[1]),
            dot3_fma(q, item[2]),
            0.0,
        ]
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn count_nonzero3(d: [f32; 4]) -> f32 {
    let mut n = 0.0f32;
    if d[0] != 0.0 {
        n += 1.0;
    }
    if d[1] != 0.0 {
        n += 1.0;
    }
    if d[2] != 0.0 {
        n += 1.0;
    }
    n
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn normalize_mode1(d: [f32; 4]) -> [f32; 4] {
    let v = _mm_set_ps(0.0, d[2], d[1], d[0]);
    let sq = _mm_mul_ps(v, v);
    let h = _mm_hadd_ps(sq, sq);
    let len_sq = _mm_hadd_ps(h, h);

    // Exact Newton-Raphson rsqrt matching retail 0x04da0c13..0x04da0c33.
    let neg_half = _mm_set1_ps(-0.5);
    let min_norm = _mm_set1_ps(f32::from_bits(0x0080_0000));
    let r = _mm_rsqrt_ps(len_sq);
    let rr = _mm_mul_ps(_mm_mul_ps(r, r), len_sq);
    let t = _mm_fmsub_ps(rr, neg_half, neg_half);
    let nr = _mm_fmadd_ps(t, r, r);
    let len_raw = _mm_mul_ps(nr, len_sq);
    let len_mask = _mm_cmp_ps(min_norm, len_sq, _CMP_LE_OQ);
    let len = _mm_and_ps(len_raw, len_mask);

    // Exact Newton-Raphson rcp matching retail 0x04da0c37..0x04da0c58.
    let one = _mm_set1_ps(1.0);
    let sign_bit = _mm_set1_ps(-0.0);
    let rcp = _mm_rcp_ps(len);
    let flipped = _mm_xor_ps(len, sign_bit);
    let nz_mask = _mm_cmp_ps(flipped, len, _CMP_NEQ_UQ);
    let e = _mm_fmsub_ps(rcp, len, one);
    let inv = _mm_fnmadd_ps(e, rcp, rcp);
    let scaled = _mm_mul_ps(inv, v);
    let res = _mm_and_ps(scaled, nz_mask);

    let mut out = [0.0f32; 4];
    // SAFETY: `out` is a valid 16-byte buffer.
    unsafe { _mm_storeu_ps(out.as_mut_ptr(), res) };
    out
}

/// Core AVX2/FMA implementation matching retail `0x04da09d0..0x04da0c9b`.
///
/// # Safety
/// Pointers must match the retail function's ABI contract.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_search_avx2(
    mode: u32,
    query: *const [f32; 4],
    list: *const List,
    out: *mut [f32; 4],
) -> i32 {
    // SAFETY: caller guarantees valid pointers matching retail ABI.
    unsafe {
        *out = [0.0; 4];
        let mut best_idx: i32 = -1;

        if (mode & !2) == 0 {
            let mut count = (*list).count;
            if count <= 0 {
                return -1;
            }
            let mut q = *query;
            let mut best_min = f32::from_bits(0xFF7F_FFFF); // -f32::MAX
            let mut best_ones = 3.0f32;
            let mut i = 0isize;

            // Process 2 items (6 vec4s) per iteration to hide dot-product latency
            // and check both min thresholds before entering the rare update path.
            while i + 1 < count as isize {
                let base = (*list).data;
                let item0 = &*base.offset(i);
                let item1 = &*base.offset(i + 1);
                let d0 = dot3_triple(q, item0);
                let mut d1 = dot3_triple(q, item1);
                let m0 = vminss(vminss(d0[0], d0[1]), d0[2]);
                let mut m1 = vminss(vminss(d1[0], d1[1]), d1[2]);

                if best_min < m0 {
                    let ones = count_nonzero3(d0);
                    if ones <= best_ones {
                        *out = d0;
                        best_idx = (i as i32) * 3;
                        best_min = m0;
                        best_ones = ones;
                        q = *query;
                        count = (*list).count;
                        if i + 1 >= count as isize {
                            i += 1;
                            break;
                        }
                        // Recompute item 1 in case `out` aliased `query` or `list`.
                        let item1_reloaded = &*(*list).data.offset(i + 1);
                        d1 = dot3_triple(q, item1_reloaded);
                        m1 = vminss(vminss(d1[0], d1[1]), d1[2]);
                    }
                }
                if best_min < m1 {
                    let ones = count_nonzero3(d1);
                    if ones <= best_ones {
                        *out = d1;
                        best_idx = ((i + 1) as i32) * 3;
                        best_min = m1;
                        best_ones = ones;
                        q = *query;
                        count = (*list).count;
                    }
                }
                i += 2;
            }

            // Odd tail item.
            while i < count as isize {
                let item = &*(*list).data.offset(i);
                let d = dot3_triple(q, item);
                let m = vminss(vminss(d[0], d[1]), d[2]);
                if best_min < m {
                    let ones = count_nonzero3(d);
                    if ones <= best_ones {
                        *out = d;
                        best_idx = (i as i32) * 3;
                        best_min = m;
                        best_ones = ones;
                        q = *query;
                        count = (*list).count;
                    }
                }
                i += 1;
            }
            return best_idx;
        }

        if mode == 1 {
            let mut count = (*list).count;
            if count <= 0 {
                return -1;
            }
            let mut q = *query;
            let eps = f32::from_bits(0x3586_37BD); // 1e-6f32
            let mut i = 0isize;
            while i < count as isize {
                let item = &*(*list).data.offset(i);
                let d = dot3_triple(q, item);
                let n = normalize_mode1(d);
                if eps < n[0] && eps < n[1] && eps < n[2] {
                    *out = n;
                    best_idx = (i as i32) * 3;
                    q = *query;
                    count = (*list).count;
                }
                i += 1;
            }
        }

        best_idx
    }
}

/// Win64 ABI entry point installed at `0x04da09d0`.
#[cfg(all(windows, target_arch = "x86_64"))]
unsafe extern "system" fn dot_search_hook(
    mode: u32,
    query: *const [f32; 4],
    list: *const List,
    out: *mut [f32; 4],
) -> i32 {
    // SAFETY: CPU feature checked at install time; caller matches retail ABI.
    unsafe { dot_search_avx2(mode, query, list, out) }
}

/// Verifies retail `1.0.2.1` BLAKE3 digest + entry bytes and redirects
/// `0x04da09d0` to `dot_search_hook`.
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
            dot_search_hook as *const () as usize,
        )?;
    }
    tracing::info!("peng_cpu dot_search: replaced 0x04da09d0 with transpose-free AVX2/FMA");
    Ok(())
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::*;

    /// Faithful scalar reference matching retail `0x04da09d0..0x04da0c9b`.
    fn ref_dot_search(mode: u32, query: [f32; 4], items: &[[[f32; 4]; 3]]) -> (i32, [f32; 4]) {
        let mut out = [0.0f32; 4];
        let mut best_idx = -1i32;

        if (mode & !2) == 0 {
            let mut best_min = f32::from_bits(0xFF7F_FFFF);
            let mut best_ones = 3.0f32;
            for (i, item) in items.iter().enumerate() {
                let d = [
                    query[2].mul_add(
                        item[0][2],
                        query[1].mul_add(item[0][1], query[0] * item[0][0]),
                    ),
                    query[2].mul_add(
                        item[1][2],
                        query[1].mul_add(item[1][1], query[0] * item[1][0]),
                    ),
                    query[2].mul_add(
                        item[2][2],
                        query[1].mul_add(item[2][1], query[0] * item[2][0]),
                    ),
                    0.0,
                ];
                let m = vminss(vminss(d[0], d[1]), d[2]);
                if best_min < m {
                    let ones = d[..3].iter().filter(|&&v| v != 0.0).count() as f32;
                    if ones <= best_ones {
                        out = d;
                        best_idx = (i * 3) as i32;
                        best_min = m;
                        best_ones = ones;
                    }
                }
            }
            return (best_idx, out);
        }

        if mode == 1 {
            let eps = f32::from_bits(0x3586_37BD);
            for (i, item) in items.iter().enumerate() {
                let d = [
                    query[2].mul_add(
                        item[0][2],
                        query[1].mul_add(item[0][1], query[0] * item[0][0]),
                    ),
                    query[2].mul_add(
                        item[1][2],
                        query[1].mul_add(item[1][1], query[0] * item[1][0]),
                    ),
                    query[2].mul_add(
                        item[2][2],
                        query[1].mul_add(item[2][1], query[0] * item[2][0]),
                    ),
                    0.0,
                ];
                let len_sq = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                let n = if len_sq >= f32::from_bits(0x0080_0000) {
                    let len = len_sq.sqrt();
                    if len != 0.0 {
                        [d[0] / len, d[1] / len, d[2] / len, 0.0]
                    } else {
                        [0.0; 4]
                    }
                } else {
                    [0.0; 4]
                };
                if eps < n[0] && eps < n[1] && eps < n[2] {
                    out = n;
                    best_idx = (i * 3) as i32;
                }
            }
        }

        (best_idx, out)
    }

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let bits = ((*seed >> 33) as u32) as f32 / (u32::MAX as f32 / 2.0);
        bits - 1.0
    }

    #[test]
    fn dot_search_mode0_and_2_bit_exact() {
        if !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("fma")
        {
            return;
        }
        let mut seed = 0xDEAD_BEEF_1234_5678u64;
        for &n in &[0usize, 1, 2, 3, 4, 7, 8, 15, 64] {
            let mut items = Vec::with_capacity(n);
            for i in 0..n {
                items.push([
                    [
                        lcg(&mut seed),
                        lcg(&mut seed),
                        lcg(&mut seed),
                        lcg(&mut seed),
                    ],
                    [
                        lcg(&mut seed),
                        lcg(&mut seed),
                        lcg(&mut seed),
                        lcg(&mut seed),
                    ],
                    [
                        if i % 5 == 0 { 0.0 } else { lcg(&mut seed) },
                        lcg(&mut seed),
                        lcg(&mut seed),
                        lcg(&mut seed),
                    ],
                ]);
            }
            let query = [0.75, -1.25, 0.5, 99.0];
            let list = List {
                _header: 0,
                count: n as i32,
                data: items.as_ptr(),
            };
            for &mode in &[0u32, 2, 3, 0xFF] {
                let mut got_out = [1.0f32; 4];
                // SAFETY: valid test buffers.
                let got_idx = unsafe { dot_search_avx2(mode, &query, &list, &mut got_out) };
                let (want_idx, want_out) = ref_dot_search(mode, query, &items);
                assert_eq!(got_idx, want_idx, "mode={mode} n={n}");
                for k in 0..4 {
                    assert_eq!(
                        got_out[k].to_bits(),
                        want_out[k].to_bits(),
                        "mode={mode} n={n} k={k}: got={} want={}",
                        got_out[k],
                        want_out[k]
                    );
                }
            }
        }
    }

    #[test]
    fn dot_search_mode0_ties_and_edges() {
        if !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("fma")
        {
            return;
        }
        let query = [1.0, 0.0, 0.0, 0.0];
        let items = [
            // All three positive: min = 1.0, ones = 3
            [
                [1.0, 0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0, 0.0],
                [3.0, 0.0, 0.0, 0.0],
            ],
            // Better min = 2.0, ones = 3
            [
                [2.0, 0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0, 0.0],
                [4.0, 0.0, 0.0, 0.0],
            ],
            // Negative / -0.0
            [
                [-0.0, 0.0, 0.0, 0.0],
                [5.0, 0.0, 0.0, 0.0],
                [5.0, 0.0, 0.0, 0.0],
            ],
            // Strictly better min = 2.5
            [
                [2.5, 0.0, 0.0, 0.0],
                [3.0, 0.0, 0.0, 0.0],
                [3.5, 0.0, 0.0, 0.0],
            ],
            // NaN in item (must NOT win because best_min < NaN is false)
            [
                [f32::NAN, 0.0, 0.0, 0.0],
                [9.0, 0.0, 0.0, 0.0],
                [9.0, 0.0, 0.0, 0.0],
            ],
            // Extreme values
            [
                [1e20, 0.0, 0.0, 0.0],
                [1e20, 0.0, 0.0, 0.0],
                [1e20, 0.0, 0.0, 0.0],
            ],
        ];
        let list = List {
            _header: 0,
            count: items.len() as i32,
            data: items.as_ptr(),
        };
        let mut got_out = [0.0f32; 4];
        // SAFETY: valid test buffers.
        let got_idx = unsafe { dot_search_avx2(0, &query, &list, &mut got_out) };
        let (want_idx, want_out) = ref_dot_search(0, query, &items);
        assert_eq!(got_idx, want_idx);
        assert_eq!(got_idx, 15);
        for k in 0..4 {
            assert_eq!(got_out[k].to_bits(), want_out[k].to_bits());
        }
    }

    #[test]
    fn dot_search_mode1_matches_reference() {
        if !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("fma")
        {
            return;
        }
        let query = [1.0, 1.0, 1.0, 0.0];
        let items = [
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 2.0, 0.0, 0.0],
                [0.0, 0.0, 3.0, 0.0],
            ],
            [
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, 2.0, 0.0, 0.0],
                [0.0, 0.0, 3.0, 0.0],
            ],
        ];
        let list = List {
            _header: 0,
            count: items.len() as i32,
            data: items.as_ptr(),
        };
        let mut got_out = [0.0f32; 4];
        // SAFETY: valid test buffers.
        let got_idx = unsafe { dot_search_avx2(1, &query, &list, &mut got_out) };
        let (want_idx, want_out) = ref_dot_search(1, query, &items);
        assert_eq!(got_idx, want_idx);
        assert_eq!(got_idx, 3);
        for k in 0..4 {
            assert!(
                (got_out[k] - want_out[k]).abs() < 1e-6,
                "k={k}: got={} want={}",
                got_out[k],
                want_out[k]
            );
        }
    }
}
