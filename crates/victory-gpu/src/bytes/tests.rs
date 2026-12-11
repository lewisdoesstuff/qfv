//! The AVX2 kernels against the scalar ones, and their benchmark.

use super::scalar;

fn next(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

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

/// Lengths around the 32-byte vector and the 128-byte group, and lengths
/// that end around 4 KiB and 64 KiB pages.
fn lengths() -> Vec<usize> {
    let mut v: Vec<usize> = (0..=300).collect();
    for edge in [4096usize, 65536, 65536 + 4096] {
        v.extend([
            edge - 33,
            edge - 32,
            edge - 31,
            edge - 1,
            edge,
            edge + 1,
            edge + 31,
        ]);
    }
    v
}

/// The merge as the scalar loop does it: every byte of title memory and of
/// the kept buffer, whether title memory changed, and nothing beside the
/// three slices touched.
#[test]
fn merges_match_the_scalar_loop() {
    if !have_avx2() {
        return;
    }
    let mut seed = 0x1234_abcd_5678_ef01;
    for len in lengths() {
        for off in [0usize, 1, 13, 31] {
            // (keep the card's bytes, keep in the card's buffer)
            for (keep_new, keep_in_new) in [(false, false), (false, true), (true, false)] {
                let total = len + off + 40;
                let old: Vec<u8> = (0..total).map(|_| next(&mut seed) as u8).collect();
                let title: Vec<u8> = (0..total).map(|_| next(&mut seed) as u8).collect();
                // The card kept some bytes, wrote the title's value at
                // others, and new values elsewhere.
                let new: Vec<u8> = (0..total)
                    .map(|i| match next(&mut seed) % 4 {
                        0 | 1 => old[i],
                        2 => title[i],
                        _ => next(&mut seed) as u8,
                    })
                    .collect();
                let r = off..off + len;
                let run = |simd: bool| {
                    let (mut t, mut g, mut o) = (title.clone(), new.clone(), old.clone());
                    let (tp, gp, op) = (
                        t[r.clone()].as_mut_ptr(),
                        g[r.clone()].as_mut_ptr(),
                        o[r.clone()].as_mut_ptr(),
                    );
                    let keep = if keep_in_new { gp } else { op };
                    // SAFETY: three buffers of `len` bytes from `off`; the
                    // CPU has AVX2 when `simd`.
                    let changed = unsafe {
                        if !simd {
                            scalar::merge(tp, gp, op, keep, len, keep_new)
                        } else if keep_new {
                            super::x86::merge::<true>(tp, gp, op, keep, len)
                        } else {
                            super::x86::merge::<false>(tp, gp, op, keep, len)
                        }
                    };
                    (changed, t, g, o)
                };
                let want = run(false);
                assert!(
                    run(true) == want,
                    "{len} +{off} keep_new {keep_new} keep_in_new {keep_in_new}"
                );
                let (_, t, g, o) = &want;
                assert_eq!(t[..off], title[..off]);
                assert_eq!(t[off + len..], title[off + len..]);
                assert_eq!(g[..off], new[..off]);
                assert_eq!(g[off + len..], new[off + len..]);
                assert_eq!(o[..off], old[..off]);
                assert_eq!(o[off + len..], old[off + len..]);
            }
        }
    }
}
