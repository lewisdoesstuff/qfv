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

/// The bytes where `b` is to differ from `a`, for a length: none, single
/// bytes at the ends and at the edges of vectors, groups and pages, short
/// runs across those edges, everything, a long run with a hole, and random
/// scatter.
fn cases(len: usize, seed: &mut u64) -> Vec<Vec<usize>> {
    let mut c = vec![vec![]];
    if len == 0 {
        return c;
    }
    let last = len - 1;
    c.push(vec![0]);
    c.push(vec![last]);
    c.push(vec![0, last]);
    c.push((0..len).collect());
    for edge in [
        31usize, 32, 33, 63, 64, 127, 128, 129, 4095, 4096, 65535, 65536,
    ] {
        if edge < len {
            c.push(vec![edge]);
            c.push((edge.saturating_sub(3)..(edge + 3).min(len)).collect());
        }
    }
    let (a, b) = (len / 3, 2 * len / 3);
    c.push((a..b).collect());
    c.push((a..b).filter(|&i| i != (a + b) / 2).collect());
    for _ in 0..3 {
        let k = (next(seed) % 9) as usize;
        c.push((0..k).map(|_| (next(seed) as usize) % len).collect());
    }
    c
}

/// Calls `f(a, b, offset)` for every length, for starts at several offsets
/// inside a larger buffer (unaligned), and for every difference pattern.
fn for_all(mut f: impl FnMut(&[u8], &[u8], usize)) {
    let mut seed = 0x9e37_79b9_7f4a_7c15;
    for len in lengths() {
        let offsets: &[usize] = if len > 1024 {
            &[0, 1, 31]
        } else {
            &[0, 1, 7, 13, 31]
        };
        for &off in offsets {
            let a: Vec<u8> = (0..len + off + 40).map(|_| next(&mut seed) as u8).collect();
            for diffs in cases(len, &mut seed) {
                let mut b = a.clone();
                for &d in &diffs {
                    // Never equal by chance: one bit flipped (twice is
                    // equal again, which the patterns avoid but scatter
                    // may hit; the scalar kernel decides either way).
                    b[off + d] ^= 1 << (d % 8);
                }
                f(&a[off..off + len], &b[off..off + len], off);
            }
        }
    }
}

#[test]
fn differences_and_runs_match_the_scalar_kernels() {
    if !have_avx2() {
        return;
    }
    for_all(|a, b, off| {
        let len = a.len();
        // SAFETY: the CPU has AVX2 (checked above).
        let (first, last, runs) = unsafe {
            (
                super::x86::first_difference(a, b),
                super::x86::last_difference(a, b),
                super::x86::changed_runs(a, b),
            )
        };
        assert_eq!(first, scalar::first_difference(a, b), "first {len} +{off}");
        assert_eq!(last, scalar::last_difference(a, b), "last {len} +{off}");
        assert_eq!(runs, scalar::changed_runs(a, b), "runs {len} +{off}");
        // The runs are exactly the bytes that differ.
        let mut covered = vec![false; len];
        for &(at, n) in &runs {
            assert!(n > 0);
            covered[at..at + n].fill(true);
        }
        for i in 0..len {
            assert_eq!(covered[i], a[i] != b[i], "byte {i} of {len} +{off}");
        }
    });
}

#[test]
fn all_zero_matches_the_scalar_check() {
    if !have_avx2() {
        return;
    }
    for len in lengths() {
        for off in [0usize, 1, 31] {
            let mut z = vec![0u8; len + off + 8];
            // SAFETY: the CPU has AVX2.
            assert!(unsafe { super::x86::all_zero(&z[off..off + len]) });
            for at in [0, len / 2, len.saturating_sub(1)] {
                if at < len {
                    z[off + at] = 0x80;
                    // SAFETY: as above.
                    assert!(!unsafe { super::x86::all_zero(&z[off..off + len]) });
                    z[off + at] = 0;
                }
            }
            // Bytes beside the slice are not looked at.
            z[off + len] = 1;
            if off > 0 {
                z[off - 1] = 1;
            }
            // SAFETY: as above.
            assert!(unsafe { super::x86::all_zero(&z[off..off + len]) });
        }
    }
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

/// The safe wrappers store what their callers' loops stored.
#[test]
fn the_merge_wrappers_store_what_the_loops_stored() {
    let old: Vec<u8> = (0..200u32).map(|i| (i * 5 + 1) as u8).collect();
    let mut new = old.clone();
    for at in [0usize, 3, 31, 32, 64, 199] {
        new[at] ^= 0x33;
    }
    let mut title0 = old.clone();
    for at in [1usize, 32, 100] {
        title0[at] = 0xee;
    }
    // The card's byte where it changed, else the title's.
    let merged: Vec<u8> = (0..200)
        .map(|i| if new[i] != old[i] { new[i] } else { title0[i] })
        .collect();

    let (mut t, mut g) = (title0.clone(), new.clone());
    assert!(super::merge_keep_new(&mut t, &mut g, &old));
    assert_eq!((&t, &g), (&merged, &merged));

    let (mut t, mut o) = (title0.clone(), old.clone());
    assert!(super::merge_keep_old(&mut t, &new, &mut o));
    assert_eq!((&t, &o), (&merged, &merged));

    let (mut t, mut o) = (title0.clone(), old.clone());
    assert!(super::merge_take_new(&mut t, &new, &mut o));
    assert_eq!((&t, &o), (&merged, &new));

    // Where the card wrote only what title memory holds: no change.
    let mut t = new.clone();
    let mut o = old.clone();
    assert!(!super::merge_keep_old(&mut t, &new, &mut o));
}

#[test]
fn the_content_hash_tells_a_change() {
    let mut a = vec![7u8; 1 << 20];
    let h = super::content_hash(&a);
    assert_eq!(h, super::content_hash(&a));
    for at in [0usize, 4095, 4096, (1 << 20) - 1] {
        a[at] ^= 1;
        assert_ne!(super::content_hash(&a), h, "{at}");
        a[at] ^= 1;
    }
    assert_ne!(super::content_hash(&a[1..]), h);
}

/// Throughput of each kernel, scalar and AVX2, over 64 KiB pieces of a
/// buffer in memory (256 MB: host copies) and of one in the cache (1 MB),
/// and of the two hashes over 4 MiB textures. Run with
/// `cargo test --release -p victory-gpu -- --ignored --nocapture bytes_bench`.
#[test]
#[ignore = "benchmark"]
fn bytes_bench() {
    use std::hint::black_box;
    const PIECE: usize = 64 << 10;
    let time = |bytes: usize, reps: usize, f: &mut dyn FnMut()| {
        f();
        let mut best = f64::MAX;
        for _ in 0..reps {
            let t = std::time::Instant::now();
            f();
            best = best.min(t.elapsed().as_secs_f64());
        }
        format!(
            "{:8.3} ms {:5.1} GB/s",
            best * 1e3,
            bytes as f64 / best / 1e9
        )
    };
    let simd = have_avx2();
    let mut seed = 0x9e37_79b9_7f4a_7c15;
    for (label, total) in [
        ("in memory, 256 MB", 256usize << 20),
        ("in the cache, 1 MB", 1 << 20),
    ] {
        let reps = if total > 8 << 20 { 5 } else { 200 };
        let a: Vec<u8> = (0..total).map(|_| next(&mut seed) as u8).collect();
        let b = a.clone();
        let pieces = total / PIECE;
        let at = |k: usize| k * PIECE..(k + 1) * PIECE;
        println!("== {label}");
        for avx in [false, true] {
            if avx && !simd {
                continue;
            }
            let name = if avx { "avx2  " } else { "scalar" };
            let r = time(total, reps, &mut || {
                for k in 0..pieces {
                    black_box(if avx {
                        // SAFETY: AVX2 checked.
                        unsafe { super::x86::changed_runs(&a[at(k)], &b[at(k)]) }
                    } else {
                        scalar::changed_runs(&a[at(k)], &b[at(k)])
                    });
                }
            });
            println!("{name} changed_runs, equal pieces        {r}");
            let r = time(2 * total, reps, &mut || {
                for k in 0..pieces {
                    black_box(if avx {
                        // SAFETY: AVX2 checked.
                        unsafe {
                            (
                                super::x86::first_difference(&a[at(k)], &b[at(k)]),
                                super::x86::last_difference(&a[at(k)], &b[at(k)]),
                            )
                        }
                    } else {
                        (
                            scalar::first_difference(&a[at(k)], &b[at(k)]),
                            scalar::last_difference(&a[at(k)], &b[at(k)]),
                        )
                    });
                }
            });
            println!("{name} first + last difference, equal  {r}");
            let (mut t, g, mut o) = (a.clone(), b.clone(), a.clone());
            let r = time(total, reps, &mut || {
                for k in 0..pieces {
                    let (tp, gp, op) = (
                        t[at(k)].as_mut_ptr(),
                        g[at(k)].as_ptr(),
                        o[at(k)].as_mut_ptr(),
                    );
                    // SAFETY: pieces of three buffers; AVX2 checked.
                    black_box(unsafe {
                        if avx {
                            super::x86::merge::<false>(tp, gp, op, op, PIECE)
                        } else {
                            scalar::merge(tp, gp, op, op, PIECE, false)
                        }
                    });
                }
            });
            println!("{name} merge                            {r}");
            let z = vec![0u8; total];
            let r = time(total, reps, &mut || {
                black_box(if avx {
                    // SAFETY: AVX2 checked.
                    unsafe { super::x86::all_zero(&z) }
                } else {
                    z.iter().all(|&b| b == 0)
                });
            });
            println!("{name} all zero                         {r}");
        }
        const TEXTURE: usize = 4 << 20;
        let (n, size) = ((total / TEXTURE).max(1), TEXTURE.min(total));
        let r = time(n * size, reps, &mut || {
            for k in 0..n {
                black_box(blake3::hash(&a[k * size..(k + 1) * size]));
            }
        });
        println!("hash   blake3                           {r}");
        let r = time(n * size, reps, &mut || {
            for k in 0..n {
                black_box(twox_hash::XxHash3_128::oneshot(
                    &a[k * size..(k + 1) * size],
                ));
            }
        });
        println!("hash   xxh3-128                         {r}");
    }
}
