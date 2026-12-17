//! seg1 card-gap plan #5: does a class B CPU detile straight into the
//! write-combined up slabs (`staging`, `HOST_VISIBLE | HOST_COHERENT`)
//! run slower than a detile into cached scratch plus one linear copy?
//! `Layout::detile` writes its destination row by row in linear order, so
//! the stores stream; this measures it (`#[ignore]`: run by name,
//! `tex_wc_bench -- --ignored --nocapture`).

use std::time::Instant;

use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn VirtualAlloc(addr: *mut u8, size: usize, kind: u32, protect: u32) -> *mut u8;
    fn VirtualFree(addr: *mut u8, size: usize, kind: u32) -> i32;
}
const MEM_COMMIT_RESERVE: u32 = 0x1000 | 0x2000;
const MEM_RELEASE: u32 = 0x8000;
const PAGE_READWRITE: u32 = 0x04;
const PAGE_WRITECOMBINE: u32 = 0x400;

fn desc(w: u32, h: u32, swizzle: Swizzle) -> Desc {
    Desc {
        dimension: Dimension::Tex2d,
        width: w,
        height: h,
        depth: 1,
        mips: 1,
        element_bytes: 1,
        block: 1,
        samples: 1,
        swizzle,
    }
}

/// GB/s of `f` over `bytes`, best of `n`.
fn rate(bytes: usize, n: u32, mut f: impl FnMut()) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..n {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64());
    }
    bytes as f64 / best / 1e9
}

#[test]
#[ignore = "a microbench: run by name"]
fn tex_wc_bench_detile_into_wc_vs_scratch() {
    for (w, h) in [(1920u32, 1088u32), (960, 544)] {
        for sw in [Swizzle::SW_64KB_D, Swizzle::SW_64KB_S, Swizzle::SW_4KB_S] {
            let Ok(l) = Layout::new(&desc(w, h, sw)) else {
                continue;
            };
            let tiled: Vec<u8> = (0..l.size as usize)
                .map(|i| (i.wrapping_mul(2654435761) >> 9) as u8)
                .collect();
            let len = (w * h) as usize;
            let mut cached = vec![0u8; len];
            // SAFETY: a fresh private allocation, freed below.
            let wc = unsafe {
                VirtualAlloc(
                    std::ptr::null_mut(),
                    len,
                    MEM_COMMIT_RESERVE,
                    PAGE_READWRITE | PAGE_WRITECOMBINE,
                )
            };
            assert!(!wc.is_null());
            // SAFETY: `len` committed bytes, ours alone.
            let wc_s = unsafe { std::slice::from_raw_parts_mut(wc, len) };
            let n = 15;
            let to_cached = rate(len, n, || {
                l.detile(&tiled, 0, 0, &mut cached, w as usize, len)
                    .unwrap();
            });
            let to_wc = rate(len, n, || {
                l.detile(&tiled, 0, 0, wc_s, w as usize, len).unwrap();
            });
            let via_scratch = rate(len, n, || {
                l.detile(&tiled, 0, 0, &mut cached, w as usize, len)
                    .unwrap();
                wc_s.copy_from_slice(&cached);
            });
            let copy_only = rate(len, n, || wc_s.copy_from_slice(&cached));
            // The same bytes either way.
            l.detile(&tiled, 0, 0, wc_s, w as usize, len).unwrap();
            assert!(wc_s == &cached[..]);
            println!(
                "{w}x{h} R8 {sw:?}: detile->cached {to_cached:.2} GB/s, detile->WC {to_wc:.2} GB/s, \
                 detile->cached+copy->WC {via_scratch:.2} GB/s (copy alone {copy_only:.2} GB/s)"
            );
            // SAFETY: ours, from `VirtualAlloc`.
            unsafe { VirtualFree(wc, 0, MEM_RELEASE) };
        }
    }
}
