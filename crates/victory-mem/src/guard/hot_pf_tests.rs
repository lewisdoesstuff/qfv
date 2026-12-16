//! H20 (`VICTORY_VK_HOT_PF`): the prefetching walks are the old ones
//! exactly, and their microbenchmarks (`#[ignore]`d; run by name in a
//! release test build: `h20_bench_ --ignored --nocapture --test-threads=1`).

use super::*;
use crate::SectionId;
use std::hint::black_box;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// A table of `total` write-guarded card pages (all units armed), spread
/// over 8 sections, of which `hot` (spread through them) have open hot
/// units (`mask` per page, hashed): the shape of the house/city tables
/// (hundreds of thousands of guarded pages, a few hundred hot).
fn table(total: u32, hot: u32, seed: u64) -> (GuardTable, Vec<PhysPage>) {
    let t = GuardTable::new();
    let mut r = Rng(seed);
    let mut hot_pages = Vec::new();
    {
        let mut inner = t.lock();
        let step = (total / hot.max(1)).max(1);
        for i in 0..total {
            let p = PhysPage {
                section: SectionId(1 + i % 8),
                page: i / 8,
            };
            let mut g = PageGuard::new(0);
            g.protect = Protect::WriteGuard;
            g.card = true;
            g.armed = ALL;
            if i % step == 0 && (hot_pages.len() as u32) < hot {
                // 1 to 5 runs of hot units a page (~3.3 units a run).
                let mut mask = 0u16;
                for _ in 0..1 + r.next() % 5 {
                    let first = (r.next() % 14) as u32;
                    let n = 1 + (r.next() % 3) as u32;
                    for u in first..(first + n).min(16) {
                        mask |= 1 << u;
                    }
                }
                g.armed = ALL & !mask;
                g.hot = mask;
                g.hashed = mask;
                for u in 0..N {
                    g.hashes[u] = r.next();
                    g.age[u] = 1000;
                }
                inner.c.hot_units += u64::from(mask.count_ones());
                inner.hot_pages.insert(p);
                hot_pages.push(p);
            }
            inner.pages.map.insert(p, g);
        }
    }
    hot_pages.sort_unstable();
    (t, hot_pages)
}

/// The hot runs of `pages` as the pre-judge hashes them: unchanged, but
/// every `change_every`-th run with a new hash.
fn prehashed(t: &GuardTable, pages: &[PhysPage], change_every: usize) -> Vec<Option<PrehashedRun>> {
    let inner = t.lock();
    let mut out = Vec::new();
    for &p in pages {
        let g = &inner.pages.map[&p];
        for_each_unit_run(g.hot & !g.armed, |first, n| {
            let mut hashes = [0u64; N];
            hashes[first as usize..(first + n) as usize]
                .copy_from_slice(&g.hashes[first as usize..(first + n) as usize]);
            if change_every != 0 && out.len() % change_every == 0 {
                hashes[first as usize] ^= 1;
            }
            out.push(Some(PrehashedRun {
                run: PhysRange {
                    page: p,
                    offset: first * UNIT,
                    len: n * UNIT,
                },
                first: first as u8,
                end: (first + n) as u8,
                partial: 0,
                hashes,
            }));
        });
    }
    out
}

/// The pre-judge's verdicts and the table's state are the same with the
/// prefetch on and off, over unchanged, changed, partial, `None` and
/// unknown-page runs, with the streak counted or not.
#[test]
fn h20_pf_prejudge_is_the_old_walk_exactly() {
    for streak in [false, true] {
        let (a, pages) = table(4000, 300, 0x51);
        let (b, _) = table(4000, 300, 0x51);
        a.force_hot_pf(false);
        b.force_hot_pf(true);
        for t in [&a, &b] {
            t.force_hot_rearm(streak, 4, 512);
        }
        let mut runs = prehashed(&a, &pages, 9);
        // A run on a page the table does not hold, a partial one, a `None`.
        let mut odd = runs[3].unwrap();
        odd.run.page = PhysPage {
            section: SectionId(99),
            page: 1,
        };
        runs.insert(5, Some(odd));
        let mut part = runs[7].unwrap();
        part.partial = 1;
        runs.insert(8, Some(part));
        runs.insert(11, None);
        let (mut va, mut vb) = (Vec::new(), Vec::new());
        for _ in 0..3 {
            a.prejudge_hot_into(&runs, &mut va);
            b.prejudge_hot_into(&runs, &mut vb);
            assert_eq!(va, vb, "the verdicts");
        }
        assert!(va.contains(&Prejudged::Kept) && va.contains(&Prejudged::Changed));
        assert!(va.contains(&Prejudged::Other));
        assert_eq!(a.counters().same_value_drops, b.counters().same_value_drops);
        for &p in &pages {
            let (ia, ib) = (a.lock(), b.lock());
            let (ga, gb) = (&ia.pages.map[&p], &ib.pages.map[&p]);
            assert_eq!(
                (ga.hot, ga.armed, ga.hashed, ga.hashes, ga.streak),
                (gb.hot, gb.armed, gb.hashed, gb.hashes, gb.streak)
            );
        }
    }
}

/// Pushes a 64 MiB buffer through the caches (another core's work between
/// two releases).
fn evict(buf: &mut [u8]) {
    for i in (0..buf.len()).step_by(64) {
        buf[i] = buf[i].wrapping_add(1);
    }
    black_box(&buf);
}

fn median(mut v: Vec<u64>) -> u64 {
    v.sort_unstable();
    v[v.len() / 2]
}

/// H20 microbenchmark: `prejudge_hot_into` over ~700 hot pages (~2,300
/// units, the city-drive carry) in a 400k-page table, prefetch off and
/// on, with the caches cold (64 MiB pushed through between calls) and warm.
#[test]
#[ignore]
fn h20_bench_prejudge_hot_into() {
    let (t, pages) = table(400_000, 700, 0xabc);
    let runs = prehashed(&t, &pages, 30);
    let units: u64 = runs
        .iter()
        .flatten()
        .map(|r| u64::from(r.end - r.first))
        .sum();
    let mut buf = vec![0u8; 64 << 20];
    let mut out = Vec::new();
    for cold in [true, false] {
        let mut ns = [Vec::new(), Vec::new()];
        for i in 0..60 {
            let on = i % 2 == 1;
            t.force_hot_pf(on);
            if cold {
                evict(&mut buf);
            } else {
                t.prejudge_hot_into(&runs, &mut out);
            }
            let t0 = Instant::now();
            t.prejudge_hot_into(&runs, &mut out);
            ns[usize::from(on)].push(t0.elapsed().as_nanos() as u64);
            black_box(&out);
        }
        let (off, on) = (median(ns[0].clone()), median(ns[1].clone()));
        println!(
            "h20 prejudge_hot_into {}: {} runs {} units {} pages: off {:.1} us ({:.0} ns/run), \
             on {:.1} us ({:.0} ns/run), {:.2}x",
            if cold { "cold" } else { "warm" },
            runs.len(),
            units,
            pages.len(),
            off as f64 / 1e3,
            off as f64 / runs.len() as f64,
            on as f64 / 1e3,
            on as f64 / runs.len() as f64,
            off as f64 / on as f64
        );
    }
}
