//! The release's memory half in a streaming surge (`drive-heavy`, 25..50 s):
//! microbenchmarks of `begin`'s and `arm`'s parts, `#[ignore]`d. By name in a
//! release test build: `p99_bench_ --ignored --nocapture --test-threads=1`.

use super::p99::NAME_COVER;
use super::*;
use crate::guard::Protect;
use crate::{Backing, SectionId};

const BASE: u64 = 1 << 34;

fn pg(n: u32) -> PhysPage {
    PhysPage {
        section: SectionId(1),
        page: n,
    }
}

fn bk(n: u32) -> Backing {
    Backing {
        block: 1 + n / 1024,
        page: n % 1024,
    }
}

struct NoOs;
impl Protector for NoOs {
    fn protect(&self, _: &[GuardOp]) {}
}

fn percentiles(name: &str, mut us: Vec<f64>) {
    us.sort_by(f64::total_cmp);
    let at = |p: f64| us[((us.len() - 1) as f64 * p) as usize];
    println!(
        "{name}: p50 {:.1} us, p95 {:.1} us, p99 {:.1} us, max {:.1} us",
        at(0.5),
        at(0.95),
        at(0.99),
        at(1.0)
    );
}

/// 17 releases a frame, each naming the same `pages` backed pages: the names
/// and the take, the worst release of a frame over 320 frames.
#[test]
#[ignore]
fn p99_bench_names_and_take() {
    for pages in [16_384u32, 65_536, 131_072] {
        let t = crate::page::PageTable::new(Range::new(BASE, u64::from(pages) * PAGE));
        for p in 0..pages {
            t.map(BASE + u64::from(p) * PAGE, pg(p));
        }
        let all = Range::new(BASE, u64::from(pages) * PAGE);
        t.name(all);
        let back = t.take_newly_named(0).back;
        let e: Vec<_> = back.iter().map(|&p| (p, bk(p.page))).collect();
        t.set_backings_many(&e, |_, _, _| {});
        t.take_binds();
        let mut worst = Vec::new();
        for frame in 1..=320u32 {
            let mut w = 0f64;
            for _ in 0..17 {
                let t0 = std::time::Instant::now();
                t.start_frame(frame);
                t.name(all);
                std::hint::black_box(t.take_newly_named(frame));
                w = w.max(t0.elapsed().as_secs_f64() * 1e6);
            }
            if frame > 32 {
                worst.push(w);
            }
        }
        percentiles(&format!("{pages} pages, worst release of a frame"), worst);
    }
}

/// As [`p99_bench_names_and_take`], with one release in 17 of the frame
/// before (a list the other queue held over the frame's end): what the names
/// and the takes of a whole frame cost, staggered and not.
#[test]
#[ignore]
fn p99_bench_take_with_queues_a_frame_apart() {
    for (stagger, late) in [(false, false), (false, true), (true, false), (true, true)] {
        let pages = 65_536u32;
        let t = crate::page::PageTable::new(Range::new(BASE, u64::from(pages) * PAGE));
        t.force_done_rule(16, stagger);
        for p in 0..pages {
            t.map(BASE + u64::from(p) * PAGE, pg(p));
        }
        let all = Range::new(BASE, u64::from(pages) * PAGE);
        t.name(all);
        let back = t.take_newly_named(0).back;
        let e: Vec<_> = back.iter().map(|&p| (p, bk(p.page))).collect();
        t.set_backings_many(&e, |_, _, _| {});
        t.take_binds();
        let mut us = Vec::new();
        let mut stamped = 0u64;
        for frame in 1..=320u32 {
            let t0 = std::time::Instant::now();
            for k in 0..17 {
                let f = if late && k == 2 { frame - 1 } else { frame };
                t.start_frame(f);
                t.name(all);
                let n = t.take_newly_named(f).stamped;
                if frame > 32 {
                    stamped += u64::from(n);
                }
            }
            if frame > 32 {
                us.push(t0.elapsed().as_secs_f64() * 1e6);
            }
        }
        let mean = us.iter().sum::<f64>() / us.len() as f64;
        percentiles(
            &format!(
                "stagger={stagger} late={late}: mean {mean:.0} us, {} looked up a frame",
                stamped / us.len() as u64
            ),
            us,
        );
    }
}

/// The arm of a streaming burst: `n` newly backed pages, each its own view,
/// at `VP_US` a protection change. How long the submitting thread is in the
/// arm before it can go on, and the longest a title thread that faults on
/// one of the pages (its protect shard) waits meanwhile.
#[test]
#[ignore]
fn p99_bench_arm_of_a_burst() {
    const VP_US: u64 = 8;
    struct Slow;
    impl Protector for Slow {
        fn protect(&self, ops: &[GuardOp]) {
            let t = std::time::Instant::now();
            while t.elapsed().as_micros() < u128::from(VP_US * ops.len() as u64) {
                std::hint::spin_loop();
            }
        }
    }
    for n in [1000u32, 3600] {
        for async_ in [false, true] {
            let (mut arm, mut all, mut fault) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..20 {
                let e = Engine::new(Range::new(BASE, u64::from(n) * PAGE));
                e.set_protector(Box::new(Slow));
                for p in 0..n {
                    e.map(BASE + u64::from(p) * PAGE, pg(p));
                }
                let named = [Range::new(BASE, u64::from(n) * PAGE)];
                let plan = e.begin_submission(1, &named);
                let b: Vec<_> = plan.back.iter().map(|&p| (p, bk(p.page))).collect();
                e.backed_many(&b);
                let over = std::sync::atomic::AtomicBool::new(false);
                std::thread::scope(|s| {
                    let title = s.spawn(|| {
                        let (mut worst, mut k) = (0f64, 0);
                        while !over.load(std::sync::atomic::Ordering::Relaxed) {
                            k = (k + 7) % n;
                            let t = std::time::Instant::now();
                            drop(e.lock_protect_page(pg(k)));
                            worst = worst.max(t.elapsed().as_secs_f64() * 1e6);
                            std::thread::sleep(std::time::Duration::from_micros(20));
                        }
                        worst
                    });
                    std::thread::sleep(std::time::Duration::from_micros(300));
                    let t = std::time::Instant::now();
                    if async_ {
                        let ops = e.arm_split_fresh(&plan, true).expect("newly backed");
                        let helper = s.spawn({
                            let e = &e;
                            move || e.arm_protect(&ops)
                        });
                        arm.push(t.elapsed().as_secs_f64() * 1e6);
                        helper.join().unwrap();
                    } else {
                        let ops = e.arm_split_backed(&plan, true).expect("newly backed");
                        arm.push(t.elapsed().as_secs_f64() * 1e6);
                        e.arm_protect(&ops);
                    }
                    all.push(t.elapsed().as_secs_f64() * 1e6);
                    over.store(true, std::sync::atomic::Ordering::Relaxed);
                    fault.push(title.join().unwrap());
                });
            }
            let side = format!("{n} pages, on the helper={async_}");
            percentiles(&format!("{side}: the submitting thread in the arm"), arm);
            percentiles(&format!("{side}: until every page is protected"), all);
            percentiles(&format!("{side}: a fault's longest wait"), fault);
        }
    }
}

/// `take_unkept` with `kept` hot runs, half of them re-armed by the arm.
#[test]
#[ignore]
fn p99_bench_take_unkept() {
    for n in [512u32, 1024, 2048, 4096] {
        let e = Engine::new(Range::new(BASE, 64 * PAGE));
        let run = |k: u32| PhysRange {
            page: pg(k / 8),
            offset: (k % 8) * 2 * UNIT,
            len: UNIT,
        };
        let mut us = Vec::new();
        for _ in 0..200 {
            let mut plan = e.begin_submission(1, &[]);
            plan.hot_kept = (0..n).map(run).collect();
            plan.push.runs = (0..500u32)
                .map(|k| PhysRange {
                    offset: UNIT,
                    ..run(k * 8)
                })
                .collect();
            locked(&e.carry).unkept = (0..n).filter(|k| k % 2 == 0).map(run).collect();
            let t0 = std::time::Instant::now();
            e.take_unkept(&mut plan);
            us.push(t0.elapsed().as_secs_f64() * 1e6);
            assert_eq!(plan.hot_kept.len() as u32, n / 2);
        }
        percentiles(&format!("take_unkept, {n} kept"), us);
    }
}

/// `give_back_parked`: `n` pages unmapped since the last release given back
/// at once, then the pass over `n` parked card-owned pages.
#[test]
#[ignore]
fn p99_bench_give_back_parked() {
    for n in [256u32, 1024, 4096] {
        let (mut gave, mut card) = (Vec::new(), Vec::new());
        for _ in 0..30 {
            for owned in [false, true] {
                let e = Engine::new(Range::new(BASE, u64::from(n) * PAGE));
                e.set_protector(Box::new(NoOs));
                let all = Range::new(BASE, u64::from(n) * PAGE);
                for p in 0..n {
                    e.map(BASE + u64::from(p) * PAGE, pg(p));
                }
                let plan = e.begin_submission(1, &[all]);
                let b: Vec<_> = plan.back.iter().map(|&p| (p, bk(p.page))).collect();
                e.backed_many(&b);
                e.arm(&plan);
                if owned {
                    e.end_submission(&[all], GpuEpoch([1, 0, 0]));
                }
                // Other pages at the same addresses: the first ones' backings
                // park once theirs are bound there.
                let maps: Vec<_> = (0..n)
                    .map(|p| (BASE + u64::from(p) * PAGE, pg(n + p)))
                    .collect();
                e.map_many(&maps);
                assert!(e.pages.parked_any());
                locked(&e.carry).hot = (0..1000)
                    .map(|k| PhysRange {
                        page: pg(1 << 20 | k),
                        offset: 0,
                        len: UNIT,
                    })
                    .collect();
                let t0 = std::time::Instant::now();
                let g = e.give_back_parked();
                let us = t0.elapsed().as_secs_f64() * 1e6;
                if owned {
                    assert!(g.is_empty());
                    card.push(us);
                } else {
                    assert_eq!(g.len() as u32, n);
                    gave.push(us);
                }
            }
        }
        percentiles(&format!("{n} parked, given back"), gave);
        percentiles(&format!("{n} parked, card-owned (every release)"), card);
    }
}

/// `begin_submission`'s parts in a release that names as the drive does:
/// `lists` lists, each with small buffers and textures, some of them the same
/// as the lists before, and a few root views that run to the end of a GiBs long
/// home; title writes to 300 pages. 65,536 pages mapped and backed, 17 releases
/// a frame. `VICTORY_MEM_NAME_COVER` and `VICTORY_MEM_TAKE_DENSE` off and on.
/// The first release of a frame renews the stamps (p95).
#[test]
#[ignore]
fn p99_bench_begin_parts() {
    let pages = 65_536u32;
    let all = Range::new(BASE, u64::from(pages) * PAGE);
    for (lists, broad) in [(8u64, 0u64), (8, 12), (24, 12)] {
        for on in [false, true] {
            let e = Engine::new(all);
            e.pages.force_done_rule(16, true);
            e.set_protector(Box::new(NoOs));
            let maps: Vec<_> = (0..pages)
                .map(|p| (BASE + u64::from(p) * PAGE, pg(p)))
                .collect();
            e.map_many(&maps);
            let plan = e.begin_submission(1, &[all]);
            let b: Vec<_> = plan.back.iter().map(|&p| (p, bk(p.page))).collect();
            e.backed_many(&b);
            e.arm(&plan);
            let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
            let mut parts: [Vec<f64>; 7] = Default::default();
            for release in 0..17 * 48u32 {
                let mut named = Vec::new();
                for _ in 0..lists {
                    for _ in 0..120 {
                        let at = rng.next(4096) * 0x9100;
                        named.push(Range::new(BASE + at, 256 + rng.next(256 << 10)));
                    }
                    for _ in 0..broad {
                        let at = BASE + rng.next(64) * PAGE;
                        named.push(Range::new(at, all.end - at));
                    }
                }
                for _ in 0..300 {
                    let run = PhysRange {
                        page: pg(rng.next(8192) as u32),
                        offset: rng.next(16) as u32 * UNIT,
                        len: UNIT,
                    };
                    e.log.record_phys(&[run], Producer::Guard);
                }
                NAME_COVER.set(Some(on));
                crate::page::TAKE_DENSE.set(Some(on));
                let t0 = std::time::Instant::now();
                std::hint::black_box(e.begin_submission(2 + release / 17, &named));
                parts[6].push(t0.elapsed().as_secs_f64() * 1e6);
                NAME_COVER.set(None);
                crate::page::TAKE_DENSE.set(None);
                for (v, ns) in parts.iter_mut().zip(BEGIN_SUB_LAST.get()) {
                    v.push(ns as f64 / 1e3);
                }
            }
            println!("{lists} lists, {broad} root views each, cover and dense {on}");
            for (v, name) in parts
                .into_iter()
                .zip(BEGIN_SUB_NAMES.iter().chain(&["begin"]))
            {
                percentiles(&format!("  {name}"), v);
            }
        }
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

/// Random maps, unmaps, names (wide ones among them), releases, reclaims and
/// moves of backings: with and without `VICTORY_MEM_NAME_COVER` and
/// `VICTORY_MEM_TAKE_DENSE`, each release backs the same pages, and every page
/// is last named in the same frame.
#[test]
fn p99_begin_answers_the_same_with_the_cover_and_the_dense_take() {
    const N: u64 = 512;
    let all = Range::new(BASE, N * PAGE);
    let seeds = if cfg!(debug_assertions) { 2u64 } else { 6u64 };
    let steps = if cfg!(debug_assertions) {
        150u32
    } else {
        600u32
    };
    for seed in 1..=seeds {
        let engines = [false, true].map(|on| {
            let e = Engine::new(all);
            e.pages.force_done_rule(4, true);
            (on, e)
        });
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (seed << 20));
        let (mut next, mut moves) = (0u32, 0);
        for step in 0..steps {
            let frame = 1 + step / 5;
            let ops: Vec<_> = (0..rng.next(12))
                .map(|_| (rng.next(3), rng.next(N), rng.next(N + 100) as u32))
                .collect();
            // Some reach past the window's end.
            let named: Vec<Range> = (0..rng.next(20))
                .map(|k| {
                    let at = BASE + rng.next(N) * PAGE + rng.next(PAGE);
                    let most = if k % 5 == 0 { N * PAGE } else { 3 * PAGE };
                    Range::new(at, 1 + rng.next(most))
                })
                .collect();
            let (reclaim, pick) = (step % 7 == 0, pg(rng.next(N + 100) as u32));
            let got = engines.each_ref().map(|(on, e)| {
                NAME_COVER.set(Some(*on));
                crate::page::TAKE_DENSE.set(Some(*on));
                for &(what, i, page) in &ops {
                    let va = BASE + i * PAGE;
                    if what == 0 {
                        e.pages.unmap(va);
                    } else {
                        e.pages.map(va, pg(page));
                    }
                }
                let plan = e.begin_submission(frame, &named);
                NAME_COVER.set(None);
                crate::page::TAKE_DENSE.set(None);
                // Some in blocks past the dense tables' reach.
                let back: Vec<_> = (plan.back.iter().zip(next..))
                    .map(|(&p, k)| {
                        let from = if k % 9 == 0 { 1 << 17 } else { 1 };
                        let to = Backing {
                            block: from + k / 64,
                            page: k % 64,
                        };
                        (p, to)
                    })
                    .collect();
                e.backed_many(&back);
                let took = if reclaim {
                    e.pages.clear_backing(&e.pages.cold(frame, 6, 40))
                } else {
                    Vec::new()
                };
                let moved = e.pages.backing(pick).is_some_and(|from| {
                    let to = Backing {
                        block: 1 << 15,
                        page: step,
                    };
                    let done = e.pages.move_backings(&[(pick, from, to)])[0];
                    if done {
                        e.pages.end_move(&[from]);
                    }
                    done
                });
                let mut ages: Vec<_> = (e.pages.backed_snapshot().0.iter())
                    .map(|&(p, age, ..)| (p, age))
                    .collect();
                ages.sort_unstable();
                let binds = e.pages.take_binds();
                (plan.back, plan.unmapped_named, took, moved, ages, binds)
            });
            next += got[0].0.len() as u32;
            moves += u32::from(got[0].3);
            assert_eq!(got[0], got[1], "seed {seed}, step {step}");
        }
        let min_next = if cfg!(debug_assertions) { 75 } else { 300 };
        let min_moves = if cfg!(debug_assertions) { 5 } else { 20 };
        assert!(
            next > min_next && moves > min_moves,
            "{next} backed, {moves} moved"
        );
        let outside = engines.each_ref().map(|(_, e)| e.pages.counters().outside);
        assert!(outside[0] == outside[1] && outside[0] > 0);
    }
}

/// The merge is the old insertions, one by one, equal places included.
#[test]
fn p99_merge_unkept_is_the_insertions_one_by_one() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for _ in 0..2000 {
        let mut run = || PhysRange {
            page: pg(rng.next(6) as u32),
            offset: rng.next(4) as u32 * UNIT,
            len: (1 + rng.next(3) as u32) * UNIT,
        };
        let mut runs: Vec<_> = (0..12).map(|_| run()).collect();
        runs.sort_by_key(|r| (r.page, r.offset));
        let back: Vec<_> = (0..8).map(|_| run()).collect();
        let mut want = runs.clone();
        for &r in &back {
            let at = want.partition_point(|p| (p.page, p.offset) < (r.page, r.offset));
            want.insert(at, r);
        }
        p99::merge_unkept(&mut runs, back);
        assert_eq!(runs, want);
    }
}

/// The name bits kept a frame, cleared as before and staggered: after every
/// take each mapped page the release named is backed, whatever is mapped,
/// remapped, unmapped or reclaimed between, and none is asked for twice; a page named every
/// frame is never stamped more than a stride ago; and no frame but the first
/// looks more than its share of the pages up again.
#[test]
fn p99_staggered_done_bits_back_every_named_page_and_keep_stamps_fresh() {
    const STRIDE: u32 = 4;
    const N: u32 = 64 * 16;
    let window = Range::new(BASE, u64::from(N) * PAGE);
    let tables = [(1, false), (STRIDE, false), (STRIDE, true)].map(|(stride, stagger)| {
        let t = crate::page::PageTable::new(window);
        t.force_done_rule(stride, stagger);
        t
    });
    let va = |p: u64| BASE + p * PAGE;
    for t in &tables {
        for p in 0..N {
            t.map(va(u64::from(p)), pg(p));
        }
    }
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let mut made = 0u32;
    let mut frame = 7u32;
    for step in 0..600u32 {
        // Mostly the next frame, now and then a jump, once back to the start.
        frame = match step {
            300 => 2,
            _ if rng.next(20) == 0 => frame + rng.next(11) as u32,
            _ => frame + 1,
        };
        for release in 0..3 {
            for _ in 0..rng.next(3) {
                let (at, page, kind) =
                    (rng.next(N.into()), rng.next(2 * u64::from(N)), rng.next(4));
                for t in &tables {
                    match kind {
                        0 => drop(t.unmap(va(at))),
                        1 => drop(t.clear_backing(&[pg(page as u32)])),
                        _ => drop(t.map(va(at), pg(page as u32))),
                    }
                }
            }
            let part = Range::new(va(rng.next(N.into())), PAGE);
            let named = if release == 0 { window } else { part };
            for (k, t) in tables.iter().enumerate() {
                t.start_frame(frame);
                t.name(named);
                let back = t.take_newly_named(frame).back;
                assert!(t.backed_pages(&back).iter().all(|b| !b));
                let entries: Vec<_> = back
                    .iter()
                    .map(|&p| {
                        made += 1;
                        (p, bk(made))
                    })
                    .collect();
                t.set_backings_many(&entries, |_, _, ok| assert!(ok));
                let shown: Vec<_> = t.resolve(named).iter().map(|r| r.page).collect();
                assert!(
                    t.backed_pages(&shown).iter().all(|b| *b),
                    "frame {frame}, table {k}: a named page is not backed"
                );
                if release == 0 {
                    // Every mapped page was named just now.
                    for p in t.cold(frame, STRIDE, usize::MAX) {
                        assert!(t.aliases(p).is_empty(), "frame {frame}: {p:?} went stale");
                    }
                }
            }
        }
    }
    // Steady: each frame stamps its share.
    for _ in 0..2 * STRIDE {
        frame += 1;
        let t = &tables[2];
        t.start_frame(frame);
        t.name(window);
        let n = t.take_newly_named(frame).stamped;
        assert!(n <= N / STRIDE + 64, "{n} pages looked up in one frame");
    }
}

/// Releases of two queues a frame or a few apart: a release of an earlier
/// frame looks nothing up again, and the pages stay fresh; a frame far back
/// (the count started again) still clears every bit.
#[test]
fn p99_a_release_of_an_earlier_frame_clears_no_done_bits() {
    const STRIDE: u32 = 16;
    const N: u32 = 64 * 64;
    let window = Range::new(BASE, u64::from(N) * PAGE);
    let t = crate::page::PageTable::new(window);
    t.force_done_rule(STRIDE, true);
    for p in 0..N {
        t.map(BASE + u64::from(p) * PAGE, pg(p));
    }
    let take = |frame: u32| {
        t.start_frame(frame);
        t.name(window);
        t.take_newly_named(frame)
    };
    let e: Vec<_> = take(1).back.iter().map(|&p| (p, bk(p.page))).collect();
    assert_eq!(e.len() as u32, N);
    t.set_backings_many(&e, |_, _, ok| assert!(ok));
    assert_eq!(take(1).stamped, N);
    for frame in 2..200u32 {
        let mut looked = 0;
        for f in [frame, frame - 1, frame, frame.saturating_sub(5), frame] {
            looked += take(f).stamped;
        }
        assert_eq!(looked, N / STRIDE, "frame {frame}");
        assert!(t.cold(frame, STRIDE + 5, usize::MAX).is_empty());
    }
    assert_eq!(take(3).stamped, N, "the frame count started again");
}

type Os = std::sync::Arc<Mutex<std::collections::HashMap<(PhysPage, u32), Protect>>>;
/// The protection each unit was last given.
struct Rec(Os);
impl Protector for Rec {
    fn protect(&self, ops: &[GuardOp]) {
        let mut os = locked(&self.0);
        for o in ops {
            for u in (0..16).filter(|u| o.units & (1 << u) != 0) {
                os.insert((o.page, u), o.to);
            }
        }
    }
}

/// A release that newly backs pages, armed in two parts, against `arm`: the
/// same protection at every unit, the same guard table and carry; the newly
/// backed pages are protected when the call returns, and their protect
/// shards are free while the rest is still to do.
#[test]
fn p99_an_arm_split_with_newly_backed_pages_is_the_arm() {
    const N: u32 = 96;
    let make = || {
        let e = Engine::new(Range::new(BASE, 2 * u64::from(N) * PAGE));
        let os = Os::default();
        e.set_protector(Box::new(Rec(os.clone())));
        for p in 0..N {
            e.map(BASE + u64::from(p) * PAGE, pg(p));
        }
        (e, os)
    };
    let sides = [make(), make(), make()];
    let mut rng = Rng(0xdead_beef_cafe_f00d);
    let (mut splits, mut rests, mut fresh) = (0, 0, 0);
    for frame in 1..=200u32 {
        let stores: Vec<_> = (0..12)
            .map(|k| {
                let busy = k < 4;
                let p = if busy { k } else { rng.next(N.into()) as u32 };
                (pg(p), if busy { 3 } else { rng.next(16) as u32 } * UNIT)
            })
            .collect();
        // The named part of the pages grows: most releases back some.
        let named = [Range::new(BASE, u64::from((frame / 2 + 1).min(N)) * PAGE)];
        for (i, (e, os)) in sides.iter().enumerate() {
            for &(p, at) in &stores {
                if e.guards
                    .tracked_units(p)
                    .is_some_and(|(_, armed)| armed & (1 << (at / UNIT)) != 0)
                {
                    e.on_touch(p, at, true);
                }
            }
            let plan = e.begin_submission(frame, &named);
            let back: Vec<_> = plan.back.iter().map(|&p| (p, bk(p.page))).collect();
            e.backed_many(&back);
            if i == 0 {
                e.arm(&plan);
            } else if i == 2
                && let Some(ops) = e.arm_split_fresh(&plan, true)
            {
                fresh += ops.fresh().len();
                assert_eq!(ops.fresh().len(), back.len());
                // Step by step: what a step covers is protected, with every
                // shard free again but the ones of the pages under way.
                e.arm_protect_steps(&ops, &mut |k| {
                    for p in &ops.fresh()[..k] {
                        assert!(
                            (0..16).all(|u| locked(os).get(&(*p, u)) == Some(&Protect::WriteGuard))
                        );
                    }
                    assert!(e.protect.iter().all(|m| m.try_lock().is_ok()));
                });
            } else if let Some(rest) = e.arm_split_backed(&plan, true) {
                splits += 1;
                rests += rest.ops().len();
                for &(p, _) in &back {
                    assert!((0..16).all(|u| locked(os).get(&(p, u)) == Some(&Protect::WriteGuard)));
                    assert!(rest.ops().iter().all(|o| o.page != p));
                }
                assert!(e.protect.iter().all(|m| m.try_lock().is_ok()));
                e.arm_protect(&rest);
            } else {
                assert!(back.is_empty());
                let ops = e.arm_split(&plan, true).expect("no page newly backed");
                e.arm_protect(&ops);
            }
        }
        let (a, oa) = &sides[0];
        for (b, ob) in &sides[1..] {
            assert_eq!(*locked(oa), *locked(ob), "frame {frame}");
            assert_eq!(locked(&a.carry).hot, locked(&b.carry).hot, "frame {frame}");
            for p in (0..N).map(pg) {
                assert_eq!(
                    a.guards.hot_state(p),
                    b.guards.hot_state(p),
                    "frame {frame}"
                );
            }
        }
    }
    assert!(fresh as u32 >= N, "{fresh} pages armed off the thread");
    assert!(splits > 50 && rests > 50, "{splits} splits, {rests} ops");
}

/// A section dropped while its newly backed pages wait for the helper: the
/// ones armed are forgotten, the rest are never armed, and the other
/// section's pages are.
#[test]
fn p99_a_section_dropped_under_an_arm_leaves_no_guard() {
    const N: u32 = 3 * p99::ARM_CHUNK as u32;
    let e = Engine::new(Range::new(BASE, 2 * u64::from(N) * PAGE));
    let os = Os::default();
    e.set_protector(Box::new(Rec(os.clone())));
    let other = |n: u32| PhysPage {
        section: SectionId(2),
        page: n,
    };
    for p in 0..N {
        e.map(BASE + 2 * u64::from(p) * PAGE, pg(p));
        e.map(BASE + (2 * u64::from(p) + 1) * PAGE, other(p));
    }
    let plan = e.begin_submission(1, &[Range::new(BASE, 2 * u64::from(N) * PAGE)]);
    let mut n = 0;
    let back: Vec<_> = plan
        .back
        .iter()
        .map(|&p| {
            n += 1;
            (p, bk(n))
        })
        .collect();
    assert_eq!(n, 2 * N);
    e.backed_many(&back);
    let ops = e.arm_split_fresh(&plan, true).expect("newly backed");
    let mut armed = 0;
    e.arm_protect_steps(&ops, &mut |k| {
        if armed == 0 && k > 0 {
            armed = k;
            assert!(e.guards.tracked(pg(0)).is_some());
            assert_eq!(e.drop_section(SectionId(1)).len() as u32, N);
        }
    });
    assert!((1..N as usize).contains(&armed), "{armed} at first");
    for p in 0..N {
        assert_eq!(
            e.guards.tracked(pg(p)),
            None,
            "page {p} of the section gone"
        );
        assert_eq!(e.guards.tracked(other(p)), Some(Protect::WriteGuard));
        assert_eq!(locked(&os).get(&(other(p), 0)), Some(&Protect::WriteGuard));
    }
}
