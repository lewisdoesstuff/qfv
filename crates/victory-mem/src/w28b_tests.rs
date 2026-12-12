//! Wave 28B's tests ([`crate::w28b`]): each cut gives the path it replaces'
//! answer exactly, over random worlds and streams, and across flips of the
//! switch on one table or log (the A/B by lap):
//! - the drain with the texture-region filter gives the same batch;
//! - the texture index's region bits are its buckets, through watches and
//!   forgets;
//! - `after_push` and `judge_prehashed_opt` with the page entry reused give
//!   the same ops, hot runs, verdicts, protections and counters;
//! - an arm split into its table step and its protect (on another thread)
//!   protects what `arm` protects.

use crate::engine::{Engine, Protector};
use crate::guard::{GuardOp, GuardTable, Hit, Protect, UNIT};
use crate::log::WriteLog;
use crate::texidx::TextureIndex;
use crate::w23b_tests::{POOL, Rng, World, ph, record, same, world, writes};
use crate::{PAGE, PhysPage, PhysRange, Range, TextureId};
use std::sync::{Arc, Mutex};

/// The filtered drain's batch is the unfiltered one's, exactly, over the
/// random worlds of Wave 23B's tests (textures over all three classes, some
/// spanning regions), drained at random points; and the filter is not
/// vacuous (alias ranges are left out).
#[test]
fn w28b_texture_filter_drain_is_the_fast_drain_exactly() {
    let (mut dirty, mut pushes) = (0usize, 0usize);
    let before =
        crate::w28b::C[1][crate::w28b::C_TEX_SKIPPED].load(std::sync::atomic::Ordering::Relaxed);
    for seed in 1..=40u64 {
        let textures = seed % 4 != 0;
        let (wa, wb) = (world(seed, textures), world(seed, textures));
        let (la, lb) = (WriteLog::new(), WriteLog::new());
        let ws = writes(seed, 400 + (seed as usize % 7) * 150, 300);
        let mut rng = Rng(seed * 11 + 5);
        for (i, x) in ws.iter().enumerate() {
            assert_eq!(record(&wa, &la, x), record(&wb, &lb, x));
            if rng.chance(3) || i + 1 == ws.len() {
                let a = la.drain_fast_as(&wa.ranges, &wa.pages, &wa.tex, false);
                let b = lb.drain_fast_as(&wb.ranges, &wb.pages, &wb.tex, true);
                same(&a, &b, &format!("seed {seed} at write {i}"));
                dirty += b.dirty_textures.len();
                pushes += b.pushes.len();
            }
        }
        assert_eq!(
            wa.ranges.all_counters(),
            wb.ranges.all_counters(),
            "arena counters, seed {seed}"
        );
    }
    let skipped =
        crate::w28b::C[1][crate::w28b::C_TEX_SKIPPED].load(std::sync::atomic::Ordering::Relaxed);
    assert!(dirty > 1000 && pushes > 1000, "{dirty} {pushes}");
    assert!(skipped > before, "some alias ranges were left out");
}

/// Textures watched over regions next to and across the written pages'
/// aliases, some forgotten and watched again between drains: the filtered
/// and unfiltered drains agree, and the region bits stay the buckets.
#[test]
fn w28b_texture_filter_follows_watches_and_forgets() {
    for seed in 50..=70u64 {
        let (wa, wb) = (world(seed, true), world(seed, true));
        let (la, lb) = (WriteLog::new(), WriteLog::new());
        let mut rng = Rng(seed * 3 + 1);
        let mut next_id = 10_000u32;
        let mut live: Vec<TextureId> = Vec::new();
        for (i, x) in writes(seed, 1200, 300).iter().enumerate() {
            record(&wa, &la, x);
            record(&wb, &lb, x);
            if i % 50 == 49 {
                // Churn: a few textures come and go, over class B pages.
                for _ in 0..4 {
                    if rng.chance(50) && !live.is_empty() {
                        let t = live.swap_remove(rng.below(live.len() as u64) as usize);
                        wa.tex.forget(t);
                        wb.tex.forget(t);
                    } else {
                        let start = POOL.start + rng.below(300 * PAGE);
                        let len = 1 + rng.below(3 * PAGE);
                        let t = TextureId(next_id);
                        next_id += 1;
                        wa.tex.watch(t, Range::new(start, len));
                        wb.tex.watch(t, Range::new(start, len));
                        live.push(t);
                    }
                }
                wb.tex.check_any();
                let a = la.drain_fast_as(&wa.ranges, &wa.pages, &wa.tex, false);
                let b = lb.drain_fast_as(&wb.ranges, &wb.pages, &wb.tex, true);
                same(&a, &b, &format!("seed {seed} at {i}"));
            }
        }
    }
}

/// The region bits are exactly the buckets' regions after any mix of
/// watches (new and again), forgets and empty extents; above 2^37 every
/// address is "maybe".
#[test]
fn w28b_texture_region_bits_are_the_buckets() {
    let t = TextureIndex::new();
    let mut rng = Rng(99);
    for k in 0..2000u32 {
        let id = TextureId(rng.below(300) as u32);
        match rng.below(5) {
            0 => t.forget(id),
            1 => t.watch(id, Range::new(0x10_0000 * u64::from(k % 7), 0)),
            _ => {
                let start = rng.below(1 << 30);
                t.watch(id, Range::new(start, 1 + rng.below(5 * PAGE)));
            }
        }
        if k % 100 == 0 {
            t.check_any();
        }
    }
    t.check_any();
    assert!(t.any_at(1 << 40), "past the bitmap: look it up");
}

// ---- after_push and judge ---------------------------------------------------

fn table(rest_us: u64, w28: bool) -> GuardTable {
    let t = GuardTable::new();
    t.set_card_rest_us(rest_us);
    t.force_w28b(w28);
    t.force_armed_finals(true);
    t
}

fn units_of(t: &GuardTable, pages: &[PhysPage]) -> Vec<Option<(Protect, u16)>> {
    pages.iter().map(|&p| t.tracked_units(p)).collect()
}

/// Two tables driven alike, one with the page entry reused across a page's
/// runs: the same ops and hot runs at every arm, the same verdicts at every
/// judge, the same protections, armed units and counters throughout; and
/// the reuse is not vacuous. Some rounds flip the second table's switch
/// (the A/B by lap).
#[test]
fn w28b_after_push_and_judge_reusing_the_entry_are_the_old_ones() {
    use crate::guard::PrehashedRun;
    let mut reused_any = false;
    // Rest off, and a rest so long that every recent fault rests.
    for rest_us in [0u64, 60_000_000] {
        for seed in 1..=12u64 {
            let (a, b) = (table(rest_us, false), table(rest_us, true));
            let mut rng = Rng(seed * 0x51 + rest_us);
            let pages: Vec<PhysPage> = (0..48u32).map(|p| ph(1 + p % 3, p)).collect();
            let mut sorted = pages.clone();
            sorted.sort_unstable();
            // Back every page (all armed).
            let (oa, ha) = a.after_push(&pages, &[]);
            let (ob, hb) = b.after_push(&pages, &[]);
            assert_eq!((oa, ha), (ob, hb));
            // Some pages get final-pending units.
            let fin: Vec<PhysRange> = pages
                .iter()
                .filter(|_| rng.chance(20))
                .map(|&page| PhysRange {
                    page,
                    offset: 0,
                    len: 4 * UNIT,
                })
                .collect();
            assert_eq!(a.mark_final_pending(&fin), b.mark_final_pending(&fin));
            let mut bytes = vec![0u8; PAGE as usize];
            for round in 0..60u32 {
                a.set_frame(round / 3);
                b.set_frame(round / 3);
                if round % 17 == 16 {
                    b.force_w28b(round % 2 == 0);
                }
                // Faults: stores on random units (some streams).
                for _ in 0..rng.below(80) {
                    let p = sorted[rng.below(sorted.len() as u64) as usize];
                    let off = rng.below(PAGE) as u32;
                    let (x, y) = (a.on_touch(p, off, true), b.on_touch(p, off, true));
                    assert_eq!(x, y, "fault on {p:?} at {off:#x}");
                }
                // Pushed runs: by page, several on some pages, whole units
                // and parts of units.
                let mut pushed: Vec<PhysRange> = Vec::new();
                for &p in &sorted {
                    if !rng.chance(40) {
                        continue;
                    }
                    for _ in 0..1 + rng.below(3) {
                        let u = rng.below(16) as u32;
                        let n = 1 + rng.below(16 - u64::from(u)) as u32;
                        let cut = if rng.chance(20) { 8 } else { 0 };
                        pushed.push(PhysRange {
                            page: p,
                            offset: u * UNIT + cut,
                            len: n * UNIT - cut,
                        });
                    }
                }
                let (oa, ha) = a.after_push(&[], &pushed);
                let (ob, hb) = b.after_push(&[], &pushed);
                assert_eq!(oa, ob, "ops, seed {seed} round {round}");
                assert_eq!(ha, hb, "hot runs, seed {seed} round {round}");
                reused_any |= pushed.windows(2).any(|w| w[0].page == w[1].page);
                // Judge the pushes (some with changed bytes, some skipped).
                let runs: Vec<Option<PrehashedRun>> = pushed
                    .iter()
                    .map(|&r| {
                        if rng.chance(5) {
                            return None;
                        }
                        let k = rng.below(64) as usize;
                        bytes[k] = bytes[k].wrapping_add(u8::from(rng.chance(30)));
                        let s = r.offset as usize;
                        Some(GuardTable::hash_run(r, &bytes[s..s + r.len as usize]))
                    })
                    .collect();
                let (mut ja, mut jb) = (Vec::new(), Vec::new());
                a.judge_prehashed_opt(&runs, &mut ja);
                b.judge_prehashed_opt(&runs, &mut jb);
                assert_eq!(ja, jb, "verdicts, seed {seed} round {round}");
                assert_eq!(units_of(&a, &pages), units_of(&b, &pages), "protections");
                assert_eq!(a.counters(), b.counters(), "counters");
            }
        }
    }
    assert!(reused_any);
}

// ---- the split arm ----------------------------------------------------------

/// The OS as a protector sees it: per (page, unit), the last protection set.
#[derive(Default)]
struct Os(Mutex<std::collections::BTreeMap<(PhysPage, u32), Protect>>);

struct P(Arc<Os>);

impl Protector for P {
    fn protect(&self, ops: &[GuardOp]) {
        let mut m = self.0.0.lock().unwrap();
        for op in ops {
            for u in 0..16 {
                if op.units & (1 << u) != 0 {
                    m.insert((op.page, u), op.to);
                }
            }
        }
    }
}

fn engine() -> (Engine, Arc<Os>) {
    let e = Engine::new(Range::new(POOL.start, 64 * PAGE));
    let os = Arc::new(Os::default());
    e.set_protector(Box::new(P(os.clone())));
    for p in 0..8u32 {
        e.map(POOL.start + u64::from(p) * PAGE, ph(1, p));
    }
    (e, os)
}

/// One submission's names, binds and backings, as a release makes them.
fn submit(e: &Engine, frame: u32, named: &[Range]) -> crate::SubmissionPlan {
    let plan = e.begin_submission(frame, named);
    let backed: Vec<(PhysPage, crate::Backing)> = plan
        .back
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            (
                p,
                crate::Backing {
                    block: 1,
                    page: i as u32 + frame * 64,
                },
            )
        })
        .collect();
    e.backed_many(&backed);
    plan
}

/// Engines driven alike, one arming inline and one split (its protect on
/// another thread, joined before the next step): the same protections at
/// the OS after every submission, the same table, and a submission with
/// newly backed pages is never split.
#[test]
fn w28b_a_split_arm_protects_what_arm_protects() {
    let (ea, osa) = engine();
    let (eb, osb) = engine();
    let all = [Range::new(POOL.start, 8 * PAGE)];
    // First submission backs every page: no split.
    let (pa, pb) = (submit(&ea, 1, &all), submit(&eb, 1, &all));
    ea.arm(&pa);
    assert!(
        eb.arm_split(&pb, true).is_none(),
        "newly backed pages arm inline"
    );
    eb.arm(&pb);
    assert_eq!(*osa.0.lock().unwrap(), *osb.0.lock().unwrap());
    let mut rng = Rng(7);
    let mut split = 0;
    for frame in 2..40u32 {
        for _ in 0..rng.below(30) {
            let p = rng.below(8) as u32;
            let at = POOL.start + u64::from(p) * PAGE + rng.below(PAGE);
            let (x, y) = (
                ea.on_touch(ph(1, p), (at % PAGE) as u32, true),
                eb.on_touch(ph(1, p), (at % PAGE) as u32, true),
            );
            assert_eq!(format!("{x:?}"), format!("{y:?}"));
        }
        let (pa, pb) = (submit(&ea, frame, &all), submit(&eb, frame, &all));
        assert_eq!(pa.push.runs, pb.push.runs);
        ea.arm(&pa);
        match eb.arm_split(&pb, true) {
            Some(ops) => {
                split += 1;
                std::thread::scope(|s| {
                    s.spawn(|| eb.arm_protect(&ops));
                });
            }
            None => eb.arm(&pb),
        }
        assert_eq!(
            *osa.0.lock().unwrap(),
            *osb.0.lock().unwrap(),
            "the OS's protections after frame {frame}"
        );
        for p in 0..8 {
            assert_eq!(
                ea.guards.tracked_units(ph(1, p)),
                eb.guards.tracked_units(ph(1, p))
            );
        }
    }
    assert!(split > 10, "{split}");
    let _ = Hit::NotOurs;
}

/// Keep the shared helpers' types in use (World is built by `world`).
#[allow(dead_code)]
fn _uses(_: World) {}
