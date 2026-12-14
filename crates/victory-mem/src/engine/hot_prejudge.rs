//! W40-3 (`VICTORY_VK_HOT_PREJUDGE`, on; `=0` off): the carry's hot units
//! judged at the submission's start, so only the ones that changed enter
//! the write log.
//!
//! **Why.** Run 2339 (23:20:54): `release_before` spent 13.4 ms a frame
//! (2,538 ms/10 s), `drain + prep + judge + wpb` 1,005 ms of it, mostly on
//! `carry.hot`: up to 2,048 open hot units (8 MiB) recorded into the log at
//! every release (`Engine::begin_submission_ex`), drained, planned, backed,
//! hashed and judged, 83% of them unchanged.
//!
//! **What.** Before the drain, each hot run of whole open hot units (not
//! probing, resting, final or final-pending: those keep the old path) is
//! hashed from its page's bytes and compared with its units' last push
//! (`GuardTable::prejudge_hot`). An unchanged run is kept out of the log:
//! its units count as same-value drops, as the release's judge counts an
//! unchanged run, and nothing else changes in the guard table. A changed
//! run is recorded as before and judged at the release (its hashes are not
//! recorded here, so that judge sees it changed).
//!
//! **What stays the same.**
//! - The arm sees a kept run as pushed (`GuardTable::after_push_kept`), so
//!   the hot aging, finals and the carried hot list come out as before.
//! - A kept run with a unit the arm re-armed (the hot re-check), or no
//!   longer hot, comes back into the pushes ([`Engine::take_unkept`], right
//!   after the arm): its bytes are read after the protect, as any push's,
//!   so no store between this read and the protect is lost. Its drops are
//!   uncounted (the release judges it).
//! - The textures the drain would have marked from a kept run's bytes, and
//!   its arena's written bytes, are marked and counted here.
//! - A kept run on a page given back or bypassed leaves the plan as a push
//!   would (its drops uncounted).
//!
//! Bytes the title stores into a kept unit after this read are pushed at
//! the next submission: the unit stays open and hot, so it is in the next
//! carry. The title's own order already allows that (it stores into open
//! hot units without a fault at any time; only stores before its submission
//! are for this one, and they came before this read).

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use super::{Engine, SubmissionPlan, locked};
use crate::guard::{GuardTable, PrehashedRun, Prejudged};
use crate::log::{TEXTURE_GAP, union_ranges};
use crate::{PAGE, PhysPage, PhysRange, Range, TextureId};

/// 0: the environment decides; 1: off; 2: on (the backend's in-run A/B).
static SET: AtomicU8 = AtomicU8::new(0);

fn env_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_HOT_PREJUDGE").map_or(true, |v| v.trim() != "0"))
}

/// Whether the pre-judge is on now (`VICTORY_VK_HOT_PREJUDGE`, default on).
#[inline]
pub fn hot_prejudge_on() -> bool {
    match SET.load(Relaxed) {
        1 => false,
        2 => true,
        _ => env_on(),
    }
}

/// Sets [`hot_prejudge_on`] (the backend's in-run A/B).
pub fn set_hot_prejudge(on: bool) {
    SET.store(if on { 2 } else { 1 }, Relaxed);
}

/// Since the last report: runs kept, their units, runs found changed,
/// runs not of the kind (the old path), kept runs pushed after all, and
/// the ns of the pre-judge.
static C: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const KEPT: usize = 0;
const KEPT_UNITS: usize = 1;
const CHANGED: usize = 2;
const OTHER: usize = 3;
const UNKEPT: usize = 4;
const NS: usize = 5;

/// The counters since the last call, for `vk w28b rel (10 s)`.
pub fn take_hot_prejudge_report() -> String {
    let c: [u64; 6] = std::array::from_fn(|i| C[i].swap(0, Relaxed));
    format!(
        "hot_prejudge[on={} kept={} kept_units={} changed={} other={} unkept={} ms={:.1}]",
        u8::from(hot_prejudge_on()),
        c[KEPT],
        c[KEPT_UNITS],
        c[CHANGED],
        c[OTHER],
        c[UNKEPT],
        c[NS] as f64 / 1e6
    )
}

fn units(runs: &[PhysRange]) -> u64 {
    runs.iter()
        .map(|r| u64::from(crate::guard::unit_mask(r.offset, r.len).count_ones()))
        .sum()
}

impl Engine {
    /// The pre-judge of `hot` (the carry's runs): the runs to record as
    /// before, the kept ones, and the textures the drain would have marked
    /// from the kept ones' bytes.
    #[allow(clippy::type_complexity)]
    pub(super) fn prejudge_hot(
        &self,
        hot: Vec<PhysRange>,
    ) -> (Vec<PhysRange>, Vec<PhysRange>, Vec<(TextureId, Range)>) {
        let Some(bytes) = self.page_bytes.get() else {
            return (hot, Vec::new(), Vec::new());
        };
        let t = std::time::Instant::now();
        let mut pages: Vec<PhysPage> = hot.iter().map(|r| r.page).collect();
        pages.sort_unstable();
        pages.dedup();
        let mut pre: Vec<Option<PrehashedRun>> = vec![None; hot.len()];
        // No engine lock is held here, and `f` calls nothing of the engine.
        bytes.with(&pages, &mut |ptrs| {
            for (r, slot) in hot.iter().zip(pre.iter_mut()) {
                let Ok(k) = pages.binary_search(&r.page) else {
                    continue;
                };
                let Some(p) = ptrs[k] else { continue };
                if r.len == 0 || u64::from(r.offset) + u64::from(r.len) > PAGE {
                    continue;
                }
                // SAFETY: `PAGE` bytes from `p` are the page's for this call,
                // and `offset + len <= PAGE`.
                let b = unsafe {
                    std::slice::from_raw_parts(p.as_ptr().add(r.offset as usize), r.len as usize)
                };
                *slot = Some(GuardTable::hash_run(*r, b));
            }
        });
        let verdicts = self.guards.prejudge_hot(&pre);
        let (mut push, mut kept) = (Vec::with_capacity(hot.len()), Vec::new());
        let (mut changed, mut other) = (0u64, 0u64);
        for (r, v) in hot.into_iter().zip(verdicts) {
            match v {
                Prejudged::Kept => kept.push(r),
                Prejudged::Changed => {
                    changed += 1;
                    push.push(r);
                }
                Prejudged::Other => {
                    other += 1;
                    push.push(r);
                }
            }
        }
        let textures = self.kept_effects(&kept);
        C[KEPT].fetch_add(kept.len() as u64, Relaxed);
        C[KEPT_UNITS].fetch_add(units(&kept), Relaxed);
        C[CHANGED].fetch_add(changed, Relaxed);
        C[OTHER].fetch_add(other, Relaxed);
        C[NS].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        (push, kept, textures)
    }

    /// What the drain does with a run's bytes besides pushing them, for the
    /// kept runs: their arena's written bytes counted, and the textures over
    /// them at every alias of their pages returned, to be marked dirty.
    fn kept_effects(&self, kept: &[PhysRange]) -> Vec<(TextureId, Range)> {
        if kept.is_empty() {
            return Vec::new();
        }
        // The page groups (the carry's runs are in page order; sorted here
        // to be sure).
        let mut runs = kept.to_vec();
        runs.sort_unstable_by_key(|r| (r.page, r.offset));
        let mut groups: Vec<(usize, usize, PhysPage)> = Vec::new();
        let mut i = 0;
        while i < runs.len() {
            let page = runs[i].page;
            let n = runs[i..].iter().take_while(|r| r.page == page).count();
            groups.push((i, i + n, page));
            i += n;
        }
        let want_tex = !self.textures.is_empty();
        let group_pages: Vec<PhysPage> = groups.iter().map(|g| g.2).collect();
        let need: Vec<bool> = vec![true; groups.len()];
        let info = self.pages.backed_and_aliases(&group_pages, &need);
        let mut tex: Vec<Range> = Vec::new();
        let mut spans: Vec<Range> = Vec::new();
        let mut written: Vec<(crate::ArenaId, u64)> = Vec::new();
        self.with_ranges(|t| {
            for (&(lo, hi, _), (backed, list)) in groups.iter().zip(info.iter()) {
                let group = &runs[lo..hi];
                if *backed {
                    let n: u64 = group.iter().map(|r| u64::from(r.len)).sum();
                    if let Some(a) = list
                        .iter()
                        .find_map(|&va| t.lookup(va).map(|(_, h)| h.arena))
                    {
                        match written.iter_mut().find(|(id, _)| *id == a) {
                            Some((_, b)) => *b += n,
                            None => written.push((a, n)),
                        }
                    }
                }
                if want_tex && !list.is_empty() {
                    spans.clear();
                    spans.extend(group.iter().map(|r| Range {
                        start: u64::from(r.offset),
                        end: u64::from(r.offset) + u64::from(r.len),
                    }));
                    union_ranges(&mut spans);
                    for &va in list.iter() {
                        tex.extend(spans.iter().map(|s| Range {
                            start: va + s.start,
                            end: va + s.end,
                        }));
                    }
                }
            }
            for (arena, n) in written {
                t.note_written(arena, n);
            }
        });
        if tex.is_empty() {
            return Vec::new();
        }
        union_ranges(&mut tex);
        let mut found = self.textures.over_many(&tex);
        found.sort_unstable_by_key(|(id, r)| (*id, r.start, r.end));
        let mut out: Vec<(TextureId, Range)> = Vec::new();
        for (id, r) in found {
            match out.last_mut() {
                Some((last_id, last)) if *last_id == id && r.start < last.end + TEXTURE_GAP => {
                    last.end = last.end.max(r.end);
                }
                _ => out.push((id, r)),
            }
        }
        out
    }

    /// Kept runs on pages `gone` names leave `kept` (as a push on them
    /// leaves the plan); their drops are uncounted.
    pub(super) fn drop_kept(&self, kept: &mut Vec<PhysRange>, gone: impl Fn(PhysPage) -> bool) {
        let before = units(kept);
        kept.retain(|r| !gone(r.page));
        let n = before - units(kept);
        if n != 0 {
            self.guards.uncount_drops(n);
        }
    }

    /// W40-3: after the arm (`arm`, `arm_split`) and before any push run is
    /// read, the kept runs it found armed or no longer hot move from
    /// `plan.hot_kept` into `plan.push.runs` (at their place in page order),
    /// to be pushed and judged as before. A no-op with nothing kept.
    pub fn take_unkept(&self, plan: &mut SubmissionPlan) {
        let unkept = std::mem::take(&mut locked(&self.carry).unkept);
        if unkept.is_empty() || plan.hot_kept.is_empty() {
            return;
        }
        let mut back: Vec<PhysRange> = Vec::new();
        plan.hot_kept.retain(|r| {
            let out = unkept.contains(r);
            if out {
                back.push(*r);
            }
            !out
        });
        if back.is_empty() {
            return;
        }
        self.guards.uncount_drops(units(&back));
        C[UNKEPT].fetch_add(back.len() as u64, Relaxed);
        for r in back {
            let at = plan
                .push
                .runs
                .partition_point(|p| (p.page, p.offset) < (r.page, r.offset));
            plan.push.runs.insert(at, r);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{PageBytes, Protector};
    use crate::guard::{GuardOp, UNIT};
    use crate::{Backing, SectionId};
    use std::collections::HashMap;

    const BASE: u64 = 1 << 34;
    const PAGES: u32 = 4;

    struct NoOs;
    impl Protector for NoOs {
        fn protect(&self, _: &[GuardOp]) {}
    }

    /// Section 1's pages, in memory of the test's.
    struct Bytes(usize);
    impl PageBytes for Bytes {
        fn with(&self, pages: &[PhysPage], f: &mut dyn FnMut(&[Option<std::ptr::NonNull<u8>>])) {
            let v: Vec<_> = pages
                .iter()
                .map(|p| {
                    (p.section == SectionId(1) && p.page < PAGES).then(|| {
                        std::ptr::NonNull::new(
                            (self.0 + p.page as usize * PAGE as usize) as *mut u8,
                        )
                        .unwrap()
                    })
                })
                .collect();
            f(&v)
        }
    }

    fn pg(n: u32) -> PhysPage {
        PhysPage {
            section: SectionId(1),
            page: n,
        }
    }

    /// An engine over `PAGES` pages of its own memory, the card's copy of
    /// them as the release would leave it, and whether it pre-judges.
    struct Side {
        e: Engine,
        mem: Box<[u8]>,
        card: HashMap<PhysPage, Vec<u8>>,
        prejudge: bool,
        /// Units the release found changed and uploaded, per submission.
        uploaded: Vec<(PhysPage, u16)>,
        /// Kept runs the last arm sent back into the pushes.
        unkept: usize,
    }

    impl Side {
        fn new(prejudge: bool) -> Side {
            let e = Engine::new(Range::new(BASE, 64 * PAGE));
            e.set_protector(Box::new(NoOs));
            let mut mem = vec![0u8; (PAGES as u64 * PAGE) as usize].into_boxed_slice();
            e.set_page_bytes(Box::new(Bytes(mem.as_mut_ptr() as usize)));
            for p in 0..PAGES {
                e.map(BASE + u64::from(p) * PAGE, pg(p));
            }
            Side {
                e,
                mem,
                card: HashMap::new(),
                prejudge,
                uploaded: Vec::new(),
                unkept: 0,
            }
        }

        /// The title stores `v` over unit `u` of page `p`: a fault first if
        /// the unit is armed.
        fn store(&mut self, p: u32, u: u32, v: u8) {
            if let Some((_, armed)) = self.e.guards.tracked_units(pg(p))
                && armed & (1 << u) != 0
            {
                self.e.on_touch(pg(p), u * UNIT, true);
            }
            let at = (p as u64 * PAGE + u64::from(u * UNIT)) as usize;
            self.mem[at..at + 64].fill(v);
        }

        /// One release: begin, back, arm, the kept runs it re-armed, then
        /// the judge and copy of each push run (the release's).
        fn release(&mut self, frame: u32) -> SubmissionPlan {
            let all = [Range::new(BASE, u64::from(PAGES) * PAGE)];
            let mut plan = self
                .e
                .begin_submission_ex(frame, &all, false, self.prejudge);
            let backed: Vec<(PhysPage, Backing)> = plan
                .back
                .iter()
                .enumerate()
                .map(|(i, &p)| {
                    (
                        p,
                        Backing {
                            block: 1,
                            page: i as u32,
                        },
                    )
                })
                .collect();
            self.e.backed_many(&backed);
            self.e.arm(&plan);
            let kept = plan.hot_kept.len();
            self.e.take_unkept(&mut plan);
            self.unkept = kept - plan.hot_kept.len();
            for &(p, _) in &backed {
                let at = (p.page as u64 * PAGE) as usize;
                self.card
                    .insert(p, self.mem[at..at + PAGE as usize].to_vec());
            }
            self.uploaded.clear();
            for r in &plan.push.runs {
                let at = (r.page.page as u64 * PAGE) as usize + r.offset as usize;
                let bytes = &self.mem[at..at + r.len as usize];
                let pre = GuardTable::hash_run(*r, bytes);
                if self.e.guards.judge_prehashed(&[pre])[0] {
                    let card = self.card.get_mut(&r.page).expect("a backed page");
                    card[r.offset as usize..(r.offset + r.len) as usize].copy_from_slice(bytes);
                    self.uploaded
                        .push((r.page, crate::guard::unit_mask(r.offset, r.len)));
                }
            }
            plan
        }
    }

    /// The pre-judge against the old path, driven alike over enough
    /// submissions for units to turn hot, be re-checked and go cold: after
    /// every release the card holds the same bytes, every page's hot,
    /// probing and armed units and its recorded hashes are the same, and the
    /// carry's hot runs are the same. Unchanged hot runs never reach the log
    /// (the kept runs), changed ones are pushed and uploaded, and runs the
    /// arm re-armed (the re-check's probes) come back into the pushes.
    #[test]
    fn hot_prejudge_is_the_old_path_with_unchanged_hot_units_left_out() {
        let (mut a, mut b) = (Side::new(false), Side::new(true));
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let (mut kept, mut unkept_seen, mut changed_pushed) = (0usize, 0usize, 0usize);
        for frame in 1..400u32 {
            // Busy units: stored every frame (they turn hot), now and then
            // with a new value; a few other stores anywhere.
            for (p, u) in [(0u32, 1u32), (0, 2), (1, 5), (2, 0), (2, 15)] {
                let v = if next() % 5 == 0 {
                    (next() % 251) as u8
                } else {
                    7
                };
                a.store(p, u, v);
                b.store(p, u, v);
            }
            if frame % 3 == 0 {
                let (p, u, v) = (
                    (next() % u64::from(PAGES)) as u32,
                    (next() % 16) as u32,
                    (next() % 251) as u8,
                );
                a.store(p, u, v);
                b.store(p, u, v);
            }
            // A busy unit left alone for a while: it goes cold through the
            // re-check.
            if !(200..300).contains(&frame) {
                a.store(3, 9, 3);
                b.store(3, 9, 3);
            }
            let pa = a.release(frame);
            let pb = b.release(frame);
            assert!(pa.hot_kept.is_empty());
            kept += pb.hot_kept.len();
            for r in &pb.hot_kept {
                assert!(
                    !pb.push.runs.contains(r),
                    "frame {frame}: a kept run is not pushed"
                );
            }
            changed_pushed += b.uploaded.len();
            unkept_seen += b.unkept;
            assert_eq!(a.card, b.card, "frame {frame}: the card's bytes");
            for p in 0..PAGES {
                assert_eq!(
                    a.e.guards.hot_state(pg(p)),
                    b.e.guards.hot_state(pg(p)),
                    "frame {frame}: page {p}'s hot, probe, armed units and hashes"
                );
            }
            assert_eq!(
                locked(&a.e.carry).hot,
                locked(&b.e.carry).hot,
                "frame {frame}: the carried hot runs"
            );
            // The units the release uploaded on the old path, the
            // pre-judge uploads too (it may upload fewer bytes of a run
            // that merged an unchanged hot unit).
            let units = |s: &Side| -> HashMap<PhysPage, u16> {
                let mut m = HashMap::new();
                for &(p, u) in &s.uploaded {
                    *m.entry(p).or_insert(0) |= u;
                }
                m
            };
            let (ua, ub) = (units(&a), units(&b));
            for (p, &ub_units) in &ub {
                assert_eq!(
                    ua.get(p).copied().unwrap_or(0) & ub_units,
                    ub_units,
                    "frame {frame}: the pre-judge uploads only what the old path does"
                );
            }
        }
        let (ca, cb) = (a.e.guards.counters(), b.e.guards.counters());
        assert_eq!(ca.hot_units, cb.hot_units);
        assert!(cb.same_value_drops >= ca.same_value_drops);
        assert!(kept > 300, "unchanged hot runs were kept: {kept}");
        assert!(changed_pushed > 0, "changed hot runs were pushed");
        assert!(
            unkept_seen > 0,
            "re-checked hot runs came back into the pushes"
        );
    }

    /// A kept run with no hot unit left (a page given back drops it) is
    /// uncounted; a run of a probing unit is never kept; a changed one is
    /// recorded for the drain.
    #[test]
    fn hot_prejudge_keeps_only_unchanged_open_hot_runs() {
        let mut s = Side::new(true);
        // Unit 4 of page 0 turns hot.
        for frame in 1..6 {
            s.store(0, 4, 1);
            s.release(frame);
        }
        let (hot, probe, armed, _, _) = s.e.guards.hot_state(pg(0)).expect("tracked");
        assert!(hot & 1 << 4 != 0 && probe & 1 << 4 == 0 && armed & 1 << 4 == 0);
        let run = PhysRange {
            page: pg(0),
            offset: 4 * UNIT,
            len: UNIT,
        };
        // Unchanged: kept, and nothing in the log for it.
        let plan = s.release(6);
        assert_eq!(plan.hot_kept, vec![run]);
        assert!(!plan.push.runs.contains(&run));
        // Changed: pushed and uploaded.
        s.store(0, 4, 9);
        let plan = s.release(7);
        assert!(plan.hot_kept.is_empty());
        assert!(plan.push.runs.contains(&run));
        assert_eq!(s.uploaded, vec![(pg(0), 1 << 4)]);
        // `drop_kept` uncounts what it drops.
        let drops = s.e.guards.counters().same_value_drops;
        let mut kept = vec![run];
        s.e.drop_kept(&mut kept, |p| p == pg(0));
        assert!(kept.is_empty());
        assert_eq!(s.e.guards.counters().same_value_drops, drops - 1);
    }
}
