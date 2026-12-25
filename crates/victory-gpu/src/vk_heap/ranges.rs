//! WP-M20a/d: the set of texture source ranges the CPU-write harvest reads the
//! write watch over (design: `victory-notes/vk/mem-M20a-class-a-harvest.md`).
//!
//! For the two watched classes ([`SourceClass::watched`]: a write-watched
//! class A reservation of the title's, the heap's `Other` region) it keeps the
//! source range of each live texture, rounded out to 4 KiB, and plans the
//! kernel calls:
//!
//! - **Runs**: ranges that touch or overlap, merged **inside one reservation**
//!   only (two reservations that touch may differ in being watched, and one
//!   `GetWriteWatch` call must lie inside one).
//! - **Spans** (WP-M20d, run 1123): one call per reservation, over the span
//!   from its first run to its last, split where the gap between two runs is
//!   wider than [`SPAN_GAP`]. 361 textures made 232 calls and ~1 ms an
//!   `ExecuteCommandLists`. The caller cuts the answer to the runs. The call
//!   costs ~0.75 µs per MiB it covers (measured: 491 µs over 659 MiB, nothing
//!   written), so a span over mostly-texture memory is as dear as the textures
//!   are big: hence the heat below.
//! - **Heat** (WP-M20d): a texture is *hot* until a harvest sequence number
//!   (set when it is made, and again whenever a harvest finds it written). The
//!   per-Execute pass reads the hot textures' spans only; a full pass (the
//!   cold sweep) reads all of them, now and then, and makes what it finds
//!   hot. A CPU write to a cold texture is seen by the next sweep instead of
//!   the next Execute: late by a sweep period, never lost.
//!
//! A reservation the OS turns out to refuse (`GetWriteWatch` fails although the
//! registration probe said watched: freed and reused, say) is remembered by
//! `(base, len)`: its ranges are dropped and new ones over it are not kept.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard};

use super::sources::{GRAIN, SourceClass, WATCHED};

/// One per class the harvest reads.
const SLOTS: usize = WATCHED.len();

/// A gap between two runs of a reservation wider than this splits the span
/// (`VICTORY_VK_HARVEST_GAP_MB`).
pub(crate) const SPAN_GAP: u64 = 64 << 20;

/// One run: merged source ranges inside one reservation `[res, res + res_len)`.
/// `start` and `end` are 4 KiB aligned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Run {
    pub res: u64,
    pub res_len: u64,
    pub start: u64,
    pub end: u64,
}

/// One kernel call: `[start, end)` inside one reservation, covering the runs
/// `runs[from..to]` of its [`Plan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Span {
    pub res: u64,
    pub res_len: u64,
    pub start: u64,
    pub end: u64,
    pub from: usize,
    pub to: usize,
}

/// What a pass asks the kernel: the runs, and the spans over them.
#[derive(Debug, Default)]
pub(crate) struct Plan {
    pub runs: Vec<Run>,
    pub spans: Vec<Span>,
}

impl Plan {
    /// A plan over `items` `(res, res_len, start, end)`, sorted by `(res, start)`.
    fn build(items: impl Iterator<Item = (u64, u64, u64, u64)>, gap: u64) -> Plan {
        let mut runs: Vec<Run> = Vec::new();
        for (res, res_len, start, end) in items {
            match runs.last_mut() {
                Some(r) if r.res == res && start <= r.end => r.end = r.end.max(end),
                _ => runs.push(Run {
                    res,
                    res_len,
                    start,
                    end,
                }),
            }
        }
        let mut spans: Vec<Span> = Vec::new();
        for (i, r) in runs.iter().enumerate() {
            match spans.last_mut() {
                Some(s) if s.res == r.res && r.start - s.end <= gap => {
                    s.end = r.end;
                    s.to = i + 1;
                }
                _ => spans.push(Span {
                    res: r.res,
                    res_len: r.res_len,
                    start: r.start,
                    end: r.end,
                    from: i,
                    to: i + 1,
                }),
            }
        }
        Plan { runs, spans }
    }

    /// The runs of `span`.
    pub(crate) fn runs_of(&self, span: &Span) -> &[Run] {
        &self.runs[span.from..span.to]
    }
}

#[derive(Clone, Copy)]
struct Entry {
    slot: usize,
    res: u64,
    start: u64,
}

struct HotPlan {
    /// Valid while `now < valid_until` and not marked stale.
    valid_until: u64,
    plan: Arc<Plan>,
}

#[derive(Default)]
struct Inner {
    /// Texture id -> where its range is filed.
    by_id: HashMap<u64, Entry>,
    /// Per slot: `(reservation, start, id)` -> `(end, reservation length)`.
    ordered: [BTreeMap<(u64, u64, u64), (u64, u64)>; SLOTS],
    /// Per slot: the longest range filed (bounds a search for overlaps).
    max_len: [u64; SLOTS],
    /// Per slot: the plan over every range, `None` when a change made it stale.
    all: [Option<Arc<Plan>>; SLOTS],
    /// Texture id -> the sequence number it is hot until (exclusive).
    heat: HashMap<u64, u64>,
    /// Per slot: the plan over the hot ranges, and whether a change since made
    /// it stale (a texture became hot, or one was added or removed).
    hot: [Option<HotPlan>; SLOTS],
    hot_stale: [bool; SLOTS],
    /// Reservations the OS refused to watch, by `(base, len)`.
    unwatched: HashSet<(u64, u64)>,
    gap: u64,
}

impl Inner {
    /// Removes the range filed for `id`; whether there was one.
    fn take(&mut self, id: u64) -> bool {
        let Some(e) = self.by_id.remove(&id) else {
            return false;
        };
        self.ordered[e.slot].remove(&(e.res, e.start, id));
        self.all[e.slot] = None;
        if self.heat.remove(&id).is_some() {
            self.hot_stale[e.slot] = true;
        }
        true
    }
}

/// The texture source ranges of the two watched classes.
pub(crate) struct SourceRanges {
    inner: Mutex<Inner>,
}

impl SourceRanges {
    pub(crate) fn new() -> SourceRanges {
        SourceRanges::with_gap(SPAN_GAP)
    }

    /// With spans split at gaps wider than `gap`.
    pub(crate) fn with_gap(gap: u64) -> SourceRanges {
        SourceRanges {
            inner: Mutex::new(Inner {
                gap,
                ..Inner::default()
            }),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Files the source of texture `id`: `[at, at + bytes)` rounded out to
    /// 4 KiB and clipped to its reservation `[res, res + res_len)`, hot until
    /// sequence number `hot_until`. Replaces the id's earlier range. `false`:
    /// not kept (a class the harvest doesn't read, a reservation known not to
    /// be watched, or nothing left after the clip).
    pub(crate) fn add(
        &self,
        id: u64,
        class: SourceClass,
        (res, res_len): (u64, u64),
        at: u64,
        bytes: u64,
        hot_until: u64,
    ) -> bool {
        let Some(slot) = class.watched() else {
            return false;
        };
        let start = at.max(res) & !(GRAIN - 1);
        let end = at
            .saturating_add(bytes.max(1))
            .next_multiple_of(GRAIN)
            .min(res.saturating_add(res_len));
        let mut g = self.lock();
        g.take(id);
        if start >= end || g.unwatched.contains(&(res, res_len)) {
            return false;
        }
        g.ordered[slot].insert((res, start, id), (end, res_len));
        g.max_len[slot] = g.max_len[slot].max(end - start);
        g.all[slot] = None;
        g.by_id.insert(id, Entry { slot, res, start });
        g.heat.insert(id, hot_until);
        g.hot_stale[slot] = true;
        true
    }

    /// The range filed for texture `id`, if one is in `class`.
    pub(crate) fn range_of(&self, id: u64, class: SourceClass) -> Option<(u64, u64)> {
        let g = self.lock();
        let e = g
            .by_id
            .get(&id)
            .filter(|e| Some(e.slot) == class.watched())?;
        let &(end, _) = g.ordered[e.slot].get(&(e.res, e.start, id))?;
        Some((e.start, end))
    }

    /// Forgets the range of texture `id` (Release). Whether it had one.
    pub(crate) fn remove(&self, id: u64) -> bool {
        self.lock().take(id)
    }

    /// The plan over every range of `class` (shared: no rebuild while nothing
    /// changed). Empty for a class the harvest doesn't read.
    pub(crate) fn plan(&self, class: SourceClass) -> Arc<Plan> {
        let Some(slot) = class.watched() else {
            return Arc::new(Plan::default());
        };
        let mut g = self.lock();
        if let Some(p) = &g.all[slot] {
            return p.clone();
        }
        let p = Arc::new(Plan::build(
            g.ordered[slot]
                .iter()
                .map(|(&(res, start, _), &(end, res_len))| (res, res_len, start, end)),
            g.gap,
        ));
        g.all[slot] = Some(p.clone());
        p
    }

    /// The plan over the ranges hot at sequence number `now` (those whose heat
    /// has not run out). Rebuilt when a texture became hot, was added or
    /// removed, or the earliest heat ran out.
    pub(crate) fn hot_plan(&self, class: SourceClass, now: u64) -> Arc<Plan> {
        let Some(slot) = class.watched() else {
            return Arc::new(Plan::default());
        };
        let mut g = self.lock();
        if let Some(h) = &g.hot[slot]
            && !g.hot_stale[slot]
            && now < h.valid_until
        {
            return h.plan.clone();
        }
        g.heat.retain(|_, until| *until > now);
        let mut valid_until = u64::MAX;
        let items: Vec<(u64, u64, u64, u64)> = g.ordered[slot]
            .iter()
            .filter_map(|(&(res, start, id), &(end, res_len))| {
                let until = *g.heat.get(&id)?;
                valid_until = valid_until.min(until);
                Some((res, res_len, start, end))
            })
            .collect();
        let plan = Arc::new(Plan::build(items.into_iter(), g.gap));
        g.hot[slot] = Some(HotPlan {
            valid_until,
            plan: plan.clone(),
        });
        g.hot_stale[slot] = false;
        plan
    }

    /// A harvest found pages written in `[from, to)` of reservation `res`: the
    /// textures whose range overlaps it are hot until `until` (`now` is the
    /// current sequence number). How many became hot (were cold).
    pub(crate) fn heat_over(
        &self,
        class: SourceClass,
        res: u64,
        from: u64,
        to: u64,
        now: u64,
        until: u64,
    ) -> usize {
        let Some(slot) = class.watched() else {
            return 0;
        };
        let mut g = self.lock();
        // Through the guard once: `ordered` is read while `heat` is written.
        let g = &mut *g;
        let lo = from.saturating_sub(g.max_len[slot]);
        let ids = g.ordered[slot]
            .range((res, lo, 0)..(res, to, 0))
            .filter(|(_, v)| v.0 > from)
            .map(|(k, _)| k.2);
        let mut woke = 0;
        for id in ids {
            let e = g.heat.entry(id).or_insert(0);
            if *e <= now {
                woke += 1;
            }
            *e = (*e).max(until);
        }
        if woke > 0 {
            g.hot_stale[slot] = true;
        }
        woke
    }

    /// The OS refused to watch the reservation `[res, res + res_len)`: its
    /// ranges go (in every slot), and none is kept over it again. How many
    /// textures' ranges were dropped.
    pub(crate) fn refuse(&self, res: u64, res_len: u64) -> usize {
        let mut g = self.lock();
        g.unwatched.insert((res, res_len));
        let mut dropped = 0;
        for slot in 0..SLOTS {
            let keys: Vec<(u64, u64, u64)> = g.ordered[slot]
                .range((res, 0, 0)..=(res, u64::MAX, u64::MAX))
                .map(|(&k, _)| k)
                .collect();
            for k in keys {
                g.ordered[slot].remove(&k);
                g.by_id.remove(&k.2);
                g.heat.remove(&k.2);
                g.all[slot] = None;
                g.hot_stale[slot] = true;
                dropped += 1;
            }
        }
        dropped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const R: (u64, u64) = (0x10_0000, 0x10_0000);
    const A: SourceClass = SourceClass::TitleWatched;
    const HOT: u64 = u64::MAX;

    fn runs(s: &SourceRanges, c: SourceClass) -> Vec<(u64, u64)> {
        s.plan(c).runs.iter().map(|r| (r.start, r.end)).collect()
    }

    /// Ranges are rounded out to 4 KiB and clipped to their reservation; a
    /// class the harvest does not read keeps nothing.
    #[test]
    fn a_range_is_rounded_out_to_4k_and_clipped_to_its_reservation() {
        let s = SourceRanges::new();
        assert!(s.add(1, A, R, R.0 + 0x10, 0x20, HOT));
        assert!(s.add(2, A, R, R.0 + R.1 - 0x800, 0x4000, HOT));
        assert_eq!(
            runs(&s, A),
            vec![(R.0, R.0 + 0x1000), (R.0 + R.1 - 0x1000, R.0 + R.1)]
        );
        for c in [
            SourceClass::TitleUnwatched,
            SourceClass::HeapBuffer,
            SourceClass::ClassB,
            SourceClass::ClassC,
            SourceClass::Unhomed,
            SourceClass::NoSource,
        ] {
            assert!(!s.add(9, c, R, R.0, 0x1000, HOT), "{c:?}");
            assert!(s.plan(c).runs.is_empty());
        }
        // The two watched classes are kept apart.
        assert!(s.add(3, SourceClass::HeapOther, R, R.0, 0x1000, HOT));
        assert_eq!(s.plan(SourceClass::HeapOther).runs.len(), 1);
        assert_eq!(s.plan(A).runs.len(), 2);
    }

    /// Adding an id again moves its range; removing is idempotent; the plan is
    /// shared until something changes.
    #[test]
    fn an_id_has_one_range_and_the_plan_is_rebuilt_only_after_a_change() {
        let s = SourceRanges::new();
        s.add(1, SourceClass::HeapOther, R, R.0, 0x1000, HOT);
        let a = s.plan(SourceClass::HeapOther);
        assert!(Arc::ptr_eq(&a, &s.plan(SourceClass::HeapOther)));
        s.add(1, SourceClass::HeapOther, R, R.0 + 0x8000, 0x1000, HOT);
        let b = s.plan(SourceClass::HeapOther);
        assert_eq!(b.runs.len(), 1);
        assert_eq!(b.runs[0].start, R.0 + 0x8000);
        assert!(s.remove(1));
        assert!(!s.remove(1));
        assert!(s.plan(SourceClass::HeapOther).runs.is_empty());
    }

    /// One span per reservation, split where a gap is wider than the limit.
    #[test]
    fn spans_are_one_per_reservation_and_split_at_wide_gaps() {
        let s = SourceRanges::with_gap(0x10_0000);
        let res = (0x4000_0000, 0x1000_0000);
        for (id, off) in [(1u64, 0u64), (2, 0x5000), (3, 0x9_0000), (4, 0x30_0000)] {
            assert!(s.add(id, A, res, res.0 + off, 0x2000, HOT));
        }
        // A second reservation, adjacent.
        let res2 = (res.0 + res.1, 0x1000_0000);
        assert!(s.add(5, A, res2, res2.0, 0x1000, HOT));
        let p = s.plan(A);
        assert_eq!(p.runs.len(), 5, "no two of these touch");
        let spans: Vec<_> = p
            .spans
            .iter()
            .map(|s| (s.start, s.end, s.from, s.to))
            .collect();
        assert_eq!(
            spans,
            vec![
                (res.0, res.0 + 0x9_2000, 0, 3),
                (res.0 + 0x30_0000, res.0 + 0x30_2000, 3, 4),
                (res2.0, res2.0 + 0x1000, 4, 5),
            ],
            "gaps up to the limit stay in one call; a wider one and another reservation split"
        );
        assert_eq!(p.runs_of(&p.spans[0]).len(), 3);
    }

    /// Heat: a texture is hot until its number; the hot plan holds only the
    /// hot ones, is rebuilt when the earliest runs out, and a find makes a cold
    /// texture hot again.
    #[test]
    fn heat_makes_the_hot_plan_and_a_find_reheats() {
        let s = SourceRanges::new();
        s.add(1, A, R, R.0, 0x1000, 10);
        s.add(2, A, R, R.0 + 0x4000, 0x1000, 30);
        let hot = |now| s.hot_plan(A, now).runs.len();
        assert_eq!(hot(5), 2);
        assert_eq!(hot(10), 1, "texture 1 cooled at 10");
        assert_eq!(hot(29), 1);
        assert_eq!(hot(30), 0);
        // A write found over texture 1 only: it is hot again, 2 stays cold.
        assert_eq!(s.heat_over(A, R.0, R.0, R.0 + 0x1000, 40, 50), 1);
        assert_eq!(
            s.hot_plan(A, 41)
                .runs
                .iter()
                .map(|r| r.start)
                .collect::<Vec<_>>(),
            vec![R.0]
        );
        // Heating again before it cools wakes nothing new.
        assert_eq!(s.heat_over(A, R.0, R.0, R.0 + 0x1000, 41, 60), 0);
        assert_eq!(hot(55), 1, "extended to 60");
        // The search finds a long range that starts before the written page.
        s.add(3, A, R, R.0 + 0x10000, 0x8000, 0);
        assert_eq!(s.heat_over(A, R.0, R.0 + 0x17000, R.0 + 0x18000, 70, 90), 1);
        // Removing a hot texture takes it out of the hot plan.
        assert!(s.remove(3));
        assert_eq!(hot(71), 0);
    }
}
