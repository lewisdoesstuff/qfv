//! Roadmap B3 (`VICTORY_VK_TEX_SPARSE_BYPASS=1` in the backend; off by
//! default): class B pages that only textures read leave the sparse pool
//! instead of being pushed.
//!
//! **Why.** A page gets card backing when a list or a heap descriptor names
//! it as a buffer (naming-by-bound, `page.rs`). From then on every write to
//! it is pushed to the card at each submission (hashed, copied, re-armed)
//! until the budget's cold reclaim takes the backing back, which happens
//! only under memory pressure, at most every 250 ms. Streamed texture data
//! landing in such a page pays that path on every DirectStorage write
//! (canal-fast: about 11 ms a frame of `MemRelease::before`), although the
//! texture uploads read title bytes on the CPU (`with_page_bytes`), never
//! the pool.
//!
//! **What.** At a submission, before its pushes are hashed or armed, a page
//! with pushes loses its backing instead (the pushes are dropped) when all
//! of these hold:
//! 1. it is backed and was not named for more than `frames` frames, and
//!    never less than the name-done stride (`PageTable::unneeded_backed`;
//!    a page this submission's lists name is stamped now, or within the
//!    stride when its names were skipped as done);
//! 2. no alias of it is pinned (no heap buffer descriptor names it) or
//!    named since the take (a list recorded meanwhile);
//! 3. one of its aliases lies wholly inside the extents of live textures
//!    (`Engine::textures`, which `vk_tex` keeps);
//! 4. every unit of it is in a texture-source guard or CPU watch
//!    (`GuardTable::watched_masks`; WP-M20b, `VICTORY_VK_TEX_GUARDS`, on by
//!    default): a title store anywhere in it still faults and marks its
//!    textures once the card guard is gone, so stale detection is
//!    unchanged;
//! 5. it is CPU-owned: the card has not claimed it (a card-owned page needs
//!    a copy-back first).
//!
//! `PageTable::clear_backing` checks 2 again under its lock and queues the
//! zero binds; the backend frees the backings at this submission's epoch,
//! as the cold reclaim's (`reclaim_sections` is the same path).
//!
//! **Safety.** A page that leaves the pool is in the state of a texture
//! page nothing ever named as a buffer, the common case: the write log
//! still marks the textures over it (`WriteLog::drain` looks textures up
//! for unbacked pages too), and the texture-source guards over all of it
//! stay (`GuardTable::unback` keeps a watch's units armed). The first buffer consumer that names or
//! pins it again backs it at that submission, before its lists run, and
//! fills it with its current bytes: the promotion, counted in
//! `promoted_pages`.

use std::collections::HashSet;

// Plain std types (counters and a set no model checks), as the engine's
// `final_by_source`.
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use super::{Engine, ProtectAs, SubmissionPlan, locked};
use crate::page::Backing;
use crate::{PAGE, PhysPage, Range};

fn lock_out(m: &Mutex<HashSet<PhysPage>>) -> MutexGuard<'_, HashSet<PhysPage>> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The bypass's counters since start (`tex_sparse_bypass:` on the backend's
/// 10 s line).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TexBypassCounters {
    /// Backed pages with pushes looked at.
    pub candidates: u64,
    /// Pages that left the pool, and the push bytes dropped with them.
    pub skipped_pages: u64,
    pub skipped_bytes: u64,
    /// Pages that left it and were backed again (a buffer named them).
    pub promoted_pages: u64,
    /// Candidates kept: named lately or pinned; not wholly under textures;
    /// card-owned; not wholly under a texture guard or watch.
    pub kept_named: u64,
    pub kept_not_tex: u64,
    pub kept_card: u64,
    pub kept_unwatched: u64,
}

/// The bypass's state in the engine.
#[derive(Default)]
pub(super) struct TexBypass {
    /// Pages that left the pool and were not backed again since (for
    /// `promoted_pages`; let go past [`MAX_TRACKED`]).
    out: Mutex<HashSet<PhysPage>>,
    /// Lock-free look before `out` at each take.
    any_out: AtomicU64,
    c: [AtomicU64; 8],
}

/// Pages kept in `TexBypass::out` at most (it only feeds a counter).
const MAX_TRACKED: usize = 1 << 20;

impl TexBypass {
    fn add(&self, i: usize, n: u64) {
        if n != 0 {
            self.c[i].fetch_add(n, Ordering::Relaxed);
        }
    }
}

/// Whether the extents of `textures` (parts of `page_range`) cover all of it.
pub(super) fn covered(page_range: Range, mut parts: Vec<Range>) -> bool {
    parts.sort_unstable_by_key(|r| r.start);
    let mut at = page_range.start;
    for p in parts {
        if p.start > at {
            return false;
        }
        at = at.max(p.end);
        if at >= page_range.end {
            return true;
        }
    }
    at >= page_range.end
}

impl Engine {
    /// Roadmap B3 (module doc above): the pages of `plan.push` that only
    /// textures read and nothing has named for more than `frames` frames
    /// lose their backing, and their pushes leave the plan. Returns the
    /// backings for the backend to free after this submission's binds (as
    /// `reclaim_sections`' are). Call between `begin_submission` and `arm`.
    pub fn bypass_texture_pages(
        &self,
        plan: &mut SubmissionPlan,
        frame: u32,
        frames: u32,
    ) -> Vec<(PhysPage, Backing)> {
        if (plan.push.runs.is_empty() && plan.hot_kept.is_empty()) || self.textures.is_empty() {
            return Vec::new();
        }
        // W40-3: a kept hot run's page is a pushed page, as before the
        // pre-judge.
        let mut pages: Vec<PhysPage> = plan
            .push
            .runs
            .iter()
            .chain(&plan.hot_kept)
            .map(|r| r.page)
            .collect();
        pages.sort_unstable();
        pages.dedup();
        let tb = &self.tex_bypass;
        tb.add(0, pages.len() as u64);
        let unneeded = self.pages.unneeded_backed(&pages, frame, frames);
        tb.add(4, (pages.len() - unneeded.len()) as u64);
        let mut tex_only: Vec<PhysPage> = Vec::with_capacity(unneeded.len());
        for (page, vas) in unneeded {
            let wholly = vas.iter().any(|&va| {
                let r = Range::new(va, PAGE);
                covered(r, self.textures.over(r).into_iter().map(|t| t.1).collect())
            });
            if wholly {
                tex_only.push(page);
            } else {
                tb.add(5, 1);
            }
        }
        // Every unit under a texture guard (or a CPU watch): a store there
        // keeps faulting without the card's guard.
        let watched = self.guards.watched_masks(&tex_only);
        let before = tex_only.len();
        let mut k = 0;
        tex_only.retain(|_| {
            k += 1;
            watched[k - 1] == u16::MAX
        });
        tb.add(7, (before - tex_only.len()) as u64);
        if tex_only.is_empty() {
            return Vec::new();
        }
        let split = self.owners.split_reclaim(&tex_only);
        tb.add(6, split.copy_back_first.len() as u64);
        let freed = self.pages.clear_backing(&split.now);
        // Named or pinned since `unneeded_backed` looked: kept.
        tb.add(4, (split.now.len() - freed.len()) as u64);
        if freed.is_empty() {
            return Vec::new();
        }
        let gone: HashSet<PhysPage> = freed.iter().map(|(p, _)| *p).collect();
        let list: Vec<PhysPage> = freed.iter().map(|(p, _)| *p).collect();
        for &p in &list {
            self.owners.forget_page(p);
        }
        {
            // Unbacked pages are CPU memory again: no guard (a watch keeps
            // its own).
            let _p = self.lock_protect_pages(&list);
            let ops = self.guards.unback(&list);
            if let Some(protector) = self.protector.get() {
                protector.protect_as(super::Vp::Reclaim, &ops);
            }
        }
        {
            let mut carry = locked(&self.carry);
            carry.backed.retain(|p| !gone.contains(p));
            carry.hot.retain(|r| !gone.contains(&r.page));
        }
        let mut bytes = 0u64;
        plan.push.runs.retain(|r| {
            let drop = gone.contains(&r.page);
            if drop {
                bytes += u64::from(r.len);
            }
            !drop
        });
        bytes += plan
            .hot_kept
            .iter()
            .filter(|r| gone.contains(&r.page))
            .map(|r| u64::from(r.len))
            .sum::<u64>();
        self.drop_kept(&mut plan.hot_kept, |p| gone.contains(&p));
        tb.add(1, list.len() as u64);
        tb.add(2, bytes);
        {
            let mut out = lock_out(&tb.out);
            if out.len() + list.len() > MAX_TRACKED {
                out.clear();
            }
            out.extend(list);
            tb.any_out.store(out.len() as u64, Ordering::Relaxed);
        }
        freed
    }

    /// Counts the pages of `back` that the bypass had taken out of the pool
    /// (a buffer consumer named them again: promoted on demand).
    pub(super) fn note_tex_bypass_backs(&self, back: &[PhysPage]) {
        let tb = &self.tex_bypass;
        if back.is_empty() || tb.any_out.load(Ordering::Relaxed) == 0 {
            return;
        }
        let mut out = lock_out(&tb.out);
        let mut n = 0;
        for p in back {
            if out.remove(p) {
                n += 1;
            }
        }
        tb.any_out.store(out.len() as u64, Ordering::Relaxed);
        drop(out);
        tb.add(3, n);
    }

    /// The bypass's counters since start.
    pub fn tex_bypass_counters(&self) -> TexBypassCounters {
        let c = |i: usize| self.tex_bypass.c[i].load(Ordering::Relaxed);
        TexBypassCounters {
            candidates: c(0),
            skipped_pages: c(1),
            skipped_bytes: c(2),
            promoted_pages: c(3),
            kept_named: c(4),
            kept_not_tex: c(5),
            kept_card: c(6),
            kept_unwatched: c(7),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::covered;
    use crate::engine::{Engine, Protector};
    use crate::guard::{GuardOp, Protect};
    use crate::log::Producer;
    use crate::page::Backing;
    use crate::{
        ArenaId, Class, GpuEpoch, Home, Kind, PAGE, PhysPage, Range, SectionId, TextureId,
    };
    use std::sync::{Arc, Mutex};

    const POOL: Range = Range::new(1 << 34, 1 << 30);
    const A: u64 = 1 << 34;

    #[derive(Default)]
    struct Log(Mutex<Vec<GuardOp>>);
    struct P(Arc<Log>);
    impl Protector for P {
        fn protect(&self, ops: &[GuardOp]) {
            self.0.0.lock().unwrap().extend_from_slice(ops);
        }
    }

    fn pg(page: u32) -> PhysPage {
        PhysPage {
            section: SectionId(1),
            page,
        }
    }

    /// An engine with a guard protector, and `pages` pages mapped from `A`
    /// on, each backed at frame 1 (named by a buffer then).
    fn backed(pages: u32) -> (Engine, Arc<Log>) {
        let e = Engine::new(POOL);
        e.edit_ranges(|t| {
            t.insert(
                POOL,
                Home {
                    class: Class::Section,
                    kind: Kind::CardOnly,
                    arena: ArenaId(1),
                    offset: 0,
                },
            )
            .unwrap()
        });
        let log = Arc::new(Log::default());
        e.set_protector(Box::new(P(log.clone())));
        for i in 0..pages {
            e.map(A + u64::from(i) * PAGE, pg(i));
        }
        let plan = e.begin_submission(1, &[Range::new(A, u64::from(pages) * PAGE)]);
        assert_eq!(plan.back.len(), pages as usize);
        for (i, &p) in plan.back.iter().enumerate() {
            e.backed(
                p,
                Backing {
                    block: 0,
                    page: i as u32,
                },
            );
        }
        e.arm(&plan);
        e.take_binds();
        (e, log)
    }

    /// A DirectStorage write over the whole of page `i`.
    fn stream(e: &Engine, i: u32) {
        e.record(Range::new(A + u64::from(i) * PAGE, PAGE), Producer::Hle);
    }

    /// A streamed page only a texture covers: young, it is pushed; once
    /// nothing has named it for longer than the threshold, its pushes go and
    /// so does its backing (zero bind, guard open), and the texture is still
    /// marked. A buffer that names it again backs and fills it at once.
    #[test]
    fn a_texture_only_page_leaves_the_pool_and_a_buffer_name_brings_it_back() {
        let (e, log) = backed(1);
        e.textures.watch(TextureId(5), Range::new(A, PAGE));
        assert!(e.guard_texture_source(TextureId(5), &[Range::new(A, PAGE)]));
        stream(&e, 0);
        let mut plan = e.begin_submission(3, &[]);
        assert!(
            e.bypass_texture_pages(&mut plan, 3, 4).is_empty(),
            "named 2 frames ago"
        );
        assert!(!plan.push.runs.is_empty());
        e.arm(&plan);
        stream(&e, 0);
        let mut plan = e.begin_submission(9, &[]);
        assert!(
            plan.dirty_textures.iter().any(|(t, _)| *t == TextureId(5)),
            "the texture hears of the write"
        );
        let freed = e.bypass_texture_pages(&mut plan, 9, 4);
        assert_eq!(freed, vec![(pg(0), Backing { block: 0, page: 0 })]);
        assert!(
            plan.push.runs.is_empty(),
            "no push, hash or re-arm: {:?}",
            plan.push.runs
        );
        assert_eq!(e.pages.backings(&[pg(0)]), vec![None]);
        let binds = e.take_binds();
        assert!(
            binds.iter().all(|b| b.to.is_none()) && !binds.is_empty(),
            "{binds:?}"
        );
        // The texture's guard stays: a title store there still faults.
        assert_eq!(e.guards.watched_masks(&[pg(0)]), vec![u16::MAX]);
        assert!(
            !log.0
                .lock()
                .unwrap()
                .iter()
                .any(|o| o.page == pg(0) && o.to == Protect::Open),
            "the texture guard is kept armed"
        );
        assert!(matches!(
            e.on_touch(pg(0), 0x2000, true),
            crate::engine::Touch::Watched(_)
        ));
        e.arm(&plan);
        let c = e.tex_bypass_counters();
        assert_eq!(
            (c.skipped_pages, c.skipped_bytes, c.promoted_pages),
            (1, PAGE, 0)
        );
        // Written again while out of the pool: nothing to push, the texture
        // is still marked.
        stream(&e, 0);
        let plan = e.begin_submission(10, &[]);
        assert!(plan.push.runs.is_empty());
        assert!(plan.dirty_textures.iter().any(|(t, _)| *t == TextureId(5)));
        // A vertex buffer over it: backed again before its list runs.
        let plan = e.begin_submission(11, &[Range::new(A + 0x100, 0x40)]);
        assert_eq!(plan.back, vec![pg(0)]);
        assert_eq!(e.tex_bypass_counters().promoted_pages, 1);
    }

    /// What keeps a page in the pool: a pin (a heap buffer descriptor), a
    /// name in this submission or since its take, a texture over only part
    /// of it, a card claim, a page no texture guard covers.
    #[test]
    fn pinned_named_partly_textured_card_owned_and_unguarded_pages_stay() {
        let (e, _log) = backed(5);
        // Page 0: pinned. Page 1: half a texture. Page 2: card-owned.
        // Page 3: named again by this submission's lists. Page 4: a texture
        // with no source guard.
        e.pin(Range::new(A + 0x10, 0x10));
        e.textures.watch(TextureId(1), Range::new(A, 4 * PAGE));
        e.textures.forget(TextureId(1));
        e.textures.watch(TextureId(2), Range::new(A, PAGE));
        e.textures
            .watch(TextureId(3), Range::new(A + PAGE, PAGE / 2));
        e.textures
            .watch(TextureId(4), Range::new(A + 2 * PAGE, 3 * PAGE));
        assert!(e.guard_texture_source(TextureId(2), &[Range::new(A, 4 * PAGE)]));
        e.end_submission(&[Range::new(A + 2 * PAGE, 0x40)], GpuEpoch([7, 0, 0]));
        for i in 0..5 {
            stream(&e, i);
        }
        let mut plan = e.begin_submission(40, &[Range::new(A + 3 * PAGE, 4)]);
        let pushed = plan.push.runs.len();
        assert!(e.bypass_texture_pages(&mut plan, 40, 4).is_empty());
        assert_eq!(plan.push.runs.len(), pushed);
        let c = e.tex_bypass_counters();
        assert_eq!(c.skipped_pages, 0);
        assert_eq!(
            (c.kept_named, c.kept_not_tex, c.kept_card, c.kept_unwatched),
            (2, 1, 1, 1),
            "{c:?}"
        );
        // A name set after the take (a list recorded meanwhile) keeps it too.
        e.arm(&plan);
        e.textures.watch(TextureId(3), Range::new(A + PAGE, PAGE));
        stream(&e, 1);
        let mut plan = e.begin_submission(50, &[]);
        e.name(Range::new(A + PAGE, 4));
        assert!(e.bypass_texture_pages(&mut plan, 50, 4).is_empty());
        e.arm(&plan);
        e.arm(&plan);
        // The next take stamps it (named at 60): still young then.
        stream(&e, 1);
        let mut plan = e.begin_submission(60, &[]);
        assert!(e.bypass_texture_pages(&mut plan, 60, 4).is_empty());
        e.arm(&plan);
        // Nothing names it after that: it goes.
        stream(&e, 1);
        let mut plan = e.begin_submission(70, &[]);
        assert_eq!(e.bypass_texture_pages(&mut plan, 70, 4).len(), 1);
    }

    #[test]
    fn coverage_needs_every_byte() {
        let p = Range::new(0x10000, 0x10000);
        assert!(covered(p, vec![Range::new(0x10000, 0x10000)]));
        assert!(covered(
            p,
            vec![Range::new(0x18000, 0x8000), Range::new(0x10000, 0x8000)]
        ));
        assert!(!covered(
            p,
            vec![Range::new(0x10000, 0x7000), Range::new(0x18000, 0x8000)]
        ));
        assert!(!covered(p, vec![Range::new(0x10000, 0xffff)]));
        assert!(!covered(p, vec![]));
    }
}
