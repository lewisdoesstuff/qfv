//! The two-phase swap of a texture's image: begun as one batch per step,
//! finished once the card has copied, and the views re-pointed between.

use super::*;

/// How a phase 1 went.
pub(super) enum Started {
    Yes,
    Failed,
    Skipped,
    /// The texture's usage (render target, depth target or storage image)
    /// keeps it out of residency: counted, nothing started, and the policy
    /// has let it go.
    Refused,
    /// The old image's creation transition is still queued in the prelude: not
    /// this step (any batch flushes it); the candidate stays.
    Waits,
}

/// The phase-1 jobs of one step, begun together by
/// [`Textures::flush_swaps`] (vk-residency-batch, 12-09): one card item, so
/// one `st` and one `vkQueueSubmit2`, for every swap the step starts (run
/// 1767 / WPR 1763: ~700 separate items a second, mostly superseded shrinks;
/// 54% of the step's CPU and two thirds of its wall, much of it waiting for
/// `st`). Each job's pending entry was made, and its image allocated, when it
/// was queued; until the flush the entry has no `new` (as during the old
/// single-swap card call), so nothing else starts or finishes a swap of it.
pub(crate) struct SwapBatch {
    /// Begin each job as soon as it is queued (`VICTORY_VK_RESID_BATCH=0`,
    /// and `Textures::start_swap`, the tests' single swap).
    immediate: bool,
    pub(super) jobs: Vec<BatchJob>,
}

/// One queued phase 1.
pub(super) struct BatchJob {
    pub(super) id: TextureId,
    /// The image the swap copies from, held until the item has gone out
    /// (a release meanwhile stored a `last` from before the item: its
    /// `used_until` is raised to `E_copy` then, [`Textures::fill_swap`]).
    pub(super) cur: Arc<TexImage>,
    pub(super) prepared: Prepared,
    pub(super) from: u32,
    pub(super) to: u32,
    pub(super) mv: bool,
}

impl SwapBatch {
    pub(crate) fn new(immediate: bool) -> SwapBatch {
        SwapBatch {
            immediate,
            jobs: Vec::new(),
        }
    }

    /// The step's batch: deferred unless `VICTORY_VK_RESID_BATCH=0`.
    pub(super) fn for_step() -> SwapBatch {
        SwapBatch::new(!resid_batch_on())
    }

    pub(crate) fn len(&self) -> usize {
        self.jobs.len()
    }
}

/// `VICTORY_VK_RESID_BATCH` (default on; `=0` begins every swap on its own
/// item, as before).
pub(crate) fn resid_batch_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VICTORY_VK_RESID_BATCH").is_ok_and(|v| v.trim() == "0"))
}

/// vk-repoint-res-cut: `VICTORY_VK_FIN_LAST_ASYNC` (default on; `0` off):
/// phase 2 ([`Textures::finish_swaps`]) leaves the replaced images' `last`
/// to `vk-dead-drain` instead of reading `submitted()` itself (only while
/// the drainer runs).
pub(super) fn fin_last_async_on() -> bool {
    crate::toggled!("VICTORY_VK_FIN_LAST_ASYNC", on)
}

/// vk-repoint-res-cut: phase-2 batches that left `last` to the drainer (10 s).
pub(super) static FIN_DEFERRED: AtomicU64 = AtomicU64::new(0);

/// vk-residency-batch: 10 s totals of the batches begun: items (card
/// calls), swaps in them, the largest, and ns spent beginning them; then the
/// phase-2 batches (one `submitted()` each) and the swaps they finished.
pub(super) static RESID_BATCH: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// A swap in flight. The entry is made *before* phase 1 (with `new: None`) so
/// a release-hook call that lands while phase 1 is running is in its window.
pub(super) struct Pending {
    pub(super) id: TextureId,
    /// The hook sequence read before phase 1 started: every hook call numbered
    /// above it may have uploaded to the old image outside what the copy
    /// waits for (a release handed in between), so those subresources are
    /// re-marked on the new image.
    pub(super) seq0: u64,
    /// The new image, invisible to lists until phase 2; `None` while phase 1
    /// is running, and again once phase 2 has claimed it.
    pub(super) new: Option<tex::Texture>,
    /// The copy item's epoch: phase 2 waits for it.
    pub(super) e_copy: GpuEpoch,
    /// vk-fix-slot-audit: `submitted()` read after phase 2 made the new
    /// image's views ([`TexCard::prepare_views`]); the re-point waits for it
    /// (`None`: not made yet).
    pub(super) views_gate: Option<GpuEpoch>,
    /// The finest level the new image holds (the policy's resident level
    /// once phase 2 is done).
    pub(super) to: u32,
    /// Bytes a shrink frees once done (0 for a grow): counted against the
    /// pressure while the swap is in flight.
    pub(super) freed: u64,
    /// A grow (`to` finer than the image it replaces), not a shrink or a
    /// move: `bake_flush` waits only for these.
    pub(super) grow: bool,
    /// Subresources the release hook handled for this texture in calls
    /// numbered above `seq0` (uploaded to the old image, or returned not
    /// done): outstanding for the new image at the swap.
    pub(super) window: BTreeSet<u32>,
    /// What phase 1 itself returned as not done (the new image lacks them).
    pub(super) not_done: Vec<u32>,
}

/// [`Textures::swap_views`]'s answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SwapViews {
    /// Re-point now.
    Ready,
    /// The gate is not reached yet.
    Wait,
    /// Views were made now: the gate is read after them.
    Made,
}

/// vk-fix-slot-audit: swaps whose re-point waited for their views' gate.
pub(crate) static SWAP_VIEWS_GATED: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_VK_SWAP_VIEWS_FIRST` (on; `=0` off, the escape hatch): a swap's
/// new image gets its views before its re-point, and the re-point waits until
/// everything submitted before they were made is done
/// ([`TexCard::prepare_views`]; runs 1846-1850's device losses).
pub(crate) fn swap_views_first_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_SWAP_VIEWS_FIRST").map_or(true, |v| v.trim() != "0")
    })
}

#[derive(Default)]
pub(super) struct Resid {
    /// Grow candidates, deduped by `VkTexture::queued`.
    pub(super) grow: Vec<TextureId>,
    /// Swaps in flight, oldest first; at most one per texture.
    pub(super) pending: Vec<Pending>,
    /// WP-M17 (`vk_tex/presence.rs`): textures whose presence is to be
    /// recomputed at the next step (the engine's feed, drained into here, and
    /// each new texture once).
    pub(super) recompute: BTreeSet<TextureId>,
    /// Presence grows: the title mapped finer levels, oldest first.
    pub(super) presence_grow: Vec<TextureId>,
    /// The ids in `presence_grow` (its dedupe; main 12-04).
    pub(super) presence_set: HashSet<TextureId>,
    /// When the last pressure pick that started nothing was made (`now_ms`;
    /// 0: none pending).
    pub(super) evict_pick_ms: u64,
    /// Picked pressure shrinks not started yet (texture, to, freed).
    pub(super) evict_queue: std::collections::VecDeque<(TextureId, u32, u64)>,
    /// Textures in the arena's draining blocks, to move (main 12-04).
    pub(super) drain_queue: std::collections::VecDeque<TextureId>,
    /// When the drain set was last picked (`now_ms`).
    pub(super) drain_pick_ms: u64,
    /// Presence shrinks waiting out the hysteresis, by texture.
    pub(super) shrink_wait: HashMap<TextureId, presence::ShrinkWait>,
    /// `(frame, wait)` of the last walk of `shrink_wait` that left nothing
    /// due behind: until the frame or the wait changes nothing more can be
    /// due (a new entry waits from the current frame, and the wait is at
    /// least one frame), so the walk is skipped.
    pub(super) shrinks_scanned: Option<(u32, u32)>,
    /// Superseded textures no slot names, to shrink to their coarsest level
    /// (the audit fills it; the step drains it).
    pub(super) super_shrink: Vec<TextureId>,
    /// Bytes pressure shrinks freed, finished within the last second: they
    /// have not shown in the budget reading yet.
    pub(super) freed_recent: Vec<(u64, u64)>,
}

impl Resid {
    /// Removes and returns the swap in flight of `id`, if any.
    pub(super) fn take_pending(&mut self, id: TextureId) -> Option<Pending> {
        let at = self.pending.iter().position(|p| p.id == id)?;
        Some(self.pending.remove(at))
    }

    /// Forgets `id`'s presence work (Release).
    pub(super) fn forget_presence(&mut self, id: TextureId) {
        self.recompute.remove(&id);
        if self.presence_set.remove(&id) {
            self.presence_grow.retain(|&g| g != id);
        }
        self.shrink_wait.remove(&id);
    }
}

impl Textures {
    /// Phase 1 for `id`: levels `to..`. The pending entry is made first (so
    /// hook calls during the card call are in its window), the card called
    /// with nothing held, the entry filled in. `freed` is what a shrink will
    /// free, for the pressure accounting.
    /// Begun on its own item at once (the tests' single swap; the step
    /// queues into its batch with [`Self::queue_swap`]).
    #[cfg(test)]
    pub(super) fn start_swap(
        &self,
        card: &dyn TexCard,
        id: TextureId,
        to: u32,
        freed: u64,
    ) -> Started {
        self.queue_swap(card, id, to, freed, false, &mut SwapBatch::new(true))
    }

    /// `start_swap` into `batch` (begun at its flush, or at once if it is
    /// immediate), or with `mv` a move: same levels, another place. Queued
    /// is `Started::Yes`; a job whose item then fails is counted at the
    /// flush ([`Self::flush_swaps`]).
    pub(super) fn queue_swap(
        &self,
        card: &dyn TexCard,
        id: TextureId,
        to: u32,
        freed: u64,
        mv: bool,
        batch: &mut SwapBatch,
    ) -> Started {
        let Some(vk) = self.by_id(id) else {
            return Started::Skipped;
        };
        let from = vk.first_level();
        if vk.last().is_some() || (to == from) != mv {
            return Started::Skipped;
        }
        // Held small (superseded, no slot): no grow until a slot names it.
        if to < from && vk.held_small.load(Relaxed) {
            return Started::Skipped;
        }
        // Hybrid B3: a texture whose host backing was post-upload decommitted
        // must never shrink or grow from host memory (GPU->GPU relocate `mv`
        // remains safe).
        if !mv && vk.host_decommitted.load(Acquire) {
            card.policy().forget(id);
            return Started::Skipped;
        }
        let cur = vk.texture();
        // Residency only touches sampled-only textures: `tex::create` does
        // not track the others, so this is a texture the policy was made to
        // hold anyway. Counted, not retried (the policy lets it go, so
        // neither `to_grow` nor the evictions offer it again). Before the
        // prelude check: that wait would be for nothing.
        if !tex::residency_eligible(cur.desc.usage) {
            self.counts.swap_refused_usage.fetch_add(1, Relaxed);
            card.policy().forget(id);
            tracing::warn!(
                texture = id.0,
                usage = ?cur.desc.usage,
                "vk texture residency: refused (render, depth or storage usage)"
            );
            return Started::Refused;
        }
        // The old image must have had its creation transition recorded by a
        // batch (the prelude flushes at any release): that was handed to the
        // card before this returns `false`, and `submitted()` (read inside
        // `swaps_begin`, after this) covers it.
        if card.prelude_queued(cur.image) {
            self.counts.swap_waits_prelude.fetch_add(1, Relaxed);
            return Started::Waits;
        }
        // Read before the card call (which reads `submitted()` inside): every
        // hook call numbered up to here is a release already handed, so its
        // uploads are in what the copy waits for.
        let seq0 = self.hook_seq.load(Acquire);
        {
            let mut r = lock(&self.resid);
            if r.pending.iter().any(|p| p.id == id) {
                return Started::Skipped;
            }
            // Re-check under `self.resid` (paired with `visit::finish_visit_out`)
            // so a racing post-upload decommit can never overlap a shrink/grow.
            if !mv && vk.host_decommitted.load(Acquire) {
                drop(r);
                card.policy().forget(id);
                return Started::Skipped;
            }
            vk.swap_maybe
                .store(true, std::sync::atomic::Ordering::SeqCst);
            r.pending.push(Pending {
                id,
                seq0,
                new: None,
                e_copy: GpuEpoch::default(),
                views_gate: None,
                to,
                freed,
                grow: to < from,
                window: BTreeSet::new(),
                not_done: Vec::new(),
            });
        }
        let prepared = match card.swap_prepare(&cur, to, mv) {
            Ok(p) => p,
            Err(e) => {
                self.take_pending(id);
                self.counts.swaps_failed.fetch_add(1, Relaxed);
                tracing::warn!(texture = id.0, error = %e, "vk texture residency: phase 1 failed");
                return Started::Failed;
            }
        };
        batch.jobs.push(BatchJob {
            id,
            cur,
            prepared,
            from,
            to,
            mv,
        });
        if batch.immediate {
            return self
                .flush_swaps(card, batch)
                .pop()
                .unwrap_or(Started::Failed);
        }
        Started::Yes
    }

    /// Begins every job of `batch` on one card item (phase 1's second
    /// half) and fills in their pending entries: one result per job, in
    /// order (`Yes`; `Skipped` when the texture was released meanwhile, its
    /// new image retired; `Failed`, the entry dropped). Nothing held across
    /// the card call.
    pub(super) fn flush_swaps(&self, card: &dyn TexCard, batch: &mut SwapBatch) -> Vec<Started> {
        let jobs = std::mem::take(&mut batch.jobs);
        if jobs.is_empty() {
            return Vec::new();
        }
        let t0 = std::time::Instant::now();
        let mut metas = Vec::with_capacity(jobs.len());
        let mut preps = Vec::with_capacity(jobs.len());
        for j in jobs {
            preps.push(j.prepared);
            metas.push((j.id, j.cur, j.from, j.to, j.mv));
        }
        let n = metas.len();
        let begun = card.swaps_begin(metas.iter().zip(preps).map(|(m, p)| (&**m.1, p)).collect());
        debug_assert_eq!(begun.len(), n);
        RESID_BATCH[0].fetch_add(1, Relaxed);
        RESID_BATCH[1].fetch_add(n as u64, Relaxed);
        RESID_BATCH[2].fetch_max(n as u64, Relaxed);
        let mut out = Vec::with_capacity(n);
        let mut begun = begun.into_iter();
        for (id, cur, from, to, mv) in metas {
            let r = begun
                .next()
                .unwrap_or_else(|| Err("the card returned no result for the swap".into()));
            out.push(self.fill_swap(card, id, &cur, from, to, mv, r));
        }
        RESID_BATCH[3].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        out
    }

    /// One job's result: its pending entry gets the new image and `E_copy`.
    #[allow(clippy::too_many_arguments)]
    fn fill_swap(
        &self,
        card: &dyn TexCard,
        id: TextureId,
        cur: &TexImage,
        from: u32,
        to: u32,
        mv: bool,
        begun: Result<Swap, String>,
    ) -> Started {
        match begun {
            Ok(swap) => {
                let mut r = lock(&self.resid);
                self.counts
                    .swap_not_done
                    .fetch_add(swap.not_done.len() as u64, Relaxed);
                if let Some(p) = r.pending.iter_mut().find(|p| p.id == id) {
                    p.new = Some(swap.new);
                    p.e_copy = swap.e_copy;
                    p.not_done = swap.not_done;
                    drop(r);
                    if mv {
                        self.counts.swaps_moved.fetch_add(1, Relaxed);
                    } else if to < from {
                        self.counts.swaps_grown.fetch_add(1, Relaxed);
                    } else {
                        self.counts.swaps_shrunk.fetch_add(1, Relaxed);
                    }
                    Started::Yes
                } else {
                    // Released while phase 1 ran: nothing ever named the new
                    // image, so everything submitted so far covers it. The
                    // release read its `last` before the item went out, and
                    // the item reads `cur` until `E_copy` (a release after
                    // this check reads a later `last`: it takes the entry
                    // first, then `submitted()`).
                    drop(r);
                    cur.used_until(swap.e_copy);
                    card.retire_replaced(swap.new, card.submitted());
                    self.counts.retired_replaced.fetch_add(1, Relaxed);
                    Started::Skipped
                }
            }
            Err(e) => {
                self.take_pending(id);
                self.counts.swaps_failed.fetch_add(1, Relaxed);
                // A shrink that did not happen: the texture is not held
                // small (the superseded shrink set the flag when it queued).
                if !mv
                    && to > from
                    && let Some(vk) = self.by_id(id)
                    && vk.first_level() < to
                {
                    vk.held_small.store(false, Relaxed);
                }
                tracing::warn!(texture = id.0, error = %e, "vk texture residency: phase 1 failed");
                Started::Failed
            }
        }
    }

    /// vk-fix-slot-audit: whether swap `id` (its copy reached) may re-point
    /// now. Its new image's views are made first ([`TexCard::prepare_views`],
    /// no lock of ours held): `Made` when that made any (the caller reads
    /// the gate, `submitted()`, after), `Wait` while the gate is not reached,
    /// `Ready` when every view the re-point writes was made before a gate
    /// the card has passed (or none is needed: no slot names the key, or the
    /// texture went, which `finish_swaps` handles).
    pub(super) fn swap_views(&self, card: &dyn TexCard, id: TextureId) -> SwapViews {
        if !swap_views_first_on() {
            return SwapViews::Ready;
        }
        let Some(vk) = self.by_id(id) else {
            return SwapViews::Ready;
        };
        let (gate, new) = {
            let r = lock(&self.resid);
            let Some(p) = r.pending.iter().find(|p| p.id == id) else {
                return SwapViews::Ready;
            };
            let Some(n) = p.new.as_ref() else {
                return SwapViews::Ready;
            };
            // Without the source: no view depends on it, and it is the one
            // part of a description that owns memory.
            let desc = tex::TextureDesc {
                source: None,
                ..n.desc
            };
            (p.views_gate, (n.image, desc, n.first_level))
        };
        if let Some(g) = gate
            && !card.reached(g)
        {
            return SwapViews::Wait;
        }
        let twinned = vk.twin().is_some();
        if card.prepare_views(vk.key(), new.0, &new.1, new.2, twinned) > 0 {
            SwapViews::Made
        } else {
            SwapViews::Ready
        }
    }

    /// Phase 2 for `id` (its copy is reached): swap, re-point, `last`, the
    /// old image's retire, the dirty set, the policy. `false` when the texture
    /// was released meanwhile (the new image is retired instead).
    pub(super) fn finish_swap(&self, card: &dyn TexCard, id: TextureId) -> bool {
        self.finish_swaps(card, &[id]) == 1
    }

    /// Phase 2 for every texture of `ids` (each copy reached), counting the
    /// ones finished: each swap and re-point in turn, then **one** `last =
    /// submitted()` read after all the re-points for all the old images
    /// (vk-residency-batch: `submitted()` takes the submitter's lock, which
    /// the step waited for once per swap behind `vk-pipe-submit`; a later
    /// `last` only retires an old image later), then each texture's dirty
    /// set and policy. A texture released meanwhile has its new image
    /// retired instead (not counted).
    pub(super) fn finish_swaps(&self, card: &dyn TexCard, ids: &[TextureId]) -> usize {
        if ids.is_empty() {
            return 0;
        }
        let t0 = std::time::Instant::now();
        // Claim the new images: another thread's step skips an entry without
        // one. vk-audit-spike-killer: one `resid` lock and one walk of the
        // swaps in flight for all of `ids` (was a lock and a walk each).
        let claimed: Vec<(TextureId, tex::Texture, u32)> = {
            let mut r = lock(&self.resid);
            let mut out = Vec::with_capacity(ids.len());
            for &id in ids {
                if let Some(p) = r.pending.iter_mut().find(|p| p.id == id)
                    && let Some(n) = p.new.take()
                {
                    out.push((id, n, p.to));
                }
            }
            out
        };
        if claimed.is_empty() {
            return 0;
        }
        let mut gone: Vec<(TextureId, tex::Texture)> = Vec::new();
        let mut to_swap: Vec<(TextureId, tex::Texture, u32, Arc<VkTexture>)> =
            Vec::with_capacity(claimed.len());
        for (id, new, to) in claimed {
            match self.by_id(id) {
                Some(v) if v.last().is_none() => to_swap.push((id, new, to, v)),
                _ => gone.push((id, new)),
            }
        }
        let t1 = std::time::Instant::now();
        let mut swapped = Vec::with_capacity(to_swap.len());
        for (id, new, to, vk) in to_swap {
            // The swap first, then the entry's window is read (a hook call
            // that noted itself before the swap is in it; one after sees the
            // new image).
            let old = vk.swap_image(new);
            card.repoint(vk.key(), &vk);
            swapped.push((id, to, old));
        }
        let t2 = std::time::Instant::now();
        // After every re-point: a list submitted before one read its old
        // image. A texture released meanwhile has its new image retired at
        // the same `last` (was one `submitted()` each).
        // vk-repoint-res-cut: with `vk-dead-drain` running, not read here
        // (`submitted()` waits for the submitter's `st`: 133-950 ms a 10 s
        // window on the title's threads in run 1792); the drain reads it
        // after taking the images out of its queue, which they enter after
        // these re-points ([`TexImage::replace_later`]).
        let defer = fin_last_async_on() && self.drainer.running();
        let last = (!defer).then(|| card.submitted());
        let t3 = std::time::Instant::now();
        for (id, new) in gone {
            match last {
                Some(last) => {
                    card.retire_replaced(new, last);
                    self.counts.retired_replaced.fetch_add(1, Relaxed);
                }
                None => self.dead.push_replaced(new),
            }
            self.take_pending(id);
        }
        if defer {
            FIN_DEFERRED.fetch_add(1, Relaxed);
        }
        if swapped.is_empty() {
            FIN_SUB_NS[0].fetch_add(t1.saturating_duration_since(t0).as_nanos() as u64, Relaxed);
            FIN_SUB_NS[2].fetch_add(t3.saturating_duration_since(t2).as_nanos() as u64, Relaxed);
            if defer {
                self.drain_dead();
            }
            return 0;
        }
        let n = swapped.len();
        // Their entries, under one `resid` lock.
        let taken: Vec<Option<Pending>> = {
            let mut r = lock(&self.resid);
            swapped
                .iter()
                .map(|(id, _, _)| {
                    let at = r.pending.iter().position(|p| p.id == *id)?;
                    Some(r.pending.remove(at))
                })
                .collect()
        };
        let mut freed: Vec<u64> = Vec::new();
        let mut outstanding_all: Vec<(TextureId, BTreeSet<u32>)> = Vec::new();
        let mut resident: Vec<(TextureId, Option<u32>)> = Vec::with_capacity(n);
        for ((id, to, old), p) in swapped.into_iter().zip(taken) {
            match last {
                Some(last) => old.replace_at(last),
                None => old.replace_later(),
            }
            drop(old);
            // The new image's outstanding subresources: what the old image
            // had outstanding stays in `table.pending[id]` (not-done ones
            // count); to it come what the hook handled after the copy was
            // ordered and what phase 1 itself left not done.
            if let Some(p) = p {
                // A pressure shrink's bytes are still in the budget reading
                // for a moment: the ledger keeps them "covered"
                // ([`RETIRE_LAG_MS`]).
                if p.freed > 0 {
                    freed.push(p.freed);
                }
                let mut outstanding = p.window;
                outstanding.extend(p.not_done);
                if !outstanding.is_empty() {
                    outstanding_all.push((id, outstanding));
                }
            }
            resident.push((id, Some(to)));
        }
        if !outstanding_all.is_empty() {
            let mut missed = Vec::new();
            {
                let mut table = lock(&self.table);
                for (id, outstanding) in outstanding_all {
                    if self.ids.contains_key(&id) {
                        table.pending.entry(id).or_default().extend(outstanding);
                    } else {
                        missed.push(id);
                    }
                }
            }
            for id in missed {
                self.missed(card, id);
            }
        }
        card.policy().set_resident_many(&resident);
        self.counts.swaps_finished.fetch_add(n as u64, Relaxed);
        {
            let presence = self.presence_on.load(Relaxed);
            if presence || !freed.is_empty() {
                let at = if freed.is_empty() { 0 } else { card.now_ms() };
                let mut r = lock(&self.resid);
                r.freed_recent.extend(freed.into_iter().map(|b| (at, b)));
                // The title may have mapped or unmapped more while the swap
                // ran (the step compared its presence with the image of that
                // time): look once more, with the image it has now.
                if presence {
                    r.recompute.extend(resident.iter().map(|&(id, _)| id));
                }
            }
        }
        let t4 = std::time::Instant::now();
        FIN_SUB_NS[0].fetch_add(t1.saturating_duration_since(t0).as_nanos() as u64, Relaxed);
        FIN_SUB_NS[1].fetch_add(t2.saturating_duration_since(t1).as_nanos() as u64, Relaxed);
        FIN_SUB_NS[2].fetch_add(t3.saturating_duration_since(t2).as_nanos() as u64, Relaxed);
        FIN_SUB_NS[3].fetch_add(t4.saturating_duration_since(t3).as_nanos() as u64, Relaxed);
        RESID_BATCH[4].fetch_add(1, Relaxed);
        RESID_BATCH[5].fetch_add(n as u64, Relaxed);
        if defer {
            // The old images whose last Arc this was are queued: wake the
            // drainer (an atomic swap when it is already woken).
            self.drain_dead();
        }
        n
    }
}
