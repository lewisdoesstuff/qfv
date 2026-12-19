//! The title's streaming as the residency step's primary signal (WP-M17;
//! design `vk/wp-m17-residency-live-2026-12-02.md` §1): a level of a texture
//! is present when every 64 KiB page of its source range is mapped, and the
//! image holds the finest unbroken present run down to the mip tail.
//!
//! - **Feed.** xmem's `mapped` and `unmapped` hooks call
//!   `Engine::presence_changed`; the step drains the engine's queue
//!   ([`TexCard::take_presence_changed`]) into `Resid::recompute` (with every
//!   new texture once, for a map that landed between the page-table read at
//!   create and the engine's watch) and recomputes presence for those
//!   textures only ([`Textures::presence_recompute`]): `card.presence(desc)`,
//!   then `policy.set_present` per level, then the policy's
//!   [`target`](victory_mem::resid::ResidencyPolicy::target).
//! - **Grow** (the title mapped finer levels): `target < held` goes straight
//!   into `presence_grow`, with no stamp gate: the title asked for it. It
//!   starts through the same caps as any grow (items, time, and bytes per
//!   call, and the budget's room), oldest first; what does not fit waits and
//!   is counted (`presence_backlog_*`) and logged, rate-limited.
//! - **Shrink** (the title unmapped finer levels): `target > held` waits
//!   [`SHRINK_FRAMES`] frames first ([`ShrinkWait`]); it needs no pressure.
//!   A remap that comes back first cancels the wait
//!   (`presence_shrinks_cancelled`).
//!
//! # Why 60 frames
//!
//! The title's streamer unmaps and remaps pool pages within a few frames
//! (xmem logged ~274 maps and 289 unmaps a second in the house). A shrink
//! made too early costs a copy and a free, and the regrow a CPU detile of
//! the levels again (tens of ms of title-thread time for a large texture);
//! one made late costs only VRAM held a little longer, and VRAM only matters
//! near the budget (where the pressure shrink takes over). 60 frames is about
//! 2 s at 30 fps: far longer than the churn, shorter than
//! [`EVICT_MIN_AGE`](super::EVICT_MIN_AGE) (120) so the two shrinks agree on
//! the order of seconds. `VICTORY_VK_RES_SHRINK_FRAMES` overrides it.

use std::time::{Duration, Instant};

use super::*;

/// Frames a level must stay unmapped before the presence shrink drops it
/// (module doc: "Why 60 frames").
pub(crate) const SHRINK_FRAMES: u32 = 60;

/// How often the backlog of presence grows is logged at most.
const BACKLOG_LOG_MS: u64 = 1000;

/// A presence shrink waiting out the hysteresis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ShrinkWait {
    /// The frame the levels were first seen unmapped (the wait's start).
    pub since: u32,
    /// The finest level the image drops to once the wait is over: lowered
    /// when some of the levels come back, never raised (levels unmapped later
    /// start their own wait, once this shrink is done).
    pub to: u32,
}

/// `VICTORY_VK_RES_SHRINK_FRAMES` if set to a positive number; unset is 20,
/// the production profile's value (runs 2072..2089); `0` or text: the
/// presence step's own default.
pub(crate) fn shrink_frames_from_env() -> Option<u32> {
    let v = std::env::var("VICTORY_VK_RES_SHRINK_FRAMES").unwrap_or_else(|_| "20".into());
    v.trim().parse::<u32>().ok().filter(|&n| n > 0)
}

/// How a try at a grow went.
pub(super) enum Grow {
    Started(Started),
    /// The call's byte cap is reached: later.
    Cap,
    /// Usage plus its bytes would pass the low watermark: later.
    NoRoom,
}

impl Textures {
    /// Turns the presence follow on or off (`VICTORY_VK_RESIDENCY=1`): new
    /// textures are made at the present run and the step follows maps and
    /// unmaps. Also switches the engine's feed (it queues nothing while off).
    pub(crate) fn set_presence(&self, on: bool) {
        self.presence_on.store(on, Relaxed);
        if let Some(card) = self.card.get() {
            card.presence_feed(on);
        }
    }

    /// The hysteresis in frames (0 restores [`SHRINK_FRAMES`]).
    pub(crate) fn set_shrink_frames(&self, n: u32) {
        self.shrink_frames.store(n, Relaxed);
    }

    fn shrink_frames_now(&self) -> u32 {
        match self.shrink_frames.load(Relaxed) {
            0 => SHRINK_FRAMES,
            n => n,
        }
    }

    /// Presence grows waiting, and shrinks waiting out the hysteresis.
    pub(crate) fn presence_waiting(&self) -> (usize, usize) {
        let r = lock(&self.resid);
        (r.presence_grow.len(), r.shrink_wait.len())
    }

    /// A use of texture `id` in `frame` (vkdesc's slot write, a list's hold):
    /// the policy's lock-free stamp. No lock, no table lookup. Dropped before
    /// a card is attached.
    pub(crate) fn note_use_id(&self, id: TextureId, frame: u32) {
        if let Some(card) = self.card.get() {
            card.policy().note_use(id, frame);
            self.note_use_shrunk(id);
        }
    }

    /// [`note_use_id`](Self::note_use_id) once an epoch of
    /// [`USE_EPOCH_SHIFT`](super::USE_EPOCH_SHIFT) frames per texture
    /// (vk-note-use-lockfree): the policy's dense stamp table is the dedupe,
    /// so a texture named again within its epoch costs one relaxed load of
    /// its own word. No lock, no hash, no thread-local cache. The grow-set
    /// check runs only for the call that stored the epoch's stamp.
    #[inline]
    #[cfg_attr(not(test), allow(dead_code))] // `vk_tex::note_use` inlines it
    pub(crate) fn note_use_epoch_id(&self, id: TextureId, frame: u32) {
        if let Some(card) = self.card.get()
            && card
                .policy()
                .note_use_epoch(id, frame, super::USE_EPOCH_SHIFT)
        {
            self.note_use_shrunk(id);
        }
    }

    /// A shrunk texture named: into the grow set (`Textures::note_use`).
    #[inline]
    pub(crate) fn note_use_shrunk(&self, id: TextureId) {
        if super::is_maybe_shrunk(id)
            && let Some(vk) = self.by_id(id)
            && vk.first_level() > 0
            && !vk.queued.load(Relaxed)
        {
            self.note_use(&vk);
        }
    }

    /// Forgets `id`'s presence work (Release).
    pub(super) fn forget_presence(&self, id: TextureId) {
        let mut r = lock(&self.resid);
        r.recompute.remove(&id);
        if r.presence_set.remove(&id) {
            r.presence_grow.retain(|&g| g != id);
        }
        r.shrink_wait.remove(&id);
    }

    /// Whether a swap of `id` is between its phases.
    pub(super) fn has_pending(&self, id: TextureId) -> bool {
        lock(&self.resid).pending.iter().any(|p| p.id == id)
    }

    /// The budget's figures for the counters, once a step.
    pub(super) fn note_budget(&self, card: &dyn TexCard, pressure: u64) {
        let rd = card.reading();
        let c = &self.counts;
        c.budget_bytes.store(rd.budget.device_budget, Relaxed);
        c.usage_bytes.store(rd.budget.device_usage, Relaxed);
        c.pressure_bytes.store(pressure, Relaxed);
        if pressure > 0 {
            c.steps_under_pressure.fetch_add(1, Relaxed);
        }
    }

    // ---- the recompute ----

    /// Drains the engine's queue into the recompute set and recomputes what
    /// the time allows (the first texture of a call always runs, as the first
    /// item of a step does); the rest stays for the next step.
    ///
    /// Wave 126: pop small chunks (up to 16 IDs) instead of draining and
    /// re-inserting the entire `HashSet` (2,000+ entries) on every one of
    /// `title_entry()`'s ~5,700 calls / 10 s.
    pub(super) fn presence_recompute(
        &self,
        card: &dyn TexCard,
        start: &Instant,
        max_time: Duration,
    ) {
        let fed = card.take_presence_changed();
        let frame = card.frame();
        let mut done = 0usize;
        let mut batch: Vec<TextureId> = Vec::with_capacity(16);
        let mut first_iter = true;
        loop {
            batch.clear();
            {
                let mut r = lock(&self.resid);
                if first_iter {
                    r.recompute.extend(fed.iter().copied());
                    first_iter = false;
                }
                let take = r.recompute.len().min(16);
                for _ in 0..take {
                    if let Some(&id) = r.recompute.iter().next() {
                        r.recompute.remove(&id);
                        batch.push(id);
                    }
                }
            }
            if batch.is_empty() {
                break;
            }
            let mut next = 0usize;
            for &id in &batch {
                if done > 0 && start.elapsed() >= max_time {
                    break;
                }
                self.recompute_one(card, id, frame);
                done += 1;
                next += 1;
            }
            if next < batch.len() {
                lock(&self.resid)
                    .recompute
                    .extend(batch[next..].iter().copied());
                break;
            }
            if start.elapsed() >= max_time {
                break;
            }
        }
    }

    /// Presence of one texture from the page table, into the policy, and what
    /// it asks of the image (module doc).
    fn recompute_one(&self, card: &dyn TexCard, id: TextureId, frame: u32) {
        let Some(vk) = self.by_id(id) else { return };
        if vk.last().is_some() {
            return;
        }
        let shape = vk.texture();
        // `None`: not followed (no source, a render or storage usage).
        let Some(levels) = card.presence(&shape.desc) else {
            return;
        };
        drop(shape);
        let policy = card.policy();
        let Some(before) = policy.target(id) else {
            return;
        };
        for (level, there) in levels.iter().enumerate() {
            policy.set_present(id, level as u32, *there);
        }
        let Some(after) = policy.target(id) else {
            return;
        };
        self.counts.presence_recomputed.fetch_add(1, Relaxed);
        // Streaming in is the strongest "wanted" there is: it stamps the
        // texture, so a pressure shrink finds it young.
        if after < before {
            policy.note_use(id, frame);
        }
        let held = vk.first_level();
        let mut r = lock(&self.resid);
        let cancel = |r: &mut Resid, counts: &Counts| {
            if r.shrink_wait.remove(&id).is_some() {
                counts.presence_shrinks_cancelled.fetch_add(1, Relaxed);
            }
        };
        match after.cmp(&held) {
            std::cmp::Ordering::Less => {
                cancel(&mut r, &self.counts);
                // Only a level that *became* present is the title asking: a
                // texture a pressure shrink left below what is still mapped
                // (`after < held` with `after == before`) grows back when it
                // is used, through the stamp gate, never because its pages
                // were looked at again.
                if after < before && r.presence_set.insert(id) {
                    r.presence_grow.push(id);
                    self.counts.presence_grows_queued.fetch_add(1, Relaxed);
                }
            }
            std::cmp::Ordering::Greater => match r.shrink_wait.get_mut(&id) {
                None => {
                    r.shrink_wait.insert(
                        id,
                        ShrinkWait {
                            since: frame,
                            to: after,
                        },
                    );
                }
                Some(w) => w.to = w.to.min(after),
            },
            std::cmp::Ordering::Equal => cancel(&mut r, &self.counts),
        }
    }

    // ---- the grows ----

    /// Bytes a grow of `id` from `from` to `to` adds.
    fn grow_bytes(card: &dyn TexCard, id: TextureId, from: u32, to: u32) -> u64 {
        let p = card.policy();
        match (p.bytes_from(id, to), p.bytes_from(id, from)) {
            (Some(a), Some(b)) => a.saturating_sub(b),
            _ => 0,
        }
    }

    /// One grow through the call's caps: the bytes cap (`spent` so far in
    /// this call; the first grow always runs) and the budget's room. A grow
    /// that starts takes its bytes out of the room, so several in one call do
    /// not each count the same headroom.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_grow(
        &self,
        card: &dyn TexCard,
        id: TextureId,
        to: u32,
        budget: StepBudget,
        spent: &mut u64,
        room: &mut u64,
        batch: &mut SwapBatch,
    ) -> Grow {
        let Some(vk) = self.by_id(id) else {
            return Grow::Started(Started::Skipped);
        };
        let bytes = Self::grow_bytes(card, id, vk.first_level(), to);
        if *spent > 0 && spent.saturating_add(bytes) > budget.max_grow_bytes {
            return Grow::Cap;
        }
        if bytes > *room {
            self.counts.grows_deferred_headroom.fetch_add(1, Relaxed);
            // Wave D: a real grow waits for room.
            victory_vk::mem::grow_reserve::note_grow_deferred();
            return Grow::NoRoom;
        }
        let started = self.queue_swap(card, id, to, 0, false, batch);
        if matches!(started, Started::Yes | Started::Failed) {
            *spent = spent.saturating_add(bytes);
            *room = room.saturating_sub(bytes);
        }
        Grow::Started(started)
    }

    /// The presence grows, oldest first, within the call's caps. What does
    /// not fit stays; the backlog is counted and, when it is not zero, logged
    /// (once a second at most).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn presence_grows(
        &self,
        card: &dyn TexCard,
        may: &dyn Fn(usize) -> bool,
        done: &mut usize,
        spent: &mut u64,
        room: &mut u64,
        budget: StepBudget,
        rep: &mut StepReport,
        batch: &mut SwapBatch,
    ) {
        // main 12-04 (WPR run 1297: residency ~20% of the process CPU): with
        // no room under the budget, nothing here can start, and walking a
        // backlog of 10k (two locks per entry) on every title entry was the
        // cost (191M deferred grows in one run). The list stays as it is.
        if *room == 0 {
            self.counts.grows_deferred_headroom.fetch_add(1, Relaxed);
            let backlog = lock(&self.resid).presence_grow.len();
            if backlog > 0 {
                self.counts.presence_backlog_steps.fetch_add(1, Relaxed);
                self.log_backlog(card, backlog);
                // Wave D: presence grows wait for room.
                victory_vk::mem::grow_reserve::note_grow_deferred();
            }
            return;
        }
        let list = std::mem::take(&mut lock(&self.resid).presence_grow);
        let mut keep = Vec::new();
        let mut dropped = Vec::new();
        // Misses for room before the rest is kept unlooked-at.
        let mut misses = 0u32;
        let mut it = list.into_iter();
        for id in it.by_ref() {
            if !may(*done) || misses >= NO_ROOM_MISSES {
                keep.push(id);
                break;
            }
            let Some(vk) = self.by_id(id) else {
                dropped.push(id);
                continue;
            };
            if vk.last().is_some() {
                dropped.push(id);
                continue;
            }
            // What the title wants now, not what it wanted when this was
            // queued: unmapped again meanwhile, or already held, drops it.
            let Some(target) = card.policy().target(id) else {
                dropped.push(id);
                continue;
            };
            if target >= vk.first_level() {
                dropped.push(id);
                continue;
            }
            if self.has_pending(id) {
                keep.push(id);
                continue;
            }
            match self.try_grow(card, id, target, budget, spent, room, batch) {
                Grow::Started(Started::Yes) => {
                    rep.grows += 1;
                    *done += 1;
                    dropped.push(id);
                }
                Grow::Started(Started::Failed) => {
                    rep.failed += 1;
                    *done += 1;
                    dropped.push(id);
                }
                Grow::Started(Started::Refused) => {
                    rep.refused += 1;
                    dropped.push(id);
                }
                Grow::Started(Started::Skipped) => dropped.push(id),
                Grow::NoRoom => {
                    misses += 1;
                    keep.push(id);
                }
                Grow::Started(Started::Waits) | Grow::Cap => keep.push(id),
            }
        }
        keep.extend(it);
        let backlog = {
            let mut r = lock(&self.resid);
            // New ones queued meanwhile (a hook cannot, but another thread's
            // step can) go behind what waited.
            // (`presence_set` dedupes the pushes: `newer` and `keep` are
            // disjoint.)
            let newer = std::mem::take(&mut r.presence_grow);
            keep.extend(newer);
            for id in &dropped {
                r.presence_set.remove(id);
            }
            r.presence_grow = keep;
            r.presence_grow.len()
        };
        if backlog > 0 {
            self.counts.presence_backlog_steps.fetch_add(1, Relaxed);
            self.counts
                .presence_backlog_max
                .fetch_max(backlog as u64, Relaxed);
            self.log_backlog(card, backlog);
        }
    }

    /// The backlog line, at most once a second.
    fn log_backlog(&self, card: &dyn TexCard, backlog: usize) {
        let now = card.now_ms();
        let last = self.backlog_logged_ms.load(Relaxed);
        if last != 0 && now.wrapping_sub(last) < BACKLOG_LOG_MS {
            return;
        }
        self.backlog_logged_ms.store(now.max(1), Relaxed);
        // vk-residency-opt: the four counters the line names, read directly.
        // `counters()` also asks the card for its source counters, a walk of
        // the whole guard table (`GuardTable::tex_counters`): WPR 1763 had it
        // at 16% of the residency step's CPU, ~6 ms once a second on a title
        // entry.
        let c = &self.counts;
        tracing::info!(
            backlog,
            queued = c.presence_grows_queued.load(Relaxed),
            deferred_headroom = c.grows_deferred_headroom.load(Relaxed),
            usage = c.usage_bytes.load(Relaxed),
            budget = c.budget_bytes.load(Relaxed),
            "vk texture residency: presence grows are waiting for the step's caps"
        );
    }

    // ---- the shrinks ----

    /// Presence shrinks whose wait is over (`SHRINK_FRAMES` frames or the
    /// override): no pressure needed.
    pub(super) fn presence_shrinks(
        &self,
        card: &dyn TexCard,
        may: &dyn Fn(usize) -> bool,
        done: &mut usize,
        rep: &mut StepReport,
        batch: &mut SwapBatch,
    ) {
        let frame = card.frame();
        let n = self.shrink_frames_now();
        let due: Vec<(TextureId, ShrinkWait)> = {
            let r = &mut *lock(&self.resid);
            // A wait of 0 frames makes a new entry due at once: always walk.
            if n > 0 && r.shrinks_scanned == Some((frame, n)) {
                return;
            }
            r.shrinks_scanned = None;
            r.shrink_wait
                .iter()
                .filter(|(_, w)| {
                    let waited = frame.wrapping_sub(w.since);
                    waited >= n && waited <= i32::MAX as u32
                })
                .map(|(id, w)| (*id, *w))
                .collect()
        };
        // Every due entry handled (gone from the map): nothing due is left.
        let mut complete = true;
        for (id, w) in due {
            let gone = || {
                lock(&self.resid).shrink_wait.remove(&id);
            };
            let Some(vk) = self.by_id(id) else {
                gone();
                continue;
            };
            let held = vk.first_level();
            let to = w.to.min(card.policy().target(id).unwrap_or(held));
            if vk.last().is_some() || to <= held {
                gone();
                continue;
            }
            if !may(*done) {
                complete = false;
                break;
            }
            if self.has_pending(id) {
                complete = false;
                continue;
            }
            // vk-tex-super-and-res-opt: the retire takes it in a moment.
            let retirable = res_skip::retirable(&vk);
            if retirable && res_skip::on() {
                res_skip::PRESENCE_SKIPPED.fetch_add(1, Relaxed);
                gone();
                continue;
            }
            let sup = vk.superseded();
            match self.queue_swap(card, id, to, 0, false, batch) {
                Started::Yes => {
                    res_skip::PRESENCE_SUPER.fetch_add(u64::from(sup), Relaxed);
                    res_skip::PRESENCE_RETIRABLE.fetch_add(u64::from(retirable), Relaxed);
                    gone();
                    rep.shrinks += 1;
                    *done += 1;
                    self.counts.presence_shrinks_started.fetch_add(1, Relaxed);
                }
                Started::Failed => {
                    gone();
                    rep.failed += 1;
                    *done += 1;
                }
                Started::Refused => {
                    gone();
                    rep.refused += 1;
                }
                Started::Skipped => gone(),
                Started::Waits => complete = false,
            }
        }
        if complete {
            lock(&self.resid).shrinks_scanned = Some((frame, n));
        }
    }

    /// The pressure the swaps in flight and the ones finished within the last
    /// second already cover (their bytes are not in the budget reading yet).
    pub(super) fn covered_pressure(&self, card: &dyn TexCard) -> u64 {
        let now = card.now_ms();
        let mut r = lock(&self.resid);
        r.freed_recent
            .retain(|&(at, _)| now.wrapping_sub(at) < RETIRE_LAG_MS);
        let recent: u64 = r.freed_recent.iter().map(|&(_, b)| b).sum();
        recent + r.pending.iter().map(|p| p.freed).sum::<u64>()
    }

    /// The textures with presence work waiting (the recompute set).
    #[allow(dead_code)]
    pub(crate) fn presence_recompute_len(&self) -> usize {
        lock(&self.resid).recompute.len()
    }
}

/// A presence-grow walk stops looking after this many grows found no room
/// (main 12-04): the rest wait, unlooked-at, for the next step.
const NO_ROOM_MISSES: u32 = 16;

/// How long after a pressure shrink finished its bytes are still counted as
/// freed: the old image retires at `last`, a frame or two, but the arena may
/// give the block back later, and the budget reading is at most 250 ms old.
const RETIRE_LAG_MS: u64 = 1000;
