//! The residency step: grows, shrinks and evictions within a budget.

use super::*;

/// Blocks drained at once.
pub(super) const DRAIN_BLOCKS: usize = 8;
/// How often the drain set is picked again, ms.
pub(crate) const DRAIN_PICK_MS: u64 = 500;

/// `VICTORY_VK_DRAIN=<slack MB>,<fill %>` (e.g. 256,40; off by default:
/// runs 1319/1320/1323 device lost, an invalid read in a draw after ~7-16k
/// moves, with the emptied blocks quarantined 5 s too; 1321 with them kept
/// had none. Something still reads a moved image's old memory.) The arena's
/// free bytes in standard blocks above which its emptiest blocks under
/// <fill %> full are drained.
pub(super) fn drain_marks() -> (u64, u64) {
    static M: OnceLock<(u64, u64)> = OnceLock::new();
    *M.get_or_init(|| {
        let v = std::env::var("VICTORY_VK_DRAIN").unwrap_or_default();
        let mut it = v.split(',').map(|s| s.trim().parse::<u64>().ok());
        let slack = it.next().flatten().unwrap_or(0);
        let fill = it.next().flatten().unwrap_or(40);
        (slack, fill)
    })
}

/// Whether the drain is on (`VICTORY_VK_DRAIN=0` turns it off).
fn drain_on() -> bool {
    drain_marks().0 > 0
}

// ---- residency (WP-20b) ---------------------------------------------------------

/// What one [`Textures::residency_step`] may spend: at most `max_items`
/// textures (a phase 1 or a phase 2 each), and, once one is done, no more
/// after `max_time` has passed. The first item of a call always runs (a
/// zero time budget still makes progress); the clock is read before each
/// further item, never inside one (a detile can be longer than the budget).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StepBudget {
    pub max_items: usize,
    pub max_time: Duration,
    /// WP-M17: the bytes of levels the grows of one call may add (the
    /// uploads' detile runs on the title thread). The first grow of a call
    /// always runs, whatever its size, as the first item does for the time.
    pub max_grow_bytes: u64,
}

impl StepBudget {
    /// The design note's call 5: ≤ 0.2 ms or 4 textures a call; and 8 MiB of
    /// new levels (a 2048² BC7 level 0 is 4 MiB; a burst of the title mapping
    /// hundreds of textures then takes a few frames, not one long one).
    pub(crate) const DEFAULT: StepBudget = StepBudget {
        max_items: 4,
        max_time: Duration::from_micros(200),
        max_grow_bytes: 8 << 20,
    };
}

/// What one step did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StepReport {
    /// Phase 1s started: grows and shrinks.
    pub grows: usize,
    pub shrinks: usize,
    /// Phase 2s done (re-pointed, old image retired).
    pub finished: usize,
    /// Swaps whose phase 1 the card refused (the texture is left as it was).
    pub failed: usize,
    /// Swaps refused for the texture's usage (counted, never started, and
    /// the texture is out of the policy so it is not offered again).
    pub refused: usize,
}
impl Textures {
    /// P5's recorder, at record time, for each texture a list names: a
    /// texture that does not hold every level (`first_level() > 0`) and is
    /// not already in the set joins the grow set (the `queued` flag dedupes;
    /// a texture with a swap pending is not added). Cheap on the common path:
    /// a fully resident texture costs one relaxed load. Takes `resid` only,
    /// never `table`; safe on any thread, with or without `st`.
    pub(crate) fn note_use(&self, t: &Arc<VkTexture>) {
        if t.first_level() == 0 || t.queued.load(Relaxed) {
            return;
        }
        let id = t.texture_id();
        let mut r = lock(&self.resid);
        if r.pending.iter().any(|p| p.id == id) || t.queued.swap(true, Relaxed) {
            return;
        }
        r.grow.push(id);
    }

    /// Grow candidates waiting for a step (the set's size).
    pub(crate) fn grow_candidates(&self) -> usize {
        lock(&self.resid).grow.len()
    }

    /// Presence grows waiting for the step's caps.
    pub(crate) fn presence_backlog(&self) -> usize {
        lock(&self.resid).presence_grow.len()
    }

    /// Swaps between phase 1 and phase 2.
    pub(crate) fn pending_swaps(&self) -> usize {
        lock(&self.resid).pending.len()
    }

    /// Grow swaps between phase 1 and phase 2 (shrinks and moves left out).
    pub(crate) fn pending_grows(&self) -> usize {
        lock(&self.resid).pending.iter().filter(|p| p.grow).count()
    }

    /// The room a grow may take now (`TexCard::grow_room`; 0 with no card).
    /// Presence grows start nothing without it ([`Self::presence_grows`]).
    pub(crate) fn grow_room_now(&self) -> u64 {
        self.card.get().map_or(0, |c| c.grow_room())
    }

    /// One pass of the residency mechanism, within `budget` (module doc):
    ///
    /// 1. **Phase 2 first**, for pending swaps (oldest first) whose
    ///    `E_copy` the card has reached: swap, `repoint`, `last =
    ///    submitted()`, `retire_replaced`, the dirty-set rule,
    ///    `policy.set_resident`. A pending swap whose texture was released is
    ///    retired instead (the new image at `submitted()`).
    /// 2. **Grow phase 1s** from the grow set, through
    ///    `policy.to_grow_among(now - GROW_WINDOW, n, set)`, `now` the policy's
    ///    clock; each candidate leaves the set (and its flag is cleared) when
    ///    taken; one with a swap already pending, or nothing to gain, is
    ///    dropped.
    /// 3. **Shrink phase 1s**, only if `card.pressure() > 0`: the evictions
    ///    `policy.pick_evictions(now, EVICT_MIN_AGE, pressure - what the
    ///    pending shrinks already free)` names, one swap per texture (to the
    ///    largest `new_first` it names for it), skipping textures with a swap
    ///    pending. A pressure the pending swaps cover starts nothing.
    ///
    /// Each phase counts one item against the budget. Never takes `table` or
    /// `resid` across a card call; never runs on the watcher or in a hook.
    pub(crate) fn residency_step(&self, budget: StepBudget) -> StepReport {
        let mut rep = StepReport::default();
        let Some(card) = self.card.get() else {
            return rep;
        };
        let card: &dyn TexCard = &**card;
        let start = std::time::Instant::now();
        let mut done = 0usize;
        // The first item of a call always runs; the clock is read before
        // each further one.
        let may = |done: usize| {
            done < budget.max_items && (done == 0 || start.elapsed() < budget.max_time)
        };
        // The budget, read once a step (the card's reading is at most 250 ms
        // old): the pressure to free, and the room a grow may take.
        let pressure = card.pressure();
        let mut room = card.grow_room();
        self.note_budget(card, pressure);
        // VRAM reclaim: the card's fill (per mille of its budget), for the
        // arena's quarantine under pressure (#3) and this step's burst (#5).
        let fill = {
            let b = card.reading().budget;
            if b.device_budget > 0 {
                victory_vk::mem::image_arena::note_fill(b.device_usage, b.device_budget);
            }
            fill_pm(&b)
        };
        let burst = pressure > 0 && burst_now(fill);
        if burst {
            EVICT_BURSTS.fetch_add(1, Relaxed);
        }
        let begin_max = if burst {
            BURST_BEGIN_CAP.max(begin_cap())
        } else {
            begin_cap()
        };
        // Bytes the grows of this call have added (the cap in `budget`).
        let mut spent = 0u64;
        // vk-residency-batch: every phase 1 this step starts, begun on one
        // card item at the end ([`Self::flush_swaps`]).
        let mut batch = SwapBatch::for_step();

        // 1. Phase 2 for the swaps whose copy the card has finished.
        let ts0 = std::time::Instant::now();
        let ready: Vec<(TextureId, GpuEpoch)> = lock(&self.resid)
            .pending
            .iter()
            .filter(|p| p.new.is_some())
            .map(|p| (p.id, p.e_copy))
            .collect();
        // vk-residency-batch: the re-points first, then one `submitted()`
        // (the submitter's lock) for all of them ([`Self::finish_swaps`]).
        let mut reached = Vec::new();
        // vk-fix-slot-audit: swaps whose views were made this step.
        let mut gate: Vec<TextureId> = Vec::new();
        // vk-audit-spike-killer: an epoch at or past one the card has not
        // reached is not reached either; it is not asked (each `reached`
        // that says no reads the three timeline semaphores from the driver,
        // and the step asked once for every pending swap, every entry).
        let mut not_yet: Vec<GpuEpoch> = Vec::new();
        for (id, e_copy) in ready {
            if !may(done) {
                break;
            }
            if not_yet.iter().any(|n| n.passed(&e_copy)) {
                continue;
            }
            if !card.reached(e_copy) {
                if not_yet.len() < 8 {
                    not_yet.push(e_copy);
                }
                continue;
            }
            // vk-fix-slot-audit: the new image's views are made first, and
            // the re-point waits until the lists in flight then are done.
            match self.swap_views(card, id) {
                SwapViews::Ready => {}
                SwapViews::Wait => continue,
                SwapViews::Made => {
                    gate.push(id);
                    continue;
                }
            }
            if resid_batch_on() {
                reached.push(id);
            } else if self.finish_swap(card, id) {
                rep.finished += 1;
            }
            done += 1;
        }
        rep.finished += self.finish_swaps(card, &reached);
        // One `submitted()` (the submitter's lock) for every swap whose views
        // were made this step: read after they were made.
        if !gate.is_empty() {
            let g = card.submitted();
            let mut r = lock(&self.resid);
            for p in r.pending.iter_mut().filter(|p| gate.contains(&p.id)) {
                p.views_gate = Some(g);
            }
            SWAP_VIEWS_GATED.fetch_add(gate.len() as u64, Relaxed);
        }
        let ts1 = std::time::Instant::now();

        // 1b. Presence (WP-M17): what the title mapped and unmapped since the
        // last step, recomputed for those textures only; then the grows it
        // asked for, which come before the use-driven ones.
        let (ts2, ts3) = if self.presence_on.load(Relaxed) {
            self.presence_recompute(card, &start, budget.max_time);
            let t_mid = std::time::Instant::now();
            self.presence_grows(
                card, &may, &mut done, &mut spent, &mut room, budget, &mut rep, &mut batch,
            );
            (t_mid, std::time::Instant::now())
        } else {
            (ts1, ts1)
        };

        // 2. Grow: the recorder's candidates, through the policy.
        // (The VRAM-neutral active-draw grow, `VICTORY_VK_ACTIVE_GROW_PCT`, was off in every
        // production run 2072..2089 and is gone: with `room == 0` nothing grows here.)
        let mut active_room = room;
        // Wave D: candidates waiting with no room are textures wanting room
        // (the sparse pool's reclaim then holds it under the grow line).
        if active_room == 0 && !lock(&self.resid).grow.is_empty() {
            victory_vk::mem::grow_reserve::note_grow_deferred();
        }
        if may(done) && active_room > 0 {
            let cands: Vec<TextureId> = std::mem::take(&mut lock(&self.resid).grow);
            if !cands.is_empty() {
                let now = card.policy().clock();
                let hits =
                    card.policy()
                        .to_grow_among(now.wrapping_sub(GROW_WINDOW), cands.len(), &cands);
                // Not a hit (not fresh, nothing to gain): out of the set.
                let hit: HashSet<TextureId> = hits.iter().map(|h| h.0).collect();
                for id in &cands {
                    if !hit.contains(id) {
                        self.clear_queued(*id);
                    }
                }
                let mut back = Vec::new();
                for (id, to) in hits {
                    if !may(done) {
                        back.push(id); // still a candidate, flag kept
                        continue;
                    }
                    let started = match self.try_grow(
                        card,
                        id,
                        to,
                        budget,
                        &mut spent,
                        &mut active_room,
                        &mut batch,
                    ) {
                        Grow::Started(s) => s,
                        // No room under the low watermark, or the byte cap:
                        // still a candidate, flag kept.
                        Grow::Cap | Grow::NoRoom => {
                            back.push(id);
                            continue;
                        }
                    };
                    match started {
                        // Not this step: still a candidate, flag kept.
                        Started::Waits => {
                            back.push(id);
                            continue;
                        }
                        Started::Yes => {
                            rep.grows += 1;
                            done += 1;
                        }
                        Started::Failed => {
                            rep.failed += 1;
                            done += 1;
                        }
                        // Costs nothing: no card call was made.
                        Started::Refused => rep.refused += 1,
                        Started::Skipped => {}
                    }
                    self.clear_queued(id);
                }
                if !back.is_empty() {
                    lock(&self.resid).grow.extend(back);
                }
            }
        }
        let ts4 = std::time::Instant::now();
        // 3a. Presence shrinks (WP-M17): the title unmapped the levels and
        // they stayed unmapped for the hysteresis. No pressure needed.
        if self.presence_on.load(Relaxed) && may(done) {
            self.presence_shrinks(card, &may, &mut done, &mut rep, &mut batch);
        }
        let ts5 = std::time::Instant::now();

        // 3b. Superseded textures no slot names (main 12-03): to their
        // coarsest level, so the title's live textures have room.
        if may(done) {
            // Taken from the back, so what is left stays in place: the old
            // loop copied the whole rest of the list (~100k+ ids in run 1624)
            // back into a new Vec on every step (`ss`, up to ~330 ms / 10 s).
            let mut list = std::mem::take(&mut lock(&self.resid).super_shrink);
            let mut keep = Vec::new();
            let cap = begin_max;
            while let Some(id) = list.pop() {
                if !may(done) || batch.len() >= cap {
                    list.push(id);
                    break;
                }
                let Some(vk) = self.by_id(id) else { continue };
                if vk.last().is_some() || !vk.superseded.load(Relaxed) || self.has_pending(id) {
                    continue;
                }
                let to = vk.texture().desc.mips.saturating_sub(1);
                if vk.first_level() >= to {
                    vk.held_small.store(true, Relaxed);
                    continue;
                }
                vk.held_small.store(true, Relaxed);
                match self.queue_swap(card, id, to, 0, false, &mut batch) {
                    Started::Yes => {
                        rep.shrinks += 1;
                        done += 1;
                        self.counts.super_shrinks.fetch_add(1, Relaxed);
                    }
                    Started::Failed => {
                        vk.held_small.store(false, Relaxed);
                        rep.failed += 1;
                        done += 1;
                    }
                    Started::Waits => {
                        keep.push(id);
                    }
                    Started::Refused | Started::Skipped => vk.held_small.store(false, Relaxed),
                }
            }
            // The ones that wait go first next step (taken from the back).
            list.extend(keep);
            if !list.is_empty() {
                let mut r = lock(&self.resid);
                if r.super_shrink.is_empty() {
                    r.super_shrink = list;
                }
            }
        }

        let ts6 = std::time::Instant::now();
        // 3. Shrink under pressure.
        // Frame pacing (12-10): pressure shrinks that free nothing the
        // budget sees pause (`calm`, `VICTORY_VK_RES_CALM=1`; off by default).
        let mut kept_trim_pressure: Option<u64> = (pressure == 0).then_some(0);
        // W27B: whether a trim's pressure is acute (over 94% of the budget).
        let mut kept_trim_acute = false;
        // #2: whether the pressure shrinks ran dry this step.
        let mut kept_exhausted = false;
        let calm_ok = pressure == 0 || !may(done) || calm_allows(card);
        if may(done) {
            if pressure == 0 {
                self.counts.pressure_zero_steps.fetch_add(1, Relaxed);
            } else if !calm_ok {
                CALM_SKIPS.fetch_add(1, Relaxed);
            } else {
                // Shrinks in flight, and the ones finished a moment ago (the
                // reading has not seen their bytes go), already free theirs.
                let covered = self.covered_pressure(card);
                let want = pressure.saturating_sub(covered);
                // main 12-04 (WPR runs 1298/1299): picking walks and sorts
                // every texture, and a step starts at most `max_items`
                // swaps. The picked list is kept (`evict_queue`) and used up
                // over the next steps; a new pick is made when it is empty,
                // and a pick that started nothing is not repeated for
                // EVICT_PICK_MS (the reading it answers is up to 250 ms old).
                let now_ms = card.now_ms();
                let (mut q, due) = {
                    let mut r = lock(&self.resid);
                    let due = r.evict_pick_ms == 0
                        || now_ms.wrapping_sub(r.evict_pick_ms) >= EVICT_PICK_MS;
                    (std::mem::take(&mut r.evict_queue), due)
                };
                if want == 0 {
                    q.clear();
                }
                let mut picked = false;
                if want > 0 && q.is_empty() && due {
                    picked = true;
                    let now = card.policy().clock();
                    let p0 = std::time::Instant::now();
                    // #5: younger textures may go in a burst; #1: twice the
                    // bytes are asked, so the shrinks that free memory can
                    // come first and still cover the pressure.
                    let min_age = if burst { BURST_MIN_AGE } else { EVICT_MIN_AGE };
                    let prefer = evict_prefer_free_on();
                    let ask = if prefer { want.saturating_mul(2) } else { want };
                    let picked_evs = card.policy().pick_evictions(now, min_age, ask);
                    let pick_ns = p0.elapsed().as_nanos() as u64;
                    EV_PICKS[0].fetch_add(1, Relaxed);
                    EV_PICKS[1].fetch_add(pick_ns, Relaxed);
                    EV_PICKS[2].fetch_max(pick_ns, Relaxed);
                    EV_PICKS[3].fetch_add(picked_evs.len() as u64, Relaxed);
                    // The picked levels by texture, in the policy's order.
                    let mut at: HashMap<TextureId, usize> = HashMap::new();
                    let mut groups: Vec<(TextureId, Vec<(u32, u64)>)> = Vec::new();
                    for ev in picked_evs {
                        let i = *at.entry(ev.texture).or_insert_with(|| {
                            groups.push((ev.texture, Vec::new()));
                            groups.len() - 1
                        });
                        groups[i].1.push((ev.new_first, ev.freed));
                    }
                    if prefer && !groups.is_empty() {
                        // The current place of each picked texture (no lock
                        // of ours held), then one arena lock for all.
                        use victory_vk::mem::image_arena::{ALIAS_BLOCK, ImagePlace};
                        // A texture gone meanwhile: a place that frees nothing.
                        let gone = ImagePlace {
                            memory: vk::DeviceMemory::null(),
                            offset: 0,
                            size: 0,
                            block: ALIAS_BLOCK,
                        };
                        let places: Vec<ImagePlace> = groups
                            .iter()
                            .map(|(id, _)| self.by_id(*id).map_or(gone, |vk| vk.texture().place))
                            .collect();
                        let frees = card.frees_memory(&places);
                        let n = frees.iter().filter(|&&f| f).count() as u64;
                        EVICT_PREFERRED[0].fetch_add(1, Relaxed);
                        EVICT_PREFERRED[1].fetch_add(n, Relaxed);
                        groups = prefer_freeing(groups, &frees);
                    }
                    // One swap per texture, to the coarsest level named, the
                    // levels taken in order until they cover `want` (with
                    // nothing preferred: exactly the pick of `want`).
                    let mut acc = 0u64;
                    'pick: for (id, levels) in groups {
                        for (new_first, freed) in levels {
                            match q.back_mut() {
                                Some(g) if g.0 == id => {
                                    g.1 = g.1.max(new_first);
                                    g.2 += freed;
                                }
                                _ => q.push_back((id, new_first, freed)),
                            }
                            acc = acc.saturating_add(freed);
                            if acc >= want {
                                break 'pick;
                            }
                        }
                    }
                }
                let mut started = false;
                let mut left = want;
                let mut waits = Vec::new();
                let cap = begin_max;
                while left > 0 {
                    if !may(done) || batch.len() >= cap {
                        break;
                    }
                    let Some((id, to, freed)) = q.pop_front() else {
                        break;
                    };
                    match self.queue_swap(card, id, to, freed, false, &mut batch) {
                        Started::Yes => {
                            rep.shrinks += 1;
                            done += 1;
                            started = true;
                            left = left.saturating_sub(freed);
                            lock(&calm::CALM).started(freed);
                        }
                        Started::Failed => {
                            rep.failed += 1;
                            done += 1;
                            started = true;
                        }
                        Started::Refused => rep.refused += 1,
                        // The prelude has its creation transition: next step.
                        Started::Waits => waits.push((id, to, freed)),
                        Started::Skipped => {}
                    }
                }
                for w in waits.into_iter().rev() {
                    q.push_front(w);
                }
                let mut r = lock(&self.resid);
                if picked {
                    r.evict_pick_ms = if started { 0 } else { now_ms.max(1) };
                }
                // Only trim mip-handle `kept_mb` when normal eviction actually
                // ran dry (or usage crossed 97% of device budget). Steady-state
                // touches at HIGH are handled by normal cold-texture shrinks;
                // note `card.pressure()` is `usage - LOW` (~917 MiB at HIGH),
                // and a 94% acute threshold tripped constantly during normal 4K
                // driving (usage ~13.2-13.6 / 14.0 GB), ratcheting kept down to
                // 512 MB and causing ~87k evictions / +2.7 GB dstorage re-reads.
                let rd = card.reading();
                let acute_budget = rd.budget.device_budget > 0
                    && rd.budget.device_usage > (rd.budget.device_budget * 97 / 100);
                let evict_exhausted = picked && want > 0 && !started && q.is_empty();
                // #5 tells #2 the shrinks ran dry while over the budget too:
                // a burst that left pressure with nothing queued.
                kept_exhausted = evict_exhausted || (burst && left > 0 && q.is_empty());
                if evict_exhausted || acute_budget {
                    // #2: over the budget the peak trim needs the card's
                    // pressure, not what the shrinks in flight leave of it.
                    kept_trim_pressure = Some(if fill >= mips::PEAK_FILL_PM {
                        want.max(pressure)
                    } else {
                        want
                    });
                    kept_trim_acute = acute_budget;
                }
                r.evict_queue = q;
            }
        }
        if let Some(p) = kept_trim_pressure {
            mips::note_vram_pressure_at(p, card.now_ms(), kept_trim_acute, fill, kept_exhausted);
        }
        let ts7 = std::time::Instant::now();
        // 4. Drain (main 12-04, run 1317): under pressure, the textures in
        // the arena's emptiest blocks move to fuller ones, so those blocks
        // empty and go back to the driver (shrinks alone leave holes).
        if pressure > 0 && drain_on() && may(done) {
            self.drain_step(card, &may, &mut done, &mut batch);
        }
        let ts8 = std::time::Instant::now();
        RESID_SUB_NS[0].fetch_add(
            ts1.saturating_duration_since(ts0).as_nanos() as u64,
            Relaxed,
        );
        RESID_SUB_NS[1].fetch_add(
            ts2.saturating_duration_since(ts1).as_nanos() as u64,
            Relaxed,
        );
        RESID_SUB_NS[2].fetch_add(
            ts3.saturating_duration_since(ts2).as_nanos() as u64,
            Relaxed,
        );
        RESID_SUB_NS[3].fetch_add(
            ts4.saturating_duration_since(ts3).as_nanos() as u64,
            Relaxed,
        );
        RESID_SUB_NS[4].fetch_add(
            ts5.saturating_duration_since(ts4).as_nanos() as u64,
            Relaxed,
        );
        RESID_SUB_NS[5].fetch_add(
            ts6.saturating_duration_since(ts5).as_nanos() as u64,
            Relaxed,
        );
        RESID_SUB_NS[6].fetch_add(
            ts7.saturating_duration_since(ts6).as_nanos() as u64,
            Relaxed,
        );
        RESID_SUB_NS[7].fetch_add(
            ts8.saturating_duration_since(ts7).as_nanos() as u64,
            Relaxed,
        );
        // Every phase 1 this step queued, on one card item. A job that fails
        // here was counted as started by its phase; it is a failure too.
        for s in self.flush_swaps(card, &mut batch) {
            if matches!(s, Started::Failed) {
                rep.failed += 1;
            }
        }
        // The images this step replaced retire now unless a list holds them.
        self.drain_dead();
        rep
    }

    /// Step 4: picks the draining blocks every `DRAIN_PICK_MS` (their
    /// textures found by one walk of the table), then starts moves.
    fn drain_step(
        &self,
        card: &dyn TexCard,
        may: &dyn Fn(usize) -> bool,
        done: &mut usize,
        batch: &mut SwapBatch,
    ) {
        let now_ms = card.now_ms();
        let repick = {
            let mut r = lock(&self.resid);
            let due =
                r.drain_queue.is_empty() && now_ms.wrapping_sub(r.drain_pick_ms) >= DRAIN_PICK_MS;
            if due {
                r.drain_pick_ms = now_ms;
            }
            due
        };
        let mut q = {
            if repick {
                let blocks = card.drain_blocks();
                let mut ids = std::collections::VecDeque::new();
                if !blocks.is_empty() {
                    let weak: Vec<(TextureId, Weak<VkTexture>)> = lock(&self.table)
                        .by_id
                        .iter()
                        .map(|(k, w)| (k, w.clone()))
                        .collect();
                    for (id, w) in weak {
                        let Some(v) = w.upgrade() else { continue };
                        let t = v.texture();
                        if blocks.contains(&t.place.block) && tex::residency_eligible(t.desc.usage)
                        {
                            ids.push_back(id);
                        }
                    }
                }
                lock(&self.resid).drain_queue = ids;
            }
            std::mem::take(&mut lock(&self.resid).drain_queue)
        };
        let mut waits = Vec::new();
        while may(*done) {
            let Some(id) = q.pop_front() else { break };
            let Some(v) = self.by_id(id) else { continue };
            let to = v.first_level();
            drop(v);
            match self.queue_swap(card, id, to, 0, true, batch) {
                Started::Yes | Started::Failed => *done += 1,
                Started::Waits => waits.push(id),
                Started::Refused | Started::Skipped => {}
            }
        }
        for w in waits.into_iter().rev() {
            q.push_front(w);
        }
        lock(&self.resid).drain_queue = q;
    }

    /// Takes `id` out of the grow set's dedupe (its flag).
    fn clear_queued(&self, id: TextureId) {
        if let Some(v) = self.by_id(id) {
            v.queued.store(false, Relaxed);
        }
    }
}
