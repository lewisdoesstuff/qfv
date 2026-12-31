//! The submitter's release hook: which textures a release's page marks reach,
//! and what is uploaded, deferred or put off for each.
//!
//! Runs under the submitter's `st`: it takes the locks named in the parent's
//! doc and calls nothing that takes `st`.

use super::*;

impl Textures {
    /// `class_c_refresh`: the sampled class C textures used lately, once a
    /// frame (the first release hook call of it), each over its whole
    /// source; and, at every call, those the title wrote and unmapped. Textures gone from the table leave the set here. One the card
    /// copies out of the BAR every frame (`CARD_INTERVAL`); one whose BAR is
    /// read on the CPU at most every `cpu_interval()` frames
    /// (`CPU_INTERVAL`, or `VICTORY_VK_CLASS_C_REFRESH_INTERVAL`).
    fn class_c_refresh_due(&self, card: &dyn TexCard) -> Vec<(TextureId, Range)> {
        if !class_c_refresh::on() {
            return Vec::new();
        }
        let frame = crate::frame::current() as u32;
        let interval = class_c_refresh::cpu_interval();
        let mut due = self.class_c_refresh.due(frame, interval, |ids| {
            residency_on().then(|| card.policy().last_uses(ids))
        });
        due.retain(|(id, _)| {
            let live = self.by_id(*id).is_some();
            if !live {
                self.class_c_refresh.forget(*id);
            }
            live
        });
        if frame % 1200 == 0 && !due.is_empty() {
            let (registered, marks, bytes, excluded) = self.class_c_refresh.counts();
            tracing::info!(
                registered,
                marks,
                mb = bytes >> 20,
                excluded,
                now = due.len(),
                on_card = self.class_c_refresh.on_card_now(),
                written = self.class_c_refresh.written_now(),
                unmapped = self.class_c_refresh.told_marks.load(Relaxed),
                card_interval = class_c_refresh::CARD_INTERVAL,
                cpu_interval = interval,
                bar_copy_subs = tex::BAR_COPY_SUBS.load(Relaxed),
                bar_copy_mb = tex::BAR_COPY_BYTES.load(Relaxed) >> 20,
                bar_direct_subs = tex::BAR_DIRECT_SUBS.load(Relaxed),
                card_detile_subs = victory_vk::vram::CLASS_C_CARD_SUBS.load(Relaxed),
                cpu_read_mb = victory_vk::vram::CLASS_C_CPU_BYTES.load(Relaxed) >> 20,
                "vk class C sampled textures refreshed from the card (VICTORY_VK_CLASS_C_REFRESH; totals)"
            );
        }
        due
    }

    /// The card copied into texture `id` (`vklist::copies`): a class C one
    /// is no longer refreshed from its title bytes (`class_c_refresh`).
    pub(crate) fn note_card_copy(&self, id: TextureId) {
        self.class_c_refresh.exclude(id);
    }

    /// The `ReleaseHook` body, split from [`Textures::on_release`] so a test
    /// can call it: for each distinct id of `dirty` (in order of first
    /// appearance), look it up (`table`, released at once); an id nothing has
    /// is skipped and counted (`forget` may land after the plan was taken);
    /// otherwise `tex::dirty_subresources` over all its ranges (ascending,
    /// no repeats), and one `record_upload` call for them. Tickets go to
    /// `uploads` (appended). A known texture with no dirty subresource (no
    /// source, or the range misses them) gets no call and counts nothing.
    /// Nothing else is done with the card: no create, no retire, no
    /// `submitted`.
    pub(crate) fn on_release_with(
        &self,
        rec: &Rec<'_>,
        dirty: &[(TextureId, Range)],
        uploads: &mut Vec<Ticket>,
    ) {
        let Some(card) = self.card.get() else {
            return;
        };
        // H31: this call's wall and parts (`vk h31 tex_hook:`), counted when
        // it ends.
        let _h31 = h31::Call::begin();
        // This call's sequence number (the release it is part of): a swap's
        // phase 1 reads the counter before its copy is ordered, and every
        // call numbered above that is outside what the copy carries.
        let seq = self.hook_seq.fetch_add(1, AcqRel) + 1;
        // vk-tex-sup-reup-opt: what the frame coalescing held in an earlier
        // frame joins the work now (`Table::held`).
        let hold = coalesce_hold_on();
        let hold_frame = crate::frame::current() as u32;
        {
            let mut table = h31::lock_timed(&self.table);
            if !table.held.is_empty() && table.held_frame != hold_frame {
                let held = std::mem::take(&mut table.held);
                for (id, subs) in held {
                    if self.ids.contains_key(&id) {
                        table.pending.entry(id).or_default().extend(subs);
                    }
                }
            }
        }
        // The work, in this order: the subresources an earlier call left
        // (`table.pending`, ascending id: the oldest first, as ever), each with
        // this release's dirty ranges for the same id merged in; then the
        // textures only this release's dirty list names, by first appearance.
        //
        // **WP-M23b: the walk stops at the first texture the up staging ring
        // refuses.** Run 1139 walked all ~48k pending textures every release
        // with the ring full, each time shaping and mapping the pieces of
        // every subresource, to be refused (48,644 refusals). The textures
        // not yet visited stay in `pending` as they are (it is popped from
        // the front, so they were never taken out); the dirty ones among them
        // are only re-armed and have their subresources worked out (cheap:
        // arithmetic on the description), then wait in `pending` too. The
        // refused texture's own not-done set goes back as before, and being
        // the lowest id still waiting, it is the first tried next time.
        // The sampled class C textures in use, once a frame
        // (`class_c_refresh`: the UI glyph cache), as dirty in full.
        let class_c = self.class_c_refresh_due(&**card);
        let mut fresh: HashMap<TextureId, Vec<Range>> = HashMap::new();
        let mut fresh_order: Vec<TextureId> = Vec::new();
        for &(id, range) in dirty.iter().chain(class_c.iter()) {
            fresh
                .entry(id)
                .or_insert_with(|| {
                    fresh_order.push(id);
                    Vec::new()
                })
                .push(range);
        }
        // What the visited textures leave pending, and what the stop defers;
        // both go into `table.pending` at the end (the walk pops from it).
        let mut back: BTreeMap<TextureId, BTreeSet<u32>> = BTreeMap::new();
        let mut homeless_back: BTreeMap<TextureId, BTreeSet<u32>> = BTreeMap::new();
        let mut deferred: BTreeMap<TextureId, BTreeSet<u32>> = BTreeMap::new();
        // `VICTORY_VK_TEX_PARK_HOMELESS`: wake any parked homeless texture
        // that got a dirty mark this release, and periodically recheck the
        // rest in case its range was homed later (if flipped off, drain all
        // parked entries back into `pending`).
        let park_homeless = park_homeless_on();
        {
            let mut recheck = None;
            let mut woken = 0u64;
            {
                let mut table = h31::lock_timed(&self.table);
                if !park_homeless {
                    if !table.homeless.is_empty() {
                        let parked = std::mem::take(&mut table.homeless);
                        for (id, subs) in parked {
                            if self.ids.contains_key(&id) {
                                table.pending.entry(id).or_default().extend(subs);
                                woken += 1;
                            }
                        }
                    }
                } else if !table.homeless.is_empty() {
                    for &id in &fresh_order {
                        if let Some(subs) = table.homeless.remove(&id) {
                            table.pending.entry(id).or_default().extend(subs);
                            woken += 1;
                        }
                    }
                    if !table.homeless.is_empty()
                        && hold_frame.wrapping_sub(table.homeless_frame) >= HOMELESS_RECHECK_FRAMES
                    {
                        table.homeless_frame = hold_frame;
                        recheck = Some(std::mem::take(&mut table.homeless));
                    }
                } else {
                    table.homeless_frame = hold_frame;
                }
            }
            if let Some(parked) = recheck {
                let mut woke: Vec<(TextureId, BTreeSet<u32>)> = Vec::new();
                let mut stay: Vec<(TextureId, BTreeSet<u32>)> = Vec::new();
                for (id, subs) in parked {
                    let Some(t) = self.by_id(id) else {
                        continue;
                    };
                    if card.is_homeless(&t.texture()) {
                        stay.push((id, subs));
                    } else {
                        woke.push((id, subs));
                    }
                }
                if !woke.is_empty() || !stay.is_empty() {
                    woken += woke.len() as u64;
                    let mut table = h31::lock_timed(&self.table);
                    for (id, subs) in woke {
                        if self.ids.contains_key(&id) {
                            table.pending.entry(id).or_default().extend(subs);
                        }
                    }
                    for (id, subs) in stay {
                        if self.ids.contains_key(&id) {
                            table.homeless.entry(id).or_default().extend(subs);
                        }
                    }
                }
            }
            if woken > 0 {
                TEX_HOOK_STATS.homeless_woken.fetch_add(woken, Relaxed);
            }
        }
        // vk-tex-sup-reup-opt: what the frame coalescing puts back, held to
        // a later frame (`hold`), else into `back` as before.
        let mut held: BTreeMap<TextureId, BTreeSet<u32>> = BTreeMap::new();
        let mut stopped = false;
        // W42-2: the frame's upload budget ([`tex_budget_us`]), on every
        // walk. `done`: batches (the serial walk: textures) this call did;
        // `budget_stop`: the budget stopped it; `cursor`: where it pops
        // `pending` from ([`pop_pending`], rotating while a budget is on).
        let budget = WalkBudget::begin();
        let rotate = budget.on();
        let mut done = 0u32;
        let mut budget_stop = false;
        let mut cursor = if rotate {
            h31::lock_timed(&self.table).budget_cursor
        } else {
            0
        };
        // vk-tex-hook-opt: the batched walk (`VICTORY_VK_TEX_PAR`, on) has
        // the serial one's rules (`begin_visit` / `finish_visit`); only the
        // CPU halves run on the pool, the card halves stay on this thread.
        let use_batch = card.supports_batch_upload() && tex_par_on();
        let t_walk = std::time::Instant::now();
        if use_batch && tex_par_begin_on() {
            // vk-tex-hook-round2: this thread takes the items (one `table`
            // lock a batch: the pops and the lookups) and records the card
            // halves; every texture's turn runs on the pool
            // ([`Self::run_batch_par`]).
            let batch_max = tex_batch_max();
            let mut fresh_iter = fresh_order.into_iter();
            let mut emit: Vec<(bool, tex::PreparedUpload)> = Vec::new();
            TEX_HOOK_STATS.calls.fetch_add(1, Relaxed);
            while !stopped {
                // W42-2: the budget is looked at before each batch.
                if budget.over(done) {
                    stopped = true;
                    budget_stop = true;
                    break;
                }
                let t_col = std::time::Instant::now();
                let mut took: Vec<(Work, Option<std::sync::Weak<VkTexture>>)> = Vec::new();
                {
                    let mut table = h31::lock_timed(&self.table);
                    while took.len() < batch_max {
                        let Some((id, subs)) = pop_pending(&mut table.pending, &mut cursor, rotate)
                        else {
                            break;
                        };
                        let ranges = fresh.remove(&id);
                        let weak = self.ids.get(&id);
                        took.push((
                            Work {
                                id,
                                subs,
                                dirty: ranges.is_some(),
                                ranges: ranges.unwrap_or_default(),
                            },
                            weak,
                        ));
                    }
                    while took.len() < batch_max {
                        let Some(id) = fresh_iter.next() else {
                            break;
                        };
                        let Some(ranges) = fresh.remove(&id) else {
                            continue; // merged into a pending one above
                        };
                        let weak = self.ids.get(&id);
                        took.push((
                            Work {
                                id,
                                subs: BTreeSet::new(),
                                ranges,
                                dirty: true,
                            },
                            weak,
                        ));
                    }
                }
                // Upgraded with the table let go (as `by_id`).
                let n_took = took.len();
                let pre = stale_prefilter_on() && self.stale_on.load(Relaxed);
                let mut items: Vec<(Work, Option<Arc<VkTexture>>)> = Vec::with_capacity(n_took);
                for (w, weak) in took {
                    let t = weak.and_then(|x| x.upgrade());
                    // vk-tex-sup-reup-opt: a mark on a texture already stale
                    // is dropped here, as its turn would ([`Self::go_stale`]'s
                    // fast path: no re-arm, nothing uploaded), without a turn
                    // on the pool.
                    if pre
                        && w.dirty
                        && let Some(t) = &t
                        && self.stale_fast(t)
                    {
                        self.count_mark(t);
                        TEX_HOOK_STATS.pre_stale.fetch_add(1, Relaxed);
                        continue;
                    }
                    items.push((w, t));
                }
                let col_ns = t_col.elapsed().as_nanos() as u64;
                TEX_HOOK_STATS.collect_ns.fetch_add(col_ns, Relaxed);
                h31::add(h31::C::CollectNs, col_ns);
                if n_took == 0 {
                    break;
                }
                if items.is_empty() {
                    continue;
                }
                let end = self.run_batch_par(
                    &**card,
                    rec,
                    seq,
                    items,
                    &mut emit,
                    uploads,
                    &mut back,
                    &mut homeless_back,
                    &mut deferred,
                    if hold { Some(&mut held) } else { None },
                    &budget,
                    done,
                );
                done += 1;
                if end.full {
                    stopped = true;
                }
                if end.mid_stop {
                    // H31: as a budget stop before the next batch; the turns
                    // it never started are the first the next walk pops.
                    stopped = true;
                    budget_stop = true;
                    if let Some(id) = end.first_unstarted {
                        cursor = id.0;
                    }
                }
            }
            if !emit.is_empty() {
                let t_emit = std::time::Instant::now();
                emit_grouped(&**card, rec, std::mem::take(&mut emit), uploads);
                let ns = t_emit.elapsed().as_nanos() as u64;
                TEX_HOOK_STATS.emit_ns.fetch_add(ns, Relaxed);
                h31::add(h31::C::EmitNs, ns);
            }
            if stopped {
                for id in fresh_iter {
                    let Some(ranges) = fresh.remove(&id) else {
                        continue;
                    };
                    self.defer(&**card, seq, id, ranges, &mut deferred);
                }
            }
            TEX_HOOK_STATS
                .walk_ns
                .fetch_add(t_walk.elapsed().as_nanos() as u64, Relaxed);
            TEX_HOOK_STATS.maybe_report();
        } else if use_batch {
            let batch_max = tex_batch_max();
            let mut fresh_iter = fresh_order.into_iter().peekable();
            TEX_HOOK_STATS.calls.fetch_add(1, Relaxed);
            while !stopped {
                // W42-2: the budget is looked at before each batch.
                if budget.over(done) {
                    stopped = true;
                    budget_stop = true;
                    break;
                }
                let t_col = std::time::Instant::now();
                let mut batch: Vec<BatchItem> = Vec::new();
                while batch.len() < batch_max {
                    let Some((id, subs)) =
                        pop_pending(&mut lock(&self.table).pending, &mut cursor, rotate)
                    else {
                        break;
                    };
                    let ranges = fresh.remove(&id);
                    let item = Work {
                        id,
                        subs,
                        dirty: ranges.is_some(),
                        ranges: ranges.unwrap_or_default(),
                    };
                    if let Some(b) = self.begin_visit(
                        &**card,
                        seq,
                        item,
                        &mut back,
                        if hold { Some(&mut held) } else { None },
                    ) {
                        batch.push(b);
                    }
                }
                while batch.len() < batch_max {
                    let Some(id) = fresh_iter.next() else {
                        break;
                    };
                    let Some(ranges) = fresh.remove(&id) else {
                        continue; // merged into a pending one above
                    };
                    let item = Work {
                        id,
                        subs: BTreeSet::new(),
                        ranges,
                        dirty: true,
                    };
                    if let Some(b) = self.begin_visit(
                        &**card,
                        seq,
                        item,
                        &mut back,
                        if hold { Some(&mut held) } else { None },
                    ) {
                        batch.push(b);
                    }
                }
                TEX_HOOK_STATS
                    .collect_ns
                    .fetch_add(t_col.elapsed().as_nanos() as u64, Relaxed);
                if batch.is_empty() {
                    break;
                }
                let full =
                    self.run_batch(&**card, rec, uploads, batch, &mut back, &mut homeless_back);
                done += 1;
                if full {
                    stopped = true;
                }
            }
            if stopped {
                for id in fresh_iter {
                    let Some(ranges) = fresh.remove(&id) else {
                        continue;
                    };
                    self.defer(&**card, seq, id, ranges, &mut deferred);
                }
            }
            TEX_HOOK_STATS
                .walk_ns
                .fetch_add(t_walk.elapsed().as_nanos() as u64, Relaxed);
            TEX_HOOK_STATS.maybe_report();
        } else {
            let t_ser = std::time::Instant::now();
            TEX_HOOK_STATS.calls.fetch_add(1, Relaxed);
            loop {
                if budget.over(done) {
                    stopped = true;
                    budget_stop = true;
                    break;
                }
                let Some((id, subs)) =
                    pop_pending(&mut lock(&self.table).pending, &mut cursor, rotate)
                else {
                    break;
                };
                let ranges = fresh.remove(&id);
                let item = Work {
                    id,
                    subs,
                    dirty: ranges.is_some(),
                    ranges: ranges.unwrap_or_default(),
                };
                done += 1;
                if self.visit(
                    &**card,
                    rec,
                    seq,
                    uploads,
                    item,
                    &mut back,
                    &mut homeless_back,
                    if hold { Some(&mut held) } else { None },
                ) {
                    stopped = true;
                    break;
                }
            }
            for id in fresh_order {
                let Some(ranges) = fresh.remove(&id) else {
                    continue; // merged into a pending one above
                };
                if !stopped && budget.over(done) {
                    stopped = true;
                    budget_stop = true;
                }
                if stopped {
                    self.defer(&**card, seq, id, ranges, &mut deferred);
                    continue;
                }
                let item = Work {
                    id,
                    subs: BTreeSet::new(),
                    ranges,
                    dirty: true,
                };
                done += 1;
                if self.visit(
                    &**card,
                    rec,
                    seq,
                    uploads,
                    item,
                    &mut back,
                    &mut homeless_back,
                    if hold { Some(&mut held) } else { None },
                ) {
                    stopped = true;
                }
            }
            TEX_HOOK_STATS
                .emit_ns
                .fetch_add(t_ser.elapsed().as_nanos() as u64, Relaxed);
            TEX_HOOK_STATS
                .walk_ns
                .fetch_add(t_walk.elapsed().as_nanos() as u64, Relaxed);
            TEX_HOOK_STATS.maybe_report();
        }
        budget.end();
        let mut skipped = 0;
        // Visited, then unlinked or released before their rest was put back.
        let mut missed = Vec::new();
        {
            let mut table = h31::lock_timed(&self.table);
            if budget_stop {
                // The next budgeted walk starts after the last texture this
                // one popped (W42-2: no texture waits behind ids marked
                // again every frame).
                table.budget_cursor = cursor;
            }
            let waiting = table.pending.len() as u64;
            if stopped {
                skipped = waiting;
            }
            for (id, subs) in deferred {
                match table.pending.entry(id) {
                    std::collections::btree_map::Entry::Vacant(v) => {
                        skipped += 1;
                        v.insert(subs);
                    }
                    std::collections::btree_map::Entry::Occupied(mut o) => o.get_mut().extend(subs),
                }
            }
            for (id, subs) in back {
                // Retried at the next release, unless it is released by then
                // (the entry goes with the texture).
                if self.ids.contains_key(&id) {
                    table.pending.entry(id).or_default().extend(subs);
                } else {
                    missed.push(id);
                }
            }
            for (id, subs) in homeless_back {
                if self.ids.contains_key(&id) {
                    table.homeless.entry(id).or_default().extend(subs);
                } else {
                    missed.push(id);
                }
            }
            if !held.is_empty() {
                // Everything held is of this call's frame (an older frame's
                // was moved into `pending` at its start).
                table.held_frame = hold_frame;
                for (id, subs) in held {
                    if self.ids.contains_key(&id) {
                        table.held.entry(id).or_default().extend(subs);
                    } else {
                        missed.push(id);
                    }
                }
            }
        }
        for id in missed {
            self.missed(&**card, id);
        }
        if stopped && skipped > 0 {
            self.counts.walk_stopped.fetch_add(1, Relaxed);
            self.counts.walk_skipped.fetch_add(skipped, Relaxed);
        }
        if budget_stop {
            TEX_HOOK_STATS.budget_stops.fetch_add(1, Relaxed);
            TEX_HOOK_STATS.budget_deferred.fetch_add(skipped, Relaxed);
        }
    }

    /// WP-M23b: the stop's cheap half for a texture the walk did not visit,
    /// when this release's plan named it dirty: its source is guarded again
    /// (the same re-arm the visit makes), its subresources are worked out from
    /// the description, the swap window is told, and they wait in `deferred`
    /// (then `pending`). No `record_upload`, no pieces, no `unmapped`.
    ///
    /// False when the texture is gone or went stale (what it had goes with
    /// it); true otherwise.
    pub(super) fn defer(
        &self,
        card: &dyn TexCard,
        seq: u64,
        id: TextureId,
        ranges: Vec<Range>,
        deferred: &mut BTreeMap<TextureId, BTreeSet<u32>>,
    ) -> bool {
        let Some(t) = self.by_id(id) else {
            self.counts.hook_skips.fetch_add(1, Relaxed);
            self.missed(card, id);
            return false;
        };
        // WP-M28: a superseded texture no slot names goes stale instead: no
        // re-arm, and what it had pending goes too.
        self.count_mark(&t);
        if self.stale_on.load(Relaxed) && self.go_stale(card, &t, &BTreeSet::new(), &ranges, true) {
            return false;
        }
        let t_rearm = std::time::Instant::now();
        card.rearm_source(id);
        h31::note_rearm(t_rearm.elapsed().as_nanos() as u64);
        self.counts.src_rearms.fetch_add(1, Relaxed);
        // As in `visit`: the marks of a [`BACK_EXEMPT`] texture are its
        // texback landings'.
        if t.back_exempt() {
            BACK_EXEMPT_SKIPS.fetch_add(1, Relaxed);
            return true;
        }
        let mut subs = BTreeSet::new();
        {
            let shape = t.texture();
            for r in ranges {
                subs.extend(tex::dirty_subresources(&shape, r));
            }
        }
        if subs.is_empty() {
            return true;
        }
        let v: Vec<u32> = subs.iter().copied().collect();
        self.note_window(&t, seq, &v);
        deferred.entry(id).or_default().extend(subs);
        true
    }

    /// vk-tex-hook-round2: a texture the parallel walk took for a batch and
    /// never started (the ring refused room first). As the stop does for
    /// what it never took: a dirty one is deferred ([`Self::defer`]: its
    /// re-arm, its marks into subresources), and what `pending` had for it
    /// goes back whole. As a batch item not started before, its kept
    /// stripes go (its marks were taken with this ask).
    pub(super) fn unstart(
        &self,
        card: &dyn TexCard,
        seq: u64,
        w: Work,
        deferred: &mut BTreeMap<TextureId, BTreeSet<u32>>,
    ) {
        let Work {
            id,
            subs,
            ranges,
            dirty,
        } = w;
        TEX_HOOK_STATS.unstarted.fetch_add(1, Relaxed);
        if dirty && !self.defer(card, seq, id, ranges, deferred) {
            return;
        }
        let Some(t) = self.by_id(id) else {
            self.missed(card, id);
            return;
        };
        if !subs.is_empty() {
            deferred.entry(id).or_default().extend(subs);
        }
        if let Some(all) = deferred.get(&id) {
            let all: Vec<u32> = all.iter().copied().collect();
            forget_stripes(&t.texture(), &all);
        }
    }

    /// The `ReleaseHook` (`submit::ReleaseHook`): `Prepared::dirty_textures`
    /// into uploads. Runs inside the release, under the submitter's lock.
    ///
    /// Subresources `record_upload` does not do (card-owned or unmapped
    /// pages, a full ring) are counted (`hook_not_done`) and kept in the
    /// table (`pending`): the next call adds them to its work, before its own
    /// dirty list, until they are done or the texture is released.
    pub(crate) fn on_release(
        &self,
        d: &ash::Device,
        cb: vk::CommandBuffer,
        p: &mut victory_vk::mem::release::Prepared,
    ) {
        let rec = Rec {
            device: Some(d),
            cb,
        };
        // The submit path's switches, as the in-run A/B has them now (each
        // takes effect from the next pump; a plain run reads the default).
        victory_vk::submit::set_pump_mem(crate::toggled!("VICTORY_VK_PUMP_MEM", on));
        victory_vk::submit_hold::set_pump_hold(crate::toggled!("VICTORY_VK_PUMP_HOLD", on));
        victory_vk::submit_busy::set_busy_stamps(crate::toggled!("VICTORY_VK_BUSY_STAMPS", on));
        victory_vk::feed_prio::set(crate::toggled!("VICTORY_VK_FEED_PRIO", on));
        victory_mem::ceiling::set(crate::toggled!("VICTORY_LOCK_CEILING", on));
        victory_vk::mem::release::set_par_join(crate::toggled!("VICTORY_VK_PAR_JOIN", on));
        victory_vk::tex::set_class_b_gpu_detile(crate::toggled!(
            "VICTORY_VK_CLASS_B_GPU_DETILE",
            on
        ));
        victory_vk::tex::set_class_c_gpu_detile(crate::toggled!(
            "VICTORY_VK_CLASS_C_GPU_DETILE",
            on
        ));
        victory_mem::guard::set_keep_open(crate::toggled!("VICTORY_VK_KEEP_OPEN", on));
        victory_vk::tex::set_class_a_wc_scratch(class_a_wc_scratch_on());
        // H24: the submitter's 10 s `hook_split` (the ring sync with its
        // wait for the write-watch prefetch; the texture walk, with work or
        // with none).
        let t_ring = std::time::Instant::now();
        let ww_wait = crate::vk_arenas::sync_ring_vram(d, cb, p);
        victory_vk::submit::note_ring_sync(ww_wait, t_ring.elapsed().as_nanos() as u64);
        let t_tex = std::time::Instant::now();
        let uploads_before = p.uploads.len();
        self.on_release_with(&rec, &p.dirty_textures, &mut p.uploads);
        victory_vk::submit::note_tex_walk(
            t_tex.elapsed().as_nanos() as u64,
            p.dirty_textures.is_empty() && p.uploads.len() == uploads_before,
        );
    }

    /// `on_release` as the submitter takes it.
    pub(crate) fn release_hook(self: &Arc<Self>) -> victory_vk::submit::ReleaseHook {
        let me = Arc::clone(self);
        Box::new(move |d, cb, p| me.on_release(d, cb, p))
    }

    // ---- WP-20b: residency ----

    /// The release hook handled `subs` of texture `id` (uploaded to the image
    /// it named, or returned them not done): when a swap of `id` is pending,
    /// they join its window. Called under the submitter's lock: takes `resid`
    /// (a leaf) and nothing else.
    pub(super) fn note_window(&self, t: &VkTexture, seq: u64, subs: &[u32]) {
        // vk-tex-sup-reup-opt: no swap of it in flight (its flag is set with
        // its entry, under `resid`), no lock. One set after this look was
        // pushed after it; the swap's copy then waits for this release (its
        // card call takes the submitter's lock this hook holds), as when the
        // locked walk below finds no entry.
        if !t.swap_maybe.load(std::sync::atomic::Ordering::SeqCst) {
            return;
        }
        let id = t.texture_id();
        let mut r = lock(&self.resid);
        match r.pending.iter_mut().find(|p| p.id == id) {
            Some(p) => {
                if seq > p.seq0 {
                    p.window.extend(subs);
                }
            }
            // Under `resid`, so no push of an entry for it is missed.
            None => t
                .swap_maybe
                .store(false, std::sync::atomic::Ordering::SeqCst),
        }
    }

    /// Removes and returns the swap in flight of `id`, if any.
    pub(super) fn take_pending(&self, id: TextureId) -> Option<Pending> {
        lock(&self.resid).take_pending(id)
    }
}
