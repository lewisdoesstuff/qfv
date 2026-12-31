//! The walk in batches: prepared on several threads, recorded in the walk's
//! order.

use super::*;

impl Textures {
    /// vk-tex-hook-round2 (`VICTORY_VK_TEX_PAR_BEGIN`, on; `=0`: the
    /// 12-10 batch, [`Self::run_batch`]): one batch of the walk with each
    /// texture's whole CPU turn on the `vk-par` pool, one thread a texture,
    /// biggest first: [`Self::begin_visit_with`] (its re-arm before any of
    /// its bytes are read, the stale and coalescing decisions, the window,
    /// the hash plan), its `prepare_upload` and its
    /// [`Self::finish_visit_out`]. The walk's thread only took the items
    /// (`items`, in walk order, each with its texture looked up) and, as
    /// the pool's first thread, records the previous batch's card halves
    /// (`emit`, in that batch's order) before it takes textures too.
    ///
    /// The same rules as the serial walk, per texture: a texture is in the
    /// walk once, so no two threads hold the same texture's turn, and
    /// nothing a turn does reads another texture's turn of this walk. Each
    /// turn's bookkeeping (`finish_visit_out`: digests, kept stripes,
    /// counters) is made before its copies are recorded, but in the same
    /// release and with nothing between that reads it.
    ///
    /// After the pool: what the coalescing put back and what was not done
    /// go into `back`; a texture whose hashed prepare failed is uploaded
    /// plain here (after this batch's prepared ones are recorded, as the
    /// serial order has it); one never started (the ring refused room)
    /// goes back by [`Self::unstart`]. This batch's prepared uploads are
    /// left in `emit` for the next batch's first thread
    /// (`VICTORY_VK_TEX_EMIT_OVERLAP`, on; `=0`: recorded here). True if the
    /// ring refused room (the walk stops).
    ///
    /// H31: the turns run on the texture claim pool
    /// (`VICTORY_VK_TEX_POOL`, [`h31`]; the previous batch's card halves are
    /// its caller's lead), and (`VICTORY_VK_TEX_BUDGET_MID`) a turn starts
    /// only while `budget` (`done` batches before this one in the call)
    /// allows it; turns not started go back as the ring's do, and the end
    /// says so ([`BatchEnd`]).
    /// H32 (`VICTORY_VK_TEX_REARM_OPT`, on: [`TexCard::rearm_batch_on`]):
    /// the re-arms the batch's turns would make, made at once on the walk's
    /// thread before any turn starts ([`TexCard::rearm_sources`]: one
    /// guard-table hold, no protect shard when nothing is due, no wait on a
    /// busy one, one OS call), instead of one by one on the pool's threads,
    /// where they contended for the same shards and table. Which textures:
    /// those whose turn would re-arm (dirty, or a re-arm left waiting in
    /// `needs_rearm`), less those the turn may let go of with no re-arm on
    /// purpose (the frame coalescing's put-backs, a superseded one that may
    /// go stale). Returns, per item, whether it was re-armed here (its turn
    /// then does not again).
    ///
    /// **Guards before any byte is read**: every turn starts after this
    /// returns, so each texture's re-arm comes before its read, as in its
    /// own turn. Earlier is no weaker: a store after the re-arm faults (or,
    /// for a unit left open, is in the marks it left) and is read by a later
    /// visit. A turn that never starts (the ring, the budget) leaves its
    /// texture re-armed and its `needs_rearm` as it was.
    fn prearm_batch(
        &self,
        card: &dyn TexCard,
        items: &[(Work, Option<Arc<VkTexture>>)],
    ) -> Vec<bool> {
        let mut pre = vec![false; items.len()];
        if items.is_empty() || !card.rearm_batch_on() {
            return pre;
        }
        let stale_on = self.stale_on.load(Relaxed);
        let mut ids = Vec::with_capacity(items.len());
        for (i, (w, t)) in items.iter().enumerate() {
            let Some(t) = t else {
                continue;
            };
            if !(w.dirty || t.needs_rearm.load(Relaxed)) || coalesces_now(t) {
                continue;
            }
            if w.dirty && stale_on && t.superseded() {
                continue;
            }
            pre[i] = true;
            ids.push(w.id);
        }
        if ids.is_empty() {
            return pre;
        }
        let t0 = std::time::Instant::now();
        card.rearm_sources(&ids);
        let ns = t0.elapsed().as_nanos() as u64;
        TEX_HOOK_STATS.rearm_cpu_ns.fetch_add(ns, Relaxed);
        h31::note_rearm_batch(ids.len() as u64, ns);
        self.counts.src_rearms.fetch_add(ids.len() as u64, Relaxed);
        pre
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_batch_par(
        &self,
        card: &dyn TexCard,
        rec: &Rec<'_>,
        seq: u64,
        items: Vec<(Work, Option<Arc<VkTexture>>)>,
        emit: &mut Vec<(bool, tex::PreparedUpload)>,
        uploads: &mut Vec<Ticket>,
        back: &mut BTreeMap<TextureId, BTreeSet<u32>>,
        homeless_back: &mut BTreeMap<TextureId, BTreeSet<u32>>,
        deferred: &mut BTreeMap<TextureId, BTreeSet<u32>>,
        mut held: Option<&mut BTreeMap<TextureId, BTreeSet<u32>>>,
        budget: &WalkBudget,
        done: u32,
    ) -> BatchEnd {
        /// One texture's turn on the pool.
        enum Out {
            Skip,
            Back(TextureId, BTreeSet<u32>),
            Done {
                ready: Option<(bool, tex::PreparedUpload)>,
                full: bool,
                id: TextureId,
                rest: Vec<u32>,
                homeless: bool,
            },
            /// Its hashed prepare failed: a plain upload on the walk's
            /// thread, as `visit` does.
            Retry(BatchItem),
        }
        let n = items.len();
        // One thread a texture (`cpu::par_threads` with a grain of 1).
        let threads = victory_mem::cpu::par_threads(n, 1, tex_par_threads());
        // Wave 40-5: big uncached class A turns go first, on this thread,
        // when it is not in the pool itself (their nested `run_parallel`s
        // then get the pool).
        let unnest = threads > 1 && class_a_wc_scratch_on() && !victory_vk::mem::release::in_pool();
        // Largest first (the source bytes asked, as far as the walk can
        // tell before the turn: what `pending` had and the marks).
        let mut order: Vec<usize> = (0..n).collect();
        let mut big_wc = vec![false; n];
        {
            let size: Vec<u64> = items
                .iter()
                .enumerate()
                .map(|(i, (w, t))| {
                    let Some(t) = t else { return 0 };
                    let cur = t.texture();
                    let Some(src) = cur.desc.source.as_ref() else {
                        return 0;
                    };
                    let total: u64 = src.subresources.iter().map(|s| s.1).sum();
                    let pend: u64 = w
                        .subs
                        .iter()
                        .filter_map(|&s| src.subresources.get(s as usize))
                        .map(|s| s.1)
                        .sum();
                    let marked: u64 = w.ranges.iter().map(|r| r.end.saturating_sub(r.start)).sum();
                    let size = (pend + marked).min(total);
                    big_wc[i] = unnest
                        && size >= WC_UNNEST_MIN
                        && victory_vk::mem::host_import::uncached_at(src.address);
                    #[cfg(test)]
                    if let Some(k) = WC_UNNEST_TEST.with(std::cell::Cell::get) {
                        big_wc[i] = unnest && (k == 1 || i % 2 == 0);
                    }
                    size
                })
                .collect();
            order.sort_by_key(|&i| std::cmp::Reverse(size[i]));
        }
        // H32: the batch's re-arms, at once, before any turn reads a byte.
        let pre = self.prearm_batch(card, &items);
        let work: Vec<Mutex<Option<(Work, Option<Arc<VkTexture>>)>>> =
            items.into_iter().map(|w| Mutex::new(Some(w))).collect();
        let outs: Vec<Mutex<Option<Out>>> = (0..n).map(|_| Mutex::new(None)).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let ring_full = AtomicBool::new(false);
        let overlap = tex_emit_overlap_on();
        // The previous batch's card halves, for the first thread.
        let pending_emit = Mutex::new(if overlap {
            std::mem::take(emit)
        } else {
            Vec::new()
        });
        let uploads_cell = Mutex::new(&mut *uploads);
        // H31: whether a turn may start (the ring had room so far, and the
        // budget allows it, `VICTORY_VK_TEX_BUDGET_MID`); counts it started.
        let mid_on = h31::budget_mid_on();
        let started = std::sync::atomic::AtomicUsize::new(0);
        let mid_stopped = AtomicBool::new(false);
        let may_start = || -> bool {
            if ring_full.load(Relaxed) || mid_stopped.load(Relaxed) {
                return false;
            }
            if mid_on && budget.over_mid(done, started.load(Relaxed)) {
                mid_stopped.store(true, Relaxed);
                return false;
            }
            started.fetch_add(1, Relaxed);
            true
        };
        // The previous batch's card halves, on the walk's thread (the
        // pool's lead, or `run_parallel`'s share 0).
        let emit_prev = || {
            let prev = std::mem::take(&mut *lock(&pending_emit));
            if !prev.is_empty() {
                let t_emit = std::time::Instant::now();
                emit_grouped(card, rec, prev, &mut lock(&uploads_cell));
                let ns = t_emit.elapsed().as_nanos() as u64;
                TEX_HOOK_STATS.emit_ns.fetch_add(ns, Relaxed);
                h31::add(h31::C::EmitNs, ns);
            }
        };
        let turn = |i: usize| -> Out {
            let Some((w, t)) = lock(&work[i]).take() else {
                return Out::Skip;
            };
            h31::add(h31::C::Turns, 1);
            let t0 = std::time::Instant::now();
            let begun = self.begin_visit_with(card, seq, w, t, pre[i]);
            let t1 = std::time::Instant::now();
            TEX_HOOK_STATS
                .begin_cpu_ns
                .fetch_add((t1 - t0).as_nanos() as u64, Relaxed);
            let b = match begun {
                Begun::Skip => return Out::Skip,
                Begun::Back(id, s) => return Out::Back(id, s),
                Begun::Item(b) => b,
            };
            let res = card.prepare_upload(&b.cur, &b.subs, b.plan());
            let t2 = std::time::Instant::now();
            TEX_HOOK_STATS
                .prep_cpu_ns
                .fetch_add((t2 - t1).as_nanos() as u64, Relaxed);
            let id = b.id;
            let out = match res {
                Ok(mut p) => {
                    if p.ring_full {
                        ring_full.store(true, Relaxed);
                    }
                    let o = VisitOutcome::of(&mut p, b.mode);
                    let aliased = b.cur.alias().is_some();
                    let (full, rest, homeless) = self.finish_visit_out(card, b, Ok(o));
                    Out::Done {
                        ready: Some((aliased, p)),
                        full,
                        id,
                        rest,
                        homeless,
                    }
                }
                Err(_) if b.mode.is_some() => Out::Retry(b),
                Err(e) => {
                    let (full, rest, homeless) = self.finish_visit_out(card, b, Err(e));
                    Out::Done {
                        ready: None,
                        full,
                        id,
                        rest,
                        homeless,
                    }
                }
            };
            TEX_HOOK_STATS
                .post_cpu_ns
                .fetch_add(t2.elapsed().as_nanos() as u64, Relaxed);
            out
        };
        let t_prep = std::time::Instant::now();
        // Wave 40-5: the big uncached class A turns, biggest first, here;
        // the pool takes the rest in the same order (what a full ring left
        // unstarted stays unstarted, as in the pool).
        if big_wc.iter().any(|&b| b) {
            let (first, rest): (Vec<usize>, Vec<usize>) = order.iter().partition(|&&i| big_wc[i]);
            for i in first {
                if !may_start() {
                    break;
                }
                let o = turn(i);
                *lock(&outs[i]) = Some(o);
                TEX_HOOK_STATS.wc_unnest.fetch_add(1, Relaxed);
                #[cfg(test)]
                WC_UNNEST_RAN.with(|c| c.set(c.get() + 1));
            }
            order = rest;
        }
        // Nothing left for the pool: its first thread's emit only.
        let threads = threads.min(order.len().max(1));
        if threads > 1 && h31::tex_pool_on() {
            // H31: one share a turn, biggest first, claimed by the caller
            // (after its lead) and the helpers that are running; the caller
            // waits only for turns under way.
            victory_vk::tex::pool::run_lead(order.len(), emit_prev, |s, _| {
                let Some(&i) = order.get(s) else {
                    return;
                };
                if !may_start() {
                    return;
                }
                let o = turn(i);
                *lock(&outs[i]) = Some(o);
            });
        } else {
            let job = |tid: usize, _nt: usize| {
                if tid == 0 {
                    emit_prev();
                }
                loop {
                    let k = next.fetch_add(1, Relaxed);
                    let Some(&i) = order.get(k) else {
                        break;
                    };
                    if !may_start() {
                        break;
                    }
                    let o = turn(i);
                    *lock(&outs[i]) = Some(o);
                }
            };
            if threads > 1 {
                victory_vk::mem::release::run_parallel(threads, job);
            } else {
                job(0, 1);
            }
        }
        let prep_ns = t_prep.elapsed().as_nanos() as u64;
        TEX_HOOK_STATS.prep_ns.fetch_add(prep_ns, Relaxed);
        TEX_HOOK_STATS.batches.fetch_add(1, Relaxed);
        h31::add(h31::C::PoolNs, prep_ns);
        h31::add(h31::C::Batches, 1);
        let mid_stop = mid_stopped.load(Relaxed);
        let _ = uploads_cell;
        // Emitted on the first thread (or nothing to emit).
        debug_assert!(
            pending_emit
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_empty()
        );

        let t_post = std::time::Instant::now();
        let mut full = ring_full.load(Relaxed);
        let mut ready: Vec<(bool, tex::PreparedUpload)> = Vec::with_capacity(n);
        let mut retries: Vec<BatchItem> = Vec::new();
        let mut unstarted: Vec<Work> = Vec::new();
        for (w, o) in work.into_iter().zip(outs) {
            let o = o
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match o {
                None => {
                    if let Some((w, _)) = w
                        .into_inner()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                    {
                        unstarted.push(w);
                    }
                }
                Some(Out::Skip) => {}
                Some(Out::Back(id, s)) => {
                    TEX_HOOK_STATS.coal_back.fetch_add(1, Relaxed);
                    match held.as_deref_mut() {
                        Some(h) => h.entry(id).or_default().extend(s),
                        None => back.entry(id).or_default().extend(s),
                    }
                }
                Some(Out::Done {
                    ready: r,
                    full: f,
                    id,
                    rest,
                    homeless,
                }) => {
                    full |= f;
                    if let Some(r) = r {
                        ready.push(r);
                    }
                    if !rest.is_empty() {
                        if homeless {
                            homeless_back.entry(id).or_default().extend(rest);
                        } else {
                            back.entry(id).or_default().extend(rest);
                        }
                    }
                }
                Some(Out::Retry(b)) => retries.push(b),
            }
        }
        TEX_HOOK_STATS
            .post_ns
            .fetch_add(t_post.elapsed().as_nanos() as u64, Relaxed);
        if !retries.is_empty() || !overlap {
            // This batch's prepared uploads before the plain ones (the
            // serial order), or no overlap: recorded now.
            let t_emit = std::time::Instant::now();
            emit_grouped(card, rec, std::mem::take(&mut ready), uploads);
            let ns = t_emit.elapsed().as_nanos() as u64;
            TEX_HOOK_STATS.emit_ns.fetch_add(ns, Relaxed);
            h31::add(h31::C::EmitNs, ns);
            for b in retries {
                let outcome = card
                    .record_upload(rec, &b.cur, &b.subs, uploads)
                    .map(VisitOutcome::plain);
                full |= self.finish_visit(card, b, outcome, back, homeless_back);
            }
        }
        let first_unstarted = unstarted.iter().map(|w| w.id).min();
        if mid_stop {
            h31::add(h31::C::MidStops, 1);
            h31::add(h31::C::MidDeferred, unstarted.len() as u64);
        }
        for w in unstarted {
            self.unstart(card, seq, w, deferred);
        }
        *emit = ready;
        BatchEnd {
            full,
            mid_stop,
            first_unstarted,
        }
    }

    /// The batched walk's step (`VICTORY_VK_TEX_PAR`, on): the CPU halves
    /// of a batch of distinct textures (read, hash, detile into the ring:
    /// `TexCard::prepare_upload`) on the `vk-par` pool, the biggest first;
    /// then, on this thread, every card half in batch order with one set of
    /// barriers for the batch (`emit_uploads`), and each texture's
    /// [`Self::finish_visit`]. An image on the alias pool is emitted alone
    /// (its own barriers): its memory is shared with other images, so its
    /// copies keep the order the serial walk gives them. True if the
    /// staging ring refused room (the walk stops; what was not started is
    /// left pending, whole).
    pub(super) fn run_batch(
        &self,
        card: &dyn TexCard,
        rec: &Rec<'_>,
        uploads: &mut Vec<Ticket>,
        batch: Vec<BatchItem>,
        back: &mut BTreeMap<TextureId, BTreeSet<u32>>,
        homeless_back: &mut BTreeMap<TextureId, BTreeSet<u32>>,
    ) -> bool {
        let n = batch.len();
        // One thread a texture (`cpu::par_threads` with a grain of 1).
        let threads = victory_mem::cpu::par_threads(n, 1, tex_par_threads());
        let slots: Vec<Mutex<Option<Result<tex::PreparedUpload, String>>>> =
            (0..n).map(|_| Mutex::new(None)).collect();
        // Largest first: one big texture started last would hold the
        // whole batch up on one thread.
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_cached_key(|&i| std::cmp::Reverse(batch[i].bytes()));
        let next = std::sync::atomic::AtomicUsize::new(0);
        let ring_full = AtomicBool::new(false);
        let prepare_next = || {
            loop {
                if ring_full.load(Relaxed) {
                    break;
                }
                let k = next.fetch_add(1, Relaxed);
                let Some(&i) = order.get(k) else {
                    break;
                };
                let b = &batch[i];
                let res = card.prepare_upload(&b.cur, &b.subs, b.plan());
                if matches!(&res, Ok(p) if p.ring_full) {
                    ring_full.store(true, Relaxed);
                }
                *lock(&slots[i]) = Some(res);
            }
        };
        let t_prep = std::time::Instant::now();
        if threads > 1 {
            victory_vk::mem::release::run_parallel(threads, |_, _| prepare_next());
        } else {
            prepare_next();
        }
        TEX_HOOK_STATS
            .prep_ns
            .fetch_add(t_prep.elapsed().as_nanos() as u64, Relaxed);
        TEX_HOOK_STATS.batches.fetch_add(1, Relaxed);

        // Per item: not started (`None`), its outcome, or a hashed prepare
        // that failed (a plain upload is tried, as `visit` does).
        enum Got {
            NotStarted,
            Prepared(VisitOutcome),
            Retry,
            Failed(String),
        }
        let mut got: Vec<Got> = Vec::with_capacity(n);
        let mut ready: Vec<(bool, tex::PreparedUpload)> = Vec::with_capacity(n);
        for (slot, b) in slots.into_iter().zip(&batch) {
            match slot
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
            {
                None => got.push(Got::NotStarted),
                Some(Ok(mut p)) => {
                    got.push(Got::Prepared(VisitOutcome::of(&mut p, b.mode)));
                    ready.push((b.cur.alias().is_some(), p));
                }
                Some(Err(_)) if b.mode.is_some() => got.push(Got::Retry),
                Some(Err(e)) => got.push(Got::Failed(e)),
            }
        }

        let t_emit = std::time::Instant::now();
        emit_grouped(card, rec, ready, uploads);
        TEX_HOOK_STATS
            .emit_ns
            .fetch_add(t_emit.elapsed().as_nanos() as u64, Relaxed);

        let t_post = std::time::Instant::now();
        let mut full = ring_full.load(Relaxed);
        for (b, g) in batch.into_iter().zip(got) {
            let outcome = match g {
                Got::NotStarted => {
                    // Its marks were taken with this ask: it waits whole
                    // (and so loses its kept stripes, as `settle_stripes`
                    // does for a subresource asked and not done).
                    forget_stripes(&b.cur, &b.subs);
                    back.entry(b.id).or_default().extend(b.subs.iter().copied());
                    continue;
                }
                Got::Prepared(o) => Ok(o),
                Got::Retry => card
                    .record_upload(rec, &b.cur, &b.subs, uploads)
                    .map(VisitOutcome::plain),
                Got::Failed(e) => Err(e),
            };
            full |= self.finish_visit(card, b, outcome, back, homeless_back);
        }
        TEX_HOOK_STATS
            .post_ns
            .fetch_add(t_post.elapsed().as_nanos() as u64, Relaxed);
        full
    }
}
