//! A recording begins, is discarded, reset, closed and taken; and the work
//! deferred within it (ray-tracing builds, twin copies) that must go out before
//! other commands do.

use super::*;

/// `VICTORY_VK_BARRIER_LIST_FAST` (on; `=0`: every list as before): the title
/// opens many lists only to record the barriers that are pending. The recorder
/// of such a list is kept by the thread for the next one
/// (`Recorder::begin_again`), its end skips what it cannot have
/// ([`Side::close_barriers`]), a reset clears the bind memos only if something
/// was bound, and a barrier call looks each texture up once
/// (`copies::barriers`).
pub(super) fn barrier_list_fast() -> bool {
    #[cfg(test)]
    match FAST.load(Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    crate::toggled!("VICTORY_VK_BARRIER_LIST_FAST", on)
}

/// Tests: [`barrier_list_fast`] off (0) or on (1), else by the environment.
#[cfg(test)]
pub(super) static FAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

impl Side {
    /// Begins a recording (`Recorder::begin`), or fails the list.
    pub(super) fn begin(&mut self) {
        self.snap = self.b.addr();
        self.ran = false;
        // Wave 12B: one setting for the whole recording; its caches start
        // empty (the pipelines and shaders of the last one need not be
        // alive any more).
        self.opt = record_opt_on();
        self.w28a = w28a_rec_opt();
        self.rec_opt = crate::vkpipe::rec_opt_on();
        self.gfx_pipes.clear();
        self.fade_pipes.clear();
        self.last_gfx_fast = None;
        self.draw_facts = draw_facts_on();
        self.facts.clear();
        self.dispatch_facts = dispatch_facts_on() && self.opt && self.w28a;
        self.computes.clear();
        self.pipe_tls = pipe_tls_on() && self.opt && self.w28a;
        self.pipe_tls_epoch = if self.pipe_tls {
            PipeTlsEpoch::capture(self.b)
        } else {
            PipeTlsEpoch::default()
        };
        self.view_cache_on = view_slot_cache_on();
        self.view_cache.clear();
        self.root_homes = homes::on();
        self.alias_bound_gen = None;
        self.target_ids = target_ids_on();
        self.targets_seen.clear();
        self.number_targets();
        self.bind_memo = bind_memo_on();
        self.tagged = victory_vk::list::card_time::on();
        self.cmp_pipes.clear();
        self.stage_shaders = None;
        self.bake_pipe = None;
        self.scratch_twin.0.clear();
        self.scratch_twin.1.clear();
        self.w17a = crate::vkrt::w17a_opt();
        self.twin_pending.clear();
        self.twin_fresh.clear();
        self.rt_pending = None;
        self.held_clear = None;
        self.invalidate_draw_fastpath();
        self.clear_indirect_caches();
        if self.opt && self.holds.capacity() < self.holds_cap {
            self.holds.reserve(self.holds_cap);
        }
        let heaps = self.b.heap.addrs(&self.b.samplers);
        let opt = self.opt;
        let w28a = self.w28a;
        let open = if barrier_list_fast() {
            Recorder::begin_again
        } else {
            Recorder::begin_on
        };
        self.phase = match open(
            &self.b.dev,
            &self.b.arenas,
            &self.b.writer,
            heaps,
            self.queue,
        ) {
            Ok(mut r) => {
                r.set_record_opt(opt);
                r.set_w28a(w28a);
                self.tagged |= r.crumbs_on();
                Phase::Open(r)
            }
            Err(e) => {
                count(C::BeginErrors, 1);
                static SAID: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if !SAID.swap(true, Relaxed) {
                    tracing::error!(error = %e, "vk: a list recording cannot begin");
                }
                Phase::Failed(format!("begin: {e}"))
            }
        };
    }

    /// Drops the recording: an open one gives its arena back by
    /// `Drop for Recorder`; a closed one lets go of its `Executable`, whose
    /// last holder (this, or the last execution still running) gives the
    /// arena and the textures back.
    pub(super) fn discard(&mut self) {
        crate::desc_ring_hook::flush_tls();
        self.note_binds();
        self.flush_counts();
        self.res_flush();
        if let Phase::Open(rec) = std::mem::replace(&mut self.phase, Phase::Submitted) {
            rec.discard_reuse();
        }
        // An open recording's: nothing will use the textures it named.
        self.holds.clear();
        self.alias = Default::default();
        self.alias_draw_uavs.clear();
        self.alias_bound.clear();
        self.alias_bound_gen = None;
        self.back.clear();
        self.back_bound.clear();
        // Wave 17A: nothing deferred outlives its recording.
        self.twin_pending.clear();
        self.twin_fresh.clear();
        self.rt_pending = None;
        self.held_clear = None;
        self.invalidate_draw_fastpath();
        self.clear_indirect_caches();
        // Nor the structures its builds made (a closed recording's went with
        // its `Executable`).
        self.rt = None;
        // Wave C: nor a G-buffer copy still to record, nor RR's images.
        self.rr_pending = None;
        self.rr_keep.clear();
    }

    /// Wave 17A: records what this recording deferred (the pending
    /// structure builds, then the twins' copies back): before any call that
    /// is not a dispatch or a barrier, and at Close.
    /// A held depth clear ([`held_clear`]) goes in last: what is pending with
    /// it came after it (dispatches and builds keep it held), and on the
    /// console a dispatch's writes through a depth texture's UAV do not
    /// change its HTile, so a clear not undone by a resummarize still wins.
    #[inline]
    pub(crate) fn flush_deferred(&mut self) {
        if self.rt_pending.is_some() || !self.twin_pending.is_empty() || !self.twin_fresh.is_empty()
        {
            self.flush_rt();
            self.flush_twins();
        }
        self.flush_held_clear();
    }

    /// [`Side::flush_deferred`] for a call that leaves a held clear's texture
    /// alone (state, or a draw into other targets): the clear
    /// ([`held_clear`]) stays held, what is pending with it goes in.
    #[inline]
    pub(super) fn flush_deferred_keep_held(&mut self) {
        // (Asked at every state call: a held clear is not moved for nothing.)
        if self.rt_pending.is_none() && self.twin_pending.is_empty() && self.twin_fresh.is_empty() {
            return;
        }
        let held = self.held_clear.take();
        self.flush_deferred();
        self.held_clear = held;
    }

    /// Flushes only pending twin copies (leaves `rt_pending` and `held_clear`
    /// untouched): for pure state-setting calls that do not record GPU work.
    #[inline]
    pub(super) fn flush_twins_keep_held(&mut self) {
        if self.twin_pending.is_empty() && self.twin_fresh.is_empty() {
            return;
        }
        self.flush_twins();
    }

    /// Wave 17A: the pending structure builds ([`Side::record_rt_op`]) as
    /// one batch.
    pub(super) fn flush_rt(&mut self) {
        let Some(builds) = self.rt_pending.take() else {
            return;
        };
        let Side {
            b,
            snap,
            phase,
            rt,
            failed,
            ..
        } = self;
        let Phase::Open(rec) = phase else {
            return;
        };
        if failed.is_some() {
            return;
        }
        crate::vkrt::rt10(crate::vkrt::R_W17_BATCHES, 1);
        crate::vkrt::record(b, snap, rec, rt, crate::vkrt::VkRtOp::Build(builds));
    }

    /// Wave 17A: every twin holding this recording's writes is copied back
    /// into its depth texture now; and nothing counts as freshly discarded
    /// any more (the call that flushes may write the depth texture).
    fn flush_twins(&mut self) {
        self.twin_fresh.clear();
        if self.twin_pending.is_empty() {
            return;
        }
        let b = self.b;
        let Phase::Open(rec) = &mut self.phase else {
            self.twin_pending.clear();
            return;
        };
        for p in self.twin_pending.drain(..) {
            twin_copy_back(b, rec, p);
        }
    }

    /// Wave 17A: a whole-texture discard of the title resource at `resource`
    /// was recorded (an enhanced barrier from an undefined layout or with the
    /// discard flag). Its twin's writes pending in this recording are
    /// dropped (nothing may read what a discard left), and until something
    /// else is recorded a dispatch writing its twin copies nothing into it.
    /// Only depth textures without a stencil twin (the shadow maps), and only
    /// a discard of every subresource (`range`: the barrier's first mip or
    /// subresource index, mips, first slice, slices; [`discard_covers`]).
    pub(crate) fn twin_discarded(&mut self, resource: usize, range: [u32; 4]) {
        if !self.w17a || resource == 0 {
            return;
        }
        let Some(tex) = crate::vk_tex::global().lookup(&crate::vk_tex::TexKey::Resource(resource))
        else {
            return;
        };
        let Some(tw) = tex.twin() else {
            return;
        };
        if tw.has_stencil() || !discard_covers(range, tw.shape()) {
            return;
        }
        let before = self.twin_pending.len();
        self.twin_pending.retain(|p| !Arc::ptr_eq(&p.tex, &tex));
        if self.twin_pending.len() != before {
            crate::vk_tex::twin::TWIN17[crate::vk_tex::twin::T_BACK_DROPPED].fetch_add(1, Relaxed);
        }
        if !self.twin_fresh.iter().any(|t| Arc::ptr_eq(t, &tex)) {
            self.twin_fresh.push(tex);
        }
    }

    /// A ray-tracing structure call of the title (`crate::vkrt`,
    /// `VICTORY_VK_HW_RT=1`) at this place of the recording: the builds and
    /// copies are recorded in title order, and what they make is kept by this
    /// recording until its list has run.
    pub(crate) fn record_rt_op(&mut self, op: crate::vkrt::VkRtOp) {
        self.invalidate_draw_fastpath();
        // Wave 17A: a build call is kept and joined by the next ones while
        // nothing else is recorded (barriers aside: the batch keeps title
        // order inside, BLASes before the TLASes over them), then recorded
        // as one `execute_op` ([`Side::flush_rt`]); a copy goes in at once.
        if self.w17a && matches!(self.phase, Phase::Open(_)) && self.failed.is_none() {
            crate::vkrt::rt10(crate::vkrt::R_W17_OPS_IN, 1);
            let op = match op {
                crate::vkrt::VkRtOp::Build(builds) => {
                    let join = self
                        .rt_pending
                        .as_deref()
                        .map(|p| crate::vkrt::rt_may_join(p, &builds));
                    match join {
                        Some(true) => {
                            if let Some(p) = self.rt_pending.as_mut() {
                                p.extend(builds);
                            }
                            crate::vkrt::rt10(crate::vkrt::R_W17_MERGED, 1);
                        }
                        Some(false) => {
                            self.flush_rt();
                            self.rt_pending = Some(builds);
                        }
                        None => self.rt_pending = Some(builds),
                    }
                    return;
                }
                other => other,
            };
            self.flush_rt();
            crate::vkrt::rt10(crate::vkrt::R_W17_BATCHES, 1);
            let Side {
                b, snap, phase, rt, ..
            } = self;
            if let Phase::Open(rec) = phase {
                crate::vkrt::record(b, snap, rec, rt, op);
            }
            return;
        }
        let Side {
            b,
            snap,
            phase,
            rt,
            failed,
            ..
        } = self;
        let Phase::Open(rec) = phase else {
            return;
        };
        if failed.is_some() {
            return;
        }
        crate::vkrt::record(b, snap, rec, rt, op);
    }

    /// Whether a stage was bound since the counts were last added up: then the
    /// memos are to be cleared at the next reset. (A root call changes its
    /// generation; a bind that finishes no stage leaves a memo at its default.)
    /// Before every [`Side::flush_counts`].
    fn note_binds(&mut self) {
        let p = &self.pend;
        let bound = p.binds | p.kept | p.split[SP_KEPT_X] != 0;
        if bound || self.memo.iter().any(|m| m.base.is_some()) {
            self.unbound_at = None;
        }
    }

    /// Whether this recording did nothing that [`Side::close`] has to look after:
    /// no failure, no work counted, nothing deferred, nothing to read back.
    fn only_barriers(&self) -> bool {
        let p = &self.pend;
        p.draws | p.dispatches | p.ns | p.binds | p.kept | p.planned == 0
            && p.quads.iter().chain(&p.split).all(|&n| n == 0)
            && self.failed.is_none()
            && self.rt_pending.is_none()
            && self.twin_pending.is_empty()
            && self.held_clear.is_none()
            && self.rr_pending.is_none()
            && self.rr_keep.is_empty()
            && self.rt.is_none()
            && self.back.is_empty()
            && self.back_bound.is_empty()
            && self.alias_draw_uavs.is_empty()
            && self.alias_bound.is_empty()
            && self.res_draws == 0
    }

    /// [`Side::close`] of a recording that has [`Side::only_barriers`].
    fn close_barriers(&mut self) {
        if !matches!(self.phase, Phase::Open(_)) {
            return;
        }
        let Phase::Open(rec) = std::mem::replace(&mut self.phase, Phase::Submitted) else {
            return;
        };
        self.twin_fresh.clear();
        self.phase = match rec.finish_barriers() {
            Ok(r) => {
                count(C::Recorded, 1);
                self.holds_cap = self.holds.len().min(4096);
                let holds = Arc::new(ListKeep {
                    // (Drained: the list keeps the room.)
                    held: self.holds.drain(..).collect(),
                    alias: std::mem::take(&mut self.alias),
                    backs: None,
                });
                // (Nothing to keep: no box for it.)
                let some = !(holds.held.is_empty() && holds.alias.is_empty());
                let keep = some.then(|| Box::new(holds.clone()) as Box<_>);
                Phase::Closed(self.b.submit.executable(r, keep), holds)
            }
            Err(e) => {
                tracing::error!(error = %e, "vk: a list recording cannot finish");
                Phase::Failed(format!("finish: {e}"))
            }
        };
    }

    /// `Reset[X]`: the old recording is dropped, a new one begins with
    /// `pipeline` bound and nothing else.
    pub(crate) fn reset(&mut self, pipeline: This) {
        let _t = RecTimer::start(0);
        self.discard();
        self.res_viewport = (0, 0);
        // Emptied, not replaced: the next recording reuses the allocations
        // (T2.7: the root constants' buffers too).
        for r in &mut self.roots {
            for root in r.drain(..) {
                if let Root::Constants(v) = root {
                    keep_spare(&mut self.spare_constants, v);
                }
            }
        }
        // (4 KB, which a list of barriers left as they were.)
        let as_reset = Some((self.roots_gen, self.vb_gen));
        if !barrier_list_fast() || self.unbound_at != as_reset {
            if !barrier_list_fast() {
                self.memo = Default::default();
                self.vertex = [VertexView::default(); 32];
            } else {
                for i in 0..2 {
                    if self.memo_dirty & (1 << i) != 0 || self.memo[i].base.is_some() {
                        self.memo[i] = BindMemo::default();
                    }
                }
                let mut vm = self.vertex_set;
                while vm != 0 {
                    let s = vm.trailing_zeros() as usize;
                    vm &= vm - 1;
                    self.vertex[s] = VertexView::default();
                }
            }
            self.memo_dirty = 0;
            self.vertex_set = 0;
            self.unbound_at = as_reset;
        }
        self.last_used = None;
        self.heaps = [0; 2];
        self.heap_ranges = [(0, 0); 2];
        self.pipeline = pipeline as usize;
        self.failed = None;
        self.quad_mask = u64::MAX;
        self.topology = 0;
        self.index = IndexView::default();
        self.targets.clear();
        self.values = values::State::default();
        self.last_gfx_pipe = None;
        self.last_gfx_bind = None;
        self.last_vb_bound = None;
        self.last_ib_bound = None;
        self.invalidate_draw_fastpath();
        self.scratch_twin.0.clear();
        self.scratch_twin.1.clear();
        self.clear_indirect_caches();
        self.begin();
    }

    /// `Close`: the recording becomes a `Recorded` (or the list's error).
    pub(crate) fn close(&mut self) {
        self.invalidate_draw_fastpath();
        self.scratch_twin.0.clear();
        self.scratch_twin.1.clear();
        self.clear_indirect_caches();
        crate::desc_ring_hook::flush_tls();
        let _t = RecTimer::start(1);
        if barrier_list_fast() && self.only_barriers() {
            return self.close_barriers();
        }
        self.note_binds();
        self.flush_counts();
        self.res_flush();
        // Wave 17A: what the recording deferred goes in before its end.
        self.flush_deferred();
        if !matches!(self.phase, Phase::Open(_)) {
            // Closed twice, or never begun: what it was stays.
            return;
        }
        // Wave C: a G-buffer pass still armed ends with the recording.
        if let Some(p) = self.rr_pending.take() {
            self.record_gbuffer_copy(p);
        }
        let Phase::Open(mut rec) = std::mem::replace(&mut self.phase, Phase::Submitted) else {
            return;
        };
        self.back_bound.clear();
        if let Some(why) = self.failed.take() {
            drop(rec);
            self.back.clear();
            self.phase = Phase::Failed(why);
            return;
        }
        // The texback textures it wrote: into the down ring, last
        // (`crate::vk_texback`). Each is held with the list. Dropped with
        // the recording if it cannot finish (never submitted: cancelled).
        let backs = {
            let holds = &mut self.holds;
            crate::vk_texback::record(self.b, &mut rec, std::mem::take(&mut self.back), |tex| {
                let held = Held::new(tex);
                let snap = held.snap.clone();
                if !holds.iter().any(|h| Arc::ptr_eq(&h.snap, &snap)) {
                    holds.push(held);
                }
                snap
            })
        };
        self.phase = match rec.finish() {
            Ok(r) => {
                count(C::Recorded, 1);
                self.holds_cap = self.holds.len().min(4096);
                let holds = Arc::new(ListKeep {
                    held: std::mem::take(&mut self.holds).into(),
                    alias: std::mem::take(&mut self.alias),
                    backs,
                });
                self.alias_draw_uavs.clear();
                self.alias_bound.clear();
                // The ray-tracing builds' scratch and structures live as long
                // as the textures: until the last execution has run.
                let rt = self.rt.take();
                // Wave C: RR's images live as long.
                let rr_keep = std::mem::take(&mut self.rr_keep);
                let any_keep = !(holds.held.is_empty()
                    && holds.alias.is_empty()
                    && holds.backs.is_none()
                    && rt.is_none()
                    && rr_keep.is_empty());
                let keep = any_keep.then(|| {
                    Box::new((holds.clone(), rt, rr_keep)) as Box<dyn std::any::Any + Send + Sync>
                });
                Phase::Closed(self.b.submit.executable(r, keep), holds)
            }
            Err(e) => {
                tracing::error!(error = %e, "vk: a list recording cannot finish");
                Phase::Failed(format!("finish: {e}"))
            }
        };
    }

    /// What `ExecuteCommandLists` takes of this list.
    pub(crate) fn take(&mut self) -> Take {
        match &self.phase {
            Phase::Closed(e, keep) => Take::Ready(
                e.clone(),
                std::mem::replace(&mut self.ran, true),
                keep.clone(),
            ),
            Phase::Failed(why) => Take::Failed(why.clone()),
            Phase::Open(_) => Take::NotClosed,
            Phase::Submitted => Take::Gone,
        }
    }
}
