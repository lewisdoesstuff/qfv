//! Dispatches: pipeline, binds, the claims of what the program writes, and the
//! copies between depth textures and their twins around it.

use super::*;

mod facts;

#[cfg(test)]
pub(super) use facts::SET as FACTS_SET;
pub(super) use facts::{DispatchFacts, dispatch_facts_on};
use facts::{compute_shader, is_reflections};
use victory_vk::shader::pipeline::Ticket;

/// Slow-path diagnostic/capture/hook bits for `Side::dispatch_as`, cached once.
const DISP_SLOW_CHAIN_TRACE: u8 = 1 << 0;
const DISP_SLOW_FENCED: u8 = 1 << 1;
const DISP_SLOW_AMBIENT: u8 = 1 << 2;
const DISP_SLOW_DIAG: u8 = 1 << 3;
const DISP_SLOW_CAPTURE: u8 = 1 << 4;
const DISP_SLOW_LATE_TABLES: u8 = 1 << 5;

#[inline]
fn dispatch_slow_flags() -> u8 {
    static FLAGS: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *FLAGS.get_or_init(|| {
        let mut f = 0u8;
        if victory_vk::list::chain_trace::on() {
            f |= DISP_SLOW_CHAIN_TRACE;
        }
        if !fenced_programs().is_empty() {
            f |= DISP_SLOW_FENCED;
        }
        if crate::ambient::mode().is_some() {
            f |= DISP_SLOW_AMBIENT;
        }
        if !quiet_dispatch() {
            f |= DISP_SLOW_DIAG;
        }
        if crate::capture::any() {
            f |= DISP_SLOW_CAPTURE;
        }
        if late_tables_on() {
            f |= DISP_SLOW_LATE_TABLES;
        }
        f
    })
}

/// The compute pipeline of `ticket`, or `None` where the dispatch is skipped (which
/// is counted) or the recording fails.
fn pipe_of(b: &Backend, ticket: Ticket, failed: &mut Option<String>) -> Option<Pipeline> {
    let (why, what) = match wait_ticket(&b.compile, ticket, false) {
        Ok(p) => return Some(p),
        Err(Wait::Failed(why)) => (Skip::Refused, why),
        Err(Wait::Busy) => (Skip::NotReady, "its pipeline is still being made".into()),
        Err(Wait::TimedOut(why)) => {
            if !timeout_fails() {
                timed_out(&why);
                return None;
            }
            tracing::error!(%why, "vk: a recording fails");
            *failed = Some(why);
            (Skip::Failed, "a pipeline did not come".into())
        }
    };
    skip(why, &what);
    None
}

/// `VICTORY_VK_TWINS_MEMO` (default ON; `=0` / `off` disables): reuse the
/// last `twin_uses_into` result across dispatches whose `(pipeline, heaps_gen,
/// compute_table_gen)` has not changed and no barrier/copy/clear intervened.
pub(super) fn twins_memo_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_VK_TWINS_MEMO").is_none_or(|v| {
            let v = v.to_string_lossy();
            let v = v.trim();
            v != "0" && !v.eq_ignore_ascii_case("off")
        })
    })
}

/// Pure key check for [`twins_memo_on`].
#[inline]
pub(super) fn twin_memo_hit(last: Option<(usize, u64, u64)>, key: (usize, u64, u64)) -> bool {
    last == Some(key)
}

impl Side {
    /// `Dispatch` / `DispatchX`.
    pub(crate) fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.invalidate_draw_fastpath_why(InvReason::Work);
        self.pend.dispatches += 1;
        let (done, verify) = self.try_dispatch_fastpath(x, y, z);
        if done {
            return;
        }
        let every = self.time_this();
        if every == 0 {
            match self.split_this() {
                Sampling::None => self.dispatch_as(|rec| rec.dispatch(x, y, z)),
                Sampling::Split(w) => {
                    // Flush deferred RT structure builds BEFORE timing dispatch
                    // pipeline lookup so `dispatch.pipe` measures only compute
                    // pipeline resolution (not RT BLAS/TLAS decoding).
                    self.flush_rt();
                    self.split_marks = SplitMarks {
                        on: true,
                        at: [0; 7],
                    };
                    let t0 = tsc();
                    self.split_marks.mark(0);
                    self.dispatch_as(|rec| rec.dispatch(x, y, z));
                    let d = tsc().saturating_sub(t0);
                    let m = std::mem::take(&mut self.split_marks);
                    let s = &mut self.pend.split;
                    // (A skipped one has no parts.)
                    if m.at[5] != 0 {
                        for (i, part) in m.at[..6].windows(2).enumerate() {
                            s[SP_D_PIPE + i] += part[1].saturating_sub(part[0]) * u64::from(w);
                        }
                    }
                    s[SP_DISP] += d * u64::from(w);
                    s[SP_DISP_N] += 1;
                }
                Sampling::Cpu => self.on_cpu_sample(|s| s.dispatch_as(|rec| rec.dispatch(x, y, z))),
            }
            if let Some(v) = verify {
                self.verify_dispatch_fastpath(v);
            }
            return;
        }
        let t = std::time::Instant::now();
        self.dispatch_as(|rec| rec.dispatch(x, y, z));
        if let Some(v) = verify {
            self.verify_dispatch_fastpath(v);
        }
        self.pend.ns += t.elapsed().as_nanos() as u64 * u64::from(every);
    }

    /// Whether this draw or dispatch is timed ([`rec_time_every`]): the
    /// weight of its time, or 0.
    #[inline]
    pub(super) fn time_this(&mut self) -> u32 {
        let every = rec_time_every();
        self.time_tick += 1;
        if self.time_tick >= every {
            self.time_tick = 0;
            every
        } else {
            0
        }
    }

    /// H23: whether a call [`Self::time_this`] did not time is one of the
    /// split's samples (`Split`, of that weight: halfway between two timed
    /// calls), or the on-processor sample (a quarter of the way, one cycle
    /// in 8). Never the timed call, so neither sample's own reads reach
    /// `REC_CPU_NS`.
    #[inline]
    pub(super) fn split_this(&mut self) -> Sampling {
        let every = rec_time_every();
        if every < 8 {
            return Sampling::None;
        }
        if self.time_tick == every / 2 {
            return Sampling::Split(every);
        }
        if self.time_tick == every / 4 {
            self.cpu_n = self.cpu_n.wrapping_add(1);
            if self.cpu_n % 8 == 0 {
                return Sampling::Cpu;
            }
        }
        Sampling::None
    }

    /// H23: `call` with the thread's cycles and the time-stamp ticks it
    /// took added to the on-processor sums. The cycles of one query (taken
    /// twice in a row first) are taken off: a query's own system call is
    /// partly counted on either side.
    pub(super) fn on_cpu_sample(&mut self, call: impl FnOnce(&mut Self)) {
        let c0 = thread_cycles();
        let c1 = thread_cycles();
        let t0 = tsc();
        call(self);
        let t1 = tsc();
        let c2 = thread_cycles();
        let own = c1.saturating_sub(c0);
        let s = &mut self.pend.split;
        s[SP_CPU_CYC] += c2.saturating_sub(c1).saturating_sub(own);
        s[SP_CPU_TSC] += t1.saturating_sub(t0);
        s[SP_CPU_N] += 1;
    }

    /// Adds [`Side::pend`] to the shared counters.
    pub(super) fn flush_counts(&mut self) {
        let p = std::mem::take(&mut self.pend);
        if p.draws != 0 {
            count(C::Draws, p.draws);
        }
        if p.dispatches != 0 {
            count(C::Dispatches, p.dispatches);
        }
        if p.ns != 0 {
            REC_CPU_NS[2].fetch_add(p.ns, Relaxed);
        }
        if p.binds != 0 {
            count(C::StageBinds, p.binds);
        }
        if p.planned != 0 {
            W28A_PLAN_BINDS.fetch_add(p.planned, Relaxed);
        }
        if p.kept != 0 {
            count(C::StageKept, p.kept);
        }
        for (&c, n) in ARG_C.iter().zip(self.arg_counts.take()) {
            if n != 0 {
                count(c, u64::from(n));
            }
        }
        for (c, &n) in QUAD_C.iter().zip(&p.quads) {
            if n != 0 {
                count(*c, n);
            }
        }
        // H23: the split's sums, once a recording.
        for (c, &n) in REC_SPLIT.iter().zip(&p.split) {
            if n != 0 {
                c.fetch_add(n, Relaxed);
            }
        }
        draw_fastpath::flush_pend(&p.draw_fp);
        split_log_maybe();
    }

    /// A dispatch whose last call is `record`, made once the pipeline and the
    /// arguments are bound (P7: an indirect one).
    pub(super) fn dispatch_as(&mut self, record: impl FnOnce(&mut Recorder)) {
        // Wave 17A: pending structure builds go in first; the twins' copies
        // back are looked at below (a dispatch writing the same twins keeps
        // them).
        self.flush_rt();
        let Side {
            b,
            snap,
            phase,
            roots,
            pipeline,
            heaps,
            heap_ranges,
            failed,
            holds,
            alias,
            back,
            heaps_gen,
            memo,
            memo_dirty,
            pend,
            arg_counts,
            opt,
            w28a,
            cmp_pipes,
            scratch_twin,
            w17a,
            twin_pending,
            twin_fresh,
            split_marks,
            words,
            bind_memo,
            tagged,
            rec_opt,
            dispatch_facts,
            computes,
            pipe_tls,
            pipe_tls_epoch,
            view_cache_on,
            view_cache,
            home_cache,
            root_homes,
            rr_keep,
            dispatch_fp,
            compute_table_gen,
            last_twin_key,
            ..
        } = self;
        let w17a = *w17a;
        let w28a = *w28a;
        let b = *b;
        let opt = *opt;
        let Phase::Open(rec) = phase else {
            skip(Skip::Failed, "dispatch on a list that is not recording");
            return;
        };
        if failed.is_some() {
            skip(Skip::Failed, "dispatch after a failure");
            return;
        }
        let this = *pipeline as This;
        let slow = dispatch_slow_flags();
        // The pipeline itself is not looked at where its facts say enough. (They read
        // the environment's part as `plan` does below; one with its calls named wants
        // its shader at each.)
        let quick =
            *dispatch_facts && !*tagged && stage_plan_on() && (slow & DISP_SLOW_LATE_TABLES == 0);
        let has_known = if quick {
            if computes.look_cached(*pipeline) {
                true
            } else if *pipe_tls
                && let Some((df, vk_pipe)) = pipe_tls::get_cmp(pipe_tls_epoch, *pipeline)
            {
                computes.insert_drawn(*pipeline, df, 0, false, vk_pipe);
                pend.split[SP_PIPE_CACHE] += 1;
                true
            } else {
                computes.look(*pipeline)
            }
        } else {
            false
        };
        let known_pair: Option<(DispatchFacts, Pipeline)> = if has_known {
            let Some(&f) = computes.last() else {
                return;
            };
            let p = if let Some(&p) = computes.drawn(*pipeline, 0, false) {
                p
            } else {
                let Some(p) = pipe_of(b, f.ticket, failed) else {
                    return;
                };
                computes.drew(*pipeline, 0, false, p);
                if *pipe_tls {
                    pipe_tls::put_cmp(*pipe_tls_epoch, *pipeline, f, p);
                }
                p
            };
            Some((f, p))
        } else {
            None
        };
        let (pipe, at): (Pipeline, usize) = if let Some((f, p)) = known_pair {
            (p, usize::from(f.shader))
        } else {
            // Main 12-03 (runs 1205-1211: copy-backs put bounding-box patterns
            // over the title's pointers): the structure builder's stages store
            // through root views with no size, computed from structures nothing
            // built, onto the title's neighbouring objects. D3D12 drops them
            // unless `VICTORY_BVH_BUILDER=1` (D3D12 run 98); so does vk.
            if crate::pipeline::is_builder(this) {
                skip(
                    Skip::Builder,
                    "a stage of the ray-tracing structure builder, which is off",
                );
                return;
            }
            let Some(vk) = crate::pipeline::vk_of(this) else {
                skip(Skip::NoPipeline, "dispatch");
                return;
            };
            let Some(ticket) = vk.compute_ticket() else {
                let why = if vk.refused().is_some() {
                    Skip::Refused
                } else {
                    Skip::WrongKind
                };
                skip(
                    why,
                    vk.refused()
                        .unwrap_or("a dispatch with a graphics pipeline"),
                );
                return;
            };
            let shaders = crate::pipeline::shaders_of(this);
            let (Some(_), Some(at)) = (vk.compute_root(), compute_shader(shaders)) else {
                skip(Skip::NoPipeline, "a compute pipeline without its shader");
                return;
            };
            // Wave 12B: the pipeline this recording resolved for it already.
            let cached = if opt {
                cmp_pipes.get(pipe_slot(*pipeline), pipeline)
            } else {
                None
            };
            let p = match cached {
                Some(p) => p,
                None => {
                    // Before the wait: a pipeline that does not come is needed most.
                    vk.note_dispatch(&shaders[at]);
                    let Some(p) = pipe_of(b, ticket, failed) else {
                        return;
                    };
                    if opt {
                        cmp_pipes.put(pipe_slot(*pipeline), *pipeline, p);
                    }
                    p
                }
            };
            (p, at)
        };
        let known = known_pair.as_ref().map(|(f, _)| f);
        let shader = || &crate::pipeline::shaders_of(this)[at];
        let uavs = match known {
            Some(f) => TableUavs::Known(f),
            None => TableUavs::Of(std::slice::from_ref(shader()), opt),
        };
        split_marks.mark(1);
        // Main 12-04: depth textures written through UAVs go through their
        // colour twins (`vk_tex::twin`); the copies (and the D24 conversion
        // program) come before the title's state is bound.
        let twin_memo_key = (*pipeline, *heaps_gen, *compute_table_gen);
        let use_twins_memo = opt && twins_memo_on();
        let (mut twins, mut pooled) = if opt {
            // Wave 12B / I1b: reuse the side's lists; skip the scan when
            // `(pipeline, heaps_gen, compute_table_gen)` is unchanged.
            let mut uses = std::mem::take(scratch_twin);
            if !(use_twins_memo && twin_memo_hit(*last_twin_key, twin_memo_key)) {
                twin_uses_into(&roots[1], uavs, back, &mut uses);
                *last_twin_key = use_twins_memo.then_some(twin_memo_key);
            }
            uses
        } else {
            *last_twin_key = None;
            twin_uses(&roots[1], std::slice::from_ref(shader()), back)
        };
        // Main 12-07: pooled images it writes take their tiles (a handover
        // inside the list is discarded here, ahead of the dispatch).
        // Wave 17A: copies back this dispatch may not run ahead of go in
        // before its alias handovers and its copies in.
        if w17a && !twin_pending.is_empty() {
            twins_settle(b, rec, &twins, twin_pending, &roots[1], shader());
        }
        for p in &pooled {
            alias_use(alias, rec, p, crate::vk_alias_own::kind::UAV);
        }
        if w17a {
            twins_before_w17(b, rec, &twins, twin_pending, twin_fresh);
        } else {
            twins_before(b, rec, &twins);
        }
        let mist_step = match known {
            Some(f) => f.mist,
            None => mist::step_of(&shader().hash),
        };
        if mist_step != mist::MIST_NONE
            && mist::mode() != 0
            && mist::before(b, rec, &roots[1], heaps, alias, holds, rr_keep, mist_step)
        {
            memo[1] = BindMemo::default();
        }
        split_marks.mark(2);
        // T2.7: the last complete bind of this pipeline under these heaps
        // gave the recorder what this one would, unless a root it reads was
        // set since (`BindMemo`; per-call tags want every bind).
        let memo_on = *bind_memo && !*tagged;
        *memo_dirty |= 2;
        let memo = &mut memo[1];
        let partial = memo.start(memo_on, *pipeline, *heaps_gen, 1);
        let mut masks = memo.stages();
        if memo.keeps(partial, 0) && memo.still_unknown(0) {
            pend.kept += 1;
        } else {
            let mut args = Args {
                b,
                roots: &roots[1],
                heaps,
                heap_ranges: *heap_ranges,
                bind: Bind::Compute,
                missed: Default::default(),
                unknown: Default::default(),
                words,
                view_cache: view_cache_on.then_some(&mut *view_cache),
                home_cache: root_homes.then_some(&mut *home_cache),
                tagged: *tagged,
                opt,
                w28a,
                planned: Default::default(),
                counts: &*arg_counts,
            };
            // A stage with a plan is bound by it, unless its calls are named.
            let plan = if let Some(f) = known {
                Some(f.plan)
            } else if opt
                && w28a
                && !*tagged
                && stage_plan_on()
                && (slow & DISP_SLOW_LATE_TABLES == 0)
            {
                let plan = shader().vk_facts().and_then(|f| f.plan);
                debug_assert!(plan.is_none_or(|p| {
                    let root = crate::pipeline::vk_of(this).and_then(|v| v.compute_root());
                    root.is_some_and(|r| p.is_of(r))
                }));
                plan
            } else {
                None
            };
            let stage = Stage::Compute;
            let kept = plan
                .filter(|p| *rec_opt && memo_on && memo.stage_keeps_plan(stage, p, *heaps_gen))
                .and_then(|_| memo.still_unknown_at(stage));
            if let (Some(plan), Some(unknown)) = (plan, kept) {
                // As a draw's stage: another program with this plan bound it.
                pend.split[SP_KEPT_X] += 1;
                memo.unknown_views(0, None, unknown);
                masks[0] = Some(plan.roots);
            } else if let Some(plan) = plan {
                args.bind_plan(snap, rec, stage, plan, || shader().hash.as_str());
                pend.binds += 1;
                pend.planned += args.planned.get();
                let kept = !args.missed.get();
                memo.unknown_views(0, Some(stage), args.unknown.get());
                memo.stage_done_plan(stage, plan, *heaps_gen, kept);
                masks[0] = kept.then_some(plan.roots);
            } else {
                memo.stage_forget(stage);
                let (shader, Some(root)) = (
                    shader(),
                    crate::pipeline::vk_of(this).and_then(|v| v.compute_root()),
                ) else {
                    skip(Skip::NoPipeline, "a compute pipeline that is gone");
                    return;
                };
                if let Err(why) = args.bind_stage(snap, rec, stage, shader, root) {
                    skip_shaders(why, "dispatch", &[shader.hash.as_str()]);
                    return;
                }
                pend.binds += 1;
                pend.planned += args.planned.get();
                memo.unknown_views(0, None, args.unknown.get());
                masks[0] = if args.missed.get() {
                    None
                } else {
                    shader_stage_roots(shader, opt)
                };
            }
        }
        split_marks.mark(3);
        // (`tagged` is on wherever breadcrumbs are.)
        if *tagged {
            keep_call(
                rec,
                "dispatch",
                std::slice::from_ref(shader()),
                &roots[1],
                heaps,
            );
        }
        rec.set_pipeline(&pipe);
        // `VICTORY_VK_FENCE_PROGRAMS` (diagnostic, main 12-12): a full
        // barrier before and after each dispatch of these programs.
        if slow & DISP_SLOW_CHAIN_TRACE != 0 {
            let h = shader().hash.to_string();
            // `VICTORY_CAPTURE_FRAMES` frames too (main 12-13), not only a
            // capture burst's.
            if victory_vk::list::chain_trace::named(&h)
                && (crate::capture::in_burst(crate::frame::current())
                    || crate::capture::wanted(crate::frame::current()))
            {
                victory_vk::list::chain_trace::hit(&format!(
                    "frame {} dispatch of {h}",
                    crate::frame::current()
                ));
            } else {
                victory_vk::list::chain_trace::note(|| format!("call {h}"));
            }
        }
        let (fence_before, fence_after) = if slow & DISP_SLOW_FENCED == 0 {
            (false, false)
        } else {
            fenced_program(&shader().hash)
        };
        if fence_before {
            rec.full_barrier();
        } else if exposure_sums_barrier(match known {
            Some(f) => f.exposure_sums,
            None => is_exposure_sums(&shader().hash),
        }) {
            // ComputeSceneHistogramDepthWeightedCS (214cae4f6e1ef745) sums
            // into the exposure histogram cleared immediately beforehand by
            // d511f57ab09c0a90 with no compute UAV -> UAV barrier between
            // them (adapted from sanzaru-js/Bedrock `barriers.rs`
            // `Wait::ExposureSums`, GPL-3.0-or-later).
            use vk::AccessFlags2 as A;
            use vk::PipelineStageFlags2 as S;
            rec.own_barrier(
                S::COMPUTE_SHADER,
                A::SHADER_STORAGE_WRITE,
                S::COMPUTE_SHADER,
                A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE,
            );
        }
        record(rec);
        if fence_after {
            rec.full_barrier();
        } else if temporal_resolve_barrier(match known {
            Some(f) => f.temporal,
            None => is_temporal_resolve(&shader().hash),
        }) {
            // Its UAV stores ordered before any later shader's reads of the
            // packed history through typed views (RTX 50 history flicker;
            // from dagorhir-larpiest/dagorhir 03af73832, GPL-3.0).
            use vk::AccessFlags2 as A;
            use vk::PipelineStageFlags2 as S;
            rec.own_barrier(
                S::COMPUTE_SHADER,
                A::SHADER_STORAGE_WRITE,
                S::ALL_COMMANDS,
                A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ | A::SHADER_READ,
            );
        }
        split_marks.mark(4);
        if w17a {
            twins_after_w17(b, rec, &twins, twin_pending, twin_fresh);
        } else {
            twins_after(b, rec, &twins);
        }
        let arm_twins_empty = twins.is_empty() && pooled.is_empty();
        if opt {
            if !use_twins_memo {
                // Wave 12B: emptied (no texture held past its call), room kept.
                twins.clear();
                pooled.clear();
            }
            *scratch_twin = (twins, pooled);
        }
        if slow & DISP_SLOW_AMBIENT != 0 {
            ambient_after(rec, &roots[1], shader());
        }
        // `VICTORY_VK_HOIST_RANGES`: a dispatch no longer makes later indirect
        // clamps inline by itself; only one whose writes were not all
        // declared (a table UAV that did not resolve or was too large to
        // claim) does.
        // T2.7: claims last the whole recording, so a partial bind whose
        // table UAV roots did not change would make the same ones again:
        // left out. Only after a complete claim (one that missed a view may
        // find it later).
        let uavs = if memo.keeps_uavs(partial) {
            memo.uavs()
        } else if match known {
            Some(f) => claim_known_uavs(rec, &roots[1], f, || &shader().hash),
            None => claim_table_uavs_opt(rec, &roots[1], std::slice::from_ref(shader()), opt),
        } {
            if let Some(f) = known {
                Some(f.uav_roots)
            } else if opt {
                facts_uav_roots(std::slice::from_ref(shader()))
            } else {
                uav_table_roots(std::slice::from_ref(shader()))
            }
        } else {
            rec.note_unknown_writer();
            None
        };
        memo.done(*pipeline, *heaps_gen, masks, uavs);
        if slow & (DISP_SLOW_DIAG | DISP_SLOW_CAPTURE) != 0 {
            if slow & DISP_SLOW_DIAG != 0 {
                if flip::uav_targets_on() {
                    note_uav_targets(&roots[1], shader());
                }
                if !readers_of().is_empty() {
                    note_readers(&roots[1], shader(), "dispatch");
                }
                if !describe_programs().is_empty() {
                    describe_call(&roots[1], shader(), "dispatch");
                }
                if kind_check_on() {
                    kind_check(&roots[1], shader());
                }
                if watched_shader(&shader().hash) {
                    keep_watched(
                        "dispatch",
                        std::slice::from_ref(shader()),
                        &roots[1],
                        heaps,
                        "",
                        None,
                        rec.seq(),
                        Vec::new(),
                    );
                }
            }
            if slow & DISP_SLOW_CAPTURE != 0 && flip::dispatch_log_wanted() {
                say_tables(
                    "dispatch",
                    &[],
                    std::slice::from_ref(shader()),
                    &roots[1],
                    heaps,
                );
            }
        }
        split_marks.mark(5);
        // Wave C (DLSS RR): the reflections' resolve gives the camera and
        // the hit distances.
        let rr = crate::streamline::rr_armed();
        let fg = crate::streamline::fg::taking();
        let reflections = (rr || fg)
            && match known {
                Some(f) => f.reflections,
                None => is_reflections(&shader().hash),
            };
        // Wave I-A (I1a): arm `dispatch_fp` after a clean known compute dispatch.
        if dispatch_fastpath::mode() != dispatch_fastpath::Mode::Off
            && !*tagged
            && failed.is_none()
            && slow == 0
            && arm_twins_empty
            && mist_step == mist::MIST_NONE
            && !reflections
            && let Some(f) = known
        {
            dispatch_fp.arm(rec, f.plan);
        } else {
            dispatch_fp.invalidate();
        }
        if reflections {
            if rr {
                self.rr_on_reflections();
            } else {
                // Frame generation alone: the camera only.
                self.fg_on_reflections();
            }
        }
    }
}

/// Whether none of the diagnostics that look at every dispatch after it is on.
/// (Each is of the environment.)
fn quiet_dispatch() -> bool {
    static QUIET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *QUIET.get_or_init(|| {
        !flip::uav_targets_on()
            && readers_of().is_empty()
            && describe_programs().is_empty()
            && !kind_check_on()
            && watch().is_empty()
    })
}

/// After a dispatch: D3D12's stand-in indirect light (`VICTORY_AMBIENT`,
/// `ambient.rs`) on vk (main 12-03, user: D3D12 run 1195 had it at 0.6 and
/// vk not, so whatever the sun misses was black). After the program that
/// resolves the probes' light, its output (an R9G9B9E5 image as R32_UINT) is
/// filled with the constant. The `floor:` mode is not on vk (said once).
fn ambient_after(rec: &mut Recorder, roots: &[Root], shader: &Shader) {
    let Some(mode) = crate::ambient::mode() else {
        return;
    };
    if !shader.resolves_light() {
        return;
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    let say = |why: &'static str| {
        SAID.call_once(|| tracing::warn!(program = %shader.hash, why, "vk: no ambient light"));
    };
    if mode.floor {
        say("the floor mode is D3D12's only");
        return;
    }
    let Some(t) = shader.translated() else {
        return;
    };
    let (slot, offset) = crate::ambient::LIGHT;
    let view = t
        .used
        .iter()
        .find(|u| {
            u.kind == victory_shader::ResourceType::Uav
                && u.root == RootType::Table
                && (u.slot, u.table_offset_dwords) == (slot, offset)
        })
        .and_then(|u| match roots.get(usize::from(u.slot)) {
            Some(Root::Table(table)) => {
                crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4)
            }
            _ => None,
        });
    let Some(view @ crate::descriptor::View::Unordered(..)) = view else {
        say("the resolve's tables are not as expected");
        return;
    };
    let Some(tex) = crate::vkdesc::texture_of(&view) else {
        say("its output image is not made");
        return;
    };
    let image = tex.texture();
    if image.format != vk::Format::R32_UINT {
        say("its output is another kind of image");
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::info!(
            level = mode.level,
            program = %shader.hash,
            "vk: ambient light (VICTORY_AMBIENT): the probes' indirect diffuse light is a constant"
        )
    });
    rec.fill_storage_u32(image.image, crate::ambient::packed(mode.level));
    AMBIENT_FILLS.fetch_add(1, Relaxed);
}

/// Ambient fills recorded (diagnostics).
pub(crate) static AMBIENT_FILLS: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
mod wave_i_a_tests {
    use super::twin_memo_hit;

    #[test]
    fn twin_memo_key_matches_only_exact_tuple() {
        let key = (0x1000, 3, 7);
        assert!(twin_memo_hit(Some(key), key));
        assert!(!twin_memo_hit(None, key));
        assert!(!twin_memo_hit(Some((0x2000, 3, 7)), key));
        assert!(!twin_memo_hit(Some((0x1000, 4, 7)), key));
        assert!(!twin_memo_hit(Some((0x1000, 3, 8)), key));
    }
}
