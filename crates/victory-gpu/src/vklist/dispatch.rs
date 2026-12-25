//! Dispatches: pipeline, binds, the claims of what the program writes, and the
//! copies between depth textures and their twins around it.

use super::*;

impl Side {
    /// `Dispatch` / `DispatchX`.
    pub(crate) fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.pend.dispatches += 1;
        let every = self.time_this();
        if every == 0 {
            match self.split_this() {
                Sampling::None => self.dispatch_as(|rec| rec.dispatch(x, y, z)),
                Sampling::Split(w) => {
                    let t0 = tsc();
                    self.dispatch_as(|rec| rec.dispatch(x, y, z));
                    let d = tsc().saturating_sub(t0);
                    let s = &mut self.pend.split;
                    s[SP_DISP] += d * u64::from(w);
                    s[SP_DISP_N] += 1;
                }
                Sampling::Cpu => self.on_cpu_sample(|s| s.dispatch_as(|rec| rec.dispatch(x, y, z))),
            }
            return;
        }
        let t = std::time::Instant::now();
        self.dispatch_as(|rec| rec.dispatch(x, y, z));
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
        if p.kept != 0 {
            count(C::StageKept, p.kept);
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
            failed,
            alias,
            back,
            heaps_gen,
            memo,
            pend,
            opt,
            w28a,
            cmp_pipes,
            scratch_twin,
            w17a,
            twin_pending,
            twin_fresh,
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
        let (Some(root), Some(shader)) = (
            vk.compute_root(),
            crate::pipeline::shaders_of(this)
                .iter()
                .find(|s| s.stage == "compute"),
        ) else {
            skip(Skip::NoPipeline, "a compute pipeline without its shader");
            return;
        };
        // Wave 12B: the pipeline this recording resolved for it already.
        let cached = if opt {
            cmp_pipes.get(pipe_slot(*pipeline), pipeline)
        } else {
            None
        };
        let pipe = match cached {
            Some(p) => p,
            None => {
                // Before the wait: a pipeline that does not come is needed most.
                vk.note_dispatch(shader);
                match wait_ticket(&b.compile, ticket, false) {
                    Ok(p) => {
                        if opt {
                            cmp_pipes.put(pipe_slot(*pipeline), *pipeline, p);
                        }
                        p
                    }
                    Err(Wait::Failed(why)) => {
                        skip(Skip::Refused, &why);
                        return;
                    }
                    Err(Wait::Busy) => {
                        skip(Skip::NotReady, "its pipeline is still being made");
                        return;
                    }
                    Err(Wait::TimedOut(why)) => {
                        if timeout_fails() {
                            tracing::error!(%why, "vk: a recording fails");
                            *failed = Some(why);
                            skip(Skip::Failed, "a pipeline did not come");
                        } else {
                            timed_out(&why);
                        }
                        return;
                    }
                }
            }
        };
        // Main 12-04: depth textures written through UAVs go through their
        // colour twins (`vk_tex::twin`); the copies (and the D24 conversion
        // program) come before the title's state is bound.
        let (mut twins, mut pooled) = if opt {
            // Wave 12B: into the side's lists (no allocation a dispatch).
            let mut uses = std::mem::take(scratch_twin);
            twin_uses_into(
                &roots[1],
                std::slice::from_ref(shader),
                back,
                &mut uses,
                true,
            );
            uses
        } else {
            twin_uses(&roots[1], std::slice::from_ref(shader), back)
        };
        // Main 12-07: pooled images it writes take their tiles (a handover
        // inside the list is discarded here, ahead of the dispatch).
        // Wave 17A: copies back this dispatch may not run ahead of go in
        // before its alias handovers and its copies in.
        if w17a {
            twins_settle(b, rec, &twins, twin_pending, &roots[1], shader);
        }
        for p in &pooled {
            alias_use(alias, rec, p, crate::vk_alias_own::kind::UAV);
        }
        if w17a {
            twins_before_w17(b, rec, &twins, twin_pending, twin_fresh);
        } else {
            twins_before(b, rec, &twins);
        }
        // T2.7: the last complete bind of this pipeline under these heaps
        // gave the recorder what this one would, unless a root it reads was
        // set since (`BindMemo`; per-call tags want every bind).
        let memo_on = bind_memo_on() && !rec.crumbs_on() && !victory_vk::list::card_time::on();
        let memo = &mut memo[1];
        let partial = memo.start(memo_on, *pipeline, *heaps_gen, 1);
        let mut masks = memo.stages();
        if memo.keeps(partial, 0) {
            pend.kept += 1;
        } else {
            let args = Args {
                b,
                roots: &roots[1],
                heaps,
                bind: Bind::Compute,
                missed: Default::default(),
                opt,
                w28a,
            };
            if let Err(why) = args.bind_stage(snap, rec, Stage::Compute, shader, root) {
                skip_shaders(why, "dispatch", &[shader.hash.as_str()]);
                return;
            }
            pend.binds += 1;
            masks[0] = if args.missed.get() {
                None
            } else {
                shader_stage_roots(shader, opt)
            };
        }
        keep_call(
            rec,
            "dispatch",
            std::slice::from_ref(shader),
            &roots[1],
            heaps,
        );
        rec.set_pipeline(&pipe);
        // `VICTORY_VK_FENCE_PROGRAMS` (diagnostic, main 12-12): a full
        // barrier before and after each dispatch of these programs.
        if victory_vk::list::chain_trace::on() {
            let h = shader.hash.to_string();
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
        let (fence_before, fence_after) = if fenced_programs().is_empty() {
            (false, false)
        } else {
            fenced_program(&shader.hash.to_string())
        };
        if fence_before {
            rec.full_barrier();
        }
        record(rec);
        if fence_after {
            rec.full_barrier();
        } else if temporal_resolve_barrier(&shader.hash) {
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
        if w17a {
            twins_after_w17(b, rec, &twins, twin_pending, twin_fresh);
        } else {
            twins_after(b, rec, &twins);
        }
        if opt {
            // Wave 12B: emptied (no texture held past its call), room kept.
            twins.clear();
            pooled.clear();
            *scratch_twin = (twins, pooled);
        }
        ambient_after(rec, &roots[1], shader);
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
        } else if claim_table_uavs_opt(rec, &roots[1], std::slice::from_ref(shader), opt) {
            if opt {
                facts_uav_roots(std::slice::from_ref(shader))
            } else {
                uav_table_roots(std::slice::from_ref(shader))
            }
        } else {
            rec.note_unknown_writer();
            None
        };
        memo.done(*pipeline, *heaps_gen, masks, uavs);
        if flip::uav_targets_on() {
            note_uav_targets(&roots[1], shader);
        }
        if !readers_of().is_empty() {
            note_readers(&roots[1], shader, "dispatch");
        }
        if !describe_programs().is_empty() {
            describe_call(&roots[1], shader, "dispatch");
        }
        if kind_check_on() {
            kind_check(&roots[1], shader);
        }
        if watched_shader(&shader.hash) {
            keep_watched(
                "dispatch",
                std::slice::from_ref(shader),
                &roots[1],
                heaps,
                "",
                None,
                rec.seq(),
                Vec::new(),
            );
        }
        if flip::dispatch_log_wanted() {
            say_tables(
                "dispatch",
                &[],
                std::slice::from_ref(shader),
                &roots[1],
                heaps,
            );
        }
        // Wave C (DLSS RR): the reflections' resolve gives the camera and
        // the hit distances.
        let rr = crate::streamline::rr_armed();
        let fg = crate::streamline::fg::taking();
        let reflections = (rr || fg) && shader.hash.starts_with(crate::streamline::rr::REFLECTIONS);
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
