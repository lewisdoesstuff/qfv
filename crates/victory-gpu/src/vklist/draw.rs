//! Draws: pipeline for the bound formats, stages, vertex and index buffers,
//! targets, then the draw itself.

use super::*;

mod facts;

pub(crate) use facts::KeptFacts;
pub(super) use facts::{DrawKept, FactsCache, draw_facts_on};
#[cfg(test)]
pub(super) use facts::{KEPT, kept_is_found};

/// Slow-path diagnostic/capture bits for `Side::draw_timed`, cached once.
const DRAW_SLOW_DIAG: u8 = 1 << 0;
const DRAW_SLOW_CAPTURE: u8 = 1 << 1;

#[inline]
fn draw_slow_flags() -> u8 {
    static FLAGS: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *FLAGS.get_or_init(|| {
        let mut f = 0u8;
        if !facts::quiet() {
            f |= DRAW_SLOW_DIAG;
        }
        if crate::capture::any() {
            f |= DRAW_SLOW_CAPTURE;
        }
        f
    })
}

impl Side {
    /// `DrawInstanced`, `DrawIndexedInstanced`, `DispatchMesh`: the
    /// pipeline of the bound targets' formats (a ticket of the compile pool,
    /// waited for), each stage's user data and root views, the vertex and
    /// index buffers the draw reads, then the draw.
    pub(crate) fn draw(&mut self, draw: Draw) {
        let (done, verify_edits) = self.try_draw_fastpath(draw);
        if done {
            return;
        }
        // (With the facts of the pipeline at hand it is asked there.)
        if !self.draw_facts {
            mirror_cbv::check(self.pipeline as This, &self.roots[0], &self.heaps);
        }
        if crate::streamline::rr_armed() {
            self.rr_on_draw();
        }
        // DLSS Frame Generation: the HUD-less and UI copies before the
        // title's interface composite, or the HDR10 two-pass hook (one atomic
        // load when off).
        let fg_pass = if crate::streamline::fg::taking() {
            self.fg_pass(&draw)
        } else {
            None
        };
        let fg_plain = match (&fg_pass, &draw) {
            (
                Some(fg::FgPass::HdrOutput),
                Draw::Plain {
                    vertices,
                    instances,
                    first,
                    first_instance,
                },
            ) => Some((*vertices, *instances, *first, *first_instance)),
            _ => None,
        };
        match fg_pass {
            Some(fg::FgPass::SdrComposite) => self.fg_on_composite(),
            Some(fg::FgPass::HdrUiComposite) => self.fg_on_hdr_ui_composite(),
            _ => {}
        }
        if self.targets.e5.is_empty() || self.targets.bad {
            self.draw_counted(draw);
            if let Some((ref view_edits, n_views, ref edits, n)) = verify_edits {
                self.verify_draw_fastpath(&view_edits[..n_views], &edits[..n]);
            }
            if let Some((v, i, f, fi)) = fg_plain {
                self.fg_after_hdr_output(v, i, f, fi);
            }
            return;
        }
        // R9G9B9E5 targets (`e5_targets`): their contents into the
        // stand-ins, the draw, the stand-ins packed back.
        // Taken for the draw, which does not look at them, and put back.
        let bound = std::mem::take(&mut self.targets.e5);
        let b: &'static Backend = self.b;
        let dev = &b.dev;
        self.flush_deferred_keep_held();
        if let Some(rec) = self.recorder() {
            rec.external_foreign(|cb| e5_targets::record_before(dev, cb, &bound));
            self.draw_counted(draw);
            if let Some(rec) = self.recorder() {
                rec.external_foreign(|cb| e5_targets::record_after(dev, cb, &bound));
            }
            e5_targets::note_draw(bound[0].s.extent);
        } else {
            self.draw_counted(draw);
        }
        self.targets.e5 = bound;
    }

    /// [`Side::draw`] but the R9G9B9E5 stand-ins' work.
    fn draw_counted(&mut self, draw: Draw) {
        self.pend.draws += 1;
        let every = self.time_this();
        if every == 0 {
            match self.split_this() {
                Sampling::None => self.draw_timed(draw),
                Sampling::Split(w) => {
                    // H23: the split's sample (its parts' marks, `SplitMarks`).
                    self.split_marks = SplitMarks {
                        on: true,
                        at: [0; 7],
                    };
                    self.draw_timed(draw);
                    let m = std::mem::take(&mut self.split_marks);
                    // Only a draw that reached its end (not skipped) counts.
                    if m.at[6] != 0 {
                        let w = u64::from(w);
                        let s = &mut self.pend.split;
                        for (i, part) in m.at.windows(2).enumerate() {
                            s[SP_PIPE + i] += part[1].saturating_sub(part[0]) * w;
                        }
                        s[SP_DRAW] += m.at[6].saturating_sub(m.at[0]) * w;
                        s[SP_DRAW_N] += 1;
                    }
                }
                Sampling::Cpu => self.on_cpu_sample(|s| s.draw_timed(draw)),
            }
            return;
        }
        let t = std::time::Instant::now();
        self.draw_timed(draw);
        self.pend.ns += t.elapsed().as_nanos() as u64 * u64::from(every);
    }

    /// [`Side::draw`] but its counts.
    fn draw_timed(&mut self, draw: Draw) {
        self.split_marks.mark(0);
        self.res_draws = self.res_draws.wrapping_add(1);
        // Wave 17A: a draw may read or write anything deferred. A held depth
        // clear stays held unless the draw renders into its texture.
        if self.held_clear_outlives_draw() {
            self.flush_deferred_keep_held();
        } else {
            self.flush_deferred();
        }
        let Side {
            b,
            snap,
            phase,
            roots,
            pipeline,
            heaps,
            heap_ranges,
            failed,
            quad_mask,
            topology,
            index,
            vertex,
            targets,
            last_gfx_pipe,
            roots_gen,
            heaps_gen,
            vb_gen,
            ib_gen,
            last_gfx_bind,
            last_bake,
            last_vb_bound,
            last_ib_bound,
            alias,
            alias_draw_uavs,
            alias_bound,
            alias_bound_gen,
            back,
            back_bound,
            memo,
            memo_dirty,
            last_used,
            pend,
            arg_counts,
            opt,
            w28a,
            gfx_pipes,
            fade_pipes,
            targets_gen,
            target_ids,
            targets_seen,
            last_gfx_fast,
            stage_shaders,
            bake_pipe,
            rec_opt,
            split_marks,
            words,
            draw_facts,
            facts,
            pipe_tls,
            pipe_tls_epoch,
            view_cache_on,
            view_cache,
            home_cache,
            root_homes,
            bind_memo,
            tagged,
            ..
        } = self;
        let b = *b;
        let opt = *opt;
        let w28a = *w28a;
        let rec_opt = *rec_opt;
        let Phase::Open(rec) = phase else {
            skip(Skip::Failed, "draw on a list that is not recording");
            return;
        };
        if failed.is_some() {
            skip(Skip::Failed, "draw after a failure");
            return;
        }
        if targets.bad {
            skip(Skip::UnrenderableTarget, "a draw into a bound target");
            return;
        }
        // r1z3 (runs 1156, 1157: four draws at the scene load have pipelines
        // with no render target and no depth format: they only write UAVs):
        // such a draw runs in a pass with no attachments (the recorder's
        // render area is then the card's largest framebuffer). A draw with
        // none bound whose pipeline wants some is still skipped (r1z2: with
        // its shaders and the pipeline's wants).
        if targets.colors.is_empty() && targets.depth.is_none() {
            let this = *pipeline as This;
            let wanted = crate::pipeline::vk_of(this)
                .and_then(|v| v.state().map(|s| (s.target_count, s.depth_format)));
            if wanted != Some((0, 0)) {
                let shaders = crate::pipeline::shaders_of(this);
                let hashes: Vec<&str> = shaders.iter().map(|s| s.hash.as_str()).collect();
                skip_shaders(
                    Skip::NoTargets,
                    &format!(
                        "a draw with no target; the pipeline's (targets, depth format): {wanted:?}"
                    ),
                    &hashes,
                );
                return;
            }
            count(C::NoAttachmentDraws, 1);
        }
        // The pipeline itself is not looked at where its facts say enough: it, its
        // stages and its shaders lie in lines that the caches seldom hold.
        let this = *pipeline as This;
        let ia_rects = !draw.is_mesh() && *topology == RECTANGLES;
        let targets_key = target_ids
            .then(|| targets_seen.get(*targets_gen as usize).copied())
            .flatten();
        let mut from_tls = false;
        let known = if *draw_facts {
            if facts.look_cached(*pipeline) {
                facts.last().map(|k| k.facts())
            } else if *pipe_tls
                && let Some(tkey) = targets_key
                && let Some((kept, vk_pipe)) =
                    pipe_tls::get_gfx(pipe_tls_epoch, *pipeline, &tkey, ia_rects)
            {
                facts.insert_drawn(*pipeline, kept, *targets_gen, ia_rects, vk_pipe);
                from_tls = true;
                Some(kept.facts())
            } else {
                facts.get(*pipeline)
            }
        } else {
            None
        };
        // (One with facts is a vk pipeline.)
        let vk_of = || crate::pipeline::vk_of(this);
        let shaders_of = || crate::pipeline::shaders_of(this);
        if known.is_none() && vk_of().is_none() {
            skip(Skip::NoPipeline, "draw");
            return;
        }
        let state_of = || vk_of().and_then(|v| v.state());
        let slow = draw_slow_flags();
        let quiet = *draw_facts && (slow & DRAW_SLOW_DIAG == 0);
        if *draw_facts && known.is_none_or(|k| k.mirror) {
            mirror_cbv::check(this, &roots[0], heaps);
        }
        // r1z4: a rectangle-list draw, by the draw's topology or by the type
        // the pipeline declares; it needs the rectangle geometry stage.
        let rect = ia_rects
            || match known {
                Some(k) => k.rect,
                None => state_of().is_some_and(|s| crate::vkpipe::is_rect_type(s.topology)),
            };
        let n_stages = match known {
            Some(k) => usize::from(k.stages),
            None => vk_of().map_or(0, |v| v.stages().len()),
        };
        if n_stages == 0 {
            let refused = vk_of().and_then(|v| v.refused());
            if rect {
                rect_lost(refused.unwrap_or(""));
            }
            let why = if refused.is_some() {
                Skip::Refused
            } else {
                Skip::WrongKind
            };
            skip(why, refused.unwrap_or("a draw with a compute pipeline"));
            return;
        }
        let mesh = draw.is_mesh();
        let is_mesh = match known {
            Some(k) => k.mesh,
            None => vk_of().is_some_and(|v| v.stages().iter().any(|s| s.stage == Stage::Mesh)),
        };
        if is_mesh != mesh {
            skip(Skip::WrongKind, "mesh and vertex pipelines mixed up");
            return;
        }
        // The pixels of each quad the draw is for (`quad_mask`): none, and it is left out (unless
        // a stage before them writes memory); some, and it takes the pipeline's form that leaves
        // the others out, once that is made.
        let pixels = if *quad_mask == u64::MAX || !crate::vkpipe::lod_fade_on() {
            quad_fade::ALL_PIXELS
        } else {
            quad_fade::pixels(*quad_mask, targets.samples)
        };
        if pixels == 0 && vk_of().and_then(|v| v.writes_before_pixels()) == Some(false) {
            pend.quads[QUAD_EMPTY] += 1;
            return;
        }
        let faded = (pixels != quad_fade::ALL_PIXELS)
            .then(|| fade_pipe(fade_pipes, vk_of()?, *pipeline, targets, ia_rects))
            .flatten();
        if pixels != quad_fade::ALL_PIXELS {
            let which = if faded.is_some() {
                QUAD_PART
            } else {
                QUAD_WHOLE
            };
            pend.quads[which] += 1;
        }
        let pipe: Pipeline = if known.is_some()
            && faded.is_none()
            && let Some(&p) = facts.drawn(*pipeline, *targets_gen, ia_rects)
        {
            pend.split[if from_tls {
                SP_PIPE_CACHE
            } else {
                SP_PIPE_FAST
            }] += 1;
            p
        } else if let Some(p) = faded {
            rec.set_user_data(Bind::Graphics, Stage::Compute, 0, &[pixels]);
            p
        } else if let Some((lp, lg, lr, cached)) = *last_gfx_fast
            && lp == *pipeline
            && lg == *targets_gen
            && lr == ia_rects
        {
            pend.split[SP_PIPE_FAST] += 1;
            cached
        } else if known.is_some()
            && *pipe_tls
            && let Some(tkey) = targets_key
            && let Some((_, p)) = pipe_tls::get_gfx(pipe_tls_epoch, *pipeline, &tkey, ia_rects)
        {
            pend.split[SP_PIPE_CACHE] += 1;
            if let Some((n, rects, old)) = facts.drew(*pipeline, *targets_gen, ia_rects, p)
                && opt
                && let Some(&(formats, len, depth, samples)) = targets_seen.get(n as usize)
            {
                let key: GfxKey = (*pipeline, formats, len, depth, samples, rects);
                gfx_pipes.put(gfx_slot(&key), key, old);
            }
            p
        } else {
            let asked = Asked {
                b,
                pipeline: *pipeline,
                targets,
                number: *targets_gen,
                seen: target_ids.then_some(&targets_seen[..]),
                ia_rects,
                rect,
                opt,
            };
            let kept = known.is_some().then_some(&mut *facts);
            let Some(p) = asked.pipe(kept, gfx_pipes, last_gfx_pipe, pend, failed) else {
                return;
            };
            if known.is_none() {
                *last_gfx_fast = Some((*pipeline, *targets_gen, ia_rects, p));
            } else if *pipe_tls
                && let Some(tkey) = targets_key
                && let Some(entry) = facts.entry_copy(*pipeline)
            {
                pipe_tls::put_gfx(*pipe_tls_epoch, *pipeline, tkey, ia_rects, entry, p);
            }
            p
        };
        let primitive = if mesh {
            None
        } else {
            match vk_topology(*topology) {
                Some(t) => Some(t),
                None => {
                    skip(Skip::Topology, &format!("topology {}", *topology));
                    return;
                }
            }
        };
        split_marks.mark(1);
        let bind_key = (*pipeline, roots_gen[0], *heaps_gen);
        let same_bind = *last_gfx_bind == Some(bind_key);
        // Wave H8e: `Shader::is_bake` is precomputed at creation time (no
        // string-prefix scan on every draw/pipeline change).
        if let Some(k) = known {
            *last_bake = k.bake;
        } else if !same_bind && (!opt || *bake_pipe != Some(*pipeline)) {
            *last_bake = shaders_of().iter().any(|s| s.is_bake);
            *bake_pipe = Some(*pipeline);
        }
        let bake = *last_bake;
        // T2.7: a bind of the pipeline and heaps of the last complete one
        // gives again only the stages whose roots were set since (`BindMemo`;
        // per-call tags want every stage bound).
        let memo = &mut memo[0];
        let mut partial = false;
        let mut masks = [None; MEMO_STAGES];
        if !same_bind {
            *last_gfx_bind = None;
            *memo_dirty |= 1;
            let memo_on = *bind_memo && !*tagged;
            // H23: the per-stage keep across pipelines (`BindMemo::stage_keeps`).
            let keep_on = rec_opt && memo_on;
            partial = memo.start(memo_on, *pipeline, *heaps_gen, n_stages);
            if partial {
                masks = memo.stages();
            }
            let mut args = Args {
                b,
                roots: &roots[0],
                heaps,
                heap_ranges: *heap_ranges,
                bind: Bind::Graphics,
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
            let planned = known.is_some() && opt && w28a && !*tagged;
            // Wave 12B: each stage's shader, found when the pipeline changes.
            let found = if let Some(k) = known {
                Some(k.shader)
            } else if opt && n_stages <= MEMO_STAGES {
                let stages = vk_of().map_or(&[][..], |v| v.stages());
                let shaders = shaders_of();
                match *stage_shaders {
                    Some((sp, ix)) if sp == *pipeline => Some(ix),
                    _ => {
                        let mut ix = [u8::MAX; MEMO_STAGES];
                        for (i, p) in stages.iter().enumerate() {
                            let name = stage_name(p.stage);
                            if let Some(at) = shaders.iter().position(|s| s.stage == name) {
                                ix[i] = at.min(usize::from(u8::MAX - 1)) as u8;
                            }
                        }
                        *stage_shaders = Some((*pipeline, ix));
                        Some(ix)
                    }
                }
            } else {
                None
            };
            for i in 0..n_stages {
                if known.is_some() && memo.keeps(partial, i) && memo.still_unknown(i) {
                    pend.kept += 1;
                    continue;
                }
                if planned && let Some((stage, plan)) = facts.plan(*pipeline, i) {
                    if keep_on
                        && memo.stage_keeps_plan(stage, plan, *heaps_gen)
                        && let Some(unknown) = memo.still_unknown_at(stage)
                    {
                        pend.split[SP_KEPT_X] += 1;
                        memo.unknown_views(i, None, unknown);
                        masks[i] = Some(plan.roots);
                        continue;
                    }
                    args.missed.set(false);
                    args.unknown.set(Unknown::default());
                    args.bind_plan(snap, rec, stage, plan, || {
                        let at = found.map_or(usize::MAX, |ix| usize::from(ix[i]));
                        shaders_of().get(at).map_or("", |s| s.hash.as_str())
                    });
                    pend.binds += 1;
                    let kept = !args.missed.get();
                    masks[i] = kept.then_some(plan.roots);
                    memo.unknown_views(i, Some(stage), args.unknown.get());
                    if rec_opt {
                        memo.stage_done_plan(stage, plan, *heaps_gen, kept);
                    }
                    continue;
                }
                let shaders = shaders_of();
                let Some(p) = vk_of().and_then(|v| v.stages().get(i)) else {
                    skip(Skip::NoPipeline, "a stage that is gone");
                    return;
                };
                let shader = match found {
                    Some(ix) => shaders.get(usize::from(ix[i])),
                    None => {
                        let name = stage_name(p.stage);
                        shaders.iter().find(|s| s.stage == name)
                    }
                };
                let Some(shader) = shader else {
                    skip(Skip::NoPipeline, "a stage without its shader");
                    return;
                };
                if memo.keeps(partial, i) && memo.still_unknown(i) {
                    pend.kept += 1;
                    continue;
                }
                // H23: the recorder holds what this stage's bind would give
                // (another pipeline bound it from the same shader and layout
                // under these heaps, none of its roots set since): its mask,
                // as a bind would have found it.
                if keep_on
                    && let Some(mask) = memo.stage_keeps(p.stage, shader, &p.root, *heaps_gen)
                    && let Some(unknown) = memo.still_unknown_at(p.stage)
                {
                    pend.split[SP_KEPT_X] += 1;
                    memo.unknown_views(i, None, unknown);
                    if i < MEMO_STAGES {
                        masks[i] = Some(mask);
                    }
                    continue;
                }
                args.missed.set(false);
                args.unknown.set(Unknown::default());
                if let Err(why) = args.bind_stage(snap, rec, p.stage, shader, &p.root) {
                    // (Nothing was given to the recorder; forgotten anyway.)
                    memo.stage_forget(p.stage);
                    let hashes: Vec<&str> = shaders.iter().map(|s| s.hash.as_str()).collect();
                    skip_shaders(why, "draw", &hashes);
                    return;
                }
                pend.binds += 1;
                let mask = if args.missed.get() {
                    None
                } else {
                    shader_stage_roots(shader, opt)
                };
                if i < MEMO_STAGES {
                    masks[i] = mask;
                }
                memo.unknown_views(i, Some(p.stage), args.unknown.get());
                // H23: what the recorder now holds for the stage. Taken at
                // every bind of the recording (with `rec_opt`, fixed for it),
                // not only when `keep_on`: `bind_memo_on` can flip inside a
                // recording, and a keep not replaced at a bind made while it
                // was off would describe arguments the stage no longer holds.
                if rec_opt {
                    memo.stage_done(p.stage, shader, &p.root, *heaps_gen, mask);
                }
            }
            pend.planned += args.planned.get();
        }
        split_marks.mark(2);
        if let Some(primitive) = primitive {
            // The vertex buffers the input layout reads, and the index
            // buffer of an indexed draw (T2.7: the layout's slots found when
            // the pipeline changes).
            let used = match *last_used {
                _ if known.is_some() => known.map_or(0, |k| k.used),
                Some((p, used)) if p == *pipeline => used,
                _ => {
                    let mut used = 0u32;
                    for e in state_of().map_or(&[][..], |s| &s.inputs[..]) {
                        if e.slot < 32 {
                            used |= 1 << e.slot;
                        }
                    }
                    *last_used = Some((*pipeline, used));
                    used
                }
            };
            if *last_vb_bound != Some((used, *vb_gen)) {
                *last_vb_bound = None;
                for slot in (0..32usize).filter(|s| used & 1 << s != 0) {
                    let v = vertex[slot];
                    let Some(r) = resolve_view(
                        b,
                        snap,
                        v.address,
                        u64::from(v.size),
                        root_homes.then_some(&mut *home_cache),
                    ) else {
                        skip(Skip::NoBuffers, "a vertex buffer the draw reads");
                        return;
                    };
                    rec.note_named_as(Range::new(v.address, u64::from(v.size)), "vertex");
                    rec.set_vertex_buffers(
                        slot as u32,
                        &[(r.buffer, r.offset, u64::from(v.size), u64::from(v.stride))],
                    );
                    pend.split[SP_VB_SLOTS] += 1;
                }
                *last_vb_bound = Some((used, *vb_gen));
            }
            if draw.is_indexed() && *last_ib_bound != Some(*ib_gen) {
                *last_ib_bound = None;
                let ty = match index.format {
                    57 => vk::IndexType::UINT16,
                    42 => vk::IndexType::UINT32,
                    _ => {
                        skip(Skip::NoBuffers, "an index format that is not 16 or 32 bits");
                        return;
                    }
                };
                let Some(r) = resolve_view(
                    b,
                    snap,
                    index.address,
                    u64::from(index.size),
                    root_homes.then_some(&mut *home_cache),
                ) else {
                    skip(Skip::NoBuffers, "the index buffer");
                    return;
                };
                rec.note_named_as(Range::new(index.address, u64::from(index.size)), "index");
                rec.set_index_buffer(r.buffer, r.offset, u64::from(index.size), ty);
                *last_ib_bound = Some(*ib_gen);
                pend.split[SP_IB] += 1;
            }
            rec.set_topology(primitive);
        }
        split_marks.mark(3);
        // Wave H8e: check once whether any shader in this graphics pipeline
        // has table UAVs (95%+ of graphics pipelines have none); skips all
        // three table-UAV walks (`pooled_uavs`, `back_uavs`, `claim_table_uavs`)
        // in one branch.
        let any_table_uavs = if let Some(k) = known {
            !same_bind && k.table_uavs
        } else if !same_bind {
            !opt || shaders_of()
                .iter()
                .any(|s| s.vk_facts().is_none_or(|f| !f.table_uavs.is_empty()))
        } else {
            false
        };
        if !same_bind {
            // Main 12-07: the pooled images its table UAVs name (kept for
            // the draws after it with the same bound state).
            alias_draw_uavs.clear();
            if any_table_uavs {
                let shaders = shaders_of();
                if crate::vk_alias_own::on() {
                    if opt {
                        // Wave 12B: in place (its room kept).
                        pooled_uavs_into(&roots[0], shaders, alias_draw_uavs, true);
                    } else {
                        *alias_draw_uavs = pooled_uavs(&roots[0], shaders);
                    }
                }
                // Texback textures its table UAVs write (`crate::vk_texback`;
                // the recording keeps them, so a draw with the same bound state
                // adds nothing).
                back_uavs_opt(&roots[0], shaders, back, opt);
            }
        }
        // Texback textures bound as colour targets: written from this draw.
        if !back_bound.is_empty() {
            for t in back_bound.drain(..) {
                crate::vk_texback::note(back, &t);
            }
        }
        for p in alias_draw_uavs.iter() {
            alias_use(alias, rec, p, crate::vk_alias_own::kind::UAV);
        }
        if !alias_bound.is_empty() && *alias_bound_gen != Some(alias.change_gen()) {
            for p in alias_bound.iter() {
                alias_use(alias, rec, p, crate::vk_alias_own::kind::TARGET);
            }
            *alias_bound_gen = Some(alias.change_gen());
        }
        if !same_bind {
            // (`tagged` is on wherever breadcrumbs are.)
            if *tagged {
                keep_call(rec, "draw", shaders_of(), &roots[0], heaps);
            }
            // T2.7: as at a dispatch, after a complete claim only.
            let uavs = if memo.keeps_uavs(partial) {
                memo.uavs()
            } else if !any_table_uavs {
                // Zero table UAVs across every stage: complete with empty mask
                // when `table_uav_claim_on()` is active and every stage is translated.
                let translated = match known {
                    Some(k) => k.translated,
                    None => shaders_of().iter().all(|s| s.translated().is_some()),
                };
                if table_uav_claim_on() && translated {
                    Some(0)
                } else {
                    None
                }
            } else if claim_table_uavs_opt(rec, &roots[0], shaders_of(), opt) {
                if let Some(k) = known {
                    k.uav_roots
                } else if opt {
                    facts_uav_roots(shaders_of())
                } else {
                    uav_table_roots(shaders_of())
                }
            } else {
                None
            };
            memo.done(*pipeline, *heaps_gen, masks, uavs);
            if !quiet && !readers_of().is_empty() {
                for s in shaders_of() {
                    note_readers(&roots[0], s, "draw");
                }
            }
            // Named pixel programs (VICTORY_VK_CAPTURE_PROGRAMS) get the same
            // SRV/UAV logging and readback as named dispatches.
            if !quiet && flip::uav_targets_on() && !flip::capture_programs().is_empty() {
                for s in shaders_of().iter().filter(|s| {
                    s.program_name().is_some_and(|n| {
                        flip::capture_programs()
                            .iter()
                            .any(|w| n.contains(w.as_str()))
                    })
                }) {
                    note_uav_targets(&roots[0], s);
                }
            }
            if !quiet && victory_vk::list::chain_trace::on() {
                victory_vk::list::chain_trace::note(|| {
                    let h: Vec<String> = shaders_of()
                        .iter()
                        .map(|s| s.hash.to_string()[..8].to_string())
                        .collect();
                    format!("draw {}", h.join("+"))
                });
            }
            if bake {
                crate::vk_tex::note_bake_draw();
            }
            *last_gfx_bind = Some(bind_key);
        }
        split_marks.mark(4);
        rec.set_pipeline(&pipe);
        if rect {
            count(C::RectDraws, 1);
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::info!(
                    pipeline_topology_type = state_of().map(|s| s.topology),
                    draw_topology = *topology,
                    shaders = ?shaders_of().iter().map(|s| s.hash.as_str()).collect::<Vec<_>>(),
                    "vk: the first rectangle-list draw (r1z4; it has the rectangle geometry stage)"
                );
            }
        }
        let draw_yz_fix = match known {
            Some(k) => k.mesh_yz_fix,
            None => false,
        };
        match draw {
            Draw::Plain {
                vertices,
                instances,
                first,
                first_instance,
            } => rec.draw(vertices, instances, first, first_instance),
            Draw::Indexed {
                indices,
                instances,
                first,
                base,
                first_instance,
            } => rec.draw_indexed(indices, instances, first, base, first_instance),
            Draw::Mesh { x, y, z } => rec.dispatch_mesh(x, y, z),
            // Wave 38: an indirect mesh call of an `ST_DS_…` pipeline is
            // clamped (Y = Z = 1); found once per pipeline, asked of mesh
            // calls only. `VICTORY_VK_MESH_YZ_AUDIT`: every indirect mesh
            // call is clamped and audited, tagged with its shaders.
            Draw::Indirect(call) => {
                let yz_fix = call.is_mesh()
                    && match known {
                        Some(k) => k.mesh_yz_fix,
                        None => crate::pipeline::mesh_yz_fix(this),
                    };
                let audit = (call.is_mesh() && !call.forces_clamp() && mesh_audit::on())
                    .then(|| mesh_audit::tag(shaders_of()));
                call.record(rec, yz_fix, audit)
            }
        }
        let indexed_ready = !mesh && *last_ib_bound == Some(*ib_gen);
        let arm_has_table_uavs = known.is_none_or(|k| k.table_uavs);
        let can_arm = quiet && !rect && faded.is_none();
        let arm_pipeline = *pipeline;
        split_marks.mark(5);
        // (Wave 12B: with `opt`, the diagnostics below are asked once a
        // draw whether they are on at all, not per target or shader.)
        if !quiet && (!opt || crate::vk_tex::alias_watch::on()) {
            flip::note_draw(&targets.notes);
        }
        if bake {
            flip::note_bake_targets(&targets.notes);
        }
        // r1p: draws too (run 1133: the faulting d126bcae5d5d8d26 is a pixel
        // shader, and r1o watched dispatches only).
        if !quiet
            && (!opt || !watch().is_empty())
            && shaders_of().iter().any(|s| watched_shader(&s.hash))
        {
            let shaders = shaders_of();
            // r1z2 (run 1153: the composite had good tables and drew black):
            // the draw's targets, dynamic state and pipeline tests, and in a
            // capture frame its colour target 0 right after it.
            let state = format!(
                "\n    colour ids: {:?}\n    state: {}\n    pso: {:?}",
                targets.notes.iter().map(|t| t.id).collect::<Vec<_>>(),
                rec.state_text(),
                state_of().map(|s| (&s.depth, s.depth_bounds, &s.blend, &s.raster))
            );
            // r1z3 (runs 1155/1156: the composite's target is black right
            // after its draw; its pixel shader is COLOR x texture, COLOR
            // from the vertex buffer): the input layout, each vertex slot's
            // title bytes, and in a capture frame the card's bytes after
            // the draw.
            let mut state = state;
            let mut vsnaps = Vec::new();
            {
                use std::fmt::Write;
                let inputs = state_of().map_or(&[][..], |s| &s.inputs[..]);
                let _ = write!(
                    state,
                    "
    inputs: {inputs:?}"
                );
                let want = crate::capture::wanted(crate::frame::current());
                let mut used = 0u32;
                for e in inputs {
                    if e.slot < 32 {
                        used |= 1 << e.slot;
                    }
                }
                for slot in (0..32usize).filter(|s| used & 1 << s != 0) {
                    let v = vertex[slot];
                    let n = u64::from(v.size).min(VSNAP_BYTES);
                    let mut bytes = vec![0u8; n as usize];
                    let title = if b.engine.read_bytes(v.address, &mut bytes) {
                        words_text(&bytes)
                    } else {
                        "(unreadable)".to_string()
                    };
                    let _ = write!(
                        state,
                        "
    vertex slot {slot}: address {:#x} size {} stride {}; title's first {n} bytes {title}",
                        v.address, v.size, v.stride
                    );
                    if want
                        && n > 0
                        && let Some(r) = resolve_view(b, snap, v.address, n, None)
                        && let Ok(buf) = b.dev.buffer(
                            n,
                            vk::BufferUsageFlags::TRANSFER_DST,
                            vk::MemoryPropertyFlags::HOST_VISIBLE
                                | vk::MemoryPropertyFlags::HOST_COHERENT,
                        )
                    {
                        rec.copy_buffer((buf.buffer, 0), (r.buffer, r.offset), n);
                        vsnaps.push(VSnap {
                            slot: slot as u32,
                            buf,
                            len: n,
                        });
                    }
                }
            }
            let csnap = crate::capture::wanted(crate::frame::current())
                .then(|| snapshot(b, rec))
                .flatten();
            let seq = rec.seq();
            keep_watched(
                "draw", shaders, &roots[0], heaps, &state, csnap, seq, vsnaps,
            );
        }
        // (Both of its logs take capture frames only.)
        if (!opt
            || (slow & DRAW_SLOW_CAPTURE != 0 && crate::capture::wanted(crate::frame::current())))
            && flip::draw_log_wanted(&targets.notes)
        {
            let ids: Vec<u64> = targets.notes.iter().map(|t| t.id).collect();
            say_tables("draw", &ids, shaders_of(), &roots[0], heaps);
        }
        split_marks.mark(6);
        if can_arm {
            self.arm_draw_fastpath(
                arm_pipeline,
                n_stages,
                mesh,
                indexed_ready,
                draw_yz_fix,
                arm_has_table_uavs,
                quiet,
            );
        } else {
            self.invalidate_draw_fastpath();
        }
    }
}

/// A pipeline that a draw needs for its targets and that is not the one at hand.
struct Asked<'a> {
    b: &'static Backend,
    pipeline: usize,
    targets: &'a Targets,
    /// The targets' number ([`Side::targets_gen`]).
    number: u64,
    /// With [`target_ids_on`], what each number stands for.
    seen: Option<&'a [TargetsKey]>,
    ia_rects: bool,
    /// The draw is of rectangles.
    rect: bool,
    /// [`Side::opt`].
    opt: bool,
}

impl Asked<'_> {
    /// The pipeline: one that the recording resolved before, or the compile pool's.
    /// `None`: the draw is skipped (which is counted), or the recording fails.
    ///
    /// `facts`: those that [`FactsCache::get`] just found, if it did. (Not in the
    /// draw's own code, which goes here once or twice a pipeline: 3 KB of it.)
    #[inline(never)]
    fn pipe(
        &self,
        facts: Option<&mut FactsCache>,
        gfx_pipes: &mut PipeCache<GfxKey, GFX_CACHE>,
        last_gfx_pipe: &mut Option<(usize, [u32; 8], u8, u32, u32, bool, Pipeline)>,
        pend: &mut Pending,
        failed: &mut Option<String>,
    ) -> Option<Pipeline> {
        let Asked {
            pipeline,
            targets,
            ia_rects,
            rect,
            opt,
            ..
        } = *self;
        let mut fmt_key = [0u32; 8];
        let fmt_n = targets.formats.len().min(8);
        fmt_key[..fmt_n].copy_from_slice(&targets.formats[..fmt_n]);
        // Wave 12B: the pipelines this recording resolved (not only the last).
        let gkey: GfxKey = (
            pipeline,
            fmt_key,
            fmt_n as u8,
            targets.depth_format,
            targets.samples,
            ia_rects,
        );
        // (With numbered targets a pipeline whose facts are at hand has its place
        // there, and goes into the cache only if the recording draws with it in
        // targets of other formats too.)
        let cached = targets.formats.len() <= 8
            && (self.seen.is_none() || facts.as_ref().is_none_or(|f| f.drew_any(pipeline)));
        let hit = if !cached {
            None
        } else if opt {
            gfx_pipes.get(gfx_slot(&gkey), &gkey)
        } else if let Some((cp, cf, cn, cd, cs, cr, ref p)) = *last_gfx_pipe
            && (cp, cf, cn, cd, cs, cr) == gkey
        {
            Some(*p)
        } else {
            None
        };
        let p = if let Some(p) = hit {
            pend.split[SP_PIPE_CACHE] += 1;
            p
        } else {
            pend.split[SP_PIPE_ASKED] += 1;
            let Some(vk) = crate::pipeline::vk_of(pipeline as This) else {
                skip(Skip::NoPipeline, "draw");
                return None;
            };
            let ticket = match crate::vkpipe::graphics(
                vk,
                &targets.formats,
                targets.depth_format,
                targets.samples,
                ia_rects,
            ) {
                Ok(t) => t,
                Err(why) => {
                    if rect {
                        rect_lost(&why);
                    }
                    skip(Skip::Refused, &why);
                    return None;
                }
            };
            let p = match wait_ticket(&self.b.compile, ticket, true) {
                Ok(p) => p,
                Err(Wait::Failed(why)) => {
                    if rect {
                        rect_lost(&why);
                    }
                    skip(Skip::Refused, &why);
                    return None;
                }
                Err(Wait::Busy) => {
                    skip(Skip::NotReady, "its pipeline is still being made");
                    return None;
                }
                Err(Wait::TimedOut(why)) => {
                    if timeout_fails() {
                        tracing::error!(%why, "vk: a recording fails");
                        *failed = Some(why);
                        skip(Skip::Failed, "a pipeline did not come");
                    } else {
                        timed_out(&why);
                    }
                    return None;
                }
            };
            if cached && opt {
                gfx_pipes.put(gfx_slot(&gkey), gkey, p);
            } else if cached {
                let (cp, cf, cn, cd, cs, cr) = gkey;
                *last_gfx_pipe = Some((cp, cf, cn, cd, cs, cr, p));
            }
            p
        };
        // (The one it was drawn with in other targets goes into the cache.)
        if let Some(facts) = facts
            && let Some((n, rects, old)) = facts.drew(pipeline, self.number, ia_rects, p)
            && opt
            && let Some(&(formats, len, depth, samples)) = self.seen.and_then(|s| s.get(n as usize))
        {
            let key: GfxKey = (pipeline, formats, len, depth, samples, rects);
            gfx_pipes.put(gfx_slot(&key), key, old);
        }
        Some(p)
    }
}

/// The form of title pipeline `pipeline` (its `vk`) that leaves pixels out, for `targets`: the
/// recording's own (`cache`), else [`crate::vkpipe::faded`].
fn fade_pipe(
    cache: &mut PipeCache<GfxKey>,
    vk: &crate::vkpipe::VkPso,
    pipeline: usize,
    targets: &Targets,
    ia_rects: bool,
) -> Option<Pipeline> {
    let mut formats = [0u32; 8];
    let n = targets.formats.len().min(8);
    formats[..n].copy_from_slice(&targets.formats[..n]);
    let (depth, samples) = (targets.depth_format, targets.samples);
    let key: GfxKey = (pipeline, formats, n as u8, depth, samples, ia_rects);
    let slot = gfx_slot(&key);
    if let Some(p) = cache.get(slot, &key) {
        return Some(p);
    }
    let p = crate::vkpipe::faded(vk, &targets.formats, depth, samples, ia_rects)?;
    cache.put(slot, key, p);
    Some(p)
}

/// A draw the title records.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Draw {
    Plain {
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    },
    Indexed {
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    },
    /// `DispatchMesh(x, y, z)` (direct mesh-task draw).
    Mesh { x: u32, y: u32, z: u32 },
    /// `ExecuteIndirect` of a draw, indexed draw or mesh signature (P7).
    Indirect(values::Call),
}

/// H23: viewports or scissors converted on the stack (D3D12's most, 16).
pub(super) const STATE_ON_STACK: usize = 16;

/// H23: whether two vertex views are the same view.
pub(super) fn same_vertex(a: &VertexView, b: &VertexView) -> bool {
    (a.address, a.size, a.stride) == (b.address, b.size, b.stride)
}

// ---- fixed state and views (pure) ---------------------------------------

/// A D3D12 viewport as Vulkan has it: a **negative height** (`y` = top +
/// height), so the translated shaders' y-down convention holds (core since
/// Vulkan 1.1). The depth range as given.
pub(crate) fn viewport(v: &D3D12_VIEWPORT) -> vk::Viewport {
    vk::Viewport {
        x: v.TopLeftX,
        y: v.TopLeftY + v.Height,
        width: v.Width,
        height: -v.Height,
        min_depth: v.MinDepth,
        max_depth: v.MaxDepth,
    }
}

/// A D3D12 scissor rectangle as Vulkan has it (an empty or inverted one is
/// empty).
pub(crate) fn scissor(r: &RECT) -> vk::Rect2D {
    vk::Rect2D {
        offset: vk::Offset2D {
            x: r.left,
            y: r.top,
        },
        extent: vk::Extent2D {
            width: (i64::from(r.right) - i64::from(r.left)).max(0) as u32,
            height: (i64::from(r.bottom) - i64::from(r.top)).max(0) as u32,
        },
    }
}

/// The primitive topology of a title topology, `None` for one vk has no
/// pipeline for yet: quads, fans, line loops, quad strips (the console's own),
/// patches, and a topology the title did not set. The console's rectangle
/// list is drawn as triangles by the pipeline's rectangle geometry stage
/// (P4).
pub(crate) fn vk_topology(topology: u32) -> Option<vk::PrimitiveTopology> {
    use vk::PrimitiveTopology as T;
    Some(match topology {
        1 => T::POINT_LIST,
        2 => T::LINE_LIST,
        3 => T::LINE_STRIP,
        4 => T::TRIANGLE_LIST,
        5 => T::TRIANGLE_STRIP,
        10 => T::LINE_LIST_WITH_ADJACENCY,
        11 => T::LINE_STRIP_WITH_ADJACENCY,
        12 => T::TRIANGLE_LIST_WITH_ADJACENCY,
        13 => T::TRIANGLE_STRIP_WITH_ADJACENCY,
        RECTANGLES => T::TRIANGLE_LIST,
        _ => return None,
    })
}
