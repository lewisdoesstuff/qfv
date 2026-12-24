//! Draws: pipeline for the bound formats, stages, vertex and index buffers,
//! targets, then the draw itself.

use super::*;

impl Side {
    /// `DrawInstanced`, `DrawIndexedInstanced`, `DispatchMesh`: the
    /// pipeline of the bound targets' formats (a ticket of the compile pool,
    /// waited for), each stage's user data and root views, the vertex and
    /// index buffers the draw reads, then the draw.
    pub(crate) fn draw(&mut self, draw: Draw) {
        mirror_cbv::check(self.pipeline as This, &self.roots[0], &self.heaps);
        // DLSS Frame Generation: the HUD-less and UI copies before the
        // title's interface composite (one atomic load when off).
        if crate::streamline::fg::taking() && self.fg_is_composite(&draw) {
            self.fg_on_composite();
        }
        if self.targets.e5.is_empty() || self.targets.bad {
            self.draw_counted(draw);
            return;
        }
        // R9G9B9E5 targets (`e5_targets`): their contents into the
        // stand-ins, the draw, the stand-ins packed back.
        // Taken for the draw, which does not look at them, and put back.
        let bound = std::mem::take(&mut self.targets.e5);
        let b: &'static Backend = self.b;
        let dev = &b.dev;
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
            back,
            back_bound,
            memo,
            last_used,
            pend,
            opt,
            w28a,
            gfx_pipes,
            fade_pipes,
            targets_gen,
            last_gfx_fast,
            stage_shaders,
            bake_pipe,
            rec_opt,
            split_marks,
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
        let this = *pipeline as This;
        let Some(vk) = crate::pipeline::vk_of(this) else {
            skip(Skip::NoPipeline, "draw");
            return;
        };
        // r1z4: a rectangle-list draw, by the draw's topology or by the type
        // the pipeline declares; it needs the rectangle geometry stage.
        let ia_rects = !draw.is_mesh() && *topology == RECTANGLES;
        let rect = ia_rects
            || vk
                .state()
                .is_some_and(|s| crate::vkpipe::is_rect_type(s.topology));
        let stages = vk.stages();
        if stages.is_empty() {
            if rect {
                rect_lost(vk.refused().unwrap_or(""));
            }
            let why = if vk.refused().is_some() {
                Skip::Refused
            } else {
                Skip::WrongKind
            };
            skip(
                why,
                vk.refused().unwrap_or("a draw with a compute pipeline"),
            );
            return;
        }
        let mesh = draw.is_mesh();
        if stages.iter().any(|s| s.stage == Stage::Mesh) != mesh {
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
        if pixels == 0 && vk.writes_before_pixels() == Some(false) {
            pend.quads[QUAD_EMPTY] += 1;
            return;
        }
        let faded = (pixels != quad_fade::ALL_PIXELS)
            .then(|| fade_pipe(fade_pipes, vk, *pipeline, targets, ia_rects))
            .flatten();
        if pixels != quad_fade::ALL_PIXELS {
            let which = if faded.is_some() {
                QUAD_PART
            } else {
                QUAD_WHOLE
            };
            pend.quads[which] += 1;
        }
        let pipe = if let Some(p) = faded {
            rec.set_user_data(Bind::Graphics, Stage::Compute, 0, &[pixels]);
            p
        } else if let Some((lp, lg, lr, ref cached)) = *last_gfx_fast
            && lp == *pipeline
            && lg == *targets_gen
            && lr == ia_rects
        {
            pend.split[SP_PIPE_FAST] += 1;
            *cached
        } else {
            let mut fmt_key = [0u32; 8];
            let fmt_n = targets.formats.len().min(8);
            fmt_key[..fmt_n].copy_from_slice(&targets.formats[..fmt_n]);
            // Wave 12B: the pipelines this recording resolved (not only the last).
            let gkey: GfxKey = (
                *pipeline,
                fmt_key,
                fmt_n as u8,
                targets.depth_format,
                targets.samples,
                ia_rects,
            );
            let hit = if opt {
                if targets.formats.len() <= 8 {
                    gfx_pipes.get(gfx_slot(&gkey), &gkey)
                } else {
                    None
                }
            } else if let Some((cp, cf, cn, cd, cs, cr, ref cached)) = *last_gfx_pipe
                && cp == *pipeline
                && cn == fmt_n as u8
                && cf == fmt_key
                && cd == targets.depth_format
                && cs == targets.samples
                && cr == ia_rects
            {
                Some(*cached)
            } else {
                None
            };
            let p = if let Some(p) = hit {
                pend.split[SP_PIPE_CACHE] += 1;
                p
            } else {
                pend.split[SP_PIPE_ASKED] += 1;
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
                        return;
                    }
                };
                let p = match wait_ticket(&b.compile, ticket, true) {
                    Ok(p) => p,
                    Err(Wait::Failed(why)) => {
                        if rect {
                            rect_lost(&why);
                        }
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
                };
                if targets.formats.len() <= 8 {
                    if opt {
                        gfx_pipes.put(gfx_slot(&gkey), gkey, p);
                    } else {
                        *last_gfx_pipe = Some((
                            *pipeline,
                            fmt_key,
                            fmt_n as u8,
                            targets.depth_format,
                            targets.samples,
                            ia_rects,
                            p,
                        ));
                    }
                }
                p
            };
            *last_gfx_fast = Some((*pipeline, *targets_gen, ia_rects, p));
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
        let shaders = crate::pipeline::shaders_of(this);
        let bind_key = (*pipeline, roots_gen[0], *heaps_gen);
        let same_bind = *last_gfx_bind == Some(bind_key);
        // Wave H8e: `Shader::is_bake` is precomputed at creation time (no
        // string-prefix scan on every draw/pipeline change).
        if !same_bind && (!opt || *bake_pipe != Some(*pipeline)) {
            *last_bake = shaders.iter().any(|s| s.is_bake);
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
            let memo_on = bind_memo_on() && !rec.crumbs_on() && !victory_vk::list::card_time::on();
            // H23: the per-stage keep across pipelines (`BindMemo::stage_keeps`).
            let keep_on = rec_opt && memo_on;
            partial = memo.start(memo_on, *pipeline, *heaps_gen, stages.len());
            if partial {
                masks = memo.stages();
            }
            let args = Args {
                b,
                roots: &roots[0],
                heaps,
                bind: Bind::Graphics,
                missed: Default::default(),
                opt,
                w28a,
            };
            // Wave 12B: each stage's shader, found when the pipeline changes.
            let found = if opt && stages.len() <= MEMO_STAGES {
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
            for (i, p) in stages.iter().enumerate() {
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
                if memo.keeps(partial, i) {
                    pend.kept += 1;
                    continue;
                }
                // H23: the recorder holds what this stage's bind would give
                // (another pipeline bound it from the same shader and layout
                // under these heaps, none of its roots set since): its mask,
                // as a bind would have found it.
                if keep_on
                    && let Some(mask) = memo.stage_keeps(p.stage, shader, &p.root, *heaps_gen)
                {
                    pend.split[SP_KEPT_X] += 1;
                    if i < MEMO_STAGES {
                        masks[i] = Some(mask);
                    }
                    continue;
                }
                args.missed.set(false);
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
                // H23: what the recorder now holds for the stage. Taken at
                // every bind of the recording (with `rec_opt`, fixed for it),
                // not only when `keep_on`: `bind_memo_on` can flip inside a
                // recording, and a keep not replaced at a bind made while it
                // was off would describe arguments the stage no longer holds.
                if rec_opt {
                    memo.stage_done(p.stage, shader, &p.root, *heaps_gen, mask);
                }
            }
        }
        split_marks.mark(2);
        if let Some(primitive) = primitive {
            // The vertex buffers the input layout reads, and the index
            // buffer of an indexed draw (T2.7: the layout's slots found when
            // the pipeline changes).
            let used = match *last_used {
                Some((p, used)) if p == *pipeline => used,
                _ => {
                    let mut used = 0u32;
                    for e in vk.state().map_or(&[][..], |s| &s.inputs[..]) {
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
                    let Some(r) = resolve_view(b, snap, v.address, u64::from(v.size)) else {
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
                let Some(r) = resolve_view(b, snap, index.address, u64::from(index.size)) else {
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
        let any_table_uavs = if !same_bind {
            !opt || shaders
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
        for p in alias_bound.iter() {
            alias_use(alias, rec, p, crate::vk_alias_own::kind::TARGET);
        }
        if !same_bind {
            keep_call(rec, "draw", shaders, &roots[0], heaps);
            // T2.7: as at a dispatch, after a complete claim only.
            let uavs = if memo.keeps_uavs(partial) {
                memo.uavs()
            } else if !any_table_uavs {
                // Zero table UAVs across every stage: complete with empty mask
                // when `table_uav_claim_on()` is active and every stage is translated.
                if table_uav_claim_on() && shaders.iter().all(|s| s.translated().is_some()) {
                    Some(0)
                } else {
                    None
                }
            } else if claim_table_uavs_opt(rec, &roots[0], shaders, opt) {
                if opt {
                    facts_uav_roots(shaders)
                } else {
                    uav_table_roots(shaders)
                }
            } else {
                None
            };
            memo.done(*pipeline, *heaps_gen, masks, uavs);
            if !readers_of().is_empty() {
                for s in shaders {
                    note_readers(&roots[0], s, "draw");
                }
            }
            // Named pixel programs (VICTORY_VK_CAPTURE_PROGRAMS) get the same
            // SRV/UAV logging and readback as named dispatches.
            if flip::uav_targets_on() && !flip::capture_programs().is_empty() {
                for s in shaders.iter().filter(|s| {
                    s.program_name().is_some_and(|n| {
                        flip::capture_programs()
                            .iter()
                            .any(|w| n.contains(w.as_str()))
                    })
                }) {
                    note_uav_targets(&roots[0], s);
                }
            }
            if victory_vk::list::chain_trace::on() {
                victory_vk::list::chain_trace::note(|| {
                    let h: Vec<String> = shaders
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
                    pipeline_topology_type = vk.state().map(|s| s.topology),
                    draw_topology = *topology,
                    shaders = ?shaders.iter().map(|s| s.hash.as_str()).collect::<Vec<_>>(),
                    "vk: the first rectangle-list draw (r1z4; it has the rectangle geometry stage)"
                );
            }
        }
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
                let yz_fix = call.is_mesh() && crate::pipeline::mesh_yz_fix(this);
                let audit = (call.is_mesh() && !call.forces_clamp() && mesh_audit::on())
                    .then(|| mesh_audit::tag(shaders));
                call.record(rec, yz_fix, audit)
            }
        }
        split_marks.mark(5);
        // (Wave 12B: with `opt`, the diagnostics below are asked once a
        // draw whether they are on at all, not per target or shader.)
        if !opt || crate::vk_tex::alias_watch::on() {
            flip::note_draw(&targets.notes);
        }
        if bake {
            flip::note_bake_targets(&targets.notes);
        }
        // r1p: draws too (run 1133: the faulting d126bcae5d5d8d26 is a pixel
        // shader, and r1o watched dispatches only).
        if (!opt || !watch().is_empty()) && shaders.iter().any(|s| watched_shader(&s.hash)) {
            // r1z2 (run 1153: the composite had good tables and drew black):
            // the draw's targets, dynamic state and pipeline tests, and in a
            // capture frame its colour target 0 right after it.
            let state = format!(
                "\n    colour ids: {:?}\n    state: {}\n    pso: {:?}",
                targets.notes.iter().map(|t| t.id).collect::<Vec<_>>(),
                rec.state_text(),
                vk.state()
                    .map(|s| (&s.depth, s.depth_bounds, &s.blend, &s.raster))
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
                let inputs = vk.state().map_or(&[][..], |s| &s.inputs[..]);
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
                        && let Some(r) = resolve_view(b, snap, v.address, n)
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
        if (!opt || crate::capture::wanted(crate::frame::current()))
            && flip::draw_log_wanted(&targets.notes)
        {
            let ids: Vec<u64> = targets.notes.iter().map(|t| t.id).collect();
            say_tables("draw", &ids, shaders, &roots[0], heaps);
        }
        split_marks.mark(6);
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
