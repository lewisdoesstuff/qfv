//! The title's state calls: roots, heaps, pipeline, viewports, buffers and
//! targets, kept on the side and given to the recorder.

use super::*;

impl Side {
    /// `SetPipelineState`. The quad mask is whole again after it, which the title counts on: it
    /// sends only a mask that is not.
    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        if pipeline as usize != self.pipeline {
            crate::pipeline::bound(pipeline);
            self.invalidate_draw_fastpath_why(InvReason::Pipe);
            self.last_twin_key = None;
        } else if self.quad_mask != u64::MAX {
            self.invalidate_draw_fastpath_why(InvReason::Pipe);
        }
        self.pipeline = pipeline as usize;
        self.quad_mask = u64::MAX;
    }

    /// List method `0x470`, the console's `OMSetSampleMask` for a quad: sixteen bits for each of its
    /// pixels, from (0, 0) by x, then y. The title fades levels of detail with it.
    pub(crate) fn set_quad_mask(&mut self, mask: u64) {
        if mask != self.quad_mask {
            self.invalidate_draw_fastpath_why(InvReason::State);
        }
        self.quad_mask = mask;
        self.pend.quads[QUAD_MASKS] += u64::from(mask != u64::MAX);
    }

    /// `SetDescriptorHeaps`: the view heap and the sampler heap the title
    /// binds (the vk heaps are the same two; only the title's heap start is
    /// needed, for a table's offset).
    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        let before = self.heaps;
        self.heaps = [0; 2];
        self.heap_ranges = [(0, 0); 2];
        for &h in heaps {
            if !h.is_null() {
                let heap = crate::descriptor::heap(h);
                let slot = usize::from(heap.samplers());
                self.heaps[slot] = h as usize;
                self.heap_ranges[slot] = heap.byte_range();
            }
        }
        // Wave 12B: the same heaps set again change nothing a bind reads
        // (a heap's start is fixed while the list may use it), so the
        // generation, and with it the bind memos, stay.
        if self.opt && self.heaps == before {
            return;
        }
        self.invalidate_draw_fastpath_why(InvReason::State);
        self.heaps_gen = self.heaps_gen.wrapping_add(1);
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        self.set_plain_root(compute, slot, Root::Table(handle));
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        self.set_plain_root(compute, slot, Root::View(address));
    }

    /// A table or view root ([`put_root`]).
    fn set_plain_root(&mut self, compute: bool, slot: u32, root: Root) {
        if !compute && self.draw_fp.clean {
            if self.roots[0].get(slot as usize) == Some(&root) {
                // Exact same root value: no-op.
            } else {
                match &root {
                    Root::Table(handle) => {
                        self.draw_fp.on_gfx_table(
                            self.heap_ranges,
                            slot,
                            *handle,
                            &mut self.pend.draw_fp,
                        );
                    }
                    Root::View(_) => self.draw_fp.on_gfx_view(slot, &mut self.pend.draw_fp),
                    _ => self.invalidate_draw_fastpath_why(InvReason::State),
                }
            }
        } else if compute {
            let old = self.roots[1].get(slot as usize);
            if old != Some(&root) {
                self.dispatch_fp.invalidate();
                if matches!(root, Root::Table(_)) || matches!(old, Some(Root::Table(_))) {
                    self.compute_table_gen = self.compute_table_gen.wrapping_add(1);
                    self.last_twin_key = None;
                }
            }
        }
        let i = usize::from(compute);
        self.memo_dirty |= 1 << i;
        put_root(
            RootsMut {
                roots: &mut self.roots[i],
                generation: &mut self.roots_gen[i],
                memo: &mut self.memo[i],
                spare: &mut self.spare_constants,
            },
            slot,
            root,
            self.bind_memo,
        );
    }

    /// `SetXRoot32BitConstant(s)` ([`put_constants`]).
    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        if !compute {
            self.draw_fp.on_gfx_constants(
                &self.roots[0],
                slot,
                offset,
                values.len(),
                &mut self.pend.draw_fp,
            );
        } else {
            self.dispatch_fp
                .on_cmp_constants(&self.roots[1], slot, offset, values.len());
        }
        let i = usize::from(compute);
        self.memo_dirty |= 1 << i;
        put_constants(
            RootsMut {
                roots: &mut self.roots[i],
                generation: &mut self.roots_gen[i],
                memo: &mut self.memo[i],
                spare: &mut self.spare_constants,
            },
            slot,
            values,
            offset,
            self.bind_memo,
        );
    }

    /// The recorder, while the recording is open (pure state setters only
    /// flush twin copies; `rt_pending` and `held_clear` stay deferred until
    /// actual GPU work).
    pub(super) fn recorder(&mut self) -> Option<&mut Recorder> {
        self.flush_twins_keep_held();
        match &mut self.phase {
            Phase::Open(rec) => Some(rec.as_mut()),
            _ => None,
        }
    }

    /// `IASetPrimitiveTopology`: kept for the draws (the recorder is given
    /// it, as a Vulkan topology, at each draw).
    pub(crate) fn set_topology(&mut self, topology: u32) {
        if topology != self.topology {
            self.invalidate_draw_fastpath_why(InvReason::State);
        }
        self.topology = topology;
    }

    /// Gives the draws counted under the viewport and depth target in force
    /// to `res_meter` (only those that can be the scene's: a depth target,
    /// and a widescreen viewport of enough width).
    pub(super) fn res_flush(&mut self) {
        if self.res_draws == 0 {
            return;
        }
        if self.targets.depth.is_some()
            && let Some(key) = crate::res_meter::key(self.res_viewport.0, self.res_viewport.1)
        {
            crate::res_meter::add(key, self.res_draws);
        }
        self.res_draws = 0;
    }

    /// `RSSetViewports`.
    pub(crate) fn set_viewports(&mut self, viewports: &[D3D12_VIEWPORT]) {
        self.invalidate_draw_fastpath_why(InvReason::State);
        if let Some(first) = viewports.first() {
            let now = (first.Width.round() as u32, first.Height.round() as u32);
            if now != self.res_viewport {
                self.res_flush();
                self.res_viewport = now;
            }
        }
        // H23: on the stack (D3D12 sets at most 16; more go through a Vec).
        let mut on_stack = [vk::Viewport::default(); STATE_ON_STACK];
        let heap: Vec<vk::Viewport>;
        let v: &[vk::Viewport] = if viewports.len() <= STATE_ON_STACK {
            for (d, s) in on_stack.iter_mut().zip(viewports) {
                *d = viewport(s);
            }
            &on_stack[..viewports.len()]
        } else {
            heap = viewports.iter().map(viewport).collect();
            &heap
        };
        if let Some(rec) = self.recorder() {
            rec.set_viewports(v);
        }
    }

    /// `RSSetScissorRects`.
    pub(crate) fn set_scissors(&mut self, rects: &[RECT]) {
        self.invalidate_draw_fastpath_why(InvReason::State);
        // H23: on the stack, as the viewports.
        let mut on_stack = [vk::Rect2D::default(); STATE_ON_STACK];
        let heap: Vec<vk::Rect2D>;
        let r: &[vk::Rect2D] = if rects.len() <= STATE_ON_STACK {
            for (d, s) in on_stack.iter_mut().zip(rects) {
                *d = scissor(s);
            }
            &on_stack[..rects.len()]
        } else {
            heap = rects.iter().map(scissor).collect();
            &heap
        };
        if let Some(rec) = self.recorder() {
            rec.set_scissors(r);
        }
    }

    /// `OMSetBlendFactor` (none given: unchanged).
    pub(crate) fn set_blend_factor(&mut self, factor: Option<&[f32; 4]>) {
        self.invalidate_draw_fastpath_why(InvReason::State);
        if let (Some(f), Some(rec)) = (factor, self.recorder()) {
            rec.set_blend_factor(*f);
        }
    }

    /// `OMSetStencilRef`.
    pub(crate) fn set_stencil_ref(&mut self, reference: u32) {
        self.invalidate_draw_fastpath_why(InvReason::State);
        if let Some(rec) = self.recorder() {
            rec.set_stencil_ref(reference);
        }
    }

    /// `OMSetDepthBounds`.
    pub(crate) fn set_depth_bounds(&mut self, min: f32, max: f32) {
        self.invalidate_draw_fastpath_why(InvReason::State);
        if let Some(rec) = self.recorder() {
            rec.set_depth_bounds(min, max);
        }
    }

    /// `IASetIndexBuffer` (none: cleared).
    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        let new = view.copied().unwrap_or_default();
        let old = self.index;
        self.index = new;
        // H23: the same view set again changes nothing a draw resolves (the
        // address snapshot is the recording's): the generation, and with it
        // the bound index buffer, stay.
        if (old.address, old.size, old.format) == (new.address, new.size, new.format) {
            if self.rec_opt {
                self.pend.split[SP_IB_SAME] += 1;
                return;
            }
        } else {
            self.invalidate_draw_fastpath_why(InvReason::VbIb);
        }
        self.ib_gen = self.ib_gen.wrapping_add(1);
    }

    /// `IASetVertexBuffers` with views.
    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        let mut changed = false;
        for ((i, slot), v) in self
            .vertex
            .iter_mut()
            .enumerate()
            .skip(start as usize)
            .zip(views)
        {
            changed |= !same_vertex(slot, v);
            *slot = *v;
            self.vertex_set |= 1 << i;
        }
        if changed {
            self.invalidate_draw_fastpath_why(InvReason::VbIb);
        }
        // H23: as the index buffer's.
        if self.rec_opt && !changed {
            self.pend.split[SP_VB_SAME] += 1;
            return;
        }
        self.vb_gen = self.vb_gen.wrapping_add(1);
    }

    /// `IASetVertexBuffers` with none: those slots are cleared.
    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        let mut changed = false;
        for slot in self
            .vertex
            .iter_mut()
            .skip(start as usize)
            .take(count as usize)
        {
            changed |= !same_vertex(slot, &VertexView::default());
            *slot = VertexView::default();
        }
        if changed {
            self.invalidate_draw_fastpath_why(InvReason::VbIb);
        }
        if self.rec_opt && !changed {
            self.pend.split[SP_VB_SAME] += 1;
            return;
        }
        self.vb_gen = self.vb_gen.wrapping_add(1);
    }

    /// `OMSetRenderTargets`: each handle's view record names a resource and a
    /// slice of it; the texture is made on first use (P2b), the view by the
    /// view cache, and the recorder is given the set. A target that has no
    /// record, texture or format is left out and counted; one the card cannot
    /// render to makes the draws into the set skip
    /// (`Skip::UnrenderableTarget`).
    pub(crate) fn set_targets(&mut self, handles: &[u64], depth: u64) {
        self.invalidate_draw_fastpath_why(InvReason::State);
        self.res_flush();
        // Wave 17A: a twin's writes go back before its texture may be bound;
        // `rt_pending` waits for actual GPU work.
        self.flush_twins_keep_held();
        let b = self.b;
        // The set before this one stays bound until this one is whole; both
        // lists keep their room from call to call.
        let mut t = std::mem::take(&mut self.targets_spare);
        let mut made = std::mem::take(&mut self.targets_made);
        for &h in handles.iter().take(MAX_COLORS) {
            let Some(record) = crate::descriptor::rtv_record(h) else {
                count(C::NullTargets, 1);
                continue;
            };
            match target_view_as(b, record.resource, record.words(), false, true) {
                Ok(m) => {
                    if let Some(e) = m.e5 {
                        t.e5.push(e);
                    }
                    t.notes.push(flip::Target {
                        id: u64::from(m.tex.texture_id().0),
                        resource: record.resource as usize,
                        address: m.address,
                        extent: (m.extent.width, m.extent.height),
                        dxgi: m.dxgi,
                    });
                    t.formats.push(m.dxgi);
                    t.samples = t.samples.max(m.samples);
                    t.colors.push(ColorTarget {
                        view: m.view,
                        image: m.image,
                        format: m.format,
                        extent: m.extent,
                        layers: m.layers,
                        mip: m.mip,
                        first_layer: m.first_layer,
                    });
                    made.push(Held {
                        _tex: m.tex,
                        snap: m.snap,
                    });
                }
                Err(e) => e.count(&mut t),
            }
        }
        if let Some(record) = crate::descriptor::dsv_record(depth) {
            match target_view(b, record.resource, record.words(), true) {
                Ok(m) => {
                    say_depth_target("draw", &m);
                    let stencil = m.aspect.contains(vk::ImageAspectFlags::STENCIL);
                    let flags = m.flags;
                    // Main 12-04: a writable depth target leaves its twins behind.
                    if !(flags & 1 != 0 && (!stencil || flags & 2 != 0))
                        && let Some(tw) = m.tex.twin()
                    {
                        // Wave 17A: the target's mip and layers alone.
                        if self.w17a {
                            tw.mark_stale_mask(target_sub_mask(tw, &m));
                        } else {
                            tw.mark_stale();
                        }
                    }
                    t.depth_format = m.dxgi;
                    t.depth_id = Some(u64::from(m.tex.texture_id().0));
                    t.samples = t.samples.max(m.samples);
                    t.depth = Some(DepthTarget {
                        view: m.view,
                        image: m.image,
                        format: m.format,
                        extent: m.extent,
                        layers: m.layers,
                        mip: m.mip,
                        first_layer: m.first_layer,
                        read_only: flags & 1 != 0 && (!stencil || flags & 2 != 0),
                    });
                    made.push(Held {
                        _tex: m.tex,
                        snap: m.snap,
                    });
                }
                Err(e) => e.count(&mut t),
            }
        }
        t.samples = t.samples.max(1);
        // Main 12-07: the pooled ones written through are noted at each draw
        // (`Side::alias_bound`); a read-only depth target writes nothing.
        self.alias_bound.clear();
        self.alias_bound_gen = None;
        if !t.bad && crate::vk_alias_own::on() {
            let depth_writes = t.depth.as_ref().is_some_and(|d| !d.read_only);
            for (i, held) in made.iter().enumerate() {
                let depth = i >= t.colors.len();
                if (!depth || depth_writes) && held.snap.alias().is_some() {
                    self.alias_bound.push(held.snap.clone());
                }
            }
        }
        // Texback colour targets (`crate::vk_texback`): noted at the next
        // draw.
        self.back_bound.clear();
        if !t.bad {
            for held in made.iter().take(t.colors.len()) {
                if held._tex.texback() {
                    self.back_bound.push(held._tex.clone());
                }
            }
        }
        // Wave C (DLSS RR): the G-buffer pass ends (its targets copied) or
        // begins (armed), before this bind takes effect.
        if self.rr_pending.is_some() || crate::streamline::rr_armed() {
            let colors: Vec<Arc<TexImage>> = made
                .iter()
                .take(t.colors.len())
                .map(|h| h.snap.clone())
                .collect();
            self.rr_targets(handles.len(), &t, &colors);
        }
        for held in made.drain(..) {
            // One hold per image: a texture swapped between two recordings of
            // the same list is held at both images.
            if !self.holds.iter().any(|h| Arc::ptr_eq(&h.snap, &held.snap)) {
                self.holds.push(held);
            }
        }
        if !t.bad
            && let Some(rec) = self.recorder()
        {
            rec.set_targets(&t.colors, t.depth);
        }
        self.targets_spare = std::mem::replace(&mut self.targets, t);
        self.targets_spare.clear();
        self.targets_made = made;
        self.number_targets();
    }

    /// Numbers the bound targets for the pipelines drawn with ([`target_ids_on`]).
    pub(super) fn number_targets(&mut self) {
        let t = &self.targets;
        if self.target_ids && t.formats.len() <= MAX_COLORS {
            let mut key: TargetsKey = ([0; MAX_COLORS], 0, t.depth_format, t.samples);
            key.0[..t.formats.len()].copy_from_slice(&t.formats);
            key.1 = t.formats.len() as u8;
            let seen = &mut self.targets_seen;
            let at = seen.iter().position(|k| *k == key).unwrap_or_else(|| {
                seen.push(key);
                seen.len() - 1
            });
            self.targets_gen = at as u64;
        } else {
            self.targets_gen = self.targets_gen.wrapping_add(1);
        }
    }
}
