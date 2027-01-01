//! Clears of render targets and depth, whole or by rectangles.

use super::*;

/// The rectangles of a clear, as Vulkan takes them: cut to the view's
/// extent, the empty ones dropped.
pub(crate) fn clamp_rects(rects: &[RECT], extent: vk::Extent2D) -> Vec<vk::Rect2D> {
    rects
        .iter()
        .filter_map(|r| {
            let (left, top) = (i64::from(r.left).max(0), i64::from(r.top).max(0));
            let right = i64::from(r.right).min(i64::from(extent.width));
            let bottom = i64::from(r.bottom).min(i64::from(extent.height));
            (right > left && bottom > top).then(|| vk::Rect2D {
                offset: vk::Offset2D {
                    x: left as i32,
                    y: top as i32,
                },
                extent: vk::Extent2D {
                    width: (right - left) as u32,
                    height: (bottom - top) as u32,
                },
            })
        })
        .collect()
}

/// Wave 10B (the kinds of the `vk alias discard-opt` line): whether `r`
/// covers all of `extent`.
fn covers(r: &vk::Rect2D, extent: vk::Extent2D) -> bool {
    r.offset.x == 0
        && r.offset.y == 0
        && r.extent.width >= extent.width
        && r.extent.height >= extent.height
}

/// Whether `aspect` has stencil.
fn has_stencil(aspect: vk::ImageAspectFlags) -> bool {
    aspect.contains(vk::ImageAspectFlags::STENCIL)
}
impl Side {
    /// `ClearRenderTargetView` (L12): `rects` none: the whole view.
    pub(crate) fn clear_rtv(&mut self, handle: u64, color: Option<&[f32; 4]>, rects: &[RECT]) {
        self.invalidate_draw_fastpath_why(super::super::InvReason::Work);
        // A held depth clear stays held: this writes a colour target alone
        // (the mirror clears its G-buffer between its depth clear and the
        // resummarize after it).
        let held = self.held_clear.take();
        if let Some(mut o) = self.open() {
            done(o.clear_rtv(handle, color, rects), "ClearRenderTargetView");
        }
        self.held_clear = held;
    }

    /// `ClearDepthStencilView` (L13): `flags` 1 depth, 2 stencil.
    pub(crate) fn clear_dsv(
        &mut self,
        handle: u64,
        flags: u32,
        depth: f32,
        stencil: u8,
        rects: &[RECT],
    ) {
        self.invalidate_draw_fastpath_why(super::super::InvReason::Work);
        if self.hold_clear(handle, flags, depth, stencil, rects) {
            return;
        }
        if let Some(mut o) = self.open() {
            done(
                o.clear_dsv(handle, flags, depth, stencil, rects),
                "ClearDepthStencilView",
            );
        }
    }

    /// Records a held whole-view clear ([`held_clear`](crate::vklist::held_clear)) now.
    pub(in crate::vklist) fn record_held_clear(
        &mut self,
        record: crate::descriptor::RtvRecord,
        flags: u32,
        depth: f32,
        stencil: u8,
    ) {
        if let Some(mut o) = self.open_raw() {
            done(
                o.clear_dsv_record(record, flags, depth, stencil, &[]),
                "ClearDepthStencilView",
            );
        }
    }
}

impl Open<'_> {
    /// A view of a title target for a clear: its texture is held.
    pub(super) fn target(
        &mut self,
        resource: This,
        words: Option<[u32; 6]>,
        depth: bool,
    ) -> Result<TargetView, Why> {
        match target_view(self.b, resource, words, depth) {
            Ok(m) => {
                if !self.holds.iter().any(|h| Arc::ptr_eq(&h.snap, &m.snap)) {
                    self.holds.push(super::super::Held {
                        _tex: m.tex.clone(),
                        snap: m.snap.clone(),
                    });
                }
                Ok(m)
            }
            Err(TargetErr::Gone) => Err(Why::NoTarget),
            Err(TargetErr::Texture) => Err(Why::NoTexture),
            Err(TargetErr::Format) => Err(Why::Format),
            Err(TargetErr::Unrenderable) => Err(Why::Unrenderable),
        }
    }

    pub(super) fn clear_rtv(
        &mut self,
        handle: u64,
        color: Option<&[f32; 4]>,
        rects: &[RECT],
    ) -> Result<(), Why> {
        let record = crate::descriptor::rtv_record(handle).ok_or(Why::NoTarget)?;
        let color = color.ok_or(Why::Bounds)?;
        let m = self.target(record.resource, record.words(), false)?;
        super::super::flip::note_clear(&super::super::flip::Target {
            id: u64::from(m.tex.texture_id().0),
            resource: record.resource as usize,
            address: m.address,
            extent: (m.extent.width, m.extent.height),
            dxgi: m.dxgi,
        });
        let cut = clamp_rects(rects, m.extent);
        if !rects.is_empty() && cut.is_empty() {
            return Err(Why::Empty);
        }
        let target = ColorTarget {
            view: m.view,
            image: m.image,
            format: m.format,
            extent: m.extent,
            layers: m.layers,
            mip: m.mip,
            first_layer: m.first_layer,
        };
        let whole = rects.is_empty() || (cut.len() == 1 && covers(&cut[0], m.extent));
        super::super::alias_use(self.alias, self.rec, &m.snap, full_kind(&m, whole));
        crate::vk_texback::note(self.back, &m.tex);
        // Wave 19A bit 1: a whole-target clear may become the next pass's
        // load op (the recorder checks the image's format against the view's).
        let fast = crate::vkrt::w19a_bits() & crate::vkrt::W19A_FAST_CLEAR != 0;
        self.rec
            .clear_color_as(&target, *color, &cut, fast.then_some(m.snap.format));
        count(K::ColorClears, 1);
        Ok(())
    }

    pub(super) fn clear_dsv(
        &mut self,
        handle: u64,
        flags: u32,
        depth: f32,
        stencil: u8,
        rects: &[RECT],
    ) -> Result<(), Why> {
        let record = crate::descriptor::dsv_record(handle).ok_or(Why::NoTarget)?;
        self.clear_dsv_record(record, flags, depth, stencil, rects)
    }

    /// [`Open::clear_dsv`] of a view record already read (a held clear,
    /// [`held_clear`](crate::vklist::held_clear), keeps the record, not the title's slot).
    fn clear_dsv_record(
        &mut self,
        record: crate::descriptor::RtvRecord,
        flags: u32,
        depth: f32,
        stencil: u8,
        rects: &[RECT],
    ) -> Result<(), Why> {
        // Depth is clamped to [0, 1] (D3D12 does): a value outside needs an
        // extension the card may not have.
        let depth = (flags & 1 != 0).then(|| {
            if depth.is_nan() {
                0.0
            } else {
                depth.clamp(0.0, 1.0)
            }
        });
        let stencil = (flags & 2 != 0).then_some(stencil);
        if depth.is_none() && stencil.is_none() {
            return Ok(());
        }
        let m = self.target(record.resource, record.words(), true)?;
        super::super::say_depth_target("clear", &m);
        let cut = clamp_rects(rects, m.extent);
        if !rects.is_empty() && cut.is_empty() {
            return Err(Why::Empty);
        }
        let target = DepthTarget {
            view: m.view,
            image: m.image,
            format: m.format,
            extent: m.extent,
            layers: m.layers,
            mip: m.mip,
            first_layer: m.first_layer,
            read_only: false,
        };
        let whole = (rects.is_empty() || (cut.len() == 1 && covers(&cut[0], m.extent)))
            && depth.is_some()
            && (stencil.is_some() || !has_stencil(m.aspect));
        super::super::alias_use(self.alias, self.rec, &m.snap, full_kind(&m, whole));
        // Wave 19A bit 1: a whole-target clear may become the next pass's
        // load op.
        let fast = crate::vkrt::w19a_bits() & crate::vkrt::W19A_FAST_CLEAR != 0;
        self.rec.clear_depth_as(&target, depth, stencil, &cut, fast);
        if let Some(tw) = m.tex.twin() {
            // Wave 17A: the cleared view's mip and layers alone.
            if self.w17a {
                tw.mark_stale_mask(super::super::target_sub_mask(tw, &m));
            } else {
                tw.mark_stale();
            }
        }
        count(K::DepthClears, 1);
        Ok(())
    }
}
