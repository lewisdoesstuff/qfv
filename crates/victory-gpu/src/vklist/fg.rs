//! DLSS Frame Generation's inputs, copied in the title's lists
//! (`crate::streamline::fg`): the depth and motion vectors at the upscale,
//! and the picture without its HUD plus the UI layer at the interface
//! composite, each into an image of ours.
//!
//! Every title image is in `GENERAL`; ours are taken from `UNDEFINED` (fully
//! written) into `GENERAL` at each copy. The copies go outside the pass
//! (`Recorder::external_foreign`, which also orders them against what
//! follows).

use std::sync::Arc;

use ash::vk;

use super::{Held, Phase, Side, copies::aspects_of};
use crate::streamline::{self as sl, Upscale, fg};

/// The view aspect of a format's aspects (depth alone for depth/stencil).
fn view_aspect(all: vk::ImageAspectFlags) -> vk::ImageAspectFlags {
    if all.contains(vk::ImageAspectFlags::DEPTH) {
        vk::ImageAspectFlags::DEPTH
    } else {
        all
    }
}

/// Records `src` (mip 0, layer 0) copied into `dst`, what was written before
/// seen, `dst` from `UNDEFINED`. Uses `cmd_copy_image` when the extents match
/// (or for depth/stencil), and bilinear `cmd_blit_image` when a full-screen
/// colour UI layer (e.g. 3840x2160 in Series X mode at 1440p) must be scaled
/// to `dst`'s extent.
fn record_copy(d: &ash::Device, cb: vk::CommandBuffer, src: &fg::CopyFrom, dst: &fg::Plane) {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let blit = src.extent != dst.extent && src.aspect == vk::ImageAspectFlags::COLOR;
    let stage = if blit { S::BLIT } else { S::COPY };
    let before = [vk::MemoryBarrier2::default()
        .src_stage_mask(S::ALL_COMMANDS)
        .src_access_mask(A::MEMORY_WRITE)
        .dst_stage_mask(stage)
        .dst_access_mask(A::TRANSFER_READ)];
    let take = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(S::ALL_COMMANDS)
        .src_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)
        .dst_stage_mask(stage)
        .dst_access_mask(A::TRANSFER_WRITE)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::GENERAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(dst.image)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(dst.all)
                .level_count(1)
                .layer_count(1),
        )];
    let layer = vk::ImageSubresourceLayers::default()
        .aspect_mask(view_aspect(src.aspect))
        .layer_count(1);
    let after = [vk::MemoryBarrier2::default()
        .src_stage_mask(stage)
        .src_access_mask(A::TRANSFER_WRITE)
        .dst_stage_mask(S::ALL_COMMANDS)
        .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)];
    // SAFETY: a recording command buffer outside a pass; `src` is live and
    // in GENERAL; `dst` is ours.
    unsafe {
        d.cmd_pipeline_barrier2(
            cb,
            &vk::DependencyInfo::default()
                .memory_barriers(&before)
                .image_memory_barriers(&take),
        );
        if blit {
            let region = vk::ImageBlit::default()
                .src_subresource(layer)
                .src_offsets([
                    vk::Offset3D { x: 0, y: 0, z: 0 },
                    vk::Offset3D {
                        x: src.extent[0] as i32,
                        y: src.extent[1] as i32,
                        z: 1,
                    },
                ])
                .dst_subresource(layer)
                .dst_offsets([
                    vk::Offset3D { x: 0, y: 0, z: 0 },
                    vk::Offset3D {
                        x: dst.extent[0] as i32,
                        y: dst.extent[1] as i32,
                        z: 1,
                    },
                ]);
            d.cmd_blit_image(
                cb,
                src.image,
                vk::ImageLayout::GENERAL,
                dst.image,
                vk::ImageLayout::GENERAL,
                &[region],
                vk::Filter::LINEAR,
            );
        } else {
            let region = vk::ImageCopy::default()
                .src_subresource(layer)
                .dst_subresource(layer)
                .extent(vk::Extent3D {
                    width: dst.extent[0],
                    height: dst.extent[1],
                    depth: 1,
                });
            d.cmd_copy_image(
                cb,
                src.image,
                vk::ImageLayout::GENERAL,
                dst.image,
                vk::ImageLayout::GENERAL,
                &[region],
            );
        }
        d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&after));
    }
}

/// What a composite's pixel shader reads, for the log when no UI layer is
/// found: each used range's root kind, slot and offset, and the texture a
/// table SRV names (format, size, first level, the target itself or not).
fn describe_reads(
    roots: &[victory_decode::root::Root],
    ps: &crate::pipeline::Shader,
    target: vk::Image,
) -> String {
    use std::fmt::Write as _;
    use victory_decode::root::Root;
    use victory_shader::{ResourceType, RootType};
    let Some(t) = ps.translated() else {
        return "untranslated".into();
    };
    let mut s = String::new();
    for u in t.used.iter() {
        let _ = write!(
            s,
            "[{:?}/{:?} slot={} off={} reg={}",
            u.kind, u.root, u.slot, u.table_offset_dwords, u.lower_bound
        );
        if u.root == RootType::Table
            && u.kind == ResourceType::Srv
            && let Some(Root::Table(table)) = roots.get(usize::from(u.slot))
        {
            match crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4)
                .as_ref()
                .and_then(crate::vkdesc::texture_of)
            {
                Some(tex) => {
                    let i = tex.texture();
                    let _ = write!(
                        s,
                        " {:?} {}x{} level={} target={}",
                        i.format,
                        i.desc.extent.width,
                        i.desc.extent.height,
                        i.first_level,
                        i.image == target
                    );
                }
                None => s.push_str(" no texture"),
            }
        }
        s.push_str("] ");
    }
    s
}

/// Formats the UI layer can be (8-bit, four channels).
fn ui_format(f: vk::Format) -> bool {
    matches!(
        f,
        vk::Format::R8G8B8A8_UNORM
            | vk::Format::R8G8B8A8_SRGB
            | vk::Format::B8G8R8A8_UNORM
            | vk::Format::B8G8R8A8_SRGB
    )
}

/// Picks the index of the full-screen 8-bit UI layer among `(format, extent,
/// first_level)` candidates. Prefers an exact size match with `target_extent`;
/// falls back to the largest full-screen UI render target (`>= 1280x720`, e.g.
/// `3840x2160` in Series X mode when outputting `2560x1440`) while ignoring
/// small LUTs/masks (e.g. `64x64`).
fn pick_ui_index(
    candidates: &[(vk::Format, [u32; 2], u32)],
    target_extent: [u32; 2],
) -> Option<usize> {
    if let Some(idx) = candidates
        .iter()
        .position(|&(fmt, ext, lvl)| ui_format(fmt) && lvl == 0 && ext == target_extent)
    {
        return Some(idx);
    }
    candidates
        .iter()
        .enumerate()
        .filter(|&(_, &(fmt, ext, lvl))| {
            ui_format(fmt) && lvl == 0 && ext[0] >= 1280 && ext[1] >= 720
        })
        .max_by_key(|&(_, &(_, ext, _))| u64::from(ext[0]) * u64::from(ext[1]))
        .map(|(i, _)| i)
}

fn pick_ui_tex(
    srvs: &[Arc<crate::vk_tex::VkTexture>],
    target_extent: [u32; 2],
) -> Option<Arc<crate::vk_tex::VkTexture>> {
    let meta: Vec<_> = srvs
        .iter()
        .map(|tx| {
            let i = tx.texture();
            (
                i.format,
                [i.desc.extent.width, i.desc.extent.height],
                i.first_level,
            )
        })
        .collect();
    pick_ui_index(&meta, target_extent).map(|i| srvs[i].clone())
}

/// Copies `src` (`GENERAL`, the fixed GPU scratch written by `HDR_UI_COMPOSITE`
/// immediately earlier in the same frame's GPU execution order) back into a
/// live title image `dst` (`GENERAL`, same extent), copies the GPU UI scratch
/// into this frame's per-frame UI ring slot if present, and transitions
/// `hudless` from `UNDEFINED` to `GENERAL` so `HDR_OUTPUT_PASS` can render the
/// HUD-less PQ picture into `hudless`.
fn record_hdr_restore_and_take(
    d: &ash::Device,
    cb: vk::CommandBuffer,
    src: &fg::Plane,
    dst: vk::Image,
    ui_copy: Option<(fg::Plane, fg::Plane)>,
    hudless: &fg::Plane,
) {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let before = [vk::MemoryBarrier2::default()
        .src_stage_mask(S::ALL_COMMANDS)
        .src_access_mask(A::MEMORY_WRITE)
        .dst_stage_mask(S::COPY)
        .dst_access_mask(A::TRANSFER_READ | A::TRANSFER_WRITE)];
    let mut img_bars = Vec::with_capacity(2);
    img_bars.push(
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(S::ALL_COMMANDS)
            .src_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)
            .dst_stage_mask(S::COLOR_ATTACHMENT_OUTPUT)
            .dst_access_mask(A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(hudless.image)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(hudless.all)
                    .level_count(1)
                    .layer_count(1),
            ),
    );
    if let Some((_, ui_dst)) = ui_copy {
        img_bars.push(
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(S::ALL_COMMANDS)
                .src_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)
                .dst_stage_mask(S::COPY)
                .dst_access_mask(A::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(ui_dst.image)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(ui_dst.all)
                        .level_count(1)
                        .layer_count(1),
                ),
        );
    }
    let layer = vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .layer_count(1);
    let region = vk::ImageCopy::default()
        .src_subresource(layer)
        .dst_subresource(layer)
        .extent(vk::Extent3D {
            width: src.extent[0],
            height: src.extent[1],
            depth: 1,
        });
    // SAFETY: a recording command buffer outside a pass (`external_foreign`,
    // which also adds a full post-barrier and re-emits all state). `src`,
    // `ui_copy` and `hudless` are ours; `dst` is a live title texture in
    // `GENERAL`.
    unsafe {
        d.cmd_pipeline_barrier2(
            cb,
            &vk::DependencyInfo::default()
                .memory_barriers(&before)
                .image_memory_barriers(&img_bars),
        );
        d.cmd_copy_image(
            cb,
            src.image,
            vk::ImageLayout::GENERAL,
            dst,
            vk::ImageLayout::GENERAL,
            &[region],
        );
        if let Some((ui_src, ui_dst)) = ui_copy {
            let ui_region = vk::ImageCopy::default()
                .src_subresource(layer)
                .dst_subresource(layer)
                .extent(vk::Extent3D {
                    width: ui_dst.extent[0],
                    height: ui_dst.extent[1],
                    depth: 1,
                });
            d.cmd_copy_image(
                cb,
                ui_src.image,
                vk::ImageLayout::GENERAL,
                ui_dst.image,
                vk::ImageLayout::GENERAL,
                &[ui_region],
            );
        }
    }
}

/// Which DLSS Frame Generation hook pass a draw belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FgPass {
    /// SDR interface composite (`a78d088fa55aa495`): copy back buffer + UI
    /// before the draw.
    SdrComposite,
    /// HDR10 UI composite (`PS_BlitUISDRToBackbuffer`): copy HUD-less linear
    /// HDR scene + SDR UI before the draw.
    HdrUiComposite,
    /// HDR10 final ACES/PQ pass (`PS_BlitHDRACES`): after the real draw,
    /// restore the HUD-less linear scene and re-render into our PQ HUD-less
    /// plane.
    HdrOutput,
}

impl Side {
    /// Which frame-generation pass the draw about to be recorded is, if any
    /// (a plain full-screen triangle into one colour target, no depth).
    pub(super) fn fg_pass(&self, draw: &super::Draw) -> Option<FgPass> {
        if !matches!(
            draw,
            super::Draw::Plain {
                vertices: 3,
                instances: 1,
                ..
            }
        ) || self.targets.colors.len() != 1
            || self.targets.depth.is_some()
        {
            return None;
        }
        let shaders = crate::pipeline::shaders_of(self.pipeline as crate::object::This);
        let (Some(vs), Some(ps)) = (shaders.first(), shaders.get(1)) else {
            return None;
        };
        if fg::is_composite(&vs.hash, &ps.hash) {
            Some(FgPass::SdrComposite)
        } else if fg::is_hdr_ui_composite(&vs.hash, &ps.hash) {
            Some(FgPass::HdrUiComposite)
        } else if fg::is_hdr_output_pass(&vs.hash, &ps.hash) {
            Some(FgPass::HdrOutput)
        } else {
            None
        }
    }

    /// Before the HDR10 UI composite (`PS_BlitUISDRToBackbuffer`): save the
    /// HUD-less linear HDR scene target and the sampled SDR UI layer so
    /// [`Self::fg_after_hdr_output`] can re-run `PS_BlitHDRACES` without UI.
    pub(super) fn fg_on_hdr_ui_composite(&mut self) {
        self.flush_deferred();
        if self.failed.is_some() || !matches!(self.phase, Phase::Open(_)) {
            return;
        }
        let b = self.b;
        let (Some(t), Some(note)) = (self.targets.colors.first(), self.targets.notes.first())
        else {
            return;
        };
        if t.mip != 0 || t.first_layer != 0 || t.layers != 1 {
            sl::once!(
                warn,
                "DLSS-G: HDR10 UI composite target is not a plain image; skipped"
            );
            return;
        }
        let scene = fg::CopyFrom {
            image: t.image,
            format: t.format,
            extent: [t.extent.width, t.extent.height],
            aspect: vk::ImageAspectFlags::COLOR,
        };
        let scene_id = note.id;
        let shaders = crate::pipeline::shaders_of(self.pipeline as crate::object::This);
        let srvs = shaders
            .get(1)
            .and_then(|ps| super::srv_textures(&self.roots[0], ps))
            .unwrap_or_default();
        let ui_tex = pick_ui_tex(&srvs, scene.extent);
        let ui_held = ui_tex.as_ref().map(Held::new);
        let ui = ui_held.as_ref().map(|h| fg::CopyFrom {
            image: h.snap.image,
            format: h.snap.format,
            extent: [h.snap.desc.extent.width, h.snap.desc.extent.height],
            aspect: vk::ImageAspectFlags::COLOR,
        });
        if ui.is_none() {
            sl::once!(
                warn,
                vs = shaders.first().map(|s| s.hash.as_str()).unwrap_or(""),
                ps = shaders.get(1).map(|s| s.hash.as_str()).unwrap_or(""),
                target = format_args!("{:?} {}x{}", t.format, t.extent.width, t.extent.height),
                reads = %shaders
                    .get(1)
                    .map(|ps| describe_reads(&self.roots[0], ps, t.image))
                    .unwrap_or_default(),
                "DLSS-G: HDR10 UI composite sampled no 8-bit UI layer (said once)"
            );
        }
        let Some((sc, u)) = fg::hdr_ui_scratch_planes(b, &scene, scene_id, ui.as_ref()) else {
            return;
        };
        sl::once!(
            info,
            scene_format = ?scene.format,
            width = scene.extent[0],
            height = scene.extent[1],
            ui = ?ui.as_ref().map(|u| u.format),
            ui_extent = ?ui.as_ref().map(|u| u.extent),
            "DLSS-G: HDR10 UI composite seen: saving HUD-less linear scene and UI"
        );
        if let Some(h) = ui_held {
            if !self.holds.iter().any(|x| Arc::ptr_eq(&x.snap, &h.snap)) {
                self.holds.push(h);
            }
        }
        let dev = &b.dev.device;
        if let Phase::Open(rec) = &mut self.phase {
            rec.external_foreign(|cb| {
                record_copy(dev, cb, &scene, &sc);
                if let (Some(src), Some(dst)) = (&ui, &u) {
                    record_copy(dev, cb, src, dst);
                }
            });
        }
    }

    /// After the real HDR10 output pass (`PS_BlitHDRACES`) writes the PQ back
    /// buffer: restore the HUD-less linear scene saved at
    /// [`Self::fg_on_hdr_ui_composite`] and re-run the exact same draw into
    /// our PQ HUD-less image.
    pub(super) fn fg_after_hdr_output(
        &mut self,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        if self.failed.is_some()
            || self.last_gfx_bind.is_none()
            || !matches!(self.phase, Phase::Open(_))
        {
            return;
        }
        let b = self.b;
        let (Some(old_target), Some(note)) = (
            self.targets.colors.first().copied(),
            self.targets.notes.first(),
        ) else {
            return;
        };
        if old_target.mip != 0 || old_target.first_layer != 0 || old_target.layers != 1 {
            return;
        }
        let shaders = crate::pipeline::shaders_of(self.pipeline as crate::object::This);
        let srvs = shaders
            .get(1)
            .and_then(|ps| super::srv_textures(&self.roots[0], ps))
            .unwrap_or_default();
        let candidates: Vec<(u64, vk::Format, [u32; 2], Arc<crate::vk_tex::VkTexture>)> = srvs
            .into_iter()
            .filter_map(|tx| {
                let i = tx.texture();
                (i.desc.extent.width == old_target.extent.width
                    && i.desc.extent.height == old_target.extent.height
                    && i.first_level == 0)
                    .then(|| {
                        (
                            u64::from(tx.texture_id().0),
                            i.format,
                            [i.desc.extent.width, i.desc.extent.height],
                            tx.clone(),
                        )
                    })
            })
            .collect();
        let cand_keys: Vec<(u64, vk::Format, [u32; 2])> = candidates
            .iter()
            .map(|&(id, fmt, ext, _)| (id, fmt, ext))
            .collect();
        let target = fg::CopyFrom {
            image: old_target.image,
            format: old_target.format,
            extent: [old_target.extent.width, old_target.extent.height],
            aspect: vk::ImageAspectFlags::COLOR,
        };
        let Some((saved_scene, ui_copy, hudless, matched_id)) =
            fg::hdr_output_scratch_and_hudless(b, &target, note.id, &cand_keys)
        else {
            sl::once!(
                warn,
                target_id = note.id,
                ?cand_keys,
                "DLSS-G: HDR10 output pass saw no HDR10 GPU scratch image yet (said once)"
            );
            return;
        };
        let Some((_, _, _, scene_tex)) = candidates
            .into_iter()
            .find(|(id, _, _, _)| *id == matched_id)
        else {
            return;
        };
        let scene_held = Held::new(&scene_tex);
        let scene_image = scene_held.snap.image;
        if !self
            .holds
            .iter()
            .any(|x| Arc::ptr_eq(&x.snap, &scene_held.snap))
        {
            self.holds.push(scene_held);
        }
        sl::once!(
            info,
            target_format = ?old_target.format,
            scene_format = ?saved_scene.format,
            width = old_target.extent.width,
            height = old_target.extent.height,
            ui = ui_copy.is_some(),
            "DLSS-G: HDR10 output pass hooked: rendering HUD-less PQ picture from GPU scratch for frame generation"
        );
        let dev = &b.dev.device;
        let hudless_target = victory_vk::list::ColorTarget {
            view: hudless.view,
            image: hudless.image,
            ..old_target
        };
        self.targets.colors[0] = hudless_target;
        if let Phase::Open(rec) = &mut self.phase {
            rec.external_foreign(|cb| {
                record_hdr_restore_and_take(dev, cb, &saved_scene, scene_image, ui_copy, &hudless);
            });
            rec.set_targets(&self.targets.colors, self.targets.depth);
            rec.draw(vertices, instances, first, first_instance);
            self.targets.colors[0] = old_target;
            rec.set_targets(&self.targets.colors, self.targets.depth);
        } else {
            self.targets.colors[0] = old_target;
        }
    }

    /// Before the interface composite: the back buffer (the picture without
    /// the HUD) and the UI layer (the composite's sampled texture of the
    /// target's size) copied into frame generation's ring.
    pub(super) fn fg_on_composite(&mut self) {
        self.flush_deferred();
        if self.failed.is_some() || !matches!(self.phase, Phase::Open(_)) {
            return;
        }
        let b = self.b;
        let (Some(t), Some(note)) = (self.targets.colors.first(), self.targets.notes.first())
        else {
            return;
        };
        if t.mip != 0 || t.first_layer != 0 || t.layers != 1 {
            sl::once!(
                warn,
                "DLSS-G: the composite's target is not a plain image; no HUD-less copy"
            );
            return;
        }
        let target = fg::CopyFrom {
            image: t.image,
            format: t.format,
            extent: [t.extent.width, t.extent.height],
            aspect: vk::ImageAspectFlags::COLOR,
        };
        let target_id = note.id;
        // The UI layer: the pixel shader's sampled textures, the first of
        // the target's size in an 8-bit four-channel format.
        let shaders = crate::pipeline::shaders_of(self.pipeline as crate::object::This);
        let srvs = shaders
            .get(1)
            .and_then(|ps| super::srv_textures(&self.roots[0], ps))
            .unwrap_or_default();
        let ui_tex = pick_ui_tex(&srvs, target.extent);
        let ui_held = ui_tex.as_ref().map(Held::new);
        let ui = ui_held.as_ref().map(|h| fg::CopyFrom {
            image: h.snap.image,
            format: h.snap.format,
            extent: [h.snap.desc.extent.width, h.snap.desc.extent.height],
            aspect: vk::ImageAspectFlags::COLOR,
        });
        if ui.is_none() {
            sl::once!(
                warn,
                vs = shaders.first().map(|s| s.hash.as_str()).unwrap_or(""),
                ps = shaders.get(1).map(|s| s.hash.as_str()).unwrap_or(""),
                target = format_args!("{:?} {}x{}", t.format, t.extent.width, t.extent.height),
                reads = %shaders
                    .get(1)
                    .map(|ps| describe_reads(&self.roots[0], ps, t.image))
                    .unwrap_or_default(),
                "DLSS-G: the composite samples no UI layer (through a table): the generated frames are shown without the HUD (said once)"
            );
        }
        let Some((h, u)) = fg::composite_slots(b, &target, target_id, ui.as_ref()) else {
            return;
        };
        sl::once!(
            info,
            target_format = ?target.format,
            width = target.extent[0],
            height = target.extent[1],
            ui = ?ui.as_ref().map(|u| u.format),
            ui_extent = ?ui.as_ref().map(|u| u.extent),
            "DLSS-G: the first interface composite seen: HUD-less and UI copies taken from here"
        );
        if let Some(h) = ui_held {
            if !self.holds.iter().any(|x| Arc::ptr_eq(&x.snap, &h.snap)) {
                self.holds.push(h);
            }
        }
        let dev = &b.dev.device;
        if let Phase::Open(rec) = &mut self.phase {
            rec.external_foreign(|cb| {
                record_copy(dev, cb, &target, &h);
                if let (Some(src), Some(dst)) = (&ui, &u) {
                    record_copy(dev, cb, src, dst);
                }
            });
        }
    }

    /// At the upscale (DLSS SR or RR records next): the depth and motion
    /// vectors copied into frame generation's ring, the camera noted.
    pub(super) fn record_fg_inputs(&mut self, up: &Upscale) {
        if !fg::taking() {
            return;
        }
        self.flush_deferred();
        if self.failed.is_some() {
            return;
        }
        let b = self.b;
        let wanted = |i: usize| i == sl::DEPTH || i == sl::MOTION;
        let Ok(snaps) = self.upscale_textures(up, wanted) else {
            return;
        };
        let (Some(dt), Some(mt)) = (snaps[sl::DEPTH].clone(), snaps[sl::MOTION].clone()) else {
            sl::once!(
                info,
                "DLSS-G: an upscale without depth or motion vectors: not taken"
            );
            return;
        };
        let cam = up.camera;
        let render = cam.render;
        let msize = cam.motion_size();
        let fits = |t: &crate::vk_tex::TexImage, s: [u32; 2]| {
            t.first_level == 0
                && t.desc.samples == vk::SampleCountFlags::TYPE_1
                && t.desc.extent.width >= s[0]
                && t.desc.extent.height >= s[1]
                && s[0] > 0
                && s[1] > 0
        };
        if !fits(&dt, render) || !fits(&mt, msize) {
            sl::once!(
                warn,
                "DLSS-G: the upscale's depth or motion vectors are smaller than their sizes"
            );
            return;
        }
        let depth = fg::CopyFrom {
            image: dt.image,
            format: dt.format,
            extent: render,
            aspect: aspects_of(dt.format),
        };
        let mv = fg::CopyFrom {
            image: mt.image,
            format: mt.format,
            extent: msize,
            aspect: aspects_of(mt.format),
        };
        let (jm, mm) = sl::multipliers();
        let Some((dp, mp)) = fg::upscale_slots(b, &depth, &mv, cam, jm, mm) else {
            return;
        };
        for i in [sl::DEPTH, sl::MOTION] {
            super::alias_read_note(&mut self.alias, &mut self.holds, up.resources[i].0);
        }
        sl::once!(
            info,
            depth = ?depth.format,
            motion = ?mv.format,
            render = ?render,
            motion_size = ?msize,
            "DLSS-G: the first upscale's depth and motion vectors taken"
        );
        let dev = &b.dev.device;
        if let Phase::Open(rec) = &mut self.phase {
            rec.external_foreign(|cb| {
                record_copy(dev, cb, &depth, &dp);
                record_copy(dev, cb, &mv, &mp);
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pick_ui_index_prefers_exact_and_falls_back_to_scaled_fullscreen_ui() {
        let lut = (vk::Format::R16_UNORM, [64, 64], 0);
        let small_rgba = (vk::Format::R8G8B8A8_UNORM, [256, 256], 0);
        let ui_4k = (vk::Format::R8G8B8A8_UNORM, [3840, 2160], 0);
        let ui_1440 = (vk::Format::R8G8B8A8_UNORM, [2560, 1440], 0);
        let ui_mip1 = (vk::Format::R8G8B8A8_UNORM, [3840, 2160], 1);

        // Series X 1440p HDR10: 64x64 LUT + 3840x2160 UI SRV -> picks 4K UI.
        assert_eq!(pick_ui_index(&[lut, ui_4k], [2560, 1440]), Some(1));
        // Exact target match wins over a larger 4K candidate.
        assert_eq!(pick_ui_index(&[lut, ui_4k, ui_1440], [2560, 1440]), Some(2));
        // Small RGBA textures and non-zero mip levels are rejected.
        assert_eq!(
            pick_ui_index(&[lut, small_rgba, ui_mip1], [2560, 1440]),
            None
        );
    }
}
