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

/// Records `src` (its region of `dst`'s size from the origin, mip 0, layer
/// 0) copied into `dst`, what was written before seen, `dst` from
/// `UNDEFINED`.
fn record_copy(d: &ash::Device, cb: vk::CommandBuffer, src: &fg::CopyFrom, dst: &fg::Plane) {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let before = [vk::MemoryBarrier2::default()
        .src_stage_mask(S::ALL_COMMANDS)
        .src_access_mask(A::MEMORY_WRITE)
        .dst_stage_mask(S::COPY)
        .dst_access_mask(A::TRANSFER_READ)];
    let take = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(S::ALL_COMMANDS)
        .src_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)
        .dst_stage_mask(S::COPY)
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
    let region = vk::ImageCopy::default()
        .src_subresource(layer)
        .dst_subresource(layer)
        .extent(vk::Extent3D {
            width: dst.extent[0],
            height: dst.extent[1],
            depth: 1,
        });
    let after = [vk::MemoryBarrier2::default()
        .src_stage_mask(S::COPY)
        .src_access_mask(A::TRANSFER_WRITE)
        .dst_stage_mask(S::ALL_COMMANDS)
        .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)];
    // SAFETY: a recording command buffer outside a pass; `src` is live and
    // in GENERAL, at least `dst`'s size; `dst` is ours.
    unsafe {
        d.cmd_pipeline_barrier2(
            cb,
            &vk::DependencyInfo::default()
                .memory_barriers(&before)
                .image_memory_barriers(&take),
        );
        d.cmd_copy_image(
            cb,
            src.image,
            vk::ImageLayout::GENERAL,
            dst.image,
            vk::ImageLayout::GENERAL,
            &[region],
        );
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

impl Side {
    /// Whether the draw about to be recorded is the interface composite
    /// (a plain full-screen triangle into one colour target, no depth, of
    /// the composite's shaders).
    pub(super) fn fg_is_composite(&self, draw: &super::Draw) -> bool {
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
            return false;
        }
        let shaders = crate::pipeline::shaders_of(self.pipeline as crate::object::This);
        let (Some(vs), Some(ps)) = (shaders.first(), shaders.get(1)) else {
            return false;
        };
        if fg::is_hdr_output_pass(&vs.hash, &ps.hash) {
            sl::once!(
                warn,
                vs = vs.hash.as_str(),
                ps = ps.hash.as_str(),
                "DLSS-G: HDR10 output: the title draws the scene and its UI in one pass here, so there is no picture without the HUD to copy; frame generation stays off in HDR10 (frames shown as made; said once)"
            );
            return false;
        }
        fg::is_composite(&vs.hash, &ps.hash)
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
        let ui_tex: Option<Arc<crate::vk_tex::VkTexture>> = srvs.into_iter().find(|tx| {
            let i = tx.texture();
            ui_format(i.format)
                && i.desc.extent.width == t.extent.width
                && i.desc.extent.height == t.extent.height
                && i.first_level == 0
        });
        let ui_held = ui_tex.as_ref().map(Held::new);
        let ui = ui_held.as_ref().map(|h| fg::CopyFrom {
            image: h.snap.image,
            format: h.snap.format,
            extent: [t.extent.width, t.extent.height],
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
                "DLSS-G: the composite samples no UI layer of the target's size (through a table): the generated frames are shown without the HUD (said once)"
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
