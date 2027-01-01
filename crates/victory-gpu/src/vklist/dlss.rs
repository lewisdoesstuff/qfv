//! DLSS Super Resolution (`crate::streamline`) recorded where the title's
//! FidelityFX upscale dispatch was, and the plain scaling a context the
//! title's FidelityFX cannot serve gets instead.
//!
//! Every title image is in `GENERAL`. For the evaluation the inputs go to
//! `SHADER_READ_ONLY_OPTIMAL` and the output stays in `GENERAL` (what
//! each `sl::Resource::state` says), then all of them come back to
//! `GENERAL` with a full barrier. Streamline records NGX's dispatches with
//! its own pipelines and descriptor sets, and CL state tracking is off, so
//! the recorder sets its state again after it
//! (`Recorder::external_foreign`).
//!
//! An R9G9B9E5 output (`DXGI_FORMAT_R9G9B9E5_SHAREDEXP`, kept as
//! `E5B9G9R9_UFLOAT_PACK32` because the title aliases it with `R32_UINT`
//! compute writes) has no storage or blit-destination support on the
//! cards: DLSS (or the plain scaling) writes an `R16G16B16A16_SFLOAT`
//! scratch of the output's size instead (`streamline::record::scratch`,
//! taken from `UNDEFINED` at each use), and `victory_vk::list::rgb9e5`'s
//! program packs it into the output through an `R32_UINT` storage view
//! (the image is made mutable listing `R32_UINT`, `fmt::view_family`),
//! bit-exact to the shared-exponent spec.

use std::sync::Arc;

use ash::vk;
use ash::vk::Handle;

use super::{Held, Phase, Side, copies::aspects_of};
use crate::object::This;
use crate::streamline::{self as sl, Upscale, abi, plan};
use crate::vk_tex::{TexImage, TexKey, VkTexture};

/// What DLSS is given, in Streamline's order: the upscaling's input, the
/// buffer type and the size it covers.
fn kinds(up: &Upscale) -> [(usize, u32, [u32; 2]); 6] {
    let c = &up.camera;
    [
        (sl::COLOUR, abi::BUFFER_SCALING_INPUT_COLOR, c.render),
        (sl::DEPTH, abi::BUFFER_DEPTH, c.render),
        (sl::MOTION, abi::BUFFER_MOTION_VECTORS, c.motion_size()),
        (sl::EXPOSURE, abi::BUFFER_EXPOSURE, [1, 1]),
        (sl::REACTIVE, abi::BUFFER_BIAS_CURRENT_COLOR_HINT, c.render),
        (sl::OUTPUT, abi::BUFFER_SCALING_OUTPUT_COLOR, c.output),
    ]
}

/// The vk texture of a title texture an upscaling names (made at its first
/// use, as copies make theirs; flagged as named outside any heap slot).
fn texture_of(resource: usize) -> Result<Arc<VkTexture>, &'static str> {
    let (data, desc) = crate::resource::texture_memory(resource as This)
        .ok_or("an upscaling texture is not a texture")?;
    crate::vk_tex::register();
    crate::vk_tex::global()
        .get_or_create(
            TexKey::Resource(resource),
            &desc.plain(),
            data as usize as u64,
        )
        .inspect(|t| {
            t.note_copy_src();
        })
        .map_err(|e| {
            sl::once!(warn, error = ?e, "DLSS: no Vulkan texture for an upscaling texture");
            "no Vulkan texture for an upscaling texture"
        })
}

/// The `VkImageCreateFlags` the image was made with (`victory_vk::tex`).
pub(super) fn create_flags(t: &TexImage) -> vk::ImageCreateFlags {
    let mut flags = vk::ImageCreateFlags::empty();
    if !victory_vk::fmt::view_family(t.desc.dxgi).is_empty() {
        flags |= vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
    }
    if t.alias().is_some() {
        flags |= vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::ALIAS;
    }
    flags
}

/// Whether the card can do `features` with `format` (optimal tiling).
pub(super) fn format_can(
    b: &victory_vk::backend::Backend,
    format: vk::Format,
    features: vk::FormatFeatureFlags,
) -> bool {
    // SAFETY: a plain query of the device's physical device.
    let p = unsafe {
        b.dev
            .instance
            .get_physical_device_format_properties(b.dev.pdev, format)
    };
    p.optimal_tiling_features.contains(features)
}

/// A whole-image layout change, every other access ordered too.
pub(super) fn layout_barrier(
    t: &TexImage,
    from: vk::ImageLayout,
    to: vk::ImageLayout,
) -> vk::ImageMemoryBarrier2<'static> {
    image_barrier(t.image, aspects_of(t.format), from, to)
}

pub(super) fn image_barrier(
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    from: vk::ImageLayout,
    to: vk::ImageLayout,
) -> vk::ImageMemoryBarrier2<'static> {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(S::ALL_COMMANDS)
        .src_access_mask(A::MEMORY_WRITE)
        .dst_stage_mask(S::ALL_COMMANDS)
        .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)
        .old_layout(from)
        .new_layout(to)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(aspect)
                .base_mip_level(0)
                .level_count(vk::REMAINING_MIP_LEVELS)
                .base_array_layer(0)
                .layer_count(vk::REMAINING_ARRAY_LAYERS),
        )
}

/// The scratch image from `UNDEFINED` (its last contents are not wanted)
/// to `GENERAL`, after everything before (the last packing read it).
pub(super) fn scratch_barrier(s: &sl::record::Scratch) -> vk::ImageMemoryBarrier2<'static> {
    image_barrier(
        s.image,
        vk::ImageAspectFlags::COLOR,
        vk::ImageLayout::UNDEFINED,
        vk::ImageLayout::GENERAL,
    )
}

/// `VICTORY_DLSS_PROBE=1`: `src` (in GENERAL; its region of `dst`'s size
/// from the origin) copied into the probe image `dst`, everything written
/// before seen.
fn probe_copy(dev: &ash::Device, cb: vk::CommandBuffer, src: vk::Image, dst: &sl::record::Scratch) {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let before = [vk::MemoryBarrier2::default()
        .src_stage_mask(S::ALL_COMMANDS)
        .src_access_mask(A::MEMORY_WRITE)
        .dst_stage_mask(S::ALL_COMMANDS)
        .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)];
    let take = [scratch_barrier(dst)];
    let layer = vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .layer_count(1);
    let region = vk::ImageCopy::default()
        .src_subresource(layer)
        .dst_subresource(layer)
        .extent(vk::Extent3D {
            width: dst.extent[0],
            height: dst.extent[1],
            depth: 1,
        });
    // SAFETY: a recording command buffer; `src` is live and in GENERAL, at
    // least `dst`'s size; `dst` is ours.
    unsafe {
        dev.cmd_pipeline_barrier2(
            cb,
            &vk::DependencyInfo::default()
                .memory_barriers(&before)
                .image_memory_barriers(&take),
        );
        dev.cmd_copy_image(
            cb,
            src,
            vk::ImageLayout::GENERAL,
            dst.image,
            vk::ImageLayout::GENERAL,
            &[region],
        );
    }
}

/// What the scratch's writer wrote, seen by the packing program (which
/// also writes the output: after everything before).
pub(super) fn before_packing() -> vk::MemoryBarrier2<'static> {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    vk::MemoryBarrier2::default()
        .src_stage_mask(S::ALL_COMMANDS)
        .src_access_mask(A::MEMORY_WRITE)
        .dst_stage_mask(S::COMPUTE_SHADER)
        .dst_access_mask(A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE)
}

/// Whether `out` (R9G9B9E5, which the cards can't store to) can be
/// written through the scratch and the packing program: an `R32_UINT`
/// storage view of it is legal (made mutable listing it, with storage
/// usage) and the program and the scratch's format are there. `Ok(false)`:
/// not an R9G9B9E5 output.
pub(super) fn packs_rgb9e5(
    b: &'static victory_vk::backend::Backend,
    out: &TexImage,
) -> Result<bool, &'static str> {
    if out.format != vk::Format::E5B9G9R9_UFLOAT_PACK32 {
        return Ok(false);
    }
    if !out.desc.usage.contains(vk::ImageUsageFlags::STORAGE)
        || !victory_vk::fmt::view_family(out.desc.dxgi).contains(&vk::Format::R32_UINT)
        || !create_flags(out).contains(vk::ImageCreateFlags::MUTABLE_FORMAT)
    {
        return Err("the R9G9B9E5 output has no R32_UINT storage view to pack into");
    }
    if !format_can(
        b,
        vk::Format::R32_UINT,
        vk::FormatFeatureFlags::STORAGE_IMAGE,
    ) || !format_can(
        b,
        sl::record::Scratch::FORMAT,
        vk::FormatFeatureFlags::STORAGE_IMAGE | vk::FormatFeatureFlags::BLIT_DST,
    ) {
        return Err("the card cannot store R32_UINT or R16G16B16A16_SFLOAT");
    }
    if !victory_vk::list::rgb9e5::rgb9e5_pack_ok(&b.dev) {
        return Err("no R9G9B9E5 packing program (push descriptors)");
    }
    Ok(true)
}

/// An upscaling refused for `why`, logged once per reason with the
/// output's format, usage and size when it was known.
pub(super) fn refused(
    what: &str,
    why: &'static str,
    out: Option<(vk::Format, vk::ImageUsageFlags, [u32; 2])>,
) {
    static SEEN: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.contains(&why) {
        return;
    }
    seen.push(why);
    drop(seen);
    match out {
        Some((format, usage, size)) => {
            tracing::warn!(
                ?format,
                ?usage,
                ?size,
                "{what}: the upscaling was not recorded: {why}"
            );
        }
        None => tracing::warn!("{what}: the upscaling was not recorded: {why}"),
    }
}

/// The output's format, usage and size, for [`refused`].
fn described(t: &TexImage) -> (vk::Format, vk::ImageUsageFlags, [u32; 2]) {
    (
        t.format,
        t.desc.usage,
        [t.desc.extent.width, t.desc.extent.height],
    )
}

pub(super) fn full_barrier() -> vk::MemoryBarrier2<'static> {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    vk::MemoryBarrier2::default()
        .src_stage_mask(S::ALL_COMMANDS)
        .src_access_mask(A::MEMORY_WRITE)
        .dst_stage_mask(S::ALL_COMMANDS)
        .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)
}

impl Side {
    /// The upscaling's textures, held by the list at the images recorded
    /// against (WP-20b): the inputs DLSS reads and the output.
    pub(super) fn upscale_textures(
        &mut self,
        up: &Upscale,
        wanted: impl Fn(usize) -> bool,
    ) -> Result<[Option<Arc<TexImage>>; 7], &'static str> {
        let mut snaps: [Option<Arc<TexImage>>; 7] = Default::default();
        for (i, snap) in snaps.iter_mut().enumerate() {
            if !wanted(i) {
                continue;
            }
            let held = Held::new(&texture_of(up.resources[i].0)?);
            let s = held.snap.clone();
            if !self.holds.iter().any(|h| Arc::ptr_eq(&h.snap, &s)) {
                self.holds.push(held);
            }
            *snap = Some(s);
        }
        Ok(snaps)
    }

    /// The output is written here: noted as the copies note theirs (the
    /// alias pool's ownership, the card-copy mark, the texback readback).
    pub(super) fn upscale_written(
        &mut self,
        resource: usize,
        dt: &Arc<TexImage>,
        kind: u8,
    ) -> Result<(), &'static str> {
        let Side {
            phase, alias, back, ..
        } = self;
        let Phase::Open(rec) = phase else {
            return Err("the list is not recording");
        };
        super::flip::note_copy(u64::from(dt.id.0));
        crate::vk_tex::global().note_card_copy(dt.id);
        super::alias_use(alias, rec, dt, kind);
        if crate::texback::any()
            && let Some(t) = crate::vk_tex::global().lookup(&TexKey::Resource(resource))
        {
            crate::vk_texback::note(back, &t);
        }
        Ok(())
    }

    /// DLSS records the upscaling `up` here, in place of the title's
    /// FidelityFX dispatch. An error leaves the list as it was for the
    /// title's own dispatch (at most a barrier more).
    pub(crate) fn record_dlss(&mut self, up: &Upscale) -> Result<(), &'static str> {
        // DLSS Frame Generation: this frame's depth and motion vectors (and
        // camera), before the upscale reads them.
        self.record_fg_inputs(up);
        // Wave C: Ray Reconstruction first, when its switch is on and the
        // gate finds guides and a camera; SR otherwise. Neither runs while
        // the other's resources go (`streamline::switch`).
        use sl::switch::{Feature, Go, Want};
        let mut inputs = None;
        let want = if sl::rr_armed() {
            match sl::rr::gate(up, crate::frame::current()) {
                sl::rr::Gated::Rr(ri) => {
                    inputs = Some(ri);
                    Want::Rr
                }
                sl::rr::Gated::Sr(_) => Want::RrMissed,
                sl::rr::Gated::Paused => Want::Sr,
            }
        } else {
            Want::Sr
        };
        let (go, held) = sl::turn(up, want);
        // Held from here to the end of the list's last execution, even if
        // the recording fails half way.
        if let Some(held) = held {
            self.rr_keep.push(held);
        }
        match (go, &inputs) {
            (Go::Bridge | Go::Nothing, _) => return self.record_upscale_blit(up),
            (Go::Evaluate(Feature::Rr), Some(ri)) => {
                let r = self.record_rr(up, ri);
                sl::rr_result(r.is_ok());
                return match r {
                    Ok(()) => Ok(()),
                    Err(why) => {
                        refused("DLSS RR", why, None);
                        // SR is not made beside RR for one upscaling.
                        self.record_upscale_blit(up)
                    }
                };
            }
            _ => {}
        }
        let mut out = None;
        let r = self.record_dlss_on(up, &mut out);
        if let Err(why) = r {
            refused("DLSS", why, out);
        }
        r
    }

    /// [`Self::record_dlss`]; `described` gets the output's format, usage
    /// and size once they are known.
    fn record_dlss_on(
        &mut self,
        up: &Upscale,
        described_out: &mut Option<(vk::Format, vk::ImageUsageFlags, [u32; 2])>,
    ) -> Result<(), &'static str> {
        // What the recording deferred (structure builds, depth twins) goes
        // in first: DLSS may read it.
        self.flush_deferred();
        if self.failed.is_some() {
            return Err("the list's recording had failed");
        }
        let b = self.b;
        // Wave C: the title's `0x108` mask, when it is there and not the
        // reactive mask, is merged with the reactive mask into a binary bias
        // mask of ours (`mask_combine`), given as tag 29 in its place.
        let combine = super::rr::transparency_distinct(up)
            && crate::toggled!("VICTORY_DLSS_MASK_COMBINE", on)
            && victory_vk::list::rr_guides::mask_combine_ok(&b.dev);
        let used =
            |i: usize| i == sl::OUTPUT || sl::used(up, i) || (combine && i == sl::TRANSPARENCY);
        let snaps = self.upscale_textures(up, used)?;
        let get = |i: usize| snaps[i].as_ref();
        let out = get(sl::OUTPUT).ok_or("no output")?;
        *described_out = Some(described(out));
        let cam = &up.camera;
        for &(i, _, size) in &kinds(up) {
            let Some(t) = get(i) else {
                continue;
            };
            let e = t.desc.extent;
            if t.first_level != 0 || t.desc.samples != vk::SampleCountFlags::TYPE_1 {
                return Err("an upscaling texture is multisampled or lacks its first level");
            }
            if e.width < size[0] || e.height < size[1] {
                return Err("an upscaling texture is smaller than the size it is to cover");
            }
            if i != sl::OUTPUT {
                if Arc::ptr_eq(t, out) || t.image == out.image {
                    return Err("an input of the upscaling is its output");
                }
                if !t.desc.usage.contains(vk::ImageUsageFlags::SAMPLED) {
                    return Err("an input of the upscaling cannot be sampled");
                }
            }
        }
        // An R9G9B9E5 output (which the cards can't store to) is written
        // through an RGBA16F scratch, packed into it after the evaluation.
        let scratch = if packs_rgb9e5(b, out)? {
            Some(sl::record::scratch(b, out, self.queue)?)
        } else if aspects_of(out.format) != vk::ImageAspectFlags::COLOR
            || !out.desc.usage.contains(vk::ImageUsageFlags::STORAGE)
            || !format_can(b, out.format, vk::FormatFeatureFlags::STORAGE_IMAGE)
        {
            return Err("the upscaling's output cannot be written by a shader");
        } else {
            None
        };
        let packed_view = match scratch {
            Some(_) => Some(sl::record::view_as(
                b,
                out,
                vk::Format::R32_UINT,
                vk::ImageAspectFlags::COLOR,
                vk::ImageUsageFlags::STORAGE,
            )?),
            None => None,
        };
        // Inputs read here: noted as the barriers note reads (the alias pool).
        for &(i, _, _) in &kinds(up) {
            if i != sl::OUTPUT && get(i).is_some() {
                super::alias_read_note(&mut self.alias, &mut self.holds, up.resources[i].0);
            }
        }
        self.upscale_written(
            up.resources[sl::OUTPUT].0,
            out,
            crate::vk_alias_own::kind::UAV,
        )?;
        // Wave C: the merged bias mask's image, views and push block.
        let merged = match (combine, get(sl::TRANSPARENCY)) {
            (true, Some(t)) => {
                let bias = sl::rr_images::bias_image(b, cam.render)?;
                let sampled = |t: &Arc<TexImage>| {
                    crate::streamline::record::view(
                        b,
                        t,
                        vk::ImageAspectFlags::COLOR,
                        vk::ImageUsageFlags::SAMPLED,
                    )
                };
                let tv = sampled(t)?;
                let reactive = get(sl::REACTIVE);
                let rv = match reactive {
                    Some(r) => sampled(r)?,
                    None => tv,
                };
                use victory_vk::list::rr_guides as g;
                let mut flags = 0;
                if super::rr::has_alpha(t.format) {
                    flags |= g::M_TRANSP_ALPHA;
                }
                if reactive.is_none() {
                    flags |= g::M_NO_REACTIVE;
                }
                let r_ext =
                    reactive.map_or([1, 1], |r| [r.desc.extent.width, r.desc.extent.height]);
                let push = g::MaskPush {
                    size: cam.render,
                    r_max: r_ext.map(|v| v.saturating_sub(1)),
                    t_max: [t.desc.extent.width, t.desc.extent.height].map(|v| v.saturating_sub(1)),
                    flags,
                };
                super::alias_read_note(
                    &mut self.alias,
                    &mut self.holds,
                    up.resources[sl::TRANSPARENCY].0,
                );
                sl::once!(
                    info,
                    transparency = ?t.format,
                    alpha = flags & g::M_TRANSP_ALPHA != 0,
                    reactive = reactive.is_some(),
                    "DLSS: the title's 0x108 mask is there and distinct: SR's bias mask (tag 29) is it merged with the reactive mask (VICTORY_DLSS_MASK_COMBINE=0: the reactive mask alone)"
                );
                Some((
                    bias,
                    g::MaskBinds {
                        reactive: rv,
                        transparency: tv,
                        mask_out: Default::default(),
                    },
                    push,
                ))
            }
            _ => None,
        };

        // The resources and tags, each image with a view Streamline reads
        // (or writes) through.
        let mut resources: Vec<(abi::Resource, u32, [u32; 2])> = Vec::new();
        let mut formats = Vec::new();
        for &(i, kind, size) in &kinds(up) {
            let Some(t) = get(i) else {
                continue;
            };
            if i == sl::OUTPUT
                && let Some(s) = &scratch
            {
                // DLSS writes the scratch (GENERAL, as the output would be).
                formats.push(sl::record::Scratch::FORMAT.as_raw());
                resources.push((
                    abi::Resource::vk_image(
                        s.image.as_raw(),
                        s.memory.as_raw(),
                        s.view.as_raw(),
                        plan::output_layout(up.resources[i].1),
                        s.extent,
                        sl::record::Scratch::FORMAT.as_raw() as u32,
                        1,
                        1,
                        0,
                        sl::record::Scratch::USAGE.as_raw(),
                    ),
                    kind,
                    size,
                ));
                continue;
            }
            let (aspect, usage, layout) = if i == sl::OUTPUT {
                (
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageUsageFlags::STORAGE,
                    plan::output_layout(up.resources[i].1),
                )
            } else {
                let a = aspects_of(t.format);
                let a = if a.contains(vk::ImageAspectFlags::DEPTH) {
                    vk::ImageAspectFlags::DEPTH
                } else {
                    a
                };
                (
                    a,
                    vk::ImageUsageFlags::SAMPLED,
                    plan::input_layout(up.resources[i].1),
                )
            };
            let view = crate::streamline::record::view(b, t, aspect, usage)?;
            let flags = create_flags(t);
            let image_usage = t.desc.usage
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST;
            formats.push(t.format.as_raw());
            resources.push((
                abi::Resource::vk_image(
                    t.image.as_raw(),
                    t.place.memory.as_raw(),
                    view.as_raw(),
                    layout,
                    [t.desc.extent.width, t.desc.extent.height],
                    t.format.as_raw() as u32,
                    t.desc.mips.saturating_sub(t.first_level).max(1),
                    if t.desc.image_type == vk::ImageType::TYPE_3D {
                        1
                    } else {
                        t.desc.layers.max(1)
                    },
                    flags.as_raw(),
                    image_usage.as_raw(),
                ),
                kind,
                size,
            ));
        }

        // The inputs' layouts for the evaluation and back (each image once).
        let mut ins: Vec<vk::ImageMemoryBarrier2<'static>> = Vec::new();
        let mut outs: Vec<vk::ImageMemoryBarrier2<'static>> = Vec::new();
        for &(i, _, _) in &kinds(up) {
            let Some(t) = get(i) else {
                continue;
            };
            if i == sl::OUTPUT || ins.iter().any(|m| m.image == t.image) {
                continue;
            }
            let read = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
            ins.push(layout_barrier(t, vk::ImageLayout::GENERAL, read));
            outs.push(layout_barrier(t, read, vk::ImageLayout::GENERAL));
        }
        if let Some(s) = &scratch {
            ins.push(scratch_barrier(s));
        }
        // Wave C: tag 29 is the merged mask (in place of the reactive mask,
        // or added where none is given), read-only for the evaluation.
        let merged = merged.map(|(bias, mut binds, push)| {
            let i = &bias.img;
            let tag = abi::Resource::vk_image(
                i.image.as_raw(),
                i.memory.as_raw(),
                i.view.as_raw(),
                plan::LAYOUT_SHADER_READ_ONLY,
                i.extent,
                i.format.as_raw() as u32,
                1,
                1,
                0,
                i.usage.as_raw(),
            );
            let entry = (tag, abi::BUFFER_BIAS_CURRENT_COLOR_HINT, cam.render);
            match resources
                .iter_mut()
                .find(|r| r.1 == abi::BUFFER_BIAS_CURRENT_COLOR_HINT)
            {
                Some(r) => *r = entry,
                None => resources.push(entry),
            }
            formats.push(i.format.as_raw());
            let read = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
            let color = vk::ImageAspectFlags::COLOR;
            ins.push(image_barrier(
                i.image,
                color,
                vk::ImageLayout::GENERAL,
                read,
            ));
            outs.push(image_barrier(
                i.image,
                color,
                read,
                vk::ImageLayout::GENERAL,
            ));
            binds.mask_out = i.view;
            (bias, binds, push)
        });

        let id = sl::next_id();
        // On Vulkan Streamline 2.14.16 / NGX 310.9.16, enabling SL auto-exposure
        // on the title's pre-exposed HDR colour buffer (`pre_exposure=1.0`)
        // overexposes outdoor scenes by ~2-3 stops (runs 2148/2149 vs 2152/2153/2154).
        // Default off; `VICTORY_DLSS_AUTO_EXPOSURE=1` re-enables it.
        let auto_exposure = get(sl::EXPOSURE).is_none()
            && std::env::var_os("VICTORY_DLSS_AUTO_EXPOSURE").is_some_and(|v| v == "1");
        let p = sl::prepare(cam, up.pre_exposure, auto_exposure, id).map_err(|why| {
            sl::once!(warn, "DLSS: an upscaling was left to the title: {why}");
            "DLSS's options or constants were refused"
        })?;
        let mut tags: Vec<abi::ResourceTag> = resources
            .iter_mut()
            .map(|(r, kind, size)| {
                abi::ResourceTag::new(
                    r,
                    *kind,
                    abi::VALID_UNTIL_EVALUATE,
                    abi::Extent::sized(*size),
                )
            })
            .collect();
        let mut inputs: Vec<*const abi::BaseStructure> = vec![std::ptr::from_ref(&p.viewport.base)];
        inputs.extend(tags.iter_mut().map(|t| std::ptr::from_ref(&t.base)));

        let Phase::Open(rec) = &mut self.phase else {
            return Err("the list is not recording");
        };
        let dev = &b.dev.device;
        let full = [full_barrier()];
        let pack = [before_packing()];
        let out_size = vk::Extent2D {
            width: out.desc.extent.width,
            height: out.desc.extent.height,
        };
        // `VICTORY_DLSS_PROBE=1`: the colour (its render region) and the
        // scratch copied aside for the captured frames' report.
        let colour = get(sl::COLOUR).cloned();
        let probe = match (&scratch, &colour) {
            (Some(s), Some(c))
                if sl::record::probe_on() && c.format == sl::record::Scratch::FORMAT =>
            {
                let r = [
                    cam.render[0].min(c.desc.extent.width).max(1),
                    cam.render[1].min(c.desc.extent.height).max(1),
                ];
                sl::record::probe_images(b, r, s.extent).map(|p| (c.image, *s, p))
            }
            _ => None,
        };
        let mask_before = [{
            use vk::AccessFlags2 as A;
            use vk::PipelineStageFlags2 as S;
            vk::MemoryBarrier2::default()
                .src_stage_mask(S::ALL_COMMANDS)
                .src_access_mask(A::MEMORY_WRITE | A::MEMORY_READ)
                .dst_stage_mask(S::COMPUTE_SHADER)
                .dst_access_mask(A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_WRITE)
        }];
        let (code, packed) = rec
            .external_foreign_tagged(victory_vk::list::card_time::DLSS_SR, |cb| {
                if let Some((colour, _, (pi, _))) = &probe {
                    probe_copy(dev, cb, *colour, pi);
                }
                // Wave C: the merged bias mask, written before the
                // evaluation reads it (the `ins` barrier below orders it).
                if let Some((_, binds, push)) = &merged {
                    // SAFETY: a recording command buffer; a memory barrier.
                    unsafe {
                        dev.cmd_pipeline_barrier2(
                            cb,
                            &vk::DependencyInfo::default().memory_barriers(&mask_before),
                        )
                    };
                    victory_vk::list::rr_guides::record_mask_combine(&b.dev, cb, binds, push);
                }
                // SAFETY: a recording command buffer; barriers of live images.
                unsafe {
                    dev.cmd_pipeline_barrier2(
                        cb,
                        &vk::DependencyInfo::default()
                            .memory_barriers(&full)
                            .image_memory_barriers(&ins),
                    )
                };
                let code = sl::evaluate(&p, &inputs, cb.as_raw());
                let evaluated = code == abi::RESULT_OK || code == abi::RESULT_WARN_OUT_OF_VRAM;
                // The scratch DLSS wrote into the R9G9B9E5 output, through
                // its R32_UINT view (both stay in GENERAL).
                let mut packed = false;
                if evaluated && let (Some(s), Some(dst)) = (&scratch, packed_view) {
                    // SAFETY: as above.
                    unsafe {
                        dev.cmd_pipeline_barrier2(
                            cb,
                            &vk::DependencyInfo::default().memory_barriers(&pack),
                        )
                    };
                    if let Some((_, s, (_, po))) = &probe {
                        probe_copy(dev, cb, s.image, po);
                    }
                    packed = victory_vk::list::rgb9e5::record_rgb9e5_pack(
                        &b.dev, cb, s.view, dst, out_size,
                    );
                }
                // Every image back in GENERAL, everything DLSS wrote seen.
                // SAFETY: as above.
                unsafe {
                    dev.cmd_pipeline_barrier2(
                        cb,
                        &vk::DependencyInfo::default()
                            .memory_barriers(&full)
                            .image_memory_barriers(&outs),
                    )
                };
                (code, packed)
            })
            .ok_or("the list's recording had failed")?;
        if code != abi::RESULT_OK && code != abi::RESULT_WARN_OUT_OF_VRAM {
            sl::once!(
                warn,
                code,
                result = abi::result_name(code),
                "DLSS: slEvaluateFeature failed; the title's own upscaler runs"
            );
            return Err("slEvaluateFeature failed");
        }
        if scratch.is_some() {
            if !packed {
                // The title's own upscaler writes the output instead.
                return Err("the R9G9B9E5 packing was not recorded");
            }
            sl::once!(
                info,
                width = out_size.width,
                height = out_size.height,
                "DLSS: the output is R9G9B9E5 (E5B9G9R9_UFLOAT_PACK32): evaluated into an R16G16B16A16_SFLOAT scratch, packed into the output through an R32_UINT view"
            );
        }
        sl::recorded(up, &p, code, &formats);
        if let Some((bias, _, _)) = merged {
            // Held with the list until it has run.
            self.rr_keep.push(bias);
        }
        Ok(())
    }

    /// A plain linear scaling of `up`'s colour (its render size) into its
    /// output (its output size), for a context the title's FidelityFX
    /// cannot serve.
    pub(crate) fn record_upscale_blit(&mut self, up: &Upscale) -> Result<(), &'static str> {
        let mut out = None;
        let r = self.record_upscale_blit_on(up, &mut out);
        if let Err(why) = r {
            refused("upscaler (plain scaling)", why, out);
        }
        r
    }

    /// [`Self::record_upscale_blit`]; `described` gets the output's format,
    /// usage and size once they are known.
    fn record_upscale_blit_on(
        &mut self,
        up: &Upscale,
        described_out: &mut Option<(vk::Format, vk::ImageUsageFlags, [u32; 2])>,
    ) -> Result<(), &'static str> {
        self.flush_deferred();
        if self.failed.is_some() {
            return Err("the list's recording had failed");
        }
        let b = self.b;
        let snaps = self.upscale_textures(up, |i| i == sl::COLOUR || i == sl::OUTPUT)?;
        let (Some(src), Some(dst)) = (snaps[sl::COLOUR].clone(), snaps[sl::OUTPUT].clone()) else {
            return Err("no colour or output");
        };
        *described_out = Some(described(&dst));
        if src.image == dst.image {
            return Err("the colour is the output");
        }
        if aspects_of(src.format) != vk::ImageAspectFlags::COLOR
            || aspects_of(dst.format) != vk::ImageAspectFlags::COLOR
            || src.desc.samples != vk::SampleCountFlags::TYPE_1
            || dst.desc.samples != vk::SampleCountFlags::TYPE_1
            || src.first_level != 0
            || dst.first_level != 0
        {
            return Err("the colour or the output is not a plain colour image");
        }
        // An R9G9B9E5 output (no blit destination on the cards) is scaled
        // into the RGBA16F scratch, then packed into it.
        let scratch = if packs_rgb9e5(b, &dst)? {
            Some(sl::record::scratch(b, &dst, self.queue)?)
        } else {
            None
        };
        if !format_can(
            b,
            src.format,
            vk::FormatFeatureFlags::BLIT_SRC | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR,
        ) || (scratch.is_none() && !format_can(b, dst.format, vk::FormatFeatureFlags::BLIT_DST))
        {
            return Err("the card cannot scale between these formats");
        }
        let packed_view = match scratch {
            Some(_) => Some(sl::record::view_as(
                b,
                &dst,
                vk::Format::R32_UINT,
                vk::ImageAspectFlags::COLOR,
                vk::ImageUsageFlags::STORAGE,
            )?),
            None => None,
        };
        let clamp = |size: [u32; 2], e: vk::Extent3D| {
            let w = if size[0] == 0 {
                e.width
            } else {
                size[0].min(e.width)
            };
            let h = if size[1] == 0 {
                e.height
            } else {
                size[1].min(e.height)
            };
            vk::Offset3D {
                x: w as i32,
                y: h as i32,
                z: 1,
            }
        };
        let from = clamp(up.camera.render, src.desc.extent);
        let to = clamp(up.camera.output, dst.desc.extent);
        super::alias_read_note(&mut self.alias, &mut self.holds, up.resources[sl::COLOUR].0);
        self.upscale_written(
            up.resources[sl::OUTPUT].0,
            &dst,
            crate::vk_alias_own::kind::COPY,
        )?;
        let layer = vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .mip_level(0)
            .base_array_layer(0)
            .layer_count(1);
        let region = vk::ImageBlit::default()
            .src_subresource(layer)
            .src_offsets([vk::Offset3D::default(), from])
            .dst_subresource(layer)
            .dst_offsets([vk::Offset3D::default(), to]);
        let Phase::Open(rec) = &mut self.phase else {
            return Err("the list is not recording");
        };
        let dev = &b.dev.device;
        if let (Some(s), Some(packed_into)) = (scratch, packed_view) {
            // `VICTORY_DLSS_PROBE=1`: as in `record_dlss`.
            let probe = (sl::record::probe_on() && src.format == sl::record::Scratch::FORMAT)
                .then(|| {
                    let r = [from.x.max(1) as u32, from.y.max(1) as u32];
                    sl::record::probe_images(b, r, s.extent)
                })
                .flatten();
            let full = [full_barrier()];
            let take = [scratch_barrier(&s)];
            let pack = [before_packing()];
            let size = vk::Extent2D {
                width: to.x as u32,
                height: to.y as u32,
            };
            let packed = rec
                .external_foreign_tagged(victory_vk::list::card_time::DLSS_SR, |cb| {
                    // SAFETY: a recording command buffer; the images live,
                    // the output and the colour in GENERAL, the scratch
                    // taken to GENERAL here; a region inside each.
                    if let Some((pi, _)) = &probe {
                        probe_copy(dev, cb, src.image, pi);
                    }
                    unsafe {
                        dev.cmd_pipeline_barrier2(
                            cb,
                            &vk::DependencyInfo::default()
                                .memory_barriers(&full)
                                .image_memory_barriers(&take),
                        );
                        dev.cmd_blit_image(
                            cb,
                            src.image,
                            vk::ImageLayout::GENERAL,
                            s.image,
                            vk::ImageLayout::GENERAL,
                            &[region],
                            vk::Filter::LINEAR,
                        );
                        dev.cmd_pipeline_barrier2(
                            cb,
                            &vk::DependencyInfo::default().memory_barriers(&pack),
                        );
                    }
                    if let Some((_, po)) = &probe {
                        probe_copy(dev, cb, s.image, po);
                    }
                    victory_vk::list::rgb9e5::record_rgb9e5_pack(
                        &b.dev,
                        cb,
                        s.view,
                        packed_into,
                        size,
                    )
                })
                .ok_or("the list's recording had failed")?;
            return if packed {
                Ok(())
            } else {
                Err("the R9G9B9E5 packing was not recorded")
            };
        }
        rec.external(|cb| {
            // SAFETY: a recording command buffer; both images live, in
            // GENERAL, a region inside each.
            unsafe {
                dev.cmd_blit_image(
                    cb,
                    src.image,
                    vk::ImageLayout::GENERAL,
                    dst.image,
                    vk::ImageLayout::GENERAL,
                    &[region],
                    vk::Filter::LINEAR,
                )
            };
        })
        .ok_or("the list's recording had failed")
    }
}
