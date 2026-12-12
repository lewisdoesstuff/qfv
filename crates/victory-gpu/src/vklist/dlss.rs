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
        .map(|t| {
            t.note_copy_src();
            t
        })
        .map_err(|e| {
            sl::once!(warn, error = ?e, "DLSS: no Vulkan texture for an upscaling texture");
            "no Vulkan texture for an upscaling texture"
        })
}

/// The `VkImageCreateFlags` the image was made with (`victory_vk::tex`).
fn create_flags(t: &TexImage) -> vk::ImageCreateFlags {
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
fn format_can(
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
fn layout_barrier(
    t: &TexImage,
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
        .image(t.image)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(aspects_of(t.format))
                .base_mip_level(0)
                .level_count(vk::REMAINING_MIP_LEVELS)
                .base_array_layer(0)
                .layer_count(vk::REMAINING_ARRAY_LAYERS),
        )
}

fn full_barrier() -> vk::MemoryBarrier2<'static> {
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
    fn upscale_textures(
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
    fn upscale_written(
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
        // What the recording deferred (structure builds, depth twins) goes
        // in first: DLSS may read it.
        self.flush_deferred();
        if self.failed.is_some() {
            return Err("the list's recording had failed");
        }
        let b = self.b;
        let used = |i: usize| i == sl::OUTPUT || sl::used(up, i);
        let snaps = self.upscale_textures(up, used)?;
        let get = |i: usize| snaps[i].as_ref();
        let out = get(sl::OUTPUT).ok_or("no output")?;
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
        if aspects_of(out.format) != vk::ImageAspectFlags::COLOR
            || !out.desc.usage.contains(vk::ImageUsageFlags::STORAGE)
            || !format_can(b, out.format, vk::FormatFeatureFlags::STORAGE_IMAGE)
        {
            return Err("the upscaling's output cannot be written by a shader");
        }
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

        // The resources and tags, each image with a view Streamline reads
        // (or writes) through.
        let mut resources: Vec<(abi::Resource, u32, [u32; 2])> = Vec::new();
        let mut formats = Vec::new();
        for &(i, kind, size) in &kinds(up) {
            let Some(t) = get(i) else {
                continue;
            };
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

        let id = sl::next_id();
        let auto_exposure = get(sl::EXPOSURE).is_none();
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
        let code = rec
            .external_foreign(|cb| {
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
                code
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
        sl::recorded(up, &p, code, &formats);
        Ok(())
    }

    /// A plain linear scaling of `up`'s colour (its render size) into its
    /// output (its output size), for a context the title's FidelityFX
    /// cannot serve.
    pub(crate) fn record_upscale_blit(&mut self, up: &Upscale) -> Result<(), &'static str> {
        self.flush_deferred();
        if self.failed.is_some() {
            return Err("the list's recording had failed");
        }
        let b = self.b;
        let snaps = self.upscale_textures(up, |i| i == sl::COLOUR || i == sl::OUTPUT)?;
        let (Some(src), Some(dst)) = (snaps[sl::COLOUR].clone(), snaps[sl::OUTPUT].clone()) else {
            return Err("no colour or output");
        };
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
        if !format_can(
            b,
            src.format,
            vk::FormatFeatureFlags::BLIT_SRC | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR,
        ) || !format_can(b, dst.format, vk::FormatFeatureFlags::BLIT_DST)
        {
            return Err("the card cannot scale between these formats");
        }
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
