//! Volumetric fog / headlight mist bilateral denoiser on Vulkan
//! (`VICTORY_SMOOTH_MIST`, `victory-gpu::vklist::mist`).
//!
//! Adapted for Vulkan from Vertex (`2be29bebb`, GPL-3.0-or-later), derived
//! from LarpSandwich 0.2.2-beta (`1df98d1`, GPL-3.0-or-later: `shaders/mist.hlsl`
//! and `crates/hustler-pc/src/render/mist.rs`).
//!
//! Two recording helpers:
//! - [`record_keep`] snapshots the two mist light textures before the first
//!   local-light gather pass (`95233550c259a69e`) so clouds ahead of the sky
//!   keep their fine detail.
//! - [`record_even`] runs the depth-aware bilateral denoiser (`mist.hlsl`,
//!   compiled to SPIR-V in `mist_spv.rs`) over the quarter-res light textures
//!   and copies the smoothed result back into the title's light textures ahead
//!   of temporal reconstruction (`d9978c76c746d809`, `982f3cccd5c04294`).

#[path = "mist_spv.rs"]
mod spv;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use ash::vk;

use crate::backend::Backend;
use crate::device::Device;
use crate::shader::pipeline::WithRobustness;
use crate::submit::{GpuEpoch, QueueKind};

/// Descriptors pushed by the mist denoiser (`VK_KHR_push_descriptor`, set 0).
pub const MIST_BINDINGS: u32 = 8;

/// Push-constant flag: `second_in` and `second_out` are active (two-light pass).
pub const FLAG_HAS_SECOND: u32 = 1;
/// Push-constant flag: `pane_in` is bound (glass-pane depth texture present).
pub const FLAG_HAS_PANE: u32 = 2;

/// Sentinel frame number meaning no pre-lamp snapshot has been kept yet.
pub const NEVER: u64 = u64::MAX;

/// Counters: `[keeps, evens, refused]`.
pub static MIST_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Push constants for `mist.hlsl` (24 bytes, tightly packed).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Push {
    pub width: u32,
    pub height: u32,
    pub reach: i32,
    pub falloff: f32,
    pub before: u32,
    pub flags: u32,
}

impl Push {
    /// Serializes the push block to 24 little-endian bytes.
    pub fn bytes(&self) -> [u8; 24] {
        let words: [u32; 6] = [
            self.width,
            self.height,
            self.reach as u32,
            self.falloff.to_bits(),
            self.before,
            self.flags,
        ];
        let mut out = [0u8; 24];
        for (i, w) in words.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

/// Dispatch workgroup counts `(x, y)` for an 8x8 compute shader covering `extent`.
pub fn groups(extent: [u32; 2]) -> [u32; 2] {
    [extent[0].div_ceil(8).max(1), extent[1].div_ceil(8).max(1)]
}

struct Program {
    device: vk::Device,
    #[allow(dead_code)]
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

fn can_store(dev: &Device, format: vk::Format) -> bool {
    // SAFETY: plain query on the device's physical device.
    let p = unsafe {
        dev.instance
            .get_physical_device_format_properties(dev.pdev, format)
    };
    p.optimal_tiling_features
        .contains(vk::FormatFeatureFlags::STORAGE_IMAGE)
}

fn make_program(d: &ash::Device) -> Option<Program> {
    use vk::DescriptorType as T;
    let kinds = [
        T::SAMPLED_IMAGE, // 0: first_in
        T::SAMPLED_IMAGE, // 1: second_in
        T::SAMPLED_IMAGE, // 2: depth_in
        T::SAMPLED_IMAGE, // 3: first_before
        T::SAMPLED_IMAGE, // 4: second_before
        T::SAMPLED_IMAGE, // 5: pane_in
        T::STORAGE_IMAGE, // 6: first_out
        T::STORAGE_IMAGE, // 7: second_out
    ];
    let bindings: Vec<vk::DescriptorSetLayoutBinding> = kinds
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i as u32)
                .descriptor_type(t)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        })
        .collect();
    // SAFETY: valid create infos; objects live for the process.
    let set_layout = unsafe {
        d.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default()
                .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
                .bindings(&bindings),
            None,
        )
    }
    .map_err(|r| tracing::warn!(?r, "vk: no set layout for smooth_mist"))
    .ok()?;
    let push = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .size(size_of::<Push>() as u32)];
    let sets = [set_layout];
    // SAFETY: valid create info.
    let layout = unsafe {
        d.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&sets)
                .push_constant_ranges(&push),
            None,
        )
    }
    .map_err(|r| tracing::warn!(?r, "vk: no pipeline layout for smooth_mist"))
    .ok()?;
    // SAFETY: SPIR-V compiled from `mist.hlsl` by dxc (`mist_spv.rs`).
    let cs = unsafe {
        d.create_shader_module(
            &vk::ShaderModuleCreateInfo::default().code(&spv::SPIRV),
            None,
        )
    }
    .map_err(|r| tracing::warn!(?r, "vk: no shader module for smooth_mist"))
    .ok()?;
    let mut rob = crate::shader::pipeline::robustness(false);
    let ci = [vk::ComputePipelineCreateInfo::default()
        .stage(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(cs)
                .name(c"main")
                .with_robustness(&mut rob),
        )
        .layout(layout)];
    // SAFETY: valid create info; `cs` outlives the call.
    let made = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) };
    // SAFETY: the pipeline holds its own compiled code.
    unsafe { d.destroy_shader_module(cs, None) };
    let pipeline = match made {
        Ok(p) => p[0],
        Err((_, r)) => {
            tracing::warn!(?r, "vk: no compute pipeline for smooth_mist");
            return None;
        }
    };
    Some(Program {
        device: d.handle(),
        set_layout,
        layout,
        pipeline,
    })
}

fn program(dev: &Device) -> Option<&'static Program> {
    static P: OnceLock<Option<Program>> = OnceLock::new();
    let p = P.get_or_init(|| make_program(&dev.device)).as_ref()?;
    (p.device == dev.device.handle()).then_some(p)
}

/// Whether the mist denoiser can run on `dev`.
pub fn mist_ok(dev: &Device) -> bool {
    dev.push_desc.is_some()
        && crate::list::rr_guides::max_push_descriptors(dev) >= MIST_BINDINGS
        && can_store(dev, vk::Format::R16G16B16A16_SFLOAT)
        && program(dev).is_some()
}

/// One device-local 2D image and its view, kept in `GENERAL`.
pub struct MistImg {
    pub image: vk::Image,
    memory: vk::DeviceMemory,
    pub view: vk::ImageView,
}

/// Per-resolution scratch and snapshot images for the mist denoiser.
///
/// Every image is transitioned to `vk::ImageLayout::GENERAL` on creation and
/// stays there. Lists that record against a [`MistImages`] hold an `Arc` to it
/// until their GPU execution completes, so `Drop` only runs once nothing on the
/// GPU references the images.
pub struct MistImages {
    pub extent: [u32; 2],
    /// Denoised outputs for the two light textures (copied back to the title's).
    pub made: [MistImg; 2],
    /// Snapshots of the two light textures before the first local-light gather.
    pub before: [MistImg; 2],
    /// 1x1 `R32_SFLOAT` stand-in bound to `pane_in` when no pane texture exists.
    pub dummy_r32f: MistImg,
    /// Last frame in which [`record_keep`] wrote [`Self::before`].
    pub kept: AtomicU64,
    dev: Arc<Device>,
}

impl MistImages {
    /// Allocates and initializes the mist images for `extent` in `GENERAL`.
    pub fn new(b: &Backend, extent: [u32; 2]) -> Result<Self, &'static str> {
        let usage = vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST;
        let dummy_usage = vk::ImageUsageFlags::SAMPLED;

        let mut made_imgs: Vec<MistImg> = Vec::with_capacity(5);
        let cleanup = |dev: &Device, imgs: Vec<MistImg>| {
            for img in imgs {
                // SAFETY: freshly created images, never submitted to the GPU.
                unsafe {
                    dev.device.destroy_image_view(img.view, None);
                    dev.device.destroy_image(img.image, None);
                    dev.device.free_memory(img.memory, None);
                }
            }
        };

        for _ in 0..4 {
            match make_img(b, vk::Format::R16G16B16A16_SFLOAT, extent, usage) {
                Ok(img) => made_imgs.push(img),
                Err(e) => {
                    cleanup(&b.dev, made_imgs);
                    return Err(e);
                }
            }
        }
        match make_img(b, vk::Format::R32_SFLOAT, [1, 1], dummy_usage) {
            Ok(img) => made_imgs.push(img),
            Err(e) => {
                cleanup(&b.dev, made_imgs);
                return Err(e);
            }
        }

        let all_vk: Vec<vk::Image> = made_imgs.iter().map(|i| i.image).collect();
        if let Err(e) = to_general(b, &all_vk) {
            cleanup(&b.dev, made_imgs);
            return Err(e);
        }

        let mut it = made_imgs.into_iter();
        let made = [it.next().unwrap(), it.next().unwrap()];
        let before = [it.next().unwrap(), it.next().unwrap()];
        let dummy_r32f = it.next().unwrap();

        Ok(MistImages {
            extent,
            made,
            before,
            dummy_r32f,
            kept: AtomicU64::new(NEVER),
            dev: b.dev.clone(),
        })
    }

    /// Whether [`Self::before`] was populated in `frame` or the immediately
    /// preceding frame (lists of one frame may record in parallel).
    pub fn has_before(&self, frame: u64) -> bool {
        let kept = self.kept.load(Ordering::Relaxed);
        kept != NEVER && frame.saturating_sub(kept) <= 1
    }
}

impl Drop for MistImages {
    fn drop(&mut self) {
        let d = &self.dev.device;
        for img in self
            .made
            .iter()
            .chain(self.before.iter())
            .chain(std::iter::once(&self.dummy_r32f))
        {
            // SAFETY: every list that referenced this `MistImages` held an `Arc`
            // until its GPU epoch completed.
            unsafe {
                d.destroy_image_view(img.view, None);
                d.destroy_image(img.image, None);
                d.free_memory(img.memory, None);
            }
        }
    }
}

fn make_img(
    b: &Backend,
    format: vk::Format,
    extent: [u32; 2],
    usage: vk::ImageUsageFlags,
) -> Result<MistImg, &'static str> {
    let d = &b.dev.device;
    let fams = b.dev.queues.share();
    let mut ci = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D {
            width: extent[0].max(1),
            height: extent[1].max(1),
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    ci = match &fams {
        Some(f) => ci
            .sharing_mode(vk::SharingMode::CONCURRENT)
            .queue_family_indices(f.as_slice()),
        None => ci.sharing_mode(vk::SharingMode::EXCLUSIVE),
    };
    // SAFETY: valid create info.
    let image = unsafe { d.create_image(&ci, None) }.map_err(|_| "vkCreateImage failed")?;
    let free = |memory: Option<vk::DeviceMemory>| {
        // SAFETY: ours, never used by commands.
        unsafe {
            d.destroy_image(image, None);
            if let Some(m) = memory {
                d.free_memory(m, None);
            }
        }
    };
    // SAFETY: our image.
    let req = unsafe { d.get_image_memory_requirements(image) };
    let Some(ty) = b
        .dev
        .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
    else {
        free(None);
        return Err("no device-local memory type");
    };
    let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
    let mut prio = vk::MemoryPriorityAllocateInfoEXT::default();
    let ai = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(ty)
        .push_next(&mut dedicated);
    let ai = crate::vram::with_priority(&b.dev, ai, &mut prio, crate::vram::Site::Scratch);
    // SAFETY: valid allocate info.
    let memory = match unsafe { d.allocate_memory(&ai, None) } {
        Ok(m) => m,
        Err(_) => {
            free(None);
            return Err("vkAllocateMemory failed");
        }
    };
    // SAFETY: fresh image and its dedicated memory.
    if unsafe { d.bind_image_memory(image, memory, 0) }.is_err() {
        free(Some(memory));
        return Err("vkBindImageMemory failed");
    }
    let info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1),
        );
    // SAFETY: live, bound image of this device.
    let view = match unsafe { d.create_image_view(&info, None) } {
        Ok(v) => v,
        Err(_) => {
            free(Some(memory));
            return Err("vkCreateImageView failed");
        }
    };
    Ok(MistImg {
        image,
        memory,
        view,
    })
}

fn to_general(b: &Backend, images: &[vk::Image]) -> Result<(), &'static str> {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let barriers: Vec<vk::ImageMemoryBarrier2<'static>> = images
        .iter()
        .map(|&image| {
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(S::NONE)
                .src_access_mask(A::NONE)
                .dst_stage_mask(S::TRANSFER | S::COMPUTE_SHADER)
                .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .level_count(1)
                        .layer_count(1),
                )
        })
        .collect();
    let h = b.submit.handle();
    let e = h
        .run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |d, cb| {
            // SAFETY: recording command buffer; our freshly allocated images.
            unsafe {
                d.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().image_memory_barriers(&barriers),
                );
            }
        })
        .map_err(|_| "mist layout transition item failed")?;
    match h.wait_epoch(e, 10_000_000_000) {
        Ok(true) => Ok(()),
        _ => Err("mist layout transition did not finish"),
    }
}

/// Copies the title's two light textures into `mist.before[0..2]` (all images
/// in `GENERAL`), bracketed with `ALL_COMMANDS -> TRANSFER` and
/// `TRANSFER_WRITE -> ALL_COMMANDS` barriers.
pub fn record_keep(dev: &Device, cb: vk::CommandBuffer, mist: &MistImages, lights: [vk::Image; 2]) {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let pre = [vk::MemoryBarrier2::default()
        .src_stage_mask(
            S::COLOR_ATTACHMENT_OUTPUT | S::FRAGMENT_SHADER | S::COMPUTE_SHADER | S::TRANSFER,
        )
        .src_access_mask(A::MEMORY_WRITE)
        .dst_stage_mask(S::TRANSFER)
        .dst_access_mask(A::TRANSFER_READ | A::TRANSFER_WRITE)];
    let post = [vk::MemoryBarrier2::default()
        .src_stage_mask(S::TRANSFER)
        .src_access_mask(A::TRANSFER_WRITE)
        .dst_stage_mask(S::COMPUTE_SHADER | S::FRAGMENT_SHADER | S::TRANSFER)
        .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)];
    let layer = vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .layer_count(1);
    let region = [vk::ImageCopy::default()
        .src_subresource(layer)
        .dst_subresource(layer)
        .extent(vk::Extent3D {
            width: mist.extent[0],
            height: mist.extent[1],
            depth: 1,
        })];
    // SAFETY: recording command buffer outside a render pass; all images in
    // `GENERAL` with matching extent and held alive until execution finishes.
    unsafe {
        dev.device
            .cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&pre));
        for (src, dst) in lights.iter().zip(&mist.before) {
            dev.device.cmd_copy_image(
                cb,
                *src,
                vk::ImageLayout::GENERAL,
                dst.image,
                vk::ImageLayout::GENERAL,
                &region,
            );
        }
        dev.device
            .cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&post));
    }
    MIST_COUNTS[0].fetch_add(1, Ordering::Relaxed);
}

/// Runs the bilateral mist denoiser over `lights` (`1` or `2` images) into
/// `mist.made` and copies the denoised result back into `lights`.
///
/// Binds a compute pipeline, pushes set 0 and 24 bytes of push constants; the
/// caller must invalidate/restore its compute pipeline and descriptor state
/// afterwards (e.g. via `Recorder::external_foreign`).
#[allow(clippy::too_many_arguments)]
pub fn record_even(
    dev: &Device,
    cb: vk::CommandBuffer,
    mist: &MistImages,
    lights: &[vk::Image],
    light_views: &[vk::ImageView],
    depth_view: vk::ImageView,
    pane_view: Option<vk::ImageView>,
    strong: bool,
    has_before: bool,
) -> bool {
    let (Some(p), Some(pd)) = (program(dev), dev.push_desc.as_ref()) else {
        MIST_COUNTS[2].fetch_add(1, Ordering::Relaxed);
        return false;
    };
    if lights.is_empty() || lights.len() > 2 || lights.len() != light_views.len() {
        MIST_COUNTS[2].fetch_add(1, Ordering::Relaxed);
        return false;
    }

    let has_second = lights.len() == 2;
    let has_pane = pane_view.is_some();
    let flags =
        (if has_second { FLAG_HAS_SECOND } else { 0 }) | (if has_pane { FLAG_HAS_PANE } else { 0 });
    let (reach, falloff) = if strong { (4_i32, 0.09_f32) } else { (2, 0.25) };
    let push = Push {
        width: mist.extent[0],
        height: mist.extent[1],
        reach,
        falloff,
        before: u32::from(has_before),
        flags,
    };
    let pc = push.bytes();

    let sampled = [
        light_views[0],
        light_views.get(1).copied().unwrap_or(mist.before[1].view),
        depth_view,
        mist.before[0].view,
        mist.before[1].view,
        pane_view.unwrap_or(mist.dummy_r32f.view),
    ]
    .map(|v| {
        [vk::DescriptorImageInfo::default()
            .image_view(v)
            .image_layout(vk::ImageLayout::GENERAL)]
    });
    let storage = [mist.made[0].view, mist.made[1].view].map(|v| {
        [vk::DescriptorImageInfo::default()
            .image_view(v)
            .image_layout(vk::ImageLayout::GENERAL)]
    });

    let mut writes: Vec<vk::WriteDescriptorSet> = Vec::with_capacity(MIST_BINDINGS as usize);
    for (i, info) in sampled.iter().enumerate() {
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(info),
        );
    }
    for (i, info) in storage.iter().enumerate() {
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_binding(6 + i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(info),
        );
    }

    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let pre_dispatch = [vk::MemoryBarrier2::default()
        .src_stage_mask(
            S::COLOR_ATTACHMENT_OUTPUT | S::FRAGMENT_SHADER | S::COMPUTE_SHADER | S::TRANSFER,
        )
        .src_access_mask(A::MEMORY_WRITE)
        .dst_stage_mask(S::COMPUTE_SHADER)
        .dst_access_mask(A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_WRITE)];
    let pre_copy = [vk::MemoryBarrier2::default()
        .src_stage_mask(S::COMPUTE_SHADER)
        .src_access_mask(A::SHADER_STORAGE_WRITE | A::SHADER_SAMPLED_READ)
        .dst_stage_mask(S::TRANSFER)
        .dst_access_mask(A::TRANSFER_READ | A::TRANSFER_WRITE)];
    let post_copy = [vk::MemoryBarrier2::default()
        .src_stage_mask(S::TRANSFER)
        .src_access_mask(A::TRANSFER_WRITE)
        .dst_stage_mask(S::COMPUTE_SHADER)
        .dst_access_mask(A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ)];
    let layer = vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .layer_count(1);
    let region = [vk::ImageCopy::default()
        .src_subresource(layer)
        .dst_subresource(layer)
        .extent(vk::Extent3D {
            width: mist.extent[0],
            height: mist.extent[1],
            depth: 1,
        })];
    let g = groups(mist.extent);

    // SAFETY: recording command buffer outside a render pass; our pipeline and
    // layout; all images and views are in `GENERAL` and held alive until
    // execution finishes.
    unsafe {
        dev.device.cmd_pipeline_barrier2(
            cb,
            &vk::DependencyInfo::default().memory_barriers(&pre_dispatch),
        );
        dev.device
            .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.pipeline);
        pd.cmd_push_descriptor_set(cb, vk::PipelineBindPoint::COMPUTE, p.layout, 0, &writes);
        dev.device
            .cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
        dev.device.cmd_dispatch(cb, g[0], g[1], 1);
        dev.device.cmd_pipeline_barrier2(
            cb,
            &vk::DependencyInfo::default().memory_barriers(&pre_copy),
        );
        for (&dst, src) in lights.iter().zip(&mist.made) {
            dev.device.cmd_copy_image(
                cb,
                src.image,
                vk::ImageLayout::GENERAL,
                dst,
                vk::ImageLayout::GENERAL,
                &region,
            );
        }
        dev.device.cmd_pipeline_barrier2(
            cb,
            &vk::DependencyInfo::default().memory_barriers(&post_copy),
        );
    }
    MIST_COUNTS[1].fetch_add(1, Ordering::Relaxed);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fnv1a_cr_stripped(bytes: &[u8]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for &b in bytes {
            if b == b'\r' {
                continue;
            }
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    #[test]
    fn vk_cpu_mist_spirv_is_from_this_hlsl() {
        assert_eq!(
            fnv1a_cr_stripped(include_bytes!("mist.hlsl")),
            spv::HLSL_HASH,
            "mist_spv.rs is stale: recompile mist.hlsl"
        );
        assert_eq!(spv::SPIRV[0], 0x0723_0203);
    }

    #[test]
    fn vk_cpu_mist_push_layout_and_bytes() {
        assert_eq!(size_of::<Push>(), 24);
        assert_eq!(std::mem::offset_of!(Push, width), 0);
        assert_eq!(std::mem::offset_of!(Push, height), 4);
        assert_eq!(std::mem::offset_of!(Push, reach), 8);
        assert_eq!(std::mem::offset_of!(Push, falloff), 12);
        assert_eq!(std::mem::offset_of!(Push, before), 16);
        assert_eq!(std::mem::offset_of!(Push, flags), 20);
        let p = Push {
            width: 960,
            height: 540,
            reach: 4,
            falloff: 0.09,
            before: 1,
            flags: FLAG_HAS_SECOND | FLAG_HAS_PANE,
        };
        let b = p.bytes();
        assert_eq!(&b[0..4], &960u32.to_le_bytes());
        assert_eq!(&b[4..8], &540u32.to_le_bytes());
        assert_eq!(&b[8..12], &4i32.to_le_bytes());
        assert_eq!(&b[12..16], &0.09f32.to_bits().to_le_bytes());
        assert_eq!(&b[16..20], &1u32.to_le_bytes());
        assert_eq!(&b[20..24], &3u32.to_le_bytes());
    }

    #[test]
    fn vk_cpu_mist_groups() {
        assert_eq!(groups([960, 540]), [120, 68]);
        assert_eq!(groups([640, 360]), [80, 45]);
        assert_eq!(groups([1, 1]), [1, 1]);
        assert_eq!(groups([0, 0]), [1, 1]);
        assert_eq!(groups([17, 9]), [3, 2]);
    }
}
