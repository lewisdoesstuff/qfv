//! The magenta watch (`VICTORY_VK_MAGENTA_WATCH=1`, default off): every
//! flip counts the back buffer's magenta and pure-green pixels on the card,
//! with no CPU wait.
//!
//! The flip's command buffer (`device::present::record_flip`) clears one
//! 16-byte slot of a host-visible ring and dispatches `magenta.hlsl` over
//! the title's back buffer (sampled in `GENERAL`, before the blit; the
//! swapchain image is not touched, so it needs no new usage). The program
//! reads every second pixel both ways (a 4K source is 1920x1080 reads),
//! skips the HUD's top-left box, and adds per wave into the slot:
//! `[magenta_px, green_px, luma_sum, sampled_px]`.
//!
//! The ring has [`SLOTS`] slots, taken in turn. A slot is read only once
//! its flip's epoch has passed ([`crate::submit::SubmitHandle::reached`]:
//! lock-free, one `vkGetSemaphoreCounterValue` on a miss); a slot still in
//! flight when its turn comes again skips the watch for that flip rather
//! than wait. With the flips' pacing (frame N-2 passed before N records) a
//! slot is free eight flips later, so every flip is watched.

use std::sync::Arc;

use ash::vk;

use crate::device::{Buf, Device};
use crate::error::{Error, Result};
use crate::submit::{GpuEpoch, SubmitHandle};

#[path = "magenta_spv.rs"]
pub mod spv;

/// Slots in the ring (16 bytes each).
pub const SLOTS: usize = 8;
/// Bytes a slot takes.
const SLOT_BYTES: u64 = 16;
/// Pixels between reads, both ways.
pub const STEP: u32 = 2;
/// The HUD's box, as a share of the source (percent): x below 28% and y
/// below 24% is not read.
const HUD_X_PCT: u32 = 28;
const HUD_Y_PCT: u32 = 24;

/// `VICTORY_VK_MAGENTA_WATCH=1` (read once).
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_MAGENTA_WATCH").is_ok_and(|v| v.trim() == "1"))
}

/// One flip's counts, read back once its epoch passed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sample {
    /// The title's frame of the flip.
    pub frame: u64,
    pub magenta_px: u32,
    pub green_px: u32,
    /// Luma of every read pixel, 0..=255 each (after sRGB encoding).
    pub luma_sum: u32,
    /// Pixels read.
    pub sampled_px: u32,
}

impl Sample {
    /// Mean luma of the read pixels, 0..=255 (0 if none were read).
    pub fn mean_luma(&self) -> f64 {
        if self.sampled_px == 0 {
            0.0
        } else {
            f64::from(self.luma_sum) / f64::from(self.sampled_px)
        }
    }
}

/// `magenta.hlsl`'s push constants.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Push {
    pub size: [u32; 2],
    pub hud: [u32; 2],
    pub base: u32,
    pub srgb: u32,
    pub step: u32,
    pub spare: u32,
}

impl Push {
    fn bytes(&self) -> [u8; 32] {
        let w = [
            self.size[0],
            self.size[1],
            self.hud[0],
            self.hud[1],
            self.base,
            self.srgb,
            self.step,
            self.spare,
        ];
        let mut out = [0u8; 32];
        for (o, v) in out.chunks_exact_mut(4).zip(w) {
            o.copy_from_slice(&v.to_ne_bytes());
        }
        out
    }
}

/// The HUD box of a source of `extent`: pixels with `x < box[0]` and
/// `y < box[1]` are not read.
pub fn hud_box(extent: vk::Extent2D) -> [u32; 2] {
    [
        (u64::from(extent.width) * u64::from(HUD_X_PCT) / 100) as u32,
        (u64::from(extent.height) * u64::from(HUD_Y_PCT) / 100) as u32,
    ]
}

/// Workgroups (8x8 invocations, one read each) that cover a source of
/// `extent` read every `step`-th pixel.
pub fn groups(extent: vk::Extent2D, step: u32) -> [u32; 2] {
    let reads = |n: u32| n.div_ceil(step.max(1));
    [
        reads(extent.width).div_ceil(8),
        reads(extent.height).div_ceil(8),
    ]
}

/// Whether a view of `format` decodes sRGB (the program encodes back).
fn srgb(format: vk::Format) -> bool {
    use vk::Format as F;
    matches!(
        format,
        F::R8G8B8A8_SRGB | F::B8G8R8A8_SRGB | F::A8B8G8R8_SRGB_PACK32 | F::R8G8B8_SRGB
    )
}

/// One flip's dispatch, recorded by `record_flip` before its blit.
#[derive(Clone, Copy, Debug)]
pub struct WatchDispatch {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub set: vk::DescriptorSet,
    /// The ring and the slot's byte offset in it.
    pub ring: vk::Buffer,
    pub offset: u64,
    pub push: Push,
    pub groups: [u32; 2],
}

/// Records `w` into `cb`: the title's writes made visible to the read, the
/// slot cleared, the dispatch, and its counts made visible to the host. The
/// caller holds the source's later writers behind `COMPUTE_SHADER`.
pub fn record(d: &ash::Device, cb: vk::CommandBuffer, w: &WatchDispatch) {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let before = [vk::MemoryBarrier2::default()
        .src_stage_mask(S::ALL_COMMANDS)
        .src_access_mask(A::MEMORY_WRITE)
        .dst_stage_mask(S::COMPUTE_SHADER | S::ALL_TRANSFER)
        .dst_access_mask(A::SHADER_SAMPLED_READ | A::TRANSFER_WRITE)];
    let slot = |src: (S, A), dst: (S, A)| {
        [vk::BufferMemoryBarrier2::default()
            .src_stage_mask(src.0)
            .src_access_mask(src.1)
            .dst_stage_mask(dst.0)
            .dst_access_mask(dst.1)
            .buffer(w.ring)
            .offset(w.offset)
            .size(SLOT_BYTES)]
    };
    let cleared = slot(
        (S::ALL_TRANSFER, A::TRANSFER_WRITE),
        (
            S::COMPUTE_SHADER,
            A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE,
        ),
    );
    let counted = slot(
        (S::COMPUTE_SHADER, A::SHADER_STORAGE_WRITE),
        (S::HOST, A::HOST_READ),
    );
    let push = w.push.bytes();
    // SAFETY: `cb` is recording; the pipeline, layout, set and ring live as
    // long as the watch (dropped only once the device idled), the set names
    // a view the flip keeps until it has passed, and the arrays outlive the
    // calls.
    unsafe {
        d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&before));
        d.cmd_fill_buffer(cb, w.ring, w.offset, SLOT_BYTES, 0);
        d.cmd_pipeline_barrier2(
            cb,
            &vk::DependencyInfo::default().buffer_memory_barriers(&cleared),
        );
        d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, w.pipeline);
        d.cmd_bind_descriptor_sets(
            cb,
            vk::PipelineBindPoint::COMPUTE,
            w.layout,
            0,
            &[w.set],
            &[],
        );
        d.cmd_push_constants(cb, w.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
        d.cmd_dispatch(cb, w.groups[0], w.groups[1], 1);
        d.cmd_pipeline_barrier2(
            cb,
            &vk::DependencyInfo::default().buffer_memory_barriers(&counted),
        );
    }
}

/// A view of the flip's source, destroyed when the flip has passed (the
/// flip's holds keep it, ahead of the source itself).
pub struct ViewHold {
    dev: Arc<Device>,
    view: vk::ImageView,
}

impl Drop for ViewHold {
    fn drop(&mut self) {
        // SAFETY: ours; dropped once the flip that read it has passed (or
        // was never queued).
        unsafe { self.dev.device.destroy_image_view(self.view, None) };
    }
}

/// A slot in flight: its flip's epoch and frame.
#[derive(Clone, Copy, Debug)]
struct Pending {
    epoch: GpuEpoch,
    frame: u64,
}

/// The pipeline, the ring and its slots (the flip's lock holds it).
pub struct Watch {
    dev: Arc<Device>,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    sets: [vk::DescriptorSet; SLOTS],
    ring: Buf,
    pending: [Option<Pending>; SLOTS],
    /// Flips given a slot so far (the next slot is `next % SLOTS`).
    next: u64,
    /// Read back and not yet taken, oldest first.
    ready: Vec<Sample>,
    /// Per source format: whether its optimal tiling can be sampled.
    formats: std::collections::HashMap<i32, bool>,
    /// Flips not watched because their slot was still in flight.
    pub busy: u64,
}

impl Watch {
    /// The pipeline, its set layout, [`SLOTS`] sets and the ring.
    pub fn new(dev: &Arc<Device>) -> Result<Watch> {
        let d = &dev.device;
        let ring = dev
            .buffer(
                SLOT_BYTES * SLOTS as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .map_err(Error::Other)?;
        if ring.mapped.is_null() {
            dev.free(&ring);
            return Err(Error::Other("magenta watch: the ring is not mapped".into()));
        }
        // SAFETY: mapped, `SLOTS * 16` bytes.
        unsafe { std::ptr::write_bytes(ring.mapped, 0, (SLOT_BYTES * SLOTS as u64) as usize) };
        let mut w = Watch {
            dev: dev.clone(),
            set_layout: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            pool: vk::DescriptorPool::null(),
            sets: [vk::DescriptorSet::null(); SLOTS],
            ring,
            pending: [None; SLOTS],
            next: 0,
            ready: Vec::with_capacity(SLOTS),
            formats: std::collections::HashMap::new(),
            busy: 0,
        };
        // On an error below, `w`'s drop frees what was made (null handles
        // are no-ops).
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        // SAFETY: valid create info.
        w.set_layout = unsafe {
            d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .map_err(|r| Error::vk("vkCreateDescriptorSetLayout (magenta)", r))?;
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(std::mem::size_of::<Push>() as u32)];
        let set_layouts = [w.set_layout];
        // SAFETY: valid create info.
        w.layout = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&push),
                None,
            )
        }
        .map_err(|r| Error::vk("vkCreatePipelineLayout (magenta)", r))?;
        // SAFETY: valid create info; the words are SPIR-V (`spv`).
        let module = unsafe {
            d.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&spv::SPIRV),
                None,
            )
        }
        .map_err(|r| Error::vk("vkCreateShaderModule (magenta)", r))?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let mut ci = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(w.layout)];
        // Not robust (the program bounds its own reads). The chain is on the
        // stage: only the create call reads it, while `rob` is alive.
        let mut rob = crate::shader::pipeline::robustness(false);
        ci[0].stage.p_next = crate::shader::pipeline::robustness_p_next(&mut rob);
        // SAFETY: valid create info.
        let made = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) };
        // SAFETY: the module is not needed after pipeline creation.
        unsafe { d.destroy_shader_module(module, None) };
        w.pipeline = match made {
            Ok(p) => p[0],
            Err((_, r)) => return Err(Error::vk("vkCreateComputePipelines (magenta)", r)),
        };
        let sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(SLOTS as u32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(SLOTS as u32),
        ];
        // SAFETY: valid create info.
        w.pool = unsafe {
            d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(SLOTS as u32)
                    .pool_sizes(&sizes),
                None,
            )
        }
        .map_err(|r| Error::vk("vkCreateDescriptorPool (magenta)", r))?;
        let layouts = [w.set_layout; SLOTS];
        // SAFETY: valid allocate info; the pool holds `SLOTS` sets.
        let sets = unsafe {
            d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(w.pool)
                    .set_layouts(&layouts),
            )
        }
        .map_err(|r| Error::vk("vkAllocateDescriptorSets (magenta)", r))?;
        w.sets.copy_from_slice(&sets);
        // Binding 1 (the whole ring) never changes.
        let infos = [vk::DescriptorBufferInfo::default()
            .buffer(w.ring.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let writes: Vec<_> = w
            .sets
            .iter()
            .map(|&s| {
                vk::WriteDescriptorSet::default()
                    .dst_set(s)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&infos)
            })
            .collect();
        // SAFETY: fresh sets no command buffer uses; the infos outlive the call.
        unsafe { d.update_descriptor_sets(&writes, &[]) };
        Ok(w)
    }

    /// Moves every slot whose flip has passed into the ready list (oldest
    /// first). Never waits.
    pub fn collect(&mut self, h: &SubmitHandle) {
        let mut done: Vec<(u64, usize)> = Vec::new();
        for (i, p) in self.pending.iter().enumerate() {
            if let Some(p) = p
                && h.reached(p.epoch)
            {
                done.push((p.frame, i));
            }
        }
        done.sort_unstable();
        for (frame, i) in done {
            self.pending[i] = None;
            let words = self.read_slot(i);
            self.ready.push(Sample {
                frame,
                magenta_px: words[0],
                green_px: words[1],
                luma_sum: words[2],
                sampled_px: words[3],
            });
        }
    }

    /// Slot `i`'s four counts. Only for a slot whose flip has passed.
    fn read_slot(&self, i: usize) -> [u32; 4] {
        let at = i * SLOT_BYTES as usize;
        // SAFETY: the ring is mapped and coherent, `SLOTS * 16` bytes; the
        // flip that wrote slot `i` passed (its timeline value is reached,
        // and its counts were made visible to the host), and no flip writes
        // it until it is given out again.
        std::array::from_fn(|k| unsafe {
            std::ptr::read_volatile(self.ring.mapped.add(at + 4 * k).cast::<u32>())
        })
    }

    /// Gives `f` the samples read back so far, oldest first, and forgets
    /// them.
    pub fn take(&mut self, mut f: impl FnMut(Sample)) {
        for s in self.ready.drain(..) {
            f(s);
        }
    }

    /// This flip's dispatch over `image` (`GENERAL`, sampled, of `format`
    /// and `extent`), and the view the flip must hold until it has passed;
    /// `None` (nothing to record) if the next slot is still in flight or
    /// the format cannot be sampled. Call [`Watch::queued`] once the flip
    /// is queued.
    pub fn prepare(
        &mut self,
        image: vk::Image,
        format: vk::Format,
        extent: vk::Extent2D,
    ) -> Option<(usize, WatchDispatch, ViewHold)> {
        let dev = &self.dev;
        let sampled = *self.formats.entry(format.as_raw()).or_insert_with(|| {
            // SAFETY: a plain query of the physical device.
            let p = unsafe {
                dev.instance
                    .get_physical_device_format_properties(dev.pdev, format)
            };
            p.optimal_tiling_features
                .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
        });
        if !sampled || extent.width == 0 || extent.height == 0 {
            return None;
        }
        let slot = (self.next % SLOTS as u64) as usize;
        if self.pending[slot].is_some() {
            self.busy += 1;
            return None;
        }
        let ci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .level_count(1)
                    .layer_count(1),
            );
        // SAFETY: valid create info; the caller's flip keeps the image.
        let view = unsafe { dev.device.create_image_view(&ci, None) }.ok()?;
        let hold = ViewHold {
            dev: dev.clone(),
            view,
        };
        let infos = [vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let write = [vk::WriteDescriptorSet::default()
            .dst_set(self.sets[slot])
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(&infos)];
        // SAFETY: the slot's set is not in use: its last flip passed (the
        // slot is free only once `collect` saw its epoch reached).
        unsafe { dev.device.update_descriptor_sets(&write, &[]) };
        let offset = slot as u64 * SLOT_BYTES;
        let w = WatchDispatch {
            pipeline: self.pipeline,
            layout: self.layout,
            set: self.sets[slot],
            ring: self.ring.buffer,
            offset,
            push: Push {
                size: [extent.width, extent.height],
                hud: hud_box(extent),
                base: offset as u32,
                srgb: u32::from(srgb(format)),
                step: STEP,
                spare: 0,
            },
            groups: groups(extent, STEP),
        };
        Some((slot, w, hold))
    }

    /// The flip that recorded `slot`'s dispatch was queued at `epoch`.
    pub fn queued(&mut self, slot: usize, epoch: GpuEpoch, frame: u64) {
        self.pending[slot] = Some(Pending { epoch, frame });
        self.next += 1;
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        let d = &self.dev.device;
        // SAFETY: ours; dropped with the flip, once the device idled (no
        // flip in flight uses them). Null handles are ignored.
        unsafe {
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
        }
        self.dev.free(&self.ring);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_magenta_spirv_is_from_this_hlsl() {
        let fnv = |src: &[u8]| {
            let mut h = 0xcbf2_9ce4_8422_2325_u64;
            for &b in src.iter().filter(|&&b| b != b'\r') {
                h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
            }
            h
        };
        assert_eq!(
            fnv(include_bytes!("magenta.hlsl")),
            spv::HLSL_HASH,
            "magenta_spv.rs is stale: recompile magenta.hlsl"
        );
        assert_eq!(spv::SPIRV[0], 0x0723_0203);
    }

    #[test]
    fn vk_cpu_magenta_push_constants_match_the_program() {
        // magenta.hlsl's Push: two uint2, four uint.
        assert_eq!(std::mem::size_of::<Push>(), 32);
        assert_eq!(std::mem::offset_of!(Push, base), 16);
        let p = Push {
            size: [1, 2],
            hud: [3, 4],
            base: 5,
            srgb: 6,
            step: 7,
            spare: 8,
        };
        let b = p.bytes();
        assert_eq!(&b[16..20], &5u32.to_ne_bytes());
        assert_eq!(&b[28..32], &8u32.to_ne_bytes());
    }

    #[test]
    fn vk_cpu_magenta_reads_every_second_pixel_outside_the_hud() {
        let e = |width, height| vk::Extent2D { width, height };
        // 4K: 1920x1080 reads, 240x135 groups.
        assert_eq!(groups(e(3840, 2160), STEP), [240, 135]);
        // 1440p: 1280x720 reads.
        assert_eq!(groups(e(2560, 1440), STEP), [160, 90]);
        // Odd sizes round up.
        assert_eq!(groups(e(17, 1), STEP), [2, 1]);
        assert_eq!(hud_box(e(3840, 2160)), [1075, 518]);
        assert_eq!(hud_box(e(2560, 1440)), [716, 345]);
    }

    #[test]
    fn vk_cpu_magenta_mean_luma() {
        let s = Sample {
            luma_sum: 510,
            sampled_px: 4,
            ..Sample::default()
        };
        assert_eq!(s.mean_luma(), 127.5);
        assert_eq!(Sample::default().mean_luma(), 0.0);
    }

    /// A 64x64 frame, magenta left of x = 32 and green right of it, read
    /// through the watch's own dispatch (as `record_flip` records it): the
    /// counts are exact, the HUD box is skipped. VVL-clean.
    #[test]
    fn vk_gpu_magenta_counts_a_split_frame() {
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        k.validate_spirv_module(&spv::SPIRV).unwrap();
        // The watch keeps its device (`Arc`) as the backend's does.
        let dev = Arc::new(
            Device::new(crate::device::Options {
                heap: false,
                ..Default::default()
            })
            .unwrap(),
        );
        let d = &dev.device;
        let (wd, ht) = (64u32, 64u32);
        let format = vk::Format::R8G8B8A8_UNORM;
        let ici = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: wd,
                height: ht,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST);
        // SAFETY: valid create info; memory bound below; freed at the end.
        let image = unsafe { d.create_image(&ici, None) }.unwrap();
        // SAFETY: our image.
        let req = unsafe { d.get_image_memory_requirements(image) };
        let ty = dev
            .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .unwrap();
        // SAFETY: valid allocate info; fresh image and memory.
        let mem = unsafe {
            let mem = d
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(ty),
                    None,
                )
                .unwrap();
            d.bind_image_memory(image, mem, 0).unwrap();
            mem
        };
        let bytes = (wd * ht * 4) as u64;
        let staging = dev
            .buffer(
                bytes,
                vk::BufferUsageFlags::TRANSFER_SRC,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .unwrap();
        let texels: Vec<u8> = (0..wd * ht)
            .flat_map(|i| {
                if i % wd < 32 {
                    [255, 0, 255, 255]
                } else {
                    [0, 255, 0, 255]
                }
            })
            .collect();
        // SAFETY: mapped, `bytes` long.
        unsafe {
            std::ptr::copy_nonoverlapping(texels.as_ptr(), staging.mapped, texels.len());
        }
        let mut w = Watch::new(&dev).unwrap();
        let extent = vk::Extent2D {
            width: wd,
            height: ht,
        };
        let (slot, dispatch, hold) = w.prepare(image, format, extent).unwrap();
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        dev.once(|cb| {
            use vk::AccessFlags2 as A;
            use vk::PipelineStageFlags2 as S;
            let to_general = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(S::NONE)
                .dst_stage_mask(S::COPY)
                .dst_access_mask(A::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(image)
                .subresource_range(range)];
            let region = [vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width: wd,
                    height: ht,
                    depth: 1,
                })];
            // SAFETY: recording; the image and buffer are ours and live.
            unsafe {
                d.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_general),
                );
                d.cmd_copy_buffer_to_image(
                    cb,
                    staging.buffer,
                    image,
                    vk::ImageLayout::GENERAL,
                    &region,
                );
            }
            // As the flip records it: the title's writes (here the copy)
            // made visible by the watch's own first barrier.
            record(d, cb, &dispatch);
        })
        .unwrap();
        // Reads: every second pixel of 64x64 = 32x32; the HUD box is x < 17
        // (9 even columns), y < 15 (8 even rows): 72 skipped, all magenta.
        let [magenta, green, luma, sampled] = w.read_slot(slot);
        assert_eq!(sampled, 32 * 32 - 72);
        assert_eq!(magenta, 16 * 32 - 72);
        assert_eq!(green, 16 * 32);
        // Luma per pixel: magenta 0.2848 * 255 -> 73, green 0.7152 * 255
        // -> 182.
        assert_eq!(luma, magenta * 73 + green * 182);
        k.vvl_check().unwrap();
        drop(hold);
        drop(w);
        dev.free(&staging);
        // SAFETY: idle (the one-shot submit was waited for); ours.
        unsafe {
            d.destroy_image(image, None);
            d.free_memory(mem, None);
        }
    }

    #[test]
    fn vk_cpu_magenta_srgb_views_are_encoded_back() {
        assert!(srgb(vk::Format::B8G8R8A8_SRGB));
        assert!(!srgb(vk::Format::B8G8R8A8_UNORM));
        assert!(!srgb(vk::Format::A2B10G10R10_UNORM_PACK32));
    }
}
