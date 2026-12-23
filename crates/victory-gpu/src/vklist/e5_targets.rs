//! Draws into R9G9B9E5 render targets (`DXGI_FORMAT_R9G9B9E5_SHAREDEXP`,
//! 67): the card cannot render to `E5B9G9R9_UFLOAT_PACK32`, so before this
//! the 1-2 post-upscale draws a frame into the upscaler's output were
//! skipped (`unrenderable_target`, `id=821 dxgi=67`). The image keeps its
//! own format (`vk_tex::image_dxgi`: its `R32_UINT` views, the water's, and
//! DLSS's packing stay as they are); a draw into it goes through a stand-in:
//!
//! 1. before the draw, the target's level and layer is blitted into an
//!    `R16G16B16A16_SFLOAT` stand-in of its size (`BLIT_SRC` is mandatory
//!    for E5B9G9R9, `BLIT_DST` for RGBA16F; every R9G9B9E5 value is an
//!    exact half: 9-bit mantissas, exponents from 2^-24 to 2^15);
//! 2. the draw renders into the stand-in (the pipeline is keyed RGBA16F);
//! 3. after it, `victory_vk::list::rgb9e5::record_rgb9e5_pack` packs the
//!    stand-in into an `R32_UINT` image of the same size, which is copied
//!    into the target's level and layer (`vkCmdCopyImage` between two 32-bit
//!    formats; the target needs no storage usage).
//!
//! Every image stays in `GENERAL`; each step is one `external_foreign` of
//! the recorder (its barriers order it against the title's work). The
//! stand-ins are kept per size, shared by the targets of that size, and
//! destroyed once every target that used one is gone (as DLSS's scratch).
//! `VICTORY_VK_E5_TARGETS=0`: such draws are skipped, as before.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use ash::vk;
use victory_vk::backend::Backend;
use victory_vk::device::Device;
use victory_vk::vram;

use crate::vk_tex::TexImage;

/// The stand-in's format.
pub(crate) const STAND_IN: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
/// Its DXGI number (the pipeline key's colour format).
pub(crate) const STAND_IN_DXGI: u32 = 10;
/// `DXGI_FORMAT_R9G9B9E5_SHAREDEXP`.
pub(crate) const R9G9B9E5: u32 = 67;

/// `VICTORY_VK_E5_TARGETS` (default on; `=0`: draws into R9G9B9E5 targets
/// are skipped, as before).
pub(crate) fn on() -> bool {
    crate::toggled!("VICTORY_VK_E5_TARGETS", on)
}

/// Since the start: `[draws through a stand-in, packs recorded, stand-ins
/// made, refused (no stand-in, no packer, a multisampled or multi-layer
/// view)]`.
pub(crate) static E5_COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub(crate) const E_DRAWS: usize = 0;
pub(crate) const E_PACKS: usize = 1;
pub(crate) const E_MADE: usize = 2;
pub(crate) const E_REFUSED: usize = 3;

/// One size's stand-in: the RGBA16F image drawn into and the `R32_UINT`
/// image it is packed into.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StandIn {
    pub(crate) rgba: vk::Image,
    pub(crate) rgba_memory: vk::DeviceMemory,
    bytes: u64,
    /// A colour-attachment view of `rgba`.
    pub(crate) attach: vk::ImageView,
    /// A storage view of `rgba` (the packer's source).
    pub(crate) rgba_storage: vk::ImageView,
    packed: vk::Image,
    packed_memory: vk::DeviceMemory,
    /// A storage view of `packed` (the packer's destination).
    packed_storage: vk::ImageView,
    pub(crate) extent: vk::Extent2D,
}

/// A bound R9G9B9E5 target drawn through `s`: `image`'s level `mip`, layer
/// `layer`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct E5Bound {
    pub(crate) s: StandIn,
    pub(crate) image: vk::Image,
    pub(crate) mip: u32,
    pub(crate) layer: u32,
}

struct Kept {
    s: StandIn,
    /// The targets that used it (each list that drew through it held one
    /// until it had run): once all are gone, nothing still to run names it.
    owners: Vec<Weak<TexImage>>,
}

static KEPT: Mutex<Vec<Kept>> = Mutex::new(Vec::new());

/// The stand-in of `extent` for target `owner` (made at the first use).
pub(crate) fn stand_in(
    b: &'static Backend,
    owner: &Arc<TexImage>,
    extent: vk::Extent2D,
) -> Result<StandIn, &'static str> {
    if !victory_vk::list::rgb9e5::rgb9e5_pack_ok(&b.dev) {
        return Err("no R9G9B9E5 packer on this device");
    }
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    for k in kept.iter_mut() {
        k.owners.retain(|o| o.strong_count() > 0);
    }
    let (dead, live): (Vec<Kept>, Vec<Kept>) = std::mem::take(&mut *kept)
        .into_iter()
        .partition(|k| k.owners.is_empty());
    *kept = live;
    if !dead.is_empty() {
        let dev = b.dev.clone();
        let gone: Vec<StandIn> = dead.iter().map(|k| k.s).collect();
        b.submit.retire().after(
            b.submit.handle().submitted(),
            Box::new(move || {
                for s in gone {
                    destroy(&dev, s);
                }
            }),
        );
    }
    let weak = Arc::downgrade(owner);
    if let Some(k) = kept.iter_mut().find(|k| k.s.extent == extent) {
        if !k.owners.iter().any(|o| Weak::ptr_eq(o, &weak)) {
            k.owners.push(weak);
        }
        return Ok(k.s);
    }
    let s = make(&b.dev, extent)?;
    E5_COUNTS[E_MADE].fetch_add(1, Ordering::Relaxed);
    tracing::info!(
        width = extent.width,
        height = extent.height,
        "vk: an R16G16B16A16_SFLOAT stand-in for draws into R9G9B9E5 targets (VICTORY_VK_E5_TARGETS)"
    );
    kept.push(Kept {
        s,
        owners: vec![weak],
    });
    Ok(s)
}

fn destroy(dev: &Device, s: StandIn) {
    vram::freed(vram::Site::Scratch, s.bytes);
    // SAFETY: ours; nothing still to run names them (the caller's contract).
    unsafe {
        let d = &dev.device;
        d.destroy_image_view(s.attach, None);
        d.destroy_image_view(s.rgba_storage, None);
        d.destroy_image_view(s.packed_storage, None);
        d.destroy_image(s.rgba, None);
        d.destroy_image(s.packed, None);
        d.free_memory(s.rgba_memory, None);
        d.free_memory(s.packed_memory, None);
    }
}

/// A 2D device-local image of `format`, `usage` and `extent` with its own
/// memory.
fn image(
    dev: &Device,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    extent: vk::Extent2D,
) -> Result<(vk::Image, vk::DeviceMemory, u64), &'static str> {
    let d = &dev.device;
    let ci = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    // SAFETY: a valid create info.
    let image = unsafe { d.create_image(&ci, None) }.map_err(|_| "vkCreateImage failed")?;
    // SAFETY: our image.
    let req = unsafe { d.get_image_memory_requirements(image) };
    let Some(ty) = dev.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
    else {
        // SAFETY: ours, never named by a command.
        unsafe { d.destroy_image(image, None) };
        return Err("no device-local memory type");
    };
    let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
    let mut prio = vk::MemoryPriorityAllocateInfoEXT::default();
    let ai = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(ty)
        .push_next(&mut dedicated);
    let ai = vram::with_priority(dev, ai, &mut prio, vram::Site::Scratch);
    // SAFETY: a valid allocate info.
    let memory = match unsafe { d.allocate_memory(&ai, None) } {
        Ok(m) => m,
        Err(_) => {
            // SAFETY: as above.
            unsafe { d.destroy_image(image, None) };
            return Err("vkAllocateMemory failed");
        }
    };
    // SAFETY: a fresh image and its own memory.
    if unsafe { d.bind_image_memory(image, memory, 0) }.is_err() {
        // SAFETY: as above.
        unsafe {
            d.destroy_image(image, None);
            d.free_memory(memory, None);
        }
        return Err("vkBindImageMemory failed");
    }
    Ok((image, memory, req.size))
}

/// A 2D colour view of `image` (`format`) restricted to `usage`.
fn view(
    dev: &Device,
    image: vk::Image,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
) -> Result<vk::ImageView, &'static str> {
    let mut restrict = vk::ImageViewUsageCreateInfo::default().usage(usage);
    let info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(color_range())
        .push_next(&mut restrict);
    // SAFETY: a live image of this device.
    unsafe { dev.device.create_image_view(&info, None) }.map_err(|_| "vkCreateImageView failed")
}

fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .base_mip_level(0)
        .level_count(1)
        .base_array_layer(0)
        .layer_count(1)
}

fn make(dev: &Device, extent: vk::Extent2D) -> Result<StandIn, &'static str> {
    use vk::ImageUsageFlags as U;
    let (rgba, rgba_memory, rgba_bytes) = image(
        dev,
        STAND_IN,
        U::COLOR_ATTACHMENT | crate::streamline::record::Scratch::USAGE,
        extent,
    )?;
    let (packed, packed_memory, packed_bytes) = match image(
        dev,
        vk::Format::R32_UINT,
        U::STORAGE | U::TRANSFER_SRC,
        extent,
    ) {
        Ok(x) => x,
        Err(e) => {
            // SAFETY: ours, never named by a command.
            unsafe {
                dev.device.destroy_image(rgba, None);
                dev.device.free_memory(rgba_memory, None);
            }
            return Err(e);
        }
    };
    let mut s = StandIn {
        bytes: rgba_bytes + packed_bytes,
        rgba,
        rgba_memory,
        attach: vk::ImageView::null(),
        rgba_storage: vk::ImageView::null(),
        packed,
        packed_memory,
        packed_storage: vk::ImageView::null(),
        extent,
    };
    let views = (|| {
        s.attach = view(dev, rgba, STAND_IN, U::COLOR_ATTACHMENT)?;
        s.rgba_storage = view(dev, rgba, STAND_IN, U::STORAGE)?;
        s.packed_storage = view(dev, packed, vk::Format::R32_UINT, U::STORAGE)?;
        Ok::<(), &'static str>(())
    })();
    if let Err(e) = views {
        // SAFETY: ours, never named by a command (a null view is skipped).
        unsafe {
            let d = &dev.device;
            for v in [s.attach, s.rgba_storage, s.packed_storage] {
                if v != vk::ImageView::null() {
                    d.destroy_image_view(v, None);
                }
            }
            d.destroy_image(rgba, None);
            d.destroy_image(packed, None);
            d.free_memory(rgba_memory, None);
            d.free_memory(packed_memory, None);
        }
        return Err(e);
    }
    vram::made(vram::Site::Scratch, s.bytes);
    Ok(s)
}

fn level(e: &E5Bound) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .mip_level(e.mip)
        .base_array_layer(e.layer)
        .layer_count(1)
}

fn whole() -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .mip_level(0)
        .base_array_layer(0)
        .layer_count(1)
}

/// The stand-ins (from `UNDEFINED`: nothing carries over) and their packed
/// images to `GENERAL`, after every earlier access to them.
fn to_general(dev: &Device, cb: vk::CommandBuffer, images: &[vk::Image]) {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let barriers: Vec<vk::ImageMemoryBarrier2<'_>> = images
        .iter()
        .map(|&image| {
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(S::ALL_COMMANDS)
                .src_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)
                .dst_stage_mask(S::ALL_COMMANDS)
                .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(image)
                .subresource_range(color_range())
        })
        .collect();
    // SAFETY: a recording command buffer outside a pass; our images.
    unsafe {
        dev.device.cmd_pipeline_barrier2(
            cb,
            &vk::DependencyInfo::default().image_memory_barriers(&barriers),
        )
    };
}

fn memory_barrier(
    dev: &Device,
    cb: vk::CommandBuffer,
    src: (vk::PipelineStageFlags2, vk::AccessFlags2),
    dst: (vk::PipelineStageFlags2, vk::AccessFlags2),
) {
    let mb = [vk::MemoryBarrier2::default()
        .src_stage_mask(src.0)
        .src_access_mask(src.1)
        .dst_stage_mask(dst.0)
        .dst_access_mask(dst.1)];
    // SAFETY: a recording command buffer outside a pass.
    unsafe {
        dev.device
            .cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb))
    };
}

/// Before a draw: each target's level and layer into its stand-in (the
/// draw may load or blend over what is there). Outside a pass.
pub(crate) fn record_before(dev: &Device, cb: vk::CommandBuffer, bound: &[E5Bound]) {
    let images: Vec<vk::Image> = bound.iter().flat_map(|e| [e.s.rgba, e.s.packed]).collect();
    to_general(dev, cb, &images);
    for e in bound {
        let far = vk::Offset3D {
            x: e.s.extent.width as i32,
            y: e.s.extent.height as i32,
            z: 1,
        };
        let region = [vk::ImageBlit2::default()
            .src_subresource(level(e))
            .src_offsets([vk::Offset3D::default(), far])
            .dst_subresource(whole())
            .dst_offsets([vk::Offset3D::default(), far])];
        let info = vk::BlitImageInfo2::default()
            .src_image(e.image)
            .src_image_layout(vk::ImageLayout::GENERAL)
            .dst_image(e.s.rgba)
            .dst_image_layout(vk::ImageLayout::GENERAL)
            .regions(&region)
            .filter(vk::Filter::NEAREST);
        // SAFETY: recording outside a pass; the target is held by the list,
        // the stand-in kept while it lives; both in GENERAL.
        unsafe { dev.device.cmd_blit_image2(cb, &info) };
    }
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    memory_barrier(
        dev,
        cb,
        (S::BLIT, A::TRANSFER_WRITE),
        (
            S::COLOR_ATTACHMENT_OUTPUT,
            A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
        ),
    );
}

/// After a draw: each stand-in packed and copied into its target's level
/// and layer. Outside a pass. Whether every pack was recorded.
pub(crate) fn record_after(dev: &Device, cb: vk::CommandBuffer, bound: &[E5Bound]) -> bool {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    memory_barrier(
        dev,
        cb,
        (S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE),
        (
            S::COMPUTE_SHADER,
            A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE,
        ),
    );
    let mut all = true;
    let mut packed = Vec::with_capacity(bound.len());
    for e in bound {
        let ok = victory_vk::list::rgb9e5::record_rgb9e5_pack(
            dev,
            cb,
            e.s.rgba_storage,
            e.s.packed_storage,
            e.s.extent,
        );
        all &= ok;
        if ok {
            packed.push(*e);
        }
    }
    memory_barrier(
        dev,
        cb,
        (S::COMPUTE_SHADER, A::SHADER_STORAGE_WRITE),
        (S::COPY, A::TRANSFER_READ),
    );
    for e in &packed {
        let region = [vk::ImageCopy2::default()
            .src_subresource(whole())
            .dst_subresource(level(e))
            .extent(vk::Extent3D {
                width: e.s.extent.width,
                height: e.s.extent.height,
                depth: 1,
            })];
        let info = vk::CopyImageInfo2::default()
            .src_image(e.s.packed)
            .src_image_layout(vk::ImageLayout::GENERAL)
            .dst_image(e.image)
            .dst_image_layout(vk::ImageLayout::GENERAL)
            .regions(&region);
        // SAFETY: as in `record_before`; R32_UINT and E5B9G9R9 are both
        // 32-bit formats (size-compatible).
        unsafe { dev.device.cmd_copy_image2(cb, &info) };
    }
    E5_COUNTS[E_PACKS].fetch_add(packed.len() as u64, Ordering::Relaxed);
    all
}

/// The first draw through a stand-in, and every power of two after.
pub(crate) fn note_draw(extent: vk::Extent2D) {
    let n = E5_COUNTS[E_DRAWS].fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::info!(
            draws = n,
            packs = E5_COUNTS[E_PACKS].load(Ordering::Relaxed),
            made = E5_COUNTS[E_MADE].load(Ordering::Relaxed),
            refused = E5_COUNTS[E_REFUSED].load(Ordering::Relaxed),
            width = extent.width,
            height = extent.height,
            "vk: draws into R9G9B9E5 targets through an RGBA16F stand-in (VICTORY_VK_E5_TARGETS)"
        );
    }
}
