//! The upscaling recorded in the title's list (vk): the list found, and the
//! image views Streamline is given, made once per image and let go when the
//! image is gone and what named them has run.
//!
//! The recording itself is `vklist::Side::record_dlss` (and
//! `record_upscale_blit`): it holds the list's lock, the textures and the
//! recorder.

use std::sync::{Arc, Mutex, Weak};

use ash::vk;
use victory_vk::backend::Backend;

use super::Upscale;
use crate::object::This;
use crate::vk_tex::TexImage;

/// DLSS records `up` into its list, in place of the title's dispatch.
pub(crate) fn on_list(up: &Upscale) -> Result<(), &'static str> {
    let list = up.list as This;
    if !crate::list::is_list(list) {
        return Err("the upscaling's command list is not one of ours");
    }
    let Some(mut side) = crate::list::vk_side(list) else {
        return Err("the command list has no Vulkan recording");
    };
    side.record_dlss(up)
}

/// A plain linear scaling of `up`'s colour into its output, in its list.
pub(crate) fn blit_on_list(up: &Upscale) -> bool {
    let list = up.list as This;
    if up.resources[super::COLOUR].0 == 0
        || up.resources[super::OUTPUT].0 == 0
        || !crate::list::is_list(list)
    {
        return false;
    }
    let Some(mut side) = crate::list::vk_side(list) else {
        return false;
    };
    // A refusal is logged there (once per reason, with the output's format).
    side.record_upscale_blit(up).is_ok()
}

/// One view made for Streamline.
struct Made {
    image: vk::Image,
    format: vk::Format,
    aspect: vk::ImageAspectFlags,
    usage: vk::ImageUsageFlags,
    view: vk::ImageView,
    /// The image the view is of: once it is gone the view goes too.
    owner: Weak<TexImage>,
}

static VIEWS: Mutex<Vec<Made>> = Mutex::new(Vec::new());

/// A 2D view of mip 0, layer 0 of `snap` for `aspect` and `usage` (the
/// usage the view is restricted to), made once and kept while the image
/// lives. Views of images that are gone are destroyed once everything
/// submitted so far has run (a list that named one held its image until
/// it had run, so nothing still to run names it).
pub(crate) fn view(
    b: &'static Backend,
    snap: &Arc<TexImage>,
    aspect: vk::ImageAspectFlags,
    usage: vk::ImageUsageFlags,
) -> Result<vk::ImageView, &'static str> {
    view_as(b, snap, snap.format, aspect, usage)
}

/// [`view`] in `format`, one of the image's view formats (an R9G9B9E5
/// output's `R32_UINT`, which the packer stores through: the image was
/// made `MUTABLE_FORMAT | EXTENDED_USAGE` listing it, `fmt::view_family`).
pub(crate) fn view_as(
    b: &'static Backend,
    snap: &Arc<TexImage>,
    format: vk::Format,
    aspect: vk::ImageAspectFlags,
    usage: vk::ImageUsageFlags,
) -> Result<vk::ImageView, &'static str> {
    let mut views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    let (dead, live): (Vec<Made>, Vec<Made>) = std::mem::take(&mut *views)
        .into_iter()
        .partition(|m| m.owner.strong_count() == 0);
    *views = live;
    if !dead.is_empty() {
        let dev = b.dev.clone();
        let gone: Vec<vk::ImageView> = dead.iter().map(|m| m.view).collect();
        b.submit.retire().after(
            b.submit.handle().submitted(),
            Box::new(move || {
                for v in gone {
                    // SAFETY: nothing still to run names it (above).
                    unsafe { dev.device.destroy_image_view(v, None) };
                }
            }),
        );
    }
    let owner = Arc::downgrade(snap);
    if let Some(m) = views.iter().find(|m| {
        m.image == snap.image
            && m.format == format
            && m.aspect == aspect
            && m.usage == usage
            && Weak::ptr_eq(&m.owner, &owner)
    }) {
        return Ok(m.view);
    }
    let mut restrict = vk::ImageViewUsageCreateInfo::default().usage(usage);
    let info = vk::ImageViewCreateInfo::default()
        .image(snap.image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(aspect)
                .base_mip_level(0)
                .level_count(1)
                .base_array_layer(0)
                .layer_count(1),
        )
        .push_next(&mut restrict);
    // SAFETY: a live image of this device, a view of its first level.
    let view = unsafe { b.dev.device.create_image_view(&info, None) }.map_err(|e| {
        super::once!(warn, error = ?e, ?format, "DLSS: an image view for Streamline could not be made");
        "an image view for Streamline could not be made"
    })?;
    views.push(Made {
        image: snap.image,
        format,
        aspect,
        usage,
        view,
        owner,
    });
    Ok(view)
}

/// An `R16G16B16A16_SFLOAT` image written in place of an output the card
/// cannot store to or blit into (R9G9B9E5, `E5B9G9R9_UFLOAT_PACK32`), then
/// packed into the output (`victory_vk::list::rgb9e5`).
#[derive(Clone, Copy)]
pub(crate) struct Scratch {
    bytes: u64,
    pub(crate) image: vk::Image,
    pub(crate) memory: vk::DeviceMemory,
    /// A storage view of the whole image.
    pub(crate) view: vk::ImageView,
    pub(crate) extent: [u32; 2],
}

impl Scratch {
    pub(crate) const FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
    pub(crate) const USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
        vk::ImageUsageFlags::STORAGE.as_raw()
            | vk::ImageUsageFlags::SAMPLED.as_raw()
            | vk::ImageUsageFlags::TRANSFER_SRC.as_raw()
            | vk::ImageUsageFlags::TRANSFER_DST.as_raw(),
    );
}

/// One scratch image and the outputs it has stood in for.
struct Kept {
    s: Scratch,
    /// The outputs (each list that used the scratch held one until it had
    /// run): once all are gone, nothing still to run names the scratch.
    owners: Vec<Weak<TexImage>>,
}

static SCRATCH: Mutex<Vec<Kept>> = Mutex::new(Vec::new());

/// The scratch image for the output `out` (its size): one per size, shared
/// by every output of that size, reused frame after frame. A scratch all
/// of whose outputs are gone (the title's resize released them) is
/// destroyed once everything submitted so far has run, as [`view`]'s views
/// are. Its contents never carry from one use to the next: each use takes
/// it from `UNDEFINED` (so no list has to know whether another put it in
/// `GENERAL` yet).
pub(crate) fn scratch(
    b: &'static Backend,
    out: &Arc<TexImage>,
    queue: victory_vk::submit::QueueKind,
) -> Result<Scratch, &'static str> {
    let extent = [out.desc.extent.width, out.desc.extent.height];
    // Both passes discard before writing and finish packing before the
    // next pass. Only reuse on the graphics queue, where those barriers
    // order the two uses. The stand-in cache retains both sets of owners.
    if queue == victory_vk::submit::QueueKind::Graphics
        && crate::vklist::e5_targets::on()
        && crate::toggled!("VICTORY_VK_E5_SHARE", on)
        && let Ok(s) = crate::vklist::e5_targets::stand_in(
            b,
            out,
            vk::Extent2D {
                width: extent[0],
                height: extent[1],
            },
        )
    {
        super::once!(info, ?extent, "DLSS: sharing the graphics E5 stand-in");
        return Ok(Scratch {
            bytes: 0, // Borrowed. The stand-in owns and accounts for both images.
            image: s.rgba,
            memory: s.rgba_memory,
            view: s.rgba_storage,
            extent,
        });
    }
    let mut kept = SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
    for k in kept.iter_mut() {
        k.owners.retain(|o| o.strong_count() > 0);
    }
    let (dead, live): (Vec<Kept>, Vec<Kept>) = std::mem::take(&mut *kept)
        .into_iter()
        .partition(|k| k.owners.is_empty());
    *kept = live;
    if !dead.is_empty() {
        let dev = b.dev.clone();
        let gone: Vec<Scratch> = dead.iter().map(|k| k.s).collect();
        b.submit.retire().after(
            b.submit.handle().submitted(),
            Box::new(move || {
                for s in gone {
                    // SAFETY: nothing still to run names it (above).
                    unsafe {
                        dev.device.destroy_image_view(s.view, None);
                        dev.device.destroy_image(s.image, None);
                        dev.device.free_memory(s.memory, None);
                        victory_vk::vram::freed(victory_vk::vram::Site::Scratch, s.bytes);
                    }
                }
            }),
        );
    }
    let owner = Arc::downgrade(out);
    if let Some(k) = kept.iter_mut().find(|k| k.s.extent == extent) {
        if !k.owners.iter().any(|o| Weak::ptr_eq(o, &owner)) {
            k.owners.push(owner);
        }
        return Ok(k.s);
    }
    let s = make_scratch(b, extent).inspect_err(|why| {
        super::once!(
            warn,
            ?extent,
            "DLSS: no scratch image for an R9G9B9E5 output: {why}"
        );
    })?;
    tracing::info!(
        width = extent[0],
        height = extent[1],
        mb = (u64::from(extent[0]) * u64::from(extent[1]) * 8) >> 20,
        "DLSS: an R16G16B16A16_SFLOAT scratch image for R9G9B9E5 outputs (packed after each evaluation)"
    );
    kept.push(Kept {
        s,
        owners: vec![owner],
    });
    Ok(s)
}

fn make_scratch(b: &'static Backend, extent: [u32; 2]) -> Result<Scratch, &'static str> {
    let d = &b.dev.device;
    let ci = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(Scratch::FORMAT)
        .extent(vk::Extent3D {
            width: extent[0],
            height: extent[1],
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(Scratch::USAGE)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    // SAFETY: a valid create info; destroyed below on failure, else by
    // `scratch` once nothing names it.
    let image = unsafe { d.create_image(&ci, None) }.map_err(|_| "vkCreateImage failed")?;
    let free = |memory: Option<vk::DeviceMemory>| {
        // SAFETY: ours, never named by a command.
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
    let ai =
        victory_vk::vram::with_priority(&b.dev, ai, &mut prio, victory_vk::vram::Site::Scratch);
    // SAFETY: a valid allocate info.
    let memory = match unsafe { d.allocate_memory(&ai, None) } {
        Ok(m) => m,
        Err(_) => {
            free(None);
            return Err("vkAllocateMemory failed");
        }
    };
    // SAFETY: a fresh image and its own memory.
    if unsafe { d.bind_image_memory(image, memory, 0) }.is_err() {
        free(Some(memory));
        return Err("vkBindImageMemory failed");
    }
    let mut restrict = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::STORAGE);
    let info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(Scratch::FORMAT)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .base_mip_level(0)
                .level_count(1)
                .base_array_layer(0)
                .layer_count(1),
        )
        .push_next(&mut restrict);
    // SAFETY: a live, bound image of this device.
    let view = match unsafe { d.create_image_view(&info, None) } {
        Ok(v) => v,
        Err(_) => {
            free(Some(memory));
            return Err("vkCreateImageView failed");
        }
    };
    victory_vk::vram::made(victory_vk::vram::Site::Scratch, req.size);
    Ok(Scratch {
        bytes: req.size,
        image,
        memory,
        view,
        extent,
    })
}

/// `VICTORY_DLSS_PROBE=1` (main 12-12, the brightness flicker on DLSS and
/// on the plain scaling, not on TAAU): each upscaling copies its colour
/// input and what was written in place of the output (the RGBA16F scratch,
/// before packing) into two images of ours; at each captured frame (the
/// bench's bursts) both are read back and their mean luminance logged, to
/// tell a brighter input from a brighter upscaling. A test switch.
pub(crate) fn probe_on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var_os("VICTORY_DLSS_PROBE").is_some_and(|v| v == "1")
    });
    *ON
}

struct Probe {
    input: Scratch,
    output: Scratch,
    /// Upscalings recorded since the last report.
    fresh: u64,
}

static PROBE: Mutex<Option<Probe>> = Mutex::new(None);

/// The probe's two images for a colour of `input` and an output scratch
/// of `output` (made again when a size changes; the old ones are left, a
/// test switch); counts one upscaling.
pub(crate) fn probe_images(
    b: &'static Backend,
    input: [u32; 2],
    output: [u32; 2],
) -> Option<(Scratch, Scratch)> {
    let mut p = PROBE.lock().unwrap_or_else(|e| e.into_inner());
    if p.as_ref()
        .is_none_or(|p| p.input.extent != input || p.output.extent != output)
    {
        let (Ok(i), Ok(o)) = (make_scratch(b, input), make_scratch(b, output)) else {
            super::once!(warn, "DLSS probe: no images");
            return None;
        };
        *p = Some(Probe {
            input: i,
            output: o,
            fresh: 0,
        });
    }
    let p = p.as_mut()?;
    p.fresh += 1;
    Some((p.input, p.output))
}

fn half(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((h >> 10) & 0x1f);
    let frac = f32::from(h & 0x3ff);
    match exp {
        0 => sign * frac * 2f32.powi(-24),
        31 => {
            if frac == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => sign * (1.0 + frac / 1024.0) * 2f32.powi(exp - 15),
    }
}

/// Mean luminance of RGBA16F texels (every 7th), and the share (per
/// mille) that are not finite.
fn mean_luma(bytes: &[u8]) -> (f64, u64) {
    let (mut sum, mut n, mut bad) = (0f64, 0u64, 0u64);
    for t in bytes.chunks_exact(8).step_by(7) {
        let c = |i: usize| half(u16::from_le_bytes([t[i], t[i + 1]]));
        let (r, g, b) = (c(0), c(2), c(4));
        if !(r.is_finite() && g.is_finite() && b.is_finite()) {
            bad += 1;
            continue;
        }
        sum += f64::from(0.2126 * r + 0.7152 * g + 0.0722 * b);
        n += 1;
    }
    (
        if n == 0 { 0.0 } else { sum / n as f64 },
        bad * 1000 / (n + bad).max(1),
    )
}

/// At captured frame `frame` (after `after`): the probe's images read back
/// and their mean luminance logged.
pub(crate) fn probe_report(b: &Backend, after: victory_vk::submit::GpuEpoch, frame: u64) {
    if !probe_on() {
        return;
    }
    let Some((input, output, fresh)) = PROBE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .map(|p| (p.input, p.output, std::mem::take(&mut p.fresh)))
    else {
        return;
    };
    let read = |s: &Scratch| {
        b.read_back_aspect(
            s.image,
            vk::Extent2D {
                width: s.extent[0],
                height: s.extent[1],
            },
            8,
            after,
            vk::ImageAspectFlags::COLOR,
        )
        .ok()
        .map(|bytes| mean_luma(&bytes))
    };
    let (Some((input_mean, input_bad)), Some((output_mean, output_bad))) =
        (read(&input), read(&output))
    else {
        tracing::warn!(frame, "DLSS probe: a read-back failed");
        return;
    };
    tracing::info!(
        frame,
        upscalings = fresh,
        input_mean = format_args!("{input_mean:.5}"),
        output_mean = format_args!("{output_mean:.5}"),
        input_bad,
        output_bad,
        "DLSS probe: mean luminance of the colour input and of the upscaled scratch (VICTORY_DLSS_PROBE)"
    );
}
