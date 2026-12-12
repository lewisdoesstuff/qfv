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
    match side.record_upscale_blit(up) {
        Ok(()) => true,
        Err(why) => {
            super::once!(
                warn,
                "upscaler: the plain scaling for a context the title's FidelityFX cannot serve was not recorded: {why}"
            );
            false
        }
    }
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
            && m.format == snap.format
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
        .format(snap.format)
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
        super::once!(warn, error = ?e, "DLSS: an image view for Streamline could not be made");
        "an image view for Streamline could not be made"
    })?;
    views.push(Made {
        image: snap.image,
        format: snap.format,
        aspect,
        usage,
        view,
        owner,
    });
    Ok(view)
}
