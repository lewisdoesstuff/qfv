//! What `OMSetRenderTargets` bound, and the views of it: a target's slice, its
//! format on the card, its texture and view.

use super::*;

/// What the title bound with `OMSetRenderTargets`, as the recorder and the
/// pipeline key take it.
#[derive(Default)]
pub(super) struct Targets {
    pub(super) colors: Vec<ColorTarget>,
    /// The colour targets as the flip diagnostics count them (run 1116).
    pub(super) notes: Vec<flip::Target>,
    /// The bound format of each colour slot (a DXGI format as the host has
    /// it), for the pipeline key.
    pub(super) formats: Vec<u32>,
    pub(super) depth: Option<DepthTarget>,
    pub(super) depth_format: u32,
    /// The depth target's texture id (a held clear's draw check,
    /// [`held_clear`]).
    pub(super) depth_id: Option<u64>,
    /// The sample count of the bound targets (at least 1).
    pub(super) samples: u32,
    /// A bound target's format cannot be rendered to: draws are skipped.
    pub(super) bad: bool,
    /// R9G9B9E5 colour targets drawn through a stand-in
    /// ([`e5_targets`]): each draw is wrapped by its unpack and pack.
    pub(super) e5: Vec<e5_targets::E5Bound>,
}

impl Targets {
    /// None bound (as `default`), keeping the allocations.
    pub(super) fn clear(&mut self) {
        self.colors.clear();
        self.notes.clear();
        self.formats.clear();
        self.depth = None;
        self.depth_format = 0;
        self.depth_id = None;
        self.samples = 0;
        self.bad = false;
        self.e5.clear();
    }
}

/// The most colour targets a set has.
pub(super) const MAX_COLORS: usize = 8;

/// The part of a texture a target view covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Slice {
    pub mip: u32,
    pub first: u32,
    /// `u32::MAX`: all the layers from `first`.
    pub layers: u32,
    /// The view is of an array (or of the slices of a 3-D texture).
    pub array: bool,
}

/// The slice a render target view description names (D3D12_RENDER_TARGET_VIEW_DESC:
/// format, dimension, then the dimension's fields).
pub(crate) fn rtv_slice(w: &[u32; 6]) -> Slice {
    let one = Slice {
        mip: 0,
        first: 0,
        layers: 1,
        array: false,
    };
    match w[1] {
        // 1-D and 2-D: a mip.
        2 | 4 => Slice { mip: w[2], ..one },
        // Arrays: mip, first, size.
        3 | 5 => Slice {
            mip: w[2],
            first: w[3],
            layers: w[4],
            array: true,
        },
        // Multisampled array: first, size.
        7 => Slice {
            first: w[2],
            layers: w[3],
            array: true,
            ..one
        },
        // 3-D: mip, first slice, slice count.
        8 => Slice {
            mip: w[2],
            first: w[3],
            layers: w[4],
            array: true,
        },
        _ => one,
    }
}

/// The slice a depth view description names (D3D12_DEPTH_STENCIL_VIEW_DESC:
/// format, dimension, flags, then the dimension's fields).
pub(crate) fn dsv_slice(w: &[u32; 6]) -> Slice {
    let one = Slice {
        mip: 0,
        first: 0,
        layers: 1,
        array: false,
    };
    match w[1] {
        1 | 3 => Slice { mip: w[3], ..one },
        2 | 4 => Slice {
            mip: w[3],
            first: w[4],
            layers: w[5],
            array: true,
        },
        6 => Slice {
            first: w[3],
            layers: w[4],
            array: true,
            ..one
        },
        _ => one,
    }
}

/// What can go wrong making a target's view.
pub(super) enum TargetErr {
    /// Not a texture of ours (or no resource): a null target.
    Gone,
    /// No texture or no view could be made.
    Texture,
    /// The format has no Vulkan mapping.
    Format,
    /// The card cannot render to the format.
    Unrenderable,
}

impl TargetErr {
    pub(super) fn count(&self, t: &mut Targets) {
        match self {
            TargetErr::Gone => count(C::NullTargets, 1),
            TargetErr::Texture => count(C::TargetFailures, 1),
            TargetErr::Format => count(C::UnmappedFormats, 1),
            TargetErr::Unrenderable => t.bad = true,
        }
    }
}

/// Wave 17A: the subresources ([`crate::vk_tex::twin::sub_mask`]) a depth
/// target or clear view `m` names, in the shape of `tw`'s images; all of
/// them when the depth image is not of that shape (a 3-D one, or one that
/// holds other levels than the twins).
pub(super) fn target_sub_mask(tw: &crate::vk_tex::twin::Twin, m: &TargetView) -> u64 {
    let (tm, tl) = tw.shape();
    let d = &m.snap.desc;
    if d.image_type == vk::ImageType::TYPE_3D || d.mips.max(1) != tm || d.layers.max(1) != tl {
        return crate::vk_tex::twin::ALL_SUBS;
    }
    crate::vk_tex::twin::sub_mask(tm, tl, m.mip, 1, m.first_layer, m.layers)
}

/// A target's texture and view.
pub(super) struct TargetView {
    pub(super) tex: Arc<VkTexture>,
    /// The title memory of the texture (the flip diagnostics, run 1116).
    pub(super) address: u64,
    /// The image `view` and `image` are of (held by the list: see [`Held`]).
    pub(super) snap: Arc<TexImage>,
    pub(super) view: vk::ImageView,
    pub(super) image: vk::Image,
    pub(super) format: vk::Format,
    /// The format as the pipeline key takes it (a DXGI format).
    pub(super) dxgi: u32,
    pub(super) extent: vk::Extent2D,
    pub(super) layers: u32,
    pub(super) mip: u32,
    pub(super) first_layer: u32,
    pub(super) samples: u32,
    pub(super) aspect: vk::ImageAspectFlags,
    /// A depth view's flags (read-only depth, read-only stencil).
    pub(super) flags: u32,
    /// An R9G9B9E5 target drawn through a stand-in ([`e5_targets`]): `view`,
    /// `image` and `format` are the stand-in's.
    pub(super) e5: Option<e5_targets::E5Bound>,
}

/// Whether the card renders to `format` (colour, or depth/stencil) with
/// optimal tiling; asked once per format.
fn renderable(b: &Backend, format: vk::Format, depth: bool) -> bool {
    static KNOWN: std::sync::Mutex<Vec<(i32, bool, bool)>> = std::sync::Mutex::new(Vec::new());
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, _, ok)) = known
        .iter()
        .find(|&&(f, d, _)| f == format.as_raw() && d == depth)
    {
        return ok;
    }
    // SAFETY: a plain query of the physical device the backend made.
    let props = unsafe {
        b.dev
            .instance
            .get_physical_device_format_properties(b.dev.pdev, format)
    };
    let want = if depth {
        vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT
    } else {
        vk::FormatFeatureFlags::COLOR_ATTACHMENT
    };
    let ok = props.optimal_tiling_features.contains(want);
    known.push((format.as_raw(), depth, ok));
    ok
}

/// The texture of `resource` (made at its first use, P2b) and a view of the
/// slice `words` describe (none: the whole texture in its own format).
/// The view's format is the title's, through `pc_format` and
/// `vkdesc::view_dxgi`: the one the image was made with
/// (`vk_tex::texture_desc`, the RGBA8 stand-in of a 16-bit colour target).
/// r1w (runs 1148/1149: a depth clear's breadcrumb named an image the depth
/// log never had): each depth target's image the first time it is cleared
/// or drawn to (the first 512 images), so a breadcrumb's image is found by
/// its handle: the texture, the image's format and usage, the view's.
pub(super) fn say_depth_target(what: &str, m: &TargetView) {
    static SEEN: std::sync::Mutex<Option<std::collections::HashSet<u64>>> =
        std::sync::Mutex::new(None);
    let raw = vk::Handle::as_raw(m.image);
    {
        let mut s = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let s = s.get_or_insert_with(Default::default);
        if s.len() >= 512 || !s.insert(raw) {
            return;
        }
    }
    let t = m.tex.texture();
    tracing::info!(
        what,
        texture = m.tex.texture_id().0,
        image = format_args!("{raw:#x}"),
        image_format = ?t.format,
        image_dxgi = t.desc.dxgi,
        usage = ?t.desc.usage,
        view_format = ?m.format,
        view_dxgi = m.dxgi,
        extent = format_args!("{}x{}", t.desc.extent.width, t.desc.extent.height),
        "vk: a depth target's image (r1w)"
    );
}

pub(super) fn target_view(
    b: &'static Backend,
    resource: This,
    words: Option<[u32; 6]>,
    depth: bool,
) -> Result<TargetView, TargetErr> {
    target_view_as(b, resource, words, depth, false)
}

/// [`target_view`]; with `stand_in`, an R9G9B9E5 colour target is given its
/// RGBA16F stand-in ([`e5_targets`]) instead of [`TargetErr::Unrenderable`]
/// (the draws' targets; a clear keeps the error).
pub(super) fn target_view_as(
    b: &'static Backend,
    resource: This,
    words: Option<[u32; 6]>,
    depth: bool,
    stand_in: bool,
) -> Result<TargetView, TargetErr> {
    let (data, rdesc) = crate::resource::texture_memory(resource).ok_or(TargetErr::Gone)?;
    crate::vk_tex::register();
    let plain = rdesc.plain();
    let tex = crate::vk_tex::global()
        .get_or_create(
            TexKey::Resource(resource as usize),
            &plain,
            data as usize as u64,
        )
        .map_err(|e| {
            tracing::warn!(error = ?e, "vk: no texture for a render target");
            TargetErr::Texture
        })?;
    // The image's own format as `vk_tex` made it (r1w: a typeless depth
    // buffer is a depth image).
    let own =
        crate::vk_tex::image_dxgi(plain.flags, victory_decode::format::pc_format(plain.format));
    let w = words.unwrap_or([own, if depth { 3 } else { 4 }, 0, 0, 0, 0]);
    // Main 12-13: a view of a 16-bit colour target names the RGBA8 stand-in
    // its image was made in (`vk_tex::image_dxgi`), as shader views do.
    let dxgi = crate::vkdesc::view_dxgi(own, w[0]);
    let info = victory_vk::fmt::from_dxgi(dxgi).ok_or(TargetErr::Format)?;
    let unrenderable = !renderable(b, info.vk, depth);
    let e5 = unrenderable && stand_in && !depth && dxgi == e5_targets::R9G9B9E5 && e5_targets::on();
    if unrenderable && !e5 {
        static LOGGED: std::sync::Mutex<Vec<(u32, bool)>> = std::sync::Mutex::new(Vec::new());
        let mut seen = LOGGED.lock().unwrap_or_else(|e| e.into_inner());
        if !seen.contains(&(dxgi, depth)) {
            seen.push((dxgi, depth));
            tracing::warn!(
                id = tex.id(),
                dxgi,
                raw_format = plain.format,
                view_format = w[0],
                vk_format = ?info.vk,
                flags = format_args!("{:#x}", plain.flags),
                width = plain.width,
                height = plain.height,
                depth,
                "vk: unrenderable target format skipped"
            );
        }
        return Err(TargetErr::Unrenderable);
    }
    let slice = if depth { dsv_slice(&w) } else { rtv_slice(&w) };
    let t = tex.texture();
    let d = &t.desc;
    let total = if d.image_type == vk::ImageType::TYPE_3D {
        d.extent.depth
    } else {
        d.layers
    };
    let mip = slice.mip.min(d.mips.saturating_sub(1));
    let first = slice.first.min(total.saturating_sub(1));
    let room = total - first;
    let layers = if slice.layers == 0 || slice.layers > room {
        room
    } else {
        slice.layers
    };
    if e5 {
        let extent = vk::Extent2D {
            width: (d.extent.width >> mip).max(1),
            height: (d.extent.height >> mip).max(1),
        };
        let refuse = |why: &str| {
            e5_targets::E5_COUNTS[e5_targets::E_REFUSED]
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                tracing::warn!(
                    id = tex.id(),
                    why,
                    "vk: an R9G9B9E5 target without a stand-in: skipped"
                );
            }
            TargetErr::Unrenderable
        };
        if layers != 1
            || d.samples != vk::SampleCountFlags::TYPE_1
            || d.image_type != vk::ImageType::TYPE_2D
        {
            return Err(refuse("not one layer of a single-sampled 2D image"));
        }
        let s = e5_targets::stand_in(b, &t, extent).map_err(refuse)?;
        return Ok(TargetView {
            address: data as usize as u64,
            view: s.attach,
            image: s.rgba,
            format: e5_targets::STAND_IN,
            dxgi: e5_targets::STAND_IN_DXGI,
            extent,
            layers: 1,
            mip: 0,
            first_layer: 0,
            samples: 1,
            aspect: vk::ImageAspectFlags::COLOR,
            flags: w[2],
            e5: Some(e5_targets::E5Bound {
                s,
                image: t.image,
                mip,
                layer: first,
            }),
            tex,
            snap: t,
        });
    }
    let key = ViewDesc {
        image: t.image,
        view_type: if slice.array {
            vk::ImageViewType::TYPE_2D_ARRAY
        } else {
            vk::ImageViewType::TYPE_2D
        },
        format: info.vk,
        components: [vk::ComponentSwizzle::IDENTITY; 4],
        base_mip: mip,
        mips: 1,
        base_layer: first,
        layers,
        aspect: info.aspect,
        storage: false,
        twin: false,
        ring: None,
    };
    let (view, _) = b
        .views
        .get(&b.dev, &key, crate::frame::current() as u32)
        .map_err(|e| {
            tracing::warn!(error = %e, "vk: no view for a render target");
            TargetErr::Texture
        })?;
    Ok(TargetView {
        address: data as usize as u64,
        view,
        image: t.image,
        format: info.vk,
        dxgi,
        extent: vk::Extent2D {
            width: (d.extent.width >> mip).max(1),
            height: (d.extent.height >> mip).max(1),
        },
        layers,
        mip,
        first_layer: first,
        samples: d.samples.as_raw(),
        aspect: info.aspect,
        flags: w[2],
        e5: None,
        tex,
        snap: t,
    })
}
