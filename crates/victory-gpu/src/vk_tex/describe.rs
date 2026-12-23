//! The title's resource description as victory-vk's texture description:
//! format, usage and source, and why a texture has no source.

use super::*;

// ---- the description ------------------------------------------------------

/// Why a texture has no `Source` (or no texture at all), counted under its
/// own reason (D3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum NoSource {
    /// An XOR swizzle or MSAA (render targets and depth, which the card
    /// writes): `record_upload` could not detile it.
    NotAddressable,
    /// More than one plane (depth-stencil).
    Planes,
    /// 3-D with more than one slab: a mip is not one byte range.
    #[allow(dead_code)]
    Slabs,
    /// The layout library has none for the description. A texture is still
    /// made (from the description alone) when its extents are valid;
    /// never the packed `footprint` size as a layout.
    NoLayout,
    /// A buffer: there is no image to make ([`texture_desc`] returns it as
    /// the error).
    Buffer,
}

impl NoSource {
    #[allow(dead_code)]
    pub(crate) const ALL: [NoSource; 5] = [
        NoSource::NotAddressable,
        NoSource::Planes,
        NoSource::Slabs,
        NoSource::NoLayout,
        NoSource::Buffer,
    ];

    /// Index into the counters' per-reason array (the order of [`ALL`]).
    pub(crate) fn index(self) -> usize {
        self as usize
    }
}

/// The title's description as a `tex::TextureDesc` (D3), for the texture at
/// title address `address`.
///
/// - `dxgi` is the PC format of the title's (`victory_decode::format::
///   pc_format`: console 118-120 are 45-47); extent, layers and samples are
///   the layout's; **mips are the layout's resolved count** (never 0).
/// - 1-D: height 1. 3-D: `layers` 1, `extent.depth` the depth.
/// - `usage` from `desc.flags` (the low bits only; the title's flags carry
///   console bits above them): [`usage_of`].
/// - `source` is `Some(Source { address, tiling: layout.swizzle,
///   subresources })` unless a reason holds (checked in this order:
///   not addressable, planes, slabs), and then `None` with the reason.
///
/// `Err(NoSource::Buffer)`: a buffer. A description with no layout but
/// non-zero extents that fit `u32` and explicit mips is
/// `Ok((desc, Some(NoSource::NoLayout)))` with `source: None` (the card then
/// decides: an unknown format fails in `tex::create`). `Err(NoSource::
/// NoLayout)`: no layout and nothing to make an image from (zero or
/// oversize extents, or mips 0, which only a layout resolves).
pub(crate) fn texture_desc(
    desc: &Desc,
    address: u64,
) -> Result<(tex::TextureDesc, Option<NoSource>), NoSource> {
    use victory_formats::texture::Dimension;
    if desc.dimension == victory_decode::texture::BUFFER {
        return Err(NoSource::Buffer);
    }
    // The format the host has (`fmt::from_dxgi` takes the PC number: the
    // console's 16-bit depth with stencil, 118-120, is 45-47 there).
    let dxgi = image_dxgi(desc.flags, victory_decode::format::pc_format(desc.format));
    let mut usage = usage_of(desc.flags, dxgi);
    // Main 12-04 (runs 1271-1272): the title reads textures it made with
    // deny-shader-resource through shader views anyway (the D3D12 driver
    // lets it); without SAMPLED those views were refused and read as 0 -
    // among them, it seems, the depth ScreenProbes_TemporalResolve gates
    // on, so all indirect light was lost.
    if desc.flags & 8 != 0 && sample_denied() {
        usage |= vk::ImageUsageFlags::SAMPLED;
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
            tracing::info!(
                flags = desc.flags,
                dxgi,
                width = desc.width,
                height = desc.height,
                "vk: a deny-shader-resource texture made sampled (VICTORY_VK_SAMPLE_DENIED; first 16)"
            );
        }
    }
    let samples = |n: u32| match n {
        1 | 2 | 4 | 8 | 16 | 32 | 64 => Ok(vk::SampleCountFlags::from_raw(n)),
        _ => Err(NoSource::NoLayout),
    };
    let Some(s) = source_layout(desc) else {
        // No layout: the description alone, if it can make an image.
        let image_type = match desc.dimension {
            2 => vk::ImageType::TYPE_1D,
            3 => vk::ImageType::TYPE_2D,
            4 => vk::ImageType::TYPE_3D,
            _ => return Err(NoSource::NoLayout),
        };
        let width = u32::try_from(desc.width).map_err(|_| NoSource::NoLayout)?;
        let slices = u32::from(desc.depth_or_array_size);
        if width == 0 || desc.height == 0 || slices == 0 || desc.mip_levels == 0 {
            return Err(NoSource::NoLayout);
        }
        let three_d = image_type == vk::ImageType::TYPE_3D;
        let td = tex::TextureDesc {
            dxgi,
            image_type,
            extent: vk::Extent3D {
                width,
                height: if image_type == vk::ImageType::TYPE_1D {
                    1
                } else {
                    desc.height
                },
                depth: if three_d { slices } else { 1 },
            },
            mips: u32::from(desc.mip_levels),
            layers: if three_d { 1 } else { slices },
            samples: samples(desc.sample_count.max(1))?,
            usage,
            source: None,
        };
        return Ok((td, Some(NoSource::NoLayout)));
    };
    let image_type = match s.dimension {
        Dimension::Tex1d => vk::ImageType::TYPE_1D,
        Dimension::Tex2d => vk::ImageType::TYPE_2D,
        Dimension::Tex3d => vk::ImageType::TYPE_3D,
    };
    // A stand-in format (`image_dxgi`) has texels of another width than the
    // title's memory: the card writes it, nothing uploads it.
    let stood_in = dxgi != victory_decode::format::pc_format(desc.format)
        && victory_decode::format::STAND_INS
            .iter()
            .any(|&(f, to)| f == victory_decode::format::pc_format(desc.format) && to == dxgi);
    // Main 12-12 (a crash in the detile of a 128x1 texture at
    // 0x10000000b, read 64 KiB past a small class A block into reserved
    // memory): the card takes a texture's base in 256-byte units, so a base
    // off that grid is no texture the title's memory holds (0x100000001,
    // 0x100000008 in the same run): nothing is read for it.
    let off_grid = address % 256 != 0;
    if off_grid {
        static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
            tracing::warn!(
                address = format_args!("{address:#x}"),
                "vk: a texture whose base is off the card's 256-byte grid: made without a source, nothing read"
            );
        }
    }
    let why = if !s.addressable || stood_in || off_grid {
        Some(NoSource::NotAddressable)
    } else if s.planes > 1 {
        Some(NoSource::Planes)
    } else {
        None
    };
    let source = why.is_none().then(|| tex::Source {
        address,
        tiling: s.swizzle,
        subresources: s.subresources.clone(),
    });
    let td = tex::TextureDesc {
        dxgi,
        image_type,
        extent: vk::Extent3D {
            width: s.width,
            height: if image_type == vk::ImageType::TYPE_1D {
                1
            } else {
                s.height
            },
            depth: s.depth,
        },
        mips: s.mips,
        layers: s.layers,
        samples: samples(s.samples)?,
        usage,
        source,
    };
    Ok((td, why))
}

/// r1w (runs 1148/1149: a depth clear wrote at card address 0, on an image
/// the depth log never named): the image format of a title texture. A
/// depth-stencil resource (flag bit 1) of `R32_TYPELESS` (39) or
/// `R16_TYPELESS` (53), the usual depth buffer that is also read as
/// `R32_FLOAT`/`R16_UNORM`, was made in the colour member of its family
/// (`fmt::from_dxgi`), so its D32/D16 depth view and clears named a colour
/// image. It is made as `D32_FLOAT` (40) / `D16_UNORM` (55) instead; its
/// shader views read the depth plane (`vkdesc::plane_of`: 40/41, 55/56).
pub(crate) fn image_dxgi(flags: u32, dxgi: u32) -> u32 {
    // r1z2 A/B (main, run 1153): `VICTORY_VK_TYPELESS_DEPTH=0` keeps the
    // typeless formats (colour images), as before r1w.
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on =
        *ON.get_or_init(|| std::env::var("VICTORY_VK_TYPELESS_DEPTH").map_or(true, |v| v != "0"));
    // Main 12-03 (Neon's review; run 1231: the sun's tiled cascade shadow
    // mask, 2560x1440 B5G5R5A1, is written as unordered access, and NVIDIA
    // has no storage for A1R5G5B5: every write dropped, all shadowed): a
    // 16-bit colour or R9G9B9E5 texture the card renders to or writes as
    // unordered access is made in the D3D12 path's stand-in (`STAND_INS`:
    // 86/115 -> 28 RGBA8, 67 -> 10 RGBA16F); its views name it too
    // (`vkdesc::view_dxgi`). `VICTORY_VK_STAND_INS=0`: off.
    // Main 12-13 (run 2242: `id=2121`, a 2560x1440 B4G4R4A4 render target,
    // flags 0xc00001, was A4R4G4B4 on vk, which NVIDIA cannot render to:
    // 7,473 draws and 989 clears skipped as `UnrenderableTarget`): the
    // render-target bit (1) takes the stand-in too, as the comment above
    // always said. R9G9B9E5 (67) keeps its own format here.
    if flags & 5 != 0 && matches!(dxgi, 86 | 115) && stand_ins_on() {
        return 28;
    }
    if flags & 2 == 0 || !on {
        return dxgi;
    }
    match dxgi {
        39 => 40,
        53 => 55,
        _ => dxgi,
    }
}

/// Whether [`image_dxgi`] gives 16-bit colour storage textures their
/// RGBA8 stand-in (`VICTORY_VK_STAND_INS`, on; `=0` off).
pub(crate) fn stand_ins_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_STAND_INS").map_or(true, |v| v != "0"))
}

/// Whether textures the title made with deny-shader-resource are still
/// made sampled (`VICTORY_VK_SAMPLE_DENIED`, on; `=0` off): see
/// [`texture_desc`].
pub(crate) fn sample_denied() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_SAMPLE_DENIED").map_or(true, |v| v != "0"))
}

/// `ImageUsageFlags` for the title's resource flags: sampled unless bit 3
/// (deny shader resource); bit 0 colour attachment (render target); bit 1
/// depth-stencil attachment; bit 2 storage (unordered access). The copy
/// bits are `tex::create`'s.
pub(crate) fn usage_of(flags: u32, dxgi: u32) -> vk::ImageUsageFlags {
    let mut usage = vk::ImageUsageFlags::empty();
    if flags & 8 == 0 {
        usage |= vk::ImageUsageFlags::SAMPLED;
    }
    if flags & 1 != 0 {
        usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
    }
    if flags & 2 != 0 {
        usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
    }
    // A depth/stencil image can't be a storage image on the card (D24S8 and
    // D32S8 with STORAGE: VK_ERROR_FORMAT_NOT_SUPPORTED), and vkdesc refuses
    // UAV views of depth anyway: the title's UAV flag on one is dropped.
    if flags & 4 != 0 && !is_depth_stencil(flags, dxgi) {
        usage |= vk::ImageUsageFlags::STORAGE;
    }
    usage
}

/// Whether an image of these title `flags` and (PC) `dxgi` format is a
/// depth/stencil image: the depth/stencil attachment bit, or a format with a
/// depth or stencil aspect.
pub(crate) fn is_depth_stencil(flags: u32, dxgi: u32) -> bool {
    flags & 2 != 0
        || victory_vk::fmt::from_dxgi(dxgi).is_some_and(|f| {
            f.aspect
                .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
        })
}
