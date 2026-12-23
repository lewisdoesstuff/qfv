//! How a texture view record sees an image: format, aspect, dimension, mips,
//! layers and component mapping, decoded without the image's handle.

use super::*;

// ---- textures (P3b) -----------------------------------------------------

/// What the texture side did since the process began.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TexCounts {
    /// Image descriptors written (by [`texture_view_fast`] and [`repoint()`]).
    pub views: u64,
    /// Records of a made texture that it cannot show (a view its flags,
    /// format or dimension forbid, or the card refused): a null of the slot's
    /// kind.
    pub unsupported: u64,
    /// [`repoint()`] calls that found slots, and the slots they rewrote.
    pub repoints: u64,
    pub repointed_slots: u64,
    /// Slots the reverse map holds now.
    pub mapped: u64,
    /// Reverse-map entries dropped because their texture was released.
    pub pruned: u64,
}

const TEX_N: usize = 5;
static TEX: [AtomicU64; TEX_N] = [const { AtomicU64::new(0) }; TEX_N];
pub(super) const T_VIEWS: usize = 0;
pub(super) const T_UNSUPPORTED: usize = 1;
pub(super) const T_REPOINTS: usize = 2;
pub(super) const T_REPOINTED: usize = 3;
pub(super) const T_PRUNED: usize = 4;

pub(super) fn count_tex(which: usize, n: u64) {
    TEX[which].fetch_add(n, Relaxed);
}

/// The texture counters now.
pub(crate) fn tex_counts() -> TexCounts {
    let c = |i: usize| TEX[i].load(Relaxed);
    let mapped: u64 = rev_shards()
        .iter()
        .map(|s| s.read().unwrap_or_else(|e| e.into_inner()).by_slot.len() as u64)
        .sum();
    TexCounts {
        views: c(T_VIEWS),
        unsupported: c(T_UNSUPPORTED),
        repoints: c(T_REPOINTS),
        repointed_slots: c(T_REPOINTED),
        mapped,
        pruned: c(T_PRUNED),
    }
}

/// How a texture view record sees an image: a `ViewDesc` without the image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Look {
    pub view_type: vk::ImageViewType,
    pub format: vk::Format,
    pub components: [vk::ComponentSwizzle; 4],
    pub base_mip: u32,
    pub mips: u32,
    pub base_layer: u32,
    pub layers: u32,
    pub aspect: vk::ImageAspectFlags,
    pub storage: bool,
}

impl Look {
    /// The view cache's key for this look at `image`.
    pub(crate) fn view_desc(&self, image: vk::Image) -> ViewDesc {
        ViewDesc {
            image,
            view_type: self.view_type,
            format: self.format,
            components: self.components,
            base_mip: self.base_mip,
            mips: self.mips,
            base_layer: self.base_layer,
            layers: self.layers,
            aspect: self.aspect,
            storage: self.storage,
            twin: false,
            ring: None,
        }
    }
}

/// "All the rest" in a view description's counts.
pub(super) const ALL: u32 = u32::MAX;

/// The format `format` (a view description's word 0) names, as the image is
/// made with it: `vk_tex::texture_desc` takes `pc_format(desc.format)` and
/// `tex::create` maps it with `fmt::from_dxgi`; a view does the same, and a
/// description with no format (0) shows the image's own.
pub(crate) fn view_dxgi(image_dxgi: u32, format: u32) -> u32 {
    if format == 0 {
        image_dxgi
    } else if image_dxgi == 28 && matches!(pc_format(format), 86 | 115) {
        // The RGBA8 stand-in of a 16-bit colour RT/storage texture
        // (`vk_tex::image_dxgi`): its views name the stand-in.
        28
    } else if image_dxgi == 10 && pc_format(format) == 67 {
        // The RGBA16F stand-in of an R9G9B9E5 RT/storage texture.
        10
    } else {
        pc_format(format)
    }
}

/// The plane a depth-stencil image's view reads: the depth or the stencil.
/// `image` and `view` are PC format numbers. `None` for a format the image
/// does not read as (a colour format of a depth image).
fn plane_of(image: u32, view: u32) -> Option<vk::ImageAspectFlags> {
    let depth = vk::ImageAspectFlags::DEPTH;
    let stencil = vk::ImageAspectFlags::STENCIL;
    match (image, view) {
        // D32S8: R32_FLOAT_X8X24 reads depth, X32_G8_UINT stencil.
        (19..=22, 19..=21) => Some(depth),
        (19..=22, 22) => Some(stencil),
        // D32 and D16, read as R32_FLOAT and R16_UNORM.
        (40, 40 | 41) | (55, 55 | 56) => Some(depth),
        // D24S8 (the console's 118-120 after `pc_format`): R24_UNORM_X8
        // reads depth, X24_G8_UINT stencil.
        (44..=47, 44..=46) => Some(depth),
        (44..=47, 47) => Some(stencil),
        _ => None,
    }
}

/// The Vulkan format and aspect of a view of an image of `image_dxgi`
/// (word 0 of the description is `format`).
pub(super) fn view_format(
    image_dxgi: u32,
    format: u32,
    unordered: bool,
) -> Result<(vk::Format, vk::ImageAspectFlags), &'static str> {
    let image = fmt::from_dxgi(image_dxgi).ok_or("the texture's format has no Vulkan format")?;
    let view_dxgi = view_dxgi(image_dxgi, format);
    let view = fmt::from_dxgi(view_dxgi).ok_or("the view's format has no Vulkan format")?;
    if image.aspect != vk::ImageAspectFlags::COLOR {
        if unordered {
            return Err("unordered access to a depth-stencil texture");
        }
        // One format, the image's own; the view names the plane.
        let plane = plane_of(image_dxgi, view_dxgi).ok_or("a colour view of a depth texture")?;
        return Ok((image.vk, plane));
    }
    if view.aspect != vk::ImageAspectFlags::COLOR {
        return Err("a depth view of a colour texture");
    }
    if view.vk != image.vk && !fmt::view_family(image_dxgi).contains(&view.vk) {
        return Err("a format outside the texture's family");
    }
    // Main 12-04 (runs 1268-1271): the translated programs read every
    // texture as float (`textureLoad.f32`, `textureGather.f32`); a sampled
    // view of 32-bit integer channels may be made as the 32-bit float format
    // of the same shape (the same bits). `VICTORY_VK_UINT_AS_FLOAT=1`; off by
    // default: run 1271 showed no change (the black indirect light was the
    // depth textures' dropped UAV writes: `vk_tex::twin`).
    if !unordered && uint_as_float() {
        let f = match view.vk {
            vk::Format::R32_UINT | vk::Format::R32_SINT => Some(vk::Format::R32_SFLOAT),
            vk::Format::R32G32_UINT | vk::Format::R32G32_SINT => Some(vk::Format::R32G32_SFLOAT),
            vk::Format::R32G32B32A32_UINT | vk::Format::R32G32B32A32_SINT => {
                Some(vk::Format::R32G32B32A32_SFLOAT)
            }
            _ => None,
        };
        if let Some(f) = f.filter(|f| *f == image.vk || fmt::view_family(image_dxgi).contains(f)) {
            return Ok((f, vk::ImageAspectFlags::COLOR));
        }
    }
    Ok((view.vk, vk::ImageAspectFlags::COLOR))
}

fn uint_as_float() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_UINT_AS_FLOAT").is_ok_and(|v| v == "1"))
}

/// `D3D12_SHADER_COMPONENT_MAPPING` (word 2 of a shader view): three bits a
/// component (0-3 a source component, 4 zero, 5 one). A mapping without the
/// always-set bit (1 << 12) is no mapping: the identity.
fn components_of(mapping: u32) -> [vk::ComponentSwizzle; 4] {
    use vk::ComponentSwizzle as C;
    let mut out = [C::IDENTITY; 4];
    if mapping & 0x1000 == 0 {
        return out;
    }
    for (k, slot) in out.iter_mut().enumerate() {
        let m = (mapping >> (3 * k)) & 7;
        *slot = match m {
            0..=3 if m as usize == k => C::IDENTITY,
            0 => C::R,
            1 => C::G,
            2 => C::B,
            3 => C::A,
            4 => C::ZERO,
            5 => C::ONE,
            _ => C::IDENTITY,
        };
    }
    out
}

/// A stencil view's mapping. D3D12's X24_G8 and X32_G8 views give the
/// stencil in green; a Vulkan stencil-aspect view gives it in red. So a read
/// of green takes red, red and blue read 0 and alpha 1 (vkd3d-proton does the
/// same). `VICTORY_VK_STENCIL_SWIZZLE=0` leaves the mapping alone.
fn stencil_components(c: [vk::ComponentSwizzle; 4]) -> [vk::ComponentSwizzle; 4] {
    use vk::ComponentSwizzle as C;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("VICTORY_VK_STENCIL_SWIZZLE").map_or(true, |v| v != "0")) {
        return c;
    }
    let identity = [C::R, C::G, C::B, C::A];
    let mut out = c;
    for (k, slot) in out.iter_mut().enumerate() {
        let from = if *slot == C::IDENTITY {
            identity[k]
        } else {
            *slot
        };
        *slot = match from {
            C::G => C::R,
            C::R | C::B => C::ZERO,
            C::A => C::ONE,
            other => other,
        };
    }
    out
}

/// Whether Vulkan can show `image` as a cube (`tex::create` sets
/// `CUBE_COMPATIBLE` by this rule).
fn cube_compatible(image: &tex::TextureDesc) -> bool {
    image.image_type == vk::ImageType::TYPE_2D
        && image.samples == vk::SampleCountFlags::TYPE_1
        && image.layers >= 6
        && image.extent.width == image.extent.height
}

/// Decodes a texture view record (`words` the ten words of a shader view:
/// format, dimension, component mapping, a pad, then the dimension's fields;
/// of an unordered one: format, dimension, then the fields; none: the
/// resource's own) against the image `image`: its format, view type, ranges
/// and aspect. `Err`: a view the image cannot show.
///
/// - A shader view needs the texture's sampled flag, an unordered one its
///   storage flag (and a texture of one sample; never a depth format).
/// - Counts of -1 and counts past the end take the rest. A count of 0 is no
///   view. An unordered view names one mip. A cube is six layers of a square
///   texture; a cube array a multiple of six.
/// - The plane slice and the minimum LOD clamp are not carried: the format
///   names the plane, and Vulkan has no clamp per view.
/// - A 3-D unordered view of part of the slices is refused (Vulkan's storage
///   view is the whole mip).
pub(crate) fn look(
    words: Option<&[u32; 10]>,
    unordered: bool,
    image: &tex::TextureDesc,
) -> Result<Look, &'static str> {
    use vk::ImageViewType as V;
    let needed = if unordered {
        vk::ImageUsageFlags::STORAGE
    } else {
        vk::ImageUsageFlags::SAMPLED
    };
    if !image.usage.contains(needed) {
        return Err("the texture's flags forbid this kind of view");
    }
    let multisampled = image.samples != vk::SampleCountFlags::TYPE_1;
    if unordered && multisampled {
        return Err("unordered access to a multisampled texture");
    }
    let (format, aspect) = view_format(image.dxgi, words.map_or(0, |w| w[0]), unordered)?;
    let three_d = image.image_type == vk::ImageType::TYPE_3D;
    let dimension = words.map_or(0, |w| w[1]);
    // The dimension's own fields start at word 4 (shader) or 2 (unordered).
    let field = |i: usize| words.map_or(0, |w| w[if unordered { 2 } else { 4 } + i]);
    // (type, first mip, mips, first layer, layers) as asked.
    let (view_type, base_mip, mips, base_layer, layers) = match (unordered, dimension) {
        (_, 0) => {
            let array = image.layers > 1;
            let ty = match image.image_type {
                vk::ImageType::TYPE_1D if array => V::TYPE_1D_ARRAY,
                vk::ImageType::TYPE_1D => V::TYPE_1D,
                vk::ImageType::TYPE_3D => V::TYPE_3D,
                _ if array => V::TYPE_2D_ARRAY,
                _ => V::TYPE_2D,
            };
            (ty, 0, if unordered { 1 } else { ALL }, 0, ALL)
        }
        (false, 2) => (V::TYPE_1D, field(0), field(1), 0, 1),
        (false, 3) => (V::TYPE_1D_ARRAY, field(0), field(1), field(2), field(3)),
        (false, 4) => (V::TYPE_2D, field(0), field(1), 0, 1),
        (false, 5) => (V::TYPE_2D_ARRAY, field(0), field(1), field(2), field(3)),
        (false, 6) => (V::TYPE_2D, 0, 1, 0, 1),
        (false, 7) => (V::TYPE_2D_ARRAY, 0, 1, field(0), field(1)),
        (false, 8) => (V::TYPE_3D, field(0), field(1), 0, 1),
        (false, 9) => (V::CUBE, field(0), field(1), 0, 6),
        (false, 10) => {
            let cubes = field(3);
            let layers = if cubes == ALL {
                ALL
            } else {
                cubes.checked_mul(6).ok_or("too many cubes")?
            };
            (V::CUBE_ARRAY, field(0), field(1), field(2), layers)
        }
        (true, 2) => (V::TYPE_1D, field(0), 1, 0, 1),
        (true, 3) => (V::TYPE_1D_ARRAY, field(0), 1, field(1), field(2)),
        (true, 4) => (V::TYPE_2D, field(0), 1, 0, 1),
        (true, 5) => (V::TYPE_2D_ARRAY, field(0), 1, field(1), field(2)),
        (true, 8) => {
            let depth = (image.extent.depth >> field(0).min(31)).max(1);
            let (first, size) = (field(1), field(2));
            if first != 0 || (size != ALL && size < depth) {
                return Err("an unordered view of part of a 3-D texture's slices");
            }
            (V::TYPE_3D, field(0), 1, 0, 1)
        }
        _ => return Err("not a view of a texture of this kind"),
    };
    let wants_ms = if dimension == 0 {
        multisampled
    } else {
        !unordered && matches!(dimension, 6 | 7)
    };
    if wants_ms != multisampled {
        return Err("the view's sample count is not the texture's");
    }
    let fits = match view_type {
        V::TYPE_1D | V::TYPE_1D_ARRAY => image.image_type == vk::ImageType::TYPE_1D,
        V::TYPE_3D => three_d,
        _ => image.image_type == vk::ImageType::TYPE_2D,
    };
    if !fits {
        return Err("the view's dimension is not the texture's");
    }
    if base_mip >= image.mips || mips == 0 {
        return Err("a view of mips the texture does not have");
    }
    let mips = if mips == ALL {
        image.mips - base_mip
    } else {
        mips.min(image.mips - base_mip)
    };
    let (base_layer, layers) = if three_d {
        (0, 1)
    } else {
        if base_layer >= image.layers || layers == 0 {
            return Err("a view of layers the texture does not have");
        }
        let left = image.layers - base_layer;
        (
            base_layer,
            if layers == ALL {
                left
            } else {
                layers.min(left)
            },
        )
    };
    let layers = match view_type {
        V::CUBE if layers != 6 => return Err("a cube of other than six faces"),
        V::CUBE_ARRAY => layers - layers % 6,
        _ => layers,
    };
    if matches!(view_type, V::CUBE | V::CUBE_ARRAY) && (layers == 0 || !cube_compatible(image)) {
        return Err("a cube of a texture that is no cube");
    }
    Ok(Look {
        view_type,
        format,
        components: if unordered {
            [vk::ComponentSwizzle::IDENTITY; 4]
        } else if aspect == vk::ImageAspectFlags::STENCIL {
            stencil_components(components_of(words.map_or(0, |w| w[2])))
        } else {
            components_of(words.map_or(0, |w| w[2]))
        },
        base_mip,
        mips,
        base_layer,
        layers,
        aspect,
        storage: unordered,
    })
}

/// `l` (a look at the texture's title levels) at an image that holds the
/// levels from `first` on (WP-20b shrink: image level 0 is title mip
/// `first`). A sampled view's mips shift down by `first`; one that asks for
/// finer levels than the image holds starts at the finest it holds (as a
/// minimum-LOD clamp would), and one that asks only for levels it lacks
/// sees that finest level alone. An unordered view of a level the image
/// lacks is refused: its writes would land on another level.
pub(crate) fn resident(mut l: Look, first: u32) -> Result<Look, &'static str> {
    if l.base_mip >= first {
        l.base_mip -= first;
        return Ok(l);
    }
    if l.storage {
        return Err("an unordered view of a level the card does not hold (shrunk)");
    }
    l.mips = (l.base_mip + l.mips).saturating_sub(first).max(1);
    l.base_mip = 0;
    Ok(l)
}
