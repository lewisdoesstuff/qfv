//! The title's subresources, extents and boxes on Vulkan images, and which
//! copies between formats go as they are, by blocks, or through a buffer.

use super::*;

// ---- pure helpers -----------------------------------------------------

/// A subresource index of the title as (mip, layer, plane).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Sub {
    /// The title's mip level (extents come from it).
    pub mip: u32,
    /// The image's level for it: `mip - first_level` (main 12-03, run 1214:
    /// residency holds levels `first_level..`; a copy at the title's index
    /// faulted the card). Equal to `mip` from `split_subresource`.
    pub level: u32,
    pub layer: u32,
    pub plane: u32,
}

/// D3D12's subresource index: `mip + layer * mips + plane * mips * layers`.
/// `None` for a texture with no mips or layers.
pub(crate) fn split_subresource(index: u32, mips: u32, layers: u32) -> Option<Sub> {
    let per_plane = mips.checked_mul(layers).filter(|&n| n > 0)?;
    Some(Sub {
        mip: index % mips,
        level: index % mips,
        layer: (index / mips) % layers,
        plane: index / per_plane,
    })
}

/// The aspects an image of `format` has.
/// A copy refused for its formats (`Why::Format`), with what the site saw:
/// the first 16 are logged (run 1117: 944 CopyTextureRegion refusals that
/// named no format).
pub(super) fn format_refused(site: &'static str, detail: std::fmt::Arguments) -> Why {
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
        tracing::warn!(site, detail = %detail, "vk: a copy refused for its formats (logged for the first 16)");
    }
    Why::Format
}

pub(crate) fn aspects_of(format: vk::Format) -> vk::ImageAspectFlags {
    use vk::Format as F;
    match format {
        F::D16_UNORM | F::D32_SFLOAT | F::X8_D24_UNORM_PACK32 => vk::ImageAspectFlags::DEPTH,
        F::D16_UNORM_S8_UINT | F::D24_UNORM_S8_UINT | F::D32_SFLOAT_S8_UINT => {
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        }
        F::S8_UINT => vk::ImageAspectFlags::STENCIL,
        _ => vk::ImageAspectFlags::COLOR,
    }
}

/// The aspect of plane `plane` of an image with `aspects`: colour has one
/// plane, depth with stencil has depth then stencil.
pub(crate) fn plane_aspect(
    aspects: vk::ImageAspectFlags,
    plane: u32,
) -> Option<vk::ImageAspectFlags> {
    const COLOR: vk::ImageAspectFlags = vk::ImageAspectFlags::COLOR;
    const DEPTH: vk::ImageAspectFlags = vk::ImageAspectFlags::DEPTH;
    const STENCIL: vk::ImageAspectFlags = vk::ImageAspectFlags::STENCIL;
    let both = vk::ImageAspectFlags::from_raw(DEPTH.as_raw() | STENCIL.as_raw());
    match plane {
        0 if aspects == COLOR => Some(COLOR),
        0 if aspects == DEPTH || aspects == both => Some(DEPTH),
        0 if aspects == STENCIL => Some(STENCIL),
        1 if aspects == both => Some(STENCIL),
        _ => None,
    }
}

/// The extent of mip level `mip` of an image of `extent`.
pub(crate) fn mip_extent(extent: vk::Extent3D, mip: u32) -> vk::Extent3D {
    let m = mip.min(31);
    vk::Extent3D {
        width: (extent.width >> m).max(1),
        height: (extent.height >> m).max(1),
        depth: (extent.depth >> m).max(1),
    }
}

/// The source corner and the extent of a texture to texture copy: the
/// source `box` (`[left, top, front, right, bottom, back]`; none: all of
/// `src`, the mip's extent), cut to what the source has and what the
/// destination has from `dst_at`. `None` when nothing is left.
pub(crate) fn copy_extent(
    src_box: Option<[u32; 6]>,
    src: vk::Extent3D,
    dst_at: [u32; 3],
    dst: vk::Extent3D,
) -> Option<([u32; 3], vk::Extent3D)> {
    let b = src_box.unwrap_or([0, 0, 0, src.width, src.height, src.depth]);
    let axis = |from: u32, to: u32, have: u32, at: u32, room: u32| {
        let from_have = to.min(have).checked_sub(from)?;
        let to_room = room.checked_sub(at)?;
        let n = from_have.min(to_room);
        (n > 0).then_some(n)
    };
    let width = axis(b[0], b[3], src.width, dst_at[0], dst.width)?;
    let height = axis(b[1], b[4], src.height, dst_at[1], dst.height)?;
    let depth = axis(b[2], b[5], src.depth, dst_at[2], dst.depth)?;
    Some((
        [b[0], b[1], b[2]],
        vk::Extent3D {
            width,
            height,
            depth,
        },
    ))
}

/// Whether two boxes of one subresource share texels.
pub(crate) fn boxes_overlap(a: ([u32; 3], vk::Extent3D), b: ([u32; 3], vk::Extent3D)) -> bool {
    let axis = |a0: u32, an: u32, b0: u32, bn: u32| {
        u64::from(a0) < u64::from(b0) + u64::from(bn)
            && u64::from(b0) < u64::from(a0) + u64::from(an)
    };
    axis(a.0[0], a.1.width, b.0[0], b.1.width)
        && axis(a.0[1], a.1.height, b.0[1], b.1.height)
        && axis(a.0[2], a.1.depth, b.0[2], b.1.depth)
}

/// A copy between an uncompressed colour format and a block-compressed one
/// of the same block size (D3D12's CopyTextureRegion and Vulkan's
/// vkCmdCopyImage both allow it: one texel of the uncompressed side per
/// block of the other). The two block sizes, source then destination.
/// Run 1120: the title encodes BC blocks into R32G32B32A32_UINT and copies
/// them into BC3 (971 refused a minute).
pub(crate) fn block_copy(src_dxgi: u32, dst_dxgi: u32) -> Option<((u32, u32), (u32, u32))> {
    let (s, d) = (
        victory_vk::fmt::from_dxgi(src_dxgi)?,
        victory_vk::fmt::from_dxgi(dst_dxgi)?,
    );
    let colour = vk::ImageAspectFlags::COLOR;
    (s.aspect == colour
        && d.aspect == colour
        && s.block_bytes == d.block_bytes
        && s.block != d.block
        && (s.block == (1, 1) || d.block == (1, 1)))
        .then_some((s.block, d.block))
}

/// [`copy_extent`] for a [`block_copy`]: the box (source texels) and the
/// corner `xyz` (destination texels) on their block grids, cut to both
/// images in blocks; the extent in source texels (Vulkan's unit for such a
/// copy), a source's partial edge block cut to its texels.
pub(crate) fn block_copy_extent(
    src_box: Option<[u32; 6]>,
    src: vk::Extent3D,
    src_block: (u32, u32),
    xyz: [u32; 3],
    dst: vk::Extent3D,
    dst_block: (u32, u32),
) -> Result<([u32; 3], vk::Extent3D), Why> {
    let b = src_box.unwrap_or([0, 0, 0, src.width, src.height, src.depth]);
    let axis = |from: u32, to: u32, have: u32, sb: u32, at: u32, room: u32, db: u32| {
        if from % sb != 0 || at % db != 0 {
            return Err(Why::Alignment);
        }
        let src_blocks = to.min(have).div_ceil(sb).checked_sub(from / sb);
        let dst_blocks = room.div_ceil(db).checked_sub(at / db);
        let n = src_blocks.zip(dst_blocks).map(|(a, b)| a.min(b));
        match n {
            Some(n) if n > 0 => Ok((n * sb).min(have - from)),
            _ => Err(Why::Empty),
        }
    };
    let width = axis(
        b[0],
        b[3],
        src.width,
        src_block.0,
        xyz[0],
        dst.width,
        dst_block.0,
    )?;
    let height = axis(
        b[1],
        b[4],
        src.height,
        src_block.1,
        xyz[1],
        dst.height,
        dst_block.1,
    )?;
    let depth = axis(b[2], b[5], src.depth, 1, xyz[2], dst.depth, 1)?;
    Ok((
        [b[0], b[1], b[2]],
        vk::Extent3D {
            width,
            height,
            depth,
        },
    ))
}

/// Whether a copy from an image of `src` (DXGI format `src_dxgi`) to one of
/// `dst` can go through as it is: one format, or both in one view family
/// (texel size alone decides on the card, and a family has one size).
pub(crate) fn copy_compatible(src_dxgi: u32, src: vk::Format, dst: vk::Format) -> bool {
    src == dst || victory_vk::fmt::view_family(src_dxgi).contains(&dst)
}

/// r1z2 (run 1154: `CopyTextureRegion` of a D32_SFLOAT_S8_UINT depth plane
/// into an R32_TYPELESS depth buffer, a D32_SFLOAT image since r1w, was
/// refused, and the title read what the copy should have written): the
/// bytes per texel of `aspect` when a plane of `src` can go into `dst`
/// through a buffer, i.e. both images have the aspect and it is stored
/// alike (32-bit float depth, 16-bit depth, 24-bit depth, 8-bit stencil),
/// while the formats differ (`vkCmdCopyImage` needs one depth/stencil
/// format on both sides). `None` otherwise.
pub(crate) fn depth_trip_bytes(
    src: vk::Format,
    dst: vk::Format,
    aspect: vk::ImageAspectFlags,
) -> Option<u32> {
    use vk::Format as F;
    if src == dst {
        return None;
    }
    // (kind, bytes in a buffer copy) of the aspect in a format.
    let kind = |f: vk::Format| -> Option<(u8, u32)> {
        if aspect == vk::ImageAspectFlags::DEPTH {
            match f {
                F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT => Some((0, 4)),
                F::D16_UNORM | F::D16_UNORM_S8_UINT => Some((1, 2)),
                F::D24_UNORM_S8_UINT | F::X8_D24_UNORM_PACK32 => Some((2, 4)),
                _ => None,
            }
        } else if aspect == vk::ImageAspectFlags::STENCIL {
            match f {
                F::S8_UINT
                | F::D16_UNORM_S8_UINT
                | F::D24_UNORM_S8_UINT
                | F::D32_SFLOAT_S8_UINT => Some((3, 1)),
                _ => None,
            }
        } else {
            None
        }
    };
    match (kind(src), kind(dst)) {
        (Some(a), Some(b)) if a == b => Some(a.1),
        _ => None,
    }
}

/// The regions of a whole-resource copy (`CopyResource`): every mip level
/// of both (`mips`), every layer (`layers`), each cut to the smaller of the
/// two mip extents.
pub(crate) fn whole_regions(
    src: vk::Extent3D,
    dst: vk::Extent3D,
    mips: u32,
    layers: u32,
    aspect: vk::ImageAspectFlags,
    firsts: (u32, u32),
) -> Vec<vk::ImageCopy2<'static>> {
    // Only the levels both images hold (residency: `first_level..`).
    (firsts.0.max(firsts.1)..mips)
        .map(|mip| {
            let (s, d) = (mip_extent(src, mip), mip_extent(dst, mip));
            let layers_at = |level: u32| vk::ImageSubresourceLayers {
                aspect_mask: aspect,
                mip_level: level,
                base_array_layer: 0,
                layer_count: layers,
            };
            vk::ImageCopy2::default()
                .src_subresource(layers_at(mip - firsts.0))
                .dst_subresource(layers_at(mip - firsts.1))
                .extent(vk::Extent3D {
                    width: s.width.min(d.width),
                    height: s.height.min(d.height),
                    depth: s.depth.min(d.depth),
                })
        })
        .collect()
}
