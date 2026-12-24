//! Copies between a buffer footprint and a subresource, planned.

use super::*;

/// A title footprint, field for field as `resource::PlacedFootprint`
/// keeps it.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Fp {
    pub offset: u64,
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub row_pitch: u32,
}

/// The fields of `f`.
pub(crate) fn fp_of(f: PlacedFootprint) -> Fp {
    Fp {
        offset: f.offset,
        format: f.format,
        width: f.width,
        height: f.height,
        depth: f.depth,
        row_pitch: f.row_pitch,
    }
}

/// A texel block's shape and size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    pub block: (u32, u32),
    pub block_bytes: u32,
}

/// The layout of a title format number (as the footprints and descriptions
/// say it, the console's included).
pub(crate) fn layout_of(format: u32) -> Option<Layout> {
    layout_of_dxgi(victory_decode::format::pc_format(format))
}

/// The layout of a PC DXGI format.
pub(crate) fn layout_of_dxgi(dxgi: u32) -> Option<Layout> {
    let f = victory_vk::fmt::from_dxgi(dxgi)?;
    Some(Layout {
        block: f.block,
        block_bytes: f.block_bytes,
    })
}

/// Which way a footprint copy goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Dir {
    /// Buffer to image: the box is of the footprint, `xyz` the image corner.
    ToImage,
    /// Image to buffer: the box is of the image, the footprint's origin is
    /// the destination.
    ToBuffer,
}

/// A footprint copy: the region (its buffer offset is `0`: the caller adds
/// the card offset of the footprint's first byte plus `shift`), the bytes
/// from the footprint's first byte to the first byte it touches, and how
/// many bytes it touches from there.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Planned {
    pub region: vk::BufferImageCopy2<'static>,
    pub shift: u64,
    pub span: u64,
}

/// The bytes a `extent`-sized copy touches in a buffer laid out with rows of
/// `pitch` bytes and slices of `image_height` texel rows.
pub(crate) fn span_of(pitch: u32, image_height: u32, l: Layout, extent: vk::Extent3D) -> u64 {
    let (bw, bh) = (u64::from(l.block.0), u64::from(l.block.1));
    let slice = u64::from(pitch) * u64::from(image_height).div_ceil(bh);
    let rows = u64::from(extent.height).div_ceil(bh);
    let last = u64::from(extent.width).div_ceil(bw) * u64::from(l.block_bytes);
    u64::from(extent.depth).saturating_sub(1) * slice
        + rows.saturating_sub(1) * u64::from(pitch)
        + last
}

/// The image side of a footprint copy: one subresource.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Subject {
    /// The extent of its mip level.
    pub extent: vk::Extent3D,
    pub aspect: vk::ImageAspectFlags,
    pub mip: u32,
    /// The Vulkan base array layer.
    pub layer: u32,
}

/// Plans the copy of a footprint `fp` (laid out as `l`) with the image
/// subresource `s`. `xyz` is the destination corner of an upload;
/// `src_box` the box of the footprint (an upload) or of the image (a read
/// back); none: all of it.
pub(crate) fn plan_footprint(
    dir: Dir,
    fp: &Fp,
    l: Layout,
    s: &Subject,
    xyz: [u32; 3],
    src_box: Option<[u32; 6]>,
) -> Result<Planned, Why> {
    let mip_extent = s.extent;
    let (bw, bh) = l.block;
    if l.block_bytes == 0 || fp.row_pitch % l.block_bytes != 0 {
        return Err(Why::Alignment);
    }
    let row_length = fp.row_pitch / l.block_bytes * bw;
    let fp_extent = vk::Extent3D {
        width: fp.width,
        height: fp.height,
        depth: fp.depth.max(1),
    };
    let whole = match dir {
        Dir::ToImage => fp_extent,
        Dir::ToBuffer => mip_extent,
    };
    let b = src_box.unwrap_or([0, 0, 0, whole.width, whole.height, whole.depth]);
    if b[3] < b[0] || b[4] < b[1] || b[5] < b[2] {
        return Err(Why::Bounds);
    }
    let want = [b[3] - b[0], b[4] - b[1], b[5] - b[2]];
    let corner = [b[0], b[1], b[2]];
    let (fp_origin, image_at) = match dir {
        Dir::ToImage => (corner, xyz),
        Dir::ToBuffer => ([0; 3], corner),
    };
    let room = |have: u32, at: u32| have.checked_sub(at);
    let axis = |want: u32, a: Option<u32>, b: Option<u32>| match (a, b) {
        (Some(a), Some(b)) => Some(want.min(a).min(b)),
        _ => None,
    };
    let (Some(width), Some(height), Some(depth)) = (
        axis(
            want[0],
            room(fp_extent.width, fp_origin[0]),
            room(mip_extent.width, image_at[0]),
        ),
        axis(
            want[1],
            room(fp_extent.height, fp_origin[1]),
            room(mip_extent.height, image_at[1]),
        ),
        axis(
            want[2],
            room(fp_extent.depth, fp_origin[2]),
            room(mip_extent.depth, image_at[2]),
        ),
    ) else {
        return Err(Why::Bounds);
    };
    if width == 0 || height == 0 || depth == 0 {
        return Err(Why::Empty);
    }
    if fp_origin[0] % bw != 0 || fp_origin[1] % bh != 0 {
        return Err(Why::Alignment);
    }
    if row_length < width.div_ceil(bw) * bw {
        return Err(Why::Bounds);
    }
    let extent = vk::Extent3D {
        width,
        height,
        depth,
    };
    let slice = u64::from(fp.row_pitch) * u64::from(fp.height).div_ceil(u64::from(bh));
    let shift = u64::from(fp_origin[2]) * slice
        + u64::from(fp_origin[1] / bh) * u64::from(fp.row_pitch)
        + u64::from(fp_origin[0] / bw) * u64::from(l.block_bytes);
    let to_i32 = |v: u32| i32::try_from(v).map_err(|_| Why::Bounds);
    let region = vk::BufferImageCopy2::default()
        .buffer_row_length(row_length)
        .buffer_image_height(fp.height)
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: s.aspect,
            mip_level: s.mip,
            base_array_layer: s.layer,
            layer_count: 1,
        })
        .image_offset(vk::Offset3D {
            x: to_i32(image_at[0])?,
            y: to_i32(image_at[1])?,
            z: to_i32(image_at[2])?,
        })
        .image_extent(extent);
    Ok(Planned {
        region,
        shift,
        span: span_of(fp.row_pitch, fp.height, l, extent),
    })
}

/// Whether `offset` is one a buffer to image copy of texels of `block_bytes`
/// may start at.
pub(crate) fn offset_ok(offset: u64, block_bytes: u32) -> bool {
    offset % 4 == 0 && block_bytes > 0 && offset % u64::from(block_bytes) == 0
}
