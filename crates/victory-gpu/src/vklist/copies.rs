//! Copies, clears, resolves and barriers of the title's lists under
//! `VICTORY_BACKEND=vk` (work package P6; `victory-notes/vk/WORK-PACKAGES.md`,
//! `frontend-surface-2026-12-02.md` §3.2 L06-L14 and §3.7 R11).
//!
//! `list.rs` calls in here at the start of each of these list methods,
//! before `defer!`, when the list has a vk [`Side`]. Everything goes to the
//! list's recording:
//!
//! - **Barriers** (L06, L07): the title's transitions, aliasing and unordered
//!   access barriers become `Recorder::barrier` calls. Images rest in
//!   `GENERAL`, so a transition is an execution and memory barrier, not a
//!   layout change; a barrier that names a buffer adds one unordered access
//!   barrier, as on D3D12 (the host's buffers there are copies, ours are
//!   title memory the card writes). The enhanced barrier groups (0x490) have
//!   no decode yet: each is one global barrier with full sync and access,
//!   counted (`coarse_barriers`).
//! - **Buffer copies** (L08, L09, L14): both ranges go through
//!   `Backend::resolve` on the recording's snapshot; the source is named,
//!   the destination is a GPU write.
//! - **Texture copies** (L09, L10, R11): textures come from
//!   `vk_tex::global().get_or_create`, as P5b's targets do, and the list
//!   holds them. A D3D12 subresource index is `mip + layer * mips + plane *
//!   mips * layers`; texture to texture is `copy_image`, a footprint in a
//!   title buffer to a texture is `copy_buffer_to_image`, and a texture to a
//!   footprint (a read back) is `copy_image_to_buffer` straight into the
//!   resolved title buffer, a GPU write: the buffer is title memory, so
//!   there is no read-back step. There are no stand-in formats: copies
//!   between formats of one view family go through, anything else is
//!   skipped and counted (`copy_format`).
//! - **Resolve** (L11): `Recorder::resolve` of the extent both images have.
//! - **Clears** (L12, L13): the view records are decoded as P5b's targets
//!   are (`target_view`); the title's rectangles (none: all) are clamped to
//!   the view.
//!
//! What is not done is skipped and counted, never guessed ([`counts`]).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use ash::vk;
use victory_decode::barrier::{Barrier as TitleBarrier, Decoded};
use victory_mem::Range;
use victory_vk::addr::{AddrTable, Resolved};
use victory_vk::backend::Backend;
use victory_vk::list::{ColorTarget, DepthTarget, Recorder};
use victory_vk::sync::{ConsoleBarrier, barrier_access, barrier_sync};
use victory_vk::tex::Texture;
use windows::Win32::Foundation::RECT;

use super::{Phase, Side, TargetErr, TargetView, target_view};

/// Wave 19A: r1z2 depth planes copied by `Recorder::depth_to_depth` (no
/// buffer): `[copies, bytes]` (the `vk w19a (10 s)` line).
pub(crate) static W19A_R1Z2: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
use crate::object::This;
use crate::resource::PlacedFootprint;
use crate::vk_tex::{TexImage, TexKey, VkTexture};

// ---- counters ---------------------------------------------------------

/// Why a copy, clear, resolve or barrier was skipped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    /// The recording is not open or failed earlier.
    NoRecording,
    /// A buffer range has no card home (or runs past it).
    Unresolved,
    /// A range, subresource or argument the call names is outside what it
    /// names, or missing.
    Bounds,
    /// The formats cannot be copied between as they are (`copy_format`):
    /// outside one view family, a footprint of another texel size,
    /// multi-plane depth, another sample count.
    Format,
    /// A footprint the card cannot take: a row pitch that is not whole texel
    /// blocks, an offset that is not a multiple of the texel block, a box
    /// that is not whole blocks.
    Alignment,
    /// The two sides are one range of one buffer or image.
    Overlap,
    /// No vk texture could be made.
    NoTexture,
    /// A combination of resource kinds a copy does not have.
    Kind,
    /// A resolve between sample counts it does not take.
    Samples,
    /// A clear of a handle with no view record.
    NoTarget,
    /// A clear of a format the card cannot render to.
    Unrenderable,
    /// Nothing to do: an empty extent, or rectangles that are all outside.
    Empty,
    /// A subresource the image does not hold (residency keeps levels
    /// `first_level..`): skipped.
    NotHeld,
}

const WHYS: usize = 13;
const WHY_NAMES: [&str; WHYS] = [
    "recording not open",
    "no card home for a buffer range",
    "outside what it names",
    "copy_format",
    "footprint alignment",
    "overlapping sides",
    "no vk texture",
    "resource kinds not copied",
    "resolve samples",
    "no view record to clear",
    "unrenderable format",
    "nothing to copy or clear",
    "level not held (residency)",
];

/// What was recorded since the process began.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    /// Barriers handed to the recorder (a call's barriers are one memory
    /// barrier there).
    pub barriers: u64,
    /// Enhanced barrier groups, each recorded as one global barrier.
    pub coarse_barriers: u64,
    /// Calls that named a buffer, so got one unordered access barrier.
    pub buffer_barriers: u64,
    /// Barriers of a type this build does not know (left out).
    pub unknown_barriers: u64,
    /// Buffer to buffer copies (`CopyBufferRegion`, `CopyMemoryToMemoryX`,
    /// `CopyResource` of buffers).
    pub buffer_copies: u64,
    /// Texture to texture copies, whole resources or regions.
    pub texture_copies: u64,
    /// Footprints in buffers copied into textures.
    pub uploads: u64,
    /// Textures copied into footprints in buffers (read backs).
    pub readbacks: u64,
    /// Resolves.
    pub resolves: u64,
    /// Render target clears.
    pub color_clears: u64,
    /// Depth and stencil clears.
    pub depth_clears: u64,
    /// Skipped, by [`Why`].
    pub skipped: [u64; WHYS],
}

#[derive(Clone, Copy)]
enum K {
    Barriers,
    Coarse,
    BufferBarriers,
    UnknownBarriers,
    BufferCopies,
    TextureCopies,
    Uploads,
    Readbacks,
    Resolves,
    ColorClears,
    DepthClears,
    /// r1z2 depth-plane copies between formats through device-local scratch
    /// (`VICTORY_VK_TRIP_VRAM`) and through host staging.
    TripsVram,
    TripsStaged,
}
const KINDS: usize = K::TripsStaged as usize + 1;

/// `VICTORY_VK_TRIP_VRAM` (default on; `=0` host staging): a depth or
/// stencil plane copied between two formats (r1z2) goes through the
/// recording's device-local trip buffer ([`victory_vk::list::Recorder::
/// trip_buffer`]) with a transfer-to-transfer barrier between its two
/// halves, instead of host-cached staging (system memory: run 1787's card
/// time, ~17 such copies a frame, ~63 us a half over the bus) and a coarse
/// barrier. The same commands and bytes; the title's barriers order the
/// images as for a direct copy.
fn trip_vram_on() -> bool {
    crate::toggled!("VICTORY_VK_TRIP_VRAM", on)
}

/// The buffer (and offset in it) a copy between formats goes through.
struct TripThrough {
    buffer: vk::Buffer,
    offset: u64,
}

static COUNTS: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static SKIPPED: [AtomicU64; WHYS] = [const { AtomicU64::new(0) }; WHYS];

fn count(which: K, n: u64) {
    COUNTS[which as usize].fetch_add(n, Relaxed);
}

/// Counts a skip and says it the first time, per reason.
fn skip(why: Why, what: &str) {
    SKIPPED[why as usize].fetch_add(1, Relaxed);
    static SAID: [AtomicBool; WHYS] = [const { AtomicBool::new(false) }; WHYS];
    if !SAID[why as usize].swap(true, Relaxed) {
        tracing::warn!(
            reason = WHY_NAMES[why as usize],
            what,
            "vk: a copy, clear, resolve or barrier is skipped (said once per reason)"
        );
    }
}

/// The counters.
pub(crate) fn counts() -> Counts {
    let c = |k: K| COUNTS[k as usize].load(Relaxed);
    Counts {
        barriers: c(K::Barriers),
        coarse_barriers: c(K::Coarse),
        buffer_barriers: c(K::BufferBarriers),
        unknown_barriers: c(K::UnknownBarriers),
        buffer_copies: c(K::BufferCopies),
        texture_copies: c(K::TextureCopies),
        uploads: c(K::Uploads),
        readbacks: c(K::Readbacks),
        resolves: c(K::Resolves),
        color_clears: c(K::ColorClears),
        depth_clears: c(K::DepthClears),
        skipped: std::array::from_fn(|i| SKIPPED[i].load(Relaxed)),
    }
}

/// The counters as a line, once per 600 frames.
fn log_now() {
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    let bucket = crate::frame::current() / 600;
    if bucket == 0 || LOGGED.fetch_max(bucket, Relaxed) >= bucket {
        return;
    }
    let n = counts();
    tracing::info!(
        barriers = n.barriers,
        coarse_barriers = n.coarse_barriers,
        buffer_barriers = n.buffer_barriers,
        unknown_barriers = n.unknown_barriers,
        buffer_copies = n.buffer_copies,
        texture_copies = n.texture_copies,
        uploads = n.uploads,
        readbacks = n.readbacks,
        resolves = n.resolves,
        color_clears = n.color_clears,
        depth_clears = n.depth_clears,
        trips_vram = COUNTS[K::TripsVram as usize].load(Relaxed),
        trips_staged = COUNTS[K::TripsStaged as usize].load(Relaxed),
        skipped = ?n.skipped,
        "vk copies, clears and barriers (per 600 frames)"
    );
}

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
fn format_refused(site: &'static str, detail: std::fmt::Arguments) -> Why {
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

/// The rectangles of a clear, as Vulkan takes them: cut to the view's
/// extent, the empty ones dropped.
pub(crate) fn clamp_rects(rects: &[RECT], extent: vk::Extent2D) -> Vec<vk::Rect2D> {
    rects
        .iter()
        .filter_map(|r| {
            let (left, top) = (i64::from(r.left).max(0), i64::from(r.top).max(0));
            let right = i64::from(r.right).min(i64::from(extent.width));
            let bottom = i64::from(r.bottom).min(i64::from(extent.height));
            (right > left && bottom > top).then(|| vk::Rect2D {
                offset: vk::Offset2D {
                    x: left as i32,
                    y: top as i32,
                },
                extent: vk::Extent2D {
                    width: (right - left) as u32,
                    height: (bottom - top) as u32,
                },
            })
        })
        .collect()
}

/// Wave 10B (the kinds of the `vk alias discard-opt` line): whether `r`
/// covers all of `extent`.
fn covers(r: &vk::Rect2D, extent: vk::Extent2D) -> bool {
    r.offset.x == 0
        && r.offset.y == 0
        && r.extent.width >= extent.width
        && r.extent.height >= extent.height
}

/// Whether `aspect` has stencil.
fn has_stencil(aspect: vk::ImageAspectFlags) -> bool {
    aspect.contains(vk::ImageAspectFlags::STENCIL)
}

/// The use kind of a clear of `m`: `CLEAR_FULL` when `whole` (every texel
/// of the view, every aspect) and the view is all of the image (its only
/// mip and every layer at the image's size), else `CLEAR_PART`.
fn full_kind(m: &super::TargetView, whole: bool) -> u8 {
    use crate::vk_alias_own::kind;
    let d = &m.snap.desc;
    let all = m.mip == 0
        && d.mips == 1
        && m.first_layer == 0
        && m.layers >= d.layers
        && m.extent.width >= d.extent.width
        && m.extent.height >= d.extent.height
        && d.extent.depth <= 1;
    if whole && all {
        kind::CLEAR_FULL
    } else {
        kind::CLEAR_PART
    }
}

/// A title barrier as the recorder's, `None` for one that records nothing:
/// the first half of a split barrier (its second half transitions, as on
/// D3D12) and a type this build does not know. Images rest in `GENERAL` and
/// buffers are title memory, so none names an object: every barrier is a
/// memory dependency, narrowed by its states.
pub(crate) fn console_barrier(d: Decoded) -> Option<ConsoleBarrier> {
    match d {
        Decoded::Transition {
            subresource,
            before,
            after,
            begin_only,
            ..
        } => (!begin_only).then_some(ConsoleBarrier::Transition {
            image: None,
            buffer: None,
            subresource,
            before,
            after,
        }),
        Decoded::Aliasing { .. } => Some(ConsoleBarrier::Aliasing {
            before: None,
            after: None,
        }),
        Decoded::Unordered { .. } => Some(UAV),
        Decoded::Unknown(_) => None,
    }
}

/// Earlier shader writes finish before later shader reads and writes.
const UAV: ConsoleBarrier = ConsoleBarrier::Uav {
    image: None,
    buffer: None,
};

/// An enhanced barrier group, whose barriers are not decoded: everything
/// before finishes before everything after, with every access.
pub(crate) const COARSE: ConsoleBarrier = ConsoleBarrier::Global {
    sync_before: barrier_sync::ALL,
    sync_after: barrier_sync::ALL,
    access_before: barrier_access::COMMON,
    access_after: barrier_access::COMMON,
};

/// The most groups of one `BarrierGroups` call recorded one by one (they
/// are all the same barrier; the rest are only counted).
const GROUPS_RECORDED: u32 = 16;

// ---- the title's arguments --------------------------------------------

/// A copy location as the title passes it (`list.rs`'s `CopyLocation`): a
/// resource, then a subresource index (kind 0, in the footprint's offset) or
/// a placed footprint (kind 1).
#[derive(Clone, Copy)]
pub(crate) struct Location {
    pub resource: This,
    pub kind: u32,
    pub footprint: PlacedFootprint,
}

const SUBRESOURCE: u32 = 0;
const FOOTPRINT: u32 = 1;

// ---- the recording ------------------------------------------------------

/// The open recording and what a copy needs of its list.
struct Open<'a> {
    b: &'static Backend,
    snap: &'a mut Arc<AddrTable>,
    rec: &'a mut Recorder,
    /// The textures the list names, at the images it records against
    /// (WP-20b snapshots): held until its recording has run.
    holds: &'a mut Vec<super::Held>,
    /// The recording's uses of alias-pool images (`vk_alias_own`).
    alias: &'a mut crate::vk_alias_own::InList<Arc<TexImage>>,
    /// The texback textures the recording writes (`crate::vk_texback`).
    back: &'a mut Vec<Arc<VkTexture>>,
    /// Wave 17A ([`Side::w17a`]).
    w17a: bool,
}

impl Side {
    /// The open recording for a copy, clear or resolve: what the recording
    /// deferred goes in first (Wave 17A, [`Side::flush_deferred`]).
    fn open(&mut self) -> Option<Open<'_>> {
        self.flush_deferred();
        self.open_raw()
    }

    /// [`Side::open`] without the flush: for barriers, which neither read
    /// nor write what was deferred.
    fn open_raw(&mut self) -> Option<Open<'_>> {
        let Side {
            b,
            snap,
            phase,
            holds,
            failed,
            alias,
            back,
            w17a,
            ..
        } = self;
        if failed.is_some() {
            skip(Why::NoRecording, "a call after a failure");
            return None;
        }
        let Phase::Open(rec) = phase else {
            skip(Why::NoRecording, "a call on a list that is not recording");
            return None;
        };
        Some(Open {
            b: *b,
            snap,
            rec,
            holds,
            alias,
            back,
            w17a: *w17a,
        })
    }

    /// `ResourceBarrier` (L06).
    pub(crate) fn resource_barriers(&mut self, barriers: impl Iterator<Item = TitleBarrier>) {
        if let Some(mut o) = self.open_raw() {
            o.barriers(barriers);
            log_now();
        }
    }

    /// The enhanced barrier groups (L07): decode `D3D12_BARRIER_GROUP` entries
    /// (global, texture, buffer) into narrowed `ConsoleBarrier::Global`
    /// dependencies. Falls back to `COARSE` only when `groups_ptr` is null or
    /// a group has an unknown type.
    pub(crate) fn barrier_groups(&mut self, groups: u32, groups_ptr: *const u8) {
        if groups == 0 {
            return;
        }
        // Wave 17A: whole-texture discards (resource, first mip, mips,
        // first slice, slices), told to the twins after the barrier.
        let mut twin_discards: Vec<(usize, [u32; 4])> = Vec::new();
        self.barrier_groups_in(groups, groups_ptr, &mut twin_discards);
        for (res, range) in twin_discards {
            self.twin_discarded(res, range);
        }
    }

    fn barrier_groups_in(
        &mut self,
        groups: u32,
        groups_ptr: *const u8,
        twin_discards: &mut Vec<(usize, [u32; 4])>,
    ) {
        let Some(o) = self.open_raw() else {
            return;
        };
        let w17a = o.w17a;
        if groups_ptr.is_null() {
            let n = groups.min(GROUPS_RECORDED) as usize;
            let each = [COARSE; GROUPS_RECORDED as usize];
            o.rec.barrier(&each[..n]);
            count(K::Coarse, u64::from(groups));
            count(K::Barriers, n as u64);
            return;
        }
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_BARRIER_GROUP, D3D12_BARRIER_TYPE_BUFFER, D3D12_BARRIER_TYPE_GLOBAL,
            D3D12_BARRIER_TYPE_TEXTURE,
        };
        // First 4 u32 fields of GLOBAL, TEXTURE, and BUFFER barriers are identical:
        // SyncBefore, SyncAfter, AccessBefore, AccessAfter.
        #[repr(C)]
        struct BarrierHeader {
            sync_before: u32,
            sync_after: u32,
            access_before: u32,
            access_after: u32,
        }
        static SAMPLE_LOG: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let mut stack_buf = [COARSE; 32];
        let mut stack_len = 0usize;
        let mut overflow: Vec<ConsoleBarrier> = Vec::new();
        let mut push_b = |b: ConsoleBarrier| {
            if !overflow.is_empty() {
                overflow.push(b);
            } else if stack_len < stack_buf.len() {
                stack_buf[stack_len] = b;
                stack_len += 1;
            } else {
                overflow.reserve(64);
                overflow.extend_from_slice(&stack_buf);
                overflow.push(b);
            }
        };
        // SAFETY: title passed `groups` valid `D3D12_BARRIER_GROUP` structs.
        let slice = unsafe {
            std::slice::from_raw_parts(groups_ptr as *const D3D12_BARRIER_GROUP, groups as usize)
        };
        let mut coarse_n = 0u64;
        // T2.6c: only `TEXTURE` groups (images): queued value writes, which
        // land in buffer memory, need not be flushed before it.
        let mut textures_only = true;
        let mut alias_discards: Vec<(ash::vk::Image, ash::vk::ImageAspectFlags)> = Vec::new();
        // Wave 10B: the pooled images those are (`super::alias_title_discard`).
        let mut alias_discarded: Vec<std::sync::Arc<crate::vk_tex::TexImage>> = Vec::new();
        // Main 12-07: textures this barrier hands to a write (`alias_barrier_note`).
        let mut alias_writes: Vec<usize> = Vec::new();
        // Magenta fix: textures found in a read layout (`alias_read_note`).
        let mut alias_reads: Vec<usize> = Vec::new();
        let readers = crate::vk_alias_own::readers_on();
        let common = crate::vk_alias_own::readers_common();
        for g in slice {
            let num = g.NumBarriers as usize;
            if num == 0 {
                continue;
            }
            if g.Type != D3D12_BARRIER_TYPE_TEXTURE {
                textures_only = false;
            }
            let (base_ptr, stride): (*const u8, usize) = match g.Type {
                D3D12_BARRIER_TYPE_GLOBAL => (
                    // SAFETY: union variant matches `g.Type`.
                    unsafe { g.Anonymous.pGlobalBarriers } as *const u8,
                    std::mem::size_of::<windows::Win32::Graphics::Direct3D12::D3D12_GLOBAL_BARRIER>(
                    ),
                ),
                D3D12_BARRIER_TYPE_TEXTURE => (
                    // SAFETY: union variant matches `g.Type`.
                    unsafe { g.Anonymous.pTextureBarriers } as *const u8,
                    std::mem::size_of::<windows::Win32::Graphics::Direct3D12::D3D12_TEXTURE_BARRIER>(
                    ),
                ),
                D3D12_BARRIER_TYPE_BUFFER => (
                    // SAFETY: union variant matches `g.Type`.
                    unsafe { g.Anonymous.pBufferBarriers } as *const u8,
                    std::mem::size_of::<windows::Win32::Graphics::Direct3D12::D3D12_BUFFER_BARRIER>(
                    ),
                ),
                _ => (std::ptr::null(), 0),
            };
            if base_ptr.is_null() || stride == 0 {
                push_b(COARSE);
                coarse_n += 1;
                textures_only = false;
                continue;
            }
            let sample = SAMPLE_LOG.load(std::sync::atomic::Ordering::Relaxed) < 8;
            for i in 0..num {
                // SAFETY: `i < num`, `base_ptr` points to `num` elements of size `stride`.
                let elem = unsafe { base_ptr.add(i * stride) };
                let hdr = unsafe { &*(elem as *const BarrierHeader) };
                if g.Type == D3D12_BARRIER_TYPE_TEXTURE {
                    // D3D12_TEXTURE_BARRIER layout (after 16B header):
                    // +16: LayoutBefore (i32, -1 = UNDEFINED), +20: LayoutAfter (i32),
                    // +24: pResource (*const c_void), +32: Subresources (24B), +56: Flags (u32, bit 0 = DISCARD).
                    let (layout_before, layout_after, res_ptr, flags) = unsafe {
                        let lb = *(elem.add(16) as *const i32);
                        let la = *(elem.add(20) as *const i32);
                        let rp = *(elem.add(24) as *const usize);
                        let fl = *(elem.add(56) as *const u32);
                        (lb, la, rp, fl)
                    };
                    if readers && res_ptr != 0 && enhanced_reads_before(layout_before, common) {
                        alias_reads.push(res_ptr);
                    }
                    if res_ptr != 0 && enhanced_writes(layout_after, hdr.access_after) {
                        alias_writes.push(res_ptr);
                    }
                    if res_ptr != 0 && (layout_before == -1 || (flags & 1) != 0) {
                        if w17a {
                            // D3D12_BARRIER_SUBRESOURCE_RANGE at +32: first
                            // mip (or index), mips, first slice, slices.
                            // SAFETY: inside the 64-byte texture barrier.
                            let range = unsafe {
                                [
                                    *(elem.add(32) as *const u32),
                                    *(elem.add(36) as *const u32),
                                    *(elem.add(40) as *const u32),
                                    *(elem.add(44) as *const u32),
                                ]
                            };
                            twin_discards.push((res_ptr, range));
                        }
                        if let Some((vk, img, aspect)) =
                            crate::vk_tex::global().aliased_target(res_ptr)
                        {
                            let held = super::Held::new(&vk);
                            alias_discarded.push(held.snap.clone());
                            o.holds.push(held);
                            alias_discards.push((img, aspect));
                        }
                    }
                }
                if sample
                    && i == 0
                    && SAMPLE_LOG.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8
                {
                    tracing::info!(
                        gtype = g.Type.0,
                        num,
                        stride,
                        sync_before = format_args!("{:#x}", hdr.sync_before),
                        sync_after = format_args!("{:#x}", hdr.sync_after),
                        access_before = format_args!("{:#x}", hdr.access_before),
                        access_after = format_args!("{:#x}", hdr.access_after),
                        "vk enhanced barrier sample"
                    );
                }
                push_b(ConsoleBarrier::Global {
                    sync_before: hdr.sync_before,
                    sync_after: hdr.sync_after,
                    access_before: hdr.access_before,
                    access_after: hdr.access_after,
                });
            }
        }
        let discarded = !alias_discards.is_empty();
        if discarded {
            o.rec.alias_discard_images(&alias_discards);
        }
        // Reads first: a barrier out of a read state into a write is both.
        for r in alias_reads {
            super::alias_read_note(o.alias, o.holds, r);
        }
        // Wave 10B: the title's discards just recorded are those images'
        // uses with their discard done (before the writes below, which then
        // find them their own and discard nothing more).
        for (snap, &(img, _)) in alias_discarded.iter().zip(&alias_discards) {
            super::alias_title_discard(o.alias, snap, img);
        }
        // These record nothing but more alias discards (full barriers).
        for r in alias_writes {
            super::alias_barrier_note(o.alias, o.holds, o.rec, r, true);
        }
        let slice_out: &[ConsoleBarrier] = if !overflow.is_empty() {
            &overflow
        } else {
            &stack_buf[..stack_len]
        };
        if !slice_out.is_empty() {
            if discarded {
                o.rec.barrier_after_discard_scoped(slice_out, textures_only);
            } else {
                o.rec.barrier_scoped(slice_out, textures_only);
            }
            count(K::Barriers, slice_out.len() as u64);
        }
        if coarse_n > 0 {
            count(K::Coarse, coarse_n);
        }
    }

    /// `CopyBufferRegion` (L08).
    pub(crate) fn copy_buffer_region(
        &mut self,
        dst: This,
        dst_offset: u64,
        src: This,
        src_offset: u64,
        len: u64,
    ) {
        if let Some(mut o) = self.open() {
            let r = (|| {
                let to = title_range(dst, dst_offset, len)?;
                let from = title_range(src, src_offset, len)?;
                o.copy_bytes(to, from, len)
            })();
            done(r, "CopyBufferRegion");
        }
    }

    /// `CopyMemoryToMemoryX` (L14): both addresses are title memory.
    pub(crate) fn copy_memory(&mut self, dst: u64, src: u64, len: u64) {
        if dst == 0 || src == 0 {
            return;
        }
        if let Some(mut o) = self.open() {
            done(o.copy_bytes(dst, src, len), "CopyMemoryToMemoryX");
        }
    }

    /// `CopyResource` (L09): two buffers (as many bytes as both have) or two
    /// textures (every subresource both have).
    pub(crate) fn copy_resource(&mut self, dst: This, src: This) {
        if let Some(mut o) = self.open() {
            done(o.copy_resource(dst, src), "CopyResource");
        }
    }

    /// `CopyTextureRegion` (L10, R11).
    pub(crate) fn copy_texture_region(
        &mut self,
        dst: Location,
        xyz: [u32; 3],
        src: Location,
        source_box: Option<[u32; 6]>,
    ) {
        if let Some(mut o) = self.open() {
            done(
                o.copy_texture_region(dst, xyz, src, source_box),
                "CopyTextureRegion",
            );
        }
    }

    /// `ResolveSubresource` (L11). `format` (the resolve's) is the images'
    /// own: there are no stand-ins.
    pub(crate) fn resolve_subresource(
        &mut self,
        dst: This,
        dst_sub: u32,
        src: This,
        src_sub: u32,
        _format: u32,
    ) {
        if let Some(mut o) = self.open() {
            done(
                o.resolve_subresource(dst, dst_sub, src, src_sub),
                "ResolveSubresource",
            );
        }
    }

    /// `ClearRenderTargetView` (L12): `rects` none: the whole view.
    pub(crate) fn clear_rtv(&mut self, handle: u64, color: Option<&[f32; 4]>, rects: &[RECT]) {
        if let Some(mut o) = self.open() {
            done(o.clear_rtv(handle, color, rects), "ClearRenderTargetView");
        }
    }

    /// `ClearDepthStencilView` (L13): `flags` 1 depth, 2 stencil.
    pub(crate) fn clear_dsv(
        &mut self,
        handle: u64,
        flags: u32,
        depth: f32,
        stencil: u8,
        rects: &[RECT],
    ) {
        if let Some(mut o) = self.open() {
            done(
                o.clear_dsv(handle, flags, depth, stencil, rects),
                "ClearDepthStencilView",
            );
        }
    }
}

/// The title's resource states that write the resource: render target,
/// unordered access, depth write, copy and resolve destination.
const WRITE_STATES: u32 = 0x4 | 0x8 | 0x10 | 0x400 | 0x1000;

/// Whether an enhanced texture barrier hands its texture to a write: a
/// write layout after it, or a write access after it.
fn enhanced_writes(layout_after: i32, access_after: u32) -> bool {
    use windows::Win32::Graphics::Direct3D12::*;
    let layouts = [
        D3D12_BARRIER_LAYOUT_RENDER_TARGET,
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
        D3D12_BARRIER_LAYOUT_COPY_DEST,
        D3D12_BARRIER_LAYOUT_RESOLVE_DEST,
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS,
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST,
        D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS,
        D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST,
    ];
    let writes = D3D12_BARRIER_ACCESS_RENDER_TARGET.0
        | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
        | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0
        | D3D12_BARRIER_ACCESS_COPY_DEST.0
        | D3D12_BARRIER_ACCESS_RESOLVE_DEST.0;
    let no_access = D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32;
    layouts.iter().any(|l| l.0 == layout_after)
        || (access_after & no_access == 0 && access_after & writes as u32 != 0)
}

/// Magenta fix (12-08): whether a legacy transition's state before it is
/// one to read (no write state; `COMMON` only with `common`):
/// `vk_alias_own::readers_on`.
fn legacy_reads_before(before: u32, common: bool) -> bool {
    before & WRITE_STATES == 0 && (before != 0 || common)
}

/// [`legacy_reads_before`] for an enhanced texture barrier's layout before
/// it (`UNDEFINED` is not one: nothing is read).
fn enhanced_reads_before(layout_before: i32, common: bool) -> bool {
    use windows::Win32::Graphics::Direct3D12::*;
    let reads = [
        D3D12_BARRIER_LAYOUT_GENERIC_READ,
        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
        D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        D3D12_BARRIER_LAYOUT_COPY_SOURCE,
        D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE,
        D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE,
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ,
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE,
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE,
        D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ,
        D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE,
        D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE,
    ];
    let commons = [
        D3D12_BARRIER_LAYOUT_COMMON,
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON,
        D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON,
    ];
    reads.iter().any(|l| l.0 == layout_before)
        || (common && commons.iter().any(|l| l.0 == layout_before))
}

/// Counts a skip, if there was one.
fn done(r: Result<(), Why>, what: &str) {
    if let Err(why) = r {
        skip(why, what);
    }
}

/// The title address of `len` bytes at `offset` of a title buffer, if they
/// are inside it.
fn title_range(buffer: This, offset: u64, len: u64) -> Result<u64, Why> {
    let (data, size) = crate::resource::buffer_bytes(buffer).ok_or(Why::Kind)?;
    let end = offset.checked_add(len).ok_or(Why::Bounds)?;
    if end > size {
        tracing::warn!(offset, len, size, "vk: a copy outside its buffer");
        return Err(Why::Bounds);
    }
    Ok(data as usize as u64 + offset)
}

/// The vk texture of a title texture (made at its first use, P2b). Every
/// caller is a copy, a footprint copy or a resolve, and a texture one of them
/// names, as source or destination, is flagged for good (WP-M28
/// `note_copy_src`): a list that is re-executed reads it later with no heap
/// slot to say so, so it never goes stale.
fn texture_of(resource: This) -> Result<Arc<VkTexture>, Why> {
    let (data, desc) = crate::resource::texture_memory(resource).ok_or(Why::Kind)?;
    crate::vk_tex::register();
    crate::vk_tex::global()
        .get_or_create(
            TexKey::Resource(resource as usize),
            &desc.plain(),
            data as usize as u64,
        )
        .map(|t| {
            t.note_copy_src();
            t
        })
        .map_err(|e| {
            tracing::warn!(error = ?e, "vk: no texture for a copy");
            Why::NoTexture
        })
}

/// The array layers of `t` a title subresource index counts (a 3-D
/// texture's slices are depth, not layers).
fn layers_of(t: &Texture) -> u32 {
    if t.desc.image_type == vk::ImageType::TYPE_3D {
        1
    } else {
        t.desc.layers.max(1)
    }
}

/// The subresource index `index` of `t`.
fn sub_of(t: &Texture, index: u32) -> Result<Sub, Why> {
    let mut sub = split_subresource(index, t.desc.mips.max(1), layers_of(t)).ok_or(Why::Bounds)?;
    sub.level = sub.mip.checked_sub(t.first_level).ok_or(Why::NotHeld)?;
    Ok(sub)
}

/// The image layer `sub` is, for a Vulkan subresource.
fn base_layer(t: &Texture, sub: Sub) -> u32 {
    if t.desc.image_type == vk::ImageType::TYPE_3D {
        0
    } else {
        sub.layer
    }
}

/// The aspect `sub` of `t` is, if `t` has it.
fn aspect_of(t: &Texture, sub: Sub) -> Result<vk::ImageAspectFlags, Why> {
    plane_aspect(aspects_of(t.format), sub.plane).ok_or(Why::Bounds)
}

impl Open<'_> {
    /// The card's home of `len` bytes at title address `address`.
    fn card(&mut self, address: u64, len: u64) -> Result<Resolved, Why> {
        self.b
            .resolve(&mut *self.snap, address, Some(len))
            .map_err(|_| Why::Unresolved)
    }

    /// The current image of `resource`'s vk texture, held by the list with
    /// its texture (WP-20b: the copy records against this very image, which
    /// a swap may replace meanwhile; one hold per image).
    fn texture(&mut self, resource: This) -> Result<Arc<TexImage>, Why> {
        let held = super::Held::new(&texture_of(resource)?);
        let snap = held.snap.clone();
        if !self.holds.iter().any(|h| Arc::ptr_eq(&h.snap, &snap)) {
            self.holds.push(held);
        }
        Ok(snap)
    }

    /// A copy or resolve writes title texture `resource`: a texback texture
    /// is read back at the recording's close (`crate::vk_texback`).
    fn written(&mut self, resource: This) {
        if crate::texback::any()
            && let Some(t) = crate::vk_tex::global().lookup(&TexKey::Resource(resource as usize))
        {
            crate::vk_texback::note(self.back, &t);
        }
    }

    fn barriers(&mut self, barriers: impl Iterator<Item = TitleBarrier>) {
        let mut list = Vec::new();
        let mut buffers = false;
        let mut alias_discards: Vec<(ash::vk::Image, ash::vk::ImageAspectFlags)> = Vec::new();
        // Wave 10B: the pooled images those are (`super::alias_title_discard`).
        let mut alias_discarded: Vec<std::sync::Arc<crate::vk_tex::TexImage>> = Vec::new();
        // Main 12-07: textures handed to a write (`true`) or whose shader
        // writes a UAV barrier orders (`false`): `alias_barrier_note`.
        let mut alias_writes: Vec<(usize, bool)> = Vec::new();
        // Magenta fix: textures found in a read state (`alias_read_note`).
        let mut alias_reads: Vec<usize> = Vec::new();
        let readers = crate::vk_alias_own::readers_on();
        let common = crate::vk_alias_own::readers_common();
        // T2.6c: every barrier a transition or UAV barrier of a texture.
        let mut textures_only = true;
        for t in barriers {
            if t.orders_writes_to().is_some()
                && crate::resource::buffer_bytes(t.first as usize as This).is_some()
            {
                buffers = true;
            }
            let d = t.decode();
            textures_only &= match d {
                Decoded::Transition { resource, .. } | Decoded::Unordered { resource } => {
                    resource != 0
                        && crate::resource::buffer_bytes(resource as usize as This).is_none()
                }
                _ => false,
            };
            if readers
                && let Decoded::Transition {
                    resource,
                    before,
                    begin_only: false,
                    ..
                } = d
                && resource != 0
                && legacy_reads_before(before, common)
            {
                alias_reads.push(resource as usize);
            }
            match d {
                Decoded::Transition {
                    resource,
                    after,
                    begin_only: false,
                    ..
                } if resource != 0 && after & WRITE_STATES != 0 => {
                    alias_writes.push((resource as usize, true));
                }
                Decoded::Unordered { resource } if resource != 0 => {
                    alias_writes.push((resource as usize, false));
                }
                _ => {}
            }
            if let Decoded::Aliasing { after, .. } = d {
                if after != 0 {
                    if let Some((vk, img, aspect)) =
                        crate::vk_tex::global().aliased_target(after as usize)
                    {
                        let held = super::Held::new(&vk);
                        alias_discarded.push(held.snap.clone());
                        self.holds.push(held);
                        alias_discards.push((img, aspect));
                    }
                }
            }
            match console_barrier(d) {
                Some(c) => list.push(c),
                None => {
                    if matches!(d, Decoded::Unknown(_)) {
                        count(K::UnknownBarriers, 1);
                    }
                }
            }
        }
        // Buffers are title memory, not objects a barrier can name: a barrier
        // on one waits for every shader write before it (as on D3D12).
        if buffers {
            list.push(UAV);
            count(K::BufferBarriers, 1);
        }
        let discarded = !alias_discards.is_empty();
        if discarded {
            self.rec.alias_discard_images(&alias_discards);
        }
        // Reads first: a barrier out of a read state into a write is both.
        for r in alias_reads {
            super::alias_read_note(self.alias, self.holds, r);
        }
        // Wave 10B: the title's discards just recorded (as above).
        for (snap, &(img, _)) in alias_discarded.iter().zip(&alias_discards) {
            super::alias_title_discard(self.alias, snap, img);
        }
        // These record nothing but more alias discards (full barriers).
        for (r, ahead) in alias_writes {
            super::alias_barrier_note(self.alias, self.holds, self.rec, r, ahead);
        }
        if list.is_empty() {
            return;
        }
        let textures_only = textures_only && !buffers;
        if discarded {
            self.rec.barrier_after_discard_scoped(&list, textures_only);
        } else {
            self.rec.barrier_scoped(&list, textures_only);
        }
        count(K::Barriers, list.len() as u64);
    }

    /// `len` bytes from title address `src` to `dst`.
    fn copy_bytes(&mut self, dst: u64, src: u64, len: u64) -> Result<(), Why> {
        if len == 0 {
            return Err(Why::Empty);
        }
        let to = self.card(dst, len)?;
        let from = self.card(src, len)?;
        if to.buffer == from.buffer
            && to.offset < from.offset + len
            && from.offset < to.offset + len
        {
            return Err(Why::Overlap);
        }
        self.rec.note_named_as(Range::new(src, len), "copy-src");
        self.rec.note_gpu_write_as(Range::new(dst, len), "copy-dst");
        self.rec
            .copy_buffer((to.buffer, to.offset), (from.buffer, from.offset), len);
        count(K::BufferCopies, 1);
        Ok(())
    }

    fn copy_resource(&mut self, dst: This, src: This) -> Result<(), Why> {
        if dst == src {
            return Err(Why::Overlap);
        }
        let buffers = (
            crate::resource::buffer_bytes(dst),
            crate::resource::buffer_bytes(src),
        );
        if let (Some((to, a)), Some((from, b))) = buffers {
            return self.copy_bytes(to as usize as u64, from as usize as u64, a.min(b));
        }
        let (dt, st) = (self.texture(dst)?, self.texture(src)?);
        super::flip::note_copy(u64::from(dt.id.0));
        crate::vk_tex::global().note_card_copy(dt.id);
        super::alias_use(self.alias, self.rec, &dt, crate::vk_alias_own::kind::COPY);
        self.written(dst);
        let (d, s): (&Texture, &Texture) = (&dt, &st);
        let aspect = aspects_of(s.format);
        if !copy_compatible(s.desc.dxgi, s.format, d.format)
            || aspects_of(d.format) != aspect
            || d.desc.samples != s.desc.samples
        {
            return Err(format_refused(
                "CopyResource",
                format_args!(
                    "src dxgi {} {:?} x{:?}, dst dxgi {} {:?} x{:?}",
                    s.desc.dxgi, s.format, s.desc.samples, d.desc.dxgi, d.format, d.desc.samples
                ),
            ));
        }
        if d.image == s.image {
            return Err(Why::Overlap);
        }
        let mips = s.desc.mips.min(d.desc.mips).max(1);
        let layers = layers_of(s).min(layers_of(d));
        let regions = whole_regions(
            s.desc.extent,
            d.desc.extent,
            mips,
            layers,
            aspect,
            (s.first_level, d.first_level),
        );
        if regions.is_empty() {
            return Err(Why::NotHeld);
        }
        self.rec.copy_image(d.image, s.image, &regions);
        count(K::TextureCopies, 1);
        Ok(())
    }

    fn copy_texture_region(
        &mut self,
        dst: Location,
        xyz: [u32; 3],
        src: Location,
        source_box: Option<[u32; 6]>,
    ) -> Result<(), Why> {
        match (dst.kind, src.kind) {
            (SUBRESOURCE, SUBRESOURCE) => self.image_to_image(dst, xyz, src, source_box),
            (SUBRESOURCE, FOOTPRINT) => self.upload(dst, xyz, src, source_box),
            (FOOTPRINT, SUBRESOURCE) => self.read_back(dst, xyz, src, source_box),
            _ => Err(Why::Kind),
        }
    }

    fn image_to_image(
        &mut self,
        dst: Location,
        xyz: [u32; 3],
        src: Location,
        source_box: Option<[u32; 6]>,
    ) -> Result<(), Why> {
        let (dt, st) = (self.texture(dst.resource)?, self.texture(src.resource)?);
        super::flip::note_copy(u64::from(dt.id.0));
        crate::vk_tex::global().note_card_copy(dt.id);
        super::alias_use(self.alias, self.rec, &dt, crate::vk_alias_own::kind::COPY);
        self.written(dst.resource);
        let (d, s): (&Texture, &Texture) = (&dt, &st);
        let same = copy_compatible(s.desc.dxgi, s.format, d.format);
        let blocks = if same {
            None
        } else {
            block_copy(s.desc.dxgi, d.desc.dxgi)
        };
        // r1z2: a depth or stencil plane between two formats that store it
        // alike goes through a buffer (below).
        let trip = if same || blocks.is_some() {
            None
        } else {
            let (ds, ss) = (
                sub_of(d, dst.footprint.offset as u32)?,
                sub_of(s, src.footprint.offset as u32)?,
            );
            let aspect = aspect_of(s, ss)?;
            (aspect_of(d, ds)? == aspect)
                .then(|| depth_trip_bytes(s.format, d.format, aspect))
                .flatten()
        };
        if (!same && blocks.is_none() && trip.is_none()) || d.desc.samples != s.desc.samples {
            return Err(format_refused(
                "CopyTextureRegion image to image",
                format_args!(
                    "src dxgi {} {:?} x{:?}, dst dxgi {} {:?} x{:?}",
                    s.desc.dxgi, s.format, s.desc.samples, d.desc.dxgi, d.format, d.desc.samples
                ),
            ));
        }
        let (ds, ss) = (
            sub_of(d, dst.footprint.offset as u32)?,
            sub_of(s, src.footprint.offset as u32)?,
        );
        let aspect = aspect_of(s, ss)?;
        if aspect_of(d, ds)? != aspect {
            return Err(format_refused(
                "CopyTextureRegion image to image",
                format_args!(
                    "aspects {:?} into {:?} ({:?} into {:?})",
                    aspect,
                    aspect_of(d, ds)?,
                    s.format,
                    d.format
                ),
            ));
        }
        let (corner, extent) = match blocks {
            None => copy_extent(
                source_box,
                mip_extent(s.desc.extent, ss.mip),
                xyz,
                mip_extent(d.desc.extent, ds.mip),
            )
            .ok_or(Why::Empty)?,
            Some((sb, db)) => block_copy_extent(
                source_box,
                mip_extent(s.desc.extent, ss.mip),
                sb,
                xyz,
                mip_extent(d.desc.extent, ds.mip),
                db,
            )?,
        };
        if d.image == s.image
            && ds.mip == ss.mip
            && base_layer(d, ds) == base_layer(s, ss)
            && boxes_overlap((corner, extent), (xyz, extent))
        {
            return Err(Why::Overlap);
        }
        let offset = |c: [u32; 3]| -> Result<vk::Offset3D, Why> {
            let v = |n: u32| i32::try_from(n).map_err(|_| Why::Bounds);
            Ok(vk::Offset3D {
                x: v(c[0])?,
                y: v(c[1])?,
                z: v(c[2])?,
            })
        };
        if let Some(texel) = trip {
            let len = u64::from(extent.width)
                * u64::from(extent.height)
                * u64::from(extent.depth)
                * u64::from(texel);
            // Wave 19A bit 2: a depth plane by one depth-writing draw, no
            // buffer between (D32S8 <-> D32; the card can't `vkCmdCopyImage`
            // between the two formats).
            let d32 = |f| f == vk::Format::D32_SFLOAT || f == vk::Format::D32_SFLOAT_S8_UINT;
            if crate::vkrt::w19a_bits() & crate::vkrt::W19A_R1Z2_DIRECT != 0
                && aspect == vk::ImageAspectFlags::DEPTH
                && texel == 4
                && d32(s.format)
                && d32(d.format)
                && extent.depth == 1
                && s.desc.samples == vk::SampleCountFlags::TYPE_1
                && s.desc.usage.contains(vk::ImageUsageFlags::SAMPLED)
                && d.desc
                    .usage
                    .contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
            {
                let at = |c: [u32; 3]| -> Result<vk::Offset2D, Why> {
                    let o = offset(c)?;
                    Ok(vk::Offset2D { x: o.x, y: o.y })
                };
                let (from, to) = (at(corner)?, at(xyz)?);
                if self.rec.depth_to_depth(
                    (s.image, s.format, ss.level, base_layer(s, ss)),
                    from,
                    (d.image, d.format, ds.level, base_layer(d, ds)),
                    to,
                    vk::Extent2D {
                        width: extent.width,
                        height: extent.height,
                    },
                ) {
                    count(K::TextureCopies, 1);
                    W19A_R1Z2[0].fetch_add(1, Relaxed);
                    W19A_R1Z2[1].fetch_add(len, Relaxed);
                    return Ok(());
                }
            }
            // Device-local scratch of the recording (`VICTORY_VK_TRIP_VRAM`),
            // else host staging (system memory: the bus both ways).
            let vram = trip_vram_on().then(|| self.rec.trip_buffer(len)).flatten();
            let piece = match vram {
                Some(buffer) => {
                    count(K::TripsVram, 1);
                    TripThrough { buffer, offset: 0 }
                }
                None => {
                    let p = match self.b.staging.take(
                        victory_vk::mem::staging::Direction::Down,
                        len,
                        16,
                    ) {
                        Ok(p) => p,
                        Err(e) => {
                            tracing::warn!(error = %e, len, "vk: no staging for a depth copy between formats");
                            return Err(Why::Bounds);
                        }
                    };
                    self.rec.hold(p.ticket);
                    count(K::TripsStaged, 1);
                    TripThrough {
                        buffer: p.buffer,
                        offset: p.offset,
                    }
                }
            };
            let layers = |aspect, mip, layer| vk::ImageSubresourceLayers {
                aspect_mask: aspect,
                mip_level: mip,
                base_array_layer: layer,
                layer_count: 1,
            };
            let out = vk::BufferImageCopy2::default()
                .buffer_offset(piece.offset)
                .image_subresource(layers(aspect, ss.level, base_layer(s, ss)))
                .image_offset(offset(corner)?)
                .image_extent(extent);
            let back = vk::BufferImageCopy2::default()
                .buffer_offset(piece.offset)
                .image_subresource(layers(aspect, ds.level, base_layer(d, ds)))
                .image_offset(offset(xyz)?)
                .image_extent(extent);
            self.rec.copy_image_to_buffer(piece.buffer, s.image, &[out]);
            if vram.is_some() {
                // The copy out before the copy back, nothing else: the
                // title's own barriers order the images (as a direct copy).
                use vk::AccessFlags2 as A;
                use vk::PipelineStageFlags2 as S;
                self.rec.own_barrier(
                    S::ALL_TRANSFER,
                    A::TRANSFER_WRITE,
                    S::ALL_TRANSFER,
                    A::TRANSFER_READ,
                );
            } else {
                self.rec.barrier(&[COARSE]);
            }
            self.rec
                .copy_buffer_to_image(d.image, piece.buffer, &[back]);
            count(K::TextureCopies, 1);
            {
                use crate::vk_tex::twin::{C_TRIP, C_TRIP_BYTES, COPY10};
                COPY10[C_TRIP].fetch_add(1, Relaxed);
                COPY10[C_TRIP_BYTES].fetch_add(len, Relaxed);
            }
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::info!(
                    src = ?s.format,
                    dst = ?d.format,
                    ?aspect,
                    "vk: a depth plane copied between formats through staging (r1z2; said once)"
                );
            }
            return Ok(());
        }
        let region = vk::ImageCopy2::default()
            .src_subresource(vk::ImageSubresourceLayers {
                aspect_mask: aspect,
                mip_level: ss.level,
                base_array_layer: base_layer(s, ss),
                layer_count: 1,
            })
            .src_offset(offset(corner)?)
            .dst_subresource(vk::ImageSubresourceLayers {
                aspect_mask: aspect,
                mip_level: ds.level,
                base_array_layer: base_layer(d, ds),
                layer_count: 1,
            })
            .dst_offset(offset(xyz)?)
            .extent(extent);
        self.rec.copy_image(d.image, s.image, &[region]);
        count(K::TextureCopies, 1);
        Ok(())
    }

    /// What a footprint copy needs of its image: its layout, the subresource
    /// and its aspect. A multi-plane depth image is not copied through a
    /// footprint (the planes' footprints are of other texel sizes).
    fn footprint_side(
        &mut self,
        texture: This,
        sub_index: u64,
        fp: &Fp,
    ) -> Result<(Arc<TexImage>, Sub, vk::ImageAspectFlags, Layout), Why> {
        let vt = self.texture(texture)?;
        let t: &Texture = &vt;
        let sub = sub_of(t, sub_index as u32)?;
        let aspects = aspects_of(t.format);
        if aspects.as_raw().count_ones() != 1 {
            return Err(format_refused(
                "CopyTextureRegion footprint",
                format_args!(
                    "a multi-aspect image: dxgi {} {:?} plane {} footprint dxgi {}",
                    t.desc.dxgi, t.format, sub.plane, fp.format
                ),
            ));
        }
        let aspect = plane_aspect(aspects, sub.plane).ok_or(Why::Bounds)?;
        let Some(layout) = layout_of(fp.format) else {
            return Err(format_refused(
                "CopyTextureRegion footprint",
                format_args!(
                    "no layout for footprint dxgi {} (image dxgi {} {:?})",
                    fp.format, t.desc.dxgi, t.format
                ),
            ));
        };
        if Some(layout) != layout_of_dxgi(t.desc.dxgi) {
            return Err(format_refused(
                "CopyTextureRegion footprint",
                format_args!(
                    "footprint dxgi {} against image dxgi {} {:?}",
                    fp.format, t.desc.dxgi, t.format
                ),
            ));
        }
        Ok((vt, sub, aspect, layout))
    }

    /// A footprint of a title buffer into a texture.
    fn upload(
        &mut self,
        dst: Location,
        xyz: [u32; 3],
        src: Location,
        source_box: Option<[u32; 6]>,
    ) -> Result<(), Why> {
        let fp = fp_of(src.footprint);
        let (vt, sub, aspect, layout) =
            self.footprint_side(dst.resource, dst.footprint.offset, &fp)?;
        super::flip::note_copy(u64::from(vt.id.0));
        crate::vk_tex::global().note_card_copy(vt.id);
        super::alias_use(self.alias, self.rec, &vt, crate::vk_alias_own::kind::UPLOAD);
        self.written(dst.resource);
        let t: &Texture = &vt;
        let subject = Subject {
            extent: mip_extent(t.desc.extent, sub.mip),
            aspect,
            mip: sub.level,
            layer: base_layer(t, sub),
        };
        let plan = plan_footprint(Dir::ToImage, &fp, layout, &subject, xyz, source_box)?;
        let (start, len) = self.footprint_bytes(src.resource, &fp, &plan)?;
        let at = self.card(start, len)?;
        let offset = at.offset + plan.shift;
        if !offset_ok(offset, layout.block_bytes) {
            return Err(Why::Alignment);
        }
        let region = plan.region.buffer_offset(offset);
        self.rec.note_named_as(Range::new(start, len), "tex-upload");
        self.rec.copy_buffer_to_image(t.image, at.buffer, &[region]);
        count(K::Uploads, 1);
        {
            use crate::vk_tex::twin::{C_UPLOAD, C_UPLOAD_BYTES, COPY10};
            COPY10[C_UPLOAD].fetch_add(1, Relaxed);
            COPY10[C_UPLOAD_BYTES].fetch_add(len, Relaxed);
        }
        Ok(())
    }

    /// A texture subresource into a footprint of a title buffer (R11): the
    /// card writes the title's memory.
    fn read_back(
        &mut self,
        dst: Location,
        xyz: [u32; 3],
        src: Location,
        source_box: Option<[u32; 6]>,
    ) -> Result<(), Why> {
        if xyz != [0; 3] {
            // A destination corner other than the footprint's origin.
            return Err(Why::Kind);
        }
        let fp = fp_of(dst.footprint);
        let (vt, sub, aspect, layout) =
            self.footprint_side(src.resource, src.footprint.offset, &fp)?;
        let t: &Texture = &vt;
        let subject = Subject {
            extent: mip_extent(t.desc.extent, sub.mip),
            aspect,
            mip: sub.level,
            layer: base_layer(t, sub),
        };
        let plan = plan_footprint(Dir::ToBuffer, &fp, layout, &subject, [0; 3], source_box)?;
        let (start, len) = self.footprint_bytes(dst.resource, &fp, &plan)?;
        let at = self.card(start, len)?;
        let offset = at.offset + plan.shift;
        if !offset_ok(offset, layout.block_bytes) {
            return Err(Why::Alignment);
        }
        let region = plan.region.buffer_offset(offset);
        self.rec
            .note_gpu_write_as(Range::new(start, len), "copy-region");
        self.rec.copy_image_to_buffer(at.buffer, t.image, &[region]);
        count(K::Readbacks, 1);
        {
            use crate::vk_tex::twin::{C_READBACK, C_READBACK_BYTES, COPY10};
            COPY10[C_READBACK].fetch_add(1, Relaxed);
            COPY10[C_READBACK_BYTES].fetch_add(len, Relaxed);
        }
        Ok(())
    }

    /// The title address and length of the bytes a footprint copy touches in
    /// `buffer`, checked to be inside it.
    fn footprint_bytes(&self, buffer: This, fp: &Fp, plan: &Planned) -> Result<(u64, u64), Why> {
        let len = plan.shift.checked_add(plan.span).ok_or(Why::Bounds)?;
        let start = title_range(buffer, fp.offset, len)?;
        Ok((start, len))
    }

    fn resolve_subresource(
        &mut self,
        dst: This,
        dst_sub: u32,
        src: This,
        src_sub: u32,
    ) -> Result<(), Why> {
        let (dt, st) = (self.texture(dst)?, self.texture(src)?);
        super::flip::note_copy(u64::from(dt.id.0));
        crate::vk_tex::global().note_card_copy(dt.id);
        super::alias_use(
            self.alias,
            self.rec,
            &dt,
            crate::vk_alias_own::kind::RESOLVE,
        );
        self.written(dst);
        let (d, s): (&Texture, &Texture) = (&dt, &st);
        let (ds, ss) = (sub_of(d, dst_sub)?, sub_of(s, src_sub)?);
        if d.format != s.format || aspects_of(d.format) != vk::ImageAspectFlags::COLOR {
            return Err(format_refused(
                "ResolveSubresource",
                format_args!("{:?} into {:?}", s.format, d.format),
            ));
        }
        let one = vk::SampleCountFlags::TYPE_1;
        if s.desc.samples == one || d.desc.samples != one {
            return Err(Why::Samples);
        }
        // The console clips a larger source to the destination: the extent
        // both have.
        let (a, b) = (
            mip_extent(s.desc.extent, ss.mip),
            mip_extent(d.desc.extent, ds.mip),
        );
        let layers = |t: &Texture, sub: Sub| vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: sub.level,
            base_array_layer: base_layer(t, sub),
            layer_count: 1,
        };
        let region = vk::ImageResolve2::default()
            .src_subresource(layers(s, ss))
            .dst_subresource(layers(d, ds))
            .extent(vk::Extent3D {
                width: a.width.min(b.width),
                height: a.height.min(b.height),
                depth: 1,
            });
        self.rec.resolve(d.image, s.image, &[region]);
        count(K::Resolves, 1);
        Ok(())
    }

    /// A view of a title target for a clear: its texture is held.
    fn target(
        &mut self,
        resource: This,
        words: Option<[u32; 6]>,
        depth: bool,
    ) -> Result<TargetView, Why> {
        match target_view(self.b, resource, words, depth) {
            Ok(m) => {
                if !self.holds.iter().any(|h| Arc::ptr_eq(&h.snap, &m.snap)) {
                    self.holds.push(super::Held {
                        _tex: m.tex.clone(),
                        snap: m.snap.clone(),
                    });
                }
                Ok(m)
            }
            Err(TargetErr::Gone) => Err(Why::NoTarget),
            Err(TargetErr::Texture) => Err(Why::NoTexture),
            Err(TargetErr::Format) => Err(Why::Format),
            Err(TargetErr::Unrenderable) => Err(Why::Unrenderable),
        }
    }

    fn clear_rtv(
        &mut self,
        handle: u64,
        color: Option<&[f32; 4]>,
        rects: &[RECT],
    ) -> Result<(), Why> {
        let record = crate::descriptor::rtv_record(handle).ok_or(Why::NoTarget)?;
        let color = color.ok_or(Why::Bounds)?;
        let m = self.target(record.resource, record.words(), false)?;
        super::flip::note_clear(&super::flip::Target {
            id: u64::from(m.tex.texture_id().0),
            resource: record.resource as usize,
            address: m.address,
            extent: (m.extent.width, m.extent.height),
            dxgi: m.dxgi,
        });
        let cut = clamp_rects(rects, m.extent);
        if !rects.is_empty() && cut.is_empty() {
            return Err(Why::Empty);
        }
        let target = ColorTarget {
            view: m.view,
            image: m.image,
            format: m.format,
            extent: m.extent,
            layers: m.layers,
            mip: m.mip,
            first_layer: m.first_layer,
        };
        let whole = rects.is_empty() || (cut.len() == 1 && covers(&cut[0], m.extent));
        super::alias_use(self.alias, self.rec, &m.snap, full_kind(&m, whole));
        crate::vk_texback::note(self.back, &m.tex);
        // Wave 19A bit 1: a whole-target clear may become the next pass's
        // load op (the recorder checks the image's format against the view's).
        let fast = crate::vkrt::w19a_bits() & crate::vkrt::W19A_FAST_CLEAR != 0;
        self.rec
            .clear_color_as(&target, *color, &cut, fast.then_some(m.snap.format));
        count(K::ColorClears, 1);
        Ok(())
    }

    fn clear_dsv(
        &mut self,
        handle: u64,
        flags: u32,
        depth: f32,
        stencil: u8,
        rects: &[RECT],
    ) -> Result<(), Why> {
        let record = crate::descriptor::dsv_record(handle).ok_or(Why::NoTarget)?;
        // Depth is clamped to [0, 1] (D3D12 does): a value outside needs an
        // extension the card may not have.
        let depth = (flags & 1 != 0).then(|| {
            if depth.is_nan() {
                0.0
            } else {
                depth.clamp(0.0, 1.0)
            }
        });
        let stencil = (flags & 2 != 0).then_some(stencil);
        if depth.is_none() && stencil.is_none() {
            return Ok(());
        }
        let m = self.target(record.resource, record.words(), true)?;
        super::say_depth_target("clear", &m);
        let cut = clamp_rects(rects, m.extent);
        if !rects.is_empty() && cut.is_empty() {
            return Err(Why::Empty);
        }
        let target = DepthTarget {
            view: m.view,
            image: m.image,
            format: m.format,
            extent: m.extent,
            layers: m.layers,
            mip: m.mip,
            first_layer: m.first_layer,
            read_only: false,
        };
        let whole = (rects.is_empty() || (cut.len() == 1 && covers(&cut[0], m.extent)))
            && depth.is_some()
            && (stencil.is_some() || !has_stencil(m.aspect));
        super::alias_use(self.alias, self.rec, &m.snap, full_kind(&m, whole));
        // Wave 19A bit 1: a whole-target clear may become the next pass's
        // load op.
        let fast = crate::vkrt::w19a_bits() & crate::vkrt::W19A_FAST_CLEAR != 0;
        self.rec.clear_depth_as(&target, depth, stencil, &cut, fast);
        if let Some(tw) = m.tex.twin() {
            // Wave 17A: the cleared view's mip and layers alone.
            if self.w17a {
                tw.mark_stale_mask(super::target_sub_mask(tw, &m));
            } else {
                tw.mark_stale();
            }
        }
        count(K::DepthClears, 1);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::c_void;
    use std::sync::OnceLock;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::fence::FENCE_IIDS;
    use crate::list::{ALLOCATOR_IIDS, LIST_IIDS};
    use crate::object::{HRESULT, Iid, S_OK, slot};
    use crate::queue::for_tests::{queue, signal_fence};

    const MIB: usize = 1 << 20;

    // --- pure helpers ----------------------------------------------------------------------

    fn extent(width: u32, height: u32, depth: u32) -> vk::Extent3D {
        vk::Extent3D {
            width,
            height,
            depth,
        }
    }

    // P6, vk-lead 12-02: a D3D12 subresource index is mip + layer * mips + plane * mips * layers;
    // the plane picks the aspect (colour has one, depth with stencil has depth then stencil).
    #[test]
    fn vk_cpu_subresource_indexes_split_into_mip_layer_plane() {
        // Three mips, two layers: 0..2 are layer 0, 3..5 layer 1, 6..11 the second plane.
        let at = |i| split_subresource(i, 3, 2).unwrap();
        assert_eq!(
            at(0),
            Sub {
                mip: 0,
                level: 0,
                layer: 0,
                plane: 0
            }
        );
        assert_eq!(
            at(4),
            Sub {
                mip: 1,
                level: 1,
                layer: 1,
                plane: 0
            }
        );
        assert_eq!(
            at(8),
            Sub {
                mip: 2,
                level: 2,
                layer: 0,
                plane: 1
            }
        );
        assert_eq!(
            at(11),
            Sub {
                mip: 2,
                level: 2,
                layer: 1,
                plane: 1
            }
        );
        assert_eq!(split_subresource(0, 0, 2), None);
        assert_eq!(split_subresource(0, 2, 0), None);
        use vk::ImageAspectFlags as A;
        let both = A::DEPTH | A::STENCIL;
        assert_eq!(plane_aspect(A::COLOR, 0), Some(A::COLOR));
        assert_eq!(plane_aspect(A::COLOR, 1), None);
        assert_eq!(plane_aspect(A::DEPTH, 0), Some(A::DEPTH));
        assert_eq!(plane_aspect(both, 0), Some(A::DEPTH));
        assert_eq!(plane_aspect(both, 1), Some(A::STENCIL));
        assert_eq!(plane_aspect(both, 2), None);
        assert_eq!(aspects_of(vk::Format::R8G8B8A8_UNORM), A::COLOR);
        assert_eq!(aspects_of(vk::Format::D32_SFLOAT), A::DEPTH);
        assert_eq!(aspects_of(vk::Format::D24_UNORM_S8_UINT), both);
        assert_eq!(mip_extent(extent(64, 16, 1), 2), extent(16, 4, 1));
        assert_eq!(mip_extent(extent(64, 16, 1), 9), extent(1, 1, 1));
        assert_eq!(mip_extent(extent(8, 8, 8), 1), extent(4, 4, 4));
    }

    // P6, vk-lead 12-02: a texture copy's extent is the source box (none: the whole mip) cut to
    // what both images have from their corners; nothing left is no copy.
    // vk-lead 12-03 (run 1120): R32G32B32A32 <-> BC (16 bytes a texel, 16 a block) is a block
    // r1z2 (run 1154): a D32S8 depth plane into a D32 image (an R32_TYPELESS depth buffer
    // since r1w) goes through a buffer, 4 bytes a texel; so do D16 planes and stencil planes
    // between formats. Planes stored otherwise (24-bit into 32-bit float depth), colour,
    // and one format on both sides (a plain image copy) do not.
    #[test]
    fn vk_cpu_a_depth_plane_between_depth_formats_goes_through_a_buffer() {
        use vk::Format as F;
        use vk::ImageAspectFlags as A;
        assert_eq!(
            depth_trip_bytes(F::D32_SFLOAT_S8_UINT, F::D32_SFLOAT, A::DEPTH),
            Some(4)
        );
        assert_eq!(
            depth_trip_bytes(F::D32_SFLOAT, F::D32_SFLOAT_S8_UINT, A::DEPTH),
            Some(4)
        );
        assert_eq!(
            depth_trip_bytes(F::D16_UNORM_S8_UINT, F::D16_UNORM, A::DEPTH),
            Some(2)
        );
        assert_eq!(
            depth_trip_bytes(F::D24_UNORM_S8_UINT, F::D32_SFLOAT_S8_UINT, A::STENCIL),
            Some(1)
        );
        assert_eq!(
            depth_trip_bytes(F::D24_UNORM_S8_UINT, F::D32_SFLOAT, A::DEPTH),
            None
        );
        assert_eq!(
            depth_trip_bytes(F::D32_SFLOAT, F::D32_SFLOAT, A::DEPTH),
            None
        );
        assert_eq!(
            depth_trip_bytes(F::D32_SFLOAT_S8_UINT, F::R32_SFLOAT, A::DEPTH),
            None
        );
        assert_eq!(depth_trip_bytes(F::R32_SFLOAT, F::R32_UINT, A::COLOR), None);
    }

    // copy, nothing else is (same block, depth, other sizes); its extent is in source texels,
    // cut in blocks to both images, a partial source edge block to its texels; a corner off the
    // block grid is refused.
    #[test]
    fn vk_cpu_bc_block_copies_are_found_and_cut_in_blocks() {
        let e = |w, h| vk::Extent3D {
            width: w,
            height: h,
            depth: 1,
        };
        assert_eq!(
            block_copy(3, 77),
            Some(((1, 1), (4, 4))),
            "R32G32B32A32_UINT to BC3"
        );
        assert_eq!(block_copy(77, 3), Some(((4, 4), (1, 1))));
        assert_eq!(block_copy(28, 77), None, "4 bytes against 16");
        assert_eq!(
            block_copy(77, 74),
            None,
            "BC3 to BC2: one view family or none, not this"
        );
        assert_eq!(block_copy(3, 2), None, "both uncompressed");
        // 2x2 texels into an 8x8 BC image: 2x2 blocks, extent 2x2 source texels.
        assert_eq!(
            block_copy_extent(None, e(2, 2), (1, 1), [0, 0, 0], e(8, 8), (4, 4)),
            Ok(([0, 0, 0], e(2, 2)))
        );
        // Into a 4x4 at (4, 0): one block of room across.
        assert_eq!(
            block_copy_extent(None, e(2, 2), (1, 1), [4, 0, 0], e(8, 4), (4, 4)),
            Ok(([0, 0, 0], e(1, 1)))
        );
        // A 2x2 mip of BC (one partial block) into 1x1 texels: one block, 2x2 source texels.
        assert_eq!(
            block_copy_extent(None, e(2, 2), (4, 4), [0, 0, 0], e(1, 1), (1, 1)),
            Ok(([0, 0, 0], e(2, 2)))
        );
        // A texel into a 2x2 BC mip (its one partial block).
        assert_eq!(
            block_copy_extent(
                Some([1, 1, 0, 2, 2, 1]),
                e(2, 2),
                (1, 1),
                [0, 0, 0],
                e(2, 2),
                (4, 4)
            ),
            Ok(([1, 1, 0], e(1, 1)))
        );
        assert_eq!(
            block_copy_extent(None, e(2, 2), (1, 1), [2, 0, 0], e(8, 8), (4, 4)),
            Err(Why::Alignment),
            "a destination corner inside a block"
        );
        assert_eq!(
            block_copy_extent(None, e(2, 2), (1, 1), [8, 0, 0], e(8, 8), (4, 4)),
            Err(Why::Empty)
        );
    }

    #[test]
    fn vk_cpu_copy_extents_are_cut_to_both_images() {
        let (src, dst) = (extent(16, 16, 1), extent(8, 8, 1));
        assert_eq!(
            copy_extent(None, src, [0; 3], dst),
            Some(([0, 0, 0], extent(8, 8, 1))),
            "a larger source is cut to the destination"
        );
        assert_eq!(
            copy_extent(Some([4, 4, 0, 12, 10, 1]), src, [2, 1, 0], dst),
            Some(([4, 4, 0], extent(6, 6, 1))),
            "the box (8 x 6) is cut to what the destination has from (2, 1)"
        );
        assert_eq!(
            copy_extent(Some([10, 0, 0, 40, 4, 1]), src, [0; 3], extent(64, 64, 1)),
            Some(([10, 0, 0], extent(6, 4, 1))),
            "a box past the source is cut to it"
        );
        assert_eq!(copy_extent(None, src, [8, 0, 0], dst), None, "no room");
        assert_eq!(
            copy_extent(Some([5, 0, 0, 5, 4, 1]), src, [0; 3], dst),
            None
        );
        assert_eq!(
            copy_extent(Some([6, 0, 0, 2, 4, 1]), src, [0; 3], dst),
            None,
            "an inverted box"
        );
        let a = ([0, 0, 0], extent(4, 4, 1));
        assert!(boxes_overlap(a, ([3, 3, 0], extent(4, 4, 1))));
        assert!(!boxes_overlap(a, ([4, 0, 0], extent(4, 4, 1))));
        assert!(!boxes_overlap(a, ([0, 0, 1], extent(4, 4, 1))));
    }

    // P6, vk-lead 12-02: a footprint in a buffer is planned as Vulkan takes it: the row pitch as a
    // row length in texels, the footprint's height as the image height, the box's corner as a
    // byte shift, and the bytes touched (rows pitched but the last).
    #[test]
    fn vk_cpu_footprints_plan_rows_boxes_and_spans() {
        let rgba = layout_of(28).unwrap();
        assert_eq!(
            rgba,
            Layout {
                block: (1, 1),
                block_bytes: 4
            }
        );
        let fp = Fp {
            offset: 0,
            format: 28,
            width: 16,
            height: 16,
            depth: 1,
            row_pitch: 256,
        };
        let subject = |e: vk::Extent3D| Subject {
            extent: e,
            aspect: vk::ImageAspectFlags::COLOR,
            mip: 1,
            layer: 3,
        };
        let whole = plan_footprint(
            Dir::ToImage,
            &fp,
            rgba,
            &subject(extent(16, 16, 1)),
            [0; 3],
            None,
        )
        .unwrap();
        assert_eq!(whole.region.buffer_row_length, 64);
        assert_eq!(whole.region.buffer_image_height, 16);
        assert_eq!(whole.region.image_extent, extent(16, 16, 1));
        assert_eq!(
            (
                whole.region.image_subresource.mip_level,
                whole.region.image_subresource.base_array_layer
            ),
            (1, 3)
        );
        assert_eq!((whole.shift, whole.span), (0, 15 * 256 + 64));
        // The footprint's own bytes, as the D3D12 path counts them.
        assert_eq!(
            Some(whole.span),
            victory_decode::texture::placed_bytes(28, 16, 16, 1, 256)
        );
        // An upload of a box of the footprint to (2, 3): the corner is a byte shift.
        let boxed = plan_footprint(
            Dir::ToImage,
            &fp,
            rgba,
            &subject(extent(16, 16, 1)),
            [2, 3, 0],
            Some([4, 4, 0, 12, 10, 1]),
        )
        .unwrap();
        assert_eq!(boxed.shift, 4 * 256 + 4 * 4);
        assert_eq!(boxed.region.image_extent, extent(8, 6, 1));
        assert_eq!(
            (boxed.region.image_offset.x, boxed.region.image_offset.y),
            (2, 3)
        );
        assert_eq!(boxed.span, 5 * 256 + 8 * 4);
        // A read back of a box of the image: the footprint (8 x 6) is the destination.
        let small = Fp {
            width: 8,
            height: 6,
            ..fp
        };
        let back = plan_footprint(
            Dir::ToBuffer,
            &small,
            rgba,
            &subject(extent(16, 16, 1)),
            [0; 3],
            Some([4, 4, 0, 12, 10, 1]),
        )
        .unwrap();
        assert_eq!(back.shift, 0);
        assert_eq!(back.region.image_extent, extent(8, 6, 1));
        assert_eq!(
            (back.region.image_offset.x, back.region.image_offset.y),
            (4, 4)
        );
        // A read back with no box takes the footprint's size from the image: cut to it.
        let cut = plan_footprint(
            Dir::ToBuffer,
            &small,
            rgba,
            &subject(extent(16, 16, 1)),
            [0; 3],
            None,
        )
        .unwrap();
        assert_eq!(cut.region.image_extent, extent(8, 6, 1));
        // Slices of a 3-D footprint: the front of the box is a slice shift.
        let slices = Fp {
            width: 4,
            height: 4,
            depth: 3,
            ..fp
        };
        let deep = plan_footprint(
            Dir::ToImage,
            &slices,
            rgba,
            &subject(extent(4, 4, 3)),
            [0; 3],
            Some([0, 0, 1, 4, 4, 3]),
        )
        .unwrap();
        assert_eq!(deep.shift, 4 * 256);
        assert_eq!(deep.span, 4 * 256 + 3 * 256 + 16, "two slices");
        // Block-compressed (BC7: 4 x 4 texels, 16 bytes): a 5 x 5 mip from an 8 x 8 footprint.
        let bc7 = layout_of(98).unwrap();
        assert_eq!((bc7.block, bc7.block_bytes), ((4, 4), 16));
        let bc = Fp {
            offset: 0,
            format: 98,
            width: 8,
            height: 8,
            depth: 1,
            row_pitch: 256,
        };
        let five = plan_footprint(
            Dir::ToImage,
            &bc,
            bc7,
            &subject(extent(5, 5, 1)),
            [0; 3],
            None,
        )
        .unwrap();
        assert_eq!(five.region.image_extent, extent(5, 5, 1));
        assert_eq!(five.region.buffer_row_length, 64);
        assert_eq!(five.span, 256 + 2 * 16, "two block rows of two blocks");
        assert_eq!(
            plan_footprint(
                Dir::ToImage,
                &bc,
                bc7,
                &subject(extent(8, 8, 1)),
                [0; 3],
                Some([2, 0, 0, 8, 8, 1])
            )
            .unwrap_err(),
            Why::Alignment,
            "a box that is not whole blocks"
        );
        // What it refuses.
        assert_eq!(
            plan_footprint(
                Dir::ToImage,
                &Fp {
                    row_pitch: 250,
                    ..fp
                },
                rgba,
                &subject(extent(16, 16, 1)),
                [0; 3],
                None
            )
            .unwrap_err(),
            Why::Alignment,
            "a pitch that is not whole texels"
        );
        assert_eq!(
            plan_footprint(
                Dir::ToImage,
                &Fp {
                    row_pitch: 32,
                    ..fp
                },
                rgba,
                &subject(extent(16, 16, 1)),
                [0; 3],
                None
            )
            .unwrap_err(),
            Why::Bounds,
            "rows shorter than the copy"
        );
        assert_eq!(
            plan_footprint(
                Dir::ToImage,
                &fp,
                rgba,
                &subject(extent(16, 16, 1)),
                [0; 3],
                Some([3, 0, 0, 3, 4, 1])
            )
            .unwrap_err(),
            Why::Empty
        );
        assert!(offset_ok(512, 4));
        assert!(!offset_ok(514, 2));
        assert!(!offset_ok(4, 16 + 8));
    }

    // P6, vk-lead 12-02: the title's barriers become the recorder's: a transition keeps its
    // states, aliasing and unordered access are the barriers of their kind; the first half of a
    // split barrier and a type this build does not know record nothing. An enhanced group is one
    // global barrier of every stage and access.
    #[test]
    fn vk_cpu_title_barriers_become_console_barriers() {
        let transition = |flags: u32| TitleBarrier {
            kind: 0,
            flags,
            first: 0x1000,
            second: 0xffff_ffff | (0x400u64 << 32),
            last: 0x800,
        };
        assert_eq!(
            console_barrier(transition(0).decode()),
            Some(ConsoleBarrier::Transition {
                image: None,
                buffer: None,
                subresource: 0xffff_ffff,
                before: 0x400,
                after: 0x800
            })
        );
        assert_eq!(
            console_barrier(transition(1).decode()),
            None,
            "a split barrier's first half"
        );
        assert!(console_barrier(transition(2).decode()).is_some());
        let kind = |kind: u32| TitleBarrier {
            kind,
            flags: 0,
            first: 0x1000,
            second: 0,
            last: 0,
        };
        assert_eq!(
            console_barrier(kind(1).decode()),
            Some(ConsoleBarrier::Aliasing {
                before: None,
                after: None
            })
        );
        assert_eq!(console_barrier(kind(2).decode()), Some(UAV));
        assert_eq!(console_barrier(kind(9).decode()), None);
        // A transition that writes before reads after is a memory dependency; a group is one of
        // every stage and access.
        let (ss, sa, ds, da) = victory_vk::sync::Tracker::dependency(&[COARSE]).unwrap();
        assert_eq!(ss, vk::PipelineStageFlags2::ALL_COMMANDS);
        assert_eq!(ds, vk::PipelineStageFlags2::ALL_COMMANDS);
        assert!(sa.contains(vk::AccessFlags2::MEMORY_WRITE));
        assert!(da.contains(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE));
        let raw = victory_vk::sync::Tracker::dependency(&[
            console_barrier(transition(0).decode()).unwrap()
        ]);
        assert!(raw.is_some_and(|d| d.1.contains(vk::AccessFlags2::TRANSFER_WRITE)));
    }

    // P6, vk-lead 12-02: a clear's rectangles are cut to the view and the empty ones dropped; the
    // caller treats "had rectangles, none left" as nothing to clear (none given: all).
    #[test]
    fn vk_cpu_clear_rectangles_are_cut_to_the_view() {
        let rect = |left, top, right, bottom| RECT {
            left,
            top,
            right,
            bottom,
        };
        let view = vk::Extent2D {
            width: 64,
            height: 32,
        };
        let cut = clamp_rects(
            &[
                rect(8, 8, 24, 16),
                rect(-10, -10, 4, 4),
                rect(60, 30, 100, 100),
                rect(70, 0, 80, 10),
                rect(5, 5, 5, 20),
                rect(20, 20, 10, 30),
            ],
            view,
        );
        let got: Vec<(i32, i32, u32, u32)> = cut
            .iter()
            .map(|r| (r.offset.x, r.offset.y, r.extent.width, r.extent.height))
            .collect();
        assert_eq!(got, [(8, 8, 16, 8), (0, 0, 4, 4), (60, 30, 4, 2)]);
        assert!(clamp_rects(&[], view).is_empty());
    }

    // P6, vk-lead 12-02: CopyResource of two textures is a region per mip level with all the
    // layers both have, each cut to the smaller mip extent.
    #[test]
    fn vk_cpu_whole_resource_copies_have_a_region_per_mip() {
        let regions = whole_regions(
            extent(16, 16, 1),
            extent(16, 8, 1),
            3,
            2,
            vk::ImageAspectFlags::COLOR,
            (0, 0),
        );
        let got: Vec<(u32, u32, u32, u32)> = regions
            .iter()
            .map(|r| {
                (
                    r.src_subresource.mip_level,
                    r.src_subresource.layer_count,
                    r.extent.width,
                    r.extent.height,
                )
            })
            .collect();
        assert_eq!(got, [(0, 2, 16, 8), (1, 2, 8, 4), (2, 2, 4, 2)]);
        assert!(regions.iter().all(|r| {
            let (d, s) = (r.dst_subresource, r.src_subresource);
            (
                d.aspect_mask,
                d.mip_level,
                d.base_array_layer,
                d.layer_count,
            ) == (
                s.aspect_mask,
                s.mip_level,
                s.base_array_layer,
                s.layer_count,
            )
        }));
    }

    // P6, vk-lead 12-02: a copy goes through between formats of one view family (the same texel
    // size: UNORM and sRGB, or the console's 32-bit casts) and is refused (`copy_format`) between
    // any others.
    #[test]
    fn vk_cpu_copy_formats_go_through_within_a_view_family() {
        use vk::Format as F;
        assert!(copy_compatible(28, F::R8G8B8A8_UNORM, F::R8G8B8A8_UNORM));
        assert!(copy_compatible(28, F::R8G8B8A8_UNORM, F::R8G8B8A8_SRGB));
        assert!(copy_compatible(41, F::R32_SFLOAT, F::R32_UINT));
        assert!(!copy_compatible(28, F::R8G8B8A8_UNORM, F::B8G8R8A8_UNORM));
        assert!(!copy_compatible(28, F::R8G8B8A8_UNORM, F::R16G16_UNORM));
        assert!(!copy_compatible(40, F::D32_SFLOAT, F::R32_SFLOAT));
    }

    // P6, vk-lead 12-02: the mirror of `PlacedFootprint` reads its fields where they are (the
    // type's fields are private to resource.rs): a footprint made from the mirror's bytes gives
    // the same bytes and rows through its own methods.
    #[test]
    fn vk_cpu_the_footprint_mirror_reads_the_placed_footprint() {
        let fp = Fp {
            offset: 512,
            format: 28,
            width: 17,
            height: 5,
            depth: 3,
            row_pitch: 256,
        };
        let placed = PlacedFootprint {
            offset: fp.offset,
            format: fp.format,
            width: fp.width,
            height: fp.height,
            depth: fp.depth,
            row_pitch: fp.row_pitch,
        };
        assert_eq!(placed.offset, 512);
        assert_eq!(fp_of(placed), fp);
        assert_eq!(
            placed.bytes(),
            victory_decode::texture::placed_bytes(28, 17, 5, 3, 256)
        );
        let (host, [_, row, rows, pitch]) = placed.host_rows().unwrap();
        assert_eq!((row, rows, pitch), (17 * 4, 15, 256));
        assert_eq!(fp_of(host).width, 17);
    }

    // --- under vk, on the card ---------------------------------------------------------------

    /// The card tests that share one vk child. The barrier test has a child of its own (it also
    /// turns synchronization validation on).
    const PLAIN: [&str; 6] = [
        "vklist::copies::tests::gpu_vk_buffer_copies_over_class_a_match_their_bytes",
        "vklist::copies::tests::gpu_vk_footprints_round_trip_through_two_mips_and_two_layers",
        "vklist::copies::tests::gpu_vk_clear_render_target_colours_only_its_rects",
        "vklist::copies::tests::gpu_vk_clear_depth_stencil_clears_each_plane_and_its_rects",
        "vklist::copies::tests::gpu_vk_resolve_of_a_four_sample_target_gives_its_colours",
        "vklist::copies::tests::gpu_vk_bc_blocks_go_from_an_uncompressed_texture_and_back",
    ];
    const SYNC: &str = "vklist::copies::tests::gpu_vk_barriers_of_each_kind_then_write_after_read";

    /// Runs the test in a child with the vk backend (latched once per process). `true` in the
    /// child, where the test does its work. Run through `gpu-test.sh`.
    fn in_vk(name: &str) -> bool {
        if crate::backend::selected() == crate::backend::Backend::Vk {
            return true;
        }
        crate::test_child::run_in_child(
            "vkcopies",
            &PLAIN,
            &[("VICTORY_BACKEND", "vk"), ("VICTORY_VK_VVL", "1")],
            &format!("{name}: the backend is chosen once per process"),
        );
        false
    }

    /// As [`in_vk`], with synchronization validation on (a child of its own).
    fn in_vk_sync(name: &str) -> bool {
        if crate::backend::selected() == crate::backend::Backend::Vk
            && std::env::var("VICTORY_VK_VVL_SYNC").is_ok_and(|v| v == "1")
        {
            return true;
        }
        crate::test_child::run_in_child(
            "vkcopies-sync",
            &[SYNC],
            &[
                ("VICTORY_BACKEND", "vk"),
                ("VICTORY_VK_VVL", "1"),
                ("VICTORY_VK_VVL_SYNC", "1"),
            ],
            &format!("{name}: the backend is chosen once per process"),
        );
        false
    }

    fn backend() -> &'static Backend {
        crate::vk_arenas::register();
        crate::backend::vk().expect("the vk backend is made in the child")
    }

    fn vvl_clean() {
        let (errors, _warnings, first) = victory_vk::device::take_messages();
        assert_eq!(errors, 0, "validation errors: {first:?}");
    }

    /// 32 MiB of write-watched title memory, a class A reservation the card imports when it
    /// first names an address in it. Never freed.
    fn title() -> usize {
        static AT: OnceLock<usize> = OnceLock::new();
        *AT.get_or_init(|| {
            backend();
            let mem = victory_vk::platform::host_alloc(32 * MIB, true).expect("title memory");
            assert!(mem.write_watch, "the title's memory is write-watched");
            let (at, len) = (mem.ptr as usize, mem.len);
            crate::vk_arenas::on_reserved(at, len, 0x2004, 0x3000);
            crate::vk_arenas::on_committed(at, len);
            at
        })
    }

    /// The title writes `words` at `at`.
    fn put_words(at: usize, words: &[u32]) {
        for (i, w) in words.iter().enumerate() {
            // SAFETY: inside the title memory of `title`, 4-aligned, nothing else uses it.
            unsafe { ((at + i * 4) as *mut u32).write_volatile(*w) };
        }
    }

    /// `n` words at `at`.
    fn get_words(at: usize, n: usize) -> Vec<u32> {
        (0..n)
            // SAFETY: as `put_words`.
            .map(|i| unsafe { ((at + i * 4) as *const u32).read_volatile() })
            .collect()
    }

    fn release(o: This) -> u32 {
        slot::<extern "system" fn(This) -> u32>(o, 0x10)(o)
    }

    fn dev() -> This {
        crate::device::device()
    }

    /// Whether `done` became true within `limit` (polled).
    fn within(limit: Duration, mut done: impl FnMut() -> bool) -> bool {
        let start = Instant::now();
        loop {
            if done() {
                return true;
            }
            if start.elapsed() >= limit {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn allocator() -> This {
        let mut a: This = std::ptr::null();
        let create =
            slot::<extern "system" fn(This, u32, *const Iid, *mut This) -> HRESULT>(dev(), 0x48);
        assert_eq!(create(dev(), 0, &ALLOCATOR_IIDS[0], &mut a), S_OK);
        a
    }

    fn new_list(allocator: This) -> This {
        let mut l: This = std::ptr::null();
        let create = slot::<
            extern "system" fn(This, u32, u32, This, This, *const Iid, *mut This) -> HRESULT,
        >(dev(), 0x60);
        assert_eq!(
            create(
                dev(),
                0,
                0,
                allocator,
                std::ptr::null(),
                &LIST_IIDS[0],
                &mut l
            ),
            S_OK
        );
        l
    }

    fn close(l: This) {
        assert_eq!(
            slot::<extern "system" fn(This) -> HRESULT>(l, 0x48)(l),
            S_OK
        );
    }

    fn fence() -> This {
        let mut f: This = std::ptr::null();
        assert_eq!(
            crate::fence::create(std::ptr::null(), 0, 0, &FENCE_IIDS[0], &mut f),
            S_OK
        );
        assert!(crate::fence::vk_of(f).is_some(), "a vk fence");
        f
    }

    fn completed(f: This) -> u64 {
        slot::<extern "system" fn(This) -> u64>(f, 0x40)(f)
    }

    /// Executes `lists` on a new graphics queue and waits (10 s) for a title fence the queue
    /// signals behind them.
    fn run(lists: &[This]) {
        let (q, f) = (queue(0), fence());
        crate::queue::for_tests::execute_lists(q, lists);
        assert_eq!(signal_fence(q, f, 1), S_OK);
        assert!(
            within(Duration::from_secs(10), || completed(f) == 1),
            "the lists ran and the fence reached 1"
        );
        assert_eq!(release(f), 0);
        assert_eq!(release(q), 0);
    }

    /// A buffer resource over title memory at `address` (device 0x428).
    fn buffer_at(address: usize, bytes: u64) -> This {
        let mut desc = [0u32; 14];
        desc[0] = 1;
        desc[4] = bytes as u32;
        desc[5] = (bytes >> 32) as u32;
        desc[6] = 1;
        desc[7] = 1 | 1 << 16;
        desc[9] = 1;
        desc[11] = 1; // row-major
        type At = extern "system" fn(
            This,
            u64,
            *const [u32; 14],
            u32,
            *const c_void,
            *const Iid,
            *mut This,
        ) -> HRESULT;
        let mut out: This = std::ptr::null();
        assert_eq!(
            slot::<At>(dev(), 0x428)(
                dev(),
                address as u64,
                &desc,
                u32::MAX,
                std::ptr::null(),
                &crate::resource::PAGEABLE_IIDS[0],
                &mut out
            ),
            S_OK
        );
        out
    }

    /// A 2-D texture placed over title memory at `address` (device 0x428), in title layout
    /// `layout` (1: linear).
    fn texture_placed_at(address: usize, t: Tex, layout: u32) -> This {
        let mut desc = [0u32; 14];
        desc[0] = 3;
        desc[4] = t.width;
        desc[6] = t.height;
        desc[7] = t.layers | t.mips << 16;
        desc[8] = t.format;
        desc[9] = t.samples;
        desc[11] = layout;
        desc[12] = t.flags;
        type At = extern "system" fn(
            This,
            u64,
            *const [u32; 14],
            u32,
            *const c_void,
            *const Iid,
            *mut This,
        ) -> HRESULT;
        let mut out: This = std::ptr::null();
        assert_eq!(
            slot::<At>(dev(), 0x428)(
                dev(),
                address as u64,
                &desc,
                u32::MAX,
                std::ptr::null(),
                &crate::resource::PAGEABLE_IIDS[0],
                &mut out
            ),
            S_OK
        );
        out
    }

    /// A committed 2-D texture.
    #[derive(Clone, Copy)]
    struct Tex {
        format: u32,
        width: u32,
        height: u32,
        layers: u32,
        mips: u32,
        samples: u32,
        /// D3D12 resource flags: 1 render target, 2 depth stencil.
        flags: u32,
    }

    fn texture(t: Tex) -> This {
        texture_laid(t, 0)
    }

    /// [`texture`] in title layout `layout` (0: the library's pick, 1: linear).
    fn texture_laid(t: Tex, layout: u32) -> This {
        let heap: [u32; 5] = [1, 0, 0, 0, 0];
        let mut desc = [0u32; 14];
        desc[0] = 3;
        desc[4] = t.width;
        desc[6] = t.height;
        desc[7] = t.layers | t.mips << 16;
        desc[8] = t.format;
        desc[9] = t.samples;
        desc[11] = layout;
        desc[12] = t.flags;
        let mut out: This = std::ptr::null();
        let create = slot::<
            extern "system" fn(
                This,
                *const [u32; 5],
                u32,
                *const [u32; 14],
                u32,
                *const u8,
                *const Iid,
                *mut This,
            ) -> HRESULT,
        >(dev(), 0xd8);
        assert_eq!(
            create(
                dev(),
                &heap,
                0,
                &desc,
                0,
                std::ptr::null(),
                &crate::resource::PAGEABLE_IIDS[0],
                &mut out
            ),
            S_OK
        );
        out
    }

    /// A render target view (device 0xa0) or a depth view (0xa8) at a descriptor slot of ours.
    fn view(slot_at: u32, resource: This, memory: &mut Vec<u8>) -> u64 {
        memory.resize(256, 0);
        let handle = memory.as_mut_ptr() as u64;
        slot::<extern "system" fn(This, This, *const [u32; 6], u64)>(dev(), slot_at as usize)(
            dev(),
            resource,
            std::ptr::null(),
            handle,
        );
        handle
    }

    /// The title's placed footprint or subresource index in a copy location.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Loc {
        resource: This,
        kind: u32,
        /// The footprint's offset, or the subresource index.
        offset: u64,
        format: u32,
        width: u32,
        height: u32,
        depth: u32,
        row_pitch: u32,
    }

    fn sub(resource: This, index: u32) -> Loc {
        Loc {
            resource,
            kind: 0,
            offset: u64::from(index),
            format: 0,
            width: 0,
            height: 0,
            depth: 0,
            row_pitch: 0,
        }
    }

    fn placed(buffer: This, offset: u64, format: u32, w: u32, h: u32, pitch: u32) -> Loc {
        Loc {
            resource: buffer,
            kind: 1,
            offset,
            format,
            width: w,
            height: h,
            depth: 1,
            row_pitch: pitch,
        }
    }

    fn copy_texture(l: This, dst: &Loc, src: &Loc, source_box: Option<[u32; 6]>) {
        slot::<extern "system" fn(This, *const Loc, u32, u32, u32, *const Loc, *const [u32; 6])>(
            l, 0x80,
        )(
            l,
            dst,
            0,
            0,
            0,
            src,
            source_box
                .as_ref()
                .map_or(std::ptr::null(), std::ptr::from_ref),
        );
    }

    fn copy_buffer(l: This, dst: This, dst_offset: u64, src: This, src_offset: u64, len: u64) {
        slot::<extern "system" fn(This, This, u64, This, u64, u64)>(l, 0x78)(
            l, dst, dst_offset, src, src_offset, len,
        );
    }

    /// A resource barrier as titles pass it.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct B {
        kind: u32,
        flags: u32,
        first: This,
        second: u64,
        last: u64,
    }

    fn transition(resource: This, before: u32, after: u32) -> B {
        B {
            kind: 0,
            flags: 0,
            first: resource,
            second: 0xffff_ffff | u64::from(before) << 32,
            last: u64::from(after),
        }
    }

    fn barriers(l: This, list: &[B]) {
        slot::<extern "system" fn(This, u32, *const B) -> u32>(l, 0xd0)(
            l,
            list.len() as u32,
            list.as_ptr(),
        );
    }

    fn clear_rtv(l: This, handle: u64, color: [f32; 4], rects: &[[i32; 4]]) {
        slot::<extern "system" fn(This, u64, *const [f32; 4], u32, *const [i32; 4])>(l, 0x1a0)(
            l,
            handle,
            &color,
            rects.len() as u32,
            rects.as_ptr(),
        );
    }

    fn clear_dsv(l: This, handle: u64, flags: u32, depth: f32, stencil: u8, rects: &[[i32; 4]]) {
        slot::<extern "system" fn(This, u64, u32, f32, u8, u32, *const [i32; 4])>(l, 0x198)(
            l,
            handle,
            flags,
            depth,
            stencil,
            rects.len() as u32,
            rects.as_ptr(),
        );
    }

    /// States the barriers name.
    const COPY_DEST: u32 = 0x400;
    const COPY_SOURCE: u32 = 0x800;
    const RENDER_TARGET: u32 = 0x4;
    const DEPTH_WRITE: u32 = 0x10;
    const RESOLVE_SOURCE: u32 = 0x2000;
    const RESOLVE_DEST: u32 = 0x1000;

    /// One subresource of a texture, read back by a direct copy once the card is idle (the
    /// images rest in GENERAL): `bytes` per texel of `aspect`.
    #[derive(Clone, Copy)]
    struct Read {
        aspect: vk::ImageAspectFlags,
        mip: u32,
        layer: u32,
        width: u32,
        height: u32,
        bytes: u32,
    }

    fn read_texture(b: &Backend, resource: This, r: Read) -> Vec<u8> {
        let vt = crate::vk_tex::global()
            .lookup(&TexKey::Resource(resource as usize))
            .expect("the resource has its vk texture");
        let image = vt.texture().image;
        let dev = &b.dev;
        let len = u64::from(r.width) * u64::from(r.height) * u64::from(r.bytes);
        let back = dev
            .buffer(
                len,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .expect("a readback buffer");
        dev.once(|cb| {
            let region = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: r.aspect,
                    mip_level: r.mip,
                    base_array_layer: r.layer,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: r.width,
                    height: r.height,
                    depth: 1,
                })];
            // SAFETY: both live until the wait inside `once`; the image has TRANSFER_SRC.
            unsafe {
                dev.device.cmd_copy_image_to_buffer(
                    cb,
                    image,
                    vk::ImageLayout::GENERAL,
                    back.buffer,
                    &region,
                )
            };
            dev.host_read_barrier(cb);
        })
        .expect("the copy runs (10 s limit)");
        let out: Vec<u8> = back.words().iter().flat_map(|w| w.to_le_bytes()).collect();
        dev.free(&back);
        out
    }

    fn colour(r: u32, g: u32, b: u32) -> [u8; 4] {
        [r as u8, g as u8, b as u8, 255]
    }

    fn texel(image: &[u8], width: usize, x: usize, y: usize) -> [u8; 4] {
        let at = (y * width + x) * 4;
        [image[at], image[at + 1], image[at + 2], image[at + 3]]
    }

    const COLOR: Read = Read {
        aspect: vk::ImageAspectFlags::COLOR,
        mip: 0,
        layer: 0,
        width: 64,
        height: 64,
        bytes: 4,
    };

    // P6, vk-lead 12-02: buffer to buffer over class A memory, through the list's vtable:
    // CopyBufferRegion, CopyMemoryToMemoryX and CopyResource (two buffers of other sizes: as
    // many bytes as both have). The bytes match, the bytes around them are untouched, VVL clean.
    #[test]
    fn gpu_vk_buffer_copies_over_class_a_match_their_bytes() {
        if !in_vk("gpu_vk_buffer_copies_over_class_a_match_their_bytes") {
            return;
        }
        backend();
        let base = title();
        let pattern: Vec<u32> = (0..0x400u32)
            .map(|i| i.wrapping_mul(0x9e37_79b1) ^ 0x1234_5678)
            .collect();
        let (src_at, dst_at) = (base, base + 0x2_0000);
        put_words(src_at, &pattern);
        let (src, dst) = (buffer_at(src_at, 0x1_0000), buffer_at(dst_at, 0x1_0000));
        // CopyResource: a 4 KiB source into an 8 KiB destination.
        let (small_at, big_at) = (base + 0x4_0000, base + 0x5_0000);
        put_words(small_at, &pattern);
        let (small, big) = (buffer_at(small_at, 0x1000), buffer_at(big_at, 0x2000));
        let before = counts();
        let a = allocator();
        let l = new_list(a);
        copy_buffer(l, dst, 0x100, src, 0x40, 0x800);
        slot::<extern "system" fn(This, u64, u64, u64, u32)>(l, 0x1e0)(
            l,
            (dst_at + 0x1000) as u64,
            (src_at + 0x80) as u64,
            0x200,
            0,
        );
        slot::<extern "system" fn(This, This, This)>(l, 0x88)(l, big, small);
        // Copies that do nothing: past the buffer, and the same range of one buffer.
        copy_buffer(l, dst, 0xff00, src, 0, 0x400);
        copy_buffer(l, dst, 0x3000, dst, 0x3080, 0x100);
        close(l);
        run(&[l]);
        let words = |at: usize, n: usize| get_words(at, n);
        assert_eq!(
            words(dst_at + 0x100, 0x200),
            pattern[0x10..0x210],
            "CopyBufferRegion"
        );
        assert_eq!(
            words(dst_at + 0x1000, 0x80),
            pattern[0x20..0xa0],
            "CopyMemoryToMemoryX"
        );
        assert_eq!(words(big_at, 0x400), pattern, "CopyResource");
        assert!(
            words(big_at + 0x1000, 0x400).iter().all(|&w| w == 0),
            "past the smaller buffer: untouched"
        );
        assert!(
            words(dst_at, 0x40).iter().all(|&w| w == 0),
            "before the range"
        );
        assert!(
            words(dst_at + 0x900, 0x1c0).iter().all(|&w| w == 0),
            "between the ranges"
        );
        let after = counts();
        assert_eq!(after.buffer_copies - before.buffer_copies, 3);
        assert_eq!(
            after.skipped[Why::Bounds as usize] - before.skipped[Why::Bounds as usize],
            1,
            "the copy past its buffer"
        );
        assert_eq!(
            after.skipped[Why::Overlap as usize] - before.skipped[Why::Overlap as usize],
            1,
            "the overlapping copy"
        );
        for o in [l, a, src, dst, small, big] {
            assert_eq!(release(o), 0);
        }
        vvl_clean();
    }

    // P6, vk-lead 12-02: a footprint in a title buffer goes into two subresources of a texture
    // of two mips and two layers (mip 0 of layer 0, and mip 1 of layer 1: index 3) and comes
    // back out through CopyTextureRegion into other title buffers, whole and as a box. The
    // bytes match, the pitch gaps are untouched; read straight off the image the data sits in
    // the right (mip, layer) and the others are zero. VVL clean.
    #[test]
    fn gpu_vk_footprints_round_trip_through_two_mips_and_two_layers() {
        if !in_vk("gpu_vk_footprints_round_trip_through_two_mips_and_two_layers") {
            return;
        }
        let b = backend();
        let base = title();
        let (up_at, rb_at) = (base + 0x8_0000, base + 0x9_0000);
        let word = |tag: u32, y: u32, x: u32| tag << 24 | y << 8 | x;
        for y in 0..16 {
            let row: Vec<u32> = (0..16).map(|x| word(0xa0, y, x)).collect();
            put_words(up_at + y as usize * 256, &row);
        }
        for y in 0..8 {
            let row: Vec<u32> = (0..8).map(|x| word(0xb0, y, x)).collect();
            put_words(up_at + 0x1000 + y as usize * 256, &row);
        }
        let (up, rb) = (buffer_at(up_at, 0x1_0000), buffer_at(rb_at, 0x1_0000));
        let tex = texture(Tex {
            format: 28,
            width: 16,
            height: 16,
            layers: 2,
            mips: 2,
            samples: 1,
            flags: 0,
        });
        let before = counts();
        let a = allocator();
        let l = new_list(a);
        copy_texture(l, &sub(tex, 0), &placed(up, 0, 28, 16, 16, 256), None);
        copy_texture(l, &sub(tex, 3), &placed(up, 0x1000, 28, 8, 8, 256), None);
        barriers(l, &[transition(tex, COPY_DEST, COPY_SOURCE)]);
        copy_texture(l, &placed(rb, 0, 28, 16, 16, 256), &sub(tex, 0), None);
        copy_texture(l, &placed(rb, 0x1000, 28, 8, 8, 256), &sub(tex, 3), None);
        copy_texture(
            l,
            &placed(rb, 0x2000, 28, 8, 6, 256),
            &sub(tex, 0),
            Some([4, 4, 0, 12, 10, 1]),
        );
        close(l);
        run(&[l]);
        for y in 0..16 {
            let row = get_words(rb_at + y * 256, 20);
            let want: Vec<u32> = (0..16).map(|x| word(0xa0, y as u32, x)).collect();
            assert_eq!(row[..16], want[..], "row {y} of mip 0, layer 0");
            assert_eq!(row[16..], [0; 4], "the pitch gap of row {y} is untouched");
        }
        for y in 0..8 {
            let row = get_words(rb_at + 0x1000 + y * 256, 8);
            let want: Vec<u32> = (0..8).map(|x| word(0xb0, y as u32, x)).collect();
            assert_eq!(row, want, "row {y} of mip 1, layer 1");
        }
        for y in 0..6 {
            let row = get_words(rb_at + 0x2000 + y * 256, 8);
            let want: Vec<u32> = (0..8).map(|x| word(0xa0, y as u32 + 4, x + 4)).collect();
            assert_eq!(row, want, "row {y} of the box (4, 4)");
        }
        // Where the data sits in the image: the footprints went to the (mip, layer) their
        // indexes name, nowhere else.
        let at = |mip, layer, size: u32| {
            read_texture(
                b,
                tex,
                Read {
                    mip,
                    layer,
                    width: size,
                    height: size,
                    ..COLOR
                },
            )
        };
        let (m0l0, m1l1) = (at(0, 0, 16), at(1, 1, 8));
        for (y, x) in [(0u32, 0u32), (5, 9), (15, 15)] {
            let at = (y as usize * 16 + x as usize) * 4;
            assert_eq!(
                m0l0[at..at + 4],
                word(0xa0, y, x).to_le_bytes(),
                "mip 0, layer 0"
            );
        }
        for (y, x) in [(0u32, 0u32), (3, 6), (7, 7)] {
            let at = (y as usize * 8 + x as usize) * 4;
            assert_eq!(
                m1l1[at..at + 4],
                word(0xb0, y, x).to_le_bytes(),
                "mip 1, layer 1"
            );
        }
        assert!(
            at(0, 1, 16).iter().all(|&v| v == 0),
            "mip 0, layer 1 is empty"
        );
        assert!(
            at(1, 0, 8).iter().all(|&v| v == 0),
            "mip 1, layer 0 is empty"
        );
        let after = counts();
        assert_eq!(after.uploads - before.uploads, 2);
        assert_eq!(after.readbacks - before.readbacks, 3);
        assert_eq!(after.skipped, before.skipped, "nothing skipped");
        for o in [l, a, up, rb, tex] {
            assert_eq!(release(o), 0);
        }
        vvl_clean();
    }

    // P6, vk-lead 12-02: ClearRenderTargetView of a P2b target (made on first use) colours the
    // whole view with no rectangles and only the rectangles otherwise (their right and bottom
    // edges are outside); a rectangle partly outside is cut to the view and one wholly outside
    // clears nothing. Read back, the colours match. VVL clean.
    #[test]
    fn gpu_vk_clear_render_target_colours_only_its_rects() {
        if !in_vk("gpu_vk_clear_render_target_colours_only_its_rects") {
            return;
        }
        let b = backend();
        let rt = texture(Tex {
            format: 28,
            width: 64,
            height: 64,
            layers: 1,
            mips: 1,
            samples: 1,
            flags: 1,
        });
        let mut memory = Vec::new();
        let handle = view(0xa0, rt, &mut memory);
        let before = counts();
        let a = allocator();
        let l = new_list(a);
        clear_rtv(l, handle, [1.0, 0.0, 0.0, 1.0], &[]);
        barriers(l, &[transition(rt, COPY_DEST, RENDER_TARGET)]);
        clear_rtv(
            l,
            handle,
            [0.0, 1.0, 0.0, 1.0],
            &[[8, 8, 24, 16], [40, 40, 56, 60]],
        );
        barriers(l, &[transition(rt, RENDER_TARGET, RENDER_TARGET)]);
        clear_rtv(l, handle, [1.0, 1.0, 0.0, 1.0], &[[56, -4, 80, 4]]);
        clear_rtv(l, handle, [0.0, 0.0, 1.0, 1.0], &[[100, 100, 120, 120]]);
        close(l);
        run(&[l]);
        let image = read_texture(b, rt, COLOR);
        let (red, green, yellow) = (colour(255, 0, 0), colour(0, 255, 0), colour(255, 255, 0));
        let px = |x, y| texel(&image, 64, x, y);
        for (x, y) in [(8, 8), (23, 8), (8, 15), (23, 15), (40, 40), (55, 59)] {
            assert_eq!(px(x, y), green, "inside a rectangle at ({x}, {y})");
        }
        for (x, y) in [
            (7, 8),
            (24, 8),
            (8, 7),
            (8, 16),
            (23, 16),
            (39, 40),
            (56, 40),
            (40, 60),
            (60, 60),
            (0, 0),
            (63, 63),
        ] {
            assert_eq!(px(x, y), red, "outside the rectangles at ({x}, {y})");
        }
        for (x, y) in [(56, 0), (63, 0), (56, 3), (63, 3)] {
            assert_eq!(
                px(x, y),
                yellow,
                "the rectangle cut to the view at ({x}, {y})"
            );
        }
        for (x, y) in [(55, 0), (56, 4), (63, 4)] {
            assert_eq!(px(x, y), red, "outside the cut rectangle at ({x}, {y})");
        }
        let after = counts();
        assert_eq!(after.color_clears - before.color_clears, 3);
        assert_eq!(
            after.skipped[Why::Empty as usize] - before.skipped[Why::Empty as usize],
            1,
            "the rectangle outside the view"
        );
        for o in [l, a, rt] {
            assert_eq!(release(o), 0);
        }
        vvl_clean();
    }

    // P6, vk-lead 12-02: ClearDepthStencilView of a depth-stencil texture (D32 with stencil):
    // both planes with no rectangles, then only depth in a rectangle, then only stencil in
    // another. Each plane read back holds its own clear where it was made.
    #[test]
    fn gpu_vk_clear_depth_stencil_clears_each_plane_and_its_rects() {
        if !in_vk("gpu_vk_clear_depth_stencil_clears_each_plane_and_its_rects") {
            return;
        }
        let b = backend();
        let ds = texture(Tex {
            format: 20,
            width: 64,
            height: 64,
            layers: 1,
            mips: 1,
            samples: 1,
            flags: 2,
        });
        let mut memory = Vec::new();
        let handle = view(0xa8, ds, &mut memory);
        let before = counts();
        let a = allocator();
        let l = new_list(a);
        clear_dsv(l, handle, 3, 0.5, 7, &[]);
        barriers(l, &[transition(ds, COPY_DEST, DEPTH_WRITE)]);
        clear_dsv(l, handle, 1, 0.25, 99, &[[0, 0, 32, 64]]);
        barriers(l, &[transition(ds, COPY_DEST, DEPTH_WRITE)]);
        clear_dsv(l, handle, 2, 0.75, 9, &[[32, 0, 64, 16]]);
        close(l);
        run(&[l]);
        let depth = read_texture(
            b,
            ds,
            Read {
                aspect: vk::ImageAspectFlags::DEPTH,
                ..COLOR
            },
        );
        let stencil = read_texture(
            b,
            ds,
            Read {
                aspect: vk::ImageAspectFlags::STENCIL,
                bytes: 1,
                ..COLOR
            },
        );
        for (x, y) in [(0usize, 0usize), (31, 0), (31, 63), (0, 63), (16, 40)] {
            let at = (y * 64 + x) * 4;
            let d = f32::from_le_bytes(depth[at..at + 4].try_into().unwrap());
            assert_eq!(d, 0.25, "depth in the left half at ({x}, {y})");
        }
        for (x, y) in [(32usize, 0usize), (63, 63), (32, 63), (50, 20)] {
            let at = (y * 64 + x) * 4;
            let d = f32::from_le_bytes(depth[at..at + 4].try_into().unwrap());
            assert_eq!(d, 0.5, "depth in the right half at ({x}, {y})");
        }
        for (x, y) in [(32usize, 0usize), (63, 15), (40, 8)] {
            assert_eq!(
                stencil[y * 64 + x],
                9,
                "stencil in its rectangle at ({x}, {y})"
            );
        }
        for (x, y) in [(0usize, 0usize), (31, 0), (32, 16), (63, 16), (63, 63)] {
            assert_eq!(stencil[y * 64 + x], 7, "stencil outside it at ({x}, {y})");
        }
        let after = counts();
        assert_eq!(after.depth_clears - before.depth_clears, 3);
        assert_eq!(after.skipped, before.skipped, "nothing skipped");
        for o in [l, a, ds] {
            assert_eq!(release(o), 0);
        }
        vvl_clean();
    }

    // P6, vk-lead 12-02: ResolveSubresource of a 4x multisampled target (cleared red, then its
    // left half green) into a single-sample target of the same size and one of half the size
    // (the console clips the source to the destination). The resolved colours match; VVL clean.
    #[test]
    fn gpu_vk_resolve_of_a_four_sample_target_gives_its_colours() {
        if !in_vk("gpu_vk_resolve_of_a_four_sample_target_gives_its_colours") {
            return;
        }
        let b = backend();
        let target = |size, samples| {
            texture(Tex {
                format: 28,
                width: size,
                height: size,
                layers: 1,
                mips: 1,
                samples,
                flags: 1,
            })
        };
        let (ms, whole, half) = (target(64, 4), target(64, 1), target(32, 1));
        let mut memory = Vec::new();
        let handle = view(0xa0, ms, &mut memory);
        let before = counts();
        let a = allocator();
        let l = new_list(a);
        clear_rtv(l, handle, [1.0, 0.0, 0.0, 1.0], &[]);
        barriers(l, &[transition(ms, COPY_DEST, RENDER_TARGET)]);
        clear_rtv(l, handle, [0.0, 1.0, 0.0, 1.0], &[[0, 0, 32, 64]]);
        barriers(
            l,
            &[
                transition(ms, RENDER_TARGET, RESOLVE_SOURCE),
                transition(whole, 0, RESOLVE_DEST),
                transition(half, 0, RESOLVE_DEST),
            ],
        );
        let resolve = |dst, src| {
            slot::<extern "system" fn(This, This, u32, This, u32, u32)>(l, 0x98)(
                l, dst, 0, src, 0, 28,
            )
        };
        resolve(whole, ms);
        resolve(half, ms);
        close(l);
        run(&[l]);
        let image = read_texture(b, whole, COLOR);
        let (red, green) = (colour(255, 0, 0), colour(0, 255, 0));
        for (x, y) in [(0, 0), (31, 63), (16, 32)] {
            assert_eq!(
                texel(&image, 64, x, y),
                green,
                "the left half at ({x}, {y})"
            );
        }
        for (x, y) in [(32, 0), (63, 63), (48, 32)] {
            assert_eq!(texel(&image, 64, x, y), red, "the right half at ({x}, {y})");
        }
        let small = read_texture(
            b,
            half,
            Read {
                width: 32,
                height: 32,
                ..COLOR
            },
        );
        for (x, y) in [(0, 0), (31, 0), (31, 31), (0, 31)] {
            assert_eq!(
                texel(&small, 32, x, y),
                green,
                "the smaller destination is the source's corner at ({x}, {y})"
            );
        }
        let after = counts();
        assert_eq!(after.resolves - before.resolves, 2);
        assert_eq!(after.skipped, before.skipped, "nothing skipped");
        for o in [l, a, ms, whole, half] {
            assert_eq!(release(o), 0);
        }
        vvl_clean();
    }

    // P6, vk-lead 12-02: ResourceBarrier of each kind (a transition of a texture and of buffers,
    // aliasing, an unordered access barrier of nothing and of a buffer) and an enhanced barrier
    // group call, then a write-after-read sequence on one buffer: B is written, read into C,
    // then written again from D, each step ordered by the title's barrier. Synchronization
    // validation is on in this child: it is clean, and the bytes are those of the order.
    #[test]
    fn gpu_vk_barriers_of_each_kind_then_write_after_read() {
        if !in_vk_sync("gpu_vk_barriers_of_each_kind_then_write_after_read") {
            return;
        }
        // The title's newer layout (ID3D12Device11), which has the enhanced barrier call (0x490).
        let version = crate::device::CHECKED_VERSION;
        let level11 = crate::object::guid(
            0x5405c344,
            0xd457,
            0x444e,
            [0xb4, 0xdd, 0x23, 0x66, 0xe4, 0x5a, 0xee, 0x39],
        );
        let mut d: This = std::ptr::null();
        assert_eq!(
            crate::device::create(std::ptr::null(), &version, &level11, &mut d),
            S_OK
        );
        let base = title();
        let from_a: Vec<u32> = (0..0x100u32).map(|i| 0xa000_0000 | i).collect();
        let from_d: Vec<u32> = (0..0x100u32).map(|i| 0xd000_0000 | i).collect();
        let [a_at, b_at, c_at, d_at] =
            [0usize, 0x1000, 0x2000, 0x3000].map(|o| base + 0xc_0000 + o);
        put_words(a_at, &from_a);
        put_words(d_at, &from_d);
        let [ba, bb, bc, bd] = [a_at, b_at, c_at, d_at].map(|at| buffer_at(at, 0x400));
        let tex = texture(Tex {
            format: 28,
            width: 64,
            height: 64,
            layers: 1,
            mips: 1,
            samples: 1,
            flags: 1,
        });
        let before = counts();
        let a = allocator();
        let l = new_list(a);
        copy_buffer(l, bb, 0, ba, 0, 0x400);
        barriers(
            l,
            &[
                transition(bb, COPY_DEST, COPY_SOURCE),
                transition(tex, 0, RENDER_TARGET),
                B {
                    kind: 1,
                    flags: 0,
                    first: std::ptr::null(),
                    second: tex as u64,
                    last: 0,
                },
                B {
                    kind: 2,
                    flags: 0,
                    first: std::ptr::null(),
                    second: 0,
                    last: 0,
                },
                B {
                    kind: 2,
                    flags: 0,
                    first: bb,
                    second: 0,
                    last: 0,
                },
            ],
        );
        copy_buffer(l, bc, 0, bb, 0, 0x400);
        // Write after read: B is read by the copy above; the barrier orders the next write.
        barriers(l, &[transition(bb, COPY_SOURCE, COPY_DEST)]);
        copy_buffer(l, bb, 0, bd, 0, 0x400);
        slot::<extern "system" fn(This, u32, *const u8)>(l, 0x490)(l, 2, std::ptr::null());
        close(l);
        run(&[l]);
        assert_eq!(
            get_words(c_at, 0x100),
            from_a,
            "C holds what B held when it was read"
        );
        assert_eq!(
            get_words(b_at, 0x100),
            from_d,
            "B holds what was written after the read"
        );
        let after = counts();
        assert_eq!(after.coarse_barriers - before.coarse_barriers, 2);
        assert_eq!(
            after.buffer_barriers - before.buffer_barriers,
            2,
            "two calls named buffers"
        );
        assert_eq!(after.buffer_copies - before.buffer_copies, 3);
        assert!(after.barriers - before.barriers >= 6 + 2);
        assert_eq!(after.unknown_barriers, before.unknown_barriers);
        assert_eq!(after.skipped, before.skipped, "nothing skipped");
        for o in [l, a, ba, bb, bc, bd, tex] {
            assert_eq!(release(o), 0);
        }
        vvl_clean();
    }

    // WP-M18 (vk-mem, 12-02; spec victory-notes/vk/mem-M18-high-band.md): a buffer to texture
    // copy whose source is memory from the title heap (the region below 2^40, a class A slab),
    // the case run 1117 skipped ("no card home") when the source lay in the Rust heap. The
    // block is in the window, the card names it with no miss, the slab is imported once, the
    // texels match, VVL clean. Passed on the card 12-02 (0.34 s).
    // vk-lead 12-03 (run 1120: 971 R32G32B32A32_UINT -> BC3 copies refused a minute): texels of
    // an R32G32B32A32_UINT texture go into a BC3 texture's blocks (mip 0, mip 1 = one block, mip
    // 2 = one partial block) and back out into uncompressed textures; the 16-byte words come
    // back as they went, VVL clean.
    #[test]
    fn gpu_vk_bc_blocks_go_from_an_uncompressed_texture_and_back() {
        if !in_vk("gpu_vk_bc_blocks_go_from_an_uncompressed_texture_and_back") {
            return;
        }
        let base = title();
        let (up_at, rb_at) = (base + 0xa_0000, base + 0xb_0000);
        let word = |y: u32, x: u32, k: u32| 0xbc << 24 | y << 16 | x << 8 | k;
        for y in 0..2u32 {
            let row: Vec<u32> = (0..2u32)
                .flat_map(|x| (0..4).map(move |k| word(y, x, k)))
                .collect();
            put_words(up_at + y as usize * 256, &row);
        }
        let (up, rb) = (buffer_at(up_at, 0x1_0000), buffer_at(rb_at, 0x1_0000));
        let plain = |w, h| {
            texture(Tex {
                format: 3,
                width: w,
                height: h,
                layers: 1,
                mips: 1,
                samples: 1,
                flags: 0,
            })
        };
        let src = plain(2, 2);
        let bc = texture(Tex {
            format: 77,
            width: 8,
            height: 8,
            layers: 1,
            mips: 3,
            samples: 1,
            flags: 0,
        });
        let (back0, back1, back2) = (plain(2, 2), plain(1, 1), plain(1, 1));
        let before = counts();
        let a = allocator();
        let l = new_list(a);
        copy_texture(l, &sub(src, 0), &placed(up, 0, 3, 2, 2, 256), None);
        barriers(l, &[transition(src, COPY_DEST, COPY_SOURCE)]);
        copy_texture(l, &sub(bc, 0), &sub(src, 0), None);
        copy_texture(l, &sub(bc, 1), &sub(src, 0), Some([1, 0, 0, 2, 1, 1]));
        copy_texture(l, &sub(bc, 2), &sub(src, 0), Some([0, 1, 0, 1, 2, 1]));
        barriers(l, &[transition(bc, COPY_DEST, COPY_SOURCE)]);
        copy_texture(l, &sub(back0, 0), &sub(bc, 0), None);
        copy_texture(l, &sub(back1, 0), &sub(bc, 1), None);
        copy_texture(l, &sub(back2, 0), &sub(bc, 2), None);
        barriers(
            l,
            &[
                transition(back0, COPY_DEST, COPY_SOURCE),
                transition(back1, COPY_DEST, COPY_SOURCE),
                transition(back2, COPY_DEST, COPY_SOURCE),
            ],
        );
        copy_texture(l, &placed(rb, 0, 3, 2, 2, 256), &sub(back0, 0), None);
        copy_texture(l, &placed(rb, 0x1000, 3, 1, 1, 256), &sub(back1, 0), None);
        copy_texture(l, &placed(rb, 0x2000, 3, 1, 1, 256), &sub(back2, 0), None);
        close(l);
        run(&[l]);
        let got = counts();
        assert_eq!(got.skipped, before.skipped, "nothing refused");
        for y in 0..2u32 {
            let want: Vec<u32> = (0..2u32)
                .flat_map(|x| (0..4).map(move |k| word(y, x, k)))
                .collect();
            assert_eq!(
                get_words(rb_at + y as usize * 256, 8),
                want,
                "row {y} back from mip 0"
            );
        }
        let texel = |y, x| (0..4).map(|k| word(y, x, k)).collect::<Vec<u32>>();
        assert_eq!(get_words(rb_at + 0x1000, 4), texel(0, 1), "back from mip 1");
        assert_eq!(
            get_words(rb_at + 0x2000, 4),
            texel(1, 0),
            "back from mip 2 (partial)"
        );
        for o in [l, a, up, rb, src, bc, back0, back1, back2] {
            assert_eq!(release(o), 0);
        }
        vvl_clean();
    }

    #[test]
    fn gpu_vk_buffer_to_texture_copy_from_heap_memory() {
        const NAME: &str = "vklist::copies::tests::gpu_vk_buffer_to_texture_copy_from_heap_memory";
        if crate::backend::selected() != crate::backend::Backend::Vk {
            crate::test_child::run_in_child(
                "vkcopies-heap",
                &[NAME, "--exact"],
                &[("VICTORY_BACKEND", "vk"), ("VICTORY_VK_VVL", "1")],
                &format!("{NAME}: the backend is chosen once per process"),
            );
            return;
        }
        let b = backend();
        let block = crate::vk_heap::alloc(0x1_0000, 0x1_0000, crate::vk_heap::Purpose::Buffer)
            .expect("memory from the title heap");
        assert!(
            block.at >= 1 << 37 && block.at + 0x1_0000 <= 1 << 40,
            "the block is below 2^40 and above the pool window: {:#x}",
            block.at
        );
        let up_at = block.at as usize;
        let word = |y: u32, x: u32| 0xc0 << 24 | y << 8 | x;
        for y in 0..16 {
            let row: Vec<u32> = (0..16).map(|x| word(y, x)).collect();
            put_words(up_at + y as usize * 256, &row);
        }
        let up = buffer_at(up_at, 0x1_0000);
        let tex = texture(Tex {
            format: 28,
            width: 16,
            height: 16,
            layers: 1,
            mips: 1,
            samples: 1,
            flags: 0,
        });
        let missed = b.resolver.stats().missed();
        let before = counts();
        let a = allocator();
        let l = new_list(a);
        copy_texture(l, &sub(tex, 0), &placed(up, 0, 28, 16, 16, 256), None);
        close(l);
        run(&[l]);
        let got = read_texture(
            b,
            tex,
            Read {
                width: 16,
                height: 16,
                ..COLOR
            },
        );
        for (y, x) in [(0u32, 0u32), (5, 9), (15, 15)] {
            let at = (y as usize * 16 + x as usize) * 4;
            assert_eq!(
                got[at..at + 4],
                word(y, x).to_le_bytes(),
                "texel ({x}, {y})"
            );
        }
        let after = counts();
        assert_eq!(after.uploads - before.uploads, 1);
        assert_eq!(after.skipped, before.skipped, "nothing skipped");
        assert_eq!(
            b.resolver.stats().missed(),
            missed,
            "the card named the heap's memory without a miss"
        );
        for o in [l, a, up, tex] {
            assert_eq!(release(o), 0);
        }
        assert!(crate::vk_heap::free(block.at));
        vvl_clean();
    }

    // ---- vk texback (`crate::vk_texback`) ------------------------------------------------

    /// Runs the texback card test in a child of its own: the vk backend, the water's 256x256
    /// `R32_FLOAT` kind copied back, and no background sweep of the write watch (the test reads
    /// it itself).
    fn in_vk_texback(name: &str) -> bool {
        if crate::backend::selected() == crate::backend::Backend::Vk
            && std::env::var("VICTORY_TEXTURE_BACK").is_ok_and(|v| v == "256x256f41")
        {
            return true;
        }
        // Validation where its layer is found (`VK_ADD_LAYER_PATH`, BRINGUP.md): without it,
        // `VICTORY_VK_VVL=1` makes no backend.
        let vvl = if std::env::var_os("VK_ADD_LAYER_PATH").is_some() {
            "1"
        } else {
            "0"
        };
        crate::test_child::run_in_child(
            "vktexback",
            &["vklist::copies::tests::gpu_vk_texback_"],
            &[
                ("VICTORY_BACKEND", "vk"),
                ("VICTORY_VK_VVL", vvl),
                ("VICTORY_TEXTURE_BACK", "256x256f41"),
                ("VICTORY_VK_HARVEST_COLD_MS", "0"),
            ],
            &format!("{name}: the backend and the kinds are chosen once per process"),
        );
        false
    }

    /// Texture `tex`'s title memory, detiled (mip 0, slice 0, 4 bytes a texel).
    fn title_texels(tex: This, width: usize, height: usize) -> Vec<u32> {
        let (layout, at, size) = crate::resource::title_texture(tex).expect("a title layout");
        // SAFETY: the texture's title memory, `size` bytes, alive while `tex` is.
        let tiled = unsafe { std::slice::from_raw_parts(at as *const u8, size) };
        let mut linear = vec![0u8; width * height * 4];
        layout
            .detile(tiled, 0, 0, &mut linear, width * 4, width * height * 4)
            .expect("detiles");
        linear
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// Mission 1's ocean maps under vk: a list that writes a 256x256 `R32_FLOAT` render target
    /// and UAV texture (here by a copy) reads it back at its close, and once the list has run
    /// the texels are in the texture's class A title memory, in the title's layout. The
    /// landing's own write-watch bits are dropped (no re-upload loop: the next sweep finds
    /// nothing). The same list executed again lands again (over bytes the title changed). A
    /// list executed after the title released the texture lands nothing (its ticket is gone).
    /// A list never executed gives its ring space back at its release. No readback leaks.
    /// VVL clean.
    #[test]
    fn gpu_vk_texback_a_written_ocean_map_lands_in_title_memory() {
        if !in_vk_texback("gpu_vk_texback_a_written_ocean_map_lands_in_title_memory") {
            return;
        }
        let _b = backend();
        let base = title();
        let (w, h) = (256usize, 256usize);
        let up_at = base + 0x20_0000;
        let word = |y: usize, x: usize| 0x4000_0000u32 | (y as u32) << 8 | x as u32;
        for y in 0..h {
            let row: Vec<u32> = (0..w).map(|x| word(y, x)).collect();
            put_words(up_at + y * w * 4, &row);
        }
        let want: Vec<u32> = (0..h)
            .flat_map(|y| (0..w).map(move |x| word(y, x)))
            .collect();
        let up = buffer_at(up_at, (w * h * 4) as u64);
        let ocean = Tex {
            format: 41,
            width: w as u32,
            height: h as u32,
            layers: 1,
            mips: 1,
            samples: 1,
            flags: 1 | 4,
        };
        // What validation said while the backend was made is not this test's (on c683d7788 too,
        // the first card test of a VVL process meets 9 `vkGetDescriptorEXT` storage-buffer
        // address errors from the backend's creation): from here on, nothing may be said.
        let _ = victory_vk::device::take_messages();
        // The map over the title's write-watched class A memory (as Mission 1's are), and one
        // committed (memory the write watch does not cover here).
        let tex = texture_placed_at(base + 0x40_0000, ocean, 1);
        let other = texture_laid(ocean, 1);
        for t in [tex, other] {
            assert!(
                title_texels(t, w, h).iter().all(|&v| v == 0),
                "a fresh texture's title memory is zero"
            );
        }
        let leaked = victory_vk::tex::leaked_readbacks();
        let before = crate::vk_texback::totals();
        let a = allocator();
        let l = new_list(a);
        for t in [tex, other] {
            copy_texture(
                l,
                &sub(t, 0),
                &placed(up, 0, 41, w as u32, h as u32, (w * 4) as u32),
                None,
            );
        }
        close(l);
        let vk_of = |t: This| {
            crate::vk_tex::global()
                .lookup(&TexKey::Resource(t as usize))
                .expect("made by the copy")
        };
        let (vt, vo) = (vk_of(tex), vk_of(other));
        assert!(vt.texback() && vo.texback(), "texback textures");
        for v in [&vt, &vo] {
            eprintln!(
                "texback test: a map's source class is {}",
                v.source_class().name()
            );
        }
        assert!(
            vt.source_class().watched().is_some(),
            "the placed map is in write-watched title memory"
        );
        assert_eq!(
            crate::vk_texback::totals().textures - before.textures,
            2,
            "two readbacks recorded at the close"
        );

        // Run 1: the texels land in title memory.
        run(&[l]);
        assert!(
            within(Duration::from_secs(5), || crate::vk_texback::totals()
                .landed
                >= before.landed + 2),
            "landed after the list ran"
        );
        for t in [tex, other] {
            assert_eq!(
                title_texels(t, w, h),
                want,
                "the title's layout holds the texels"
            );
        }
        // Class A: the landing's watch bits were dropped under the pass lock, so the harvest
        // marks nothing (no re-upload of the landed bytes over the card's).
        assert!(
            crate::vk_texback::totals().own_pages > before.own_pages,
            "the landing's own pages were dropped"
        );
        assert_eq!(
            crate::vk_heap::global().sweep_cold(),
            0,
            "no page of the landing is left for the harvest"
        );
        assert!(!vt.back_exempt(), "class A needs no exemption");
        if vo.source_class().watched().is_none() {
            assert!(vo.back_exempt(), "elsewhere: exempt from dirty re-uploads");
        }

        // Run 2: the title scribbles over the map; the list runs again and lands again.
        let (_, at, size) = crate::resource::title_texture(tex).expect("a title layout");
        // SAFETY: the texture's title memory.
        unsafe { std::ptr::write_bytes(at as *mut u8, 0x5a, size) };
        let landed = crate::vk_texback::totals().landed;
        run(&[l]);
        assert!(
            within(Duration::from_secs(5), || crate::vk_texback::totals()
                .landed
                >= landed + 2),
            "landed after the second run"
        );
        assert_eq!(title_texels(tex, w, h), want, "landed again");

        // A list executed after the title released the texture: nothing lands.
        let l2 = new_list(a);
        copy_texture(
            l2,
            &sub(tex, 0),
            &placed(up, 0, 41, w as u32, h as u32, (w * 4) as u32),
            None,
        );
        close(l2);
        drop((vt, vo));
        assert_eq!(release(tex), 0);
        let stale = crate::vk_texback::totals();
        run(&[l2]);
        assert!(
            within(Duration::from_secs(5), || {
                let n = crate::vk_texback::totals();
                n.stale + n.released > stale.stale + stale.released
            }),
            "the released texture's landing is skipped"
        );
        assert_eq!(
            crate::vk_texback::totals().landed,
            stale.landed,
            "nothing landed"
        );

        // A list closed with a readback and never executed: cancelled at its release.
        let tex2 = texture_laid(ocean, 1);
        let l3 = new_list(a);
        copy_texture(
            l3,
            &sub(tex2, 0),
            &placed(up, 0, 41, w as u32, h as u32, (w * 4) as u32),
            None,
        );
        close(l3);
        assert!(crate::vk_texback::totals().held > 0, "ring space held");
        for o in [l, l2, l3, a] {
            assert_eq!(release(o), 0);
        }
        assert!(
            within(Duration::from_secs(5), || crate::vk_texback::totals().held
                == 0),
            "every readback ended: {:?}",
            crate::vk_texback::totals()
        );
        assert_eq!(
            victory_vk::tex::leaked_readbacks(),
            leaked,
            "no readback leaked"
        );
        assert_eq!(
            crate::vk_texback::totals().failed,
            before.failed,
            "no landing failed"
        );
        for o in [up, tex2, other] {
            assert_eq!(release(o), 0);
        }
        vvl_clean();
    }
}
