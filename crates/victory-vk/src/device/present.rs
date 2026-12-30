//! vk_device::present: the swapchain on the title's window (Win32 surface
//! from [`crate::platform`]; Linux has none, so presenting is
//! Windows-only and its tests are Windows-only).
//!
//! The title's flip (victory-gpu's `queue::present`) becomes: acquire,
//! copy/blit the title's back buffer into the swapchain image (format and
//! scale as the D3D12 path does), present. Frame pacing stays the title's
//! (2 frames in flight).
//!
//! **Pacing is not here** (re-review 2 E2f): the two frames in flight (R13,
//! L24: wait for frame N−2's epoch before returning) and the bench's
//! `presented()` hook live in `Backend::present` (vk-lead), which knows the
//! timelines and calls into victory-gpu. This module is the swapchain only:
//! acquire, present, resize.
//!
//! Package: WP-17 (vk-lead's `device.rs` has `VK_KHR_swapchain` and the
//! surface extensions since 12-02; Windows-only tests; flip_tests on Vulkan
//! come with integration).

use ash::khr::{surface, swapchain};
use ash::vk;

use crate::device::Device;
use crate::error::{Error, Result};
use crate::platform::{self, Window};

pub(crate) mod next;

/// Frames in flight (R13): one `acquired` semaphore each.
const FRAMES: usize = 2;

/// How finished flips reach the display: the one choice behind the
/// launcher's and the in-game menu's Present Mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    /// Every flip in order, each on a refresh of the display: vertical sync.
    Fifo,
    /// The newest finished flip on each refresh, older ones dropped.
    Mailbox,
    /// At once, tearing: what D3D12's `Present(0, 0)` does, and the default.
    #[default]
    Immediate,
}

impl Mode {
    pub const ALL: [Mode; 3] = [Mode::Fifo, Mode::Mailbox, Mode::Immediate];

    /// `VICTORY_VK_PRESENT_MODE=fifo|mailbox|immediate`; the older
    /// `VICTORY_VSYNC=1` is another name for `fifo` and wins over it.
    pub fn from_env() -> Mode {
        let var = |k: &str| std::env::var(k).ok();
        Mode::of(
            var("VICTORY_VSYNC").as_deref(),
            var("VICTORY_VK_PRESENT_MODE").as_deref(),
        )
    }

    fn of(vsync: Option<&str>, mode: Option<&str>) -> Mode {
        let is = |v: &str, words: &[&str]| words.iter().any(|w| v.trim().eq_ignore_ascii_case(w));
        if vsync.is_some_and(|v| is(v, &["1", "true", "on", "yes"])) {
            return Mode::Fifo;
        }
        Mode::ALL
            .into_iter()
            .find(|m| mode.is_some_and(|v| is(v, &[m.name()])))
            .unwrap_or_default()
    }

    /// Its value in `VICTORY_VK_PRESENT_MODE` and in the launcher's file.
    pub fn name(self) -> &'static str {
        match self {
            Mode::Fifo => "fifo",
            Mode::Mailbox => "mailbox",
            Mode::Immediate => "immediate",
        }
    }

    /// What the surface gives for it: itself, else the nearest it has
    /// (`FIFO` is always there).
    fn pick(self, modes: &[vk::PresentModeKHR]) -> vk::PresentModeKHR {
        use vk::PresentModeKHR as P;
        let order: &[P] = match self {
            Mode::Fifo => &[],
            Mode::Mailbox => &[P::MAILBOX],
            Mode::Immediate => &[P::IMMEDIATE, P::MAILBOX],
        };
        order
            .iter()
            .copied()
            .find(|m| modes.contains(m))
            .unwrap_or(P::FIFO)
    }
}

/// A host-visible RGBA8 staging buffer copied into a persistent menu `vk::Image`
/// (`GENERAL` layout) right before [`PresentOp::menu`] composites it onto the
/// swapchain image. Only present on frames where the menu redrew.
#[derive(Clone, Copy, Debug)]
pub struct MenuUpload {
    pub buffer: vk::Buffer,
    pub image: vk::Image,
    pub extent: vk::Extent2D,
    /// True on the very first upload to this image (`UNDEFINED` -> `TRANSFER_DST`).
    pub first_use: bool,
}

/// One flip as the submitter runs it (`Submitter::present`): blit `src`
/// (the title's back buffer, `GENERAL`) into swapchain image `index`
/// (`dst`) once `acquired` signals, signal `done`, then present `index`
/// waiting on `done`.
#[derive(Clone, Copy, Debug)]
pub struct PresentOp {
    pub src: vk::Image,
    pub src_extent: vk::Extent2D,
    pub dst: vk::Image,
    pub dst_extent: vk::Extent2D,
    /// `LINEAR` when the sizes differ and the source format filters
    /// linearly; else `NEAREST`.
    pub filter: vk::Filter,
    /// Where the picture goes in the swapchain image, `[x0, y0, x1, y1]`,
    /// when it keeps its shape inside an image of another one (black bars
    /// round it, [`fit_rect`]); `None`: the whole image, as always.
    pub fit: Option<[i32; 4]>,
    pub swapchain: vk::SwapchainKHR,
    pub index: u32,
    pub acquired: vk::Semaphore,
    pub done: vk::Semaphore,
    /// The interface plane laid over the picture after the blit, before
    /// the in-game menu and stats overlay (a two-plane `PresentX`,
    /// `super::composite`), if any.
    pub ui: Option<super::composite::CompositeDraw>,
    /// Dirty upload into the persistent in-game menu image before [`menu`].
    pub menu_upload: Option<MenuUpload>,
    /// Our alpha-blended in-game menu laid over the picture after [`ui`].
    pub menu: Option<super::composite::CompositeDraw>,
    /// A box copied onto the swapchain image after the blit (the stats
    /// overlay), if any.
    pub overlay: Option<OverlayCopy>,
    /// The magenta watch's dispatch over `src`, recorded before the blit
    /// (`VICTORY_VK_MAGENTA_WATCH=1`), if any.
    pub watch: Option<crate::magenta::WatchDispatch>,
    /// The graphics timeline value the flip's blit signals: set by the
    /// submitter when it releases the flip (0 before), for the present
    /// gate (`VICTORY_VK_PRESENT_GATE`).
    pub value: u64,
    /// Wave B: the scene plane's `DXGI_COLOR_SPACE_TYPE` as the title
    /// passed it (`crate::hdr::COLOR_SPACE_HDR10`: a PQ scene, blitted bit
    /// for bit onto an HDR10 swapchain).
    pub color_space: u32,
    /// DLSS Frame Generation (`crate::fg`): how this present is paced
    /// (CPU spacing or present metering); `None` for every other flip.
    pub pace: Option<crate::fg::Pace>,
    /// When the title's flip call began ([`crate::pace::clock_ns`]).
    pub flip_ns: u64,
    /// Held on the present thread for its turn ([`crate::present_pace`]).
    pub paced: bool,
}

/// Shapes (width / height) this close are the same shape: 16:9 sold as such
/// (1366x768, a desktop scaled by 175% to 2194x1234) takes no bars.
const SAME_SHAPE: f64 = 0.005;

/// Where a picture of `src` goes in an image of `dst` so that it keeps its
/// shape: centred, as large as fits, `[x0, y0, x1, y1]` (even offsets). `None`
/// when the two shapes are the same ([`SAME_SHAPE`]) or either size is empty:
/// the picture then fills the image, as it always did.
pub fn fit_rect(src: vk::Extent2D, dst: vk::Extent2D) -> Option<[i32; 4]> {
    if src.width == 0 || src.height == 0 || dst.width == 0 || dst.height == 0 {
        return None;
    }
    // Cross-multiplied, so no float: src.w / src.h against dst.w / dst.h.
    let a = u64::from(src.width) * u64::from(dst.height);
    let b = u64::from(dst.width) * u64::from(src.height);
    if (a as f64 / b as f64 - 1.0).abs() <= SAME_SHAPE {
        return None;
    }
    let (w, h) = if a > b {
        // Wider than the image: the full width, bars above and below.
        (
            u64::from(dst.width),
            (u64::from(dst.width) * u64::from(src.height) + u64::from(src.width) / 2)
                / u64::from(src.width),
        )
    } else {
        (
            (u64::from(dst.height) * u64::from(src.width) + u64::from(src.height) / 2)
                / u64::from(src.height),
            u64::from(dst.height),
        )
    };
    let (w, h) = (
        w.clamp(1, u64::from(dst.width)),
        h.clamp(1, u64::from(dst.height)),
    );
    let x = ((u64::from(dst.width) - w) / 2) & !1;
    let y = ((u64::from(dst.height) - h) / 2) & !1;
    Some([x as i32, y as i32, (x + w) as i32, (y + h) as i32])
}

/// Whether a flip keeps its picture's shape with black bars
/// (`VICTORY_FIT_BARS`, on; `0`: the picture is stretched to the window).
pub fn bars_wanted() -> bool {
    static ASKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| bars_asked(std::env::var("VICTORY_FIT_BARS").ok().as_deref()))
}

fn bars_asked(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

/// The rectangle of an image of `dst` that a picture of `src` fills: inside
/// black bars where the shapes differ ([`fit_rect`]; `bars`: [`bars_wanted`]),
/// else all of it. The planes laid over the picture go by the same one.
pub fn picture_rect(fit: Option<[i32; 4]>, dst: vk::Extent2D) -> [i32; 4] {
    fit.unwrap_or([0, 0, dst.width as i32, dst.height as i32])
}

/// A box of B8G8R8A8 texels copied onto the swapchain image after the
/// blit: from `buffer` at `offset`, `pitch` bytes a row, into the image's
/// rectangle at (`x`, `y`) of `width` by `height`. The buffer must be
/// host-visible and hold the box until the flip has run (its holder is kept
/// by `Backend::present`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OverlayCopy {
    pub buffer: vk::Buffer,
    pub offset: u64,
    /// Bytes a row of the box takes in the buffer: a multiple of 4.
    pub pitch: u32,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    /// The box's cut corners: pixels left out at each end of its first
    /// rows (and, mirrored, its last), see [`overlay_bands`]. All 0: a plain
    /// rectangle.
    pub inset: [u8; CORNER_ROWS],
}

/// Rows at each end of an overlay box whose ends may be cut ([`OverlayCopy::inset`]).
pub const CORNER_ROWS: usize = 8;

/// Most bands [`overlay_bands`] gives: every corner row alone, top and
/// bottom, and the middle.
pub const MAX_BANDS: usize = 2 * CORNER_ROWS + 1;

/// A run of rows of an overlay box that is copied as one rectangle: from row
/// `row`, `rows` of them, with `inset` pixels left out at each end.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Band {
    pub row: u32,
    pub rows: u32,
    pub inset: u32,
}

/// The rectangles an overlay box of `width` by `height` is copied in so that
/// its corners are cut as `inset` says (`inset[i]` pixels off each end of row
/// `i` and of row `height - 1 - i`; rows past the last non-zero entry are
/// whole). Runs of rows with the same inset are one band. Returns the bands
/// and how many there are; they are in row order, never overlap, and cover
/// every row. A box too narrow for its insets, or too short to have both
/// ends, is copied whole.
pub fn overlay_bands(
    width: u32,
    height: u32,
    inset: &[u8; CORNER_ROWS],
) -> ([Band; MAX_BANDS], usize) {
    let mut bands = [Band::default(); MAX_BANDS];
    let whole = |bands: &mut [Band; MAX_BANDS]| {
        bands[0] = Band {
            row: 0,
            rows: height,
            inset: 0,
        };
        (*bands, 1)
    };
    // Rows with a cut at the top: leading non-zero entries, on a box at
    // least twice that tall, and no inset wider than half the box.
    let cut = inset.iter().take_while(|&&i| i > 0).count() as u32;
    if cut == 0
        || height < 2 * cut + 1
        || inset[..cut as usize]
            .iter()
            .any(|&i| 2 * u32::from(i) >= width)
    {
        return whole(&mut bands);
    }
    let mut n = 0;
    let mut push = |bands: &mut [Band; MAX_BANDS], row: u32, rows: u32, inset: u32| {
        // Merge with the band before it when the inset is the same.
        if n > 0 {
            let last: &mut Band = &mut bands[n - 1];
            if last.inset == inset {
                last.rows += rows;
                return;
            }
        }
        bands[n] = Band { row, rows, inset };
        n += 1;
    };
    for i in 0..cut {
        push(&mut bands, i, 1, u32::from(inset[i as usize]));
    }
    push(&mut bands, cut, height - 2 * cut, 0);
    for i in (0..cut).rev() {
        push(&mut bands, height - 1 - i, 1, u32::from(inset[i as usize]));
    }
    (bands, n)
}

/// What [`Swapchain::acquire_within`] got.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Acquired {
    /// The image index and the semaphore that signals when it is ready.
    Image(u32, vk::Semaphore),
    /// The swapchain no longer matches the surface: re-make it
    /// ([`Swapchain::remake_idle`]) and acquire again.
    OutOfDate,
    /// No image within the timeout (nothing was signalled).
    Timeout,
}

/// The stage the flip's acquire wait blocks, and its barriers start from:
/// the blit only, so later title work on the queue never waits for the
/// presentation engine. (12-02: a WRITE_AFTER_PRESENT from sync validation
/// with `write_barriers = 0` was the layer not processing the flips' blits
/// once a sparse bind had run in the process, at any stage; the flip test
/// alone is clean.)
pub const FLIP_STAGE: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::BLIT;

/// Records the flip's blit of `op` into `cb`: the source's earlier writes
/// (any stage) made visible to the blit, the swapchain image to
/// `TRANSFER_DST`, the blit (format conversion and scaling by the card),
/// the image to `PRESENT_SRC`, and the source's later writers held behind
/// the blit's reads. With an interface plane (`op.ui`, a two-plane
/// present), it is drawn over the picture after the blit (the image in
/// `COLOR_ATTACHMENT_OPTIMAL` for it; the plane's earlier writes made
/// visible to its sampling, its later writers held behind it). With an
/// overlay (`op.overlay`), its box is copied onto the image after those,
/// behind the host's writes to its buffer. A one-plane flip records exactly
/// what it always did.
pub fn record_flip(d: &ash::Device, cb: vk::CommandBuffer, op: &PresentOp) {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let range = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1);
    let (ui_stage, ui_read) = if op.ui.is_some() {
        (S::FRAGMENT_SHADER, A::SHADER_SAMPLED_READ)
    } else {
        (S::NONE, A::NONE)
    };
    let before = [vk::MemoryBarrier2::default()
        .src_stage_mask(S::ALL_COMMANDS)
        .src_access_mask(A::MEMORY_WRITE)
        .dst_stage_mask(FLIP_STAGE | ui_stage)
        .dst_access_mask(A::TRANSFER_READ | ui_read)];
    // With bars the whole image is cleared first (a stage of its own).
    let to_dst = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(FLIP_STAGE)
        .src_access_mask(A::NONE)
        .dst_stage_mask(if op.fit.is_some() {
            FLIP_STAGE | S::CLEAR
        } else {
            FLIP_STAGE
        })
        .dst_access_mask(A::TRANSFER_WRITE)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .image(op.dst)
        .subresource_range(range)];
    // The image's last writer as the flip goes on: the blit, then the
    // interface plane's draw (colour stage, `COLOR_ATTACHMENT_OPTIMAL`),
    // then the overlay's copy (COPY, which BLIT does not cover).
    let blitted = (
        FLIP_STAGE,
        A::TRANSFER_WRITE,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
    );
    let drawn = (
        S::COLOR_ATTACHMENT_OUTPUT,
        A::COLOR_ATTACHMENT_WRITE,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
    );
    let copied = (
        S::COPY,
        A::TRANSFER_WRITE,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
    );
    let before_overlay = if op.ui.is_some() || op.menu.is_some() {
        drawn
    } else {
        blitted
    };
    let last = if op.overlay.is_some() {
        copied
    } else {
        before_overlay
    };
    // The interface plane (or menu when `ui` is absent): the blit's writes
    // made visible to the blend's reads and writes, the image to
    // `COLOR_ATTACHMENT_OPTIMAL`.
    let to_draw = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(blitted.0)
        .src_access_mask(blitted.1)
        .dst_stage_mask(S::COLOR_ATTACHMENT_OUTPUT)
        .dst_access_mask(A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE)
        .old_layout(blitted.2)
        .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
        .image(op.dst)
        .subresource_range(range)];
    let ui_to_menu = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(S::COLOR_ATTACHMENT_OUTPUT)
        .src_access_mask(A::COLOR_ATTACHMENT_WRITE)
        .dst_stage_mask(S::COLOR_ATTACHMENT_OUTPUT)
        .dst_access_mask(A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE)
        .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
        .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
        .image(op.dst)
        .subresource_range(range)];
    let to_present = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(last.0)
        .src_access_mask(last.1)
        .dst_stage_mask(S::NONE)
        .dst_access_mask(A::NONE)
        .old_layout(last.2)
        .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
        .image(op.dst)
        .subresource_range(range)];
    // With the magenta watch, the source's later writers also wait for its
    // compute read; with an interface plane, its later writers wait for
    // its sampling.
    let reads = if op.watch.is_some() {
        FLIP_STAGE | S::COMPUTE_SHADER | ui_stage
    } else {
        FLIP_STAGE | ui_stage
    };
    let after = [vk::MemoryBarrier2::default()
        .src_stage_mask(reads)
        .src_access_mask(A::NONE)
        .dst_stage_mask(S::ALL_COMMANDS)
        .dst_access_mask(A::NONE)];
    let corner = |e: vk::Extent2D| {
        [
            vk::Offset3D::default(),
            vk::Offset3D {
                x: e.width as i32,
                y: e.height as i32,
                z: 1,
            },
        ]
    };
    let layers = vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .layer_count(1);
    // The picture's place in the image: all of it, or inside black bars.
    let dst_offsets = match op.fit {
        Some([x0, y0, x1, y1]) => [
            vk::Offset3D { x: x0, y: y0, z: 0 },
            vk::Offset3D { x: x1, y: y1, z: 1 },
        ],
        None => corner(op.dst_extent),
    };
    let region = [vk::ImageBlit2::default()
        .src_subresource(layers)
        .src_offsets(corner(op.src_extent))
        .dst_subresource(layers)
        .dst_offsets(dst_offsets)];
    // The bars: the image cleared to black, made visible to the blit.
    let bars = op.fit.map(|_| {
        let black = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(S::CLEAR)
            .src_access_mask(A::TRANSFER_WRITE)
            .dst_stage_mask(FLIP_STAGE)
            .dst_access_mask(A::TRANSFER_WRITE)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .image(op.dst)
            .subresource_range(range)];
        (
            vk::ClearColorValue {
                float32: [0.0, 0.0, 0.0, 1.0],
            },
            black,
        )
    });
    let blit = vk::BlitImageInfo2::default()
        .src_image(op.src)
        .src_image_layout(vk::ImageLayout::GENERAL)
        .dst_image(op.dst)
        .dst_image_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .regions(&region)
        .filter(op.filter);
    // The overlay (if any): the blit's (or the interface plane's) writes to
    // the image made visible to the copy, and the host's writes to the box's
    // buffer made visible to the copy's reads.
    let overlay = op.overlay.map(|ov| {
        let to_copy = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(before_overlay.0)
            .src_access_mask(before_overlay.1)
            .dst_stage_mask(S::COPY)
            .dst_access_mask(A::TRANSFER_WRITE)
            .old_layout(before_overlay.2)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .image(op.dst)
            .subresource_range(range)];
        let box_in = [vk::BufferMemoryBarrier2::default()
            .src_stage_mask(S::HOST)
            .src_access_mask(A::HOST_WRITE)
            .dst_stage_mask(S::COPY)
            .dst_access_mask(A::TRANSFER_READ)
            .buffer(ov.buffer)
            .offset(0)
            .size(vk::WHOLE_SIZE)];
        // One copy region per band: a box with cut corners is a few
        // rectangles (the middle and a strip per corner row run).
        let (bands, n) = overlay_bands(ov.width, ov.height, &ov.inset);
        let mut region = [vk::BufferImageCopy2::default(); MAX_BANDS];
        for (r, b) in region.iter_mut().zip(&bands[..n]) {
            *r = vk::BufferImageCopy2::default()
                .buffer_offset(
                    ov.offset + u64::from(b.row) * u64::from(ov.pitch) + u64::from(b.inset) * 4,
                )
                // Texels a row (4 bytes each); 0 would mean tight, which the
                // box's pitch is not.
                .buffer_row_length(ov.pitch / 4)
                .buffer_image_height(0)
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )
                .image_offset(vk::Offset3D {
                    x: (ov.x + b.inset) as i32,
                    y: (ov.y + b.row) as i32,
                    z: 0,
                })
                .image_extent(vk::Extent3D {
                    width: ov.width - 2 * b.inset,
                    height: b.rows,
                    depth: 1,
                });
        }
        (ov.buffer, to_copy, box_in, region, n)
    });
    // The magenta watch reads the source (in `GENERAL`) before the blit.
    if let Some(w) = op.watch.as_ref() {
        crate::magenta::record(d, cb, w);
    }
    // SAFETY: `cb` is recording; the images are live until the flip's value
    // passes (the caller keeps the source; the swapchain outlives its
    // presents, `Backend::present`), the overlay's buffer is kept by the
    // same holder, and the arrays outlive the calls.
    unsafe {
        d.cmd_pipeline_barrier2(
            cb,
            &vk::DependencyInfo::default()
                .memory_barriers(&before)
                .image_memory_barriers(&to_dst),
        );
        if let Some((black, wait)) = bars.as_ref() {
            d.cmd_clear_color_image(
                cb,
                op.dst,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                black,
                &[range],
            );
            d.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default().image_memory_barriers(wait),
            );
        }
        d.cmd_blit_image2(cb, &blit);
        if let Some(ui) = op.ui.as_ref() {
            d.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default().image_memory_barriers(&to_draw),
            );
            super::composite::record(d, cb, ui);
        }
        if let Some(up) = op.menu_upload.as_ref() {
            let buf_in = [vk::BufferMemoryBarrier2::default()
                .src_stage_mask(S::HOST)
                .src_access_mask(A::HOST_WRITE)
                .dst_stage_mask(S::COPY)
                .dst_access_mask(A::TRANSFER_READ)
                .buffer(up.buffer)
                .offset(0)
                .size(vk::WHOLE_SIZE)];
            let img_to_dst = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(if up.first_use {
                    S::NONE
                } else {
                    S::FRAGMENT_SHADER
                })
                .src_access_mask(A::NONE)
                .dst_stage_mask(S::COPY)
                .dst_access_mask(A::TRANSFER_WRITE)
                .old_layout(if up.first_use {
                    vk::ImageLayout::UNDEFINED
                } else {
                    vk::ImageLayout::GENERAL
                })
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .image(up.image)
                .subresource_range(range)];
            d.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default()
                    .buffer_memory_barriers(&buf_in)
                    .image_memory_barriers(&img_to_dst),
            );
            let copy_region = [vk::BufferImageCopy2::default()
                .buffer_offset(0)
                .buffer_row_length(0)
                .buffer_image_height(0)
                .image_subresource(layers)
                .image_offset(vk::Offset3D::default())
                .image_extent(vk::Extent3D {
                    width: up.extent.width,
                    height: up.extent.height,
                    depth: 1,
                })];
            let copy_info = vk::CopyBufferToImageInfo2::default()
                .src_buffer(up.buffer)
                .dst_image(up.image)
                .dst_image_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .regions(&copy_region);
            d.cmd_copy_buffer_to_image2(cb, &copy_info);
            let img_to_gen = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(S::COPY)
                .src_access_mask(A::TRANSFER_WRITE)
                .dst_stage_mask(S::FRAGMENT_SHADER)
                .dst_access_mask(A::SHADER_SAMPLED_READ)
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(up.image)
                .subresource_range(range)];
            d.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default().image_memory_barriers(&img_to_gen),
            );
        }
        if let Some(menu) = op.menu.as_ref() {
            let barrier = if op.ui.is_some() {
                &ui_to_menu
            } else {
                &to_draw
            };
            d.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default().image_memory_barriers(barrier),
            );
            super::composite::record(d, cb, menu);
        }
        if let Some((buffer, to_copy, box_in, region, n)) = overlay.as_ref() {
            d.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default()
                    .buffer_memory_barriers(box_in)
                    .image_memory_barriers(to_copy),
            );
            let info = vk::CopyBufferToImageInfo2::default()
                .src_buffer(*buffer)
                .dst_image(op.dst)
                .dst_image_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .regions(&region[..*n]);
            d.cmd_copy_buffer_to_image2(cb, &info);
        }
        d.cmd_pipeline_barrier2(
            cb,
            &vk::DependencyInfo::default()
                .memory_barriers(&after)
                .image_memory_barriers(&to_present),
        );
    }
}

pub struct Swapchain {
    /// One per swapchain image: signalled when rendering into it is done.
    ///
    /// H26: indexed by image, so a flip's `done` is free again whenever its
    /// image comes back from an acquire, however many flips run ahead of the
    /// driver: an image is acquired again only after its last
    /// `vkQueuePresentKHR` was called (until then the title owns it) and the
    /// presentation engine let it go, which its wait on `done` came before.
    /// So the blit that signals `done` again never meets a pending signal or
    /// an unfinished wait on it.
    pub render_done: Vec<vk::Semaphore>,
    /// One per frame in flight: signalled when the image is acquired.
    pub acquired: Vec<vk::Semaphore>,
    pub surface: vk::SurfaceKHR,
    pub swapchain: vk::SwapchainKHR,
    pub images: Vec<vk::Image>,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    /// Frame counter: which `acquired` semaphore the next acquire takes.
    next: usize,
    /// The next flips' images and the semaphores they were acquired with, when
    /// they could be had early ([`next`]), the first acquired first. Gone with
    /// the swapchain when that is re-made.
    spare: std::collections::VecDeque<(u32, vk::Semaphore)>,
    /// The surface's `minImageCount` when the swapchain was made (H26:
    /// how many images the title may hold acquired, [`Swapchain::present_ahead`]).
    min_images: u32,
    /// How many images are acquired ahead of their flips at most
    /// ([`next::spares_for`], as of the last make).
    spares: u32,
    /// The present mode asked for (kept so a re-made swapchain matches).
    mode: Mode,
    /// Wave B: the swapchain is HDR10 (ST.2084 PQ over BT.2020, a 10-bit
    /// format); else SDR (B8G8R8A8 sRGB).
    pub hdr10: bool,
    /// The next (re-)make asks for HDR10 ([`Swapchain::want_hdr10`]); it is
    /// SDR when the surface has no HDR10 format.
    want_hdr10: bool,
    /// The surface has an HDR10 format (as of the last make; never without
    /// `VK_EXT_swapchain_colorspace`).
    pub hdr10_capable: bool,
    /// The display's levels for an HDR10 swapchain's metadata (`None`: no
    /// metadata).
    pub levels: Option<crate::hdr::HdrLevels>,
}

impl Swapchain {
    /// The surface (made here from `window`) and its swapchain. Images are
    /// usable as `TRANSFER_DST` (the flip blits into them) and
    /// `COLOR_ATTACHMENT`; presented as `mode` says, as near as the surface
    /// can. `Unsupported` where presenting
    /// isn't (Linux, or a family that can't present to the surface).
    pub fn new(
        dev: &Device,
        window: Window,
        extent: vk::Extent2D,
        mode: Mode,
    ) -> Result<Swapchain> {
        // The surface is made first; on any later failure it goes again.
        let surface = platform::create_surface(&dev.entry, &dev.instance, window)?;
        match Swapchain::setup(dev, surface, extent, mode) {
            Ok(sc) => Ok(sc),
            Err(e) => {
                // SAFETY: the surface was made above, and nothing else holds it.
                unsafe {
                    surface::Instance::new(&dev.entry, &dev.instance).destroy_surface(surface, None)
                };
                Err(e)
            }
        }
    }

    /// The next image (index) and the semaphore that signals when it's ready.
    pub fn acquire(&mut self, dev: &Device) -> Result<(u32, vk::Semaphore)> {
        let sem = self.acquired[self.next % self.acquired.len()];
        self.next = self.next.wrapping_add(1);
        let loader = swapchain::Device::new(&dev.instance, &dev.device);
        // SAFETY: the swapchain and the semaphore are ours and live; the
        // timeout is infinite, so the index returned is ready to draw into.
        let got =
            unsafe { loader.acquire_next_image(self.swapchain, u64::MAX, sem, vk::Fence::null()) };
        match got {
            Ok((index, _suboptimal)) => Ok((index, sem)),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.recover(dev)?;
                // SAFETY: as above, on the re-made swapchain. The failed call
                // did not signal `sem`, so it is free to use again.
                let (index, _) = unsafe {
                    loader.acquire_next_image(self.swapchain, u64::MAX, sem, vk::Fence::null())
                }
                .map_err(|r| Error::vk("vkAcquireNextImageKHR", r))?;
                Ok((index, sem))
            }
            Err(r) => Err(Error::vk("vkAcquireNextImageKHR", r)),
        }
    }

    /// Wave B: asks for an HDR10 (`true`) or SDR swapchain at the next
    /// (re-)make. Returns whether a re-make is due for it: the swapchain is
    /// not what is wanted, and the surface can give it (an SDR-only surface
    /// stays SDR). The caller re-makes it as for out-of-date
    /// ([`Swapchain::remake_idle`]).
    pub fn want_hdr10(&mut self, want: bool) -> bool {
        self.want_hdr10 = want;
        let would = want && self.hdr10_capable;
        would != self.hdr10
    }

    /// Asks for present mode `want` at the next (re-)make. Returns whether a
    /// re-make is due.
    pub fn want_mode(&mut self, want: Mode) -> bool {
        let changed = self.mode != want;
        self.mode = want;
        changed
    }

    /// The present mode asked for.
    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// H26: how many flips the title may leave un-presented (handed to the
    /// submitter, `vkQueuePresentKHR` not yet called) when it acquires the
    /// next image, beyond the one flip that may still be held behind title
    /// work: [`present_ahead_for`] of this swapchain.
    ///
    /// By default (`VICTORY_VK_PRESENT_AHEAD_CAP`, on; `=0` off), keep the
    /// run-ahead steady at `FEW` (2) even while `self.spare` holds 4 images:
    /// letting `ahead` climb to 4 while spares are present and then snap back
    /// to 2 the moment spares drain forced `wait_presents_issued` to drain
    /// 3 presents in a row (45-101 ms `handoff_ms` brake slams).
    pub fn present_ahead(&self) -> u64 {
        static CAP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let cap = *CAP.get_or_init(|| {
            std::env::var("VICTORY_VK_PRESENT_AHEAD_CAP").map_or(true, |v| {
                v.trim() != "0" && !v.trim().eq_ignore_ascii_case("off")
            })
        });
        let most = if cap || self.spare.is_empty() {
            next::FEW
        } else {
            self.spares
        };
        self.present_ahead_to(most)
    }

    fn present_ahead_to(&self, most: u32) -> u64 {
        present_ahead_for(self.images.len() as u32, self.min_images, most)
    }

    /// Whether `acquires` images may be acquired for one title frame
    /// ([`acquire_sems`]).
    pub fn has_sems_for(&self, acquires: u32) -> bool {
        self.acquired.len() >= acquire_sems(acquires.saturating_sub(1), self.spares)
    }

    /// DLSS Frame Generation: [`Swapchain::present_ahead`] without its cap
    /// of 2 (`M + 1` flips of one title frame go to the present thread in a
    /// row; [`image_count`] made `extra` more images for them).
    pub fn present_ahead_fg(&self) -> u64 {
        u64::from(
            (self.images.len() as u32)
                .saturating_sub(self.min_images)
                .saturating_sub(2),
        )
    }

    /// [`Swapchain::acquire`] for the submitter's flips: waits at most
    /// `timeout_ns`, and never re-makes the swapchain itself (that idles
    /// queues the submitter owns): out of date is the caller's to handle.
    /// The `acquired` semaphores turn over only on success, so the one
    /// handed out was last waited by the flip [`acquire_sems`] acquires ago.
    pub fn acquire_within(&mut self, dev: &Device, timeout_ns: u64) -> Result<Acquired> {
        let sem = self.acquired[self.next % self.acquired.len()];
        let loader = swapchain::Device::new(&dev.instance, &dev.device);
        // SAFETY: the swapchain and the semaphore are ours and live; the
        // semaphore has no pending signal or wait (the caller paced to its
        // last flip's value).
        let got = unsafe {
            loader.acquire_next_image(self.swapchain, timeout_ns, sem, vk::Fence::null())
        };
        match got {
            Ok((index, _suboptimal)) => {
                self.next = self.next.wrapping_add(1);
                Ok(Acquired::Image(index, sem))
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(Acquired::OutOfDate),
            Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => Ok(Acquired::Timeout),
            Err(r) => Err(Error::vk("vkAcquireNextImageKHR", r)),
        }
    }

    /// Re-makes the swapchain at the surface's current size (`want` when the
    /// surface leaves it to the swapchain, else the last size). The caller
    /// has idled the device under the submitter's lock
    /// (`Submitter::with_idle`) and nothing still names the old images.
    pub fn remake_idle(&mut self, dev: &Device, want: Option<vk::Extent2D>) -> Result<()> {
        let loader = surface::Instance::new(&dev.entry, &dev.instance);
        // SAFETY: the physical device and the surface are live; a plain query.
        let caps =
            unsafe { loader.get_physical_device_surface_capabilities(dev.pdev, self.surface) }
                .map_err(|r| Error::vk("vkGetPhysicalDeviceSurfaceCapabilitiesKHR", r))?;
        let want = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            want.unwrap_or(self.extent)
        };
        self.remake(dev, want, true)
    }

    /// [`Swapchain::destroy`] when the caller has idled the device under the
    /// submitter's lock (no queue wait of its own).
    pub fn destroy_idle(self, dev: &Device) {
        free_sems(dev, &self.render_done);
        free_sems(dev, &self.acquired);
        if let Some(t) = &dev.present_timing {
            t.end(self.swapchain);
        }
        // SAFETY: idle (the caller); these handles are ours and freed only
        // here, the swapchain before its surface.
        unsafe {
            swapchain::Device::new(&dev.instance, &dev.device)
                .destroy_swapchain(self.swapchain, None);
            surface::Instance::new(&dev.entry, &dev.instance).destroy_surface(self.surface, None);
        }
    }

    /// Presents image `index` once `ready` signals. `SUBOPTIMAL` is `Ok`;
    /// `OUT_OF_DATE` is `Ok` too, after re-making the swapchain at the
    /// surface's current size.
    pub fn present(
        &mut self,
        dev: &Device,
        queue: vk::Queue,
        index: u32,
        ready: vk::Semaphore,
    ) -> Result<()> {
        let loader = swapchain::Device::new(&dev.instance, &dev.device);
        let waits = [ready];
        let swaps = [self.swapchain];
        let indices = [index];
        let info = vk::PresentInfoKHR::default()
            .wait_semaphores(&waits)
            .swapchains(&swaps)
            .image_indices(&indices);
        // SAFETY: the queue, swapchain, semaphore and index are live, and
        // `info` and its arrays outlive the call.
        match unsafe { loader.queue_present(queue, &info) } {
            Ok(_suboptimal) => Ok(()),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => self.recover(dev),
            Err(r) => Err(Error::vk("vkQueuePresentKHR", r)),
        }
    }

    /// Re-makes the swapchain at a new size.
    pub fn resize(&mut self, dev: &Device, extent: vk::Extent2D) -> Result<()> {
        // SAFETY: a plain wait on our queue; afterwards nothing of ours is in
        // flight on it, so the old images and semaphores can be replaced.
        unsafe { dev.device.queue_wait_idle(dev.queue) }
            .map_err(|r| Error::vk("vkQueueWaitIdle", r))?;
        self.remake(dev, extent, false)
    }

    pub fn destroy(self, dev: &Device) {
        // SAFETY: a plain wait; afterwards nothing of ours is in flight, so
        // each object below is freed once, the swapchain before its surface.
        let _ = unsafe { dev.device.queue_wait_idle(dev.queue) };
        free_sems(dev, &self.render_done);
        free_sems(dev, &self.acquired);
        if let Some(t) = &dev.present_timing {
            t.end(self.swapchain);
        }
        // SAFETY: as above; these handles are ours and freed only here.
        unsafe {
            swapchain::Device::new(&dev.instance, &dev.device)
                .destroy_swapchain(self.swapchain, None);
            surface::Instance::new(&dev.entry, &dev.instance).destroy_surface(self.surface, None);
        }
    }
}

impl Swapchain {
    /// The first swapchain on a surface just made: checks the family can
    /// present to it, then makes the swapchain and its semaphores.
    fn setup(
        dev: &Device,
        surface: vk::SurfaceKHR,
        extent: vk::Extent2D,
        mode: Mode,
    ) -> Result<Swapchain> {
        let loader = surface::Instance::new(&dev.entry, &dev.instance);
        // SAFETY: the physical device and the surface are live; a plain query.
        let can =
            unsafe { loader.get_physical_device_surface_support(dev.pdev, dev.family, surface) }
                .map_err(|r| Error::vk("vkGetPhysicalDeviceSurfaceSupportKHR", r))?;
        if !can {
            return Err(Error::Unsupported(
                "the queue family can't present to the window",
            ));
        }
        let made = make(
            dev,
            surface,
            extent,
            mode,
            vk::SwapchainKHR::null(),
            false,
            None,
        )?;
        let render_done = sems(dev, made.images.len())?;
        let acquired = sems(dev, acquire_sems(crate::fg::extra_presents(), made.spares))?;
        Ok(Swapchain {
            render_done,
            acquired,
            surface,
            swapchain: made.swapchain,
            images: made.images,
            format: made.format,
            extent: made.extent,
            next: 0,
            spare: Default::default(),
            min_images: made.min_images,
            spares: made.spares,
            mode,
            hdr10: made.hdr10,
            want_hdr10: false,
            hdr10_capable: made.hdr10_capable,
            levels: None,
        })
    }

    /// Re-makes the swapchain at `want` (clamped to the surface's limits),
    /// passing the old one in and freeing it after. The semaphores are re-made
    /// when `force_sems` is set or the image count changed. The caller must
    /// have idled the queue (or the device) first.
    fn remake(&mut self, dev: &Device, want: vk::Extent2D, force_sems: bool) -> Result<()> {
        let old = self.swapchain;
        let made = make(
            dev,
            self.surface,
            want,
            self.mode,
            old,
            self.want_hdr10,
            self.levels,
        )?;
        // SAFETY: the new swapchain replaces `old`, and the caller idled
        // everything that could use it, so `old` is freed once, here.
        unsafe { swapchain::Device::new(&dev.instance, &dev.device).destroy_swapchain(old, None) };
        // Its spare images went with it. No flip waits for those acquires'
        // semaphores any more, so they stay signalled: all are made again.
        if !std::mem::take(&mut self.spare).is_empty() {
            let new = sems(dev, self.acquired.len())?;
            free_sems(dev, &self.acquired);
            self.acquired = new;
        }
        if force_sems || made.images.len() != self.render_done.len() {
            let new = sems(dev, made.images.len())?;
            free_sems(dev, &self.render_done);
            self.render_done = new;
        }
        // Frame generation went on, off or to another multiple: as many
        // acquires per title frame as that takes. So does another present mode
        // (its spare images).
        let n = acquire_sems(crate::fg::extra_presents(), made.spares);
        if n != self.acquired.len() {
            let new = sems(dev, n)?;
            free_sems(dev, &self.acquired);
            self.acquired = new;
            self.next = 0;
        }
        self.swapchain = made.swapchain;
        self.images = made.images;
        self.format = made.format;
        self.extent = made.extent;
        self.min_images = made.min_images;
        self.spares = made.spares;
        self.hdr10 = made.hdr10;
        self.hdr10_capable = made.hdr10_capable;
        Ok(())
    }

    /// After out-of-date: idles the device, then re-makes the swapchain at
    /// the surface's current size (or the last size, if it has none).
    fn recover(&mut self, dev: &Device) -> Result<()> {
        // SAFETY: a plain wait; afterwards no submission is pending on the card.
        unsafe { dev.device.device_wait_idle() }.map_err(|r| Error::vk("vkDeviceWaitIdle", r))?;
        let loader = surface::Instance::new(&dev.entry, &dev.instance);
        // SAFETY: the physical device and the surface are live; a plain query.
        let caps =
            unsafe { loader.get_physical_device_surface_capabilities(dev.pdev, self.surface) }
                .map_err(|r| Error::vk("vkGetPhysicalDeviceSurfaceCapabilitiesKHR", r))?;
        let want = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            self.extent
        };
        self.remake(dev, want, true)
    }
}

/// The `acquired` semaphores for `extra` generated presents per title frame:
/// one for each of `1 + extra` acquires, for the frames in flight. One
/// handed out again was last waited on two title frames ago, which the
/// flip's pacing (frame N-2) has seen pass; with fewer, an acquire would name
/// one whose signal or wait is still pending.
///
/// And one for each of the `spares` images acquired early
/// ([`Swapchain::fill_spare`]): flip N acquires those of flips N+1 on, when
/// only N-2 is known to have passed.
fn acquire_sems(extra: u32, spares: u32) -> usize {
    FRAMES * (1 + extra as usize) + spares as usize
}

/// One swapchain and what it was made with.
struct Made {
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    format: vk::Format,
    extent: vk::Extent2D,
    min_images: u32,
    /// [`next::spares_for`] what it presents as.
    spares: u32,
    /// HDR10 (ST.2084) colour space.
    hdr10: bool,
    /// The surface has an HDR10 format.
    hdr10_capable: bool,
}

/// H26: the run-ahead `Backend::present` allows before its acquire (flips
/// announced and not yet presented), for a swapchain of `images` on a
/// surface whose `minImageCount` is `min`, at most `most`.
///
/// The spec lets the title hold at most `images - min` images acquired and
/// not yet presented and still be sure an acquire returns. At an acquire the
/// title holds the announced flips not yet presented (at most the run-ahead,
/// waited down to it), plus at most one flip not yet announced (held behind
/// title work in the submitter: the pacing waited for frame N-2, so only
/// N-1 can be), plus the one it acquires: `ahead + 2 <= images - min`. With
/// the usual `min` of 2: 3 images give 0 (the old run-ahead of one), 5 give 1,
/// 8 give 4.
pub fn present_ahead_for(images: u32, min: u32, most: u32) -> u64 {
    u64::from(images.saturating_sub(min).saturating_sub(2).min(most))
}

/// The swapchain images asked for (`VICTORY_VK_SWAPCHAIN_IMAGES`, at least
/// 2; default 5, and at least `min + 3` so [`present_ahead_for`] gives the
/// flip a run-ahead of one (H26), was 3; and one more for each of the `spares`
/// after the first), then at least `min + 1` and at most `max` (0: no limit).
fn image_count(env: Option<&str>, min: u32, max: u32, spares: u32) -> u32 {
    let want = env
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&n| n >= 2)
        .unwrap_or_else(|| (min + 3).max(5) + spares - 1 + crate::fg::extra_presents() * 2);
    let count = (min + 1).max(want);
    if max != 0 { count.min(max) } else { count }
}

/// Makes a swapchain on `surface` at `want` (clamped to the surface's
/// limits), replacing `old` (null for none): HDR10 when `hdr10` is asked
/// and the surface has it (then with `levels`' metadata, if any and
/// `VK_EXT_hdr_metadata` is on), else SDR.
fn make(
    dev: &Device,
    surface: vk::SurfaceKHR,
    want: vk::Extent2D,
    asked: Mode,
    old: vk::SwapchainKHR,
    hdr10: bool,
    levels: Option<crate::hdr::HdrLevels>,
) -> Result<Made> {
    let surfaces = surface::Instance::new(&dev.entry, &dev.instance);
    let loader = swapchain::Device::new(&dev.instance, &dev.device);
    // SAFETY (all three queries): the physical device and the surface are
    // live; plain queries that write only their return values.
    let caps = unsafe { surfaces.get_physical_device_surface_capabilities(dev.pdev, surface) }
        .map_err(|r| Error::vk("vkGetPhysicalDeviceSurfaceCapabilitiesKHR", r))?;
    let formats = unsafe { surfaces.get_physical_device_surface_formats(dev.pdev, surface) }
        .map_err(|r| Error::vk("vkGetPhysicalDeviceSurfaceFormatsKHR", r))?;
    let modes = unsafe { surfaces.get_physical_device_surface_present_modes(dev.pdev, surface) }
        .map_err(|r| Error::vk("vkGetPhysicalDeviceSurfacePresentModesKHR", r))?;
    // Only an instance with VK_EXT_swapchain_colorspace may name the HDR10
    // colour space.
    let hdr10_capable = dev.swapchain_colorspace && hdr10_format(&formats).is_some();
    let format = pick_format(&formats, hdr10 && hdr10_capable)?;
    let is_hdr10 = format.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT;
    let mode = asked.pick(&modes);
    let usage = vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::COLOR_ATTACHMENT;
    if !caps.supported_usage_flags.contains(usage) {
        return Err(Error::Unsupported(
            "swapchain image usage (copy and colour)",
        ));
    }
    let alpha = [
        vk::CompositeAlphaFlagsKHR::OPAQUE,
        vk::CompositeAlphaFlagsKHR::INHERIT,
        vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
        vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
    ]
    .into_iter()
    .find(|a| caps.supported_composite_alpha.contains(*a))
    .ok_or(Error::Unsupported("swapchain composite alpha"))?;
    // One more than the minimum, and 5 by default (tunable via
    // `VICTORY_VK_SWAPCHAIN_IMAGES`; 3 in the production profile of runs
    // 2072..2089): H26's run-ahead needs the spare images
    // ([`present_ahead_for`]).
    let spares = next::spares_for(mode, crate::fg::extra_presents());
    let count = image_count(
        std::env::var("VICTORY_VK_SWAPCHAIN_IMAGES").ok().as_deref(),
        caps.min_image_count,
        caps.max_image_count,
        spares,
    );
    let extent = pick_extent(&caps, want);
    // Its flips' times on the screen, where the card and the surface have
    // them (`present_timing`).
    let timing = dev
        .present_timing
        .as_ref()
        .and_then(|t| Some((t, t.swapchain_flags(dev.pdev, surface)?)));
    let info = vk::SwapchainCreateInfoKHR::default()
        .flags(
            timing
                .as_ref()
                .map_or(vk::SwapchainCreateFlagsKHR::empty(), |(_, (f, _))| *f),
        )
        .surface(surface)
        .min_image_count(count)
        .image_format(format.format)
        .image_color_space(format.color_space)
        .image_extent(extent)
        .image_array_layers(1)
        .image_usage(usage)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .pre_transform(caps.current_transform)
        .composite_alpha(alpha)
        .present_mode(mode)
        .clipped(true)
        .old_swapchain(old);
    // SAFETY: the surface and `old` are ours (or null); `info` lives across
    // the call.
    let swapchain = unsafe { loader.create_swapchain(&info, None) }
        .map_err(|r| Error::vk("vkCreateSwapchainKHR", r))?;
    // SAFETY: `swapchain` was just made and is live.
    let images = unsafe { loader.get_swapchain_images(swapchain) }
        .map_err(|r| Error::vk("vkGetSwapchainImagesKHR", r))?;
    next::made(spares);
    if let Some((t, (_, stages))) = &timing {
        t.begin(swapchain, *stages);
    }
    // r1w (main, run 1148's flicker): what the swapchain is.
    eprintln!(
        "victory-vk: swapchain made: {} images (asked {count}; the surface's min {} max {}; flip run-ahead {}), {:?} {:?}, {:?}, extent {}x{} (asked {}x{}), present mode asked {}",
        images.len(),
        caps.min_image_count,
        caps.max_image_count,
        present_ahead_for(images.len() as u32, caps.min_image_count, spares),
        format.format,
        format.color_space,
        mode,
        extent.width,
        extent.height,
        want.width,
        want.height,
        asked.name(),
    );
    // Wave B: an HDR10 swapchain gets the display's levels as its metadata
    // (BT.2020 primaries, D65; `VICTORY_HDR_METADATA=0` leaves it out).
    let metadata = match (is_hdr10, levels, dev.hdr_metadata.as_ref()) {
        (true, Some(l), Some(hm)) if l.metadata => {
            let md = [hdr_metadata(&l)];
            // SAFETY: the swapchain was just made and is live; `md` outlives
            // the call.
            unsafe { hm.set_hdr_metadata(&[swapchain], &md) };
            Some(l)
        }
        _ => None,
    };
    tracing::info!(
        images = images.len(),
        format = ?format.format,
        color_space = ?format.color_space,
        hdr10 = is_hdr10,
        hdr10_asked = hdr10,
        hdr10_capable,
        hdr_metadata = ?metadata,
        width = extent.width,
        height = extent.height,
        "vk: swapchain made"
    );
    Ok(Made {
        swapchain,
        images,
        format: format.format,
        extent,
        min_images: caps.min_image_count,
        spares,
        hdr10: is_hdr10,
        hdr10_capable,
    })
}

/// The HDR10 metadata of a swapchain for a display of `l`: BT.2020
/// primaries and D65 white (CIE 1931 xy), its luminance, and its maximum
/// and full-frame luminance as MaxCLL and MaxFALL.
pub fn hdr_metadata(l: &crate::hdr::HdrLevels) -> vk::HdrMetadataEXT<'static> {
    let xy = |x, y| vk::XYColorEXT { x, y };
    vk::HdrMetadataEXT::default()
        .display_primary_red(xy(0.708, 0.292))
        .display_primary_green(xy(0.170, 0.797))
        .display_primary_blue(xy(0.131, 0.046))
        .white_point(xy(0.3127, 0.3290))
        .max_luminance(l.max_nits)
        .min_luminance(l.min_nits)
        .max_content_light_level(l.max_nits)
        .max_frame_average_light_level(l.max_full_frame_nits)
}

/// The swapchain's size: the surface's current extent when it has one (on
/// Windows always: the window's client size, so a 3840x2160 title on a
/// 1080p borderless window gets 1920x1080 and the flip's blit scales), else
/// `want` clamped to the surface's limits. The window's size is what
/// `VICTORY_FIT_MONITOR` and Alt+Enter set (victory-gpu `window_mode`).
fn pick_extent(caps: &vk::SurfaceCapabilitiesKHR, want: vk::Extent2D) -> vk::Extent2D {
    if caps.current_extent.width != u32::MAX {
        return caps.current_extent;
    }
    vk::Extent2D {
        width: want
            .width
            .clamp(caps.min_image_extent.width, caps.max_image_extent.width),
        height: want
            .height
            .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
    }
}

/// The surface's HDR10 format: `A2B10G10R10_UNORM_PACK32` (the title's
/// R10G10B10A2 scene, blitted bit for bit) first, then
/// `A2R10G10B10_UNORM_PACK32`, in `HDR10_ST2084_EXT`.
fn hdr10_format(formats: &[vk::SurfaceFormatKHR]) -> Option<vk::SurfaceFormatKHR> {
    [
        vk::Format::A2B10G10R10_UNORM_PACK32,
        vk::Format::A2R10G10B10_UNORM_PACK32,
    ]
    .into_iter()
    .find_map(|want| {
        formats
            .iter()
            .find(|f| f.format == want && f.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT)
            .copied()
    })
}

/// With `hdr10`, the surface's HDR10 format ([`hdr10_format`]) if it has
/// one; otherwise (and always without it) B8G8R8A8 UNORM first, then SRGB,
/// both in the sRGB colour space.
fn pick_format(formats: &[vk::SurfaceFormatKHR], hdr10: bool) -> Result<vk::SurfaceFormatKHR> {
    if hdr10 && let Some(f) = hdr10_format(formats) {
        return Ok(f);
    }
    [vk::Format::B8G8R8A8_UNORM, vk::Format::B8G8R8A8_SRGB]
        .into_iter()
        .find_map(|want| {
            formats
                .iter()
                .find(|f| f.format == want && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR)
                .copied()
        })
        .ok_or(Error::Unsupported("no B8G8R8A8 swapchain format"))
}

fn sems(dev: &Device, n: usize) -> Result<Vec<vk::Semaphore>> {
    let info = vk::SemaphoreCreateInfo::default();
    (0..n)
        .map(|_| {
            // SAFETY: a new semaphore, owned by the caller.
            unsafe { dev.device.create_semaphore(&info, None) }
                .map_err(|r| Error::vk("vkCreateSemaphore", r))
        })
        .collect()
}

fn free_sems(dev: &Device, sems: &[vk::Semaphore]) {
    for &s in sems {
        // SAFETY: the caller idled the queue, so no submission still waits on
        // or signals `s`; each semaphore is freed once.
        unsafe { dev.device.destroy_semaphore(s, None) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::Kit;

    fn ext(width: u32, height: u32) -> vk::Extent2D {
        vk::Extent2D { width, height }
    }

    /// The picture keeps its shape: the same shape fills the image (no bars,
    /// the path every 16:9 flip takes), another one is centred with bars.
    #[test]
    fn a_picture_of_another_shape_keeps_it_inside_bars() {
        // Same shape: the whole image, whatever the sizes.
        assert_eq!(fit_rect(ext(3840, 2160), ext(1920, 1080)), None);
        assert_eq!(fit_rect(ext(2560, 1440), ext(3840, 2160)), None);
        assert_eq!(fit_rect(ext(3440, 1440), ext(3440, 1440)), None);
        // Sold as 16:9 (1366x768, a desktop scaled to 2194x1234): no bars.
        assert_eq!(fit_rect(ext(1920, 1080), ext(1366, 768)), None);
        assert_eq!(fit_rect(ext(2560, 1440), ext(2194, 1234)), None);
        // Empty sizes: nothing to fit.
        assert_eq!(fit_rect(ext(0, 1080), ext(1920, 1080)), None);
        assert_eq!(fit_rect(ext(1920, 1080), ext(0, 0)), None);
        // 21:9 on a 16:9 monitor: the full width (a 2560x1072 picture), bars
        // above and below.
        assert_eq!(
            fit_rect(ext(3440, 1440), ext(2560, 1440)),
            Some([0, 184, 2560, 1256])
        );
        // 16:9 on a 21:9 monitor: the full height, bars at the sides.
        assert_eq!(
            fit_rect(ext(2560, 1440), ext(3440, 1440)),
            Some([440, 0, 3000, 1440])
        );
        // 32:9 on 21:9, and 21:9 on 32:9.
        assert_eq!(
            fit_rect(ext(5120, 1440), ext(3440, 1440)),
            Some([0, 236, 3440, 1204])
        );
        assert_eq!(
            fit_rect(ext(3440, 1440), ext(5120, 1440)),
            Some([840, 0, 4280, 1440])
        );
    }

    /// Whatever the two shapes, the picture stays inside the image, on even
    /// offsets, with its shape (within a pixel of rounding) and as large as
    /// fits: one side touches the image.
    #[test]
    fn the_fitted_picture_is_inside_centred_and_shaped_like_the_source() {
        let sizes = [
            (3440, 1440),
            (2560, 1080),
            (5120, 1440),
            (3840, 2160),
            (1920, 1200),
            (2560, 1600),
            (1280, 1024),
            (1366, 768),
            (7680, 2160),
        ];
        for &(sw, sh) in &sizes {
            for &(dw, dh) in &sizes {
                let Some([x0, y0, x1, y1]) = fit_rect(ext(sw, sh), ext(dw, dh)) else {
                    continue;
                };
                let (w, h) = (x1 - x0, y1 - y0);
                let who = format!("{sw}x{sh} in {dw}x{dh}: {x0},{y0} {x1},{y1}");
                assert!(
                    x0 >= 0 && y0 >= 0 && x1 <= dw as i32 && y1 <= dh as i32,
                    "{who}"
                );
                assert!(w > 0 && h > 0, "{who}");
                assert_eq!((x0 % 2, y0 % 2), (0, 0), "{who}");
                // One side is the image's whole.
                assert!(w == dw as i32 || h == dh as i32, "{who}");
                // Centred, to the even pixel.
                assert!(
                    (dw as i32 - x1 - x0).abs() <= 4 && (dh as i32 - y1 - y0).abs() <= 4,
                    "{who}"
                );
                // The shape of the source, to the rounding of one pixel.
                let want = f64::from(sw) / f64::from(sh);
                let got = f64::from(w) / f64::from(h);
                assert!(
                    (got / want - 1.0).abs() <= 1.5 / f64::from(w.min(h) as u32),
                    "{who}: {got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn bars_are_on_unless_asked_off() {
        for on in [None, Some("1"), Some(""), Some("yes")] {
            assert!(bars_asked(on), "{on:?}");
        }
        assert!(!bars_asked(Some("0")) && !bars_asked(Some(" 0 ")));
    }

    /// With bars, what is laid over the picture stays on it: an interface
    /// plane, on the title's own flips and on generated ones (both are of the
    /// back buffer's size, so both get this rectangle), covers the picture
    /// and none of the bars, whole or in part.
    #[test]
    fn planes_over_the_picture_stay_inside_the_bars() {
        use crate::device::composite::place;
        for (src, dst) in [
            (ext(3840, 2160), ext(3440, 1440)),
            (ext(2560, 1440), ext(5120, 1440)),
            (ext(3440, 1440), ext(3840, 2160)),
            (ext(1920, 1080), ext(1920, 1200)),
            (ext(3840, 2160), ext(2560, 1440)),
        ] {
            let fit = fit_rect(src, dst);
            let rect = picture_rect(fit, dst);
            assert_eq!(
                fit.is_none(),
                rect == [0, 0, dst.width as i32, dst.height as i32]
            );
            let (view, area) = place(rect, None, dst).unwrap();
            assert_eq!((view.x, view.y), (rect[0] as f32, rect[1] as f32));
            assert_eq!(view.width, (rect[2] - rect[0]) as f32);
            assert_eq!(view.height, (rect[3] - rect[1]) as f32);
            assert_eq!([area.offset.x, area.offset.y], [rect[0], rect[1]]);
            assert_eq!(area.offset.x + area.extent.width as i32, rect[2]);
            assert_eq!(area.offset.y + area.extent.height as i32, rect[3]);
            // The lower right quarter of the picture, not of the window.
            let (_, part) = place(rect, Some([0.5, 0.5, 1.0, 1.0]), dst).unwrap();
            assert_eq!(part.offset.x + part.extent.width as i32, rect[2]);
            assert!((part.offset.x - (rect[0] + rect[2]) / 2).abs() <= 1);
            assert!((part.offset.y - (rect[1] + rect[3]) / 2).abs() <= 1);
        }
    }

    /// The rows each band covers, as (first row, rows, inset), checked to
    /// cover `height` rows in order with no gap or overlap.
    fn covered(width: u32, height: u32, inset: &[u8; CORNER_ROWS]) -> Vec<(u32, u32, u32)> {
        let (bands, n) = overlay_bands(width, height, inset);
        assert!((1..=MAX_BANDS).contains(&n));
        let mut next = 0;
        for b in &bands[..n] {
            assert_eq!(b.row, next, "{bands:?}");
            assert!(b.rows > 0 && width > 2 * b.inset);
            next += b.rows;
        }
        assert_eq!(next, height);
        bands[..n]
            .iter()
            .map(|b| (b.row, b.rows, b.inset))
            .collect()
    }

    #[test]
    fn a_box_with_cut_corners_is_a_few_rectangles_that_cover_every_row_once() {
        let none = [0u8; CORNER_ROWS];
        assert_eq!(covered(100, 40, &none), [(0, 40, 0)], "square: one copy");
        // Insets 4, 2, 1, 1 (a radius of 6): rows 3 and 4 are one band.
        let six = [4, 2, 1, 1, 0, 0, 0, 0];
        assert_eq!(
            covered(100, 40, &six),
            [
                (0, 1, 4),
                (1, 1, 2),
                (2, 2, 1),
                (4, 32, 0),
                (36, 2, 1),
                (38, 1, 2),
                (39, 1, 4)
            ]
        );
        // The most: eight different insets.
        let all = [8, 7, 6, 5, 4, 3, 2, 1];
        let bands = covered(100, 40, &all);
        assert_eq!(bands.len(), MAX_BANDS);
        assert_eq!(bands[8], (8, 24, 0));
        // Too short to have both ends, or too narrow: whole.
        assert_eq!(covered(100, 8, &all), [(0, 8, 0)]);
        assert_eq!(covered(10, 40, &all), [(0, 40, 0)]);
        // Twice the cut rows plus one is the least that is cut.
        assert_eq!(covered(100, 17, &all).len(), MAX_BANDS);
        assert_eq!(covered(100, 16, &all), [(0, 16, 0)]);
    }

    #[test]
    fn vk_cpu_present_acquire_semaphores_cover_the_generated_presents() {
        // Two title frames' worth, and the spare images'.
        assert_eq!(acquire_sems(0, 2), 4);
        assert_eq!(acquire_sems(1, 2), 6);
        assert_eq!(acquire_sems(3, 2), 10);
        // Frame generation switched on finds too few on a swapchain made
        // with the most spare images, so that one is re-made.
        assert!(acquire_sems(0, next::MANY) < acquire_sems(1, next::MANY));
    }

    /// One choice from two switches: the older `VICTORY_VSYNC` is FIFO.
    #[test]
    fn vk_cpu_present_mode_from_the_two_switches() {
        assert_eq!(Mode::of(None, None), Mode::Immediate);
        for m in Mode::ALL {
            assert_eq!(Mode::of(None, Some(m.name())), m);
            assert_eq!(Mode::of(Some("0"), Some(m.name())), m);
            for on in ["1", "true", "TRUE", "on", "On", " 1 ", "yes"] {
                assert_eq!(Mode::of(Some(on), Some(m.name())), Mode::Fifo, "{on:?}");
            }
        }
        for off in ["", "0", "false", "off", "no", "garbage", " 0 "] {
            assert_eq!(Mode::of(Some(off), None), Mode::Immediate, "{off:?}");
        }
        assert_eq!(Mode::of(None, Some(" FIFO ")), Mode::Fifo);
        assert_eq!(Mode::of(None, Some("vsync?")), Mode::Immediate);
    }

    /// A mode the surface lacks: the nearest it has; mailbox never tears.
    #[test]
    fn vk_cpu_present_mode_falls_back_to_what_the_surface_has() {
        use vk::PresentModeKHR as P;
        let all = [P::FIFO, P::MAILBOX, P::IMMEDIATE];
        assert_eq!(Mode::Fifo.pick(&all), P::FIFO);
        assert_eq!(Mode::Mailbox.pick(&all), P::MAILBOX);
        assert_eq!(Mode::Immediate.pick(&all), P::IMMEDIATE);
        assert_eq!(Mode::Mailbox.pick(&[P::IMMEDIATE, P::FIFO]), P::FIFO);
        assert_eq!(Mode::Immediate.pick(&[P::MAILBOX, P::FIFO]), P::MAILBOX);
        assert_eq!(Mode::Immediate.pick(&[P::FIFO]), P::FIFO);
    }

    // H26: the run-ahead keeps every acquire within the images the spec
    // lets the title hold (`ahead + 2 <= images - min`), and the default
    // count leaves room for a run-ahead of two.
    #[test]
    fn vk_cpu_present_ahead_fits_the_images_the_title_may_hold() {
        assert_eq!(present_ahead_for(3, 2, 2), 0, "the old run-ahead of one");
        assert_eq!(present_ahead_for(4, 2, 2), 0);
        assert_eq!(present_ahead_for(5, 2, 2), 1);
        assert_eq!(present_ahead_for(6, 2, 2), 2);
        assert_eq!(present_ahead_for(9, 2, 2), 2, "at most 2");
        assert_eq!(present_ahead_for(2, 3, 2), 0, "never below 0");
        for images in 2..10 {
            for min in 1..5 {
                for most in 1..5 {
                    let a = present_ahead_for(images, min, most);
                    assert!(a <= u64::from(most));
                    assert!(a == 0 || a + 2 <= u64::from(images - min));
                }
            }
        }
        // Defaults: 6 (min 2), min + 4 for a larger min; an explicit count
        // wins but stays within the surface's limits.
        assert_eq!(image_count(None, 2, 0, 2), 6);
        assert_eq!(image_count(None, 3, 8, 2), 7);
        assert_eq!(image_count(None, 2, 4, 2), 4);
        assert_eq!(present_ahead_for(image_count(None, 2, 0, 2), 2, 2), 2);
        assert_eq!(present_ahead_for(image_count(None, 3, 0, 2), 3, 2), 2);
        assert_eq!(image_count(Some("3"), 2, 0, 2), 3);
        assert_eq!(image_count(Some(" 6 "), 2, 0, 2), 6);
        assert_eq!(image_count(Some("1"), 2, 0, 2), 6, "under 2: the default");
        assert_eq!(image_count(Some("2"), 2, 0, 2), 3, "at least min + 1");
        // Four spare images: 8 of them; a surface that gives fewer has a
        // shorter run-ahead.
        let ahead = |min, max| present_ahead_for(image_count(None, min, max, 4), min, 4);
        assert_eq!(image_count(None, 2, 8, 4), 8);
        assert_eq!([ahead(2, 0), ahead(2, 8), ahead(3, 8)], [4, 4, 3]);
        assert_eq!([ahead(2, 6), ahead(2, 3)], [2, 0]);
    }

    /// Wave B: HDR10 asked on a surface that has it gets A2B10G10R10 in
    /// ST.2084 (A2R10G10B10 second); without it, or SDR asked, B8G8R8A8 in
    /// sRGB as before; a 10-bit format in another colour space is not HDR10.
    #[test]
    fn vk_cpu_hdr10_format_pick_and_sdr_fallback() {
        use vk::ColorSpaceKHR as C;
        use vk::Format as F;
        let sf = |format, color_space| vk::SurfaceFormatKHR {
            format,
            color_space,
        };
        let pair = |f: vk::SurfaceFormatKHR| (f.format, f.color_space);
        let sdr = [
            sf(F::B8G8R8A8_SRGB, C::SRGB_NONLINEAR),
            sf(F::B8G8R8A8_UNORM, C::SRGB_NONLINEAR),
        ];
        let hdr = [
            sf(F::B8G8R8A8_SRGB, C::SRGB_NONLINEAR),
            sf(F::A2R10G10B10_UNORM_PACK32, C::HDR10_ST2084_EXT),
            sf(F::A2B10G10R10_UNORM_PACK32, C::HDR10_ST2084_EXT),
            sf(F::A2B10G10R10_UNORM_PACK32, C::SRGB_NONLINEAR),
            sf(F::R16G16B16A16_SFLOAT, C::EXTENDED_SRGB_LINEAR_EXT),
            sf(F::B8G8R8A8_UNORM, C::SRGB_NONLINEAR),
        ];
        let sdr_pick = (F::B8G8R8A8_UNORM, C::SRGB_NONLINEAR);
        // SDR asked: as before, whatever else the surface has.
        assert_eq!(pair(pick_format(&sdr, false).unwrap()), sdr_pick);
        assert_eq!(pair(pick_format(&hdr, false).unwrap()), sdr_pick);
        // HDR10 asked and there: A2B10G10R10 first.
        assert_eq!(
            pair(pick_format(&hdr, true).unwrap()),
            (F::A2B10G10R10_UNORM_PACK32, C::HDR10_ST2084_EXT)
        );
        assert_eq!(
            pair(pick_format(&hdr[..2], true).unwrap()),
            (F::A2R10G10B10_UNORM_PACK32, C::HDR10_ST2084_EXT)
        );
        // HDR10 asked on an SDR-only surface: SDR, gracefully.
        assert_eq!(pair(pick_format(&sdr, true).unwrap()), sdr_pick);
        assert!(hdr10_format(&sdr).is_none());
        // A 10-bit format in sRGB, or scRGB, is not HDR10.
        assert!(hdr10_format(&hdr[3..5]).is_none());
        // Nothing usable at all.
        assert!(pick_format(&[sf(F::R8G8B8A8_UNORM, C::SRGB_NONLINEAR)], true).is_err());
    }

    /// Wave B: a re-make is due only when the swapchain is not what is
    /// wanted and the surface can give it; the metadata carries BT.2020
    /// primaries, D65 and the display's levels.
    #[test]
    fn vk_cpu_hdr10_remake_only_when_the_surface_can() {
        let mut sc = Swapchain {
            render_done: Vec::new(),
            acquired: Vec::new(),
            surface: vk::SurfaceKHR::null(),
            swapchain: vk::SwapchainKHR::null(),
            images: Vec::new(),
            format: vk::Format::B8G8R8A8_UNORM,
            extent: ext(1920, 1080),
            next: 0,
            spare: Default::default(),
            min_images: 2,
            spares: next::FEW,
            mode: Mode::Immediate,
            hdr10: false,
            want_hdr10: false,
            hdr10_capable: true,
            levels: None,
        };
        assert!(!sc.want_hdr10(false), "SDR and SDR wanted");
        assert!(sc.want_hdr10(true), "SDR, HDR10 wanted, the surface has it");
        sc.hdr10 = true;
        assert!(!sc.want_hdr10(true));
        assert!(sc.want_hdr10(false), "back to SDR");
        sc.hdr10 = false;
        sc.hdr10_capable = false;
        assert!(!sc.want_hdr10(true), "an SDR-only surface stays SDR");
        let l = crate::hdr::HdrLevels {
            min_nits: 0.05,
            max_nits: 800.0,
            max_full_frame_nits: 400.0,
            ..Default::default()
        };
        let md = hdr_metadata(&l);
        assert_eq!(
            (md.display_primary_red.x, md.display_primary_red.y),
            (0.708, 0.292)
        );
        assert_eq!(
            (md.display_primary_green.x, md.display_primary_green.y),
            (0.170, 0.797)
        );
        assert_eq!(
            (md.display_primary_blue.x, md.display_primary_blue.y),
            (0.131, 0.046)
        );
        assert_eq!((md.white_point.x, md.white_point.y), (0.3127, 0.3290));
        assert_eq!((md.min_luminance, md.max_luminance), (0.05, 800.0));
        assert_eq!(
            (md.max_content_light_level, md.max_frame_average_light_level),
            (800.0, 400.0)
        );
    }

    #[test]
    fn the_extent_follows_the_window() {
        let e = |width, height| vk::Extent2D { width, height };
        let caps = vk::SurfaceCapabilitiesKHR {
            current_extent: e(1920, 1080),
            min_image_extent: e(1920, 1080),
            max_image_extent: e(1920, 1080),
            ..Default::default()
        };
        assert_eq!(pick_extent(&caps, e(3840, 2160)), e(1920, 1080));
        // A surface that leaves the size to the swapchain: clamped.
        let free = vk::SurfaceCapabilitiesKHR {
            current_extent: e(u32::MAX, u32::MAX),
            min_image_extent: e(1, 1),
            max_image_extent: e(2560, 1440),
            ..Default::default()
        };
        assert_eq!(pick_extent(&free, e(3840, 2160)), e(2560, 1440));
        assert_eq!(pick_extent(&free, e(1280, 720)), e(1280, 720));
    }

    #[test]
    fn vk_gpu_ten_frames_to_a_hidden_window_with_a_resize() {
        // Acquire, clear, present 10 frames (a resize after the 5th) to a hidden
        // window, from spare images where there are some (the resize drops
        // two); no VVL error. Linux: `Unsupported`.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let size = vk::Extent2D {
            width: 640,
            height: 480,
        };
        #[cfg(not(windows))]
        {
            let w = Window {
                hwnd: 1,
                hinstance: 1,
            };
            assert!(matches!(
                Swapchain::new(dev, w, size, Mode::Immediate),
                Err(crate::error::Error::Unsupported(_))
            ));
        }
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
            use windows_sys::Win32::UI::WindowsAndMessaging::{
                CreateWindowExW, DestroyWindow, WS_OVERLAPPEDWINDOW,
            };
            let d = &dev.device;
            let class: Vec<u16> = "STATIC\0".encode_utf16().collect();
            // SAFETY: plain Win32 calls; the window is ours and destroyed below.
            let (hwnd, inst) = unsafe {
                let inst = GetModuleHandleW(std::ptr::null());
                let hwnd = CreateWindowExW(
                    0,
                    class.as_ptr(),
                    class.as_ptr(),
                    WS_OVERLAPPEDWINDOW,
                    0,
                    0,
                    800,
                    600,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    inst,
                    std::ptr::null(),
                );
                (hwnd, inst)
            };
            assert!(!hwnd.is_null());
            let w = Window {
                hwnd: hwnd as isize,
                hinstance: inst as isize,
            };
            let mut sc = Swapchain::new(dev, w, size, Mode::Immediate).unwrap();
            assert!(sc.images.len() >= 2);
            assert_eq!(sc.render_done.len(), sc.images.len());
            assert!(!sc.acquired.is_empty());

            // SAFETY: a pool, a buffer and a fence of ours, destroyed below.
            let (pool, cb, fence) = unsafe {
                let pool = d
                    .create_command_pool(
                        &vk::CommandPoolCreateInfo::default()
                            .queue_family_index(dev.family)
                            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                        None,
                    )
                    .unwrap();
                let cb = d
                    .allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(pool)
                            .command_buffer_count(1),
                    )
                    .unwrap()[0];
                let fence = d
                    .create_fence(&vk::FenceCreateInfo::default(), None)
                    .unwrap();
                (pool, cb, fence)
            };
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1);
            let mut early = 0;
            for frame in 0..10u32 {
                if frame == 5 {
                    let held = sc.spare.len();
                    eprintln!("{} images, {held} spare at the resize", sc.images.len());
                    sc.resize(
                        dev,
                        vk::Extent2D {
                            width: 320,
                            height: 240,
                        },
                    )
                    .unwrap();
                    assert_eq!(sc.render_done.len(), sc.images.len());
                    assert!(sc.spare.is_empty());
                }
                early += u32::from(!sc.spare.is_empty());
                let (index, acquired) = match sc.take_spare() {
                    Some(got) => got,
                    None => sc.acquire(dev).unwrap(),
                };
                sc.fill_spare(dev);
                assert!(sc.spare.len() as u64 <= sc.present_ahead_to(sc.spares));
                let image = sc.images[index as usize];
                let barrier = |old, new, src_stage, src, dst_stage, dst| {
                    [vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(src_stage)
                        .src_access_mask(src)
                        .dst_stage_mask(dst_stage)
                        .dst_access_mask(dst)
                        .old_layout(old)
                        .new_layout(new)
                        .image(image)
                        .subresource_range(range)]
                };
                let to_clear = barrier(
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::CLEAR,
                    vk::AccessFlags2::TRANSFER_WRITE,
                );
                let to_present = barrier(
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    vk::PipelineStageFlags2::CLEAR,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    vk::AccessFlags2::NONE,
                );
                let colour = vk::ClearColorValue {
                    float32: [frame as f32 / 10.0, 0.25, 0.5, 1.0],
                };
                let render_done = sc.render_done[index as usize];
                // SAFETY: recording and submitting our buffer; the fence wait
                // below keeps every object alive until the card is done.
                unsafe {
                    d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())
                        .unwrap();
                    d.cmd_pipeline_barrier2(
                        cb,
                        &vk::DependencyInfo::default().image_memory_barriers(&to_clear),
                    );
                    d.cmd_clear_color_image(cb, image, vk::ImageLayout::GENERAL, &colour, &[range]);
                    d.cmd_pipeline_barrier2(
                        cb,
                        &vk::DependencyInfo::default().image_memory_barriers(&to_present),
                    );
                    d.end_command_buffer(cb).unwrap();
                    let wait = [vk::SemaphoreSubmitInfo::default()
                        .semaphore(acquired)
                        .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)];
                    let signal = [vk::SemaphoreSubmitInfo::default()
                        .semaphore(render_done)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
                    let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(cb)];
                    let submit = [vk::SubmitInfo2::default()
                        .wait_semaphore_infos(&wait)
                        .command_buffer_infos(&cbs)
                        .signal_semaphore_infos(&signal)];
                    d.queue_submit2(dev.queue, &submit, fence).unwrap();
                }
                sc.present(dev, dev.queue, index, render_done).unwrap();
                // SAFETY: our fence.
                unsafe {
                    d.wait_for_fences(&[fence], true, u64::MAX).unwrap();
                    d.reset_fences(&[fence]).unwrap();
                }
            }
            assert!(early >= 6, "{early} flips had an image");
            // SAFETY: the queue is idle after this; then everything is ours to free.
            unsafe {
                d.queue_wait_idle(dev.queue).unwrap();
                d.destroy_fence(fence, None);
                d.destroy_command_pool(pool, None);
            }
            sc.destroy(dev);
            // SAFETY: our window, its surface gone.
            unsafe { DestroyWindow(hwnd) };
        }
        k.vvl_check().unwrap();
    }
}
