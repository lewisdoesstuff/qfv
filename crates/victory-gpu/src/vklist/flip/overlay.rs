//! The stats overlay and the compile banner, drawn on the CPU into rings of
//! host-visible buffers.
//!
//! Invariant: a ring buffer is written again only when no queued flip still
//! reads it.

use super::*;

// ---- the stats overlay (Vulkan) ----------------------------------------

/// Host-visible buffers the overlay rotates through: one being written, the
/// others in the air (sized for up to 4x FG with N-2 title frames in flight).
const OVERLAY_RING: usize = 5;

/// A buffer of the overlay's ring and the version of the card
/// (`stats_draw::Overlay::version`) it holds, None if it is new: a buffer
/// that holds the current one is only given the graph's rows.
struct OverlaySlot {
    buf: Arc<OverlayBuf>,
    pub(super) held: Option<u32>,
    /// Wave B: on an HDR10 swapchain, `buf`'s box converted to the
    /// swapchain's PQ texels (`buf` keeps the BGRA8 card, so a slot holding
    /// the current version is still only given the graph's rows); the flip
    /// copies this one.
    pq: Option<Arc<OverlayBuf>>,
    /// Wave B: on an HDR10 swapchain the card is drawn here, in the PC's
    /// cached memory, and converted from here: the ring's buffers are
    /// host-coherent (write-combined) memory, whose reads are uncached
    /// (reading the box back texel by texel cost ~110 ms a present).
    card: Vec<u8>,
    /// The overlay version `card` holds (`held` for `buf`).
    card_held: Option<u32>,
    /// The bytes of `card` that `pq` was last converted from, and how it was
    /// (`None`: it holds nothing yet): only the rows that differ are converted
    /// and written again (`hdr::overlay_fast`).
    shown: Vec<u8>,
    shown_as: Option<ShownAs>,
}

/// How a slot's `pq` was made: the box's pitch, width and height, the
/// swapchain's format, and paper white (its bits).
type ShownAs = (usize, usize, usize, vk::Format, u32);

impl OverlaySlot {
    /// No flip holds the slot's buffers (the ring's handles are the only
    /// ones).
    fn free(&self) -> bool {
        Arc::strong_count(&self.buf) == 1
            && self.pq.as_ref().is_none_or(|p| Arc::strong_count(p) == 1)
    }
}

/// Wave B: the overlay's converter for `format` (an HDR10 swapchain's
/// 10-bit format: PQ at paper white), kept in `slot` and made again when
/// the format changes; `None` for any other format.
fn pq_converter<'a>(
    slot: &'a mut Option<victory_vk::hdr::OverlayPq>,
    _b: &Backend,
    format: vk::Format,
) -> Option<&'a mut victory_vk::hdr::OverlayPq> {
    let paper = victory_vk::hdr::paper_white();
    if slot
        .as_ref()
        .is_none_or(|c| c.format() != format || c.paper_nits().to_bits() != paper.to_bits())
    {
        *slot = victory_vk::hdr::OverlayPq::new(format, paper);
    }
    slot.as_mut()
}

/// The stats overlay under Vulkan: the card (`stats_draw`, drawn on the CPU)
/// and the ring of buffers it is written into. Only the presenting thread
/// takes it.
#[derive(Default)]
struct VkOverlay {
    pub(super) overlay: crate::stats_draw::Overlay,
    ring: Vec<OverlaySlot>,
    /// Wave B: the BGRA8 -> PQ converter on an HDR10 swapchain.
    pq: Option<victory_vk::hdr::OverlayPq>,
    /// Wave B: the converted box, in cached memory, written to the ring's
    /// buffer in one sequential copy.
    scratch: Vec<u8>,
}

static VK_OVERLAY: Mutex<Option<VkOverlay>> = Mutex::new(None);

fn vk_overlay() -> MutexGuard<'static, Option<VkOverlay>> {
    VK_OVERLAY.lock().unwrap_or_else(|e| e.into_inner())
}

/// Starts the stats sampler (once; only a present with the overlay shown gets
/// here, so a run with `VICTORY_STATS=0` has none until F8) and notes this
/// present's frame length into the overlay's ring (`stats::SOURCE`).
pub(super) fn vk_overlay_note() {
    crate::stats::start();
    vk_overlay()
        .get_or_insert_with(VkOverlay::default)
        .overlay
        .note(&crate::stats::SOURCE, crate::stats::shown_generation());
}

/// The stats overlay for this flip, drawn on the CPU into a ring buffer no
/// flight reads (`stats_draw::enabled`: hidden with `VICTORY_STATS=0` or F8,
/// when nothing here runs). None if it is off, the swapchain is not
/// B8G8R8A8 (the overlay's bytes), or no buffer is free. `extent` is the source's size, which the swapchain has
/// (`Backend::present` drops an overlay that does not fit the image).
pub(super) fn vk_overlay_for(b: &Backend, extent: vk::Extent2D) -> Option<FlipOverlay> {
    if !crate::stats_draw::enabled() {
        // Hidden: the compile banner, while there is a wave to show.
        return vk_banner_for(b, extent);
    }
    let level = crate::stats::level();
    // B8G8R8A8 swapchains take the card's bytes; an HDR10 one (Wave B) a
    // PQ copy of them.
    let format = b.swapchain_format()?;
    let ten = victory_vk::hdr::ten_bit(format);
    if !ten
        && !matches!(
            format,
            vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB
        )
    {
        return None;
    }
    // The box is copied onto the swapchain image 1:1 while the picture is
    // blitted to it (scaled when the window is not the source's size). On
    // D3D12 the swap chain is the source's size and the system scales both
    // alike, so a dot is `scale_for(source height)` pixels of the source's
    // rows: the same share of the picture here is that many of the image's
    // rows scaled by the blit's ratio. (Sized by the source alone, a window
    // smaller than the source showed the box too large: a 4 K source in a
    // 1080p window drew dots of 4 pixels, not 2.)
    let image = b.swapchain_extent().unwrap_or(extent);
    let mut config = *crate::stats_draw::Config::get();
    config.corner = crate::stats_draw::live_corner();
    config.scale = Some(overlay_scale(&config, extent, image));
    let mut guard = vk_overlay();
    let v = guard.get_or_insert_with(VkOverlay::default);
    let frame = v.overlay.place(
        &crate::stats::SOURCE,
        &config,
        level,
        (image.width, image.height),
    )?;
    let placed = frame.placed;
    let need = placed.size as u64;
    // A buffer no flip holds (the ring's own handle is the only one); made
    // or made again if the ring has none big enough.
    let new = |buf| OverlaySlot {
        buf,
        held: None,
        pq: None,
        card: Vec::new(),
        card_held: None,
        shown: Vec::new(),
        shown_as: None,
    };
    let slot = match v.ring.iter().position(OverlaySlot::free) {
        Some(i) => {
            if v.ring[i].buf.size() < need {
                v.ring[i] = new(b.overlay_buffer(need).ok()?);
            }
            i
        }
        None if v.ring.len() < OVERLAY_RING => {
            v.ring.push(new(b.overlay_buffer(need).ok()?));
            v.ring.len() - 1
        }
        None => return None,
    };
    // Wave B: on an HDR10 swapchain the card is drawn into the slot's
    // cached copy (`card`), converted to PQ texels (paper white) in
    // `scratch` and copied into the slot's second buffer, which the flip
    // copies. Nothing reads the ring's write-combined memory.
    let (buffer, texels) = if ten {
        let size = placed.size;
        let s = &mut v.ring[slot];
        if s.card.len() < size {
            s.card.resize(size, 0);
            s.card_held = None;
        }
        let prev_card_held = s.card_held;
        let text_ns = v
            .overlay
            .fill(&crate::stats::SOURCE, &mut s.card[..size], prev_card_held);
        let new_version = v.overlay.version();
        s.card_held = Some(new_version);
        crate::stats_draw::Overlay::count(&crate::stats::SOURCE, &frame, text_ns);
        if s.pq.as_ref().is_none_or(|p| p.size() < need) {
            s.pq = Some(b.overlay_buffer(need).ok()?);
            s.shown_as = None;
        }
        let conv = pq_converter(&mut v.pq, b, format)?;
        let (pitch, w, h) = (placed.pitch, placed.width as usize, placed.height as usize);
        let pq = s.pq.as_ref()?;
        if victory_vk::hdr::overlay_fast() {
            // (Taken: a write that fails leaves nothing to rely on.)
            let how = (pitch, w, h, format, conv.paper_nits().to_bits());
            let all = s.shown_as.take() != Some(how) || s.shown.len() != size;
            let row_range = if all || prev_card_held != Some(new_version) {
                Some(0..h)
            } else {
                v.overlay.graph_rows()
            };
            if let Some(rows) = row_range {
                s.shown.resize(size, 0);
                pq.with_bytes(|to| {
                    conv.convert_changed_rows(
                        &s.card[..size],
                        &mut s.shown,
                        all,
                        (pitch, w, h),
                        rows,
                        |at, texels| to[at..at + texels.len()].copy_from_slice(texels),
                    );
                })?;
            }
            s.shown_as = Some(how);
        } else {
            if v.scratch.len() < size {
                v.scratch.resize(size, 0);
            }
            conv.convert(&s.card[..size], &mut v.scratch[..size], pitch, w, h);
            pq.with_bytes(|to| to[..size].copy_from_slice(&v.scratch[..size]))?;
        }
        (pq.clone(), format)
    } else {
        let held = v.ring[slot].held;
        let text_ns = v.ring[slot].buf.with_bytes(|bytes| {
            v.overlay
                .fill(&crate::stats::SOURCE, &mut bytes[..placed.size], held)
        })?;
        v.ring[slot].held = Some(v.overlay.version());
        crate::stats_draw::Overlay::count(&crate::stats::SOURCE, &frame, text_ns);
        (v.ring[slot].buf.clone(), vk::Format::B8G8R8A8_UNORM)
    };
    Some(FlipOverlay {
        buffer,
        offset: 0,
        pitch: placed.pitch as u32,
        x: placed.x,
        y: placed.y,
        width: placed.width,
        height: placed.height,
        inset: placed.inset,
        format: texels,
    })
}

/// The compile banner (`stats_draw::banner`): its wave and its own ring of
/// buffers (the card's ring keeps the card's versions).
#[derive(Default)]
struct VkBanner {
    wave: crate::stats_draw::banner::Wave,
    ring: Vec<Arc<OverlayBuf>>,
    last_busy: usize,
    /// Wave B: the BGRA8 -> PQ converter on an HDR10 swapchain (the pill
    /// is drawn whole each time, so it is converted in place).
    pq: Option<victory_vk::hdr::OverlayPq>,
    /// Wave B: on an HDR10 swapchain the pill is drawn and converted here,
    /// in cached memory, then copied into the ring's write-combined buffer
    /// (never read back from it).
    scratch: Vec<u8>,
}

static VK_BANNER: Mutex<Option<VkBanner>> = Mutex::new(None);

/// The dot size of the overlay's drawings for a flip of a source `extent`
/// onto a swapchain image `image` (`VICTORY_STATS_SCALE`, else from the
/// source's height, scaled by the blit's ratio).
fn overlay_scale(
    config: &crate::stats_draw::Config,
    extent: vk::Extent2D,
    image: vk::Extent2D,
) -> u32 {
    config.scale.unwrap_or_else(|| {
        let dots = u64::from(crate::stats_draw::Layout::scale_for(config, extent.height));
        let rows = u64::from(extent.height.max(1));
        let scaled = (dots * u64::from(image.height) + rows / 2) / rows;
        scaled.clamp(1, 8) as u32
    })
}

/// The compile banner for this flip while the overlay is hidden: None
/// (after a lock, a try-lock of the pool's queue and two atomic loads)
/// unless the pool is in a wave or just ended one.
fn vk_banner_for(b: &Backend, extent: vk::Extent2D) -> Option<FlipOverlay> {
    use crate::stats_draw::banner;
    if !banner::wanted() {
        return None;
    }
    let mut guard = VK_BANNER.lock().unwrap_or_else(|e| e.into_inner());
    let v = guard.get_or_insert_with(VkBanner::default);
    let (busy, built) = crate::vkpipe::compile_load(v.last_busy);
    v.last_busy = busy;
    let say = v.wave.step(
        busy,
        built,
        super::super::not_ready_skips(),
        std::time::Instant::now(),
    )?;
    let format = b.swapchain_format()?;
    let ten = victory_vk::hdr::ten_bit(format);
    if !ten
        && !matches!(
            format,
            vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB
        )
    {
        return None;
    }
    let image = b.swapchain_extent().unwrap_or(extent);
    let t = overlay_scale(crate::stats_draw::Config::get(), extent, image);
    let placed = banner::place(t, image.width, image.height)?;
    let need = placed.size as u64;
    let slot = match v.ring.iter().position(|o| Arc::strong_count(o) == 1) {
        Some(i) => {
            if v.ring[i].size() < need {
                v.ring[i] = b.overlay_buffer(need).ok()?;
            }
            i
        }
        None if v.ring.len() < OVERLAY_RING => {
            v.ring.push(b.overlay_buffer(need).ok()?);
            v.ring.len() - 1
        }
        None => return None,
    };
    // Wave B: on an HDR10 swapchain, the pill's texels as PQ at paper white.
    let conv = if ten {
        Some(pq_converter(&mut v.pq, b, format)?)
    } else {
        None
    };
    if let Some(c) = conv {
        // Drawn on a cleared box (as a new ring buffer is), converted, and
        // written to the ring's buffer in one copy.
        let size = placed.size;
        v.scratch.clear();
        v.scratch.resize(size, 0);
        banner::draw(&mut v.scratch[..size], &placed, &say, t);
        let (w, h) = (placed.width as usize, placed.height as usize);
        c.convert_in_place(&mut v.scratch[..size], placed.pitch, w, h);
        let scratch = &v.scratch;
        v.ring[slot].with_bytes(|bytes| bytes[..size].copy_from_slice(&scratch[..size]))?;
    } else {
        v.ring[slot].with_bytes(|bytes| {
            banner::draw(&mut bytes[..placed.size], &placed, &say, t);
        })?;
    }
    Some(FlipOverlay {
        buffer: v.ring[slot].clone(),
        offset: 0,
        pitch: placed.pitch as u32,
        x: placed.x,
        y: placed.y,
        width: placed.width,
        height: placed.height,
        inset: placed.inset,
        format: if ten {
            format
        } else {
            vk::Format::B8G8R8A8_UNORM
        },
    })
}

/// The card's memory under Vulkan, bytes: (used, budget, shared), read from
/// victory-vk's one `VK_EXT_memory_budget` look: the device-local heaps' use
/// and budget, and the use of the other heaps (the PC's memory the card
/// uses; D3D12's non-local segment). Zeros before there is a backend.
pub(crate) fn vram_bytes() -> (u64, u64, u64) {
    match super::super::active() {
        Some(b) => {
            let (used, budget, shared) = b.vram_mb();
            (used << 20, budget << 20, shared << 20)
        }
        None => (0, 0, 0),
    }
}
