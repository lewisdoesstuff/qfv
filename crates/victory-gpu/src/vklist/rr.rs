//! DLSS Ray Reconstruction on Vulkan (`VICTORY_DLSS_RR=1`, Wave C): the
//! captures RR's guides are made from, and the evaluation.
//!
//! - **G-buffer** ([`Side::rr_targets`]): the title's 6-target pass
//!   (`29/28/28/28/34/28` + depth, the render size) is armed when bound, and
//!   its RT0..2 copied into our set (frame parity) when it ends (the next bind that
//!   names none of them, or Close), stamped on the card. Its targets live in
//!   the alias pool, whose next takeover discards them: they are copied, not
//!   read at the upscale.
//! - **Reflections** ([`Side::rr_on_reflections`], at `71883e40620a567a`):
//!   the camera read from its constant buffer (table 1 + 152 dwords), and
//!   its hit-distance SRV (table 1 + 16) snapshotted into our slot `h & 1`.
//! - **Evaluation** ([`Side::record_rr`], from `record_dlss` when
//!   `streamline::rr::gate` passes): `rr_prep` (`victory_vk::list::
//!   rr_guides`) writes the guides and the bias mask (the title's reactive
//!   and `0x108` masks merged), then `slEvaluateFeature(1001)`.
//!
//! The card picks the freshest copy through the stamps (lists record in
//! another order than they run). Ported from tequila (`recompdev/tequila`,
//! GPL-3.0-or-later; `f53c546`, `544dc3b`, `531b151`: `rr/gbuffer.rs`
//! `record_guarded`, `rrhit.rs` `snapshot_format`, `draw.rs`
//! `observe_rr_dispatch`) and vodka (`skuza-oss/vodka`, GPL-3.0; `779af6e`,
//! `08aa0a4`, `8c65543`: `rr/gbuffer.rs`).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, Weak};

use ash::vk;
use ash::vk::Handle;
use victory_decode::root::Root;
use victory_vk::list::rr_guides as guides;

use super::{Phase, Side, Targets, copies::aspects_of, dlss};
use crate::streamline::rr_images::{self, Img};
use crate::streamline::{self as sl, Upscale, abi, plan, rr};
use crate::vk_tex::TexImage;

/// `VICTORY_RR_CAPTURE_AT_REFLECT` (default ON; `=0` off): re-copy tracked
/// 6-RT G-buffer `RT0..2` once per frame right before the reflection pass so
/// post-G-buffer deferred weathering/wetness UAV writes
/// (`PS_TiledWeathering_WEATHERING_TILETYPE_ID_*`) reach DLSS-RR's guides.
fn capture_at_reflect_on() -> bool {
    crate::toggled!("VICTORY_RR_CAPTURE_AT_REFLECT", on)
}

/// `VICTORY_RR_NO_LUMA_BIAS` (default ON under Beer RR raw reflections, off
/// otherwise; `=0`/`=1` override): suppresses `rr_prep`'s `F_LUMA` fallback so
/// bright 1-spp reflections in wet puddles keep temporal history instead of
/// receiving `BIAS_CURRENT_COLOR_HINT = 0.85`.
fn no_luma_bias_on(frame: u64) -> bool {
    match std::env::var("VICTORY_RR_NO_LUMA_BIAS").ok().as_deref() {
        Some("0" | "off" | "false") => false,
        Some("1" | "on" | "true") => true,
        _ => rr::raw_trace_recent(frame),
    }
}

/// Last 6-RT G-buffer pass's RT0..2 (weak holds so we never extend VRAM life).
#[derive(Clone)]
struct TrackedGb {
    rts: [Weak<TexImage>; 3],
    resources: [usize; 3],
    extent: [u32; 2],
    srgb: bool,
    frame: u64,
}

static LAST_GB: Mutex<Option<TrackedGb>> = Mutex::new(None);

fn note_tracked_gb(
    rts: &[Arc<TexImage>; 3],
    resources: [usize; 3],
    extent: [u32; 2],
    srgb: bool,
    frame: u64,
) {
    *LAST_GB.lock().unwrap_or_else(|e| e.into_inner()) = Some(TrackedGb {
        rts: [
            Arc::downgrade(&rts[0]),
            Arc::downgrade(&rts[1]),
            Arc::downgrade(&rts[2]),
        ],
        resources,
        extent,
        srgb,
        frame,
    });
}

fn tracked_gb() -> Option<TrackedGb> {
    LAST_GB.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// A G-buffer pass armed: its RT0..2 and their title resources, the size,
/// whether RT0 is sRGB.
pub(crate) struct Pending {
    rts: [Arc<TexImage>; 3],
    resources: [usize; 3],
    extent: [u32; 2],
    srgb: bool,
}

/// Bytes of one record in the title's view heap.
const RECORD: u64 = 32;

/// The formats a hit snapshot is taken of (tequila's `snapshot_format`).
fn hit_format_ok(f: vk::Format) -> bool {
    matches!(
        f,
        vk::Format::R16G16B16A16_SFLOAT | vk::Format::R16_SFLOAT | vk::Format::R32_SFLOAT
    )
}

/// Whether a colour format has an alpha channel (the `0x108` mask's `w`).
pub(super) fn has_alpha(f: vk::Format) -> bool {
    use vk::Format as F;
    matches!(
        f,
        F::R8G8B8A8_UNORM
            | F::R8G8B8A8_SRGB
            | F::R8G8B8A8_SNORM
            | F::R8G8B8A8_UINT
            | F::B8G8R8A8_UNORM
            | F::B8G8R8A8_SRGB
            | F::R16G16B16A16_SFLOAT
            | F::R16G16B16A16_UNORM
            | F::R16G16B16A16_SNORM
            | F::R32G32B32A32_SFLOAT
            | F::A2B10G10R10_UNORM_PACK32
            | F::A2R10G10B10_UNORM_PACK32
            | F::A1R5G5B5_UNORM_PACK16
            | F::B5G5R5A1_UNORM_PACK16
            | F::R4G4B4A4_UNORM_PACK16
            | F::B4G4R4A4_UNORM_PACK16
    )
}

/// The title's `0x108` (transparency and composition) mask is there and is
/// not the reactive mask itself.
pub(super) fn transparency_distinct(up: &Upscale) -> bool {
    let t = up.resources[sl::TRANSPARENCY].0;
    t != 0 && t != up.resources[sl::REACTIVE].0
}

/// A whole-image barrier between two layouts (colour), everything ordered.
fn color_barrier(
    image: vk::Image,
    from: vk::ImageLayout,
    to: vk::ImageLayout,
) -> vk::ImageMemoryBarrier2<'static> {
    dlss::image_barrier(image, vk::ImageAspectFlags::COLOR, from, to)
}

/// Everything before, done and seen by copies.
fn before_copies() -> vk::MemoryBarrier2<'static> {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    vk::MemoryBarrier2::default()
        .src_stage_mask(S::ALL_COMMANDS)
        .src_access_mask(A::MEMORY_WRITE)
        .dst_stage_mask(S::COPY)
        .dst_access_mask(A::TRANSFER_READ | A::TRANSFER_WRITE)
}

impl Side {
    /// A bind of `n` colour targets (`t`, their images `colors`) is about to
    /// take effect: an armed G-buffer pass none of whose targets it names
    /// ends here (its copy is recorded); a bind that is the G-buffer pass
    /// arms it (an armed one of other images is copied first).
    pub(super) fn rr_targets(&mut self, n: usize, t: &Targets, colors: &[Arc<TexImage>]) {
        if let Some(p) = &self.rr_pending {
            let names = p
                .rts
                .iter()
                .any(|r| colors.iter().any(|c| c.image == r.image));
            if !names {
                let p = self.rr_pending.take().expect("armed");
                self.record_gbuffer_copy(p);
            }
        }
        if !sl::rr_armed() || t.bad {
            return;
        }
        let gbuffer = n == 6
            && t.notes.len() == 6
            && colors.len() == 6
            && t.depth.is_some()
            && t.notes.iter().map(|n| n.dxgi).eq(rr::GBUFFER_FORMATS)
            && t.notes.iter().all(|n| n.extent == t.notes[0].extent)
            && t.colors[..3]
                .iter()
                .all(|c| c.mip == 0 && c.first_layer == 0)
            && colors[..3]
                .iter()
                .all(|c| c.desc.samples == vk::SampleCountFlags::TYPE_1)
            && rr::size_plausible([t.notes[0].extent.0, t.notes[0].extent.1]);
        if !gbuffer {
            return;
        }
        let extent = [t.notes[0].extent.0, t.notes[0].extent.1];
        let rts = [colors[0].clone(), colors[1].clone(), colors[2].clone()];
        let resources = [
            t.notes[0].resource,
            t.notes[1].resource,
            t.notes[2].resource,
        ];
        let srgb = t.notes[0].dxgi == 29;
        note_tracked_gb(&rts, resources, extent, srgb, crate::frame::current());
        let p = Pending {
            rts,
            resources,
            extent,
            srgb,
        };
        sl::once!(
            info,
            width = extent[0],
            height = extent[1],
            formats = ?t.notes.iter().map(|n| n.dxgi).collect::<Vec<_>>(),
            srgb = p.srgb,
            rt0 = ?colors[0].format,
            "DLSS RR: the G-buffer pass found (6 targets + depth); its RT0..2 are copied when it ends"
        );
        if let Some(old) = self.rr_pending.take() {
            let same = old.rts.iter().zip(&p.rts).all(|(a, b)| a.image == b.image);
            if !same {
                self.record_gbuffer_copy(old);
            }
        }
        self.rr_pending = Some(p);
    }

    /// The armed G-buffer pass's RT0..2 copied into our set of this frame (raw
    /// bits: an sRGB RT0 stays encoded) and stamped on the card.
    pub(super) fn record_gbuffer_copy(&mut self, p: Pending) {
        // A pass armed before RR was turned off: its images are gone.
        if !sl::rr_armed() || self.failed.is_some() || !matches!(self.phase, Phase::Open(_)) {
            return;
        }
        let b = self.b;
        let imgs = match rr_images::rr_images(b, p.extent) {
            Ok(i) => i,
            Err(why) => {
                sl::once!(warn, "DLSS RR: no images for the G-buffer copies: {why}");
                return;
            }
        };
        let Some(state) = rr_images::state(b) else {
            return;
        };
        if p.rts.iter().any(|r| {
            r.desc.extent.width < p.extent[0]
                || r.desc.extent.height < p.extent[1]
                || aspects_of(r.format) != vk::ImageAspectFlags::COLOR
        }) {
            sl::once!(
                warn,
                "DLSS RR: a G-buffer target is smaller than its pass or not colour; not copied"
            );
            return;
        }
        let k = rr::next_copy();
        // Run 2420 (vcd-wavec-rr): the title draws its G-buffer from ~9
        // lists a frame, each ending in a copy of what is drawn so far.
        // All of a frame's copies go to one set (the frame's parity), so
        // the last to run (the whole G-buffer) is what the set holds
        // whatever order the lists were recorded in; the next frame's go
        // to the other, which this frame's evaluation does not read.
        let set = (crate::frame::current() & 1) as usize;
        let generation = rr::gb_gen(p.extent, p.srgb);
        // The pool must see our read of its targets now.
        for &r in &p.resources {
            super::alias_read_note(&mut self.alias, &mut self.holds, r);
        }
        let Phase::Open(rec) = &mut self.phase else {
            return;
        };
        let dev = &b.dev;
        let before = [before_copies()];
        let layer = vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .layer_count(1);
        let region = [vk::ImageCopy::default()
            .src_subresource(layer)
            .dst_subresource(layer)
            .extent(vk::Extent3D {
                width: p.extent[0],
                height: p.extent[1],
                depth: 1,
            })];
        let at = if set == 0 {
            guides::STATE_GB_A
        } else {
            guides::STATE_GB_B
        };
        let done = rec.external_foreign_tagged(victory_vk::list::card_time::DLSS_RR, |cb| {
            // SAFETY: a recording command buffer outside a pass; the
            // title's targets (held by this list) and our set images in
            // GENERAL; regions inside both.
            unsafe {
                dev.device.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().memory_barriers(&before),
                );
                for (rt, dst) in p.rts.iter().zip(&imgs.gb[set]) {
                    dev.device.cmd_copy_image(
                        cb,
                        rt.image,
                        vk::ImageLayout::GENERAL,
                        dst.image,
                        vk::ImageLayout::GENERAL,
                        &region,
                    );
                }
            }
            guides::record_stamp(dev, cb, state.buffer, at, k, generation);
        });
        if done.is_none() {
            return;
        }
        rr::note_copy(rr::GbNote {
            k,
            set: set as u32,
            extent: p.extent,
            srgb: p.srgb,
            frame: crate::frame::current(),
            generation,
        });
        rr::note_queue(
            rr::Q_GBUFFER,
            self.queue as u32,
            b.dev.queues.compute_apart(),
        );
        self.rr_keep.push(imgs);
    }

    /// The view the title's record at `table + dwords` holds, if it is
    /// inside a bound view heap (`kind`: 0 graphics, 1 compute).
    fn rr_view_at_kind(
        &self,
        kind: usize,
        table: usize,
        dwords: u64,
    ) -> Option<crate::descriptor::View> {
        let Some(&Root::Table(t)) = self.roots[kind].get(table) else {
            return None;
        };
        let at = t.wrapping_add(dwords * 4);
        super::view_table(&self.heaps, t)?;
        super::view_table(&self.heaps, at.wrapping_add(RECORD - 1))?;
        crate::descriptor::view(at)
    }

    fn rr_view_at(&self, table: usize, dwords: u64) -> Option<crate::descriptor::View> {
        self.rr_view_at_kind(1, table, dwords)
    }

    /// Reads the camera from the drawn raw-reflection trace pass when Beer RR
    /// skips the title's spatial/temporal resolve (`71883e40620a567a`).
    pub(super) fn rr_on_draw(&mut self) {
        if !sl::rr_armed() || self.failed.is_some() || !matches!(self.phase, Phase::Open(_)) {
            return;
        }
        let shaders = crate::pipeline::shaders_of(self.pipeline as crate::object::This);
        let (Some(vs), Some(ps)) = (shaders.first(), shaders.get(1)) else {
            return;
        };
        if !vs.hash.starts_with(rr::RAW_TRACE_VERTEX)
            || !rr::RAW_TRACE_PIXELS.iter().any(|p| ps.hash.starts_with(p))
        {
            return;
        }
        let frame = crate::frame::current();
        rr::note_raw_trace(frame);
        if let Some(v) = self.read_view_from(
            0,
            rr::RAW_TRACE_VIEW_TABLE,
            rr::RAW_TRACE_VIEW_DWORDS,
            frame,
            "drawn raw reflection trace",
        ) {
            rr::publish_view(v);
            if crate::streamline::fg::taking() {
                crate::streamline::fg::note_view(v);
            }
        }
        if capture_at_reflect_on() {
            self.rr_copy_gb_at_reflect(frame, "drawn raw reflection trace");
        }
        static LAST_RAW_HIT_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        if LAST_RAW_HIT_FRAME.swap(frame, Relaxed) != frame {
            self.flush_deferred();
            if self.failed.is_none() && matches!(self.phase, Phase::Open(_)) {
                self.rr_snapshot_hits_from(
                    frame,
                    0,
                    rr::RAW_TRACE_HIT_TABLE,
                    rr::RAW_TRACE_HIT_DWORDS,
                );
            }
        }
    }

    /// Re-copies the tracked 6-RT G-buffer `RT0..2` once per frame right before
    /// the reflection pass so post-G-buffer deferred weathering/wetness UAV
    /// writes (`PS_TiledWeathering_WEATHERING_TILETYPE_ID_*`) are included in
    /// DLSS-RR's albedo/roughness/normal guides.
    fn rr_copy_gb_at_reflect(&mut self, frame: u64, source: &'static str) {
        static LAST_GB_REFLECT_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        if LAST_GB_REFLECT_FRAME.swap(frame, Relaxed) == frame {
            return;
        }
        let Some(gb) = tracked_gb() else {
            return;
        };
        if frame.saturating_sub(gb.frame) > 1 {
            return;
        }
        let (Some(r0), Some(r1), Some(r2)) = (
            gb.rts[0].upgrade(),
            gb.rts[1].upgrade(),
            gb.rts[2].upgrade(),
        ) else {
            return;
        };
        self.flush_deferred();
        sl::once!(
            info,
            source,
            width = gb.extent[0],
            height = gb.extent[1],
            "DLSS RR: capturing post-weathering G-buffer RT0..2 at reflection pass"
        );
        self.record_gbuffer_copy(Pending {
            rts: [r0, r1, r2],
            resources: gb.resources,
            extent: gb.extent,
            srgb: gb.srgb,
        });
    }

    /// At the reflections' resolve (`71883e40620a567a`): the camera of this
    /// frame read from its constant buffer, and its hit-distance texture's
    /// active region snapshotted into our slot `h & 1` (stamped).
    pub(super) fn rr_on_reflections(&mut self) {
        self.flush_deferred();
        if self.failed.is_some() || !matches!(self.phase, Phase::Open(_)) {
            return;
        }
        let frame = crate::frame::current();
        if let Some(v) = self.read_view(frame) {
            rr::publish_view(v);
            if crate::streamline::fg::taking() {
                crate::streamline::fg::note_view(v);
            }
        }
        if capture_at_reflect_on() {
            self.rr_copy_gb_at_reflect(frame, "reflections resolve");
        }
        self.rr_snapshot_hits_from(frame, 1, rr::HIT_TABLE, rr::HIT_DWORDS);
    }

    /// DLSS Frame Generation without RR: the reflections' camera only.
    pub(super) fn fg_on_reflections(&mut self) {
        self.flush_deferred();
        if self.failed.is_some() || !matches!(self.phase, Phase::Open(_)) {
            return;
        }
        if let Some(v) = self.read_view(crate::frame::current()) {
            crate::streamline::fg::note_view(v);
        }
    }

    /// The camera of the reflections' view block, read at frame `frame`.
    fn read_view(&mut self, frame: u64) -> Option<rr::RrView> {
        self.read_view_from(
            1,
            rr::VIEW_TABLE,
            rr::VIEW_DWORDS,
            frame,
            "reflections' resolve",
        )
    }

    /// Reads and validates a 120-word view block from root `kind` (`0` gfx,
    /// `1` compute), `table`, and `dwords`.
    fn read_view_from(
        &mut self,
        kind: usize,
        table: usize,
        dwords: u64,
        frame: u64,
        source: &'static str,
    ) -> Option<rr::RrView> {
        let mut out = None;
        match self.rr_view_at_kind(kind, table, dwords) {
            Some(crate::descriptor::View::Constant(addr, size))
                if size as usize >= rr::VIEW_WORDS * 4 && addr != 0 =>
            {
                let mut bytes = [0u8; rr::VIEW_WORDS * 4];
                if crate::title_mem::read_into(addr as usize as *const u8, &mut bytes) {
                    let words: Vec<u32> = bytes
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    match rr::RrView::of_constants(&words) {
                        Ok(v) => {
                            sl::once!(
                                info,
                                source,
                                words = ?words,
                                "DLSS RR: the first camera accepted (view block, 120 words)"
                            );
                            out = Some(rr::RrView { frame, ..v });
                        }
                        Err(why) => {
                            sl::once!(
                                warn,
                                source,
                                words = ?words,
                                "DLSS RR: a camera refused ({why}): this frame runs SR"
                            );
                        }
                    }
                }
            }
            other => {
                sl::once!(
                    warn,
                    source,
                    view = ?other.map(|v| format!("{v:?}").chars().take(80).collect::<String>()),
                    "DLSS RR: the view block is not a constant view of 480 bytes"
                );
            }
        }
        out
    }

    /// The hit-distance snapshot of [`Self::rr_on_reflections`] (`kind=1`,
    /// compute table 1 + 16) or [`Self::rr_on_draw`] (`kind=0`, graphics table
    /// 1 + 56 under Beer RR).
    fn rr_snapshot_hits_from(&mut self, frame: u64, kind: usize, table: usize, dwords: u64) {
        let b = self.b;
        let Some(view) = self.rr_view_at_kind(kind, table, dwords) else {
            return;
        };
        let resource = view.resources()[0];
        let Some(tex) = crate::vkdesc::texture_of(&view) else {
            return;
        };
        let held = super::Held::new(&tex);
        let src = held.snap.clone();
        if !hit_format_ok(src.format) {
            sl::once!(
                warn,
                format = ?src.format,
                "DLSS RR: the hit-distance texture is not RGBA16F, R16F or R32F; no snapshots"
            );
            return;
        }
        if aspects_of(src.format) != vk::ImageAspectFlags::COLOR
            || src.desc.samples != vk::SampleCountFlags::TYPE_1
        {
            return;
        }
        let extent = [src.desc.extent.width, src.desc.extent.height];
        // The active region: compute table 0 + 1032 dwords, `[w, h]` as f32
        // (reflections resolve only; Beer RR raw trace covers full render res).
        let active = if kind == 1 {
            match self.rr_view_at(rr::ACTIVE_TABLE, rr::ACTIVE_DWORDS) {
                Some(crate::descriptor::View::Constant(addr, size)) if size >= 8 && addr != 0 => {
                    let mut wh = [0u8; 8];
                    crate::title_mem::read_into(addr as usize as *const u8, &mut wh).then(|| {
                        [
                            f32::from_le_bytes([wh[0], wh[1], wh[2], wh[3]]),
                            f32::from_le_bytes([wh[4], wh[5], wh[6], wh[7]]),
                        ]
                    })
                }
                _ => None,
            }
        } else {
            None
        };
        let integral = |v: f32, max: u32| {
            v.is_finite() && v >= 1.0 && (v - v.round()).abs() < 1e-3 && v.round() as u32 <= max
        };
        let active = match active {
            Some([w, h]) if integral(w, extent[0]) && integral(h, extent[1]) => {
                [w.round() as u32, h.round() as u32]
            }
            _ => {
                // Tequila's fallback: a source of half the render size is
                // all active. Under Beer RR (`VICTORY_DLSS_RR_RAW=1`),
                // reflections trace at full render size, so accept that too.
                let render = rr::render_size();
                if render.is_some_and(|r| {
                    r == extent || (r[0] == extent[0] * 2 && r[1] == extent[1] * 2)
                }) {
                    extent
                } else {
                    sl::once!(
                        info,
                        ?extent,
                        ?render,
                        "DLSS RR: the hit texture's active region is not known; no snapshot (64 m)"
                    );
                    return;
                }
            }
        };
        let hits = match rr_images::hit_images(b, src.format, extent) {
            Ok(h) => h,
            Err(why) => {
                sl::once!(warn, "DLSS RR: no hit snapshot slots: {why}");
                return;
            }
        };
        let Some(state) = rr_images::state(b) else {
            return;
        };
        let h = rr::next_hit();
        let slot = (h & 1) as usize;
        let generation = rr::hit_gen(src.format.as_raw(), extent, active);
        super::alias_read_note(&mut self.alias, &mut self.holds, resource);
        if !self.holds.iter().any(|x| Arc::ptr_eq(&x.snap, &held.snap)) {
            self.holds.push(held);
        }
        let Phase::Open(rec) = &mut self.phase else {
            return;
        };
        let dev = &b.dev;
        let before = [before_copies()];
        let layer = vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .layer_count(1);
        let region = [vk::ImageCopy::default()
            .src_subresource(layer)
            .dst_subresource(layer)
            .extent(vk::Extent3D {
                width: active[0],
                height: active[1],
                depth: 1,
            })];
        let at = if slot == 0 {
            guides::STATE_HIT_A
        } else {
            guides::STATE_HIT_B
        };
        let dst = hits.slots[slot].image;
        let done = rec.external_foreign_tagged(victory_vk::list::card_time::DLSS_RR, |cb| {
            // SAFETY: a recording command buffer outside a pass; the title's
            // texture (held) and our slot in GENERAL, the region inside both.
            unsafe {
                dev.device.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().memory_barriers(&before),
                );
                dev.device.cmd_copy_image(
                    cb,
                    src.image,
                    vk::ImageLayout::GENERAL,
                    dst,
                    vk::ImageLayout::GENERAL,
                    &region,
                );
            }
            guides::record_stamp(dev, cb, state.buffer, at, h, generation);
        });
        if done.is_none() {
            return;
        }
        sl::once!(
            info,
            format = ?src.format,
            ?extent,
            ?active,
            "DLSS RR: the first hit-distance snapshot"
        );
        rr::note_hit(rr::HitNote {
            h,
            slot: slot as u32,
            active,
            frame,
            generation,
        });
        rr::note_queue(rr::Q_HIT, self.queue as u32, b.dev.queues.compute_apart());
        self.rr_keep.push(hits);
    }

    /// DLSS Ray Reconstruction records the upscaling `up` here with the
    /// inputs the gate found (`ri`): `rr_prep` writes the guides and the bias
    /// mask, then `slEvaluateFeature(1001)`. An error leaves the list as it
    /// was for SR (at most our dispatch more).
    pub(super) fn record_rr(
        &mut self,
        up: &Upscale,
        ri: &rr::RrInputs,
    ) -> Result<(), &'static str> {
        self.flush_deferred();
        if self.failed.is_some() {
            return Err("the list's recording had failed");
        }
        let b = self.b;
        let cam = &up.camera;
        let reactive = up.resources[sl::REACTIVE].0 != 0 && sl::reactive_on();
        let transparency = transparency_distinct(up);
        let wanted = |i: usize| match i {
            sl::COLOUR | sl::DEPTH | sl::MOTION | sl::OUTPUT => true,
            sl::EXPOSURE => sl::used(up, i),
            sl::REACTIVE => reactive,
            sl::TRANSPARENCY => transparency,
            _ => false,
        };
        let snaps = self.upscale_textures(up, wanted)?;
        let get = |i: usize| snaps[i].as_ref();
        let out = get(sl::OUTPUT).ok_or("no output")?;
        let render = cam.render;
        let ins_kinds = [
            (sl::COLOUR, abi::BUFFER_SCALING_INPUT_COLOR, render),
            (sl::DEPTH, abi::BUFFER_DEPTH, render),
            (sl::MOTION, abi::BUFFER_MOTION_VECTORS, cam.motion_size()),
            (sl::EXPOSURE, abi::BUFFER_EXPOSURE, [1, 1]),
        ];
        let read = [
            sl::COLOUR,
            sl::DEPTH,
            sl::MOTION,
            sl::EXPOSURE,
            sl::REACTIVE,
            sl::TRANSPARENCY,
        ];
        for &i in &read {
            let Some(t) = get(i) else {
                continue;
            };
            if t.first_level != 0 || t.desc.samples != vk::SampleCountFlags::TYPE_1 {
                return Err("an RR input is multisampled or lacks its first level");
            }
            if Arc::ptr_eq(t, out) || t.image == out.image {
                return Err("an input of the upscaling is its output");
            }
            if !t.desc.usage.contains(vk::ImageUsageFlags::SAMPLED) {
                return Err("an input of the upscaling cannot be sampled");
            }
        }
        for &(i, _, size) in &ins_kinds {
            if let Some(t) = get(i)
                && (t.desc.extent.width < size[0] || t.desc.extent.height < size[1])
            {
                return Err("an upscaling texture is smaller than the size it is to cover");
            }
        }
        if out.desc.extent.width < cam.output[0] || out.desc.extent.height < cam.output[1] {
            return Err("the output is smaller than the output size");
        }
        let scratch = if dlss::packs_rgb9e5(b, out)? {
            Some(sl::record::scratch(b, out, self.queue)?)
        } else if aspects_of(out.format) != vk::ImageAspectFlags::COLOR
            || !out.desc.usage.contains(vk::ImageUsageFlags::STORAGE)
            || !dlss::format_can(b, out.format, vk::FormatFeatureFlags::STORAGE_IMAGE)
        {
            return Err("the upscaling's output cannot be written by a shader");
        } else {
            None
        };
        let packed_view = match scratch {
            Some(_) => Some(sl::record::view_as(
                b,
                out,
                vk::Format::R32_UINT,
                vk::ImageAspectFlags::COLOR,
                vk::ImageUsageFlags::STORAGE,
            )?),
            None => None,
        };
        // Ours: the guides, the bias mask, the snapshot slots, the state.
        let imgs = rr_images::rr_images(b, render)?;
        let bias = rr_images::bias_image(b, render)?;
        let state = rr_images::state(b).ok_or("no RR state buffer")?;
        let hits = ri.hit.and_then(|_| rr_images::current_hit());
        // The title's inputs rr_prep and RR read (each a sampled view).
        let sampled = |t: &Arc<TexImage>| -> Result<vk::ImageView, &'static str> {
            let a = aspects_of(t.format);
            let a = if a.contains(vk::ImageAspectFlags::DEPTH) {
                vk::ImageAspectFlags::DEPTH
            } else {
                a
            };
            sl::record::view(b, t, a, vk::ImageUsageFlags::SAMPLED)
        };
        let colour_view = sampled(get(sl::COLOUR).ok_or("no colour")?)?;
        let depth_view = sampled(get(sl::DEPTH).ok_or("no depth")?)?;
        let reactive_view = match get(sl::REACTIVE) {
            Some(t) if reactive => Some(sampled(t)?),
            _ => None,
        };
        let (transp_view, transp_alpha, transp_extent) = match get(sl::TRANSPARENCY) {
            Some(t) if transparency => (
                Some(sampled(t)?),
                has_alpha(t.format),
                [t.desc.extent.width, t.desc.extent.height],
            ),
            _ => (None, false, [1, 1]),
        };
        let reactive_extent =
            get(sl::REACTIVE).map_or([1, 1], |t| [t.desc.extent.width, t.desc.extent.height]);
        // Inputs read here: noted as the barriers note reads (the alias pool).
        for &i in &read {
            if get(i).is_some() {
                super::alias_read_note(&mut self.alias, &mut self.holds, up.resources[i].0);
            }
        }
        self.upscale_written(
            up.resources[sl::OUTPUT].0,
            out,
            crate::vk_alias_own::kind::UAV,
        )?;

        let dummy = imgs.dummy.view;
        let o = cam.planes_in_order();
        let far = if o.far.is_finite() && o.far < 1e30 && o.far > o.near {
            o.far
        } else {
            f32::MAX / 4.0
        };
        let v = &ri.view;
        let mut flags = guides::F_CAMERA | guides::F_DEPTH;
        if cam.depth_inverted() {
            flags |= guides::F_DEPTH_INV;
        }
        if ri.gb.srgb {
            flags |= guides::F_SRGB;
        }
        if reactive_view.is_some() {
            flags |= guides::F_REACTIVE;
        }
        if transp_view.is_some() {
            flags |= guides::F_TRANSP;
            if transp_alpha {
                flags |= guides::F_TRANSP_ALPHA;
            }
        }
        if reactive_view.is_none()
            && transp_view.is_none()
            && !no_luma_bias_on(crate::frame::current())
        {
            flags |= guides::F_LUMA;
        }
        if cam.reset || hits.is_none() {
            flags |= guides::F_NO_HIT;
        }
        let eval = rr::next_eval();
        let push = guides::RrPush {
            size: render,
            hit_size: match (&hits, ri.hit) {
                (Some(_), Some(h)) => h.active,
                _ => [0, 0],
            },
            r_max: reactive_extent.map(|v| v.saturating_sub(1)),
            t_max: transp_extent.map(|v| v.saturating_sub(1)),
            right_sx: [v.vtw[0][0], v.vtw[0][1], v.vtw[0][2], v.scale[0]],
            up_sy: [v.vtw[1][0], v.vtw[1][1], v.vtw[1][2], v.scale[1]],
            back_near: [v.vtw[2][0], v.vtw[2][1], v.vtw[2][2], o.near],
            far_plane: far,
            flags,
            eval,
            gens: (ri.gb.generation & 0xffff) | ((ri.hit_gen & 0xffff) << 16),
            hold: if cam.reset { 0 } else { sl::rr_hold() },
        };
        let binds = guides::RrPrepBinds {
            gb: [
                [imgs.gb[0][0].view, imgs.gb[0][1].view, imgs.gb[0][2].view],
                [imgs.gb[1][0].view, imgs.gb[1][1].view, imgs.gb[1][2].view],
            ],
            hit: match &hits {
                Some(h) => [h.slots[0].view, h.slots[1].view],
                None => [dummy, dummy],
            },
            depth: depth_view,
            color: colour_view,
            reactive: reactive_view.unwrap_or(dummy),
            transparency: transp_view.unwrap_or(dummy),
            albedo: imgs.albedo.view,
            specular: imgs.specular.view,
            normals: imgs.normals.view,
            hit_out: imgs.hit_out.view,
            bias: bias.img.view,
            state: state.buffer,
        };

        // The resources and tags DLSS-RR is given.
        let mut resources: Vec<(abi::Resource, u32, [u32; 2])> = Vec::new();
        let mut formats = Vec::new();
        for &(i, kind, size) in &ins_kinds {
            let Some(t) = get(i) else {
                continue;
            };
            let view = sampled(t)?;
            formats.push(t.format.as_raw());
            resources.push((
                title_resource(t, view, plan::LAYOUT_SHADER_READ_ONLY),
                kind,
                size,
            ));
        }
        let ours: [(&Img, u32); 5] = [
            (&bias.img, abi::BUFFER_BIAS_CURRENT_COLOR_HINT),
            (&imgs.albedo, abi::BUFFER_ALBEDO),
            (&imgs.specular, abi::BUFFER_SPECULAR_ALBEDO),
            (&imgs.normals, abi::BUFFER_NORMAL_ROUGHNESS),
            (&imgs.hit_out, abi::BUFFER_SPECULAR_HIT_DISTANCE),
        ];
        for &(img, kind) in &ours {
            formats.push(img.format.as_raw());
            resources.push((
                our_resource(img, plan::LAYOUT_SHADER_READ_ONLY),
                kind,
                render,
            ));
        }
        match &scratch {
            Some(s) => {
                formats.push(sl::record::Scratch::FORMAT.as_raw());
                resources.push((
                    abi::Resource::vk_image(
                        s.image.as_raw(),
                        s.memory.as_raw(),
                        s.view.as_raw(),
                        plan::LAYOUT_GENERAL,
                        s.extent,
                        sl::record::Scratch::FORMAT.as_raw() as u32,
                        1,
                        1,
                        0,
                        sl::record::Scratch::USAGE.as_raw(),
                    ),
                    abi::BUFFER_SCALING_OUTPUT_COLOR,
                    cam.output,
                ));
            }
            None => {
                let view = sl::record::view(
                    b,
                    out,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageUsageFlags::STORAGE,
                )?;
                formats.push(out.format.as_raw());
                resources.push((
                    title_resource(out, view, plan::LAYOUT_GENERAL),
                    abi::BUFFER_SCALING_OUTPUT_COLOR,
                    cam.output,
                ));
            }
        }

        // Layouts for the evaluation and back: the title's inputs (each
        // image once) and our five.
        let read_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        let mut ins: Vec<vk::ImageMemoryBarrier2<'static>> = Vec::new();
        let mut outs: Vec<vk::ImageMemoryBarrier2<'static>> = Vec::new();
        for &(i, _, _) in &ins_kinds {
            let Some(t) = get(i) else {
                continue;
            };
            if ins.iter().any(|m| m.image == t.image) {
                continue;
            }
            ins.push(dlss::layout_barrier(
                t,
                vk::ImageLayout::GENERAL,
                read_layout,
            ));
            outs.push(dlss::layout_barrier(
                t,
                read_layout,
                vk::ImageLayout::GENERAL,
            ));
        }
        for &(img, _) in &ours {
            ins.push(color_barrier(
                img.image,
                vk::ImageLayout::GENERAL,
                read_layout,
            ));
            outs.push(color_barrier(
                img.image,
                read_layout,
                vk::ImageLayout::GENERAL,
            ));
        }
        if let Some(s) = &scratch {
            ins.push(dlss::scratch_barrier(s));
        }

        let id = sl::next_id();
        let p = sl::prepare_rr(cam, &ri.view, up.pre_exposure, cam.reset, id).map_err(|why| {
            sl::once!(warn, "DLSS RR: an upscaling was left to SR: {why}");
            "DLSS RR's options or constants were refused"
        })?;
        if !sl::used(up, sl::EXPOSURE) {
            sl::once!(
                info,
                "DLSS RR: the title's upscaler asks for auto exposure; RR has none and runs on the pre-exposure alone (compare its brightness with SR's)"
            );
        }
        let mut tags: Vec<abi::ResourceTag> = resources
            .iter_mut()
            .map(|(r, kind, size)| {
                abi::ResourceTag::new(
                    r,
                    *kind,
                    abi::VALID_UNTIL_EVALUATE,
                    abi::Extent::sized(*size),
                )
            })
            .collect();
        let mut inputs: Vec<*const abi::BaseStructure> = vec![std::ptr::from_ref(&p.viewport.base)];
        inputs.extend(tags.iter_mut().map(|t| std::ptr::from_ref(&t.base)));

        let queue = self.queue as u32;
        let Phase::Open(rec) = &mut self.phase else {
            return Err("the list is not recording");
        };
        let dev = &b.dev;
        let prep = [{
            use vk::AccessFlags2 as A;
            use vk::PipelineStageFlags2 as S;
            vk::MemoryBarrier2::default()
                .src_stage_mask(S::ALL_COMMANDS)
                .src_access_mask(A::MEMORY_WRITE | A::MEMORY_READ)
                .dst_stage_mask(S::COMPUTE_SHADER)
                .dst_access_mask(
                    A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE,
                )
        }];
        let full = [dlss::full_barrier()];
        let pack = [dlss::before_packing()];
        let out_size = vk::Extent2D {
            width: out.desc.extent.width,
            height: out.desc.extent.height,
        };
        let (prepared, code, packed) = rec
            .external_foreign_tagged(victory_vk::list::card_time::DLSS_RR, |cb| {
                // SAFETY: a recording command buffer; barriers of live images.
                unsafe {
                    dev.device.cmd_pipeline_barrier2(
                        cb,
                        &vk::DependencyInfo::default().memory_barriers(&prep),
                    )
                };
                if !guides::record_rr_prep(dev, cb, &binds, &push) {
                    return (false, -1, false);
                }
                // SAFETY: as above.
                unsafe {
                    dev.device.cmd_pipeline_barrier2(
                        cb,
                        &vk::DependencyInfo::default()
                            .memory_barriers(&full)
                            .image_memory_barriers(&ins),
                    )
                };
                let code = sl::evaluate(&p, &inputs, cb.as_raw());
                let evaluated = code == abi::RESULT_OK || code == abi::RESULT_WARN_OUT_OF_VRAM;
                let mut packed = false;
                if evaluated && let (Some(s), Some(dst)) = (&scratch, packed_view) {
                    // SAFETY: as above.
                    unsafe {
                        dev.device.cmd_pipeline_barrier2(
                            cb,
                            &vk::DependencyInfo::default().memory_barriers(&pack),
                        )
                    };
                    packed = victory_vk::list::rgb9e5::record_rgb9e5_pack(
                        &b.dev, cb, s.view, dst, out_size,
                    );
                }
                // Every image back in GENERAL, everything written seen.
                // SAFETY: as above.
                unsafe {
                    dev.device.cmd_pipeline_barrier2(
                        cb,
                        &vk::DependencyInfo::default()
                            .memory_barriers(&full)
                            .image_memory_barriers(&outs),
                    )
                };
                (true, code, packed)
            })
            .ok_or("the list's recording had failed")?;
        if !prepared {
            return Err("the rr_prep program was not recorded");
        }
        if code != abi::RESULT_OK && code != abi::RESULT_WARN_OUT_OF_VRAM {
            sl::once!(
                warn,
                code,
                result = abi::result_name(code),
                "DLSS RR: slEvaluateFeature(1001) failed; SR runs"
            );
            return Err("slEvaluateFeature (RR) failed");
        }
        if scratch.is_some() && !packed {
            return Err("the R9G9B9E5 packing was not recorded");
        }
        rr::note_queue(rr::Q_EVAL, queue, b.dev.queues.compute_apart());
        sl::recorded(up, &p, code, &formats);
        drop(p);
        sl::rr_say_state(cam.output);
        rr::say_counters(state.counters());
        sl::once!(
            info,
            reactive = reactive_view.is_some(),
            transparency = transp_view.is_some(),
            transparency_alpha = transp_alpha,
            luma_fallback = flags & guides::F_LUMA != 0,
            hit_snapshots = hits.is_some(),
            hold = push.hold,
            "DLSS RR: the first evaluation recorded (guides from the G-buffer copies, the bias mask with the 0x108 mask merged)"
        );
        self.rr_keep.push(imgs);
        self.rr_keep.push(bias);
        if let Some(h) = hits {
            self.rr_keep.push(h);
        }
        Ok(())
    }
}

/// A title image as Streamline's `Resource`, through `view`, in `layout`.
fn title_resource(t: &TexImage, view: vk::ImageView, layout: u32) -> abi::Resource {
    let flags = dlss::create_flags(t);
    let usage =
        t.desc.usage | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
    abi::Resource::vk_image(
        t.image.as_raw(),
        t.place.memory.as_raw(),
        view.as_raw(),
        layout,
        [t.desc.extent.width, t.desc.extent.height],
        t.format.as_raw() as u32,
        t.desc.mips.saturating_sub(t.first_level).max(1),
        if t.desc.image_type == vk::ImageType::TYPE_3D {
            1
        } else {
            t.desc.layers.max(1)
        },
        flags.as_raw(),
        usage.as_raw(),
    )
}

/// One of our images as Streamline's `Resource`, in `layout`.
fn our_resource(i: &Img, layout: u32) -> abi::Resource {
    abi::Resource::vk_image(
        i.image.as_raw(),
        i.memory.as_raw(),
        i.view.as_raw(),
        layout,
        i.extent,
        i.format.as_raw() as u32,
        1,
        1,
        0,
        i.usage.as_raw(),
    )
}
