//! PresentX: a present's planes to a flip, on this thread or handed back.

use super::*;

/// The scene plane of a present: its first resource (`None`: the title
/// listed none) and its `DXGI_COLOR_SPACE_TYPE` (Wave B: 12, HDR10, is a PQ
/// scene; the flip follows it onto an HDR10 swapchain).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Scene {
    pub(crate) resource: Option<This>,
    pub(crate) color_space: u32,
}

/// Says once per combination the formats and colour spaces of the planes
/// a present shows (the scene's, and the interface plane's if any): what
/// an HDR10 title hands over (Wave B; `planes_seen` in `queue` has the
/// title's own description).
fn say_planes(scene: &VkTexture, color_space: u32, ui: Option<&FlipPlane>) {
    type Seen = (i32, u32, Option<(i32, u32)>);
    static SEEN: Mutex<Vec<Seen>> = Mutex::new(Vec::new());
    let format = scene.texture().format;
    let key = (
        format.as_raw(),
        color_space,
        ui.map(|p| (p.format.as_raw(), p.color_space)),
    );
    {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.contains(&key) || seen.len() >= 16 {
            return;
        }
        seen.push(key);
    }
    tracing::info!(
        scene_format = ?format,
        scene_color_space = color_space,
        scene_hdr10 = victory_vk::hdr::is_hdr10(color_space),
        ui_format = ?ui.map(|p| p.format),
        ui_color_space = ui.map(|p| p.color_space),
        "vk: planes_seen (formats and colour spaces a present shows; 0 = G22 P709 SDR, 12 = G2084 P2020 HDR10)"
    );
}

pub(crate) fn present(graphics: bool, frame: u64, scene: Scene, ui: Option<crate::queue::UiPlane>) {
    let resource = scene.resource;
    let Some(b) = super::super::active() else {
        return;
    };
    if !graphics {
        if NOT_GRAPHICS.fetch_add(1, Relaxed) == 0 {
            tracing::warn!(
                "vk: a present on a queue that is not the direct one is skipped (said once)"
            );
        }
        return;
    }
    let Some(resource) = resource else {
        skip("the present lists no resource");
        return;
    };
    let Some(t) = texture_of(resource) else {
        skip("the first resource is not a texture the card made");
        return;
    };
    say_writes(frame, resource, &t);
    note_presented(t.id());
    // The frame's length for the stats overlay (`VICTORY_STATS`), as the
    // D3D12 presenter notes it: drawn or not.
    if crate::stats::level() > 0 {
        vk_overlay_note();
    }
    // The alias watch (`VICTORY_VK_ALIAS_WATCH`; off: returns at once).
    crate::vk_tex::alias_watch_tick(frame);
    let queued = flip(b, frame, &t, ui_plane(ui), true, scene.color_space);
    if victory_vk::magenta::on() {
        magenta_watch(b, frame);
    }
    meter_present();
    crate::capture::vk_frame_drew(frame, crate::draw::drawn());
    if crate::capture::wanted(frame) {
        // A frame that was not queued is still read back, behind what the
        // graphics queue holds (no epoch to wait for).
        let after = queued.unwrap_or_default();
        capture(b, &t, after, frame, scene.color_space);
        // r1y: after the capture's wait, the frame's watched calls (t2).
        super::super::watched_at_present(frame, after);
        capture_targets(b, after, frame, t.id());
        say_small(b, after, frame);
        // `VICTORY_DLSS_PROBE=1`: the last upscaling's input and output,
        // and the title's tiny float textures (its exposure).
        crate::streamline::record::probe_report(b, after, frame);
        say_tiny_floats(b, after, frame);
    }
}

/// T2.3 v2 phase B (`VICTORY_VK_PIPE_PRESENT=1`): what the title's half of
/// a present left to do.
pub(crate) enum PresentSplit {
    /// Nothing (skipped, as [`present`] skips).
    Done,
    /// Run [`present`] here instead (a captured frame: its read-back
    /// follows the flip; or no window attached yet: the window is made on
    /// the title's thread).
    Inline,
    /// The flip: the swapchain and the submitter (`Backend::present`), then
    /// the magenta watch, for `vk-pipe-submit`.
    Job(Box<dyn FnOnce() + Send>),
}

/// T2.3 v2 phase B: [`present`] with the flip handed back as a job. The
/// title's half keeps the texture lookup and the frame accounting (the
/// drawn counts, the overlay's frame time, the frame line); the job holds
/// the texture.
pub(crate) fn present_split(
    graphics: bool,
    frame: u64,
    scene: Scene,
    ui: Option<crate::queue::UiPlane>,
) -> PresentSplit {
    let (resource, color_space) = (scene.resource, scene.color_space);
    let Some(b) = super::super::active() else {
        return PresentSplit::Done;
    };
    if crate::capture::wanted(frame) || attached_window().is_none() {
        return PresentSplit::Inline;
    }
    if !graphics {
        if NOT_GRAPHICS.fetch_add(1, Relaxed) == 0 {
            tracing::warn!(
                "vk: a present on a queue that is not the direct one is skipped (said once)"
            );
        }
        return PresentSplit::Done;
    }
    let Some(resource) = resource else {
        skip("the present lists no resource");
        return PresentSplit::Done;
    };
    let Some(t) = texture_of(resource) else {
        skip("the first resource is not a texture the card made");
        return PresentSplit::Done;
    };
    say_writes(frame, resource, &t);
    note_presented(t.id());
    if crate::stats::level() > 0 {
        vk_overlay_note();
    }
    crate::vk_tex::alias_watch_tick(frame);
    meter_present();
    crate::capture::vk_frame_drew(frame, crate::draw::drawn());
    // The interface plane's texture, looked up on the title's thread as the
    // scene's is.
    let ui = ui_plane(ui);
    PresentSplit::Job(Box::new(move || {
        // The window is attached (checked above); one detached since is
        // skipped, never re-made here.
        flip(b, frame, &t, ui, false, color_space);
        if victory_vk::magenta::on() {
            magenta_watch(b, frame);
        }
    }))
}

/// The draws recorded since `seen` was last read; `seen` takes `now`.
pub(super) fn draws_since(seen: &AtomicU64, now: u64) -> u64 {
    now.saturating_sub(seen.swap(now, Relaxed))
}

/// The vk texture of a title texture (made at its first use, P2b: the one
/// the lists drew into).
fn texture_of(resource: This) -> Option<Arc<VkTexture>> {
    let (data, desc) = crate::resource::texture_memory(resource)?;
    crate::vk_tex::register();
    crate::vk_tex::global()
        .get_or_create(
            TexKey::Resource(resource as usize),
            &desc.plain(),
            data as usize as u64,
        )
        .map_err(|e| tracing::warn!(error = ?e, "vk: no texture for a present"))
        .ok()
        .inspect(|t| {
            // WP-M28: a presented texture is read with no heap slot to say
            // so: it never goes stale.
            t.note_copy_src();
        })
}

/// The source's level-0 extent.
pub(crate) fn extent_of(t: &VkTexture) -> vk::Extent2D {
    let e = t.texture().desc.extent;
    vk::Extent2D {
        width: e.width,
        height: e.height,
    }
}

/// Whether the source is one flat image of one sample: what a blit takes.
pub(super) fn flat(t: &VkTexture) -> bool {
    let d = &t.texture().desc;
    d.image_type == vk::ImageType::TYPE_2D && d.samples == vk::SampleCountFlags::TYPE_1
}

/// A two-plane present's interface plane as the flip lays it over the
/// scene (`device::composite`): its texture (made at its first use, as the
/// scene's), held with its image until the flip has run. `None` for one
/// plane, or a plane that is not a flat single-sample texture the card made
/// (said once).
fn ui_plane(ui: Option<crate::queue::UiPlane>) -> Option<FlipPlane> {
    let ui = ui?;
    let t = texture_of(ui.resource).filter(|t| flat(t));
    let Some(t) = t else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                "vk: a present's interface plane is not a flat texture the card made; the scene is shown alone (said once)"
            );
        }
        return None;
    };
    let tex = t.texture();
    Some(FlipPlane {
        image: tex.image,
        extent: extent_of(&t),
        format: tex.format,
        src: ui.src,
        dest: ui.dest,
        sampled: tex.desc.usage.contains(vk::ImageUsageFlags::SAMPLED),
        color_space: ui.color_space,
        keep: Some(Box::new((t.clone(), tex.clone()))),
    })
}

/// Queues the flip of `t` (with `ui` laid over it, a two-plane present);
/// its epoch if it was queued. `attach`: the window may be made and
/// attached here (the title's thread); otherwise one not attached skips the
/// flip (phase B's job on `vk-pipe-submit`).
fn flip(
    b: &Backend,
    frame: u64,
    t: &Arc<VkTexture>,
    ui: Option<FlipPlane>,
    attach: bool,
    color_space: u32,
) -> Option<GpuEpoch> {
    if !flat(t) {
        skip("the source is not a flat single-sample image");
        return None;
    }
    say_planes(t, color_space, ui.as_ref());
    let tex = t.texture();
    let extent = extent_of(t);
    // The stats overlay's `RES`: the frame's internal resolution (the
    // widescreen viewport with depth that took the most draws) and this.
    crate::res_meter::presented(extent.width, extent.height);
    let ready = if attach {
        ensure_window(b, frame, extent)
    } else {
        attached_window().is_some()
    };
    if !ready {
        skip("no window");
        return None;
    }
    // Note frame duration for the in-game menu header and update the alpha-blended
    // menu overlay plane (zero cost when closed).
    {
        static LAST_FLIP: Mutex<Option<std::time::Instant>> = Mutex::new(None);
        let now = std::time::Instant::now();
        let mut g = LAST_FLIP.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(prev) = *g {
            crate::menu::note_frame_us(
                now.duration_since(prev)
                    .as_micros()
                    .min(u128::from(u32::MAX)) as u32,
            );
        }
        *g = Some(now);
    }
    crate::menu::flip_step(b, extent);
    let src = FlipSource {
        image: tex.image,
        extent,
        format: tex.format,
        // The texture and the image this flip blits (WP-20b: a swap may
        // replace the texture's image before the flip has run).
        keep: Some(Box::new((t.clone(), tex.clone()))),
        overlay: vk_overlay_for(b, extent),
        sampled: tex.desc.usage.contains(vk::ImageUsageFlags::SAMPLED),
        color_space,
    };
    // The present waits for the flip two frames back (`Backend::present`):
    // that wait is the frame line's and the overlay's WAIT (the submitting
    // thread waiting for the card), as D3D12's wait on its fence. The
    // difference of one atomic total, read on this (the presenting) thread.
    let waited = victory_vk::submit::present_wait_total_ns();
    // DLSS Frame Generation (`VICTORY_DLSS_G`): the generated frames, then
    // this one; a frame it does not take is flipped as always.
    let presented = match crate::streamline::fg::try_flip(b, frame, t.id(), src, ui) {
        Ok(r) => r,
        Err((src, ui)) => b.present_planes(frame as u32, src, ui),
    };
    let waited = victory_vk::submit::present_wait_total_ns().saturating_sub(waited);
    if waited >= 1000 {
        crate::frame_line::vk_submission_us(1, waited / 1000);
    }
    match presented {
        Ok(Presented::Queued(epoch)) => {
            QUEUED.fetch_add(1, Relaxed);
            // `VICTORY_INPUT_LATENCY_LOG=1`: the present and card stamps.
            if crate::input_latency::on() {
                let h = b.submit.handle();
                crate::input_latency::presented(move |timeout_ns| {
                    matches!(h.wait_epoch(epoch, timeout_ns), Ok(true))
                });
            }
            // `VICTORY_FPS_LIMIT`: hold this thread to the cap (one atomic
            // load when none is set).
            pacer::pace();
            Some(epoch)
        }
        Ok(Presented::Skipped(why)) => {
            skip(why);
            None
        }
        Err(e) => {
            FLIP_ERRORS.fetch_add(1, Relaxed);
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(error = %e, frame, "vk: a present failed (said once)");
            }
            None
        }
    }
}
