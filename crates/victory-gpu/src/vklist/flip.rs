//! PresentX under vk (`VICTORY_BACKEND=vk`, work package P8;
//! `victory-notes/vk/WORK-PACKAGES.md`, `frontend-surface-2026-12-02.md` §3.8
//! P01-P03 and §3.9 B01, B07).
//!
//! `queue.rs`'s `present_now` calls [`present`] on a vk queue instead of the
//! D3D12 host (no held-work release, no `Host::present`, no shot, renderdoc,
//! dump or reload). The backend-independent parts of the present keep
//! running there: `FRAMES`, the power-of-two line, the frame log, `ab`,
//! `bench` and `samestores`.
//!
//! The flip: plane 0's first resource is the title's back buffer. Its vk
//! texture (the one the lists drew into: [`crate::vk_tex`]) becomes a
//! `FlipSource` of its own level-0 extent and format, and `Backend::present`
//! queues the blit and the present on the graphics queue behind whatever the
//! queue holds (the submitter orders it, as any item). The source texture
//! rests in `GENERAL`, as every image does; the flip's item keeps the
//! `Arc<VkTexture>` until it has run.
//!
//! The window is made at the first flip (`window::window`, once the D3D12 presenter's
//! own, at the source's size) and handed to `Backend::attach_window` with the
//! D3D12 presenter's vsync choice (`Present(0, 0)`: off).
//!
//! The capture (B07): at the frames `crate::capture::wanted` names (the
//! `capture-now` trigger, `VICTORY_CAPTURE_FRAMES`, and in diagnostics builds
//! the power-of-two frames), the source is read back once the flip's epoch
//! has passed, converted to RGBA8 and saved as the D3D12 path saves it
//! (`capture::save`: `frame-<n>.png` in the capture folder, at half size).
//!
//! Frame pacing (P03) stays shared; R13's two frames in flight are in
//! `Backend::present`.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};

use ash::vk;
use victory_vk::backend::{Backend, FlipOverlay, FlipPlane, FlipSource, OverlayBuf, Presented};
use victory_vk::platform::Window;
use victory_vk::submit::GpuEpoch;

use crate::object::This;
use crate::vk_tex::{TexKey, VkTexture};

mod pacer;

/// Frames between two tries to attach the window after a failure.
const RETRY_FRAMES: u64 = 300;

// ---- counters ---------------------------------------------------------

/// A tally of reasons: how often each was given, and whether this was the
/// first time (so it is said once).
struct Reasons(Mutex<Vec<(&'static str, u64)>>);

impl Reasons {
    const fn new() -> Reasons {
        Reasons(Mutex::new(Vec::new()))
    }

    fn lock(&self) -> MutexGuard<'_, Vec<(&'static str, u64)>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Counts `why`; `true` the first time it is given.
    fn add(&self, why: &'static str) -> bool {
        let mut v = self.lock();
        match v.iter_mut().find(|(w, _)| *w == why) {
            Some((_, n)) => {
                *n += 1;
                false
            }
            None => {
                v.push((why, 1));
                true
            }
        }
    }

    fn list(&self) -> Vec<(&'static str, u64)> {
        self.lock().clone()
    }
}

/// Flips queued (`Presented::Queued`).
static QUEUED: AtomicU64 = AtomicU64::new(0);
/// Presents on a queue that is not the direct one.
static NOT_GRAPHICS: AtomicU64 = AtomicU64::new(0);
/// Window or attach failures.
static WINDOW_ERRORS: AtomicU64 = AtomicU64::new(0);
/// `Backend::present` errors.
static FLIP_ERRORS: AtomicU64 = AtomicU64::new(0);
/// Captures saved.
static SAVED: AtomicU64 = AtomicU64::new(0);
/// Presents not shown, by reason.
static SKIPS: Reasons = Reasons::new();
/// Captures not saved, by reason.
static NOT_SAVED: Reasons = Reasons::new();

/// What the flip side did since the process began.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    /// Flips queued.
    pub queued: u64,
    /// Presents skipped (the frame not shown), by reason.
    pub skipped: Vec<(&'static str, u64)>,
    /// Presents on a queue that is not the direct one.
    pub not_graphics: u64,
    /// Failures to make or attach the window.
    pub window_errors: u64,
    /// `Backend::present` errors.
    pub flip_errors: u64,
    /// Captures saved.
    pub captures_saved: u64,
    /// Captures not saved, by reason.
    pub captures_skipped: Vec<(&'static str, u64)>,
}

pub(crate) fn counts() -> Counts {
    Counts {
        queued: QUEUED.load(Relaxed),
        skipped: SKIPS.list(),
        not_graphics: NOT_GRAPHICS.load(Relaxed),
        window_errors: WINDOW_ERRORS.load(Relaxed),
        flip_errors: FLIP_ERRORS.load(Relaxed),
        captures_saved: SAVED.load(Relaxed),
        captures_skipped: NOT_SAVED.list(),
    }
}

/// Counts a present that was not shown and says why the first time.
fn skip(why: &'static str) {
    if SKIPS.add(why) {
        tracing::warn!(why, "vk: a present is not shown (said once per reason)");
    }
}

/// Counts a capture that was not saved and says why the first time.
fn not_saved(why: &'static str) {
    if NOT_SAVED.add(why) {
        tracing::warn!(why, "vk: a frame is not saved (said once per reason)");
    }
}

/// Validation messages (VICTORY_VK_VVL=1) since the last call, logged: the
/// device's callback only keeps them (the first 40) for the tests to take,
/// so a game run never showed them (main 12-03, run 1168).
pub(crate) fn log_validation() {
    let (errors, warnings, first) = victory_vk::device::take_messages();
    if errors == 0 && warnings == 0 {
        return;
    }
    tracing::warn!(
        errors,
        warnings,
        "vk validation: messages since the last line (the first 40 follow)"
    );
    for m in first {
        tracing::warn!("vk validation: {m}");
    }
}

/// The counters as a line, with `vklist`'s once per 600 frames.
pub(crate) fn log_line() {
    log_validation();
    let n = counts();
    let (flips, flip_failures) = super::active().map_or((0, 0), |b| b.submit.flips());
    tracing::info!(
        queued = n.queued,
        presented = flips,
        failed = flip_failures,
        skipped = ?n.skipped,
        not_graphics = n.not_graphics,
        window_errors = n.window_errors,
        flip_errors = n.flip_errors,
        captures_saved = n.captures_saved,
        captures_skipped = ?n.captures_skipped,
        "vk flips (per 600 frames)"
    );
}

/// The draws and dispatches the title recorded so far (what the
/// power-of-two line calls `drawn` and `dispatched` under vk: nothing runs
/// on a host).
pub(crate) fn run_counts() -> (u64, u64) {
    let c = super::counts();
    (c.draws, c.dispatches)
}

// ---- the window -------------------------------------------------------

/// The title's window of ours, once made, and whether the swapchain is on it.
struct Win {
    /// `(hwnd, hinstance)`, once made.
    window: Option<(isize, isize)>,
    attached: bool,
    /// The frame from which a failed attach is tried again.
    retry_at: u64,
}

static WINDOW: Mutex<Win> = Mutex::new(Win {
    window: None,
    attached: false,
    retry_at: 0,
});

/// A window at the source's size, with its module's `HINSTANCE`.
fn make_window(width: u32, height: u32) -> Option<(isize, isize)> {
    #[cfg(test)]
    if HIDDEN.load(Relaxed) {
        return tests::hidden_window(width, height);
    }
    match crate::window::window(width, height) {
        Ok(hwnd) => Some((hwnd.0 as isize, module())),
        Err(e) => {
            tracing::warn!(error = %e, "vk: no window for the flip");
            None
        }
    }
}

/// This process's module handle (the `HINSTANCE` of the window class).
fn module() -> isize {
    // SAFETY: a plain query of the process's own module.
    unsafe {
        windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(std::ptr::null()) as isize
    }
}

/// The swapchain is on the title's window: made at the first flip, attached
/// at the source's size; a failure is counted, said, and tried again
/// [`RETRY_FRAMES`] later (the window is kept).
fn ensure_window(b: &Backend, frame: u64, extent: vk::Extent2D) -> bool {
    let mut w = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    if w.attached {
        return true;
    }
    if frame < w.retry_at {
        return false;
    }
    w.retry_at = frame + RETRY_FRAMES;
    let (hwnd, hinstance) = match w.window {
        Some(made) => made,
        None => match make_window(extent.width, extent.height) {
            Some(made) => {
                w.window = Some(made);
                made
            }
            None => {
                WINDOW_ERRORS.fetch_add(1, Relaxed);
                return false;
            }
        },
    };
    let mode = victory_vk::backend::Mode::from_env();
    match b.attach_window(Window { hwnd, hinstance }, extent, mode) {
        Ok(()) => {
            w.attached = true;
            tracing::info!(
                width = extent.width,
                height = extent.height,
                frame,
                mode = mode.name(),
                "vk: presenting to a window"
            );
            true
        }
        Err(e) => {
            WINDOW_ERRORS.fetch_add(1, Relaxed);
            tracing::warn!(error = %e, "vk: the swapchain could not be made; trying again later");
            false
        }
    }
}

// ---- the present ------------------------------------------------------

// PresentX on a title queue (`graphics`: the direct queue), frame `frame`
// (1-based, `FRAMES`), showing `resource`, plane 0's first. Called by
// `queue::present_now` on a vk queue, after the frame count and before the
// after-present hooks. Never blocks without a limit: `Backend::present`
// skips a flip whose waits run out, and the capture's read-back waits 10 s
// at most (only on a captured frame).
// ---- what the presented texture was given (run 1116: a black picture) ----

/// A colour target as the diagnostics count it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Target {
    /// `VkTexture::id`.
    pub(crate) id: u64,
    /// The title's resource object.
    pub(crate) resource: usize,
    /// Its title memory.
    pub(crate) address: u64,
    pub(crate) extent: (u32, u32),
    pub(crate) dxgi: u32,
}

/// Per texture (`TextureId`): the target (`None` if only copied into),
/// draws into it, clears of it, copies into it, and the frame each kind was
/// last recorded in (the alias watch, `vk_tex/alias_watch.rs`).
type Writes = std::collections::HashMap<u64, (Option<Target>, [u64; 3], [u64; 3])>;
static WRITES: Mutex<Option<Writes>> = Mutex::new(None);

fn writes() -> MutexGuard<'static, Option<Writes>> {
    WRITES.lock().unwrap_or_else(|e| e.into_inner())
}

fn note(id: u64, t: Option<&Target>, which: usize) {
    if !crate::vk_tex::alias_watch::on() {
        return;
    }
    let frame = crate::frame::current();
    let mut w = writes();
    let e = w
        .get_or_insert_with(Default::default)
        .entry(id)
        .or_insert((None, [0; 3], [0; 3]));
    if e.0.is_none() {
        e.0 = t.copied();
    }
    e.1[which] += 1;
    e.2[which] = frame;
}

/// The alias watch's view of texture `id`: its target (title address,
/// extent, format; `None` if only copied into), the draws, clears and copies
/// recorded, and the frame each kind was last recorded in (0: never).
pub(crate) fn writes_detail(id: u64) -> Option<(Option<Target>, [u64; 3], [u64; 3])> {
    writes().as_ref().and_then(|m| m.get(&id)).copied()
}

/// The draws into, clears of and copies into texture `id` recorded so far
/// (unordered-access writes are not counted).
pub(crate) fn writes_of(id: u64) -> [u64; 3] {
    // Only `note` fills the map, and only with the alias watch on: with it
    // off the answer is always none, with no lock (vk-tex-hook-round2: the
    // walk asks for every texture it visits, on every pool thread).
    if !crate::vk_tex::alias_watch::on() {
        return [0; 3];
    }
    writes()
        .as_ref()
        .and_then(|m| m.get(&id))
        .map_or([0; 3], |e| e.1)
}

/// The textures the last presents showed (`VkTexture::id`; 0: none yet). A
/// swap chain alternates its buffers (run 1133: ids 1 and 2), so the last
/// three are kept, not only the last (r1p: a draw into the buffer this frame
/// presents was missed when only the previous present's was kept).
static PRESENTED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn note_presented(id: u64) {
    if PRESENTED.iter().any(|p| p.load(Relaxed) == id) {
        return;
    }
    PRESENTED[2].store(PRESENTED[1].load(Relaxed), Relaxed);
    PRESENTED[1].store(PRESENTED[0].load(Relaxed), Relaxed);
    PRESENTED[0].store(id, Relaxed);
}

fn was_presented(id: u64) -> bool {
    id != 0 && PRESENTED.iter().any(|p| p.load(Relaxed) == id)
}

/// `(frame, draws logged, dispatches logged)` of the r1l picture log.
static TABLE_LOG: Mutex<(u64, u32, u32)> = Mutex::new((0, 0, 0));

/// Whether the r1l picture log takes this one: a capture frame
/// (`crate::capture::wanted`), at most 24 draws and 24 dispatches a frame.
fn table_log_takes(dispatch: bool) -> bool {
    let frame = crate::frame::current();
    if !crate::capture::wanted(frame) {
        return false;
    }
    let mut g = TABLE_LOG.lock().unwrap_or_else(|e| e.into_inner());
    if g.0 != frame {
        *g = (frame, 0, 0);
    }
    let n = if dispatch { &mut g.2 } else { &mut g.1 };
    *n += 1;
    *n <= 24
}

/// A draw into `targets`: logged by the r1l picture log if one of them is
/// the texture the last present showed (24 a frame), or (r1n, run 1128: the
/// scene target t1703 was black) any other draw (another 24 a frame).
/// Main 12-13 (run 2242: the G-buffer t2198/t2200-t2203 is exact zero on
/// the wet shoreline): any draw into a texture named in
/// `VICTORY_VK_WRITERS_OF` (engine texture ids, comma separated) is logged
/// too, with its shaders and tables (the first 512 a capture frame).
pub(crate) fn draw_log_wanted(targets: &[Target]) -> bool {
    let watched = writers_of();
    if !watched.is_empty() && targets.iter().any(|t| watched.contains(&t.id)) {
        return writers_log_takes();
    }
    if targets.iter().any(|t| was_presented(t.id)) {
        return table_log_takes(false);
    }
    other_draw_log_takes()
}

/// The texture ids of `VICTORY_VK_WRITERS_OF` (none when unset).
fn writers_of() -> &'static [u64] {
    static W: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    W.get_or_init(|| {
        std::env::var("VICTORY_VK_WRITERS_OF")
            .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
            .unwrap_or_default()
    })
}

/// `(frame, draws logged)` of the `VICTORY_VK_WRITERS_OF` log.
static WRITER_DRAWS: Mutex<(u64, u32)> = Mutex::new((0, 0));

fn writers_log_takes() -> bool {
    let frame = crate::frame::current();
    if !crate::capture::wanted(frame) {
        return false;
    }
    let mut g = WRITER_DRAWS.lock().unwrap_or_else(|e| e.into_inner());
    if g.0 != frame {
        *g = (frame, 0);
    }
    g.1 += 1;
    g.1 <= 512
}

/// `(frame, other draws logged)` of the r1n picture log.
static OTHER_DRAWS: Mutex<(u64, u32)> = Mutex::new((0, 0));

fn other_draw_log_takes() -> bool {
    let frame = crate::frame::current();
    if !crate::capture::wanted(frame) {
        return false;
    }
    let mut g = OTHER_DRAWS.lock().unwrap_or_else(|e| e.into_inner());
    if g.0 != frame {
        *g = (frame, 0);
    }
    g.1 += 1;
    g.1 <= 24
}

/// r1n: small textures (at most 64x64, one level read) the logged calls
/// named this capture frame, read back at the present and their values said
/// (run 1128: an exposure-like 33x33 texture a dispatch writes every frame).
static SMALL: Mutex<Vec<Arc<VkTexture>>> = Mutex::new(Vec::new());

pub(crate) fn note_small(t: &Arc<VkTexture>) {
    let e = extent_of(t);
    if e.width == 0 || e.height == 0 || e.width > 64 || e.height > 64 {
        return;
    }
    let mut g = SMALL.lock().unwrap_or_else(|e| e.into_inner());
    if g.len() < 16 && !g.iter().any(|s| s.id() == t.id()) {
        g.push(t.clone());
    }
}

/// `VICTORY_DLSS_PROBE=1` (main 12-12, the brightness flicker): at each
/// captured frame, the values of the title's tiny float textures (at most
/// 4x4: its exposure), found again at the first frame of each run of
/// captured frames.
fn say_tiny_floats(b: &Backend, after: GpuEpoch, frame: u64) {
    if !crate::streamline::record::probe_on() {
        return;
    }
    static FOUND: Mutex<(u64, Vec<Arc<VkTexture>>)> = Mutex::new((0, Vec::new()));
    let picks = {
        let mut g = FOUND.lock().unwrap_or_else(|e| e.into_inner());
        if g.0 + 1 != frame {
            g.1 = crate::vk_tex::global().tiny_float();
            g.1.sort_by_key(|t| t.id());
            g.1.truncate(48);
            tracing::info!(frame, found = g.1.len(), "DLSS probe: tiny float textures");
        }
        g.0 = frame;
        g.1.clone()
    };
    let mut line = String::new();
    for t in &picks {
        let tex = t.texture();
        let Some(texel) = small_texel(tex.format) else {
            continue;
        };
        let e = extent_of(t);
        let Ok(bytes) = b.read_back_aspect(tex.image, e, texel, after, aspect_of(tex.format))
        else {
            continue;
        };
        let Some(f) = small_floats(tex.format, &bytes) else {
            continue;
        };
        let first: Vec<String> = f.iter().take(8).map(|v| format!("{v:.5}")).collect();
        let _ = std::fmt::Write::write_fmt(
            &mut line,
            format_args!(
                " t{}:{}x{}=[{}]",
                t.id(),
                e.width,
                e.height,
                first.join(",")
            ),
        );
    }
    tracing::info!(frame, "DLSS probe: tiny floats{line}");
    // Their writers, at the first frame of a run of captured frames: UAV
    // dispatches (`VICTORY_VK_UAV_TARGETS=1`) and draws/clears/copies (the
    // alias watch).
    static SAID: Mutex<u64> = Mutex::new(0);
    {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        let next = *said + 1 == frame;
        *said = frame;
        if next {
            return;
        }
    }
    for t in &picks {
        let uav = UAVS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(|u| u.by_id.get(&t.id()).cloned());
        let rt = writes_detail(t.id());
        tracing::info!(
            frame,
            id = t.id(),
            format = ?t.texture().format,
            uav_dispatches = uav.as_ref().map_or(0, |u| u.0),
            uav_last_frame = uav.as_ref().map_or(0, |u| u.1),
            uav_writers = uav.as_ref().map_or("", |u| u.2.as_str()),
            draws_clears_copies = ?rt.map(|r| r.1),
            last_frames = ?rt.map(|r| r.2),
            "DLSS probe: a tiny float texture's writers"
        );
    }
}

/// Bytes per texel of the formats [`say_small`] decodes.
fn small_texel(format: vk::Format) -> Option<u32> {
    use vk::Format as F;
    match format {
        F::R16G16B16A16_SFLOAT | F::R32G32_SFLOAT => Some(8),
        F::R32G32B32A32_SFLOAT => Some(16),
        F::R32_SFLOAT | F::R16G16_SFLOAT | F::R32_UINT | F::B10G11R11_UFLOAT_PACK32 => Some(4),
        F::R16_SFLOAT => Some(2),
        // Capture-only formats (`VICTORY_VK_CAPTURE_TARGET_IDS`): not for the probe.
        F::R32G32_UINT | F::R8_UNORM => None,
        _ => texel_bytes(format),
    }
}

/// The components of `bytes` in `format` as floats (`None`: shown raw).
fn small_floats(format: vk::Format, bytes: &[u8]) -> Option<Vec<f32>> {
    use vk::Format as F;
    let halves = || {
        bytes
            .chunks_exact(2)
            .map(|c| half_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()
    };
    let floats = || {
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    match format {
        F::R16G16B16A16_SFLOAT | F::R16G16_SFLOAT | F::R16_SFLOAT => Some(halves()),
        F::R32G32B32A32_SFLOAT | F::R32G32_SFLOAT | F::R32_SFLOAT => Some(floats()),
        _ => None,
    }
}

/// The aspect a read-back copies: depth of a depth image, else colour.
fn aspect_of(format: vk::Format) -> vk::ImageAspectFlags {
    match format {
        vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT => vk::ImageAspectFlags::DEPTH,
        _ => vk::ImageAspectFlags::COLOR,
    }
}

/// Reads back and says the small textures noted this frame.
fn say_small(b: &Backend, after: GpuEpoch, frame: u64) {
    let picks = std::mem::take(&mut *SMALL.lock().unwrap_or_else(|e| e.into_inner()));
    for t in picks {
        let tex = t.texture();
        let extent = extent_of(&t);
        let Some(texel) = small_texel(tex.format).filter(|_| flat(&t)) else {
            tracing::info!(frame, id = t.id(), format = ?tex.format, "vk: a small texture not read (format or shape)");
            continue;
        };
        let bytes = match b.read_back_aspect(tex.image, extent, texel, after, aspect_of(tex.format))
        {
            Ok(bytes) => bytes,
            Err(e) => {
                tracing::info!(frame, id = t.id(), error = %e, "vk: a small texture's read-back failed");
                continue;
            }
        };
        let per = texel as usize;
        match small_floats(tex.format, &bytes) {
            Some(f) => {
                let comps = f.len() / (bytes.len() / per).max(1);
                let (nan, inf, zero) = (
                    f.iter().filter(|v| v.is_nan()).count(),
                    f.iter().filter(|v| v.is_infinite()).count(),
                    f.iter().filter(|v| **v == 0.0).count(),
                );
                let finite: Vec<f32> = f.iter().copied().filter(|v| v.is_finite()).collect();
                let (lo, hi) = finite
                    .iter()
                    .fold((f32::MAX, f32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
                let first: Vec<f32> = f.iter().take(comps * 4).copied().collect();
                tracing::info!(
                    frame,
                    id = t.id(),
                    format = ?tex.format,
                    size = format_args!("{}x{}", extent.width, extent.height),
                    values = f.len(),
                    nan,
                    inf,
                    zero,
                    min = lo,
                    max = hi,
                    first = ?first,
                    "vk: a small texture's values (r1n)"
                );
            }
            None => {
                let first: Vec<String> = bytes
                    .chunks(per)
                    .take(4)
                    .map(|c| c.iter().map(|x| format!("{x:02x}")).collect())
                    .collect();
                let zero = bytes.iter().all(|&x| x == 0);
                tracing::info!(
                    frame,
                    id = t.id(),
                    format = ?tex.format,
                    size = format_args!("{}x{}", extent.width, extent.height),
                    all_zero = zero,
                    first = ?first,
                    "vk: a small texture's bytes (r1n)"
                );
            }
        }
    }
}

/// A dispatch: logged by the r1l picture log.
pub(crate) fn dispatch_log_wanted() -> bool {
    table_log_takes(true)
}

/// The targets the decoration bakes drew into (`draw::BAKE_PIXEL_SHADERS`;
/// main 12-03: black skin in the G-buffer, is the bake itself black?). Read
/// back with every capture as `frame-<n>-bake<id>.png`.
static BAKE_TARGETS: Mutex<Vec<u64>> = Mutex::new(Vec::new());

pub(crate) fn note_bake_targets(targets: &[Target]) {
    let mut g = BAKE_TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    for t in targets {
        if !g.contains(&t.id) {
            tracing::info!(
                id = t.id,
                width = t.extent.0,
                height = t.extent.1,
                dxgi = t.dxgi,
                "vk: a decoration bake drew into a target"
            );
            g.push(t.id);
        }
    }
}

/// A draw was recorded into `targets`.
pub(crate) fn note_draw(targets: &[Target]) {
    for t in targets {
        note(t.id, Some(t), 0);
    }
}

/// A clear of `t` was recorded.
pub(crate) fn note_clear(t: &Target) {
    note(t.id, Some(t), 1);
}

/// A copy into texture `id` was recorded.
pub(crate) fn note_copy(id: u64) {
    note(id, None, 2);
}

/// The present's source against what was drawn: its own draws, clears and
/// copies, the targets drawn most, and any at the source's title memory (an
/// alias). At the first present and at power-of-two frames from 64.
fn say_writes(frame: u64, resource: This, t: &VkTexture) {
    if !(frame <= 1 || frame >= 64 && frame.is_power_of_two()) {
        return;
    }
    let address = crate::resource::texture_memory(resource).map_or(0, |(d, _)| d as usize as u64);
    let w = writes();
    let empty = Writes::new();
    let m = w.as_ref().unwrap_or(&empty);
    let me = u64::from(t.texture_id().0);
    let own = m.get(&me).map_or([0; 3], |e| e.1);
    let show = |id: &u64, e: &(Option<Target>, [u64; 3], [u64; 3])| match &e.0 {
        Some(g) => format!(
            "id {id} res {:#x} at {:#x} {}x{} fmt {} draws/clears/copies {:?}",
            g.resource, g.address, g.extent.0, g.extent.1, g.dxgi, e.1
        ),
        None => format!("id {id} (copied into only) {:?}", e.1),
    };
    let mut top: Vec<_> = m.iter().collect();
    top.sort_by_key(|(_, e)| std::cmp::Reverse(e.1[0]));
    let top: Vec<String> = top.iter().take(4).map(|(id, e)| show(id, e)).collect();
    let aliases: Vec<String> = m
        .iter()
        .filter(|(id, e)| **id != me && e.0.is_some_and(|g| g.address == address))
        .map(|(id, e)| show(id, e))
        .collect();
    let e = t.texture().desc.extent;
    tracing::info!(
        frame,
        source_id = me,
        source_res = format_args!("{:#x}", resource as usize),
        source_at = format_args!("{address:#x}"),
        size = format_args!("{}x{}", e.width, e.height),
        format = ?t.texture().format,
        draws = own[0],
        clears = own[1],
        copies = own[2],
        targets = m.len(),
        ?top,
        ?aliases,
        "vk: the presented texture and what was drawn"
    );
}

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
    let Some(b) = super::active() else {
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
        super::watched_at_present(frame, after);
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
    let Some(b) = super::active() else {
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

/// The magenta watch's totals between summaries.
#[derive(Default)]
struct MagentaTotals {
    frames: u64,
    hits: u64,
    max_magenta: u32,
    max_green: u32,
    luma_sum: u64,
    sampled: u64,
    since: Option<std::time::Instant>,
}

static MAGENTA: Mutex<MagentaTotals> = Mutex::new(MagentaTotals {
    frames: 0,
    hits: 0,
    max_magenta: 0,
    max_green: 0,
    luma_sum: 0,
    sampled: 0,
    since: None,
});

/// `VICTORY_VK_MAGENTA_THRESHOLD`: magenta pixels (of those read) that make
/// a hit; 64 by default.
fn magenta_threshold() -> u32 {
    static T: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *T.get_or_init(|| {
        std::env::var("VICTORY_VK_MAGENTA_THRESHOLD")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(64)
    })
}

/// `VICTORY_VK_MAGENTA_CAPTURE=1`: a hit arms a capture of the next frame.
fn magenta_capture() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_MAGENTA_CAPTURE").is_ok_and(|v| v.trim() == "1"))
}

/// The magenta watch (`VICTORY_VK_MAGENTA_WATCH=1`): the counts of every
/// flip the card has finished (never waits), a warning per hit, and a
/// summary every 10 s.
fn magenta_watch(b: &Backend, frame: u64) {
    let threshold = magenta_threshold();
    let mut m = MAGENTA.lock().unwrap_or_else(|e| e.into_inner());
    b.magenta_take(|s| {
        m.frames += 1;
        m.max_magenta = m.max_magenta.max(s.magenta_px);
        m.max_green = m.max_green.max(s.green_px);
        m.luma_sum += u64::from(s.luma_sum);
        m.sampled += u64::from(s.sampled_px);
        if s.magenta_px >= threshold {
            m.hits += 1;
            tracing::warn!(
                "MAGENTA_HIT frame={} magenta_px={} green_px={} mean_luma={:.1}",
                s.frame,
                s.magenta_px,
                s.green_px,
                s.mean_luma()
            );
            if magenta_capture() {
                crate::capture::trigger_burst(frame + 1, 1);
            }
        }
    });
    let now = std::time::Instant::now();
    let since = *m.since.get_or_insert(now);
    if now.duration_since(since) >= std::time::Duration::from_secs(10) {
        let mean = if m.sampled == 0 {
            0.0
        } else {
            m.luma_sum as f64 / m.sampled as f64
        };
        tracing::info!(
            "magenta_watch: frames={} hits={} max_magenta_px={} max_green_px={} mean_luma={:.1}",
            m.frames,
            m.hits,
            m.max_magenta,
            m.max_green,
            mean
        );
        *m = MagentaTotals {
            since: Some(now),
            ..MagentaTotals::default()
        };
    }
}

/// Counts this present for the frame line and the window's caption, as the
/// D3D12 presenter does. The draws vklist recorded since the last present go
/// into the shared draw count first, so the line's draws/frame counts them.
fn meter_present() {
    static DRAWS_SEEN: AtomicU64 = AtomicU64::new(0);
    // Frame pacing (12-09/12-10): read each frame so the in-run A/B flips
    // them. The present gate and the present skip are off (`=1` on); the
    // card-base stock is on (`=0` off; vk-tic-rt-alloc-opt, epoch-gated).
    victory_vk::submit::set_present_gate(crate::toggled!("VICTORY_VK_PRESENT_GATE"));
    victory_vk::submit::set_present_skip(crate::toggled!("VICTORY_VK_PRESENT_SKIP"));
    // H26: opt-in wait before `vkQueuePresentKHR` and flip run-ahead (off by
    // default after Windows NVIDIA 4K A/B showed +2.5 ms mean / +8.4 ms p99;
    // `=1` / `on` or A/B bit enables).
    victory_vk::submit::set_present_wait_before_khr(
        crate::toggled!("VICTORY_VK_PRESENT_WAIT_BEFORE_KHR")
            || victory_vk::submit::present_wait_before_khr_env(),
    );
    // With a cap, finished flips are held for an even turn (on; `=0` off).
    victory_vk::present_pace::set_on(crate::toggled!("VICTORY_VK_PRESENT_PACE", on));
    victory_vk::mem::cardbase::set_stock(crate::toggled!("VICTORY_VK_CARD_BASE_STOCK", on));
    let Some(hwnd) = attached_window() else {
        return;
    };
    // The cadence line says whether the display follows the frames (VRR) or
    // keeps its rate: it needs the rate, of whichever monitor this is.
    static PRESENTS: AtomicU64 = AtomicU64::new(0);
    if PRESENTS.fetch_add(1, Relaxed).is_multiple_of(256) {
        victory_vk::cadence::set_display_hz(crate::window_mode::refresh_hz(hwnd).unwrap_or(0));
    }
    crate::draw::add_drawn(draws_since(&DRAWS_SEEN, crate::vklist::counts().draws));
    crate::frame_line::vk_presented(hwnd);
}

/// Live frame-rate pacer controls exposed to the in-game menu.
pub(crate) fn current_fps_limit() -> u32 {
    pacer::current_fps_limit()
}

pub(crate) fn set_fps_limit(fps: u32) {
    pacer::set_fps_limit(fps);
}

/// The attached flip window handle (for live display-mode toggling).
pub(crate) fn flip_hwnd() -> Option<isize> {
    attached_window()
}

/// The window's handle, once the swap chain is on it.
fn attached_window() -> Option<isize> {
    let w = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    if w.attached {
        w.window.map(|(hwnd, _)| hwnd)
    } else {
        None
    }
}

/// The draws recorded since `seen` was last read; `seen` takes `now`.
fn draws_since(seen: &AtomicU64, now: u64) -> u64 {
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
fn flat(t: &VkTexture) -> bool {
    let d = &t.texture().desc;
    d.image_type == vk::ImageType::TYPE_2D && d.samples == vk::SampleCountFlags::TYPE_1
}

// ---- the stats overlay (Vulkan) ----------------------------------------

/// Host-visible buffers the overlay rotates through: one being written, the
/// others in the air.
const OVERLAY_RING: usize = 3;

/// A buffer of the overlay's ring and the version of the card
/// (`stats_draw::Overlay::version`) it holds, None if it is new: a buffer
/// that holds the current one is only given the graph's rows.
struct OverlaySlot {
    buf: Arc<OverlayBuf>,
    held: Option<u32>,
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
}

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
    b: &Backend,
    format: vk::Format,
) -> Option<&'a mut victory_vk::hdr::OverlayPq> {
    if slot.as_ref().is_none_or(|c| c.format() != format) {
        let paper = b
            .hdr
            .map_or_else(crate::hdr::paper_white, |l| l.paper_white_nits);
        *slot = victory_vk::hdr::OverlayPq::new(format, paper);
    }
    slot.as_mut()
}

/// The stats overlay under Vulkan: the card (`stats_draw`, drawn on the CPU)
/// and the ring of buffers it is written into. Only the presenting thread
/// takes it.
#[derive(Default)]
struct VkOverlay {
    overlay: crate::stats_draw::Overlay,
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
fn vk_overlay_note() {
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
fn vk_overlay_for(b: &Backend, extent: vk::Extent2D) -> Option<FlipOverlay> {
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
        let text_ns = v
            .overlay
            .fill(&crate::stats::SOURCE, &mut s.card[..size], s.card_held);
        s.card_held = Some(v.overlay.version());
        crate::stats_draw::Overlay::count(&crate::stats::SOURCE, &frame, text_ns);
        if s.pq.as_ref().is_none_or(|p| p.size() < need) {
            s.pq = Some(b.overlay_buffer(need).ok()?);
        }
        let conv = pq_converter(&mut v.pq, b, format)?;
        if v.scratch.len() < size {
            v.scratch.resize(size, 0);
        }
        let (pitch, w, h) = (placed.pitch, placed.width as usize, placed.height as usize);
        conv.convert(&s.card[..size], &mut v.scratch[..size], pitch, w, h);
        let pq = s.pq.as_ref()?;
        pq.with_bytes(|to| to[..size].copy_from_slice(&v.scratch[..size]))?;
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
        super::not_ready_skips(),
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
    match super::active() {
        Some(b) => {
            let (used, budget, shared) = b.vram_mb();
            (used << 20, budget << 20, shared << 20)
        }
        None => (0, 0, 0),
    }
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

// ---- the capture ------------------------------------------------------

/// Bytes a texel of `format` takes in a read-back, for the formats the
/// capture converts: R8G8B8A8, B8G8R8A8 (UNORM and sRGB), R10G10B10A2 and
/// R16G16B16A16_FLOAT. Any other is not saved.
pub(super) fn texel_bytes(format: vk::Format) -> Option<u32> {
    use vk::Format as F;
    match format {
        F::R8G8B8A8_UNORM
        | F::R8G8B8A8_SRGB
        | F::B8G8R8A8_UNORM
        | F::B8G8R8A8_SRGB
        | F::A2B10G10R10_UNORM_PACK32
        | F::B10G11R11_UFLOAT_PACK32
        | F::R16G16_SFLOAT
        | F::R32_SFLOAT
        | F::R32_UINT => Some(4),
        F::R8_UINT | F::R8_UNORM => Some(1),
        F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT => Some(4),
        F::R16_SFLOAT => Some(2),
        F::R16G16B16A16_SFLOAT | F::R32G32_UINT => Some(8),
        _ => None,
    }
}

/// A half float as a float.
fn half_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((h >> 10) & 0x1f);
    let mantissa = f32::from(h & 0x3ff);
    match exponent {
        0 => sign * mantissa * 2f32.powi(-24),
        0x1f if mantissa == 0.0 => sign * f32::INFINITY,
        0x1f => f32::NAN,
        e => sign * (1.0 + mantissa / 1024.0) * 2f32.powi(e - 15),
    }
}

/// A float in `[0, 1]` as 8 bits (rounded; anything else clamped, NaN 0).
fn unorm8(v: f32) -> u8 {
    if v.is_nan() {
        0
    } else {
        (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
    }
}

/// The tight rows `bytes` of texels of `format` as RGBA8 (R8G8B8A8) rows; `None` for a format
/// the capture does not convert.
pub(super) fn to_rgba8(format: vk::Format, bytes: &[u8]) -> Option<Vec<u8>> {
    use vk::Format as F;
    let texel = texel_bytes(format)? as usize;
    let texels = bytes.chunks_exact(texel);
    Some(match format {
        F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB => bytes[..texels.len() * 4].to_vec(),
        F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB => {
            texels.flat_map(|t| [t[2], t[1], t[0], t[3]]).collect()
        }
        F::A2B10G10R10_UNORM_PACK32 => texels
            .flat_map(|t| {
                let v = u32::from_le_bytes([t[0], t[1], t[2], t[3]]);
                let ten = |shift: u32| (((v >> shift) & 0x3ff) * 255 + 511) / 1023;
                [
                    ten(0) as u8,
                    ten(10) as u8,
                    ten(20) as u8,
                    ((v >> 30) * 85) as u8,
                ]
            })
            .collect(),
        // Main 12-03 (run 1222: the lighting's half-res buffers are B10G11R11).
        F::B10G11R11_UFLOAT_PACK32 => texels
            .flat_map(|t| {
                let v = u32::from_le_bytes([t[0], t[1], t[2], t[3]]);
                // An unsigned small float: `bits` of mantissa, 5 of exponent.
                let small = |x: u32, bits: u32| {
                    let (e, m) = ((x >> bits) & 31, (x & ((1 << bits) - 1)) as f32);
                    let one = (1u32 << bits) as f32;
                    let f = match e {
                        0 => m / one * 2f32.powi(-14),
                        31 => f32::INFINITY,
                        e => (1.0 + m / one) * 2f32.powi(e as i32 - 15),
                    };
                    unorm8(f)
                };
                [
                    small(v & 0x7ff, 6),
                    small((v >> 11) & 0x7ff, 6),
                    small(v >> 22, 5),
                    255,
                ]
            })
            .collect(),
        // Main 12-03 (run 1226): the sky LUTs are R32_UINT the title writes
        // packed R9G9B9E5 and reads cast; shown as that.
        F::R32_UINT => texels
            .flat_map(|t| {
                let v = u32::from_le_bytes([t[0], t[1], t[2], t[3]]);
                let scale = 2f32.powi((v >> 27) as i32 - 15 - 9);
                let c = |shift: u32| unorm8(((v >> shift) & 0x1ff) as f32 * scale);
                [c(0), c(9), c(18), 255]
            })
            .collect(),
        // Main 12-04 (run 1272): depth (the DEPTH aspect, reversed Z), stretched.
        F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT => texels
            .flat_map(|t| {
                let d = f32::from_le_bytes([t[0], t[1], t[2], t[3]]);
                let c = unorm8(d.max(0.0).powf(0.25));
                [c, c, c, 255]
            })
            .collect(),
        // Main 12-04 (run 1272): the water tile mask that gates GI is R8_UINT;
        // any nonzero texel shows white.
        F::R8_UINT => texels
            .flat_map(|t| {
                let c = if t[0] != 0 { 255 } else { 0 };
                [c, c, c, 255]
            })
            .collect(),
        // `VICTORY_VK_CAPTURE_TARGET_IDS`: a grayscale byte as itself.
        F::R8_UNORM => texels.flat_map(|t| [t[0], t[0], t[0], 255]).collect(),
        // `VICTORY_VK_CAPTURE_TARGET_IDS`: a `[lo, hi]` pair of words (the
        // visibility buffer); R and G the top two bytes of `hi`, B any bit
        // set. The exact words go to a `.bin` beside it ([`save_raw`]).
        F::R32G32_UINT => texels
            .flat_map(|t| {
                let lo = u32::from_le_bytes([t[0], t[1], t[2], t[3]]);
                let hi = u32::from_le_bytes([t[4], t[5], t[6], t[7]]);
                let any = if lo != 0 || hi != 0 { 255 } else { 0 };
                [
                    ((hi >> 24) & 0xff) as u8,
                    ((hi >> 16) & 0xff) as u8,
                    any,
                    255,
                ]
            })
            .collect(),
        F::R16_SFLOAT => texels
            .flat_map(|t| {
                let c = unorm8(half_to_f32(u16::from_le_bytes([t[0], t[1]])));
                [c, c, c, 255]
            })
            .collect(),
        F::R16G16_SFLOAT => texels
            .flat_map(|t| {
                let c =
                    |i: usize| unorm8(half_to_f32(u16::from_le_bytes([t[2 * i], t[2 * i + 1]])));
                [c(0), c(1), 0, 255]
            })
            .collect(),
        F::R32_SFLOAT => texels
            .flat_map(|t| {
                let c = unorm8(f32::from_le_bytes([t[0], t[1], t[2], t[3]]));
                [c, c, c, 255]
            })
            .collect(),
        F::R16G16B16A16_SFLOAT => texels
            .flat_map(|t| {
                let c =
                    |i: usize| unorm8(half_to_f32(u16::from_le_bytes([t[2 * i], t[2 * i + 1]])));
                [c(0), c(1), c(2), c(3)]
            })
            .collect(),
        _ => return None,
    })
}

/// Reads `t` back once `after` has passed and saves it as the D3D12 path
/// saves a frame (`frame-<frame>.png`).
fn capture(b: &Backend, t: &VkTexture, after: GpuEpoch, frame: u64, color_space: u32) {
    // Wave B: a PQ (HDR10) frame's raw code values would look washed out
    // in a PNG: decoded to light, tone-mapped and sRGB-encoded instead
    // (`victory_vk::hdr::PqToSdr`, paper white as SDR white).
    let format = t.texture().format;
    let rgba = if victory_vk::hdr::is_hdr10(color_space) && victory_vk::hdr::ten_bit(format) {
        let paper = b
            .hdr
            .map_or_else(crate::hdr::paper_white, |l| l.paper_white_nits);
        read_rgba_raw(b, t, after, frame).and_then(|(_, raw)| {
            victory_vk::hdr::PqToSdr::new(format, paper).map(|c| c.convert(&raw))
        })
    } else {
        read_rgba(b, t, after, frame)
    };
    let Some(rgba) = rgba else {
        return;
    };
    let extent = extent_of(t);
    let (width, height) = (extent.width, extent.height);
    say_texels(&format!("frame-{frame}"), &rgba);
    crate::capture::save(frame, width, height, width as usize * 4, false, &rgba);
    SAVED.fetch_add(1, Relaxed);
    #[cfg(test)]
    tests::keep(frame, width, height, rgba);
}

/// `t`'s first level as RGBA8 once `after` has passed, or `None` (said
/// once per reason).
fn read_rgba(b: &Backend, t: &VkTexture, after: GpuEpoch, frame: u64) -> Option<Vec<u8>> {
    read_rgba_raw(b, t, after, frame).map(|e| e.0)
}

/// [`read_rgba`], and the read-back's exact bytes too.
fn read_rgba_raw(
    b: &Backend,
    t: &VkTexture,
    after: GpuEpoch,
    frame: u64,
) -> Option<(Vec<u8>, Vec<u8>)> {
    let tex = t.texture();
    let extent = extent_of(t);
    let (width, height) = (extent.width, extent.height);
    if !flat(t) || width == 0 || height == 0 {
        not_saved("the source is not a flat single-sample image");
        return None;
    }
    let Some(texel) = texel_bytes(tex.format) else {
        not_saved("the source's format is not converted");
        return None;
    };
    let bytes = match b.read_back_aspect(tex.image, extent, texel, after, aspect_of(tex.format)) {
        Ok(bytes) => bytes,
        Err(e) => {
            tracing::warn!(error = %e, frame, "vk: the frame could not be read back");
            not_saved("the read-back failed");
            return None;
        }
    };
    // The raw texels with any bit set (an HDR value too small for 8 bits
    // still counts), per mille.
    let raw_nonzero = bytes
        .chunks_exact(texel as usize)
        .filter(|t| t.iter().any(|b| *b != 0))
        .count() as u64
        * 1000
        / (bytes.len() as u64 / u64::from(texel)).max(1);
    tracing::info!(
        frame,
        raw_nonzero_per_mille = raw_nonzero,
        format = tex.format.as_raw(),
        width,
        height,
        "vk: a read-back's raw texels"
    );
    let Some(rgba) = to_rgba8(tex.format, &bytes) else {
        not_saved("the source's format is not converted");
        return None;
    };
    if rgba.len() != width as usize * height as usize * 4 {
        not_saved("the read-back is short");
        return None;
    }
    Some((rgba, bytes))
}

/// `VICTORY_VK_CAPTURE_TARGET_IDS=a,b,..` (comma-separated decimal texture
/// ids): these textures are read back on every capture frame, also when
/// no draw wrote them (a depth buffer, a UAV). Unset: empty.
pub(crate) fn capture_target_ids() -> &'static [u32] {
    static IDS: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    IDS.get_or_init(|| {
        std::env::var("VICTORY_VK_CAPTURE_TARGET_IDS")
            .map(|v| v.split(',').filter_map(|s| s.trim().parse().ok()).collect())
            .unwrap_or_default()
    })
}

/// Of a target picked by id, its exact texels beside the picture, no
/// quantisation: `<name>-r32g32u.bin` (`[lo, hi]` words of an R32G32_UINT,
/// little endian) or `<name>-d32f.bin` (`f32` depth), full size, tight rows.
fn save_raw(format: vk::Format, name: &str, bytes: &[u8]) {
    let ext = match format {
        vk::Format::R32G32_UINT => "r32g32u",
        vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT => "d32f",
        _ => return,
    };
    let Some(folder) = crate::capture::folder() else {
        return;
    };
    let path = folder.join(format!("{name}-{ext}.bin"));
    if let Err(e) = std::fs::write(&path, bytes) {
        tracing::warn!(error = %e, path = %path.display(), "vk: the raw texels were not saved");
    }
}

/// Of RGBA8 texels: how many in a thousand have some colour, and how many
/// some alpha.
fn texel_share(rgba: &[u8]) -> (u64, u64) {
    let n = (rgba.len() / 4) as u64;
    if n == 0 {
        return (0, 0);
    }
    let (mut colour, mut alpha) = (0u64, 0u64);
    for p in rgba.chunks_exact(4) {
        colour += u64::from(p[0] | p[1] | p[2] != 0);
        alpha += u64::from(p[3] != 0);
    }
    (colour * 1000 / n, alpha * 1000 / n)
}

/// Logs what a read-back holds (run 1117: the presented texture read all
/// zeros, alpha too).
pub(super) fn say_texels(name: &str, rgba: &[u8]) {
    let (colour, alpha) = texel_share(rgba);
    tracing::info!(
        name,
        colour_per_mille = colour,
        alpha_per_mille = alpha,
        "vk: a read-back's texels"
    );
}

/// `VICTORY_VK_UAV_TARGETS=1`: see `vklist::note_uav_targets`.
pub(crate) fn uav_targets_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_UAV_TARGETS").as_deref() == Ok("1"))
}

/// Per texture id: (dispatches naming it as a UAV, last frame, a shader).
/// Per (shader, why): UAV entries that resolved to no texture.
#[derive(Default)]
struct Uavs {
    by_id: std::collections::HashMap<u64, (u64, u64, String)>,
    missed: std::collections::HashMap<(String, &'static str), u64>,
}
static UAVS: Mutex<Option<Uavs>> = Mutex::new(None);

pub(crate) fn note_uav(id: Option<u64>, shader: &str, why: &'static str) {
    let frame = crate::frame::current();
    let mut g = UAVS.lock().unwrap_or_else(|e| e.into_inner());
    let u = g.get_or_insert_with(Default::default);
    match id {
        Some(id) => {
            let e = u.by_id.entry(id).or_insert((0, 0, shader.to_string()));
            e.0 += 1;
            e.1 = frame;
            // Every writer (a few), for the DLSS probe's exposure search.
            if !e.2.split('|').any(|s| s == shader) && e.2.len() < 400 {
                e.2.push('|');
                e.2.push_str(shader);
            }
        }
        None => *u.missed.entry((shader.to_string(), why)).or_insert(0) += 1,
    }
}

/// `VICTORY_VK_CAPTURE_PROGRAMS=a,b,..` (main 12-03, run 1226: the sky
/// LUTs are too small to be among the most-written): UAV targets of
/// programs whose name holds one of these are read back too.
pub(crate) fn capture_programs() -> &'static [String] {
    static P: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        std::env::var("VICTORY_VK_CAPTURE_PROGRAMS")
            .map(|v| {
                v.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .collect()
            })
            .unwrap_or_default()
    })
}

/// The UAV-written textures of this frame (most dispatches first), logged,
/// and the misses so far: (those of [`capture_programs`], the rest).
fn uav_picks(frame: u64) -> (Vec<u64>, Vec<u64>) {
    tracing::info!(
        frame,
        reads = crate::vkdesc::ALIAS_READS.load(Relaxed),
        "vk: R9G9B9E5 placed views read the written texture"
    );
    let g = UAVS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(u) = g.as_ref() else {
        return (Vec::new(), Vec::new());
    };
    let mut v: Vec<(u64, u64, String)> = u
        .by_id
        .iter()
        .filter(|(_, e)| e.1 + 1 >= frame)
        .map(|(id, e)| (*id, e.0, e.2.clone()))
        .collect();
    v.sort_by_key(|e| std::cmp::Reverse(e.1));
    let mut m: Vec<((String, &'static str), u64)> =
        u.missed.iter().map(|(k, n)| (k.clone(), *n)).collect();
    drop(g);
    for (id, n, shader) in &v {
        let (format, w, h) = crate::vk_tex::global()
            .by_id(victory_mem::TextureId(*id as u32))
            .map_or((0, 0, 0), |t| {
                let e = extent_of(&t);
                (t.texture().format.as_raw(), e.width, e.height)
            });
        tracing::info!(frame, id, dispatches = n, shader = %shader, vk_format = format, width = w, height = h, "vk: a texture this frame wrote as a UAV");
    }
    m.sort_by_key(|e| std::cmp::Reverse(e.1));
    for ((shader, why), n) in m.iter().take(40) {
        tracing::info!(frame, shader = %shader, why, entries = n, "vk: a UAV table entry that named no texture");
    }
    let wanted = capture_programs();
    let (named, rest): (Vec<_>, Vec<_>) = v
        .into_iter()
        .partition(|e| wanted.iter().any(|w| e.2.contains(w.as_str())));
    (
        named.into_iter().map(|e| e.0).collect(),
        rest.into_iter().map(|e| e.0).collect(),
    )
}

/// Run 1117: the presented texture reads zero though drawn into every frame.
/// The three targets drawn most (other than it) are read back beside it as
/// `frame-<n>-t<id>.png`, to tell a black scene from a pass that lost it.
/// Looked up by engine id: a target released since is not read.
fn capture_targets(b: &Backend, after: GpuEpoch, frame: u64, me: u64) {
    if crate::capture::in_burst(frame) {
        return;
    }
    let picks: Vec<u64> = {
        let w = writes();
        let Some(m) = w.as_ref() else {
            return;
        };
        // `VICTORY_VK_CAPTURE_TARGETS=n` (main 12-03, run 1217: the G-buffer
        // is whole but the picture dark): the n most-drawn targets this frame
        // drew into (default 3, any frame), each listed in the log.
        static N: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        let n = *N.get_or_init(|| {
            std::env::var("VICTORY_VK_CAPTURE_TARGETS")
                .ok()
                .and_then(|v| v.trim().parse().ok())
        });
        let mut v: Vec<(u64, u64)> = m
            .iter()
            .filter(|(id, e)| **id != me && e.0.is_some())
            .filter(|(_, e)| n.is_none() || e.2[0] + 1 >= frame || e.2[1] + 1 >= frame)
            .map(|(id, e)| (*id, e.1[0]))
            .collect();
        v.sort_by_key(|e| std::cmp::Reverse(e.1));
        if n.is_some() {
            for (id, draws) in &v {
                let e = &m[id];
                let t = e.0.as_ref().expect("filtered on a target");
                tracing::info!(
                    frame,
                    id,
                    draws,
                    clears = e.1[1],
                    copies = e.1[2],
                    dxgi = t.dxgi,
                    width = t.extent.0,
                    height = t.extent.1,
                    "vk: a target this frame drew into"
                );
            }
        }
        let mut picks: Vec<u64> = v.into_iter().take(n.unwrap_or(3)).map(|e| e.0).collect();
        drop(w);
        if uav_targets_on() {
            let (named, rest) = uav_picks(frame);
            for id in named
                .into_iter()
                .chain(rest.into_iter().take(n.unwrap_or(3)))
            {
                if !picks.contains(&id) {
                    picks.push(id);
                }
            }
        }
        picks
    };
    let bakes: Vec<u64> = BAKE_TARGETS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .take(8)
        .copied()
        .collect();
    let ids = capture_target_ids();
    let tagged = picks
        .into_iter()
        .map(|id| (id, "t"))
        .chain(ids.iter().map(|id| u64::from(*id)).map(|id| (id, "t")))
        .chain(bakes.into_iter().map(|id| (id, "bake")));
    let mut done: Vec<u64> = Vec::new();
    for (id, tag) in tagged {
        let Ok(tid) = u32::try_from(id) else {
            continue;
        };
        // An id both picked and named is read once.
        let named = tag == "t" && ids.contains(&tid);
        if named {
            if done.contains(&id) {
                continue;
            }
            done.push(id);
        }
        let Some(t) = crate::vk_tex::global().by_id(victory_mem::TextureId(tid)) else {
            tracing::info!(frame, id, "vk: a drawn target is gone; not read back");
            continue;
        };
        let Some((rgba, bytes)) = read_rgba_raw(b, &t, after, frame) else {
            continue;
        };
        // The title resource object, as the D3D12 dump names its files
        // (`VICTORY_DUMP_TARGETS`: frame-<n>-<i>-0x<object>-...), so the two
        // backends' targets pair up by name.
        let e = extent_of(&t);
        let name = match t.key() {
            crate::vk_tex::TexKey::Resource(o) => format!(
                "frame-{frame}-{tag}{id}-{:#x}-{}x{}-v{}",
                o,
                e.width,
                e.height,
                t.texture().format.as_raw()
            ),
            crate::vk_tex::TexKey::Placed { address, .. }
            | crate::vk_tex::TexKey::Handle(address) => {
                format!(
                    "frame-{frame}-{tag}{id}-p{address:#x}-{}x{}",
                    e.width, e.height
                )
            }
        };
        say_texels(&name, &rgba);
        crate::capture::save_as(&name, e.width, e.height, e.width as usize * 4, false, &rgba);
        if named {
            let raw_name = format!("frame-{frame}-t{id}-{}x{}", e.width, e.height);
            save_raw(t.texture().format, &raw_name, &bytes);
            save_stencil(b, &t, after, frame, &raw_name);
        }
    }
}

/// Mirror hunt (12-19): of a named depth target with stencil, its stencil
/// plane too: `<name>-s8.bin` (one byte a texel, tight rows) and a line of
/// how many texels hold each value.
fn save_stencil(b: &Backend, t: &VkTexture, after: GpuEpoch, frame: u64, name: &str) {
    let tex = t.texture();
    if !matches!(
        tex.format,
        vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D24_UNORM_S8_UINT
    ) || !flat(t)
    {
        return;
    }
    let extent = extent_of(t);
    let bytes = match b.read_back_aspect(tex.image, extent, 1, after, vk::ImageAspectFlags::STENCIL)
    {
        Ok(bytes) => bytes,
        Err(e) => {
            tracing::warn!(error = %e, frame, "vk: a stencil plane could not be read back");
            return;
        }
    };
    let mut counts = [0u64; 256];
    for &v in &bytes {
        counts[usize::from(v)] += 1;
    }
    let values: Vec<(usize, u64)> = (0..256)
        .filter(|&v| counts[v] != 0)
        .map(|v| (v, counts[v]))
        .collect();
    tracing::info!(
        frame,
        name,
        ?values,
        "vk: a stencil plane's values (value, texels)"
    );
    if let Some(folder) = crate::capture::folder() {
        let path = folder.join(format!("{name}-s8.bin"));
        if let Err(e) = std::fs::write(&path, &bytes) {
            tracing::warn!(error = %e, path = %path.display(), "vk: the stencil plane was not saved");
        }
    }
}

/// Tests only: the window is hidden, never shown on the desktop.
#[cfg(test)]
static HIDDEN: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;
    use crate::fence::FENCE_IIDS;
    use crate::list::{ALLOCATOR_IIDS, LIST_IIDS};
    use crate::object::{HRESULT, Iid, S_OK, slot};
    use crate::queue::for_tests::{execute_lists, queue};

    // --- pure helpers (CPU) ------------------------------------------------------------------

    #[test]
    fn vk_cpu_draws_since_counts_each_draw_once() {
        let seen = AtomicU64::new(0);
        assert_eq!(draws_since(&seen, 10), 10);
        assert_eq!(draws_since(&seen, 10), 0);
        assert_eq!(draws_since(&seen, 25), 15);
    }

    // vk-lead 12-02 (run 1117): a read-back's share of texels with colour and with alpha, per
    // mille; black with alpha is colourless, a colour with alpha 0 has no alpha.
    #[test]
    fn vk_cpu_both_swap_chain_buffers_count_as_presented() {
        // Run 1133: buffers 1 and 2 alternate; a draw into the one this frame
        // presents must be taken though the last present showed the other.
        note_presented(0x7001);
        note_presented(0x7002);
        note_presented(0x7001);
        assert!(was_presented(0x7001) && was_presented(0x7002));
        assert!(!was_presented(0x7003) && !was_presented(0));
    }

    #[test]
    fn vk_cpu_small_textures_decode_halves_and_floats_with_nan_and_inf() {
        // r1n: an exposure-like RGBA16F texel (1.0, NaN, +inf, 0) and an RGBA32F one.
        let h: Vec<u8> = [0x3c00u16, 0x7e00, 0x7c00, 0x0000]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let f = small_floats(vk::Format::R16G16B16A16_SFLOAT, &h).unwrap();
        assert_eq!(f[0], 1.0);
        assert!(f[1].is_nan() && f[2].is_infinite() && f[3] == 0.0, "{f:?}");
        let w: Vec<u8> = [2.5f32, -1.0, 0.0, f32::NAN]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let f = small_floats(vk::Format::R32G32B32A32_SFLOAT, &w).unwrap();
        assert_eq!(&f[..3], &[2.5, -1.0, 0.0]);
        assert!(f[3].is_nan());
        assert_eq!(small_texel(vk::Format::R32G32B32A32_SFLOAT), Some(16));
        assert_eq!(small_texel(vk::Format::R16G16B16A16_SFLOAT), Some(8));
        assert!(small_floats(vk::Format::R8G8B8A8_UNORM, &[0; 4]).is_none());
    }

    #[test]
    fn vk_cpu_a_read_backs_share_of_colour_and_alpha() {
        assert_eq!(texel_share(&[]), (0, 0));
        assert_eq!(texel_share(&[0, 0, 0, 0, 0, 0, 0, 255]), (0, 500));
        assert_eq!(texel_share(&[0, 9, 0, 0, 0, 0, 0, 0]), (500, 0));
        assert_eq!(texel_share(&[1, 1, 1, 1, 1, 1, 1, 1]), (1000, 1000));
    }

    // P8, vk-lead 12-02: the capture converts the four families the entry names to RGBA8 and
    // nothing else: 8-bit RGBA as it is, BGRA with red and blue swapped (both UNORM and sRGB, the
    // stored values are kept), 10:10:10:2 with each channel scaled to 8 bits (alpha 2 bits →
    // 0, 85, 170, 255), and half floats clamped to [0, 1] and rounded (NaN 0).
    #[test]
    fn vk_cpu_the_capture_converts_four_source_formats_to_rgba8() {
        use vk::Format as F;
        let rgba = [1u8, 2, 3, 4, 5, 6, 7, 8];
        assert_eq!(to_rgba8(F::R8G8B8A8_UNORM, &rgba), Some(rgba.to_vec()));
        assert_eq!(to_rgba8(F::R8G8B8A8_SRGB, &rgba), Some(rgba.to_vec()));
        assert_eq!(
            to_rgba8(F::B8G8R8A8_UNORM, &[10, 20, 30, 40]),
            Some(vec![30, 20, 10, 40])
        );
        assert_eq!(
            to_rgba8(F::B8G8R8A8_SRGB, &[10, 20, 30, 40]),
            Some(vec![30, 20, 10, 40])
        );
        // R 1023, G 512, B 0, A 3: red full, green just over half, alpha full.
        let packed: u32 = 1023 | 512 << 10 | 3 << 30;
        assert_eq!(
            to_rgba8(F::A2B10G10R10_UNORM_PACK32, &packed.to_le_bytes()),
            Some(vec![255, 128, 0, 255])
        );
        let low: u32 = 1 << 20 | 1 << 30; // B 1 of 1023 → 0, A 1 → 85
        assert_eq!(
            to_rgba8(F::A2B10G10R10_UNORM_PACK32, &low.to_le_bytes()),
            Some(vec![0, 0, 0, 85])
        );
        let halves = |h: [u16; 8]| -> Vec<u8> { h.iter().flat_map(|v| v.to_le_bytes()).collect() };
        // 1.0, 0.5, 0, 2.0 and -1.0, NaN, +inf, 0.3333.
        let texels = halves([
            0x3c00, 0x3800, 0x0000, 0x4000, 0xbc00, 0x7e00, 0x7c00, 0x3555,
        ]);
        assert_eq!(
            to_rgba8(F::R16G16B16A16_SFLOAT, &texels),
            Some(vec![255, 128, 0, 255, 0, 0, 255, 85])
        );
        // A format the capture does not convert is not saved.
        for f in [F::R8G8B8A8_UINT, F::R16_UINT, F::R16G16B16A16_UNORM] {
            assert_eq!(texel_bytes(f), None, "{f:?}");
            assert_eq!(to_rgba8(f, &rgba), None, "{f:?}");
        }
        assert_eq!(texel_bytes(F::R16G16B16A16_SFLOAT), Some(8));
        assert_eq!(texel_bytes(F::B8G8R8A8_UNORM), Some(4));
    }

    // P8, vk-lead 12-02: a reason is counted every time it is given and is new only the first
    // time (so it is said once); reasons are kept apart.
    #[test]
    fn vk_cpu_present_skips_are_counted_by_reason_and_new_once() {
        let r = Reasons::new();
        assert!(r.add("no window"));
        assert!(!r.add("no window"));
        assert!(r.add("the source is multisampled"));
        assert!(!r.add("no window"));
        assert_eq!(
            r.list(),
            [("no window", 3), ("the source is multisampled", 1)]
        );
    }

    // P8, vk-lead 12-02: half floats read as the format says: signed zero, subnormals, the
    // normal range, infinities and NaN.
    #[test]
    fn vk_cpu_half_floats_read_back_exactly() {
        assert_eq!(half_to_f32(0x3c00), 1.0);
        assert_eq!(half_to_f32(0xc000), -2.0);
        assert_eq!(half_to_f32(0x3555), 0.333_251_95);
        assert_eq!(half_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(half_to_f32(0x7bff), 65504.0);
        assert!(half_to_f32(0x7c00).is_infinite());
        assert!(half_to_f32(0x7e00).is_nan());
        assert_eq!(half_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(unorm8(0.5), 128);
        assert_eq!((unorm8(-3.0), unorm8(7.0), unorm8(f32::NAN)), (0, 255, 0));
    }

    // --- under vk, on the card ---------------------------------------------------------------

    /// What the capture saved last (the test hook of `capture`).
    static LAST: Mutex<Option<(u64, u32, u32, Vec<u8>)>> = Mutex::new(None);

    pub(super) fn keep(frame: u64, width: u32, height: u32, rgba: Vec<u8>) {
        *LAST.lock().unwrap_or_else(|e| e.into_inner()) = Some((frame, width, height, rgba));
    }

    /// A window of the STATIC class, never shown (no `WS_VISIBLE`), as the core's flip test makes.
    pub(super) fn hidden_window(width: u32, height: u32) -> Option<(isize, isize)> {
        use windows::Win32::System::LibraryLoader::GetModuleHandleW;
        use windows::Win32::UI::WindowsAndMessaging::{
            CreateWindowExW, WINDOW_EX_STYLE, WS_OVERLAPPEDWINDOW,
        };
        use windows::core::w;
        // SAFETY: plain Win32 calls; the window is ours, never shown, and goes with the process.
        unsafe {
            let instance = GetModuleHandleW(None).ok()?;
            let hwnd = CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("STATIC"),
                w!("victory P8 test (hidden)"),
                WS_OVERLAPPEDWINDOW,
                0,
                0,
                width as i32,
                height as i32,
                None,
                None,
                Some(instance.into()),
                None,
            )
            .ok()?;
            Some((hwnd.0 as isize, instance.0 as isize))
        }
    }

    /// Runs the test in a child of its own with the vk backend (latched once per process) and
    /// `env` besides. `true` in the child, where the test does its work. Run through
    /// `gpu-test.sh` (it sets `VICTORY_GPU_LOCK`, which the child inherits).
    fn in_vk(extra: &[(&str, &str)], name: &str) -> bool {
        if crate::backend::selected() == crate::backend::Backend::Vk {
            return true;
        }
        let mut env = vec![("VICTORY_BACKEND", "vk"), ("VICTORY_VK_VVL", "1")];
        env.extend_from_slice(extra);
        crate::test_child::run_self_in_child(
            &env,
            &format!("{name}: the backend is chosen once per process"),
        );
        false
    }

    /// In the child: the vk backend exists and the arena glue is attached; the flip's window is
    /// hidden.
    fn backend() -> &'static Backend {
        HIDDEN.store(true, Relaxed);
        crate::vk_arenas::register();
        crate::backend::vk().expect("the vk backend is made in the child")
    }

    fn vvl_clean() {
        let (errors, _warnings, first) = victory_vk::device::take_messages();
        assert_eq!(errors, 0, "validation errors: {first:?}");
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

    /// Whether `held` stayed true for all of `span`.
    fn stays(span: Duration, mut held: impl FnMut() -> bool) -> bool {
        let start = Instant::now();
        while start.elapsed() < span {
            if !held() {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        true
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

    fn fence(initial: u64) -> This {
        let mut f: This = std::ptr::null();
        assert_eq!(
            crate::fence::create(std::ptr::null(), initial, 0, &FENCE_IIDS[0], &mut f),
            S_OK
        );
        assert!(crate::fence::vk_of(f).is_some(), "a vk fence");
        f
    }

    fn cpu_signal(f: This, value: u64) -> HRESULT {
        slot::<extern "system" fn(This, u64) -> HRESULT>(f, 0x50)(f, value)
    }

    fn queue_wait(q: This, f: This, value: u64) -> HRESULT {
        slot::<extern "system" fn(This, This, u64) -> HRESULT>(q, 0x78)(q, f, value)
    }

    /// A committed render target of `format` (28: R8G8B8A8_UNORM), one level, one layer.
    fn render_target(format: u32, width: u32, height: u32) -> This {
        let heap: [u32; 5] = [1, 0, 0, 0, 0];
        let mut desc = [0u32; 14];
        desc[0] = 3;
        desc[4] = width;
        desc[6] = height;
        desc[7] = 1 | 1 << 16;
        desc[8] = format;
        desc[9] = 1;
        desc[12] = 1; // render target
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

    /// A render target view (device 0xa0) at a descriptor slot of ours.
    fn render_target_view(resource: This, memory: &mut Vec<u8>) -> u64 {
        memory.resize(256, 0);
        let handle = memory.as_mut_ptr() as u64;
        slot::<extern "system" fn(This, This, *const [u32; 6], u64)>(dev(), 0xa0)(
            dev(),
            resource,
            std::ptr::null(),
            handle,
        );
        handle
    }

    fn clear_rtv(l: This, handle: u64, color: [f32; 4]) {
        slot::<extern "system" fn(This, u64, *const [f32; 4], u32, *const [i32; 4])>(l, 0x1a0)(
            l,
            handle,
            &color,
            0,
            std::ptr::null(),
        );
    }

    /// A closed list that clears the target of `view` to `color` (the view's memory is the
    /// caller's); the list and its allocator.
    fn clear_list(view: u64, color: [f32; 4]) -> (This, This) {
        let a = allocator();
        let l = new_list(a);
        clear_rtv(l, view, color);
        close(l);
        (a, l)
    }

    /// The title's plane, `D3D12XBOX_PRESENT_PLANE_PARAMETERS` (0x48 bytes,
    /// as `queue::Plane`).
    #[repr(C)]
    struct Plane {
        token: u64,
        count: u32,
        resources: *const This,
        src_rects: *const [i32; 4],
        dest: *const [f32; 4],
        color_space: u32,
        scale_filter: u32,
        extended_count: u32,
        extended: *const u8,
        flags: u32,
    }

    /// PresentX (queue 0xf0) of one plane listing `resource`.
    fn present_x(q: This, resource: This) -> HRESULT {
        let list = [resource];
        let plane = Plane {
            token: 0,
            count: 1,
            resources: list.as_ptr(),
            src_rects: std::ptr::null(),
            dest: std::ptr::null(),
            color_space: 0,
            scale_filter: 0,
            extended_count: 0,
            extended: std::ptr::null(),
            flags: 0,
        };
        slot::<extern "system" fn(This, u32, *const Plane, *const u8) -> HRESULT>(q, 0xf0)(
            q,
            1,
            &plane,
            std::ptr::null(),
        )
    }

    /// PresentX (queue 0xf0) of two planes: `scene` (plane 0) and `ui`
    /// (plane 1, the interface), both SDR, the whole of each, as the
    /// Series S title presents them (0x48 bytes a plane).
    fn present_x2(q: This, scene: This, ui: This) -> HRESULT {
        let (l0, l1) = ([scene], [ui]);
        let plane = |list: &[This; 1]| Plane {
            token: 0,
            count: 1,
            resources: list.as_ptr(),
            src_rects: std::ptr::null(),
            dest: std::ptr::null(),
            color_space: 0,
            scale_filter: 0,
            extended_count: 0,
            extended: std::ptr::null(),
            flags: 0,
        };
        let planes = [plane(&l0), plane(&l1)];
        slot::<extern "system" fn(This, u32, *const Plane, *const u8) -> HRESULT>(q, 0xf0)(
            q,
            2,
            planes.as_ptr(),
            std::ptr::null(),
        )
    }

    /// The clear colour of 0.2, 0.6, 0.9, 1.0 as 8-bit texels.
    const CLEARED: [u8; 4] = [51, 153, 230, 255];

    // P8, vk-lead 12-02: a render target cleared by a list (P6) and presented by PresentX on the
    // direct queue, through the vtables: the submitter's flips go up by one per present with no
    // failure, the window was made hidden, and the frame named in `VICTORY_CAPTURE_FRAMES` is
    // saved: the capture's pixels are the clear colour (every texel, ±1 for rounding) and the
    // file is `frame-2.png` in the capture folder at half the source's size. VVL clean.
    #[test]
    fn gpu_vk_present_x_flips_a_cleared_target_and_captures_its_pixels() {
        let dir = tempfile::tempdir().expect("a capture folder");
        let folder = dir.path().to_str().expect("a utf-8 path").to_owned();
        if !in_vk(
            &[
                ("VICTORY_CAPTURE", &folder),
                ("VICTORY_CAPTURE_FRAMES", "2"),
            ],
            "gpu_vk_present_x_flips_a_cleared_target_and_captures_its_pixels",
        ) {
            return;
        }
        let b = backend();
        let (width, height) = (128, 96);
        let rt = render_target(28, width, height);
        let mut memory = Vec::new();
        let view = render_target_view(rt, &mut memory);
        let (a, l) = clear_list(view, [0.2, 0.6, 0.9, 1.0]);
        let q = queue(0);
        execute_lists(q, &[l]);
        let (flips0, errors0) = b.submit.flips();
        // Frame 1, then frame 2 (the one that is saved).
        assert_eq!(present_x(q, rt), S_OK);
        assert_eq!(present_x(q, rt), S_OK);
        assert!(
            within(Duration::from_secs(10), || b.submit.flips().0 >= flips0 + 2),
            "both flips were presented: {:?}",
            b.submit.flips()
        );
        assert_eq!(b.submit.flips(), (flips0 + 2, errors0), "none failed");
        let n = counts();
        assert_eq!(n.queued, 2, "two flips queued: {n:?}");
        assert!(n.skipped.is_empty(), "nothing skipped: {n:?}");
        assert!(n.captures_saved >= 1, "the named frame was saved: {n:?}");
        assert!(n.captures_skipped.is_empty(), "{n:?}");
        assert!(
            WINDOW.lock().unwrap().attached,
            "the swapchain is on the (hidden) window"
        );
        // The capture's pixels: the last saved is frame 2 (diagnostics builds also save frame 1).
        let (frame, w, h, rgba) = LAST.lock().unwrap().clone().expect("a capture was kept");
        assert_eq!((frame, w, h), (2, width, height));
        assert_eq!(rgba.len(), (width * height * 4) as usize);
        for (i, t) in rgba.chunks(4).enumerate() {
            assert!(
                t.iter()
                    .zip(CLEARED)
                    .all(|(&g, want)| g.abs_diff(want) <= 1),
                "texel {i} is the clear colour: {t:?}"
            );
        }
        // The file the D3D12 path would save: frame-2.png at half size.
        // (In the child the folder is the one the parent named in the environment, not `dir`.)
        let saved_in = std::path::PathBuf::from(
            std::env::var_os("VICTORY_CAPTURE").expect("the child has a capture folder"),
        );
        let png = std::fs::read(saved_in.join("frame-2.png")).expect("frame-2.png was saved");
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        let dim = |at: usize| u32::from_be_bytes(png[at..at + 4].try_into().unwrap());
        assert_eq!((dim(16), dim(20)), (width / 2, height / 2), "IHDR");
        vvl_clean();
        b.detach_window().expect("detach");
        for o in [l, a, rt, q] {
            assert_eq!(release(o), 0);
        }
        vvl_clean();
    }

    // Series S: a two-plane PresentX (the scene in plane 0, the interface in plane 1) flips
    // the scene with the interface laid over it (`device::composite`): both flips queued, none
    // skipped or failed, each laid the plane over, and the stride of the title's plane array is
    // 0x48 (plane 1's resource is found). VVL clean (with sync validation when
    // `VICTORY_VK_VVL_SYNC=1` is set for the run).
    #[test]
    fn gpu_vk_present_x_with_two_planes_lays_the_interface_over_the_scene() {
        if !in_vk(
            &[],
            "gpu_vk_present_x_with_two_planes_lays_the_interface_over_the_scene",
        ) {
            return;
        }
        let b = backend();
        let (width, height) = (128, 96);
        let scene = render_target(28, width, height);
        let ui = render_target(28, width, height);
        let mut memory = Vec::new();
        let scene_view = render_target_view(scene, &mut memory);
        let mut ui_memory = Vec::new();
        let ui_view = render_target_view(ui, &mut ui_memory);
        let (a0, l0) = clear_list(scene_view, [0.2, 0.6, 0.9, 1.0]);
        // Premultiplied: half-covering white.
        let (a1, l1) = clear_list(ui_view, [0.5, 0.5, 0.5, 0.5]);
        let q = queue(0);
        execute_lists(q, &[l0, l1]);
        let (flips0, errors0) = b.submit.flips();
        let laid0 = victory_vk::device::composite::laid();
        assert_eq!(present_x2(q, scene, ui), S_OK);
        assert_eq!(present_x2(q, scene, ui), S_OK);
        assert!(
            within(Duration::from_secs(10), || b.submit.flips().0 >= flips0 + 2),
            "both flips were presented: {:?}",
            b.submit.flips()
        );
        assert_eq!(b.submit.flips(), (flips0 + 2, errors0), "none failed");
        let n = counts();
        assert_eq!(n.queued, 2, "two flips queued: {n:?}");
        assert!(n.skipped.is_empty(), "nothing skipped: {n:?}");
        assert_eq!(
            victory_vk::device::composite::laid(),
            laid0 + 2,
            "the interface plane was laid over both flips"
        );
        vvl_clean();
        b.detach_window().expect("detach");
        for o in [l0, a0, l1, a1, scene, ui, q] {
            assert_eq!(release(o), 0);
        }
        vvl_clean();
    }

    // P8, vk-lead 12-02: a present behind a held Wait on its queue is not shown until the fence
    // is signalled. The queue waits for F ≥ 1, then runs a clear list; PresentX returns at once
    // (the flip is queued, held) but the submitter's flips stay put for 300 ms; a CPU signal of
    // F = 1 lets the clear and the flip through and the flip is presented. VVL clean.
    #[test]
    fn gpu_vk_a_present_behind_a_held_wait_is_shown_once_the_fence_is_signalled() {
        if !in_vk(
            &[],
            "gpu_vk_a_present_behind_a_held_wait_is_shown_once_the_fence_is_signalled",
        ) {
            return;
        }
        let b = backend();
        let rt = render_target(28, 64, 64);
        let mut memory = Vec::new();
        let view = render_target_view(rt, &mut memory);
        let (a, l) = clear_list(view, [0.2, 0.6, 0.9, 1.0]);
        let (q, f) = (queue(0), fence(0));
        let (flips0, errors0) = b.submit.flips();
        assert_eq!(queue_wait(q, f, 1), S_OK);
        execute_lists(q, &[l]);
        let asked = Instant::now();
        assert_eq!(present_x(q, rt), S_OK);
        assert!(
            asked.elapsed() < Duration::from_secs(5),
            "PresentX does not wait for the held queue"
        );
        assert_eq!(counts().queued, 1, "the flip is queued, held");
        assert!(
            stays(Duration::from_millis(300), || b.submit.flips().0 == flips0),
            "not shown while the queue's Wait is unmet"
        );
        assert_eq!(cpu_signal(f, 1), S_OK);
        assert!(
            within(Duration::from_secs(10), || b.submit.flips().0 == flips0 + 1),
            "shown once the fence is signalled: {:?}",
            b.submit.flips()
        );
        assert_eq!(b.submit.flips(), (flips0 + 1, errors0));
        vvl_clean();
        b.detach_window().expect("detach");
        for o in [f, l, a, rt, q] {
            assert_eq!(release(o), 0);
        }
        vvl_clean();
    }

    // P8, vk-lead 12-02: a present on a compute queue is skipped and counted, with no window
    // made and no flip: the counter of presents not on the direct queue goes up by one and the
    // submitter's flips stay put.
    #[test]
    fn gpu_vk_a_present_on_a_compute_queue_is_skipped_and_counted() {
        if !in_vk(
            &[],
            "gpu_vk_a_present_on_a_compute_queue_is_skipped_and_counted",
        ) {
            return;
        }
        let b = backend();
        let rt = render_target(28, 64, 64);
        let q = queue(2);
        let flips0 = b.submit.flips();
        let before = counts();
        assert_eq!(present_x(q, rt), S_OK);
        let after = counts();
        assert_eq!(after.not_graphics - before.not_graphics, 1);
        assert_eq!(after.queued, before.queued, "no flip queued");
        assert!(
            stays(Duration::from_millis(300), || b.submit.flips() == flips0),
            "nothing presented"
        );
        let w = WINDOW.lock().unwrap();
        assert!(
            w.window.is_none() && !w.attached,
            "no window was made for a skipped present"
        );
        drop(w);
        vvl_clean();
        for o in [rt, q] {
            assert_eq!(release(o), 0);
        }
    }
}
