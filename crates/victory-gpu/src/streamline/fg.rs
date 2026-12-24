//! DLSS Frame Generation on the Vulkan backend (`VICTORY_DLSS_G=2|3|4`,
//! default off), through NGX directly ([`super::ngx`]): NGX writes the
//! generated frames into images of ours and we pace and present them; no
//! Streamline swapchain proxy, no Reflex requirement.
//!
//! Per title frame N (DLSS Super Resolution must be on: its upscale hook is
//! where the depth and motion vectors are taken):
//!
//! 1. At the FidelityFX upscale (`vklist::Side::record_dlss`): the depth and
//!    motion vectors are copied into our ring ([`Inputs`]), and the camera
//!    noted ([`super::plan::Camera`], the jitter and motion scale DLSS SR
//!    gets).
//! 2. At the title's interface composite (the full-screen triangle that lays
//!    its off-screen UI layer over the picture: VS `0602c2384acbb3b2` / PS
//!    `a78d088fa55aa495` in SDR, run 2363; `VICTORY_DLSS_G_COMPOSITE`
//!    overrides; HDR10 has no such draw, [`HDR_OUTPUT_PASS`], so frame
//!    generation is off there): before the draw, the back buffer (the picture without the
//!    HUD) and the UI layer are copied into our ring (`vklist::fg`).
//! 3. At the flip ([`try_flip`]): one list of ours on the graphics queue,
//!    `M` evaluates (`MultiFrameCount = M`, `MultiFrameIndex = 1..=M`) of the
//!    HUD-less picture into `M` images; then [`Backend::present_fg`] shows
//!    the `M` generated images with the UI layer laid over each (our plane
//!    compositor, `device::composite`, premultiplied as the title's own
//!    blend; HDR10 in linear light) and then the title's own frame, paced
//!    by present metering or CPU spacing (`victory_vk::fg`).
//!
//! A frame without all of its inputs (menus without a 3D scene, loads, the
//! first frame, a size change) is shown alone and the next evaluate resets
//! the history. The switch is read at each flip, so an in-run A/B
//! (`bench_ab=VICTORY_DLSS_G`) flips it per lap.
//!
//! The camera for `ClipToPrevClip`: the reflections' view block (Ray
//! Reconstruction's `RrView`) of frames N and N-1; without both, the
//! identity (the motion vectors carry the camera's motion, as SR's
//! constants say).
//!
//! References (GPL-3.0 unless said): larp (the HUD-less ring and its reset
//! rule, the jitter's form), foxhound `1d0fa87f3` (the composite hashes and
//! "last draw into the back buffer"), OptiScaler (the init export, the MFG
//! loop, `FlipMeterFG_Vk`), Zexyen/Hotel-Luigi (the format and storage
//! traps on Vulkan). NVIDIA's headers are not copied (`ngx_abi`).

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use ash::vk;
use ash::vk::Handle;
use victory_vk::backend::{Backend, FlipPlane, FlipSource, Presented};

use super::ngx::{self, Feature};
use super::ngx_abi::{self as n, Params, key};
use super::plan::{self, Camera};
use super::rr::RrView;

/// The model's file, checked with the others in the Streamline folder.
pub const FG_SIGNED: [&str; 1] = ["nvngx_dlssg.dll"];

/// The interface composite's (vertex, pixel) shader hashes: SDR, where it
/// lays the UI over the finished picture (run 2363).
pub const COMPOSITES: [(&str, &str); 1] = [("0602c2384acbb3b2", "a78d088fa55aa495")];

/// HDR10's last pass into the back buffer (run 2428). It is no overlay: it
/// samples the scene (t257, `B10G11R11` at output size) and two more views
/// (t272/t274) and writes the whole PQ picture, so the back buffer before it
/// holds an older frame with its HUD (run 2452's copy showed the HUD).
/// Frame generation is off in HDR10 until the scene and UI are composed
/// apart (re-running this pass with the UI views blank, into our image).
pub const HDR_OUTPUT_PASS: (&str, &str) = ("8652ce3974dde3c4", "76cf21306691cd0c");

/// [`HDR_OUTPUT_PASS`]'s shaders.
pub(crate) fn is_hdr_output_pass(vs: &str, ps: &str) -> bool {
    vs.starts_with(HDR_OUTPUT_PASS.0) && ps.starts_with(HDR_OUTPUT_PASS.1)
}

/// Present metering: `auto` (when the device has it), on, off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Meter {
    Auto,
    On,
    Off,
}

/// What the user asked for, read from the environment once.
#[derive(Clone, Debug)]
pub struct Asked {
    /// `VICTORY_DLSS_G`: 0 off, 2/3/4 the multiplier (frames shown per
    /// title frame; capped by the card's `MultiFrameCountMax + 1`).
    pub multiplier: u32,
    /// `VICTORY_DLSS_G_METER`: `auto` (default), `1`, `0`.
    pub meter: Meter,
    /// `VICTORY_DLSS_G_COMPOSITE`: `vs:ps[,vs:ps]` (hash prefixes).
    pub composites: Vec<(String, String)>,
    /// `VICTORY_DLSS_G_LOG=1`: NGX's own log, verbose.
    pub verbose: bool,
    /// `VICTORY_DLSS_G_CAPTURE=1`: on captured frames, the generated
    /// images, the HUD-less copy and the UI layer are saved too.
    pub capture: bool,
}

/// The multiplier of a `VICTORY_DLSS_G` value: `1`/`2`/`2x`/`on` 2, `3`, `4`;
/// anything else (or `0`) off.
pub fn multiplier_of(v: &str) -> u32 {
    match v.trim().trim_end_matches(['x', 'X']) {
        "1" | "2" | "on" | "true" => 2,
        "3" => 3,
        "4" => 4,
        _ => 0,
    }
}

/// A `vs:ps[,vs:ps]` list.
pub fn composites_of(v: &str) -> Vec<(String, String)> {
    v.split(',')
        .filter_map(|p| {
            let (a, b) = p.trim().split_once(':')?;
            (!a.is_empty() && !b.is_empty()).then(|| (a.trim().to_owned(), b.trim().to_owned()))
        })
        .collect()
}

impl Asked {
    pub fn from_env() -> Asked {
        let var = |n: &str| std::env::var(n).ok();
        let composites = var("VICTORY_DLSS_G_COMPOSITE")
            .map(|v| composites_of(&v))
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| {
                COMPOSITES
                    .iter()
                    .map(|(a, b)| ((*a).to_owned(), (*b).to_owned()))
                    .collect()
            });
        Asked {
            multiplier: var("VICTORY_DLSS_G").map_or(0, |v| multiplier_of(&v)),
            meter: match var("VICTORY_DLSS_G_METER").as_deref().map(str::trim) {
                Some("1") | Some("on") => Meter::On,
                Some("0") | Some("off") => Meter::Off,
                _ => Meter::Auto,
            },
            composites,
            verbose: var("VICTORY_DLSS_G_LOG").is_some_and(|v| v.trim() == "1"),
            capture: var("VICTORY_DLSS_G_CAPTURE").is_some_and(|v| v.trim() == "1"),
        }
    }
}

static ASKED: OnceLock<Asked> = OnceLock::new();

pub fn asked() -> &'static Asked {
    ASKED.get_or_init(Asked::from_env)
}

/// Frame generation may run this session: asked at the start, or flipped
/// by an in-run A/B (which then starts at 2x unless a multiplier is set).
pub fn wanted() -> bool {
    asked().multiplier != 0 || crate::ab::bit("VICTORY_DLSS_G").is_some()
}

/// Live Frame Generation multiplier override (`u32::MAX` = use env/AB, `0` = off,
/// `2`/`3`/`4` = 2x/3x/4x).
static LIVE_MULT: AtomicU32 = AtomicU32::new(u32::MAX);

/// The switch as of this flip (`VICTORY_DLSS_G`, its A/B bit, or live menu override).
fn switch_on() -> bool {
    match LIVE_MULT.load(Relaxed) {
        u32::MAX => crate::toggled!("VICTORY_DLSS_G"),
        0 => false,
        _ => true,
    }
}

/// The multiplier asked for (2 when only the A/B turned it on).
fn multiplier() -> u32 {
    match LIVE_MULT.load(Relaxed) {
        u32::MAX => match asked().multiplier {
            0 => 2,
            m => m,
        },
        0 => 0,
        m => m.clamp(2, 4),
    }
}

/// Whether NGX Frame Generation is ready on this card (so the menu can toggle it live).
pub fn ready() -> bool {
    READY.load(Relaxed)
}

/// Maximum total frame multiplier the card supports (e.g. 2 on RTX 40, 4 on RTX 50).
pub fn max_multiplier() -> u32 {
    if !READY.load(Relaxed) {
        return 1;
    }
    (MAX_GEN.load(Relaxed).clamp(1, 3)) + 1
}

/// Current live multiplier: `0` (off), `2`, `3`, or `4`.
pub fn current_multiplier() -> u32 {
    if !switch_on() {
        0
    } else {
        multiplier().min(max_multiplier())
    }
}

/// Sets DLSS Frame Generation live (`0` = off, `2`/`3`/`4` = multiplier) and
/// updates swapchain extra-present count (remaking swapchain if needed).
pub fn set_live_multiplier(mult: u32) {
    let clamped = match mult {
        0 => 0,
        m => m.clamp(2, max_multiplier().max(2)),
    };
    LIVE_MULT.store(clamped, Relaxed);
    let extra = clamped.saturating_sub(1).min(3);
    victory_vk::fg::set_extra_presents(extra);
    if let Some(b) = crate::backend::vk_if_made() {
        b.request_swapchain_remake();
    }
}

/// NGX is up, the feature is available and the device has what it needs.
static READY: AtomicBool = AtomicBool::new(false);
/// Generated frames per title frame at most (the card's
/// `MultiFrameCountMax`).
static MAX_GEN: AtomicU32 = AtomicU32::new(1);
/// Present metering is on for the device.
static METER: AtomicBool = AtomicBool::new(false);
/// Off for the run, said once why.
static GIVEN_UP: AtomicBool = AtomicBool::new(false);

fn give_up(why: &str) {
    if !GIVEN_UP.swap(true, Relaxed) {
        READY.store(false, Relaxed);
        tracing::warn!(
            "DLSS-G is off for this run: {why}; frames are shown as the title makes them"
        );
        eprintln!("VIctory: DLSS Frame Generation is off for this run: {why}");
    }
}

/// The title's frames get generated ones between them at the next flip:
/// ready and switched on.
pub fn armed() -> bool {
    READY.load(Relaxed) && switch_on()
}

/// Inputs are taken (the copies at the upscale and the composite): armed,
/// or about to be (the switch may come on at the next lap).
pub(crate) fn taking() -> bool {
    READY.load(Relaxed) && switch_on()
}

/// The swapchain's extra images and semaphores for the generated presents
/// (before the window is attached).
fn before_window() {
    if wanted() {
        victory_vk::fg::set_extra_presents(multiplier().saturating_sub(1).min(3));
    }
}

/// The device was made and handed to Streamline (SR is ready): NGX is
/// started on it, the feature's support asked and the device's extensions
/// checked. Pre-initializes silently when `nvngx_dlssg.dll` is present (unless
/// `VICTORY_DLSS_G_PRELOAD=0`) so the in-game menu can enable FG live; zero
/// GPU images or NGX feature handles are allocated until FG is armed.
pub(crate) fn device_made(dev: &victory_vk::device::Device, model_dir: &std::path::Path) {
    let explicitly_wanted = wanted();
    let preload = !explicitly_wanted
        && !std::env::var("VICTORY_DLSS_G_PRELOAD").is_ok_and(|v| v.trim() == "0")
        && model_dir.join(FG_SIGNED[0]).is_file();
    if !explicitly_wanted && !preload {
        return;
    }
    if let Err(why) = start(dev, model_dir) {
        if explicitly_wanted {
            give_up(&why);
        } else {
            tracing::info!("DLSS-G preload skipped: {why}");
        }
    }
}

fn start(dev: &victory_vk::device::Device, model_dir: &std::path::Path) -> Result<(), String> {
    for name in FG_SIGNED {
        let path = std::path::absolute(model_dir.join(name)).map_err(|e| e.to_string())?;
        if !path.is_file() {
            return Err(format!(
                "no {name} in {} (the launcher's DLSS download has it)",
                model_dir.display()
            ));
        }
        super::verify_signature(&path)?;
    }
    let core = ngx::get()?;
    if let Some(need) = ngx::device_extensions(
        core,
        dev.instance.handle().as_raw(),
        dev.pdev.as_raw(),
        model_dir,
    ) {
        let missing: Vec<&String> = need
            .iter()
            .filter(|e| !dev.enabled.iter().any(|x| x == *e))
            .collect();
        tracing::info!(
            needed = ?need,
            ?missing,
            "DLSS-G: the device extensions NGX asks for frame generation"
        );
        if !missing.is_empty() {
            return Err(format!(
                "the device lacks {missing:?} that frame generation needs"
            ));
        }
    }
    ngx::init(core, dev, model_dir, asked().verbose)?;
    let caps = ngx::caps(core)?;
    tracing::info!(
        available = caps.available,
        init_result = format_args!("{:#x} {}", caps.init_result, n::result_name(caps.init_result)),
        needs_driver = caps.needs_driver,
        min_driver = ?caps.min_driver,
        multi_frame_max = caps.multi_frame_max,
        core = %core.path.display(),
        "DLSS-G: NGX capabilities"
    );
    if !caps.available {
        return Err(format!(
            "frame generation is not available on this card or driver (init result {:#x} {}, needs a newer driver: {})",
            caps.init_result,
            n::result_name(caps.init_result),
            caps.needs_driver
        ));
    }
    MAX_GEN.store(caps.multi_frame_max.clamp(1, 3), Relaxed);
    METER.store(
        asked().meter != Meter::Off
            && dev
                .enabled
                .iter()
                .any(|e| e == victory_vk::fg::PRESENT_METERING_EXT),
        Relaxed,
    );
    READY.store(true, Relaxed);
    before_window();
    let m = generated_per_frame();
    tracing::info!(
        multiplier = multiplier(),
        generated_per_frame = m,
        metering = METER.load(Relaxed),
        switch = switch_on(),
        composites = ?asked().composites,
        "DLSS-G ready: {}x frame generation (VICTORY_DLSS_G; recompose UI; {} pacing)",
        m + 1,
        if METER.load(Relaxed) { "present metering" } else { "CPU" }
    );
    if switch_on() {
        println!(
            "dlss-g         frame generation {}x ({} generated per frame, {} pacing)",
            m + 1,
            m,
            if METER.load(Relaxed) {
                "metered"
            } else {
                "CPU"
            }
        );
    } else {
        tracing::info!(
            max_multiplier = max_multiplier(),
            metering = METER.load(Relaxed),
            "DLSS-G preloaded (off; ready for live toggle in F1 menu)"
        );
    }
    Ok(())
}

/// Generated images per title frame: the multiplier less one, at most the
/// card's `MultiFrameCountMax`.
pub fn generated_per_frame() -> u32 {
    multiplier()
        .saturating_sub(1)
        .clamp(1, MAX_GEN.load(Relaxed).max(1))
}

/// Whether a draw's (vertex, pixel) hashes are the interface composite's.
pub(crate) fn is_composite(vs: &str, ps: &str) -> bool {
    asked()
        .composites
        .iter()
        .any(|(a, b)| vs.starts_with(a.as_str()) && ps.starts_with(b.as_str()))
}

// ---- our images ----------------------------------------------------------

/// One image of ours: device-local, its own memory, a view of mip 0.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Plane {
    pub image: vk::Image,
    pub memory: vk::DeviceMemory,
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub extent: [u32; 2],
    /// The view's aspect (depth alone for a depth/stencil format).
    pub aspect: vk::ImageAspectFlags,
    /// Every aspect of the format (its barriers).
    pub all: vk::ImageAspectFlags,
}

impl Plane {
    fn destroy(&self, d: &ash::Device) {
        // SAFETY: ours; nothing still to run names it (the caller's).
        unsafe {
            d.destroy_image_view(self.view, None);
            d.destroy_image(self.image, None);
            d.free_memory(self.memory, None);
        }
    }

    fn resource(&self, read_write: bool) -> n::ResourceVk {
        n::ResourceVk::image(
            self.view.as_raw(),
            self.image.as_raw(),
            self.aspect.as_raw(),
            self.format.as_raw() as u32,
            self.extent,
            read_write,
        )
    }

    fn vk_extent(&self) -> vk::Extent2D {
        vk::Extent2D {
            width: self.extent[0],
            height: self.extent[1],
        }
    }
}

fn make_plane(
    b: &Backend,
    format: vk::Format,
    extent: [u32; 2],
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
) -> Result<Plane, &'static str> {
    let d = &b.dev.device;
    let ci = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D {
            width: extent[0].max(1),
            height: extent[1].max(1),
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    // SAFETY: a valid create info; destroyed below on failure.
    let image = unsafe { d.create_image(&ci, None) }.map_err(|_| "vkCreateImage failed")?;
    // SAFETY: our image.
    let req = unsafe { d.get_image_memory_requirements(image) };
    let free = |m: Option<vk::DeviceMemory>| {
        // SAFETY: ours, never named by a command.
        unsafe {
            d.destroy_image(image, None);
            if let Some(m) = m {
                d.free_memory(m, None);
            }
        }
    };
    let Some(ty) = b
        .dev
        .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
    else {
        free(None);
        return Err("no device-local memory type");
    };
    let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
    let mut prio = vk::MemoryPriorityAllocateInfoEXT::default();
    let ai = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(ty)
        .push_next(&mut dedicated);
    let ai =
        victory_vk::vram::with_priority(&b.dev, ai, &mut prio, victory_vk::vram::Site::Scratch);
    // SAFETY: a valid allocate info.
    let memory = match unsafe { d.allocate_memory(&ai, None) } {
        Ok(m) => m,
        Err(_) => {
            free(None);
            return Err("vkAllocateMemory failed");
        }
    };
    // SAFETY: a fresh image and its own memory.
    if unsafe { d.bind_image_memory(image, memory, 0) }.is_err() {
        free(Some(memory));
        return Err("vkBindImageMemory failed");
    }
    let all = aspect;
    let aspect = if all.contains(vk::ImageAspectFlags::DEPTH) {
        vk::ImageAspectFlags::DEPTH
    } else {
        all
    };
    let info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(aspect)
                .level_count(1)
                .layer_count(1),
        );
    // SAFETY: a live, bound image.
    let view = match unsafe { d.create_image_view(&info, None) } {
        Ok(v) => v,
        Err(_) => {
            free(Some(memory));
            return Err("vkCreateImageView failed");
        }
    };
    Ok(Plane {
        image,
        memory,
        view,
        format,
        extent,
        aspect,
        all,
    })
}

/// Slots of each input ring: a slot is written again three title frames
/// later (the flip that read it has passed: N-2 pacing).
const RING: usize = 3;

const COPY_DST: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
    vk::ImageUsageFlags::TRANSFER_DST.as_raw()
        | vk::ImageUsageFlags::TRANSFER_SRC.as_raw()
        | vk::ImageUsageFlags::SAMPLED.as_raw(),
);
const GEN_USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
    vk::ImageUsageFlags::STORAGE.as_raw()
        | vk::ImageUsageFlags::SAMPLED.as_raw()
        | vk::ImageUsageFlags::TRANSFER_SRC.as_raw()
        | vk::ImageUsageFlags::TRANSFER_DST.as_raw(),
);

/// A ring of one kind of input, made for one format and size.
struct Ring {
    planes: Vec<Plane>,
    next: usize,
}

impl Ring {
    fn make(
        b: &Backend,
        format: vk::Format,
        extent: [u32; 2],
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
        n: usize,
    ) -> Result<Ring, &'static str> {
        let mut planes = Vec::with_capacity(n);
        for _ in 0..n {
            match make_plane(b, format, extent, usage, aspect) {
                Ok(p) => planes.push(p),
                Err(e) => {
                    for p in &planes {
                        p.destroy(&b.dev.device);
                    }
                    return Err(e);
                }
            }
        }
        Ok(Ring { planes, next: 0 })
    }

    fn fits(&self, format: vk::Format, extent: [u32; 2]) -> bool {
        self.planes
            .first()
            .is_some_and(|p| p.format == format && p.extent == extent)
    }

    fn take(&mut self) -> Plane {
        let p = self.planes[self.next % self.planes.len()];
        self.next = self.next.wrapping_add(1);
        p
    }
}

/// A copy into a ring slot: which plane, and the sequence it was taken at.
#[derive(Clone, Copy, Debug)]
struct Taken {
    plane: Plane,
    seq: u64,
}

/// The camera as the upscale named it, with the multipliers DLSS SR uses.
#[derive(Clone, Copy, Debug)]
struct CamNote {
    cam: Camera,
    jitter_mul: [f32; 2],
    mvec_mul: [f32; 2],
}

/// The inputs taken this frame, and the rings they are in.
#[derive(Default)]
struct Inputs {
    depth: Option<Ring>,
    mv: Option<Ring>,
    hudless: Option<Ring>,
    ui: Option<Ring>,
    gens: Option<Ring>,
    last_depth: Option<Taken>,
    last_mv: Option<Taken>,
    last_cam: Option<CamNote>,
    /// The HUD-less copy and the back buffer's texture id it was taken
    /// from; the UI layer's copy, if the composite had one.
    last_hudless: Option<(Taken, u64)>,
    last_ui: Option<Taken>,
    /// The sequence of the last flip that used inputs (inputs older than it
    /// are stale).
    flip_seq: u64,
    /// Rings replaced (sizes changed): destroyed a few flips later, once
    /// everything submitted by then has run.
    graveyard: Vec<(u64, Vec<Plane>)>,
    /// The camera views of the last two frames (reflections' view block).
    views: [Option<RrView>; 2],
}

static INPUTS: Mutex<Option<Inputs>> = Mutex::new(None);
static SEQ: AtomicU64 = AtomicU64::new(1);

fn inputs() -> std::sync::MutexGuard<'static, Option<Inputs>> {
    INPUTS.lock().unwrap_or_else(|e| e.into_inner())
}

/// A ring of `format`/`extent` (made or re-made; the old one to the
/// graveyard).
fn ring<'a>(
    b: &Backend,
    slot: &'a mut Option<Ring>,
    graveyard: &mut Vec<(u64, Vec<Plane>)>,
    format: vk::Format,
    extent: [u32; 2],
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
    n: usize,
) -> Result<&'a mut Ring, &'static str> {
    if slot
        .as_ref()
        .is_none_or(|r| !r.fits(format, extent) || r.planes.len() < n)
    {
        let made = Ring::make(b, format, extent, usage, aspect, n)?;
        tracing::info!(
            ?format,
            width = extent[0],
            height = extent[1],
            count = n,
            "DLSS-G: images of ours made"
        );
        if let Some(old) = slot.replace(made) {
            graveyard.push((SEQ.load(Relaxed), old.planes));
        }
    }
    Ok(slot.as_mut().expect("made above"))
}

/// The camera view of a frame (the reflections' view block), kept with
/// the one before it.
pub(crate) fn note_view(v: RrView) {
    let mut g = inputs();
    let s = g.get_or_insert_with(Default::default);
    if s.views[1].is_some_and(|p| p.frame == v.frame) {
        s.views[1] = Some(v);
    } else {
        s.views[0] = s.views[1];
        s.views[1] = Some(v);
    }
}

/// What an image copy into a plane needs.
pub(crate) struct CopyFrom {
    pub image: vk::Image,
    pub format: vk::Format,
    pub extent: [u32; 2],
    pub aspect: vk::ImageAspectFlags,
}

/// The plane the upscale's depth and motion vectors go to, and the camera
/// noted. `None`: not taking inputs (or no image could be made).
pub(crate) fn upscale_slots(
    b: &Backend,
    depth: &CopyFrom,
    mv: &CopyFrom,
    cam: Camera,
    jitter_mul: [f32; 2],
    mvec_mul: [f32; 2],
) -> Option<(Plane, Plane)> {
    let mut g = inputs();
    let s = g.get_or_insert_with(Default::default);
    let seq = SEQ.fetch_add(1, Relaxed);
    let usage = COPY_DST;
    let d = ring(
        b,
        &mut s.depth,
        &mut s.graveyard,
        depth.format,
        depth.extent,
        usage,
        depth.aspect,
        RING,
    )
    .inspect_err(|e| super::once!(warn, "DLSS-G: no depth images: {e}"))
    .ok()?
    .take();
    let m = ring(
        b,
        &mut s.mv,
        &mut s.graveyard,
        mv.format,
        mv.extent,
        usage,
        mv.aspect,
        RING,
    )
    .inspect_err(|e| super::once!(warn, "DLSS-G: no motion vector images: {e}"))
    .ok()?
    .take();
    s.last_depth = Some(Taken { plane: d, seq });
    s.last_mv = Some(Taken { plane: m, seq });
    s.last_cam = Some(CamNote {
        cam,
        jitter_mul,
        mvec_mul,
    });
    Some((d, m))
}

/// The planes the composite's back buffer (texture `target_id`) and UI
/// layer go to.
pub(crate) fn composite_slots(
    b: &Backend,
    target: &CopyFrom,
    target_id: u64,
    ui: Option<&CopyFrom>,
) -> Option<(Plane, Option<Plane>)> {
    let mut g = inputs();
    let s = g.get_or_insert_with(Default::default);
    let seq = SEQ.fetch_add(1, Relaxed);
    let h = ring(
        b,
        &mut s.hudless,
        &mut s.graveyard,
        target.format,
        target.extent,
        COPY_DST,
        vk::ImageAspectFlags::COLOR,
        RING,
    )
    .inspect_err(|e| super::once!(warn, "DLSS-G: no HUD-less images: {e}"))
    .ok()?
    .take();
    let u = match ui {
        Some(u) => Some(
            ring(
                b,
                &mut s.ui,
                &mut s.graveyard,
                u.format,
                u.extent,
                COPY_DST,
                vk::ImageAspectFlags::COLOR,
                RING,
            )
            .inspect_err(|e| super::once!(warn, "DLSS-G: no UI images: {e}"))
            .ok()?
            .take(),
        ),
        None => None,
    };
    s.last_hudless = Some((Taken { plane: h, seq }, target_id));
    s.last_ui = u.map(|plane| Taken { plane, seq });
    Some((h, u))
}

// ---- the camera ----------------------------------------------------------

fn mul(a: &n_mat::M, b: &n_mat::M) -> n_mat::M {
    let mut out = [[0.0f32; 4]; 4];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

mod n_mat {
    pub type M = [[f32; 4]; 4];
}

/// What one evaluate is told of the camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FgCamera {
    pub view_to_clip: n_mat::M,
    pub clip_to_view: n_mat::M,
    pub clip_to_prev_clip: n_mat::M,
    pub prev_clip_to_clip: n_mat::M,
    pub jitter: [f32; 2],
    pub mvec_scale: [f32; 2],
    pub pos: [f32; 3],
    pub up: [f32; 3],
    pub right: [f32; 3],
    pub fwd: [f32; 3],
    pub near: f32,
    pub far: f32,
    pub fov: f32,
    pub aspect: f32,
    pub depth_inverted: bool,
    /// The matrices came from two views (else the identity: the motion
    /// vectors carry the camera's motion).
    pub from_views: bool,
}

/// The camera of an evaluate: SR's constants (projection, jitter, motion
/// scale), and with the views of this frame and the one before, the
/// right-handed projection of the title's scales and
/// `clipToPrevClip = clipToView(N) · viewToWorld(N) · worldToView(N-1) ·
/// viewToClip(N-1)` (row vectors), and its inverse.
pub fn fg_camera(
    c: &Camera,
    jitter_mul: [f32; 2],
    mvec_mul: [f32; 2],
    now: Option<&RrView>,
    prev: Option<&RrView>,
) -> FgCamera {
    let k = c.constants(jitter_mul, mvec_mul);
    let mut out = FgCamera {
        view_to_clip: k.camera_view_to_clip,
        clip_to_view: k.clip_to_camera_view,
        clip_to_prev_clip: plan::IDENTITY,
        prev_clip_to_clip: plan::IDENTITY,
        jitter: k.jitter_offset,
        mvec_scale: k.mvec_scale,
        pos: k.camera_pos,
        up: k.camera_up,
        right: k.camera_right,
        fwd: k.camera_fwd,
        near: k.camera_near,
        far: k.camera_far,
        fov: k.camera_fov,
        aspect: k.camera_aspect_ratio,
        depth_inverted: c.depth_inverted(),
        from_views: false,
    };
    let (Some(now), Some(prev)) = (now, prev) else {
        return out;
    };
    let o = c.planes_in_order();
    let proj =
        |v: &RrView| plan::projection_rh(o.near, o.far, v.scale[0], v.scale[1], c.depth_inverted());
    let p_now = proj(now);
    let p_prev = proj(prev);
    let Some(inv_now) = plan::invert(&p_now) else {
        return out;
    };
    let m = mul(
        &mul(&mul(&inv_now, &now.view_to_world()), &prev.world_to_view()),
        &p_prev,
    );
    let Some(back) = plan::invert(&m) else {
        return out;
    };
    out.view_to_clip = p_now;
    out.clip_to_view = inv_now;
    out.clip_to_prev_clip = m;
    out.prev_clip_to_clip = back;
    out.pos = now.pos;
    out.right = now.vtw[0];
    out.up = now.vtw[1];
    out.fwd = now.vtw[2].map(|v| -v);
    out.near = o.near;
    out.far = o.far;
    out.from_views = true;
    out
}

// ---- the flip -------------------------------------------------------------

/// The feature, and what the flips keep between frames.
struct State {
    feature: Option<Feature>,
    /// The next evaluate resets the history.
    reset: bool,
    last_flip: Option<Instant>,
    /// EMA of the title's flip interval (ns).
    interval_ns: f64,
    /// Counters since the last `FG_STATS`.
    evals: u64,
    failed: u64,
    no_inputs: u64,
    resets: u64,
    cam_identity: u64,
    flips: u64,
    since: Option<Instant>,
    /// Was armed at the last flip (an off stretch resets on return).
    was_on: bool,
    frame_id: u64,
    /// The frame of the newest view a flip used.
    last_view: Option<u64>,
}

static STATE: Mutex<State> = Mutex::new(State {
    feature: None,
    reset: true,
    last_flip: None,
    interval_ns: 16_666_667.0,
    evals: 0,
    failed: 0,
    no_inputs: 0,
    resets: 0,
    cam_identity: 0,
    flips: 0,
    since: None,
    was_on: false,
    frame_id: 0,
    last_view: None,
});

fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Why a flip had no generated frames (counted, the first few said).
fn no_gen(st: &mut State, why: &'static str) {
    st.no_inputs += 1;
    st.reset = true;
    static SEEN: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&why) && seen.len() < 32 {
        seen.push(why);
        tracing::info!("DLSS-G: a flip without generated frames: {why} (said once per reason)");
    }
}

/// The barrier of a whole image from one layout to another, every access
/// ordered.
fn layout(
    p: &Plane,
    from: vk::ImageLayout,
    to: vk::ImageLayout,
) -> vk::ImageMemoryBarrier2<'static> {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(S::ALL_COMMANDS)
        .src_access_mask(A::MEMORY_WRITE)
        .dst_stage_mask(S::ALL_COMMANDS)
        .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)
        .old_layout(from)
        .new_layout(to)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(p.image)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(p.all)
                .level_count(1)
                .layer_count(1),
        )
}

/// The inputs of this flip of texture `target_id`, if all are there and
/// fresh (taken since the last flip that used inputs).
struct FlipInputs {
    hudless: Plane,
    ui: Option<Plane>,
    depth: Plane,
    mv: Plane,
    cam: CamNote,
    gens: Vec<Plane>,
    views: [Option<RrView>; 2],
}

fn take_inputs(b: &Backend, target_id: u64, m: u32) -> Result<FlipInputs, &'static str> {
    let mut g = inputs();
    let s = g.get_or_insert_with(Default::default);
    // The graveyard: what was replaced 8+ sequences ago, after everything
    // submitted so far has run.
    let now = SEQ.load(Relaxed);
    let (old, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut s.graveyard)
        .into_iter()
        .partition(|(at, _)| now.saturating_sub(*at) > 24);
    s.graveyard = keep;
    if !old.is_empty() {
        let dev = b.dev.clone();
        let planes: Vec<Plane> = old.into_iter().flat_map(|(_, p)| p).collect();
        b.submit.retire().after(
            b.submit.handle().submitted(),
            Box::new(move || {
                for p in planes {
                    p.destroy(&dev.device);
                }
            }),
        );
    }
    let fresh = |seq: u64| seq > s.flip_seq;
    let (h, id) = s.last_hudless.ok_or("no interface composite seen")?;
    if !fresh(h.seq) {
        return Err("no interface composite this frame");
    }
    if id != target_id {
        return Err("the composite's target is not the presented texture");
    }
    let d = s.last_depth.ok_or("no upscale seen")?;
    let mv = s.last_mv.ok_or("no upscale seen")?;
    let cam = s.last_cam.ok_or("no upscale seen")?;
    if !fresh(d.seq) {
        return Err("no upscale this frame");
    }
    let ui = s.last_ui.filter(|u| u.seq == h.seq).map(|u| u.plane);
    let hp = h.plane;
    let gens = ring(
        b,
        &mut s.gens,
        &mut s.graveyard,
        hp.format,
        hp.extent,
        GEN_USAGE,
        vk::ImageAspectFlags::COLOR,
        m as usize,
    )?
    .planes[..m as usize]
        .to_vec();
    s.flip_seq = SEQ.fetch_add(1, Relaxed);
    Ok(FlipInputs {
        hudless: hp,
        ui,
        depth: d.plane,
        mv: mv.plane,
        cam,
        gens,
        views: s.views,
    })
}

/// Whether the generated images were ever written (`UNDEFINED` before).
static GENS_INIT: Mutex<Vec<vk::Image>> = Mutex::new(Vec::new());

/// The flip of frame `frame` with frame generation: `src` is the title's
/// picture (with its HUD), `ui` its interface plane (a two-plane present;
/// none on this title). `Err` hands them back: not ours to show (off, or
/// the frame has no inputs), the plain flip shows them.
#[allow(clippy::result_large_err)]
pub(crate) fn try_flip(
    b: &Backend,
    frame: u64,
    target_id: u64,
    src: FlipSource,
    ui: Option<FlipPlane>,
) -> Result<victory_vk::Result<Presented>, (FlipSource, Option<FlipPlane>)> {
    let on = armed();
    let mut st = state();
    st.frame_id += 1;
    let t = Instant::now();
    if let Some(last) = st.last_flip.replace(t) {
        let ns = t.duration_since(last).as_nanos() as f64;
        // Clamped to 8..100 ms, a slow EMA (a hitch moves it little).
        st.interval_ns += (ns.clamp(8e6, 1e8) - st.interval_ns) * 0.1;
    }
    if !on {
        if st.was_on {
            st.was_on = false;
            st.reset = true;
            tracing::info!(frame, "DLSS-G: off (the switch); frames shown as made");
        }
        return Err((src, ui));
    }
    if !st.was_on {
        st.was_on = true;
        st.reset = true;
        tracing::info!(frame, "DLSS-G: on");
    }
    if ui.is_some() {
        no_gen(
            &mut st,
            "a two-plane present (the interface plane is the title's)",
        );
        return Err((src, ui));
    }
    let m = generated_per_frame();
    let fin = match take_inputs(b, target_id, m) {
        Ok(f) => f,
        Err(why) => {
            no_gen(&mut st, why);
            say_stats(&mut st);
            return Err((src, ui));
        }
    };
    let Some(core) = ngx::get().ok() else {
        return Err((src, ui));
    };
    // The list of ours: the feature (made or re-made), the evaluates.
    let heaps = b.heap.addrs(&b.samplers);
    let mut rec = match victory_vk::list::Recorder::begin(&b.dev, &b.arenas, &b.writer, heaps) {
        Ok(r) => r,
        Err(e) => {
            super::once!(warn, error = %e, "DLSS-G: no recording for the evaluates");
            no_gen(&mut st, "no recording");
            return Err((src, ui));
        }
    };
    let render = fin.cam.cam.render;
    let fkey = (fin.hudless.extent, fin.hudless.format.as_raw(), render);
    let hdr = victory_vk::hdr::is_hdr10(src.color_space);
    // The camera pair: two consecutive frames' views, the newer not used
    // by a flip before (else the identity).
    let pair = match fin.views {
        [Some(p), Some(v)] if v.frame == p.frame + 1 && Some(v.frame) != st.last_view => {
            st.last_view = Some(v.frame);
            Some((v, p))
        }
        _ => None,
    };
    let cam = fg_camera(
        &fin.cam.cam,
        fin.cam.jitter_mul,
        fin.cam.mvec_mul,
        pair.as_ref().map(|(v, _)| v),
        pair.as_ref().map(|(_, p)| p),
    );
    if !cam.from_views {
        st.cam_identity += 1;
    }
    let device = b.dev.device.handle().as_raw();
    let stale = st.feature.as_ref().is_some_and(|f| f.key != fkey);
    if stale && let Some(old) = st.feature.take() {
        // Released once everything recorded with it has run.
        let r = {
            let h = b.submit.handle();
            let _ = h.wait_epoch(h.submitted(), 2_000_000_000);
            old.release(core)
        };
        tracing::info!(
            result = n::result_name(r),
            "DLSS-G: the feature released (a size or format changed)"
        );
        st.reset = true;
    }
    let reset = std::mem::take(&mut st.reset);
    if reset {
        st.resets += 1;
    }
    let first_init: Vec<bool> = {
        let mut seen = GENS_INIT.lock().unwrap_or_else(|e| e.into_inner());
        fin.gens
            .iter()
            .map(|g| {
                let fresh = !seen.contains(&g.image);
                if fresh {
                    seen.push(g.image);
                }
                fresh
            })
            .collect()
    };
    let frame_id = st.frame_id;
    let mut feature = st.feature.take();
    let d = &b.dev.device;
    let recorded = rec.external_foreign(|cb| -> Result<u32, String> {
        let cbr = cb.as_raw();
        let read = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        let general = vk::ImageLayout::GENERAL;
        let mut ins = vec![
            layout(&fin.hudless, general, read),
            layout(&fin.depth, general, read),
            layout(&fin.mv, general, read),
        ];
        for (g, fresh) in fin.gens.iter().zip(&first_init) {
            let from = if *fresh {
                vk::ImageLayout::UNDEFINED
            } else {
                general
            };
            ins.push(layout(g, from, general));
        }
        // SAFETY: a recording command buffer; barriers of our live images.
        unsafe {
            d.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default().image_memory_barriers(&ins),
            )
        };
        if feature.is_none() {
            let f = Feature::create(
                core,
                device,
                cbr,
                fin.hudless.extent,
                fin.hudless.format.as_raw(),
                render,
            )?;
            if let Some(v) = ngx::model_version(&f) {
                tracing::info!(version = format_args!("{v:#x}"), "DLSS-G: model version");
            }
            tracing::info!(
                width = fin.hudless.extent[0],
                height = fin.hudless.extent[1],
                format = ?fin.hudless.format,
                render = ?render,
                "DLSS-G: feature made"
            );
            feature = Some(f);
        }
        let f = feature.as_ref().expect("made above");
        let e = f.eval;
        let mut back = fin.hudless.resource(false);
        let mut depth = fin.depth.resource(false);
        let mut mv = fin.mv.resource(false);
        let mut m4 = [
            cam.view_to_clip,
            cam.clip_to_view,
            plan::IDENTITY,
            cam.clip_to_prev_clip,
            cam.prev_clip_to_clip,
        ];
        set_common(&e, &cam, hdr, frame_id, render);
        e.set_ptr(key::BACKBUFFER, (&raw mut back).cast());
        e.set_ptr(key::DEPTH, (&raw mut depth).cast());
        e.set_ptr(key::MVECS, (&raw mut mv).cast());
        e.set_ptr(key::HUDLESS, std::ptr::null_mut());
        e.set_ptr(key::UI, std::ptr::null_mut());
        e.set_ptr(key::UI_ALPHA, std::ptr::null_mut());
        e.set_ptr(key::DISTORTION_FIELD, std::ptr::null_mut());
        e.set_ptr(key::OUTPUT_REAL, std::ptr::null_mut());
        e.set_ptr(key::OUTPUT_DISABLE_INTERPOLATION, std::ptr::null_mut());
        e.set_ptr(key::VIEW_TO_CLIP, m4[0].as_mut_ptr().cast());
        e.set_ptr(key::CLIP_TO_VIEW, m4[1].as_mut_ptr().cast());
        e.set_ptr(key::CLIP_TO_LENS_CLIP, m4[2].as_mut_ptr().cast());
        e.set_ptr(key::CLIP_TO_PREV_CLIP, m4[3].as_mut_ptr().cast());
        e.set_ptr(key::PREV_CLIP_TO_CLIP, m4[4].as_mut_ptr().cast());
        e.set_u32(key::MULTI_FRAME_COUNT, m);
        let mut outs: Vec<n::ResourceVk> = fin.gens.iter().map(|g| g.resource(true)).collect();
        let mut code = n::RESULT_SUCCESS;
        for (i, out) in outs.iter_mut().enumerate() {
            e.set_u32(key::MULTI_FRAME_INDEX, i as u32 + 1);
            e.set_u32(key::RESET, u32::from(reset && i == 0));
            e.set_ptr(key::OUTPUT_INTERPOLATED, std::ptr::from_mut(out).cast());
            code = f.evaluate(core, cbr);
            if n::failed(code) {
                break;
            }
        }
        // The inputs back to GENERAL (the next copies), everything NGX
        // wrote seen by the flips' blits.
        let outs_b = [
            layout(&fin.hudless, read, general),
            layout(&fin.depth, read, general),
            layout(&fin.mv, read, general),
        ];
        // SAFETY: as above.
        unsafe {
            d.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default().image_memory_barriers(&outs_b),
            )
        };
        Ok(code)
    });
    st.feature = feature;
    let code = match recorded {
        Some(Ok(c)) => c,
        Some(Err(why)) => {
            give_up(&why);
            drop(st);
            finish_quietly(b, rec, frame);
            return Err((src, ui));
        }
        None => {
            no_gen(&mut st, "the recording failed");
            return Err((src, ui));
        }
    };
    let rec = match rec.finish() {
        Ok(r) => r,
        Err(e) => {
            super::once!(warn, error = %e, "DLSS-G: the evaluates' recording could not finish");
            no_gen(&mut st, "the recording could not finish");
            return Err((src, ui));
        }
    };
    if let Err(e) = b.submit.submit(
        &b.dev,
        victory_vk::submit::QueueKind::Graphics,
        vec![rec],
        frame as u32,
    ) {
        super::once!(warn, error = %e, "DLSS-G: the evaluates could not be submitted");
        no_gen(&mut st, "the submit failed");
        return Err((src, ui));
    }
    let ok = !n::failed(code);
    if ok {
        st.evals += u64::from(m);
    } else {
        st.failed += 1;
        st.reset = true;
        super::once!(
            warn,
            code = format_args!("{code:#x}"),
            result = n::result_name(code),
            "DLSS-G: EvaluateFeature failed (the frame is shown alone; said once)"
        );
    }
    st.flips += 1;
    let meter = METER.load(Relaxed);
    let pace = victory_vk::fg::Pace {
        interval_ns: if meter {
            0
        } else {
            // A little short of the base interval over M + 1, so the
            // present queue drains rather than grows.
            (st.interval_ns / f64::from(m + 1) * 0.96) as u64
        },
        batch: if meter { m + 1 } else { 0 },
        generated: false,
        left: 0,
    };
    say_stats(&mut st);
    drop(st);
    let gens: Vec<(FlipSource, Option<FlipPlane>)> = if ok {
        fin.gens
            .iter()
            .map(|g| {
                let plane = fin.ui.map(|u| FlipPlane {
                    image: u.image,
                    extent: u.vk_extent(),
                    format: u.format,
                    src: None,
                    dest: None,
                    sampled: true,
                    color_space: victory_vk::hdr::COLOR_SPACE_SDR,
                    keep: None,
                });
                (
                    FlipSource {
                        image: g.image,
                        extent: g.vk_extent(),
                        format: g.format,
                        keep: None,
                        overlay: None,
                        sampled: true,
                        color_space: src.color_space,
                    },
                    plane,
                )
            })
            .collect()
    } else {
        Vec::new()
    };
    if ok
        && victory_vk::fg::offer(&victory_vk::fg::GeneratedFrame {
            frame,
            images: fin
                .gens
                .iter()
                .map(|g| (g.image, g.vk_extent(), g.format))
                .collect(),
            ui: fin.ui.map(|u| (u.image, u.vk_extent(), u.format)),
            ready: b.submit.handle().submitted(),
            base_interval_ns: state().interval_ns as u64,
        })
    {
        // A sink (vk-warp) shows the generated frames: the real one alone
        // here.
        return Err((src, ui));
    }
    let title = (src.image, src.extent, src.format);
    let r = b.present_fg(frame as u32, gens, src, ui, pace);
    if crate::capture::wanted(frame) {
        capture_planes(b, frame, &fin, hdr, title);
    }
    Ok(r.map(|(p, _)| p))
}

/// An SDR view of `A2B10G10R10` PQ texels for a capture: PQ decoded to
/// light in units of paper white, BT.2020 to BT.709, the shoulder, sRGB
/// encoded; RGBA8 out (alpha 255).
fn pq_view(px: &[u8]) -> Vec<u8> {
    use victory_vk::hdr;
    let white = hdr::paper_white() / hdr::PQ_MAX_NITS;
    px.chunks_exact(4)
        .flat_map(|t| {
            let (code, _) = hdr::unpack10(u32::from_le_bytes([t[0], t[1], t[2], t[3]]), false);
            let lin = hdr::mul(
                &hdr::BT2020_TO_BT709,
                code.map(|c| hdr::pq_decode(c) / white),
            );
            let [r, g, b] = lin.map(|l| (hdr::srgb_encode(hdr::shoulder(l)) * 255.0 + 0.5) as u8);
            [r, g, b, 255]
        })
        .collect()
}

/// A recording begun for nothing (the evaluate could not be recorded):
/// finished and dropped unsubmitted.
fn finish_quietly(_b: &Backend, rec: Box<victory_vk::list::Recorder>, _frame: u64) {
    let _ = rec.finish();
}

/// [`set_common`] for `upscaler-check`'s synthetic frames.
pub(crate) fn set_common_for_check(
    e: &Params,
    cam: &FgCamera,
    hdr: bool,
    frame_id: u64,
    render: [u32; 2],
) {
    set_common(e, cam, hdr, frame_id, render);
}

/// The keys every evaluate sets the same way.
fn set_common(e: &Params, cam: &FgCamera, hdr: bool, frame_id: u64, render: [u32; 2]) {
    e.set_f32(key::JITTER_X, cam.jitter[0]);
    e.set_f32(key::JITTER_Y, cam.jitter[1]);
    e.set_f32(key::MVEC_SCALE_X, cam.mvec_scale[0]);
    e.set_f32(key::MVEC_SCALE_Y, cam.mvec_scale[1]);
    e.set_f32(key::PINHOLE_X, 0.0);
    e.set_f32(key::PINHOLE_Y, 0.0);
    for i in 0..3 {
        e.set_f32(key::POS[i], cam.pos[i]);
        e.set_f32(key::UP[i], cam.up[i]);
        e.set_f32(key::RIGHT[i], cam.right[i]);
        e.set_f32(key::FWD[i], cam.fwd[i]);
    }
    e.set_f32(key::NEAR, cam.near);
    e.set_f32(key::FAR, cam.far);
    e.set_f32(key::FOV, cam.fov);
    e.set_f32(key::ASPECT, cam.aspect);
    e.set_u32(key::COLOR_HDR, u32::from(hdr));
    e.set_u32(key::DEPTH_INVERTED, u32::from(cam.depth_inverted));
    e.set_u32(key::CAMERA_MOTION_INCLUDED, 1);
    e.set_u32(key::NOT_RENDERING_GAME_FRAMES, 0);
    e.set_u32(key::ORTHO, 0);
    e.set_u32(key::MVEC_DILATED, 0);
    e.set_u32(key::MENU_DETECTION, 0);
    e.set_u32(key::AUTOMODE_OVERRIDE_RESET, 0);
    e.set_f32(key::MIN_DEPTH_SEPARATION, 40.0);
    e.set_u64(key::FRAME_ID, frame_id);
    e.set_u32(key::ENABLE_INTERP, 1);
    e.set_u32(key::IS_RECORDING, 1);
    e.set_u32(key::INTERNAL_WIDTH, render[0]);
    e.set_u32(key::INTERNAL_HEIGHT, render[1]);
}

/// `FG_STATS` every 10 s: the title's flips, evaluates, what kept frames
/// from generated ones, and the presents' intervals (`victory_vk::fg`).
fn say_stats(st: &mut State) {
    let now = Instant::now();
    let since = *st.since.get_or_insert(now);
    let secs = now.duration_since(since).as_secs_f64();
    if secs < 10.0 {
        return;
    }
    st.since = Some(now);
    let (gen_shown, real_shown, metered, mut iv, paced_ms, caught_up) =
        victory_vk::fg::take_stats();
    let m = generated_per_frame();
    let target_us = (st.interval_ns / f64::from(m + 1) / 1e3) as u32;
    let [p50, p90, p99, max, missed] = victory_vk::fg::percentiles(&mut iv, target_us);
    let n = iv.len().max(1) as f64;
    tracing::info!(
        secs = format_args!("{secs:.1}"),
        base_fps = format_args!("{:.1}", st.flips as f64 / secs),
        shown_fps = format_args!("{:.1}", (gen_shown + real_shown) as f64 / secs),
        m,
        evals = st.evals,
        failed = st.failed,
        no_inputs = st.no_inputs,
        resets = st.resets,
        cam_identity = st.cam_identity,
        gens_shown = gen_shown,
        real_shown,
        metered,
        target_ms = format_args!("{:.2}", f64::from(target_us) / 1e3),
        int_p50_ms = format_args!("{:.2}", f64::from(p50) / 1e3),
        int_p90_ms = format_args!("{:.2}", f64::from(p90) / 1e3),
        int_p99_ms = format_args!("{:.2}", f64::from(p99) / 1e3),
        int_max_ms = format_args!("{:.2}", f64::from(max) / 1e3),
        missed_pct = format_args!("{:.2}", f64::from(missed) * 100.0 / n),
        paced_ms = format_args!("{paced_ms:.1}"),
        caught_up,
        "FG_STATS"
    );
    st.evals = 0;
    st.failed = 0;
    st.no_inputs = 0;
    st.resets = 0;
    st.cam_identity = 0;
    st.flips = 0;
}

/// `VICTORY_DLSS_G_CAPTURE=1`: on a captured frame, the generated images,
/// the HUD-less copy and the UI layer saved beside the frame, and the
/// recomposition checked against the title's own picture (SDR).
fn capture_planes(
    b: &Backend,
    frame: u64,
    fin: &FlipInputs,
    hdr: bool,
    title: (vk::Image, vk::Extent2D, vk::Format),
) {
    let after = b.submit.handle().submitted();
    let read = |p: &Plane| {
        b.read_back_aspect(
            p.image,
            p.vk_extent(),
            4,
            after,
            vk::ImageAspectFlags::COLOR,
        )
        .ok()
    };
    let rgba8 = |f: vk::Format| matches!(f, vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB);
    let pq = |f: vk::Format| f == vk::Format::A2B10G10R10_UNORM_PACK32;
    let save = asked().capture;
    // A PQ plane (HDR10) is saved as an SDR view of it (`pq_view`).
    let viewable = |p: &Plane| {
        if rgba8(p.format) {
            read(p)
        } else if pq(p.format) {
            read(p).map(|px| pq_view(&px))
        } else {
            None
        }
    };
    for (i, g) in fin.gens.iter().enumerate() {
        if save && let Some(px) = viewable(g) {
            crate::capture::save_as(
                &format!("fg-{frame}-gen{}", i + 1),
                g.extent[0],
                g.extent[1],
                g.extent[0] as usize * 4,
                false,
                &px,
            );
        }
    }
    let h = rgba8(fin.hudless.format)
        .then(|| read(&fin.hudless))
        .flatten();
    let pq_hudless = (save && h.is_none())
        .then(|| viewable(&fin.hudless))
        .flatten();
    if save && let Some(px) = h.as_deref().or(pq_hudless.as_deref()) {
        crate::capture::save_as(
            &format!("fg-{frame}-hudless"),
            fin.hudless.extent[0],
            fin.hudless.extent[1],
            fin.hudless.extent[0] as usize * 4,
            false,
            px,
        );
    }
    if let Some(u) = &fin.ui
        && rgba8(u.format)
        && let Some(px) = read(u)
    {
        let covered = px.chunks_exact(4).filter(|p| p[3] != 0).count();
        // The title's own composite against ours (SDR: both RGBA8, the same
        // size): the recompose check.
        let check = (h.as_ref(), title)
            .0
            .filter(|_| rgba8(title.2) && title.1 == u.vk_extent() && !hdr)
            .and_then(|hp| {
                b.read_back_aspect(title.0, title.1, 4, after, vk::ImageAspectFlags::COLOR)
                    .ok()
                    .map(|t| recompose_error(hp, &px, &t))
            });
        match check {
            Some((mean, max, n)) => tracing::info!(
                frame,
                covered_per_mille = covered * 1000 / (px.len() / 4).max(1),
                mean = format_args!("{mean:.3}"),
                max,
                pixels = n,
                pass = mean <= 0.5 && max <= 2,
                "DLSS-G ui check: the title's composite against the HUD-less copy with the UI layer over it (8-bit units)"
            ),
            None => tracing::info!(
                frame,
                covered_per_mille = covered * 1000 / (px.len() / 4).max(1),
                hdr,
                "DLSS-G ui check: not compared (HDR10, or formats/sizes differ); the UI layer's covered pixels"
            ),
        }
        if save {
            crate::capture::save_as(
                &format!("fg-{frame}-ui"),
                u.extent[0],
                u.extent[1],
                u.extent[0] as usize * 4,
                false,
                &px,
            );
        }
    } else {
        tracing::info!(
            frame,
            "DLSS-G ui check: no UI layer was copied at the composite"
        );
    }
}

/// The recomposition of `hudless` and premultiplied `ui` (8-bit, gamma
/// space, the title's ONE / INV_SRC_ALPHA blend) against `title`: (mean
/// absolute difference over the UI's covered pixels, the largest, covered
/// pixels).
pub fn recompose_error(hudless: &[u8], ui: &[u8], title: &[u8]) -> (f64, u8, usize) {
    let (mut sum, mut max, mut n) = (0u64, 0u8, 0usize);
    for ((h, u), t) in hudless
        .chunks_exact(4)
        .zip(ui.chunks_exact(4))
        .zip(title.chunks_exact(4))
    {
        if u[3] == 0 {
            continue;
        }
        n += 1;
        let a = u32::from(u[3]);
        for c in 0..3 {
            let v = (u32::from(u[c]) + (u32::from(h[c]) * (255 - a) + 127) / 255).min(255) as u8;
            let d = v.abs_diff(t[c]);
            sum += u64::from(d);
            max = max.max(d);
        }
    }
    (sum as f64 / (n.max(1) * 3) as f64, max, n)
}

/// Raw pointer helper for the matrices (row-major 16 floats).
#[allow(dead_code)]
fn mat_ptr(m: &mut n_mat::M) -> *mut c_void {
    m.as_mut_ptr().cast()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn camera() -> Camera {
        Camera {
            jitter: [0.25, -0.5],
            motion_scale: [1.0, 1.0],
            render: [1280, 720],
            output: [2560, 1440],
            near: 10000.0,
            far: 0.15,
            fov_y: 0.9,
            reset: false,
            flags: plan::FFX_DEPTH_INVERTED,
        }
    }

    fn view(pos: [f32; 3], yaw: f32, frame: u64) -> RrView {
        let (s, c) = yaw.sin_cos();
        RrView {
            vtw: [[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]],
            pos,
            scale: [1.0, 1.7777],
            frame,
        }
    }

    #[test]
    fn fg_multiplier_values_parse() {
        assert_eq!(multiplier_of("0"), 0);
        assert_eq!(multiplier_of("2"), 2);
        assert_eq!(multiplier_of("2x"), 2);
        assert_eq!(multiplier_of("1"), 2);
        assert_eq!(multiplier_of("3"), 3);
        assert_eq!(multiplier_of("4X"), 4);
        assert_eq!(multiplier_of("5"), 0);
        assert_eq!(multiplier_of("off"), 0);
    }

    #[test]
    fn fg_composite_lists_parse() {
        assert_eq!(
            composites_of("aa:bb, cc:dd,bad,:x"),
            vec![("aa".into(), "bb".into()), ("cc".into(), "dd".into())]
        );
    }

    #[test]
    fn fg_camera_without_views_keeps_identity_motion() {
        let c = fg_camera(&camera(), [1.0, 1.0], [1.0, 1.0], None, None);
        assert!(!c.from_views);
        assert_eq!(c.clip_to_prev_clip, plan::IDENTITY);
        assert_eq!(c.prev_clip_to_clip, plan::IDENTITY);
        assert!(c.depth_inverted);
        assert_eq!(c.jitter, [0.25, -0.5]);
    }

    #[test]
    fn fg_camera_still_views_give_identity_clip_to_prev_clip() {
        let v = view([10.0, 2.0, -3.0], 0.3, 5);
        let c = fg_camera(&camera(), [1.0, 1.0], [1.0, 1.0], Some(&v), Some(&v));
        assert!(c.from_views);
        for i in 0..4 {
            for j in 0..4 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((c.clip_to_prev_clip[i][j] - want).abs() < 1e-3, "{i}{j}");
            }
        }
    }

    #[test]
    fn fg_camera_maps_a_world_point_to_its_previous_clip_position() {
        let prev = view([0.0, 0.0, 0.0], 0.0, 4);
        let now = view([0.5, 0.0, 0.2], 0.05, 5);
        let cam = camera();
        let c = fg_camera(&cam, [1.0, 1.0], [1.0, 1.0], Some(&now), Some(&prev));
        // A world point, through each frame's world -> view -> clip.
        let p = [1.0f32, 0.5, -20.0, 1.0];
        let row = |v: [f32; 4], m: &n_mat::M| -> [f32; 4] {
            let mut o = [0.0; 4];
            for (j, o) in o.iter_mut().enumerate() {
                *o = (0..4).map(|k| v[k] * m[k][j]).sum();
            }
            o
        };
        let o = cam.planes_in_order();
        let proj = |v: &RrView| plan::projection_rh(o.near, o.far, v.scale[0], v.scale[1], true);
        let clip_now = row(row(p, &now.world_to_view()), &proj(&now));
        let clip_prev = row(row(p, &prev.world_to_view()), &proj(&prev));
        let mapped = row(clip_now, &c.clip_to_prev_clip);
        for k in 0..3 {
            let a = mapped[k] / mapped[3];
            let b = clip_prev[k] / clip_prev[3];
            assert!((a - b).abs() < 1e-3, "{k}: {a} vs {b}");
        }
        // And back.
        let back = row(mapped, &c.prev_clip_to_clip);
        for k in 0..4 {
            assert!((back[k] - clip_now[k]).abs() < 1e-2 * clip_now[k].abs().max(1.0));
        }
    }

    #[test]
    fn fg_recompose_error_is_zero_for_the_titles_blend() {
        let hud = [100u8, 50, 20, 255, 10, 10, 10, 255];
        let ui = [128u8, 0, 0, 128, 0, 0, 0, 0];
        // 128 + 100 * 127 / 255 = 128 + 50 = 178.
        let title = [178u8, 25, 10, 255, 99, 99, 99, 255];
        let (mean, max, n) = recompose_error(&hud, &ui, &title);
        assert_eq!(n, 1);
        assert!(mean < 0.7, "{mean}");
        assert!(max <= 1);
    }

    #[test]
    fn fg_pq_view_shows_paper_white_as_sdr_white_and_black_as_black() {
        use victory_vk::hdr;
        let white = hdr::pq_encode(hdr::paper_white() / hdr::PQ_MAX_NITS);
        let texel = |c: f32| hdr::pack10([c, c, c], 3, false).to_le_bytes();
        let px: Vec<u8> = [texel(0.0), texel(white)].concat();
        let v = pq_view(&px);
        assert_eq!(&v[..4], &[0, 0, 0, 255]);
        // Paper white is 1.0 before the shoulder: just under SDR white after.
        assert!(v[4] >= 240 && v[4] == v[5] && v[5] == v[6], "{:?}", &v[4..]);
        assert_eq!(v[7], 255);
    }

    #[test]
    fn fg_default_composite_is_sdr_and_the_hdr_output_pass_is_not_one() {
        assert_eq!(COMPOSITES, [("0602c2384acbb3b2", "a78d088fa55aa495")]);
        assert!(is_hdr_output_pass("8652ce3974dde3c4", "76cf21306691cd0c"));
        assert!(!is_hdr_output_pass("0602c2384acbb3b2", "a78d088fa55aa495"));
        assert!(!COMPOSITES.iter().any(|(v, p)| is_hdr_output_pass(v, p)));
    }
}
