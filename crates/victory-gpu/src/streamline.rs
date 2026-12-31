//! DLSS Super Resolution on the Vulkan backend, through NVIDIA Streamline
//! (SDK 2.14.16, `sl.interposer.dll` + `sl.dlss.dll` + `nvngx_dlss.dll`,
//! loaded at run time from NVIDIA's signed files; none is in this
//! repository). `VICTORY_DLSS=1` turns it on; without it nothing here runs:
//! no library is loaded, the device gets no extra extension, CUDA is not
//! started.
//!
//! The title renders through its FidelityFX upscaler path (renderer 7, the
//! loader's `resolution::apply_upscaler` at the mode's scale) and
//! `victory-hle`'s `fidelityfx` module hands each upscale dispatch here
//! ([`upscale`]): DLSS is recorded at that place of the title's list
//! (`vklist::Side::record_dlss`, [`record`]) from the same colour, depth,
//! motion vectors, exposure and reactive mask into the same output.
//!
//! The order (Streamline's manual-hooking guide, Vulkan):
//! 1. [`init`], before the title runs and before the Vulkan device:
//!    the library is found ([`dirs`]), its signature checked, `slInit`
//!    called for Vulkan with manual hooking and no downloads, DLSS's support
//!    asked of the NVIDIA adapter, and `slGetFeatureRequirements` read for
//!    the instance and device extensions, Vulkan 1.2/1.3 features and queues
//!    the device must have ([`device_extra`]). CUDA is started then, with the
//!    title's window held ([`window`]), so its 52 GB of reservations land
//!    above the title's window (SandBar 0fd6d571f / 4c96e7487).
//! 2. The backend makes its device with those extras (`backend::vk`); if
//!    the card lacks one, it is made without them and DLSS stays off.
//! 3. [`device_made`]: `slSetVulkanInfo` (the instance, device, physical
//!    device and queues), then DLSS's functions.
//!
//! Any failure on the way logs why and leaves the title's own upscaler.
//!
//! DLSS Ray Reconstruction (`VICTORY_DLSS_RR=1`, default off; `sl.dlss_d`
//! + `nvngx_dlssd.dll`, optional) rides on the same start: `slInit` asks
//! for both features and, if RR's files are missing, unsigned or refused,
//! starts again with SR alone. Each upscale then takes RR when the frame's
//! guides are fresh ([`rr::gate`]: the G-buffer copy, the reflections'
//! hit distances and the camera, stamped on the card by `rr_prep`), and SR
//! otherwise; the two keep apart viewports and history. The guide work is
//! `vklist::rr` and `victory_vk::list::rr_guides`.
//!
//! Ported from SandBar's D3D12 integration (`sandbar/main`
//! `crates/victory-gpu/src/streamline.rs`, GPL-3.0): the switches, the mode
//! and preset choice, the constants, the signature check and the CUDA
//! preload; the device hand-over and the recording are Vulkan's own.

use std::ffi::{CStr, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

pub mod abi;
pub mod check;
// DLSS Frame Generation through NGX directly (`VICTORY_DLSS_G`, default
// off): the generated frames are ours to pace and present.
pub mod fg;
// HDR10 UI extraction pass for frame generation.
pub(crate) mod fg_hdr_ui;
// The driver's NGX core, called directly (frame generation).
pub(crate) mod ngx;
/// NGX's ABI, written by hand.
pub mod ngx_abi;
pub mod plan;
pub(crate) mod record;
// DLSS Ray Reconstruction's CPU side (`VICTORY_DLSS_RR=1`, Wave C).
pub mod rr;
// Ray Reconstruction's and the bias mask's images and state buffer.
pub(crate) mod rr_images;
// Which of SR and RR runs, and when the other's resources go.
pub mod switch;
pub mod window;

pub use plan::Mode;

/// Where the SDK's `bin\x64` is by default (the last place looked).
pub const DEFAULT_DIR: &str = r"C:\dev\sdk\streamline-sdk-v2.14.16\bin\x64";
const INTERPOSER: &str = "sl.interposer.dll";
/// The files whose signatures are checked before anything is loaded.
const SIGNED: [&str; 4] = [INTERPOSER, "sl.common.dll", "sl.dlss.dll", "nvngx_dlss.dll"];
/// DLSS Ray Reconstruction's files (optional: without them, or unsigned,
/// SR runs alone).
const RR_SIGNED: [&str; 2] = ["sl.dlss_d.dll", "nvngx_dlssd.dll"];
/// The project id NGX is given (engine "custom", no NVIDIA application id).
const PROJECT_ID: &CStr = c"6f0d7b2e-3a41-4c1e-9b57-2d8e4f1a9c30";
const ENGINE_VERSION: &CStr = c"VIctory 0.1";
/// The viewport of the upscaling (SR).
const VIEWPORT_DLSS: u32 = 1;
/// Ray Reconstruction's viewport (its own history).
const VIEWPORT_RR: u32 = 2;

/// What the user asked for, read from the environment once.
#[derive(Clone, Debug)]
pub struct Asked {
    /// `VICTORY_DLSS=1`.
    pub dlss: bool,
    /// `VICTORY_DLSS_MODE` (default quality).
    pub mode: Mode,
    /// `VICTORY_DLSS_PRESET` (`sl::DLSSPreset`, or [`plan::AUTO`]).
    pub preset: u32,
    /// `VICTORY_STREAMLINE_DIR`: the folder to load from, before the others.
    pub dir: Option<PathBuf>,
    /// `VICTORY_DLSS_JITTER` and `VICTORY_DLSS_MV`: sign or scale fixes.
    pub jitter: [f32; 2],
    pub mvec: [f32; 2],
    /// `VICTORY_DLSS_REACTIVE=0`: the reactive mask is not given to DLSS.
    pub reactive: bool,
    /// `VICTORY_STREAMLINE_LOG=<folder>`: Streamline's own log there, verbose.
    pub log_dir: Option<PathBuf>,
    /// `VICTORY_DLSS_RR=1` (or an in-run A/B of it): DLSS Ray Reconstruction
    /// is loaded beside SR (when its signed files are there) and takes the
    /// upscalings it has guides for. Off by default (about 2-3 ms of card
    /// time more than SR).
    pub rr: bool,
    /// `VICTORY_DLSS_RR_PRESET` (`default`, `d`, `e`, `f`; RR's own models).
    pub rr_preset: u32,
    /// `VICTORY_DLSS_RR_HOLD` (0..=4, default 1): evaluations a G-buffer copy
    /// or hit snapshot may be late and still guide RR.
    pub rr_hold: u32,
}

impl Asked {
    /// The switches; an unknown mode or preset name is an error.
    pub fn from_env() -> Result<Self, String> {
        let var = |name: &str| std::env::var(name).ok();
        let mode = match var("VICTORY_DLSS_MODE") {
            Some(name) => Mode::from_name(&name).ok_or_else(|| {
                format!(
                    "VICTORY_DLSS_MODE={name}: not one of dlaa, quality, balanced, performance, ultraperformance"
                )
            })?,
            None => Mode::Quality,
        };
        let preset = match var("VICTORY_DLSS_PRESET") {
            Some(name) => plan::preset(&name).ok_or_else(|| {
                format!("VICTORY_DLSS_PRESET={name}: not one of default, auto, e, f, j, k, l, m")
            })?,
            None => plan::DEFAULT_PRESET,
        };
        Ok(Asked {
            dlss: var("VICTORY_DLSS").is_some_and(|v| v.trim() == "1"),
            mode,
            preset,
            dir: var("VICTORY_STREAMLINE_DIR")
                .filter(|v| !v.trim().is_empty())
                .map(PathBuf::from),
            jitter: plan::pair(var("VICTORY_DLSS_JITTER").as_deref()),
            mvec: plan::pair(var("VICTORY_DLSS_MV").as_deref()),
            reactive: var("VICTORY_DLSS_REACTIVE").is_none_or(|v| v.trim() != "0"),
            log_dir: var("VICTORY_STREAMLINE_LOG")
                .filter(|v| !v.trim().is_empty() && v.trim() != "0")
                .map(PathBuf::from),
            rr: var("VICTORY_DLSS_RR").is_some_and(|v| v.trim() == "1") || rr_in_ab(),
            rr_preset: match var("VICTORY_DLSS_RR_PRESET") {
                Some(name) => abi::rr_preset::parse(&name).unwrap_or_else(|| {
                    tracing::warn!(
                        value = name,
                        "VICTORY_DLSS_RR_PRESET: not one of default, d, e, f; the default model"
                    );
                    abi::rr_preset::DEFAULT
                }),
                None => abi::rr_preset::DEFAULT,
            },
            rr_hold: var("VICTORY_DLSS_RR_HOLD")
                .and_then(|v| v.trim().parse::<u32>().ok())
                .unwrap_or(1)
                .min(4),
        })
    }

    /// The RR switch's state for an evaluation (`VICTORY_DLSS_RR`, or its
    /// in-run A/B bit, or live in-game menu override; off by default).
    pub fn rr_now() -> bool {
        match RR_LIVE_STATE.load(Relaxed) {
            1 => false,
            2 => true,
            _ => crate::toggled!("VICTORY_DLSS_RR"),
        }
    }

    /// The mode set to one the title has room for ([`Mode::on_console`],
    /// [`Mode::for_scene`]); said in the log when it changed.
    pub fn fit(&mut self, series_s: bool, full_size_fits: bool) {
        let mode = self.mode.on_console(series_s).for_scene(full_size_fits);
        if mode != self.mode {
            tracing::warn!(
                asked = self.mode.name(),
                mode = mode.name(),
                "DLSS: a full-size scene does not fit the title's memory at this output (or Series S): the scene stays at the title's own 2/3"
            );
            self.mode = mode;
        }
    }
}

/// Whether an in-run A/B flips `VICTORY_DLSS_RR` (RR must then be loaded at
/// `slInit` whatever the start's state).
fn rr_in_ab() -> bool {
    crate::ab::bit("VICTORY_DLSS_RR").is_some()
}

/// The folders looked in for `sl.interposer.dll`, in order:
/// `VICTORY_STREAMLINE_DIR`, `<exe folder>\nvidia-sdk\Streamline\bin\x64`,
/// `%LOCALAPPDATA%\victory\nvidia-sdk\Streamline\bin\x64`, [`DEFAULT_DIR`].
pub fn dirs(asked: Option<&Path>) -> Vec<PathBuf> {
    let sub = Path::new("nvidia-sdk")
        .join("Streamline")
        .join("bin")
        .join("x64");
    let mut out: Vec<PathBuf> = asked.map(Path::to_path_buf).into_iter().collect();
    if let Some(exe_dir) = std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(Path::to_path_buf))
    {
        out.push(exe_dir.join(&sub));
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        out.push(PathBuf::from(local).join("victory").join(&sub));
    }
    out.push(PathBuf::from(DEFAULT_DIR));
    out
}

/// The first of [`dirs`] that has the interposer.
pub fn find_dir(asked: Option<&Path>) -> Option<PathBuf> {
    dirs(asked)
        .into_iter()
        .find(|d| d.join(INTERPOSER).is_file())
}

/// The loaded library's functions.
struct Sl {
    init: abi::SlInit,
    shutdown: abi::SlShutdown,
    is_feature_supported: abi::SlIsFeatureSupported,
    evaluate_feature: abi::SlEvaluateFeature,
    free_resources: abi::SlFreeResources,
    get_feature_requirements: abi::SlGetFeatureRequirements,
    get_feature_version: abi::SlGetFeatureVersion,
    set_constants: abi::SlSetConstants,
    get_feature_function: abi::SlGetFeatureFunction,
    get_new_frame_token: abi::SlGetNewFrameToken,
    set_vulkan_info: abi::SlSetVulkanInfo,
    /// The module (never unloaded: NGX keeps threads and the driver keeps
    /// its hooks).
    _module: usize,
}

/// What DLSS needs of the device, and how the evaluations read the inputs.
#[derive(Clone, Debug)]
struct Plan {
    asked: Asked,
    dir: PathBuf,
    extra: victory_vk_extra::Extra,
}

/// victory-vk's `device::extra::Extra` (only with `vk`; empty otherwise).
mod victory_vk_extra {
    pub use victory_vk::device::extra::Extra;
}

static SL: OnceLock<Sl> = OnceLock::new();
static PLAN: OnceLock<Plan> = OnceLock::new();

/// DLSS's per-feature functions, fetched once the device is set.
struct Functions {
    dlss_state: Option<abi::SlDlssdGetState>,
    dlss_optimal: abi::SlDlssGetOptimalSettings,
    dlss_set_options: abi::SlDlssSetOptions,
}

static FUNCTIONS: OnceLock<Functions> = OnceLock::new();
/// The device was handed over and DLSS's functions are in.
static DLSS_READY: AtomicBool = AtomicBool::new(false);

/// Ray Reconstruction's per-feature functions (`slGetFeatureFunction(1001)`).
struct RrFunctions {
    optimal: abi::SlDlssdGetOptimalSettings,
    state: abi::SlDlssdGetState,
    set_options: abi::SlDlssdSetOptions,
}

static RR_FUNCTIONS: OnceLock<RrFunctions> = OnceLock::new();
/// `slInit` loaded Ray Reconstruction (its signed files were there).
static RR_LOADED: AtomicBool = AtomicBool::new(false);
/// RR is supported on the device, its functions are in and the guides'
/// programs can run: an upscaling may be evaluated by RR.
pub(crate) static RR_READY: AtomicBool = AtomicBool::new(false);
/// Live DLSS Super Resolution enable toggle (default true when initialized).
static DLSS_LIVE_ON: AtomicBool = AtomicBool::new(true);
/// Sentinel for unset live preset overrides (distinct from `plan::AUTO == u32::MAX`).
const PRESET_UNSET: u32 = u32::MAX - 1;
/// Live DLSS SR preset override (`PRESET_UNSET` = use startup `plan.asked.preset`).
static DLSS_LIVE_PRESET: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(PRESET_UNSET);
/// Live DLSS Ray Reconstruction toggle (`0` = env/AB default, `1` = off, `2` = on).
static RR_LIVE_STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
/// Live DLSS RR preset override (`PRESET_UNSET` = use startup `plan.asked.rr_preset`).
static RR_LIVE_PRESET: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(PRESET_UNSET);
/// RR was refused ([`switch::Refused`]) until its switch, or DLSS's, is touched.
static RR_REFUSED: AtomicBool = AtomicBool::new(false);
/// One of the switches was touched: the next upscaling may try RR again.
static RR_RETRY: AtomicBool = AtomicBool::new(false);
/// DLSS is off for the rest of the run (said once why).
static GIVEN_UP: AtomicBool = AtomicBool::new(false);
/// CUDA started by [`preload_cuda`], before the title ran.
static CUDA_PRELOADED: AtomicBool = AtomicBool::new(false);

// Counters: upscalings DLSS recorded, failed, left to the title.
static EVALUATED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static FORWARDED: AtomicU64 = AtomicU64::new(0);
static NEXT_ID: AtomicU64 = AtomicU64::new(0);

/// One upscaling the title asked for: a FidelityFX `ffxDispatch` of an
/// upscale, in its own terms (`victory_hle::modules::fidelityfx` reads it).
#[derive(Clone, Copy, Debug)]
pub struct Upscale {
    /// The FidelityFX context.
    pub context: usize,
    /// The title's command list (one of our list objects).
    pub list: usize,
    /// Colour, depth, motion vectors, exposure, reactive mask, transparency
    /// and composition mask, output: the title's resource object (0 if
    /// none) and the FidelityFX state it is in.
    pub resources: [(usize, u32); 7],
    pub camera: plan::Camera,
    pub pre_exposure: f32,
    pub frame_ms: f32,
    pub view_space_to_meters: f32,
}

pub const COLOUR: usize = 0;
pub const DEPTH: usize = 1;
pub const MOTION: usize = 2;
pub const EXPOSURE: usize = 3;
pub const REACTIVE: usize = 4;
pub const TRANSPARENCY: usize = 5;
pub const OUTPUT: usize = 6;

/// What became of an upscaling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Taken {
    /// DLSS does it: the title's own must not run.
    Dlss,
    /// Not taken: the title's own runs. Why, for the log.
    No(&'static str),
}

macro_rules! once {
    ($level:ident, $($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::$level!($($arg)*));
    }};
}
pub(crate) use once;

fn wide(path: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    path.as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect()
}

/// Turns DLSS off for the rest of the run, saying why once.
fn give_up(why: &str) {
    if !GIVEN_UP.swap(true, Relaxed) {
        tracing::warn!("DLSS is off for this run: {why}; the title's own upscaler runs");
        eprintln!("VIctory: DLSS is off for this run: {why}");
    }
}

/// `VICTORY_DLSS=1` and Streamline came up before the device: the title is
/// to render through its FidelityFX path at [`mode`]'s scale. Called once,
/// before the title runs and before the Vulkan device is made; false (and
/// nothing loaded) without the switch.
pub fn init(asked: &Asked) -> bool {
    if !asked.dlss {
        return false;
    }
    if PLAN.get().is_some() {
        return true;
    }
    match load_and_init(asked) {
        Ok(plan) => {
            tracing::info!(
                dir = %plan.dir.display(),
                mode = plan.asked.mode.name(),
                preset = plan::preset_name(plan.asked.preset),
                instance_extensions = ?plan.extra.instance_exts,
                device_extensions = ?plan.extra.device_exts,
                features12 = ?plan.extra.features12,
                features13 = ?plan.extra.features13,
                graphics_queues = plan.extra.graphics_queues,
                compute_queues = plan.extra.compute_queues,
                "DLSS: Streamline loaded for Vulkan (manual hooking, no downloads); the device gets what DLSS needs"
            );
            println!(
                "dlss           Streamline 2.14.16 from {} ({} scale {:.3})",
                plan.dir.display(),
                plan.asked.mode.name(),
                plan.asked.mode.scale()
            );
            let _ = PLAN.set(plan);
            preload_cuda();
            true
        }
        Err(why) => {
            give_up(&why);
            false
        }
    }
}

/// Loads, checks and starts Streamline for Vulkan and reads what DLSS needs
/// of the device.
fn load_and_init(asked: &Asked) -> Result<Plan, String> {
    let dir = find_dir(asked.dir.as_deref()).ok_or_else(|| {
        format!(
            "no {INTERPOSER} in any of {:?} (VICTORY_STREAMLINE_DIR)",
            dirs(asked.dir.as_deref())
        )
    })?;
    // Pre-load Ray Reconstruction whenever its signed DLLs are present beside
    // SR (unless `VICTORY_DLSS_RR_PRELOAD=0`), so the in-game menu can toggle
    // RR live without a restart. Unused RR holds no VRAM (`switch`).
    let rr_preload = asked.rr
        || (!std::env::var("VICTORY_DLSS_RR_PRELOAD").is_ok_and(|v| v.trim() == "0")
            && rr_files(&dir).is_ok());
    let sl = start(&dir, asked.log_dir.as_deref(), rr_preload)?;
    supported_on_nvidia(sl)?;
    let extra = requirements(sl)?;
    Ok(Plan {
        asked: asked.clone(),
        dir,
        extra,
    })
}

/// Whether Ray Reconstruction's files are in `dir` and validly signed
/// (`Err` says which is missing or unsigned).
pub fn rr_files(dir: &Path) -> Result<(), String> {
    for name in RR_SIGNED {
        let path = std::path::absolute(dir.join(name)).map_err(|e| e.to_string())?;
        if !path.is_file() {
            return Err(format!("{name} missing"));
        }
        verify_signature(&path).map_err(|_| format!("{name} unsigned"))?;
    }
    Ok(())
}

/// The signatures checked, the library loaded and `slInit` called for
/// Vulkan with DLSS (shared with `victory upscaler-check`). With `rr`, and
/// RR's signed files in `dir`, Ray Reconstruction is loaded too
/// (`featuresToLoad` is fixed here); should `slInit` refuse it, it is
/// called again without: RR never costs SR.
fn start(dir: &Path, log_dir: Option<&Path>, rr: bool) -> Result<&'static Sl, String> {
    if let Some(sl) = SL.get() {
        return Ok(sl);
    }
    for name in SIGNED {
        let path = std::path::absolute(dir.join(name)).map_err(|e| e.to_string())?;
        if !path.is_file() {
            return Err(format!("no {name} in {}", dir.display()));
        }
        verify_signature(&path)?;
    }
    let with_rr = rr
        && match rr_files(dir) {
            Ok(()) => true,
            Err(why) => {
                tracing::warn!(dir = %dir.display(), "DLSS RR off: {why}; SR runs alone");
                false
            }
        };
    let loaded = load(&dir.join(INTERPOSER))?;
    let sl = SL.get_or_init(|| loaded);
    if with_rr {
        match sl_init(sl, dir, log_dir, &[abi::FEATURE_DLSS, abi::FEATURE_DLSS_RR]) {
            Ok(()) => {
                RR_LOADED.store(true, Relaxed);
                tracing::info!(
                    "DLSS: Streamline loaded features [0, 1001] (SR and Ray Reconstruction)"
                );
                return Ok(sl);
            }
            Err(why) => {
                tracing::warn!("DLSS RR off: {why}; slInit again with SR alone");
                // SAFETY: after a failed init; nothing of it is in use.
                let code = unsafe { (sl.shutdown)() };
                tracing::info!(
                    code,
                    result = abi::result_name(code),
                    "DLSS: slShutdown after the refused init"
                );
            }
        }
    }
    sl_init(sl, dir, log_dir, &[abi::FEATURE_DLSS])?;
    Ok(sl)
}

/// `slInit` for Vulkan with `features`.
fn sl_init(sl: &Sl, dir: &Path, log_dir: Option<&Path>, features: &[u32]) -> Result<(), String> {
    let dir_wide = wide(dir);
    let paths = [dir_wide.as_ptr()];
    let log_wide = log_dir.map(wide);
    let preferences = abi::Preferences {
        base: abi::BaseStructure::new(abi::PREFERENCES, 1),
        show_console: false,
        log_level: if log_dir.is_some() {
            abi::LOG_VERBOSE
        } else {
            abi::LOG_DEFAULT
        },
        paths_to_plugins: paths.as_ptr(),
        num_paths_to_plugins: 1,
        path_to_logs_and_data: log_wide.as_ref().map_or(std::ptr::null(), |w| w.as_ptr()),
        allocate_callback: std::ptr::null(),
        release_callback: std::ptr::null(),
        log_message_callback: Some(log_message),
        // Manual hooking (no vkCreateInstance/vkCreateDevice proxies: the
        // host adds what DLSS needs and calls slSetVulkanInfo), the command
        // buffer's state restored by us (`Recorder::external_foreign`), and
        // no downloads (OTA): only what is in the folder runs.
        flags: abi::DISABLE_CL_STATE_TRACKING | abi::DISABLE_DEBUG_TEXT | abi::USE_MANUAL_HOOKING,
        features_to_load: features.as_ptr(),
        num_features_to_load: features.len() as u32,
        application_id: 0,
        engine: abi::ENGINE_CUSTOM,
        engine_version: ENGINE_VERSION.as_ptr(),
        project_id: PROJECT_ID.as_ptr(),
        render_api: abi::RENDER_API_VULKAN,
    };
    // SAFETY: a filled preferences structure; the library copies what it keeps.
    let code = unsafe { (sl.init)(&preferences, abi::SDK_VERSION) };
    if code != abi::RESULT_OK {
        return Err(format!(
            "slInit (Vulkan, features {features:?}) failed: {} ({code})",
            abi::result_name(code)
        ));
    }
    Ok(())
}

/// DLSS's support, asked of the NVIDIA adapter (by its LUID: the Vulkan
/// device does not exist yet).
fn supported_on_nvidia(sl: &Sl) -> Result<(), String> {
    let Some((name, luid)) = nvidia_adapter() else {
        return Err("no NVIDIA adapter".into());
    };
    let info = abi::AdapterInfo {
        base: abi::BaseStructure::new(abi::ADAPTER_INFO, 1),
        device_luid: luid.as_ptr(),
        device_luid_size: luid.len() as u32,
        vk_physical_device: std::ptr::null_mut(),
    };
    // SAFETY: an adapter description that lives through the call.
    let code = unsafe { (sl.is_feature_supported)(abi::FEATURE_DLSS, &info) };
    if code != abi::RESULT_OK {
        return Err(format!(
            "DLSS Super Resolution is not supported on {name}: {} ({code})",
            abi::result_name(code)
        ));
    }
    tracing::info!(
        adapter = name,
        "DLSS: Super Resolution is supported on this adapter"
    );
    Ok(())
}

/// The first NVIDIA hardware adapter DXGI lists: its name and LUID bytes.
fn nvidia_adapter() -> Option<(String, [u8; 8])> {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1,
    };
    // SAFETY: plain factory creation and queries.
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        for i in 0.. {
            let adapter = factory.EnumAdapters1(i).ok()?;
            let desc = adapter.GetDesc1().ok()?;
            if desc.VendorId == 0x10de && desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
                let len = desc.Description.iter().position(|&c| c == 0).unwrap_or(128);
                let name = String::from_utf16_lossy(&desc.Description[..len]);
                let mut luid = [0u8; 8];
                luid[..4].copy_from_slice(&desc.AdapterLuid.LowPart.to_le_bytes());
                luid[4..].copy_from_slice(&desc.AdapterLuid.HighPart.to_le_bytes());
                return Some((name, luid));
            }
        }
        None
    }
}

/// What `slGetFeatureRequirements(DLSS)` asks of the Vulkan instance and
/// device.
fn requirements(sl: &Sl) -> Result<victory_vk::device::extra::Extra, String> {
    let mut r = abi::FeatureRequirements::empty();
    // SAFETY: a structure to fill.
    let code = unsafe { (sl.get_feature_requirements)(abi::FEATURE_DLSS, &mut r) };
    if code != abi::RESULT_OK {
        return Err(format!(
            "slGetFeatureRequirements(DLSS): {} ({code})",
            abi::result_name(code)
        ));
    }
    if r.flags & abi::SUPPORTS_VULKAN == 0 {
        return Err(format!(
            "DLSS says it does not support Vulkan (flags {:#x})",
            r.flags
        ));
    }
    // SAFETY: the library's lists, `count` strings each, alive while it is loaded.
    let mut extra = unsafe {
        victory_vk::device::extra::Extra {
            instance_exts: abi::strings(r.vk_instance_extensions, r.vk_num_instance_extensions),
            device_exts: abi::strings(r.vk_device_extensions, r.vk_num_device_extensions),
            features12: abi::strings(r.vk_features12, r.vk_num_features12),
            features13: abi::strings(r.vk_features13, r.vk_num_features13),
            graphics_queues: r.vk_num_graphics_queues_required,
            compute_queues: r.vk_num_compute_queues_required,
            optional_device_exts: Vec::new(),
        }
    };
    // Ray Reconstruction's needs, merged in when it was loaded (each name
    // once, the larger queue counts).
    if RR_LOADED.load(Relaxed) {
        let mut rr = abi::FeatureRequirements::empty();
        // SAFETY: a structure to fill.
        let code = unsafe { (sl.get_feature_requirements)(abi::FEATURE_DLSS_RR, &mut rr) };
        if code == abi::RESULT_OK && rr.flags & abi::SUPPORTS_VULKAN != 0 {
            let merge = |into: &mut Vec<String>, more: Vec<String>| {
                for m in more {
                    if !into.contains(&m) {
                        into.push(m);
                    }
                }
            };
            // SAFETY: the library's lists, as above.
            unsafe {
                merge(
                    &mut extra.instance_exts,
                    abi::strings(rr.vk_instance_extensions, rr.vk_num_instance_extensions),
                );
                merge(
                    &mut extra.device_exts,
                    abi::strings(rr.vk_device_extensions, rr.vk_num_device_extensions),
                );
                merge(
                    &mut extra.features12,
                    abi::strings(rr.vk_features12, rr.vk_num_features12),
                );
                merge(
                    &mut extra.features13,
                    abi::strings(rr.vk_features13, rr.vk_num_features13),
                );
            }
            extra.graphics_queues = extra
                .graphics_queues
                .max(rr.vk_num_graphics_queues_required);
            extra.compute_queues = extra.compute_queues.max(rr.vk_num_compute_queues_required);
            tracing::info!(
                driver = %rr.driver_version_detected,
                driver_needed = %rr.driver_version_required,
                flags = format_args!("{:#x}", rr.flags),
                "DLSS RR: Streamline's requirements for Vulkan, merged with SR's"
            );
        } else {
            tracing::warn!(
                code,
                result = abi::result_name(code),
                flags = format_args!("{:#x}", rr.flags),
                "DLSS RR off: slGetFeatureRequirements(1001) refused, or no Vulkan; SR runs alone"
            );
            RR_LOADED.store(false, Relaxed);
        }
    }
    let dropped = drop_superseded(&mut extra.device_exts);
    if !dropped.is_empty() {
        tracing::info!(
            ?dropped,
            "DLSS: extensions the device has through Vulkan 1.2 are not enabled again (the EXT form with the core feature is invalid)"
        );
    }
    tracing::info!(
        os = %r.os_version_detected,
        os_needed = %r.os_version_required,
        driver = %r.driver_version_detected,
        driver_needed = %r.driver_version_required,
        flags = format_args!("{:#x}", r.flags),
        optical_flow_queues = r.vk_num_optical_flow_queues_required,
        "DLSS: Streamline's requirements for Vulkan"
    );
    Ok(extra)
}

/// Streamline 2.14.16 lists `VK_EXT_buffer_device_address` beside
/// `VK_KHR_buffer_device_address`; the device has the address feature from
/// Vulkan 1.2, with which the EXT extension must not be enabled
/// (VUID-VkDeviceCreateInfo-pNext-04748). Dropped when the KHR one is
/// listed; what was dropped is returned.
fn drop_superseded(exts: &mut Vec<String>) -> Vec<String> {
    const SUPERSEDED: [(&str, &str); 1] = [(
        "VK_EXT_buffer_device_address",
        "VK_KHR_buffer_device_address",
    )];
    let gone: Vec<String> = SUPERSEDED
        .iter()
        .filter(|(old, new)| exts.iter().any(|e| e == old) && exts.iter().any(|e| e == new))
        .map(|(old, _)| (*old).to_owned())
        .collect();
    exts.retain(|e| !gone.contains(e));
    gone
}

unsafe extern "C" fn log_message(kind: u32, message: *const c_char) {
    if message.is_null() {
        return;
    }
    // SAFETY: the library passes a NUL-terminated message.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    let text = text.trim_end();
    // Wave C: RR 2.14.16 logs `isFormatSupported: Cannot have undefined
    // format` four times an evaluation; a message seen again is logged
    // only at its 2nd, 3rd and each power-of-two count after.
    let seen = log_seen(log_key(text));
    if seen > 3 && !seen.is_power_of_two() {
        return;
    }
    match kind {
        abi::LOG_ERROR if seen > 1 => {
            tracing::warn!(target: "streamline", times = seen, "{text}")
        }
        abi::LOG_ERROR => tracing::warn!(target: "streamline", "{text}"),
        abi::LOG_WARN => tracing::info!(target: "streamline", "{text}"),
        _ => tracing::debug!(target: "streamline", "{text}"),
    }
}

/// A Streamline log line without its five leading `[...]` groups (time,
/// `streamline`, level, thread, uptime): what repeats.
fn log_key(text: &str) -> &str {
    let mut rest = text;
    for _ in 0..5 {
        match rest.strip_prefix('[').and_then(|r| r.split_once(']')) {
            Some((_, r)) => rest = r,
            None => break,
        }
    }
    rest
}

/// How many times the log has seen `key` (this one counted).
fn log_seen(key: &str) -> u64 {
    static SEEN: Mutex<Option<std::collections::HashMap<String, u64>>> = Mutex::new(None);
    let Ok(mut seen) = SEEN.lock() else {
        return 1;
    };
    let map = seen.get_or_insert_with(Default::default);
    if let Some(n) = map.get_mut(key) {
        *n += 1;
        return *n;
    }
    // Bounded: a flood of distinct lines is logged as before.
    if map.len() < 4096 {
        map.insert(key.to_owned(), 1);
    }
    1
}

/// The Authenticode signature of `path` (NVIDIA signs its DLLs), checked
/// without going online.
pub fn verify_signature(path: &Path) -> Result<(), String> {
    use windows_sys::Win32::Security::WinTrust::*;
    let file = wide(path);
    let mut info = WINTRUST_FILE_INFO {
        cbStruct: size_of::<WINTRUST_FILE_INFO>() as u32,
        pcwszFilePath: file.as_ptr(),
        hFile: std::ptr::null_mut(),
        pgKnownSubject: std::ptr::null_mut(),
    };
    let mut data = WINTRUST_DATA {
        cbStruct: size_of::<WINTRUST_DATA>() as u32,
        dwUIChoice: WTD_UI_NONE,
        fdwRevocationChecks: WTD_REVOKE_NONE,
        dwUnionChoice: WTD_CHOICE_FILE,
        Anonymous: WINTRUST_DATA_0 { pFile: &mut info },
        dwStateAction: WTD_STATEACTION_VERIFY,
        dwProvFlags: WTD_CACHE_ONLY_URL_RETRIEVAL | WTD_REVOCATION_CHECK_NONE,
        ..Default::default()
    };
    let mut action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
    // SAFETY: filled structures that live through both calls.
    let code = unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast()) };
    data.dwStateAction = WTD_STATEACTION_CLOSE;
    // SAFETY: as above; closes the state the first call opened.
    unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast()) };
    if code == 0 {
        Ok(())
    } else {
        Err(format!(
            "{} is not validly signed ({:#x})",
            path.display(),
            code as u32
        ))
    }
}

fn load(path: &Path) -> Result<Sl, String> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32,
        LoadLibraryExW,
    };
    let path = std::path::absolute(path).map_err(|e| e.to_string())?;
    let file = wide(&path);
    // Its own folder and System32 only, never the current folder.
    // SAFETY: a NUL-terminated full path.
    let module = unsafe {
        LoadLibraryExW(
            file.as_ptr(),
            std::ptr::null_mut(),
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
        )
    };
    if module.is_null() {
        return Err(format!(
            "{INTERPOSER} did not load ({})",
            std::io::Error::last_os_error()
        ));
    }
    let find = |name: &CStr| {
        // SAFETY: a loaded module and a NUL-terminated name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }
            .map(|f| f as *const c_void)
            .ok_or_else(|| format!("{INTERPOSER} has no {}", name.to_string_lossy()))
    };
    macro_rules! get {
        ($name:literal, $t:ty) => {
            // SAFETY: the export of that name has the header's signature.
            unsafe { std::mem::transmute::<*const c_void, $t>(find($name)?) }
        };
    }
    Ok(Sl {
        init: get!(c"slInit", abi::SlInit),
        shutdown: get!(c"slShutdown", abi::SlShutdown),
        is_feature_supported: get!(c"slIsFeatureSupported", abi::SlIsFeatureSupported),
        evaluate_feature: get!(c"slEvaluateFeature", abi::SlEvaluateFeature),
        free_resources: get!(c"slFreeResources", abi::SlFreeResources),
        get_feature_requirements: get!(c"slGetFeatureRequirements", abi::SlGetFeatureRequirements),
        get_feature_version: get!(c"slGetFeatureVersion", abi::SlGetFeatureVersion),
        set_constants: get!(c"slSetConstants", abi::SlSetConstants),
        get_feature_function: get!(c"slGetFeatureFunction", abi::SlGetFeatureFunction),
        get_new_frame_token: get!(c"slGetNewFrameToken", abi::SlGetNewFrameToken),
        set_vulkan_info: get!(c"slSetVulkanInfo", abi::SlSetVulkanInfo),
        _module: module as usize,
    })
}

/// CUDA, which NGX starts through NVAPI when DLSS starts, reserves 36 GB
/// and 16 GB for its own addressing once, when it starts (`cuInit`), at
/// fixed addresses in the title's window. Started here, before the title has
/// run, with the window held ([`window::fence_title`]): no thread of the
/// title waits, and its reservations land above the window. DLSS's start
/// then finds it started. `VICTORY_CUDA_PRELOAD=0`: not; the device hand-over
/// holds the window instead.
fn preload_cuda() {
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };
    if !crate::toggled!("VICTORY_CUDA_PRELOAD", on) {
        return;
    }
    let started = std::time::Instant::now();
    let before = window::title_free();
    let fence = window::fence_title();
    let name = wide(Path::new("nvcuda.dll"));
    // SAFETY: a NUL-terminated name, System32 only. Never freed.
    let module = unsafe {
        LoadLibraryExW(
            name.as_ptr(),
            std::ptr::null_mut(),
            LOAD_LIBRARY_SEARCH_SYSTEM32,
        )
    };
    let code = if module.is_null() {
        None
    } else {
        // SAFETY: a loaded module and a NUL-terminated name.
        unsafe { GetProcAddress(module, c"cuInit".as_ptr().cast()) }.map(|f| {
            // SAFETY: `CUresult cuInit(unsigned int Flags)`, flags 0.
            let cu_init: unsafe extern "system" fn(u32) -> i32 = unsafe { std::mem::transmute(f) };
            // SAFETY: as above.
            unsafe { cu_init(0) }
        })
    };
    drop(fence);
    let after = window::title_free();
    let ok = code == Some(0);
    CUDA_PRELOADED.store(ok, Relaxed);
    tracing::info!(
        loaded = !module.is_null(),
        cu_init = ?code,
        millis = started.elapsed().as_millis() as u64,
        window_taken_mb = before.saturating_sub(after) >> 20,
        "DLSS: CUDA started before the title, its room above the title's window (VICTORY_CUDA_PRELOAD=0: at DLSS's start instead)"
    );
    println!(
        "dlss           CUDA started: {} ({} MB of the title's window taken)",
        if ok { "yes" } else { "no" },
        before.saturating_sub(after) >> 20
    );
}

/// What the Vulkan device must have beyond the fixed set: what DLSS asked
/// for, or nothing without it (the device is then made as before).
pub fn device_extra() -> victory_vk::device::extra::Extra {
    match PLAN.get() {
        Some(p) if !GIVEN_UP.load(Relaxed) => {
            let mut extra = p.extra.clone();
            // DLSS Frame Generation: present metering where the card has it
            // (optional: a card without it makes the device as before, and
            // requesting it whenever DLSS is on allows live FG toggling).
            if fg::asked().meter != fg::Meter::Off {
                extra
                    .optional_device_exts
                    .push(victory_vk::fg::PRESENT_METERING_EXT.to_owned());
            }
            extra
        }
        _ => Default::default(),
    }
}

/// The device could not be made with [`device_extra`] (`why`): it is made
/// without, and DLSS stays off.
pub fn device_refused(why: &str) {
    give_up(&format!(
        "the Vulkan device could not take what DLSS needs ({why})"
    ));
}

/// The title's renderer could not be put on its FidelityFX path at the
/// mode's scale (another build of the title?): DLSS stays off.
pub fn renderer_refused(why: &str) {
    give_up(&format!(
        "the title's renderer was not patched to its FidelityFX path ({why})"
    ));
}

/// The backend made its device (with [`device_extra`]): Streamline is given
/// it (`slSetVulkanInfo`) and DLSS's functions are fetched. The title's
/// window is held meanwhile if CUDA was not started before.
pub(crate) fn device_made(dev: &victory_vk::device::Device) {
    use ash::vk::Handle;
    let (Some(_plan), Some(sl)) = (PLAN.get(), SL.get()) else {
        return;
    };
    if GIVEN_UP.load(Relaxed) {
        return;
    }
    if let Err(why) = hand_over(sl, dev) {
        give_up(&why);
        return;
    }
    let ai = abi::AdapterInfo {
        base: abi::BaseStructure::new(abi::ADAPTER_INFO, 1),
        device_luid: std::ptr::null(),
        device_luid_size: 0,
        vk_physical_device: dev.pdev.as_raw() as usize as *mut c_void,
    };
    // SAFETY: an adapter description that lives through the call.
    let code = unsafe { (sl.is_feature_supported)(abi::FEATURE_DLSS, &ai) };
    if code != abi::RESULT_OK {
        give_up(&format!(
            "DLSS is not supported on the Vulkan device: {} ({code})",
            abi::result_name(code)
        ));
        return;
    }
    match functions(sl) {
        Ok(f) => {
            let _ = FUNCTIONS.set(f);
            log_version(sl);
            DLSS_READY.store(true, Relaxed);
            tracing::info!(
                device = %String::from_utf8_lossy(
                    &dev.props.device_name.iter().take_while(|&&c| c != 0).map(|&c| c as u8).collect::<Vec<u8>>()
                ),
                driver = dev.driver_version(),
                "DLSS: the Vulkan device was handed to Streamline; DLSS takes the title's upscalings"
            );
            rr_device_made(sl, dev, &ai);
            // DLSS Frame Generation (`VICTORY_DLSS_G`), on the NGX core
            // Streamline started, its model from the same folder.
            if let Some(plan) = PLAN.get() {
                fg::device_made(dev, &plan.dir);
            }
        }
        Err(why) => give_up(&why),
    }
}

/// Ray Reconstruction on the device: supported, its functions fetched, and
/// the guides' programs possible (push descriptors, `maxPushDescriptors`,
/// the extended storage formats). Anything else leaves RR off (said once),
/// SR unaffected.
fn rr_device_made(sl: &Sl, dev: &victory_vk::device::Device, ai: &abi::AdapterInfo) {
    if !RR_LOADED.load(Relaxed) {
        return;
    }
    // SAFETY: an adapter description that lives through the call.
    let code = unsafe { (sl.is_feature_supported)(abi::FEATURE_DLSS_RR, ai) };
    if code != abi::RESULT_OK {
        tracing::warn!(
            code,
            result = abi::result_name(code),
            "DLSS RR off: Ray Reconstruction is not supported on the Vulkan device; SR runs"
        );
        return;
    }
    if let Some(why) = victory_vk::list::rr_guides::rr_prep_refusal(dev) {
        tracing::warn!(
            max_push_descriptors = victory_vk::list::rr_guides::max_push_descriptors(dev),
            "DLSS RR off: the guides cannot be made on this device: {why}; SR runs"
        );
        return;
    }
    let function = |name: &CStr| -> Result<*mut c_void, String> {
        let mut f = std::ptr::null_mut();
        // SAFETY: a NUL-terminated name and an out pointer.
        let code =
            unsafe { (sl.get_feature_function)(abi::FEATURE_DLSS_RR, name.as_ptr(), &mut f) };
        if code != abi::RESULT_OK || f.is_null() {
            return Err(format!(
                "Streamline has no {} ({}, {code})",
                name.to_string_lossy(),
                abi::result_name(code)
            ));
        }
        Ok(f)
    };
    let got = (|| -> Result<RrFunctions, String> {
        // SAFETY: the functions of those names have the header's signatures.
        unsafe {
            Ok(RrFunctions {
                optimal: std::mem::transmute::<*mut c_void, abi::SlDlssdGetOptimalSettings>(
                    function(c"slDLSSDGetOptimalSettings")?,
                ),
                state: std::mem::transmute::<*mut c_void, abi::SlDlssdGetState>(function(
                    c"slDLSSDGetState",
                )?),
                set_options: std::mem::transmute::<*mut c_void, abi::SlDlssdSetOptions>(function(
                    c"slDLSSDSetOptions",
                )?),
            })
        }
    })();
    match got {
        Ok(f) => {
            let _ = RR_FUNCTIONS.set(f);
            // SAFETY: plain data.
            let mut v: abi::FeatureVersion = unsafe { std::mem::zeroed() };
            v.base = abi::BaseStructure::new(abi::FEATURE_VERSION, 1);
            // SAFETY: a structure to fill.
            let code = unsafe { (sl.get_feature_version)(abi::FEATURE_DLSS_RR, &mut v) };
            RR_READY.store(true, Relaxed);
            let asked = PLAN.get().map(|p| p.asked.clone());
            tracing::info!(
                sl = %v.version_sl,
                ngx = %v.version_ngx,
                version_code = code,
                switch = Asked::rr_now(),
                preset = abi::rr_preset::name(asked.as_ref().map_or(0, |a| a.rr_preset)),
                hold = asked.as_ref().map_or(1, |a| a.rr_hold),
                max_push_descriptors = victory_vk::list::rr_guides::max_push_descriptors(dev),
                "DLSS RR ready: Ray Reconstruction takes the upscalings it has guides for (VICTORY_DLSS_RR)"
            );
        }
        Err(why) => {
            tracing::warn!("DLSS RR off: {why}; SR runs");
            if let Some(cb) = RR_STAND_DOWN.get() {
                cb(false);
            }
        }
    }
}

/// `slSetVulkanInfo` with the device's instance, device, physical device
/// and the queues made for Streamline (shared with `upscaler-check`).
fn hand_over(sl: &Sl, dev: &victory_vk::device::Device) -> Result<(), String> {
    use ash::vk::Handle;
    let free_before = window::title_free();
    let fence = (!CUDA_PRELOADED.load(Relaxed))
        .then(window::fence_title)
        .flatten();
    let held = fence.is_some();
    let mut info = abi::VulkanInfo::new(
        dev.device.handle().as_raw(),
        dev.instance.handle().as_raw(),
        dev.pdev.as_raw(),
    );
    (info.graphics_queue_family, info.graphics_queue_index) = dev.extra_queues.graphics;
    (info.compute_queue_family, info.compute_queue_index) = dev.extra_queues.compute;
    // SAFETY: a filled structure with live handles.
    let code = unsafe { (sl.set_vulkan_info)(&info) };
    drop(fence);
    let free_after = window::title_free();
    tracing::info!(
        before_mb = free_before >> 20,
        after_mb = free_after >> 20,
        taken_mb = free_before.saturating_sub(free_after) >> 20,
        held,
        cuda_preloaded = CUDA_PRELOADED.load(Relaxed),
        "DLSS: the title's window around DLSS's start (slSetVulkanInfo)"
    );
    if code != abi::RESULT_OK {
        return Err(format!(
            "slSetVulkanInfo: {} ({code})",
            abi::result_name(code)
        ));
    }
    Ok(())
}

fn functions(sl: &Sl) -> Result<Functions, String> {
    let function = |name: &CStr| -> Result<*mut c_void, String> {
        let mut f = std::ptr::null_mut();
        // SAFETY: a NUL-terminated name and an out pointer.
        let code = unsafe { (sl.get_feature_function)(abi::FEATURE_DLSS, name.as_ptr(), &mut f) };
        if code != abi::RESULT_OK || f.is_null() {
            return Err(format!(
                "Streamline has no {} ({}, {code})",
                name.to_string_lossy(),
                abi::result_name(code)
            ));
        }
        Ok(f)
    };
    // SAFETY: the functions of those names have the header's signatures.
    unsafe {
        Ok(Functions {
            dlss_state: function(c"slDLSSGetState")
                .ok()
                .map(|f| std::mem::transmute::<*mut c_void, abi::SlDlssdGetState>(f)),
            dlss_optimal: std::mem::transmute::<*mut c_void, abi::SlDlssGetOptimalSettings>(
                function(c"slDLSSGetOptimalSettings")?,
            ),
            dlss_set_options: std::mem::transmute::<*mut c_void, abi::SlDlssSetOptions>(function(
                c"slDLSSSetOptions",
            )?),
        })
    }
}

fn log_version(sl: &Sl) {
    // SAFETY: plain data.
    let mut v: abi::FeatureVersion = unsafe { std::mem::zeroed() };
    v.base = abi::BaseStructure::new(abi::FEATURE_VERSION, 1);
    // SAFETY: a structure to fill.
    let code = unsafe { (sl.get_feature_version)(abi::FEATURE_DLSS, &mut v) };
    if code == abi::RESULT_OK {
        tracing::info!(sl = %v.version_sl, ngx = %v.version_ngx, "DLSS: Super Resolution versions");
    }
}

/// Whether the title's FidelityFX calls are to be served (`victory_hle`
/// then puts its own in front of them): DLSS was planned and not given up.
pub fn serving() -> bool {
    PLAN.get().is_some() && !GIVEN_UP.load(Relaxed)
}

/// DLSS takes the title's upscale dispatches now (ready and live-enabled).
pub fn upscaling() -> bool {
    serving() && DLSS_READY.load(Relaxed) && DLSS_LIVE_ON.load(Relaxed)
}

/// Live DLSS Super Resolution status and controls for the in-game menu.
pub fn sr_ready() -> bool {
    serving() && DLSS_READY.load(Relaxed)
}

pub fn sr_live_enabled() -> bool {
    DLSS_LIVE_ON.load(Relaxed)
}

pub fn set_sr_live_enabled(on: bool) {
    DLSS_LIVE_ON.store(on, Relaxed);
    rr_retry();
}

/// A refused RR may be tried again, from the next upscaling on.
fn rr_retry() {
    RR_REFUSED.store(false, Relaxed);
    RR_RETRY.store(true, Relaxed);
}

/// RR is on, but was refused: SR runs (for the menu).
pub fn rr_refused() -> bool {
    RR_REFUSED.load(Relaxed)
}

pub fn sr_preset_live() -> u32 {
    let v = DLSS_LIVE_PRESET.load(Relaxed);
    if v != PRESET_UNSET {
        v
    } else {
        PLAN.get().map_or(plan::DEFAULT_PRESET, |p| p.asked.preset)
    }
}

pub fn set_sr_preset_live(preset: u32) {
    DLSS_LIVE_PRESET.store(preset, Relaxed);
}

/// Whether DLSS Ray Reconstruction was requested and accepted at `init()`
/// (before the Vulkan device is created, for boot-time loader patches such
/// as Beer raw reflections). If `device_made()` later fails to load RR's
/// functions, the [`on_rr_stand_down`] callback is invoked with `false`.
pub fn rr_planned() -> bool {
    PLAN.get().is_some_and(|p| p.asked.dlss && p.asked.rr)
}

pub fn rr_ready() -> bool {
    RR_READY.load(Relaxed)
}

/// Optional callback invoked when DLSS RR stands down (`false`) or is
/// re-enabled live (`true`), used by Beer raw reflections to toggle stubs.
static RR_STAND_DOWN: OnceLock<fn(bool)> = OnceLock::new();

pub fn on_rr_stand_down(cb: fn(bool)) {
    let _ = RR_STAND_DOWN.set(cb);
}

pub fn set_rr_live_enabled(on: bool) {
    RR_LIVE_STATE.store(if on { 2 } else { 1 }, Relaxed);
    if let Some(cb) = RR_STAND_DOWN.get() {
        cb(on);
    }
    rr_retry();
}

pub fn rr_preset_live() -> u32 {
    let v = RR_LIVE_PRESET.load(Relaxed);
    if v != PRESET_UNSET {
        v
    } else {
        PLAN.get()
            .map_or(abi::rr_preset::DEFAULT, |p| p.asked.rr_preset)
    }
}

pub fn set_rr_preset_live(preset: u32) {
    RR_LIVE_PRESET.store(preset, Relaxed);
}

/// The mode the title's renderer is patched to (`None` without DLSS).
pub fn mode() -> Option<Mode> {
    PLAN.get()
        .filter(|_| !GIVEN_UP.load(Relaxed))
        .map(|p| p.asked.mode)
}

/// The upscaling `up` the title asked for on its thread: DLSS records it at
/// this place of the title's list instead; the title's own runs otherwise.
pub fn upscale(up: &Upscale) -> Taken {
    if GIVEN_UP.load(Relaxed) {
        return Taken::No("DLSS is off for this run");
    }
    if !upscaling() {
        if sr_ready() {
            // DLSS was turned off in the menu: its card memory goes.
            turn(up, switch::Want::Nothing);
        }
        return Taken::No("Streamline has no device yet, or DLSS did not start");
    }
    if [COLOUR, DEPTH, MOTION, OUTPUT]
        .iter()
        .any(|&i| up.resources[i].0 == 0)
    {
        return Taken::No("a required texture (colour, depth, motion vectors, output) is missing");
    }
    if up.camera.render.contains(&0) || up.camera.output.contains(&0) {
        return Taken::No("an empty render or output size");
    }
    // Test switch: a plain linear scaling in DLSS's place (the same output
    // and R9G9B9E5 packing), to tell DLSS's own output from the path around it.
    if blit_instead() {
        return if record::blit_on_list(up) {
            Taken::Dlss
        } else {
            FAILED.fetch_add(1, Relaxed);
            Taken::No("the plain scaling (VICTORY_DLSS_BLIT=1) was not recorded")
        };
    }
    match record::on_list(up) {
        Ok(()) => Taken::Dlss,
        Err(why) => {
            FAILED.fetch_add(1, Relaxed);
            Taken::No(why)
        }
    }
}

/// `VICTORY_DLSS_BLIT=1`: every upscaling DLSS would take is a plain linear
/// scaling instead (a test switch).
fn blit_instead() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        let on = std::env::var_os("VICTORY_DLSS_BLIT").is_some_and(|v| v == "1");
        if on {
            tracing::warn!(
                "DLSS: VICTORY_DLSS_BLIT=1: every upscaling is a plain linear scaling instead (test switch)"
            );
        }
        on
    });
    *ON
}

/// A plain (linear) scaling of the upscaling's colour into its output, for
/// a context the title's own FidelityFX cannot serve at this size; false if
/// none could be recorded.
pub fn fallback(up: &Upscale) -> bool {
    record::blit_on_list(up)
}

/// The title's own upscaling ran for this reason.
pub fn forwarded() {
    FORWARDED.fetch_add(1, Relaxed);
}

/// The counters since the start: (recorded by DLSS, failed, forwarded).
pub fn counts() -> (u64, u64, u64) {
    (
        EVALUATED.load(Relaxed),
        FAILED.load(Relaxed),
        FORWARDED.load(Relaxed),
    )
}

/// The title's FidelityFX upscaler `context` is destroyed: DLSS lets go of
/// what it made for the viewport (a later upscaling makes it again).
pub fn upscaler_destroyed(context: usize) {
    let (Some(sl), true) = (SL.get(), DLSS_READY.load(Relaxed)) else {
        return;
    };
    let viewport = abi::ViewportHandle::new(VIEWPORT_DLSS);
    let mut calls = calls();
    if let Some(b) = crate::backend::vk() {
        // Nothing that names DLSS's resources may still run.
        let e = b.submit.handle().submitted();
        let _ = b.submit.handle().wait_epoch(e, 5_000_000_000);
    }
    // SAFETY: our viewport; nothing that names it is in flight.
    let code = unsafe { (sl.free_resources)(abi::FEATURE_DLSS, &viewport) };
    calls.last = None;
    if RR_READY.load(Relaxed) {
        let rr = abi::ViewportHandle::new(VIEWPORT_RR);
        // SAFETY: as above, RR's viewport.
        let code = unsafe { (sl.free_resources)(abi::FEATURE_DLSS_RR, &rr) };
        calls.last_rr = None;
        tracing::info!(
            code,
            result = abi::result_name(code),
            "DLSS RR: let go of its resources"
        );
    }
    calls.last_feature = None;
    calls.switcher.freed_all();
    drop(calls);
    rr_retry();
    victory_vk::mem::set_feature_reserve(0);
    rr_images::release();
    tracing::info!(
        context = format_args!("{context:#x}"),
        code,
        result = abi::result_name(code),
        "DLSS: the title's upscaler was destroyed; DLSS let go of its resources"
    );
}

/// Library calls that are not thread safe, and what the upscaling keeps
/// between frames, one caller at a time.
struct Calls {
    /// What DLSS answered by output size and mode: the optimal render size
    /// and the mode's minimum and maximum (none where it answered no size).
    optimal: Vec<([u32; 2], u32, Option<[[u32; 2]; 3]>)>,
    /// The mode, preset and sizes the last options named.
    last: Option<(u32, u32, [u32; 2], [u32; 2])>,
    /// Ray Reconstruction's answers, as `optimal`.
    optimal_rr: Vec<([u32; 2], u32, Option<[[u32; 2]; 3]>)>,
    /// The mode, sizes, preset and normals mode RR's last options named
    /// (the matrices, new each frame, are not part of it).
    last_rr: Option<(u32, [u32; 2], [u32; 2], u32, u32)>,
    /// The feature of the last evaluation (SR 0, RR 1001); `None` after an
    /// upscaling neither did, whose history the next one must not use.
    last_feature: Option<u32>,
    /// Which feature may hold card memory.
    switcher: switch::Switcher,
    /// The feature room is being made for.
    reserved: Option<switch::Feature>,
}

static CALLS: Mutex<Calls> = Mutex::new(Calls {
    optimal: Vec::new(),
    last: None,
    optimal_rr: Vec::new(),
    last_rr: None,
    last_feature: None,
    switcher: switch::Switcher::new(),
    reserved: None,
});

/// An evaluation of `feature` follows: whether its history is stale (the last
/// upscaling was another feature's, or a plain scaling).
fn note_feature(calls: &mut Calls, feature: u32) -> bool {
    calls.last_feature.replace(feature) != Some(feature)
}

/// Held by every list that names a feature's resources, from its recording
/// to the end of its last execution: a count of 1 is none left. Taken and
/// counted under [`CALLS`].
static LISTS: [OnceLock<std::sync::Arc<()>>; 2] = [const { OnceLock::new() }; 2];

/// NGX's own figure for a feature's card memory, and the output it was for.
static SAID: Mutex<[([u32; 2], u64); 2]> = Mutex::new([([0; 2], 0); 2]);

fn said(f: switch::Feature, output: [u32; 2]) -> u64 {
    let s = SAID.lock().unwrap_or_else(|e| e.into_inner())[f as usize];
    if s.0 == output { s.1 } else { 0 }
}

/// `VICTORY_DLSS_VRAM_GUARD=0`: DLSS's features are made whatever room the
/// card has (default: room is made first, and RR is refused without).
fn vram_guard() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_DLSS_VRAM_GUARD").map_or(true, |v| v.trim() != "0"))
}

/// Where the upscaling `up` goes ([`switch`]), what is in its way freed
/// first. The list is to hold what comes with it (`Side::rr_keep`) whatever
/// becomes of the recording.
pub(crate) fn turn(up: &Upscale, want: switch::Want) -> (switch::Go, Option<std::sync::Arc<()>>) {
    use switch::{Feature, Go, Want};
    let (Some(sl), Some(b)) = (SL.get(), crate::backend::vk()) else {
        return (Go::Evaluate(Feature::Sr), None);
    };
    let output = up.camera.output;
    let mut g = calls();
    let calls = &mut *g;
    if RR_RETRY.swap(false, Relaxed) {
        calls.switcher.retry();
    }
    let mut keys = [(0, output, 0); 2];
    if want != Want::Nothing {
        let (sr, rr) = (sr_preset_live(), rr_preset_live());
        // A size no mode takes is refused when it is prepared.
        if let Some(mode) = FUNCTIONS
            .get()
            .and_then(|f| pick(&up.camera, |m| optimal_sizes(calls, f, sr, output, m)).0)
        {
            keys[Feature::Sr as usize] = (mode, output, plan::resolve(sr, mode));
        }
        if rr_armed()
            && let Some(mode) = RR_FUNCTIONS
                .get()
                .and_then(|f| pick(&up.camera, |m| optimal_sizes_rr(calls, f, rr, output, m)).0)
        {
            keys[Feature::Rr as usize] = (mode, output, rr);
        }
    }
    let need = |f: Feature| switch::footprint(f, output, said(f, output));
    // The card's figures cost a query: only while something is to be made.
    let making = want != Want::Nothing
        && match want {
            Want::Rr => calls.switcher.to_make(Feature::Rr, keys[1]),
            _ => calls.switcher.to_make(Feature::Sr, keys[0]),
        };
    let card = (making && vram_guard()).then(|| victory_vk::mem::budget_whole(&b.dev));
    let freed = [Feature::Sr, Feature::Rr].map(|f| {
        calls
            .switcher
            .freed_before(f, |made_for| said(Feature::Sr, made_for))
    });
    let room = [Feature::Sr, Feature::Rr].map(|f| {
        card.is_none_or(|c| {
            switch::room_for(c.device_usage, c.device_budget, freed[f as usize], need(f))
        })
    });
    let idle = [0, 1].map(|i: usize| {
        LISTS[i]
            .get()
            .is_none_or(|a| std::sync::Arc::strong_count(a) == 1)
    });
    let step = calls.switcher.step(&switch::Seen {
        want,
        keys,
        idle,
        room,
    });
    for (f, feature, viewport) in [
        (Feature::Sr, abi::FEATURE_DLSS, VIEWPORT_DLSS),
        (Feature::Rr, abi::FEATURE_DLSS_RR, VIEWPORT_RR),
    ] {
        if !step.free[f as usize] {
            continue;
        }
        let v = abi::ViewportHandle::new(viewport);
        let _ngx = ngx_lock();
        // SAFETY: our viewport, which no list recorded or running names.
        let code = unsafe { (sl.free_resources)(feature, &v) };
        match f {
            Feature::Sr => calls.last = None,
            Feature::Rr => calls.last_rr = None,
        }
        tracing::info!(
            feature = ?f,
            code,
            result = abi::result_name(code),
            next = ?step.go,
            "DLSS: a feature's resources freed before the next is made"
        );
    }
    let began = step.reserve.filter(|_| step.reserve != calls.reserved);
    if step.reserve != calls.reserved {
        calls.reserved = step.reserve;
        victory_vk::mem::set_feature_reserve(step.reserve.map_or(0, need));
    }
    if let (Some(f), Some(c)) = (began, card) {
        tracing::info!(
            feature = ?f,
            need_mb = need(f) >> 20,
            freed_mb = freed[f as usize] >> 20,
            usage_mb = c.device_usage >> 20,
            budget_mb = c.device_budget >> 20,
            "DLSS: making room on the card for a feature before it is made (VICTORY_DLSS_VRAM_GUARD=0: not)"
        );
    }
    if let Some(why) = step.refused {
        refuse_rr(why, need(Feature::Rr), freed[Feature::Rr as usize], card);
    }
    if step.go == Go::Bridge {
        calls.last_feature = None;
    }
    let held = match step.go {
        Go::Evaluate(f) => Some(LISTS[f as usize].get_or_init(Default::default).clone()),
        _ => None,
    };
    drop(g);
    if began == Some(Feature::Rr) {
        crate::vk_tex::mips::reserve_rr();
    }
    if !rr_armed() {
        // RR is off or refused: its guides go when their last list has run.
        rr_images::release();
    }
    (step.go, held)
}

/// Says once that RR was refused, and keeps it off until a switch is touched.
/// `freed`: what SR would have given back.
fn refuse_rr(why: switch::Refused, need: u64, freed: u64, card: Option<victory_mem::Budget>) {
    RR_REFUSED.store(true, Relaxed);
    if let Some(cb) = RR_STAND_DOWN.get() {
        cb(false);
    }
    let card = card.unwrap_or_default();
    tracing::warn!(
        need_mb = need >> 20,
        freed_mb = freed >> 20,
        usage_mb = card.device_usage >> 20,
        budget_mb = card.device_budget >> 20,
        "DLSS RR refused, SR runs: {}; turn it off and on again to retry",
        match why {
            switch::Refused::NoRoom => "the card has no room for it",
            switch::Refused::ListsHeld => "the lists that name SR did not go",
            switch::Refused::Failed => "its evaluations fail",
        }
    );
}

/// An upscaling went to RR and was recorded, or was not.
pub(crate) fn rr_result(ok: bool) {
    let mut calls = calls();
    if !ok {
        calls.last_feature = None;
    }
    if let Some(why) = calls.switcher.rr_result(ok) {
        refuse_rr(why, 0, 0, None);
    }
}

/// The mode whose render size holds the scene's, and every mode's size.
/// `sizes` answers a mode's optimal, smallest and largest. A driver-side DLSS
/// override answers every mode with its own optimal size: where the optimal
/// size is smaller than the scene but the mode's range holds it, the mode is
/// offered at its maximum (SandBar).
#[allow(clippy::type_complexity)]
fn pick(
    camera: &plan::Camera,
    mut sizes: impl FnMut(u32) -> Option<[[u32; 2]; 3]>,
) -> (Option<u32>, Vec<(u32, Option<[u32; 2]>)>) {
    let render = camera.render;
    let range = std::env::var_os("VICTORY_DLSS_RANGE").is_none_or(|v| v != "0");
    let sizes: Vec<(u32, Option<[u32; 2]>)> = plan::MODES
        .iter()
        .map(|&m| {
            let size = sizes(m).map(|[opt, min, max]| {
                let smaller = opt[0] < render[0] || opt[1] < render[1];
                let held = min[0] <= render[0]
                    && min[1] <= render[1]
                    && max[0] >= render[0]
                    && max[1] >= render[1];
                if range && smaller && held { max } else { opt }
            });
            (m, size)
        })
        .collect();
    let of_mode = |m: u32| sizes.iter().find(|s| s.0 == m).and_then(|s| s.1);
    (plan::pick_mode(render, camera.output, of_mode), sizes)
}

fn calls() -> std::sync::MutexGuard<'static, Calls> {
    CALLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// One NGX caller at a time: Streamline's evaluations (which call NGX) and
/// frame generation's direct NGX calls (`ngx`). A leaf lock.
static NGX_CALLS: Mutex<()> = Mutex::new(());

pub(crate) fn ngx_lock() -> std::sync::MutexGuard<'static, ()> {
    NGX_CALLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// DLSS's optimal render size, minimum and maximum for `mode` at `output`
/// (asked once per pair).
fn optimal_sizes(
    calls: &mut Calls,
    f: &Functions,
    preset: u32,
    output: [u32; 2],
    mode: u32,
) -> Option<[[u32; 2]; 3]> {
    if let Some(&(_, _, sizes)) = calls
        .optimal
        .iter()
        .find(|(o, m, _)| *o == output && *m == mode)
    {
        return sizes;
    }
    let options = abi::DlssOptions::new(mode, output, plan::resolve(preset, mode));
    let mut s = abi::DlssOptimalSettings::default();
    // SAFETY: filled options and a structure to fill.
    let code = unsafe { (f.dlss_optimal)(&options, &mut s) };
    tracing::info!(
        mode = plan::sl_mode_name(mode),
        ?output,
        code,
        result = abi::result_name(code),
        width = s.optimal_render_width,
        height = s.optimal_render_height,
        min = ?[s.render_width_min, s.render_height_min],
        max = ?[s.render_width_max, s.render_height_max],
        "DLSS: slDLSSGetOptimalSettings"
    );
    let sizes = (code == abi::RESULT_OK && s.optimal_render_width > 0).then_some([
        [s.optimal_render_width, s.optimal_render_height],
        [s.render_width_min, s.render_height_min],
        [s.render_width_max, s.render_height_max],
    ]);
    calls.optimal.push((output, mode, sizes));
    sizes
}

/// What [`prepare`] (or [`prepare_rr`]) set for one evaluation.
pub(crate) struct Prepared {
    /// `FEATURE_DLSS` or `FEATURE_DLSS_RR`.
    pub feature: u32,
    pub mode: u32,
    pub token: *mut abi::FrameToken,
    pub viewport: abi::ViewportHandle,
    pub constants: abi::Constants,
    pub changed: bool,
    /// Held until the evaluation is recorded: the library calls are one
    /// caller at a time.
    _calls: std::sync::MutexGuard<'static, Calls>,
}

/// The options and constants of one upscaling (`slDLSSSetOptions`,
/// `slSetConstants`) on DLSS's viewport, for a frame token of its own: the
/// mode whose render size holds the title's, as SandBar picks it.
pub(crate) fn prepare(
    camera: &plan::Camera,
    pre_exposure: f32,
    auto_exposure: bool,
    id: u64,
) -> Result<Prepared, String> {
    let (Some(plan), Some(sl), Some(f)) = (PLAN.get(), SL.get(), FUNCTIONS.get()) else {
        return Err("Streamline is not ready".into());
    };
    let mut calls = calls();
    let output = camera.output;
    let render = camera.render;
    let preset = sr_preset_live();
    let (mode, sizes) = pick(camera, |m| optimal_sizes(&mut calls, f, preset, output, m));
    let Some(mode) = mode else {
        if let Some(fixed) = plan::one_size_for_all(&sizes) {
            once!(
                warn,
                "DLSS answers {fixed:?} for every mode, so the {render:?} scene fits none: a driver-side DLSS override (NVIDIA App) does this; turn it off for this program"
            );
        }
        return Err(format!(
            "no DLSS mode takes a {render:?} render for a {output:?} output"
        ));
    };
    let mut options = abi::DlssOptions::new(mode, output, plan::resolve(preset, mode));
    options.pre_exposure = if pre_exposure > 0.0 {
        pre_exposure
    } else {
        1.0
    };
    options.color_buffers_hdr = abi::boolean(camera.flags & plan::FFX_HIGH_DYNAMIC_RANGE != 0);
    options.use_auto_exposure = abi::boolean(auto_exposure);
    let viewport = abi::ViewportHandle::new(VIEWPORT_DLSS);
    // SAFETY: filled options for our viewport.
    let code = unsafe { (f.dlss_set_options)(&viewport, &options) };
    if code != abi::RESULT_OK {
        return Err(format!(
            "slDLSSSetOptions: {} ({code})",
            abi::result_name(code)
        ));
    }
    let changed = calls.last != Some((mode, preset, render, output));
    calls.last = Some((mode, preset, render, output));
    let switched = note_feature(&mut calls, abi::FEATURE_DLSS);
    let token = frame_token(sl, id)?;
    let mut constants = camera.constants(plan.asked.jitter, plan.asked.mvec);
    if switched {
        // Something else ran meanwhile: SR's history is stale.
        constants.reset = abi::TRUE;
    }
    // SAFETY: constants for this frame and viewport.
    let code = unsafe { (sl.set_constants)(&constants, token, &viewport) };
    if code != abi::RESULT_OK {
        return Err(format!(
            "slSetConstants: {} ({code})",
            abi::result_name(code)
        ));
    }
    Ok(Prepared {
        feature: abi::FEATURE_DLSS,
        mode,
        token,
        viewport,
        constants,
        changed,
        _calls: calls,
    })
}

/// A new frame token for evaluation `id`.
fn frame_token(sl: &Sl, id: u64) -> Result<*mut abi::FrameToken, String> {
    let mut token = std::ptr::null_mut();
    let index = id as u32;
    // SAFETY: an out pointer and an index.
    let code = unsafe { (sl.get_new_frame_token)(&mut token, &index) };
    if code != abi::RESULT_OK || token.is_null() {
        return Err(format!(
            "slGetNewFrameToken: {} ({code})",
            abi::result_name(code)
        ));
    }
    Ok(token)
}

/// RR's optimal render size, minimum and maximum for `mode` at `output`
/// (asked once per pair).
fn optimal_sizes_rr(
    calls: &mut Calls,
    f: &RrFunctions,
    preset: u32,
    output: [u32; 2],
    mode: u32,
) -> Option<[[u32; 2]; 3]> {
    if let Some(&(_, _, sizes)) = calls
        .optimal_rr
        .iter()
        .find(|(o, m, _)| *o == output && *m == mode)
    {
        return sizes;
    }
    let options = abi::DlssdOptions::new(mode, output, preset);
    let mut s = abi::DlssdOptimalSettings::default();
    // SAFETY: filled options and a structure to fill.
    let code = unsafe { (f.optimal)(&options, &mut s) };
    tracing::info!(
        mode = plan::sl_mode_name(mode),
        ?output,
        code,
        result = abi::result_name(code),
        width = s.optimal_render_width,
        height = s.optimal_render_height,
        min = ?[s.render_width_min, s.render_height_min],
        max = ?[s.render_width_max, s.render_height_max],
        "DLSS RR: slDLSSDGetOptimalSettings"
    );
    let sizes = (code == abi::RESULT_OK && s.optimal_render_width > 0).then_some([
        [s.optimal_render_width, s.optimal_render_height],
        [s.render_width_min, s.render_height_min],
        [s.render_width_max, s.render_height_max],
    ]);
    calls.optimal_rr.push((output, mode, sizes));
    sizes
}

/// The options and constants of one Ray Reconstruction evaluation on RR's
/// viewport: the mode picked as SR picks it (from RR's own optimal sizes),
/// `DLSSDOptions` with the title's camera matrices set every time (they do
/// not count as a change: RR would reset every frame), and the constants
/// with the right-handed projection (`Camera::constants_rr`). A switch from
/// SR, or `reset`, resets RR's history.
pub(crate) fn prepare_rr(
    camera: &plan::Camera,
    view: &rr::RrView,
    pre_exposure: f32,
    reset: bool,
    id: u64,
) -> Result<Prepared, String> {
    let (Some(plan), Some(sl), Some(f)) = (PLAN.get(), SL.get(), RR_FUNCTIONS.get()) else {
        return Err("Ray Reconstruction is not ready".into());
    };
    let mut calls = calls();
    let output = camera.output;
    let render = camera.render;
    let preset = rr_preset_live();
    let (mode, _) = pick(camera, |m| {
        optimal_sizes_rr(&mut calls, f, preset, output, m)
    });
    let Some(mode) = mode else {
        return Err(format!(
            "no DLSS RR mode takes a {render:?} render for a {output:?} output"
        ));
    };
    let mut options = abi::DlssdOptions::new(mode, output, preset);
    options.pre_exposure = if pre_exposure > 0.0 {
        pre_exposure
    } else {
        1.0
    };
    options.color_buffers_hdr = abi::boolean(camera.flags & plan::FFX_HIGH_DYNAMIC_RANGE != 0);
    options.world_to_camera_view = view.world_to_view();
    options.camera_view_to_world = view.view_to_world();
    let viewport = abi::ViewportHandle::new(VIEWPORT_RR);
    // SAFETY: filled options for RR's viewport.
    let code = unsafe { (f.set_options)(&viewport, &options) };
    if code != abi::RESULT_OK {
        return Err(format!(
            "slDLSSDSetOptions: {} ({code})",
            abi::result_name(code)
        ));
    }
    let key = (mode, render, output, preset, options.normal_roughness_mode);
    let changed = calls.last_rr != Some(key);
    calls.last_rr = Some(key);
    let switched = note_feature(&mut calls, abi::FEATURE_DLSS_RR);
    let token = frame_token(sl, id)?;
    let mut constants = camera.constants_rr(plan.asked.jitter, plan.asked.mvec, view);
    if switched || reset {
        constants.reset = abi::TRUE;
    }
    // SAFETY: constants for this frame and RR's viewport.
    let code = unsafe { (sl.set_constants)(&constants, token, &viewport) };
    if code != abi::RESULT_OK {
        return Err(format!(
            "slSetConstants (RR): {} ({code})",
            abi::result_name(code)
        ));
    }
    Ok(Prepared {
        feature: abi::FEATURE_DLSS_RR,
        mode,
        token,
        viewport,
        constants,
        changed,
        _calls: calls,
    })
}

/// Keeps NGX's figure for `f` at `output` ([`SAID`]).
fn note_said(f: switch::Feature, output: [u32; 2], code: i32, s: &abi::DlssdState) {
    if code == abi::RESULT_OK {
        SAID.lock().unwrap_or_else(|e| e.into_inner())[f as usize] =
            (output, s.estimated_vram_usage_in_bytes);
    }
}

/// After RR's first evaluation: `slDLSSDGetState`'s VRAM estimate, once.
pub(crate) fn rr_say_state(output: [u32; 2]) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Some(f) = RR_FUNCTIONS.get() else {
            return;
        };
        let viewport = abi::ViewportHandle::new(VIEWPORT_RR);
        let mut s = abi::DlssdState::default();
        // SAFETY: RR's viewport and a structure to fill.
        let code = unsafe { (f.state)(&viewport, &mut s) };
        note_said(switch::Feature::Rr, output, code, &s);
        tracing::info!(
            code,
            result = abi::result_name(code),
            vram_mb = s.estimated_vram_usage_in_bytes >> 20,
            "DLSS RR: slDLSSDGetState after the first evaluation"
        );
    });
}

/// `slEvaluateFeature` (the prepared feature) of `inputs` into command
/// buffer `cb` (raw).
pub(crate) fn evaluate(p: &Prepared, inputs: &[*const abi::BaseStructure], cb: u64) -> i32 {
    let Some(sl) = SL.get() else {
        return -1;
    };
    // NGX is not thread safe: frame generation's direct calls take the same.
    let _ngx = ngx_lock();
    // SAFETY: a recording command buffer; inputs that live through the call.
    unsafe {
        (sl.evaluate_feature)(
            p.feature,
            p.token,
            inputs.as_ptr(),
            inputs.len() as u32,
            cb as usize as *mut c_void,
        )
    }
}

/// The jitter and motion-vector multipliers DLSS is given
/// (`VICTORY_DLSS_JITTER`, `VICTORY_DLSS_MV`).
pub(crate) fn multipliers() -> ([f32; 2], [f32; 2]) {
    PLAN.get()
        .map_or(([1.0; 2], [1.0; 2]), |p| (p.asked.jitter, p.asked.mvec))
}

/// The RR hold (`VICTORY_DLSS_RR_HOLD`, default 1).
pub(crate) fn rr_hold() -> u32 {
    PLAN.get().map_or(1, |p| p.asked.rr_hold)
}

/// Whether an upscaling is to go to RR first: RR ready, its switch and DLSS's
/// on, and not refused. Its guides are copied only while this holds.
pub(crate) fn rr_armed() -> bool {
    RR_READY.load(Relaxed)
        && DLSS_LIVE_ON.load(Relaxed)
        && !RR_REFUSED.load(Relaxed)
        && Asked::rr_now()
}

/// Whether the reactive mask goes to DLSS (`VICTORY_DLSS_REACTIVE`).
pub(crate) fn reactive_on() -> bool {
    PLAN.get().is_none_or(|p| p.asked.reactive)
}

/// Whether the inputs `i` of an upscaling go to DLSS: the reactive mask
/// unless `VICTORY_DLSS_REACTIVE=0`, the exposure unless the title's
/// context asked for auto exposure.
pub(crate) fn used(up: &Upscale, i: usize) -> bool {
    let reactive = PLAN.get().is_none_or(|p| p.asked.reactive);
    up.resources[i].0 != 0
        && i != TRANSPARENCY
        && (i != REACTIVE || reactive)
        && (i != EXPOSURE || up.camera.flags & plan::FFX_AUTO_EXPOSURE == 0)
}

/// A recorded evaluation, counted and (the first, and on a change) logged.
pub(crate) fn recorded(up: &Upscale, p: &Prepared, code: i32, formats: &[i32]) {
    if p.feature == abi::FEATURE_DLSS {
        // Once for each model and output: the figure is what a switch to RR
        // counts on getting back.
        static ASKED: Mutex<Option<switch::Key>> = Mutex::new(None);
        let key = (
            p.mode,
            up.camera.output,
            plan::resolve(sr_preset_live(), p.mode),
        );
        let new = ASKED.lock().unwrap_or_else(|e| e.into_inner()).replace(key) != Some(key);
        let ask = || {
            let Some(state) = FUNCTIONS.get().and_then(|f| f.dlss_state) else {
                return;
            };
            let mut s = abi::DlssdState {
                base: abi::BaseStructure::new(abi::DLSS_STATE, 1),
                estimated_vram_usage_in_bytes: 0,
            };
            let _ngx = ngx_lock();
            // SAFETY: SR's viewport and the version 1 DLSSState layout.
            let code = unsafe { state(&p.viewport, &mut s) };
            note_said(switch::Feature::Sr, up.camera.output, code, &s);
            tracing::info!(
                code,
                vram_mb = s.estimated_vram_usage_in_bytes >> 20,
                "DLSS SR: slDLSSGetState after the first evaluation"
            );
        };
        if new {
            ask();
        }
    }
    let all = EVALUATED.fetch_add(1, Relaxed) + 1;
    // Main 12-12 (the DLSS brightness sawtooth): how often the title asks
    // for a history reset, and whether its jitter moves, every 10 s.
    {
        use std::sync::Mutex;
        static WINDOW: Mutex<Option<(std::time::Instant, u64, u64, u64)>> = Mutex::new(None);
        let mut w = WINDOW
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (since, evals, resets, still) = w.get_or_insert((std::time::Instant::now(), 0, 0, 0));
        *evals += 1;
        *resets += u64::from(up.camera.reset);
        *still += u64::from(up.camera.jitter == [0.0, 0.0]);
        if since.elapsed() >= std::time::Duration::from_secs(10) {
            tracing::info!(
                evaluations = *evals,
                resets = *resets,
                zero_jitter = *still,
                jitter = ?up.camera.jitter,
                passed = plan::reset_passed(),
                pre_exposure = up.pre_exposure,
                "DLSS: history resets the title asked for (10 s; VICTORY_DLSS_RESET=0 keeps them from DLSS)"
            );
            *w = None;
        }
    }
    if code == abi::RESULT_WARN_OUT_OF_VRAM {
        once!(
            warn,
            "DLSS: Streamline recorded an upscaling with the card's memory past its budget (warning: out of VRAM, 39); DLSS goes on"
        );
    }
    if all == 1 || p.changed {
        for &f in formats.iter().filter(|&&f| !abi::vk_format_known(f)) {
            tracing::warn!(
                format = ?ash::vk::Format::from_raw(f),
                "DLSS: Streamline has no name for a tagged image's format; it logs an undefined format at every evaluation"
            );
        }
        let asked = PLAN.get().map(|p| p.asked.clone());
        let rr = p.feature == abi::FEATURE_DLSS_RR;
        tracing::info!(
            feature = if rr { "ray reconstruction" } else { "super resolution" },
            render = ?up.camera.render,
            output = ?up.camera.output,
            mode = plan::sl_mode_name(p.mode),
            asked = asked.as_ref().map_or("?", |a| a.mode.name()),
            preset = if rr {
                abi::rr_preset::name(rr_preset_live())
            } else {
                plan::preset_name(plan::resolve(sr_preset_live(), p.mode))
            },
            hdr = up.camera.flags & plan::FFX_HIGH_DYNAMIC_RANGE != 0,
            depth_inverted = up.camera.depth_inverted(),
            auto_exposure = !used(up, EXPOSURE)
                && std::env::var_os("VICTORY_DLSS_AUTO_EXPOSURE").is_some_and(|v| v == "1"),
            pre_exposure = up.pre_exposure,
            reactive = used(up, REACTIVE),
            display_motion_vectors = up.camera.display_motion_vectors(),
            jitter = ?p.constants.jitter_offset,
            mvec_scale = ?p.constants.mvec_scale,
            near = p.constants.camera_near,
            far = p.constants.camera_far,
            fov = up.camera.fov_y,
            ?formats,
            evaluations = all,
            "DLSS: upscaling recorded in place of the title's FidelityFX"
        );
    }
}

/// The next evaluation's id (its frame token's index).
pub(crate) fn next_id() -> u64 {
    NEXT_ID.fetch_add(1, Relaxed) + 1
}

/// `slShutdown`, before the device goes (`upscaler-check`).
pub fn shutdown() -> i32 {
    let Some(sl) = SL.get() else {
        return 0;
    };
    DLSS_READY.store(false, Relaxed);
    // SAFETY: once, after every evaluation has completed.
    unsafe { (sl.shutdown)() }
}

#[cfg(test)]
mod tests {
    /// A repeated Streamline line is keyed without its time and thread, and
    /// counted.
    #[test]
    fn streamline_log_lines_repeat_by_their_text() {
        let a = "[00-32-16][streamline][error][tid:16076][223s:512ms:119us]vulkan.cpp:3077[isFormatSupported] Cannot have undefined format";
        let b = "[00-32-17][streamline][error][tid:504][224s:001ms:002us]vulkan.cpp:3077[isFormatSupported] Cannot have undefined format";
        assert_eq!(
            super::log_key(a),
            "vulkan.cpp:3077[isFormatSupported] Cannot have undefined format"
        );
        assert_eq!(super::log_key(a), super::log_key(b));
        assert_eq!(super::log_key("plain text"), "plain text");
        let key = "wave-c test line seen twice";
        assert_eq!(super::log_seen(key), 1);
        assert_eq!(super::log_seen(key), 2);
    }

    /// The EXT address extension goes only where the KHR one is listed.
    #[test]
    fn superseded_extensions_are_dropped() {
        let mut exts: Vec<String> = [
            "VK_KHR_push_descriptor",
            "VK_KHR_buffer_device_address",
            "VK_EXT_buffer_device_address",
        ]
        .map(String::from)
        .to_vec();
        assert_eq!(
            super::drop_superseded(&mut exts),
            ["VK_EXT_buffer_device_address"]
        );
        assert_eq!(
            exts,
            ["VK_KHR_push_descriptor", "VK_KHR_buffer_device_address"]
        );
        let mut alone = vec!["VK_EXT_buffer_device_address".to_owned()];
        assert!(super::drop_superseded(&mut alone).is_empty());
        assert_eq!(alone.len(), 1);
    }
}
