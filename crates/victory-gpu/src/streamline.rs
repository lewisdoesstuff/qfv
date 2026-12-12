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
//! Ported from SandBar's D3D12 integration (`sandbar/main`
//! `crates/victory-gpu/src/streamline.rs`, GPL-3.0): the switches, the mode
//! and preset choice, the constants, the signature check and the CUDA
//! preload; the device hand-over and the recording are Vulkan's own.

#![cfg_attr(not(feature = "vk"), allow(dead_code, unused_imports))]

use std::ffi::{CStr, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

pub mod abi;
pub mod check;
pub mod plan;
#[cfg(feature = "vk")]
pub(crate) mod record;
pub mod window;

/// Without the Vulkan backend nothing is recorded (DLSS never starts).
#[cfg(not(feature = "vk"))]
pub(crate) mod record {
    pub fn on_list(_: &super::Upscale) -> Result<(), &'static str> {
        Err("this build has no Vulkan backend")
    }
    pub fn blit_on_list(_: &super::Upscale) -> bool {
        false
    }
}

pub use plan::Mode;

/// Where the SDK's `bin\x64` is by default (the last place looked).
pub const DEFAULT_DIR: &str = r"C:\dev\sdk\streamline-sdk-v2.14.16\bin\x64";
const INTERPOSER: &str = "sl.interposer.dll";
/// The files whose signatures are checked before anything is loaded.
const SIGNED: [&str; 4] = [INTERPOSER, "sl.common.dll", "sl.dlss.dll", "nvngx_dlss.dll"];
/// The project id NGX is given (engine "custom", no NVIDIA application id).
const PROJECT_ID: &CStr = c"6f0d7b2e-3a41-4c1e-9b57-2d8e4f1a9c30";
const ENGINE_VERSION: &CStr = c"VIctory 0.1";
/// The viewport of the upscaling.
const VIEWPORT_DLSS: u32 = 1;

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
            None => 0,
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
        })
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
#[cfg(feature = "vk")]
mod victory_vk_extra {
    pub use victory_vk::device::extra::Extra;
}
#[cfg(not(feature = "vk"))]
mod victory_vk_extra {
    /// As victory-vk's (never filled: DLSS does not start without vk).
    #[derive(Clone, Debug, Default)]
    pub struct Extra {
        pub instance_exts: Vec<String>,
        pub device_exts: Vec<String>,
        pub features12: Vec<String>,
        pub features13: Vec<String>,
        pub graphics_queues: u32,
        pub compute_queues: u32,
    }
}

static SL: OnceLock<Sl> = OnceLock::new();
static PLAN: OnceLock<Plan> = OnceLock::new();

/// DLSS's per-feature functions, fetched once the device is set.
struct Functions {
    dlss_optimal: abi::SlDlssGetOptimalSettings,
    dlss_set_options: abi::SlDlssSetOptions,
}

static FUNCTIONS: OnceLock<Functions> = OnceLock::new();
/// The device was handed over and DLSS's functions are in.
static DLSS_READY: AtomicBool = AtomicBool::new(false);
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
                "dlss           Streamline {} from {} ({} scale {:.3})",
                "2.14.16",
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

#[cfg(not(feature = "vk"))]
fn load_and_init(_: &Asked) -> Result<Plan, String> {
    Err("this build has no Vulkan backend".into())
}

/// Loads, checks and starts Streamline for Vulkan and reads what DLSS needs
/// of the device.
#[cfg(feature = "vk")]
fn load_and_init(asked: &Asked) -> Result<Plan, String> {
    let dir = find_dir(asked.dir.as_deref()).ok_or_else(|| {
        format!(
            "no {INTERPOSER} in any of {:?} (VICTORY_STREAMLINE_DIR)",
            dirs(asked.dir.as_deref())
        )
    })?;
    let sl = start(&dir, asked.log_dir.as_deref())?;
    supported_on_nvidia(sl)?;
    let extra = requirements(sl)?;
    Ok(Plan {
        asked: asked.clone(),
        dir,
        extra,
    })
}

/// The signatures checked, the library loaded and `slInit` called for
/// Vulkan with DLSS (shared with `victory upscaler-check`).
fn start(dir: &Path, log_dir: Option<&Path>) -> Result<&'static Sl, String> {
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
    let loaded = load(&dir.join(INTERPOSER))?;
    let sl = SL.get_or_init(|| loaded);
    let dir_wide = wide(dir);
    let paths = [dir_wide.as_ptr()];
    let log_wide = log_dir.map(wide);
    let features = [abi::FEATURE_DLSS];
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
            "slInit (Vulkan) failed: {} ({code})",
            abi::result_name(code)
        ));
    }
    Ok(sl)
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
#[cfg(feature = "vk")]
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
        }
    };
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
    match kind {
        abi::LOG_ERROR => tracing::warn!(target: "streamline", "{text}"),
        abi::LOG_WARN => tracing::info!(target: "streamline", "{text}"),
        _ => tracing::debug!(target: "streamline", "{text}"),
    }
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
#[cfg(feature = "vk")]
pub fn device_extra() -> victory_vk::device::extra::Extra {
    match PLAN.get() {
        Some(p) if !GIVEN_UP.load(Relaxed) => p.extra.clone(),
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
#[cfg(feature = "vk")]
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
        }
        Err(why) => give_up(&why),
    }
}

/// `slSetVulkanInfo` with the device's instance, device, physical device
/// and the queues made for Streamline (shared with `upscaler-check`).
#[cfg(feature = "vk")]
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

/// DLSS takes the title's upscale dispatches now.
pub fn upscaling() -> bool {
    serving() && DLSS_READY.load(Relaxed)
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
    #[cfg(feature = "vk")]
    if let Some(b) = crate::backend::vk() {
        // Nothing that names DLSS's resources may still run.
        let e = b.submit.handle().submitted();
        let _ = b.submit.handle().wait_epoch(e, 5_000_000_000);
    }
    // SAFETY: our viewport; nothing that names it is in flight.
    let code = unsafe { (sl.free_resources)(abi::FEATURE_DLSS, &viewport) };
    calls.last = None;
    tracing::info!(
        context = format_args!("{context:#x}"),
        code,
        result = abi::result_name(code),
        "DLSS: the title's upscaler was destroyed; DLSS let go of its resources"
    );
}

/// Library calls that are not thread safe, and what the upscaling keeps
/// between frames, one caller at a time.
#[derive(Default)]
struct Calls {
    /// What DLSS answered by output size and mode: the optimal render size
    /// and the mode's minimum and maximum (none where it answered no size).
    optimal: Vec<([u32; 2], u32, Option<[[u32; 2]; 3]>)>,
    /// The mode and sizes the last options named.
    last: Option<(u32, [u32; 2], [u32; 2])>,
}

static CALLS: Mutex<Calls> = Mutex::new(Calls {
    optimal: Vec::new(),
    last: None,
});

fn calls() -> std::sync::MutexGuard<'static, Calls> {
    CALLS.lock().unwrap_or_else(|e| e.into_inner())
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

/// What [`prepare`] set for one evaluation.
pub(crate) struct Prepared {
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
    // A driver-side DLSS override answers every mode with its own optimal
    // size: where the optimal size is smaller than the scene but the mode's
    // range holds it, the mode is offered at its maximum (SandBar).
    let range = std::env::var_os("VICTORY_DLSS_RANGE").is_none_or(|v| v != "0");
    let sizes: Vec<(u32, Option<[u32; 2]>)> = plan::MODES
        .iter()
        .map(|&m| {
            let size = optimal_sizes(&mut calls, f, plan.asked.preset, output, m).map(
                |[opt, min, max]| {
                    let smaller = opt[0] < render[0] || opt[1] < render[1];
                    let held = min[0] <= render[0]
                        && min[1] <= render[1]
                        && max[0] >= render[0]
                        && max[1] >= render[1];
                    if range && smaller && held { max } else { opt }
                },
            );
            (m, size)
        })
        .collect();
    let of_mode = |m: u32| sizes.iter().find(|s| s.0 == m).and_then(|s| s.1);
    let Some(mode) = plan::pick_mode(render, output, of_mode) else {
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
    let mut options = abi::DlssOptions::new(mode, output, plan::resolve(plan.asked.preset, mode));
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
    let changed = calls.last != Some((mode, render, output));
    calls.last = Some((mode, render, output));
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
    let constants = camera.constants(plan.asked.jitter, plan.asked.mvec);
    // SAFETY: constants for this frame and viewport.
    let code = unsafe { (sl.set_constants)(&constants, token, &viewport) };
    if code != abi::RESULT_OK {
        return Err(format!(
            "slSetConstants: {} ({code})",
            abi::result_name(code)
        ));
    }
    Ok(Prepared {
        mode,
        token,
        viewport,
        constants,
        changed,
        _calls: calls,
    })
}

/// `slEvaluateFeature(DLSS)` of `inputs` into command buffer `cb` (raw).
pub(crate) fn evaluate(p: &Prepared, inputs: &[*const abi::BaseStructure], cb: u64) -> i32 {
    let Some(sl) = SL.get() else {
        return -1;
    };
    // SAFETY: a recording command buffer; inputs that live through the call.
    unsafe {
        (sl.evaluate_feature)(
            abi::FEATURE_DLSS,
            p.token,
            inputs.as_ptr(),
            inputs.len() as u32,
            cb as usize as *mut c_void,
        )
    }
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
        let asked = PLAN.get().map(|p| p.asked.clone());
        tracing::info!(
            render = ?up.camera.render,
            output = ?up.camera.output,
            mode = plan::sl_mode_name(p.mode),
            asked = asked.as_ref().map_or("?", |a| a.mode.name()),
            preset = asked.as_ref().map_or("?", |a| plan::preset_name(plan::resolve(a.preset, p.mode))),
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
