//! NGX called directly for DLSS Frame Generation (`super::fg`): the driver's
//! NGX core (`_nvngx.dll`, the module Streamline's `sl.common` already
//! loaded for SR/RR, or the one the registry names), initialised for our
//! Vulkan device with the project id Streamline uses, and the
//! frame-generation feature (11) made and evaluated into our own images.
//!
//! - **Never `Shutdown1`**: Streamline's SR and RR features live on the same
//!   NGX core and device; the core stays up for the run, as Streamline's.
//! - Every call is made under [`super::ngx_lock`], which Streamline's
//!   `slEvaluateFeature` also takes: NGX is not thread safe (FG guide).
//! - The model, `nvngx_dlssg.dll`, is the signed copy in the Streamline
//!   folder (`super::FG_SIGNED`), named to NGX through `PathListInfo`, so
//!   neither the OTA nor the driver store's older copy is loaded.
//!
//! The ABI is [`super::ngx_abi`]. The init export's argument order is
//! OptiScaler's (GPL-3.0, `OptiScaler/inputs/NVNGX_DLSS_Vk.cpp:223-227`).

#![cfg_attr(not(feature = "vk"), allow(dead_code, unused_imports))]

use std::ffi::{CStr, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use super::ngx_abi::{self as n, Params, key};

/// The core's exports.
pub(crate) struct Ngx {
    init_project: Option<n::InitProjectIdExt>,
    init_ext2: Option<n::InitExt2>,
    pub(crate) allocate: n::AllocateParameters,
    pub(crate) capabilities: n::GetCapabilityParameters,
    pub(crate) destroy: n::DestroyParameters,
    pub(crate) create: n::CreateFeature1,
    pub(crate) evaluate: n::EvaluateFeature,
    pub(crate) release: n::ReleaseFeature,
    device_exts: Option<n::GetFeatureDeviceExtensionRequirements>,
    /// Where the module was found (logged).
    pub(crate) path: PathBuf,
    _module: usize,
}

static NGX: OnceLock<Result<Ngx, String>> = OnceLock::new();

fn wide(s: &std::ffi::OsStr) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    s.encode_wide().chain(std::iter::once(0)).collect()
}

/// The NGX core's folder from the registry
/// (`HKLM\SOFTWARE\NVIDIA Corporation\Global\NGXCore\FullPath`).
fn registry_dir() -> Option<PathBuf> {
    use windows_sys::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ, RegGetValueW};
    let sub = wide(std::ffi::OsStr::new(
        r"SOFTWARE\NVIDIA Corporation\Global\NGXCore",
    ));
    let name = wide(std::ffi::OsStr::new("FullPath"));
    let mut buf = vec![0u16; 1024];
    let mut bytes = (buf.len() * 2) as u32;
    // SAFETY: NUL-terminated names and a buffer of `bytes`.
    let r = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            sub.as_ptr(),
            name.as_ptr(),
            RRF_RT_REG_SZ,
            std::ptr::null_mut(),
            buf.as_mut_ptr().cast(),
            &mut bytes,
        )
    };
    if r != 0 {
        return None;
    }
    let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    Some(PathBuf::from(String::from_utf16_lossy(&buf[..len])))
}

/// The core module: the one already in the process (Streamline loaded it),
/// else the registry's, loaded from its own folder and System32 only.
fn module() -> Result<(usize, PathBuf), String> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetModuleFileNameW, GetModuleHandleW, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR,
        LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };
    let name = wide(std::ffi::OsStr::new("_nvngx.dll"));
    // SAFETY: a NUL-terminated module name.
    let mut m = unsafe { GetModuleHandleW(name.as_ptr()) };
    if m.is_null() {
        let dir = registry_dir().ok_or("no NGXCore\\FullPath in the registry")?;
        let path = dir.join("_nvngx.dll");
        let file = wide(path.as_os_str());
        // SAFETY: a NUL-terminated full path; never freed.
        m = unsafe {
            LoadLibraryExW(
                file.as_ptr(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
        if m.is_null() {
            return Err(format!(
                "{} did not load ({})",
                path.display(),
                std::io::Error::last_os_error()
            ));
        }
    }
    let mut buf = vec![0u16; 1024];
    // SAFETY: a loaded module and a buffer of its length.
    let n = unsafe { GetModuleFileNameW(m, buf.as_mut_ptr(), buf.len() as u32) } as usize;
    let path = PathBuf::from(String::from_utf16_lossy(&buf[..n.min(buf.len())]));
    Ok((m as usize, path))
}

/// Whether `path` is under `%SystemRoot%\System32\DriverStore\` (written by
/// administrators only: the driver's catalog-signed files).
fn in_driver_store(path: &Path) -> bool {
    let root =
        std::env::var_os("SystemRoot").map_or_else(|| PathBuf::from(r"C:\Windows"), PathBuf::from);
    let store = root.join("System32").join("DriverStore");
    let lower = |p: &Path| p.to_string_lossy().to_lowercase();
    lower(path).starts_with(&lower(&store))
}

fn load() -> Result<Ngx, String> {
    use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
    let (m, path) = module()?;
    // The core is catalog-signed in the driver store; an embedded signature
    // is checked where there is one, else the place must be the store.
    match super::verify_signature(&path) {
        Ok(()) => {
            tracing::info!(path = %path.display(), "DLSS-G: NGX core (embedded signature valid)")
        }
        Err(_) if in_driver_store(&path) => tracing::info!(
            path = %path.display(),
            "DLSS-G: NGX core (catalog-signed, in the driver store)"
        ),
        Err(e) => return Err(format!("the NGX core is not trusted: {e}")),
    }
    let find = |name: &CStr| {
        // SAFETY: a loaded module and a NUL-terminated name.
        unsafe { GetProcAddress(m as _, name.as_ptr().cast()) }.map(|f| f as *const c_void)
    };
    let need = |name: &CStr| {
        find(name).ok_or_else(|| format!("_nvngx.dll has no {}", name.to_string_lossy()))
    };
    macro_rules! get {
        ($name:literal, $t:ty) => {
            // SAFETY: the export of that name has this signature (ngx_abi).
            unsafe { std::mem::transmute::<*const c_void, $t>(need($name)?) }
        };
    }
    macro_rules! opt {
        ($name:literal, $t:ty) => {
            // SAFETY: as above.
            find($name).map(|f| unsafe { std::mem::transmute::<*const c_void, $t>(f) })
        };
    }
    let ngx = Ngx {
        init_project: opt!(c"NVSDK_NGX_VULKAN_Init_ProjectID_Ext", n::InitProjectIdExt),
        init_ext2: opt!(c"NVSDK_NGX_VULKAN_Init_Ext2", n::InitExt2),
        allocate: get!(
            c"NVSDK_NGX_VULKAN_AllocateParameters",
            n::AllocateParameters
        ),
        capabilities: get!(
            c"NVSDK_NGX_VULKAN_GetCapabilityParameters",
            n::GetCapabilityParameters
        ),
        destroy: get!(c"NVSDK_NGX_VULKAN_DestroyParameters", n::DestroyParameters),
        create: get!(c"NVSDK_NGX_VULKAN_CreateFeature1", n::CreateFeature1),
        evaluate: get!(c"NVSDK_NGX_VULKAN_EvaluateFeature", n::EvaluateFeature),
        release: get!(c"NVSDK_NGX_VULKAN_ReleaseFeature", n::ReleaseFeature),
        device_exts: opt!(
            c"NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements",
            n::GetFeatureDeviceExtensionRequirements
        ),
        path,
        _module: m,
    };
    if ngx.init_project.is_none() && ngx.init_ext2.is_none() {
        return Err("_nvngx.dll has no Vulkan init export".into());
    }
    Ok(ngx)
}

/// The core, loaded once (`Err`: why not, said by the caller).
pub(crate) fn get() -> Result<&'static Ngx, String> {
    NGX.get_or_init(load).as_ref().map_err(Clone::clone)
}

unsafe extern "C" fn log_message(message: *const c_char, level: u32, feature: u32) {
    if message.is_null() {
        return;
    }
    // SAFETY: NGX passes a NUL-terminated message.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    let text = text.trim_end();
    let seen = super::log_seen(text);
    if seen > 3 && !seen.is_power_of_two() {
        return;
    }
    tracing::info!(target: "ngx", level, feature, times = seen, "{text}");
}

/// What NGX is told at init and at feature discovery (kept for the run:
/// NGX may keep the pointers).
struct Common {
    /// The model folder (wide, NUL-terminated) and the list naming it.
    _dir: Vec<u16>,
    _dirs: Box<[*const u16; 1]>,
    info: Box<n::FeatureCommonInfo>,
    data: Vec<u16>,
}

// SAFETY: read-only after it is made; NGX reads it under `ngx_lock`.
unsafe impl Send for Common {}
unsafe impl Sync for Common {}

static COMMON: OnceLock<Common> = OnceLock::new();

/// Where NGX may write its logs and cache (`%LOCALAPPDATA%\victory\ngx`,
/// made if missing; else the temporary folder).
fn data_dir() -> PathBuf {
    let dir = std::env::var_os("LOCALAPPDATA")
        .map(|l| PathBuf::from(l).join("victory").join("ngx"))
        .unwrap_or_else(std::env::temp_dir);
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn common(model_dir: &Path, verbose: bool) -> &'static Common {
    COMMON.get_or_init(|| {
        let dir = wide(model_dir.as_os_str());
        let dirs = Box::new([dir.as_ptr()]);
        let info = Box::new(n::FeatureCommonInfo {
            path_list: n::PathListInfo {
                path: dirs.as_ptr(),
                length: 1,
            },
            internal: std::ptr::null_mut(),
            logging: n::LoggingInfo {
                callback: Some(log_message),
                min_level: if verbose { n::LOG_VERBOSE } else { n::LOG_ON },
                disable_other_sinks: true,
            },
        });
        Common {
            _dir: dir,
            _dirs: dirs,
            info,
            data: wide(data_dir().as_os_str()),
        }
    })
}

/// The device extensions NGX says frame generation needs on `pdev`
/// (`GetFeatureDeviceExtensionRequirements`, feature 11), or `None` when the
/// core has no such export or refused.
#[cfg(feature = "vk")]
pub(crate) fn device_extensions(
    ngx: &Ngx,
    instance: u64,
    pdev: u64,
    model_dir: &Path,
) -> Option<Vec<String>> {
    let f = ngx.device_exts?;
    let c = common(model_dir, false);
    let info = n::FeatureDiscoveryInfo {
        sdk_version: n::VERSION_API,
        feature_id: n::FEATURE_FRAME_GENERATION,
        identifier: n::ApplicationIdentifier {
            kind: n::APP_ID_PROJECT_ID,
            _pad: 0,
            project: n::ProjectIdDescription {
                project_id: super::PROJECT_ID.as_ptr(),
                engine_type: n::ENGINE_TYPE_CUSTOM,
                engine_version: super::ENGINE_VERSION.as_ptr(),
            },
        },
        application_data_path: c.data.as_ptr(),
        feature_info: &*c.info,
    };
    let mut count = 0u32;
    let mut props: *mut n::ExtensionProperties = std::ptr::null_mut();
    let _g = super::ngx_lock();
    // SAFETY: live handles; out pointers; the info lives through the call.
    let r = unsafe { f(instance, pdev, &info, &mut count, &mut props) };
    if n::failed(r) {
        tracing::warn!(
            code = format_args!("{r:#x}"),
            result = n::result_name(r),
            "DLSS-G: NGX refused the device extension query"
        );
        return None;
    }
    let mut out = Vec::new();
    for i in 0..count as usize {
        // SAFETY: NGX's array of `count` entries, alive while the core is.
        let p = unsafe { &*props.add(i) };
        // SAFETY: a NUL-terminated name inside its array.
        let name = unsafe { CStr::from_ptr(p.name.as_ptr()) };
        out.push(name.to_string_lossy().into_owned());
    }
    Some(out)
}

/// NGX initialised for `dev` (once): `Init_ProjectID_Ext` with Streamline's
/// project id, `Init_Ext2` if that is refused. Streamline's own init of the
/// same device may already have it up; a refusal of both is an error only if
/// no parameter map can be allocated after.
#[cfg(feature = "vk")]
pub(crate) fn init(
    ngx: &Ngx,
    dev: &victory_vk::device::Device,
    model_dir: &Path,
    verbose: bool,
) -> Result<(), String> {
    use ash::vk::Handle;
    static DONE: OnceLock<Result<(), String>> = OnceLock::new();
    DONE.get_or_init(|| {
        let c = common(model_dir, verbose);
        let gipa = dev.entry.static_fn().get_instance_proc_addr as *const c_void;
        let gdpa = dev.instance.fp_v1_0().get_device_proc_addr as *const c_void;
        let (inst, pd, d) = (
            dev.instance.handle().as_raw(),
            dev.pdev.as_raw(),
            dev.device.handle().as_raw(),
        );
        let _g = super::ngx_lock();
        let first = ngx.init_project.map(|f| {
            // SAFETY: live handles, the loader's entry points, NUL-terminated
            // strings and a common info alive for the run.
            unsafe {
                f(
                    super::PROJECT_ID.as_ptr(),
                    n::ENGINE_TYPE_CUSTOM,
                    super::ENGINE_VERSION.as_ptr(),
                    c.data.as_ptr(),
                    inst,
                    pd,
                    d,
                    gipa,
                    gdpa,
                    n::VERSION_API,
                    &*c.info,
                )
            }
        });
        tracing::info!(
            result = ?first.map(|r| format!("{r:#x} {}", n::result_name(r))),
            "DLSS-G: NVSDK_NGX_VULKAN_Init_ProjectID_Ext"
        );
        if first.is_some_and(|r| !n::failed(r)) {
            return Ok(());
        }
        let second = ngx.init_ext2.map(|f| {
            // SAFETY: as above; the application id is OptiScaler's
            // generic one.
            unsafe {
                f(
                    0x1337,
                    c.data.as_ptr(),
                    inst,
                    pd,
                    d,
                    gipa,
                    gdpa,
                    n::VERSION_API,
                    &*c.info,
                )
            }
        });
        tracing::info!(
            result = ?second.map(|r| format!("{r:#x} {}", n::result_name(r))),
            "DLSS-G: NVSDK_NGX_VULKAN_Init_Ext2 (fallback)"
        );
        if second.is_some_and(|r| !n::failed(r)) {
            return Ok(());
        }
        // Streamline's init may stand for ours: a map allocates then.
        let mut p = std::ptr::null_mut();
        // SAFETY: an out pointer.
        let r = unsafe { (ngx.allocate)(&mut p) };
        if !n::failed(r) && !p.is_null() {
            // SAFETY: the map just allocated.
            unsafe { (ngx.destroy)(p) };
            tracing::warn!(
                "DLSS-G: both NGX inits refused, but the core is up for the device (Streamline's): going on"
            );
            return Ok(());
        }
        Err(format!(
            "NGX init refused (ProjectID_Ext {:?}, Ext2 {:?})",
            first.map(n::result_name),
            second.map(n::result_name)
        ))
    })
    .clone()
}

/// What NGX says of frame generation on the device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Caps {
    pub available: bool,
    pub init_result: u32,
    pub needs_driver: bool,
    pub min_driver: (u32, u32),
    /// `DLSSG.MultiFrameCountMax`: generated frames per real one at most
    /// (1 before Blackwell, 3 on it).
    pub multi_frame_max: u32,
}

/// The capability map's answers.
pub(crate) fn caps(ngx: &Ngx) -> Result<Caps, String> {
    let _g = super::ngx_lock();
    let mut p = std::ptr::null_mut();
    // SAFETY: an out pointer.
    let r = unsafe { (ngx.capabilities)(&mut p) };
    if n::failed(r) || p.is_null() {
        return Err(format!(
            "GetCapabilityParameters: {:#x} {}",
            r,
            n::result_name(r)
        ));
    }
    let m = Params(p);
    let c = Caps {
        available: m.get_u32(key::FG_AVAILABLE).unwrap_or(0) != 0,
        init_result: m.get_u32(key::FG_INIT_RESULT).unwrap_or(0),
        needs_driver: m.get_u32(key::FG_NEEDS_DRIVER).unwrap_or(0) != 0,
        min_driver: (
            m.get_u32(key::FG_MIN_DRIVER_MAJOR).unwrap_or(0),
            m.get_u32(key::FG_MIN_DRIVER_MINOR).unwrap_or(0),
        ),
        multi_frame_max: m.get_u32(key::MULTI_FRAME_COUNT_MAX).unwrap_or(1).max(1),
    };
    // The capability map belongs to NGX: it is destroyed as any other.
    // SAFETY: the map NGX handed out.
    unsafe { (ngx.destroy)(p) };
    Ok(c)
}

/// One frame-generation feature and its two maps (create, evaluate).
pub(crate) struct Feature {
    pub(crate) handle: *mut n::Handle,
    pub(crate) eval: Params,
    create: Params,
    /// Back buffer size and format, render size: a change makes it again.
    pub(crate) key: ([u32; 2], i32, [u32; 2]),
}

// SAFETY: used under `ngx_lock` only.
unsafe impl Send for Feature {}

impl Feature {
    /// Records the feature's creation into `cb` (recording, graphics queue).
    pub(crate) fn create(
        ngx: &Ngx,
        device: u64,
        cb: u64,
        size: [u32; 2],
        format: i32,
        render: [u32; 2],
    ) -> Result<Feature, String> {
        let _g = super::ngx_lock();
        let alloc = || -> Result<Params, String> {
            let mut p = std::ptr::null_mut();
            // SAFETY: an out pointer.
            let r = unsafe { (ngx.allocate)(&mut p) };
            if n::failed(r) || p.is_null() {
                return Err(format!("AllocateParameters: {r:#x} {}", n::result_name(r)));
            }
            Ok(Params(p))
        };
        let create = alloc()?;
        let eval = match alloc() {
            Ok(e) => e,
            Err(e) => {
                // SAFETY: the map just allocated.
                unsafe { (ngx.destroy)(create.0) };
                return Err(e);
            }
        };
        create.set_u32(key::CREATION_NODE_MASK, 1);
        create.set_u32(key::VISIBILITY_NODE_MASK, 1);
        create.set_u32(key::WIDTH, size[0]);
        create.set_u32(key::HEIGHT, size[1]);
        create.set_u32(key::BACKBUFFER_FORMAT, format as u32);
        create.set_u32(key::INTERNAL_WIDTH, render[0]);
        create.set_u32(key::INTERNAL_HEIGHT, render[1]);
        create.set_u32(key::DYNAMIC_RESOLUTION, 0);
        let mut handle = std::ptr::null_mut();
        // SAFETY: a live device, a recording command buffer, a filled map
        // and an out pointer.
        let r = unsafe {
            (ngx.create)(
                device,
                cb,
                n::FEATURE_FRAME_GENERATION,
                create.0,
                &mut handle,
            )
        };
        if n::failed(r) || handle.is_null() {
            // SAFETY: the maps allocated above, never handed to a feature.
            unsafe {
                (ngx.destroy)(create.0);
                (ngx.destroy)(eval.0);
            }
            return Err(format!("CreateFeature1(11): {r:#x} {}", n::result_name(r)));
        }
        Ok(Feature {
            handle,
            eval,
            create,
            key: (size, format, render),
        })
    }

    /// `EvaluateFeature` of the evaluate map as it is set, into `cb`.
    pub(crate) fn evaluate(&self, ngx: &Ngx, cb: u64) -> u32 {
        let _g = super::ngx_lock();
        // SAFETY: a recording command buffer, the live feature and its map;
        // every pointer the map names lives through the call (the caller's).
        unsafe { (ngx.evaluate)(cb, self.handle, self.eval.0, std::ptr::null()) }
    }

    /// Releases the feature and its maps (once everything that recorded it
    /// has run: the caller's).
    pub(crate) fn release(self, ngx: &Ngx) -> u32 {
        let _g = super::ngx_lock();
        // SAFETY: the live feature and its maps, released once.
        unsafe {
            let r = (ngx.release)(self.handle);
            (ngx.destroy)(self.create.0);
            (ngx.destroy)(self.eval.0);
            r
        }
    }
}

/// The model's version as NGX reports it on the feature's map (`None` when
/// the key is not there).
pub(crate) fn model_version(f: &Feature) -> Option<u32> {
    let _g = super::ngx_lock();
    f.create
        .get_u32(c"DLSSG.ModelVersion")
        .or_else(|| f.eval.get_u32(c"DLSSG.ModelVersion"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ngx_driver_store_paths_are_recognised() {
        let root = std::env::var_os("SystemRoot")
            .map_or_else(|| PathBuf::from(r"C:\Windows"), PathBuf::from);
        let inside = root
            .join("System32")
            .join("DriverStore")
            .join("FileRepository")
            .join("nvmdi.inf_amd64_x")
            .join("_nvngx.dll");
        assert!(in_driver_store(&inside));
        assert!(!in_driver_store(Path::new(r"C:\Users\x\_nvngx.dll")));
    }
}
