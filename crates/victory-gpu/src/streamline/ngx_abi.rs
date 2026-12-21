//! The NGX ABI DLSS Frame Generation is driven through on Vulkan
//! (`_nvngx.dll`, the driver's NGX core, and `nvngx_dlssg.dll`, the model
//! it loads): written by hand from the DLSS SDK 310.9.16 headers' layouts
//! and the DLSS-FG programming guide (310.7.0); no NVIDIA header is in this
//! repository (they are `LicenseRef-NvidiaProprietary`).
//!
//! - Struct sizes and offsets: g++ on x86_64 (the same as MSVC x64 here:
//!   only pointers, `u32`, `f32` and one-byte `bool`), checked by the layout
//!   tests below.
//! - `NVSDK_NGX_Parameter` is a C++ abstract class: its MSVC vtable order
//!   (overloads of one name in *reverse* declaration order, grouped where the
//!   first is declared) was dumped with clang 21 `-target
//!   x86_64-pc-windows-msvc -Xclang -fdump-vtable-layouts` (t3, 2026-12-19).
//! - The driver's init export, `NVSDK_NGX_VULKAN_Init_ProjectID_Ext` (the
//!   header's `Init_with_ProjectID` is a static-library wrapper), takes its
//!   argument order from OptiScaler (GPL-3.0, `OptiScaler/inputs/
//!   NVNGX_DLSS_Vk.cpp:223-227`, master of 2026-12-18), whose NGX forwarder
//!   re-exports it.

#![allow(dead_code)]

use std::ffi::{CStr, c_char, c_void};

/// `NVSDK_NGX_Feature_FrameGeneration` (SR is 1, RR 13).
pub const FEATURE_FRAME_GENERATION: u32 = 11;
/// `NVSDK_NGX_Version_API` of the 310.x SDK.
pub const VERSION_API: u32 = 0x15;
/// `NVSDK_NGX_Result_Success`.
pub const RESULT_SUCCESS: u32 = 0x1;
/// `NVSDK_NGX_Result_Fail`: every failure has these top 12 bits.
pub const RESULT_FAIL: u32 = 0xBAD0_0000;
/// `NVSDK_NGX_ENGINE_TYPE_CUSTOM`.
pub const ENGINE_TYPE_CUSTOM: u32 = 0;
/// `NVSDK_NGX_Application_Identifier_Type_Project_Id`.
pub const APP_ID_PROJECT_ID: u32 = 1;
/// `NVSDK_NGX_RESOURCE_VK_TYPE_VK_IMAGEVIEW`.
pub const RESOURCE_VK_IMAGEVIEW: u32 = 0;
/// `NVSDK_NGX_Logging_Level`.
pub const LOG_OFF: u32 = 0;
pub const LOG_ON: u32 = 1;
pub const LOG_VERBOSE: u32 = 2;

/// An NGX result is a failure (`NVSDK_NGX_FAILED`).
pub const fn failed(r: u32) -> bool {
    r & 0xFFF0_0000 == RESULT_FAIL
}

/// A result's name, for the log (the ones the guide names; others by hex).
pub fn result_name(r: u32) -> &'static str {
    match r {
        0x1 => "Success",
        0xBAD0_0000 => "Fail",
        0xBAD0_0001 => "FeatureNotSupported",
        0xBAD0_0002 => "PlatformError",
        0xBAD0_0003 => "FeatureAlreadyExists",
        0xBAD0_0004 => "FeatureNotFound",
        0xBAD0_0005 => "InvalidParameter",
        0xBAD0_0006 => "ScratchBufferTooSmall",
        0xBAD0_0007 => "NotInitialized",
        0xBAD0_0008 => "UnsupportedInputFormat",
        0xBAD0_0009 => "RWFlagMissing",
        0xBAD0_000A => "MissingInput",
        0xBAD0_000B => "UnableToInitializeFeature",
        0xBAD0_000C => "OutOfDate",
        0xBAD0_000D => "OutOfGPUMemory",
        0xBAD0_000E => "UnsupportedFormat",
        0xBAD0_000F => "UnableToWriteToAppDataPath",
        0xBAD0_0010 => "UnsupportedParameter",
        0xBAD0_0011 => "Denied",
        0xBAD0_0012 => "NotImplemented",
        _ if failed(r) => "Fail(other)",
        _ => "Success(other)",
    }
}

/// `NVSDK_NGX_AppLogCallback`.
pub type LogCallback = unsafe extern "C" fn(message: *const c_char, level: u32, feature: u32);

/// `NVSDK_NGX_PathListInfo` (16 bytes).
#[repr(C)]
pub struct PathListInfo {
    pub path: *const *const u16,
    pub length: u32,
}

/// `NVSDK_NGX_LoggingInfo` (16 bytes: level at 8, the bool at 12).
#[repr(C)]
pub struct LoggingInfo {
    pub callback: Option<LogCallback>,
    pub min_level: u32,
    pub disable_other_sinks: bool,
}

/// `NVSDK_NGX_FeatureCommonInfo` (40 bytes).
#[repr(C)]
pub struct FeatureCommonInfo {
    pub path_list: PathListInfo,
    pub internal: *mut c_void,
    pub logging: LoggingInfo,
}

/// `NVSDK_NGX_ProjectIdDescription` (24 bytes).
#[repr(C)]
pub struct ProjectIdDescription {
    pub project_id: *const c_char,
    pub engine_type: u32,
    pub engine_version: *const c_char,
}

/// `NVSDK_NGX_Application_Identifier` (32 bytes, the union at 8).
#[repr(C)]
pub struct ApplicationIdentifier {
    pub kind: u32,
    pub _pad: u32,
    pub project: ProjectIdDescription,
}

/// `NVSDK_NGX_FeatureDiscoveryInfo` (56 bytes).
#[repr(C)]
pub struct FeatureDiscoveryInfo {
    pub sdk_version: u32,
    pub feature_id: u32,
    pub identifier: ApplicationIdentifier,
    pub application_data_path: *const u16,
    pub feature_info: *const FeatureCommonInfo,
}

/// `NVSDK_NGX_ImageViewInfo_VK` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ImageViewInfoVk {
    pub image_view: u64,
    pub image: u64,
    /// `VkImageSubresourceRange`: aspect mask, base mip, mip count, base
    /// layer, layer count.
    pub range: [u32; 5],
    pub format: u32,
    pub width: u32,
    pub height: u32,
}

/// `NVSDK_NGX_Resource_VK` (56 bytes, align 8): the union (an image view's
/// 48 bytes, or a buffer's 16) at 0, the type at 48, `ReadWrite` at 52.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ResourceVk {
    pub view: ImageViewInfoVk,
    pub kind: u32,
    pub read_write: bool,
    pub _pad: [u8; 3],
}

impl ResourceVk {
    /// An image view of mip 0, layer 0 of `aspect`, as NGX takes it.
    pub fn image(
        view: u64,
        image: u64,
        aspect: u32,
        format: u32,
        size: [u32; 2],
        read_write: bool,
    ) -> ResourceVk {
        ResourceVk {
            view: ImageViewInfoVk {
                image_view: view,
                image,
                range: [aspect, 0, 1, 0, 1],
                format,
                width: size[0],
                height: size[1],
            },
            kind: RESOURCE_VK_IMAGEVIEW,
            read_write,
            _pad: [0; 3],
        }
    }
}

/// `NVSDK_NGX_Handle`: opaque, only ever by pointer.
#[repr(C)]
pub struct Handle {
    pub id: u32,
}

/// `NVSDK_NGX_Parameter`: a C++ object, only ever one NGX allocated.
#[repr(C)]
pub struct Parameter {
    pub vtbl: *const ParamVtbl,
}

type This = *mut Parameter;
type Name = *const c_char;

/// `NVSDK_NGX_Parameter`'s MSVC vtable (slots from the vptr; the RTTI
/// locator is at −1). x64 has one calling convention (`this` in rcx).
#[repr(C)]
pub struct ParamVtbl {
    /// 0 `Set(const char*, void*)`.
    pub set_ptr: unsafe extern "C" fn(This, Name, *mut c_void),
    /// 1 `Set(const char*, ID3D12Resource*)` (unused).
    pub set_d3d12: unsafe extern "C" fn(This, Name, *mut c_void),
    /// 2 `Set(const char*, ID3D11Resource*)` (unused).
    pub set_d3d11: unsafe extern "C" fn(This, Name, *mut c_void),
    /// 3 `Set(const char*, int)`.
    pub set_i32: unsafe extern "C" fn(This, Name, i32),
    /// 4 `Set(const char*, unsigned int)`.
    pub set_u32: unsafe extern "C" fn(This, Name, u32),
    /// 5 `Set(const char*, double)`.
    pub set_f64: unsafe extern "C" fn(This, Name, f64),
    /// 6 `Set(const char*, float)`.
    pub set_f32: unsafe extern "C" fn(This, Name, f32),
    /// 7 `Set(const char*, unsigned long long)`.
    pub set_u64: unsafe extern "C" fn(This, Name, u64),
    /// 8 `Get(const char*, void**)`.
    pub get_ptr: unsafe extern "C" fn(This, Name, *mut *mut c_void) -> u32,
    /// 9 `Get(const char*, ID3D12Resource**)` (unused).
    pub get_d3d12: unsafe extern "C" fn(This, Name, *mut *mut c_void) -> u32,
    /// 10 `Get(const char*, ID3D11Resource**)` (unused).
    pub get_d3d11: unsafe extern "C" fn(This, Name, *mut *mut c_void) -> u32,
    /// 11 `Get(const char*, int*)`.
    pub get_i32: unsafe extern "C" fn(This, Name, *mut i32) -> u32,
    /// 12 `Get(const char*, unsigned int*)`.
    pub get_u32: unsafe extern "C" fn(This, Name, *mut u32) -> u32,
    /// 13 `Get(const char*, double*)`.
    pub get_f64: unsafe extern "C" fn(This, Name, *mut f64) -> u32,
    /// 14 `Get(const char*, float*)`.
    pub get_f32: unsafe extern "C" fn(This, Name, *mut f32) -> u32,
    /// 15 `Get(const char*, unsigned long long*)`.
    pub get_u64: unsafe extern "C" fn(This, Name, *mut u64) -> u32,
    /// 16 `Reset()`.
    pub reset: unsafe extern "C" fn(This),
}

/// `NVSDK_NGX_VULKAN_Init_ProjectID_Ext` (the driver's export).
pub type InitProjectIdExt = unsafe extern "C" fn(
    project_id: *const c_char,
    engine_type: u32,
    engine_version: *const c_char,
    app_data_path: *const u16,
    instance: u64,
    pdev: u64,
    device: u64,
    gipa: *const c_void,
    gdpa: *const c_void,
    sdk_version: u32,
    feature_info: *const FeatureCommonInfo,
) -> u32;
/// `NVSDK_NGX_VULKAN_Init_Ext2` (the fallback: an application id).
pub type InitExt2 = unsafe extern "C" fn(
    app_id: u64,
    app_data_path: *const u16,
    instance: u64,
    pdev: u64,
    device: u64,
    gipa: *const c_void,
    gdpa: *const c_void,
    sdk_version: u32,
    feature_info: *const FeatureCommonInfo,
) -> u32;
/// `NVSDK_NGX_VULKAN_Shutdown1` (never called while Streamline lives: SL's
/// own NGX features share the core).
pub type Shutdown1 = unsafe extern "C" fn(device: u64) -> u32;
pub type AllocateParameters = unsafe extern "C" fn(out: *mut *mut Parameter) -> u32;
pub type GetCapabilityParameters = unsafe extern "C" fn(out: *mut *mut Parameter) -> u32;
pub type DestroyParameters = unsafe extern "C" fn(p: *mut Parameter) -> u32;
pub type CreateFeature1 = unsafe extern "C" fn(
    device: u64,
    cmd: u64,
    feature: u32,
    params: *mut Parameter,
    out: *mut *mut Handle,
) -> u32;
pub type EvaluateFeature = unsafe extern "C" fn(
    cmd: u64,
    handle: *const Handle,
    params: *const Parameter,
    progress: *const c_void,
) -> u32;
pub type ReleaseFeature = unsafe extern "C" fn(handle: *mut Handle) -> u32;
/// `VkExtensionProperties` as NGX hands its list (256 + 4 bytes).
#[repr(C)]
pub struct ExtensionProperties {
    pub name: [c_char; 256],
    pub spec_version: u32,
}
pub type GetFeatureDeviceExtensionRequirements = unsafe extern "C" fn(
    instance: u64,
    pdev: u64,
    info: *const FeatureDiscoveryInfo,
    count: *mut u32,
    props: *mut *mut ExtensionProperties,
) -> u32;

/// The parameter keys (the headers' `#define` strings).
pub mod key {
    use std::ffi::CStr;
    pub const CREATION_NODE_MASK: &CStr = c"CreationNodeMask";
    pub const VISIBILITY_NODE_MASK: &CStr = c"VisibilityNodeMask";
    pub const WIDTH: &CStr = c"Width";
    pub const HEIGHT: &CStr = c"Height";
    pub const BACKBUFFER_FORMAT: &CStr = c"DLSSG.BackbufferFormat";
    pub const INTERNAL_WIDTH: &CStr = c"DLSSG.InternalWidth";
    pub const INTERNAL_HEIGHT: &CStr = c"DLSSG.InternalHeight";
    pub const DYNAMIC_RESOLUTION: &CStr = c"DLSSG.DynamicResolution";

    pub const FG_AVAILABLE: &CStr = c"FrameGeneration.Available";
    pub const FG_INIT_RESULT: &CStr = c"FrameGeneration.FeatureInitResult";
    pub const FG_NEEDS_DRIVER: &CStr = c"FrameGeneration.NeedsUpdatedDriver";
    pub const FG_MIN_DRIVER_MAJOR: &CStr = c"FrameGeneration.MinDriverVersionMajor";
    pub const FG_MIN_DRIVER_MINOR: &CStr = c"FrameGeneration.MinDriverVersionMinor";
    pub const MULTI_FRAME_COUNT_MAX: &CStr = c"DLSSG.MultiFrameCountMax";

    pub const BACKBUFFER: &CStr = c"DLSSG.Backbuffer";
    pub const DEPTH: &CStr = c"DLSSG.Depth";
    pub const MVECS: &CStr = c"DLSSG.MVecs";
    pub const HUDLESS: &CStr = c"DLSSG.HUDLess";
    pub const UI: &CStr = c"DLSSG.UI";
    pub const UI_ALPHA: &CStr = c"DLSSG.UIAlpha";
    pub const DISTORTION_FIELD: &CStr = c"DLSSG.BidirectionalDistortionField";
    pub const OUTPUT_INTERPOLATED: &CStr = c"DLSSG.OutputInterpolated";
    pub const OUTPUT_REAL: &CStr = c"DLSSG.OutputReal";
    pub const OUTPUT_DISABLE_INTERPOLATION: &CStr = c"DLSSG.OutputDisableInterpolation";
    pub const MULTI_FRAME_COUNT: &CStr = c"DLSSG.MultiFrameCount";
    pub const MULTI_FRAME_INDEX: &CStr = c"DLSSG.MultiFrameIndex";
    pub const VIEW_TO_CLIP: &CStr = c"DLSSG.CameraViewToClip";
    pub const CLIP_TO_VIEW: &CStr = c"DLSSG.ClipToCameraView";
    pub const CLIP_TO_LENS_CLIP: &CStr = c"DLSSG.ClipToLensClip";
    pub const CLIP_TO_PREV_CLIP: &CStr = c"DLSSG.ClipToPrevClip";
    pub const PREV_CLIP_TO_CLIP: &CStr = c"DLSSG.PrevClipToClip";
    pub const JITTER_X: &CStr = c"DLSSG.JitterOffsetX";
    pub const JITTER_Y: &CStr = c"DLSSG.JitterOffsetY";
    pub const MVEC_SCALE_X: &CStr = c"DLSSG.MvecScaleX";
    pub const MVEC_SCALE_Y: &CStr = c"DLSSG.MvecScaleY";
    pub const PINHOLE_X: &CStr = c"DLSSG.CameraPinholeOffsetX";
    pub const PINHOLE_Y: &CStr = c"DLSSG.CameraPinholeOffsetY";
    pub const POS: [&CStr; 3] = [
        c"DLSSG.CameraPosX",
        c"DLSSG.CameraPosY",
        c"DLSSG.CameraPosZ",
    ];
    pub const UP: [&CStr; 3] = [c"DLSSG.CameraUpX", c"DLSSG.CameraUpY", c"DLSSG.CameraUpZ"];
    pub const RIGHT: [&CStr; 3] = [
        c"DLSSG.CameraRightX",
        c"DLSSG.CameraRightY",
        c"DLSSG.CameraRightZ",
    ];
    pub const FWD: [&CStr; 3] = [
        c"DLSSG.CameraFwdX",
        c"DLSSG.CameraFwdY",
        c"DLSSG.CameraFwdZ",
    ];
    pub const NEAR: &CStr = c"DLSSG.CameraNear";
    pub const FAR: &CStr = c"DLSSG.CameraFar";
    pub const FOV: &CStr = c"DLSSG.CameraFOV";
    pub const ASPECT: &CStr = c"DLSSG.CameraAspectRatio";
    pub const COLOR_HDR: &CStr = c"DLSSG.ColorBuffersHDR";
    pub const DEPTH_INVERTED: &CStr = c"DLSSG.DepthInverted";
    pub const CAMERA_MOTION_INCLUDED: &CStr = c"DLSSG.CameraMotionIncluded";
    pub const RESET: &CStr = c"DLSSG.Reset";
    pub const NOT_RENDERING_GAME_FRAMES: &CStr = c"DLSSG.NotRenderingGameFrames";
    pub const ORTHO: &CStr = c"DLSSG.OrthoProjection";
    pub const MVEC_DILATED: &CStr = c"DLSSG.MvecDilated";
    pub const MENU_DETECTION: &CStr = c"DLSSG.MenuDetectionEnabled";
    pub const AUTOMODE_OVERRIDE_RESET: &CStr = c"DLSSG.AutomodeOverrideReset";
    pub const MIN_DEPTH_SEPARATION: &CStr = c"DLSSG.MinRelativeLinearDepthObjectSeparation";
    pub const FRAME_ID: &CStr = c"DLSSG.BackbufferFrameID";
    pub const ENABLE_INTERP: &CStr = c"DLSSG.EnableInterp";
    pub const IS_RECORDING: &CStr = c"DLSSG.IsRecording";
}

/// A parameter map NGX allocated: the calls through its vtable.
#[derive(Clone, Copy, Debug)]
pub struct Params(pub *mut Parameter);

// SAFETY: a map is only ever used under `streamline::calls()`.
unsafe impl Send for Params {}
unsafe impl Sync for Params {}

impl Params {
    fn vt(&self) -> &ParamVtbl {
        // SAFETY: a live map NGX allocated, whose first word is its vtable.
        unsafe { &*(*self.0).vtbl }
    }
    pub fn set_u32(&self, k: &CStr, v: u32) {
        // SAFETY: a live map and a NUL-terminated key.
        unsafe { (self.vt().set_u32)(self.0, k.as_ptr(), v) }
    }
    pub fn set_i32(&self, k: &CStr, v: i32) {
        // SAFETY: as above.
        unsafe { (self.vt().set_i32)(self.0, k.as_ptr(), v) }
    }
    pub fn set_f32(&self, k: &CStr, v: f32) {
        // SAFETY: as above.
        unsafe { (self.vt().set_f32)(self.0, k.as_ptr(), v) }
    }
    pub fn set_u64(&self, k: &CStr, v: u64) {
        // SAFETY: as above.
        unsafe { (self.vt().set_u64)(self.0, k.as_ptr(), v) }
    }
    /// A pointer NGX reads at the next call that takes the map: it must
    /// live until then.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn set_ptr(&self, k: &CStr, v: *mut c_void) {
        // SAFETY: as above.
        unsafe { (self.vt().set_ptr)(self.0, k.as_ptr(), v) }
    }
    pub fn get_u32(&self, k: &CStr) -> Option<u32> {
        let mut v = 0u32;
        // SAFETY: as above, an out pointer.
        let r = unsafe { (self.vt().get_u32)(self.0, k.as_ptr(), &mut v) };
        (!failed(r)).then_some(v)
    }
    pub fn get_i32(&self, k: &CStr) -> Option<i32> {
        let mut v = 0i32;
        // SAFETY: as above.
        let r = unsafe { (self.vt().get_i32)(self.0, k.as_ptr(), &mut v) };
        (!failed(r)).then_some(v)
    }
    pub fn get_f32(&self, k: &CStr) -> Option<f32> {
        let mut v = 0f32;
        // SAFETY: as above.
        let r = unsafe { (self.vt().get_f32)(self.0, k.as_ptr(), &mut v) };
        (!failed(r)).then_some(v)
    }
    pub fn get_u64(&self, k: &CStr) -> Option<u64> {
        let mut v = 0u64;
        // SAFETY: as above.
        let r = unsafe { (self.vt().get_u64)(self.0, k.as_ptr(), &mut v) };
        (!failed(r)).then_some(v)
    }
    pub fn get_ptr(&self, k: &CStr) -> Option<*mut c_void> {
        let mut v = std::ptr::null_mut();
        // SAFETY: as above.
        let r = unsafe { (self.vt().get_ptr)(self.0, k.as_ptr(), &mut v) };
        (!failed(r)).then_some(v)
    }
}

#[cfg(test)]
mod tests {
    use std::mem::{align_of, offset_of, size_of};

    use super::*;

    #[test]
    fn ngx_struct_layouts_match_the_sdk() {
        assert_eq!(size_of::<PathListInfo>(), 16);
        assert_eq!(size_of::<LoggingInfo>(), 16);
        assert_eq!(offset_of!(LoggingInfo, min_level), 8);
        assert_eq!(offset_of!(LoggingInfo, disable_other_sinks), 12);
        assert_eq!(size_of::<FeatureCommonInfo>(), 40);
        assert_eq!(offset_of!(FeatureCommonInfo, internal), 16);
        assert_eq!(offset_of!(FeatureCommonInfo, logging), 24);
        assert_eq!(size_of::<ProjectIdDescription>(), 24);
        assert_eq!(offset_of!(ProjectIdDescription, engine_type), 8);
        assert_eq!(offset_of!(ProjectIdDescription, engine_version), 16);
        assert_eq!(size_of::<ApplicationIdentifier>(), 32);
        assert_eq!(offset_of!(ApplicationIdentifier, project), 8);
        assert_eq!(size_of::<FeatureDiscoveryInfo>(), 56);
        assert_eq!(offset_of!(FeatureDiscoveryInfo, feature_id), 4);
        assert_eq!(offset_of!(FeatureDiscoveryInfo, identifier), 8);
        assert_eq!(offset_of!(FeatureDiscoveryInfo, application_data_path), 40);
        assert_eq!(offset_of!(FeatureDiscoveryInfo, feature_info), 48);
        assert_eq!(size_of::<ImageViewInfoVk>(), 48);
        assert_eq!(offset_of!(ImageViewInfoVk, range), 16);
        assert_eq!(offset_of!(ImageViewInfoVk, format), 36);
        assert_eq!(offset_of!(ImageViewInfoVk, width), 40);
        assert_eq!(offset_of!(ImageViewInfoVk, height), 44);
        assert_eq!(size_of::<ResourceVk>(), 56);
        assert_eq!(align_of::<ResourceVk>(), 8);
        assert_eq!(offset_of!(ResourceVk, kind), 48);
        assert_eq!(offset_of!(ResourceVk, read_write), 52);
        assert_eq!(size_of::<ExtensionProperties>(), 260);
    }

    #[test]
    fn ngx_param_vtable_has_seventeen_slots_in_msvc_order() {
        assert_eq!(size_of::<ParamVtbl>(), 17 * 8);
        assert_eq!(offset_of!(ParamVtbl, set_ptr), 0);
        assert_eq!(offset_of!(ParamVtbl, set_i32), 3 * 8);
        assert_eq!(offset_of!(ParamVtbl, set_u32), 4 * 8);
        assert_eq!(offset_of!(ParamVtbl, set_f32), 6 * 8);
        assert_eq!(offset_of!(ParamVtbl, set_u64), 7 * 8);
        assert_eq!(offset_of!(ParamVtbl, get_ptr), 8 * 8);
        assert_eq!(offset_of!(ParamVtbl, get_u32), 12 * 8);
        assert_eq!(offset_of!(ParamVtbl, get_f32), 14 * 8);
        assert_eq!(offset_of!(ParamVtbl, get_u64), 15 * 8);
        assert_eq!(offset_of!(ParamVtbl, reset), 16 * 8);
    }

    #[test]
    fn ngx_failure_is_the_top_twelve_bits() {
        assert!(!failed(RESULT_SUCCESS));
        assert!(failed(0xBAD0_000A));
        assert!(!failed(0x0000_0002));
        assert_eq!(result_name(0xBAD0_000A), "MissingInput");
    }

    /// A map of our own, through the same vtable: the wrapper's calls land
    /// on the slots it names (the card test checks NGX's own map).
    #[test]
    fn ngx_params_wrapper_calls_the_named_slots() {
        use std::cell::RefCell;
        thread_local! {
            static LOG: RefCell<Vec<(&'static str, u64)>> = const { RefCell::new(Vec::new()) };
        }
        unsafe extern "C" fn sp(_: This, _: Name, v: *mut c_void) {
            LOG.with(|l| l.borrow_mut().push(("ptr", v as u64)));
        }
        unsafe extern "C" fn sx(_: This, _: Name, _: *mut c_void) {
            LOG.with(|l| l.borrow_mut().push(("bad", 0)));
        }
        unsafe extern "C" fn si(_: This, _: Name, v: i32) {
            LOG.with(|l| l.borrow_mut().push(("i32", v as u64)));
        }
        unsafe extern "C" fn su(_: This, _: Name, v: u32) {
            LOG.with(|l| l.borrow_mut().push(("u32", u64::from(v))));
        }
        unsafe extern "C" fn sd(_: This, _: Name, _: f64) {
            LOG.with(|l| l.borrow_mut().push(("f64", 0)));
        }
        unsafe extern "C" fn sf(_: This, _: Name, v: f32) {
            LOG.with(|l| l.borrow_mut().push(("f32", u64::from(v.to_bits()))));
        }
        unsafe extern "C" fn sq(_: This, _: Name, v: u64) {
            LOG.with(|l| l.borrow_mut().push(("u64", v)));
        }
        unsafe extern "C" fn gp(_: This, _: Name, _: *mut *mut c_void) -> u32 {
            RESULT_FAIL
        }
        unsafe extern "C" fn gi(_: This, _: Name, _: *mut i32) -> u32 {
            RESULT_FAIL
        }
        unsafe extern "C" fn gu(_: This, _: Name, v: *mut u32) -> u32 {
            // SAFETY: the wrapper's out pointer.
            unsafe { *v = 3 };
            RESULT_SUCCESS
        }
        unsafe extern "C" fn gd(_: This, _: Name, _: *mut f64) -> u32 {
            RESULT_FAIL
        }
        unsafe extern "C" fn gf(_: This, _: Name, _: *mut f32) -> u32 {
            RESULT_FAIL
        }
        unsafe extern "C" fn gq(_: This, _: Name, _: *mut u64) -> u32 {
            RESULT_FAIL
        }
        unsafe extern "C" fn rs(_: This) {}
        let vt = ParamVtbl {
            set_ptr: sp,
            set_d3d12: sx,
            set_d3d11: sx,
            set_i32: si,
            set_u32: su,
            set_f64: sd,
            set_f32: sf,
            set_u64: sq,
            get_ptr: gp,
            get_d3d12: gp,
            get_d3d11: gp,
            get_i32: gi,
            get_u32: gu,
            get_f64: gd,
            get_f32: gf,
            get_u64: gq,
            reset: rs,
        };
        let mut obj = Parameter { vtbl: &vt };
        let p = Params(&mut obj);
        p.set_u32(c"a", 7);
        p.set_i32(c"b", 5);
        p.set_f32(c"c", 0.25);
        p.set_u64(c"d", u64::MAX - 1);
        p.set_ptr(c"e", 0x1234 as *mut c_void);
        assert_eq!(p.get_u32(c"f"), Some(3));
        assert_eq!(p.get_f32(c"g"), None);
        let got = LOG.with(|l| l.borrow().clone());
        assert_eq!(
            got,
            vec![
                ("u32", 7),
                ("i32", 5),
                ("f32", u64::from(0.25f32.to_bits())),
                ("u64", u64::MAX - 1),
                ("ptr", 0x1234),
            ]
        );
    }
}
