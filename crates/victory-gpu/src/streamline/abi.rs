//! The part of NVIDIA Streamline's C ABI this crate calls (SDK 2.14.16, the
//! `sl*.h` headers of the SDK's `include` folder), written down by hand:
//! structures that begin with a chained header (next, type id, version), the
//! feature, buffer types and options used here, the Vulkan hand-over
//! (`sl_helpers_vk.h`'s `VulkanInfo`) and the signatures of the exported and
//! per-feature functions. No NVIDIA header or binary is part of this
//! repository; the library is loaded at run time (`super::load`).
//!
//! Ported from SandBar's D3D12 integration (`sandbar/main`
//! `crates/victory-gpu/src/streamline/abi.rs`, GPL-3.0), with the Vulkan
//! structures added. Every size and offset in the tests below was read from
//! the v2.14.16 headers compiled with g++ on x86-64 (2026-12-12; the
//! structures hold only pointers, 32/64-bit integers, floats and bytes, laid
//! out alike by MSVC): `BaseStructure` 32, `Preferences` 144, `Resource` 112,
//! `ResourceTag` 64, `Constants` 456, `FeatureRequirements` 184,
//! `DLSSOptions` 88, `DLSSOptimalSettings` 64, `VulkanInfo` 96.
#![allow(dead_code)]

use std::ffi::{c_char, c_void};

/// A structure type id (a GUID).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StructType {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

const fn guid(data1: u32, data2: u16, data3: u16, data4: [u8; 8]) -> StructType {
    StructType {
        data1,
        data2,
        data3,
        data4,
    }
}

/// The header every chained structure starts with.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaseStructure {
    pub next: *mut BaseStructure,
    pub kind: StructType,
    pub version: usize,
}

impl BaseStructure {
    pub const fn new(kind: StructType, version: usize) -> Self {
        BaseStructure {
            next: std::ptr::null_mut(),
            kind,
            version,
        }
    }
}

pub const PREFERENCES: StructType = guid(
    0x1ca1_0965,
    0xbf8e,
    0x432b,
    [0x8d, 0xa1, 0x67, 0x16, 0xd8, 0x79, 0xfb, 0x14],
);
pub const RESOURCE: StructType = guid(
    0x3a9d_70cf,
    0x2418,
    0x4b72,
    [0x83, 0x91, 0x13, 0xf8, 0x72, 0x1c, 0x72, 0x61],
);
pub const RESOURCE_TAG: StructType = guid(
    0x4c6a_5aad,
    0xb445,
    0x496c,
    [0x87, 0xff, 0x1a, 0xf3, 0x84, 0x5b, 0xe6, 0x53],
);
pub const CONSTANTS: StructType = guid(
    0xdcd3_5ad7,
    0x4e4a,
    0x4bad,
    [0xa9, 0x0c, 0xe0, 0xc4, 0x9e, 0xb2, 0x3a, 0xfe],
);
pub const VIEWPORT_HANDLE: StructType = guid(
    0x171b_6435,
    0x9b3c,
    0x4fc8,
    [0x99, 0x94, 0xfb, 0xe5, 0x25, 0x69, 0xaa, 0xa4],
);
pub const FEATURE_VERSION: StructType = guid(
    0x6d5b_51f0,
    0x076b,
    0x486d,
    [0x99, 0x95, 0x5a, 0x56, 0x10, 0x43, 0xf5, 0xc1],
);
pub const ADAPTER_INFO: StructType = guid(
    0x0677_315f,
    0xa746,
    0x4492,
    [0x9f, 0x42, 0xcb, 0x61, 0x42, 0xc9, 0xc3, 0xd4],
);
pub const FEATURE_REQUIREMENTS: StructType = guid(
    0x6671_4097,
    0xac6d,
    0x4bc6,
    [0x89, 0x15, 0x1e, 0x0f, 0x55, 0xa6, 0xb6, 0x1f],
);
pub const DLSS_OPTIONS: StructType = guid(
    0x6ac8_26e4,
    0x4c61,
    0x4101,
    [0xa9, 0x2d, 0x63, 0x8d, 0x42, 0x10, 0x57, 0xb8],
);
pub const DLSS_OPTIMAL_SETTINGS: StructType = guid(
    0xef1d_0957,
    0xfd58,
    0x4df7,
    [0xb5, 0x04, 0x8b, 0x69, 0xd8, 0xaa, 0x6b, 0x76],
);
/// `sl::VulkanInfo` (`sl_helpers_vk.h`), {0EED6FD5-82CD-43A9-BDB5-47A5BA2F45D6}.
pub const VULKAN_INFO: StructType = guid(
    0x0eed_6fd5,
    0x82cd,
    0x43a9,
    [0xbd, 0xb5, 0x47, 0xa5, 0xba, 0x2f, 0x45, 0xd6],
);

/// `sl::kSDKVersion` of the headers mirrored here (2.14.16).
pub const SDK_VERSION: u64 = (2 << 48) | (14 << 32) | (16 << 16) | 0xfedc;

// Features (`sl::Feature`).
pub const FEATURE_DLSS: u32 = 0;

// Buffer types (`sl::BufferType`).
pub const BUFFER_DEPTH: u32 = 0;
pub const BUFFER_MOTION_VECTORS: u32 = 1;
pub const BUFFER_SCALING_INPUT_COLOR: u32 = 3;
pub const BUFFER_SCALING_OUTPUT_COLOR: u32 = 4;
pub const BUFFER_EXPOSURE: u32 = 13;
pub const BUFFER_BIAS_CURRENT_COLOR_HINT: u32 = 29;
pub const BUFFER_REACTIVE_MASK_HINT: u32 = 36;

// `sl::ResourceType` (a char).
pub const RESOURCE_TEX2D: u8 = 0;

// `sl::ResourceLifecycle`.
pub const ONLY_VALID_NOW: u32 = 0;
pub const VALID_UNTIL_PRESENT: u32 = 1;
pub const VALID_UNTIL_EVALUATE: u32 = 2;

// `sl::Boolean` (a char).
pub const FALSE: u8 = 0;
pub const TRUE: u8 = 1;
pub const INVALID: u8 = 2;

pub const fn boolean(value: bool) -> u8 {
    if value { TRUE } else { FALSE }
}

// `sl::PreferenceFlags`.
pub const DISABLE_CL_STATE_TRACKING: u64 = 1 << 0;
pub const DISABLE_DEBUG_TEXT: u64 = 1 << 1;
pub const USE_MANUAL_HOOKING: u64 = 1 << 2;
pub const ALLOW_OTA: u64 = 1 << 3;
pub const LOAD_DOWNLOADED_PLUGINS: u64 = 1 << 6;

// `sl::LogLevel`, `sl::LogType`.
pub const LOG_DEFAULT: u32 = 1;
pub const LOG_VERBOSE: u32 = 2;
pub const LOG_INFO: u32 = 0;
pub const LOG_WARN: u32 = 1;
pub const LOG_ERROR: u32 = 2;

// `sl::RenderAPI` (`sl_device_wrappers.h`), `sl::EngineType`.
pub const RENDER_API_D3D11: u32 = 0;
pub const RENDER_API_D3D12: u32 = 1;
pub const RENDER_API_VULKAN: u32 = 2;
pub const ENGINE_CUSTOM: u32 = 0;

// `sl::DLSSMode`.
pub const DLSS_OFF: u32 = 0;
pub const DLSS_MAX_PERFORMANCE: u32 = 1;
pub const DLSS_BALANCED: u32 = 2;
pub const DLSS_MAX_QUALITY: u32 = 3;
pub const DLSS_ULTRA_PERFORMANCE: u32 = 4;
pub const DLSS_ULTRA_QUALITY: u32 = 5;
pub const DLSS_DLAA: u32 = 6;

/// `sl::Preferences` (version 1).
#[repr(C)]
pub struct Preferences {
    pub base: BaseStructure,
    pub show_console: bool,
    pub log_level: u32,
    pub paths_to_plugins: *const *const u16,
    pub num_paths_to_plugins: u32,
    pub path_to_logs_and_data: *const u16,
    pub allocate_callback: *const c_void,
    pub release_callback: *const c_void,
    pub log_message_callback: Option<LogCallback>,
    pub flags: u64,
    pub features_to_load: *const u32,
    pub num_features_to_load: u32,
    pub application_id: u32,
    pub engine: u32,
    pub engine_version: *const c_char,
    pub project_id: *const c_char,
    pub render_api: u32,
}

pub type LogCallback = unsafe extern "C" fn(kind: u32, message: *const c_char);

/// `sl::Resource` (version 1). For Vulkan the image, its memory, a view of
/// it, its layout (`state`) and its description are all needed: Vulkan has
/// no way to ask an image for its description.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Resource {
    pub base: BaseStructure,
    pub kind: u8,
    /// `VkImage`.
    pub native: *mut c_void,
    /// `VkDeviceMemory`.
    pub memory: *mut c_void,
    /// `VkImageView`.
    pub view: *mut c_void,
    /// `VkImageLayout`.
    pub state: u32,
    pub width: u32,
    pub height: u32,
    /// `VkFormat`.
    pub native_format: u32,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub gpu_virtual_address: u64,
    /// `VkImageCreateFlags`.
    pub flags: u32,
    /// `VkImageUsageFlags`.
    pub usage: u32,
    pub internal_flags: u16,
    pub reserved: u16,
}

impl Resource {
    /// A 2D Vulkan image as Streamline's manual hooking wants it described.
    #[allow(clippy::too_many_arguments)]
    pub fn vk_image(
        image: u64,
        memory: u64,
        view: u64,
        layout: u32,
        size: [u32; 2],
        format: u32,
        mips: u32,
        layers: u32,
        flags: u32,
        usage: u32,
    ) -> Self {
        Resource {
            base: BaseStructure::new(RESOURCE, 1),
            kind: RESOURCE_TEX2D,
            native: image as usize as *mut c_void,
            memory: memory as usize as *mut c_void,
            view: view as usize as *mut c_void,
            state: layout,
            width: size[0],
            height: size[1],
            native_format: format,
            mip_levels: mips,
            array_layers: layers,
            gpu_virtual_address: 0,
            flags,
            usage,
            internal_flags: 0,
            reserved: 0,
        }
    }
}

/// `sl::Extent`: the area of a resource that counts (all of it if empty).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Extent {
    pub top: u32,
    pub left: u32,
    pub width: u32,
    pub height: u32,
}

impl Extent {
    /// The top left `size` of a resource.
    pub const fn sized(size: [u32; 2]) -> Self {
        Extent {
            top: 0,
            left: 0,
            width: size[0],
            height: size[1],
        }
    }
}

/// `sl::ResourceTag` (version 1).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ResourceTag {
    pub base: BaseStructure,
    pub resource: *mut Resource,
    pub kind: u32,
    pub lifecycle: u32,
    pub extent: Extent,
}

impl ResourceTag {
    pub fn new(resource: *mut Resource, kind: u32, lifecycle: u32, extent: Extent) -> Self {
        ResourceTag {
            base: BaseStructure::new(RESOURCE_TAG, 1),
            resource,
            kind,
            lifecycle,
            extent,
        }
    }
}

/// `sl::float4x4`: four rows.
pub type Float4x4 = [[f32; 4]; 4];

/// `sl::Constants` (version 2): per frame and viewport.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Constants {
    pub base: BaseStructure,
    pub camera_view_to_clip: Float4x4,
    pub clip_to_camera_view: Float4x4,
    pub clip_to_lens_clip: Float4x4,
    pub clip_to_prev_clip: Float4x4,
    pub prev_clip_to_clip: Float4x4,
    pub jitter_offset: [f32; 2],
    pub mvec_scale: [f32; 2],
    pub camera_pinhole_offset: [f32; 2],
    pub camera_pos: [f32; 3],
    pub camera_up: [f32; 3],
    pub camera_right: [f32; 3],
    pub camera_fwd: [f32; 3],
    pub camera_near: f32,
    pub camera_far: f32,
    pub camera_fov: f32,
    pub camera_aspect_ratio: f32,
    pub motion_vectors_invalid_value: f32,
    pub depth_inverted: u8,
    pub camera_motion_included: u8,
    pub motion_vectors_3d: u8,
    pub reset: u8,
    pub orthographic_projection: u8,
    pub motion_vectors_dilated: u8,
    pub motion_vectors_jittered: u8,
    pub min_relative_linear_depth_object_separation: f32,
}

/// `sl::ViewportHandle`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ViewportHandle {
    pub base: BaseStructure,
    pub value: u32,
}

impl ViewportHandle {
    pub const fn new(value: u32) -> Self {
        ViewportHandle {
            base: BaseStructure::new(VIEWPORT_HANDLE, 1),
            value,
        }
    }
}

/// `sl::Version`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Version {
    pub major: u32,
    pub minor: u32,
    pub build: u32,
}

impl std::fmt::Display for Version {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.build)
    }
}

/// `sl::FeatureVersion`.
#[repr(C)]
pub struct FeatureVersion {
    pub base: BaseStructure,
    pub version_sl: Version,
    pub version_ngx: Version,
}

/// `sl::AdapterInfo`.
#[repr(C)]
pub struct AdapterInfo {
    pub base: BaseStructure,
    pub device_luid: *const u8,
    pub device_luid_size: u32,
    pub vk_physical_device: *mut c_void,
}

/// `sl::FeatureRequirements` (version 2).
#[repr(C)]
pub struct FeatureRequirements {
    pub base: BaseStructure,
    pub flags: u32,
    pub max_num_cpu_threads: u32,
    pub max_num_viewports: u32,
    pub num_required_tags: u32,
    pub required_tags: *const u32,
    pub os_version_detected: Version,
    pub os_version_required: Version,
    pub driver_version_detected: Version,
    pub driver_version_required: Version,
    pub vk_num_compute_queues_required: u32,
    pub vk_num_graphics_queues_required: u32,
    pub vk_num_device_extensions: u32,
    pub vk_device_extensions: *const *const c_char,
    pub vk_num_instance_extensions: u32,
    pub vk_instance_extensions: *const *const c_char,
    pub vk_num_features12: u32,
    pub vk_features12: *const *const c_char,
    pub vk_num_features13: u32,
    pub vk_features13: *const *const c_char,
    pub vk_num_optical_flow_queues_required: u32,
}

impl FeatureRequirements {
    /// An empty structure to fill.
    pub fn empty() -> Self {
        // SAFETY: plain data; pointers null, counts zero.
        let mut r: FeatureRequirements = unsafe { std::mem::zeroed() };
        r.base = BaseStructure::new(FEATURE_REQUIREMENTS, 2);
        r
    }
}

/// `sl::FeatureRequirementFlags`.
pub const REQUIRES_D3D11: u32 = 1 << 0;
pub const REQUIRES_D3D12: u32 = 1 << 1;
pub const SUPPORTS_VULKAN: u32 = 1 << 2;
pub const REQUIRES_VSYNC_OFF: u32 = 1 << 3;
pub const REQUIRES_HARDWARE_SCHEDULING: u32 = 1 << 4;

/// `sl::DLSSOptions` (version 3).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DlssOptions {
    pub base: BaseStructure,
    pub mode: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub sharpness: f32,
    pub pre_exposure: f32,
    pub exposure_scale: f32,
    pub color_buffers_hdr: u8,
    pub indicator_invert_axis_x: u8,
    pub indicator_invert_axis_y: u8,
    pub dlaa_preset: u32,
    pub quality_preset: u32,
    pub balanced_preset: u32,
    pub performance_preset: u32,
    pub ultra_performance_preset: u32,
    pub ultra_quality_preset: u32,
    pub use_auto_exposure: u8,
    pub alpha_upscaling_enabled: u8,
}

impl DlssOptions {
    /// The header's defaults, with `mode` for an output of `output`.
    pub fn new(mode: u32, output: [u32; 2], preset: u32) -> Self {
        DlssOptions {
            base: BaseStructure::new(DLSS_OPTIONS, 3),
            mode,
            output_width: output[0],
            output_height: output[1],
            sharpness: 0.0,
            pre_exposure: 1.0,
            exposure_scale: 1.0,
            color_buffers_hdr: TRUE,
            indicator_invert_axis_x: FALSE,
            indicator_invert_axis_y: FALSE,
            dlaa_preset: preset,
            quality_preset: preset,
            balanced_preset: preset,
            performance_preset: preset,
            ultra_performance_preset: preset,
            ultra_quality_preset: preset,
            use_auto_exposure: FALSE,
            alpha_upscaling_enabled: FALSE,
        }
    }
}

/// `sl::DLSSOptimalSettings`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DlssOptimalSettings {
    pub base: BaseStructure,
    pub optimal_render_width: u32,
    pub optimal_render_height: u32,
    pub optimal_sharpness: f32,
    pub render_width_min: u32,
    pub render_height_min: u32,
    pub render_width_max: u32,
    pub render_height_max: u32,
}

impl Default for DlssOptimalSettings {
    fn default() -> Self {
        DlssOptimalSettings {
            base: BaseStructure::new(DLSS_OPTIMAL_SETTINGS, 1),
            optimal_render_width: 0,
            optimal_render_height: 0,
            optimal_sharpness: 0.0,
            render_width_min: 0,
            render_height_min: 0,
            render_width_max: 0,
            render_height_max: 0,
        }
    }
}

/// `sl::VulkanInfo` (version 3, `sl_helpers_vk.h`): the instance, device and
/// queues of a host that makes them itself (manual hooking, no
/// `vkCreateInstance`/`vkCreateDevice` proxies).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VulkanInfo {
    pub base: BaseStructure,
    pub device: *mut c_void,
    pub instance: *mut c_void,
    pub physical_device: *mut c_void,
    pub compute_queue_index: u32,
    pub compute_queue_family: u32,
    pub graphics_queue_index: u32,
    pub graphics_queue_family: u32,
    pub optical_flow_queue_index: u32,
    pub optical_flow_queue_family: u32,
    pub use_native_optical_flow_mode: bool,
    pub compute_queue_create_flags: u32,
    pub graphics_queue_create_flags: u32,
    pub optical_flow_queue_create_flags: u32,
}

impl VulkanInfo {
    pub fn new(device: u64, instance: u64, physical_device: u64) -> Self {
        VulkanInfo {
            base: BaseStructure::new(VULKAN_INFO, 3),
            device: device as usize as *mut c_void,
            instance: instance as usize as *mut c_void,
            physical_device: physical_device as usize as *mut c_void,
            compute_queue_index: 0,
            compute_queue_family: 0,
            graphics_queue_index: 0,
            graphics_queue_family: 0,
            optical_flow_queue_index: 0,
            optical_flow_queue_family: 0,
            use_native_optical_flow_mode: false,
            compute_queue_create_flags: 0,
            graphics_queue_create_flags: 0,
            optical_flow_queue_create_flags: 0,
        }
    }
}

/// An opaque `sl::FrameToken` (a structure with a virtual table).
pub type FrameToken = c_void;

// The exported functions (`sl_core_api.h`, `sl_helpers_vk.h`): C++
// references are pointers; `sl::Result` is an `int`.
pub type SlInit = unsafe extern "C" fn(*const Preferences, u64) -> i32;
pub type SlShutdown = unsafe extern "C" fn() -> i32;
pub type SlIsFeatureSupported = unsafe extern "C" fn(u32, *const AdapterInfo) -> i32;
pub type SlEvaluateFeature = unsafe extern "C" fn(
    u32,
    *const FrameToken,
    *const *const BaseStructure,
    u32,
    *mut c_void,
) -> i32;
pub type SlFreeResources = unsafe extern "C" fn(u32, *const ViewportHandle) -> i32;
pub type SlSetTagForFrame = unsafe extern "C" fn(
    *const FrameToken,
    *const ViewportHandle,
    *const ResourceTag,
    u32,
    *mut c_void,
) -> i32;
pub type SlGetFeatureRequirements = unsafe extern "C" fn(u32, *mut FeatureRequirements) -> i32;
pub type SlGetFeatureVersion = unsafe extern "C" fn(u32, *mut FeatureVersion) -> i32;
pub type SlSetConstants =
    unsafe extern "C" fn(*const Constants, *const FrameToken, *const ViewportHandle) -> i32;
pub type SlGetFeatureFunction = unsafe extern "C" fn(u32, *const c_char, *mut *mut c_void) -> i32;
pub type SlGetNewFrameToken = unsafe extern "C" fn(*mut *mut FrameToken, *const u32) -> i32;
pub type SlSetVulkanInfo = unsafe extern "C" fn(*const VulkanInfo) -> i32;

// Per-feature functions (`slGetFeatureFunction`).
pub type SlDlssGetOptimalSettings =
    unsafe extern "C" fn(*const DlssOptions, *mut DlssOptimalSettings) -> i32;
pub type SlDlssSetOptions = unsafe extern "C" fn(*const ViewportHandle, *const DlssOptions) -> i32;

// `sl::Result` codes inspected explicitly (`result_name` lists all 40).
pub const RESULT_OK: i32 = 0;
pub const RESULT_DRIVER_OUT_OF_DATE: i32 = 2;
pub const RESULT_OS_OUT_OF_DATE: i32 = 3;
pub const RESULT_OS_DISABLED_HWS: i32 = 4;
pub const RESULT_NO_SUPPORTED_ADAPTER_FOUND: i32 = 6;
pub const RESULT_ADAPTER_NOT_SUPPORTED: i32 = 7;
pub const RESULT_FEATURE_NOT_SUPPORTED: i32 = 32;
pub const RESULT_WARN_OUT_OF_VRAM: i32 = 39;

/// The name of an `sl::Result`, for the log.
pub fn result_name(code: i32) -> &'static str {
    const NAMES: [&str; 40] = [
        "ok",
        "IO error",
        "driver out of date",
        "OS out of date",
        "OS hardware scheduling disabled",
        "device not created",
        "no supported adapter found",
        "adapter not supported",
        "no plugins",
        "Vulkan API",
        "DXGI API",
        "D3D API",
        "NRD API",
        "NVAPI",
        "Reflex API",
        "NGX failed",
        "JSON parsing",
        "missing proxy",
        "missing resource state",
        "invalid integration",
        "missing input parameter",
        "not initialized",
        "compute failed",
        "init not called",
        "exception handler",
        "invalid parameter",
        "missing constants",
        "duplicated constants",
        "missing or invalid API",
        "common constants missing",
        "unsupported interface",
        "feature missing",
        "feature not supported",
        "feature missing hooks",
        "feature failed to load",
        "feature wrong priority",
        "feature missing dependency",
        "feature manager invalid state",
        "invalid state",
        "warning: out of VRAM",
    ];
    usize::try_from(code)
        .ok()
        .and_then(|i| NAMES.get(i))
        .copied()
        .unwrap_or("unknown result")
}

/// The strings of a requirements' list (`count` C strings at `list`).
///
/// # Safety
/// `list` is null or holds `count` NUL-terminated strings.
pub unsafe fn strings(list: *const *const c_char, count: u32) -> Vec<String> {
    if list.is_null() {
        return Vec::new();
    }
    (0..count as usize)
        .filter_map(|i| {
            // SAFETY: the caller's promise.
            let p = unsafe { *list.add(i) };
            // SAFETY: as above.
            (!p.is_null()).then(|| {
                unsafe { std::ffi::CStr::from_ptr(p) }
                    .to_string_lossy()
                    .into_owned()
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    /// Every size and offset as the v2.14.16 headers compile (g++ on
    /// x86-64, `sl.h`, `sl_dlss.h`, `sl_helpers_vk.h`'s `VulkanInfo`).
    #[test]
    fn streamline_structures_lay_out_as_the_2_14_16_headers() {
        assert_eq!(size_of::<StructType>(), 16);
        assert_eq!(size_of::<BaseStructure>(), 32);
        assert_eq!(offset_of!(BaseStructure, kind), 8);
        assert_eq!(offset_of!(BaseStructure, version), 24);

        assert_eq!(size_of::<Preferences>(), 144);
        assert_eq!(offset_of!(Preferences, show_console), 32);
        assert_eq!(offset_of!(Preferences, log_level), 36);
        assert_eq!(offset_of!(Preferences, paths_to_plugins), 40);
        assert_eq!(offset_of!(Preferences, num_paths_to_plugins), 48);
        assert_eq!(offset_of!(Preferences, path_to_logs_and_data), 56);
        assert_eq!(offset_of!(Preferences, allocate_callback), 64);
        assert_eq!(offset_of!(Preferences, release_callback), 72);
        assert_eq!(offset_of!(Preferences, log_message_callback), 80);
        assert_eq!(offset_of!(Preferences, flags), 88);
        assert_eq!(offset_of!(Preferences, features_to_load), 96);
        assert_eq!(offset_of!(Preferences, num_features_to_load), 104);
        assert_eq!(offset_of!(Preferences, application_id), 108);
        assert_eq!(offset_of!(Preferences, engine), 112);
        assert_eq!(offset_of!(Preferences, engine_version), 120);
        assert_eq!(offset_of!(Preferences, project_id), 128);
        assert_eq!(offset_of!(Preferences, render_api), 136);

        assert_eq!(size_of::<Resource>(), 112);
        assert_eq!(offset_of!(Resource, kind), 32);
        assert_eq!(offset_of!(Resource, native), 40);
        assert_eq!(offset_of!(Resource, memory), 48);
        assert_eq!(offset_of!(Resource, view), 56);
        assert_eq!(offset_of!(Resource, state), 64);
        assert_eq!(offset_of!(Resource, width), 68);
        assert_eq!(offset_of!(Resource, height), 72);
        assert_eq!(offset_of!(Resource, native_format), 76);
        assert_eq!(offset_of!(Resource, mip_levels), 80);
        assert_eq!(offset_of!(Resource, array_layers), 84);
        assert_eq!(offset_of!(Resource, gpu_virtual_address), 88);
        assert_eq!(offset_of!(Resource, flags), 96);
        assert_eq!(offset_of!(Resource, usage), 100);
        assert_eq!(offset_of!(Resource, internal_flags), 104);
        assert_eq!(offset_of!(Resource, reserved), 106);

        assert_eq!(size_of::<Extent>(), 16);
        assert_eq!(size_of::<ResourceTag>(), 64);
        assert_eq!(offset_of!(ResourceTag, resource), 32);
        assert_eq!(offset_of!(ResourceTag, kind), 40);
        assert_eq!(offset_of!(ResourceTag, lifecycle), 44);
        assert_eq!(offset_of!(ResourceTag, extent), 48);

        assert_eq!(size_of::<Constants>(), 456);
        assert_eq!(offset_of!(Constants, camera_view_to_clip), 32);
        assert_eq!(offset_of!(Constants, clip_to_camera_view), 96);
        assert_eq!(offset_of!(Constants, clip_to_lens_clip), 160);
        assert_eq!(offset_of!(Constants, clip_to_prev_clip), 224);
        assert_eq!(offset_of!(Constants, prev_clip_to_clip), 288);
        assert_eq!(offset_of!(Constants, jitter_offset), 352);
        assert_eq!(offset_of!(Constants, mvec_scale), 360);
        assert_eq!(offset_of!(Constants, camera_pinhole_offset), 368);
        assert_eq!(offset_of!(Constants, camera_pos), 376);
        assert_eq!(offset_of!(Constants, camera_up), 388);
        assert_eq!(offset_of!(Constants, camera_right), 400);
        assert_eq!(offset_of!(Constants, camera_fwd), 412);
        assert_eq!(offset_of!(Constants, camera_near), 424);
        assert_eq!(offset_of!(Constants, camera_far), 428);
        assert_eq!(offset_of!(Constants, camera_fov), 432);
        assert_eq!(offset_of!(Constants, camera_aspect_ratio), 436);
        assert_eq!(offset_of!(Constants, motion_vectors_invalid_value), 440);
        assert_eq!(offset_of!(Constants, depth_inverted), 444);
        assert_eq!(offset_of!(Constants, camera_motion_included), 445);
        assert_eq!(offset_of!(Constants, motion_vectors_3d), 446);
        assert_eq!(offset_of!(Constants, reset), 447);
        assert_eq!(offset_of!(Constants, orthographic_projection), 448);
        assert_eq!(offset_of!(Constants, motion_vectors_dilated), 449);
        assert_eq!(offset_of!(Constants, motion_vectors_jittered), 450);
        assert_eq!(
            offset_of!(Constants, min_relative_linear_depth_object_separation),
            452
        );

        assert_eq!(size_of::<ViewportHandle>(), 40);
        assert_eq!(size_of::<Version>(), 12);
        assert_eq!(size_of::<FeatureVersion>(), 56);
        assert_eq!(offset_of!(FeatureVersion, version_ngx), 44);
        assert_eq!(size_of::<AdapterInfo>(), 56);
        assert_eq!(offset_of!(AdapterInfo, device_luid_size), 40);
        assert_eq!(offset_of!(AdapterInfo, vk_physical_device), 48);

        assert_eq!(size_of::<FeatureRequirements>(), 184);
        assert_eq!(offset_of!(FeatureRequirements, flags), 32);
        assert_eq!(offset_of!(FeatureRequirements, max_num_cpu_threads), 36);
        assert_eq!(offset_of!(FeatureRequirements, max_num_viewports), 40);
        assert_eq!(offset_of!(FeatureRequirements, num_required_tags), 44);
        assert_eq!(offset_of!(FeatureRequirements, required_tags), 48);
        assert_eq!(offset_of!(FeatureRequirements, os_version_detected), 56);
        assert_eq!(offset_of!(FeatureRequirements, os_version_required), 68);
        assert_eq!(offset_of!(FeatureRequirements, driver_version_detected), 80);
        assert_eq!(offset_of!(FeatureRequirements, driver_version_required), 92);
        assert_eq!(
            offset_of!(FeatureRequirements, vk_num_compute_queues_required),
            104
        );
        assert_eq!(
            offset_of!(FeatureRequirements, vk_num_graphics_queues_required),
            108
        );
        assert_eq!(
            offset_of!(FeatureRequirements, vk_num_device_extensions),
            112
        );
        assert_eq!(offset_of!(FeatureRequirements, vk_device_extensions), 120);
        assert_eq!(
            offset_of!(FeatureRequirements, vk_num_instance_extensions),
            128
        );
        assert_eq!(offset_of!(FeatureRequirements, vk_instance_extensions), 136);
        assert_eq!(offset_of!(FeatureRequirements, vk_num_features12), 144);
        assert_eq!(offset_of!(FeatureRequirements, vk_features12), 152);
        assert_eq!(offset_of!(FeatureRequirements, vk_num_features13), 160);
        assert_eq!(offset_of!(FeatureRequirements, vk_features13), 168);
        assert_eq!(
            offset_of!(FeatureRequirements, vk_num_optical_flow_queues_required),
            176
        );

        assert_eq!(size_of::<DlssOptions>(), 88);
        assert_eq!(offset_of!(DlssOptions, mode), 32);
        assert_eq!(offset_of!(DlssOptions, output_width), 36);
        assert_eq!(offset_of!(DlssOptions, output_height), 40);
        assert_eq!(offset_of!(DlssOptions, sharpness), 44);
        assert_eq!(offset_of!(DlssOptions, pre_exposure), 48);
        assert_eq!(offset_of!(DlssOptions, exposure_scale), 52);
        assert_eq!(offset_of!(DlssOptions, color_buffers_hdr), 56);
        assert_eq!(offset_of!(DlssOptions, indicator_invert_axis_x), 57);
        assert_eq!(offset_of!(DlssOptions, indicator_invert_axis_y), 58);
        assert_eq!(offset_of!(DlssOptions, dlaa_preset), 60);
        assert_eq!(offset_of!(DlssOptions, quality_preset), 64);
        assert_eq!(offset_of!(DlssOptions, balanced_preset), 68);
        assert_eq!(offset_of!(DlssOptions, performance_preset), 72);
        assert_eq!(offset_of!(DlssOptions, ultra_performance_preset), 76);
        assert_eq!(offset_of!(DlssOptions, ultra_quality_preset), 80);
        assert_eq!(offset_of!(DlssOptions, use_auto_exposure), 84);
        assert_eq!(offset_of!(DlssOptions, alpha_upscaling_enabled), 85);

        assert_eq!(size_of::<DlssOptimalSettings>(), 64);
        assert_eq!(offset_of!(DlssOptimalSettings, optimal_render_width), 32);
        assert_eq!(offset_of!(DlssOptimalSettings, optimal_render_height), 36);
        assert_eq!(offset_of!(DlssOptimalSettings, optimal_sharpness), 40);
        assert_eq!(offset_of!(DlssOptimalSettings, render_width_min), 44);
        assert_eq!(offset_of!(DlssOptimalSettings, render_height_min), 48);
        assert_eq!(offset_of!(DlssOptimalSettings, render_width_max), 52);
        assert_eq!(offset_of!(DlssOptimalSettings, render_height_max), 56);

        assert_eq!(size_of::<VulkanInfo>(), 96);
        assert_eq!(offset_of!(VulkanInfo, device), 32);
        assert_eq!(offset_of!(VulkanInfo, instance), 40);
        assert_eq!(offset_of!(VulkanInfo, physical_device), 48);
        assert_eq!(offset_of!(VulkanInfo, compute_queue_index), 56);
        assert_eq!(offset_of!(VulkanInfo, compute_queue_family), 60);
        assert_eq!(offset_of!(VulkanInfo, graphics_queue_index), 64);
        assert_eq!(offset_of!(VulkanInfo, graphics_queue_family), 68);
        assert_eq!(offset_of!(VulkanInfo, optical_flow_queue_index), 72);
        assert_eq!(offset_of!(VulkanInfo, optical_flow_queue_family), 76);
        assert_eq!(offset_of!(VulkanInfo, use_native_optical_flow_mode), 80);
        assert_eq!(offset_of!(VulkanInfo, compute_queue_create_flags), 84);
        assert_eq!(offset_of!(VulkanInfo, graphics_queue_create_flags), 88);
        assert_eq!(offset_of!(VulkanInfo, optical_flow_queue_create_flags), 92);
    }

    /// The constants the compiled headers printed.
    #[test]
    fn streamline_constants_are_the_2_14_16_headers() {
        assert_eq!(SDK_VERSION, 0x0002_000e_0010_fedc);
        assert_eq!(RENDER_API_VULKAN, 2);
        assert_eq!(FEATURE_DLSS, 0);
        assert_eq!(
            (
                DISABLE_CL_STATE_TRACKING,
                DISABLE_DEBUG_TEXT,
                USE_MANUAL_HOOKING
            ),
            (1, 2, 4)
        );
        assert_eq!(
            (
                BUFFER_DEPTH,
                BUFFER_MOTION_VECTORS,
                BUFFER_SCALING_INPUT_COLOR,
                BUFFER_SCALING_OUTPUT_COLOR
            ),
            (0, 1, 3, 4)
        );
        assert_eq!(
            (
                BUFFER_EXPOSURE,
                BUFFER_BIAS_CURRENT_COLOR_HINT,
                BUFFER_REACTIVE_MASK_HINT
            ),
            (13, 29, 36)
        );
        assert_eq!(
            (
                DLSS_MAX_PERFORMANCE,
                DLSS_BALANCED,
                DLSS_MAX_QUALITY,
                DLSS_ULTRA_PERFORMANCE,
                DLSS_DLAA
            ),
            (1, 2, 3, 4, 6)
        );
        assert_eq!((ONLY_VALID_NOW, VALID_UNTIL_EVALUATE), (0, 2));
        assert_eq!(VULKAN_INFO.data1, 0x0eed_6fd5);
        assert_eq!(result_name(RESULT_OK), "ok");
        assert_eq!(result_name(RESULT_WARN_OUT_OF_VRAM), "warning: out of VRAM");
        assert_eq!(result_name(26), "missing constants");
        assert_eq!(result_name(-1), "unknown result");
    }

    #[test]
    fn requirement_strings_are_read_up_to_their_count() {
        let a = c"VK_NVX_binary_import";
        let b = c"VK_NVX_image_view_handle";
        let list = [a.as_ptr(), b.as_ptr()];
        // SAFETY: two NUL-terminated strings.
        let got = unsafe { strings(list.as_ptr(), 2) };
        assert_eq!(got, ["VK_NVX_binary_import", "VK_NVX_image_view_handle"]);
        // SAFETY: null.
        assert!(unsafe { strings(std::ptr::null(), 3) }.is_empty());
        let empty = FeatureRequirements::empty();
        assert_eq!(empty.vk_num_device_extensions, 0);
        assert_eq!(empty.base.version, 2);
    }
}
