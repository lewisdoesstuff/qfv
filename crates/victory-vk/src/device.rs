//! vk_device: instance (with the Khronos validation layer when
//! `VICTORY_VK_VVL=1`), the card, one device with the FIXED extension and
//! feature set of [`WANTED`], and small helpers (buffers, one-shot submits)
//! used by the tests and the bring-up.
//!
//! M0 (victory-notes/vk/M0-2026-12-02.md): NVIDIA's on-disk shader cache is
//! keyed on the enabled extensions and features, so this set must not change
//! from run to run (a change re-warms every shader, ~6 min cold). Add to it
//! only on purpose, and say so in the commit.
//!
//! Before workers start (vk-lead, triage F′/D7):
//! - features become an explicit **allowlist** (`Feats` turns on only named
//!   features, so a driver update can't change the set; the new extensions'
//!   features are chained: device fault, custom border colour, pageable
//!   memory, memory priority);
//! - the backend loads Vulkan with `VK_LOADER_LAYERS_DISABLE=~implicit~` for
//!   itself (OBS, Steam and Nsight layers stay out) unless `VICTORY_VK_LAYERS=1`;
//! - `Device::new` asks for the three queues of one family ([`queues`]) and
//!   registers the fault source with `sync::set_fault_source`.
//!
//! Owner: vk-lead (hard seam: device loss, queue layout). The Win32 surface,
//! swapchain and timeline-semaphore pieces are in [`crate::submit`] /
//! [`present`]; their signatures are locked there.
//!
//! Started from victory-vk-probe's context (local/vk-probe c4de01ffb).

pub mod present;
pub mod queues;

use std::collections::BTreeSet;
use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

use ash::vk;

/// Validation messages seen since the last [`take_messages`].
static ERRORS: AtomicU32 = AtomicU32::new(0);
static WARNINGS: AtomicU32 = AtomicU32::new(0);
static FIRST: Mutex<Vec<String>> = Mutex::new(Vec::new());

unsafe extern "system" fn on_message(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    kind: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut c_void,
) -> vk::Bool32 {
    // SAFETY: the loader passes a valid callback structure for the call.
    let text = unsafe {
        data.as_ref()
            .and_then(|d| (!d.p_message.is_null()).then(|| CStr::from_ptr(d.p_message)))
            .map(|m| m.to_string_lossy().into_owned())
            .unwrap_or_default()
    };
    let error = severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR);
    if error {
        ERRORS.fetch_add(1, Ordering::Relaxed);
    } else {
        WARNINGS.fetch_add(1, Ordering::Relaxed);
    }
    let mut first = FIRST.lock().unwrap_or_else(|e| e.into_inner());
    if first.len() < 40 {
        first.push(format!(
            "{} {:?}: {}",
            if error { "ERROR" } else { "WARN" },
            kind,
            text
        ));
    }
    vk::FALSE
}

/// (errors, warnings, first messages) since the last call.
pub fn take_messages() -> (u32, u32, Vec<String>) {
    let e = ERRORS.swap(0, Ordering::Relaxed);
    let w = WARNINGS.swap(0, Ordering::Relaxed);
    let m = std::mem::take(&mut *FIRST.lock().unwrap_or_else(|e| e.into_inner()));
    (e, w, m)
}

/// Every feature structure the probes look at, chained by raw pointers in
/// `link` (boxed, so the addresses hold).
#[derive(Default)]
pub struct Feats {
    pub core: vk::PhysicalDeviceFeatures2<'static>,
    pub v11: vk::PhysicalDeviceVulkan11Features<'static>,
    pub v12: vk::PhysicalDeviceVulkan12Features<'static>,
    pub v13: vk::PhysicalDeviceVulkan13Features<'static>,
    pub dbuf: vk::PhysicalDeviceDescriptorBufferFeaturesEXT<'static>,
    pub mutable: vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT<'static>,
    pub shader_object: vk::PhysicalDeviceShaderObjectFeaturesEXT<'static>,
    pub gpl: vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT<'static>,
    pub accel: vk::PhysicalDeviceAccelerationStructureFeaturesKHR<'static>,
    pub ray_query: vk::PhysicalDeviceRayQueryFeaturesKHR<'static>,
    pub robust2: vk::PhysicalDeviceRobustness2FeaturesEXT<'static>,
    pub eds3: vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT<'static>,
    pub mesh: vk::PhysicalDeviceMeshShaderFeaturesEXT<'static>,
    pub maint5: vk::PhysicalDeviceMaintenance5FeaturesKHR<'static>,
    pub bary: vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR<'static>,
    pub img64: vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT<'static>,
    pub derivs: vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV<'static>,
    pub heap: DescriptorHeapFeatures,
}

/// `VkPhysicalDeviceDescriptorHeapFeaturesEXT` (Vulkan-Headers 1.4.363;
/// newer than ash 0.38's 1.3.281 bindings).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DescriptorHeapFeatures {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub descriptor_heap: vk::Bool32,
    pub descriptor_heap_capture_replay: vk::Bool32,
}
impl Default for DescriptorHeapFeatures {
    fn default() -> Self {
        Self {
            s_type: vk::StructureType::from_raw(1_000_135_009),
            p_next: std::ptr::null_mut(),
            descriptor_heap: 0,
            descriptor_heap_capture_replay: 0,
        }
    }
}

/// `VkPhysicalDeviceDescriptorHeapPropertiesEXT` (Vulkan-Headers 1.4.363).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DescriptorHeapProperties {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub sampler_heap_alignment: u64,
    pub resource_heap_alignment: u64,
    pub max_sampler_heap_size: u64,
    pub max_resource_heap_size: u64,
    pub min_sampler_heap_reserved_range: u64,
    pub min_sampler_heap_reserved_range_with_embedded: u64,
    pub min_resource_heap_reserved_range: u64,
    pub sampler_descriptor_size: u64,
    pub image_descriptor_size: u64,
    pub buffer_descriptor_size: u64,
    pub sampler_descriptor_alignment: u64,
    pub image_descriptor_alignment: u64,
    pub buffer_descriptor_alignment: u64,
    pub max_push_data_size: u64,
    pub image_capture_replay_opaque_data_size: usize,
    pub max_descriptor_heap_embedded_samplers: u32,
    pub sampler_ycbcr_conversion_count: u32,
    pub sparse_descriptor_heaps: vk::Bool32,
    pub protected_descriptor_heaps: vk::Bool32,
}
impl Default for DescriptorHeapProperties {
    fn default() -> Self {
        // SAFETY: plain data; zero is a valid value for every field.
        let mut p: Self = unsafe { std::mem::zeroed() };
        p.s_type = vk::StructureType::from_raw(1_000_135_008);
        p
    }
}

fn link(chain: &[*mut c_void]) {
    for w in chain.windows(2) {
        // SAFETY: every entry is a Vulkan out-structure (sType, pNext first).
        unsafe { (*(w[0] as *mut vk::BaseOutStructure<'static>)).p_next = w[1] as _ };
    }
    if let Some(&last) = chain.last() {
        // SAFETY: as above.
        unsafe { (*(last as *mut vk::BaseOutStructure<'static>)).p_next = std::ptr::null_mut() };
    }
}

impl Feats {
    /// Chains the structures whose extension `has` reports; returns the head.
    pub fn link(&mut self, has: &dyn Fn(&str) -> bool, heap: bool) -> *mut c_void {
        let mut chain: Vec<*mut c_void> = vec![
            (&raw mut self.core).cast(),
            (&raw mut self.v11).cast(),
            (&raw mut self.v12).cast(),
            (&raw mut self.v13).cast(),
        ];
        let opt: [(&str, *mut c_void); 13] = [
            // The KHR extension (promoted from NV: same structure and sType; ash 0.38 names the NV one).
            (
                "VK_KHR_compute_shader_derivatives",
                (&raw mut self.derivs).cast(),
            ),
            (
                "VK_KHR_fragment_shader_barycentric",
                (&raw mut self.bary).cast(),
            ),
            (
                "VK_EXT_shader_image_atomic_int64",
                (&raw mut self.img64).cast(),
            ),
            ("VK_EXT_descriptor_buffer", (&raw mut self.dbuf).cast()),
            (
                "VK_EXT_mutable_descriptor_type",
                (&raw mut self.mutable).cast(),
            ),
            ("VK_EXT_shader_object", (&raw mut self.shader_object).cast()),
            (
                "VK_EXT_graphics_pipeline_library",
                (&raw mut self.gpl).cast(),
            ),
            (
                "VK_KHR_acceleration_structure",
                (&raw mut self.accel).cast(),
            ),
            ("VK_KHR_ray_query", (&raw mut self.ray_query).cast()),
            ("VK_EXT_robustness2", (&raw mut self.robust2).cast()),
            (
                "VK_EXT_extended_dynamic_state3",
                (&raw mut self.eds3).cast(),
            ),
            ("VK_EXT_mesh_shader", (&raw mut self.mesh).cast()),
            ("VK_KHR_maintenance5", (&raw mut self.maint5).cast()),
        ];
        for (name, p) in opt {
            if has(name) {
                chain.push(p);
            }
        }
        if heap && has("VK_EXT_descriptor_heap") {
            chain.push((&raw mut self.heap).cast());
        }
        link(&chain);
        (&raw mut self.core).cast()
    }

    /// Turns off what costs speed or needs other extensions, keeping what
    /// the backend would use.
    pub fn sanitize(&mut self) {
        self.core.features.robust_buffer_access = 0;
        self.v13.robust_image_access = 0;
        self.v12.buffer_device_address_capture_replay = 0;
        self.v12.buffer_device_address_multi_device = 0;
        self.dbuf.descriptor_buffer_capture_replay = 0;
        self.accel.acceleration_structure_capture_replay = 0;
        self.accel.acceleration_structure_host_commands = 0;
        self.robust2.robust_buffer_access2 = 0;
        self.robust2.robust_image_access2 = 0;
        self.mesh.multiview_mesh_shader = 0;
        self.mesh.primitive_fragment_shading_rate_mesh_shader = 0;
        self.heap.descriptor_heap_capture_replay = 0;
    }
}

/// The Vulkan loader, loaded once per process and never unloaded: NVIDIA's Linux driver is not
/// found again after the loader is unloaded and reloaded in one process (t3, 595.99: every
/// device after the first few failed with "Unable to find a Vulkan driver").
pub fn loader() -> Result<&'static ash::Entry, String> {
    static ENTRY: std::sync::OnceLock<Result<ash::Entry, String>> = std::sync::OnceLock::new();
    ENTRY
        .get_or_init(|| {
            // SAFETY: loads the system's Vulkan loader (vulkan-1.dll / libvulkan.so.1).
            unsafe { ash::Entry::load() }.map_err(|e| format!("no Vulkan loader: {e}"))
        })
        .as_ref()
        .map_err(Clone::clone)
}

pub struct Device {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub pdev: vk::PhysicalDevice,
    pub device: ash::Device,
    pub family: u32,
    pub queue: vk::Queue,
    /// A second queue of the same family (sparse binds beside work), if any.
    pub queue2: Option<vk::Queue>,
    pub props: vk::PhysicalDeviceProperties,
    pub mem: vk::PhysicalDeviceMemoryProperties,
    pub exts: BTreeSet<String>,
    pub enabled: Vec<String>,
    pub feats: Box<Feats>,
    pub vvl: bool,
    messenger: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    pool: vk::CommandPool,
    pub dbuf: Option<ash::ext::descriptor_buffer::Device>,
    pub so: Option<ash::ext::shader_object::Device>,
    pub accel: Option<ash::khr::acceleration_structure::Device>,
    pub host_mem: Option<ash::ext::external_memory_host::Device>,
}

/// The fixed device extension set (M0): the plan's list plus what the title's
/// shaders need. Enabled when present; see the module notes before changing it.
pub const WANTED: &[&str] = &[
    "VK_EXT_descriptor_buffer",
    "VK_EXT_mutable_descriptor_type",
    "VK_EXT_shader_object",
    "VK_EXT_graphics_pipeline_library",
    "VK_KHR_pipeline_library",
    "VK_EXT_external_memory_host",
    "VK_EXT_memory_budget",
    "VK_KHR_acceleration_structure",
    "VK_KHR_deferred_host_operations",
    "VK_KHR_ray_query",
    "VK_EXT_robustness2",
    "VK_EXT_extended_dynamic_state3",
    "VK_EXT_mesh_shader",
    "VK_KHR_maintenance5",
    // The title's shaders use these (V0.2's validation run).
    "VK_KHR_fragment_shader_barycentric",
    "VK_EXT_shader_image_atomic_int64",
    "VK_KHR_compute_shader_derivatives",
    // Frozen 12-02 after Neon's review (triage F'): one re-warm now instead of
    // several later. All present on the 5070 Ti (driver 621.40).
    "VK_KHR_swapchain",
    "VK_EXT_device_fault",
    "VK_NV_device_diagnostic_checkpoints",
    "VK_NV_device_diagnostics_config",
    "VK_EXT_custom_border_color",
    "VK_KHR_ray_tracing_position_fetch",
    "VK_EXT_pageable_device_local_memory",
    "VK_EXT_memory_priority",
];

pub struct Options {
    /// Also turn on VK_EXT_descriptor_heap (and its feature).
    pub heap: bool,
}

impl Device {
    /// The first discrete card, with the validation layer if `VICTORY_VK_VVL=1`.
    pub fn new(o: Options) -> Result<Device, String> {
        let entry = loader()?.clone();
        let vvl = std::env::var("VICTORY_VK_VVL").is_ok_and(|v| v == "1");
        let layer = c"VK_LAYER_KHRONOS_validation";
        let mut layers: Vec<*const c_char> = Vec::new();
        let mut inst_exts: Vec<*const c_char> = Vec::new();
        if vvl {
            // SAFETY: plain query.
            let have = unsafe { entry.enumerate_instance_layer_properties() }
                .map_err(|e| e.to_string())?
                .iter()
                .any(|l| l.layer_name_as_c_str().is_ok_and(|n| n == layer));
            if !have {
                return Err("VICTORY_VK_VVL=1 but VK_LAYER_KHRONOS_validation is not found (VK_ADD_LAYER_PATH?)".into());
            }
            layers.push(layer.as_ptr());
            inst_exts.push(ash::ext::debug_utils::NAME.as_ptr());
        }
        let app = vk::ApplicationInfo::default()
            .application_name(c"victory")
            .api_version(vk::make_api_version(0, 1, 4, 0));
        // GPU-assisted validation and synchronization validation when asked.
        let mut enables: Vec<vk::ValidationFeatureEnableEXT> = Vec::new();
        if std::env::var("VICTORY_VK_VVL_SYNC").is_ok_and(|v| v == "1") {
            enables.push(vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION);
        }
        if std::env::var("VICTORY_VK_VVL_GPUAV").is_ok_and(|v| v == "1") {
            enables.push(vk::ValidationFeatureEnableEXT::GPU_ASSISTED);
        }
        let mut vf = vk::ValidationFeaturesEXT::default().enabled_validation_features(&enables);
        let mut ici = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_layer_names(&layers)
            .enabled_extension_names(&inst_exts);
        if vvl && !enables.is_empty() {
            ici = ici.push_next(&mut vf);
        }
        // SAFETY: valid create info.
        let instance =
            unsafe { entry.create_instance(&ici, None) }.map_err(|e| format!("instance: {e}"))?;
        let messenger = if vvl {
            let du = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let ci = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                        | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
                )
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                )
                .pfn_user_callback(Some(on_message));
            // SAFETY: valid create info.
            let m =
                unsafe { du.create_debug_utils_messenger(&ci, None) }.map_err(|e| e.to_string())?;
            Some((du, m))
        } else {
            None
        };
        // SAFETY: plain queries.
        let pdevs = unsafe { instance.enumerate_physical_devices() }.map_err(|e| e.to_string())?;
        let pdev = pdevs
            .iter()
            .copied()
            // SAFETY: plain query.
            .find(|&p| unsafe { instance.get_physical_device_properties(p) }.device_type == vk::PhysicalDeviceType::DISCRETE_GPU)
            .or_else(|| pdevs.first().copied())
            .ok_or("no Vulkan device")?;
        // SAFETY: plain queries.
        let props = unsafe { instance.get_physical_device_properties(pdev) };
        // SAFETY: plain query.
        let mem = unsafe { instance.get_physical_device_memory_properties(pdev) };
        // SAFETY: plain query.
        let exts: BTreeSet<String> =
            unsafe { instance.enumerate_device_extension_properties(pdev) }
                .map_err(|e| e.to_string())?
                .iter()
                .filter_map(|e| {
                    e.extension_name_as_c_str()
                        .ok()
                        .map(|n| n.to_string_lossy().into_owned())
                })
                .collect();
        let has = |n: &str| exts.contains(n);
        let mut feats = Box::<Feats>::default();
        let head = feats.link(&has, o.heap);
        // SAFETY: a valid chain of out structures.
        unsafe {
            instance.get_physical_device_features2(
                pdev,
                &mut *(head as *mut vk::PhysicalDeviceFeatures2<'static>),
            )
        };
        feats.sanitize();
        let head = feats.link(&has, o.heap);
        let mut enabled: Vec<String> = WANTED
            .iter()
            .filter(|n| has(n))
            .map(|s| (*s).to_owned())
            .collect();
        if o.heap && has("VK_EXT_descriptor_heap") {
            enabled.push("VK_EXT_descriptor_heap".into());
        }
        let names: Vec<CString> = enabled
            .iter()
            .map(|n| CString::new(n.as_str()).unwrap())
            .collect();
        let name_ptrs: Vec<*const c_char> = names.iter().map(|n| n.as_ptr()).collect();
        // SAFETY: plain query.
        let families = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
        let want =
            vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::SPARSE_BINDING;
        let family = families
            .iter()
            .position(|f| f.queue_flags.contains(want))
            .ok_or("no graphics+compute+sparse queue family")? as u32;
        let count = families[family as usize].queue_count.min(2);
        let prio = [1.0f32, 1.0];
        let qci = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&prio[..count as usize])];
        let mut dci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qci)
            .enabled_extension_names(&name_ptrs);
        dci.p_next = head;
        // SAFETY: valid create info; the feature chain lives in `feats`.
        let device = unsafe { instance.create_device(pdev, &dci, None) }
            .map_err(|e| format!("device: {e}"))?;
        // SAFETY: queues we asked for.
        let queue = unsafe { device.get_device_queue(family, 0) };
        // SAFETY: as above.
        let queue2 = (count > 1).then(|| unsafe { device.get_device_queue(family, 1) });
        let pci = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: valid create info.
        let pool = unsafe { device.create_command_pool(&pci, None) }.map_err(|e| e.to_string())?;
        let on = |n: &str| enabled.iter().any(|e| e == n);
        let dbuf = on("VK_EXT_descriptor_buffer")
            .then(|| ash::ext::descriptor_buffer::Device::new(&instance, &device));
        let so = on("VK_EXT_shader_object")
            .then(|| ash::ext::shader_object::Device::new(&instance, &device));
        let accel = on("VK_KHR_acceleration_structure")
            .then(|| ash::khr::acceleration_structure::Device::new(&instance, &device));
        let host_mem = on("VK_EXT_external_memory_host")
            .then(|| ash::ext::external_memory_host::Device::new(&instance, &device));
        Ok(Device {
            entry,
            instance,
            pdev,
            device,
            family,
            queue,
            queue2,
            props,
            mem,
            exts,
            enabled,
            feats,
            vvl,
            messenger,
            pool,
            dbuf,
            so,
            accel,
            host_mem,
        })
    }

    pub fn has(&self, ext: &str) -> bool {
        self.exts.contains(ext)
    }

    pub fn memory_type(&self, bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.mem.memory_type_count).find(|&i| {
            bits & (1 << i) != 0
                && self.mem.memory_types[i as usize]
                    .property_flags
                    .contains(want)
        })
    }

    /// A buffer with its own memory (device address on), mapped if the
    /// memory is host visible.
    pub fn buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        want: vk::MemoryPropertyFlags,
    ) -> Result<Buf, String> {
        let d = &self.device;
        let bci = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
        // SAFETY: valid create info.
        let buffer = unsafe { d.create_buffer(&bci, None) }.map_err(|e| e.to_string())?;
        // SAFETY: our buffer.
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        let ty = self
            .memory_type(req.memory_type_bits, want)
            .ok_or_else(|| format!("no memory type {want:?}"))?;
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let ai = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(ty)
            .push_next(&mut flags);
        // SAFETY: valid allocate info.
        let memory = unsafe { d.allocate_memory(&ai, None) }.map_err(|e| e.to_string())?;
        // SAFETY: fresh buffer and memory.
        unsafe { d.bind_buffer_memory(buffer, memory, 0) }.map_err(|e| e.to_string())?;
        let mapped = if self.mem.memory_types[ty as usize]
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        {
            // SAFETY: host-visible memory of ours.
            unsafe { d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
                .map_err(|e| e.to_string())? as *mut u8
        } else {
            std::ptr::null_mut()
        };
        // SAFETY: a buffer with device-address usage.
        let address = unsafe {
            d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        };
        Ok(Buf {
            buffer,
            memory,
            mapped,
            address,
            size,
        })
    }

    pub fn free(&self, b: &Buf) {
        // SAFETY: ours, idle (callers wait before freeing).
        unsafe {
            self.device.destroy_buffer(b.buffer, None);
            self.device.free_memory(b.memory, None);
        }
    }

    /// Records with `f`, submits on the main queue and waits.
    pub fn once(&self, f: impl FnOnce(vk::CommandBuffer)) -> Result<(), String> {
        let d = &self.device;
        let ai = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: our pool, used from one thread at a time.
        let cb = unsafe { d.allocate_command_buffers(&ai) }.map_err(|e| e.to_string())?[0];
        // SAFETY: fresh command buffer.
        unsafe {
            d.begin_command_buffer(
                cb,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
        }
        .map_err(|e| e.to_string())?;
        f(cb);
        // SAFETY: recording ends; submit and wait on our own fence.
        unsafe {
            d.end_command_buffer(cb).map_err(|e| e.to_string())?;
            let fence = d
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| e.to_string())?;
            let cbs = [cb];
            let si = vk::SubmitInfo::default().command_buffers(&cbs);
            d.queue_submit(self.queue, &[si], fence)
                .map_err(|e| format!("submit: {e}"))?;
            let r = d.wait_for_fences(&[fence], true, 10_000_000_000);
            d.destroy_fence(fence, None);
            d.free_command_buffers(self.pool, &cbs);
            r.map_err(|e| format!("wait: {e}"))?;
        }
        Ok(())
    }

    /// A global memory barrier (all writes before, all access after).
    pub fn barrier(&self, cb: vk::CommandBuffer) {
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        // SAFETY: recording command buffer.
        unsafe {
            self.device
                .cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb))
        };
    }

    pub fn shader_module(&self, spv: &[u8]) -> Result<vk::ShaderModule, String> {
        let words = words(spv);
        // SAFETY: valid SPIR-V words.
        unsafe {
            self.device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
        }
        .map_err(|e| e.to_string())
    }

    /// Driver version as NVIDIA prints it (major.minor).
    pub fn driver_version(&self) -> String {
        let v = self.props.driver_version;
        if self.props.vendor_id == 0x10de {
            format!("{}.{:02}", v >> 22, (v >> 14) & 0xff)
        } else {
            format!("{v:#x}")
        }
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: everything the probes made is gone; tear down in order.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            if let Some((du, m)) = self.messenger.take() {
                du.destroy_debug_utils_messenger(m, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

pub struct Buf {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub mapped: *mut u8,
    pub address: u64,
    pub size: u64,
}

// SAFETY: the mapping is plain memory; probes write it from one thread at a time.
unsafe impl Send for Buf {}
// SAFETY: as above; shared use is read-only (addresses, handles).
unsafe impl Sync for Buf {}
// SAFETY: Vulkan objects are free-threaded where the probes share them (device-level
// creation, separate command pools per thread, queue submits under a lock); the raw
// pointers inside are only the feature chain, written once before the device exists.
unsafe impl Send for Device {}
// SAFETY: as above.
unsafe impl Sync for Device {}

impl Buf {
    pub fn words(&self) -> &mut [u32] {
        assert!(!self.mapped.is_null(), "not mapped");
        // SAFETY: mapped memory of `size` bytes, alive while the buffer is.
        unsafe {
            std::slice::from_raw_parts_mut(self.mapped.cast::<u32>(), (self.size / 4) as usize)
        }
    }
}

pub fn words(spv: &[u8]) -> Vec<u32> {
    spv.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Bytes of a `#[repr(C)]` value, for push constants.
pub fn bytes_of<T: Copy>(v: &T) -> &[u8] {
    // SAFETY: plain data, read only.
    unsafe { std::slice::from_raw_parts((v as *const T).cast::<u8>(), size_of::<T>()) }
}
