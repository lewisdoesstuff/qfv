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
//! Settled 12-02 (triage F′/D7, Neon's re-review):
//! - features are an explicit **allowlist** ([`Feats::allowed`]): only the
//!   named features, each only where the card has it. What the card has but
//!   the list leaves off is in [`Device::dropped_features`] (printed by the
//!   device test), so a new need is a visible decision, not drift;
//! - the instance turns on `VK_KHR_surface` (and the platform's surface
//!   extension) whenever it has them, since `VK_KHR_swapchain` needs it; a
//!   device whose instance has no surface does not get `VK_KHR_swapchain`;
//! - [`loader`] sets `VK_LOADER_LAYERS_DISABLE=~implicit~` (OBS, Steam and
//!   Nsight layers stay out) unless `VICTORY_VK_LAYERS=1` or the variable is
//!   already set; the validation layer is explicit, so `VICTORY_VK_VVL=1`
//!   still works;
//! - [`Device::new`] makes the three queues of one family
//!   ([`queues::Queues`]) and registers the fault source with
//!   `sync::set_fault_source`.
//!
//! Owner: vk-lead (hard seam: device loss, queue layout). The Win32 surface,
//! swapchain and timeline-semaphore pieces are in [`crate::submit`] /
//! [`present`]; their signatures are locked there.
//!
//! Started from victory-vk-probe's context (local/vk-probe c4de01ffb).

pub mod composite;
pub mod cq;
pub mod extra;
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

std::thread_local! {
    /// [`unvalidated`] calls under way on this thread.
    static UNVALIDATED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Wave 28A: runs `f` with this thread's validation messages dropped. Only
/// for the descriptor packing probes (`desc::heap`), which ask
/// `vkGetDescriptorEXT` for synthetic addresses and ranges no buffer holds,
/// to learn the driver's bit layout: valid for the driver (it only packs
/// them, nothing reads through them), reported by VVL, which then failed
/// every card test that made a heap (`VICTORY_VK_VVL=1`, since the probe
/// came). The layer calls back on the calling thread, inside the call.
pub(crate) fn unvalidated<R>(f: impl FnOnce() -> R) -> R {
    UNVALIDATED.with(|n| n.set(n.get() + 1));
    let r = f();
    UNVALIDATED.with(|n| n.set(n.get() - 1));
    r
}

unsafe extern "system" fn on_message(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    kind: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut c_void,
) -> vk::Bool32 {
    if UNVALIDATED.with(|n| n.get()) != 0 {
        return vk::FALSE;
    }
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
    pub fault: vk::PhysicalDeviceFaultFeaturesEXT<'static>,
    pub border: vk::PhysicalDeviceCustomBorderColorFeaturesEXT<'static>,
    pub pageable: vk::PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT<'static>,
    pub priority: vk::PhysicalDeviceMemoryPriorityFeaturesEXT<'static>,
    pub pos_fetch: vk::PhysicalDeviceRayTracingPositionFetchFeaturesKHR<'static>,
    pub diag: vk::PhysicalDeviceDiagnosticsConfigFeaturesNV<'static>,
    /// Per-stage robustness (D3, 12-02): only stages that read title root
    /// SRV/UAVs are robust; every other stage turns it off.
    pub prob: vk::PhysicalDevicePipelineRobustnessFeaturesEXT<'static>,
    /// Per-image compression control (alias fix, 12-08): the alias pool's
    /// targets are made with compression off where the card allows it
    /// ([`Device::alias_no_dcc`]).
    pub compress: vk::PhysicalDeviceImageCompressionControlFeaturesEXT<'static>,
    /// Wave 18A: direct copies between a depth or stencil aspect and a
    /// colour image of its size (`VK_KHR_maintenance8`): the depth twins'
    /// copies with no buffer between ([`Device::has_maintenance8`]).
    pub maint8: Maintenance8Features,
    /// Pixel programs whose loops wait for a lane to be the first one keep their helper lanes in
    /// it (`MaximallyReconvergesKHR`, [`Device::maximal_reconvergence`]).
    pub reconverge: vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR<'static>,
    pub heap: DescriptorHeapFeatures,
}

/// `VkPhysicalDeviceMaintenance8FeaturesKHR` (Vulkan-Headers 1.4.309+;
/// newer than ash 0.38's 1.3.281 bindings). Wave 18A.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Maintenance8Features {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub maintenance8: vk::Bool32,
}
impl Default for Maintenance8Features {
    fn default() -> Self {
        Self {
            // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_8_FEATURES_KHR
            // (extension 575).
            s_type: vk::StructureType::from_raw(1_000_574_000),
            p_next: std::ptr::null_mut(),
            maintenance8: 0,
        }
    }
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
        let opt: [(&str, *mut c_void); 23] = [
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
            ("VK_EXT_device_fault", (&raw mut self.fault).cast()),
            ("VK_EXT_custom_border_color", (&raw mut self.border).cast()),
            (
                "VK_EXT_pageable_device_local_memory",
                (&raw mut self.pageable).cast(),
            ),
            ("VK_EXT_memory_priority", (&raw mut self.priority).cast()),
            (
                "VK_KHR_ray_tracing_position_fetch",
                (&raw mut self.pos_fetch).cast(),
            ),
            (
                "VK_NV_device_diagnostics_config",
                (&raw mut self.diag).cast(),
            ),
            (
                "VK_KHR_shader_maximal_reconvergence",
                (&raw mut self.reconverge).cast(),
            ),
            ("VK_EXT_pipeline_robustness", (&raw mut self.prob).cast()),
            (
                "VK_EXT_image_compression_control",
                (&raw mut self.compress).cast(),
            ),
            ("VK_KHR_maintenance8", (&raw mut self.maint8).cast()),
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

    /// The features the backend turns on: exactly the ones named here, each
    /// only where `have` (what the card reports) has it. Robust access,
    /// capture/replay, host acceleration-structure commands, multiview mesh
    /// shaders and shading-rate mesh shaders stay off (speed, or extensions
    /// we don't enable). Adding a name changes NVIDIA's shader-cache key
    /// (M0): say so in the commit.
    pub fn allowed(have: &Feats) -> Box<Feats> {
        let mut on = Box::<Feats>::default();
        macro_rules! allow {
            ($($s:ident . $f:ident),* $(,)?) => { $( on.$s.$f = have.$s.$f; )* };
        }
        macro_rules! allow_core {
            ($($f:ident),* $(,)?) => { $( on.core.features.$f = have.core.features.$f; )* };
        }
        allow_core!(
            // D3: robustBufferAccess2 needs it on (VUID-VkPhysicalDeviceRobustness2FeaturesKHR-robustBufferAccess2-04000);
            // pipeline robustness sets every stage's behaviour explicitly (WP-21).
            robust_buffer_access,
            full_draw_index_uint32,
            image_cube_array,
            independent_blend,
            geometry_shader,
            tessellation_shader,
            sample_rate_shading,
            dual_src_blend,
            logic_op,
            multi_draw_indirect,
            draw_indirect_first_instance,
            depth_clamp,
            depth_bias_clamp,
            fill_mode_non_solid,
            depth_bounds,
            alpha_to_one,
            multi_viewport,
            sampler_anisotropy,
            texture_compression_bc,
            occlusion_query_precise,
            pipeline_statistics_query,
            vertex_pipeline_stores_and_atomics,
            fragment_stores_and_atomics,
            shader_image_gather_extended,
            shader_storage_image_extended_formats,
            shader_storage_image_multisample,
            shader_storage_image_read_without_format,
            shader_storage_image_write_without_format,
            shader_uniform_buffer_array_dynamic_indexing,
            shader_sampled_image_array_dynamic_indexing,
            shader_storage_buffer_array_dynamic_indexing,
            shader_storage_image_array_dynamic_indexing,
            shader_clip_distance,
            shader_cull_distance,
            shader_float64,
            shader_int64,
            shader_int16,
            shader_resource_residency,
            shader_resource_min_lod,
            sparse_binding,
            sparse_residency_buffer,
            sparse_residency_image2_d,
            sparse_residency_image3_d,
            sparse_residency_aliased,
            variable_multisample_rate,
        );
        allow!(
            v11.storage_buffer16_bit_access,
            v11.uniform_and_storage_buffer16_bit_access,
            v11.storage_push_constant16,
            v11.storage_input_output16,
            v11.multiview,
            v11.variable_pointers_storage_buffer,
            v11.variable_pointers,
            v11.shader_draw_parameters,
            v12.sampler_mirror_clamp_to_edge,
            v12.draw_indirect_count,
            v12.storage_buffer8_bit_access,
            v12.uniform_and_storage_buffer8_bit_access,
            v12.storage_push_constant8,
            v12.shader_buffer_int64_atomics,
            v12.shader_shared_int64_atomics,
            v12.shader_float16,
            v12.shader_int8,
            v12.descriptor_indexing,
            v12.shader_uniform_texel_buffer_array_dynamic_indexing,
            v12.shader_storage_texel_buffer_array_dynamic_indexing,
            v12.shader_uniform_buffer_array_non_uniform_indexing,
            v12.shader_sampled_image_array_non_uniform_indexing,
            v12.shader_storage_buffer_array_non_uniform_indexing,
            v12.shader_storage_image_array_non_uniform_indexing,
            v12.shader_uniform_texel_buffer_array_non_uniform_indexing,
            v12.shader_storage_texel_buffer_array_non_uniform_indexing,
            v12.descriptor_binding_sampled_image_update_after_bind,
            v12.descriptor_binding_storage_image_update_after_bind,
            v12.descriptor_binding_storage_buffer_update_after_bind,
            v12.descriptor_binding_uniform_texel_buffer_update_after_bind,
            v12.descriptor_binding_storage_texel_buffer_update_after_bind,
            v12.descriptor_binding_update_unused_while_pending,
            v12.descriptor_binding_partially_bound,
            v12.descriptor_binding_variable_descriptor_count,
            v12.runtime_descriptor_array,
            v12.sampler_filter_minmax,
            v12.scalar_block_layout,
            v12.uniform_buffer_standard_layout,
            v12.shader_subgroup_extended_types,
            v12.separate_depth_stencil_layouts,
            v12.host_query_reset,
            v12.timeline_semaphore,
            v12.buffer_device_address,
            v12.vulkan_memory_model,
            v12.vulkan_memory_model_device_scope,
            v12.vulkan_memory_model_availability_visibility_chains,
            v12.shader_output_viewport_index,
            v12.shader_output_layer,
            v12.subgroup_broadcast_dynamic_id,
            v13.inline_uniform_block,
            v13.pipeline_creation_cache_control,
            v13.shader_demote_to_helper_invocation,
            v13.shader_terminate_invocation,
            v13.subgroup_size_control,
            v13.compute_full_subgroups,
            v13.synchronization2,
            v13.shader_zero_initialize_workgroup_memory,
            v13.dynamic_rendering,
            v13.shader_integer_dot_product,
            v13.maintenance4,
            dbuf.descriptor_buffer,
            dbuf.descriptor_buffer_image_layout_ignored,
            dbuf.descriptor_buffer_push_descriptors,
            mutable.mutable_descriptor_type,
            shader_object.shader_object,
            gpl.graphics_pipeline_library,
            accel.acceleration_structure,
            accel.descriptor_binding_acceleration_structure_update_after_bind,
            ray_query.ray_query,
            robust2.null_descriptor,
            // D3 (12-02): robust access for the stages that ask for it
            // (pipeline robustness); every other stage sets DISABLED.
            robust2.robust_buffer_access2,
            prob.pipeline_robustness,
            eds3.extended_dynamic_state3_depth_clamp_enable,
            eds3.extended_dynamic_state3_polygon_mode,
            eds3.extended_dynamic_state3_rasterization_samples,
            eds3.extended_dynamic_state3_sample_mask,
            eds3.extended_dynamic_state3_alpha_to_coverage_enable,
            eds3.extended_dynamic_state3_alpha_to_one_enable,
            eds3.extended_dynamic_state3_logic_op_enable,
            eds3.extended_dynamic_state3_color_blend_enable,
            eds3.extended_dynamic_state3_color_blend_equation,
            eds3.extended_dynamic_state3_color_write_mask,
            eds3.extended_dynamic_state3_depth_clip_enable,
            eds3.extended_dynamic_state3_provoking_vertex_mode,
            eds3.extended_dynamic_state3_depth_clip_negative_one_to_one,
            mesh.task_shader,
            mesh.mesh_shader,
            mesh.mesh_shader_queries,
            maint5.maintenance5,
            bary.fragment_shader_barycentric,
            img64.shader_image_int64_atomics,
            img64.sparse_image_int64_atomics,
            derivs.compute_derivative_group_quads,
            derivs.compute_derivative_group_linear,
            fault.device_fault,
            fault.device_fault_vendor_binary,
            border.custom_border_colors,
            border.custom_border_color_without_format,
            pageable.pageable_device_local_memory,
            priority.memory_priority,
            pos_fetch.ray_tracing_position_fetch,
            diag.diagnostics_config,
            compress.image_compression_control,
            maint8.maintenance8,
            reconverge.shader_maximal_reconvergence,
            heap.descriptor_heap,
        );
        on
    }

    /// Features `have` reports that [`Feats::allowed`] leaves off, as
    /// `struct.field` (from the structures' `Debug` text).
    pub fn dropped(have: &Feats, on: &Feats) -> Vec<String> {
        fn diff(name: &str, a: String, b: String, out: &mut Vec<String>) {
            for (x, y) in a.lines().zip(b.lines()) {
                if x != y && !x.contains("p_next") && x.trim_end().ends_with(": 1,") {
                    let field = x.trim().split(':').next().unwrap_or("?");
                    out.push(format!("{name}.{field}"));
                }
            }
        }
        let mut out = Vec::new();
        macro_rules! each {
            ($($s:ident),*) => { $( diff(stringify!($s), format!("{:#?}", have.$s), format!("{:#?}", on.$s), &mut out); )* };
        }
        diff(
            "core",
            format!("{:#?}", have.core.features),
            format!("{:#?}", on.core.features),
            &mut out,
        );
        each!(
            v11,
            v12,
            v13,
            dbuf,
            mutable,
            shader_object,
            gpl,
            accel,
            ray_query,
            robust2,
            eds3,
            mesh,
            maint5,
            bary,
            img64,
            derivs,
            fault,
            border,
            pageable,
            priority,
            pos_fetch,
            diag,
            prob,
            compress,
            maint8,
            reconverge
        );
        out
    }
}

/// The Vulkan loader, loaded once per process and never unloaded: NVIDIA's Linux driver is not
/// found again after the loader is unloaded and reloaded in one process (t3, 595.99: every
/// device after the first few failed with "Unable to find a Vulkan driver").
pub fn loader() -> Result<&'static ash::Entry, String> {
    static ENTRY: std::sync::OnceLock<Result<ash::Entry, String>> = std::sync::OnceLock::new();
    ENTRY
        .get_or_init(|| {
            // Implicit layers (OBS, Steam, Nsight overlays) stay out of the
            // backend unless asked for; the validation layer is explicit.
            if std::env::var_os("VK_LOADER_LAYERS_DISABLE").is_none()
                && !std::env::var("VICTORY_VK_LAYERS").is_ok_and(|v| v == "1")
            {
                // SAFETY: done once, before the loader is loaded and before
                // any Vulkan call reads the environment; nothing else in the
                // process writes this variable.
                unsafe { std::env::set_var("VK_LOADER_LAYERS_DISABLE", "~implicit~") };
            }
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
    /// The graphics queue (= `queues.graphics`; one-shot submits use it).
    pub queue: vk::Queue,
    /// The queues (`queues` module: the layout of `VICTORY_VK_QUEUE_MODE`).
    pub queues: queues::Queues,
    /// Leaf lock serializing Vulkan external synchronization on
    /// `queues.transfer` (`vkQueueSubmit2` from the submitter vs
    /// `vkQueueBindSparse` from `SparsePool` and `tex::make_image_aliased`).
    /// Never held across waits or any other lock. When the copy lane is the
    /// graphics queue (`Queues::transfer_is_graphics`) the submitter takes it
    /// after `gfx_queue` around every use of that queue too.
    pub transfer_queue: Mutex<()>,
    /// Wave 17B: leaf lock around `queues.compute` when the compute timeline
    /// has a queue of its own family (`async_compute`); the submitter's
    /// compute lane takes it instead of `gfx_queue`. Taken after `gfx_queue`
    /// and before `transfer_queue` when more than one is held (`with_idle`).
    pub compute_queue: Mutex<()>,
    /// H33: leaf lock around `queues.ring` (the ring DMA's own copy-family
    /// queue, `queues::ring_lane_on`). Taken last when more than one is held
    /// (`with_idle`).
    pub ring_queue: Mutex<()>,
    /// Leaf lock around `queues.binds` (the sparse pool's own bind queue,
    /// `queues::bind_lane_on`). Taken after every other queue lock.
    pub bind_queue: Mutex<()>,
    pub props: vk::PhysicalDeviceProperties,
    /// Whose driver it is.
    pub driver: vk::DriverId,
    pub mem: vk::PhysicalDeviceMemoryProperties,
    pub exts: BTreeSet<String>,
    pub enabled: Vec<String>,
    pub feats: Box<Feats>,
    /// Features the card has that [`Feats::allowed`] leaves off.
    pub dropped_features: Vec<String>,
    pub vvl: bool,
    messenger: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    /// r1k: the address binding report's messenger.
    addr_messenger: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    pub(crate) pool: vk::CommandPool,
    pub dbuf: Option<ash::ext::descriptor_buffer::Device>,
    /// The reads its stages can make (`list::indirect_vis`).
    pub read_feats: crate::list::indirect_vis::Feats,
    pub so: Option<ash::ext::shader_object::Device>,
    pub accel: Option<ash::khr::acceleration_structure::Device>,
    pub host_mem: Option<ash::ext::external_memory_host::Device>,
    /// Breadcrumbs (BRINGUP "First failing draw"): with
    /// `VICTORY_VK_BREADCRUMBS=1` and VK_NV_device_diagnostic_checkpoints,
    /// the recorder marks every draw and dispatch and a device loss reports
    /// the last ones each queue reached (`sync::report_fault`).
    pub crumbs: Option<ash::nv::device_diagnostic_checkpoints::Device>,
    /// `VICTORY_VK_PIPE_STATS=1`: `VK_KHR_pipeline_executable_properties`
    /// loader for dumping compiler register/spill/shared-memory stats.
    pub pipe_exec: Option<ash::khr::pipeline_executable_properties::Device>,
    /// Wave 18A: `VK_KHR_push_descriptor`, for the twin programs' image
    /// descriptors (`list::twin_copy`).
    pub push_desc: Option<ash::khr::push_descriptor::Device>,
    /// Wave B: the instance has `VK_EXT_swapchain_colorspace` (only with
    /// [`Options::hdr`]), so a swapchain may be HDR10 (ST.2084).
    pub swapchain_colorspace: bool,
    /// Wave B: `VK_EXT_hdr_metadata` (only with [`Options::hdr`]), for an
    /// HDR10 swapchain's metadata.
    pub hdr_metadata: Option<ash::ext::hdr_metadata::Device>,
    /// `VK_EXT_present_timing` where the card has it: when each flip
    /// reached the screen.
    pub present_timing: Option<crate::present_timing::Timing>,
    /// `VK_EXT_device_generated_commands` (enabled by default when supported
    /// and `VICTORY_VK_DGC` is not `0`/`off`, or via [`Device::new_with_dgc`]);
    /// `None` when disabled or unsupported.
    pub dgc: Option<crate::dgc::Dgc>,
    /// Shared `VkIndirectExecutionSetEXT` registry for `Full` DGC mode;
    /// `None` when DGC is disabled, unsupported, or `same_pso`.
    pub dgc_exec_sets: Option<std::sync::Arc<crate::dgc::DgcExecSets>>,
    /// What [`Options::extra`] asked for and got (empty by default), and
    /// where its queues are.
    pub extra: extra::Extra,
    pub extra_queues: extra::ExtraQueues,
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
    // D3 (main, 12-02): title root SRV/UAVs are bounded descriptors read
    // with robustBufferAccess2, scoped per stage. A cache-key change before
    // any vk cache was warm.
    "VK_EXT_pipeline_robustness",
    // Main 12-03 (run 1213): the title's conservative-raster pipelines were
    // refused ("not enabled"); `shader::pipeline` already chains the state.
    "VK_EXT_conservative_rasterization",
    // Alias fix (12-08): the alias pool's targets with compression off
    // (`Device::alias_no_dcc`). Not on the 5070 Ti (driver 621.40), so its
    // cache key is unchanged there; a card that has it re-warms once.
    "VK_EXT_image_compression_control",
    // Wave 18A (12-11): the depth twins' copies without a buffer between
    // (direct depth/stencil <-> colour copies; D24 through our own programs,
    // whose image descriptors are pushed). A cache-key change: one re-warm.
    "VK_KHR_maintenance8",
    "VK_KHR_push_descriptor",
    // 12-24: helper lanes stay in a pixel program's wave loops (`Feats::reconverge`). A
    // cache-key change: one re-warm, with the translator's of the same day.
    "VK_KHR_shader_maximal_reconvergence",
];

/// PCI vendor id of NVIDIA (the card the backend is tuned and verified on).
pub const NVIDIA: u32 = 0x10de;

/// Whether `VK_EXT_pipeline_robustness` is enabled with its feature on
/// (AMD's drivers lack it, 12-16).
fn pipeline_robustness_on(enabled: &[String], feats: &Feats) -> bool {
    feats.prob.pipeline_robustness == vk::TRUE
        && enabled.iter().any(|e| e == "VK_EXT_pipeline_robustness")
}

/// Whether a driver may be given programs that declare `MaximallyReconvergesKHR`.
///
/// Not AMD's own, whose compiler is LLPC (26.11.2 on an RX 9070 XT, 12-26): its pass "Lower CFG
/// merges" leaves values made in a loop and read after it
/// where they no longer dominate their reads. A later pass then reads a null pointer inside
/// `vkCreateGraphicsPipelines` (20 of the title's 24 pixel programs with the mode that were
/// tried; the other four compile from the same broken code). The same LLPC offline (Radeon GPU
/// Analyzer 2.15.1) does it for gfx11 and gfx12, valid SPIR-V included, and takes every one
/// without the mode. RADV has another compiler.
fn reconvergence_works(driver: vk::DriverId) -> bool {
    !matches!(
        driver,
        vk::DriverId::AMD_PROPRIETARY | vk::DriverId::AMD_OPEN_SOURCE
    )
}

/// The view descriptor sizes the resource heap's slots must hold
/// (`desc::heap::Heap::new`; NVIDIA's are 4 to 16 bytes, wider ones take
/// the wide slots of `desc::heap::wide`, up to `WIDE_MAX`), as
/// `(name, bytes)`.
pub fn heap_descriptor_sizes(
    p: &vk::PhysicalDeviceDescriptorBufferPropertiesEXT<'_>,
) -> [(&'static str, usize); 7] {
    [
        ("sampledImage", p.sampled_image_descriptor_size),
        ("storageImage", p.storage_image_descriptor_size),
        ("uniformTexelBuffer", p.uniform_texel_buffer_descriptor_size),
        ("storageTexelBuffer", p.storage_texel_buffer_descriptor_size),
        ("uniformBuffer", p.uniform_buffer_descriptor_size),
        ("storageBuffer", p.storage_buffer_descriptor_size),
        (
            "accelerationStructure",
            p.acceleration_structure_descriptor_size,
        ),
    ]
}

/// Whether a depth format is a sampled depth attachment on the card
/// (optimal tiling): what the title's depth targets need.
fn sampled_depth_attachment(
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
    f: vk::Format,
) -> bool {
    // SAFETY: plain query.
    let fp = unsafe { instance.get_physical_device_format_properties(pdev, f) };
    fp.optimal_tiling_features.contains(
        vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT | vk::FormatFeatureFlags::SAMPLED_IMAGE,
    )
}

/// AMD blocker 2: whether the title's D24S8 is made as D32S8 on this card
/// (`fmt::d24s8_as_d32s8`): the card lacks D24S8 as a sampled depth
/// attachment and has D32S8, or `VICTORY_VK_FORCE_D32S8=1` and it has D32S8.
fn d24s8_fallback(instance: &ash::Instance, pdev: vk::PhysicalDevice) -> bool {
    let d24 = sampled_depth_attachment(instance, pdev, vk::Format::D24_UNORM_S8_UINT);
    let d32 = sampled_depth_attachment(instance, pdev, vk::Format::D32_SFLOAT_S8_UINT);
    let forced = crate::fmt::force_d32s8();
    if forced && !d32 {
        eprintln!(
            "victory-vk: VICTORY_VK_FORCE_D32S8=1 but D32_SFLOAT_S8_UINT is no sampled depth attachment here: fallback off"
        );
    }
    crate::fmt::wants_d24s8_fallback(forced, d24, d32)
}

/// What an AMD (or any non-NVIDIA) card lacks of the backend's NVIDIA
/// shape, printed once at device creation (12-16 audit): the fixed
/// extensions it has not, the descriptor sizes the resource heap's slots
/// must hold, and depth formats the title's targets map to.
fn compat_report(
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
    props: &vk::PhysicalDeviceProperties,
    enabled: &[String],
    feats: &Feats,
) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        let name = props
            .device_name_as_c_str()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let missing: Vec<&str> = WANTED
            .iter()
            .copied()
            .filter(|n| !enabled.iter().any(|e| e == n))
            .collect();
        let mut db = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut db);
        // SAFETY: a plain query into a valid chain.
        unsafe { instance.get_physical_device_properties2(pdev, &mut p2) };
        let sizes = heap_descriptor_sizes(&db);
        let widest = sizes.iter().map(|s| s.1).max().unwrap_or(0);
        let robust = [
            ("robustUniformTexelBuffer", db.robust_uniform_texel_buffer_descriptor_size),
            ("robustStorageTexelBuffer", db.robust_storage_texel_buffer_descriptor_size),
            ("robustUniformBuffer", db.robust_uniform_buffer_descriptor_size),
            ("robustStorageBuffer", db.robust_storage_buffer_descriptor_size),
        ];
        let depth = |f: vk::Format| {
            // SAFETY: plain query.
            let fp = unsafe { instance.get_physical_device_format_properties(pdev, f) };
            fp.optimal_tiling_features
                .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
        };
        let d24s8 = depth(vk::Format::D24_UNORM_S8_UINT);
        let x8d24 = depth(vk::Format::X8_D24_UNORM_PACK32);
        let d32s8 = depth(vk::Format::D32_SFLOAT_S8_UINT);
        let mut v13 = vk::PhysicalDeviceVulkan13Properties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut v13);
        // SAFETY: a plain query into a valid chain.
        unsafe { instance.get_physical_device_properties2(pdev, &mut p2) };
        tracing::warn!(
            vendor = format_args!("{:#06x}", props.vendor_id),
            device = %name,
            missing = ?missing,
            sizes = ?sizes,
            robust_sizes = ?robust,
            widest_view_descriptor = widest,
            offset_alignment = db.descriptor_buffer_offset_alignment,
            max_resource_bindings = db.max_resource_descriptor_buffer_bindings,
            d24s8_attachment = d24s8,
            x8d24_attachment = x8d24,
            d32s8_attachment = d32s8,
            d24s8_fallback = crate::fmt::d24s8_as_d32s8(),
            subgroup = ?(v13.min_subgroup_size, v13.max_subgroup_size),
            pipeline_robustness = pipeline_robustness_on(enabled, feats),
            "vk: not an NVIDIA card: compatibility report"
        );
        eprintln!(
            "victory-vk: not an NVIDIA card ({name}, vendor {:#06x}): the backend is verified on NVIDIA only",
            props.vendor_id
        );
        eprintln!("victory-vk:   fixed extensions it lacks: {missing:?}");
        eprintln!(
            "victory-vk:   view descriptor sizes {sizes:?}, robust {robust:?}, offset alignment {}",
            db.descriptor_buffer_offset_alignment
        );
        if widest > crate::desc::heap::WIDE_MAX {
            eprintln!(
                "victory-vk:   BLOCKER: the resource heap's slots hold at most {} bytes; this card's widest view descriptor is {widest} bytes, so the heap cannot be made",
                crate::desc::heap::WIDE_MAX
            );
        } else if widest > 16 {
            eprintln!(
                "victory-vk:   wide heap slots: the widest view descriptor is {widest} bytes (NVIDIA's are at most 16), so the heap keeps wide shadows (desc::heap::wide) and the card's descriptor writers stay off"
            );
        }
        if crate::fmt::d24s8_as_d32s8() {
            eprintln!(
                "victory-vk:   D24S8 fallback active: D24_UNORM_S8_UINT attachment {d24s8} (X8_D24 {x8d24}); the title's 24-bit depth targets (DXGI 44-47) are D32_SFLOAT_S8_UINT images (fmt.rs)"
            );
        } else if !d24s8 {
            eprintln!(
                "victory-vk:   BLOCKER: D24_UNORM_S8_UINT is no depth attachment here (X8_D24 {x8d24}, D32_SFLOAT_S8_UINT {d32s8}); the title's 24-bit depth targets map to it (fmt.rs) and D32_SFLOAT_S8_UINT can't stand in"
            );
        }
    });
}

/// The resource descriptor buffers a recording binds at once: the heap and the
/// bounded root views' set (D3, main 12-02).
pub const MIN_RESOURCE_DESCRIPTOR_BUFFER_BINDINGS: u32 = 2;

/// The card's `maxResourceDescriptorBufferBindings` (0 when the query fails).
pub fn max_resource_descriptor_buffer_bindings(
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
) -> u32 {
    let mut props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
    // SAFETY: a plain query into a valid chain.
    unsafe { instance.get_physical_device_properties2(pdev, &mut p2) };
    props.max_resource_descriptor_buffer_bindings
}

#[derive(Default)]
pub struct Options {
    /// Also turn on VK_EXT_descriptor_heap (and its feature).
    pub heap: bool,
    /// Extensions, features and queues beyond the fixed set (empty: none;
    /// [`extra`]). Anything the card lacks fails `new` with
    /// [`extra::REFUSED`].
    pub extra: extra::Extra,
    /// Wave B (`VICTORY_HDR`): also turn on `VK_EXT_swapchain_colorspace`
    /// (instance) and `VK_EXT_hdr_metadata` (device) where present, for an
    /// HDR10 swapchain. Outside [`WANTED`] and off by default, so an SDR
    /// run's fixed set (and the shader cache it keys) is unchanged; a run
    /// that asks for HDR (and its `victory warm --vk`, made with the same
    /// settings) has its own set.
    pub hdr: bool,
}

impl Device {
    /// The first discrete card, with the validation layer if `VICTORY_VK_VVL=1`.
    pub fn new(o: Options) -> Result<Device, String> {
        Self::new_inner(o, false)
    }

    /// Like [`Device::new`], but also enables `VK_EXT_device_generated_commands`
    /// if the physical device supports it (without touching [`WANTED`] or
    /// production shader caches).
    pub fn new_with_dgc(o: Options) -> Result<Device, String> {
        Self::new_inner(o, true)
    }

    fn new_inner(o: Options, force_dgc: bool) -> Result<Device, String> {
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
        // r1k: the address binding report goes to a messenger of its own.
        let addr_report = crate::addr_report::on();
        if addr_report && !vvl {
            inst_exts.push(ash::ext::debug_utils::NAME.as_ptr());
        }
        // VK_KHR_swapchain needs VK_KHR_surface on the instance (VUID 01840).
        // SAFETY: plain query.
        let inst_have: BTreeSet<String> =
            unsafe { entry.enumerate_instance_extension_properties(None) }
                .map_err(|e| e.to_string())?
                .iter()
                .filter_map(|e| {
                    e.extension_name_as_c_str()
                        .ok()
                        .map(|n| n.to_string_lossy().into_owned())
                })
                .collect();
        let mut surface = false;
        for &name in
            std::iter::once(&ash::khr::surface::NAME).chain(crate::platform::surface_extensions())
        {
            let n = name.to_string_lossy();
            if inst_have.contains(n.as_ref()) && !inst_exts.contains(&name.as_ptr()) {
                inst_exts.push(name.as_ptr());
                surface |= name == ash::khr::surface::NAME;
            }
        }
        // When flips reach the screen (`present_timing`): the surface is
        // asked through this one. Only where there can be a window.
        let surface_caps2 = surface
            && !crate::platform::surface_extensions().is_empty()
            && inst_have.contains(
                ash::khr::get_surface_capabilities2::NAME
                    .to_string_lossy()
                    .as_ref(),
            );
        if surface_caps2 {
            inst_exts.push(ash::khr::get_surface_capabilities2::NAME.as_ptr());
        }
        // Wave B: HDR10 swapchains need VK_EXT_swapchain_colorspace (only
        // when HDR is asked for, so an SDR run's instance is as before).
        let swapchain_colorspace = o.hdr
            && surface
            && inst_have.contains(
                ash::ext::swapchain_colorspace::NAME
                    .to_string_lossy()
                    .as_ref(),
            );
        if swapchain_colorspace {
            inst_exts.push(ash::ext::swapchain_colorspace::NAME.as_ptr());
        }
        // `Options::extra`'s instance extensions (DLSS), each one the loader has.
        let lacking = extra::missing(&o.extra.instance_exts, &|n| inst_have.contains(n));
        if !lacking.is_empty() {
            return Err(format!(
                "{} the Vulkan loader has no instance extension {}",
                extra::REFUSED,
                lacking.join(", ")
            ));
        }
        let extra_inst: Vec<CString> = o
            .extra
            .instance_exts
            .iter()
            .filter_map(|n| CString::new(n.as_str()).ok())
            .collect();
        for name in &extra_inst {
            if !inst_exts.iter().any(|&p| {
                // SAFETY: every entry is a NUL-terminated static or `extra_inst` name.
                let have = unsafe { CStr::from_ptr(p) };
                have == name.as_c_str()
            }) {
                inst_exts.push(name.as_ptr());
            }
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
        // r1k: made before the device, so its own bindings are reported too.
        let addr_messenger = if addr_report {
            crate::addr_report::start();
            let du = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let ci = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::VERBOSE
                        | vk::DebugUtilsMessageSeverityFlagsEXT::INFO
                        | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                        | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
                )
                .message_type(vk::DebugUtilsMessageTypeFlagsEXT::DEVICE_ADDRESS_BINDING)
                .pfn_user_callback(Some(crate::addr_report::on_binding));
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
        let gpu_name = props
            .device_name_as_c_str()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let api_str = format!(
            "{}.{}.{}",
            vk::api_version_major(props.api_version),
            vk::api_version_minor(props.api_version),
            vk::api_version_patch(props.api_version),
        );
        let mut driver = vk::DriverId::default();
        let driver_label = if props.api_version >= vk::API_VERSION_1_2 {
            let mut drv = vk::PhysicalDeviceDriverProperties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut drv);
            // SAFETY: a plain query into a valid chain (core since Vulkan 1.2).
            unsafe { instance.get_physical_device_properties2(pdev, &mut p2) };
            driver = drv.driver_id;
            let name = drv
                .driver_name_as_c_str()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            let info = drv
                .driver_info_as_c_str()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            match (name.is_empty(), info.is_empty()) {
                (false, false) => format!("{name} ({info})"),
                (false, true) => name,
                (true, false) => info,
                (true, true) => format!("{:#x}", props.driver_version),
            }
        } else {
            format!("{:#x}", props.driver_version)
        };
        let vram_mb: u64 = (0..mem.memory_heap_count as usize)
            .filter(|&i| {
                mem.memory_heaps[i]
                    .flags
                    .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
            })
            .map(|i| mem.memory_heaps[i].size >> 20)
            .sum();
        tracing::info!(
            gpu = %gpu_name,
            vendor = format_args!("{:#06x}", props.vendor_id),
            device = format_args!("{:#06x}", props.device_id),
            kind = ?props.device_type,
            vulkan = %api_str,
            driver = %driver_label,
            driver_raw = format_args!("{:#x}", props.driver_version),
            vram_mb,
            devices = pdevs.len(),
            "vk: physical device selected"
        );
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
        // D3: the resource heap and the bounded root views' set are two
        // resource descriptor buffers (`HeapAddrs::bind_all`).
        if has("VK_EXT_descriptor_buffer") {
            let n = max_resource_descriptor_buffer_bindings(&instance, pdev);
            if n < MIN_RESOURCE_DESCRIPTOR_BUFFER_BINDINGS {
                return Err(format!(
                    "unsupported: maxResourceDescriptorBufferBindings is {n}, \
                     the backend needs {MIN_RESOURCE_DESCRIPTOR_BUFFER_BINDINGS} \
                     (the heap and the bounded root views)"
                ));
            }
        }
        let mut have_feats = Box::<Feats>::default();
        let head = have_feats.link(&has, o.heap);
        // SAFETY: a valid chain of out structures.
        unsafe {
            instance.get_physical_device_features2(
                pdev,
                &mut *(head as *mut vk::PhysicalDeviceFeatures2<'static>),
            )
        };
        let mut feats = Feats::allowed(&have_feats);
        // `Options::extra`'s features (DLSS), each one the card has.
        extra::apply_features(&mut feats, &have_feats, &o.extra)?;
        let lacking = extra::missing(&o.extra.device_exts, &has);
        if !lacking.is_empty() {
            return Err(format!(
                "{} the card has no device extension {}",
                extra::REFUSED,
                lacking.join(", ")
            ));
        }
        let dropped_features = Feats::dropped(&have_feats, &feats);
        let head = feats.link(&has, o.heap);
        let mut enabled: Vec<String> = WANTED
            .iter()
            .filter(|n| has(n))
            .filter(|n| surface || **n != "VK_KHR_swapchain")
            .map(|s| (*s).to_owned())
            .collect();
        if o.heap && has("VK_EXT_descriptor_heap") {
            enabled.push("VK_EXT_descriptor_heap".into());
        }
        // Wave B (`Options::hdr` only; outside `WANTED`): an HDR10
        // swapchain's metadata (`device::present`).
        if swapchain_colorspace
            && has("VK_EXT_hdr_metadata")
            && enabled.iter().any(|e| e == "VK_KHR_swapchain")
        {
            enabled.push("VK_EXT_hdr_metadata".into());
        }
        // r1k (`VICTORY_VK_ADDR_REPORT=1` only; outside `WANTED`, so the
        // fixed set the caches key on is unchanged without it).
        let report = addr_report && has("VK_EXT_device_address_binding_report");
        if report {
            enabled.push("VK_EXT_device_address_binding_report".into());
        }
        let mut report_feat = vk::PhysicalDeviceAddressBindingReportFeaturesEXT::default()
            .report_address_binding(true);
        let memreport = std::env::var("VICTORY_VK_MEMREPORT").is_ok_and(|v| v == "1")
            && has("VK_EXT_device_memory_report");
        if memreport {
            enabled.push("VK_EXT_device_memory_report".into());
        }
        let pipe_stats = std::env::var("VICTORY_VK_PIPE_STATS").is_ok_and(|v| v == "1")
            && has("VK_KHR_pipeline_executable_properties");
        if pipe_stats {
            enabled.push("VK_KHR_pipeline_executable_properties".into());
        }
        // `VK_EXT_device_generated_commands` (gated behind `VICTORY_VK_DGC=1`
        // or `Device::new_with_dgc`; outside `WANTED` so production cache stays
        // untouched until Kill-Test 3 passes).
        let want_dgc = (force_dgc || crate::dgc::env_requested()) && has(crate::dgc::EXT_NAME);
        let mut dgc_feat = crate::dgc::DeviceGeneratedCommandsFeaturesEXT::default();
        let dgc_on = if want_dgc {
            let mut f2 = vk::PhysicalDeviceFeatures2::default();
            f2.p_next = (&raw mut dgc_feat).cast();
            // SAFETY: plain query into a valid chain.
            unsafe { instance.get_physical_device_features2(pdev, &mut f2) };
            dgc_feat.p_next = std::ptr::null_mut();
            if dgc_feat.device_generated_commands == vk::TRUE {
                enabled.push(crate::dgc::EXT_NAME.into());
                true
            } else {
                false
            }
        } else {
            false
        };
        // H28: the card's timestamps against the host clock, for the card
        // timeline's gap attribution (`list::card_gap`): only with card time
        // on and a timeline asked for (outside `WANTED`).
        let calib = crate::list::card_gap::calibration_ext(&has);
        if let Some(n) = calib {
            enabled.push(n.into());
        }
        // When each flip reached the screen (`present_timing`; outside
        // `WANTED`), where the card has it.
        let timing = if enabled.iter().any(|e| e == "VK_KHR_swapchain") {
            crate::present_timing::extensions(&instance, pdev, &has, surface_caps2)
        } else {
            &[]
        };
        for n in timing {
            if !enabled.iter().any(|e| e == n) {
                enabled.push((*n).into());
            }
        }
        // `Options::extra`'s device extensions (outside `WANTED`: empty by
        // default, so the fixed set the caches key on is unchanged).
        for n in &o.extra.device_exts {
            if !enabled.iter().any(|e| e == n) {
                enabled.push(n.clone());
            }
        }
        // And those only where the card has them (present metering).
        for n in &o.extra.optional_device_exts {
            if has(n) && !enabled.iter().any(|e| e == n) {
                enabled.push(n.clone());
            }
        }
        // AMD blocker 2 (12-16): the title's D24S8 (DXGI 44-47) on
        // D32_SFLOAT_S8_UINT where the card has no D24S8 depth attachment
        // (AMD), or with `VICTORY_VK_FORCE_D32S8=1`; and its depth bias in
        // D24's units through VK_EXT_depth_bias_control (outside `WANTED`,
        // so an NVIDIA card's fixed set and pipelines are unchanged).
        let fallback = d24s8_fallback(&instance, pdev);
        crate::fmt::set_d24s8_as_d32s8(fallback);
        let mut bias_feat = vk::PhysicalDeviceDepthBiasControlFeaturesEXT::default();
        let bias_ctl = if fallback && has("VK_EXT_depth_bias_control") {
            let mut have = vk::PhysicalDeviceDepthBiasControlFeaturesEXT::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut have);
            // SAFETY: a plain query into a valid chain.
            unsafe { instance.get_physical_device_features2(pdev, &mut f2) };
            let exact = have.depth_bias_exact == vk::TRUE;
            // The float representation first (exact by definition), else
            // the forced-unorm one (`shader::pipeline::depth_bias_constant`).
            let pick = if have.float_representation == vk::TRUE {
                Some(true)
            } else if have.least_representable_value_force_unorm_representation == vk::TRUE {
                Some(false)
            } else {
                None
            };
            (have.depth_bias_control == vk::TRUE)
                .then_some(pick)
                .flatten()
                .map(|float| crate::shader::pipeline::D24Bias { float, exact })
        } else {
            None
        };
        if let Some(b) = bias_ctl {
            enabled.push("VK_EXT_depth_bias_control".into());
            bias_feat = bias_feat
                .depth_bias_control(true)
                .float_representation(b.float)
                .least_representable_value_force_unorm_representation(!b.float)
                .depth_bias_exact(b.exact);
        }
        if fallback {
            tracing::warn!(
                forced = crate::fmt::force_d32s8(),
                depth_bias_control_ext = has("VK_EXT_depth_bias_control"),
                depth_bias = ?bias_ctl,
                "vk: D24S8 fallback on: DXGI 44-47 are D32_SFLOAT_S8_UINT images"
            );
            let bias = match bias_ctl {
                Some(b) => format!(
                    "yes (VK_EXT_depth_bias_control, {} representation, {})",
                    if b.float { "float" } else { "forced-unorm" },
                    if b.exact { "exact" } else { "not exact" }
                ),
                None if has("VK_EXT_depth_bias_control") => "no (VK_EXT_depth_bias_control \
                     without the float or forced-unorm representation: a constant bias scales \
                     with the depth's exponent, as on any D32 target)"
                    .into(),
                None => "no (no VK_EXT_depth_bias_control: a constant bias scales with the \
                     depth's exponent, as on any D32 target)"
                    .into(),
            };
            eprintln!(
                "victory-vk: D24S8 fallback on (forced {}): DXGI 44-47 made as D32_SFLOAT_S8_UINT; depth bias in D24 units: {bias}",
                crate::fmt::force_d32s8(),
            );
        }
        let mut pipe_stats_feat =
            vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default()
                .pipeline_executable_info(true);
        let names: Vec<CString> = enabled
            .iter()
            .map(|n| CString::new(n.as_str()).unwrap())
            .collect();
        let name_ptrs: Vec<*const c_char> = names.iter().map(|n| n.as_ptr()).collect();
        // Wave 10D: the queue layout of `VICTORY_VK_QUEUE_MODE` (default
        // single_gr: one GR queue, the copy lane on the copy family, the
        // background compute queue on the compute-only family at priority
        // 0.0; `queues` module notes).
        let mode = queues::Mode::from_env();
        let mut plan =
            queues::Queues::plan(&instance, pdev, mode).map_err(|e| format!("queues: {e}"))?;
        let family = plan.family;
        // `Options::extra`'s queues (DLSS), after the backend's own in the
        // graphics family and the compute timeline's family.
        let extra_queues = {
            // SAFETY: plain query.
            let families = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
            let count = |f: u32| families.get(f as usize).map_or(0, |p| p.queue_count);
            let g = extra::add_queues(
                &mut plan.create,
                family,
                o.extra.graphics_queues,
                count(family),
            )?;
            let cf = plan.compute.0;
            let c = extra::add_queues(&mut plan.create, cf, o.extra.compute_queues, count(cf))?;
            extra::ExtraQueues {
                graphics: (family, g),
                compute: (cf, c),
            }
        };
        tracing::info!(
            mode = mode.name(),
            graphics = ?plan.graphics,
            compute = ?plan.compute,
            transfer = ?plan.transfer,
            background = ?plan.background,
            present = ?plan.present,
            ring = ?plan.ring,
            binds = ?plan.binds,
            "vk: queue layout (VICTORY_VK_QUEUE_MODE)"
        );
        eprintln!(
            "victory-vk: queue mode {} (graphics {:?}, compute {:?}, transfer {:?}, background {:?}, present {:?}, ring {:?})",
            mode.name(),
            plan.graphics,
            plan.compute,
            plan.transfer,
            plan.background,
            plan.present,
            plan.ring
        );
        let qci: Vec<vk::DeviceQueueCreateInfo> = plan
            .create
            .iter()
            .map(|(f, prio)| {
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(*f)
                    .queue_priorities(prio)
            })
            .collect();
        let mut dci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qci)
            .enabled_extension_names(&name_ptrs);
        dci.p_next = head;
        // Run 1118: Aftermath wrote no crash dump for our device. Its dumps need
        // the diagnostics config at device creation, not only the feature.
        // Asked for with `VICTORY_VK_AFTERMATH=1` only: debug info and
        // resource tracking slow every pipeline compile (run 1119, with it
        // on through breadcrumbs: 50 recordings waited over 1 s for a
        // pipeline, against 31 in run 1118).
        let env_on = |k: &str| std::env::var(k).is_ok_and(|v| v == "1");
        // Not ENABLE_SHADER_ERROR_REPORTING: it makes a store through a null
        // descriptor (valid with nullDescriptor, and what D3D12 allows) lose
        // the device (vk_gpu_a_store_through_a_null_heap_slot_is_dropped, then
        // every later test, with it on).
        let mut dcfg = vk::DeviceDiagnosticsConfigCreateInfoNV::default().flags(
            vk::DeviceDiagnosticsConfigFlagsNV::ENABLE_SHADER_DEBUG_INFO
                | vk::DeviceDiagnosticsConfigFlagsNV::ENABLE_RESOURCE_TRACKING,
        );
        let aftermath = has("VK_NV_device_diagnostics_config")
            && feats.diag.diagnostics_config != 0
            && env_on("VICTORY_VK_AFTERMATH");
        if aftermath {
            dcfg.p_next = head;
            dci.p_next = (&raw const dcfg).cast();
            eprintln!("victory-vk: diagnostics config on (Aftermath crash dumps)");
        }
        // Main 12-03 (runs 1192-1193: ~3 GB of the card's use not ours):
        // `VICTORY_VK_MEMREPORT=1` asks the driver for every allocation it
        // makes (`crate::vram::driver_report`). Outside `WANTED`.
        let mut mr_feat =
            vk::PhysicalDeviceDeviceMemoryReportFeaturesEXT::default().device_memory_report(true);
        let mut mr_ci = vk::DeviceDeviceMemoryReportCreateInfoEXT::default()
            .pfn_user_callback(Some(crate::vram::driver_report));
        if memreport {
            mr_feat.p_next = dci.p_next as *mut c_void;
            mr_ci.p_next = (&raw const mr_feat).cast();
            dci.p_next = (&raw const mr_ci).cast();
            eprintln!("victory-vk: device memory report on");
        }
        if report {
            report_feat.p_next = dci.p_next as *mut c_void;
            dci.p_next = (&raw const report_feat).cast();
            eprintln!("victory-vk: address binding report on (fault addresses are named)");
        } else if addr_report {
            eprintln!(
                "victory-vk: VICTORY_VK_ADDR_REPORT=1 but the device has no VK_EXT_device_address_binding_report"
            );
        }
        if pipe_stats {
            pipe_stats_feat.p_next = dci.p_next as *mut c_void;
            dci.p_next = (&raw const pipe_stats_feat).cast();
            eprintln!("victory-vk: pipeline executable properties on (VICTORY_VK_PIPE_STATS=1)");
        }
        if bias_ctl.is_some() {
            bias_feat.p_next = dci.p_next as *mut c_void;
            dci.p_next = (&raw const bias_feat).cast();
        }
        // DLSS Frame Generation (victory-gpu `streamline::fg`): when its
        // extras ask for `VK_NV_present_metering`, its feature is turned on
        // too (`crate::fg`; not in ash 0.38, defined there by hand).
        let mut meter_feat = crate::fg::PresentMeteringFeatures::new(true);
        if enabled.iter().any(|e| e == crate::fg::PRESENT_METERING_EXT) {
            meter_feat.p_next = dci.p_next as *mut c_void;
            dci.p_next = (&raw const meter_feat).cast();
        }
        let (mut id2_feat, mut timing_feat) = crate::present_timing::features();
        if !timing.is_empty() {
            id2_feat.p_next = dci.p_next as *mut c_void;
            timing_feat.p_next = (&raw mut id2_feat).cast();
            dci.p_next = (&raw const timing_feat).cast();
        }
        if dgc_on {
            dgc_feat.p_next = dci.p_next as *mut c_void;
            dci.p_next = (&raw const dgc_feat).cast();
        }
        // SAFETY: valid create info; the feature chain lives in `feats`, the
        // diagnostics config in `dcfg`, both alive for the call.
        let device = unsafe { instance.create_device(pdev, &dci, None) }.map_err(|e| {
            tracing::error!(
                error = %e,
                gpu = %gpu_name,
                vulkan = %api_str,
                driver = %driver_label,
                mode = mode.name(),
                extensions = enabled.len(),
                enabled = ?enabled,
                "vk: vkCreateDevice failed"
            );
            format!("device: {e}")
        })?;
        // Wave 17B: barriers and timestamps on command buffers of the
        // compute-only family lose their graphics-only stages (`cq`), before
        // any pool is made or the device is cloned.
        let device = if plan.compute.0 != plan.family {
            eprintln!(
                "victory-vk: async_compute: compute timeline on family {} (barrier guard on)",
                plan.compute.0
            );
            cq::install(device, plan.compute.0)
        } else {
            device
        };
        if let Some(n) = calib {
            crate::list::card_gap::set_calibrator(&instance, &device, n);
        }
        let present_timing = if timing.is_empty() {
            None
        } else {
            crate::present_timing::Timing::load(&entry, &instance, &device)
        };
        let dgc = if dgc_on {
            crate::dgc::Dgc::load(
                &instance,
                pdev,
                &device,
                dgc_feat.dynamic_generated_pipeline_layout == vk::TRUE,
            )
        } else {
            None
        };
        let dgc_exec_sets = match dgc {
            Some(d) if crate::dgc::dgc_mode() == crate::dgc::DgcMode::Full => {
                Some(std::sync::Arc::new(crate::dgc::DgcExecSets::new(d)))
            }
            _ => None,
        };
        let queues = queues::Queues::get(&device, &plan);
        let queue = queues.graphics;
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
        let crumbs = (on("VK_NV_device_diagnostic_checkpoints")
            && std::env::var("VICTORY_VK_BREADCRUMBS").is_ok_and(|v| v == "1"))
        .then(|| ash::nv::device_diagnostic_checkpoints::Device::new(&instance, &device));
        if crumbs.is_some() {
            eprintln!("victory-vk: breadcrumbs on (a checkpoint per draw and dispatch)");
        }
        let pipe_exec = on("VK_KHR_pipeline_executable_properties")
            .then(|| ash::khr::pipeline_executable_properties::Device::new(&instance, &device));
        let push_desc = on("VK_KHR_push_descriptor")
            .then(|| ash::khr::push_descriptor::Device::new(&instance, &device));
        let hdr_metadata = on("VK_EXT_hdr_metadata")
            .then(|| ash::ext::hdr_metadata::Device::new(&instance, &device));
        if o.hdr {
            tracing::info!(
                swapchain_colorspace,
                hdr_metadata = hdr_metadata.is_some(),
                "vk: HDR10 output asked for (VICTORY_HDR): VK_EXT_swapchain_colorspace and VK_EXT_hdr_metadata where present"
            );
        }
        tracing::info!(
            maintenance8 = on("VK_KHR_maintenance8") && feats.maint8.maintenance8 == vk::TRUE,
            push_descriptor = push_desc.is_some(),
            "vk: Wave 18A extensions (depth twins without a buffer between)"
        );
        tracing::info!(
            extension = on("VK_EXT_image_compression_control"),
            feature = feats.compress.image_compression_control == vk::TRUE,
            "vk: VK_EXT_image_compression_control (alias pool targets without compression, VICTORY_VK_ALIAS_NO_DCC)"
        );
        // AMD (12-16): a card without VK_EXT_pipeline_robustness gets no
        // per-stage robustness structure (`shader::pipeline::WithRobustness`);
        // its stages keep the device-wide robustBufferAccess(2).
        let pipeline_robustness = pipeline_robustness_on(&enabled, &feats);
        crate::shader::pipeline::set_pipeline_robustness(pipeline_robustness);
        crate::shader::pipeline::set_d24_bias(bias_ctl);
        if !pipeline_robustness {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::info!(
                    "vk: no VK_EXT_pipeline_robustness: every stage keeps the device-wide robustBufferAccess2 (no per-stage robustness)"
                );
                eprintln!(
                    "victory-vk: no VK_EXT_pipeline_robustness: every stage keeps the device-wide robustBufferAccess2"
                );
            });
        }
        if props.vendor_id != NVIDIA {
            compat_report(&instance, pdev, &props, &enabled, &feats);
        }
        crate::sync::set_fault_source(crate::sync::FaultSource {
            device: device.clone(),
            fault: (on("VK_EXT_device_fault") && feats.fault.device_fault != 0)
                .then(|| ash::ext::device_fault::Device::new(&instance, &device)),
            crumbs: crumbs.clone().map(|c| {
                (
                    c,
                    [
                        ("graphics", queues.graphics),
                        ("compute", queues.compute),
                        ("transfer", queues.transfer),
                    ],
                )
            }),
        });
        let read_feats = crate::list::indirect_vis::Feats {
            descriptor_buffer: dbuf.is_some(),
            accel: feats.accel.acceleration_structure != 0,
            ray_query: feats.ray_query.ray_query != 0,
        };
        Ok(Device {
            entry,
            instance,
            pdev,
            device,
            family,
            queue,
            queues,
            transfer_queue: Mutex::new(()),
            compute_queue: Mutex::new(()),
            ring_queue: Mutex::new(()),
            bind_queue: Mutex::new(()),
            props,
            driver,
            mem,
            exts,
            enabled,
            feats,
            dropped_features,
            vvl,
            messenger,
            addr_messenger,
            pool,
            read_feats,
            dbuf,
            so,
            accel,
            host_mem,
            crumbs,
            pipe_exec,
            push_desc,
            swapchain_colorspace,
            hdr_metadata,
            present_timing,
            dgc,
            dgc_exec_sets,
            extra: o.extra,
            extra_queues,
        })
    }

    pub fn has(&self, ext: &str) -> bool {
        self.exts.contains(ext)
    }

    /// `VK_EXT_pipeline_robustness` is on with its feature: pipelines chain
    /// a per-stage [`crate::shader::pipeline::robustness`]. False on AMD's
    /// drivers (12-16): every stage keeps the device-wide robustness.
    pub fn pipeline_robustness(&self) -> bool {
        pipeline_robustness_on(&self.enabled, &self.feats)
    }

    /// Wave 18A: `VK_KHR_maintenance8` is on with its feature: a depth or
    /// stencil aspect copies straight to and from a colour image of its size
    /// (`vkCmdCopyImage`; D16 <-> R16, D32 and D24 <-> R32, S8 <-> R8).
    /// False on a card or driver without it (the copies go through a buffer).
    pub fn has_maintenance8(&self) -> bool {
        self.feats.maint8.maintenance8 == vk::TRUE
            && self.enabled.iter().any(|e| e == "VK_KHR_maintenance8")
    }

    /// `VK_KHR_shader_maximal_reconvergence` is on with its feature, in a driver whose compiler
    /// survives it ([`reconvergence_works`]): a pixel program may ask for its helper lanes to take
    /// part in subgroup operations.
    pub fn maximal_reconvergence(&self) -> bool {
        reconvergence_works(self.driver)
            && self.feats.reconverge.shader_maximal_reconvergence == vk::TRUE
            && self
                .enabled
                .iter()
                .any(|e| e == "VK_KHR_shader_maximal_reconvergence")
    }

    /// Wave 10D: `info` made `CONCURRENT` over the graphics family and the
    /// copy lane's family when they differ (a buffer the copy lane copies:
    /// the sparse pool, the staging slabs); unchanged (`EXCLUSIVE`) when the
    /// copy lane is on the graphics family. `families` holds the indices for
    /// as long as `info` is used.
    pub fn share_copy_lane<'a>(
        &self,
        info: vk::BufferCreateInfo<'a>,
        families: &'a mut [u32; 3],
    ) -> vk::BufferCreateInfo<'a> {
        match self.queues.share() {
            Some(f) => {
                let n = f.as_slice().len();
                families[..n].copy_from_slice(f.as_slice());
                info.sharing_mode(vk::SharingMode::CONCURRENT)
                    .queue_family_indices(&families[..n])
            }
            None => info,
        }
    }

    /// Wave 17B: `info` (a buffer the copy lane does not copy) made
    /// `CONCURRENT` over every family in use when the compute timeline has
    /// a family of its own (`Queues::share_title`); unchanged otherwise.
    pub fn share_buffer<'a>(
        &self,
        info: vk::BufferCreateInfo<'a>,
        families: &'a mut [u32; 3],
    ) -> vk::BufferCreateInfo<'a> {
        match self.queues.share_title() {
            Some(f) => {
                let n = f.as_slice().len();
                families[..n].copy_from_slice(f.as_slice());
                info.sharing_mode(vk::SharingMode::CONCURRENT)
                    .queue_family_indices(&families[..n])
            }
            None => info,
        }
    }

    /// Wave 17B: `info` made `CONCURRENT` over the graphics and compute
    /// families when they differ (`Queues::share_images`); unchanged
    /// (`EXCLUSIVE`) otherwise.
    pub fn share_image<'a>(
        &self,
        info: vk::ImageCreateInfo<'a>,
        families: &'a mut [u32; 3],
    ) -> vk::ImageCreateInfo<'a> {
        match self.queues.share_images() {
            Some(f) => {
                let n = f.as_slice().len();
                families[..n].copy_from_slice(f.as_slice());
                info.sharing_mode(vk::SharingMode::CONCURRENT)
                    .queue_family_indices(&families[..n])
            }
            None => info,
        }
    }

    /// Whether the alias pool's targets are made with compression off
    /// (`VkImageCompressionControlEXT`, `VK_IMAGE_COMPRESSION_DISABLED_EXT`):
    /// `VICTORY_VK_ALIAS_NO_DCC` (on; `=0` off) and a device with
    /// `VK_EXT_image_compression_control` enabled and its feature on.
    ///
    /// Why (alias fix, 12-08): two images on one pool tile share its bytes
    /// but not the card's per-image compression state, so a target reading
    /// or blending over tiles another target wrote reads them through stale
    /// compression state (16x8 / 32x16 blocks, runs 1616-1643). Without
    /// compression there is no such state, only bytes. The 5070 Ti (driver
    /// 621.40) does not have the extension, and its `HOST_TRANSFER` usage
    /// (which the spec ties to compression) is refused with
    /// `SPARSE_BINDING` (`ERROR_FORMAT_NOT_SUPPORTED`, every pooled
    /// format): there this is `false` and the takeover discards stay the
    /// fix.
    pub fn alias_no_dcc(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let wanted =
            *ON.get_or_init(|| std::env::var("VICTORY_VK_ALIAS_NO_DCC").map_or(true, |v| v != "0"));
        wanted
            && self
                .enabled
                .iter()
                .any(|e| e == "VK_EXT_image_compression_control")
            && self.feats.compress.image_compression_control == vk::TRUE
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
    #[track_caller]
    pub fn buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        want: vk::MemoryPropertyFlags,
    ) -> Result<Buf, String> {
        self.buffer_on(size, usage, want, false)
    }

    /// Track 3 (`VICTORY_VK_INPUT_VRAM`, on; `=0` / `off`: host memory, as
    /// before): card memory the CPU maps (ReBAR) for the inputs of our own
    /// small prelude passes, which the CPU only writes: the true Arch A
    /// staging ring (`VICTORY_VK_STAGE_VRAM=0` keeps just it in host
    /// memory), parameters, shapes and dictionary, the B4 op ring and the
    /// clamp tables. Read from host memory, each of these passes waits on
    /// PCIe round trips (nsys ns3: shader reads of system memory sit in the
    /// issue-under-5 % samples). `None` (no ReBAR heap over 256 MiB, the
    /// switch off, or no room): the caller's host allocation. `=force` also
    /// takes a small (256 MiB) BAR heap: for card tests of these paths on a
    /// card without ReBAR (t3).
    #[track_caller]
    pub(crate) fn shader_input(&self, size: u64, site: &'static str) -> Option<Buf> {
        // 0: off, 1: explicit on (ReBAR), 2: force (any mapped card heap), 3: default (ReBAR unless tight VRAM).
        static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let mode = *MODE.get_or_init(|| match std::env::var("VICTORY_VK_INPUT_VRAM") {
            Ok(v) if v.trim() == "0" || v.trim().eq_ignore_ascii_case("off") => 0,
            Ok(v) if v.trim() == "1" || v.trim().eq_ignore_ascii_case("on") => 1,
            Ok(v) if v.trim().eq_ignore_ascii_case("force") => 2,
            _ => 3,
        });
        if mode == 0
            || (mode == 3 && crate::mem::tight_vram())
            || ((mode == 1 || mode == 3) && !crate::list::rv_ring::has_rebar(&self.mem))
        {
            return None;
        }
        use vk::MemoryPropertyFlags as M;
        let b = self
            .buffer(
                size,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                M::DEVICE_LOCAL | M::HOST_VISIBLE | M::HOST_COHERENT,
            )
            .ok()?;
        crate::vram::mapped_input(b.memory, site);
        eprintln!(
            "victory-vk: shader_input_vram=true {site} ({} KB)",
            size >> 10
        );
        tracing::info!(
            site,
            kb = size >> 10,
            "vk: shader input in card memory (VICTORY_VK_INPUT_VRAM)"
        );
        Some(b)
    }

    /// [`Device::buffer`], shared with the copy lane
    /// ([`Device::share_copy_lane`]; Wave 10D).
    #[track_caller]
    pub fn buffer_copy_lane(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        want: vk::MemoryPropertyFlags,
    ) -> Result<Buf, String> {
        self.buffer_on(size, usage, want, true)
    }

    #[track_caller]
    fn buffer_on(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        want: vk::MemoryPropertyFlags,
        copy_lane: bool,
    ) -> Result<Buf, String> {
        let d = &self.device;
        let mut share = [0u32; 3];
        let bci = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
        let bci = if copy_lane {
            self.share_copy_lane(bci, &mut share)
        } else {
            self.share_buffer(bci, &mut share)
        };
        // SAFETY: valid create info.
        let buffer = unsafe { d.create_buffer(&bci, None) }.map_err(|e| e.to_string())?;
        // SAFETY: our buffer.
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        let Some(ty) = self.memory_type(req.memory_type_bits, want) else {
            // SAFETY: no binding or uses yet.
            unsafe { d.destroy_buffer(buffer, None) };
            return Err(format!("no memory type {want:?}"));
        };
        let props = self.mem.memory_types[ty as usize].property_flags;
        let device_local = props.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
        let host_visible = props.contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut prio = vk::MemoryPriorityAllocateInfoEXT::default()
            .priority(crate::vram::priority(crate::vram::Site::Buffer).unwrap_or(0.5));
        let mut ai = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(ty)
            .push_next(&mut flags);
        if device_local
            && self.feats.priority.memory_priority != 0
            && crate::vram::priority(crate::vram::Site::Buffer).is_some()
        {
            ai = ai.push_next(&mut prio);
        }
        // SAFETY: valid allocate info.
        let memory = unsafe { d.allocate_memory(&ai, None) }.map_err(|e| {
            // SAFETY: the buffer is unbound.
            unsafe { d.destroy_buffer(buffer, None) };
            e.to_string()
        })?;
        let cleanup = |e: vk::Result| {
            // SAFETY: neither object has escaped or been submitted.
            unsafe {
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
            }
            e.to_string()
        };
        // SAFETY: fresh buffer and memory.
        unsafe { d.bind_buffer_memory(buffer, memory, 0) }.map_err(cleanup)?;
        let mapped = if host_visible {
            // SAFETY: host-visible memory of ours.
            unsafe { d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
                .map_err(cleanup)? as *mut u8
        } else {
            std::ptr::null_mut()
        };
        crate::vram::sys_made(
            &self.mem,
            ty,
            memory,
            req.size,
            crate::vram::SysSite::At(std::panic::Location::caller()),
        );
        if !host_visible {
            crate::vram::made(crate::vram::Site::Buffer, req.size);
        }
        // SAFETY: a buffer with device-address usage.
        let address = unsafe {
            d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        };
        if !mapped.is_null() {
            crate::mem::hostmem::host_buf(size, true);
            crate::mem::hostmem::host_buf_site(buffer, size, Some(std::panic::Location::caller()));
        }
        Ok(Buf {
            buffer,
            memory,
            mapped,
            address,
            size,
        })
    }

    pub fn free(&self, b: &Buf) {
        crate::vram::sys_freed(b.memory);
        if !b.mapped.is_null() {
            crate::mem::hostmem::host_buf(b.size, false);
            crate::mem::hostmem::host_buf_site(b.buffer, b.size, None);
        } else {
            crate::vram::freed(crate::vram::Site::Buffer, b.size);
        }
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

    /// Makes every write before visible to the host (tests read mapped or
    /// imported memory after `once`).
    pub fn host_read_barrier(&self, cb: vk::CommandBuffer) {
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        // SAFETY: recording command buffer.
        unsafe {
            self.device
                .cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb))
        };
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
        if self.props.vendor_id == NVIDIA {
            format!("{}.{:02}", v >> 22, (v >> 14) & 0xff)
        } else {
            format!("{v:#x}")
        }
    }
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
mod tests {
    use super::{Feats, WANTED};
    use crate::testkit::Kit;
    use ash::vk;

    /// The device comes up VVL-clean with the allowlist, the surface rule and
    /// the frozen extension set; prints what the card has that the allowlist
    /// leaves off.
    #[test]
    fn vk_gpu_device_is_vvl_clean_with_the_allowlist() {
        let Some(k) = Kit::for_test() else { return };
        let d = &k.dev;
        eprintln!(
            "{} ({}): enabled {:?}",
            d.props
                .device_name_as_c_str()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
            d.driver_version(),
            d.enabled
        );
        eprintln!("features the card has, left off: {:?}", d.dropped_features);
        // Outside the frozen set: the descriptor heap, and the flips' times
        // where there can be a window.
        let timed = crate::present_timing::EXTENSIONS;
        for n in &d.enabled {
            assert!(
                super::WANTED.contains(&n.as_str())
                    || n == "VK_EXT_descriptor_heap"
                    || (cfg!(windows) && timed.contains(&n.as_str())),
                "{n}"
            );
        }
        let on = |n: &&str| d.enabled.iter().any(|e| e == n);
        assert_eq!(
            d.present_timing.is_some(),
            timed.iter().all(on),
            "the flips' times are loaded where their extensions are on"
        );
        assert_eq!(d.feats.v12.timeline_semaphore, 1);
        assert_eq!(d.feats.v12.buffer_device_address, 1);
        // D3: robustBufferAccess2 is on, and with it core robustBufferAccess
        // (VUID-VkPhysicalDeviceRobustness2FeaturesKHR-robustBufferAccess2-04000);
        // only the stages that ask for it are robust: every pipeline sets
        // each stage's behaviour (pipeline robustness, WP-21).
        assert_eq!(d.feats.core.features.robust_buffer_access, 1);
        assert_eq!(d.feats.robust2.robust_buffer_access2, 1);
        // Per-stage robustness where the card has VK_EXT_pipeline_robustness
        // (NVIDIA); AMD's drivers lack it (12-16): then nothing is chained
        // and the stages keep the device-wide robustness.
        assert_eq!(
            d.pipeline_robustness(),
            d.has("VK_EXT_pipeline_robustness"),
            "pipeline robustness is on exactly where the card has it"
        );
        assert_eq!(
            crate::shader::pipeline::pipeline_robustness(),
            d.pipeline_robustness()
        );
        if d.props.vendor_id == super::NVIDIA {
            assert_eq!(d.feats.prob.pipeline_robustness, 1);
        }
        // D3: the heap and the root views' set are two resource buffers.
        assert!(
            super::max_resource_descriptor_buffer_bindings(&d.instance, d.pdev)
                >= super::MIN_RESOURCE_DESCRIPTOR_BUFFER_BINDINGS
        );
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_cpu_image_compression_control_is_allowed_and_chained_only_with_its_extension() {
        // Alias fix (12-08): the feature is on where the card has it, and its
        // structure joins the feature chain only with the extension.
        let mut have = Box::<Feats>::default();
        have.compress.image_compression_control = vk::TRUE;
        let on = Feats::allowed(&have);
        assert_eq!(on.compress.image_compression_control, vk::TRUE);
        assert!(Feats::dropped(&have, &on).is_empty());
        let chained = |f: &mut Feats, with: bool| {
            let has = move |n: &str| with && n == "VK_EXT_image_compression_control";
            let mut p = f.link(&has, false) as *const vk::BaseOutStructure<'static>;
            let want = (&raw const f.compress).cast::<vk::BaseOutStructure<'static>>();
            let mut found = false;
            while !p.is_null() {
                found |= p == want;
                // SAFETY: `link` chained `f`'s own structures.
                p = unsafe { (*p).p_next }.cast_const();
            }
            found
        };
        let mut f = Box::<Feats>::default();
        assert!(chained(&mut f, true));
        assert!(!chained(&mut f, false));
        assert!(WANTED.contains(&"VK_EXT_image_compression_control"));
    }

    #[test]
    fn vk_cpu_pipeline_robustness_needs_the_extension_and_its_feature() {
        // AMD (12-16): no VK_EXT_pipeline_robustness, so the structure is
        // never chained (its feature stays 0: `link` leaves it out).
        let ext = |on: bool| -> Vec<String> {
            if on {
                vec!["VK_EXT_pipeline_robustness".into()]
            } else {
                Vec::new()
            }
        };
        let mut f = Box::<Feats>::default();
        assert!(!super::pipeline_robustness_on(&ext(true), &f));
        f.prob.pipeline_robustness = vk::TRUE;
        assert!(super::pipeline_robustness_on(&ext(true), &f));
        assert!(!super::pipeline_robustness_on(&ext(false), &f));
        // Without the extension the feature structure is not in the chain.
        let mut g = Box::<Feats>::default();
        let none = |_: &str| false;
        let mut p = g.link(&none, false) as *const vk::BaseOutStructure<'static>;
        let want = (&raw const g.prob).cast::<vk::BaseOutStructure<'static>>();
        while !p.is_null() {
            assert_ne!(p, want);
            // SAFETY: `link` chained `g`'s own structures.
            p = unsafe { (*p).p_next }.cast_const();
        }
    }

    #[test]
    fn vk_cpu_amds_own_compiler_is_never_asked_for_maximal_reconvergence() {
        use vk::DriverId as D;
        for d in [D::AMD_PROPRIETARY, D::AMD_OPEN_SOURCE] {
            assert!(!super::reconvergence_works(d), "{d:?}");
        }
        for d in [
            D::NVIDIA_PROPRIETARY,
            D::MESA_RADV,
            D::INTEL_PROPRIETARY_WINDOWS,
            D::default(),
        ] {
            assert!(super::reconvergence_works(d), "{d:?}");
        }
    }

    #[test]
    fn vk_cpu_heap_descriptor_sizes_name_every_view_type() {
        // The compat report's widest view descriptor: AMD's 32-byte images
        // pass 16 bytes (the heap's wide slots hold them).
        let mut p = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        p.sampled_image_descriptor_size = 32;
        p.storage_image_descriptor_size = 32;
        p.uniform_buffer_descriptor_size = 16;
        p.storage_buffer_descriptor_size = 16;
        p.uniform_texel_buffer_descriptor_size = 16;
        p.storage_texel_buffer_descriptor_size = 16;
        p.acceleration_structure_descriptor_size = 16;
        let s = super::heap_descriptor_sizes(&p);
        assert_eq!(s.iter().map(|x| x.1).max(), Some(32));
        assert_eq!(s.len(), 7);
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: everything the probes made is gone; tear down in order.
        unsafe {
            let _ = self.device.device_wait_idle();
            // The card-base stock's buffers of this device (kept per device;
            // the card is done with them after the wait).
            crate::mem::cardbase::drain_stock(&self.device);
            // The class B detile pipeline of this device, if one was made.
            crate::tex::destroy_gpu_detiler(&self.device);
            if let Some(sets) = self.dgc_exec_sets.take() {
                sets.destroy();
            }
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            if let Some((du, m)) = self.messenger.take() {
                du.destroy_debug_utils_messenger(m, None);
            }
            if let Some((du, m)) = self.addr_messenger.take() {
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
    #[allow(clippy::mut_from_ref)]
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
