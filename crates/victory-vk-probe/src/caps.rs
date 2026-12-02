//! V0.1: what the card and driver offer: extensions, features, descriptor
//! sizes and limits, memory heaps and budget, sparse and ray-tracing limits.

use ash::vk;

use crate::ctx::{Ctx, DescriptorHeapProperties};
use crate::report;

/// Extensions the plan names (present or not, each reported).
pub const PLAN_EXTS: &[&str] = &[
    "VK_EXT_descriptor_heap",
    "VK_EXT_descriptor_buffer",
    "VK_EXT_mutable_descriptor_type",
    "VK_EXT_shader_object",
    "VK_EXT_graphics_pipeline_library",
    "VK_KHR_dynamic_rendering",
    "VK_EXT_external_memory_host",
    "VK_KHR_buffer_device_address",
    "VK_EXT_memory_budget",
    "VK_EXT_map_memory_placed",
    "VK_KHR_acceleration_structure",
    "VK_KHR_ray_query",
    "VK_KHR_ray_tracing_pipeline",
    "VK_KHR_ray_tracing_position_fetch",
    "VK_EXT_robustness2",
    "VK_EXT_extended_dynamic_state3",
    "VK_EXT_mesh_shader",
    "VK_KHR_maintenance5",
    "VK_KHR_maintenance6",
    "VK_KHR_maintenance7",
    "VK_KHR_maintenance8",
    "VK_KHR_maintenance9",
    "VK_KHR_timeline_semaphore",
    "VK_KHR_synchronization2",
    "VK_KHR_win32_keyed_mutex",
    "VK_KHR_external_memory_win32",
    "VK_EXT_pageable_device_local_memory",
    "VK_EXT_memory_priority",
    "VK_NV_device_diagnostic_checkpoints",
    "VK_NV_device_diagnostics_config",
    "VK_EXT_device_fault",
    "VK_EXT_image_compression_control",
    "VK_KHR_shader_maximal_reconvergence",
    "VK_KHR_shader_subgroup_rotate",
    "VK_EXT_shader_replicated_composites",
    "VK_KHR_cooperative_matrix",
    "VK_NV_raw_access_chains",
];

/// NVIDIA-only (and newer) ray-tracing extensions worth a note.
fn rt_extra(name: &str) -> bool {
    (name.starts_with("VK_NV_")
        && [
            "ray",
            "acceleration",
            "cluster",
            "micromap",
            "partitioned",
            "swept",
            "invocation_reorder",
            "motion",
        ]
        .iter()
        .any(|k| name.contains(k)))
        || name == "VK_EXT_opacity_micromap"
        || name == "VK_EXT_ray_tracing_invocation_reorder"
}

pub fn run(c: &Ctx) {
    let p = &c.props;
    report(
        "device",
        c.props
            .device_name_as_c_str()
            .map_or("?".into(), |n| n.to_string_lossy().into_owned()),
    );
    report("driver", c.driver_version());
    report(
        "api",
        format!(
            "{}.{}.{}",
            vk::api_version_major(p.api_version),
            vk::api_version_minor(p.api_version),
            vk::api_version_patch(p.api_version)
        ),
    );
    report("extensions.count", c.exts.len());
    for e in PLAN_EXTS {
        report(&format!("ext.{e}"), c.has(e));
    }
    let extra: Vec<&str> = c
        .exts
        .iter()
        .map(String::as_str)
        .filter(|e| rt_extra(e))
        .collect();
    report("ext.rt_extra", extra.join(" "));
    if let Ok(path) = std::env::var("VK_PROBE_EXT_LIST") {
        let _ = std::fs::write(path, c.exts.iter().cloned().collect::<Vec<_>>().join("\n"));
    }
    report("enabled", c.enabled.join(" "));

    let f = &c.feats;
    let b = |v: vk::Bool32| v != 0;
    report("feat.bufferDeviceAddress", b(f.v12.buffer_device_address));
    report("feat.timelineSemaphore", b(f.v12.timeline_semaphore));
    report(
        "feat.descriptorIndexing.runtimeArray",
        b(f.v12.runtime_descriptor_array),
    );
    report(
        "feat.descriptorIndexing.sampledNonUniform",
        b(f.v12.shader_sampled_image_array_non_uniform_indexing),
    );
    report("feat.scalarBlockLayout", b(f.v12.scalar_block_layout));
    report("feat.vulkanMemoryModel", b(f.v12.vulkan_memory_model));
    report("feat.shaderFloat16", b(f.v12.shader_float16));
    report("feat.shaderInt8", b(f.v12.shader_int8));
    report("feat.shaderInt16", b(f.core.features.shader_int16));
    report("feat.shaderInt64", b(f.core.features.shader_int64));
    report("feat.shaderFloat64", b(f.core.features.shader_float64));
    report(
        "feat.storageBuffer16BitAccess",
        b(f.v11.storage_buffer16_bit_access),
    );
    report("feat.dynamicRendering", b(f.v13.dynamic_rendering));
    report("feat.synchronization2", b(f.v13.synchronization2));
    report("feat.maintenance4", b(f.v13.maintenance4));
    report("feat.subgroupSizeControl", b(f.v13.subgroup_size_control));
    report("feat.computeFullSubgroups", b(f.v13.compute_full_subgroups));
    report(
        "feat.demoteToHelper",
        b(f.v13.shader_demote_to_helper_invocation),
    );
    report("feat.sparseBinding", b(f.core.features.sparse_binding));
    report(
        "feat.sparseResidencyBuffer",
        b(f.core.features.sparse_residency_buffer),
    );
    report(
        "feat.sparseResidencyImage2D",
        b(f.core.features.sparse_residency_image2_d),
    );
    report(
        "feat.sparseResidencyAliased",
        b(f.core.features.sparse_residency_aliased),
    );
    report("feat.geometryShader", b(f.core.features.geometry_shader));
    report("feat.depthBounds", b(f.core.features.depth_bounds));
    report("feat.dualSrcBlend", b(f.core.features.dual_src_blend));
    report(
        "feat.storageImageReadWithoutFormat",
        b(f.core.features.shader_storage_image_read_without_format),
    );
    report("feat.descriptorBuffer", b(f.dbuf.descriptor_buffer));
    report(
        "feat.descriptorBufferPushDescriptors",
        b(f.dbuf.descriptor_buffer_push_descriptors),
    );
    report(
        "feat.descriptorBufferImageLayoutIgnored",
        b(f.dbuf.descriptor_buffer_image_layout_ignored),
    );
    report(
        "feat.mutableDescriptorType",
        b(f.mutable.mutable_descriptor_type),
    );
    report("feat.shaderObject", b(f.shader_object.shader_object));
    report(
        "feat.graphicsPipelineLibrary",
        b(f.gpl.graphics_pipeline_library),
    );
    report(
        "feat.accelerationStructure",
        b(f.accel.acceleration_structure),
    );
    report("feat.rayQuery", b(f.ray_query.ray_query));
    report("feat.nullDescriptor", b(f.robust2.null_descriptor));
    report("feat.meshShader", b(f.mesh.mesh_shader));
    report("feat.taskShader", b(f.mesh.task_shader));
    report(
        "feat.eds3.depthClampEnable",
        b(f.eds3.extended_dynamic_state3_depth_clamp_enable),
    );
    report(
        "feat.eds3.colorBlendEnable",
        b(f.eds3.extended_dynamic_state3_color_blend_enable),
    );
    report(
        "feat.eds3.colorWriteMask",
        b(f.eds3.extended_dynamic_state3_color_write_mask),
    );
    report("feat.maintenance5", b(f.maint5.maintenance5));

    // Properties.
    let mut dbuf = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
    let mut sub = vk::PhysicalDeviceSubgroupProperties::default();
    let mut ssc = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut v12 = vk::PhysicalDeviceVulkan12Properties::default();
    let mut host = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
    let mut accel = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
    let mut mesh = vk::PhysicalDeviceMeshShaderPropertiesEXT::default();
    let mut gpl = vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::default();
    let mut heap = DescriptorHeapProperties::default();
    let mut chain: Vec<*mut std::ffi::c_void> = vec![
        (&raw mut sub).cast(),
        (&raw mut ssc).cast(),
        (&raw mut v12).cast(),
    ];
    if c.has("VK_EXT_descriptor_buffer") {
        chain.push((&raw mut dbuf).cast());
    }
    if c.has("VK_EXT_external_memory_host") {
        chain.push((&raw mut host).cast());
    }
    if c.has("VK_KHR_acceleration_structure") {
        chain.push((&raw mut accel).cast());
    }
    if c.has("VK_EXT_mesh_shader") {
        chain.push((&raw mut mesh).cast());
    }
    if c.has("VK_EXT_graphics_pipeline_library") {
        chain.push((&raw mut gpl).cast());
    }
    if c.has("VK_EXT_descriptor_heap") {
        chain.push((&raw mut heap).cast());
    }
    for w in chain.windows(2) {
        // SAFETY: out structures, sType/pNext first.
        unsafe { (*(w[0] as *mut vk::BaseOutStructure<'static>)).p_next = w[1].cast() };
    }
    let mut p2 = vk::PhysicalDeviceProperties2::default();
    p2.p_next = chain[0];
    // SAFETY: a valid chain.
    unsafe { c.instance.get_physical_device_properties2(c.pdev, &mut p2) };
    let l = &p2.properties.limits;
    report("limit.maxPushConstantsSize", l.max_push_constants_size);
    report("limit.maxBoundDescriptorSets", l.max_bound_descriptor_sets);
    report(
        "limit.maxPerStageDescriptorSampledImages",
        l.max_per_stage_descriptor_sampled_images,
    );
    report(
        "limit.maxPerStageDescriptorUpdateAfterBindSampledImages",
        v12.max_per_stage_descriptor_update_after_bind_sampled_images,
    );
    report(
        "limit.maxDescriptorSetUpdateAfterBindSampledImages",
        v12.max_descriptor_set_update_after_bind_sampled_images,
    );
    report(
        "limit.maxDescriptorSetUpdateAfterBindStorageBuffers",
        v12.max_descriptor_set_update_after_bind_storage_buffers,
    );
    report(
        "limit.maxDescriptorSetUpdateAfterBindSamplers",
        v12.max_descriptor_set_update_after_bind_samplers,
    );
    report(
        "limit.maxUpdateAfterBindDescriptorsInAllPools",
        v12.max_update_after_bind_descriptors_in_all_pools,
    );
    report(
        "limit.sparseAddressSpaceSize_GiB",
        l.sparse_address_space_size >> 30,
    );
    report("limit.bufferImageGranularity", l.buffer_image_granularity);
    report(
        "limit.maxMemoryAllocationCount",
        l.max_memory_allocation_count,
    );
    report(
        "limit.minStorageBufferOffsetAlignment",
        l.min_storage_buffer_offset_alignment,
    );
    report("limit.timestampPeriod_ns", l.timestamp_period);
    report("subgroup.size", sub.subgroup_size);
    report(
        "subgroup.minmax",
        format!("{}-{}", ssc.min_subgroup_size, ssc.max_subgroup_size),
    );
    report("subgroup.ops", format!("{:?}", sub.supported_operations));
    report("subgroup.stages", format!("{:?}", sub.supported_stages));
    report(
        "denorm.f32",
        format!(
            "{:?} preserve={} flush={}",
            v12.denorm_behavior_independence,
            v12.shader_denorm_preserve_float32,
            v12.shader_denorm_flush_to_zero_float32
        ),
    );
    if c.has("VK_EXT_descriptor_buffer") {
        report(
            "dbuf.sampledImageDescriptorSize",
            dbuf.sampled_image_descriptor_size,
        );
        report(
            "dbuf.storageImageDescriptorSize",
            dbuf.storage_image_descriptor_size,
        );
        report("dbuf.samplerDescriptorSize", dbuf.sampler_descriptor_size);
        report(
            "dbuf.combinedImageSamplerDescriptorSize",
            dbuf.combined_image_sampler_descriptor_size,
        );
        report(
            "dbuf.uniformTexelBufferDescriptorSize",
            dbuf.uniform_texel_buffer_descriptor_size,
        );
        report(
            "dbuf.storageTexelBufferDescriptorSize",
            dbuf.storage_texel_buffer_descriptor_size,
        );
        report(
            "dbuf.uniformBufferDescriptorSize",
            dbuf.uniform_buffer_descriptor_size,
        );
        report(
            "dbuf.storageBufferDescriptorSize",
            dbuf.storage_buffer_descriptor_size,
        );
        report(
            "dbuf.accelerationStructureDescriptorSize",
            dbuf.acceleration_structure_descriptor_size,
        );
        report(
            "dbuf.descriptorBufferOffsetAlignment",
            dbuf.descriptor_buffer_offset_alignment,
        );
        report(
            "dbuf.maxDescriptorBufferBindings",
            dbuf.max_descriptor_buffer_bindings,
        );
        report(
            "dbuf.maxResourceDescriptorBufferBindings",
            dbuf.max_resource_descriptor_buffer_bindings,
        );
        report(
            "dbuf.maxSamplerDescriptorBufferBindings",
            dbuf.max_sampler_descriptor_buffer_bindings,
        );
        report(
            "dbuf.maxEmbeddedImmutableSamplers",
            dbuf.max_embedded_immutable_samplers,
        );
        report(
            "dbuf.maxResourceDescriptorBufferRange_MiB",
            dbuf.max_resource_descriptor_buffer_range >> 20,
        );
        report(
            "dbuf.maxSamplerDescriptorBufferRange_KiB",
            dbuf.max_sampler_descriptor_buffer_range >> 10,
        );
        report(
            "dbuf.resourceDescriptorBufferAddressSpaceSize_MiB",
            dbuf.resource_descriptor_buffer_address_space_size >> 20,
        );
        report(
            "dbuf.samplerDescriptorBufferAddressSpaceSize_MiB",
            dbuf.sampler_descriptor_buffer_address_space_size >> 20,
        );
        report(
            "dbuf.bufferlessPushDescriptors",
            dbuf.bufferless_push_descriptors != 0,
        );
        report(
            "dbuf.allowSamplerImageViewPostSubmitCreation",
            dbuf.allow_sampler_image_view_post_submit_creation != 0,
        );
        // How many image descriptors fit the largest resource range.
        if dbuf.sampled_image_descriptor_size > 0 {
            report(
                "dbuf.imageSlotsInMaxRange",
                dbuf.max_resource_descriptor_buffer_range
                    / dbuf.sampled_image_descriptor_size as u64,
            );
        }
    }
    if c.has("VK_EXT_descriptor_heap") {
        report("heap.props", format!("{heap:?}").replace("\n", " "));
    }
    if c.has("VK_EXT_external_memory_host") {
        report(
            "host.minImportedHostPointerAlignment",
            host.min_imported_host_pointer_alignment,
        );
    }
    if c.has("VK_KHR_acceleration_structure") {
        report("as.maxInstanceCount", accel.max_instance_count);
        report("as.maxGeometryCount", accel.max_geometry_count);
        report("as.maxPrimitiveCount", accel.max_primitive_count);
        report(
            "as.minScratchOffsetAlignment",
            accel.min_acceleration_structure_scratch_offset_alignment,
        );
    }
    if c.has("VK_EXT_mesh_shader") {
        report("mesh.maxOutputVertices", mesh.max_mesh_output_vertices);
        report("mesh.maxOutputPrimitives", mesh.max_mesh_output_primitives);
        report(
            "mesh.maxWorkGroupInvocations",
            mesh.max_mesh_work_group_invocations,
        );
    }
    if c.has("VK_EXT_graphics_pipeline_library") {
        report(
            "gpl.fastLinking",
            gpl.graphics_pipeline_library_fast_linking != 0,
        );
        report(
            "gpl.independentInterpolationDecoration",
            gpl.graphics_pipeline_library_independent_interpolation_decoration != 0,
        );
    }

    // Memory heaps, types and budget.
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut m2 = vk::PhysicalDeviceMemoryProperties2::default();
    if c.has("VK_EXT_memory_budget") {
        m2 = m2.push_next(&mut budget);
    }
    // SAFETY: valid chain.
    unsafe {
        c.instance
            .get_physical_device_memory_properties2(c.pdev, &mut m2)
    };
    let mp = m2.memory_properties;
    for h in 0..mp.memory_heap_count as usize {
        report(
            &format!("heap{h}"),
            format!(
                "{} MiB {:?} budget {} MiB usage {} MiB",
                mp.memory_heaps[h].size >> 20,
                mp.memory_heaps[h].flags,
                budget.heap_budget[h] >> 20,
                budget.heap_usage[h] >> 20
            ),
        );
    }
    for t in 0..mp.memory_type_count as usize {
        report(
            &format!("memtype{t}"),
            format!(
                "heap {} {:?}",
                mp.memory_types[t].heap_index, mp.memory_types[t].property_flags
            ),
        );
    }
    // Sparse image support for the formats a texture pool would use.
    for (name, fmt) in [
        ("rgba8", vk::Format::R8G8B8A8_UNORM),
        ("bc7", vk::Format::BC7_UNORM_BLOCK),
        ("r32f", vk::Format::R32_SFLOAT),
    ] {
        // SAFETY: plain query.
        let sp = unsafe {
            c.instance
                .get_physical_device_sparse_image_format_properties(
                    c.pdev,
                    fmt,
                    vk::ImageType::TYPE_2D,
                    vk::SampleCountFlags::TYPE_1,
                    vk::ImageUsageFlags::SAMPLED,
                    vk::ImageTiling::OPTIMAL,
                )
        };
        report(
            &format!("sparse_image.{name}"),
            sp.first().map_or("none".into(), |s| {
                format!("{:?} {:?}", s.image_granularity, s.flags)
            }),
        );
    }
}
