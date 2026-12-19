//! What a caller asks of the device beyond the fixed set ([`super::WANTED`],
//! [`super::Feats::allowed`]): instance and device extensions, Vulkan 1.2 and
//! 1.3 features by their Vulkan names, and queues of its own. Empty by
//! default, so the device (and NVIDIA's shader-cache key, M0) is as before.
//!
//! The one user is DLSS (`VICTORY_DLSS=1`, victory-gpu's `streamline`):
//! Streamline's manual-hooking integration leaves the instance, the device
//! and the queues to the host, which asks `slGetFeatureRequirements` what
//! they need (`VK_NVX_binary_import`, `VK_NVX_image_view_handle`, ...).
//! Turning these on changes the driver's shader-cache key: a run with DLSS
//! warms its shaders once more.
//!
//! Anything asked for that the card or the loader does not have fails
//! [`super::Device::new`] with an error starting [`REFUSED`], so the caller
//! can make the device again without the extras.

use ash::vk;

/// The start of every error [`super::Device::new`] gives for an extra the
/// card does not have.
pub const REFUSED: &str = "extra refused:";

/// Extensions, features and queues on top of the fixed set.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Extra {
    pub instance_exts: Vec<String>,
    pub device_exts: Vec<String>,
    /// `VkPhysicalDeviceVulkan12Features` members by their Vulkan names
    /// (`timelineSemaphore`, `bufferDeviceAddress`, ...).
    pub features12: Vec<String>,
    /// `VkPhysicalDeviceVulkan13Features` members by their Vulkan names.
    pub features13: Vec<String>,
    /// Queues of the graphics family made after the backend's own.
    pub graphics_queues: u32,
    /// Queues of the compute timeline's family made after the backend's own.
    pub compute_queues: u32,
    /// Device extensions enabled only where the card has them (never a
    /// refusal): DLSS Frame Generation's `VK_NV_present_metering`.
    pub optional_device_exts: Vec<String>,
}

impl Extra {
    pub fn is_empty(&self) -> bool {
        *self == Extra::default()
    }
}

/// Where the extra queues are: (family, index of the first one). With no
/// extra queues the index is where one would have been.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExtraQueues {
    pub graphics: (u32, u32),
    pub compute: (u32, u32),
}

/// The member of a Vulkan 1.2 feature structure named `name`.
pub fn feature12<'a>(
    f: &'a mut vk::PhysicalDeviceVulkan12Features<'static>,
    name: &str,
) -> Option<&'a mut vk::Bool32> {
    Some(match name {
        "samplerMirrorClampToEdge" => &mut f.sampler_mirror_clamp_to_edge,
        "drawIndirectCount" => &mut f.draw_indirect_count,
        "storageBuffer8BitAccess" => &mut f.storage_buffer8_bit_access,
        "uniformAndStorageBuffer8BitAccess" => &mut f.uniform_and_storage_buffer8_bit_access,
        "storagePushConstant8" => &mut f.storage_push_constant8,
        "shaderBufferInt64Atomics" => &mut f.shader_buffer_int64_atomics,
        "shaderSharedInt64Atomics" => &mut f.shader_shared_int64_atomics,
        "shaderFloat16" => &mut f.shader_float16,
        "shaderInt8" => &mut f.shader_int8,
        "descriptorIndexing" => &mut f.descriptor_indexing,
        "shaderInputAttachmentArrayDynamicIndexing" => {
            &mut f.shader_input_attachment_array_dynamic_indexing
        }
        "shaderUniformTexelBufferArrayDynamicIndexing" => {
            &mut f.shader_uniform_texel_buffer_array_dynamic_indexing
        }
        "shaderStorageTexelBufferArrayDynamicIndexing" => {
            &mut f.shader_storage_texel_buffer_array_dynamic_indexing
        }
        "shaderUniformBufferArrayNonUniformIndexing" => {
            &mut f.shader_uniform_buffer_array_non_uniform_indexing
        }
        "shaderSampledImageArrayNonUniformIndexing" => {
            &mut f.shader_sampled_image_array_non_uniform_indexing
        }
        "shaderStorageBufferArrayNonUniformIndexing" => {
            &mut f.shader_storage_buffer_array_non_uniform_indexing
        }
        "shaderStorageImageArrayNonUniformIndexing" => {
            &mut f.shader_storage_image_array_non_uniform_indexing
        }
        "shaderInputAttachmentArrayNonUniformIndexing" => {
            &mut f.shader_input_attachment_array_non_uniform_indexing
        }
        "shaderUniformTexelBufferArrayNonUniformIndexing" => {
            &mut f.shader_uniform_texel_buffer_array_non_uniform_indexing
        }
        "shaderStorageTexelBufferArrayNonUniformIndexing" => {
            &mut f.shader_storage_texel_buffer_array_non_uniform_indexing
        }
        "descriptorBindingUniformBufferUpdateAfterBind" => {
            &mut f.descriptor_binding_uniform_buffer_update_after_bind
        }
        "descriptorBindingSampledImageUpdateAfterBind" => {
            &mut f.descriptor_binding_sampled_image_update_after_bind
        }
        "descriptorBindingStorageImageUpdateAfterBind" => {
            &mut f.descriptor_binding_storage_image_update_after_bind
        }
        "descriptorBindingStorageBufferUpdateAfterBind" => {
            &mut f.descriptor_binding_storage_buffer_update_after_bind
        }
        "descriptorBindingUniformTexelBufferUpdateAfterBind" => {
            &mut f.descriptor_binding_uniform_texel_buffer_update_after_bind
        }
        "descriptorBindingStorageTexelBufferUpdateAfterBind" => {
            &mut f.descriptor_binding_storage_texel_buffer_update_after_bind
        }
        "descriptorBindingUpdateUnusedWhilePending" => {
            &mut f.descriptor_binding_update_unused_while_pending
        }
        "descriptorBindingPartiallyBound" => &mut f.descriptor_binding_partially_bound,
        "descriptorBindingVariableDescriptorCount" => {
            &mut f.descriptor_binding_variable_descriptor_count
        }
        "runtimeDescriptorArray" => &mut f.runtime_descriptor_array,
        "samplerFilterMinmax" => &mut f.sampler_filter_minmax,
        "scalarBlockLayout" => &mut f.scalar_block_layout,
        "imagelessFramebuffer" => &mut f.imageless_framebuffer,
        "uniformBufferStandardLayout" => &mut f.uniform_buffer_standard_layout,
        "shaderSubgroupExtendedTypes" => &mut f.shader_subgroup_extended_types,
        "separateDepthStencilLayouts" => &mut f.separate_depth_stencil_layouts,
        "hostQueryReset" => &mut f.host_query_reset,
        "timelineSemaphore" => &mut f.timeline_semaphore,
        "bufferDeviceAddress" => &mut f.buffer_device_address,
        "bufferDeviceAddressCaptureReplay" => &mut f.buffer_device_address_capture_replay,
        "bufferDeviceAddressMultiDevice" => &mut f.buffer_device_address_multi_device,
        "vulkanMemoryModel" => &mut f.vulkan_memory_model,
        "vulkanMemoryModelDeviceScope" => &mut f.vulkan_memory_model_device_scope,
        "vulkanMemoryModelAvailabilityVisibilityChains" => {
            &mut f.vulkan_memory_model_availability_visibility_chains
        }
        "shaderOutputViewportIndex" => &mut f.shader_output_viewport_index,
        "shaderOutputLayer" => &mut f.shader_output_layer,
        "subgroupBroadcastDynamicId" => &mut f.subgroup_broadcast_dynamic_id,
        _ => return None,
    })
}

/// The member of a Vulkan 1.3 feature structure named `name`.
pub fn feature13<'a>(
    f: &'a mut vk::PhysicalDeviceVulkan13Features<'static>,
    name: &str,
) -> Option<&'a mut vk::Bool32> {
    Some(match name {
        "robustImageAccess" => &mut f.robust_image_access,
        "inlineUniformBlock" => &mut f.inline_uniform_block,
        "descriptorBindingInlineUniformBlockUpdateAfterBind" => {
            &mut f.descriptor_binding_inline_uniform_block_update_after_bind
        }
        "pipelineCreationCacheControl" => &mut f.pipeline_creation_cache_control,
        "privateData" => &mut f.private_data,
        "shaderDemoteToHelperInvocation" => &mut f.shader_demote_to_helper_invocation,
        "shaderTerminateInvocation" => &mut f.shader_terminate_invocation,
        "subgroupSizeControl" => &mut f.subgroup_size_control,
        "computeFullSubgroups" => &mut f.compute_full_subgroups,
        "synchronization2" => &mut f.synchronization2,
        "shaderZeroInitializeWorkgroupMemory" => &mut f.shader_zero_initialize_workgroup_memory,
        "dynamicRendering" => &mut f.dynamic_rendering,
        "shaderIntegerDotProduct" => &mut f.shader_integer_dot_product,
        "maintenance4" => &mut f.maintenance4,
        _ => return None,
    })
}

/// Turns on in `on` every feature `extra` names, each only where `have` (the
/// card's) has it; the first one it does not have (or an unknown name) is
/// the error. Features already on stay on.
pub fn apply_features(
    on: &mut super::Feats,
    have: &super::Feats,
    extra: &Extra,
) -> Result<(), String> {
    for name in &extra.features12 {
        let mut h = have.v12;
        let has = feature12(&mut h, name).map(|v| *v);
        match (has, feature12(&mut on.v12, name)) {
            (Some(vk::TRUE), Some(slot)) => *slot = vk::TRUE,
            (Some(_), Some(_)) => {
                return Err(format!(
                    "{REFUSED} the card has no Vulkan 1.2 feature {name}"
                ));
            }
            _ => return Err(format!("{REFUSED} unknown Vulkan 1.2 feature {name}")),
        }
    }
    for name in &extra.features13 {
        let mut h = have.v13;
        let has = feature13(&mut h, name).map(|v| *v);
        match (has, feature13(&mut on.v13, name)) {
            (Some(vk::TRUE), Some(slot)) => *slot = vk::TRUE,
            (Some(_), Some(_)) => {
                return Err(format!(
                    "{REFUSED} the card has no Vulkan 1.3 feature {name}"
                ));
            }
            _ => return Err(format!("{REFUSED} unknown Vulkan 1.3 feature {name}")),
        }
    }
    Ok(())
}

/// The names in `wanted` that `have` lacks.
pub fn missing<'a>(wanted: &'a [String], have: &dyn Fn(&str) -> bool) -> Vec<&'a str> {
    wanted
        .iter()
        .map(String::as_str)
        .filter(|n| !have(n))
        .collect()
}

/// Adds `n` queues of `family` to a queue plan's `create` list (made with
/// priority 1.0 after the ones there); returns the index of the first. Fails
/// if the family has fewer queues than that.
pub fn add_queues(
    create: &mut Vec<(u32, Vec<f32>)>,
    family: u32,
    n: u32,
    family_count: u32,
) -> Result<u32, String> {
    let at = match create.iter().position(|(f, _)| *f == family) {
        Some(i) => i,
        None => {
            create.push((family, Vec::new()));
            create.len() - 1
        }
    };
    let first = create[at].1.len() as u32;
    if n == 0 {
        return Ok(first);
    }
    if first + n > family_count {
        return Err(format!(
            "{REFUSED} queue family {family} has {family_count} queues, {first} are taken and {n} more were asked for"
        ));
    }
    create[at].1.extend(std::iter::repeat_n(1.0, n as usize));
    Ok(first)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_extra_features_turn_on_only_what_the_card_has() {
        let mut have = Box::<super::super::Feats>::default();
        have.v12.timeline_semaphore = vk::TRUE;
        have.v12.buffer_device_address = vk::TRUE;
        have.v13.synchronization2 = vk::TRUE;
        let mut on = Box::<super::super::Feats>::default();
        let extra = Extra {
            features12: vec!["timelineSemaphore".into(), "bufferDeviceAddress".into()],
            features13: vec!["synchronization2".into()],
            ..Extra::default()
        };
        apply_features(&mut on, &have, &extra).unwrap();
        assert_eq!(on.v12.timeline_semaphore, vk::TRUE);
        assert_eq!(on.v12.buffer_device_address, vk::TRUE);
        assert_eq!(on.v13.synchronization2, vk::TRUE);
        assert_eq!(on.v12.shader_float16, vk::FALSE);
        let lacking = Extra {
            features12: vec!["shaderFloat16".into()],
            ..Extra::default()
        };
        assert!(
            apply_features(&mut on, &have, &lacking)
                .unwrap_err()
                .starts_with(REFUSED)
        );
        let unknown = Extra {
            features13: vec!["notAFeature".into()],
            ..Extra::default()
        };
        assert!(
            apply_features(&mut on, &have, &unknown)
                .unwrap_err()
                .starts_with(REFUSED)
        );
        assert!(Extra::default().is_empty());
        assert!(!extra.is_empty());
    }

    #[test]
    fn vk_cpu_extra_queues_follow_the_backends_own() {
        let mut create = vec![(0, vec![1.0]), (2, vec![0.0])];
        assert_eq!(add_queues(&mut create, 0, 2, 16), Ok(1));
        assert_eq!(create[0].1.len(), 3);
        assert_eq!(add_queues(&mut create, 0, 0, 16), Ok(3));
        assert_eq!(add_queues(&mut create, 1, 1, 2), Ok(0));
        assert_eq!(create[2], (1, vec![1.0]));
        assert!(
            add_queues(&mut create, 2, 8, 8)
                .unwrap_err()
                .starts_with(REFUSED)
        );
        let have = |n: &str| n == "VK_KHR_a";
        let wanted = vec!["VK_KHR_a".to_string(), "VK_NVX_b".to_string()];
        assert_eq!(missing(&wanted, &have), vec!["VK_NVX_b"]);
    }
}
