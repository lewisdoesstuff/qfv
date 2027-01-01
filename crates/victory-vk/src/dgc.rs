//! `VK_EXT_device_generated_commands` (extension 573, Vulkan 1.3.296+) bindings
//! and runtime wrapper.
//!
//! `ash = "0.38.0"` ships Vulkan 1.3.281 headers, which predate this extension.
//! All C-ABI structures, enums, bitflags, and device function pointers are
//! defined here following the same pattern as [`crate::present_timing`] and
//! [`crate::fg`].
//!
//! Production gating: `"VK_EXT_device_generated_commands"` is NOT yet in
//! [`crate::device::WANTED`] (to avoid a cold shader-cache re-warm before
//! Kill-Test 3 passes). It is enabled when `VICTORY_VK_DGC=1` or via
//! [`crate::device::Device::new_with_dgc`], returning `dev.dgc = None` cleanly
//! on non-DGC GPUs or when disabled.

use std::ffi::{CStr, c_void};

use ash::vk;

/// Extension name (`VK_EXT_device_generated_commands`, extension 573, rev 1).
pub const EXT_NAME: &str = "VK_EXT_device_generated_commands";
pub const EXT_NAME_C: &CStr = c"VK_EXT_device_generated_commands";

// ── VkStructureType values (extension 573, base 1_000_572_000) ──────────────

pub const ST_FEATURES: i32 = 1_000_572_000;
pub const ST_PROPERTIES: i32 = 1_000_572_001;
pub const ST_MEMORY_REQUIREMENTS_INFO: i32 = 1_000_572_002;
pub const ST_INDIRECT_EXECUTION_SET_CREATE_INFO: i32 = 1_000_572_003;
pub const ST_GENERATED_COMMANDS_INFO: i32 = 1_000_572_004;
pub const ST_INDIRECT_COMMANDS_LAYOUT_CREATE_INFO: i32 = 1_000_572_006;
pub const ST_INDIRECT_COMMANDS_LAYOUT_TOKEN: i32 = 1_000_572_007;
pub const ST_WRITE_INDIRECT_EXECUTION_SET_PIPELINE: i32 = 1_000_572_008;
pub const ST_WRITE_INDIRECT_EXECUTION_SET_SHADER: i32 = 1_000_572_009;
pub const ST_INDIRECT_EXECUTION_SET_PIPELINE_INFO: i32 = 1_000_572_010;
pub const ST_INDIRECT_EXECUTION_SET_SHADER_INFO: i32 = 1_000_572_011;
pub const ST_INDIRECT_EXECUTION_SET_SHADER_LAYOUT_INFO: i32 = 1_000_572_012;
pub const ST_GENERATED_COMMANDS_PIPELINE_INFO: i32 = 1_000_572_013;
pub const ST_GENERATED_COMMANDS_SHADER_INFO: i32 = 1_000_572_014;

// ── Bitflags & constants ────────────────────────────────────────────────────

/// `VK_PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_EXT` (`VkPipelineCreateFlagBits2`).
pub const PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_EXT: u64 = 1u64 << 38;

/// `VK_BUFFER_USAGE_2_PREPROCESS_BUFFER_BIT_EXT` (`VkBufferUsageFlagBits2`).
pub const BUFFER_USAGE_2_PREPROCESS_BUFFER_BIT_EXT: u64 = 0x8000_0000;

/// `VK_PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT` (`VkPipelineStageFlagBits2`).
pub const PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT: u64 = 0x0002_0000;

/// `VK_ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT` (`VkAccessFlagBits2`).
pub const ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT: u64 = 0x0002_0000;

/// `VK_ACCESS_2_COMMAND_PREPROCESS_WRITE_BIT_EXT` (`VkAccessFlagBits2`).
pub const ACCESS_2_COMMAND_PREPROCESS_WRITE_BIT_EXT: u64 = 0x0004_0000;

/// `VkIndirectCommandsLayoutUsageFlagBitsEXT`.
pub const INDIRECT_COMMANDS_LAYOUT_USAGE_EXPLICIT_PREPROCESS_BIT_EXT: u32 = 0x0000_0001;
pub const INDIRECT_COMMANDS_LAYOUT_USAGE_UNORDERED_SEQUENCES_BIT_EXT: u32 = 0x0000_0002;

/// `VkIndirectCommandsInputModeFlagBitsEXT`.
pub const INDIRECT_COMMANDS_INPUT_MODE_VULKAN_INDEX_BUFFER_EXT: u32 = 0x0000_0001;
pub const INDIRECT_COMMANDS_INPUT_MODE_DXGI_INDEX_BUFFER_EXT: u32 = 0x0000_0002;

/// `VkIndirectExecutionSetInfoTypeEXT`.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndirectExecutionSetInfoTypeEXT {
    Pipelines = 0,
    ShaderObjects = 1,
}

/// `VkIndirectCommandsTokenTypeEXT`.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndirectCommandsTokenTypeEXT {
    ExecutionSet = 0,
    PushConstant = 1,
    SequenceIndex = 2,
    IndexBuffer = 3,
    VertexBuffer = 4,
    DrawIndexed = 5,
    Draw = 6,
    DrawIndexedCount = 7,
    DrawCount = 8,
    Dispatch = 9,
    DrawMeshTasksExt = 1_000_328_000,
    DrawMeshTasksCountExt = 1_000_328_001,
}

// ── Non-dispatchable handles ────────────────────────────────────────────────

/// `VkIndirectCommandsLayoutEXT`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct IndirectCommandsLayoutEXT(pub u64);

impl IndirectCommandsLayoutEXT {
    pub const fn null() -> Self {
        Self(0)
    }
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }
}

/// `VkIndirectExecutionSetEXT`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct IndirectExecutionSetEXT(pub u64);

impl IndirectExecutionSetEXT {
    pub const fn null() -> Self {
        Self(0)
    }
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }
}

// ── Feature & property structs ──────────────────────────────────────────────

/// `VkPhysicalDeviceDeviceGeneratedCommandsFeaturesEXT`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DeviceGeneratedCommandsFeaturesEXT {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub device_generated_commands: vk::Bool32,
    pub dynamic_generated_pipeline_layout: vk::Bool32,
}

impl Default for DeviceGeneratedCommandsFeaturesEXT {
    fn default() -> Self {
        Self {
            s_type: vk::StructureType::from_raw(ST_FEATURES),
            p_next: std::ptr::null_mut(),
            device_generated_commands: vk::FALSE,
            dynamic_generated_pipeline_layout: vk::FALSE,
        }
    }
}

/// `VkPhysicalDeviceDeviceGeneratedCommandsPropertiesEXT`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DeviceGeneratedCommandsPropertiesEXT {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub max_indirect_pipeline_count: u32,
    pub max_indirect_shader_object_count: u32,
    pub max_indirect_sequence_count: u32,
    pub max_indirect_commands_token_count: u32,
    pub max_indirect_commands_token_offset: u32,
    pub max_indirect_commands_indirect_stride: u32,
    pub supported_indirect_commands_input_modes: u32,
    pub supported_indirect_commands_shader_stages: vk::ShaderStageFlags,
    pub supported_indirect_commands_shader_stages_pipeline_binding: vk::ShaderStageFlags,
    pub supported_indirect_commands_shader_stages_shader_binding: vk::ShaderStageFlags,
    pub device_generated_commands_transform_feedback: vk::Bool32,
    pub device_generated_commands_multi_draw_indirect_count: vk::Bool32,
}

impl Default for DeviceGeneratedCommandsPropertiesEXT {
    fn default() -> Self {
        // SAFETY: plain C data; zero is valid for every field.
        let mut p: Self = unsafe { std::mem::zeroed() };
        p.s_type = vk::StructureType::from_raw(ST_PROPERTIES);
        p
    }
}

// ── Token data & layout structs ─────────────────────────────────────────────

/// `VkIndirectCommandsPushConstantTokenEXT`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct IndirectCommandsPushConstantTokenEXT {
    pub update_range: vk::PushConstantRange,
}

/// `VkIndirectCommandsVertexBufferTokenEXT`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct IndirectCommandsVertexBufferTokenEXT {
    pub vertex_binding_unit: u32,
}

/// `VkIndirectCommandsIndexBufferTokenEXT`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct IndirectCommandsIndexBufferTokenEXT {
    pub mode: u32,
}

/// `VkIndirectCommandsExecutionSetTokenEXT`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct IndirectCommandsExecutionSetTokenEXT {
    pub ty: IndirectExecutionSetInfoTypeEXT,
    pub shader_stages: vk::ShaderStageFlags,
}

/// `VkIndirectCommandsTokenDataEXT`.
#[repr(C)]
#[derive(Clone, Copy)]
pub union IndirectCommandsTokenDataEXT {
    pub push_constant: *const IndirectCommandsPushConstantTokenEXT,
    pub vertex_buffer: *const IndirectCommandsVertexBufferTokenEXT,
    pub index_buffer: *const IndirectCommandsIndexBufferTokenEXT,
    pub execution_set: *const IndirectCommandsExecutionSetTokenEXT,
}

impl Default for IndirectCommandsTokenDataEXT {
    fn default() -> Self {
        Self {
            push_constant: std::ptr::null(),
        }
    }
}

/// `VkIndirectCommandsLayoutTokenEXT`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct IndirectCommandsLayoutTokenEXT {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub ty: IndirectCommandsTokenTypeEXT,
    pub data: IndirectCommandsTokenDataEXT,
    pub offset: u32,
}

impl IndirectCommandsLayoutTokenEXT {
    pub fn new(
        ty: IndirectCommandsTokenTypeEXT,
        data: IndirectCommandsTokenDataEXT,
        offset: u32,
    ) -> Self {
        Self {
            s_type: vk::StructureType::from_raw(ST_INDIRECT_COMMANDS_LAYOUT_TOKEN),
            p_next: std::ptr::null(),
            ty,
            data,
            offset,
        }
    }
}

/// `VkIndirectCommandsLayoutCreateInfoEXT`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct IndirectCommandsLayoutCreateInfoEXT {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub flags: u32,
    pub shader_stages: vk::ShaderStageFlags,
    pub indirect_stride: u32,
    pub pipeline_layout: vk::PipelineLayout,
    pub token_count: u32,
    pub p_tokens: *const IndirectCommandsLayoutTokenEXT,
}

impl Default for IndirectCommandsLayoutCreateInfoEXT {
    fn default() -> Self {
        Self {
            s_type: vk::StructureType::from_raw(ST_INDIRECT_COMMANDS_LAYOUT_CREATE_INFO),
            p_next: std::ptr::null(),
            flags: 0,
            shader_stages: vk::ShaderStageFlags::empty(),
            indirect_stride: 0,
            pipeline_layout: vk::PipelineLayout::null(),
            token_count: 0,
            p_tokens: std::ptr::null(),
        }
    }
}

// ── Indirect execution set structs ──────────────────────────────────────────

/// `VkIndirectExecutionSetPipelineInfoEXT`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct IndirectExecutionSetPipelineInfoEXT {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub initial_pipeline: vk::Pipeline,
    pub max_pipeline_count: u32,
}

impl IndirectExecutionSetPipelineInfoEXT {
    pub fn new(initial_pipeline: vk::Pipeline, max_pipeline_count: u32) -> Self {
        Self {
            s_type: vk::StructureType::from_raw(ST_INDIRECT_EXECUTION_SET_PIPELINE_INFO),
            p_next: std::ptr::null(),
            initial_pipeline,
            max_pipeline_count,
        }
    }
}

/// `VkIndirectExecutionSetInfoEXT`.
#[repr(C)]
#[derive(Clone, Copy)]
pub union IndirectExecutionSetInfoEXT {
    pub pipeline_info: *const IndirectExecutionSetPipelineInfoEXT,
    pub shader_info: *const c_void,
}

/// `VkIndirectExecutionSetCreateInfoEXT`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct IndirectExecutionSetCreateInfoEXT {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub ty: IndirectExecutionSetInfoTypeEXT,
    pub info: IndirectExecutionSetInfoEXT,
}

impl IndirectExecutionSetCreateInfoEXT {
    pub fn pipelines(pipeline_info: &IndirectExecutionSetPipelineInfoEXT) -> Self {
        Self {
            s_type: vk::StructureType::from_raw(ST_INDIRECT_EXECUTION_SET_CREATE_INFO),
            p_next: std::ptr::null(),
            ty: IndirectExecutionSetInfoTypeEXT::Pipelines,
            info: IndirectExecutionSetInfoEXT {
                pipeline_info: pipeline_info as *const _,
            },
        }
    }
}

/// `VkWriteIndirectExecutionSetPipelineEXT`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct WriteIndirectExecutionSetPipelineEXT {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub index: u32,
    pub pipeline: vk::Pipeline,
}

impl WriteIndirectExecutionSetPipelineEXT {
    pub fn new(index: u32, pipeline: vk::Pipeline) -> Self {
        Self {
            s_type: vk::StructureType::from_raw(ST_WRITE_INDIRECT_EXECUTION_SET_PIPELINE),
            p_next: std::ptr::null(),
            index,
            pipeline,
        }
    }
}

// ── Generated commands info structs ─────────────────────────────────────────

/// `VkGeneratedCommandsPipelineInfoEXT`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GeneratedCommandsPipelineInfoEXT {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub pipeline: vk::Pipeline,
}

impl GeneratedCommandsPipelineInfoEXT {
    pub fn new(pipeline: vk::Pipeline) -> Self {
        Self {
            s_type: vk::StructureType::from_raw(ST_GENERATED_COMMANDS_PIPELINE_INFO),
            p_next: std::ptr::null_mut(),
            pipeline,
        }
    }
}

/// `VkGeneratedCommandsMemoryRequirementsInfoEXT`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GeneratedCommandsMemoryRequirementsInfoEXT {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub indirect_execution_set: IndirectExecutionSetEXT,
    pub indirect_commands_layout: IndirectCommandsLayoutEXT,
    pub max_sequence_count: u32,
    pub max_draw_count: u32,
}

impl Default for GeneratedCommandsMemoryRequirementsInfoEXT {
    fn default() -> Self {
        Self {
            s_type: vk::StructureType::from_raw(ST_MEMORY_REQUIREMENTS_INFO),
            p_next: std::ptr::null(),
            indirect_execution_set: IndirectExecutionSetEXT::null(),
            indirect_commands_layout: IndirectCommandsLayoutEXT::null(),
            max_sequence_count: 0,
            max_draw_count: 0,
        }
    }
}

/// `VkGeneratedCommandsInfoEXT`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GeneratedCommandsInfoEXT {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub shader_stages: vk::ShaderStageFlags,
    pub indirect_execution_set: IndirectExecutionSetEXT,
    pub indirect_commands_layout: IndirectCommandsLayoutEXT,
    pub indirect_address: vk::DeviceAddress,
    pub indirect_address_size: vk::DeviceSize,
    pub preprocess_address: vk::DeviceAddress,
    pub preprocess_size: vk::DeviceSize,
    pub max_sequence_count: u32,
    pub sequence_count_address: vk::DeviceAddress,
    pub max_draw_count: u32,
}

impl Default for GeneratedCommandsInfoEXT {
    fn default() -> Self {
        Self {
            s_type: vk::StructureType::from_raw(ST_GENERATED_COMMANDS_INFO),
            p_next: std::ptr::null(),
            shader_stages: vk::ShaderStageFlags::empty(),
            indirect_execution_set: IndirectExecutionSetEXT::null(),
            indirect_commands_layout: IndirectCommandsLayoutEXT::null(),
            indirect_address: 0,
            indirect_address_size: 0,
            preprocess_address: 0,
            preprocess_size: 0,
            max_sequence_count: 0,
            sequence_count_address: 0,
            max_draw_count: 0,
        }
    }
}

// ── Function pointer types ──────────────────────────────────────────────────

type PfnGetGeneratedCommandsMemoryRequirementsEXT = unsafe extern "system" fn(
    device: vk::Device,
    p_info: *const GeneratedCommandsMemoryRequirementsInfoEXT,
    p_memory_requirements: *mut vk::MemoryRequirements2<'_>,
);

type PfnCmdPreprocessGeneratedCommandsEXT = unsafe extern "system" fn(
    command_buffer: vk::CommandBuffer,
    p_generated_commands_info: *const GeneratedCommandsInfoEXT,
    state_command_buffer: vk::CommandBuffer,
);

type PfnCmdExecuteGeneratedCommandsEXT = unsafe extern "system" fn(
    command_buffer: vk::CommandBuffer,
    is_preprocessed: vk::Bool32,
    p_generated_commands_info: *const GeneratedCommandsInfoEXT,
);

type PfnCreateIndirectCommandsLayoutEXT = unsafe extern "system" fn(
    device: vk::Device,
    p_create_info: *const IndirectCommandsLayoutCreateInfoEXT,
    p_allocator: *const vk::AllocationCallbacks<'_>,
    p_indirect_commands_layout: *mut IndirectCommandsLayoutEXT,
) -> vk::Result;

type PfnDestroyIndirectCommandsLayoutEXT = unsafe extern "system" fn(
    device: vk::Device,
    indirect_commands_layout: IndirectCommandsLayoutEXT,
    p_allocator: *const vk::AllocationCallbacks<'_>,
);

type PfnCreateIndirectExecutionSetEXT = unsafe extern "system" fn(
    device: vk::Device,
    p_create_info: *const IndirectExecutionSetCreateInfoEXT,
    p_allocator: *const vk::AllocationCallbacks<'_>,
    p_indirect_execution_set: *mut IndirectExecutionSetEXT,
) -> vk::Result;

type PfnDestroyIndirectExecutionSetEXT = unsafe extern "system" fn(
    device: vk::Device,
    indirect_execution_set: IndirectExecutionSetEXT,
    p_allocator: *const vk::AllocationCallbacks<'_>,
);

type PfnUpdateIndirectExecutionSetPipelineEXT = unsafe extern "system" fn(
    device: vk::Device,
    indirect_execution_set: IndirectExecutionSetEXT,
    execution_set_write_count: u32,
    p_execution_set_writes: *const WriteIndirectExecutionSetPipelineEXT,
);

// ── Loaded extension wrapper ────────────────────────────────────────────────

/// Loaded `VK_EXT_device_generated_commands` dispatch table and properties.
#[derive(Clone, Copy)]
pub struct Dgc {
    device: vk::Device,
    pub props: DeviceGeneratedCommandsPropertiesEXT,
    pub dynamic_generated_pipeline_layout: bool,
    get_memory_requirements: PfnGetGeneratedCommandsMemoryRequirementsEXT,
    cmd_preprocess: PfnCmdPreprocessGeneratedCommandsEXT,
    cmd_execute: PfnCmdExecuteGeneratedCommandsEXT,
    create_layout: PfnCreateIndirectCommandsLayoutEXT,
    destroy_layout: PfnDestroyIndirectCommandsLayoutEXT,
    create_exec_set: PfnCreateIndirectExecutionSetEXT,
    destroy_exec_set: PfnDestroyIndirectExecutionSetEXT,
    update_exec_set_pipeline: PfnUpdateIndirectExecutionSetPipelineEXT,
}

// SAFETY: Vulkan device function pointers and `DeviceGeneratedCommandsPropertiesEXT`
// (whose `p_next` is nulled after query) are Send + Sync.
unsafe impl Send for Dgc {}
unsafe impl Sync for Dgc {}

impl Dgc {
    /// Load all 8 `VK_EXT_device_generated_commands` device functions and query
    /// `VkPhysicalDeviceDeviceGeneratedCommandsPropertiesEXT`.
    /// Returns `None` if any symbol is missing.
    pub fn load(
        instance: &ash::Instance,
        pdev: vk::PhysicalDevice,
        device: &ash::Device,
        dynamic_generated_pipeline_layout: bool,
    ) -> Option<Self> {
        macro_rules! load_fn {
            ($name:literal, $ty:ty) => {{
                // SAFETY: valid device handle and NUL-terminated C string literal.
                let p = unsafe { instance.get_device_proc_addr(device.handle(), $name.as_ptr()) }?;
                // SAFETY: `p` is the exact Vulkan function pointer for `$name`.
                unsafe { std::mem::transmute::<unsafe extern "system" fn(), $ty>(p) }
            }};
        }
        let get_memory_requirements = load_fn!(
            c"vkGetGeneratedCommandsMemoryRequirementsEXT",
            PfnGetGeneratedCommandsMemoryRequirementsEXT
        );
        let cmd_preprocess = load_fn!(
            c"vkCmdPreprocessGeneratedCommandsEXT",
            PfnCmdPreprocessGeneratedCommandsEXT
        );
        let cmd_execute = load_fn!(
            c"vkCmdExecuteGeneratedCommandsEXT",
            PfnCmdExecuteGeneratedCommandsEXT
        );
        let create_layout = load_fn!(
            c"vkCreateIndirectCommandsLayoutEXT",
            PfnCreateIndirectCommandsLayoutEXT
        );
        let destroy_layout = load_fn!(
            c"vkDestroyIndirectCommandsLayoutEXT",
            PfnDestroyIndirectCommandsLayoutEXT
        );
        let create_exec_set = load_fn!(
            c"vkCreateIndirectExecutionSetEXT",
            PfnCreateIndirectExecutionSetEXT
        );
        let destroy_exec_set = load_fn!(
            c"vkDestroyIndirectExecutionSetEXT",
            PfnDestroyIndirectExecutionSetEXT
        );
        let update_exec_set_pipeline = load_fn!(
            c"vkUpdateIndirectExecutionSetPipelineEXT",
            PfnUpdateIndirectExecutionSetPipelineEXT
        );

        let mut props = DeviceGeneratedCommandsPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default();
        p2.p_next = (&raw mut props).cast();
        // SAFETY: valid physical device and out-chain.
        unsafe { instance.get_physical_device_properties2(pdev, &mut p2) };
        props.p_next = std::ptr::null_mut();

        Some(Self {
            device: device.handle(),
            props,
            dynamic_generated_pipeline_layout,
            get_memory_requirements,
            cmd_preprocess,
            cmd_execute,
            create_layout,
            destroy_layout,
            create_exec_set,
            destroy_exec_set,
            update_exec_set_pipeline,
        })
    }

    /// Queries the preprocess buffer memory requirements.
    ///
    /// # Safety
    /// Caller must ensure `info` and its `p_next` chain are valid per spec.
    pub unsafe fn get_generated_commands_memory_requirements(
        &self,
        info: &GeneratedCommandsMemoryRequirementsInfoEXT,
    ) -> vk::MemoryRequirements {
        let mut mr = vk::MemoryRequirements2::default();
        // SAFETY: forwarded to driver.
        unsafe { (self.get_memory_requirements)(self.device, info, &mut mr) };
        mr.memory_requirements
    }

    /// Records `vkCmdPreprocessGeneratedCommandsEXT`.
    ///
    /// # Safety
    /// Must be called outside a render pass with valid buffers and handles.
    pub unsafe fn cmd_preprocess_generated_commands(
        &self,
        cmd: vk::CommandBuffer,
        info: &GeneratedCommandsInfoEXT,
        state_cmd: vk::CommandBuffer,
    ) {
        // SAFETY: forwarded to driver.
        unsafe { (self.cmd_preprocess)(cmd, info, state_cmd) };
    }

    /// Records `vkCmdExecuteGeneratedCommandsEXT`.
    ///
    /// # Safety
    /// Caller must satisfy `vkCmdExecuteGeneratedCommandsEXT` valid usage.
    pub unsafe fn cmd_execute_generated_commands(
        &self,
        cmd: vk::CommandBuffer,
        is_preprocessed: bool,
        info: &GeneratedCommandsInfoEXT,
    ) {
        // SAFETY: forwarded to driver.
        unsafe { (self.cmd_execute)(cmd, vk::Bool32::from(is_preprocessed), info) };
    }

    /// Creates a `VkIndirectCommandsLayoutEXT`.
    ///
    /// # Safety
    /// Caller must ensure `ci` and its token pointers are valid.
    pub unsafe fn create_indirect_commands_layout(
        &self,
        ci: &IndirectCommandsLayoutCreateInfoEXT,
    ) -> Result<IndirectCommandsLayoutEXT, vk::Result> {
        let mut layout = IndirectCommandsLayoutEXT::null();
        // SAFETY: forwarded to driver.
        let r = unsafe { (self.create_layout)(self.device, ci, std::ptr::null(), &mut layout) };
        if r == vk::Result::SUCCESS {
            Ok(layout)
        } else {
            Err(r)
        }
    }

    /// Destroys a `VkIndirectCommandsLayoutEXT`.
    ///
    /// # Safety
    /// Must not be in use by any pending command buffer.
    pub unsafe fn destroy_indirect_commands_layout(&self, layout: IndirectCommandsLayoutEXT) {
        if !layout.is_null() {
            // SAFETY: forwarded to driver.
            unsafe { (self.destroy_layout)(self.device, layout, std::ptr::null()) };
        }
    }

    /// Creates a `VkIndirectExecutionSetEXT`.
    ///
    /// # Safety
    /// Caller must ensure `ci` and its info pointers are valid.
    pub unsafe fn create_indirect_execution_set(
        &self,
        ci: &IndirectExecutionSetCreateInfoEXT,
    ) -> Result<IndirectExecutionSetEXT, vk::Result> {
        let mut set = IndirectExecutionSetEXT::null();
        // SAFETY: forwarded to driver.
        let r = unsafe { (self.create_exec_set)(self.device, ci, std::ptr::null(), &mut set) };
        if r == vk::Result::SUCCESS {
            Ok(set)
        } else {
            Err(r)
        }
    }

    /// Destroys a `VkIndirectExecutionSetEXT`.
    ///
    /// # Safety
    /// Must not be in use by any pending command buffer.
    pub unsafe fn destroy_indirect_execution_set(&self, set: IndirectExecutionSetEXT) {
        if !set.is_null() {
            // SAFETY: forwarded to driver.
            unsafe { (self.destroy_exec_set)(self.device, set, std::ptr::null()) };
        }
    }

    /// Updates pipeline slots in a `VkIndirectExecutionSetEXT`.
    ///
    /// # Safety
    /// Caller must synchronize against pending GPU execution of updated slots.
    pub unsafe fn update_indirect_execution_set_pipeline(
        &self,
        set: IndirectExecutionSetEXT,
        writes: &[WriteIndirectExecutionSetPipelineEXT],
    ) {
        // SAFETY: forwarded to driver.
        unsafe {
            (self.update_exec_set_pipeline)(self.device, set, writes.len() as u32, writes.as_ptr());
        }
    }
}

/// Whether `VICTORY_VK_DGC` enables DGC (default `SamePso` when supported;
/// `0`/`off`/`false` disables; `full`/`exec_set` opts into experimental `EXECUTION_SET`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DgcMode {
    /// Disabled (`VICTORY_VK_DGC=0`, `off`, or `false`): zero DGC allocations, zero
    /// `INDIRECT_BINDABLE_BIT_EXT` flags, zero execution sets.
    Off,
    /// DGC enabled without `EXECUTION_SET` (default when supported; `same_pso`,
    /// `same`, `1`, or `on`): only batches consecutive draws sharing the exact
    /// same pipeline.
    SamePso,
    /// Experimental full DGC including `EXECUTION_SET` (`full` or `exec_set`).
    Full,
}

fn parse_dgc_mode(raw: Option<&str>) -> DgcMode {
    match raw {
        Some(v)
            if v.eq_ignore_ascii_case("0")
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("false") =>
        {
            DgcMode::Off
        }
        Some(v) if v.eq_ignore_ascii_case("full") || v.eq_ignore_ascii_case("exec_set") => {
            DgcMode::Full
        }
        Some(v)
            if v.eq_ignore_ascii_case("same_pso")
                || v.eq_ignore_ascii_case("same")
                || v.eq_ignore_ascii_case("1")
                || v.eq_ignore_ascii_case("on") =>
        {
            DgcMode::SamePso
        }
        _ => DgcMode::SamePso,
    }
}

/// Runtime DGC mode from `VICTORY_VK_DGC` (cached once).
#[inline]
pub fn dgc_mode() -> DgcMode {
    static MODE: std::sync::OnceLock<DgcMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let v = std::env::var("VICTORY_VK_DGC").ok();
        parse_dgc_mode(v.as_deref())
    })
}

/// Whether DGC is requested (either `SamePso` or `Full`).
#[inline]
pub fn env_requested() -> bool {
    dgc_mode() != DgcMode::Off
}

/// `DXGI_FORMAT_R32_UINT` / `DXGI_FORMAT_R16_UINT` for `DXGI_INDEX_BUFFER` mode.
pub const DXGI_FORMAT_R32_UINT: u32 = 42;
pub const DXGI_FORMAT_R16_UINT: u32 = 57;

/// `VkBindIndexBufferIndirectCommandEXT` (16 bytes, aligned to 8).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BindIndexBufferIndirectCommandEXT {
    pub buffer_address: vk::DeviceAddress,
    pub size: u32,
    pub index_type: u32,
}

/// `VkBindVertexBufferIndirectCommandEXT` (16 bytes, aligned to 8).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BindVertexBufferIndirectCommandEXT {
    pub buffer_address: vk::DeviceAddress,
    pub size: u32,
    pub stride: u32,
}

/// Action class of a DGC indirect commands layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DrawKind {
    Draw,
    DrawIndexed,
    Mesh,
    Dispatch,
}

/// Cache key for a reusable `VkIndirectCommandsLayoutEXT`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LayoutKey {
    pub kind: DrawKind,
    pub cross_pso: bool,
    pub explicit_preprocess: bool,
    pub push_bytes: u32,
    pub vb_mask: u32,
    pub shader_stages: u32,
    pub layout_raw: u64,
}

/// Byte offsets and metadata for a cached `VkIndirectCommandsLayoutEXT`.
#[derive(Clone, Copy, Debug)]
pub struct LayoutInfo {
    pub layout: IndirectCommandsLayoutEXT,
    pub stride: u32,
    pub exec_off: u32,
    pub push_off: u32,
    pub ib_off: u32,
    /// `(slot, byte_offset)` pairs for each vertex buffer token in ascending slot order.
    pub vb_offs: [(u32, u32); 16],
    pub vb_count: u32,
    pub action_off: u32,
    pub action_dwords: u32,
    pub shader_stages: vk::ShaderStageFlags,
    pub dxgi_index: bool,
}

/// One GPU BDA arg-gather entry (16 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GatherEntry {
    pub src_va: vk::DeviceAddress,
    pub dst_offset: u32,
    pub dwords: u32,
}

/// Push constants for the batched GPU BDA arg-gather compute shader (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GatherPush {
    pub entries_va: vk::DeviceAddress,
    pub seq_base_va: vk::DeviceAddress,
    pub count: u32,
    pub _pad: u32,
}

/// Key for a per-`(layout, stage_flags, has_dynamic_stride)` `VkIndirectExecutionSetEXT`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DgcExecSetKey {
    pub layout_raw: u64,
    pub stage_flags: u32,
    pub has_dynamic_stride: bool,
}

struct ExecSetEntry {
    set: IndirectExecutionSetEXT,
    initial_pipeline: vk::Pipeline,
    next_slot: u32,
    max_slots: u32,
}

/// Registered DGC metadata for a compiled graphics pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DgcPipeInfo {
    pub exec_set: u64,
    pub slot: u32,
    pub stages: u32,
    pub layout_raw: u64,
    pub has_dynamic_stride: bool,
}

/// Thread-safe registry of `VkIndirectExecutionSetEXT` handles for graphics pipelines.
///
/// Each compatible `(layout, stage_flags, has_dynamic_stride)` group gets its own
/// execution set. Slots are allocated monotonically (never overwriting an in-flight
/// pipeline). When a set is full, registration returns `None` and the pipeline
/// seamlessly falls back to direct `vkCmd*` recording.
pub struct DgcExecSets {
    dgc: Dgc,
    max_pipeline_count: u32,
    sets: std::sync::Mutex<std::collections::HashMap<DgcExecSetKey, ExecSetEntry>>,
    by_pipeline: std::sync::Mutex<std::collections::HashMap<u64, DgcPipeInfo>>,
}

// SAFETY: `Dgc` is Send + Sync and maps are behind `Mutex`es.
unsafe impl Send for DgcExecSets {}
unsafe impl Sync for DgcExecSets {}

impl DgcExecSets {
    pub fn new(dgc: Dgc) -> Self {
        let cap = dgc.props.max_indirect_pipeline_count.min(16_384);
        Self {
            dgc,
            max_pipeline_count: cap,
            sets: std::sync::Mutex::new(std::collections::HashMap::new()),
            by_pipeline: std::sync::Mutex::new(std::collections::HashMap::new()),
        }
    }

    /// Registers an `INDIRECT_BINDABLE_BIT_EXT` graphics pipeline.
    /// Returns `(exec_set_raw, slot_index)` on success, or `None` if unsupported/full.
    pub fn register(&self, key: DgcExecSetKey, pipeline: vk::Pipeline) -> Option<(u64, u32)> {
        if self.max_pipeline_count == 0 || pipeline == vk::Pipeline::null() {
            return None;
        }
        let pipe_raw = vk::Handle::as_raw(pipeline);
        let mut map = self.sets.lock().unwrap_or_else(|e| e.into_inner());
        let (exec_set, slot) = if let Some(entry) = map.get_mut(&key) {
            if entry.next_slot >= entry.max_slots {
                return None;
            }
            let slot = entry.next_slot;
            entry.next_slot += 1;
            let write = WriteIndirectExecutionSetPipelineEXT::new(slot, pipeline);
            // SAFETY: fresh monotonic slot, never in flight on GPU; `pipeline` is valid
            // and layout/stage-compatible with `initial_pipeline`.
            unsafe {
                self.dgc
                    .update_indirect_execution_set_pipeline(entry.set, &[write]);
            }
            (entry.set.0, slot)
        } else {
            let pinfo = IndirectExecutionSetPipelineInfoEXT::new(pipeline, self.max_pipeline_count);
            let ci = IndirectExecutionSetCreateInfoEXT::pipelines(&pinfo);
            // SAFETY: `pipeline` is `INDIRECT_BINDABLE_BIT_EXT` and valid.
            let set = unsafe { self.dgc.create_indirect_execution_set(&ci) }.ok()?;
            let entry = ExecSetEntry {
                set,
                initial_pipeline: pipeline,
                next_slot: 1,
                max_slots: self.max_pipeline_count,
            };
            let raw = set.0;
            map.insert(key, entry);
            (raw, 0)
        };
        drop(map);
        let mut by_p = self.by_pipeline.lock().unwrap_or_else(|e| e.into_inner());
        by_p.insert(
            pipe_raw,
            DgcPipeInfo {
                exec_set,
                slot,
                stages: key.stage_flags,
                layout_raw: key.layout_raw,
                has_dynamic_stride: key.has_dynamic_stride,
            },
        );
        Some((exec_set, slot))
    }

    /// Looks up DGC execution-set registration info for a `vk::Pipeline`.
    #[inline]
    pub fn lookup(&self, pipeline: vk::Pipeline) -> Option<DgcPipeInfo> {
        let pipe_raw = vk::Handle::as_raw(pipeline);
        let by_p = self.by_pipeline.lock().unwrap_or_else(|e| e.into_inner());
        by_p.get(&pipe_raw).copied()
    }

    /// Removes a destroyed/evicted pipeline from the lookup map.
    pub fn unregister(&self, pipeline: vk::Pipeline) {
        let pipe_raw = vk::Handle::as_raw(pipeline);
        let mut by_p = self.by_pipeline.lock().unwrap_or_else(|e| e.into_inner());
        by_p.remove(&pipe_raw);
    }

    /// Returns the `initialPipeline` bound when preprocessing commands for `exec_set_raw`.
    pub fn initial_pipeline(&self, exec_set_raw: u64) -> Option<vk::Pipeline> {
        let map = self.sets.lock().unwrap_or_else(|e| e.into_inner());
        map.values()
            .find(|e| e.set.0 == exec_set_raw)
            .map(|e| e.initial_pipeline)
    }

    /// Destroys all execution sets. Must only be called when GPU is idle.
    pub fn destroy(&self) {
        self.by_pipeline
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        let mut map = self.sets.lock().unwrap_or_else(|e| e.into_inner());
        for (_, entry) in map.drain() {
            // SAFETY: caller guarantees GPU idle.
            unsafe { self.dgc.destroy_indirect_execution_set(entry.set) };
        }
    }
}

/// Shared DGC runtime cached on [`crate::list::CmdArenaPool`]: reusable
/// `VkIndirectCommandsLayoutEXT`s and the batched GPU BDA arg-gather compute shader.
pub struct DgcRuntime {
    pub dgc: Dgc,
    layouts: std::sync::Mutex<std::collections::HashMap<LayoutKey, LayoutInfo>>,
    gather_pipe: vk::Pipeline,
    gather_layout: vk::PipelineLayout,
    pub dxgi_index: bool,
}

// SAFETY: Vulkan handles are thread-safe to read; `layouts` is mutex-protected.
unsafe impl Send for DgcRuntime {}
unsafe impl Sync for DgcRuntime {}

impl DgcRuntime {
    /// Creates the shared DGC runtime, compiling the batched BDA arg-gather compute shader.
    pub fn new(device: &ash::Device, dgc: Dgc) -> Option<Self> {
        use crate::shader::pipeline::WithRobustness as _;
        tracing::info!(
            supported_stages = ?dgc.props.supported_indirect_commands_shader_stages,
            supported_stages_pipe = ?dgc.props.supported_indirect_commands_shader_stages_pipeline_binding,
            input_modes = dgc.props.supported_indirect_commands_input_modes,
            max_pipe = dgc.props.max_indirect_pipeline_count,
            max_tokens = dgc.props.max_indirect_commands_token_count,
            dyn_pipe_layout = dgc.dynamic_generated_pipeline_layout,
            "dgc runtime initialized"
        );
        let dxgi_index = (dgc.props.supported_indirect_commands_input_modes
            & INDIRECT_COMMANDS_INPUT_MODE_VULKAN_INDEX_BUFFER_EXT)
            == 0;
        let spv = batched_gather_compute_spv();
        let mod_ci = vk::ShaderModuleCreateInfo::default().code(&spv);
        // SAFETY: valid SPIR-V module.
        let module = unsafe { device.create_shader_module(&mod_ci, None) }.ok()?;
        let pc_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(std::mem::size_of::<GatherPush>() as u32);
        let pl_ci = vk::PipelineLayoutCreateInfo::default()
            .push_constant_ranges(std::slice::from_ref(&pc_range));
        let gather_layout = match unsafe { device.create_pipeline_layout(&pl_ci, None) } {
            Ok(l) => l,
            Err(_) => {
                unsafe { device.destroy_shader_module(module, None) };
                return None;
            }
        };
        let mut rob = crate::shader::pipeline::robustness(false);
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main")
            .with_robustness(&mut rob);
        let cp_ci = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(gather_layout);
        let gather_pipe =
            unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &[cp_ci], None) };
        unsafe { device.destroy_shader_module(module, None) };
        let gather_pipe = match gather_pipe {
            Ok(v) => v[0],
            Err(_) => {
                unsafe { device.destroy_pipeline_layout(gather_layout, None) };
                return None;
            }
        };
        Some(Self {
            dgc,
            layouts: std::sync::Mutex::new(std::collections::HashMap::new()),
            gather_pipe,
            gather_layout,
            dxgi_index,
        })
    }

    pub fn gather_pipeline(&self) -> (vk::Pipeline, vk::PipelineLayout) {
        (self.gather_pipe, self.gather_layout)
    }

    /// Gets or creates a cached `VkIndirectCommandsLayoutEXT` matching `key`.
    pub fn layout(&self, key: LayoutKey) -> Option<LayoutInfo> {
        {
            let map = self.layouts.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(&info) = map.get(&key) {
                return Some(info);
            }
        }
        let info = self.create_layout(key)?;
        let mut map = self.layouts.lock().unwrap_or_else(|e| e.into_inner());
        Some(*map.entry(key).or_insert(info))
    }

    fn create_layout(&self, key: LayoutKey) -> Option<LayoutInfo> {
        let stages = vk::ShaderStageFlags::from_raw(key.shader_stages);
        let mut tokens: Vec<IndirectCommandsLayoutTokenEXT> = Vec::new();
        let mut off = 0u32;

        // Keep token data structs alive across `create_indirect_commands_layout`.
        let exec_tok = IndirectCommandsExecutionSetTokenEXT {
            ty: IndirectExecutionSetInfoTypeEXT::Pipelines,
            shader_stages: stages,
        };
        let push_bytes = (key.push_bytes + 3) & !3;
        let pc_tok = IndirectCommandsPushConstantTokenEXT {
            update_range: vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::ALL)
                .offset(0)
                .size(push_bytes),
        };
        let ib_mode = if self.dxgi_index {
            INDIRECT_COMMANDS_INPUT_MODE_DXGI_INDEX_BUFFER_EXT
        } else {
            INDIRECT_COMMANDS_INPUT_MODE_VULKAN_INDEX_BUFFER_EXT
        };
        let ib_tok = IndirectCommandsIndexBufferTokenEXT { mode: ib_mode };
        let mut vb_toks = [IndirectCommandsVertexBufferTokenEXT {
            vertex_binding_unit: 0,
        }; 16];
        let mut vb_offs = [(0u32, 0u32); 16];
        let mut vb_count = 0usize;

        // 1. EXECUTION_SET MUST be first if present.
        let exec_off = if key.cross_pso {
            let at = off;
            tokens.push(IndirectCommandsLayoutTokenEXT::new(
                IndirectCommandsTokenTypeEXT::ExecutionSet,
                IndirectCommandsTokenDataEXT {
                    execution_set: &exec_tok,
                },
                at,
            ));
            off += 4;
            at
        } else {
            0
        };

        // 2. PUSH_CONSTANT.
        let push_off = if push_bytes > 0 {
            let at = off;
            tokens.push(IndirectCommandsLayoutTokenEXT::new(
                IndirectCommandsTokenTypeEXT::PushConstant,
                IndirectCommandsTokenDataEXT {
                    push_constant: &pc_tok,
                },
                at,
            ));
            off += push_bytes;
            at
        } else {
            0
        };

        // 3. INDEX_BUFFER (aligned to 8 for u64 bufferAddress).
        let ib_off = if key.kind == DrawKind::DrawIndexed {
            off = (off + 7) & !7;
            let at = off;
            tokens.push(IndirectCommandsLayoutTokenEXT::new(
                IndirectCommandsTokenTypeEXT::IndexBuffer,
                IndirectCommandsTokenDataEXT {
                    index_buffer: &ib_tok,
                },
                at,
            ));
            off += std::mem::size_of::<BindIndexBufferIndirectCommandEXT>() as u32;
            at
        } else {
            0
        };

        // 4. VERTEX_BUFFER tokens (ascending slot order, aligned to 8).
        if !matches!(key.kind, DrawKind::Mesh | DrawKind::Dispatch) {
            let mut m = key.vb_mask & 0xFFFF;
            while m != 0 {
                let slot = m.trailing_zeros();
                m &= m - 1;
                off = (off + 7) & !7;
                vb_toks[vb_count] = IndirectCommandsVertexBufferTokenEXT {
                    vertex_binding_unit: slot,
                };
                vb_offs[vb_count] = (slot, off);
                off += std::mem::size_of::<BindVertexBufferIndirectCommandEXT>() as u32;
                vb_count += 1;
            }
            for i in 0..vb_count {
                tokens.push(IndirectCommandsLayoutTokenEXT::new(
                    IndirectCommandsTokenTypeEXT::VertexBuffer,
                    IndirectCommandsTokenDataEXT {
                        vertex_buffer: &vb_toks[i],
                    },
                    vb_offs[i].1,
                ));
            }
        }

        // 5. Action token MUST be last.
        off = (off + 3) & !3;
        let action_off = off;
        let (action_ty, action_dwords) = match key.kind {
            DrawKind::Draw => (IndirectCommandsTokenTypeEXT::Draw, 4u32),
            DrawKind::DrawIndexed => (IndirectCommandsTokenTypeEXT::DrawIndexed, 5u32),
            DrawKind::Mesh => (IndirectCommandsTokenTypeEXT::DrawMeshTasksExt, 3u32),
            DrawKind::Dispatch => (IndirectCommandsTokenTypeEXT::Dispatch, 3u32),
        };
        tokens.push(IndirectCommandsLayoutTokenEXT::new(
            action_ty,
            IndirectCommandsTokenDataEXT::default(),
            action_off,
        ));
        off += action_dwords * 4;

        let stride = (off + 7) & !7;
        if tokens.len() > self.dgc.props.max_indirect_commands_token_count as usize
            || stride > self.dgc.props.max_indirect_commands_indirect_stride
        {
            return None;
        }
        let ci = IndirectCommandsLayoutCreateInfoEXT {
            flags: if key.explicit_preprocess {
                INDIRECT_COMMANDS_LAYOUT_USAGE_EXPLICIT_PREPROCESS_BIT_EXT
            } else {
                0
            },
            shader_stages: stages,
            indirect_stride: stride,
            pipeline_layout: vk::Handle::from_raw(key.layout_raw),
            token_count: tokens.len() as u32,
            p_tokens: tokens.as_ptr(),
            ..Default::default()
        };
        // SAFETY: all token data structs live until this call returns.
        let layout = unsafe { self.dgc.create_indirect_commands_layout(&ci) }.ok()?;
        Some(LayoutInfo {
            layout,
            stride,
            exec_off,
            push_off,
            ib_off,
            vb_offs,
            vb_count: vb_count as u32,
            action_off,
            action_dwords,
            shader_stages: stages,
            dxgi_index: self.dxgi_index,
        })
    }

    /// Destroys cached layouts and the gather compute pipeline.
    pub fn destroy(&self, device: &ash::Device) {
        let mut map = self.layouts.lock().unwrap_or_else(|e| e.into_inner());
        for (_, info) in map.drain() {
            // SAFETY: caller guarantees GPU idle.
            unsafe { self.dgc.destroy_indirect_commands_layout(info.layout) };
        }
        // SAFETY: caller guarantees GPU idle.
        unsafe {
            device.destroy_pipeline(self.gather_pipe, None);
            device.destroy_pipeline_layout(self.gather_layout, None);
        }
    }
}

/// Global map of graphics `vk::Pipeline` -> exact `VkShaderStageFlags` bits,
/// used by `SamePso` DGC mode so depth-only, geometry, and task+mesh pipelines
/// never get a mismatched `shader_stages` mask.
fn pipe_stages_map() -> &'static std::sync::Mutex<std::collections::HashMap<u64, u32>> {
    static MAP: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<u64, u32>>> =
        std::sync::OnceLock::new();
    MAP.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

pub fn note_pipeline_stages(pipeline: vk::Pipeline, stages: u32) {
    let raw = vk::Handle::as_raw(pipeline);
    if raw != 0 {
        pipe_stages_map()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(raw, stages);
    }
}

#[inline]
pub fn pipeline_stages(pipeline: vk::Pipeline) -> Option<u32> {
    let raw = vk::Handle::as_raw(pipeline);
    pipe_stages_map()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&raw)
        .copied()
}

/// Whether same-PSO compute dispatch DGC is enabled (`VICTORY_VK_DGC_COMPUTE`,
/// default OFF; `1`/`on`/`true` enables). Explicit GPU preprocess + barrier on
/// small compute batches added +3.0 ms GPU exec on RTX 5070 Ti (#3341 vs #3342).
#[inline]
pub fn compute_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let v = std::env::var("VICTORY_VK_DGC_COMPUTE").ok();
        parse_compute_enabled(v.as_deref())
    })
}

fn parse_compute_enabled(raw: Option<&str>) -> bool {
    matches!(
        raw,
        Some(v)
            if v.eq_ignore_ascii_case("1")
                || v.eq_ignore_ascii_case("on")
                || v.eq_ignore_ascii_case("true")
    )
}

/// Minimum draws required to emit a graphics DGC batch (`VICTORY_VK_DGC_MIN_BATCH`,
/// default `4`, clamped to `1..=64`).
#[inline]
pub fn min_batch() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        let v = std::env::var("VICTORY_VK_DGC_MIN_BATCH").ok();
        parse_batch_threshold(v.as_deref(), 4)
    })
}

/// Whether compute DGC skips explicit `vkCmdPreprocessGeneratedCommandsEXT`
/// and runs `vkCmdExecuteGeneratedCommandsEXT` with `isPreprocessed = VK_FALSE`
/// (`VICTORY_VK_DGC_COMPUTE_NO_PREPROCESS`, default ON; `0`/`off`/`false`
/// reverts to explicit preprocess).
///
/// The layout is created without `EXPLICIT_PREPROCESS_BIT_EXT`, while
/// `preprocess_address` / `preprocess_size` remain populated from
/// `getGeneratedCommandsMemoryRequirementsEXT` as required by Vulkan/NVIDIA.
#[inline]
pub fn compute_no_preprocess() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let v = std::env::var("VICTORY_VK_DGC_COMPUTE_NO_PREPROCESS").ok();
        parse_compute_enabled(v.as_deref())
    })
}

/// Minimum dispatches required to emit a compute DGC batch (`VICTORY_VK_DGC_COMPUTE_MIN_BATCH`,
/// default `8`, clamped to `1..=64`).
#[inline]
pub fn compute_min_batch() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        let v = std::env::var("VICTORY_VK_DGC_COMPUTE_MIN_BATCH").ok();
        parse_batch_threshold(v.as_deref(), 8)
    })
}

fn parse_batch_threshold(raw: Option<&str>, default: usize) -> usize {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .map_or(default, |n| n.clamp(1, 64))
}

/// Pure-Rust computation of `(push_off, action_off, stride)` for a same-PSO
/// compute DGC layout (`[PUSH_CONSTANT?] + DISPATCH`).
#[inline]
pub fn compute_layout_offsets(push_bytes: u32) -> (u32, u32, u32) {
    let push_bytes = (push_bytes + 3) & !3;
    let push_off = 0u32;
    let action_off = (push_bytes + 3) & !3;
    let stride = (action_off + 12 + 7) & !7;
    (push_off, action_off, stride)
}

/// Diagnostic opt-out toggles (default OFF, i.e., feature enabled).
#[inline]
pub fn no_mesh() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_DGC_NO_MESH").is_ok_and(|v| v == "1"))
}

#[inline]
pub fn no_gather() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_DGC_NO_GATHER").is_ok_and(|v| v == "1"))
}

#[inline]
pub fn no_uav() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_DGC_NO_UAV").is_ok_and(|v| v == "1"))
}

#[inline]
pub fn no_preprocess() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_DGC_NO_PREPROCESS").is_ok_and(|v| v == "1"))
}

/// Enables in-pass DGC batching (`isPreprocessed = VK_FALSE` inside an open
/// render pass, layout created without `EXPLICIT_PREPROCESS_BIT_EXT`).
/// `VICTORY_VK_DGC_IN_PASS=1` enables it; `0` or unset disables it.
#[inline]
pub fn in_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_DGC_IN_PASS").is_ok_and(|v| v == "1"))
}

/// Snapshot of one emitted DGC batch for the last-32 device-fault ring buffer.
#[derive(Clone, Copy, Debug, Default)]
pub struct RecentBatch {
    pub batch_idx: u64,
    pub count: u32,
    pub kind: u8,
    pub cross_pso: bool,
    pub any_uav: bool,
    pub push_bytes: u32,
    pub vb_mask: u32,
    pub shader_stages: u32,
    pub gather_count: u32,
    pub seq_va: u64,
    pub pp_va: u64,
    pub pp_size: u64,
}

const RECENT_CAP: usize = 32;
struct RecentRing {
    next: u64,
    items: [RecentBatch; RECENT_CAP],
}

fn recent_ring() -> &'static std::sync::Mutex<RecentRing> {
    static RING: std::sync::OnceLock<std::sync::Mutex<RecentRing>> = std::sync::OnceLock::new();
    RING.get_or_init(|| {
        std::sync::Mutex::new(RecentRing {
            next: 0,
            items: [RecentBatch::default(); RECENT_CAP],
        })
    })
}

pub fn record_recent_batch(mut b: RecentBatch) -> u64 {
    let mut ring = recent_ring().lock().unwrap_or_else(|e| e.into_inner());
    let idx = ring.next;
    ring.next += 1;
    b.batch_idx = idx;
    ring.items[(idx as usize) % RECENT_CAP] = b;
    idx
}

pub fn format_recent_batches() -> String {
    use std::fmt::Write;
    let ring = recent_ring().lock().unwrap_or_else(|e| e.into_inner());
    if ring.next == 0 {
        return String::new();
    }
    let total = ring.next;
    let n = total.min(RECENT_CAP as u64) as usize;
    let start = total - n as u64;
    let mut out = format!("victory-vk: last {n} DGC batches (total {total}):\n");
    for i in start..total {
        let b = ring.items[(i as usize) % RECENT_CAP];
        let kind = match b.kind {
            0 => "Draw",
            1 => "DrawIndexed",
            2 => "Mesh",
            3 => "Dispatch",
            _ => "?",
        };
        let _ = writeln!(
            out,
            "  dgc[{}] kind={} count={} cross={} uav={} push={} vb={:#x} stages={:#x} gather={} seq={:#x} pp={:#x}({})",
            b.batch_idx,
            kind,
            b.count,
            b.cross_pso,
            b.any_uav,
            b.push_bytes,
            b.vb_mask,
            b.shader_stages,
            b.gather_count,
            b.seq_va,
            b.pp_va,
            b.pp_size,
        );
    }
    out
}

/// 10-second DGC diagnostic counters.
#[derive(Default)]
pub struct DgcCounters {
    pub batches: std::sync::atomic::AtomicU64,
    pub draws: std::sync::atomic::AtomicU64,
    pub fallback_small: std::sync::atomic::AtomicU64,
    pub gather_draws: std::sync::atomic::AtomicU64,
    pub exec_set_switches: std::sync::atomic::AtomicU64,
    pub same_pso_batches: std::sync::atomic::AtomicU64,
    pub in_pass_batches: std::sync::atomic::AtomicU64,
    pub in_pass_draws: std::sync::atomic::AtomicU64,
    pub compute_batches: std::sync::atomic::AtomicU64,
    pub compute_dispatches: std::sync::atomic::AtomicU64,
    pub compute_fallback_small: std::sync::atomic::AtomicU64,
    pub fb_pass_open: std::sync::atomic::AtomicU64,
    pub fb_robust: std::sync::atomic::AtomicU64,
    pub fb_stages: std::sync::atomic::AtomicU64,
    pub fb_zero_len: std::sync::atomic::AtomicU64,
}

pub static COUNTERS: DgcCounters = DgcCounters {
    batches: std::sync::atomic::AtomicU64::new(0),
    draws: std::sync::atomic::AtomicU64::new(0),
    fallback_small: std::sync::atomic::AtomicU64::new(0),
    gather_draws: std::sync::atomic::AtomicU64::new(0),
    exec_set_switches: std::sync::atomic::AtomicU64::new(0),
    same_pso_batches: std::sync::atomic::AtomicU64::new(0),
    in_pass_batches: std::sync::atomic::AtomicU64::new(0),
    in_pass_draws: std::sync::atomic::AtomicU64::new(0),
    compute_batches: std::sync::atomic::AtomicU64::new(0),
    compute_dispatches: std::sync::atomic::AtomicU64::new(0),
    compute_fallback_small: std::sync::atomic::AtomicU64::new(0),
    fb_pass_open: std::sync::atomic::AtomicU64::new(0),
    fb_robust: std::sync::atomic::AtomicU64::new(0),
    fb_stages: std::sync::atomic::AtomicU64::new(0),
    fb_zero_len: std::sync::atomic::AtomicU64::new(0),
};

/// Periodically logs DGC batching statistics every 10 seconds.
pub fn maybe_log_counters() {
    use std::sync::atomic::{AtomicU64, Ordering};
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let now_ms = START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64;
    let prev = LAST_MS.load(Ordering::Relaxed);
    if now_ms.saturating_sub(prev) < 10_000 {
        return;
    }
    if LAST_MS
        .compare_exchange(prev, now_ms, Ordering::Relaxed, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    let batches = COUNTERS.batches.swap(0, Ordering::Relaxed);
    let draws = COUNTERS.draws.swap(0, Ordering::Relaxed);
    let fallback_small = COUNTERS.fallback_small.swap(0, Ordering::Relaxed);
    let gather_draws = COUNTERS.gather_draws.swap(0, Ordering::Relaxed);
    let exec_set_switches = COUNTERS.exec_set_switches.swap(0, Ordering::Relaxed);
    let same_pso_batches = COUNTERS.same_pso_batches.swap(0, Ordering::Relaxed);
    let in_pass_batches = COUNTERS.in_pass_batches.swap(0, Ordering::Relaxed);
    let in_pass_draws = COUNTERS.in_pass_draws.swap(0, Ordering::Relaxed);
    let compute_batches = COUNTERS.compute_batches.swap(0, Ordering::Relaxed);
    let compute_dispatches = COUNTERS.compute_dispatches.swap(0, Ordering::Relaxed);
    let compute_fallback_small = COUNTERS.compute_fallback_small.swap(0, Ordering::Relaxed);
    let fb_pass_open = COUNTERS.fb_pass_open.swap(0, Ordering::Relaxed);
    let fb_robust = COUNTERS.fb_robust.swap(0, Ordering::Relaxed);
    let fb_stages = COUNTERS.fb_stages.swap(0, Ordering::Relaxed);
    let fb_zero_len = COUNTERS.fb_zero_len.swap(0, Ordering::Relaxed);
    if batches > 0 || fallback_small > 0 || compute_batches > 0 || compute_fallback_small > 0 {
        tracing::info!(
            batches,
            draws,
            fallback_small,
            gather_draws,
            exec_set_switches,
            same_pso_batches,
            in_pass_batches,
            in_pass_draws,
            compute_batches,
            compute_dispatches,
            compute_fallback_small,
            fb_pass_open,
            fb_robust,
            fb_stages,
            fb_zero_len,
            "dgc: batches={batches} draws={draws} fallback_small={fallback_small} gather_draws={gather_draws} exec_set_switches={exec_set_switches} same_pso_batches={same_pso_batches} in_pass_batches={in_pass_batches} in_pass_draws={in_pass_draws} compute_batches={compute_batches} compute_dispatches={compute_dispatches} compute_fallback_small={compute_fallback_small} fb_pass_open={fb_pass_open} fb_robust={fb_robust} fb_stages={fb_stages} fb_zero_len={fb_zero_len}"
        );
    }
}

/// Minimal pure-Rust SPIR-V 1.5 compute shader for batched BDA arg-gather.
///
/// ```glsl
/// #version 450
/// #extension GL_EXT_buffer_reference : require
/// #extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
/// layout(local_size_x = 64) in;
/// layout(buffer_reference, std430, buffer_reference_align = 4) buffer U32Ptr { uint v; };
/// struct Entry { uint64_t src_va; uint dst_off; uint dwords; };
/// layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Entries { Entry e[]; };
/// layout(push_constant) uniform PC { uint64_t entries_va; uint64_t seq_base_va; uint count; uint _pad; } pc;
/// void main() {
///     uint idx = gl_GlobalInvocationID.x;
///     if (idx >= pc.count) return;
///     uint64_t src = Entries(pc.entries_va).e[idx].src_va;
///     uint dst_off = Entries(pc.entries_va).e[idx].dst_off;
///     uint dwords = Entries(pc.entries_va).e[idx].dwords;
///     uint64_t dst = pc.seq_base_va + uint64_t(dst_off);
///     for (uint i = 0u; i < dwords; ++i) {
///         U32Ptr(dst + uint64_t(i * 4u)).v = U32Ptr(src + uint64_t(i * 4u)).v;
///     }
/// }
/// ```
fn batched_gather_compute_spv() -> Vec<u32> {
    struct Asm {
        next_id: u32,
        caps: Vec<u32>,
        exts: Vec<u32>,
        mem_model: Vec<u32>,
        entries: Vec<u32>,
        modes: Vec<u32>,
        decos: Vec<u32>,
        types: Vec<u32>,
        code: Vec<u32>,
    }
    impl Asm {
        fn new() -> Self {
            Self {
                next_id: 1,
                caps: Vec::new(),
                exts: Vec::new(),
                mem_model: Vec::new(),
                entries: Vec::new(),
                modes: Vec::new(),
                decos: Vec::new(),
                types: Vec::new(),
                code: Vec::new(),
            }
        }
        fn id(&mut self) -> u32 {
            let r = self.next_id;
            self.next_id += 1;
            r
        }
        fn emit(v: &mut Vec<u32>, op: u16, ops: &[u32]) {
            v.push((((ops.len() + 1) as u32) << 16) | (op as u32));
            v.extend_from_slice(ops);
        }
        fn str_words(s: &str) -> Vec<u32> {
            let b = s.as_bytes();
            let mut w = Vec::with_capacity((b.len() + 4) / 4);
            let mut cur = 0u32;
            let mut shift = 0;
            for &ch in b {
                cur |= (ch as u32) << shift;
                shift += 8;
                if shift == 32 {
                    w.push(cur);
                    cur = 0;
                    shift = 0;
                }
            }
            w.push(cur);
            w
        }
        fn finish(self) -> Vec<u32> {
            let mut out = vec![0x0723_0203, 0x0001_0500, 0, self.next_id, 0];
            out.extend_from_slice(&self.caps);
            out.extend_from_slice(&self.exts);
            out.extend_from_slice(&self.mem_model);
            out.extend_from_slice(&self.entries);
            out.extend_from_slice(&self.modes);
            out.extend_from_slice(&self.decos);
            out.extend_from_slice(&self.types);
            out.extend_from_slice(&self.code);
            out
        }
    }

    let mut s = Asm::new();
    Asm::emit(&mut s.caps, 17, &[1]); // Shader
    Asm::emit(&mut s.caps, 17, &[11]); // Int64
    Asm::emit(&mut s.caps, 17, &[5347]); // PhysicalStorageBufferAddresses
    let ext = Asm::str_words("SPV_KHR_physical_storage_buffer");
    Asm::emit(&mut s.exts, 10, &ext);
    Asm::emit(&mut s.mem_model, 14, &[5348, 1]); // PhysicalStorageBuffer64, GLSL450

    let void = s.id();
    let bool_t = s.id();
    let fn_void = s.id();
    let main_fn = s.id();
    let u32_t = s.id();
    let u64_t = s.id();
    let uvec3_t = s.id();
    let p_in_uvec3 = s.id();
    let p_in_u32 = s.id();
    let p_fn_u32 = s.id();
    let gid_var = s.id();

    let pc_struct = s.id();
    let p_pc = s.id();
    let p_pc_u64 = s.id();
    let p_pc_u32 = s.id();
    let pc_var = s.id();

    let u32_block = s.id();
    let p_psb_u32_blk = s.id();
    let p_psb_u32 = s.id();

    let c_u0 = s.id();
    let c_u1 = s.id();
    let c_u2 = s.id();
    let c_u3 = s.id();
    let c_u4_64 = s.id();
    let c_u8_64 = s.id();
    let c_u12_64 = s.id();
    let c_u16_64 = s.id();

    let mut ep = vec![5, main_fn];
    ep.extend_from_slice(&Asm::str_words("main"));
    ep.push(gid_var);
    ep.push(pc_var);
    Asm::emit(&mut s.entries, 15, &ep);
    Asm::emit(&mut s.modes, 16, &[main_fn, 17, 64, 1, 1]); // LocalSize 64,1,1

    Asm::emit(&mut s.decos, 71, &[gid_var, 11, 28]); // BuiltIn GlobalInvocationId
    Asm::emit(&mut s.decos, 71, &[pc_struct, 2]); // Block
    Asm::emit(&mut s.decos, 72, &[pc_struct, 0, 35, 0]); // entries_va
    Asm::emit(&mut s.decos, 72, &[pc_struct, 1, 35, 8]); // seq_base_va
    Asm::emit(&mut s.decos, 72, &[pc_struct, 2, 35, 16]); // count
    Asm::emit(&mut s.decos, 72, &[pc_struct, 3, 35, 20]); // _pad
    Asm::emit(&mut s.decos, 71, &[u32_block, 2]); // Block
    Asm::emit(&mut s.decos, 72, &[u32_block, 0, 35, 0]);

    Asm::emit(&mut s.types, 19, &[void]);
    Asm::emit(&mut s.types, 20, &[bool_t]);
    Asm::emit(&mut s.types, 33, &[fn_void, void]);
    Asm::emit(&mut s.types, 21, &[u32_t, 32, 0]);
    Asm::emit(&mut s.types, 21, &[u64_t, 64, 0]);
    Asm::emit(&mut s.types, 23, &[uvec3_t, u32_t, 3]);
    Asm::emit(&mut s.types, 32, &[p_in_uvec3, 1, uvec3_t]);
    Asm::emit(&mut s.types, 32, &[p_in_u32, 1, u32_t]);
    Asm::emit(&mut s.types, 32, &[p_fn_u32, 7, u32_t]); // Function
    Asm::emit(&mut s.types, 30, &[pc_struct, u64_t, u64_t, u32_t, u32_t]);
    Asm::emit(&mut s.types, 32, &[p_pc, 9, pc_struct]);
    Asm::emit(&mut s.types, 32, &[p_pc_u64, 9, u64_t]);
    Asm::emit(&mut s.types, 32, &[p_pc_u32, 9, u32_t]);
    Asm::emit(&mut s.types, 30, &[u32_block, u32_t]);
    Asm::emit(&mut s.types, 32, &[p_psb_u32_blk, 5349, u32_block]);
    Asm::emit(&mut s.types, 32, &[p_psb_u32, 5349, u32_t]);

    Asm::emit(&mut s.types, 43, &[u32_t, c_u0, 0]);
    Asm::emit(&mut s.types, 43, &[u32_t, c_u1, 1]);
    Asm::emit(&mut s.types, 43, &[u32_t, c_u2, 2]);
    Asm::emit(&mut s.types, 43, &[u32_t, c_u3, 3]);
    Asm::emit(&mut s.types, 43, &[u64_t, c_u4_64, 4, 0]);
    Asm::emit(&mut s.types, 43, &[u64_t, c_u8_64, 8, 0]);
    Asm::emit(&mut s.types, 43, &[u64_t, c_u12_64, 12, 0]);
    Asm::emit(&mut s.types, 43, &[u64_t, c_u16_64, 16, 0]);

    Asm::emit(&mut s.types, 59, &[p_in_uvec3, gid_var, 1]);
    Asm::emit(&mut s.types, 59, &[p_pc, pc_var, 9]);

    let lbl_entry = s.id();
    let lbl_body = s.id();
    let lbl_exit = s.id();
    let lbl_loop_hdr = s.id();
    let lbl_loop_body = s.id();
    let lbl_loop_cont = s.id();
    let lbl_loop_merge = s.id();
    let i_var = s.id();

    let gid_p = s.id();
    let idx = s.id();
    let cnt_p = s.id();
    let cnt = s.id();
    let cond = s.id();

    let ent_va_p = s.id();
    let ent_va = s.id();
    let seq_va_p = s.id();
    let seq_va = s.id();
    let idx64 = s.id();
    let ent_off = s.id();
    let ent_addr = s.id();
    let ent_lo_blk = s.id();
    let ent_lo_p = s.id();
    let ent_lo = s.id();
    let ent_hi_addr = s.id();
    let ent_hi_blk = s.id();
    let ent_hi_p = s.id();
    let ent_hi = s.id();
    let src_lo64 = s.id();
    let src_hi64 = s.id();
    let c_u32_64 = s.id();
    Asm::emit(&mut s.types, 43, &[u64_t, c_u32_64, 32, 0]);
    let src_hi_sh = s.id();
    let src_va = s.id();

    let dst_off_addr = s.id();
    let dst_off_blk = s.id();
    let dst_off_p = s.id();
    let dst_off = s.id();
    let dst_off64 = s.id();
    let dst_va = s.id();

    let dw_addr = s.id();
    let dw_blk = s.id();
    let dw_p = s.id();
    let dwords = s.id();

    let i_cur = s.id();
    let lcond = s.id();
    let i64 = s.id();
    let byte_off = s.id();
    let s_addr = s.id();
    let d_addr = s.id();
    let s_blk = s.id();
    let d_blk = s.id();
    let s_p = s.id();
    let d_p = s.id();
    let val = s.id();
    let i_next = s.id();

    Asm::emit(&mut s.code, 54, &[void, main_fn, 0, fn_void]);
    Asm::emit(&mut s.code, 248, &[lbl_entry]);
    Asm::emit(&mut s.code, 59, &[p_fn_u32, i_var, 7]);
    Asm::emit(&mut s.code, 65, &[p_in_u32, gid_p, gid_var, c_u0]);
    Asm::emit(&mut s.code, 61, &[u32_t, idx, gid_p]);
    Asm::emit(&mut s.code, 65, &[p_pc_u32, cnt_p, pc_var, c_u2]);
    Asm::emit(&mut s.code, 61, &[u32_t, cnt, cnt_p]);
    Asm::emit(&mut s.code, 176, &[bool_t, cond, idx, cnt]); // ULessThan
    Asm::emit(&mut s.code, 247, &[lbl_exit, 0]); // SelectionMerge
    Asm::emit(&mut s.code, 250, &[cond, lbl_body, lbl_exit]);

    Asm::emit(&mut s.code, 248, &[lbl_body]);
    Asm::emit(&mut s.code, 65, &[p_pc_u64, ent_va_p, pc_var, c_u0]);
    Asm::emit(&mut s.code, 61, &[u64_t, ent_va, ent_va_p]);
    Asm::emit(&mut s.code, 65, &[p_pc_u64, seq_va_p, pc_var, c_u1]);
    Asm::emit(&mut s.code, 61, &[u64_t, seq_va, seq_va_p]);
    Asm::emit(&mut s.code, 113, &[u64_t, idx64, idx]); // UConvert
    Asm::emit(&mut s.code, 132, &[u64_t, ent_off, idx64, c_u16_64]); // IMul
    Asm::emit(&mut s.code, 128, &[u64_t, ent_addr, ent_va, ent_off]); // IAdd

    // src_va (u64 loaded as 2 u32s to only need 4-byte alignment)
    Asm::emit(&mut s.code, 120, &[p_psb_u32_blk, ent_lo_blk, ent_addr]);
    Asm::emit(&mut s.code, 65, &[p_psb_u32, ent_lo_p, ent_lo_blk, c_u0]);
    Asm::emit(&mut s.code, 61, &[u32_t, ent_lo, ent_lo_p, 2, 4]);
    Asm::emit(&mut s.code, 128, &[u64_t, ent_hi_addr, ent_addr, c_u4_64]);
    Asm::emit(&mut s.code, 120, &[p_psb_u32_blk, ent_hi_blk, ent_hi_addr]);
    Asm::emit(&mut s.code, 65, &[p_psb_u32, ent_hi_p, ent_hi_blk, c_u0]);
    Asm::emit(&mut s.code, 61, &[u32_t, ent_hi, ent_hi_p, 2, 4]);
    Asm::emit(&mut s.code, 113, &[u64_t, src_lo64, ent_lo]);
    Asm::emit(&mut s.code, 113, &[u64_t, src_hi64, ent_hi]);
    Asm::emit(&mut s.code, 196, &[u64_t, src_hi_sh, src_hi64, c_u32_64]); // ShiftLeftLogical
    Asm::emit(&mut s.code, 197, &[u64_t, src_va, src_lo64, src_hi_sh]); // BitwiseOr

    // dst_off (+8)
    Asm::emit(&mut s.code, 128, &[u64_t, dst_off_addr, ent_addr, c_u8_64]);
    Asm::emit(
        &mut s.code,
        120,
        &[p_psb_u32_blk, dst_off_blk, dst_off_addr],
    );
    Asm::emit(&mut s.code, 65, &[p_psb_u32, dst_off_p, dst_off_blk, c_u0]);
    Asm::emit(&mut s.code, 61, &[u32_t, dst_off, dst_off_p, 2, 4]);
    Asm::emit(&mut s.code, 113, &[u64_t, dst_off64, dst_off]);
    Asm::emit(&mut s.code, 128, &[u64_t, dst_va, seq_va, dst_off64]);

    // dwords (+12)
    Asm::emit(&mut s.code, 128, &[u64_t, dw_addr, ent_addr, c_u12_64]);
    Asm::emit(&mut s.code, 120, &[p_psb_u32_blk, dw_blk, dw_addr]);
    Asm::emit(&mut s.code, 65, &[p_psb_u32, dw_p, dw_blk, c_u0]);
    Asm::emit(&mut s.code, 61, &[u32_t, dwords, dw_p, 2, 4]);

    // i = 0
    Asm::emit(&mut s.code, 62, &[i_var, c_u0]);
    Asm::emit(&mut s.code, 249, &[lbl_loop_hdr]);

    Asm::emit(&mut s.code, 248, &[lbl_loop_hdr]);
    Asm::emit(&mut s.code, 61, &[u32_t, i_cur, i_var]);
    Asm::emit(&mut s.code, 176, &[bool_t, lcond, i_cur, dwords]);
    Asm::emit(&mut s.code, 246, &[lbl_loop_merge, lbl_loop_cont, 0]); // LoopMerge
    Asm::emit(&mut s.code, 250, &[lcond, lbl_loop_body, lbl_loop_merge]);

    Asm::emit(&mut s.code, 248, &[lbl_loop_body]);
    Asm::emit(&mut s.code, 113, &[u64_t, i64, i_cur]);
    Asm::emit(&mut s.code, 132, &[u64_t, byte_off, i64, c_u4_64]);
    Asm::emit(&mut s.code, 128, &[u64_t, s_addr, src_va, byte_off]);
    Asm::emit(&mut s.code, 128, &[u64_t, d_addr, dst_va, byte_off]);
    Asm::emit(&mut s.code, 120, &[p_psb_u32_blk, s_blk, s_addr]);
    Asm::emit(&mut s.code, 120, &[p_psb_u32_blk, d_blk, d_addr]);
    Asm::emit(&mut s.code, 65, &[p_psb_u32, s_p, s_blk, c_u0]);
    Asm::emit(&mut s.code, 65, &[p_psb_u32, d_p, d_blk, c_u0]);
    Asm::emit(&mut s.code, 61, &[u32_t, val, s_p, 2, 4]);
    Asm::emit(&mut s.code, 62, &[d_p, val, 2, 4]);
    Asm::emit(&mut s.code, 249, &[lbl_loop_cont]);

    Asm::emit(&mut s.code, 248, &[lbl_loop_cont]);
    Asm::emit(&mut s.code, 128, &[u32_t, i_next, i_cur, c_u1]);
    Asm::emit(&mut s.code, 62, &[i_var, i_next]);
    Asm::emit(&mut s.code, 249, &[lbl_loop_hdr]);

    Asm::emit(&mut s.code, 248, &[lbl_loop_merge]);
    Asm::emit(&mut s.code, 249, &[lbl_exit]);

    Asm::emit(&mut s.code, 248, &[lbl_exit]);
    Asm::emit(&mut s.code, 253, &[]);
    Asm::emit(&mut s.code, 56, &[]);
    s.finish()
}

// ── Kill-Test 3: Hardware VVL Probe ─────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{Device, Options, take_messages};

    // ── Minimal pure-Rust SPIR-V 1.5 assembler ──────────────────────────────

    const OP_CAPABILITY: u16 = 17;
    const OP_EXTENSION: u16 = 10;
    const OP_MEMORY_MODEL: u16 = 14;
    const OP_ENTRY_POINT: u16 = 15;
    const OP_EXECUTION_MODE: u16 = 16;
    const OP_DECORATE: u16 = 71;
    const OP_MEMBER_DECORATE: u16 = 72;
    const OP_TYPE_VOID: u16 = 19;
    const OP_TYPE_BOOL: u16 = 20;
    const OP_TYPE_INT: u16 = 21;
    const OP_TYPE_FLOAT: u16 = 22;
    const OP_TYPE_VECTOR: u16 = 23;
    const OP_TYPE_ARRAY: u16 = 28;
    const OP_TYPE_STRUCT: u16 = 30;
    const OP_TYPE_POINTER: u16 = 32;
    const OP_TYPE_FUNCTION: u16 = 33;
    const OP_CONSTANT: u16 = 43;
    const OP_FUNCTION: u16 = 54;
    const OP_FUNCTION_END: u16 = 56;
    const OP_VARIABLE: u16 = 59;
    const OP_LOAD: u16 = 61;
    const OP_STORE: u16 = 62;
    const OP_ACCESS_CHAIN: u16 = 65;
    const OP_COMPOSITE_CONSTRUCT: u16 = 80;
    const OP_COMPOSITE_EXTRACT: u16 = 81;
    const OP_I_ADD: u16 = 128;
    const OP_BITWISE_AND: u16 = 199;
    const OP_I_EQUAL: u16 = 170;
    const OP_SELECT: u16 = 169;
    const OP_CONVERT_PTR_TO_U: u16 = 117;
    const OP_CONVERT_U_TO_PTR: u16 = 120;
    const OP_LABEL: u16 = 248;
    const OP_RETURN: u16 = 253;
    const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;

    const CAP_SHADER: u32 = 1;
    const CAP_INT64: u32 = 11;
    const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
    const CAP_MESH_SHADING_EXT: u32 = 5283;

    const SC_INPUT: u32 = 1;
    const SC_OUTPUT: u32 = 3;
    const SC_PUSH_CONSTANT: u32 = 9;
    const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

    const DEC_BLOCK: u32 = 2;
    const DEC_ARRAY_STRIDE: u32 = 6;
    const DEC_BUILTIN: u32 = 11;
    const DEC_LOCATION: u32 = 30;
    const DEC_OFFSET: u32 = 35;

    const BI_POSITION: u32 = 0;
    const BI_VERTEX_INDEX: u32 = 42;
    const BI_PRIMITIVE_TRIANGLE_INDICES_EXT: u32 = 5294;

    const EM_ORIGIN_UPPER_LEFT: u32 = 7;
    const EM_LOCAL_SIZE: u32 = 17;
    const EM_OUTPUT_VERTICES: u32 = 26;
    const EM_OUTPUT_PRIMITIVES_EXT: u32 = 5270;
    const EM_OUTPUT_TRIANGLES_EXT: u32 = 5298;

    const EXEC_MODEL_VERTEX: u32 = 0;
    const EXEC_MODEL_FRAGMENT: u32 = 4;
    const EXEC_MODEL_GL_COMPUTE: u32 = 5;
    const EXEC_MODEL_MESH_EXT: u32 = 5365;

    struct Spv {
        next_id: u32,
        caps: Vec<u32>,
        exts: Vec<u32>,
        mem_model: Vec<u32>,
        entries: Vec<u32>,
        modes: Vec<u32>,
        decos: Vec<u32>,
        types: Vec<u32>,
        code: Vec<u32>,
    }

    impl Spv {
        fn new() -> Self {
            Self {
                next_id: 1,
                caps: Vec::new(),
                exts: Vec::new(),
                mem_model: Vec::new(),
                entries: Vec::new(),
                modes: Vec::new(),
                decos: Vec::new(),
                types: Vec::new(),
                code: Vec::new(),
            }
        }
        fn id(&mut self) -> u32 {
            let i = self.next_id;
            self.next_id += 1;
            i
        }
        fn emit(dst: &mut Vec<u32>, op: u16, words: &[u32]) {
            dst.push((((words.len() + 1) as u32) << 16) | op as u32);
            dst.extend_from_slice(words);
        }
        fn str_words(s: &str) -> Vec<u32> {
            let bytes = s.as_bytes();
            let mut w = vec![0u32; (bytes.len() + 4) / 4];
            for (i, &b) in bytes.iter().enumerate() {
                w[i / 4] |= (b as u32) << ((i % 4) * 8);
            }
            w
        }
        fn cap(&mut self, c: u32) {
            Self::emit(&mut self.caps, OP_CAPABILITY, &[c]);
        }
        fn ext(&mut self, name: &str) {
            let sw = Self::str_words(name);
            Self::emit(&mut self.exts, OP_EXTENSION, &sw);
        }
        fn memory_model(&mut self, addr: u32, mem: u32) {
            Self::emit(&mut self.mem_model, OP_MEMORY_MODEL, &[addr, mem]);
        }
        fn entry(&mut self, model: u32, func: u32, name: &str, iface: &[u32]) {
            let mut w = vec![model, func];
            w.extend(Self::str_words(name));
            w.extend_from_slice(iface);
            Self::emit(&mut self.entries, OP_ENTRY_POINT, &w);
        }
        fn mode(&mut self, func: u32, m: u32, extra: &[u32]) {
            let mut w = vec![func, m];
            w.extend_from_slice(extra);
            Self::emit(&mut self.modes, OP_EXECUTION_MODE, &w);
        }
        fn deco(&mut self, target: u32, d: u32, extra: &[u32]) {
            let mut w = vec![target, d];
            w.extend_from_slice(extra);
            Self::emit(&mut self.decos, OP_DECORATE, &w);
        }
        fn mdeco(&mut self, target: u32, member: u32, d: u32, extra: &[u32]) {
            let mut w = vec![target, member, d];
            w.extend_from_slice(extra);
            Self::emit(&mut self.decos, OP_MEMBER_DECORATE, &w);
        }
        fn finish(self) -> Vec<u32> {
            let mut out = vec![0x0723_0203, 0x0001_0500, 0, self.next_id, 0];
            out.extend(self.caps);
            out.extend(self.exts);
            out.extend(self.mem_model);
            out.extend(self.entries);
            out.extend(self.modes);
            out.extend(self.decos);
            out.extend(self.types);
            out.extend(self.code);
            out
        }
    }

    /// Vertex shader reading `rect = (x0, y0, x1, y1)` from push constant offset 16.
    /// Outputs a quad corner based on `gl_VertexIndex & 3`:
    /// 0 -> (x0, y0), 1 -> (x1, y0), 2 -> (x0, y1), 3 -> (x1, y1).
    /// Pair with `TRIANGLE_STRIP` (4 verts) or `TRIANGLE_LIST` + indices `[0,1,2,2,1,3]`.
    fn vert_spv() -> Vec<u32> {
        let mut s = Spv::new();
        s.cap(CAP_SHADER);
        s.memory_model(0, 1);

        let void = s.id();
        let fn_void = s.id();
        let main_fn = s.id();
        let bool_t = s.id();
        let i32_t = s.id();
        let f32_t = s.id();
        let vec4_t = s.id();
        let pc_struct = s.id();
        let p_pc = s.id();
        let p_pc_vec4 = s.id();
        let p_in_i32 = s.id();
        let p_out_vec4 = s.id();
        let pc_var = s.id();
        let vidx_var = s.id();
        let pos_var = s.id();

        let c_i0 = s.id();
        let c_i1 = s.id();
        let c_i2 = s.id();
        let c_f0 = s.id();
        let c_f1 = s.id();

        s.entry(
            EXEC_MODEL_VERTEX,
            main_fn,
            "main",
            &[vidx_var, pos_var, pc_var],
        );
        s.deco(vidx_var, DEC_BUILTIN, &[BI_VERTEX_INDEX]);
        s.deco(pos_var, DEC_BUILTIN, &[BI_POSITION]);
        s.deco(pc_struct, DEC_BLOCK, &[]);
        s.mdeco(pc_struct, 0, DEC_OFFSET, &[0]); // color
        s.mdeco(pc_struct, 1, DEC_OFFSET, &[16]); // rect

        Spv::emit(&mut s.types, OP_TYPE_VOID, &[void]);
        Spv::emit(&mut s.types, OP_TYPE_FUNCTION, &[fn_void, void]);
        Spv::emit(&mut s.types, OP_TYPE_BOOL, &[bool_t]);
        Spv::emit(&mut s.types, OP_TYPE_INT, &[i32_t, 32, 1]);
        Spv::emit(&mut s.types, OP_TYPE_FLOAT, &[f32_t, 32]);
        Spv::emit(&mut s.types, OP_TYPE_VECTOR, &[vec4_t, f32_t, 4]);
        Spv::emit(&mut s.types, OP_TYPE_STRUCT, &[pc_struct, vec4_t, vec4_t]);
        Spv::emit(
            &mut s.types,
            OP_TYPE_POINTER,
            &[p_pc, SC_PUSH_CONSTANT, pc_struct],
        );
        Spv::emit(
            &mut s.types,
            OP_TYPE_POINTER,
            &[p_pc_vec4, SC_PUSH_CONSTANT, vec4_t],
        );
        Spv::emit(&mut s.types, OP_TYPE_POINTER, &[p_in_i32, SC_INPUT, i32_t]);
        Spv::emit(
            &mut s.types,
            OP_TYPE_POINTER,
            &[p_out_vec4, SC_OUTPUT, vec4_t],
        );
        Spv::emit(&mut s.types, OP_CONSTANT, &[i32_t, c_i0, 0]);
        Spv::emit(&mut s.types, OP_CONSTANT, &[i32_t, c_i1, 1]);
        Spv::emit(&mut s.types, OP_CONSTANT, &[i32_t, c_i2, 2]);
        Spv::emit(&mut s.types, OP_CONSTANT, &[f32_t, c_f0, 0.0f32.to_bits()]);
        Spv::emit(&mut s.types, OP_CONSTANT, &[f32_t, c_f1, 1.0f32.to_bits()]);
        Spv::emit(&mut s.types, OP_VARIABLE, &[p_pc, pc_var, SC_PUSH_CONSTANT]);
        Spv::emit(&mut s.types, OP_VARIABLE, &[p_in_i32, vidx_var, SC_INPUT]);
        Spv::emit(&mut s.types, OP_VARIABLE, &[p_out_vec4, pos_var, SC_OUTPUT]);

        let lbl = s.id();
        let rect_ptr = s.id();
        let rect = s.id();
        let x0 = s.id();
        let y0 = s.id();
        let x1 = s.id();
        let y1 = s.id();
        let vidx = s.id();
        let b0 = s.id();
        let b1 = s.id();
        let is_x0 = s.id();
        let is_y0 = s.id();
        let x = s.id();
        let y = s.id();
        let pos = s.id();

        Spv::emit(&mut s.code, OP_FUNCTION, &[void, main_fn, 0, fn_void]);
        Spv::emit(&mut s.code, OP_LABEL, &[lbl]);
        Spv::emit(
            &mut s.code,
            OP_ACCESS_CHAIN,
            &[p_pc_vec4, rect_ptr, pc_var, c_i1],
        );
        Spv::emit(&mut s.code, OP_LOAD, &[vec4_t, rect, rect_ptr]);
        Spv::emit(&mut s.code, OP_COMPOSITE_EXTRACT, &[f32_t, x0, rect, 0]);
        Spv::emit(&mut s.code, OP_COMPOSITE_EXTRACT, &[f32_t, y0, rect, 1]);
        Spv::emit(&mut s.code, OP_COMPOSITE_EXTRACT, &[f32_t, x1, rect, 2]);
        Spv::emit(&mut s.code, OP_COMPOSITE_EXTRACT, &[f32_t, y1, rect, 3]);
        Spv::emit(&mut s.code, OP_LOAD, &[i32_t, vidx, vidx_var]);
        Spv::emit(&mut s.code, OP_BITWISE_AND, &[i32_t, b0, vidx, c_i1]);
        Spv::emit(&mut s.code, OP_I_EQUAL, &[bool_t, is_x0, b0, c_i0]);
        Spv::emit(&mut s.code, OP_SELECT, &[f32_t, x, is_x0, x0, x1]);
        Spv::emit(&mut s.code, OP_BITWISE_AND, &[i32_t, b1, vidx, c_i2]);
        Spv::emit(&mut s.code, OP_I_EQUAL, &[bool_t, is_y0, b1, c_i0]);
        Spv::emit(&mut s.code, OP_SELECT, &[f32_t, y, is_y0, y0, y1]);
        Spv::emit(
            &mut s.code,
            OP_COMPOSITE_CONSTRUCT,
            &[vec4_t, pos, x, y, c_f0, c_f1],
        );
        Spv::emit(&mut s.code, OP_STORE, &[pos_var, pos]);
        Spv::emit(&mut s.code, OP_RETURN, &[]);
        Spv::emit(&mut s.code, OP_FUNCTION_END, &[]);
        s.finish()
    }

    /// Fragment shader outputting `pc.color` (or swizzled `(g, b, r, a)` when `swizzle`).
    fn frag_spv(swizzle: bool) -> Vec<u32> {
        let mut s = Spv::new();
        s.cap(CAP_SHADER);
        s.memory_model(0, 1);

        let void = s.id();
        let fn_void = s.id();
        let main_fn = s.id();
        let i32_t = s.id();
        let f32_t = s.id();
        let vec4_t = s.id();
        let pc_struct = s.id();
        let p_pc = s.id();
        let p_pc_vec4 = s.id();
        let p_out_vec4 = s.id();
        let pc_var = s.id();
        let out_var = s.id();
        let c_i0 = s.id();

        s.entry(EXEC_MODEL_FRAGMENT, main_fn, "main", &[out_var, pc_var]);
        s.mode(main_fn, EM_ORIGIN_UPPER_LEFT, &[]);
        s.deco(out_var, DEC_LOCATION, &[0]);
        s.deco(pc_struct, DEC_BLOCK, &[]);
        s.mdeco(pc_struct, 0, DEC_OFFSET, &[0]);
        s.mdeco(pc_struct, 1, DEC_OFFSET, &[16]);

        Spv::emit(&mut s.types, OP_TYPE_VOID, &[void]);
        Spv::emit(&mut s.types, OP_TYPE_FUNCTION, &[fn_void, void]);
        Spv::emit(&mut s.types, OP_TYPE_INT, &[i32_t, 32, 1]);
        Spv::emit(&mut s.types, OP_TYPE_FLOAT, &[f32_t, 32]);
        Spv::emit(&mut s.types, OP_TYPE_VECTOR, &[vec4_t, f32_t, 4]);
        Spv::emit(&mut s.types, OP_TYPE_STRUCT, &[pc_struct, vec4_t, vec4_t]);
        Spv::emit(
            &mut s.types,
            OP_TYPE_POINTER,
            &[p_pc, SC_PUSH_CONSTANT, pc_struct],
        );
        Spv::emit(
            &mut s.types,
            OP_TYPE_POINTER,
            &[p_pc_vec4, SC_PUSH_CONSTANT, vec4_t],
        );
        Spv::emit(
            &mut s.types,
            OP_TYPE_POINTER,
            &[p_out_vec4, SC_OUTPUT, vec4_t],
        );
        Spv::emit(&mut s.types, OP_CONSTANT, &[i32_t, c_i0, 0]);
        Spv::emit(&mut s.types, OP_VARIABLE, &[p_pc, pc_var, SC_PUSH_CONSTANT]);
        Spv::emit(&mut s.types, OP_VARIABLE, &[p_out_vec4, out_var, SC_OUTPUT]);

        let lbl = s.id();
        let col_ptr = s.id();
        let col = s.id();
        Spv::emit(&mut s.code, OP_FUNCTION, &[void, main_fn, 0, fn_void]);
        Spv::emit(&mut s.code, OP_LABEL, &[lbl]);
        Spv::emit(
            &mut s.code,
            OP_ACCESS_CHAIN,
            &[p_pc_vec4, col_ptr, pc_var, c_i0],
        );
        Spv::emit(&mut s.code, OP_LOAD, &[vec4_t, col, col_ptr]);
        if swizzle {
            let r = s.id();
            let g = s.id();
            let b = s.id();
            let a = s.id();
            let out_col = s.id();
            Spv::emit(&mut s.code, OP_COMPOSITE_EXTRACT, &[f32_t, r, col, 0]);
            Spv::emit(&mut s.code, OP_COMPOSITE_EXTRACT, &[f32_t, g, col, 1]);
            Spv::emit(&mut s.code, OP_COMPOSITE_EXTRACT, &[f32_t, b, col, 2]);
            Spv::emit(&mut s.code, OP_COMPOSITE_EXTRACT, &[f32_t, a, col, 3]);
            Spv::emit(
                &mut s.code,
                OP_COMPOSITE_CONSTRUCT,
                &[vec4_t, out_col, g, b, r, a],
            );
            Spv::emit(&mut s.code, OP_STORE, &[out_var, out_col]);
        } else {
            Spv::emit(&mut s.code, OP_STORE, &[out_var, col]);
        }
        Spv::emit(&mut s.code, OP_RETURN, &[]);
        Spv::emit(&mut s.code, OP_FUNCTION_END, &[]);
        s.finish()
    }

    /// Compute shader that copies 5 u32 words (`VkDrawIndexedIndirectCommand`)
    /// from `pc.src_va` to `pc.dst_va` using `PhysicalStorageBuffer`.
    fn gather_compute_spv() -> Vec<u32> {
        let mut s = Spv::new();
        s.cap(CAP_SHADER);
        s.cap(CAP_INT64);
        s.cap(CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES);
        s.ext("SPV_KHR_physical_storage_buffer");
        s.memory_model(2, 1); // PhysicalStorageBuffer64, GLSL450

        let void = s.id();
        let fn_void = s.id();
        let main_fn = s.id();
        let u32_t = s.id();
        let u64_t = s.id();
        let pc_struct = s.id();
        let p_pc = s.id();
        let p_pc_u64 = s.id();
        let u32_block = s.id();
        let p_psb_block = s.id();
        let p_psb_u32 = s.id();
        let pc_var = s.id();

        let c_i0 = s.id();
        let c_i1 = s.id();
        let c_u4 = s.id();

        s.entry(EXEC_MODEL_GL_COMPUTE, main_fn, "main", &[pc_var]);
        s.mode(main_fn, EM_LOCAL_SIZE, &[1, 1, 1]);
        s.deco(pc_struct, DEC_BLOCK, &[]);
        s.mdeco(pc_struct, 0, DEC_OFFSET, &[0]); // src_va
        s.mdeco(pc_struct, 1, DEC_OFFSET, &[8]); // dst_va
        s.deco(u32_block, DEC_BLOCK, &[]);
        s.mdeco(u32_block, 0, DEC_OFFSET, &[0]);

        Spv::emit(&mut s.types, OP_TYPE_VOID, &[void]);
        Spv::emit(&mut s.types, OP_TYPE_FUNCTION, &[fn_void, void]);
        Spv::emit(&mut s.types, OP_TYPE_INT, &[u32_t, 32, 0]);
        Spv::emit(&mut s.types, OP_TYPE_INT, &[u64_t, 64, 0]);
        Spv::emit(&mut s.types, OP_TYPE_STRUCT, &[pc_struct, u64_t, u64_t]);
        Spv::emit(
            &mut s.types,
            OP_TYPE_POINTER,
            &[p_pc, SC_PUSH_CONSTANT, pc_struct],
        );
        Spv::emit(
            &mut s.types,
            OP_TYPE_POINTER,
            &[p_pc_u64, SC_PUSH_CONSTANT, u64_t],
        );
        Spv::emit(&mut s.types, OP_TYPE_STRUCT, &[u32_block, u32_t]);
        Spv::emit(
            &mut s.types,
            OP_TYPE_POINTER,
            &[p_psb_block, SC_PHYSICAL_STORAGE_BUFFER, u32_block],
        );
        Spv::emit(
            &mut s.types,
            OP_TYPE_POINTER,
            &[p_psb_u32, SC_PHYSICAL_STORAGE_BUFFER, u32_t],
        );
        Spv::emit(&mut s.types, OP_CONSTANT, &[u32_t, c_i0, 0]);
        Spv::emit(&mut s.types, OP_CONSTANT, &[u32_t, c_i1, 1]);
        Spv::emit(&mut s.types, OP_CONSTANT, &[u64_t, c_u4, 4, 0]);
        Spv::emit(&mut s.types, OP_VARIABLE, &[p_pc, pc_var, SC_PUSH_CONSTANT]);

        let lbl = s.id();
        let src_p = s.id();
        let dst_p = s.id();
        let mut src_addr = s.id();
        let mut dst_addr = s.id();

        Spv::emit(&mut s.code, OP_FUNCTION, &[void, main_fn, 0, fn_void]);
        Spv::emit(&mut s.code, OP_LABEL, &[lbl]);
        Spv::emit(
            &mut s.code,
            OP_ACCESS_CHAIN,
            &[p_pc_u64, src_p, pc_var, c_i0],
        );
        Spv::emit(
            &mut s.code,
            OP_ACCESS_CHAIN,
            &[p_pc_u64, dst_p, pc_var, c_i1],
        );
        Spv::emit(&mut s.code, OP_LOAD, &[u64_t, src_addr, src_p]);
        Spv::emit(&mut s.code, OP_LOAD, &[u64_t, dst_addr, dst_p]);

        for i in 0..5 {
            let sb = s.id();
            let db = s.id();
            let su = s.id();
            let du = s.id();
            let v = s.id();
            Spv::emit(
                &mut s.code,
                OP_CONVERT_U_TO_PTR,
                &[p_psb_block, sb, src_addr],
            );
            Spv::emit(
                &mut s.code,
                OP_CONVERT_U_TO_PTR,
                &[p_psb_block, db, dst_addr],
            );
            Spv::emit(&mut s.code, OP_ACCESS_CHAIN, &[p_psb_u32, su, sb, c_i0]);
            Spv::emit(&mut s.code, OP_ACCESS_CHAIN, &[p_psb_u32, du, db, c_i0]);
            // MemoryOperands::Aligned = 2, alignment = 4
            Spv::emit(&mut s.code, OP_LOAD, &[u32_t, v, su, 2, 4]);
            Spv::emit(&mut s.code, OP_STORE, &[du, v, 2, 4]);
            if i < 4 {
                let ns = s.id();
                let nd = s.id();
                Spv::emit(&mut s.code, OP_I_ADD, &[u64_t, ns, src_addr, c_u4]);
                Spv::emit(&mut s.code, OP_I_ADD, &[u64_t, nd, dst_addr, c_u4]);
                src_addr = ns;
                dst_addr = nd;
            }
        }
        let _ = OP_CONVERT_PTR_TO_U;
        Spv::emit(&mut s.code, OP_RETURN, &[]);
        Spv::emit(&mut s.code, OP_FUNCTION_END, &[]);
        s.finish()
    }

    /// Mesh shader emitting a 2-triangle quad covering `pc.rect = (x0, y0, x1, y1)`.
    fn mesh_spv() -> Vec<u32> {
        let mut s = Spv::new();
        s.cap(CAP_SHADER);
        s.cap(CAP_MESH_SHADING_EXT);
        s.ext("SPV_EXT_mesh_shader");
        s.memory_model(0, 1);

        let void = s.id();
        let fn_void = s.id();
        let main_fn = s.id();
        let u32_t = s.id();
        let f32_t = s.id();
        let vec4_t = s.id();
        let uvec3_t = s.id();
        let arr_pos_t = s.id();
        let arr_idx_t = s.id();
        let pc_struct = s.id();
        let p_pc = s.id();
        let p_pc_vec4 = s.id();
        let p_out_arr_pos = s.id();
        let p_out_vec4 = s.id();
        let p_out_arr_idx = s.id();
        let p_out_uvec3 = s.id();
        let pc_var = s.id();
        let pos_var = s.id();
        let idx_var = s.id();

        let c_u0 = s.id();
        let c_u1 = s.id();
        let c_u2 = s.id();
        let c_u3 = s.id();
        let c_u4 = s.id();
        let c_f0 = s.id();
        let c_f1 = s.id();
        let c_tri0 = s.id();
        let c_tri1 = s.id();

        s.entry(
            EXEC_MODEL_MESH_EXT,
            main_fn,
            "main",
            &[pos_var, idx_var, pc_var],
        );
        s.mode(main_fn, EM_LOCAL_SIZE, &[1, 1, 1]);
        s.mode(main_fn, EM_OUTPUT_VERTICES, &[4]);
        s.mode(main_fn, EM_OUTPUT_PRIMITIVES_EXT, &[2]);
        s.mode(main_fn, EM_OUTPUT_TRIANGLES_EXT, &[]);
        s.deco(pos_var, DEC_BUILTIN, &[BI_POSITION]);
        s.deco(idx_var, DEC_BUILTIN, &[BI_PRIMITIVE_TRIANGLE_INDICES_EXT]);
        s.deco(arr_pos_t, DEC_ARRAY_STRIDE, &[16]);
        s.deco(arr_idx_t, DEC_ARRAY_STRIDE, &[12]);
        s.deco(pc_struct, DEC_BLOCK, &[]);
        s.mdeco(pc_struct, 0, DEC_OFFSET, &[0]);
        s.mdeco(pc_struct, 1, DEC_OFFSET, &[16]);

        Spv::emit(&mut s.types, OP_TYPE_VOID, &[void]);
        Spv::emit(&mut s.types, OP_TYPE_FUNCTION, &[fn_void, void]);
        Spv::emit(&mut s.types, OP_TYPE_INT, &[u32_t, 32, 0]);
        Spv::emit(&mut s.types, OP_TYPE_FLOAT, &[f32_t, 32]);
        Spv::emit(&mut s.types, OP_TYPE_VECTOR, &[vec4_t, f32_t, 4]);
        Spv::emit(&mut s.types, OP_TYPE_VECTOR, &[uvec3_t, u32_t, 3]);
        Spv::emit(&mut s.types, OP_CONSTANT, &[u32_t, c_u0, 0]);
        Spv::emit(&mut s.types, OP_CONSTANT, &[u32_t, c_u1, 1]);
        Spv::emit(&mut s.types, OP_CONSTANT, &[u32_t, c_u2, 2]);
        Spv::emit(&mut s.types, OP_CONSTANT, &[u32_t, c_u3, 3]);
        Spv::emit(&mut s.types, OP_CONSTANT, &[u32_t, c_u4, 4]);
        Spv::emit(&mut s.types, OP_CONSTANT, &[f32_t, c_f0, 0.0f32.to_bits()]);
        Spv::emit(&mut s.types, OP_CONSTANT, &[f32_t, c_f1, 1.0f32.to_bits()]);
        Spv::emit(&mut s.types, OP_TYPE_ARRAY, &[arr_pos_t, vec4_t, c_u4]);
        Spv::emit(&mut s.types, OP_TYPE_ARRAY, &[arr_idx_t, uvec3_t, c_u2]);
        Spv::emit(&mut s.types, OP_TYPE_STRUCT, &[pc_struct, vec4_t, vec4_t]);
        Spv::emit(
            &mut s.types,
            OP_TYPE_POINTER,
            &[p_pc, SC_PUSH_CONSTANT, pc_struct],
        );
        Spv::emit(
            &mut s.types,
            OP_TYPE_POINTER,
            &[p_pc_vec4, SC_PUSH_CONSTANT, vec4_t],
        );
        Spv::emit(
            &mut s.types,
            OP_TYPE_POINTER,
            &[p_out_arr_pos, SC_OUTPUT, arr_pos_t],
        );
        Spv::emit(
            &mut s.types,
            OP_TYPE_POINTER,
            &[p_out_vec4, SC_OUTPUT, vec4_t],
        );
        Spv::emit(
            &mut s.types,
            OP_TYPE_POINTER,
            &[p_out_arr_idx, SC_OUTPUT, arr_idx_t],
        );
        Spv::emit(
            &mut s.types,
            OP_TYPE_POINTER,
            &[p_out_uvec3, SC_OUTPUT, uvec3_t],
        );
        Spv::emit(&mut s.types, OP_VARIABLE, &[p_pc, pc_var, SC_PUSH_CONSTANT]);
        Spv::emit(
            &mut s.types,
            OP_VARIABLE,
            &[p_out_arr_pos, pos_var, SC_OUTPUT],
        );
        Spv::emit(
            &mut s.types,
            OP_VARIABLE,
            &[p_out_arr_idx, idx_var, SC_OUTPUT],
        );

        let lbl = s.id();
        let rect_p = s.id();
        let rect = s.id();
        let x0 = s.id();
        let y0 = s.id();
        let x1 = s.id();
        let y1 = s.id();

        Spv::emit(&mut s.code, OP_FUNCTION, &[void, main_fn, 0, fn_void]);
        Spv::emit(&mut s.code, OP_LABEL, &[lbl]);
        Spv::emit(&mut s.code, OP_SET_MESH_OUTPUTS_EXT, &[c_u4, c_u2]);
        Spv::emit(
            &mut s.code,
            OP_ACCESS_CHAIN,
            &[p_pc_vec4, rect_p, pc_var, c_u1],
        );
        Spv::emit(&mut s.code, OP_LOAD, &[vec4_t, rect, rect_p]);
        Spv::emit(&mut s.code, OP_COMPOSITE_EXTRACT, &[f32_t, x0, rect, 0]);
        Spv::emit(&mut s.code, OP_COMPOSITE_EXTRACT, &[f32_t, y0, rect, 1]);
        Spv::emit(&mut s.code, OP_COMPOSITE_EXTRACT, &[f32_t, x1, rect, 2]);
        Spv::emit(&mut s.code, OP_COMPOSITE_EXTRACT, &[f32_t, y1, rect, 3]);

        for (ci, x, y) in [
            (c_u0, x0, y0),
            (c_u1, x1, y0),
            (c_u2, x0, y1),
            (c_u3, x1, y1),
        ] {
            let v = s.id();
            let vp = s.id();
            Spv::emit(
                &mut s.code,
                OP_COMPOSITE_CONSTRUCT,
                &[vec4_t, v, x, y, c_f0, c_f1],
            );
            Spv::emit(&mut s.code, OP_ACCESS_CHAIN, &[p_out_vec4, vp, pos_var, ci]);
            Spv::emit(&mut s.code, OP_STORE, &[vp, v]);
        }
        Spv::emit(
            &mut s.code,
            OP_COMPOSITE_CONSTRUCT,
            &[uvec3_t, c_tri0, c_u0, c_u1, c_u2],
        );
        Spv::emit(
            &mut s.code,
            OP_COMPOSITE_CONSTRUCT,
            &[uvec3_t, c_tri1, c_u2, c_u1, c_u3],
        );
        let ip0 = s.id();
        let ip1 = s.id();
        Spv::emit(
            &mut s.code,
            OP_ACCESS_CHAIN,
            &[p_out_uvec3, ip0, idx_var, c_u0],
        );
        Spv::emit(
            &mut s.code,
            OP_ACCESS_CHAIN,
            &[p_out_uvec3, ip1, idx_var, c_u1],
        );
        Spv::emit(&mut s.code, OP_STORE, &[ip0, c_tri0]);
        Spv::emit(&mut s.code, OP_STORE, &[ip1, c_tri1]);
        Spv::emit(&mut s.code, OP_RETURN, &[]);
        Spv::emit(&mut s.code, OP_FUNCTION_END, &[]);
        s.finish()
    }

    fn make_module(dev: &ash::Device, words: &[u32]) -> vk::ShaderModule {
        let ci = vk::ShaderModuleCreateInfo::default().code(words);
        unsafe { dev.create_shader_module(&ci, None) }.expect("shader module")
    }

    struct ProbeBuf {
        buf: vk::Buffer,
        mem: vk::DeviceMemory,
        ptr: *mut u8,
        va: vk::DeviceAddress,
    }

    impl ProbeBuf {
        fn new(
            dev: &Device,
            size: vk::DeviceSize,
            usage: vk::BufferUsageFlags,
            usage2: u64,
        ) -> Self {
            let mut u2 = vk::BufferUsageFlags2CreateInfoKHR::default().usage(
                vk::BufferUsageFlags2KHR::from_raw(usage.as_raw() as u64 | usage2),
            );
            let mut bci = vk::BufferCreateInfo::default().size(size).usage(usage);
            if usage2 != 0 {
                bci = bci.push_next(&mut u2);
            }
            let buf = unsafe { dev.device.create_buffer(&bci, None) }.expect("buffer");
            let req = unsafe { dev.device.get_buffer_memory_requirements(buf) };
            let mt = (0..dev.mem.memory_type_count)
                .find(|&i| {
                    (req.memory_type_bits & (1 << i)) != 0
                        && dev.mem.memory_types[i as usize].property_flags.contains(
                            vk::MemoryPropertyFlags::HOST_VISIBLE
                                | vk::MemoryPropertyFlags::HOST_COHERENT,
                        )
                })
                .expect("host coherent memory type");
            let mut flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mai = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mt)
                .push_next(&mut flags);
            let mem = unsafe { dev.device.allocate_memory(&mai, None) }.expect("alloc");
            unsafe { dev.device.bind_buffer_memory(buf, mem, 0) }.expect("bind");
            let ptr = unsafe {
                dev.device
                    .map_memory(mem, 0, req.size, vk::MemoryMapFlags::empty())
            }
            .expect("map") as *mut u8;
            unsafe { std::ptr::write_bytes(ptr, 0, req.size as usize) };
            let vai = vk::BufferDeviceAddressInfo::default().buffer(buf);
            let va = unsafe { dev.device.get_buffer_device_address(&vai) };
            Self { buf, mem, ptr, va }
        }
        fn destroy(self, dev: &ash::Device) {
            unsafe {
                dev.unmap_memory(self.mem);
                dev.destroy_buffer(self.buf, None);
                dev.free_memory(self.mem, None);
            }
        }
    }

    fn record_and_wait(dev: &Device, f: impl FnOnce(vk::CommandBuffer)) {
        let ai = vk::CommandBufferAllocateInfo::default()
            .command_pool(dev.pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cb = unsafe { dev.device.allocate_command_buffers(&ai) }.expect("alloc cmd")[0];
        let bi = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe { dev.device.begin_command_buffer(cb, &bi) }.expect("begin");
        f(cb);
        unsafe { dev.device.end_command_buffer(cb) }.expect("end");
        let cbs = [cb];
        let si = vk::SubmitInfo::default().command_buffers(&cbs);
        unsafe {
            dev.device
                .queue_submit(dev.queue, &[si], vk::Fence::null())
                .expect("submit");
            dev.device.queue_wait_idle(dev.queue).expect("wait idle");
            dev.device.free_command_buffers(dev.pool, &cbs);
        }
    }

    fn make_gpl_pipeline(
        dev: &ash::Device,
        layout: vk::PipelineLayout,
        vert: vk::ShaderModule,
        frag: vk::ShaderModule,
        indirect_bindable: bool,
        desc_buffer: bool,
    ) -> (vk::Pipeline, [vk::Pipeline; 4]) {
        let extra_flags2 = (if indirect_bindable {
            PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_EXT
        } else {
            0
        }) | (if desc_buffer {
            vk::PipelineCreateFlags2KHR::DESCRIPTOR_BUFFER_EXT.as_raw()
        } else {
            0
        });
        let lib_flags2 = vk::PipelineCreateFlags2KHR::from_raw(
            extra_flags2 | vk::PipelineCreateFlags::LIBRARY_KHR.as_raw() as u64,
        );
        let link_flags2 = vk::PipelineCreateFlags2KHR::from_raw(extra_flags2);

        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let ds = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let depth = vk::PipelineDepthStencilStateCreateInfo::default();
        let blend_att = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
        let fmts = [vk::Format::R8G8B8A8_UNORM];
        let mut rend_pre =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&fmts);
        let mut rend_frag =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&fmts);
        let mut rend_out =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&fmts);

        // 1. Vertex input interface library
        let mut lib_info_vi = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
            .flags(vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE);
        let mut f2_vi = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(lib_flags2);
        let ci_vi = vk::GraphicsPipelineCreateInfo::default()
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .push_next(&mut lib_info_vi)
            .push_next(&mut f2_vi);

        // 2. Pre-rasterization shaders library
        let vstage = [vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert)
            .name(c"main")];
        let mut lib_info_pre = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
            .flags(vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS);
        let mut f2_pre = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(lib_flags2);
        let ci_pre = vk::GraphicsPipelineCreateInfo::default()
            .stages(&vstage)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .dynamic_state(&ds)
            .layout(layout)
            .push_next(&mut lib_info_pre)
            .push_next(&mut f2_pre)
            .push_next(&mut rend_pre);

        // 3. Fragment shader library
        let fstage = [vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag)
            .name(c"main")];
        let mut lib_info_frag = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
            .flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER);
        let mut f2_frag = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(lib_flags2);
        let ci_frag = vk::GraphicsPipelineCreateInfo::default()
            .stages(&fstage)
            .multisample_state(&ms)
            .depth_stencil_state(&depth)
            .layout(layout)
            .push_next(&mut lib_info_frag)
            .push_next(&mut f2_frag)
            .push_next(&mut rend_frag);

        // 4. Fragment output interface library
        let mut lib_info_out = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
            .flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_OUTPUT_INTERFACE);
        let mut f2_out = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(lib_flags2);
        let ci_out = vk::GraphicsPipelineCreateInfo::default()
            .color_blend_state(&cb)
            .multisample_state(&ms)
            .push_next(&mut lib_info_out)
            .push_next(&mut f2_out)
            .push_next(&mut rend_out);

        let libs = unsafe {
            dev.create_graphics_pipelines(
                vk::PipelineCache::null(),
                &[ci_vi, ci_pre, ci_frag, ci_out],
                None,
            )
        }
        .expect("GPL libs");
        let libs_arr = [libs[0], libs[1], libs[2], libs[3]];

        // Link all 4 GPL libraries
        let mut link_info = vk::PipelineLibraryCreateInfoKHR::default().libraries(&libs_arr);
        let mut f2_link = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(link_flags2);
        let ci_link = vk::GraphicsPipelineCreateInfo::default()
            .layout(layout)
            .push_next(&mut link_info)
            .push_next(&mut f2_link);
        let linked =
            unsafe { dev.create_graphics_pipelines(vk::PipelineCache::null(), &[ci_link], None) }
                .expect("GPL link")[0];
        (linked, libs_arr)
    }

    fn make_mesh_pipeline(
        dev: &ash::Device,
        layout: vk::PipelineLayout,
        mesh: vk::ShaderModule,
        frag: vk::ShaderModule,
    ) -> vk::Pipeline {
        let flags2 = vk::PipelineCreateFlags2KHR::from_raw(
            PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_EXT
                | vk::PipelineCreateFlags2KHR::DESCRIPTOR_BUFFER_EXT.as_raw(),
        );
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::MESH_EXT)
                .module(mesh)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag)
                .name(c"main"),
        ];
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let ds = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let depth = vk::PipelineDepthStencilStateCreateInfo::default();
        let blend_att = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
        let fmts = [vk::Format::R8G8B8A8_UNORM];
        let mut rend = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&fmts);
        let mut f2 = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(flags2);
        let ci = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&depth)
            .color_blend_state(&cb)
            .dynamic_state(&ds)
            .layout(layout)
            .push_next(&mut rend)
            .push_next(&mut f2);
        unsafe { dev.create_graphics_pipelines(vk::PipelineCache::null(), &[ci], None) }
            .expect("mesh pipeline")[0]
    }

    fn clear_and_render(
        dev: &Device,
        img: vk::Image,
        view: vk::ImageView,
        readback: vk::Buffer,
        w: u32,
        h: u32,
        pre_pass: impl FnOnce(vk::CommandBuffer),
        in_pass: impl FnOnce(vk::CommandBuffer),
    ) -> ([u8; 4], [u8; 4]) {
        record_and_wait(dev, |cb| {
            // Transition color image -> COLOR_ATTACHMENT_OPTIMAL
            let b0 = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .image(img)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })];
            unsafe {
                dev.device.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().image_memory_barriers(&b0),
                );
            }

            // Preprocess / gather outside render pass
            pre_pass(cb);

            // Preprocess -> DrawIndirect barrier
            let mb = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::from_raw(
                    PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT,
                ))
                .src_access_mask(vk::AccessFlags2::from_raw(
                    ACCESS_2_COMMAND_PREPROCESS_WRITE_BIT_EXT,
                ))
                .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT)
                .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ)];
            unsafe {
                dev.device
                    .cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb));
            }

            let att = [vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.0, 0.0, 0.0, 1.0],
                    },
                })];
            let ri = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: w,
                        height: h,
                    },
                })
                .layer_count(1)
                .color_attachments(&att);
            unsafe {
                dev.device.cmd_begin_rendering(cb, &ri);
                dev.device.cmd_set_viewport(
                    cb,
                    0,
                    &[vk::Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: w as f32,
                        height: h as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }],
                );
                dev.device.cmd_set_scissor(
                    cb,
                    0,
                    &[vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: w,
                            height: h,
                        },
                    }],
                );
            }
            in_pass(cb);
            unsafe { dev.device.cmd_end_rendering(cb) };

            let b1 = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .image(img)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })];
            unsafe {
                dev.device.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().image_memory_barriers(&b1),
                );
                let reg = [vk::BufferImageCopy {
                    buffer_offset: 0,
                    buffer_row_length: w,
                    buffer_image_height: h,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                    image_extent: vk::Extent3D {
                        width: w,
                        height: h,
                        depth: 1,
                    },
                }];
                dev.device.cmd_copy_image_to_buffer(
                    cb,
                    img,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    readback,
                    &reg,
                );
            }
        });
        // Caller reads mapped readback buffer.
        ([0; 4], [0; 4])
    }

    fn read_px(ptr: *const u8, w: u32, x: u32, y: u32) -> [u8; 4] {
        let off = ((y * w + x) * 4) as usize;
        unsafe {
            [
                *ptr.add(off),
                *ptr.add(off + 1),
                *ptr.add(off + 2),
                *ptr.add(off + 3),
            ]
        }
    }

    #[test]
    fn gpu_dgc_gpl_probe() {
        let dev = Device::new_with_dgc(Options::default()).expect("device with DGC");
        let _ = take_messages();
        let dgc = dev
            .dgc
            .expect("VK_EXT_device_generated_commands not supported on this GPU");
        eprintln!(
            "DGC props: maxIndirectPipelineCount={}, maxIndirectSequenceCount={}, \
             maxIndirectCommandsTokenCount={}, maxIndirectCommandsTokenOffset={}, \
             maxIndirectCommandsIndirectStride={}, inputModes={:#x}, \
             stages={:?}, stagesPipe={:?}, multiDrawIndirectCount={}, dynPipeLayout={}",
            dgc.props.max_indirect_pipeline_count,
            dgc.props.max_indirect_sequence_count,
            dgc.props.max_indirect_commands_token_count,
            dgc.props.max_indirect_commands_token_offset,
            dgc.props.max_indirect_commands_indirect_stride,
            dgc.props.supported_indirect_commands_input_modes,
            dgc.props.supported_indirect_commands_shader_stages,
            dgc.props
                .supported_indirect_commands_shader_stages_pipeline_binding,
            dgc.props
                .device_generated_commands_multi_draw_indirect_count,
            dgc.dynamic_generated_pipeline_layout,
        );

        let w = 64u32;
        let h = 32u32;
        let ici = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC);
        let img = unsafe { dev.device.create_image(&ici, None) }.expect("image");
        let img_req = unsafe { dev.device.get_image_memory_requirements(img) };
        let img_mt = (0..dev.mem.memory_type_count)
            .find(|&i| {
                (img_req.memory_type_bits & (1 << i)) != 0
                    && dev.mem.memory_types[i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .expect("device local mem");
        let img_mem = unsafe {
            dev.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(img_req.size)
                    .memory_type_index(img_mt),
                None,
            )
        }
        .expect("img alloc");
        unsafe { dev.device.bind_image_memory(img, img_mem, 0) }.expect("img bind");
        let view = unsafe {
            dev.device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )
        }
        .expect("view");
        let readback = ProbeBuf::new(
            &dev,
            (w * h * 4) as u64,
            vk::BufferUsageFlags::TRANSFER_DST,
            0,
        );

        // Shared Wave-33-like pipeline layout: set 0 (storage buffer, desc buf),
        // set 1 (sampler, desc buf), 256 B push constants.
        let b0 = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::ALL)];
        let dsl0 = unsafe {
            dev.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT)
                    .bindings(&b0),
                None,
            )
        }
        .expect("dsl0");
        let b1 = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::ALL)];
        let dsl1 = unsafe {
            dev.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT)
                    .bindings(&b1),
                None,
            )
        }
        .expect("dsl1");
        let set_layouts = [dsl0, dsl1];
        let pc_range = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::ALL,
            offset: 0,
            size: 256,
        }];
        let pl = unsafe {
            dev.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&pc_range),
                None,
            )
        }
        .expect("pipeline layout");

        let dbuf = dev.dbuf.as_ref().expect("VK_EXT_descriptor_buffer");
        let db_res = ProbeBuf::new(
            &dev,
            4096,
            vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            0,
        );
        let db_samp = ProbeBuf::new(
            &dev,
            4096,
            vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            0,
        );
        let bind_dbufs = |cb: vk::CommandBuffer| {
            let infos = [
                vk::DescriptorBufferBindingInfoEXT::default()
                    .address(db_res.va)
                    .usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT),
                vk::DescriptorBufferBindingInfoEXT::default()
                    .address(db_samp.va)
                    .usage(vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT),
            ];
            unsafe {
                dbuf.cmd_bind_descriptor_buffers(cb, &infos);
                dbuf.cmd_set_descriptor_buffer_offsets(
                    cb,
                    vk::PipelineBindPoint::GRAPHICS,
                    pl,
                    0,
                    &[0, 1],
                    &[0, 0],
                );
            }
        };

        let vert = make_module(&dev.device, &vert_spv());
        let frag_a = make_module(&dev.device, &frag_spv(false));
        let frag_b = make_module(&dev.device, &frag_spv(true));
        let mesh_m = make_module(&dev.device, &mesh_spv());
        let gather_m = make_module(&dev.device, &gather_compute_spv());

        let (pipe_no_ib, libs_no_ib) =
            make_gpl_pipeline(&dev.device, pl, vert, frag_a, false, true);
        let (pipe_gpl0, libs_gpl0) = make_gpl_pipeline(&dev.device, pl, vert, frag_a, true, true);
        let (pipe_gpl1, libs_gpl1) = make_gpl_pipeline(&dev.device, pl, vert, frag_b, true, true);

        let index_buf = ProbeBuf::new(
            &dev,
            64,
            vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            0,
        );
        let indices: [u32; 6] = [0, 1, 2, 2, 1, 3];
        unsafe {
            std::ptr::copy_nonoverlapping(indices.as_ptr() as *const u8, index_buf.ptr, 24);
        }

        let seq_buf = ProbeBuf::new(
            &dev,
            65536,
            vk::BufferUsageFlags::INDIRECT_BUFFER
                | vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            0,
        );
        let pre_buf = ProbeBuf::new(
            &dev,
            1024 * 1024,
            vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            BUFFER_USAGE_2_PREPROCESS_BUFFER_BIT_EXT,
        );

        let left_rect: [f32; 4] = [-1.0, -1.0, 0.0, 1.0];
        let right_rect: [f32; 4] = [0.0, -1.0, 1.0, 1.0];
        let red: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
        let green: [f32; 4] = [0.0, 1.0, 0.0, 1.0];

        // ── Scenario A: NO EXECUTION_SET ([PUSH_CONSTANT, DRAW]) ────────────
        let tok_pc_32 = IndirectCommandsPushConstantTokenEXT {
            update_range: vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::ALL,
                offset: 0,
                size: 32,
            },
        };
        let tokens_a = [
            IndirectCommandsLayoutTokenEXT::new(
                IndirectCommandsTokenTypeEXT::PushConstant,
                IndirectCommandsTokenDataEXT {
                    push_constant: &tok_pc_32,
                },
                0,
            ),
            IndirectCommandsLayoutTokenEXT::new(
                IndirectCommandsTokenTypeEXT::Draw,
                IndirectCommandsTokenDataEXT::default(),
                32,
            ),
        ];
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SeqA {
            color: [f32; 4],
            rect: [f32; 4],
            draw: vk::DrawIndirectCommand,
        }
        let stride_a = std::mem::size_of::<SeqA>() as u32;
        let layout_a = unsafe {
            dgc.create_indirect_commands_layout(&IndirectCommandsLayoutCreateInfoEXT {
                flags: INDIRECT_COMMANDS_LAYOUT_USAGE_EXPLICIT_PREPROCESS_BIT_EXT,
                shader_stages: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                indirect_stride: stride_a,
                pipeline_layout: pl,
                token_count: tokens_a.len() as u32,
                p_tokens: tokens_a.as_ptr(),
                ..Default::default()
            })
        }
        .expect("layout_a");

        let seqs_a = [
            SeqA {
                color: red,
                rect: [-1.0, -1.0, 3.0, 3.0],
                draw: vk::DrawIndirectCommand {
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
            },
            SeqA {
                color: green,
                rect: [0.0, -1.0, 3.0, 3.0],
                draw: vk::DrawIndirectCommand {
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
            },
        ];
        unsafe {
            std::ptr::copy_nonoverlapping(
                seqs_a.as_ptr() as *const u8,
                seq_buf.ptr,
                std::mem::size_of_val(&seqs_a),
            );
        }

        // Scenario A1: indirectExecutionSet = NULL, pipeline WITHOUT INDIRECT_BINDABLE_BIT_EXT
        {
            let _ = take_messages();
            let mut pinfo = GeneratedCommandsPipelineInfoEXT::new(pipe_no_ib);
            let mr = unsafe {
                dgc.get_generated_commands_memory_requirements(
                    &GeneratedCommandsMemoryRequirementsInfoEXT {
                        p_next: (&raw mut pinfo).cast(),
                        indirect_execution_set: IndirectExecutionSetEXT::null(),
                        indirect_commands_layout: layout_a,
                        max_sequence_count: 2,
                        max_draw_count: 2,
                        ..Default::default()
                    },
                )
            };
            let info = GeneratedCommandsInfoEXT {
                p_next: (&raw mut pinfo).cast(),
                shader_stages: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                indirect_execution_set: IndirectExecutionSetEXT::null(),
                indirect_commands_layout: layout_a,
                indirect_address: seq_buf.va,
                indirect_address_size: std::mem::size_of_val(&seqs_a) as u64,
                preprocess_address: pre_buf.va,
                preprocess_size: mr.size.max(64),
                max_sequence_count: 2,
                sequence_count_address: 0,
                max_draw_count: 2,
                ..Default::default()
            };
            clear_and_render(
                &dev,
                img,
                view,
                readback.buf,
                w,
                h,
                |cb| unsafe {
                    dgc.cmd_preprocess_generated_commands(cb, &info, cb);
                },
                |cb| unsafe {
                    bind_dbufs(cb);
                    dev.device
                        .cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe_no_ib);
                    dgc.cmd_execute_generated_commands(cb, true, &info);
                },
            );
            let (e, wr, msgs) = take_messages();
            let l = read_px(readback.ptr, w, 16, 16);
            let r = read_px(readback.ptr, w, 48, 16);
            eprintln!(
                "Scenario A1 (NULL execSet, NO INDIRECT_BINDABLE): left={l:?} right={r:?} VVL errors={e} warnings={wr}"
            );
            for m in &msgs {
                eprintln!("  A1 VVL: {m}");
            }
        }

        // Scenario A2: indirectExecutionSet = NULL, pipeline WITH INDIRECT_BINDABLE_BIT_EXT
        {
            let _ = take_messages();
            let mut pinfo = GeneratedCommandsPipelineInfoEXT::new(pipe_gpl0);
            let mr = unsafe {
                dgc.get_generated_commands_memory_requirements(
                    &GeneratedCommandsMemoryRequirementsInfoEXT {
                        p_next: (&raw mut pinfo).cast(),
                        indirect_execution_set: IndirectExecutionSetEXT::null(),
                        indirect_commands_layout: layout_a,
                        max_sequence_count: 2,
                        max_draw_count: 2,
                        ..Default::default()
                    },
                )
            };
            let info = GeneratedCommandsInfoEXT {
                p_next: (&raw mut pinfo).cast(),
                shader_stages: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                indirect_execution_set: IndirectExecutionSetEXT::null(),
                indirect_commands_layout: layout_a,
                indirect_address: seq_buf.va,
                indirect_address_size: std::mem::size_of_val(&seqs_a) as u64,
                preprocess_address: pre_buf.va,
                preprocess_size: mr.size.max(64),
                max_sequence_count: 2,
                sequence_count_address: 0,
                max_draw_count: 2,
                ..Default::default()
            };
            clear_and_render(
                &dev,
                img,
                view,
                readback.buf,
                w,
                h,
                |cb| unsafe {
                    dgc.cmd_preprocess_generated_commands(cb, &info, cb);
                },
                |cb| unsafe {
                    bind_dbufs(cb);
                    dev.device
                        .cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe_gpl0);
                    dgc.cmd_execute_generated_commands(cb, true, &info);
                },
            );
            let (e, wr, msgs) = take_messages();
            let l = read_px(readback.ptr, w, 16, 16);
            let r = read_px(readback.ptr, w, 48, 16);
            eprintln!(
                "Scenario A2 (NULL execSet, WITH INDIRECT_BINDABLE): left={l:?} right={r:?} VVL errors={e} warnings={wr}"
            );
            for m in &msgs {
                eprintln!("  A2 VVL: {m}");
            }
            assert_eq!(l, [255, 0, 0, 255], "A2 left pixel mismatch");
            assert_eq!(r, [0, 255, 0, 255], "A2 right pixel mismatch");
            assert_eq!(e, 0, "A2 VVL errors");
        }

        // ── Scenario B: EXECUTION_SET + 4-lib GPL + descriptor_buffer + 256B push + DRAW_INDEXED
        let exec_set_gfx_info = IndirectExecutionSetPipelineInfoEXT::new(pipe_gpl0, 4);
        let exec_set_gfx = unsafe {
            dgc.create_indirect_execution_set(&IndirectExecutionSetCreateInfoEXT::pipelines(
                &exec_set_gfx_info,
            ))
        }
        .expect("exec_set_gfx");
        unsafe {
            dgc.update_indirect_execution_set_pipeline(
                exec_set_gfx,
                &[WriteIndirectExecutionSetPipelineEXT::new(1, pipe_gpl1)],
            );
        }

        let tok_exec_gfx = IndirectCommandsExecutionSetTokenEXT {
            ty: IndirectExecutionSetInfoTypeEXT::Pipelines,
            shader_stages: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
        };
        let tok_pc_256 = IndirectCommandsPushConstantTokenEXT {
            update_range: vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::ALL,
                offset: 0,
                size: 256,
            },
        };
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SeqB {
            pipe_slot: u32,
            push: [u8; 256],
            draw: vk::DrawIndexedIndirectCommand,
        }
        let draw_off_b = std::mem::offset_of!(SeqB, draw) as u32;
        let tokens_b = [
            IndirectCommandsLayoutTokenEXT::new(
                IndirectCommandsTokenTypeEXT::ExecutionSet,
                IndirectCommandsTokenDataEXT {
                    execution_set: &tok_exec_gfx,
                },
                std::mem::offset_of!(SeqB, pipe_slot) as u32,
            ),
            IndirectCommandsLayoutTokenEXT::new(
                IndirectCommandsTokenTypeEXT::PushConstant,
                IndirectCommandsTokenDataEXT {
                    push_constant: &tok_pc_256,
                },
                std::mem::offset_of!(SeqB, push) as u32,
            ),
            IndirectCommandsLayoutTokenEXT::new(
                IndirectCommandsTokenTypeEXT::DrawIndexed,
                IndirectCommandsTokenDataEXT::default(),
                draw_off_b,
            ),
        ];
        let stride_b = std::mem::size_of::<SeqB>() as u32;
        let layout_b = unsafe {
            dgc.create_indirect_commands_layout(&IndirectCommandsLayoutCreateInfoEXT {
                flags: INDIRECT_COMMANDS_LAYOUT_USAGE_EXPLICIT_PREPROCESS_BIT_EXT,
                shader_stages: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                indirect_stride: stride_b,
                pipeline_layout: pl,
                token_count: tokens_b.len() as u32,
                p_tokens: tokens_b.as_ptr(),
                ..Default::default()
            })
        }
        .expect("layout_b");

        let pack_push = |color: [f32; 4], rect: [f32; 4]| -> [u8; 256] {
            let mut b = [0u8; 256];
            unsafe {
                std::ptr::copy_nonoverlapping(color.as_ptr() as *const u8, b.as_mut_ptr(), 16);
                std::ptr::copy_nonoverlapping(
                    rect.as_ptr() as *const u8,
                    b.as_mut_ptr().add(16),
                    16,
                );
            }
            b
        };
        let seqs_b = [
            SeqB {
                pipe_slot: 0, // frag_a -> RED
                push: pack_push(red, left_rect),
                draw: vk::DrawIndexedIndirectCommand {
                    index_count: 6,
                    instance_count: 1,
                    first_index: 0,
                    vertex_offset: 0,
                    first_instance: 0,
                },
            },
            SeqB {
                pipe_slot: 1, // frag_b swizzles (1,0,0,1) -> (0,0,1,1) BLUE!
                push: pack_push(red, right_rect),
                draw: vk::DrawIndexedIndirectCommand {
                    index_count: 6,
                    instance_count: 1,
                    first_index: 0,
                    vertex_offset: 0,
                    first_instance: 0,
                },
            },
        ];
        unsafe {
            std::ptr::copy_nonoverlapping(
                seqs_b.as_ptr() as *const u8,
                seq_buf.ptr,
                std::mem::size_of_val(&seqs_b),
            );
        }
        {
            let _ = take_messages();
            let mr = unsafe {
                dgc.get_generated_commands_memory_requirements(
                    &GeneratedCommandsMemoryRequirementsInfoEXT {
                        indirect_execution_set: exec_set_gfx,
                        indirect_commands_layout: layout_b,
                        max_sequence_count: 2,
                        max_draw_count: 2,
                        ..Default::default()
                    },
                )
            };
            let info = GeneratedCommandsInfoEXT {
                shader_stages: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                indirect_execution_set: exec_set_gfx,
                indirect_commands_layout: layout_b,
                indirect_address: seq_buf.va,
                indirect_address_size: std::mem::size_of_val(&seqs_b) as u64,
                preprocess_address: pre_buf.va,
                preprocess_size: mr.size.max(64),
                max_sequence_count: 2,
                sequence_count_address: 0,
                max_draw_count: 2,
                ..Default::default()
            };
            clear_and_render(
                &dev,
                img,
                view,
                readback.buf,
                w,
                h,
                |cb| unsafe {
                    dev.device
                        .cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe_gpl0);
                    dgc.cmd_preprocess_generated_commands(cb, &info, cb);
                },
                |cb| unsafe {
                    bind_dbufs(cb);
                    dev.device
                        .cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe_gpl0);
                    dev.device
                        .cmd_bind_index_buffer(cb, index_buf.buf, 0, vk::IndexType::UINT32);
                    dgc.cmd_execute_generated_commands(cb, true, &info);
                },
            );
            let (e, wr, msgs) = take_messages();
            let l = read_px(readback.ptr, w, 16, 16);
            let r = read_px(readback.ptr, w, 48, 16);
            eprintln!(
                "Scenario B (EXECUTION_SET + 4-lib GPL + dbuf + 256B push + DRAW_INDEXED): left={l:?} right={r:?} VVL errors={e} warnings={wr}"
            );
            for m in &msgs {
                eprintln!("  B VVL: {m}");
            }
            assert_eq!(l, [255, 0, 0, 255], "B left pixel mismatch");
            assert_eq!(r, [0, 0, 255, 255], "B right pixel mismatch");
            assert_eq!(e, 0, "B VVL errors");
        }

        // ── Scenario C: GPU Arg-Gather Compute -> Preprocess -> Execute ─────
        let gather_pc_range = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            offset: 0,
            size: 16,
        }];
        let gather_pl = unsafe {
            dev.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&gather_pc_range),
                None,
            )
        }
        .expect("gather_pl");
        let gather_pipe = unsafe {
            dev.device.create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default()
                    .stage(
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::COMPUTE)
                            .module(gather_m)
                            .name(c"main"),
                    )
                    .layout(gather_pl)],
                None,
            )
        }
        .expect("gather_pipe")[0];
        let src_args_buf = ProbeBuf::new(
            &dev,
            256,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            0,
        );
        let src_args = [
            vk::DrawIndexedIndirectCommand {
                index_count: 6,
                instance_count: 1,
                first_index: 0,
                vertex_offset: 0,
                first_instance: 0,
            },
            vk::DrawIndexedIndirectCommand {
                index_count: 6,
                instance_count: 1,
                first_index: 0,
                vertex_offset: 0,
                first_instance: 0,
            },
        ];
        unsafe {
            std::ptr::copy_nonoverlapping(
                src_args.as_ptr() as *const u8,
                src_args_buf.ptr,
                std::mem::size_of_val(&src_args),
            );
        }
        // Zero out draw args inside seqs_b — only the compute shader populates them!
        let seqs_c = [
            SeqB {
                pipe_slot: 0,
                push: pack_push(red, left_rect),
                draw: vk::DrawIndexedIndirectCommand::default(),
            },
            SeqB {
                pipe_slot: 1,
                push: pack_push(red, right_rect),
                draw: vk::DrawIndexedIndirectCommand::default(),
            },
        ];
        unsafe {
            std::ptr::copy_nonoverlapping(
                seqs_c.as_ptr() as *const u8,
                seq_buf.ptr,
                std::mem::size_of_val(&seqs_c),
            );
        }
        {
            let _ = take_messages();
            let mr = unsafe {
                dgc.get_generated_commands_memory_requirements(
                    &GeneratedCommandsMemoryRequirementsInfoEXT {
                        indirect_execution_set: exec_set_gfx,
                        indirect_commands_layout: layout_b,
                        max_sequence_count: 2,
                        max_draw_count: 2,
                        ..Default::default()
                    },
                )
            };
            let info = GeneratedCommandsInfoEXT {
                shader_stages: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                indirect_execution_set: exec_set_gfx,
                indirect_commands_layout: layout_b,
                indirect_address: seq_buf.va,
                indirect_address_size: std::mem::size_of_val(&seqs_c) as u64,
                preprocess_address: pre_buf.va,
                preprocess_size: mr.size.max(64),
                max_sequence_count: 2,
                sequence_count_address: 0,
                max_draw_count: 2,
                ..Default::default()
            };
            clear_and_render(
                &dev,
                img,
                view,
                readback.buf,
                w,
                h,
                |cb| unsafe {
                    dev.device
                        .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, gather_pipe);
                    for i in 0u64..2 {
                        let addrs = [
                            src_args_buf.va + i * 20,
                            seq_buf.va + i * (stride_b as u64) + (draw_off_b as u64),
                        ];
                        let bytes = std::slice::from_raw_parts(addrs.as_ptr() as *const u8, 16);
                        dev.device.cmd_push_constants(
                            cb,
                            gather_pl,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            bytes,
                        );
                        dev.device.cmd_dispatch(cb, 1, 1, 1);
                    }
                    let mb = [vk::MemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::from_raw(
                            PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT,
                        ))
                        .dst_access_mask(vk::AccessFlags2::from_raw(
                            ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT,
                        ))];
                    dev.device.cmd_pipeline_barrier2(
                        cb,
                        &vk::DependencyInfo::default().memory_barriers(&mb),
                    );
                    dev.device
                        .cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe_gpl0);
                    dgc.cmd_preprocess_generated_commands(cb, &info, cb);
                },
                |cb| unsafe {
                    bind_dbufs(cb);
                    dev.device
                        .cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe_gpl0);
                    dev.device
                        .cmd_bind_index_buffer(cb, index_buf.buf, 0, vk::IndexType::UINT32);
                    dgc.cmd_execute_generated_commands(cb, true, &info);
                },
            );
            let (e, wr, msgs) = take_messages();
            let l = read_px(readback.ptr, w, 16, 16);
            let r = read_px(readback.ptr, w, 48, 16);
            eprintln!(
                "Scenario C (GPU arg-gather CS -> Preprocess -> Execute): left={l:?} right={r:?} VVL errors={e} warnings={wr}"
            );
            for m in &msgs {
                eprintln!("  C VVL: {m}");
            }
            assert_eq!(l, [255, 0, 0, 255], "C left pixel mismatch");
            assert_eq!(r, [0, 0, 255, 255], "C right pixel mismatch");
            assert_eq!(e, 0, "C VVL errors");
        }

        // ── Scenario D: Mesh Shader EXECUTION_SET + PUSH_CONSTANT + DRAW_MESH_TASKS_EXT
        let mesh_pipe0 = make_mesh_pipeline(&dev.device, pl, mesh_m, frag_a);
        let mesh_pipe1 = make_mesh_pipeline(&dev.device, pl, mesh_m, frag_b);
        let exec_set_mesh_info = IndirectExecutionSetPipelineInfoEXT::new(mesh_pipe0, 4);
        let exec_set_mesh = unsafe {
            dgc.create_indirect_execution_set(&IndirectExecutionSetCreateInfoEXT::pipelines(
                &exec_set_mesh_info,
            ))
        }
        .expect("exec_set_mesh");
        unsafe {
            dgc.update_indirect_execution_set_pipeline(
                exec_set_mesh,
                &[WriteIndirectExecutionSetPipelineEXT::new(1, mesh_pipe1)],
            );
        }
        let tok_exec_mesh = IndirectCommandsExecutionSetTokenEXT {
            ty: IndirectExecutionSetInfoTypeEXT::Pipelines,
            shader_stages: vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::FRAGMENT,
        };
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SeqD {
            pipe_slot: u32,
            push: [u8; 256],
            dispatch: [u32; 3], // VkDrawMeshTasksIndirectCommandEXT { x, y, z }
        }
        let tokens_d = [
            IndirectCommandsLayoutTokenEXT::new(
                IndirectCommandsTokenTypeEXT::ExecutionSet,
                IndirectCommandsTokenDataEXT {
                    execution_set: &tok_exec_mesh,
                },
                std::mem::offset_of!(SeqD, pipe_slot) as u32,
            ),
            IndirectCommandsLayoutTokenEXT::new(
                IndirectCommandsTokenTypeEXT::PushConstant,
                IndirectCommandsTokenDataEXT {
                    push_constant: &tok_pc_256,
                },
                std::mem::offset_of!(SeqD, push) as u32,
            ),
            IndirectCommandsLayoutTokenEXT::new(
                IndirectCommandsTokenTypeEXT::DrawMeshTasksExt,
                IndirectCommandsTokenDataEXT::default(),
                std::mem::offset_of!(SeqD, dispatch) as u32,
            ),
        ];
        let stride_d = std::mem::size_of::<SeqD>() as u32;
        let layout_d = unsafe {
            dgc.create_indirect_commands_layout(&IndirectCommandsLayoutCreateInfoEXT {
                flags: INDIRECT_COMMANDS_LAYOUT_USAGE_EXPLICIT_PREPROCESS_BIT_EXT,
                shader_stages: vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::FRAGMENT,
                indirect_stride: stride_d,
                pipeline_layout: pl,
                token_count: tokens_d.len() as u32,
                p_tokens: tokens_d.as_ptr(),
                ..Default::default()
            })
        }
        .expect("layout_d");
        let seqs_d = [
            SeqD {
                pipe_slot: 0,
                push: pack_push(red, left_rect),
                dispatch: [1, 1, 1],
            },
            SeqD {
                pipe_slot: 1,
                push: pack_push(red, right_rect),
                dispatch: [1, 1, 1],
            },
        ];
        unsafe {
            std::ptr::copy_nonoverlapping(
                seqs_d.as_ptr() as *const u8,
                seq_buf.ptr,
                std::mem::size_of_val(&seqs_d),
            );
        }
        {
            let _ = take_messages();
            let mr = unsafe {
                dgc.get_generated_commands_memory_requirements(
                    &GeneratedCommandsMemoryRequirementsInfoEXT {
                        indirect_execution_set: exec_set_mesh,
                        indirect_commands_layout: layout_d,
                        max_sequence_count: 2,
                        max_draw_count: 2,
                        ..Default::default()
                    },
                )
            };
            let info = GeneratedCommandsInfoEXT {
                shader_stages: vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::FRAGMENT,
                indirect_execution_set: exec_set_mesh,
                indirect_commands_layout: layout_d,
                indirect_address: seq_buf.va,
                indirect_address_size: std::mem::size_of_val(&seqs_d) as u64,
                preprocess_address: pre_buf.va,
                preprocess_size: mr.size.max(64),
                max_sequence_count: 2,
                sequence_count_address: 0,
                max_draw_count: 2,
                ..Default::default()
            };
            clear_and_render(
                &dev,
                img,
                view,
                readback.buf,
                w,
                h,
                |cb| unsafe {
                    dev.device
                        .cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, mesh_pipe0);
                    dgc.cmd_preprocess_generated_commands(cb, &info, cb);
                },
                |cb| unsafe {
                    bind_dbufs(cb);
                    dev.device
                        .cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, mesh_pipe0);
                    dgc.cmd_execute_generated_commands(cb, true, &info);
                },
            );
            let (e, wr, msgs) = take_messages();
            let l = read_px(readback.ptr, w, 16, 16);
            let r = read_px(readback.ptr, w, 48, 16);
            eprintln!(
                "Scenario D (Mesh EXECUTION_SET + 256B push + DRAW_MESH_TASKS_EXT): left={l:?} right={r:?} VVL errors={e} warnings={wr}"
            );
            for m in &msgs {
                eprintln!("  D VVL: {m}");
            }
            assert_eq!(l, [255, 0, 0, 255], "D left pixel mismatch");
            assert_eq!(r, [0, 0, 255, 255], "D right pixel mismatch");
            assert_eq!(e, 0, "D VVL errors");
        }

        // Cleanup
        unsafe {
            dgc.destroy_indirect_execution_set(exec_set_mesh);
            dgc.destroy_indirect_commands_layout(layout_d);
            dev.device.destroy_pipeline(mesh_pipe0, None);
            dev.device.destroy_pipeline(mesh_pipe1, None);
            dev.device.destroy_pipeline(gather_pipe, None);
            dev.device.destroy_pipeline_layout(gather_pl, None);
            dgc.destroy_indirect_execution_set(exec_set_gfx);
            dgc.destroy_indirect_commands_layout(layout_b);
            dgc.destroy_indirect_commands_layout(layout_a);
            dev.device.destroy_pipeline(pipe_no_ib, None);
            dev.device.destroy_pipeline(pipe_gpl0, None);
            dev.device.destroy_pipeline(pipe_gpl1, None);
            for l in libs_no_ib.into_iter().chain(libs_gpl0).chain(libs_gpl1) {
                dev.device.destroy_pipeline(l, None);
            }
            dev.device.destroy_shader_module(vert, None);
            dev.device.destroy_shader_module(frag_a, None);
            dev.device.destroy_shader_module(frag_b, None);
            dev.device.destroy_shader_module(mesh_m, None);
            dev.device.destroy_shader_module(gather_m, None);
            dev.device.destroy_pipeline_layout(pl, None);
            dev.device.destroy_descriptor_set_layout(dsl0, None);
            dev.device.destroy_descriptor_set_layout(dsl1, None);
            dev.device.destroy_image_view(view, None);
            dev.device.destroy_image(img, None);
            dev.device.free_memory(img_mem, None);
        }
        src_args_buf.destroy(&dev.device);
        pre_buf.destroy(&dev.device);
        seq_buf.destroy(&dev.device);
        index_buf.destroy(&dev.device);
        db_samp.destroy(&dev.device);
        db_res.destroy(&dev.device);
        readback.destroy(&dev.device);
    }

    #[test]
    fn gpu_dgc_recorder_vvl() {
        let dev = Device::new_with_dgc(Options::default()).expect("device with DGC");
        let _ = take_messages();
        let dgc = dev
            .dgc
            .expect("VK_EXT_device_generated_commands not supported on this GPU");
        let rt = DgcRuntime::new(&dev.device, dgc).expect("DgcRuntime::new");
        let exec_sets = DgcExecSets::new(dgc);

        let w = 64u32;
        let h = 32u32;
        let ici = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC);
        let img = unsafe { dev.device.create_image(&ici, None) }.expect("image");
        let img_req = unsafe { dev.device.get_image_memory_requirements(img) };
        let img_mt = (0..dev.mem.memory_type_count)
            .find(|&i| {
                (img_req.memory_type_bits & (1 << i)) != 0
                    && dev.mem.memory_types[i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .expect("device local mem");
        let img_mem = unsafe {
            dev.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(img_req.size)
                    .memory_type_index(img_mt),
                None,
            )
        }
        .expect("img alloc");
        unsafe { dev.device.bind_image_memory(img, img_mem, 0) }.expect("img bind");
        let view = unsafe {
            dev.device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )
        }
        .expect("view");

        let readback = ProbeBuf::new(
            &dev,
            u64::from(w * h * 4),
            vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            0,
        );
        let dsl0 = unsafe {
            dev.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT),
                None,
            )
        }
        .expect("dsl0");
        let dsl1 = unsafe {
            dev.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT),
                None,
            )
        }
        .expect("dsl1");
        let pc_range = vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::ALL,
            offset: 0,
            size: 256,
        };
        let pl = unsafe {
            dev.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[dsl0, dsl1])
                    .push_constant_ranges(&[pc_range]),
                None,
            )
        }
        .expect("pl");

        let dbuf = ash::ext::descriptor_buffer::Device::new(&dev.instance, &dev.device);
        let db_res = ProbeBuf::new(
            &dev,
            4096,
            vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            0,
        );
        let db_samp = ProbeBuf::new(
            &dev,
            4096,
            vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            0,
        );
        let bind_dbufs = |cb: vk::CommandBuffer| {
            let infos = [
                vk::DescriptorBufferBindingInfoEXT::default()
                    .address(db_res.va)
                    .usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT),
                vk::DescriptorBufferBindingInfoEXT::default()
                    .address(db_samp.va)
                    .usage(vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT),
            ];
            unsafe {
                dbuf.cmd_bind_descriptor_buffers(cb, &infos);
                dbuf.cmd_set_descriptor_buffer_offsets(
                    cb,
                    vk::PipelineBindPoint::GRAPHICS,
                    pl,
                    0,
                    &[0, 1],
                    &[0, 0],
                );
            }
        };

        let vert = make_module(&dev.device, &vert_spv());
        let frag_a = make_module(&dev.device, &frag_spv(false));
        let frag_b = make_module(&dev.device, &frag_spv(true));

        let (pipe0, libs0) = make_gpl_pipeline(&dev.device, pl, vert, frag_a, true, true);
        let (pipe1, libs1) = make_gpl_pipeline(&dev.device, pl, vert, frag_b, true, true);

        let stages = (vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT).as_raw();
        let es_key = DgcExecSetKey {
            layout_raw: vk::Handle::as_raw(pl),
            stage_flags: stages,
            has_dynamic_stride: false,
        };
        let (es_raw, slot0) = exec_sets.register(es_key, pipe0).expect("reg pipe0");
        let (es_raw1, slot1) = exec_sets.register(es_key, pipe1).expect("reg pipe1");
        assert_eq!(es_raw, es_raw1);
        let init_pipe = exec_sets.initial_pipeline(es_raw).expect("init_pipe");

        let index_buf = ProbeBuf::new(
            &dev,
            64,
            vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            0,
        );
        let indices: [u32; 6] = [0, 1, 2, 2, 1, 3];
        unsafe {
            std::ptr::copy_nonoverlapping(indices.as_ptr() as *const u8, index_buf.ptr, 24);
        }

        let seq_buf = ProbeBuf::new(
            &dev,
            65536,
            vk::BufferUsageFlags::INDIRECT_BUFFER
                | vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            0,
        );
        let pre_buf = ProbeBuf::new(
            &dev,
            1024 * 1024,
            vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            BUFFER_USAGE_2_PREPROCESS_BUFFER_BIT_EXT,
        );
        let src_args_buf = ProbeBuf::new(
            &dev,
            256,
            vk::BufferUsageFlags::INDIRECT_BUFFER
                | vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            0,
        );
        let gather_entries_buf = ProbeBuf::new(
            &dev,
            256,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            0,
        );

        let left_rect: [f32; 4] = [-1.0, -1.0, 0.0, 1.0];
        let right_rect: [f32; 4] = [0.0, -1.0, 1.0, 1.0];
        let red: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
        let green: [f32; 4] = [0.0, 1.0, 0.0, 1.0];

        // ── Test 1: Same-PSO DgcRuntime layout (PUSH + IB + DRAW_INDEXED) ──
        let key_same = LayoutKey {
            kind: DrawKind::DrawIndexed,
            cross_pso: false,
            explicit_preprocess: true,
            push_bytes: 256,
            vb_mask: 0,
            shader_stages: stages,
            layout_raw: vk::Handle::as_raw(pl),
        };
        let li_same = rt.layout(key_same).expect("layout same_pso");
        unsafe {
            std::ptr::write_bytes(seq_buf.ptr, 0, (li_same.stride * 2) as usize);
            for (i, (col, rect)) in [(red, left_rect), (green, right_rect)].iter().enumerate() {
                let base = seq_buf.ptr.add(i * li_same.stride as usize);
                std::ptr::copy_nonoverlapping(
                    col.as_ptr() as *const u8,
                    base.add(li_same.push_off as usize),
                    16,
                );
                std::ptr::copy_nonoverlapping(
                    rect.as_ptr() as *const u8,
                    base.add(li_same.push_off as usize + 16),
                    16,
                );
                let ib = BindIndexBufferIndirectCommandEXT {
                    buffer_address: index_buf.va,
                    size: 24,
                    index_type: if li_same.dxgi_index {
                        DXGI_FORMAT_R32_UINT
                    } else {
                        vk::IndexType::UINT32.as_raw() as u32
                    },
                };
                base.add(li_same.ib_off as usize)
                    .cast::<BindIndexBufferIndirectCommandEXT>()
                    .write_unaligned(ib);
                let draw: [u32; 5] = [6, 1, 0, 0, 0];
                std::ptr::copy_nonoverlapping(
                    draw.as_ptr() as *const u8,
                    base.add(li_same.action_off as usize),
                    20,
                );
            }
        }
        {
            let mut pipe_info = GeneratedCommandsPipelineInfoEXT::new(pipe0);
            let mr_info = GeneratedCommandsMemoryRequirementsInfoEXT {
                p_next: (&raw mut pipe_info).cast(),
                indirect_execution_set: IndirectExecutionSetEXT::null(),
                indirect_commands_layout: li_same.layout,
                max_sequence_count: 2,
                max_draw_count: 2,
                ..Default::default()
            };
            let mr = unsafe { dgc.get_generated_commands_memory_requirements(&mr_info) };
            assert!(mr.size <= 1024 * 1024);
            let gen_info = GeneratedCommandsInfoEXT {
                p_next: (&raw mut pipe_info).cast(),
                shader_stages: li_same.shader_stages,
                indirect_execution_set: IndirectExecutionSetEXT::null(),
                indirect_commands_layout: li_same.layout,
                indirect_address: seq_buf.va,
                indirect_address_size: u64::from(li_same.stride * 2),
                preprocess_address: pre_buf.va,
                preprocess_size: mr.size.max(1),
                max_sequence_count: 2,
                sequence_count_address: 0,
                max_draw_count: 2,
                ..Default::default()
            };
            clear_and_render(
                &dev,
                img,
                view,
                readback.buf,
                w,
                h,
                |cb| unsafe {
                    dev.device
                        .cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe0);
                    dgc.cmd_preprocess_generated_commands(cb, &gen_info, cb);
                },
                |cb| unsafe {
                    bind_dbufs(cb);
                    dev.device
                        .cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe0);
                    dgc.cmd_execute_generated_commands(cb, true, &gen_info);
                },
            );
            let (e, wr, msgs) = take_messages();
            let l = read_px(readback.ptr, w, 16, 16);
            let r = read_px(readback.ptr, w, 48, 16);
            eprintln!(
                "Recorder Test 1 (same_pso PUSH+IB+DRAW_INDEXED): left={l:?} right={r:?} VVL errors={e} warnings={wr}"
            );
            for m in &msgs {
                eprintln!("  R1 VVL: {m}");
            }
            assert_eq!(l, [255, 0, 0, 255], "R1 left mismatch");
            assert_eq!(r, [0, 255, 0, 255], "R1 right mismatch");
            assert_eq!(e, 0, "R1 VVL errors");
        }

        // ── Test 2: Cross-PSO DgcRuntime + batched_gather_compute_spv() ─────
        let key_cross = LayoutKey {
            kind: DrawKind::DrawIndexed,
            cross_pso: true,
            explicit_preprocess: true,
            push_bytes: 256,
            vb_mask: 0,
            shader_stages: stages,
            layout_raw: vk::Handle::as_raw(pl),
        };
        let li_cross = rt.layout(key_cross).expect("layout cross_pso");
        let draw_cmd: [u32; 5] = [6, 1, 0, 0, 0];
        unsafe {
            std::ptr::copy_nonoverlapping(draw_cmd.as_ptr() as *const u8, src_args_buf.ptr, 20);
            std::ptr::write_bytes(seq_buf.ptr, 0, (li_cross.stride * 2) as usize);
            for (i, (slot, col, rect)) in [(slot0, red, left_rect), (slot1, red, right_rect)]
                .iter()
                .enumerate()
            {
                let base = seq_buf.ptr.add(i * li_cross.stride as usize);
                base.add(li_cross.exec_off as usize)
                    .cast::<u32>()
                    .write_unaligned(*slot);
                std::ptr::copy_nonoverlapping(
                    col.as_ptr() as *const u8,
                    base.add(li_cross.push_off as usize),
                    16,
                );
                std::ptr::copy_nonoverlapping(
                    rect.as_ptr() as *const u8,
                    base.add(li_cross.push_off as usize + 16),
                    16,
                );
                let ib = BindIndexBufferIndirectCommandEXT {
                    buffer_address: index_buf.va,
                    size: 24,
                    index_type: if li_cross.dxgi_index {
                        DXGI_FORMAT_R32_UINT
                    } else {
                        vk::IndexType::UINT32.as_raw() as u32
                    },
                };
                base.add(li_cross.ib_off as usize)
                    .cast::<BindIndexBufferIndirectCommandEXT>()
                    .write_unaligned(ib);
                let ent = GatherEntry {
                    src_va: src_args_buf.va,
                    dst_offset: (i as u32) * li_cross.stride + li_cross.action_off,
                    dwords: 5,
                };
                gather_entries_buf
                    .ptr
                    .cast::<GatherEntry>()
                    .add(i)
                    .write_unaligned(ent);
            }
        }
        {
            let mr_info = GeneratedCommandsMemoryRequirementsInfoEXT {
                indirect_execution_set: IndirectExecutionSetEXT(es_raw),
                indirect_commands_layout: li_cross.layout,
                max_sequence_count: 2,
                max_draw_count: 2,
                ..Default::default()
            };
            let mr = unsafe { dgc.get_generated_commands_memory_requirements(&mr_info) };
            let gen_info = GeneratedCommandsInfoEXT {
                shader_stages: li_cross.shader_stages,
                indirect_execution_set: IndirectExecutionSetEXT(es_raw),
                indirect_commands_layout: li_cross.layout,
                indirect_address: seq_buf.va,
                indirect_address_size: u64::from(li_cross.stride * 2),
                preprocess_address: pre_buf.va,
                preprocess_size: mr.size.max(1),
                max_sequence_count: 2,
                sequence_count_address: 0,
                max_draw_count: 2,
                ..Default::default()
            };
            let (gp, gl) = rt.gather_pipeline();
            let push = GatherPush {
                entries_va: gather_entries_buf.va,
                seq_base_va: seq_buf.va,
                count: 2,
                _pad: 0,
            };
            clear_and_render(
                &dev,
                img,
                view,
                readback.buf,
                w,
                h,
                |cb| unsafe {
                    dev.device
                        .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, gp);
                    let bytes = std::slice::from_raw_parts(
                        (&raw const push).cast::<u8>(),
                        std::mem::size_of::<GatherPush>(),
                    );
                    dev.device
                        .cmd_push_constants(cb, gl, vk::ShaderStageFlags::COMPUTE, 0, bytes);
                    dev.device.cmd_dispatch(cb, 1, 1, 1);
                    let mb = vk::MemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::from_raw(
                            PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT,
                        ))
                        .dst_access_mask(vk::AccessFlags2::from_raw(
                            ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT,
                        ));
                    let dep =
                        vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&mb));
                    dev.device.cmd_pipeline_barrier2(cb, &dep);
                    dev.device
                        .cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, init_pipe);
                    dgc.cmd_preprocess_generated_commands(cb, &gen_info, cb);
                },
                |cb| unsafe {
                    bind_dbufs(cb);
                    dev.device
                        .cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, init_pipe);
                    dgc.cmd_execute_generated_commands(cb, true, &gen_info);
                },
            );
            let (e, wr, msgs) = take_messages();
            let l = read_px(readback.ptr, w, 16, 16);
            let r = read_px(readback.ptr, w, 48, 16);
            eprintln!(
                "Recorder Test 2 (cross_pso + batched_gather CS): left={l:?} right={r:?} VVL errors={e} warnings={wr}"
            );
            for m in &msgs {
                eprintln!("  R2 VVL: {m}");
            }
            assert_eq!(l, [255, 0, 0, 255], "R2 left mismatch");
            assert_eq!(r, [0, 0, 255, 255], "R2 right mismatch");
            assert_eq!(e, 0, "R2 VVL errors");
        }

        // ── Test 3: Two back-to-back DGC batches in ONE CB (suballocated preprocess) ─
        {
            let align = 256u64;
            let mr_info = GeneratedCommandsMemoryRequirementsInfoEXT {
                indirect_execution_set: IndirectExecutionSetEXT(es_raw),
                indirect_commands_layout: li_cross.layout,
                max_sequence_count: 1,
                max_draw_count: 1,
                ..Default::default()
            };
            let mr = unsafe { dgc.get_generated_commands_memory_requirements(&mr_info) };
            let pp_stride = (mr.size.max(1) + align - 1) & !(align - 1);
            assert!(pp_stride * 2 <= 1024 * 1024);

            // Batch 0 draws red on left half; Batch 1 draws blue (swizzled red) on right half.
            let seq_stride = u64::from(li_cross.stride);
            let seq0_off = 0usize;
            let seq1_off = (seq_stride as usize + 255) & !255;
            unsafe {
                std::ptr::write_bytes(seq_buf.ptr, 0, seq1_off + li_cross.stride as usize);
                for (off, slot, rect) in
                    [(seq0_off, slot0, left_rect), (seq1_off, slot1, right_rect)]
                {
                    let base = seq_buf.ptr.add(off);
                    base.add(li_cross.exec_off as usize)
                        .cast::<u32>()
                        .write_unaligned(slot);
                    std::ptr::copy_nonoverlapping(
                        red.as_ptr() as *const u8,
                        base.add(li_cross.push_off as usize),
                        16,
                    );
                    std::ptr::copy_nonoverlapping(
                        rect.as_ptr() as *const u8,
                        base.add(li_cross.push_off as usize + 16),
                        16,
                    );
                    let ib = BindIndexBufferIndirectCommandEXT {
                        buffer_address: index_buf.va,
                        size: 24,
                        index_type: if li_cross.dxgi_index {
                            DXGI_FORMAT_R32_UINT
                        } else {
                            vk::IndexType::UINT32.as_raw() as u32
                        },
                    };
                    base.add(li_cross.ib_off as usize)
                        .cast::<BindIndexBufferIndirectCommandEXT>()
                        .write_unaligned(ib);
                    let draw: [u32; 5] = [6, 1, 0, 0, 0];
                    std::ptr::copy_nonoverlapping(
                        draw.as_ptr() as *const u8,
                        base.add(li_cross.action_off as usize),
                        20,
                    );
                }
            }
            let info0 = GeneratedCommandsInfoEXT {
                shader_stages: li_cross.shader_stages,
                indirect_execution_set: IndirectExecutionSetEXT(es_raw),
                indirect_commands_layout: li_cross.layout,
                indirect_address: seq_buf.va + seq0_off as u64,
                indirect_address_size: seq_stride,
                preprocess_address: pre_buf.va,
                preprocess_size: pp_stride,
                max_sequence_count: 1,
                sequence_count_address: 0,
                max_draw_count: 1,
                ..Default::default()
            };
            let info1 = GeneratedCommandsInfoEXT {
                shader_stages: li_cross.shader_stages,
                indirect_execution_set: IndirectExecutionSetEXT(es_raw),
                indirect_commands_layout: li_cross.layout,
                indirect_address: seq_buf.va + seq1_off as u64,
                indirect_address_size: seq_stride,
                preprocess_address: pre_buf.va + pp_stride,
                preprocess_size: pp_stride,
                max_sequence_count: 1,
                sequence_count_address: 0,
                max_draw_count: 1,
                ..Default::default()
            };
            clear_and_render(
                &dev,
                img,
                view,
                readback.buf,
                w,
                h,
                |cb| unsafe {
                    dev.device
                        .cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, init_pipe);
                    dgc.cmd_preprocess_generated_commands(cb, &info0, cb);
                    dgc.cmd_preprocess_generated_commands(cb, &info1, cb);
                },
                |cb| unsafe {
                    bind_dbufs(cb);
                    dev.device
                        .cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, init_pipe);
                    dgc.cmd_execute_generated_commands(cb, true, &info0);
                    dgc.cmd_execute_generated_commands(cb, true, &info1);
                },
            );
            let (e, wr, msgs) = take_messages();
            let l = read_px(readback.ptr, w, 16, 16);
            let r = read_px(readback.ptr, w, 48, 16);
            eprintln!(
                "Recorder Test 3 (2 back-to-back batches, suballocated preprocess): left={l:?} right={r:?} VVL errors={e} warnings={wr}"
            );
            for m in &msgs {
                eprintln!("  R3 VVL: {m}");
            }
            assert_eq!(l, [255, 0, 0, 255], "R3 left mismatch");
            assert_eq!(r, [0, 0, 255, 255], "R3 right mismatch");
            assert_eq!(e, 0, "R3 VVL errors");
        }

        // Cleanup
        rt.destroy(&dev.device);
        exec_sets.destroy();
        unsafe {
            dev.device.destroy_pipeline(pipe0, None);
            dev.device.destroy_pipeline(pipe1, None);
            for l in libs0.into_iter().chain(libs1) {
                dev.device.destroy_pipeline(l, None);
            }
            dev.device.destroy_shader_module(vert, None);
            dev.device.destroy_shader_module(frag_a, None);
            dev.device.destroy_shader_module(frag_b, None);
            dev.device.destroy_pipeline_layout(pl, None);
            dev.device.destroy_descriptor_set_layout(dsl0, None);
            dev.device.destroy_descriptor_set_layout(dsl1, None);
            dev.device.destroy_image_view(view, None);
            dev.device.destroy_image(img, None);
            dev.device.free_memory(img_mem, None);
        }
        gather_entries_buf.destroy(&dev.device);
        src_args_buf.destroy(&dev.device);
        pre_buf.destroy(&dev.device);
        seq_buf.destroy(&dev.device);
        index_buf.destroy(&dev.device);
        db_samp.destroy(&dev.device);
        db_res.destroy(&dev.device);
        readback.destroy(&dev.device);
    }

    #[test]
    fn gpu_dgc_rec_exact_vvl() {
        // Reproduces `list/dgc_rec.rs::emit_dgc_batch` exact Vulkan command
        // sequence under VVL:
        //   - SamePso (NULL execSet, pNext = GeneratedCommandsPipelineInfoEXT)
        //   - `descriptor_buffer` + `cmd_bind_pipeline` BEFORE preprocess
        //   - NO rebind inside `vkCmdBeginRendering`
        //   - Draw (vb=0, push=128), Draw (vb=1, push=112), DrawIndexed (vb=1, push=96)
        //   - Both with & without DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE
        //   - Multiple back-to-back batches (separate render passes) in 1 CB
        let dev = Device::new_with_dgc(Options::default()).expect("device with DGC");
        let _ = take_messages();
        let dgc = dev
            .dgc
            .expect("VK_EXT_device_generated_commands not supported on this GPU");
        let rt = DgcRuntime::new(&dev.device, dgc).expect("DgcRuntime::new");

        let w = 64u32;
        let h = 32u32;
        let ici = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC);
        let img = unsafe { dev.device.create_image(&ici, None) }.expect("image");
        let img_req = unsafe { dev.device.get_image_memory_requirements(img) };
        let img_mt = (0..dev.mem.memory_type_count)
            .find(|&i| {
                (img_req.memory_type_bits & (1 << i)) != 0
                    && dev.mem.memory_types[i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .expect("device local mem");
        let img_mem = unsafe {
            dev.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(img_req.size)
                    .memory_type_index(img_mt),
                None,
            )
        }
        .expect("img alloc");
        unsafe { dev.device.bind_image_memory(img, img_mem, 0) }.expect("img bind");
        let view = unsafe {
            dev.device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )
        }
        .expect("view");

        let readback = ProbeBuf::new(
            &dev,
            u64::from(w * h * 4),
            vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            0,
        );
        let dsl0 = unsafe {
            dev.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT),
                None,
            )
        }
        .expect("dsl0");
        let dsl1 = unsafe {
            dev.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT),
                None,
            )
        }
        .expect("dsl1");
        let pc_range = vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::ALL,
            offset: 0,
            size: 256,
        };
        let pl = unsafe {
            dev.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[dsl0, dsl1])
                    .push_constant_ranges(&[pc_range]),
                None,
            )
        }
        .expect("pl");

        let dbuf = ash::ext::descriptor_buffer::Device::new(&dev.instance, &dev.device);
        let db_res = ProbeBuf::new(
            &dev,
            4096,
            vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            0,
        );
        let db_samp = ProbeBuf::new(
            &dev,
            4096,
            vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            0,
        );
        let bind_dbufs = |cb: vk::CommandBuffer| {
            let infos = [
                vk::DescriptorBufferBindingInfoEXT::default()
                    .address(db_res.va)
                    .usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT),
                vk::DescriptorBufferBindingInfoEXT::default()
                    .address(db_samp.va)
                    .usage(vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT),
            ];
            unsafe {
                dbuf.cmd_bind_descriptor_buffers(cb, &infos);
                dbuf.cmd_set_descriptor_buffer_offsets(
                    cb,
                    vk::PipelineBindPoint::GRAPHICS,
                    pl,
                    0,
                    &[0, 1],
                    &[0, 0],
                );
            }
        };

        let vert = make_module(&dev.device, &vert_spv());
        let frag = make_module(&dev.device, &frag_spv(false));

        let make_prod_pipe = |dyn_stride: bool| -> vk::Pipeline {
            let mut dyn_states = vec![
                vk::DynamicState::VIEWPORT_WITH_COUNT,
                vk::DynamicState::SCISSOR_WITH_COUNT,
                vk::DynamicState::PRIMITIVE_TOPOLOGY,
                vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
            ];
            if dyn_stride {
                dyn_states.push(vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE);
            }
            let ds = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
            let vi = vk::PipelineVertexInputStateCreateInfo::default();
            let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let vp = vk::PipelineViewportStateCreateInfo::default();
            let rs = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .line_width(1.0);
            let ms = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let depth = vk::PipelineDepthStencilStateCreateInfo::default();
            let blend_att = [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA)];
            let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
            let fmts = [vk::Format::R8G8B8A8_UNORM];
            let mut rend =
                vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&fmts);
            let vstage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vert)
                .name(c"main");
            let fstage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag)
                .name(c"main");
            let stages_ci = [vstage, fstage];
            let mut f2 = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(
                vk::PipelineCreateFlags2KHR::from_raw(
                    u64::from(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT.as_raw())
                        | PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_EXT,
                ),
            );
            let ci = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages_ci)
                .vertex_input_state(&vi)
                .input_assembly_state(&ia)
                .viewport_state(&vp)
                .rasterization_state(&rs)
                .multisample_state(&ms)
                .depth_stencil_state(&depth)
                .color_blend_state(&cb)
                .dynamic_state(&ds)
                .layout(pl)
                .push_next(&mut rend)
                .push_next(&mut f2);
            unsafe {
                dev.device
                    .create_graphics_pipelines(vk::PipelineCache::null(), &[ci], None)
            }
            .expect("prod pipe")[0]
        };

        let pipe_nods = make_prod_pipe(false);
        let pipe_ds = make_prod_pipe(true);
        let stages = (vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT).as_raw();

        let index_buf = ProbeBuf::new(
            &dev,
            64,
            vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            0,
        );
        let vertex_buf = ProbeBuf::new(
            &dev,
            256,
            vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            0,
        );
        let indices: [u32; 6] = [0, 1, 2, 2, 1, 3];
        unsafe {
            std::ptr::copy_nonoverlapping(indices.as_ptr() as *const u8, index_buf.ptr, 24);
        }

        let seq_buf = ProbeBuf::new(
            &dev,
            256 * 1024,
            vk::BufferUsageFlags::INDIRECT_BUFFER
                | vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            0,
        );
        let pre_buf = ProbeBuf::new(
            &dev,
            4 * 1024 * 1024,
            vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            BUFFER_USAGE_2_PREPROCESS_BUFFER_BIT_EXT,
        );

        let left_rect: [f32; 4] = [-1.0, -1.0, 0.0, 1.0];
        let right_rect: [f32; 4] = [0.0, -1.0, 1.0, 1.0];
        let red: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
        let green: [f32; 4] = [0.0, 1.0, 0.0, 1.0];

        let set_fixed = |cb: vk::CommandBuffer| unsafe {
            let vp = [vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: w as f32,
                height: h as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            }];
            let sc = [vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: w,
                    height: h,
                },
            }];
            dev.device.cmd_set_viewport_with_count(cb, &vp);
            dev.device.cmd_set_scissor_with_count(cb, &sc);
            dev.device
                .cmd_set_primitive_topology(cb, vk::PrimitiveTopology::TRIANGLE_LIST);
            dev.device.cmd_set_primitive_restart_enable(cb, false);
        };

        let begin_pass = |cb: vk::CommandBuffer, load: vk::AttachmentLoadOp| {
            let att = [vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(load)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.0, 0.0, 0.0, 1.0],
                    },
                })];
            let ri = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: w,
                        height: h,
                    },
                })
                .layer_count(1)
                .color_attachments(&att);
            unsafe { dev.device.cmd_begin_rendering(cb, &ri) };
        };

        let pp_barrier = |cb: vk::CommandBuffer| {
            let mb = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::from_raw(
                    PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT,
                ))
                .src_access_mask(vk::AccessFlags2::from_raw(
                    ACCESS_2_COMMAND_PREPROCESS_WRITE_BIT_EXT,
                ))
                .dst_stage_mask(
                    vk::PipelineStageFlags2::DRAW_INDIRECT
                        | vk::PipelineStageFlags2::from_raw(
                            PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT,
                        ),
                )
                .dst_access_mask(
                    vk::AccessFlags2::INDIRECT_COMMAND_READ
                        | vk::AccessFlags2::from_raw(ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT),
                )];
            unsafe {
                dev.device
                    .cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb));
            }
        };

        let emit_one = |cb: vk::CommandBuffer,
                        pipe: vk::Pipeline,
                        kind: DrawKind,
                        push_bytes: u32,
                        vb_mask: u32,
                        seq_off: &mut u64,
                        pp_off: &mut u64,
                        load: vk::AttachmentLoadOp,
                        bind_inside_pass: bool| {
            let key = LayoutKey {
                kind,
                cross_pso: false,
                explicit_preprocess: true,
                push_bytes,
                vb_mask,
                shader_stages: stages,
                layout_raw: vk::Handle::as_raw(pl),
            };
            let li = rt.layout(key).expect("layout");
            let count = 6u32;
            let seq_bytes = u64::from(li.stride) * u64::from(count);
            *seq_off = (*seq_off + 15) & !15;
            let s_off = *seq_off;
            *seq_off += seq_bytes;
            let seq_va = seq_buf.va + s_off;
            unsafe {
                let s_ptr = seq_buf.ptr.add(s_off as usize);
                std::ptr::write_bytes(s_ptr, 0, seq_bytes as usize);
                for i in 0..count as usize {
                    let dst = s_ptr.add(i * li.stride as usize);
                    let (col, rect) = if i % 2 == 0 {
                        (red, left_rect)
                    } else {
                        (green, right_rect)
                    };
                    std::ptr::copy_nonoverlapping(
                        col.as_ptr() as *const u8,
                        dst.add(li.push_off as usize),
                        16,
                    );
                    std::ptr::copy_nonoverlapping(
                        rect.as_ptr() as *const u8,
                        dst.add(li.push_off as usize + 16),
                        16,
                    );
                    if kind == DrawKind::DrawIndexed {
                        let ib = BindIndexBufferIndirectCommandEXT {
                            buffer_address: index_buf.va,
                            size: 24,
                            index_type: if li.dxgi_index {
                                DXGI_FORMAT_R32_UINT
                            } else {
                                vk::IndexType::UINT32.as_raw() as u32
                            },
                        };
                        dst.add(li.ib_off as usize)
                            .cast::<BindIndexBufferIndirectCommandEXT>()
                            .write_unaligned(ib);
                    }
                    for vi in 0..li.vb_count as usize {
                        let (_slot_i, tok_off) = li.vb_offs[vi];
                        let vb = BindVertexBufferIndirectCommandEXT {
                            buffer_address: vertex_buf.va,
                            size: 256,
                            stride: 16,
                        };
                        dst.add(tok_off as usize)
                            .cast::<BindVertexBufferIndirectCommandEXT>()
                            .write_unaligned(vb);
                    }
                    let act = dst.add(li.action_off as usize);
                    if kind == DrawKind::DrawIndexed {
                        let cmd: [u32; 5] = [6, 1, 0, 0, 0];
                        std::ptr::copy_nonoverlapping(cmd.as_ptr() as *const u8, act, 20);
                    } else {
                        let cmd: [u32; 4] = [6, 1, 0, 0];
                        std::ptr::copy_nonoverlapping(cmd.as_ptr() as *const u8, act, 16);
                    }
                }
            }
            let mut pinfo_req = GeneratedCommandsPipelineInfoEXT::new(pipe);
            let mr = unsafe {
                dgc.get_generated_commands_memory_requirements(
                    &GeneratedCommandsMemoryRequirementsInfoEXT {
                        p_next: (&raw mut pinfo_req).cast(),
                        indirect_execution_set: IndirectExecutionSetEXT::null(),
                        indirect_commands_layout: li.layout,
                        max_sequence_count: count,
                        max_draw_count: count,
                        ..Default::default()
                    },
                )
            };
            let align = mr.alignment.max(16);
            *pp_off = (*pp_off + align - 1) & !(align - 1);
            let pp_va = pre_buf.va + *pp_off;
            let pp_sz = (mr.size.max(1) + align - 1) & !(align - 1);
            *pp_off += pp_sz;

            let mut pinfo_cmd = GeneratedCommandsPipelineInfoEXT::new(pipe);
            let gen_info = GeneratedCommandsInfoEXT {
                p_next: (&raw mut pinfo_cmd).cast(),
                shader_stages: li.shader_stages,
                indirect_execution_set: IndirectExecutionSetEXT::null(),
                indirect_commands_layout: li.layout,
                indirect_address: seq_va,
                indirect_address_size: seq_bytes,
                preprocess_address: pp_va,
                preprocess_size: pp_sz,
                max_sequence_count: count,
                sequence_count_address: 0,
                max_draw_count: count,
                ..Default::default()
            };

            bind_dbufs(cb);
            set_fixed(cb);
            unsafe {
                dev.device
                    .cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                dgc.cmd_preprocess_generated_commands(cb, &gen_info, cb);
            }
            pp_barrier(cb);
            begin_pass(cb, load);
            if bind_inside_pass {
                bind_dbufs(cb);
                set_fixed(cb);
                unsafe {
                    dev.device
                        .cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                }
            }
            unsafe {
                dgc.cmd_execute_generated_commands(cb, true, &gen_info);
                dev.device.cmd_end_rendering(cb);
            }
        };

        let run_case = |label: &str, pipe: vk::Pipeline, bind_inside: bool| {
            let _ = take_messages();
            let mut seq_off = 0u64;
            let mut pp_off = 0u64;
            record_and_wait(&dev, |cb| {
                let b0 = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .image(img)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    })];
                unsafe {
                    dev.device.cmd_pipeline_barrier2(
                        cb,
                        &vk::DependencyInfo::default().image_memory_barriers(&b0),
                    );
                }
                emit_one(
                    cb,
                    pipe,
                    DrawKind::DrawIndexed,
                    96,
                    1,
                    &mut seq_off,
                    &mut pp_off,
                    vk::AttachmentLoadOp::CLEAR,
                    bind_inside,
                );
                emit_one(
                    cb,
                    pipe,
                    DrawKind::Draw,
                    128,
                    0,
                    &mut seq_off,
                    &mut pp_off,
                    vk::AttachmentLoadOp::LOAD,
                    bind_inside,
                );
                emit_one(
                    cb,
                    pipe,
                    DrawKind::Draw,
                    112,
                    0,
                    &mut seq_off,
                    &mut pp_off,
                    vk::AttachmentLoadOp::LOAD,
                    bind_inside,
                );
                emit_one(
                    cb,
                    pipe,
                    DrawKind::Draw,
                    112,
                    1,
                    &mut seq_off,
                    &mut pp_off,
                    vk::AttachmentLoadOp::LOAD,
                    bind_inside,
                );
                let b1 = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                    .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .image(img)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    })];
                unsafe {
                    dev.device.cmd_pipeline_barrier2(
                        cb,
                        &vk::DependencyInfo::default().image_memory_barriers(&b1),
                    );
                    let reg = [vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D {
                            width: w,
                            height: h,
                            depth: 1,
                        })];
                    dev.device.cmd_copy_image_to_buffer(
                        cb,
                        img,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        readback.buf,
                        &reg,
                    );
                }
            });
            let (e, wr, msgs) = take_messages();
            let l = read_px(readback.ptr, w, 16, 16);
            let r = read_px(readback.ptr, w, 48, 16);
            eprintln!("Case {label}: left={l:?} right={r:?} VVL errors={e} warnings={wr}");
            for m in &msgs {
                eprintln!("  {label} VVL: {m}");
            }
        };

        run_case("nods_bind_outside", pipe_nods, false);
        run_case("ds_bind_outside", pipe_ds, false);
        run_case("nods_bind_inside", pipe_nods, true);
        run_case("ds_bind_inside", pipe_ds, true);

        // ── Case 5: DEVICE_LOCAL preprocess + real VertexInput (stride=0 dynamic) + count=71 ──
        let pre_dl_buf = {
            let mut u2 = vk::BufferUsageFlags2CreateInfoKHR::default().usage(
                vk::BufferUsageFlags2KHR::from_raw(
                    BUFFER_USAGE_2_PREPROCESS_BUFFER_BIT_EXT
                        | u64::from(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw()),
                ),
            );
            let bci = vk::BufferCreateInfo::default()
                .size(4 * 1024 * 1024)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .push_next(&mut u2);
            let buf = unsafe { dev.device.create_buffer(&bci, None) }.expect("pre_dl buf");
            let req = unsafe { dev.device.get_buffer_memory_requirements(buf) };
            let mt = (0..dev.mem.memory_type_count)
                .find(|&i| {
                    (req.memory_type_bits & (1 << i)) != 0
                        && dev.mem.memory_types[i as usize]
                            .property_flags
                            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                })
                .expect("device local mem");
            let mut af = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mem = unsafe {
                dev.device.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(mt)
                        .push_next(&mut af),
                    None,
                )
            }
            .expect("pre_dl mem");
            unsafe { dev.device.bind_buffer_memory(buf, mem, 0) }.expect("pre_dl bind");
            let va = unsafe {
                dev.device
                    .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf))
            };
            (buf, mem, va)
        };

        // Build GPL 4-lib pipeline with real vertex binding 0 (stride=0, dynamic stride)
        let (pipe_gpl_vb, gpl_vb_libs) = {
            let lib_flags2 = u64::from(
                (vk::PipelineCreateFlags::LIBRARY_KHR
                    | vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
                    .as_raw(),
            ) | PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_EXT;
            let vbind = [vk::VertexInputBindingDescription {
                binding: 0,
                stride: 0,
                input_rate: vk::VertexInputRate::VERTEX,
            }];
            let vattr = [vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32B32A32_SFLOAT,
                offset: 0,
            }];
            let vi = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&vbind)
                .vertex_attribute_descriptions(&vattr);
            let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let vp = vk::PipelineViewportStateCreateInfo::default();
            let dyn_states = [
                vk::DynamicState::VIEWPORT_WITH_COUNT,
                vk::DynamicState::SCISSOR_WITH_COUNT,
                vk::DynamicState::PRIMITIVE_TOPOLOGY,
                vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
                vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE,
            ];
            let ds = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
            let rs = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .line_width(1.0);
            let ms = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let depth = vk::PipelineDepthStencilStateCreateInfo::default();
            let blend_att = [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA)];
            let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
            let fmts = [vk::Format::R8G8B8A8_UNORM];
            let mut rend_pre =
                vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&fmts);
            let mut rend_frag =
                vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&fmts);
            let mut rend_out =
                vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&fmts);

            let mut li_vi = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE);
            let mut f2_vi = vk::PipelineCreateFlags2CreateInfoKHR::default()
                .flags(vk::PipelineCreateFlags2KHR::from_raw(lib_flags2));
            let ci_vi = vk::GraphicsPipelineCreateInfo::default()
                .vertex_input_state(&vi)
                .input_assembly_state(&ia)
                .dynamic_state(&ds)
                .push_next(&mut li_vi)
                .push_next(&mut f2_vi);

            let vstage = [vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vert)
                .name(c"main")];
            let mut li_pre = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS);
            let mut f2_pre = vk::PipelineCreateFlags2CreateInfoKHR::default()
                .flags(vk::PipelineCreateFlags2KHR::from_raw(lib_flags2));
            let ci_pre = vk::GraphicsPipelineCreateInfo::default()
                .stages(&vstage)
                .viewport_state(&vp)
                .rasterization_state(&rs)
                .dynamic_state(&ds)
                .layout(pl)
                .push_next(&mut li_pre)
                .push_next(&mut f2_pre)
                .push_next(&mut rend_pre);

            let fstage = [vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag)
                .name(c"main")];
            let mut li_frag = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER);
            let mut f2_frag = vk::PipelineCreateFlags2CreateInfoKHR::default()
                .flags(vk::PipelineCreateFlags2KHR::from_raw(lib_flags2));
            let ci_frag = vk::GraphicsPipelineCreateInfo::default()
                .stages(&fstage)
                .multisample_state(&ms)
                .depth_stencil_state(&depth)
                .layout(pl)
                .push_next(&mut li_frag)
                .push_next(&mut f2_frag)
                .push_next(&mut rend_frag);

            let mut li_out = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_OUTPUT_INTERFACE);
            let mut f2_out = vk::PipelineCreateFlags2CreateInfoKHR::default()
                .flags(vk::PipelineCreateFlags2KHR::from_raw(lib_flags2));
            let ci_out = vk::GraphicsPipelineCreateInfo::default()
                .multisample_state(&ms)
                .color_blend_state(&cb)
                .push_next(&mut li_out)
                .push_next(&mut f2_out)
                .push_next(&mut rend_out);

            let libs = unsafe {
                dev.device.create_graphics_pipelines(
                    vk::PipelineCache::null(),
                    &[ci_vi, ci_pre, ci_frag, ci_out],
                    None,
                )
            }
            .expect("gpl vb libs");
            let mut lib_list = vk::PipelineLibraryCreateInfoKHR::default().libraries(&libs);
            let mut f2_link = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(
                vk::PipelineCreateFlags2KHR::from_raw(
                    u64::from(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT.as_raw())
                        | PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_EXT,
                ),
            );
            let ci_link = vk::GraphicsPipelineCreateInfo::default()
                .layout(pl)
                .push_next(&mut lib_list)
                .push_next(&mut f2_link);
            let pipe = unsafe {
                dev.device
                    .create_graphics_pipelines(vk::PipelineCache::null(), &[ci_link], None)
            }
            .expect("gpl vb link")[0];
            (pipe, libs)
        };

        // Run 20 iterations of DEVICE_LOCAL preprocess + GPL fast-link + count=71 Draw(vb=1) + Draw(vb=0) + DrawIndexed(vb=1)
        {
            let _ = take_messages();
            let mut total_e = 0u32;
            let mut total_w = 0u32;
            for iter in 0..20 {
                let mut seq_off = 0u64;
                let mut pp_off = 0u64;
                let shapes = [
                    (DrawKind::DrawIndexed, 96u32, 1u32, 6u32),
                    (DrawKind::Draw, 128, 0, 6),
                    (DrawKind::Draw, 112, 0, 9),
                    (DrawKind::Draw, 112, 1, 71),
                ];
                record_and_wait(&dev, |cb| {
                    let b0 = [vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                        .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                        .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .image(img)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        })];
                    unsafe {
                        dev.device.cmd_pipeline_barrier2(
                            cb,
                            &vk::DependencyInfo::default().image_memory_barriers(&b0),
                        );
                    }
                    for (si, &(kind, push_bytes, vb_mask, count)) in shapes.iter().enumerate() {
                        let key = LayoutKey {
                            kind,
                            cross_pso: false,
                            explicit_preprocess: true,
                            push_bytes,
                            vb_mask,
                            shader_stages: stages,
                            layout_raw: vk::Handle::as_raw(pl),
                        };
                        let li = rt.layout(key).expect("layout");
                        let seq_bytes = u64::from(li.stride) * u64::from(count);
                        seq_off = (seq_off + 15) & !15;
                        let s_off = seq_off;
                        seq_off += seq_bytes;
                        let seq_va = seq_buf.va + s_off;
                        unsafe {
                            let s_ptr = seq_buf.ptr.add(s_off as usize);
                            std::ptr::write_bytes(s_ptr, 0, seq_bytes as usize);
                            for i in 0..count as usize {
                                let dst = s_ptr.add(i * li.stride as usize);
                                let (col, rect) = if i % 2 == 0 {
                                    (red, left_rect)
                                } else {
                                    (green, right_rect)
                                };
                                std::ptr::copy_nonoverlapping(
                                    col.as_ptr() as *const u8,
                                    dst.add(li.push_off as usize),
                                    16,
                                );
                                std::ptr::copy_nonoverlapping(
                                    rect.as_ptr() as *const u8,
                                    dst.add(li.push_off as usize + 16),
                                    16,
                                );
                                if kind == DrawKind::DrawIndexed {
                                    let ib = BindIndexBufferIndirectCommandEXT {
                                        buffer_address: index_buf.va,
                                        size: 24,
                                        index_type: if li.dxgi_index {
                                            DXGI_FORMAT_R32_UINT
                                        } else {
                                            vk::IndexType::UINT32.as_raw() as u32
                                        },
                                    };
                                    dst.add(li.ib_off as usize)
                                        .cast::<BindIndexBufferIndirectCommandEXT>()
                                        .write_unaligned(ib);
                                }
                                for vi in 0..li.vb_count as usize {
                                    let (_slot_i, tok_off) = li.vb_offs[vi];
                                    let vb = BindVertexBufferIndirectCommandEXT {
                                        buffer_address: vertex_buf.va,
                                        size: 256,
                                        stride: 16,
                                    };
                                    dst.add(tok_off as usize)
                                        .cast::<BindVertexBufferIndirectCommandEXT>()
                                        .write_unaligned(vb);
                                }
                                let act = dst.add(li.action_off as usize);
                                if kind == DrawKind::DrawIndexed {
                                    let cmd: [u32; 5] = [6, 1, 0, 0, 0];
                                    std::ptr::copy_nonoverlapping(
                                        cmd.as_ptr() as *const u8,
                                        act,
                                        20,
                                    );
                                } else {
                                    let cmd: [u32; 4] = [6, 1, 0, 0];
                                    std::ptr::copy_nonoverlapping(
                                        cmd.as_ptr() as *const u8,
                                        act,
                                        16,
                                    );
                                }
                            }
                        }
                        let mut pinfo_req = GeneratedCommandsPipelineInfoEXT::new(pipe_gpl_vb);
                        let mr = unsafe {
                            dgc.get_generated_commands_memory_requirements(
                                &GeneratedCommandsMemoryRequirementsInfoEXT {
                                    p_next: (&raw mut pinfo_req).cast(),
                                    indirect_execution_set: IndirectExecutionSetEXT::null(),
                                    indirect_commands_layout: li.layout,
                                    max_sequence_count: count,
                                    max_draw_count: count,
                                    ..Default::default()
                                },
                            )
                        };
                        let align = mr.alignment.max(16);
                        pp_off = (pp_off + align - 1) & !(align - 1);
                        let pp_va = pre_dl_buf.2 + pp_off;
                        let pp_sz = (mr.size.max(1) + align - 1) & !(align - 1);
                        pp_off += pp_sz;

                        let mut pinfo_cmd = GeneratedCommandsPipelineInfoEXT::new(pipe_gpl_vb);
                        let gen_info = GeneratedCommandsInfoEXT {
                            p_next: (&raw mut pinfo_cmd).cast(),
                            shader_stages: li.shader_stages,
                            indirect_execution_set: IndirectExecutionSetEXT::null(),
                            indirect_commands_layout: li.layout,
                            indirect_address: seq_va,
                            indirect_address_size: seq_bytes,
                            preprocess_address: pp_va,
                            preprocess_size: pp_sz,
                            max_sequence_count: count,
                            sequence_count_address: 0,
                            max_draw_count: count,
                            ..Default::default()
                        };
                        bind_dbufs(cb);
                        set_fixed(cb);
                        unsafe {
                            dev.device.cmd_bind_pipeline(
                                cb,
                                vk::PipelineBindPoint::GRAPHICS,
                                pipe_gpl_vb,
                            );
                            dgc.cmd_preprocess_generated_commands(cb, &gen_info, cb);
                        }
                        pp_barrier(cb);
                        begin_pass(
                            cb,
                            if si == 0 {
                                vk::AttachmentLoadOp::CLEAR
                            } else {
                                vk::AttachmentLoadOp::LOAD
                            },
                        );
                        unsafe {
                            dgc.cmd_execute_generated_commands(cb, true, &gen_info);
                            dev.device.cmd_end_rendering(cb);
                        }
                    }
                });
                let (e, wr, msgs) = take_messages();
                total_e += e;
                total_w += wr;
                if e > 0 || wr > 0 {
                    eprintln!("Case gpl_vb_dl iter={iter}: errors={e} warnings={wr}");
                    for m in &msgs {
                        eprintln!("  gpl_vb_dl VVL: {m}");
                    }
                    break;
                }
            }
            eprintln!(
                "Case gpl_vb_dl (20 iters x 4 shapes, DEVICE_LOCAL pp, count=71): VVL errors={total_e} warnings={total_w}"
            );
        }

        unsafe {
            dev.device.destroy_pipeline(pipe_gpl_vb, None);
            for l in gpl_vb_libs {
                dev.device.destroy_pipeline(l, None);
            }
            dev.device.destroy_buffer(pre_dl_buf.0, None);
            dev.device.free_memory(pre_dl_buf.1, None);
        }

        rt.destroy(&dev.device);
        unsafe {
            dev.device.destroy_pipeline(pipe_nods, None);
            dev.device.destroy_pipeline(pipe_ds, None);
            dev.device.destroy_shader_module(vert, None);
            dev.device.destroy_shader_module(frag, None);
            dev.device.destroy_pipeline_layout(pl, None);
            dev.device.destroy_descriptor_set_layout(dsl0, None);
            dev.device.destroy_descriptor_set_layout(dsl1, None);
            dev.device.destroy_image_view(view, None);
            dev.device.destroy_image(img, None);
            dev.device.free_memory(img_mem, None);
        }
        pre_buf.destroy(&dev.device);
        seq_buf.destroy(&dev.device);
        vertex_buf.destroy(&dev.device);
        index_buf.destroy(&dev.device);
        db_samp.destroy(&dev.device);
        db_res.destroy(&dev.device);
        readback.destroy(&dev.device);
    }

    /// Tests in-pass DGC execution (`isPreprocessed = VK_FALSE`, layout flags = 0)
    /// inside an open `vkCmdBeginRendering` pass for BOTH `SamePso` and `EXECUTION_SET`
    /// (`Full`), checking rendered pixels and 0 VVL errors / 0 VVL warnings.
    #[test]
    fn gpu_dgc_in_pass_vvl() {
        let dev = Device::new_with_dgc(Options::default()).expect("device with DGC");
        let _ = take_messages();
        let dgc = dev
            .dgc
            .expect("VK_EXT_device_generated_commands not supported on this GPU");
        let rt = DgcRuntime::new(&dev.device, dgc).expect("DgcRuntime::new");
        let exec_sets = DgcExecSets::new(dgc);

        let w = 64u32;
        let h = 32u32;
        let ici = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC);
        let img = unsafe { dev.device.create_image(&ici, None) }.expect("image");
        let img_req = unsafe { dev.device.get_image_memory_requirements(img) };
        let img_mt = (0..dev.mem.memory_type_count)
            .find(|&i| {
                (img_req.memory_type_bits & (1 << i)) != 0
                    && dev.mem.memory_types[i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .expect("device local mem");
        let img_mem = unsafe {
            dev.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(img_req.size)
                    .memory_type_index(img_mt),
                None,
            )
        }
        .expect("img alloc");
        unsafe { dev.device.bind_image_memory(img, img_mem, 0) }.expect("img bind");
        let view = unsafe {
            dev.device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )
        }
        .expect("view");

        let readback = ProbeBuf::new(
            &dev,
            u64::from(w * h * 4),
            vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            0,
        );
        let dsl0 = unsafe {
            dev.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT),
                None,
            )
        }
        .expect("dsl0");
        let dsl1 = unsafe {
            dev.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT),
                None,
            )
        }
        .expect("dsl1");
        let pc_range = vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::ALL,
            offset: 0,
            size: 256,
        };
        let pl = unsafe {
            dev.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[dsl0, dsl1])
                    .push_constant_ranges(&[pc_range]),
                None,
            )
        }
        .expect("pl");

        let dbuf = ash::ext::descriptor_buffer::Device::new(&dev.instance, &dev.device);
        let db_res = ProbeBuf::new(
            &dev,
            4096,
            vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            0,
        );
        let db_samp = ProbeBuf::new(
            &dev,
            4096,
            vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            0,
        );
        let bind_dbufs = |cb: vk::CommandBuffer| {
            let infos = [
                vk::DescriptorBufferBindingInfoEXT::default()
                    .address(db_res.va)
                    .usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT),
                vk::DescriptorBufferBindingInfoEXT::default()
                    .address(db_samp.va)
                    .usage(vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT),
            ];
            unsafe {
                dbuf.cmd_bind_descriptor_buffers(cb, &infos);
                dbuf.cmd_set_descriptor_buffer_offsets(
                    cb,
                    vk::PipelineBindPoint::GRAPHICS,
                    pl,
                    0,
                    &[0, 1],
                    &[0, 0],
                );
            }
        };

        let vert = make_module(&dev.device, &vert_spv());
        let frag_a = make_module(&dev.device, &frag_spv(false));
        let frag_b = make_module(&dev.device, &frag_spv(true));

        let (pipe0, libs0) = make_gpl_pipeline(&dev.device, pl, vert, frag_a, true, true);
        let (pipe1, libs1) = make_gpl_pipeline(&dev.device, pl, vert, frag_b, true, true);

        let stages = (vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT).as_raw();
        let es_key = DgcExecSetKey {
            layout_raw: vk::Handle::as_raw(pl),
            stage_flags: stages,
            has_dynamic_stride: false,
        };
        let (es_raw, slot0) = exec_sets.register(es_key, pipe0).expect("reg pipe0");
        let (es_raw1, slot1) = exec_sets.register(es_key, pipe1).expect("reg pipe1");
        assert_eq!(es_raw, es_raw1);
        let init_pipe = exec_sets.initial_pipeline(es_raw).expect("init_pipe");

        let index_buf = ProbeBuf::new(
            &dev,
            64,
            vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            0,
        );
        let indices: [u32; 6] = [0, 1, 2, 2, 1, 3];
        unsafe {
            std::ptr::copy_nonoverlapping(indices.as_ptr() as *const u8, index_buf.ptr, 24);
        }

        let seq_buf = ProbeBuf::new(
            &dev,
            65536,
            vk::BufferUsageFlags::INDIRECT_BUFFER
                | vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            0,
        );
        let pre_buf = ProbeBuf::new(
            &dev,
            1024 * 1024,
            vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            BUFFER_USAGE_2_PREPROCESS_BUFFER_BIT_EXT,
        );

        let left_rect: [f32; 4] = [-1.0, -1.0, 0.0, 1.0];
        let right_rect: [f32; 4] = [0.0, -1.0, 1.0, 1.0];
        let red: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
        let green: [f32; 4] = [0.0, 1.0, 0.0, 1.0];

        // ── Case 1: In-pass SamePso (isPreprocessed = VK_FALSE, flags = 0) ──
        let key_same = LayoutKey {
            kind: DrawKind::DrawIndexed,
            cross_pso: false,
            explicit_preprocess: false,
            push_bytes: 256,
            vb_mask: 0,
            shader_stages: stages,
            layout_raw: vk::Handle::as_raw(pl),
        };
        let li_same = rt.layout(key_same).expect("layout in-pass same_pso");
        unsafe {
            std::ptr::write_bytes(seq_buf.ptr, 0, (li_same.stride * 2) as usize);
            for (i, (col, rect)) in [(red, left_rect), (green, right_rect)].iter().enumerate() {
                let base = seq_buf.ptr.add(i * li_same.stride as usize);
                std::ptr::copy_nonoverlapping(
                    col.as_ptr() as *const u8,
                    base.add(li_same.push_off as usize),
                    16,
                );
                std::ptr::copy_nonoverlapping(
                    rect.as_ptr() as *const u8,
                    base.add(li_same.push_off as usize + 16),
                    16,
                );
                let ib = BindIndexBufferIndirectCommandEXT {
                    buffer_address: index_buf.va,
                    size: 24,
                    index_type: if li_same.dxgi_index {
                        DXGI_FORMAT_R32_UINT
                    } else {
                        vk::IndexType::UINT32.as_raw() as u32
                    },
                };
                base.add(li_same.ib_off as usize)
                    .cast::<BindIndexBufferIndirectCommandEXT>()
                    .write_unaligned(ib);
                let draw: [u32; 5] = [6, 1, 0, 0, 0];
                std::ptr::copy_nonoverlapping(
                    draw.as_ptr() as *const u8,
                    base.add(li_same.action_off as usize),
                    20,
                );
            }
        }
        {
            let _ = take_messages();
            let mut pipe_info = GeneratedCommandsPipelineInfoEXT::new(pipe0);
            let mr_info = GeneratedCommandsMemoryRequirementsInfoEXT {
                p_next: (&raw mut pipe_info).cast(),
                indirect_execution_set: IndirectExecutionSetEXT::null(),
                indirect_commands_layout: li_same.layout,
                max_sequence_count: 2,
                max_draw_count: 2,
                ..Default::default()
            };
            let mr = unsafe { dgc.get_generated_commands_memory_requirements(&mr_info) };
            let gen_info = GeneratedCommandsInfoEXT {
                p_next: (&raw mut pipe_info).cast(),
                shader_stages: li_same.shader_stages,
                indirect_execution_set: IndirectExecutionSetEXT::null(),
                indirect_commands_layout: li_same.layout,
                indirect_address: seq_buf.va,
                indirect_address_size: u64::from(li_same.stride * 2),
                preprocess_address: pre_buf.va,
                preprocess_size: mr.size.max(1),
                max_sequence_count: 2,
                sequence_count_address: 0,
                max_draw_count: 2,
                ..Default::default()
            };
            clear_and_render(
                &dev,
                img,
                view,
                readback.buf,
                w,
                h,
                |_cb| {},
                |cb| unsafe {
                    bind_dbufs(cb);
                    dev.device
                        .cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe0);
                    dgc.cmd_execute_generated_commands(cb, false, &gen_info);
                },
            );
            let (e, wr, msgs) = take_messages();
            let l = read_px(readback.ptr, w, 16, 16);
            let r = read_px(readback.ptr, w, 48, 16);
            eprintln!(
                "InPass Case 1 (SamePso, isPreprocessed=FALSE): left={l:?} right={r:?} VVL errors={e} warnings={wr}"
            );
            for m in &msgs {
                eprintln!("  InPass1 VVL: {m}");
            }
            assert_eq!(l, [255, 0, 0, 255], "InPass1 left mismatch");
            assert_eq!(r, [0, 255, 0, 255], "InPass1 right mismatch");
            assert_eq!(e, 0, "InPass1 VVL errors");
            assert_eq!(wr, 0, "InPass1 VVL warnings");
        }

        // ── Case 2: In-pass EXECUTION_SET (isPreprocessed = VK_FALSE, flags = 0) ──
        let key_cross = LayoutKey {
            kind: DrawKind::DrawIndexed,
            cross_pso: true,
            explicit_preprocess: false,
            push_bytes: 256,
            vb_mask: 0,
            shader_stages: stages,
            layout_raw: vk::Handle::as_raw(pl),
        };
        let li_cross = rt.layout(key_cross).expect("layout in-pass cross_pso");
        unsafe {
            std::ptr::write_bytes(seq_buf.ptr, 0, (li_cross.stride * 2) as usize);
            for (i, (slot, col, rect)) in [(slot0, red, left_rect), (slot1, red, right_rect)]
                .iter()
                .enumerate()
            {
                let base = seq_buf.ptr.add(i * li_cross.stride as usize);
                base.add(li_cross.exec_off as usize)
                    .cast::<u32>()
                    .write_unaligned(*slot);
                std::ptr::copy_nonoverlapping(
                    col.as_ptr() as *const u8,
                    base.add(li_cross.push_off as usize),
                    16,
                );
                std::ptr::copy_nonoverlapping(
                    rect.as_ptr() as *const u8,
                    base.add(li_cross.push_off as usize + 16),
                    16,
                );
                let ib = BindIndexBufferIndirectCommandEXT {
                    buffer_address: index_buf.va,
                    size: 24,
                    index_type: if li_cross.dxgi_index {
                        DXGI_FORMAT_R32_UINT
                    } else {
                        vk::IndexType::UINT32.as_raw() as u32
                    },
                };
                base.add(li_cross.ib_off as usize)
                    .cast::<BindIndexBufferIndirectCommandEXT>()
                    .write_unaligned(ib);
                let draw: [u32; 5] = [6, 1, 0, 0, 0];
                std::ptr::copy_nonoverlapping(
                    draw.as_ptr() as *const u8,
                    base.add(li_cross.action_off as usize),
                    20,
                );
            }
        }
        {
            let _ = take_messages();
            let mr_info = GeneratedCommandsMemoryRequirementsInfoEXT {
                indirect_execution_set: IndirectExecutionSetEXT(es_raw),
                indirect_commands_layout: li_cross.layout,
                max_sequence_count: 2,
                max_draw_count: 2,
                ..Default::default()
            };
            let mr = unsafe { dgc.get_generated_commands_memory_requirements(&mr_info) };
            let gen_info = GeneratedCommandsInfoEXT {
                shader_stages: li_cross.shader_stages,
                indirect_execution_set: IndirectExecutionSetEXT(es_raw),
                indirect_commands_layout: li_cross.layout,
                indirect_address: seq_buf.va,
                indirect_address_size: u64::from(li_cross.stride * 2),
                preprocess_address: pre_buf.va,
                preprocess_size: mr.size.max(1),
                max_sequence_count: 2,
                sequence_count_address: 0,
                max_draw_count: 2,
                ..Default::default()
            };
            clear_and_render(
                &dev,
                img,
                view,
                readback.buf,
                w,
                h,
                |_cb| {},
                |cb| unsafe {
                    bind_dbufs(cb);
                    dev.device
                        .cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, init_pipe);
                    dgc.cmd_execute_generated_commands(cb, false, &gen_info);
                },
            );
            let (e, wr, msgs) = take_messages();
            let l = read_px(readback.ptr, w, 16, 16);
            let r = read_px(readback.ptr, w, 48, 16);
            eprintln!(
                "InPass Case 2 (EXECUTION_SET, isPreprocessed=FALSE): left={l:?} right={r:?} VVL errors={e} warnings={wr}"
            );
            for m in &msgs {
                eprintln!("  InPass2 VVL: {m}");
            }
            assert_eq!(l, [255, 0, 0, 255], "InPass2 left mismatch");
            assert_eq!(r, [0, 0, 255, 255], "InPass2 right mismatch");
            assert_eq!(e, 0, "InPass2 VVL errors");
            assert_eq!(wr, 0, "InPass2 VVL warnings");
        }

        exec_sets.destroy();
        rt.destroy(&dev.device);
        unsafe {
            dev.device.destroy_pipeline(pipe0, None);
            for l in libs0 {
                dev.device.destroy_pipeline(l, None);
            }
            dev.device.destroy_pipeline(pipe1, None);
            for l in libs1 {
                dev.device.destroy_pipeline(l, None);
            }
            dev.device.destroy_shader_module(vert, None);
            dev.device.destroy_shader_module(frag_a, None);
            dev.device.destroy_shader_module(frag_b, None);
            dev.device.destroy_pipeline_layout(pl, None);
            dev.device.destroy_descriptor_set_layout(dsl0, None);
            dev.device.destroy_descriptor_set_layout(dsl1, None);
            dev.device.destroy_image_view(view, None);
            dev.device.destroy_image(img, None);
            dev.device.free_memory(img_mem, None);
        }
        pre_buf.destroy(&dev.device);
        seq_buf.destroy(&dev.device);
        index_buf.destroy(&dev.device);
        db_samp.destroy(&dev.device);
        db_res.destroy(&dev.device);
        readback.destroy(&dev.device);
    }

    #[test]
    fn dgc_mode_parsing_defaults_to_same_pso() {
        assert_eq!(parse_dgc_mode(None), DgcMode::SamePso);
        assert_eq!(parse_dgc_mode(Some("")), DgcMode::SamePso);
        assert_eq!(parse_dgc_mode(Some("same_pso")), DgcMode::SamePso);
        assert_eq!(parse_dgc_mode(Some("same")), DgcMode::SamePso);
        assert_eq!(parse_dgc_mode(Some("1")), DgcMode::SamePso);
        assert_eq!(parse_dgc_mode(Some("on")), DgcMode::SamePso);
        assert_eq!(parse_dgc_mode(Some("0")), DgcMode::Off);
        assert_eq!(parse_dgc_mode(Some("off")), DgcMode::Off);
        assert_eq!(parse_dgc_mode(Some("OFF")), DgcMode::Off);
        assert_eq!(parse_dgc_mode(Some("false")), DgcMode::Off);
        assert_eq!(parse_dgc_mode(Some("full")), DgcMode::Full);
        assert_eq!(parse_dgc_mode(Some("FULL")), DgcMode::Full);
        assert_eq!(parse_dgc_mode(Some("exec_set")), DgcMode::Full);
    }

    #[test]
    fn dgc_compute_helpers_and_layout() {
        assert!(!parse_compute_enabled(None));
        assert!(parse_compute_enabled(Some("1")));
        assert!(parse_compute_enabled(Some("on")));
        assert!(parse_compute_enabled(Some("TRUE")));
        assert!(!parse_compute_enabled(Some("0")));
        assert!(!parse_compute_enabled(Some("off")));
        assert!(!parse_compute_enabled(Some("FALSE")));

        assert_eq!(parse_batch_threshold(None, 4), 4);
        assert_eq!(parse_batch_threshold(None, 8), 8);
        assert_eq!(parse_batch_threshold(Some("0"), 4), 1);
        assert_eq!(parse_batch_threshold(Some("2"), 4), 2);
        assert_eq!(parse_batch_threshold(Some("999"), 8), 64);

        assert_eq!(IndirectCommandsTokenTypeEXT::Dispatch as i32, 9);
        assert_eq!(compute_layout_offsets(0), (0, 0, 16));
        assert_eq!(compute_layout_offsets(16), (0, 16, 32));
        assert_eq!(compute_layout_offsets(18), (0, 20, 32));
        assert_eq!(compute_layout_offsets(64), (0, 64, 80));
        assert_eq!(compute_layout_offsets(128), (0, 128, 144));
    }
}
