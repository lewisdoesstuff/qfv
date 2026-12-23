//! DXIL emission (decision 0003, step 3): a console vertex, pixel, compute
//! or mesh shader as a PC DXIL container (SM 6.6) that host D3D12 accepts.
//! Compute shaders keep the console's thread-group size; one that depends
//! on the lane layout (cross-lane operations) declares the console's wave
//! size (`WaveSize`), so the host device must support it.
//!
//! What the host binds for a translated shader ([`HostShader`]):
//!
//! * **User data** at `b0, space 0` (32-bit root constants or a constant
//!   buffer, per stage): dword `index` holds a root parameter's value, as
//!   [`UserData`] lists. A root-constant dword is the constant. A
//!   descriptor table is the byte offset of its first descriptor in its
//!   heap: the descriptor index times 32 for CBV/SRV/UAV tables, times 16
//!   for sampler tables (the console's descriptor sizes; the code adds
//!   offsets in those units). The heap bases of dynamic resources are 0
//!   and not listed.
//! * **Descriptors** through SM 6.6 `ResourceDescriptorHeap[]` and
//!   `SamplerDescriptorHeap[]`, at the index the console address gives, so
//!   the host heaps keep the title's descriptor order. The root signature
//!   needs `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` and
//!   `SAMPLER_HEAP_DIRECTLY_INDEXED`.
//! * **Immediate samplers** as static samplers `s<n>, space 0`, `n` the
//!   position in [`HostShader::samplers`] (the console sampler words) and
//!   [`HostShader::static_samplers`] (the same decoded into a D3D12 static
//!   sampler description). Comparison sampling (added 2026-11-23): an
//!   immediate sampler it uses has a comparison filter there (bit 0x80);
//!   a heap sampler it uses must be a comparison sampler on the host.
//! * **Root CBVs and root SRVs** (raw buffers) as root descriptors
//!   `b<i>` / `t<i>` in [`ROOT_CBV_SPACE`], `i` the title's root parameter
//!   index ([`HostShader::root_cbvs`], [`HostShader::root_srvs`]); the
//!   address the title sets is the buffer's.
//! * **Vertex fetch** (added 2026-11-23). The title's mesh and
//!   vertex programs fetch vertices themselves with typed-format loads
//!   (`tbuffer_load_format_*`): the format (8_8_8_8 unorm, 16_16 snorm,
//!   2_10_10_10 unorm, 8_8_8_8 and 16_16_16_16 uint...) is in the
//!   instruction, so the translation reads raw bytes and converts them
//!   itself. Their descriptors are built around a root SRV (stride 1, no
//!   record limit): the host binds the root SRV `t<slot>` above with the
//!   address the title sets, nothing more. The vertex index, the stride
//!   and the attribute offset are the shader's own arithmetic on data in
//!   that buffer (per-stream headers), not descriptor fields.
//! * **Buffer views in the heap** are declared by how the shader reads
//!   them: raw (ByteAddressBuffer) for dword loads and stores, atomics and
//!   typed-format loads without an index; structured with the used-resource
//!   entry's stride when indexed; typed with four 32-bit float channels for
//!   `buffer_load_format_*` and `buffer_store_format_*`. The host's view at
//!   that index must be of that kind and start at the console descriptor's
//!   base address (raw: `R32_TYPELESS` with the raw flag), whatever kind the
//!   title's view description says. Typed-format loads from heap
//!   descriptors (1,024 world compute programs, ray-tracing material
//!   resolves) read raw views this way.
//!
//! * **Texture atomics** use a scalar integer UAV. The host binds R32_UINT
//!   for 32-bit operations and R32G32_UINT for 64-bit operations. The latter
//!   require SM 6.6 atomic support on typed and descriptor-heap resources.
//!
//! Entry points: [`translate`] (container bytes as the title passes them
//! at pipeline creation → [`HostShader`]), [`emit`] (the same with the
//! earlier stages already run). The root constants of each stage must
//! cover [`HostShader::user_data_dwords`]. Stability: these types and the
//! binding scheme are what pipeline creation builds on; changes are
//! announced.
//! * **Signatures** as the console container has them (same semantics,
//!   registers and masks), so the input layout and stage linking are the
//!   title's; pixel outputs are plain 32-bit values.
//! * **Mesh shaders** ([`HwStage::Ms`], `ms_6_6`): user data and
//!   descriptors as above (the root constants visible to the mesh stage);
//!   the pipeline is a mesh pipeline (pipeline-state stream, no input
//!   layout) with the title's pixel shader. The thread group is the
//!   console's in lanes (`[numthreads]` in the DXIL), the vertex and
//!   primitive maxima its own, triangles only, no wave size required. The
//!   console numbers groups in x only: the draw path passes the title's
//!   count as `DispatchMesh(x, 1, 1)`. Per-primitive outputs (`PSG1`) are
//!   the console's, without `SV_PrimitiveID` and `SV_CullPrimitive` (the
//!   console never exports them).
//! * **Rectangle lists** ([`rect_list_gs`], `gs_6_6`): the console draws a
//!   rectangle from three vertices; the host has no such topology. A
//!   pipeline the title makes for rectangles (topology type 19) gets a
//!   geometry shader of ours between the translated vertex and pixel
//!   shaders and draws triangle lists with the title's own vertex counts.
//!   It binds nothing.
//! * **Merged geometry stages** ([`HwStage::Es`], [`HwStage::Gs`]; ported
//!   from upstream PR #1924): the console runs a vertex shader that feeds a
//!   geometry shader, and that geometry shader, as the two halves of one
//!   wave, the vertices between them in LDS. The export program is a plain
//!   vertex shader on the host (`vs_6_6`: its LDS writes are its outputs);
//!   the geometry program a geometry shader (`gs_6_6`): its LDS reads are
//!   its input primitive's vertices, its LDS writes the outputs of the
//!   vertex its next stream message emits. Input primitive and output
//!   topology are the console container's (`PSV0`), the vertex maximum and
//!   the instance count the stage data's; one output stream, no 16-bit
//!   values. A container with both a vertex and an export program
//!   translates as the vertex program, which feeds the geometry shader just
//!   as well. The host has one geometry stage: a pipeline with such a
//!   shader and a rectangle-list topology gets no host pipeline.

pub(crate) mod bitcode;
#[cfg(all(test, windows))]
mod choice_tests;
#[cfg(test)]
mod compute_pair_tests;
pub(crate) mod container;
#[cfg(all(test, windows))]
mod cube_level_tests;
#[cfg(test)]
mod cuts_tests;
#[cfg(all(test, windows))]
mod diff_tests;
#[cfg(windows)]
pub mod dxc;
#[cfg(all(test, windows))]
mod geometry_tests;
#[cfg(test)]
mod group_all_tests;
pub mod group_base;
#[cfg(all(test, windows))]
mod group_base_tests;
#[cfg(all(windows, any(test, feature = "host")))]
pub mod host;
#[cfg(all(test, windows))]
mod intersect_tests;
#[cfg(all(test, windows))]
mod lod_tests;
#[cfg(test)]
mod loop_latch_tests;
mod lower;
#[cfg(all(test, windows))]
mod mesh_count_tests;
#[cfg(test)]
mod nan_scrub_tests;
#[cfg(test)]
mod pair_turns_tests;
// T3.4 P4: per-program overrides (`VICTORY_SHADER_OVERRIDES`).
pub(crate) mod kept;
pub(crate) mod overrides;
mod own_bits;
mod quad_helpers;
#[cfg(all(test, windows))]
mod quad_tests;
#[cfg(all(test, windows))]
mod raw_cbv_tests;
#[cfg(all(test, windows))]
mod rayquery_tests;
mod readers;
#[cfg(all(test, windows))]
mod record_buffers_tests;
mod record_map;
#[cfg(all(test, windows))]
mod record_views_tests;
mod rect;
mod review;
#[cfg(all(test, windows))]
mod review_tests;
mod sampler;
mod sel_skips;
#[cfg(test)]
mod sel_skips_tests;
pub(crate) mod shader;
#[cfg(all(test, windows))]
mod split_tests;
mod threading;
#[cfg(windows)]
pub mod validator;
/// No dxil.dll off Windows: the suites' optional DXIL validation is skipped.
#[cfg(all(test, not(windows)))]
pub mod validator {
    pub struct Validator;
    impl Validator {
        pub fn default_path() -> Option<std::path::PathBuf> {
            None
        }
        pub fn load(_path: Option<&std::path::Path>) -> Result<Self, String> {
            Err("no DXIL validator on this platform".into())
        }
        pub fn validate(&mut self, _container: &mut [u8]) -> Result<(), String> {
            Ok(())
        }
    }
}
#[cfg(test)]
mod test_host;
#[cfg(test)]
mod valu_tests;
mod water_tile_slots;
#[cfg(all(test, windows))]
mod waterfall_tests;
mod wave;
#[cfg(test)]
mod wave64_tests;

mod depth_test;
mod program;
mod ray_tracing;
mod signatures;
mod switches;
mod translation;

use crate::dxbc::{Container, FourCC};
use crate::native::{HwStage, NativeProgram, RootType};
use crate::{ShaderError, io, ir, resource, structure};

pub use bitcode::census;
use depth_test::EARLY_DEPTH_COUNTS;
#[cfg(test)]
pub(crate) use depth_test::{
    EARLY_DEPTH_FOR_TESTS, EARLY_DEPTH_GUARDS_FOR_TESTS, KILL_ENABLE, MASK_EXPORT_ENABLE,
};
pub(crate) use depth_test::{EarlyDepth, EarlyDepthRule, early_depth_of};
pub use depth_test::{
    early_depth, early_depth_counts, early_depth_counts_spirv, early_depth_coverage_late,
    early_depth_kill_late, early_depth_rule,
};
#[cfg(test)]
pub(crate) use lower::TEST_KHR_DERIVATIVES;
pub use lower::{
    host_khr_derivatives, host_nvidia, set_host_khr_derivatives, set_host_max_wave, set_host_nvidia,
};
pub use program::emit;
use program::emit_program;
#[cfg(test)]
use program::{TEST_PAIRS, pairs_form, turns_form};
use ray_tracing::{LAST_RAY_QUERIES, ray_query_book};
pub use ray_tracing::{RayQueries, hw_rt, hw_rt_lift, hw_rt_min_t, ray_queries, rq_miss_guard};
#[cfg(all(test, windows))]
pub(crate) use ray_tracing::{TEST_HW_RT, TEST_HW_RT_LIFT, TEST_HW_RT_MIN_T, TEST_RQ_MISS_GUARD};
use signatures::{console_mode, console_modes, signature};
#[cfg(test)]
pub(super) use switches::TEST_LOOP_LIMIT;
pub(crate) use switches::cube_lod_fix;
pub use switches::{
    DEFAULT_LOOP_LIMIT, bindless_verify_on, bindless_views_on, group_sync, loop_limit,
    record_buffers_on, record_buffers_verify_on, record_index_on, record_roots_on, record_views_on,
    record_views_verify, shader_opt, slot_view_on, translate_without_record_buffers,
    translation_settings, translation_switches, w19c,
};
#[cfg(test)]
use switches::{TRANSLATION_SWITCHES, parse_loop_limit, parse_shader_opt};
pub use translation::{
    DEFAULT_PASSES, OPT_COUNTS, bitcode, host_form, opt_key, set_salt, set_spirv_host, spirv_host,
    translate, translated_first, with_bitcode,
};
use translation::{optimized, salt};

/// Whether this thread's lowering writes `host_float`'s bare FMax/FMin forms (`lower/settings.rs`,
/// `MAX_MIN` or `MED3`): the direct SPIR-V emitter then declares float controls
/// (`emit_spirv::options::module_float_controls`, Wave 21A).
pub(crate) fn bare_max_min() -> bool {
    lower::host_float() & (lower::host_float::MAX_MIN | lower::host_float::MED3) != 0
}
pub use record_map::{
    RECORD_BUFFERS_DUMP_AT, RECORD_BUFFERS_DUMPS, RECORD_BUFFERS_LOG, RECORD_BUFFERS_LOG_AT,
    RECORD_BUFFERS_VERIFY_AT, RECORD_DYNAMIC_BASE, RECORD_MAP_BUCKET, RECORD_MAP_BUFFER_BYTES,
    RECORD_MAP_BYTES, RECORD_MAP_GROUP_HLSL, RECORD_MAP_GROUPS, RECORD_MAP_GROUPS_LOG2,
    RECORD_MAP_KEYS_AT, RECORD_MAP_TOMB, RECORD_MAP_WAYS, RECORD_MARKS_DWORDS,
    RECORD_VERIFY_DWORDS, RECORD_VIEW_TAG, SLOT_RECORD_MAP, SLOT_RECORD_MARKS, SLOT_RECORD_VERIFY,
    record_map_group, record_map_group_in, record_map_word,
};
pub use rect::{rect_list_gs, rect_list_gs_spirv};
pub use sampler::StaticSampler;
pub use shader::{CBV_ROWS_MISSED, SLOT_CBV_ROWS, SLOT_CBV_ROWS_COUNT, constants_aligned};
// T3.1's view table ABI (`lower/bindless.rs`; `victory-vk` `desc/view_table.rs` mirrors it).
pub(crate) use lower::bindless;
pub use shader::{
    BINDLESS_VERIFY_AT, BINDLESS_VERIFY_CLASSES, BINDLESS_VERIFY_COPIES, BindlessRoute,
    BindlessVerify, GEN_MASK, RECORD_KIND_SHIFT, VT_BANK_SHIFT, VT_CAP, VT_DESC_BASE, VT_DESC_END,
    VT_REC_ADDR, VT_REC_AT, VT_REC_BYTES, VT_REC_STRIDE, VT_STRIDES_BYTES, bindless_index,
    bindless_route, bindless_table_byte, bindless_verify, vt_record,
};
pub use shader::{
    MEMORY_FAULTS, MEMORY_PAGES, RECORD_GEN_AT, RECORD_GEN_BITS, RECORD_INDEX_BITS,
    RECORD_TEXTURE_NULLS, RECORD_TEXTURES_AT, RECORD_VIEW_BASE_AT, RECORD_VIEW_SLOTS,
    RECORD_WINDOW_BYTES, RECORD_WINDOW_END_SLACK, RECORD_WINDOW_STEP_LOG2, RECORD_WINDOWS_AT,
    RECORD_WINDOWS_PER_PART, RECORD_WINDOWS_TABLE, ROOT_CBV_SPACE, ROOT_CBV0, ROOT_PARAMS_DWORDS,
    ROOT_SRV0, RecordRoute, SAMPLER_SPACE, SLOT_ADDRESSES_AT, SLOT_FAULTS, SLOT_MEMORY,
    SLOT_RECORDS, SLOT_ROOT_PARAMS, SLOT_STRIDES, SLOT_STRIDES_COUNT, SLOT_TLAS_BASE,
    SLOT_TLAS_MAX, SLOT_VIEW_AT, USER_DATA_SPACE, USER_GROUP_BASE, USER_MEMORY_BASE,
    USER_VIEW_ADDRESS, USER_VIEW_BIAS, constants_raw, memory_view_limit, record_buffer_check,
    record_buffer_pages, record_buffer_route, record_buffer_windowed, record_window_bytes,
    set_memory_view_limit, set_view_heap_limit, view_heap_limit,
};

/// A translated shader and what the host binds for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostShader {
    pub stage: HwStage,
    /// The DXIL container, hashed as D3D12 expects.
    pub dxil: Vec<u8>,
    /// The user-data dwords the shader reads.
    pub user_data: Vec<UserData>,
    /// Immediate samplers: the four sampler words of `s<n>`.
    pub samplers: Vec<[u32; 4]>,
    /// The same samplers decoded, `s<n>` at position n: the static sampler
    /// descriptions the host's root signature declares.
    pub static_samplers: Vec<StaticSampler>,
    /// Root CBVs the shader reads: root parameter indices, each bound as
    /// `b<index>` in [`ROOT_CBV_SPACE`].
    pub root_cbvs: Vec<u8>,
    /// Root SRVs (raw buffers) the shader reads: `t<index>` in
    /// [`ROOT_CBV_SPACE`].
    pub root_srvs: Vec<u8>,
    /// Root UAVs (raw buffers) the shader reads or writes: `u<index>` in
    /// [`ROOT_CBV_SPACE`].
    pub root_uavs: Vec<u8>,
    /// Heap descriptors that can be selected from root state at bind time.
    pub root_indexed_views: Vec<crate::resource::RootIndexedView>,
    /// `VICTORY_RECORD_BUFFERS=1` (stage 2a): the table buffers read untyped
    /// that the shader reads by their record on the card, by their place
    /// among the program's table SRVs (slice P's `j`): the host neither
    /// binds a root SRV for them nor makes their title slots.
    pub record_srvs: Vec<u8>,
    /// Table descriptors (root parameter, dword offset in the table) whose
    /// buffer the shader moves sixteen bits a channel as unsigned integers
    /// (`VICTORY_HALVES_AS_BITS`, `lower/halves.rs`): d16 typed accesses, and
    /// format loads read only as halves. On the console each channel's 16
    /// bits move as they are through a 16-bit float view and a 16-bit integer
    /// one alike; the host shows the shader a 16-bit float or signed buffer
    /// view at these places as the unsigned format of the same layout.
    /// shortcut: a normalised 16-bit view, whose values the console would
    /// convert, is read as its integers; a descriptor picked at run time
    /// keeps the float path. Empty with the switch off.
    pub half_views: Vec<(u8, u32)>,
}

/// Root SRVs that are the host's own (not a title view): root descriptors in
/// the host's root signature, 2 dwords each, whatever `VICTORY_ROOT_SRV_DIRECT`.
pub fn host_owned_srv(slot: u8) -> bool {
    [
        SLOT_STRIDES,
        SLOT_RECORD_MAP,
        SLOT_MEMORY,
        SLOT_CBV_ROWS,
        SLOT_RECORDS,
        SLOT_ROOT_PARAMS,
    ]
    .contains(&slot)
        || (ROOT_SRV0..ROOT_SRV0 + 16).contains(&slot)
}

/// Root UAVs that are the host's own (see [`host_owned_srv`]).
pub fn host_owned_uav(slot: u8) -> bool {
    slot == SLOT_FAULTS || slot == SLOT_RECORD_VERIFY || slot == SLOT_RECORD_MARKS
}

/// The root dwords one root signature holds (D3D12's limit): the stages of a
/// pipeline share them.
pub const ROOT_SIGNATURE_DWORDS: u32 = 64;

/// The root dwords a graphics stage keeps to with `VICTORY_RECORD_ROOTS`
/// (half of [`ROOT_SIGNATURE_DWORDS`]: a vertex or mesh stage and a pixel
/// stage fit together whatever their pairing). Run 714: 165 pipelines of
/// such pairs had 65-79 dwords and were refused; without root views of
/// tables they had 32-41.
pub const STAGE_ROOT_DWORDS: u32 = ROOT_SIGNATURE_DWORDS / 2;

impl HostShader {
    /// The root dwords the host's root signature gives this stage
    /// (`victory_gpu::pipeline::host`, which checks this against the
    /// parameters it makes): the user data as root constants, each root CBV
    /// and each of the host's own root SRVs and UAVs a root descriptor of 2,
    /// and each of the title's a one-view table of 1 (`bounded`, the host's
    /// default) or a root descriptor of 2.
    pub fn root_dwords(&self, bounded: bool) -> u32 {
        let title = if bounded { 1 } else { 2 };
        let srvs: u32 = self
            .root_srvs
            .iter()
            .map(|&s| if host_owned_srv(s) { 2 } else { title })
            .sum();
        let uavs: u32 = self
            .root_uavs
            .iter()
            .map(|&s| if host_owned_uav(s) { 2 } else { title })
            .sum();
        self.user_data_dwords() + 2 * self.root_cbvs.len() as u32 + srvs + uavs
    }

    /// Size of the user-data buffer the shader declares, in dwords (a
    /// multiple of 4; 0 when it reads none). Root constants must cover it.
    pub fn user_data_dwords(&self) -> u32 {
        let n = self
            .user_data
            .iter()
            .map(|u| u.index + 1)
            .max()
            .unwrap_or(0);
        n.next_multiple_of(4)
    }
}

/// One dword of user data and the root parameter that fills it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UserData {
    /// Dword in the user-data buffer (the console's user-data index).
    pub index: u32,
    /// Root parameter index in the title's root signature.
    pub slot: u8,
    /// `Constants` or `Table` (see the module notes for the value).
    pub root: RootType,
    /// Dword within the parameter.
    pub dword: u32,
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod atomic_tests;

#[cfg(test)]
mod barycentric_tests;

#[cfg(test)]
mod signature_tests;
