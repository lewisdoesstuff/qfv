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

use crate::dxbc::{Container, FourCC};
use crate::native::{HwStage, NativeProgram, RootType};
use crate::{ShaderError, io, ir, resource, structure};

pub use bitcode::census;
#[cfg(test)]
pub(crate) use lower::TEST_KHR_DERIVATIVES;
pub use lower::{
    host_khr_derivatives, host_nvidia, set_host_khr_derivatives, set_host_max_wave, set_host_nvidia,
};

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

/// The loop limit without an override: `0` (uncapped; loops run until their
/// own exit condition, matching console execution).
pub const DEFAULT_LOOP_LIMIT: u32 = lower::LOOP_LIMIT;

#[cfg(test)]
thread_local! {
    /// Per-test override for [`loop_limit`] so unit tests can exercise a finite
    /// loop cap without changing global process state.
    pub(super) static TEST_LOOP_LIMIT: std::cell::Cell<Option<u32>> =
        const { std::cell::Cell::new(None) };
}

/// Optional iteration cap after which a translated loop is left, per lane and
/// per entry into the loop: [`DEFAULT_LOOP_LIMIT`] (`0`, uncapped).
///
/// Setting `VICTORY_SHADER_LOOP_LIMIT` (decimal or `0x` hex, `>= 1`) caps
/// loops at that exact count as a diagnostic/TDR aid; unset or `0` emits no
/// loop counter at all. The value is part of the translation, so the shader
/// cache keys on it (`translation_settings`).
pub fn loop_limit() -> u32 {
    #[cfg(test)]
    if let Some(n) = TEST_LOOP_LIMIT.with(|l| l.get()) {
        return n;
    }
    static LIMIT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        parse_loop_limit(std::env::var("VICTORY_SHADER_LOOP_LIMIT").ok().as_deref())
    })
}

/// Which of a translated program's group barriers wait for the whole
/// group (`GroupMemoryBarrierWithGroupSync`); the others keep their memory
/// fence and lose the wait. A wait that some thread of the group never
/// reaches is undefined on the host, and NVIDIA's wait is for every
/// thread: the group stands until Windows resets the card. (The console's
/// barrier is the wave's, whatever lanes are live, and a wave that ended
/// is not waited for.) `VICTORY_GROUP_SYNC`:
/// - unset or `2`: every barrier waits, as before.
/// - `1`: the title's `s_barrier` waits only in a block every lane runs,
///   in a program no lane can be cut out of at the iteration limit.
/// - `0`: no barrier waits, neither the title's nor the ones the
///   translation adds (wave64 programs in two host waves exchange through
///   them, so such programs compute wrong values). For one run that tells
///   whether a barrier is what stops the card: with it no run can stand in
///   a barrier.
///
/// Part of the translation: the shader cache keys on it (`victory-gpu`'s
/// does).
pub fn group_sync() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("VICTORY_GROUP_SYNC")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("0") => 0,
            Some("1") => 1,
            _ => 2,
        }
    })
}

/// `DB_SHADER_CONTROL.DEPTH_BEFORE_SHADER` of a console pixel program: the depth and stencil
/// tests (and the depth write) run before the program, as HLSL's `[earlydepthstencil]` asks.
pub(crate) const DEPTH_BEFORE_SHADER: u32 = 1 << 12;
/// `DB_SHADER_CONTROL`'s Z_EXPORT_ENABLE, STENCIL_TEST_VAL_EXPORT_ENABLE and
/// STENCIL_OP_VAL_EXPORT_ENABLE: the program writes depth or stencil.
const DEPTH_STENCIL_EXPORT: u32 = 0b111;
/// `DB_SHADER_CONTROL`'s KILL_ENABLE: the program may kill (discard) pixels.
pub(crate) const KILL_ENABLE: u32 = 1 << 6;
/// `DB_SHADER_CONTROL`'s MASK_EXPORT_ENABLE: the program writes its own coverage.
pub(crate) const MASK_EXPORT_ENABLE: u32 = 1 << 8;

#[cfg(test)]
thread_local! {
    /// [`early_depth`] for the tests of one thread.
    pub(crate) static EARLY_DEPTH_FOR_TESTS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// [`early_depth_coverage_late`] and [`early_depth_kill_late`] for the tests of one thread.
    pub(crate) static EARLY_DEPTH_GUARDS_FOR_TESTS: std::cell::Cell<Option<(bool, bool)>> = const { std::cell::Cell::new(None) };
}

/// Whether a pixel program whose console code tests depth and stencil before it runs
/// ([`DEPTH_BEFORE_SHADER`]) gets the host's early depth-stencil test too: DXIL shader flag
/// ForceEarlyDepthStencil, and on the direct SPIR-V route `OpExecutionMode EarlyFragmentTests`
/// (`emit_spirv/stages.rs`). Without it the host tests after the program wherever the program
/// writes to unordered views or discards, and its writes to unordered views land for pixels
/// the depth test then rejects. The title's transparent pass (glass) keeps its nearest depth
/// and motion with 64-bit atomics into a texture that a later full-screen draw writes into
/// the scene depth and motion vectors with the depth test off: glass behind a character's head
/// took the head's place there, and the passes that pick their effect by each pixel's distance
/// read those pixels at the glass's distance; in play, objects showed through characters'
/// heads and hair (vk Bug 2, video 1000001830.mp4).
/// Programs that write depth or stencil themselves keep the late test, and so, by default,
/// do those the two guards name ([`early_depth_coverage_late`], [`early_depth_kill_late`]).
/// From trustno1-coder/VIctory-NVIDIA 41b4a056 and this project's 96a082ae1 (the D3D12
/// tree's port, with the guards), ported to the vk tree. On by default; `VICTORY_EARLY_DEPTH=0`
/// gives every program the late test, as before. Read once: part of the translation
/// ([`translation_settings`]' ` early-depth=<rule>`, only when on).
pub fn early_depth() -> bool {
    #[cfg(test)]
    if let Some(on) = EARLY_DEPTH_FOR_TESTS.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EARLY_DEPTH").is_none_or(|v| v != "0"))
}

/// Whether a pixel program that writes its coverage (`DB_SHADER_CONTROL`'s
/// [`MASK_EXPORT_ENABLE`], or `SV_Coverage` in its outputs) keeps the late test under
/// [`early_depth`]. With the early test the host writes the depth of every covered sample
/// before the program runs, so the samples the program then drops from its coverage (alpha to
/// coverage as hair, foliage and fences use it) would keep a depth and lose their colour.
/// From trustno1-coder/VIctory-NVIDIA PR #2043 (NotADonky43, merge 1683d1699d), adapted there
/// from fxceless/victory-fork#907 (6f358fc6). On by default;
/// `VICTORY_EARLY_DEPTH_COVERAGE_LATE=0` gives these programs the early test too. Read once;
/// part of the translation ([`early_depth_rule`]).
pub fn early_depth_coverage_late() -> bool {
    #[cfg(test)]
    if let Some((coverage, _)) = EARLY_DEPTH_GUARDS_FOR_TESTS.with(std::cell::Cell::get) {
        return coverage;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_EARLY_DEPTH_COVERAGE_LATE").is_none_or(|v| v != "0")
    })
}

/// Whether a pixel program that may discard ([`KILL_ENABLE`]) and writes no unordered views
/// keeps the late test under [`early_depth`]. With the early test the host writes depth before
/// the program runs, so a pixel the program then discards keeps its depth and loses its
/// colour: the title fades models in with a dither as they come into view, and every model
/// the camera turned to showed black holes for about half a second. The console tests before
/// the program and writes after its kills; with no unordered views the late test differs from
/// that in speed only. Glass, which writes its depth and motion with atomics, keeps the early
/// test and with it the hair fix. From duckey-dev/VIctory-Duckey e762481474. On by default;
/// `VICTORY_EARLY_DEPTH_KILL_LATE=0` gives these programs the early test too. Read once; part
/// of the translation ([`early_depth_rule`]).
pub fn early_depth_kill_late() -> bool {
    #[cfg(test)]
    if let Some((_, kill)) = EARLY_DEPTH_GUARDS_FOR_TESTS.with(std::cell::Cell::get) {
        return kill;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EARLY_DEPTH_KILL_LATE").is_none_or(|v| v != "0"))
}

/// The switches [`early_depth_of`] decides by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EarlyDepthRule {
    /// [`early_depth`]
    pub on: bool,
    /// [`early_depth_coverage_late`]
    pub coverage_late: bool,
    /// [`early_depth_kill_late`]
    pub kill_late: bool,
}

impl EarlyDepthRule {
    /// The rule this run translates by.
    pub(crate) fn now() -> Self {
        Self {
            on: early_depth(),
            coverage_late: early_depth_coverage_late(),
            kill_late: early_depth_kill_late(),
        }
    }

    /// One bit a switch: 1 [`early_depth`], 2 [`early_depth_coverage_late`], 4
    /// [`early_depth_kill_late`]; 0 whenever [`early_depth`] is off (the guards then change
    /// nothing).
    pub(crate) fn bits(self) -> u8 {
        if !self.on {
            return 0;
        }
        1 | (u8::from(self.coverage_late) << 1) | (u8::from(self.kill_late) << 2)
    }
}

/// The early depth rule this run translates by ([`EarlyDepthRule::bits`]): 7 by default, 0
/// with `VICTORY_EARLY_DEPTH=0`. [`translation_settings`] keys on it.
pub fn early_depth_rule() -> u8 {
    EarlyDepthRule::now().bits()
}

/// What a pixel program gets of its console code's early depth test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EarlyDepth {
    /// The console code tests after the program (or it is no pixel program).
    NotAsked,
    /// The host's early test ([`early_depth`] on).
    Given,
    /// The late test: [`early_depth`] is off.
    Off,
    /// The late test: the program writes depth or stencil, which the early test would not take.
    Exports,
    /// The late test: the program writes its coverage ([`early_depth_coverage_late`]).
    Coverage,
    /// The late test: the program may discard and writes no unordered views
    /// ([`early_depth_kill_late`]).
    Discards,
}

/// [`EarlyDepth`] of a pixel program with `db_shader_control` and these outputs, which writes
/// to unordered views or not (`writes_uavs`, `lower::writes_uavs`), under `rule`. Pure, for
/// testing.
pub(crate) fn early_depth_of(
    db_shader_control: u32,
    outputs: &[container::SigElement],
    writes_uavs: bool,
    rule: EarlyDepthRule,
) -> EarlyDepth {
    if db_shader_control & DEPTH_BEFORE_SHADER == 0 {
        EarlyDepth::NotAsked
    } else if db_shader_control & DEPTH_STENCIL_EXPORT != 0
        // (SV_Depth, SV_DepthGreaterEqual, SV_DepthLessEqual, SV_StencilRef)
        || outputs.iter().any(|o| (17..=20).contains(&o.kind))
    {
        EarlyDepth::Exports
    } else if !rule.on {
        EarlyDepth::Off
    } else if rule.coverage_late
        // (SV_Coverage)
        && (db_shader_control & MASK_EXPORT_ENABLE != 0 || outputs.iter().any(|o| o.kind == 14))
    {
        EarlyDepth::Coverage
    } else if rule.kill_late && db_shader_control & KILL_ENABLE != 0 && !writes_uavs {
        EarlyDepth::Discards
    } else {
        EarlyDepth::Given
    }
}

/// [`early_depth_counts`] (index 0) and [`early_depth_counts_spirv`] (index 1).
static EARLY_DEPTH_COUNTS: [[std::sync::atomic::AtomicU64; 5]; 2] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 5] }; 2];

/// Pixel programs translated to DXIL since the start whose console code tests depth before
/// them ([`early_depth`]): given the host's early test, left with the late one because the
/// switch is off, because they write depth or stencil, because they write their coverage
/// ([`early_depth_coverage_late`]), because they may discard and write no unordered views
/// ([`early_depth_kill_late`]). (Translations served from the shader cache are not counted.)
pub fn early_depth_counts() -> [u64; 5] {
    EARLY_DEPTH_COUNTS[0]
        .each_ref()
        .map(|n| n.load(std::sync::atomic::Ordering::Relaxed))
}

/// [`early_depth_counts`] of the translations for the direct SPIR-V emitter
/// (`emit_spirv::translate_spirv`, the vk route): `given` is the modules declaring
/// `EarlyFragmentTests`. (Those served from the SPIR-V cache are not counted.)
pub fn early_depth_counts_spirv() -> [u64; 5] {
    EARLY_DEPTH_COUNTS[1]
        .each_ref()
        .map(|n| n.load(std::sync::atomic::Ordering::Relaxed))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`hw_rt`], for its thread only.
    pub(crate) static TEST_HW_RT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Hardware ray tracing (off by default): the console's traversal loops of
/// the title's ray-tracing compute programs (`image_bvh64_intersect_ray`,
/// `image_bvh_intersect_ray` pairs) are lifted to DXR 1.1 `RayQuery` where
/// every value they leave behind is accounted for (`lower/rayquery.rs`); a
/// loop that is not keeps the software traversal (`intersect.rs`), which then
/// always misses ([`lower::intersect::bvh_miss`]: the title's builder is
/// replaced, so the console structures are never written).
///
/// On with `VICTORY_HW_RT=1` (sandbar hwrt-direct's switch, the D3D12 host
/// there) or with `VICTORY_VK_HW_RT=1` and `VICTORY_BACKEND=vk` (what
/// `victory-gpu`'s `vkrt::requested` reads, less the build's `vk` feature).
/// Read once. Part of the translation: [`translation_settings`] keys on it,
/// only when on (the keys and the DXIL of every program are unchanged off).
/// (Ported from sandbar hwrt-direct 1f07fbe34; Leslie-d-a/VIctory-NVIDIA-HWRT
/// 570a7f7c/61e389e0; original by dakisback2 85b0b11b, ecc49d5b and 72f8316a.)
pub fn hw_rt() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_HW_RT.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let one = |name| std::env::var_os(name).is_some_and(|v| v == "1");
        one("VICTORY_HW_RT")
            || (one("VICTORY_VK_HW_RT") && std::env::var("VICTORY_BACKEND").as_deref() == Ok("vk"))
    })
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`hw_rt_lift`], for its thread only.
    pub(crate) static TEST_HW_RT_LIFT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_HW_RT_LIFT=0` (diagnostic, sandbar 7bbd5e56b; unset or any other
/// value: the loops are lifted): with [`hw_rt`], no traversal loop is lifted
/// to `RayQuery`, so every ray takes the software walk's forced miss, while
/// the host keeps everything else of the hardware path (the HLE builder,
/// the structure builds, the instances' remap). It tells a device loss in the
/// structure building from one in the lifted traversal. The loops are still
/// found and counted (`lifted 0 of N`, reason `VICTORY_HW_RT_LIFT=0`). Part of
/// the translation when [`hw_rt`] is on.
pub fn hw_rt_lift() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_HW_RT_LIFT.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_HW_RT_LIFT").is_some_and(|v| v == "0"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`rq_miss_guard`], for its thread only.
    pub(crate) static TEST_RQ_MISS_GUARD: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Wave 25A (`VICTORY_SHADER_RQ_MISS_GUARD`, on unless `=0`): a lifted ray query
/// (`rayquery/emit_query.rs`) reads its committed hit's `T`, barycentrics, front face and
/// attributes only where `CommittedStatus` says a triangle was committed, and gives a
/// miss the value the console's software loop leaves (the ray's `TMax`, the loop's
/// initial value, or 0 for an attribute). `SPV_KHR_ray_query` leaves a committed
/// getter with nothing committed undefined: on Blackwell it returned NaNs (white
/// speckles and a spreading black cloud in the temporal GI, a green blotch, strobing
/// light in `prologue`'s dark hallway). `=0` emits the program as before, byte for
/// byte. Part of the translation: in [`TRANSLATION_SWITCHES`], and with [`hw_rt`]
/// lifting, [`translation_settings`] names it when on (so a cache made before keeps
/// none of the unguarded programs).
pub fn rq_miss_guard() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_RQ_MISS_GUARD.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_SHADER_RQ_MISS_GUARD").is_some_and(|v| v == "0"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`hw_rt_min_t`], for its thread only.
    pub(crate) static TEST_HW_RT_MIN_T: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_HWRT_MIN_T=1` (off by default; unset or any other value: off): a lifted
/// ray query's running minimum of hit distances (`rayquery/live_outs.rs`'s
/// `accumulator_is_min_t`) is kept only below the committed hit's `T` (the ray's
/// `TMax` on a miss), as the console's nearest-first, pruned walk leaves it; else it
/// is the loop's initial value. With [`rq_miss_guard`] the committed `T` it compares
/// with is read only on a hit. Ported from local 03cdd3b1c (Darner 33ceb0a, Darner
/// #214: interior flicker with hardware RT). Part of the translation: with [`hw_rt`]
/// lifting, [`translation_settings`] names it only when on (`hw-rt-min-t=1`), so the
/// key is unchanged unset or `=0` (not in [`TRANSLATION_SWITCHES`], which would key
/// `=0` too).
pub fn hw_rt_min_t() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_HW_RT_MIN_T.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_HWRT_MIN_T").is_ok_and(|v| v.trim() == "1"))
}

/// What became of a compute program's ray queries with [`hw_rt`]
/// ([`ray_queries`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RayQueries {
    /// Root `RaytracingAccelerationStructure` SRVs of the lifted queries:
    /// `(tlas_root_slot, table_root_slot, table_dword)`, `tlas_root_slot` in
    /// [`SLOT_TLAS_BASE`]`..=`[`SLOT_TLAS_MAX`] (also in the program's
    /// `HostShader::root_srvs`). The host binds there the host structure of
    /// the console structure whose address is in the descriptor at dword
    /// `table_dword` of the table of root parameter `table_root_slot`.
    pub tlas_srvs: Vec<(u8, u8, u32)>,
    /// Traversal loops found: per-lane (`image_bvh64_intersect_ray`), and
    /// wave-shared pairs (`image_bvh_intersect_ray`).
    pub found: [u16; 2],
    /// Of those, lifted to `RayQuery` (the others keep the software walk).
    pub lifted: [u16; 2],
    /// Why the first loop not lifted was not (short).
    pub why: Option<String>,
}

impl RayQueries {
    /// Traversal loops found.
    pub fn found(&self) -> u32 {
        u32::from(self.found[0]) + u32::from(self.found[1])
    }

    /// Of those, lifted.
    pub fn lifted(&self) -> u32 {
        u32::from(self.lifted[0]) + u32::from(self.lifted[1])
    }
}

thread_local! {
    /// The ray queries of the program [`emit`] lowered last on this thread
    /// (with [`hw_rt`]), for [`translate`] to record.
    static LAST_RAY_QUERIES: std::cell::RefCell<RayQueries> =
        const { std::cell::RefCell::new(RayQueries { tlas_srvs: Vec::new(), found: [0; 2], lifted: [0; 2], why: None }) };
}

/// The ray queries of each console container [`translate`] translated with
/// [`hw_rt`] in this process, by the container's MD5.
fn ray_query_book() -> &'static std::sync::Mutex<std::collections::HashMap<[u8; 16], RayQueries>> {
    static BOOK: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<[u8; 16], RayQueries>>,
    > = std::sync::OnceLock::new();
    BOOK.get_or_init(Default::default)
}

/// The ray queries of the compute program of console `container` with
/// [`hw_rt`] (empty with it off, and for programs without traversal loops):
/// which root SRV [`SLOT_TLAS_BASE`]`..` holds which console structure
/// ([`RayQueries::tlas_srvs`]), and how many loops were lifted.
///
/// Kept beside [`HostShader`], not in it: a field there would change the
/// struct the shader cache (`victory-shader-abi`) and `victory-gpu` build.
/// Every [`translate`] (and so `emit_spirv::translate_spirv`) records them; a
/// container not translated in this process (a shader-cache hit) is
/// translated once here to learn them. The answer is the same for the same
/// container and switches; ask once per pipeline, not per dispatch.
pub fn ray_queries(container: &[u8]) -> RayQueries {
    if !hw_rt() {
        return RayQueries::default();
    }
    let key = container::hash(container);
    let book = ray_query_book();
    if let Some(q) = book.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return q.clone();
    }
    match translate(container) {
        Ok(_) => book
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .cloned()
            .unwrap_or_default(),
        Err(_) => RayQueries::default(),
    }
}

/// The names of the `VICTORY_*` switches [`translation_settings`] keys on
/// (for `victory warm`'s stamp, which compares a run's environment with the
/// warm's without a backend; the host's wave size and view limits, set by
/// the backend, are not among them).
pub fn translation_switches() -> &'static [&'static str] {
    TRANSLATION_SWITCHES
}

/// The `VICTORY_*` switches, read while translating, that change what is
/// emitted (beyond the loop limit and [`group_sync`], whose values
/// [`translation_settings`] lists itself).
const TRANSLATION_SWITCHES: &[&str] = &[
    "VICTORY_F16_NEAREST",
    "VICTORY_WAVE_OWN_BITS",
    "VICTORY_WAVE_LOCAL",
    "VICTORY_WAVE_WIDE",
    "VICTORY_WAVE_DEEP_SKIPS",
    "VICTORY_WAVE_SELECTIVE_SKIPS",
    "VICTORY_WAVE_PAIRS",
    // Wave 10C (`lower/exchange.rs`, `bitcode/barriers.rs`): on unless `=0`.
    "VICTORY_WAVE_EXCHANGE_OPT",
    "VICTORY_SHADER_OPT",
    "VICTORY_MESH_OUTPUT_STRICT",
    "VICTORY_STRICT_JOINS",
    // Also keyed by value through `shader_opt()` in the settings below.
    "VICTORY_SHADER_OPT",
    "VICTORY_DXCOMPILER",
    "VICTORY_WATERFALL_VALUES",
    "VICTORY_MUL_LEGACY",
    // From the fork's a803c87 merge (other forks' branches).
    "VICTORY_FIRST_HALF",
    "VICTORY_FIRSTLANE_OWN",
    // Wide UAV stores as dword stores (`lower/split.rs`).
    "VICTORY_SPLIT_WIDE_STORES",
    "VICTORY_INDIRECT_SPLIT",
    // Quad reads in pixel shaders (`quad_helpers.rs`).
    "VICTORY_QUAD_HELPERS",
    // quadlod29's two changes, each with its own switch.
    "VICTORY_DPP8_QUAD",
    "VICTORY_CUBE_LOD_FIX",
    // The translator-review items (`review.rs`).
    "VICTORY_GUARD_FAULTS",
    "VICTORY_PRUNE_ROOTS",
    "VICTORY_WIDE_SCALAR_LOADS",
    "VICTORY_MESH_COUNTS",
    // Upstream #3325, #3333, #3349, #3351, #3364 (`lower/dpp_rev.rs`, on unless `=0`).
    "VICTORY_DPP_REV_SRC1",
    "VICTORY_HALF_STRADDLE",
    "VICTORY_SMEM_ALIGN",
    "VICTORY_CODE_RECORDS",
    "VICTORY_OPSEL_VOP3",
    // Upstream #3398 (`intersect.rs`): every ray-node test misses.
    "VICTORY_BVH_MISS",
    // Renderer port 5: tables' constant buffers read as raw bytes (`lower/raw_cbv.rs`).
    "VICTORY_PORT_CBV",
    // Structural review item 2b-1 (`lower/slot_view.rs`): heap-picked views by host index.
    "VICTORY_SLOT_VIEW",
    // Diagnostic: the table read kept, its value unused (`lower/slot_view.rs`).
    "VICTORY_SLOT_VIEW_KEEP",
    "VICTORY_SLOT_VIEW_VERIFY",
    "VICTORY_SLOT_VIEW_NONUNIFORM",
    // Clean-slate review C2 (`lower/record_index.rs`): heap-picked views by their record's index.
    "VICTORY_RECORD_INDEX",
    // R2 option (d) D1 (`lower/record_views.rs`): views by their record, through the record map.
    "VICTORY_RECORD_VIEWS",
    // Review3 step 4 (`lower/record_views.rs`, `lower/raw_cbv.rs`): slices A, K and P's shaders.
    "VICTORY_RECORD_ROOTS",
    "VICTORY_RECORD_ROOTS_ONLY",
    "VICTORY_RECORD_VIEWS_VERIFY",
    "VICTORY_RECORD_BUFFERS",
    "VICTORY_RECORD_BUFFERS_VERIFY",
    "VICTORY_RECORD_BUFFERS_VERIFY_WRITES",
    // Guard selects a later guard makes needless (`bitcode/guards.rs`).
    "VICTORY_GUARD_TRIM",
    // Upstream #1477 and #1337 (`sampler.rs`), off unless `=1`.
    "VICTORY_SAMPLER_CMP_SLOTS",
    "VICTORY_ANISO_POINT_MIP",
    // Vice-Tay 3c83a339 (`lower/dpp_rev.rs`), off unless `=1`.
    "VICTORY_SMINMAX_SCC",
    // Implicit sample levels in compute from thread quads (`lower/memory_ops.rs`), off unless `=1`.
    "VICTORY_COMPUTE_QUAD_LOD",
    // The water light's tile lists, a slot a lane (`water_tile_slots.rs`; on unless `=0`).
    // It was read without being in the key (found 11-30).
    "VICTORY_WATER_TILE_SLOTS",
    // Shorter float forms (`lower/settings.rs` `host_float`).
    "VICTORY_HOST_FLOAT",
    // fxceless 58de9bf4 (#927, upstream #3124; `halves.rs`).
    "VICTORY_HALVES_AS_BITS",
    // T3.1 (`lower/bindless.rs`): views through the vk host's view table; its check mode.
    "VICTORY_VK_BINDLESS_VIEWS",
    "VICTORY_VK_BINDLESS_VERIFY",
    // T3.4 (all off unless `=1`): P1 waterfall loops half-local (`lower/waterfall.rs`), P2
    // native f16 and P3 clamped bounded root views on the direct SPIR-V path
    // (`emit_spirv/options.rs`). The overrides file (P4) is keyed by its content hash below.
    "VICTORY_WAVE_WATERFALL_LOCAL",
    "VICTORY_SHADER_F16_NATIVE",
    "VICTORY_VK_ROBUST_NARROW",
    // Wave 19C (`w19c`): default on; `=0` translates as before.
    "VICTORY_SHADER_W19C_OPT",
    // Wave 25A (`rayquery/emit_query.rs`): committed ray-query getters only on a hit; on
    // unless `=0` (also keyed by `rq-miss-guard=1` below when lifting).
    "VICTORY_SHADER_RQ_MISS_GUARD",
    // Wave H19 (all on unless `=0`/`off`): empty join edges left out before structurizing
    // (`emit_spirv/options.rs` `skip_edges`, also ` skip-edges=1` in `options_key`); root CBV
    // rows `Aligned 16` and heap CBV rows as one `uvec4` (`victory_vk::desc::cbv_vec4`, read by
    // the host into `SpirvLayout`, keyed by `RootLayout::key_bytes`; named here so the warm
    // stamp sees them).
    "VICTORY_SHADER_SKIP_EDGES",
    "VICTORY_VK_ROOT_CBV_A16",
    "VICTORY_VK_HEAP_CBV_VEC4",
];

/// For a cube sample with gradients: whether its level is log2 of the
/// gradient's length in texels (else 1/ln 2 times that, as before
/// quadlod29), and whether it keeps `_cl`'s minimum (else none, as before).
/// Both unless `VICTORY_CUBE_LOD_FIX` says otherwise: `0` neither, `log2`
/// the level alone, `clamp` the minimum alone.
pub(crate) fn cube_lod_fix() -> (bool, bool) {
    static PARTS: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    *PARTS.get_or_init(|| match std::env::var("VICTORY_CUBE_LOD_FIX").as_deref() {
        Ok("0") => (false, false),
        Ok("log2") => (true, false),
        Ok("clamp") => (false, true),
        _ => (true, true),
    })
}

/// What, besides the translator itself ([`crate::TRANSLATOR_FINGERPRINT`]),
/// decides what [`translate`] emits in this process, as text: the loop
/// limit, the group barrier mode, the host's widest wave and view-heap cap
/// (set by the GPU side once it knows the host), and the switches of
/// [`TRANSLATION_SWITCHES`] that are set. A cache of translations keys on
/// it with the fingerprint. Cheap enough to ask per translation: the two
/// host values can be set after the first one.
/// Whether `VICTORY_SLOT_VIEW=1`: views the code picks from the view heap are
/// read at the host index the host's table holds for their title slot
/// (`lower/slot_view.rs`). The host reads it too, to keep that table.
pub fn slot_view_on() -> bool {
    lower::slot_view::on()
}

/// Whether `VICTORY_RECORD_INDEX=1`: views the code picks from the view heap
/// are found by the host index their record carries (`lower/record_index.rs`).
/// The host reads it too, to write records' indices and keep their copy.
pub fn record_index_on() -> bool {
    lower::record_index::on()
}

/// Whether `VICTORY_VK_BINDLESS_VIEWS=1` (T3.1, `lower/bindless.rs`): views read through a
/// table or picked from the heap are found by their record through the vk host's view table
/// (or, with [`bindless_verify_on`], only checked against it). The host reads it too: it keeps
/// the view table, binds root SRV [`SLOT_RECORDS`] to the card copy of the heap's records, and
/// (unless verifying) skips the records [`vt_record`] names in its heap sync.
pub fn bindless_views_on() -> bool {
    lower::bindless::views()
}

/// Whether `VICTORY_VK_BINDLESS_VERIFY=1` (with [`bindless_views_on`]): shaders read views at
/// their slots (the picture and the heap sync as without the switch) and count, in root UAV
/// [`SLOT_RECORD_VERIFY`] from dword [`BINDLESS_VERIFY_AT`], what the view table would have
/// given ([`BindlessVerify`]).
pub fn bindless_verify_on() -> bool {
    lower::bindless::verify()
}

/// Whether `VICTORY_RECORD_ROOTS=1` (with `VICTORY_SLOT_VIEW=1`): review3 step 4's shaders
/// (`lower/record_views.rs`'s `roots`). The host reads it too: its root views, the
/// generation table, the per-draw parameters.
pub fn record_roots_on() -> bool {
    lower::record_views::roots()
}

/// Whether `VICTORY_RECORD_BUFFERS=1` (with `VICTORY_RECORD_ROOTS=1`; stage 2a,
/// cpath/stage2a-design.md): a table's buffers read untyped (slice P's) are read
/// by their record on the card, through windows of title memory picked by the
/// address the record holds, not through root SRVs the host binds per draw
/// (`lower/raw_cbv.rs`'s `record_buffer`). The host reads it too: it writes the
/// records' inline address, size and stride, and the windows.
pub fn record_buffers_on() -> bool {
    lower::raw_cbv::record_buffers()
}

/// `VICTORY_RECORD_BUFFERS_VERIFY=1` (with [`record_buffers_on`]): reads
/// through windows are compared with the views' own slots on the card
/// (`RECORD_BUFFERS_VERIFY_AT`); the host makes every slot.
pub fn record_buffers_verify_on() -> bool {
    lower::raw_cbv::record_buffers_verify()
}

/// [`translate`] with `VICTORY_RECORD_BUFFERS` left out of this program
/// alone (`VICTORY_RECORD_BUFFERS_SKIP`: the host keys its cache entry
/// apart): its table buffers are read as without the switch.
pub fn translate_without_record_buffers(container: &[u8]) -> Result<HostShader, ShaderError> {
    lower::raw_cbv::without_record_buffers(|| translate(container))
}

/// Whether `VICTORY_RECORD_VIEWS=1` (with `VICTORY_SLOT_VIEW=1`): views read through a table
/// or picked from the heap are found by their record's key in the record map
/// (`lower/record_views.rs`). The host reads it too, to keep the map.
pub fn record_views_on() -> bool {
    lower::record_views::on()
}

/// Whether `VICTORY_RECORD_VIEWS_VERIFY=1`: with [`record_views_on`], shaders use SLOT_VIEW's
/// index and count what the record map would have given (`SLOT_RECORD_VERIFY`).
pub fn record_views_verify() -> bool {
    lower::record_views::verify()
}

pub fn translation_settings() -> String {
    static SWITCHES: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let switches = SWITCHES.get_or_init(|| {
        TRANSLATION_SWITCHES
            .iter()
            .filter_map(|name| {
                std::env::var_os(name).map(|v| format!(" {name}={}", v.to_string_lossy()))
            })
            .collect()
    });
    format!(
        "loop-limit={} group-sync={} host-wave={} host-nvidia={} view-limit={} shader-opt={} opt={}{switches}",
        loop_limit(),
        group_sync(),
        lower::host_max_wave(),
        u8::from(lower::host_nvidia()),
        shader::view_heap_limit(),
        shader_opt(),
        opt_key()
    ) + &match w19c::opt() {
        // Wave 19C: on by default, so unset keys apart from before too; `=0` adds
        // nothing here (only its `TRANSLATION_SWITCHES` entry).
        0 => String::new(),
        bits => format!(" w19c-opt={bits}"),
    } + &match shader::memory_view_limit() {
        // vk's memory path (vk-lead 12-03): only when set, so the D3D12
        // host's keys are unchanged.
        0 => String::new(),
        m => format!(" memory-limit={m}"),
    } + &match early_depth_rule() {
        // vk Bug 2: on by default, so unset keys apart from before; `VICTORY_EARLY_DEPTH=0`
        // adds nothing (the translation as before, byte for byte, whatever the guards).
        0 => String::new(),
        rule => format!(" early-depth={rule}"),
    } + match (hw_rt(), hw_rt_lift()) {
        // Hardware ray tracing: only when on, so every other key is unchanged.
        (false, _) => "",
        // Wave 25A: the guarded lifting keys apart from the unguarded one (on by
        // default, so a warm cache's `hw-rt=1` programs are not served).
        (true, true) if rq_miss_guard() => " hw-rt=1 rq-miss-guard=1",
        (true, true) => " hw-rt=1",
        (true, false) => " hw-rt=1 hw-rt-lift=0",
    } + if hw_rt() && hw_rt_lift() && hw_rt_min_t() {
        // `VICTORY_HWRT_MIN_T=1`: only when on and lifting, so every other key is
        // unchanged (unset and `=0` alike).
        " hw-rt-min-t=1"
    } else {
        ""
    } + &overrides::settings_key()
        // On by default, so unset keys apart from before; `=0` adds nothing.
        + lower::class_slice::settings_key()
        + bitcode::legacy::settings_key()
        + lower::turns::settings_key()
        // Wave 13B: only when on (unset and `=0` keep every key), so not in
        // `TRANSLATION_SWITCHES`, which would key `=0` too.
        + lower::nan_scrub::settings_key()
        // AMD (12-16): only on a non-NVIDIA host, so NVIDIA's keys are unchanged.
        + if lower::host_khr_derivatives() {
            " derivs=khr"
        } else {
            ""
        }
}

/// The clean-up passes that run over a translated program before it is
/// written (`bitcode::opt`): a set of that module's pass bits. Every pass
/// is exact, so the switch is for telling a translator fault from a
/// clean-up fault, and for measuring what the clean-up is worth.
/// `VICTORY_SHADER_OPT`:
/// - unset: every pass.
/// - `0`: none (the module as the lowering made it).
/// - a number (decimal or `0x` hex): those passes; 1 dead code, 2 constants
///   and identities, 4 one instruction for one value, 8 what a branch taken
///   says about its condition, 16 one read for one place within a block,
///   32 a first-lane read of two host waves without the round that asks
///   which half has a lane (where every lane has one).
///
/// Part of the translation: the shader cache keys on it (`victory-gpu`'s
/// does).
pub fn shader_opt() -> u32 {
    static PASSES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *PASSES.get_or_init(|| parse_shader_opt(std::env::var("VICTORY_SHADER_OPT").ok().as_deref()))
}

/// `VICTORY_SHADER_OPT`'s value; every pass when it is unset or
/// unreadable. Pure, for testing.
fn parse_shader_opt(value: Option<&str>) -> u32 {
    let parsed = value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        });
    parsed.map_or(bitcode::opt::ALL, |n| n & bitcode::opt::ALL)
}

/// Wave 19C/21A (`VICTORY_SHADER_W19C_OPT`): clean-ups of the vk path, each a bit.
/// - unset: [`w19c::DEFAULT`] (`HOST | WATERFALL`; `HOST` applies only where the device honours
///   `SignedZeroInfNanPreserve 32`, verified spotless in runs 2091/2092 at 24.7 ms GPU queued);
/// - `0`: none (the translation as before, byte for byte);
/// - a number (decimal or `0x` hex): those bits, for A/B.
///
/// It is in [`TRANSLATION_SWITCHES`] and the direct emitter's `options_key`.
pub mod w19c {
    /// The vk backend tells the translator the card's vendor
    /// (`set_host_nvidia`, `victory-gpu/src/backend.rs`), as the D3D12 host
    /// always has: on NVIDIA, [`super::lower`]'s `host_float` default forms
    /// (bare FMax/FMin) then apply to vk too. Wave 21A gated this bit on
    /// device support for `SignedZeroInfNanPreserve 32` (and declares
    /// `DenormFlushToZero 32` where supported, `emit_spirv::options::module_float_controls`),
    /// fixing run 2084's black lighting (verified spotless in runs 2091 and 2092,
    /// cutting warm GPU queued time to 24.7 ms).
    pub const HOST: u32 = 1;
    /// `bitcode::opt`: a waterfall self-loop whose work does not change
    /// between its passes runs once ([`super::bitcode::opt`]).
    pub const WATERFALL: u32 = 2;
    /// Every bit.
    pub const ALL: u32 = HOST | WATERFALL;
    /// With the switch unset: both HOST (gated on SZINP 32) and WATERFALL.
    pub const DEFAULT: u32 = ALL;

    #[cfg(test)]
    thread_local! {
        /// Tests: these bits, whatever the switch says.
        pub(crate) static TEST: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
    }

    /// The bits `VICTORY_SHADER_W19C_OPT` turns on.
    pub fn opt() -> u32 {
        #[cfg(test)]
        if let Some(bits) = TEST.get() {
            return bits;
        }
        static BITS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *BITS.get_or_init(|| parse(std::env::var("VICTORY_SHADER_W19C_OPT").ok().as_deref()))
    }

    /// The switch's value; [`DEFAULT`] when it is unset or unreadable. Pure, for testing.
    pub(crate) fn parse(value: Option<&str>) -> u32 {
        value
            .map(str::trim)
            .and_then(|v| match v.strip_prefix("0x") {
                Some(hex) => u32::from_str_radix(hex, 16).ok(),
                None => v.parse().ok(),
            })
            .map_or(DEFAULT, |n| n & ALL)
    }
}

/// `VICTORY_SHADER_LOOP_LIMIT`'s value; `0` (uncapped) when it is unset,
/// unreadable or `0`. Pure, for testing.
fn parse_loop_limit(value: Option<&str>) -> u32 {
    let parsed = value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        });
    match parsed {
        Some(n) if n > 0 => n,
        _ => lower::LOOP_LIMIT,
    }
}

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

/// Translates the vertex, geometry, pixel, compute or mesh program of a
/// console shader container.
///
/// A program refused because the first half of an interpolation is read as
/// data is translated once more with first halves evaluated as the pair
/// they start (`lower::with_first_half_pairs`), and only such a program:
/// with that on for every program, 8,551 pixel programs of the title that
/// already translated came out changed (an extra evaluation in each), for
/// the sake of 9 that did not translate.
pub fn translate(container: &[u8]) -> Result<HostShader, ShaderError> {
    let _span = crate::phase::enter(crate::phase::Phase::Parse);
    if spirv_host() {
        kept::forget();
    }
    // T3.4 P4: the program's own overrides, if the file names it.
    let out = overrides::with_program(container, || translate_here(container));
    if spirv_host() {
        match out {
            Ok(_) => kept::finish(container),
            Err(_) => kept::forget(),
        }
    }
    out
}

static SPIRV_HOST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The host makes its programs from SPIR-V (`emit_spirv`), never from the
/// DXIL [`translate`] gives: that names the program in caches and carries its
/// signatures, nothing more. DXC's passes and its validator are then left out
/// ([`opt_key`] says so in the key), and the module lowered is kept for
/// [`crate::emit_spirv::translate_spirv`] ([`kept`]). Set before the first
/// translation.
pub fn set_spirv_host(on: bool) {
    SPIRV_HOST.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// See [`set_spirv_host`].
pub fn spirv_host() -> bool {
    SPIRV_HOST.load(std::sync::atomic::Ordering::Relaxed)
}

fn translate_here(container: &[u8]) -> Result<HostShader, ShaderError> {
    if !hw_rt() {
        return translate_budgeted(container);
    }
    // With hardware ray tracing: what became of the program's ray queries,
    // for [`ray_queries`] (the last program lowered is the one returned).
    LAST_RAY_QUERIES.take();
    let out = translate_budgeted(container);
    let rq = LAST_RAY_QUERIES.take();
    if out.is_ok() {
        ray_query_book()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(container::hash(container), rq);
    }
    out
}

fn translate_budgeted(container: &[u8]) -> Result<HostShader, ShaderError> {
    within_root_budget(translate_unbudgeted(container)?, || {
        translate_unbudgeted(container)
    })
}

/// `VICTORY_RECORD_ROOTS`: a translation whose root dwords pass its stage's
/// budget ([`STAGE_ROOT_DWORDS`] for a graphics stage, all of
/// [`ROOT_SIGNATURE_DWORDS`] for compute) is made again with fewer root views
/// of tables: P's last first, then K's (`lower::raw_cbv::with_view_limits`;
/// a view left out is read from its table as without the switch). The same
/// program always comes out the same.
fn within_root_budget(
    mut sh: HostShader,
    again: impl Fn() -> Result<HostShader, ShaderError>,
) -> Result<HostShader, ShaderError> {
    if !record_roots_on() {
        return Ok(sh);
    }
    let budget = if sh.stage == HwStage::Cs {
        ROOT_SIGNATURE_DWORDS
    } else {
        STAGE_ROOT_DWORDS
    };
    let places = |slots: &[u8], first: u8| -> Vec<u32> {
        let mut v: Vec<u32> = slots
            .iter()
            .filter(|&&s| (first..first + 16).contains(&s))
            .map(|&s| u32::from(s - first))
            .collect();
        v.sort_unstable();
        v
    };
    while sh.root_dwords(true) > budget {
        let mut k = places(&sh.root_cbvs, ROOT_CBV0);
        let mut p = places(&sh.root_srvs, ROOT_SRV0);
        if k.is_empty() && p.is_empty() {
            break;
        }
        // Each view left out saves its 2 dwords (the last one the
        // parameters' 2 too; a constant buffer back in its table may need
        // the rows' 2, which the next turn sees).
        let over = sh.root_dwords(true) - budget;
        for _ in 0..over.div_ceil(2) {
            if p.pop().is_none() {
                k.pop();
            }
        }
        let limit = |v: &[u32]| v.last().map_or(0, |&last| last + 1);
        sh = lower::raw_cbv::with_view_limits((limit(&k), limit(&p)), &again)?;
    }
    Ok(sh)
}

fn translate_unbudgeted(container: &[u8]) -> Result<HostShader, ShaderError> {
    match translate_plain(container) {
        Err(ShaderError::Unsupported { what, .. }) if what == lower::FIRST_HALF => {
            lower::with_first_half_pairs(|| translate_plain(container))
        }
        other => other,
    }
}

/// Brings a console program into the form this host translates, where one differs from the
/// program as the title has it: on a host of 32-lane waves the water light's tile lists take
/// a slot a lane ([`water_tile_slots`]). [`translate`] does this itself; a caller that parses
/// the container and calls [`emit`] calls this first. Returns whether the program changed.
pub fn host_form(c: &Container, native: &mut NativeProgram) -> bool {
    lower::host_max_wave() == 32
        && c.digest == water_tile_slots::CONTAINER
        && water_tile_slots::on()
        && water_tile_slots::rewrite(native)
}

fn translate_plain(container: &[u8]) -> Result<HostShader, ShaderError> {
    let c = Container::parse(container)?;
    let dxil = c
        .part(FourCC::DXIL)
        .ok_or(ShaderError::Malformed("no DXIL part"))?;
    // A vertex shader compiled for a geometry shader's pipelines is an
    // export program; where its container has the plain vertex program
    // too, that one feeds the host's geometry stage just as well.
    let mut programs = crate::native_programs(dxil.data)?;
    let mut native = programs
        .iter()
        .position(translated_first)
        .or_else(|| programs.iter().position(|p| p.stage == HwStage::Es))
        .map(|i| programs.swap_remove(i))
        .ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "a container without a vertex, geometry, pixel, compute or mesh program",
        })?;
    // The water light's tile lists on a host of 32-lane waves: a slot a lane
    // ([`water_tile_slots`]), so no tile is lost between the two host waves of a group.
    host_form(&c, &mut native);
    let p = crate::spill::build(&native)?;
    // Structurisation first: tracing per-lane descriptors needs it (its
    // failure is reported after the earlier stages').
    let st = structure::structure(&p);
    let res = resource::track(&p, &native.layout, native.stage, st.as_ref().ok())?;
    let io = io::raise(&p, &native)?;
    let st = st?;
    emit(&c, &native, &p, &st, &io, &res)
}

/// The programs [`translate`] takes before an export program.
pub fn translated_first(p: &NativeProgram) -> bool {
    matches!(
        p.stage,
        HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms | HwStage::Gs
    )
}

/// The optimiser's passes (`dxopt` options), when there are any.
///
/// The translator writes one module per program straight from the console
/// code: every register a value, every access its own handle, its own
/// bounds and its own constant-buffer row. LLVM's passes (DXC's, in
/// `dxcompiler.dll`) fold that before the driver sees it; the driver's
/// compile time follows the module's size. `VICTORY_DXIL_OPT`:
/// - unset or `1`: [`DEFAULT_PASSES`] for compute, mesh and vertex
///   programs. Pixel programs keep their module: the passes may move an
///   implicit-derivative sample into a branch (instcombine sinks single
///   uses), and their modules are small.
/// - `all`: the same for pixel programs too.
/// - `0`: no passes, the module as written.
/// - `-pass -pass ...`: these passes instead, for every stage but pixel.
///
/// A module the passes fail on, or whose result `dxil.dll`'s validator
/// refuses, stays as written; so does every module when `dxcompiler.dll`
/// or `dxil.dll` is missing ([`Dxc::default_path`]). Part of the
/// translation: a shader cache must key on [`opt_key`].
#[cfg(windows)]
fn opt_passes() -> Option<&'static (Vec<String>, bool)> {
    static PASSES: std::sync::OnceLock<Option<(Vec<String>, bool)>> = std::sync::OnceLock::new();
    PASSES
        .get_or_init(|| {
            let v = std::env::var("VICTORY_DXIL_OPT").ok();
            let list = |s: &str| s.split_whitespace().map(str::to_owned).collect::<Vec<_>>();
            match v.as_deref().map(str::trim) {
                Some("0") => None,
                Some("all") => Some((list(DEFAULT_PASSES), true)),
                Some(custom) if custom.starts_with('-') => Some((list(custom), false)),
                _ => Some((list(DEFAULT_PASSES), false)),
            }
        })
        .as_ref()
}

#[cfg(not(windows))]
fn opt_passes() -> Option<&'static (Vec<String>, bool)> {
    None
}

/// The passes [`optimized`] runs by default. No pass here duplicates or
/// moves calls with effects (every wave operation is declared so) into
/// other control flow: no jump threading, no loop unswitching.
pub const DEFAULT_PASSES: &str = "-simplifycfg -early-cse -instcombine -gvn -licm -sccp -instcombine -simplifycfg -adce -globaldce";

/// What the optimiser setting adds to a translation's identity: the passes,
/// whether pixel programs take them, and the `dxcompiler.dll` that runs them
/// (its size: another DXC may optimise differently); `off`; or `spirv` on a
/// host that runs none of the DXIL ([`set_spirv_host`]).
pub fn opt_key() -> String {
    if spirv_host() {
        return "spirv".into();
    }
    match opt_passes() {
        Some((p, all)) => {
            #[cfg(windows)]
            let dll = dxc::Dxc::default_path()
                .and_then(|p| std::fs::metadata(p).ok())
                .map_or(0, |m| m.len());
            #[cfg(not(windows))]
            let dll = 0;
            format!("[{}] pixel={all} dxc={dll}", p.join(" "))
        }
        None => "off".into(),
    }
}

/// Modules the optimiser made smaller, and those it left as written after
/// a failure (pass or validation).
pub static OPT_COUNTS: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// `shader` after [`opt_passes`], validated and signed; as it was when
/// there are none, when its stage keeps its module, or on any failure.
#[cfg(windows)]
fn optimized(mut shader: HostShader) -> HostShader {
    use std::cell::RefCell;
    let _span = crate::phase::enter(crate::phase::Phase::DxilOpt);
    // (a program lowered for its SPIR-V has no DXIL to optimise)
    if spirv_host() || shader.dxil.is_empty() {
        return shader;
    }
    let Some((passes, all)) = opt_passes() else {
        return shader;
    };
    if shader.stage == HwStage::Ps && !all {
        return shader;
    }
    thread_local! {
        static TOOLS: RefCell<Option<Option<(dxc::Dxc, validator::Validator)>>> = const { RefCell::new(None) };
    }
    TOOLS.with(|t| {
        let mut t = t.borrow_mut();
        let tools = t.get_or_insert_with(|| {
            let dxc = dxc::Dxc::load(dxc::Dxc::default_path().as_deref()).ok()?;
            let v =
                validator::Validator::load(validator::Validator::default_path().as_deref()).ok()?;
            Some((dxc, v))
        });
        let Some((dxc, v)) = tools.as_mut() else {
            return;
        };
        let passes: Vec<&str> = passes.iter().map(String::as_str).collect();
        let done = dxc
            .optimize(&shader.dxil, &passes)
            .ok()
            .and_then(|code| with_bitcode(&shader.dxil, &code))
            .and_then(|mut c| v.validate(&mut c).ok().map(|()| c));
        match done {
            Some(c) => {
                shader.dxil = c;
                OPT_COUNTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            None => {
                OPT_COUNTS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    });
    shader
}

#[cfg(not(windows))]
fn optimized(shader: HostShader) -> HostShader {
    shader
}

thread_local! {
    static SALT: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// Makes this thread's translations carry `salt` in their module (an
/// `llvm.ident` string; `None`: nothing). Only for timing pipeline
/// compiles: a driver's shader cache keys on the module, and salted bytes
/// are new to it.
pub fn set_salt(salt: Option<u32>) {
    SALT.with(|s| s.set(salt));
}

fn salt() -> Option<u32> {
    SALT.with(std::cell::Cell::get)
}

/// `container` (one of ours) with the parts rebuilt by `f` (fourcc and
/// data in, data out) and hashed again.
fn rebuild(container: &[u8], mut f: impl FnMut(&[u8; 4], &[u8]) -> Vec<u8>) -> Option<Vec<u8>> {
    let c = Container::parse(container).ok()?;
    let data: Vec<([u8; 4], Vec<u8>)> = c
        .parts
        .iter()
        .map(|p| (p.fourcc.0, f(&p.fourcc.0, p.data)))
        .collect();
    let parts: Vec<(&[u8; 4], &[u8])> = data.iter().map(|(k, d)| (k, &d[..])).collect();
    Some(container::build(&parts))
}

/// The LLVM bitcode of a translated container's `DXIL` part.
pub fn bitcode(container: &[u8]) -> Option<Vec<u8>> {
    let c = Container::parse(container).ok()?;
    let d = c.part(FourCC::DXIL)?.data;
    let offset = u32::from_le_bytes(d.get(16..20)?.try_into().ok()?) as usize;
    let size = u32::from_le_bytes(d.get(20..24)?.try_into().ok()?) as usize;
    d.get(8 + offset..8 + offset + size).map(<[u8]>::to_vec)
}

/// A translated container with `code` (LLVM bitcode) in place of its
/// module, hashed again (not signed: a validator signs it).
pub fn with_bitcode(container: &[u8], code: &[u8]) -> Option<Vec<u8>> {
    rebuild(container, |k, d| {
        if k != b"DXIL" || d.len() < 24 {
            return d.to_vec();
        }
        let mut out = Vec::with_capacity(24 + code.len());
        out.extend(&d[0..4]);
        out.extend((((24 + code.len()) / 4) as u32).to_le_bytes());
        out.extend(&d[8..20]);
        out.extend((code.len() as u32).to_le_bytes());
        out.extend(code);
        out
    })
}

/// Emits a program whose earlier stages already ran; with
/// [`optimized`] passes, the module after them.
pub fn emit(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    emit_plain(c, native, p, st, io, res).map(optimized)
}

/// A geometry program's state: its primitives from `PSV0`, its limits from
/// the stage data. Without `PSV0`, triangles in and triangle strips out.
fn geometry_state(
    c: &Container,
    native: &NativeProgram,
) -> Result<Option<shader::Geometry>, ShaderError> {
    let crate::native::StageIo::Gs(gs) = &native.io else {
        return Ok(None);
    };
    let psv = c
        .part(FourCC::PSV0)
        .map(|p| p.data)
        .filter(|d| crate::dxbc::u32_at(d, 0).is_ok_and(|n| n >= 16));
    let word = |k: usize| {
        psv.and_then(|d| crate::dxbc::u32_at(d, 4 + 4 * k).ok())
            .filter(|&v| v != 0)
    };
    let (input, topology) = (word(0).unwrap_or(3), word(1).unwrap_or(5));
    let what = if word(2).is_some_and(|streams| streams != 1) {
        Some("geometry output streams other than 0")
    } else if !matches!(input, 1 | 2 | 3 | 6 | 7) || !matches!(topology, 1 | 3 | 5) {
        Some("a geometry shader's primitive kind")
    } else {
        None
    };
    if let Some(what) = what {
        return Err(ShaderError::Unsupported { offset: 0, what });
    }
    Ok(Some(shader::Geometry {
        input,
        topology,
        max_vertices: gs.max_vertices.max(1),
        instances: gs.invocations.max(1),
    }))
}

#[cfg(test)]
thread_local! {
    /// A test's `VICTORY_WAVE_PAIRS`, for its thread only.
    static TEST_PAIRS: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
}

/// [`emit`] without the optimiser.
fn emit_plain(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    // (what an earlier program's lowering on this thread left behind)
    lower::take_needs();
    let why = std::env::var_os("VICTORY_WAVE_WHY").is_some();
    // `VICTORY_WAVE_PAIRS=always`: two console lanes per host thread for every program that
    // can take it, before anything else (to check the form on programs that translate
    // otherwise); `=0`: never.
    let pairs_mode = std::env::var("VICTORY_WAVE_PAIRS").unwrap_or_default();
    #[cfg(test)]
    let pairs_mode = TEST_PAIRS.get().map_or(pairs_mode, str::to_owned);
    let pairs_on = pairs_mode != "0";
    if pairs_mode == "always" && pairs_fit(native) {
        let r = pairs(c, native, p, why);
        if let Ok((shader, _)) = r {
            return Ok(shader);
        }
    }
    let original = emit_program(c, native, p, st, io, res);
    // A console wave64 compute program on a host of 32-lane waves that
    // still needs 64 lanes, or whose cross-lane code sits where not every
    // lane runs: once more with its early-outs left out
    // ([`ir::without_early_outs`]), which is what usually keeps the whole
    // body from being a block every lane runs.
    let stuck = match &original {
        Ok((_, wave)) => *wave == Some(64),
        Err(ShaderError::Unsupported { what, .. }) => lower::needs_every_lane(what),
        Err(_) => false,
    };
    // (a mask with lanes elsewhere is only helped by the exact forms: not by each half-wave
    // on its own)
    let exact_only = matches!(&original, Err(ShaderError::Unsupported { what, .. }) if *what == lower::MASK_ELSEWHERE);
    if stuck && native.stage == HwStage::Cs && native.wave64 && lower::host_max_wave() == 32 {
        let report = |what: &str, r: &Result<(HostShader, Option<u32>), ShaderError>| {
            if why {
                match r {
                    Ok((_, wave)) => eprintln!("WAVE64-RETRY {what}: wave {wave:?}"),
                    Err(e) => eprintln!("WAVE64-RETRY {what}: {e}"),
                }
            }
        };
        let done = |r: &Result<(HostShader, Option<u32>), ShaderError>| matches!(r, Ok((_, wave)) if *wave != Some(64));
        // Each host wave as a wave of its own (`lower::with_local_waves`),
        // for programs still stopped where not every lane runs.
        let local_on = std::env::var_os("VICTORY_WAVE_LOCAL").is_none_or(|v| v != "0");
        // Where the wave operations are the allocation idiom
        // ([`lower::wave_local`]) that is exact. Other programs are taken
        // the same way last of all, each half-wave giving its own results
        // (approximate: a tile-wide result becomes two half-tile ones);
        // `VICTORY_WAVE_LOCAL=idiom` refuses those instead.
        let strict = std::env::var_os("VICTORY_WAVE_LOCAL").is_some_and(|v| v == "idiom");
        let idiom = |p: &ir::Program, st: &structure::Structured| match lower::wave_local(p, st) {
            Ok(()) => true,
            Err((offset, what)) => {
                if why {
                    eprintln!(
                        "WAVE64-RETRY local waves: not the allocation idiom at {offset:#x}: {what}"
                    );
                }
                false
            }
        };
        // The program in two other forms: without its early-outs, and
        // without any branch that only skips code no lane is left for.
        let form = |p: Option<ir::Program>| {
            p.and_then(|p| {
                let st = structure::structure(&p).ok()?;
                let io = io::raise(&p, native).ok()?;
                let res = resource::track(&p, &native.layout, native.stage, Some(&st)).ok()?;
                Some((p, st, io, res))
            })
        };
        let forms = [
            ("without early-outs", form(ir::without_early_outs(p))),
            ("without skips", form(ir::without_skips(p, false))),
        ];
        for (name, f) in &forms {
            if let Some((p, st, io, res)) = f {
                let again = emit_program(c, native, p, st, io, res);
                report(name, &again);
                if done(&again) {
                    return again.map(|(shader, _)| shader);
                }
            }
        }
        // T3.4 P1 (`VICTORY_WAVE_WATERFALL_LOCAL=1`): ties between halves that are all
        // scalarisation idioms (`lower/waterfall.rs`): each host wave on its own, before the
        // forms that add group barriers.
        if local_on && !exact_only && lower::waterfall::on() {
            match lower::waterfall::half_local(p, st) {
                Ok(found) => {
                    let local =
                        lower::with_local_waves_any(|| emit_program(c, native, p, st, io, res));
                    report(&format!("local waves (waterfall: {found})"), &local);
                    if done(&local) {
                        return local.map(|(shader, _)| shader);
                    }
                }
                Err((offset, what)) => {
                    if why {
                        eprintln!("WAVE64-RETRY waterfall: not half-local at {offset:#x}: {what}");
                    }
                }
            }
        }
        // Off unless asked for (`VICTORY_WAVE_WIDE=1`), for a console wave run as two host
        // waves: this form puts group barriers inside branches and loops, and runs 121-124
        // lost the card in a submission of two programs that had just moved to it
        // (`ptfx_CS_lightAtlas_Sprite` and `_Trail`). The 32-lane programs' form below, which
        // has no barrier, stays on.
        let wide_on = std::env::var_os("VICTORY_WAVE_WIDE").is_some_and(|v| v == "1");
        // exact first: each host wave on its own where that is exact (the idiom, every
        // form; no barriers), then the other exact forms; then approximate
        for exact in [true, false] {
            if !exact {
                // Before anything approximate, the exact forms that cost group barriers.
                // Every skip left out that the code after it cannot see
                // ([`ir::without_skips`], `deep`): most of the body is then code every
                // lane runs, where the two host waves can exchange.
                // (`VICTORY_WAVE_DEEP_SKIPS=0` and `VICTORY_WAVE_WIDE=0` turn the two off.)
                let deep_on = std::env::var_os("VICTORY_WAVE_DEEP_SKIPS").is_none_or(|v| v != "0");
                // First only the skips around the cross-lane code ([`sel_skips`]): the others
                // still branch around code no lane runs (`VICTORY_WAVE_SELECTIVE_SKIPS=0`
                // leaves them all out, as before).
                if deep_on && sel_skips::on() {
                    lower::take_needs();
                    if let Some((shader, _, _)) = sel_skips::emit(c, native, p, why) {
                        return Ok(shader);
                    }
                    lower::take_needs();
                }
                let deep = if deep_on {
                    form(ir::without_skips(p, true))
                } else {
                    None
                };
                if let Some((p, st, io, res)) = &deep {
                    let again = emit_program(c, native, p, st, io, res);
                    report("without skips, scalars followed", &again);
                    if done(&again) {
                        return again.map(|(shader, _)| shader);
                    }
                }
                // Still stopped where not every lane runs: the per-lane branches around
                // those places taken as the console takes them, by the whole wave at once
                // ([`widen`]), at two group barriers per such branch.
                if wide_on {
                    let bases = [
                        deep.as_ref().map(|f| &f.0),
                        forms[1].1.as_ref().map(|f| &f.0),
                        forms[0].1.as_ref().map(|f| &f.0),
                        Some(p),
                    ];
                    if let Some(base) = bases.into_iter().flatten().next() {
                        let again = widen(c, native, base, why);
                        report("wave-wide branches", &again);
                        if done(&again) {
                            return again.map(|(shader, _)| shader);
                        }
                    }
                }
                // Two console lanes per host thread: exact, no exchange between host waves,
                // any group of whole console waves (`lower::with_pairs`).
                if pairs_on && pairs_fit(native) {
                    let again = pairs(c, native, p, why);
                    report("two console lanes per host thread", &again);
                    if done(&again) {
                        return again.map(|(shader, _)| shader);
                    }
                }
                if strict {
                    break;
                }
            }
            if !local_on || exact_only {
                continue;
            }
            for (name, f) in &forms {
                if let Some((p, st, io, res)) = f
                    && idiom(p, st) == exact
                {
                    let local = lower::with_local_waves(|| emit_program(c, native, p, st, io, res));
                    report(
                        &format!(
                            "local waves ({}), {name}",
                            if exact { "idiom" } else { "APPROXIMATE" }
                        ),
                        &local,
                    );
                    if done(&local) {
                        return local.map(|(shader, _)| shader);
                    }
                }
            }
            if idiom(p, st) == exact {
                let local = lower::with_local_waves(|| emit_program(c, native, p, st, io, res));
                report(
                    if exact {
                        "local waves (idiom)"
                    } else {
                        "local waves (APPROXIMATE)"
                    },
                    &local,
                );
                if done(&local) {
                    return local.map(|(shader, _)| shader);
                }
            }
        }
        if local_on && !exact_only {
            // Last: every mask and lane read per host wave.
            if !strict {
                for (name, f) in &forms {
                    if let Some((p, st, io, res)) = f {
                        let local =
                            lower::with_local_waves_any(|| emit_program(c, native, p, st, io, res));
                        report(
                            &format!("local waves (APPROXIMATE, any mask), {name}"),
                            &local,
                        );
                        if done(&local) {
                            return local.map(|(shader, _)| shader);
                        }
                    }
                }
                let local = lower::with_local_waves_any(|| emit_program(c, native, p, st, io, res));
                report("local waves (APPROXIMATE, any mask)", &local);
                if done(&local) {
                    return local.map(|(shader, _)| shader);
                }
            }
        }
    }
    // A console wave64 program stopped on a lane mask or lane read that one host wave per
    // console wave makes exact.
    let original = match original {
        Err(ShaderError::Unsupported { what, offset })
            if pairs_on && pairs_fit(native) && lower::PAIR_CAUSES.contains(&what) =>
        {
            let again = pairs(c, native, p, why);
            if why {
                match &again {
                    Ok(_) => {
                        eprintln!("WAVE64-RETRY two console lanes per host thread ({what}): ok")
                    }
                    Err(e) => {
                        eprintln!("WAVE64-RETRY two console lanes per host thread ({what}): {e}")
                    }
                }
            }
            match again {
                Ok(r) => Ok(r),
                Err(_) => Err(ShaderError::Unsupported { offset, what }),
            }
        }
        other => other,
    };
    // SCC of a mask operation joined with a scalar test behind a per-lane skip (the 32-lane
    // trace programs): right once the wave takes that skip together ([`widen`]; the
    // lowering has named the skipped blocks).
    let original = match original {
        // (also a wave32 program's mask with lanes elsewhere: its waves are the host's, so the
        // wave-wide branches need no barrier)
        Err(ShaderError::Unsupported { what, .. })
            if native.stage == HwStage::Cs
                && (what == lower::LANE_MASK
                    || what == lower::MASK_ELSEWHERE && !native.wave64)
                && std::env::var_os("VICTORY_WAVE_WIDE").is_none_or(|v| v != "0") =>
        {
            let again = widen(c, native, p, std::env::var_os("VICTORY_WAVE_WHY").is_some());
            match again {
                Ok(_) => again,
                Err(_) => emit_program(c, native, p, st, io, res),
            }
        }
        other => other,
    };
    let original = original.map(|(shader, _)| shader);
    // Retry unsupported programs only. Threading can separate an unknown
    // register value from its apparent use on a mutually exclusive path.
    if !matches!(original, Err(ShaderError::Unsupported { .. })) {
        return original;
    }
    let edges = threading::constant_edges(p, st);
    if edges.is_empty() {
        return original;
    }
    let p = ir::thread_edges(p, &edges)?;
    let st = structure::structure(&p)?;
    let io = io::raise(&p, native)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    emit_program(c, native, &p, &st, &io, &res).map(|(shader, _)| shader)
}

/// Whether `native` can run two console lanes per host thread ([`lower::with_pairs`]): a
/// console wave64 compute program in groups of whole console waves, on a host whose waves are
/// 32 lanes.
fn pairs_fit(native: &NativeProgram) -> bool {
    native.stage == HwStage::Cs
        && native.wave64
        && lower::host_max_wave() == 32
        && matches!(native.io, crate::native::StageIo::Cs(cs) if cs.threads.iter().product::<u32>() % 64 == 0)
}

/// `p` lowered two console lanes per host thread ([`lower::with_pairs`]), every per-lane
/// branch taken wave-wide as the console takes it, but for the stretches run one lane at a time
/// ([`turns_form`]).
fn pairs(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    why: bool,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    let (plain, wide) = pairs_form(native, p)?;
    if why {
        eprintln!("WAVE64-PAIRS {} branches taken wave-wide", wide.len());
    }
    let emit =
        |s: &Shape| lower::with_pairs(|| emit_program(c, native, &s.p, &s.st, &s.io, &s.res));
    if lower::turns::on() {
        // First with the blocks cut around what needs all lanes in them.
        for cut in [true, false] {
            let Some(s) = turns_form(native, &plain, &wide, cut) else {
                continue;
            };
            lower::take_needs();
            match emit(&s) {
                Ok(r) => return Ok(r),
                Err(e) if why => {
                    let n = s.st.turns.len();
                    eprintln!("WAVE64-TURNS {n} (blocks cut: {cut}) refused: {e}");
                }
                Err(_) => {}
            }
        }
    }
    lower::take_needs();
    let r = emit(&plain);
    lower::take_needs();
    r
}

type Blocks = std::collections::HashSet<usize>;

/// A program with what its lowering asks for.
struct Shape {
    p: ir::Program,
    st: structure::Structured,
    io: io::Io,
    res: resource::Resources,
}

/// `p` for [`pairs`] with every per-lane branch taken wave-wide, and those branches.
fn pairs_form(native: &NativeProgram, p: &ir::Program) -> Result<(Shape, Blocks), ShaderError> {
    let mut wide = Blocks::new();
    let st = lanes_part_only(p, &mut wide, |_| false)?;
    let shape = Shape {
        p: p.clone(),
        io: io::raise(p, native)?,
        res: resource::track(p, &native.layout, native.stage, Some(&st))?,
        st,
    };
    Ok((shape, wide))
}

/// The structure of `p` with every per-lane branch taken wave-wide but those `own` keeps the
/// lanes'; `wide`, the wave-wide ones, is added to (repeated until none is left: a wave-wide
/// branch can leave what follows it per-lane again).
fn lanes_part_only(
    p: &ir::Program,
    wide: &mut Blocks,
    own: impl Fn(usize) -> bool,
) -> Result<structure::Structured, ShaderError> {
    loop {
        let st = structure::structure_wide(p, wide)?;
        let more: Vec<usize> = lower::lane_branches(&st)
            .into_iter()
            .filter(|b| !wide.contains(b) && !own(*b))
            .collect();
        if more.is_empty() {
            return Ok(st);
        }
        wide.extend(more);
    }
}

/// `plain` for [`pairs`] with the stretches that need no other lane run one console lane at a
/// time ([`lower::turns`]): their branches are each lane's own again, all others the wave's
/// (`wide`: those of the plain form). None where there are none. `cut`: with the program's blocks
/// cut for it ([`lower::turns::cut`]).
fn turns_form(native: &NativeProgram, plain: &Shape, wide: &Blocks, cut: bool) -> Option<Shape> {
    let track = |p: &ir::Program, st: &structure::Structured| {
        resource::track(p, &native.layout, native.stage, Some(st)).ok()
    };
    let (p, wide, io, mut turns) = if cut {
        let p = lower::turns::cut(&plain.p, &plain.st, &plain.res.waterfall.reads)?;
        let mut wide = Blocks::new();
        let st = lanes_part_only(&p, &mut wide, |_| false).ok()?;
        let turns = lower::turns::find(&p, &st, &track(&p, &st)?.waterfall.reads);
        let io = io::raise(&p, native).ok()?;
        (p, wide, io, turns)
    } else {
        let turns = lower::turns::find(&plain.p, &plain.st, &plain.res.waterfall.reads);
        (plain.p.clone(), wide.clone(), plain.io.clone(), turns)
    };
    while !turns.is_empty() {
        let own = |b: usize| turns.iter().any(|t| t.leaves_from(b));
        let mut wide: Blocks = wide.iter().copied().filter(|&b| !own(b)).collect();
        let mut st = lanes_part_only(&p, &mut wide, own).ok()?;
        let res = track(&p, &st)?;
        let found = turns.len();
        lower::turns::keep(&p, &st, &res.waterfall.reads, &mut turns);
        if turns.len() == found {
            st.turns = turns;
            return Some(Shape { p, st, io, res });
        }
    }
    None
}

/// `p` (a console wave64 compute program on a host of 32-lane waves) with the per-lane
/// branches around its cross-lane code taken wave-wide ([`structure::structure_wide`]): the
/// lowering names the blocks where the two host waves must meet and could not
/// (`lower::take_needs`), the branches whose regions hold them are widened, and so on until
/// it translates or a branch cannot be widened. Only where a thread group is one console
/// wave: with several, the waves of a group would decide differently and a barrier inside
/// such a branch would wait for threads that never come.
fn widen(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    why: bool,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    const NOT: ShaderError = ShaderError::Unsupported {
        offset: 0,
        what: "wave-wide branches in a thread group of several console waves",
    };
    match native.io {
        // (a program whose waves are the host's meets no one: no barrier, any group)
        crate::native::StageIo::Cs(_) if !(native.wave64 && lower::host_max_wave() == 32) => {}
        crate::native::StageIo::Cs(cs) if cs.threads.iter().product::<u32>() == 64 => {}
        crate::native::StageIo::Cs(cs) => {
            if why {
                eprintln!("WAVE64-WIDE not tried: thread groups of {:?}", cs.threads);
            }
            return Err(NOT);
        }
        _ => return Err(NOT),
    }
    let mut wide = std::collections::HashSet::new();
    let io = io::raise(p, native)?;
    loop {
        let st = structure::structure_wide(p, &wide)?;
        let res = resource::track(p, &native.layout, native.stage, Some(&st))?;
        lower::take_needs();
        let r = emit_program(c, native, p, &st, &io, &res);
        let needs = lower::take_needs();
        // (or translated for 64-lane waves still: shared memory read and written where not
        // every lane runs, whose blocks the lowering names too)
        let stuck = matches!(&r, Err(ShaderError::Unsupported { what, .. })
                if lower::needs_every_lane(what) || *what == lower::LANE_MASK && !needs.is_empty())
            || matches!(&r, Ok((_, Some(64)))) && !needs.is_empty();
        if !stuck {
            if why {
                eprintln!("WAVE64-WIDE {} branches taken wave-wide", wide.len());
            }
            return r;
        }
        let more: Vec<usize> = lower::branches_around(&st, &needs)
            .unwrap_or_default()
            .into_iter()
            .filter(|b| !wide.contains(b))
            .collect();
        if more.is_empty() {
            if why {
                eprintln!(
                    "WAVE64-WIDE stopped with {} branches wave-wide: a branch around it cannot be",
                    wide.len()
                );
            }
            return r;
        }
        wide.extend(more);
    }
}

/// The translated program, and the wave size it requires of the host.
fn emit_program(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    let sig = |fourcc| -> Result<Vec<container::SigElement>, ShaderError> {
        match c.part(fourcc) {
            Some(part) => signature(part.data),
            None => Ok(Vec::new()),
        }
    };
    let pixel = native.stage == HwStage::Ps;
    let mut inputs = sig(FourCC::ISG1)?;
    let mut outputs = sig(FourCC::OSG1)?;
    // Interpolation as DXC declares it by default; pixel inputs that are
    // read get the mode their barycentrics say.
    let interpolated = if pixel { &mut inputs } else { &mut outputs };
    for e in interpolated {
        e.interp = match (e.kind, e.comp) {
            (3, _) => 4,
            // Constant, as DXC declares it (the AMD compiler crashed on a
            // front face without a mode).
            (13, _) => 1,
            // Until a read says which mode (`lower`).
            (28, _) => 2,
            (0 | 6 | 7, 9) => 2,
            (0, _) => 1,
            _ => 0,
        };
    }
    // The console's own modes where its `PSV0` declares them: its compiler
    // packed only elements of one mode into a row (a nointerpolation float
    // next to an integer, a linear float next to a centroid one), and the
    // validator holds the host's rows to the same rule.
    if let Some(modes) = c.part(FourCC::PSV0).and_then(|p| console_modes(p.data)) {
        let list = if pixel { &modes[0] } else { &modes[1] };
        let interpolated = if pixel { &mut inputs } else { &mut outputs };
        for e in interpolated {
            if let Some(mode) = console_mode(list, e) {
                e.interp = mode;
            }
        }
    }
    // With a conservative depth output (SV_DepthLessEqual, GreaterEqual) DXIL
    // wants the position centroid (or per sample), as DXC declares it then.
    if pixel && outputs.iter().any(|e| matches!(e.kind, 18 | 19)) {
        for e in inputs.iter_mut().filter(|e| e.kind == 3) {
            e.interp = 5;
        }
    }
    // Per-primitive outputs are constant. The console never exports a
    // primitive id or cull flag a mesh shader writes (it culls with the
    // primitive export), so those rows are left out.
    let mut prims = sig(FourCC::PSG1)?;
    prims.retain(|e| !matches!(e.kind, 10 | 30));
    for e in &mut prims {
        e.interp = 1;
    }
    // A mesh group's id arrives multiplied by max(threads, vertices,
    // primitives) (the code divides by that); the thread count is in PSV0
    // from runtime info version 2 on.
    // shortcut: older containers fall back to the group's lane count, right
    // when the HLSL group fills its waves (the title's do).
    let mesh_stride = match &native.io {
        crate::native::StageIo::Ms(ms) => {
            let psv = c.part(FourCC::PSV0).map(|p| p.data);
            let threads = psv
                .filter(|d| crate::dxbc::u32_at(d, 0).is_ok_and(|n| n >= 48))
                .and_then(|d| crate::dxbc::u32_at(d, 4 + 36).ok());
            threads.map_or(ms.threads, |t| {
                t.max(ms.max_vertices).max(ms.max_primitives)
            })
        }
        _ => 0,
    };
    let geometry = geometry_state(c, native)?;
    // (as `lower` decides it, counted for a program that translates)
    let early = match &native.io {
        crate::native::StageIo::Ps {
            db_shader_control, ..
        } => early_depth_of(
            *db_shader_control,
            &outputs,
            lower::writes_uavs(p),
            EarlyDepthRule::now(),
        ),
        _ => EarlyDepth::NotAsked,
    };
    let l = lower::lower(&lower::Parts {
        native,
        p,
        st,
        io,
        res,
        inputs,
        outputs,
        prims,
        mesh_stride,
        geometry,
    })?;
    let counted = match early {
        EarlyDepth::NotAsked => None,
        EarlyDepth::Given => Some(0),
        EarlyDepth::Off => Some(1),
        EarlyDepth::Exports => Some(2),
        EarlyDepth::Coverage => Some(3),
        EarlyDepth::Discards => Some(4),
    };
    if let Some(n) = counted {
        let route = usize::from(crate::emit_spirv::capturing());
        EARLY_DEPTH_COUNTS[route][n].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let wave_size = l.wave_size;
    let shader = HostShader {
        stage: native.stage,
        dxil: l.dxil,
        user_data: l.user_data,
        static_samplers: l
            .samplers
            .iter()
            .enumerate()
            .map(|(n, &w)| {
                let mut s = StaticSampler::from_words(w);
                if l.cmp_samplers >> n & 1 != 0 {
                    s.filter |= 0x80;
                }
                s
            })
            .collect(),
        samplers: l.samplers,
        root_cbvs: l.root_cbvs,
        root_srvs: l.root_srvs,
        root_uavs: l.root_uavs,
        root_indexed_views: res.root_indexed_views.clone(),
        record_srvs: l.record_srvs,
        half_views: l.half_views,
    };
    if hw_rt() {
        LAST_RAY_QUERIES.set(RayQueries {
            tlas_srvs: l.tlas_srvs,
            ..l.ray_queries
        });
    }
    Ok((shader, wave_size))
}

/// One element's interpolation mode as the console's `PSV0` declares it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ConsoleMode {
    /// PSV semantic kind (the DXIL one: 0 arbitrary, 3 position...).
    kind: u8,
    name: String,
    index: u32,
    mode: u8,
}

/// The interpolation modes the console's `PSV0` (runtime info version 1 on)
/// declares for its inputs, outputs and per-primitive outputs, one entry
/// per semantic index (an element of several rows gives each its own).
fn console_modes(psv: &[u8]) -> Option<[Vec<ConsoleMode>; 3]> {
    use crate::dxbc::u32_at;
    let size = u32_at(psv, 0).ok()? as usize;
    let info = psv.get(4..4 + size)?;
    if size < 36 {
        return None;
    }
    let counts = [info[28], info[29], info[30]];
    let mut at = 4 + size;
    let resources = u32_at(psv, at).ok()? as usize;
    at += 4;
    if resources > 0 {
        at += 4 + resources * u32_at(psv, at).ok()? as usize;
    }
    let len = u32_at(psv, at).ok()? as usize;
    let strings = psv.get(at + 4..at + 4 + len)?;
    at += 4 + len;
    let len = u32_at(psv, at).ok()? as usize;
    let indices = (0..len)
        .map(|k| u32_at(psv, at + 4 + 4 * k).ok())
        .collect::<Option<Vec<u32>>>()?;
    at += 4 + 4 * len;
    let mut out: [Vec<ConsoleMode>; 3] = Default::default();
    if counts.iter().all(|&n| n == 0) {
        return Some(out);
    }
    let stride = u32_at(psv, at).ok()? as usize;
    at += 4;
    if stride < 14 {
        return None;
    }
    for (list, &count) in out.iter_mut().zip(&counts) {
        for _ in 0..count {
            let e = psv.get(at..at + stride)?;
            at += stride;
            let name_at = u32_at(e, 0).ok()? as usize;
            let index_at = u32_at(e, 4).ok()? as usize;
            let (rows, kind, mode) = (e[8], e[11], e[13]);
            let name = strings.get(name_at..)?.split(|&b| b == 0).next()?;
            for r in 0..usize::from(rows) {
                list.push(ConsoleMode {
                    kind,
                    name: String::from_utf8_lossy(name).into_owned(),
                    index: *indices.get(index_at + r)?,
                    mode,
                });
            }
        }
    }
    Some(out)
}

/// The console's mode for `e`, if it declares one: arbitrary semantics by
/// name and index, system values by kind and index.
fn console_mode(list: &[ConsoleMode], e: &container::SigElement) -> Option<u8> {
    list.iter()
        .find(|m| {
            m.index == e.index
                && m.kind == e.kind
                && (m.kind != 0 || m.name.eq_ignore_ascii_case(&e.name))
        })
        .map(|m| m.mode)
        .filter(|&m| m != 0)
}

/// The rows of an `ISG1`/`OSG1` part.
fn signature(part: &[u8]) -> Result<Vec<container::SigElement>, ShaderError> {
    use crate::dxbc::u32_at;
    let count = u32_at(part, 0)? as usize;
    let base = u32_at(part, 4)? as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let at = base + 32 * i;
        let name_at = u32_at(part, at + 4)? as usize;
        let name = part
            .get(name_at..)
            .and_then(|s| s.split(|&b| b == 0).next())
            .ok_or(ShaderError::Malformed("signature name out of bounds"))?;
        let mask = *part
            .get(at + 24)
            .ok_or(ShaderError::Malformed("truncated"))?;
        if u32_at(part, at + 28)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a minimum-precision signature element",
            });
        }
        if u32_at(part, at)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a signature element of another stream",
            });
        }
        let kind = match u32_at(part, at + 12)? {
            0 => 0,
            1 => 3,
            2 => 6,
            3 => 7,
            4 => 4,
            5 => 5,
            6 => 1,
            7 => 10,
            8 => 2,
            9 => 13,
            10 => 12,
            64 => 16,
            65 => 17,
            66 => 14,
            67 => 19,
            68 => 18,
            69 => 20,
            70 => 15,
            23 => 28, // barycentrics
            25 => 30, // cull primitive
            _ => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "a system value in the signature",
                });
            }
        };
        // 16-bit elements are declared 32-bit; reading or writing one
        // converts (16-bit values travel packed on the console).
        let raw = u32_at(part, at + 16)?;
        let comp = match (kind, raw) {
            // DXIL declares the front face a uint (the validator insists).
            (13, _) => 5,
            (_, 1 | 4) => 5,
            (_, 2 | 5) => 4,
            (_, 3 | 6) => 9,
            (_, c) => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: match c {
                        0 => "a signature element of unknown type",
                        _ => "a 64-bit signature element",
                    },
                });
            }
        };
        let register = u32_at(part, at + 20)?;
        out.push(container::SigElement {
            name: String::from_utf8_lossy(name).into_owned(),
            index: u32_at(part, at + 8)?,
            kind,
            comp,
            interp: 0,
            row: (register != u32::MAX).then_some(register),
            col: mask.trailing_zeros().min(3) as u8,
            cols: mask.count_ones().max(1) as u8,
            usage: 0,
            half: (4..=6).contains(&raw),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::bitcode::Attr;
    use super::lower::LOOP_LIMIT;
    use super::parse_loop_limit;

    #[test]
    fn the_clean_up_switch_parses_or_runs_every_pass() {
        let all = super::bitcode::opt::ALL;
        assert_eq!(parse_shader_opt(None), all);
        assert_eq!(parse_shader_opt(Some("0")), 0);
        assert_eq!(parse_shader_opt(Some(" 1 ")), 1);
        assert_eq!(parse_shader_opt(Some("0x1")), 1);
        assert_eq!(parse_shader_opt(Some("0xffffffff")), all);
        assert_eq!(parse_shader_opt(Some("on")), all);
    }

    #[test]
    fn the_loop_limit_switch_parses_or_falls_back() {
        assert_eq!(LOOP_LIMIT, 0);
        assert_eq!(parse_loop_limit(None), LOOP_LIMIT);
        assert_eq!(parse_loop_limit(Some("4096")), 4096);
        assert_eq!(parse_loop_limit(Some(" 0x1000 ")), 4096);
        assert_eq!(parse_loop_limit(Some("1")), 1);
        for bad in ["", "0", "-5", "lots", "0x", "4294967296"] {
            assert_eq!(parse_loop_limit(Some(bad)), LOOP_LIMIT, "{bad:?}");
        }
    }

    /// Every `VICTORY_*` switch the translator's code reads is either part
    /// of the shader cache's key ([`translation_settings`]) or known to
    /// leave the emitted code alone: a new switch must be put in one list.
    #[test]
    fn every_translation_switch_is_in_the_cache_key() {
        // Values listed by `translation_settings` itself.
        const BY_VALUE: &[&str] = &[
            "VICTORY_SHADER_LOOP_LIMIT",
            "VICTORY_GROUP_SYNC",
            "VICTORY_DXIL_OPT",
            "VICTORY_SHADER_OPT",
            // Hardware ray tracing (`hw_rt`, `hw_rt_lift`): ` hw-rt=1` and
            // ` hw-rt-lift=0` when on (the backend only as part of the gate).
            "VICTORY_HW_RT",
            "VICTORY_VK_HW_RT",
            "VICTORY_BACKEND",
            "VICTORY_HW_RT_LIFT",
            // ` hw-rt-min-t=1` when on with lifting (`hw_rt_min_t`).
            "VICTORY_HWRT_MIN_T",
            // T3.4 P4: ` overrides=<hash of the file>` (`overrides::settings_key`).
            "VICTORY_SHADER_OVERRIDES",
            // Wave 13B: ` nan-scrub=1` when on (`lower::nan_scrub::settings_key`).
            "VICTORY_SHADER_NAN_SCRUB",
            // Wave 21A: ` fctrl=<mask>` when not the default (`emit_spirv::options_key`).
            "VICTORY_SHADER_W21A_FCTRL",
            // vk Bug 2: ` early-depth=<rule>` when on (`early_depth_rule`).
            "VICTORY_EARLY_DEPTH",
            "VICTORY_EARLY_DEPTH_COVERAGE_LATE",
            "VICTORY_EARLY_DEPTH_KILL_LATE",
            // ` mul-class-slice=1` unless `=0` (`lower::class_slice::settings_key`).
            "VICTORY_MUL_CLASS_SLICE",
            // ` mul-narrow=1` unless `=0` (`bitcode::legacy::settings_key`).
            "VICTORY_MUL_NARROW",
            // ` pair-turns=1` unless `=0` (`lower::turns::settings_key`).
            "VICTORY_PAIR_TURNS",
        ];
        // Logging, host checks, test inputs, and the build's own fingerprint.
        const NEUTRAL: &[&str] = &[
            // A diagnostic print of why a descriptor read stops translation.
            "VICTORY_DESC_WHY",
            "VICTORY_WAVE_WHY",
            // Why a traversal loop is not lifted (`rayquery.rs`), printed.
            "VICTORY_HW_RT_WHY",
            "VICTORY_CFG_DUMP_DIR",
            "VICTORY_SHADER_CENSUS",
            "VICTORY_WARP",
            // Set by `tools/runq/gpu-test.sh`; the test build's host gate (`host.rs`) reads it.
            "VICTORY_GPU_LOCK",
            // The card suites' host (`test_host.rs`): D3D12 or Vulkan; tests only.
            "VICTORY_SHADER_TEST_BACKEND",
            "VICTORY_D3D12_DEBUG",
            "VICTORY_DXIL",
            "VICTORY_TRANSLATOR_FINGERPRINT",
            "VICTORY_CONSOLE_DXC",
            "VICTORY_PC_DXC",
            "VICTORY_DIFF_ONLY",
            "VICTORY_EMIT_DUMP",
            "VICTORY_REF_VS",
            "VICTORY_REF_PS",
            // Read by tests only (`pair_turns_tests.rs`).
            "VICTORY_TURNS_DIFF_LIST",
            "VICTORY_TURNS_DIFF_SEEDS",
            "VICTORY_TURNS_DIFF_STEPS",
            // Read by tests only (`record_buffers_tests.rs`, `record_views_tests.rs`).
            "VICTORY_RB_DUMP_IN",
            "VICTORY_RB_DUMP_OUT",
            "VICTORY_D1_SAMPLE",
            // The ignored `rayquery_tests.rs` count over a local shader cache.
            "VICTORY_KNOWN_SHADERS",
            // The ignored `emit_spirv` hot-shader report's containers.
            "VICTORY_HOT_CONTAINERS",
            "VICTORY_HOT_OUT",
        ];
        fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            for e in std::fs::read_dir(dir).unwrap().flatten() {
                if e.path().is_dir() {
                    walk(&e.path(), out);
                } else if e.path().extension().is_some_and(|x| x == "rs") {
                    out.push(e.path());
                }
            }
        }
        let mut files = Vec::new();
        walk(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
            &mut files,
        );
        let mut found = 0;
        for file in files {
            let text = std::fs::read_to_string(&file).unwrap();
            for (at, _) in text.match_indices("\"VICTORY_") {
                let name: String = text[at + 1..]
                    .chars()
                    .take_while(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || *c == '_')
                    .collect();
                if name == "VICTORY_" {
                    continue; // this test's own search
                }
                found += 1;
                assert!(
                    TRANSLATION_SWITCHES.contains(&name.as_str())
                        || BY_VALUE.contains(&name.as_str())
                        || NEUTRAL.contains(&name.as_str()),
                    "{name} (read in {}) is in neither TRANSLATION_SWITCHES nor the neutral list",
                    file.display()
                );
            }
        }
        assert!(found > TRANSLATION_SWITCHES.len());
        let settings = translation_settings();
        assert!(settings.starts_with("loop-limit="), "{settings}");
    }
    use super::container::SigElement;
    use super::shader::Shader;
    use super::*;
    use crate::native::{ComputeIo, StageIo};

    /// Which pixel programs keep the console's early depth test: those whose
    /// `DB_SHADER_CONTROL` asks for it and that write neither depth nor
    /// stencil, with the switch on (trustno1-coder/VIctory-NVIDIA 41b4a056),
    /// less those the guards keep late: a coverage export (PR #2043) and a
    /// program that may discard and writes no unordered views
    /// (duckey-dev/VIctory-Duckey e762481474). Ported from 96a082ae1.
    #[test]
    fn early_depth_is_given_where_the_console_tests_before_the_program() {
        let el = |kind| SigElement {
            name: String::new(),
            index: 0,
            kind,
            comp: 0,
            interp: 0,
            row: None,
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        };
        let rule = |on, coverage_late, kill_late| EarlyDepthRule {
            on,
            coverage_late,
            kill_late,
        };
        let all = rule(true, true, true);
        let none = rule(true, false, false);
        let off = rule(false, true, true);
        let target = [el(16)];
        // The title's transparent pass: early Z then late Z, kill, run for
        // no-op colour writes, depth before the program; it writes its depth
        // and motion with atomics (unordered views).
        let glass = 0x1450;
        for r in [all, none] {
            assert_eq!(
                early_depth_of(glass, &target, true, r),
                EarlyDepth::Given,
                "{r:?}"
            );
        }
        assert_eq!(early_depth_of(glass, &target, true, off), EarlyDepth::Off);
        assert_eq!(
            early_depth_of(glass, &target, false, rule(false, false, false)),
            EarlyDepth::Off
        );
        // Plain opaque: depth before the program, no kill, no views written.
        let opaque = 0x1410;
        assert_eq!(
            early_depth_of(opaque, &target, false, all),
            EarlyDepth::Given
        );
        assert_eq!(early_depth_of(opaque, &target, false, off), EarlyDepth::Off);
        // Early Z then late Z alone is the hardware's choice, not the title's.
        assert_eq!(
            early_depth_of(0x50, &target, false, all),
            EarlyDepth::NotAsked
        );
        assert_eq!(early_depth_of(0, &target, false, all), EarlyDepth::NotAsked);
        // A depth or stencil export keeps the late test, whatever the switches.
        for r in [all, none, off] {
            for flag in [1, 2, 4] {
                assert_eq!(
                    early_depth_of(glass | flag, &target, true, r),
                    EarlyDepth::Exports,
                    "{flag} {r:?}"
                );
            }
            for kind in 17..=20 {
                assert_eq!(
                    early_depth_of(glass, &[el(16), el(kind)], true, r),
                    EarlyDepth::Exports,
                    "{kind} {r:?}"
                );
            }
        }
        // A coverage export (MASK_EXPORT_ENABLE or SV_Coverage) keeps the late
        // test with its guard, also where it writes views; without the guard,
        // the early test as before.
        let coverage = [el(16), el(14)];
        for (control, outputs) in [
            (opaque | MASK_EXPORT_ENABLE, &target[..]),
            (opaque, &coverage[..]),
        ] {
            for uavs in [false, true] {
                assert_eq!(
                    early_depth_of(control, outputs, uavs, all),
                    EarlyDepth::Coverage,
                    "{control:#x}"
                );
                assert_eq!(
                    early_depth_of(control, outputs, uavs, rule(true, true, false)),
                    EarlyDepth::Coverage
                );
                assert_eq!(
                    early_depth_of(control, outputs, uavs, none),
                    EarlyDepth::Given
                );
                assert_eq!(early_depth_of(control, outputs, uavs, off), EarlyDepth::Off);
            }
        }
        // A program that may discard and writes no unordered views (the
        // dither fade-in) keeps the late test with its guard; one that writes
        // views (glass) keeps the early one; without the guard, early as before.
        let dither = opaque | KILL_ENABLE;
        assert_eq!(dither, glass);
        assert_eq!(
            early_depth_of(dither, &target, false, all),
            EarlyDepth::Discards
        );
        assert_eq!(
            early_depth_of(dither, &target, false, rule(true, false, true)),
            EarlyDepth::Discards
        );
        assert_eq!(
            early_depth_of(dither, &target, true, all),
            EarlyDepth::Given
        );
        assert_eq!(
            early_depth_of(dither, &target, false, none),
            EarlyDepth::Given
        );
        assert_eq!(early_depth_of(dither, &target, false, off), EarlyDepth::Off);
        // A coverage export that may discard counts as a coverage export.
        assert_eq!(
            early_depth_of(dither | MASK_EXPORT_ENABLE, &target, false, all),
            EarlyDepth::Coverage
        );
    }

    /// The rule's cache-key bits, and [`translation_settings`]' ` early-depth=` part: 7 by
    /// default, nothing at all with `VICTORY_EARLY_DEPTH=0` (the key as before, whatever
    /// the guards).
    #[test]
    fn the_early_depth_rule_is_keyed_only_when_on() {
        let rule = |on, coverage_late, kill_late| EarlyDepthRule {
            on,
            coverage_late,
            kill_late,
        };
        assert_eq!(rule(true, true, true).bits(), 7);
        assert_eq!(rule(true, false, true).bits(), 5);
        assert_eq!(rule(true, true, false).bits(), 3);
        assert_eq!(rule(true, false, false).bits(), 1);
        for (c, k) in [(false, false), (false, true), (true, false), (true, true)] {
            assert_eq!(rule(false, c, k).bits(), 0);
        }
        let settings = |on, guards| {
            EARLY_DEPTH_FOR_TESTS.with(|c| c.set(on));
            EARLY_DEPTH_GUARDS_FOR_TESTS.with(|c| c.set(guards));
            let s = translation_settings();
            EARLY_DEPTH_FOR_TESTS.with(|c| c.set(None));
            EARLY_DEPTH_GUARDS_FOR_TESTS.with(|c| c.set(None));
            s
        };
        let on = settings(Some(true), Some((true, true)));
        assert!(on.contains(" early-depth=7"), "{on}");
        assert!(settings(Some(true), Some((false, true))).contains(" early-depth=5"));
        for guards in [Some((true, true)), Some((false, false))] {
            let off = settings(Some(false), guards);
            assert!(!off.contains("early-depth"), "{off}");
            assert_eq!(off, on.replace(" early-depth=7", ""));
        }
    }

    /// A pixel program whose console code tests depth before it declares
    /// the host's early depth-stencil test (ShaderFlags bit 3; SPIR-V
    /// `EarlyFragmentTests`) with `VICTORY_EARLY_DEPTH` on, and not with it off
    /// nor where the console tests after it; with the guards on, not for a
    /// program that may discard and writes no unordered views nor for a
    /// coverage export (whose translation is then the one the switch off
    /// gives); dxil.dll, where there is one, takes the declaration. Ported
    /// from 96a082ae1, plus the direct SPIR-V route.
    #[test]
    fn the_consoles_early_depth_test_is_declared_with_the_switch() {
        // (spirv: through `emit_spirv`'s capture, as `translate_spirv` lowers)
        let translate = |db_shader_control: u32, on: bool, spirv: bool| {
            EARLY_DEPTH_FOR_TESTS.with(|c| c.set(Some(on)));
            let words = [
                0x7E00_02F2u32, // v_mov_b32 v0, 1.0
                0xF800_180F,
                0x0000_0000, // exp mrt0, v0, v0, v0, v0 done vm
                0xBF81_0000,
            ];
            let native = NativeProgram {
                stage: HwStage::Ps,
                wave64: false,
                vgprs: 1,
                layout: vec![],
                used: vec![],
                io: StageIo::Ps {
                    inputs: vec![],
                    input_addr: 0,
                    db_shader_control,
                    patches: vec![],
                },
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let target = SigElement {
                name: "SV_Target".into(),
                index: 0,
                kind: 16,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 15,
                half: false,
            };
            let osg1 = container::signature(&[target], false);
            let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
            let c = Container::parse(&bytes).unwrap();
            let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
            let st = structure::structure(&p).unwrap();
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = io::raise(&p, &native).unwrap();
            let outputs = signature(c.part(FourCC::OSG1).unwrap().data).unwrap();
            let lowered = lower::lower(&lower::Parts {
                native: &native,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
                inputs: vec![],
                outputs,
                prims: vec![],
                mesh_stride: 0,
                geometry: None,
            })
            .unwrap();
            let route = |spirv| {
                if spirv {
                    early_depth_counts_spirv()
                } else {
                    early_depth_counts()
                }
            };
            let before = route(spirv);
            let (dxil, words) = if spirv {
                let (out, words) = crate::emit_spirv::capture_for_test(&Default::default(), || {
                    emit(&c, &native, &p, &st, &io, &res)
                });
                out.unwrap();
                (Vec::new(), words.unwrap().0)
            } else {
                (
                    emit(&c, &native, &p, &st, &io, &res).unwrap().dxil,
                    Vec::new(),
                )
            };
            let after = route(spirv);
            EARLY_DEPTH_FOR_TESTS.with(|c| c.set(None));
            (lowered.early_depth, dxil, words, before, after)
        };
        // (This program writes no unordered views.)
        let guarded = |db_shader_control: u32, on: bool, guards: Option<(bool, bool)>| {
            EARLY_DEPTH_GUARDS_FOR_TESTS.with(|c| c.set(guards));
            let (early, dxil, _, before, after) = translate(db_shader_control, on, false);
            EARLY_DEPTH_GUARDS_FOR_TESTS.with(|c| c.set(None));
            (early, dxil, before, after)
        };
        let both = Some((true, true));
        // Plain opaque: depth before the program, early Z then late Z, no kill.
        let (given, dxil, before, after) = guarded(0x1410, true, both);
        assert!(given, "asked for and switched on: declared");
        assert!(after[0] > before[0], "counted as given");
        // With kill: the late test for its discards (the dither fade-in).
        let (discards, _, before, after) = guarded(0x1450, true, both);
        assert!(
            !discards,
            "may discard, writes no unordered views: the late test"
        );
        assert!(
            after[4] > before[4],
            "counted as left late for its discards"
        );
        let (kill_early, _, _, _) = guarded(0x1450, true, Some((true, false)));
        assert!(
            kill_early,
            "VICTORY_EARLY_DEPTH_KILL_LATE=0: the early test, as before"
        );
        // A coverage export: the late test, and the translation the switch off gives.
        let (coverage, mask_dxil, before, after) = guarded(0x1510, true, both);
        assert!(!coverage, "a coverage export keeps the late test");
        assert!(
            after[3] > before[3],
            "counted as left late for its coverage"
        );
        let (_, off_dxil, _, _) = guarded(0x1510, false, both);
        assert_eq!(
            mask_dxil, off_dxil,
            "a coverage export's translation changed with the switch"
        );
        let (coverage_early, _, _, _) = guarded(0x1510, true, Some((false, true)));
        assert!(
            coverage_early,
            "VICTORY_EARLY_DEPTH_COVERAGE_LATE=0: the early test, as before"
        );
        let (off, off_opaque, before, after) = guarded(0x1410, false, both);
        assert!(!off, "switched off: the late test, as before");
        assert!(after[1] > before[1], "counted as left late");
        assert_ne!(
            dxil, off_opaque,
            "the declaration is in the DXIL (so in vkpipe's SPIR-V key)"
        );
        let (late, _, _, _) = guarded(0, true, both);
        assert!(!late, "the console tests after the program: the late test");
        // The direct SPIR-V route: `OpExecutionMode %main EarlyFragmentTests` exactly where
        // the flag is, counted apart.
        let early_fragment_tests = |words: &[u32]| {
            let mut at = 5;
            let mut n = 0;
            while at < words.len() {
                let (len, op) = ((words[at] >> 16) as usize, words[at] & 0xFFFF);
                // (OpExecutionMode, mode 9)
                if op == 16 && words.get(at + 2) == Some(&9) {
                    assert_eq!(len, 3, "EarlyFragmentTests takes no operands");
                    n += 1;
                }
                at += len.max(1);
            }
            n
        };
        EARLY_DEPTH_GUARDS_FOR_TESTS.with(|c| c.set(both));
        let (given, _, words, before, after) = translate(0x1410, true, true);
        assert!(given);
        assert_eq!(
            early_fragment_tests(&words),
            1,
            "opaque: EarlyFragmentTests"
        );
        assert!(after[0] > before[0], "counted as given on the SPIR-V route");
        crate::emit_spirv::tests::validate_spirv_structure(&words).unwrap();
        crate::emit_spirv::tests::spirv_val(&words);
        for (control, on) in [(0x1410, false), (0x1450, true), (0x1510, true), (0, true)] {
            let (early, _, words, _, _) = translate(control, on, true);
            assert!(!early, "{control:#x} {on}");
            assert_eq!(early_fragment_tests(&words), 0, "{control:#x} {on}: late");
        }
        EARLY_DEPTH_GUARDS_FOR_TESTS.with(|c| c.set(None));
        #[cfg(windows)]
        if let Some(path) = super::validator::Validator::default_path() {
            let mut v = super::validator::Validator::load(Some(&path)).unwrap();
            v.validate(&mut dxil.clone()).unwrap();
            v.validate(&mut mask_dxil.clone()).unwrap();
        }
        let _ = (dxil, mask_dxil);
    }

    /// A pixel shader writing SV_StencilRef (channel y of `exp mrtz`).
    /// DXC sets ShaderFlags.StencilRef (bit 11) for a pixel shader whose
    /// output signature has SV_StencilRef, and the feature bit
    /// D3D_SHADER_FEATURE_STENCIL_REF (0x200) in SFI0; the validator checks
    /// both against the module.
    #[test]
    fn a_stencil_export_declares_the_stencil_ref_feature() {
        let words = [
            0x7E00_02F2u32, // v_mov_b32 v0, 1.0
            0x7E02_0285,    // v_mov_b32 v1, 5
            0xF800_1883,
            0x0000_0100, // exp mrtz v0, v1, off, off done vm
            0xBF81_0000,
        ];
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 2,
            layout: vec![],
            used: vec![],
            io: StageIo::Ps {
                inputs: vec![],
                input_addr: 0,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let el = |name: &str, kind, comp| SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp,
            interp: 0,
            row: None,
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        };
        let osg1 =
            container::signature(&[el("SV_Depth", 17, 9), el("SV_StencilRef", 20, 5)], false);
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let out = emit(&c, &native, &p, &st, &io, &res).unwrap();
        // dxil.dll, where there is one, checks the flags against the module.
        #[cfg(windows)]
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut out.dxil.clone()).unwrap();
        }
        let host = Container::parse(&out.dxil).unwrap();
        let sfi0 = host.part(FourCC::SFI0).unwrap().data;
        let features = u64::from_le_bytes(sfi0.try_into().unwrap());
        assert_ne!(features & 0x200, 0, "SFI0 {features:#x}: no StencilRef");
    }

    #[test]
    fn immediate_sampler_slots_distinguish_comparison_uses() {
        let words = [
            0xBE81_0380u32, // s_mov_b32 s1, 0
            0xF40C_0000,
            0xFA00_0000, // s_load_dwordx8 s[0:7], s[0:1], null
            0xBE88_0380, // s_mov_b32 s8, 0
            0xBE89_0380, // s_mov_b32 s9, 0
            0xBE8A_0380, // s_mov_b32 s10, 0
            0xBE8B_0380, // s_mov_b32 s11, 0
            0x7E00_02F0, // v_mov_b32 v0, 0.5 (comparison reference)
            0x7E02_02F0, // v_mov_b32 v1, 0.5 (u)
            0x7E04_02F0, // v_mov_b32 v2, 0.5 (v)
            0xBF8C_0070, // s_waitcnt vmcnt(0) lgkmcnt(0)
            0xF080_0108,
            0x0040_0301, // image_sample v3, v[1:2], s[0:7], s[8:11]
            0xF0A0_0108,
            0x0040_0400, // image_sample_c v4, v[0:2], s[0:7], s[8:11]
            0xF0BC_0108,
            0x0040_0500, // image_sample_c_lz v5, v[0:2], s[0:7], s[8:11]
            0xF080_0108,
            0x0040_0601, // image_sample v6, v[1:2], s[0:7], s[8:11]
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0xF800_180F,
            0x0605_0403, // exp mrt0, v3, v4, v5, v6 done vm
            0xBF81_0000,
        ];
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 7,
            layout: vec![crate::native::RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![crate::native::UsedResource {
                kind: crate::native::ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 8,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Ps {
                inputs: vec![],
                input_addr: 0,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let output = SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        };
        let osg1 = container::signature(&[output], false);
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let out = emit(&c, &native, &p, &st, &io, &res).unwrap();

        let sampler = StaticSampler::from_words([0; 4]);
        let comparison = StaticSampler {
            filter: sampler.filter | 0x80,
            ..sampler
        };
        assert_eq!(out.samplers, [[0; 4]; 2]);
        assert_eq!(out.static_samplers, [sampler, comparison]);
        #[cfg(windows)]
        if let Some(path) = super::validator::Validator::default_path() {
            let mut v = super::validator::Validator::load(Some(&path)).unwrap();
            v.validate(&mut out.dxil.clone()).unwrap();
        }
    }

    /// A wave64 compute program that writes only EXEC's high dword
    /// (`s_mov_b32 exec_hi, 0`) before a vector instruction. The new mask was
    /// opaque and keyed by the unchanged low dword, so building its lane bit
    /// needed the mask's own value: lowering recursed until the stack
    /// overflowed, which takes the whole process down (found by
    /// random-input testing). Now that low dword, seen with two high
    /// dwords, has no mask, and the instruction fails like any other that
    /// cannot be expressed: its result is missing, and only a side effect
    /// that uses it would stop the translation.
    #[test]
    fn an_exec_high_write_does_not_overflow_the_stack() {
        // s_mov_b32 exec_hi, 0; v_mov_b32 v1, v0; s_endpgm
        let words = [0xBEFF_0380u32, 0x7E02_0300, 0xBF81_0000];
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 2,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 0,
                threads: [64, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let container = crate::dxbc::build(&[]);
        let c = Container::parse(&container).unwrap();
        if let Err(e) = emit(&c, &native, &p, &st, &io, &res) {
            assert!(e.to_string().contains("its own value"), "{e}");
        }
    }

    /// A wave64 compute program: `body`, then a store of v1 to a UAV.
    fn stores_v1(body: &[u32]) -> Result<(), ShaderError> {
        use crate::native::RootParam;
        use crate::{ResourceType, RootType, UsedResource};
        // s_mov_b32 s1, 0; s_load_dwordx4 s[8:11], s[0:1], 0
        let mut words = vec![0xBE81_0380, 0xF408_0200, 0xFA00_0000];
        words.extend_from_slice(body);
        // v_lshlrev_b32 v3, 2, v0; buffer_store_dword v1, v3, s[8:11], 0 offen;
        // s_endpgm
        words.extend_from_slice(&[0x3406_0082, 0xE070_1000, 0x8002_0103, 0xBF81_0000]);
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 4,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 2,
                threads: [64, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, None).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let st = structure::structure(&p).unwrap();
        let container = crate::dxbc::build(&[]);
        let c = Container::parse(&container).unwrap();
        emit(&c, &native, &p, &st, &io, &res).map(|_| ())
    }

    /// The high dword of a wave64 mask rewritten alone (`s_mov_b32 vcc_hi`
    /// or `exec_hi`): lanes 32-63 took the mask the low dword was first
    /// written with (the compare's, EXEC's on entry). Now the store refuses;
    /// without the write it translates.
    #[test]
    fn a_mask_whose_high_dword_is_rewritten_is_refused() {
        // v_cmp_eq_u32 vcc, 0, v0; v_mov_b32 v2, 11; v_cndmask_b32 v1, 0, v2, vcc
        let select = [0x7D84_0080, 0x7E04_028B, 0x0202_0480];
        // The same with v_add_co_ci_u32 v1, vcc, 0, v2, vcc.
        let carry = [0x7D84_0080, 0x7E04_028B, 0x5002_0480];
        // v_mov_b32 v1, 7
        let mov = [0x7E02_0287];
        for body in [&select[..], &carry, &mov] {
            stores_v1(body).unwrap();
        }
        // s_mov_b32 vcc_hi, 0 after the compare.
        let select_hi = [0x7D84_0080, 0xBEEB_0380, 0x7E04_028B, 0x0202_0480];
        let carry_hi = [0x7D84_0080, 0xBEEB_0380, 0x7E04_028B, 0x5002_0480];
        // s_mov_b32 exec_hi, 0; v_mov_b32 v1, 7, then the same after
        // s_mov_b64 s[2:3], exec.
        let exec_hi = [0xBEFF_0380, 0x7E02_0287];
        let exec_hi_saved = [0xBE82_047E, 0xBEFF_0380, 0x7E02_0287];
        for body in [&select_hi[..], &carry_hi, &exec_hi, &exec_hi_saved] {
            assert!(stores_v1(body).is_err(), "{body:x?}");
        }
    }

    /// `ds_bpermute_b32` stores nothing: each lane reads the lane its address
    /// names. It stopped as "LDS the program does not allocate" (sticky lips)
    /// or "an LDS operation" (the checkerboard shadow masks).
    #[test]
    fn a_backward_permute_reads_the_lane_its_address_names() {
        // v_mov_b32 v2, 11; ds_bpermute_b32 v1, v0, v2
        stores_v1(&[0x7E04_028B, 0xDACC_0000, 0x0100_0200]).unwrap();
    }

    /// A carry-in reading a join of compares after a divergent branch. A
    /// lane that skipped the inner compare has VCC clear there (VOPC clears
    /// inactive lanes), not the first compare's bit, so the join is no
    /// per-lane phi: lowering refuses it.
    #[test]
    fn a_carry_in_from_a_divergent_join_is_refused() {
        let body = [
            0x7E04_028B, // v_mov_b32 v2, 11
            0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
            0xBE82_376A, // s_andn1_saveexec_b64 s[2:3], vcc
            0xBF88_0001, // s_cbranch_execz 1
            0x7D84_0081, // v_cmp_eq_u32 vcc, 1, v0
            0x88FE_027E, // s_or_b64 exec, exec, s[2:3]
            0x5002_0480, // v_add_co_ci_u32 v1, vcc, 0, v2, vcc
        ];
        let e = stores_v1(&body).unwrap_err().to_string();
        assert!(e.contains("a carry-in from an untracked mask"), "{e}");
    }

    /// A pixel shader writing a constant colour.
    #[cfg(windows)]
    fn constant_color() -> Vec<u8> {
        let mut s = Shader::new(true);
        s.outputs.push(SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        });
        let b = s.entry;
        for (c, v) in [1.0f32, 0.5, 0.25, 1.0].into_iter().enumerate() {
            let args = [
                s.m.i32(0),
                s.m.i32(0),
                s.m.i8(c as u8),
                s.m.f32(v.to_bits()),
            ];
            s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
        }
        s.m.terminate(b, super::bitcode::Term::Ret);
        s.finish()
    }

    #[test]
    #[cfg(windows)]
    fn gpu_stub_pipeline_is_created() {
        let Ok(host) = super::host::Host::new(false) else {
            eprintln!("no SM 6.6 device; skipped");
            return;
        };
        let ps = super::HostShader {
            stage: crate::HwStage::Ps,
            dxil: constant_color(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            record_srvs: Vec::new(),
            half_views: Vec::new(),
        };
        let file = |var: &str, stage| {
            std::env::var(var).ok().map(|p| super::HostShader {
                stage,
                dxil: std::fs::read(p).unwrap(),
                user_data: Vec::new(),
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_uavs: Vec::new(),
                root_indexed_views: Vec::new(),
                record_srvs: Vec::new(),
                half_views: Vec::new(),
            })
        };
        let ps = file("VICTORY_REF_PS", crate::HwStage::Ps).unwrap_or(ps);
        let vs = file("VICTORY_REF_VS", crate::HwStage::Vs)
            .unwrap_or_else(|| super::host::stub_vs(&ps).unwrap());
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut vs.dxil.clone()).unwrap();
        }
        host.pipeline(&vs, &ps).unwrap();
        // The runtime checks the container hash: no hash or a wrong one is
        // refused. (Recent runtimes also take sixteen 0x01 bytes, a bypass
        // value; ours works with older ones too.)
        let mut wrong = ps.dxil[4..20].to_vec();
        wrong[0] ^= 1;
        for digest in [&[0u8; 16][..], &wrong] {
            let mut other = ps.clone();
            other.dxil[4..20].copy_from_slice(digest);
            assert!(
                host.pipeline(&vs, &other).is_err(),
                "digest {digest:02x?} accepted"
            );
        }
    }

    #[test]
    #[cfg(windows)]
    fn constant_color_validates() {
        let mut c = constant_color();
        let path = super::validator::Validator::default_path();
        let Ok(mut v) = super::validator::Validator::load(path.as_deref()) else {
            eprintln!("no dxil.dll; skipped");
            return;
        };
        let ours = c[4..20].to_vec();
        v.validate(&mut c).unwrap();
        assert_eq!(c[4..20], ours[..], "our hash differs from the validator's");
    }

    /// A pixel shader interpolating at sample positions (PERSP_SAMPLE
    /// barycentrics, `SPI_PS_INPUT_ADDR` bit 0) runs at sample frequency:
    /// DXC's PSV0 says so in PSInfo.SampleFrequency (runtime info byte 1)
    /// whenever an input is interpolated per sample.
    #[test]
    fn sample_interpolated_inputs_set_psv_sample_frequency() {
        let words = [
            0xC808_0000u32, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001,    // v_interp_p2_f32 v2, v1, attr0.x
            0xF800_180F,
            0x0202_0202, // exp mrt0, v2, v2, v2, v2 done vm
            0xBF81_0000,
        ];
        let psv_of = |input_addr: u32| {
            let native = super::NativeProgram {
                stage: super::HwStage::Ps,
                wave64: false,
                vgprs: 4,
                layout: vec![],
                used: vec![],
                io: crate::native::StageIo::Ps {
                    inputs: vec![crate::native::PsInput {
                        usage: crate::native::Usage::Generic,
                        row: 0,
                        mask: 0b1111,
                        attr: 0,
                        flat: false,
                        fp16: false,
                        pack2: false,
                        row2: 0,
                    }],
                    input_addr,
                    db_shader_control: 0,
                    patches: vec![],
                },
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let el = |name: &str, kind, usage| SigElement {
                name: name.into(),
                index: 0,
                kind,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage,
                half: false,
            };
            let isg1 = super::container::signature(&[el("TEXCOORD", 0, 0)], true);
            let osg1 = super::container::signature(&[el("SV_Target", 16, 15)], false);
            let bytes =
                crate::dxbc::build(&[(super::FourCC::ISG1, &isg1), (super::FourCC::OSG1, &osg1)]);
            let c = super::Container::parse(&bytes).unwrap();
            let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
            let st = crate::structure::structure(&p).unwrap();
            let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = crate::io::raise(&p, &native).unwrap();
            let out = super::emit(&c, &native, &p, &st, &io, &res).unwrap();
            // dxil.dll, where there is one, checks PSV0 against the module.
            #[cfg(windows)]
            if let Ok(mut v) = super::validator::Validator::load(
                super::validator::Validator::default_path().as_deref(),
            ) {
                v.validate(&mut out.dxil.clone()).unwrap();
            }
            let host = super::Container::parse(&out.dxil).unwrap();
            host.part(super::FourCC::PSV0).unwrap().data.to_vec()
        };
        // Runtime info starts after its size; PSInfo is {DepthOutput, SampleFrequency}.
        let center = psv_of(1 << 1);
        assert_eq!(center[4 + 1], 0, "center interpolation is per pixel");
        let sample = psv_of(1 << 0);
        assert_eq!(sample[4 + 1], 1, "PSInfo.SampleFrequency");
    }

    /// A pixel shader reading channel z of an input whose element starts at
    /// w. Looking the channel up subtracted the element's first channel
    /// before checking the channel lies in it, so in a build with overflow
    /// checks (tests, debug) any read below an element that starts at z or
    /// w panicked, whichever row it was in (found by random-input testing).
    #[test]
    fn reading_a_channel_below_an_input_element_does_not_underflow() {
        // v_interp_mov_f32 v3, p0, attr0.z; s_endpgm
        let words = [0xC80E_0202u32, 0xBF81_0000];
        let native = super::NativeProgram {
            stage: super::HwStage::Ps,
            wave64: false,
            vgprs: 4,
            layout: vec![],
            used: vec![],
            io: crate::native::StageIo::Ps {
                inputs: vec![crate::native::PsInput {
                    usage: crate::native::Usage::Generic,
                    row: 0,
                    mask: 0b1000,
                    attr: 0,
                    flat: false,
                    fp16: false,
                    pack2: false,
                    row2: 0,
                }],
                input_addr: 0,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let w_only = SigElement {
            name: "TEXCOORD".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 3,
            cols: 1,
            usage: 0,
            half: false,
        };
        let isg1 = super::container::signature(&[w_only], true);
        let bytes = crate::dxbc::build(&[(super::FourCC::ISG1, &isg1)]);
        let c = super::Container::parse(&bytes).unwrap();
        let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = crate::io::raise(&p, &native).unwrap();
        // Translated or refused with a reason; it must not panic.
        let _ = super::emit(&c, &native, &p, &st, &io, &res);
    }

    #[test]
    fn gpu_valu_div_f32_sequence_executes_on_gpu() {
        let words: &[u32] = &[
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
            0xF408_0302,
            0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
            0x340E_0083, // v_lshlrev_b32 v7, 3, v0
            0xE034_1000,
            0x8002_0107, // buffer_load_dwordx2 v[1:2], v7, s[8:11], 0 offen
            0xD56D_6A03,
            0x0406_0502, // v_div_scale_f32 v3, vcc_lo, v2, v2, v1
            0xD56D_1008,
            0x0406_0501, // v_div_scale_f32 v8, s16, v1, v2, v1
            0x7E08_5503, // v_rcp_f32 v4, v3
            0xD54B_0005,
            0x23CA_0903, // v_fma_f32 v5, -v3, v4, 1.0
            0xD54B_0004,
            0x0412_0905, // v_fma_f32 v4, v5, v4, v4
            0x100A_0908, // v_mul_f32 v5, v8, v4
            0xD54B_0006,
            0x2422_0B03, // v_fma_f32 v6, -v3, v5, v8
            0xD56F_0004,
            0x0416_0906, // v_div_fmas_f32 v4, v6, v4, v5
            0xD55F_0001,
            0x0406_0504, // v_div_fixup_f32 v1, v4, v2, v1
            0x340E_0082, // v_lshlrev_b32 v7, 2, v0
            0xE070_1000,
            0x8003_0107, // buffer_store_dword v1, v7, s[12:15], 0 offen
            0xBF81_0000, // s_endpgm
        ];
        let native = super::NativeProgram {
            stage: super::HwStage::Cs,
            wave64: false,
            vgprs: 9,
            layout: vec![
                crate::RootParam {
                    root: crate::RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                crate::RootParam {
                    root: crate::RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
            ],
            used: vec![
                crate::UsedResource {
                    kind: crate::ResourceType::Srv,
                    root: crate::RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 4,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                },
                crate::UsedResource {
                    kind: crate::ResourceType::Uav,
                    root: crate::RootType::Table,
                    table_offset_dwords: 8,
                    lower_bound: 0,
                    stride: 4,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                },
            ],
            io: crate::native::StageIo::Cs(crate::native::ComputeIo {
                rsrc2: 5 << 1,
                threads: [7, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = crate::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let res = crate::resource::track(&p, &native.layout, native.stage, None).unwrap();
        let io = crate::io::raise(&p, &native).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let l = super::lower::lower(&super::lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
            geometry: None,
        })
        .unwrap();
        let mut dxil = l.dxil;
        #[cfg(windows)]
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut dxil).unwrap();
        }
        #[cfg(windows)]
        if let Ok(host) = super::host::Host::new(false) {
            let cs = super::HostShader {
                stage: super::HwStage::Cs,
                dxil,
                user_data: l.user_data,
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_cbvs: l.root_cbvs,
                root_srvs: l.root_srvs,
                root_uavs: l.root_uavs,
                root_indexed_views: Vec::new(),
                record_srvs: Vec::new(),
                half_views: Vec::new(),
            };
            let (root, pso) = host.compute_pipeline(&cs).unwrap();
            let inputs: Vec<u32> = [
                7.0f32, 3.0, -1.0, 1e-40, 1.0, 1e35, 1e-35, 1e-36, 0.0, 0.0, -1.0, 0.0, -1e35, 1e35,
            ]
            .into_iter()
            .map(f32::to_bits)
            .collect();
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &super::host::Dispatch {
                        roots: vec![(0, super::host::Root::Constants(vec![0, 0, 0, 0, 0]))],
                        views: &[
                            super::host::View::Buffer {
                                data: &inputs,
                                stride: super::host::Stride::Raw,
                            },
                            super::host::View::RawUav(64),
                        ],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap();
            let got: Vec<f32> = out[0][..7].iter().copied().map(f32::from_bits).collect();
            assert!((got[0] - (7.0f32 / 3.0)).abs() < 1e-6, "got {:?}", got);
            assert_eq!(out[0][1], (-1.0f32 / 1e-40).to_bits());
            assert!(
                (got[2] - 1e-35).abs() <= 1e-40,
                "lane 2 got {:?} ({:#x})",
                got[2],
                out[0][2]
            );
            assert!(
                (got[3] - 10.0).abs() < 1e-5,
                "lane 3 got {:?} ({:#x})",
                got[3],
                out[0][3]
            );
            assert_eq!(out[0][4], 0xFFC0_0000);
            assert_eq!(out[0][5], (-1.0f32 / 0.0).to_bits());
            assert!(
                (got[6] - (-1.0)).abs() < 1e-6,
                "lane 6 got {:?} ({:#x})",
                got[6],
                out[0][6]
            );
        }
    }
}

#[cfg(test)]
mod atomic_tests {
    use super::*;
    use crate::native::{ComputeIo, RootParam, StageIo};

    #[test]
    fn heap_texture_atomic_widths() {
        // A synthetic compute shader loads a 2D UAV from a root table,
        // compares or adds at (0, 0), then uses the returned register(s).
        for (opcode, mask, wide) in [
            (16u32, 3, false),
            (16, 15, true),
            (17, 1, false),
            (17, 3, true),
        ] {
            let words = [
                0xBE81_0380, // s_mov_b32 s1, 0 (table address high)
                0xF40C_0200,
                0xFA00_0000, // s_load_dwordx8 s[8:15], s[0:1], 0
                0x7E00_0280,
                0x7E02_0280, // v0, v1 = coordinates
                0x7E04_0281,
                0x7E06_0282,
                0x7E08_0283,
                0x7E0A_0284, // v2..v5 = 1..4
                0xF000_2008 | opcode << 18 | mask << 8,
                0x0002_0200,
                // Use the old value in a second atomic at the same location.
                0xF044_0008 | (if wide { 3 } else { 1 }) << 8,
                0x0002_0200,
                0xBF81_0000,
            ];
            let native = NativeProgram {
                stage: HwStage::Cs,
                wave64: false,
                vgprs: 6,
                layout: vec![RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                }],
                used: vec![],
                io: StageIo::Cs(ComputeIo {
                    rsrc2: 2,
                    threads: [32, 1, 1],
                }),
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let p = ir::build(&native.code, false, native.vgprs).unwrap();
            let bytes = crate::dxbc::build(&[]);
            let shader = emit(
                &Container::parse(&bytes).unwrap(),
                &native,
                &p,
                &structure::structure(&p).unwrap(),
                &io::raise(&p, &native).unwrap(),
                &resource::track(&p, &native.layout, native.stage, None).unwrap(),
            )
            .unwrap();
            let container = Container::parse(&shader.dxil).unwrap();
            let features = u64::from_le_bytes(
                container
                    .part(FourCC::SFI0)
                    .unwrap()
                    .data
                    .try_into()
                    .unwrap(),
            );
            let required = 0x1040_8000; // heap atomics, typed atomics, Int64Ops
            assert_eq!(features & required, if wide { required } else { 0 });
            #[cfg(windows)]
            if let Ok(mut v) =
                validator::Validator::load(validator::Validator::default_path().as_deref())
            {
                v.validate(&mut shader.dxil.clone()).unwrap();
            }
        }
    }
}

#[cfg(test)]
mod barycentric_tests {
    use super::container::SigElement;
    use super::*;
    use crate::native::{PsInput, StageIo, Usage};

    /// `SPI_PS_INPUT_ADDR` bits: PERSP_CENTER, LINEAR_CENTER.
    const PERSP_CENTER: u32 = 1 << 1;
    const LINEAR_CENTER: u32 = 1 << 5;

    /// `exp mrt0, v<r>, v<r>, v<r>, v<r> done vm`.
    fn exp_mrt0(r: u32) -> [u32; 2] {
        [0xF800_180F, r * 0x0101_0101]
    }

    /// VOP2 `v_add_f32 v<dst>, v<a>, v<b>`.
    fn v_add_f32(dst: u32, a: u32, b: u32) -> u32 {
        3 << 25 | dst << 17 | b << 9 | (256 + a)
    }

    fn element(name: &str, kind: u8, row: u32) -> SigElement {
        SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp: 9,
            interp: 0,
            row: Some(row),
            col: 0,
            cols: 4,
            usage: 0,
            half: false,
        }
    }

    /// Translates a pixel program with the input VGPRs `input_addr`
    /// enables and one float4 TEXCOORD0 attribute (attr 0, row 0).
    fn pixel(words: &[u32], input_addr: u32) -> Result<HostShader, ShaderError> {
        pixel_inputs(words, input_addr, false)
    }

    /// As [`pixel`], with TEXCOORD0 16-bit (`fp16`) or 32-bit.
    fn pixel_inputs(words: &[u32], input_addr: u32, fp16: bool) -> Result<HostShader, ShaderError> {
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: StageIo::Ps {
                inputs: vec![PsInput {
                    usage: Usage::Generic,
                    row: 0,
                    mask: 0b1111,
                    attr: 0,
                    flat: false,
                    fp16,
                    pack2: false,
                    row2: 0,
                }],
                input_addr,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let mut target = element("SV_Target", 16, 0);
        target.usage = 15;
        let mut texcoord = element("TEXCOORD", 0, 0);
        texcoord.half = fp16;
        let isg1 = container::signature(&[texcoord], true);
        let osg1 = container::signature(&[target], false);
        let bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
        let res = resource::track(&p, &native.layout, native.stage, None)?;
        let io = io::raise(&p, &native)?;
        let st = structure::structure(&p)?;
        emit(&c, &native, &p, &st, &io, &res)
    }

    /// The translation's `SFI0` features and `ISG1` rows.
    fn parts(shader: &HostShader) -> (u64, Vec<SigElement>) {
        let c = Container::parse(&shader.dxil).unwrap();
        let sfi0 = c.part(FourCC::SFI0).unwrap().data.try_into().unwrap();
        (
            u64::from_le_bytes(sfi0),
            signature(c.part(FourCC::ISG1).unwrap().data).unwrap(),
        )
    }

    fn validate(shader: &HostShader) {
        #[cfg(windows)]
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            v.validate(&mut shader.dxil.clone()).unwrap();
        }
        let _ = shader;
    }

    /// Custom interpolation reads I and J (v0, v1 with PERSP_CENTER) as
    /// plain floats: they are channels y and z of `SV_Barycentrics`, the
    /// weights of vertices 1 and 2.
    #[test]
    fn barycentrics_read_as_values_are_sv_barycentrics() {
        let [e0, e1] = exp_mrt0(2);
        let words = [v_add_f32(2, 0, 1), e0, e1, 0xBF81_0000];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let (features, inputs) = parts(&shader);
        assert_ne!(features & 0x2_0000, 0, "no Barycentrics feature");
        let bary: Vec<_> = inputs.iter().filter(|e| e.kind == 28).collect();
        assert_eq!(bary.len(), 1, "{inputs:?}");
        assert_eq!((bary[0].index, bary[0].col, bary[0].cols), (0, 0, 3));
        // Not packed: the validator wants packing location -1.
        assert_eq!(bary[0].row, None);
        // Only y and z (I and J) are read.
        let isg1 = Container::parse(&shader.dxil).unwrap();
        let isg1 = isg1.part(FourCC::ISG1).unwrap().data;
        let rw: Vec<u8> = (0..2).map(|k| isg1[8 + 32 * k + 25]).collect();
        assert!(rw.contains(&0b110), "{rw:?}");
        validate(&shader);
    }

    /// Two kinds of barycentrics read directly: one element per mode.
    #[test]
    fn two_barycentric_modes_get_two_elements() {
        // v0-v1 perspective i, j; v2-v3 linear i, j.
        let [e0, e1] = exp_mrt0(4);
        let words = [v_add_f32(4, 0, 3), e0, e1, 0xBF81_0000];
        let shader = pixel(&words, PERSP_CENTER | LINEAR_CENTER).unwrap();
        let (_, inputs) = parts(&shader);
        let mut indices: Vec<u32> = inputs
            .iter()
            .filter(|e| e.kind == 28)
            .map(|e| e.index)
            .collect();
        indices.sort();
        assert_eq!(indices, [0, 1], "{inputs:?}");
        validate(&shader);
    }

    /// I and J only fed to `v_interp_*` stay host interpolation: no
    /// barycentrics are declared.
    #[test]
    fn interpolation_alone_declares_no_barycentrics() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
            e0,
            e1,
            0xBF81_0000,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let (features, inputs) = parts(&shader);
        assert_eq!(features & 0x2_0000, 0);
        assert!(inputs.iter().all(|e| e.kind != 28), "{inputs:?}");
        validate(&shader);
    }

    /// Both: the attribute is interpolated and J is used as a value.
    #[test]
    fn interpolation_and_a_barycentric_value_together() {
        let [e0, e1] = exp_mrt0(3);
        let words = [
            0xC808_0000,        // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001,        // v_interp_p2_f32 v2, v1, attr0.x
            v_add_f32(3, 2, 1), // v3 = attribute + j
            e0,
            e1,
            0xBF81_0000,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let (features, inputs) = parts(&shader);
        assert_ne!(features & 0x2_0000, 0);
        assert_eq!(inputs.iter().filter(|e| e.kind == 28).count(), 1);
        validate(&shader);
    }
    /// The `PSV0` interpolation mode of TEXCOORD0 (row 0, x-w, float).
    fn texcoord_mode(shader: &HostShader) -> u8 {
        let c = Container::parse(&shader.dxil).unwrap();
        let psv = c.part(FourCC::PSV0).unwrap().data;
        let row = [1, 0, 0x44, 0, 3];
        let at = psv.windows(5).position(|w| w == row).unwrap();
        psv[at + 5]
    }

    const S_ENDPGM: u32 = 0xBF81_0000;

    /// An interpolation whose i is computed (`v_mul_f32 v3, 0.5, v0`) reads
    /// the attribute's vertices: TEXCOORD0 becomes constant, read with
    /// `attributeAtVertex`; i and j are `SV_Barycentrics` values.
    #[test]
    fn computed_barycentrics_read_the_vertices() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0x1006_00F0, // v_mul_f32 v3, 0.5, v0
            0xC808_0003, // v_interp_p1_f32 v2, v3, attr0.x
            0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
            e0,
            e1,
            S_ENDPGM,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let (features, inputs) = parts(&shader);
        assert_ne!(features & 0x2_0000, 0, "no Barycentrics feature");
        assert_eq!(inputs.iter().filter(|e| e.kind == 28).count(), 1);
        assert_eq!(texcoord_mode(&shader), 1);
        validate(&shader);
    }

    /// Weights from constants alone: the vertices, no `SV_Barycentrics`.
    #[test]
    fn constant_weights_need_no_barycentrics() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0x7E06_02F0, // v_mov_b32 v3, 0.5
            0xC808_0003, // v_interp_p1_f32 v2, v3, attr0.x
            0xC809_0003, // v_interp_p2_f32 v2, v3, attr0.x
            e0,
            e1,
            S_ENDPGM,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let (features, inputs) = parts(&shader);
        assert_ne!(features & 0x2_0000, 0, "no Barycentrics feature");
        assert!(inputs.iter().all(|e| e.kind != 28), "{inputs:?}");
        assert_eq!(texcoord_mode(&shader), 1);
        validate(&shader);
    }

    /// The same attribute interpolated with the loaded i and j and with a
    /// computed j: both from its vertices, the first weighed with
    /// `SV_Barycentrics`.
    #[test]
    fn computed_and_loaded_barycentrics_on_one_attribute() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0xC810_0100, // v_interp_p1_f32 v4, v0, attr0.y
            0xC811_0101, // v_interp_p2_f32 v4, v1, attr0.y
            0x1006_02F0, // v_mul_f32 v3, 0.5, v1
            0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0003, // v_interp_p2_f32 v2, v3, attr0.x
            v_add_f32(2, 2, 4),
            e0,
            e1,
            S_ENDPGM,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let (_, inputs) = parts(&shader);
        assert_eq!(inputs.iter().filter(|e| e.kind == 28).count(), 1);
        assert_eq!(texcoord_mode(&shader), 1);
        validate(&shader);
    }

    /// A 16-bit interpolation's first half (`v_interp_p1ll_f16`) leaves its
    /// f32 result in a register the second half does not write; the compiler
    /// then reuses that register for an f16 (`v_fma_mixlo_f16`), keeping the
    /// dead high half. PS_DeferredTextured and the vehicle-livery deferred
    /// programs do this: the kept half must not stop the program.
    #[test]
    fn half_write_over_a_first_half_of_an_interpolation() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0xD742_0008,
            0x0002_0000, // v_interp_p1ll_f16 v8, v0, attr0.x
            0xD75A_0009,
            0x0422_0200, // v_interp_p2_f16 v9, v1, attr0.x, v8
            0xCC21_0008,
            0x0A01_E509, // v_fma_mixlo_f16 v8, sel_lo(v9), 1.0, 0
            0x7E04_1708, // v_cvt_f32_f16 v2, v8
            e0,
            e1,
            S_ENDPGM,
        ];
        let shader = pixel_inputs(&words, PERSP_CENTER, true).unwrap();
        validate(&shader);
        // A first half read whole: since the fork's a803c87 merge
        // (`VICTORY_FIRST_HALF`, on unless `=0`) it is read as data, and the
        // program translates.
        let [e0, e1] = exp_mrt0(8);
        let words = [
            0xD742_0008,
            0x0002_0000, // v_interp_p1ll_f16 v8, v0, attr0.x
            0xD75A_0009,
            0x0422_0200, // v_interp_p2_f16 v9, v1, attr0.x, v8
            e0,
            e1,
            S_ENDPGM,
        ];
        if std::env::var_os("VICTORY_FIRST_HALF").is_none_or(|v| v != "0") {
            validate(&pixel_inputs(&words, PERSP_CENTER, true).unwrap());
        } else {
            assert!(pixel_inputs(&words, PERSP_CENTER, true).is_err());
        }
    }

    /// `v_interp_p2_f16` with op_sel[3] (VOP3 bit 14) writes the high half of
    /// its destination and keeps the low half (dagorhir 2a22c234): the low
    /// half read after it is not the interpolation, so the two translate
    /// differently, and both validate.
    #[test]
    fn interp_p2_f16_op_sel_writes_the_high_half() {
        let [e0, e1] = exp_mrt0(2);
        let program = |opsel_hi_dst: bool| {
            [
                0xD742_0008,
                0x0002_0000, // v_interp_p1ll_f16 v8, v0, attr0.x
                0xD75A_0009 | if opsel_hi_dst { 0x4000 } else { 0 },
                0x0422_0200, // v_interp_p2_f16 v9, v1, attr0.x, v8 [op_sel:[0,0,0,1]]
                0x7E04_1709, // v_cvt_f32_f16 v2, v9 (the low half)
                e0,
                e1,
                S_ENDPGM,
            ]
        };
        let low = pixel_inputs(&program(false), PERSP_CENTER, true).unwrap();
        let high = pixel_inputs(&program(true), PERSP_CENTER, true).unwrap();
        validate(&low);
        validate(&high);
        assert_ne!(
            low.dxil, high.dxil,
            "op_sel[3] must change where the result goes"
        );
    }

    /// P10 of an attribute the program interpolates is P1 - P0.
    #[test]
    fn p10_of_an_interpolated_attribute() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
            0xC812_0000, // v_interp_mov_f32 v4, p10, attr0.x
            v_add_f32(2, 2, 4),
            e0,
            e1,
            S_ENDPGM,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        assert_eq!(texcoord_mode(&shader), 1);
        validate(&shader);
        // Alone, what the hardware holds is not known.
        let [e0, e1] = exp_mrt0(4);
        let words = [0xC812_0000, e0, e1, S_ENDPGM];
        assert!(pixel(&words, PERSP_CENTER).is_err());
    }
}

#[cfg(test)]
mod signature_tests {
    use super::container::{self, Psv, SigElement};
    use super::*;
    use crate::native::{StageIo, Usage, VsOutput};

    fn element(name: &str, index: u32, kind: u8, comp: u8, row: u32, col: u8) -> SigElement {
        SigElement {
            name: name.into(),
            index,
            kind,
            comp,
            interp: 0,
            row: Some(row),
            col,
            cols: if kind == 3 { 4 } else { 1 },
            usage: 0,
            half: false,
        }
    }

    /// The console's vertex outputs: a nointerpolation float in column 1 of
    /// row 0 (element 0) and an integer in column 0 (element 1), as the
    /// title packs them; the position in row 1.
    fn outputs() -> Vec<SigElement> {
        let mut flat = element("TEXCOORD", 2, 0, 9, 0, 1);
        flat.interp = 1;
        let mut int = element("TEXCOORD", 14, 0, 5, 0, 0);
        int.interp = 1;
        let mut pos = element("SV_Position", 0, 3, 9, 1, 0);
        pos.interp = 4;
        vec![flat, int, pos]
    }

    /// The console's `PSV0` for a vertex program with `outputs`.
    fn psv(outputs: &[SigElement]) -> Vec<u8> {
        container::psv(&Psv {
            stage: 1,
            flag: true,
            inputs: &[],
            outputs,
            prims: &[],
            mesh: None,
            geometry: None,
            bindings: &[],
            threads: [0; 3],
            wave_size: None,
            entry_name: false,
        })
    }

    /// Translates a vertex program exporting v1 to row 0 (x, y) and v4 to
    /// the position, with the console's `OSG1` of [`outputs`] and, with
    /// `modes`, its `PSV0`.
    fn vertex(modes: bool) -> HostShader {
        let words: &[u32] = &[
            0xF800_08CF,
            0x0404_0404, // exp pos0 v4, v4, v4, v4 done
            0xF800_0203,
            0x0101_0101, // exp param0 v1, v1, off, off
            0xBF81_0000, // s_endpgm
        ];
        let native = NativeProgram {
            stage: HwStage::Vs,
            wave64: false,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: StageIo::Vs {
                inputs: vec![],
                outputs: vec![VsOutput {
                    usage: Usage::Generic,
                    row: 0,
                    param: 0,
                    fp16: false,
                    pack2: false,
                }],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let mut els = outputs();
        let osg1 = container::signature(&els, false);
        let psv0 = psv(&els);
        let mut parts = vec![(FourCC::OSG1, &osg1[..])];
        if modes {
            parts.push((FourCC::PSV0, &psv0[..]));
        }
        let bytes = crate::dxbc::build(&parts);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, None).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let st = structure::structure(&p).unwrap();
        els.clear();
        emit(&c, &native, &p, &st, &io, &res).unwrap()
    }

    /// The modes the console's `PSV0` declares are read back per element.
    #[test]
    fn console_modes_come_from_psv0() {
        let els = outputs();
        let modes = console_modes(&psv(&els)).unwrap();
        assert!(modes[0].is_empty() && modes[2].is_empty());
        for e in &els {
            assert_eq!(console_mode(&modes[1], e), Some(e.interp), "{}", e.name);
        }
        let mut other = els[0].clone();
        other.index = 3;
        assert_eq!(console_mode(&modes[1], &other), None);
    }

    /// A float the console declares nointerpolation, packed into a row
    /// with an integer, keeps the console's mode: as linear (the default
    /// for floats) the validator refused the row.
    #[test]
    fn a_vertex_output_takes_the_consoles_mode() {
        let shader = vertex(true);
        let c = Container::parse(&shader.dxil).unwrap();
        let modes = console_modes(c.part(FourCC::PSV0).unwrap().data).unwrap();
        let flat = &outputs()[0];
        assert_eq!(console_mode(&modes[1], flat), Some(1));
        #[cfg(windows)]
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            v.validate(&mut shader.dxil.clone()).unwrap();
            // Without the console's modes the row mixes two.
            let e = v.validate(&mut vertex(false).dxil.clone()).unwrap_err();
            assert!(e.contains("interpolation mode"), "{e}");
        }
    }

    /// Elements sharing a register follow in element order in `OSG1`
    /// (by their names' offsets, as the validator sorts them), not by
    /// column.
    #[test]
    fn rows_sharing_a_register_follow_element_order() {
        let part = container::signature(&outputs(), false);
        let rows = signature(&part).unwrap();
        let names: Vec<(u32, u8)> = rows.iter().map(|e| (e.index, e.col)).collect();
        assert_eq!(names, vec![(2, 1), (14, 0), (0, 0)]);
    }

    /// An unread element takes the mode of the read ones packed into its
    /// row; one in a row whose read elements disagree, or that no element
    /// reads, keeps its own.
    #[test]
    fn unread_elements_take_their_rows_mode() {
        let mut weighed = element("TEXCOORD", 1, 0, 9, 2, 0);
        weighed.cols = 3;
        weighed.interp = 1;
        weighed.usage = 0b111;
        let mut unread = element("TEXCOORD", 4, 0, 9, 2, 3);
        unread.interp = 2;
        let mut alone = element("TEXCOORD", 5, 0, 9, 3, 0);
        alone.interp = 2;
        let mut els = vec![weighed, unread, alone];
        container::settle_row_modes(&mut els);
        assert_eq!(els.iter().map(|e| e.interp).collect::<Vec<_>>(), [1, 1, 2]);
    }
}
