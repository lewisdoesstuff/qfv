//! DXIL -> SPIR-V through dxil-spirv's C library (HansKristian-Work/dxil-spirv
//! b540c8a2, MIT; `dxil-spirv-c-shared.dll`, built from source on t3, see
//! victory-notes/vk/M0-2026-12-02.md), loaded at run time from
//! `VICTORY_DXIL_SPIRV` (a path to the library) or from beside the executable
//! (`libdxil-spirv-c-shared.so` on Linux, built natively on t3).
//!
//! The resource interface is OURS, set by explicit remap callbacks (the
//! library's CLI defaults are not used):
//! - user data (`b0` in USER_DATA_SPACE) -> push constants, after the root
//!   descriptors: a stage's part of the push block, at
//!   [`RootLayout::push_base`], is `[u64 address; root views][u32; user
//!   data]`, then one zero word if it has static samplers;
//! - root CBV/SRV/UAV (`b/t/u<i>` in ROOT_CBV_SPACE) -> device addresses in
//!   the push block, in [`RootLayout::root_views`] order;
//! - the SM 6.6 view heap (ResourceDescriptorHeap) -> set [`HEAP_SET`]
//!   binding 0, one mutable descriptor array (raw/structured buffers as
//!   SSBOs, typed buffers as texel buffers, textures as images, CBVs as UBOs);
//! - the sampler heap -> set [`SAMPLER_HEAP_SET`] binding 0;
//! - immediate samplers `s<n>` in SAMPLER_SPACE -> fixed slots of the
//!   sampler heap ([`RootLayout::static_samplers`]; review D2), so no
//!   pipeline layout depends on them.
//!
//! **Per-stage push parts** (task 2). dxil-spirv puts every root
//! descriptor at the start of the push block and the root constants after
//! them. A stage whose part starts at `push_base` gets `push_base / 8`
//! padding root descriptors ahead of its own, so its addresses land at
//! `push_base` and its user data right after them: the [`StagePush`] layout
//! (`shader/pipeline.rs`) with nothing moved at record time.
//!
//! **Static samplers** (task 2). dxil-spirv places a register binding in a
//! heap only as `push[root constant] + heap_root_offset`; it has no
//! constant-only form for a register (only SM 6.6 heap handles, which take
//! no offset). So a stage with static samplers has one more root constant
//! after its user data, the **static base word**, which the recorder
//! always writes as 0. Each `s<n>` reads `0 + slot`, where the slot is its
//! entry in `static_samplers`. A register not in the list fails the
//! conversion.
//!
//! [`StagePush`]: crate::shader::pipeline::StagePush
//!
//! M0 conditions 3-4 are converter options here: no compute derivatives in
//! mesh/task shaders (`meshAndTaskShaderDerivatives` is false on 621.40), and
//! no f64 DenormPreserve (`shaderDenormPreserveFloat64` is false).
//!
//! Owner: vk-lead (the binding model is a hard seam). Thread use: one
//! [`Library`] per process; [`Library::convert`] is safe from many threads
//! (the library keeps per-thread allocator contexts, begun here).

use std::ffi::c_void;
use std::path::{Path, PathBuf};

/// Descriptor set of the view heap (set 0 binding 0).
pub const HEAP_SET: u32 = 0;
/// Descriptor set of the sampler heap (binding 0), static samplers included.
pub const SAMPLER_HEAP_SET: u32 = 1;

/// victory-shader's register spaces (victory_shader::emit::shader.rs; kept
/// as numbers so this crate does not depend on the translator).
pub const USER_DATA_SPACE: u32 = 0;
pub const SAMPLER_SPACE: u32 = 0;
pub const ROOT_CBV_SPACE: u32 = 1;

/// The pipeline stage a DXIL program is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    Vertex,
    Pixel,
    Compute,
    Geometry,
    Mesh,
    Amplification,
}

/// A root view kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RootViewKind {
    Cbv,
    Srv,
    Uav,
}

/// What the translated program expects outside the heap.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RootLayout {
    /// User-data dwords (push constants after the root descriptors).
    pub user_data_words: u32,
    /// Root views by (register in ROOT_CBV_SPACE, kind); position = its
    /// index among the push block's addresses.
    pub root_views: Vec<(u32, RootViewKind)>,
    /// Byte offset of this stage's part of the pipeline's push block (review
    /// D2: VS/MS, GS and PS each have their own user data and root views in
    /// one 256-byte block; compute: 0). A multiple of 8. Applied by the
    /// remap as padding root descriptors (module doc).
    pub push_base: u32,
    /// The program's static samplers as `(D3D register, sampler-heap slot)`
    /// (they are entries of the sampler heap, so layouts don't depend on
    /// them). The slots must be the same from run to run, or the
    /// translation cache misses: `SamplerHeap` keeps its assignment on disk
    /// (re-review C-new-4). Non-empty: the stage's part ends with the
    /// static base word (module doc).
    pub static_samplers: Vec<(u32, u32)>,
    /// D3 (main, 12-02): bit `i` set = root view `i` (an SRV or UAV; a CBV's
    /// bit is ignored) is the title's, read through a bounded storage-buffer
    /// descriptor at set [`ROOT_VIEW_SET`] binding = its root descriptor
    /// index, with robustBufferAccess2 (zeros past the view's end). Its push
    /// slot stays (unused by the program). Clear bits stay device addresses.
    pub bounded: u32,
}

/// The set of bounded root views (D3): one storage-buffer binding per root
/// descriptor index of the pipeline's push block (256 bytes / 8).
pub const ROOT_VIEW_SET: u32 = 2;
pub const ROOT_VIEW_BINDINGS: u32 = 32;

impl RootLayout {
    /// The layout dxil-spirv translates a title program for (frontend
    /// surface E5): its user data (at least one word), then its root views
    /// by (register, kind), as victory-shader's host side orders them
    /// (`host::root_signature_for`). `bounded`: the title's root SRV/UAVs
    /// read through bounded descriptors (D3, main 12-02); every one of them
    /// then sets its bit.
    pub fn for_title(
        root_cbvs: &[u8],
        root_srvs: &[u8],
        root_uavs: &[u8],
        user_data_words: u32,
        bounded: bool,
    ) -> RootLayout {
        let mut views: Vec<(u32, RootViewKind)> = root_cbvs
            .iter()
            .map(|&r| (u32::from(r), RootViewKind::Cbv))
            .chain(root_srvs.iter().map(|&r| (u32::from(r), RootViewKind::Srv)))
            .chain(root_uavs.iter().map(|&r| (u32::from(r), RootViewKind::Uav)))
            .collect();
        views.sort_unstable();
        views.dedup();
        let mut root = RootLayout {
            user_data_words: user_data_words.max(1),
            root_views: views,
            ..Default::default()
        };
        if bounded {
            root.bounded = u32::MAX;
            root.bounded = root.bounded_views();
        }
        root
    }

    /// Whether the stage reads a bounded root view: it is made robust
    /// (`VK_EXT_pipeline_robustness`, storage buffers), every other stage
    /// has robustness disabled.
    pub fn robust(&self) -> bool {
        self.bounded_views() != 0
    }

    /// `bounded` with only the bits of SRV/UAV root views that exist.
    pub fn bounded_views(&self) -> u32 {
        self.root_views
            .iter()
            .enumerate()
            .filter(|&(i, &(_, k))| {
                k != RootViewKind::Cbv && i < 32 && self.bounded & (1 << i) != 0
            })
            .fold(0, |m, (i, _)| m | 1 << i)
    }

    /// Bytes of this stage's part of the push block (from `push_base`):
    /// addresses, user data, then the static base word if any.
    pub fn push_bytes(&self) -> u32 {
        match self.bda_header_at() {
            // The header pointer follows (8 bytes, 8-aligned).
            Some(at) => at + 8,
            None => self.root_views.len() as u32 * 8 + self.root_constant_words() * 4,
        }
    }

    /// Stage 4A Phase 2 (`VICTORY_VK_BDA_RECORDS=1`): byte offset from
    /// `push_base` of the 8-byte device address of the record header, on the
    /// first 8-aligned byte after the stage's words (as `victory-shader`'s
    /// `bda_header_push_word` counts it); `None` when the mode is off.
    pub fn bda_header_at(&self) -> Option<u32> {
        crate::bda::enabled().then(|| {
            (self.root_views.len() as u32 * 8 + self.root_constant_words() * 4).next_multiple_of(8)
        })
    }

    /// The root constants dxil-spirv is told about: the user data, plus the
    /// static base word when there are static samplers.
    pub fn root_constant_words(&self) -> u32 {
        self.user_data_words + u32::from(!self.static_samplers.is_empty())
    }

    /// Byte offset of the static base word from `push_base` (the recorder
    /// writes 0 there); `None` without static samplers.
    pub fn static_base_at(&self) -> Option<u32> {
        (!self.static_samplers.is_empty())
            .then(|| self.root_views.len() as u32 * 8 + self.user_data_words * 4)
    }

    /// Every field, in a fixed byte form, for cache keys. The destructuring
    /// below names every field, so a new field doesn't compile until it is
    /// added here (and the cache can't serve stale translations).
    pub fn key_bytes(&self) -> Vec<u8> {
        let RootLayout {
            user_data_words,
            root_views,
            push_base,
            static_samplers,
            bounded,
        } = self;
        // /2: push padding and static samplers in the sampler heap (task 2).
        // /3: bounded root views (D3).
        // /4: typed heap buffers read the texel array (r1v), with the switch.
        // /5: heap CBVs as SSBOs (VICTORY_VK_CBV_SSBO), with the switch.
        // /6: heap textures read the image array (r1w), with the switch.
        let mut out = b"RootLayout/6".to_vec();
        let mut put = |w: u32| out.extend_from_slice(&w.to_le_bytes());
        put(u32::from(crate::desc::texel_array()));
        put(u32::from(crate::desc::image_array()));
        put(u32::from(crate::desc::cbv_ssbo()));
        put(*user_data_words);
        put(*push_base);
        put(root_views.len() as u32);
        for &(reg, kind) in root_views {
            put(reg);
            put(kind as u32);
        }
        put(static_samplers.len() as u32);
        for &(reg, slot) in static_samplers {
            put(reg);
            put(slot);
        }
        put(*bounded);
        if crate::bda::enabled() {
            // Stage 4A Phase 2: heap buffers/CBVs decode records on the card
            // and the push block carries the header pointer.
            out.extend_from_slice(b"bda-rec-v1");
        }
        out
    }
}

/// Device facts the translation depends on.
#[derive(Clone, Copy, Debug)]
pub struct Target {
    pub subgroup_min: u32,
    pub subgroup_max: u32,
    pub f16_denorm_preserve: bool,
    pub f64_denorm_preserve: bool,
    pub compute_derivatives_khr: bool,
    pub barycentric_khr: bool,
}

impl Target {
    /// Every field, in a fixed byte form, for cache keys (as
    /// [`RootLayout::key_bytes`]).
    pub fn key_bytes(&self) -> Vec<u8> {
        let Target {
            subgroup_min,
            subgroup_max,
            f16_denorm_preserve,
            f64_denorm_preserve,
            compute_derivatives_khr,
            barycentric_khr,
        } = self;
        let mut out = b"Target/1".to_vec();
        for w in [
            *subgroup_min,
            *subgroup_max,
            *f16_denorm_preserve as u32,
            *f64_denorm_preserve as u32,
            *compute_derivatives_khr as u32,
            *barycentric_khr as u32,
        ] {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}

impl Default for Target {
    /// RTX 5070 Ti, driver 621.40 (M0).
    fn default() -> Self {
        Target {
            subgroup_min: 32,
            subgroup_max: 32,
            f16_denorm_preserve: true,
            f64_denorm_preserve: false,
            compute_derivatives_khr: true,
            barycentric_khr: true,
        }
    }
}

// --- the C ABI (dxil_spirv_c.h, API 2.79) -------------------------------------------------------------

type Bool = u8;
type Res = i32;
type ParsedBlob = *mut c_void;
type Converter = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct D3dBinding {
    stage: u32,
    kind: u32,
    resource_index: u32,
    register_space: u32,
    register_index: u32,
    range_size: u32,
    alignment: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Bindless {
    heap_root_offset: u32,
    use_heap: Bool,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkBinding {
    set: u32,
    binding: u32,
    /// Union: root_constant_index / input_attachment_index.
    root_constant_index: u32,
    bindless: Bindless,
    descriptor_type: u32,
}

#[repr(C)]
struct UavD3dBinding {
    d3d: D3dBinding,
    has_counter: Bool,
}

#[repr(C)]
struct SrvVkBinding {
    buffer: VkBinding,
    offset: VkBinding,
}

#[repr(C)]
struct UavVkBinding {
    buffer: VkBinding,
    counter: VkBinding,
    offset: VkBinding,
}

#[repr(C)]
struct CbvVkBinding {
    /// Union: uniform_binding / push_constant.offset_in_words (first word).
    vulkan: VkBinding,
    push_constant: Bool,
}

#[repr(C)]
struct Compiled {
    data: *const c_void,
    size: usize,
}

const _: () = assert!(size_of::<VkBinding>() == 24);
const _: () = assert!(size_of::<CbvVkBinding>() == 28);
const _: () = assert!(size_of::<D3dBinding>() == 28);

/// dxil-spirv's `DXIL_SPV_RESOURCE_KIND_TYPED_BUFFER`.
const KIND_TYPED_BUFFER: u32 = 10;
const KIND_RAW: u32 = 11;
const KIND_STRUCTURED: u32 = 12;
const KIND_AS: u32 = 16;
const DESC_IDENTITY: u32 = 0;
const DESC_SSBO: u32 = 1;
const DESC_BDA: u32 = 3;

// Options (dxil_spv_option).
const OPT_DEMOTE: u32 = 1;
const OPT_BINDLESS_CBV_SSBO_EMULATION: u32 = 6;
const OPT_PHYSICAL_STORAGE_BUFFER: u32 = 7;
const OPT_SSBO_ALIGNMENT: u32 = 9;
const OPT_TYPED_UAV_READ_WITHOUT_FORMAT: u32 = 10;
const OPT_SCALAR_BLOCK_LAYOUT: u32 = 20;
const OPT_BARYCENTRIC_KHR: u32 = 21;
const OPT_DENORM_PRESERVE_SUPPORT: u32 = 26;
const OPT_SUBGROUP_PROPERTIES: u32 = 34;
const OPT_COMPUTE_SHADER_DERIVATIVES: u32 = 40;
const OPT_INVARIANT_POSITION: u32 = 19;
const OPT_SSBO_ADDRESSING_BEHAVIOR: u32 = 52;
const OPT_CONSERVATIVE_SSBO_VECTORIZATION: u32 = 56;

/// The options vkd3d-proton sets that we did not (main 12-03, the options
/// review `vk/REVIEW-dxil-spirv-options-1203.md`), by dxil-spirv option
/// number: `VICTORY_VK_DXS_EXTRA`, a comma list (default `56,19,52`; empty
/// for none). 56 conservative SSBO vectorisation (vkd3d-proton on NVIDIA: no
/// vector loads that assume a 16-aligned base), 19 invariant position (the
/// depth of a pass and its prepass agree), 52 SSBO and raw access chain
/// offsets wrap at 32 bits before robustness. The set keys the SPIR-V cache
/// ([`extra_options_key`]).
pub fn extra_options() -> &'static [u32] {
    static SET: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    SET.get_or_init(|| {
        let v = std::env::var("VICTORY_VK_DXS_EXTRA").unwrap_or_else(|_| "56,19,52".into());
        let mut set: Vec<u32> = v
            .split(',')
            .filter_map(|s| s.trim().parse().ok())
            .filter(|n| {
                matches!(
                    *n,
                    OPT_INVARIANT_POSITION
                        | OPT_SSBO_ADDRESSING_BEHAVIOR
                        | OPT_CONSERVATIVE_SSBO_VECTORIZATION
                )
            })
            .collect();
        set.sort_unstable();
        set.dedup();
        set
    })
}

/// [`extra_options`] for the cache key: `extra=19,52,56`.
pub fn extra_options_key() -> &'static str {
    static KEY: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    KEY.get_or_init(|| {
        let v: Vec<String> = extra_options().iter().map(u32::to_string).collect();
        format!("extra={}", v.join(","))
    })
}

#[repr(C)]
struct OptBool {
    ty: u32,
    value: Bool,
}
#[repr(C)]
struct OptBool2 {
    ty: u32,
    a: Bool,
    b: Bool,
}
#[repr(C)]
struct OptU32 {
    ty: u32,
    value: u32,
}
#[repr(C)]
struct OptU32x2 {
    ty: u32,
    a: u32,
    b: u32,
}

type SrvCb = unsafe extern "C" fn(*mut c_void, *const D3dBinding, *mut SrvVkBinding) -> Bool;
type SamplerCb = unsafe extern "C" fn(*mut c_void, *const D3dBinding, *mut VkBinding) -> Bool;
type UavCb = unsafe extern "C" fn(*mut c_void, *const UavD3dBinding, *mut UavVkBinding) -> Bool;
type CbvCb = unsafe extern "C" fn(*mut c_void, *const D3dBinding, *mut CbvVkBinding) -> Bool;

struct Api {
    parse: unsafe extern "C" fn(*const c_void, usize, *mut ParsedBlob) -> Res,
    blob_free: unsafe extern "C" fn(ParsedBlob),
    create: unsafe extern "C" fn(ParsedBlob, *mut Converter) -> Res,
    free: unsafe extern "C" fn(Converter),
    srv: unsafe extern "C" fn(Converter, SrvCb, *mut c_void),
    sampler: unsafe extern "C" fn(Converter, SamplerCb, *mut c_void),
    uav: unsafe extern "C" fn(Converter, UavCb, *mut c_void),
    cbv: unsafe extern "C" fn(Converter, CbvCb, *mut c_void),
    words: unsafe extern "C" fn(Converter, u32),
    descriptors: unsafe extern "C" fn(Converter, u32),
    option: unsafe extern "C" fn(Converter, *const c_void) -> Res,
    run: unsafe extern "C" fn(Converter) -> Res,
    compiled: unsafe extern "C" fn(Converter, *mut Compiled) -> Res,
    wave_size: unsafe extern "C" fn(Converter, *mut u32) -> Res,
    thread_begin: unsafe extern "C" fn(),
    thread_end: unsafe extern "C" fn(),
}

/// The loaded library.
pub struct Library {
    _lib: libloading::Library,
    api: Api,
    pub path: PathBuf,
}

/// Where the DLL is looked for: `VICTORY_DXIL_SPIRV`, else beside the exe.
pub fn default_path() -> PathBuf {
    if let Some(p) = std::env::var_os("VICTORY_DXIL_SPIRV") {
        return p.into();
    }
    let name = if cfg!(windows) {
        "dxil-spirv-c-shared.dll"
    } else {
        "libdxil-spirv-c-shared.so"
    };
    std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(|d| d.join(name)))
        .unwrap_or_else(|| name.into())
}

impl Library {
    /// The process's library from [`default_path`], loaded once and kept.
    pub fn shared() -> Result<&'static Library, String> {
        static LIB: std::sync::OnceLock<Result<Library, String>> = std::sync::OnceLock::new();
        LIB.get_or_init(|| Library::load(&default_path()))
            .as_ref()
            .map_err(Clone::clone)
    }

    pub fn load(path: &Path) -> Result<Library, String> {
        // SAFETY: loading dxil-spirv's C library (built by us from audited source); its
        // initialisers only set up allocators.
        let lib = unsafe { libloading::Library::new(path) }
            .map_err(|e| format!("{}: {e}", path.display()))?;
        macro_rules! sym {
            ($name:literal) => {
                // SAFETY: the symbol has the C signature of dxil_spirv_c.h (API 2.79).
                *unsafe { lib.get($name) }
                    .map_err(|e| format!("{}: {e}", String::from_utf8_lossy($name)))?
            };
        }
        let api = Api {
            parse: sym!(b"dxil_spv_parse_dxil_blob"),
            blob_free: sym!(b"dxil_spv_parsed_blob_free"),
            create: sym!(b"dxil_spv_create_converter"),
            free: sym!(b"dxil_spv_converter_free"),
            srv: sym!(b"dxil_spv_converter_set_srv_remapper"),
            sampler: sym!(b"dxil_spv_converter_set_sampler_remapper"),
            uav: sym!(b"dxil_spv_converter_set_uav_remapper"),
            cbv: sym!(b"dxil_spv_converter_set_cbv_remapper"),
            words: sym!(b"dxil_spv_converter_set_root_constant_word_count"),
            descriptors: sym!(b"dxil_spv_converter_set_root_descriptor_count"),
            option: sym!(b"dxil_spv_converter_add_option"),
            run: sym!(b"dxil_spv_converter_run"),
            compiled: sym!(b"dxil_spv_converter_get_compiled_spirv"),
            wave_size: sym!(b"dxil_spv_converter_get_compute_required_wave_size"),
            thread_begin: sym!(b"dxil_spv_begin_thread_allocator_context"),
            thread_end: sym!(b"dxil_spv_end_thread_allocator_context"),
        };
        Ok(Library {
            _lib: lib,
            api,
            path: path.to_owned(),
        })
    }

    /// Translates one DXIL container. Returns SPIR-V words.
    pub fn convert(
        &self,
        dxil: &[u8],
        stage: Stage,
        root: &RootLayout,
        target: &Target,
    ) -> Result<Vec<u32>, String> {
        self.convert_full(dxil, stage, root, target)
            .map(|s| s.words)
    }

    /// [`Library::convert`], with what the pipeline must be made with.
    pub fn convert_full(
        &self,
        dxil: &[u8],
        stage: Stage,
        root: &RootLayout,
        target: &Target,
    ) -> Result<Spirv, String> {
        let a = &self.api;
        if root.push_base % 8 != 0 {
            return Err(format!(
                "push_base {} is not a multiple of 8 (padding is whole root descriptors)",
                root.push_base
            ));
        }
        let ctx = Remap { root, stage };
        // SAFETY: calls into the library with live pointers; every object made here is freed
        // here; the callbacks' userdata (`ctx`) outlives the converter.
        unsafe {
            (a.thread_begin)();
            let mut blob: ParsedBlob = std::ptr::null_mut();
            let r = (a.parse)(dxil.as_ptr().cast(), dxil.len(), &mut blob);
            if r != 0 {
                (a.thread_end)();
                return Err(format!("dxil-spirv: parse failed ({r})"));
            }
            let mut conv: Converter = std::ptr::null_mut();
            let r = (a.create)(blob, &mut conv);
            if r != 0 {
                (a.blob_free)(blob);
                (a.thread_end)();
                return Err(format!("dxil-spirv: create converter failed ({r})"));
            }
            let user = (&raw const ctx).cast_mut().cast::<c_void>();
            (a.srv)(conv, remap_srv, user);
            (a.sampler)(conv, remap_sampler, user);
            (a.uav)(conv, remap_uav, user);
            (a.cbv)(conv, remap_cbv, user);
            (a.words)(conv, root.root_constant_words());
            (a.descriptors)(conv, pad(root) + root.root_views.len() as u32);
            let opts_bool = [
                OptBool {
                    ty: OPT_DEMOTE,
                    value: 1,
                },
                OptBool {
                    ty: OPT_PHYSICAL_STORAGE_BUFFER,
                    value: 1,
                },
                OptBool {
                    ty: OPT_TYPED_UAV_READ_WITHOUT_FORMAT,
                    value: 1,
                },
                OptBool {
                    ty: OPT_BARYCENTRIC_KHR,
                    value: target.barycentric_khr as Bool,
                },
                OptBool {
                    ty: OPT_BINDLESS_CBV_SSBO_EMULATION,
                    value: crate::desc::cbv_ssbo() as Bool,
                },
            ];
            let mut failed = None;
            for o in &opts_bool {
                if (a.option)(conv, (o as *const OptBool).cast()) != 0 {
                    failed.get_or_insert(o.ty);
                }
            }
            for &ty in extra_options() {
                let r = match ty {
                    OPT_SSBO_ADDRESSING_BEHAVIOR => {
                        let o = OptBool2 { ty, a: 1, b: 1 };
                        (a.option)(conv, (&raw const o).cast())
                    }
                    _ => {
                        let o = OptBool { ty, value: 1 };
                        (a.option)(conv, (&raw const o).cast())
                    }
                };
                if r != 0 {
                    failed.get_or_insert(ty);
                }
            }
            let scalar = OptBool2 {
                ty: OPT_SCALAR_BLOCK_LAYOUT,
                a: 1,
                b: 0,
            };
            let denorm = OptBool2 {
                ty: OPT_DENORM_PRESERVE_SUPPORT,
                a: target.f16_denorm_preserve as Bool,
                b: target.f64_denorm_preserve as Bool,
            };
            // Mesh/task shaders never get derivative groups (M0 condition 3).
            let mesh = matches!(stage, Stage::Mesh | Stage::Amplification);
            let derivs = OptBool2 {
                ty: OPT_COMPUTE_SHADER_DERIVATIVES,
                a: 0,
                b: (target.compute_derivatives_khr && !mesh) as Bool,
            };
            let align = OptU32 {
                ty: OPT_SSBO_ALIGNMENT,
                value: 4,
            };
            let subgroup = OptU32x2 {
                ty: OPT_SUBGROUP_PROPERTIES,
                a: target.subgroup_min,
                b: target.subgroup_max,
            };
            for (ty, p) in [
                (scalar.ty, (&raw const scalar).cast::<c_void>()),
                (denorm.ty, (&raw const denorm).cast()),
                (derivs.ty, (&raw const derivs).cast()),
                (align.ty, (&raw const align).cast()),
                (subgroup.ty, (&raw const subgroup).cast()),
            ] {
                if (a.option)(conv, p) != 0 {
                    failed.get_or_insert(ty);
                }
            }
            let result = if let Some(ty) = failed {
                Err(format!("dxil-spirv: option {ty} refused"))
            } else if (a.run)(conv) != 0 {
                Err("dxil-spirv: conversion failed".to_string())
            } else {
                let mut out = Compiled {
                    data: std::ptr::null(),
                    size: 0,
                };
                if (a.compiled)(conv, &mut out) != 0 || out.data.is_null() || out.size % 4 != 0 {
                    Err("dxil-spirv: no SPIR-V".to_string())
                } else {
                    let mut wave_size = 0;
                    if stage == Stage::Compute && (a.wave_size)(conv, &mut wave_size) != 0 {
                        wave_size = 0;
                    }
                    Ok(Spirv {
                        words: std::slice::from_raw_parts(out.data.cast::<u32>(), out.size / 4)
                            .to_vec(),
                        wave_size,
                    })
                }
            };
            (a.free)(conv);
            (a.blob_free)(blob);
            (a.thread_end)();
            result
        }
    }
}

/// A translated program.
#[derive(Clone, Debug)]
pub struct Spirv {
    pub words: Vec<u32>,
    /// The program's `[WaveSize(n)]` (compute): the pipeline needs
    /// `requiredSubgroupSize` n, and a card without it cannot run it (as
    /// D3D12 refuses the PSO). 0: any.
    pub wave_size: u32,
}

struct Remap<'a> {
    root: &'a RootLayout,
    #[allow(dead_code)]
    stage: Stage,
}

fn is_global_heap(b: &D3dBinding) -> bool {
    b.register_index == u32::MAX && b.register_space == u32::MAX && b.range_size == u32::MAX
}

/// Padding root descriptors ahead of a stage's own (module doc).
fn pad(root: &RootLayout) -> u32 {
    root.push_base / 8
}

/// The root descriptor index of a root view: padding, then its position.
fn root_view(r: &Remap<'_>, b: &D3dBinding, kind: RootViewKind) -> Option<u32> {
    if b.register_space != ROOT_CBV_SPACE {
        return None;
    }
    r.root
        .root_views
        .iter()
        .position(|&(reg, k)| reg == b.register_index && k == kind)
        .map(|i| pad(r.root) + i as u32)
}

/// A root SRV/UAV's binding: a device address in the push block, or (D3) a
/// bounded storage-buffer descriptor at [`ROOT_VIEW_SET`] binding = its root
/// descriptor index.
fn root_view_binding(r: &Remap<'_>, b: &D3dBinding, kind: RootViewKind) -> Option<VkBinding> {
    let i = root_view(r, b, kind)?;
    let pos = i - pad(r.root);
    if kind != RootViewKind::Cbv && pos < 32 && r.root.bounded & (1 << pos) != 0 {
        return Some(VkBinding {
            set: ROOT_VIEW_SET,
            binding: i,
            descriptor_type: DESC_SSBO,
            ..Default::default()
        });
    }
    Some(VkBinding {
        root_constant_index: i,
        descriptor_type: DESC_BDA,
        ..Default::default()
    })
}

/// A static sampler's binding: the sampler heap at its kept slot, read as
/// `push[static base word] + slot` (module doc). `None`: not in the list.
fn static_sampler(r: &Remap<'_>, b: &D3dBinding) -> Option<VkBinding> {
    let &(_, slot) = r
        .root
        .static_samplers
        .iter()
        .find(|&&(reg, _)| reg == b.register_index)?;
    Some(VkBinding {
        set: SAMPLER_HEAP_SET,
        binding: 0,
        // Root constant index (dxil-spirv adds the root descriptor count).
        root_constant_index: r.root.user_data_words,
        bindless: Bindless {
            heap_root_offset: slot,
            use_heap: 1,
        },
        descriptor_type: DESC_IDENTITY,
    })
}

fn heap_binding(set: u32, b: &D3dBinding, ssbo: bool) -> VkBinding {
    let buffer = matches!(b.kind, KIND_RAW | KIND_STRUCTURED);
    VkBinding {
        set,
        binding: heap_binding_index(
            set,
            b.kind,
            crate::desc::texel_array(),
            crate::desc::image_array(),
        ),
        root_constant_index: 0,
        bindless: Bindless {
            heap_root_offset: 0,
            use_heap: 1,
        },
        descriptor_type: if ssbo && buffer {
            DESC_SSBO
        } else {
            DESC_IDENTITY
        },
    }
}

/// r1v: a typed buffer of the view heap reads the texel array
/// ([`crate::desc::TEXEL_BINDING`]) at the same index; everything else, and
/// the sampler heap, binding 0.
/// r1w: a texture (DXIL resource kinds 1-9) of the view heap reads the image
/// array ([`crate::desc::IMAGE_BINDING`]).
fn heap_binding_index(set: u32, kind: u32, texel_array: bool, image_array: bool) -> u32 {
    if set == HEAP_SET && kind == KIND_TYPED_BUFFER && texel_array {
        crate::desc::TEXEL_BINDING
    } else if set == HEAP_SET && (1..=9).contains(&kind) && image_array {
        crate::desc::IMAGE_BINDING
    } else {
        0
    }
}

unsafe extern "C" fn remap_srv(
    user: *mut c_void,
    d3d: *const D3dBinding,
    vk: *mut SrvVkBinding,
) -> Bool {
    // SAFETY: the library passes the userdata we gave it and valid in/out structures.
    let (r, b, out) = unsafe { (&*user.cast::<Remap<'_>>(), &*d3d, &mut *vk) };
    out.offset = VkBinding {
        set: 15,
        ..Default::default()
    };
    if let Some(v) = root_view_binding(r, b, RootViewKind::Srv) {
        out.buffer = v;
        return 1;
    }
    if is_global_heap(b) {
        out.buffer = heap_binding(HEAP_SET, b, true);
        if b.kind == KIND_AS {
            out.buffer.descriptor_type = DESC_IDENTITY;
        }
        return 1;
    }
    0
}

unsafe extern "C" fn remap_uav(
    user: *mut c_void,
    d3d: *const UavD3dBinding,
    vk: *mut UavVkBinding,
) -> Bool {
    // SAFETY: as remap_srv.
    let (r, b, out) = unsafe { (&*user.cast::<Remap<'_>>(), &(*d3d).d3d, &mut *vk) };
    out.offset = VkBinding {
        set: 15,
        ..Default::default()
    };
    out.counter = VkBinding {
        set: 14,
        ..Default::default()
    };
    if let Some(v) = root_view_binding(r, b, RootViewKind::Uav) {
        out.buffer = v;
        return 1;
    }
    if is_global_heap(b) {
        out.buffer = heap_binding(HEAP_SET, b, true);
        return 1;
    }
    0
}

unsafe extern "C" fn remap_cbv(
    user: *mut c_void,
    d3d: *const D3dBinding,
    vk: *mut CbvVkBinding,
) -> Bool {
    // SAFETY: as remap_srv.
    let (r, b, out) = unsafe { (&*user.cast::<Remap<'_>>(), &*d3d, &mut *vk) };
    if b.register_space == USER_DATA_SPACE && b.register_index == 0 && !is_global_heap(b) {
        out.push_constant = 1;
        out.vulkan = VkBinding::default(); // offset_in_words = 0 (first word of the union)
        return 1;
    }
    if let Some(i) = root_view(r, b, RootViewKind::Cbv) {
        out.push_constant = 0;
        out.vulkan = VkBinding {
            root_constant_index: i,
            descriptor_type: DESC_BDA,
            ..Default::default()
        };
        return 1;
    }
    if is_global_heap(b) {
        out.push_constant = 0;
        out.vulkan = heap_binding(HEAP_SET, b, false);
        return 1;
    }
    0
}

unsafe extern "C" fn remap_sampler(
    user: *mut c_void,
    d3d: *const D3dBinding,
    vk: *mut VkBinding,
) -> Bool {
    // SAFETY: as remap_srv.
    let (r, b, out) = unsafe { (&*user.cast::<Remap<'_>>(), &*d3d, &mut *vk) };
    if is_global_heap(b) {
        *out = heap_binding(SAMPLER_HEAP_SET, b, false);
        return 1;
    }
    if b.register_space == SAMPLER_SPACE && b.range_size == 1 {
        if let Some(v) = static_sampler(r, b) {
            *out = v;
            return 1;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_push_block_is_addresses_then_user_data() {
        let r = RootLayout {
            user_data_words: 5,
            root_views: vec![(2, RootViewKind::Cbv), (0, RootViewKind::Srv)],
            ..Default::default()
        };
        assert_eq!(r.push_bytes(), 2 * 8 + 5 * 4);
    }

    #[test]
    fn vk_cpu_root_views_map_by_register_and_kind() {
        let root = RootLayout {
            user_data_words: 1,
            root_views: vec![(3, RootViewKind::Cbv), (3, RootViewKind::Srv)],
            ..Default::default()
        };
        let r = Remap {
            root: &root,
            stage: Stage::Compute,
        };
        let b = D3dBinding {
            stage: 6,
            kind: 13,
            resource_index: 0,
            register_space: ROOT_CBV_SPACE,
            register_index: 3,
            range_size: 1,
            alignment: 0,
        };
        assert_eq!(root_view(&r, &b, RootViewKind::Srv), Some(1));
        assert_eq!(root_view(&r, &b, RootViewKind::Uav), None);
    }

    #[test]
    fn vk_cpu_a_title_root_layout_orders_views_and_bounds_srvs_and_uavs() {
        // Frontend surface E5 (as victory-shader's test_host built it) and
        // D3 (main 12-02): every title root SRV/UAV is bounded, CBVs never.
        let r = RootLayout::for_title(&[2, 0], &[1, 1], &[0], 0, true);
        assert_eq!(r.user_data_words, 1, "at least one word");
        assert_eq!(
            r.root_views,
            vec![
                (0, RootViewKind::Cbv),
                (0, RootViewKind::Uav),
                (1, RootViewKind::Srv),
                (2, RootViewKind::Cbv),
            ]
        );
        assert_eq!(r.bounded, 0b0110);
        assert!(r.robust());
        let plain = RootLayout::for_title(&[2, 0], &[1, 1], &[0], 5, false);
        assert_eq!((plain.bounded, plain.user_data_words), (0, 5));
    }

    #[test]
    fn vk_cpu_bounded_root_views_are_storage_descriptors_in_set_2() {
        // D3 (main, 12-02): the title's root SRV/UAVs are bounded storage
        // buffers at ROOT_VIEW_SET, binding = their root descriptor index
        // (padding included, so it is unique in the pipeline); CBVs and clear
        // bits stay device addresses in the push block.
        let root = RootLayout {
            root_views: vec![
                (0, RootViewKind::Cbv),
                (1, RootViewKind::Srv),
                (2, RootViewKind::Uav),
                (3, RootViewKind::Srv),
            ],
            // PS part at byte 64: 8 padding root descriptors.
            push_base: 64,
            // The CBV's bit is ignored; SRV 1 and UAV 2 are bounded, SRV 3 not.
            bounded: 0b0111,
            ..Default::default()
        };
        assert!(root.robust());
        let r = Remap {
            root: &root,
            stage: Stage::Pixel,
        };
        let get = |reg, kind| root_view_binding(&r, &binding(ROOT_CBV_SPACE, reg), kind).unwrap();
        let cbv = get(0, RootViewKind::Cbv);
        assert_eq!(
            (cbv.descriptor_type, cbv.root_constant_index),
            (DESC_BDA, 8)
        );
        for (reg, kind, at) in [(1, RootViewKind::Srv, 9), (2, RootViewKind::Uav, 10)] {
            let v = get(reg, kind);
            assert_eq!(
                (v.set, v.binding, v.descriptor_type, v.bindless.use_heap),
                (ROOT_VIEW_SET, at, DESC_SSBO, 0),
                "{kind:?} {reg}"
            );
        }
        let free = get(3, RootViewKind::Srv);
        assert_eq!(
            (free.descriptor_type, free.root_constant_index),
            (DESC_BDA, 11)
        );
        // Bindings fit the set; the bit changes the cache key; no bits, no
        // robustness.
        assert!(root.push_base / 8 + root.root_views.len() as u32 <= ROOT_VIEW_BINDINGS);
        let plain = RootLayout {
            bounded: 0,
            ..root.clone()
        };
        assert_ne!(root.key_bytes(), plain.key_bytes());
        assert!(!plain.robust());
        let cbv_only = RootLayout {
            root_views: vec![(0, RootViewKind::Cbv)],
            bounded: 1,
            ..Default::default()
        };
        assert!(!cbv_only.robust(), "a CBV's bit is ignored");
    }

    fn binding(space: u32, reg: u32) -> D3dBinding {
        D3dBinding {
            stage: 4,
            kind: 0,
            resource_index: 0,
            register_space: space,
            register_index: reg,
            range_size: 1,
            alignment: 0,
        }
    }

    #[test]
    fn vk_cpu_a_stage_part_at_push_base_follows_padding_descriptors() {
        // PS part at byte 64 of the pipeline's block: 8 padding root descriptors,
        // then its own; its user data follows its addresses.
        let root = RootLayout {
            user_data_words: 2,
            root_views: vec![(0, RootViewKind::Cbv), (1, RootViewKind::Srv)],
            push_base: 64,
            ..Default::default()
        };
        assert_eq!(pad(&root), 8);
        let r = Remap {
            root: &root,
            stage: Stage::Pixel,
        };
        assert_eq!(
            root_view(&r, &binding(ROOT_CBV_SPACE, 0), RootViewKind::Cbv),
            Some(8)
        );
        assert_eq!(
            root_view(&r, &binding(ROOT_CBV_SPACE, 1), RootViewKind::Srv),
            Some(9)
        );
        // From push_base: two addresses, two user words; no static base word.
        assert_eq!(root.push_bytes(), 2 * 8 + 2 * 4);
        assert_eq!(root.root_constant_words(), 2);
        assert_eq!(root.static_base_at(), None);
    }

    #[test]
    fn vk_cpu_static_samplers_are_sampler_heap_slots_after_the_base_word() {
        let root = RootLayout {
            user_data_words: 3,
            root_views: vec![(0, RootViewKind::Cbv)],
            push_base: 16,
            static_samplers: vec![(0, 2040), (5, 2047)],
            bounded: 0,
        };
        // The base word follows the user data and is counted in the stage's part.
        assert_eq!(root.root_constant_words(), 4);
        assert_eq!(root.push_bytes(), 8 + 4 * 4);
        assert_eq!(root.static_base_at(), Some(8 + 3 * 4));
        let r = Remap {
            root: &root,
            stage: Stage::Pixel,
        };
        let user = (&raw const r).cast_mut().cast::<c_void>();
        let mut out = VkBinding::default();
        // SAFETY: the callback's contract: our userdata and valid in/out structures.
        let ok = unsafe { remap_sampler(user, &binding(SAMPLER_SPACE, 5), &mut out) };
        assert_eq!(ok, 1);
        assert_eq!((out.set, out.binding), (SAMPLER_HEAP_SET, 0));
        // dxil-spirv reads push member (root descriptors + this), i.e. the base word.
        assert_eq!(out.root_constant_index, root.user_data_words);
        assert_eq!(
            (out.bindless.heap_root_offset, out.bindless.use_heap),
            (2047, 1)
        );
        assert_eq!(out.descriptor_type, DESC_IDENTITY);
        // A register the layout doesn't list fails the conversion.
        let mut out = VkBinding::default();
        // SAFETY: as above.
        assert_eq!(
            unsafe { remap_sampler(user, &binding(SAMPLER_SPACE, 1), &mut out) },
            0
        );
        // The SM 6.6 sampler heap is unchanged by any of this.
        let heap = D3dBinding {
            register_space: u32::MAX,
            register_index: u32::MAX,
            range_size: u32::MAX,
            ..binding(0, 0)
        };
        let mut out = VkBinding::default();
        // SAFETY: as above.
        assert_eq!(unsafe { remap_sampler(user, &heap, &mut out) }, 1);
        assert_eq!(
            (
                out.set,
                out.bindless.use_heap,
                out.bindless.heap_root_offset
            ),
            (SAMPLER_HEAP_SET, 1, 0)
        );
    }

    #[test]
    fn vk_cpu_root_layout_key_changes_with_the_binding_model() {
        // Translations cached under an older binding model must miss: /2 the
        // set-2 static samplers, /3 bounded root views in set 2 (D3), /4 typed heap
        // buffers in the texel array (r1v).
        let k = RootLayout::default().key_bytes();
        assert!(k.starts_with(b"RootLayout/6"));
    }

    #[test]
    fn vk_cpu_a_typed_heap_buffer_reads_the_texel_array_and_nothing_else_does() {
        // r1v (run 1142): raw and structured heap buffers, textures and the sampler
        // heap stay at binding 0; a typed buffer of the view heap reads binding 1.
        use crate::desc::{IMAGE_BINDING, TEXEL_BINDING};
        assert_eq!(
            heap_binding_index(HEAP_SET, KIND_TYPED_BUFFER, true, true),
            TEXEL_BINDING
        );
        assert_eq!(
            heap_binding_index(HEAP_SET, KIND_TYPED_BUFFER, false, false),
            0
        );
        for kind in [KIND_RAW, KIND_STRUCTURED, KIND_AS, 13, 14] {
            assert_eq!(
                heap_binding_index(HEAP_SET, kind, true, true),
                0,
                "kind {kind}"
            );
        }
        for kind in 1..=9 {
            assert_eq!(
                heap_binding_index(HEAP_SET, kind, true, true),
                IMAGE_BINDING
            );
            assert_eq!(heap_binding_index(HEAP_SET, kind, true, false), 0);
        }
        assert_eq!(
            heap_binding_index(SAMPLER_HEAP_SET, KIND_TYPED_BUFFER, true, true),
            0
        );
    }
}
