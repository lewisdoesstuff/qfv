//! DXIL -> SPIR-V through dxil-spirv's C library (HansKristian-Work/dxil-spirv
//! b540c8a2, MIT; `dxil-spirv-c-shared.dll`, built from source on t3, see
//! victory-notes/vk/M0-2026-12-02.md), loaded at run time from
//! `VICTORY_DXIL_SPIRV` (a path to the library) or from beside the executable
//! (`libdxil-spirv-c-shared.so` on Linux, built natively on t3).
//!
//! The resource interface is OURS, set by explicit remap callbacks (the
//! library's CLI defaults are not used):
//! - user data (`b0` in USER_DATA_SPACE) -> push constants, after the root
//!   descriptors: push block = `[u64 address; root_descriptors][u32; words]`;
//! - root CBV/SRV/UAV (`b/t/u<i>` in ROOT_CBV_SPACE) -> device addresses in
//!   the push block, in [`RootLayout::root_views`] order;
//! - the SM 6.6 view heap (ResourceDescriptorHeap) -> set [`HEAP_SET`]
//!   binding 0, one mutable descriptor array (raw/structured buffers as
//!   SSBOs, typed buffers as texel buffers, textures as images, CBVs as UBOs);
//! - the sampler heap -> set [`SAMPLER_HEAP_SET`] binding 0;
//! - immediate samplers `s<n>` in SAMPLER_SPACE -> set [`STATIC_SAMPLER_SET`]
//!   binding n.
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
/// Descriptor set of the sampler heap (binding 0).
pub const SAMPLER_HEAP_SET: u32 = 1;
/// Descriptor set of immediate (static) samplers, binding = register.
pub const STATIC_SAMPLER_SET: u32 = 2;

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
    /// one 256-byte block; compute: 0). Applied by the remap (vk-lead).
    pub push_base: u32,
    /// The program's static samplers as `(D3D register, sampler-heap slot)`
    /// (they are entries of the sampler heap, so layouts don't depend on
    /// them). The slots must be the same from run to run, or the
    /// translation cache misses: `SamplerHeap` keeps its assignment on disk
    /// (re-review C-new-4).
    pub static_samplers: Vec<(u32, u32)>,
}

impl RootLayout {
    /// Bytes of the push block: addresses, then user data.
    pub fn push_bytes(&self) -> u32 {
        self.root_views.len() as u32 * 8 + self.user_data_words * 4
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
        } = self;
        let mut out = b"RootLayout/1".to_vec();
        let mut put = |w: u32| out.extend_from_slice(&w.to_le_bytes());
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

const KIND_RAW: u32 = 11;
const KIND_STRUCTURED: u32 = 12;
const KIND_AS: u32 = 16;
const DESC_IDENTITY: u32 = 0;
const DESC_SSBO: u32 = 1;
const DESC_BDA: u32 = 3;

// Options (dxil_spv_option).
const OPT_DEMOTE: u32 = 1;
const OPT_PHYSICAL_STORAGE_BUFFER: u32 = 7;
const OPT_SSBO_ALIGNMENT: u32 = 9;
const OPT_TYPED_UAV_READ_WITHOUT_FORMAT: u32 = 10;
const OPT_SCALAR_BLOCK_LAYOUT: u32 = 20;
const OPT_BARYCENTRIC_KHR: u32 = 21;
const OPT_DENORM_PRESERVE_SUPPORT: u32 = 26;
const OPT_SUBGROUP_PROPERTIES: u32 = 34;
const OPT_COMPUTE_SHADER_DERIVATIVES: u32 = 40;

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
            (a.words)(conv, root.user_data_words);
            (a.descriptors)(conv, root.root_views.len() as u32);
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
            ];
            let mut failed = None;
            for o in &opts_bool {
                if (a.option)(conv, (o as *const OptBool).cast()) != 0 {
                    failed.get_or_insert(o.ty);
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

fn root_view(r: &Remap<'_>, b: &D3dBinding, kind: RootViewKind) -> Option<u32> {
    if b.register_space != ROOT_CBV_SPACE {
        return None;
    }
    r.root
        .root_views
        .iter()
        .position(|&(reg, k)| reg == b.register_index && k == kind)
        .map(|i| i as u32)
}

fn heap_binding(set: u32, b: &D3dBinding, ssbo: bool) -> VkBinding {
    let buffer = matches!(b.kind, KIND_RAW | KIND_STRUCTURED);
    VkBinding {
        set,
        binding: 0,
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
    if let Some(i) = root_view(r, b, RootViewKind::Srv) {
        out.buffer = VkBinding {
            root_constant_index: i,
            descriptor_type: DESC_BDA,
            ..Default::default()
        };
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
    if let Some(i) = root_view(r, b, RootViewKind::Uav) {
        out.buffer = VkBinding {
            root_constant_index: i,
            descriptor_type: DESC_BDA,
            ..Default::default()
        };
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
    _user: *mut c_void,
    d3d: *const D3dBinding,
    vk: *mut VkBinding,
) -> Bool {
    // SAFETY: as remap_srv.
    let (b, out) = unsafe { (&*d3d, &mut *vk) };
    if is_global_heap(b) {
        *out = heap_binding(SAMPLER_HEAP_SET, b, false);
        return 1;
    }
    if b.register_space == SAMPLER_SPACE {
        *out = VkBinding {
            set: STATIC_SAMPLER_SET,
            binding: b.register_index,
            ..Default::default()
        };
        return 1;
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
}
