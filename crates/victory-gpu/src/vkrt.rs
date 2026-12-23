//! Step 5c/d/e/f: the title's ray-tracing structure builder on the Vulkan
//! RT cores (`VICTORY_BACKEND=vk` with `VICTORY_VK_HW_RT=1`; off by default,
//! and with it unset nothing here runs).
//!
//! `XboxBvhBuilder.dll` is replaced by `victory-hle`'s `xboxbvh` module (the
//! twelve exports forward here). Its prebuild, build, rehydrate and copy calls
//! become [`VkRtOp`]s recorded into the title's list in title order
//! (`vklist::Side::record_rt_op`); each runs as `victory-vk` `rt` builds on
//! that list's command buffer:
//!
//! - a BLAS: the geometry is read from the title's descriptors, the vertex and
//!   index addresses go through the address table to card addresses, and
//!   `rt::build_blas` builds it;
//! - a TLAS: a [`RemapTable`] of the console BLAS addresses the manager knows
//!   goes to the card, the remap pass rewrites the title's instance records
//!   (which the title wrote on the card) to host BLAS addresses, and
//!   `rt::build_tlas_from_buffer` builds over them (step 5b).
//!
//! The manager keys every structure by the console address the title gave it
//! (`as_map`); the console structure memory itself is never written. A TLAS
//! view in the title's view heap ([`tlas_for_slot`]) names the host structure
//! of its console address, or an empty one until that is built; the slots are
//! written again when the TLAS is (re)built.
//!
//! Ported in shape from `remotes/sandbar/hwrt-direct`'s `hwrt.rs` (Leslie-d-a/
//! VIctory-NVIDIA-HWRT 61e389e0; dakisback2/VIctory-Nvidia-Linux ecc49d5b,
//! GPL-3.0): the console ABI structs, the geometry decoder and the formats.
//!
//! # State (12-18)
//! - Console geometry the title's own decoders read (`IndexFormat` 53, the
//!   meshlet-compressed index buffer; `VertexFormat` 16, the 24-24-16
//!   quantised positions) is decoded on the host (`decode`, with its cache);
//!   a per-geometry `Transform3x4` is honoured (`VICTORY_VK_RT_TRANSFORM`);
//!   updatable BLASes are refitted (`VICTORY_VK_RT_REFIT`); the lifted loops'
//!   root TLAS slots name the console TLAS the translator reports
//!   (`ray_queries.tlas_srvs`).
//! - Procedural (AABB) geometry still keeps its place in the BLAS as an
//!   inactive geometry (`GeometryIndex` stays the title's).
//! - A TLAS names the BLASes known when it is *recorded*.
//! - Idle BLASes evicted past the LRU cap (`maybe_evict_idle`, the 192 MB
//!   pressure cap of `6f9893bb5`) keep their recipe and their remap key
//!   (masked); an instance naming one gets it built again at the next op
//!   (`recipes`, `VICTORY_VK_RT_EVICT_REBUILD`, from upstream #3706's
//!   `BlasLru`). The title freeing its memory forgets both.

// The `XboxBvhBuilder` entry points take the title's pointers as the DLL's do
// (`victory-hle`'s `xboxbvh` calls them from its exports).
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![cfg_attr(not(all(windows, feature = "vk")), allow(dead_code))]

use std::sync::atomic::{AtomicU64, Ordering};

use crate::object::{E_INVALIDARG, HRESULT, Object, S_OK};

type This = *const Object;

/// First root SRV slot of the lifted ray queries' top-level structures
/// (`victory_shader::emit::SLOT_TLAS_BASE` of the D3D12 hardware path): below
/// our own root views (250 and up), above any title root parameter.
pub const SLOT_TLAS_BASE: u8 = 230;
/// Last root SRV slot of [`SLOT_TLAS_BASE`]'s range.
pub const SLOT_TLAS_MAX: u8 = 241;

/// Whether `slot` is one of the root TLAS slots.
pub fn is_tlas_slot(slot: u8) -> bool {
    (SLOT_TLAS_BASE..=SLOT_TLAS_MAX).contains(&slot)
}

/// The instances a new host TLAS for `count` gets room for when TLASes are
/// rebuilt in place (`VICTORY_VK_RT_TLAS_INPLACE`): the next power of two, at
/// least 256, so a title whose instance count moves from frame to frame keeps
/// its structure (and its address) instead of outgrowing it every few frames.
pub(crate) fn tlas_capacity(count: u32) -> u32 {
    count.max(256).checked_next_power_of_two().unwrap_or(count)
}

/// The Vulkan backend selected and not `VICTORY_VK_HW_RT=0` (on by default
/// since the Stage 0 cleanup, runs 2072..2089; the launcher sets it from its
/// ray-tracing choice): the title's structure builder is ours and the
/// structures are built on the card's RT cores. Read once.
/// `victory-shader`'s `emit::hw_rt` reads the same two variables itself, so
/// `victory` exports the defaults into the environment at start-up
/// (`apps/victory`, `vk_env`).
pub fn requested() -> bool {
    #[cfg(feature = "vk")]
    {
        use std::sync::OnceLock;
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let rt_var = std::env::var("VICTORY_VK_HW_RT")
                .ok()
                .filter(|v| !v.trim().is_empty())
                .or_else(|| std::env::var("VICTORY_HW_RT").ok());
            crate::backend::selected() == crate::backend::Backend::Vk
                && rt_var.is_none_or(|v| v.trim() != "0")
        })
    }
    #[cfg(not(feature = "vk"))]
    {
        false
    }
}

// ---------------------------------------------------------------------------
// Xbox GDK / D3D12 DXR ABI structs (verified against XboxBvhBuilder.dll)
// ---------------------------------------------------------------------------

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxBuildInputs {
    /// 0 = TOP_LEVEL, 1 = BOTTOM_LEVEL.
    pub kind: u32,
    pub flags: u32,
    pub num_descs: u32,
    /// 0 = ARRAY, 1 = ARRAY_OF_POINTERS.
    pub descs_layout: u32,
    /// `InstanceDescs` (GPU VA) for TLAS, or `pGeometryDescs` / `ppGeometryDescs` for BLAS.
    pub descs: u64,
}
const _: () = assert!(size_of::<XboxBuildInputs>() == 0x18);

/// `D3D12_RAYTRACING_GEOMETRY_DESC` (56 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxGeometryDesc {
    /// 0 = TRIANGLES, 1 = PROCEDURAL_PRIMITIVE_AABBS.
    pub kind: u32,
    pub flags: u32,
    /// Triangles or AABBs payload (48 bytes).
    pub data: [u64; 6],
}
const _: () = assert!(size_of::<XboxGeometryDesc>() == 0x38);

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxBuildDesc {
    pub dest_va: u64,
    pub inputs: XboxBuildInputs,
    pub source_va: u64,
    pub scratch_va: u64,
}
const _: () = assert!(size_of::<XboxBuildDesc>() == 0x30);

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxPostbuildDesc {
    pub dest_buffer: u64,
    pub info_type: u32,
    pub _pad: u32,
}
const _: () = assert!(size_of::<XboxPostbuildDesc>() == 0x10);

/// `D3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2` (80 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxBatchedBuildDesc2 {
    pub desc: XboxBuildDesc,
    pub num_postbuild_info_descs: u32,
    pub _pad: u32,
    pub postbuild_info_descs: *const XboxPostbuildDesc,
    pub stream_desc: [u64; 2],
}
const _: () = assert!(size_of::<XboxBatchedBuildDesc2>() == 0x50);

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct XboxPrebuildInfo {
    pub result_data_max_size: u64,
    pub scratch_data_size: u64,
    pub update_scratch_data_size: u64,
}
const _: () = assert!(size_of::<XboxPrebuildInfo>() == 0x18);

// ---------------------------------------------------------------------------
// Owned recording ops (a title call's arguments, read at the call)
// ---------------------------------------------------------------------------

/// One geometry of a BLAS request, as the title's descriptor gave it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum OwnedGeometry {
    Triangles {
        flags: u32,
        transform3x4: u64,
        index_format: u32,
        vertex_format: u32,
        index_count: u32,
        vertex_count: u32,
        index_buffer: u64,
        vertex_buffer: u64,
        vertex_stride: u64,
    },
    Aabbs {
        flags: u32,
        count: u64,
        start_address: u64,
        stride: u64,
    },
}

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE`.
pub(crate) const TITLE_ALLOW_UPDATE: u32 = 0x1;
/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE`: a
/// refit of `source_va` (the same shape, moved vertices) into `dest_va`.
pub(crate) const TITLE_PERFORM_UPDATE: u32 = 0x20;

/// One build request (a BLAS, a TLAS or a rehydrated BLAS).
// `is_rehydrate` is kept for the census.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) struct OwnedBuild {
    pub dest_va: u64,
    pub source_va: u64,
    pub is_tlas: bool,
    pub is_rehydrate: bool,
    pub flags: u32,
    pub num_descs: u32,
    pub instance_descs_va: u64,
    pub geometries: Vec<OwnedGeometry>,
    /// `(dest_buffer, info_type)` of each postbuild info the title asked for.
    pub postbuild: Vec<(u64, u32)>,
    /// The title's arena range that starts at `dest_va`, read at the build
    /// call (`bvh_mem::span_at`; Wave H16b `VICTORY_VK_RT_RANGE_EVICT`): the
    /// console bytes the structure owns. 0 unknown (a TLAS, a rehydrate, not
    /// an arena range start, another build, the switch off).
    pub span: u64,
}

/// The arena range a title BLAS built at `dest_va` owns (`bvh_mem::span_at`),
/// 0 when not known. On the title's thread, with no lock of ours held.
fn title_span(dest_va: u64) -> u64 {
    #[cfg(windows)]
    return crate::bvh_mem::span_at(dest_va);
    #[cfg(not(windows))]
    {
        let _ = dest_va;
        0
    }
}

/// Wave H16b (`VICTORY_VK_RT_RANGE_EVICT`): the keys of `map` a BLAS built
/// at `va` over the title's arena range `[va, va + span)` proves dead. `of`
/// gives an entry's own arena span (a BLAS whose span was known at its
/// build), `None` for any other entry (a TLAS, a rehydrate, an unknown span),
/// which is never evicted here.
///
/// Why only these are dead: the title's allocator hands out disjoint ranges,
/// and `[va, va + span)` is live now (the title frees structure memory only
/// past the card's last use, which is after this build is recorded). An
/// entry `k != va` built when `[k, k + span_k)` was itself a live range that
/// meets this one can therefore no longer be live: the range was freed and
/// its structure with it. An entry of unknown span keyed inside (a structure
/// the title placed inside a range of its own, a sibling) is kept, as is `va`
/// itself (replaced by the insert). Returns the keys starting inside
/// `(va, va + span)` in map order, then those before `va` reaching past it,
/// nearest first (the walk back skips at most 64 unknown entries and stops at the first
/// known one that ends at or before `va`: known spans are kept disjoint).
pub(crate) fn stale_overlaps<V>(
    map: &std::collections::BTreeMap<u64, V>,
    va: u64,
    span: u64,
    of: impl Fn(&V) -> Option<u64>,
) -> Vec<u64> {
    const UNKNOWN_SKIPPED_MOST: usize = 64;
    let mut out = Vec::new();
    if span == 0 {
        return out;
    }
    let end = va.saturating_add(span);
    if let Some(after) = va.checked_add(1)
        && after < end
    {
        out.extend(
            map.range(after..end)
                .filter(|(_, v)| of(v).is_some_and(|s| s > 0))
                .map(|(&k, _)| k),
        );
    }
    let mut skipped = 0;
    for (&k, v) in map.range(..va).rev() {
        match of(v).filter(|&s| s > 0) {
            Some(s) if k.saturating_add(s) > va => out.push(k),
            Some(_) => break,
            None => {
                skipped += 1;
                if skipped >= UNKNOWN_SKIPPED_MOST {
                    break;
                }
            }
        }
    }
    out
}

/// What a title call asks of the card at its place in the list.
pub(crate) enum VkRtOp {
    Build(Vec<OwnedBuild>),
    Copy { dest: u64, src: u64, mode: u32 },
}

/// Converts a slice of `XboxGeometryDesc` (array or array-of-pointers) into
/// owned geometry descriptions.
///
/// # Safety
/// `inputs` must point to valid geometry descriptors for `inputs.num_descs`.
unsafe fn read_geometries(inputs: &XboxBuildInputs) -> Vec<OwnedGeometry> {
    if inputs.kind != 1 || inputs.num_descs == 0 || inputs.descs == 0 {
        return Vec::new();
    }
    let n = inputs.num_descs as usize;
    let mut out = Vec::with_capacity(n);
    // A null pointer keeps its place (`GeometryIndex`): it becomes an
    // inactive geometry of the kind of the others, given at the end.
    let mut nulls = Vec::new();
    for i in 0..n {
        let g = if inputs.descs_layout == 1 {
            // SAFETY: ARRAY_OF_POINTERS layout.
            let ptr = unsafe { *(inputs.descs as *const *const XboxGeometryDesc).add(i) };
            if ptr.is_null() {
                nulls.push(out.len());
                out.push(OwnedGeometry::Triangles {
                    flags: 0,
                    transform3x4: 0,
                    index_format: 0,
                    vertex_format: 0,
                    index_count: 0,
                    vertex_count: 0,
                    index_buffer: 0,
                    vertex_buffer: 0,
                    vertex_stride: 0,
                });
                continue;
            }
            // SAFETY: non-null geometry descriptor pointer.
            unsafe { ptr.read_unaligned() }
        } else {
            // SAFETY: contiguous ARRAY layout.
            unsafe {
                (inputs.descs as *const XboxGeometryDesc)
                    .add(i)
                    .read_unaligned()
            }
        };
        out.push(decode_geometry(&g));
    }
    if out.iter().any(|g| matches!(g, OwnedGeometry::Aabbs { .. })) {
        for i in nulls {
            out[i] = OwnedGeometry::Aabbs {
                flags: 0,
                count: 0,
                start_address: 0,
                stride: 0,
            };
        }
    }
    out
}

/// One console geometry descriptor, decoded.
fn decode_geometry(g: &XboxGeometryDesc) -> OwnedGeometry {
    if g.kind == 0 {
        OwnedGeometry::Triangles {
            flags: g.flags & 0x3,
            transform3x4: g.data[0],
            index_format: g.data[1] as u32,
            vertex_format: (g.data[1] >> 32) as u32,
            index_count: g.data[2] as u32,
            vertex_count: (g.data[2] >> 32) as u32,
            index_buffer: g.data[3],
            vertex_buffer: g.data[4],
            vertex_stride: g.data[5],
        }
    } else {
        OwnedGeometry::Aabbs {
            flags: g.flags & 0x3,
            count: g.data[0],
            start_address: g.data[1],
            stride: g.data[2],
        }
    }
}

// ---------------------------------------------------------------------------
// Console formats -> Vulkan
// ---------------------------------------------------------------------------

/// The title builder's own geometry formats (worked out from
/// `XboxBvhBuilder.dll::LoadTriangles`):
/// - `IndexFormat == 53` (`DXGI_FORMAT_R16_TYPELESS`): meshlet-compressed index buffer.
/// - `VertexFormat == 16` (`DXGI_FORMAT_R32G32_FLOAT`): 24-24-16 quantized 3D
///   positions (8 bytes/vertex) with a 32-byte header at
///   `VertexBuffer.StartAddress - 0x20`.
///
/// Neither is decoded here yet: such a geometry stays an inactive one.
#[allow(dead_code)]
pub(crate) const TITLE_MESHLET_IFMT: u32 = 53;
pub(crate) const TITLE_QUANT24_VFMT: u32 = 16;

/// A vertex format the acceleration structure builder takes.
#[cfg(feature = "vk")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VertexFormat {
    pub format: ash::vk::Format,
    /// Bytes of one vertex's position.
    pub bytes: u64,
    /// The alignment of a vertex's address (the format's component size, a
    /// packed format's whole size).
    pub align: u64,
}

/// The Vulkan vertex format of a console `VertexFormat` (a DXGI format
/// number), or `None` when the builder cannot take it (DXR forbids the
/// 4-component float32 and typeless ones as well; the console's XYZ(W) layouts
/// read as `R32G32B32_SFLOAT` with the original stride, XY as `R32G32_SFLOAT`).
#[cfg(feature = "vk")]
pub(crate) fn vertex_format(console_fmt: u32) -> Option<VertexFormat> {
    use ash::vk::Format as F;
    let (format, bytes, align) = match victory_decode::format::pc_format(console_fmt) {
        // R32G32B32A32 (typeless, float) and R32G32B32 (typeless, float).
        1 | 2 | 5 | 6 => (F::R32G32B32_SFLOAT, 12, 4),
        15 | 16 if console_fmt == TITLE_QUANT24_VFMT => return None,
        15 | 16 => (F::R32G32_SFLOAT, 8, 4),
        24 => (F::A2B10G10R10_UNORM_PACK32, 4, 4),
        10 => (F::R16G16B16A16_SFLOAT, 8, 2),
        34 => (F::R16G16_SFLOAT, 4, 2),
        13 => (F::R16G16B16A16_SNORM, 8, 2),
        37 => (F::R16G16_SNORM, 4, 2),
        11 => (F::R16G16B16A16_UNORM, 8, 2),
        35 => (F::R16G16_UNORM, 4, 2),
        28 => (F::R8G8B8A8_UNORM, 4, 1),
        49 => (F::R8G8_UNORM, 2, 1),
        31 => (F::R8G8B8A8_SNORM, 4, 1),
        51 => (F::R8G8_SNORM, 2, 1),
        _ => return None,
    };
    Some(VertexFormat {
        format,
        bytes,
        align,
    })
}

/// The Vulkan index type and the bytes of one index for a console
/// `IndexFormat`, or `None` (the title's meshlet format, an unknown one).
#[cfg(feature = "vk")]
pub(crate) fn index_type(console_fmt: u32) -> Option<(ash::vk::IndexType, u64)> {
    use ash::vk::IndexType as T;
    match victory_decode::format::pc_format(console_fmt) {
        // R32_UINT (and the console's 39).
        39 | 42 => Some((T::UINT32, 4)),
        // R16_UINT.
        57 => Some((T::UINT16, 2)),
        _ => None,
    }
}

/// The size the title is told a structure takes: the host's, at least
/// 256 bytes and a multiple of 256 (the structures' address alignment), so
/// what the title places after it stays aligned.
pub(crate) fn told_size(host: u64) -> u64 {
    host.max(256).next_multiple_of(256)
}

/// How a postbuild-info request of the title is answered: the compacted
/// (0) and current (3) sizes are the size told at prebuild ([`told_size`]);
/// the console structure memory is never written, so a serialisation (2) and
/// the rest get nothing.
pub(crate) fn postbuild_size(info_type: u32, told: u64) -> Option<u64> {
    match info_type {
        0 | 3 => Some(told_size(told)),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// The title's entry points (`victory-hle`'s `xboxbvh`)
// ---------------------------------------------------------------------------

/// `XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo`.
pub fn prebuild_info(
    inputs: *const XboxBuildInputs,
    _stream_desc: *const u8,
    out: *mut XboxPrebuildInfo,
) {
    if out.is_null() {
        return;
    }
    // SAFETY: checked non-null out pointer.
    let out = unsafe { &mut *out };
    *out = XboxPrebuildInfo {
        result_data_max_size: 256,
        scratch_data_size: 256,
        update_scratch_data_size: 256,
    };
    if inputs.is_null() {
        return;
    }
    // SAFETY: checked non-null inputs.
    let inp = unsafe { inputs.read_unaligned() };
    // SAFETY: the title passed valid geometry descriptors for `num_descs`.
    let geometries = if inp.kind == 1 {
        unsafe { read_geometries(&inp) }
    } else {
        Vec::new()
    };
    #[cfg(all(windows, feature = "vk"))]
    host::prebuild(&inp, &geometries, out);
    #[cfg(not(all(windows, feature = "vk")))]
    let _ = (geometries, out);
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructureBatched2X`.
pub fn build_batched2(list: This, num_descs: u32, descs: *const XboxBatchedBuildDesc2) {
    if list.is_null() || descs.is_null() || num_descs == 0 {
        return;
    }
    let mut builds = Vec::with_capacity(num_descs as usize);
    for i in 0..num_descs as usize {
        // SAFETY: the title passed `num_descs` descriptors.
        let d = unsafe { descs.add(i).read_unaligned() };
        let is_tlas = d.desc.inputs.kind == 0;
        // SAFETY: a valid geometry array when it is a BLAS.
        let geometries = unsafe { read_geometries(&d.desc.inputs) };
        let mut postbuild = Vec::new();
        if d.num_postbuild_info_descs > 0 && !d.postbuild_info_descs.is_null() {
            for j in 0..d.num_postbuild_info_descs as usize {
                // SAFETY: the title passed `num_postbuild_info_descs` descriptors.
                let p = unsafe { d.postbuild_info_descs.add(j).read_unaligned() };
                postbuild.push((p.dest_buffer, p.info_type));
            }
        }
        builds.push(OwnedBuild {
            dest_va: d.desc.dest_va,
            source_va: d.desc.source_va,
            is_tlas,
            is_rehydrate: false,
            flags: d.desc.inputs.flags,
            num_descs: d.desc.inputs.num_descs,
            instance_descs_va: if is_tlas { d.desc.inputs.descs } else { 0 },
            geometries,
            postbuild,
            span: if is_tlas {
                0
            } else {
                title_span(d.desc.dest_va)
            },
        });
    }
    record_op(list, VkRtOp::Build(builds));
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructure`.
pub fn build_single(
    list: This,
    desc: *const XboxBuildDesc,
    num_postbuild: u32,
    postbuild: *const XboxPostbuildDesc,
) {
    if list.is_null() || desc.is_null() {
        return;
    }
    // SAFETY: checked non-null.
    let d = unsafe { desc.read_unaligned() };
    let batched = XboxBatchedBuildDesc2 {
        desc: d,
        num_postbuild_info_descs: num_postbuild,
        _pad: 0,
        postbuild_info_descs: postbuild,
        stream_desc: [0, 0],
    };
    build_batched2(list, 1, &batched);
}

/// `XboxBvhBuilder::RehydrateRaytracingAccelerationStructureBatched2X` (and
/// `BatchedX`): the descriptors hold the full geometry descriptors, so a
/// rehydrated BLAS is built like any other.
pub fn rehydrate_batched2(
    list: This,
    num_descs: u32,
    descs: *const XboxBuildDesc,
    _src_vas: *const u64,
) -> HRESULT {
    if list.is_null() || (num_descs > 0 && descs.is_null()) {
        return E_INVALIDARG;
    }
    if num_descs == 0 {
        return S_OK;
    }
    let mut builds = Vec::with_capacity(num_descs as usize);
    for i in 0..num_descs as usize {
        // SAFETY: the title passed `num_descs` descriptors.
        let d = unsafe { descs.add(i).read_unaligned() };
        // SAFETY: rehydration descriptors hold full geometry descriptors.
        let geometries = unsafe { read_geometries(&d.inputs) };
        builds.push(OwnedBuild {
            dest_va: d.dest_va,
            source_va: 0,
            is_tlas: false,
            is_rehydrate: true,
            flags: 0x4, // PREFER_FAST_TRACE
            num_descs: d.inputs.num_descs,
            instance_descs_va: 0,
            geometries,
            postbuild: Vec::new(),
            // A rehydrate's address is streamed memory, not an arena range:
            // never range-evicted, and it evicts nothing.
            span: 0,
        });
    }
    record_op(list, VkRtOp::Build(builds));
    S_OK
}

/// `XboxBvhBuilder::CopyRaytracingAccelerationStructure`.
pub fn copy_as(list: This, dest_va: u64, src_va: u64, mode: u32) {
    if list.is_null() || dest_va == 0 || src_va == 0 {
        return;
    }
    record_op(
        list,
        VkRtOp::Copy {
            dest: dest_va,
            src: src_va,
            mode,
        },
    );
}

/// Puts `op` into title list `list` at its place ([`record_rt_op`]).
pub(crate) fn record_op(list: This, op: VkRtOp) {
    // `VICTORY_TRACE_OUT`: a list call of its own, and the memory it reads.
    #[cfg(all(windows, feature = "vk"))]
    if crate::trace::on() {
        crate::trace::methods::rt_op(list, &op);
        crate::trace::content::note_rt(&op);
    }
    #[cfg(all(windows, feature = "vk"))]
    if let Some(mut side) = crate::list::vk_side(list) {
        side.record_rt_op(op);
        return;
    }
    let _ = (list, op);
}

/// The host TLAS address of console structure `console_va` for a heap slot
/// (`vkdesc`'s `Plan::Accel`): the structure's if built, else the empty one
/// (every ray misses); 0 when hardware RT is not active. The slot is
/// remembered and written again when the structure is (re)built.
pub fn tlas_for_slot(console_va: u64, heap_slot: u32) -> u64 {
    #[cfg(all(windows, feature = "vk"))]
    if let Some(m) = host::manager() {
        return m.tlas_for_slot(console_va, heap_slot);
    }
    let _ = (console_va, heap_slot);
    0
}

/// Removes `heap_slot` from the TLAS slot-refresh table when `vkdesc`
/// overwrites that slot with a non-acceleration-structure descriptor.
pub fn forget_slot(heap_slot: u32) {
    #[cfg(all(windows, feature = "vk"))]
    if let Some(m) = host::manager_if_made() {
        m.forget_slot(heap_slot);
    }
    let _ = heap_slot;
}

/// The tag of console structure `console_va` in the heap's slot tags
/// (`victory_vk::desc::Heap::record_refresh_accel`): its address over 256
/// (structures are 256-byte aligned; title addresses are 40-bit, so the tag
/// is unique), never 0.
pub fn accel_tag(console_va: u64) -> u32 {
    ((console_va >> 8) as u32).max(1)
}

/// Image provenance: the console TLAS `heap_slot` is refreshed with, if any.
pub fn refresh_va_of(heap_slot: u32) -> Option<u64> {
    #[cfg(all(windows, feature = "vk"))]
    if let Some(m) = host::manager_if_made() {
        return m.refresh_va_of(heap_slot);
    }
    let _ = heap_slot;
    None
}

/// Mirrors a descriptor range copy `[from, from + count) -> [to, to + count)`
/// in the TLAS slot-refresh table so future GPU-timeline `refresh_slots`
/// updates reach copied slots too.
pub fn copy_slots(to: u32, from: u32, count: u32) {
    #[cfg(all(windows, feature = "vk"))]
    if let Some(m) = host::manager_if_made() {
        m.copy_slots(to, from, count);
    }
    let _ = (to, from, count);
}

/// The host TLAS address of console structure `console_va`: the structure's
/// if built, else the empty one (every ray misses); 0 when hardware RT is
/// not active.
pub fn tlas_address(console_va: u64) -> u64 {
    #[cfg(all(windows, feature = "vk"))]
    if let Some(m) = host::manager() {
        return m.tlas_address(console_va);
    }
    let _ = console_va;
    0
}

/// The title freed or unmapped `[start, start + len)`: structures keyed
/// inside it are evicted (retired once the card is past them).
pub fn title_memory_freed(start: u64, len: u64) {
    if len == 0 || !requested() {
        return;
    }
    #[cfg(all(windows, feature = "vk"))]
    if let Some(m) = host::manager_if_made() {
        m.title_memory_freed(start, len);
    }
    let _ = start;
}

/// The title freed structure memory `[start, start + len)`
/// (`xmem_free_bvh`, `bvh_mem`; Wave H16b `VICTORY_VK_RT_FREE_HOOK`): the
/// structures keyed inside it are evicted (retired once the card is past
/// them), counted apart from [`title_memory_freed`]'s.
pub fn title_bvh_freed(start: u64, len: u64) {
    if len == 0 || !requested() {
        return;
    }
    #[cfg(all(windows, feature = "vk"))]
    if let Some(m) = host::manager_if_made() {
        m.title_bvh_freed(start, len);
    }
    let _ = start;
}

/// Wave H16b counters since the start: `[structures evicted by the title's
/// frees, their host bytes, BLASes evicted by range overlap at a build,
/// their host bytes]`.
pub(crate) static H16B: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub(crate) const H_FREED_N: usize = 0;
pub(crate) const H_FREED_B: usize = 1;
pub(crate) const H_RANGE_N: usize = 2;
pub(crate) const H_RANGE_B: usize = 3;

/// Counters of the builder since the process began: `[blas builds, tlas
/// builds, copies, geometries kept inactive, builds skipped, tlas lookups
/// built, tlas lookups empty, evictions]`.
pub fn counters() -> [u64; 8] {
    std::array::from_fn(|i| STATS[i].load(Ordering::Relaxed))
}

pub(crate) static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
pub(crate) const S_BLAS: usize = 0;
pub(crate) const S_TLAS: usize = 1;
pub(crate) const S_COPY: usize = 2;
pub(crate) const S_INACTIVE: usize = 3;
pub(crate) const S_SKIPPED: usize = 4;
pub(crate) const S_HIT: usize = 5;
pub(crate) const S_EMPTY: usize = 6;
pub(crate) const S_EVICT: usize = 7;

/// Cumulative GPU remap miss counters harvested from completed TLAS builds:
/// `[0]` non-zero console BLAS VA missed, `[1]` non-zero instance mask cleared,
/// `[2]` null console BLAS VA (`0`), `[3]` active miss (non-zero VA and mask).
pub(crate) static REMAP_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(crate) static SKIP_WHY: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
pub(crate) const W_BLAS_EMPTY: usize = 0;
pub(crate) const W_BLAS_INACTIVE: usize = 1;
pub(crate) const W_BLAS_ERR: usize = 2;
pub(crate) const W_TLAS_EMPTY: usize = 3;
pub(crate) const W_TLAS_RESOLVE: usize = 4;
pub(crate) const W_TLAS_ERR: usize = 5;
pub(crate) const W_GEOM_AABB: usize = 6;
pub(crate) const W_GEOM_VFMT16: usize = 7;
pub(crate) const W_GEOM_VFMT_OTHER: usize = 8;
pub(crate) const W_GEOM_IFMT53: usize = 9;
pub(crate) const W_GEOM_IFMT_OTHER: usize = 10;
pub(crate) const W_GEOM_RESOLVE: usize = 11;

/// 10 s counters of the builder ([`log_10s`]; swapped to 0 at each line).
pub(crate) static RT10: [AtomicU64; R_N] = [const { AtomicU64::new(0) }; R_N];
/// Recordings that made an `RtKeep` (command buffers with structure work).
pub(crate) const R_CBS: usize = 0;
/// Title structure calls recorded (`execute_op`) and their CPU ns.
pub(crate) const R_OPS: usize = 1;
pub(crate) const R_OPS_NS: usize = 2;
/// BLAS builds into a new structure (full builds), in place into the one
/// at their address (`VICTORY_VK_RT_INPLACE=1`), and refits
/// (`VICTORY_VK_RT_REFIT=1`; in place or into a new one).
pub(crate) const R_BLAS_NEW: usize = 3;
pub(crate) const R_BLAS_INPLACE: usize = 4;
pub(crate) const R_BLAS_REFIT: usize = 5;
/// The title's BLAS requests: with `PERFORM_UPDATE`, with `ALLOW_UPDATE`,
/// at an address whose last build had the same descriptors and flags, and
/// at one whose structure has the same shape (counts and formats).
pub(crate) const R_T_UPDATE: usize = 6;
pub(crate) const R_T_ALLOW: usize = 7;
pub(crate) const R_SAME_DESC: usize = 8;
pub(crate) const R_SAME_SHAPE: usize = 9;
/// TLAS builds; their BLAS remap tables made and taken from the cache, and
/// the CPU ns of making them (the map walk, the table, the stores).
pub(crate) const R_TLAS: usize = 10;
pub(crate) const R_REMAP_MADE: usize = 11;
pub(crate) const R_REMAP_REUSED: usize = 12;
pub(crate) const R_REMAP_NS: usize = 13;
/// Title geometry decoded on the CPU (meshlet indices, quantised vertices)
/// and its ns.
pub(crate) const R_DECODE: usize = 14;
pub(crate) const R_DECODE_NS: usize = 15;
/// Host structures made and handed to the retire queue.
pub(crate) const R_AS_MADE: usize = 16;
pub(crate) const R_AS_FREED: usize = 17;
/// `RtKeep` drops (a recording's end, on the thread that resets the list
/// or retires it) and their ns (liveness harvest, scratch back to the
/// pool or stock, the structures let go).
pub(crate) const R_KEEP_DROP: usize = 18;
pub(crate) const R_KEEP_DROP_NS: usize = 19;
/// Batched TLAS build calls (`VICTORY_VK_RT_TLAS_BATCH`): `tlas` over this
/// is the TLASes per call.
pub(crate) const R_TLAS_BATCHES: usize = 20;
/// TLAS slot refreshes recorded (`Heap::record_refresh_accel`, the tagged
/// compare-and-swap), the slots they name, and refreshes that could not be
/// recorded (no tags or program: the slots keep what the CPU wrote).
pub(crate) const R_REFRESH: usize = 21;
pub(crate) const R_REFRESH_SLOTS: usize = 22;
pub(crate) const R_REFRESH_ERR: usize = 23;
/// TLAS builds into the structure already at their console address
/// (`VICTORY_VK_RT_TLAS_INPLACE`); `tlas` less this made a new one.
pub(crate) const R_TLAS_INPLACE: usize = 24;
/// Decodes of [`R_DECODE`] given a kept copy of the same bytes, decoded
/// into a new kept block, and decoded into the scratch (the cache full);
/// `VICTORY_VK_RT_DECODE_CACHE`.
pub(crate) const R_DECODE_HIT: usize = 25;
pub(crate) const R_DECODE_MISS: usize = 26;
pub(crate) const R_DECODE_FALLBACK: usize = 27;
/// `VirtualQuery` calls of the decode's readability checks.
pub(crate) const R_VQ: usize = 28;
/// BLAS requests not built: the structure at their address was built from
/// the same descriptors and the same decoded bytes (`VICTORY_VK_RT_SKIP_SAME`).
pub(crate) const R_BLAS_SKIP: usize = 29;
/// BLAS requests with the descriptors and shape of the structure at their
/// address whose content is not known (a geometry the card reads from title
/// memory as it is), built.
pub(crate) const R_SAME_UNKNOWN: usize = 30;
/// Wave 16A audit: the vertex buffers of the BLAS requests read from title
/// memory as they are (not decoded), by the memory class of their home (A
/// in PC memory, B section views on the card, C card memory; 3 = not
/// resolved), and their bytes ([`vb_class_slot`]).
pub(crate) const R_VB_CLASS: usize = 31;
pub(crate) const R_VB_CLASS_B: usize = 35;
/// Wave 16A audit: title structure calls (ops) recorded with nothing else
/// recorded since the previous op in the same recording (no draw, dispatch,
/// copy, clear or value write between): ops a deferred merge could fold
/// into one build call.
pub(crate) const R_OPS_ADJ: usize = 39;
/// Wave 16A: `VirtualQuery` calls the per-batch memo answered
/// (`decode::readable_len`).
pub(crate) const R_VQ_MEMO: usize = 40;
/// Wave 16A: decoded blocks made in card memory (`decode::DecodeCache`) and
/// TLAS remap tables staged in card memory.
pub(crate) const R_DECODE_BAR: usize = 41;
pub(crate) const R_TABLE_BAR: usize = 42;
/// Wave 17A (`VICTORY_VK_W17A_OPT`): title build calls (ops) folded into
/// the pending batch of the one before (`vklist::Side::record_rt_op`), and
/// the batches recorded (each one `execute_op`: one `external`, one build
/// call a run of BLASes); `ops` counts batches with the switch on.
pub(crate) const R_W17_MERGED: usize = 43;
pub(crate) const R_W17_BATCHES: usize = 44;
/// Wave 17A: title ops seen by the merge (folded or not, copies included).
pub(crate) const R_W17_OPS_IN: usize = 45;
/// Triangle geometries built whose descriptor names a `Transform3x4`
/// (counted with `VICTORY_VK_RT_TRANSFORM` off too: does the title use
/// them?); of those, with the switch on, the matrices read where they are
/// (`direct`), copied into the build's scratch (`staged`), and unreadable or
/// not finite (the geometry left inactive, `missing`).
pub(crate) const R_TX_SEEN: usize = 46;
pub(crate) const R_TX_DIRECT: usize = 47;
pub(crate) const R_TX_STAGED: usize = 48;
pub(crate) const R_TX_MISSING: usize = 49;
/// Triangle geometries with the winding-flip bit (bit 15 of the vertex
/// stride) on an indexed geometry that is not a meshlet one (where only the
/// meshlet decoder applies it).
pub(crate) const R_FLIP_NON_MESHLET: usize = 50;
/// GPU remap miss counters harvested in the 10 s window (see [`REMAP_STATS`]).
pub(crate) const R_REMAP_MISS: usize = 51;
pub(crate) const R_MASK_CLEARED: usize = 52;
pub(crate) const R_REMAP_NULL: usize = 53;
pub(crate) const R_ACTIVE_MISS: usize = 54;
/// Async static BLAS compaction: queried, compacted, bytes saved (10 s).
pub(crate) const R_COMPACT_QUERIED: usize = 55;
pub(crate) const R_COMPACT_DONE: usize = 56;
pub(crate) const R_COMPACT_SAVED_B: usize = 57;
/// LRU-evicted BLASes an instance named (queued to be built again) and
/// those built again from their recipes (`recipes`).
pub(crate) const R_NAMED_AFTER_EVICT: usize = 58;
pub(crate) const R_REBUILT_AFTER_EVICT: usize = 59;
const R_N: usize = 60;

/// Cumulative bytes reclaimed by async static BLAS compaction.
static COMPACT_SAVED_TOTAL: AtomicU64 = AtomicU64::new(0);
/// Wave D: map entries swapped to a defrag clone (`drain_defrag_batch`).
static DEFRAG_SWAPPED: AtomicU64 = AtomicU64::new(0);

/// [`R_VB_CLASS`]'s slot of a vertex buffer's home class (`None`: it did
/// not resolve).
#[cfg(all(windows, feature = "vk"))]
pub(crate) fn vb_class_slot(class: Option<victory_mem::Class>) -> usize {
    match class {
        Some(victory_mem::Class::InPlace) => 0,
        Some(victory_mem::Class::Section) => 1,
        Some(victory_mem::Class::CardArena) => 2,
        None => 3,
    }
}

/// `VICTORY_VK_W16A_OPT` (Wave 16A; on unless `0`, lap-flippable with
/// `VICTORY_BENCH_AB` / `VICTORY_AB`): the structure builds' inputs in card
/// memory (TLAS instance records, remap tables, decoded indices and
/// positions), the per-batch `VirtualQuery` memo, and fewer barriers in the
/// depth twins' copies (`vk_tex::twin`). `=0`: as before (bf7e48980).
pub(crate) fn w16a_opt() -> bool {
    crate::toggled!("VICTORY_VK_W16A_OPT", on)
}

/// `VICTORY_VK_W17A_OPT` (Wave 17A; on unless `0`, lap-flippable with
/// `VICTORY_BENCH_AB` / `VICTORY_AB`; read once per recording): the depth
/// twins' copies scoped to the views' subresources and kept in the twin
/// across a list's dispatches (`vk_tex::twin`, `vklist::Side::flush_twins`),
/// and a list's adjacent structure builds recorded as one batch
/// (`vklist::Side::record_rt_op`). `=0`: as e1233f62f.
pub(crate) fn w17a_opt() -> bool {
    crate::toggled!("VICTORY_VK_W17A_OPT", on)
}

/// Wave 19A's parts.
pub(crate) const W19A_ALL: u32 = W19A_FAST_CLEAR | W19A_R1Z2_DIRECT | W19A_STATIC_TRACE;
/// Wave 19A's parts on by default: bits 1 and 2 (run 2082: moving p50
/// -2.4 ms, p99 -9.2). Bit 4 is opt-in (`=7`): with it on too, run 2081
/// read +1.4 ms p50 (its BLASes are rebuilt ~80 a second, and a
/// `PREFER_FAST_TRACE` build costs more).
pub(crate) const W19A_DEFAULT: u32 = W19A_FAST_CLEAR | W19A_R1Z2_DIRECT;
/// Wave 19A: whole-target clears deferred into the next pass's load op.
pub(crate) const W19A_FAST_CLEAR: u32 = 1;
/// Wave 19A: r1z2 depth planes copied by a depth-writing draw, no buffer.
pub(crate) const W19A_R1Z2_DIRECT: u32 = 2;
/// Wave 19A: non-refitted BLASes built `PREFER_FAST_TRACE`.
pub(crate) const W19A_STATIC_TRACE: u32 = 4;

/// `VICTORY_VK_W19A_OPT` (Wave 19A; on unless `0`, lap-flippable with
/// `VICTORY_BENCH_AB` / `VICTORY_AB`): a bit mask of the parts on. Unset (or
/// not a number): [`W19A_DEFAULT`] (bits 1 and 2); a number: those bits
/// (`=7`: all three; `=1`: the fast clears alone). `=0`: as 60b9c0b8a. Read at each use
/// (clears, copies, structure builds); an A/B flips the whole mask between
/// laps (on: the mask, off: 0).
pub(crate) fn w19a_bits() -> u32 {
    if !crate::toggled!("VICTORY_VK_W19A_OPT", on) {
        return 0;
    }
    static MASK: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MASK.get_or_init(|| {
        let mask = std::env::var("VICTORY_VK_W19A_OPT")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|&m| m != 0)
            .map_or(W19A_DEFAULT, |m| m & W19A_ALL);
        tracing::info!(
            mask,
            "vk VICTORY_VK_W19A_OPT parts (1 fast clear, 2 r1z2 direct, 4 static BLAS fast trace)"
        );
        mask
    })
}

/// Wave 17A: whether the builds `next` may join the pending batch
/// `pending` (one `execute_op`, title order kept inside it): not after a
/// TLAS build (the batch ends with its TLASes), and no destination or
/// refit source of `next` is a destination or source of the batch's, or
/// the other way round (a build that reads or rewrites what an earlier one
/// of the batch writes is recorded after that one's batch).
pub(crate) fn rt_may_join(pending: &[OwnedBuild], next: &[OwnedBuild]) -> bool {
    if pending.iter().any(|b| b.is_tlas) {
        return false;
    }
    let touches = |b: &OwnedBuild, va: u64| va != 0 && (b.dest_va == va || b.source_va == va);
    !next.iter().any(|n| {
        pending
            .iter()
            .any(|p| touches(p, n.dest_va) || touches(p, n.source_va))
    })
}

pub(crate) fn rt10(i: usize, n: u64) {
    RT10[i].fetch_add(n, Ordering::Relaxed);
}

/// The builder's 10 s line (`vk RT: 10 s`), with hardware RT active only:
/// from `descriptor`'s 10 s split, beside it.
pub fn log_10s() {
    #[cfg(all(windows, feature = "vk"))]
    if let Some(m) = host::manager_if_made() {
        m.log_10s();
    }
    // Wave 16A audit (any vk run): the recorder's copies by site.
    #[cfg(all(windows, feature = "vk"))]
    if crate::backend::selected() == crate::backend::Backend::Vk {
        crate::vk_tex::twin::log_copy_sites();
    }
}

/// Counts one event, and says the first of each power of two.
fn count(i: usize, what: &str) {
    let n = STATS[i].fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        if i == S_SKIPPED && n >= 128 {
            tracing::info!(
                count = n,
                blas_empty = SKIP_WHY[W_BLAS_EMPTY].load(Ordering::Relaxed),
                blas_inactive = SKIP_WHY[W_BLAS_INACTIVE].load(Ordering::Relaxed),
                blas_err = SKIP_WHY[W_BLAS_ERR].load(Ordering::Relaxed),
                tlas_empty = SKIP_WHY[W_TLAS_EMPTY].load(Ordering::Relaxed),
                tlas_resolve = SKIP_WHY[W_TLAS_RESOLVE].load(Ordering::Relaxed),
                tlas_err = SKIP_WHY[W_TLAS_ERR].load(Ordering::Relaxed),
                geom_aabb = SKIP_WHY[W_GEOM_AABB].load(Ordering::Relaxed),
                geom_vfmt16 = SKIP_WHY[W_GEOM_VFMT16].load(Ordering::Relaxed),
                geom_vfmt_other = SKIP_WHY[W_GEOM_VFMT_OTHER].load(Ordering::Relaxed),
                geom_ifmt53 = SKIP_WHY[W_GEOM_IFMT53].load(Ordering::Relaxed),
                geom_ifmt_other = SKIP_WHY[W_GEOM_IFMT_OTHER].load(Ordering::Relaxed),
                geom_resolve = SKIP_WHY[W_GEOM_RESOLVE].load(Ordering::Relaxed),
                "vk RT: {what}"
            );
        } else {
            tracing::info!(count = n, "vk RT: {what}");
        }
    }
}

// ---------------------------------------------------------------------------
// The manager (the card's side)
// ---------------------------------------------------------------------------

#[cfg(all(windows, feature = "vk"))]
pub(crate) use host::RtKeep;

#[cfg(all(windows, feature = "vk"))]
mod decode;

mod recipes;

#[cfg(all(windows, feature = "vk"))]
mod host {
    use std::collections::{BTreeMap, HashMap};
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::{Arc, Mutex, OnceLock, RwLock};

    use ash::vk;
    use victory_mem::{GpuEpoch, Range};
    use victory_vk::addr::AddrTable;
    use victory_vk::backend::Backend;
    use victory_vk::list::Recorder;
    use victory_vk::rt::decoded::DecodedBlock;
    use victory_vk::rt::remap::{RemapPass, RemapTable};
    use victory_vk::rt::{self, Accel, BlasJob, BlasOut, BuildScratch, Geometry, ScratchStock};
    use victory_vk::submit::QueueKind;

    use super::*;

    /// `VICTORY_VK_RT_STOCK` (default on; `=0` the old per-recording pool):
    /// scratch chunks of finished recordings go to a shared stock and the
    /// next recordings take them, instead of each recording allocating its
    /// own and freeing it at its end. Strictly the same builds and memory
    /// lifetimes (a chunk is reused only after its recording has run).
    fn stock_on() -> bool {
        crate::toggled!("VICTORY_VK_RT_STOCK", on)
    }

    /// `VICTORY_VK_RT_STOCK_MB` (default 96; it was 64): device-local scratch
    /// bytes the stock keeps (host-visible staging: half of it). The stock's
    /// chunks now come in power-of-two size classes (`rt::chunk_bytes`), up
    /// to 2x a block, and the least recently used are shed. Run 1882 held 62
    /// of 64 MB and 29 of 32 MB and still made and freed ~10 chunks a second,
    /// so the cap gets a third more room for the rounding.
    fn stock_cap() -> u64 {
        static ENV: OnceLock<Option<u64>> = OnceLock::new();
        let env = *ENV.get_or_init(|| {
            std::env::var("VICTORY_VK_RT_STOCK_MB")
                .ok()
                .and_then(|v| v.trim().parse().ok())
        });
        let default_mb = if victory_vk::mem::tight_vram() {
            24
        } else {
            96
        };
        env.unwrap_or(default_mb) << 20
    }

    /// `VICTORY_VK_RT_REMAP_CACHE` (default on): a TLAS build takes the BLAS
    /// remap table (and the BLASes it pins) made for the current BLAS set
    /// instead of walking the whole map and placing every entry again. The
    /// same table: it is made again whenever a BLAS is added, replaced or
    /// removed.
    fn remap_cache_on() -> bool {
        crate::toggled!("VICTORY_VK_RT_REMAP_CACHE", on)
    }

    /// Always on (runs 2072..2089): a full BLAS rebuild at an
    /// address that holds a BLAS of the same shape (and is no copy's) writes
    /// that structure in place (as the console does) instead of making a new
    /// one and retiring the old: no create/destroy, no grace queue, the
    /// address and the TLAS remap table stay.
    fn inplace_on() -> bool {
        true
    }

    /// `VICTORY_VK_RT_REFIT` (default on, runs 2072..2089): the title's
    /// `ALLOW_UPDATE` BLASes are built updatable and its `PERFORM_UPDATE`
    /// requests are refits (`UPDATE` mode) of their source, in place when the
    /// source is the destination, instead of full builds. `=0`: every BLAS is
    /// built non-updatable and a `PERFORM_UPDATE` request is a full build (in
    /// place when the destination holds one of the same shape): sandbar
    /// 2ebfc2b95 found skinned BLAS refits left stale RT self-shadows and
    /// lighting stuck to characters.
    fn refit_on() -> bool {
        crate::toggled!("VICTORY_VK_RT_REFIT", on)
    }

    /// `VICTORY_VK_RT_TRANSFORM` (default on; `=0` the descriptor's
    /// `Transform3x4` is ignored, as before): a triangle geometry whose
    /// console descriptor names a 3x4 matrix is built with it
    /// (`transformData`): read where it is when the card can (16-byte
    /// aligned, resolved), else copied from title memory into the build's
    /// scratch; a matrix that cannot be read, or is not finite, leaves the
    /// geometry inactive rather than at the BLAS origin (sandbar 18f73068e).
    fn transform_on() -> bool {
        crate::toggled!("VICTORY_VK_RT_TRANSFORM", on)
    }

    /// Always on:
    /// consecutive TLAS builds of one title call ([`tlas_run`]) are recorded
    /// together: one remap table upload, one pre-barrier, every remap
    /// dispatch, one remap barrier, one `vkCmdBuildAccelerationStructuresKHR`
    /// over all of them (the card overlaps the builds), one build barrier and
    /// one descriptor-slot barrier, instead of that chain once per TLAS with
    /// an `ALL_COMMANDS` drain between them (run 1786: ~2 TLAS per call, 5 a
    /// frame). The same structures, slots and postbuild sizes, in title order.
    fn tlas_batch_on() -> bool {
        true
    }

    /// `VICTORY_VK_W36_OPT` (Wave 36; on unless `0`, lap-flippable with
    /// `VICTORY_BENCH_AB` / `VICTORY_AB`, which set victory-vk's switch in
    /// `ab::sync_switches`): fewer barriers per structure build op
    /// (`build_tlas_batch`), cached TLAS sizes (`rt::tlas_sizes`) and
    /// retired structure sets dropped off the retiring thread
    /// (`RtKeep::drop`). `=0`: as 24341385d. Read once per op.
    pub(crate) fn w36_on() -> bool {
        victory_vk::w36::on()
    }

    /// `VICTORY_VK_RT_TLAS_INPLACE` (default on; `=0` a new structure every
    /// build, as before): a TLAS build at a console address whose host TLAS
    /// has room for the instances rebuilds that structure in place, as the
    /// console does, so a console TLAS keeps one host address. The lifted
    /// ray queries take that address when their dispatch is *recorded*
    /// (`vklist` `bind_stage`, a root SRV), and a TLAS build changes the map
    /// when it is recorded too, not when the card runs it. With a new
    /// structure per build a trace could name a TLAS whose build the card
    /// had not run yet (lists recorded in another order than submitted),
    /// or one older than the console's: the RT reflections (the deck's
    /// glass door, run 1817) flickered between those states. In place, a
    /// trace reads whatever the card built there last, in queue order.
    fn tlas_inplace_on() -> bool {
        crate::toggled!("VICTORY_VK_RT_TLAS_INPLACE", on)
    }

    /// How many TLAS builds at the head of `builds` go into one batch: the
    /// consecutive ones up to (not including) the first that names a
    /// destination already in the run (a race inside one build call, and the
    /// later build must win its slots). At least 1 when the head is a TLAS.
    pub(super) fn tlas_run(builds: &[OwnedBuild]) -> usize {
        let mut seen: Vec<u64> = Vec::new();
        let mut n = 0;
        for b in builds {
            if !b.is_tlas || (n > 0 && seen.contains(&b.dest_va)) {
                break;
            }
            seen.push(b.dest_va);
            n += 1;
        }
        n
    }

    /// The shape of a BLAS build (what its storage size and an update's
    /// validity depend on: geometry count, per geometry the format, stride,
    /// vertex count, index use and type, triangle count and opacity, and the
    /// build flags).
    pub(super) fn shape_key(geoms: &[Geometry], updatable: bool) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::hash::DefaultHasher::new();
        updatable.hash(&mut h);
        geoms.len().hash(&mut h);
        for g in geoms {
            g.vertex_format.as_raw().hash(&mut h);
            g.vertex_stride.hash(&mut h);
            g.max_vertex.hash(&mut h);
            g.indices.map(|(_, t)| t.as_raw()).hash(&mut h);
            g.triangles.hash(&mut h);
            g.opaque.hash(&mut h);
            g.no_duplicate_any_hit.hash(&mut h);
            // (an update keeps whether there is a transform, not its address)
            g.transform.is_some().hash(&mut h);
        }
        h.finish()
    }

    /// The title's descriptors and flags of a BLAS request (the census's
    /// "same as the last build at this address").
    pub(super) fn desc_key(b: &OwnedBuild) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::hash::DefaultHasher::new();
        (b.flags & !TITLE_PERFORM_UPDATE).hash(&mut h);
        b.geometries.hash(&mut h);
        h.finish()
    }

    /// What a console structure address names.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum AsKind {
        Blas,
        Tlas,
    }

    /// A host structure that lives until its last holder lets go (the map,
    /// the lists that build into it or name it); then it is retired after
    /// everything submitted so far.
    pub(super) struct Owned {
        accel: Option<Accel>,
        /// For a TLAS: every BLAS whose device address was in the remap table
        /// when this TLAS was built. Kept alive until this TLAS itself is
        /// retired so an infrequently-rebuilt TLAS can never trace into a freed
        /// BLAS buffer (runs 1567/1569 `CS_RaytracingResolve` UAF). Shared by
        /// every TLAS built over the same BLAS set (`RemapCache`). A TLAS
        /// rebuilt in place (`tlas_inplace_on`) swaps in the set of its
        /// newest build ([`Owned::swap_refs`]).
        refs: Mutex<Option<Arc<RefSnap>>>,
        b: &'static Backend,
    }

    impl Owned {
        fn new(b: &'static Backend, accel: Accel) -> Arc<Owned> {
            Self::with_refs(b, accel, None)
        }

        fn with_refs(b: &'static Backend, accel: Accel, refs: Option<Arc<RefSnap>>) -> Arc<Owned> {
            rt10(R_AS_MADE, 1);
            Arc::new(Owned {
                accel: Some(accel),
                refs: Mutex::new(refs),
                b,
            })
        }

        /// A TLAS rebuilt in place: `refs` (the BLASes its new build names)
        /// replaces what the last build named, which is returned (the
        /// building list holds it until it has run: traces of the old
        /// contents are before the rebuild on the card).
        fn swap_refs(&self, refs: Arc<RefSnap>) -> Option<Arc<RefSnap>> {
            self.refs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .replace(refs)
        }

        fn accel(&self) -> Option<&Accel> {
            self.accel.as_ref()
        }

        pub(super) fn address(&self) -> vk::DeviceAddress {
            self.accel.as_ref().map_or(0, |a| a.address)
        }

        pub(super) fn size(&self) -> u64 {
            self.accel.as_ref().map_or(0, |a| a.size)
        }
    }

    impl Drop for Owned {
        fn drop(&mut self) {
            let Some(accel) = self.accel.take() else {
                return;
            };
            rt10(R_AS_FREED, 1);
            let dev = self.b.dev.clone();
            // Everything that can name the structure is already submitted
            // (a list that builds into it or reads it holds it until it
            // has run).
            let at = self.b.submit.handle().submitted();
            self.b
                .submit
                .retire()
                .after(at, Box::new(move || rt::destroy(&dev, accel)));
        }
    }

    pub(super) struct Entry {
        kind: AsKind,
        accel: Arc<Owned>,
        /// Last frame this structure was built/copied or stamped as hit by
        /// `RemapPass` during a TLAS build (updated under shared read lock).
        last_used: AtomicU64,
        /// A BLAS's build shape (`shape_key`; 0 unknown: a copy, a TLAS).
        shape: u64,
        /// Built updatable (`VICTORY_VK_RT_REFIT=1`): a refit source.
        updatable: bool,
        /// The structure is also another address's (a copy, a compaction):
        /// never written in place.
        aliased: bool,
        /// The title's descriptors of the last build here (`desc_key`).
        desc: AtomicU64,
        /// The content of the last build here (`content_key`: every source
        /// decoded and hashed); 0 unknown.
        content: AtomicU64,
        /// The title's arena range this BLAS's build owned
        /// (`OwnedBuild::span`); 0 unknown (never range-evicted).
        span: u64,
        /// What a BLAS is built again from after an LRU eviction
        /// (`recipes::recipe_of`, the title's last request here); `None`:
        /// a TLAS, or a BLAS with nothing to build it from (never evicted).
        recipe: Mutex<Option<Arc<OwnedBuild>>>,
    }

    impl Entry {
        fn new(kind: AsKind, accel: Arc<Owned>, shape: u64, updatable: bool, desc: u64) -> Entry {
            Entry {
                kind,
                accel,
                last_used: AtomicU64::new(crate::frame::current()),
                shape,
                updatable,
                aliased: false,
                desc: AtomicU64::new(desc),
                content: AtomicU64::new(0),
                span: 0,
                recipe: Mutex::new(None),
            }
        }

        fn with_recipe(self, recipe: Option<Arc<OwnedBuild>>) -> Entry {
            *self.recipe.lock().unwrap_or_else(|e| e.into_inner()) = recipe;
            self
        }

        /// The recipe now (`Entry::recipe`).
        fn recipe_now(&self) -> Option<Arc<OwnedBuild>> {
            self.recipe
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
        }

        fn with_content(self, content: u64) -> Entry {
            self.content.store(content, Ordering::Relaxed);
            self
        }

        fn with_span(mut self, span: u64) -> Entry {
            self.span = span;
            self
        }

        /// The arena span [`super::stale_overlaps`] reads: a BLAS's known one.
        fn known_span(&self) -> Option<u64> {
            (self.kind == AsKind::Blas && self.span > 0).then_some(self.span)
        }
    }

    /// `VICTORY_VK_RT_SKIP_SAME` (default on; `=0` every request is built): a
    /// BLAS request is not built when the structure at its address (its own,
    /// no copy's) was last built from the same descriptors and flags, of the
    /// same shape, and from the same bytes of every source, all of them
    /// decoded on the host and hashed (`decode`, with
    /// `VICTORY_VK_RT_DECODE_CACHE`): the build would write what is there.
    /// Its postbuild sizes are still given. A request whose card input is
    /// title memory read as it is (any other format) is always built.
    fn skip_same_on() -> bool {
        crate::toggled!("VICTORY_VK_RT_SKIP_SAME", on)
    }

    /// `VICTORY_VK_RT_SIZES_CACHE` (default on; `=0` a driver query per
    /// build): BLAS build sizes come from a cache by shape
    /// (`victory_vk::rt::JobOpts::cache_sizes`).
    fn sizes_cache_on() -> bool {
        crate::toggled!("VICTORY_VK_RT_SIZES_CACHE", on)
    }

    /// The content of a BLAS build from its geometries' tokens
    /// (`resolve_geometry_ext`): `None` if any is unknown; never 0.
    pub(super) fn content_key(tokens: &[Option<u128>]) -> Option<u64> {
        let mut bytes = Vec::with_capacity(tokens.len() * 16);
        for t in tokens {
            bytes.extend_from_slice(&(*t)?.to_le_bytes());
        }
        Some(twox_hash::XxHash3_128::oneshot(&bytes) as u64 | 1)
    }

    /// Where a TLAS build goes (`VkRtManager::tlas_storage`).
    enum TlasStorage {
        /// A new structure (not in the map until it is built).
        Fresh(Accel),
        /// The structure already at the console address, rebuilt in place.
        InPlace(Arc<Owned>),
    }

    impl TlasStorage {
        fn accel(&self) -> &Accel {
            match self {
                TlasStorage::Fresh(a) => a,
                // `inplace_tlas` takes only a structure that has one.
                TlasStorage::InPlace(o) => o.accel().expect("an in-place TLAS has storage"),
            }
        }

        /// A build that was not recorded: a new structure is destroyed, an
        /// old one stays as it is.
        fn discard(self, dev: &victory_vk::device::Device) {
            if let TlasStorage::Fresh(a) = self {
                rt::destroy(dev, a);
            }
        }
    }

    /// Persistent BLAS-pin chain: incremental remap updates append only the
    /// newly built BLASes onto the prior snapshot instead of cloning ~11k
    /// `Arc<Owned>` every frame; compacted back to depth 0 on full rebuilds
    /// (every 64 delta steps or on any BLAS removal).
    struct RefSnap {
        _prev: Option<Arc<RefSnap>>,
        _added: Vec<Arc<Owned>>,
        depth: u32,
    }

    /// The BLAS remap table made for one BLAS set (`VkRtManager::blas_gen`)
    /// and the BLASes it names, which every TLAS built over it pins.
    struct RemapCache {
        generation: u64,
        table: Arc<RemapTable>,
        refs: Arc<RefSnap>,
    }

    /// Cached remap table plus incremental additive/overwrite deltas recorded
    /// under `as_map.write()` since `cache.generation`. Lock order is always
    /// `as_map` -> `remap_cache`.
    #[derive(Default)]
    struct RemapState {
        cache: Option<RemapCache>,
        /// Generation of `cache` that `pending_*` starts from (`None` if any
        /// deletion/overflow invalidated incremental patching).
        pending_from: Option<u64>,
        pending_to: u64,
        pending_pairs: Vec<(u64, u64)>,
        pending_refs: Vec<Arc<Owned>>,
    }

    impl RemapState {
        fn clear_pending(&mut self) {
            self.pending_from = None;
            self.pending_pairs.clear();
            self.pending_refs.clear();
        }

        fn record_blas_deltas(
            &mut self,
            new_gen: u64,
            pairs: impl Iterator<Item = (u64, u64, Arc<Owned>)>,
        ) {
            const MAX_PENDING: usize = 512;
            if self.pending_from.is_some()
                && self.pending_to + 1 == new_gen
                && self.pending_pairs.len() < MAX_PENDING
            {
                for (va, addr, owned) in pairs {
                    if self.pending_pairs.len() >= MAX_PENDING {
                        self.clear_pending();
                        return;
                    }
                    self.pending_pairs.push((va, addr));
                    self.pending_refs.push(owned);
                }
                self.pending_to = new_gen;
            } else {
                self.clear_pending();
            }
        }

        /// Wave H3a: record tombstone removals (`(va, 0)`) so LRU evictions and
        /// title frees incrementally patch `remap_cache` instead of walking all
        /// 9k `BTreeMap` entries and cloning/dropping 9k `Arc<Owned>` per frame.
        fn record_blas_removals(&mut self, new_gen: u64, vas: impl Iterator<Item = u64>) {
            const MAX_PENDING: usize = 512;
            if self.pending_from.is_some()
                && self.pending_to + 1 == new_gen
                && self.pending_pairs.len() < MAX_PENDING
            {
                for va in vas {
                    if self.pending_pairs.len() >= MAX_PENDING {
                        self.clear_pending();
                        return;
                    }
                    self.pending_pairs.push((va, 0));
                }
                self.pending_to = new_gen;
            } else {
                self.clear_pending();
            }
        }

        /// Wave H16b: additions and removals of one change, in the order
        /// they were made to the map (`(va, address, Some(structure))` an
        /// insert, `(va, 0, None)` a removal), so a key removed and then
        /// inserted again (or the reverse) in one batch ends as the map does.
        fn record_blas_changes(
            &mut self,
            new_gen: u64,
            changes: impl Iterator<Item = (u64, u64, Option<Arc<Owned>>)>,
        ) {
            const MAX_PENDING: usize = 512;
            if self.pending_from.is_some()
                && self.pending_to + 1 == new_gen
                && self.pending_pairs.len() < MAX_PENDING
            {
                for (va, addr, owned) in changes {
                    if self.pending_pairs.len() >= MAX_PENDING {
                        self.clear_pending();
                        return;
                    }
                    self.pending_pairs.push((va, addr));
                    if let Some(o) = owned {
                        self.pending_refs.push(o);
                    }
                }
                self.pending_to = new_gen;
            } else {
                self.clear_pending();
            }
        }
    }

    /// What one recording keeps for its builds: their scratch and the
    /// structures they write or name, until the list has run its last
    /// execution (it goes with the `Executable`).
    pub(crate) struct RtKeep {
        b: &'static Backend,
        scratch: Mutex<Option<BuildScratch>>,
        held: Mutex<Vec<Arc<Owned>>>,
        /// The BLAS sets the TLASes this recording rebuilds in place named
        /// before (`Owned::swap_refs`).
        held_refs: Mutex<Vec<Arc<RefSnap>>>,
        /// `(mapped_u64_ptr, u64_word_len)` of host-visible remap tables inside
        /// `self.scratch` to scan for GPU-stamped bit-63 BLAS liveness hits
        /// once the command buffer finishes (in `Drop`, before `scratch` is
        /// reset/returned).
        liveness_tables: Mutex<Vec<(usize, usize)>>,
        /// `mapped_u32_ptr` of 16-byte host-visible coherent GPU remap stats
        /// blocks (`[u32; 4]`) inside `self.scratch`, harvested in `Drop`.
        remap_stats: Mutex<Vec<usize>>,
        /// Pending compacted-size query results written into `self.scratch`
        /// by `rt::record_compact_size_queries`, harvested in `Drop`.
        compact_queries: Mutex<Vec<(rt::CompactQueryPool, usize, Vec<(u64, Arc<Owned>)>)>>,
        /// The kept decoded blocks this recording's builds read
        /// (`decode::DecodeCache`).
        decoded: Mutex<Vec<Arc<DecodedBlock>>>,
        /// Wave 16A (audit): the recorder's `work_mark` after the last op
        /// recorded ([`R_OPS_ADJ`]).
        last_mark: Mutex<Option<(usize, u32)>>,
    }

    impl RtKeep {
        pub(crate) fn new(b: &'static Backend) -> RtKeep {
            rt10(R_CBS, 1);
            let scratch = manager()
                .map(|m| m.take_scratch())
                .unwrap_or_else(|| BuildScratch::new(&b.dev));
            RtKeep {
                b,
                scratch: Mutex::new(Some(scratch)),
                held: Mutex::new(Vec::new()),
                held_refs: Mutex::new(Vec::new()),
                liveness_tables: Mutex::new(Vec::new()),
                remap_stats: Mutex::new(Vec::new()),
                compact_queries: Mutex::new(Vec::new()),
                decoded: Mutex::new(Vec::new()),
                last_mark: Mutex::new(None),
            }
        }
    }

    impl Drop for RtKeep {
        fn drop(&mut self) {
            let t0 = std::time::Instant::now();
            self.release();
            // The structures it held go with it (most stay in the map).
            // Wave 36 (W36-4): on the drop thread (`w36::drop_later`): the
            // BLAS sets of rebuilt TLASes are thousands of `Arc`s each, and
            // the last holder of a structure only queues its retirement
            // after what is submitted by then (later is as safe). Off, or
            // when the thread cannot take them: here, in this order.
            let held = std::mem::take(self.held.get_mut().unwrap_or_else(|e| e.into_inner()));
            let held_refs =
                std::mem::take(self.held_refs.get_mut().unwrap_or_else(|e| e.into_inner()));
            if !held.is_empty() || !held_refs.is_empty() {
                victory_vk::w36::drop_later((held, held_refs));
            }
            // The card is done with them (as with the scratch above).
            self.decoded
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
            rt10(R_KEEP_DROP, 1);
            rt10(R_KEEP_DROP_NS, t0.elapsed().as_nanos() as u64);
        }
    }

    impl RtKeep {
        fn release(&mut self) {
            let tables = std::mem::take(
                self.liveness_tables
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner()),
            );
            let stats = std::mem::take(
                self.remap_stats
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner()),
            );
            let compact_q = std::mem::take(
                self.compact_queries
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner()),
            );
            let s = self
                .scratch
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .take();
            if let Some(s) = s {
                // The last holder of the recording: the card is done with it
                // (or never saw it). Harvest GPU-stamped BLAS liveness and
                // remap-miss stats while the scratch mapping is still intact,
                // then return to pool.
                for ptr_usize in stats {
                    if ptr_usize == 0 {
                        continue;
                    }
                    // SAFETY: `ptr_usize` points into `s`'s host-visible
                    // coherent memory (16 bytes, 16-aligned), zeroed at record
                    // time and complete before `RtKeep::drop`.
                    let words = unsafe {
                        std::slice::from_raw_parts(ptr_usize as *const u32, rt::remap::STATS_WORDS)
                    };
                    let (miss, cleared, null, active) = (
                        u64::from(words[rt::remap::STAT_REMAP_MISS]),
                        u64::from(words[rt::remap::STAT_MASK_CLEARED]),
                        u64::from(words[rt::remap::STAT_REMAP_NULL]),
                        u64::from(words[rt::remap::STAT_ACTIVE_MISS]),
                    );
                    if miss != 0 {
                        REMAP_STATS[rt::remap::STAT_REMAP_MISS].fetch_add(miss, Ordering::Relaxed);
                        rt10(R_REMAP_MISS, miss);
                    }
                    if cleared != 0 {
                        REMAP_STATS[rt::remap::STAT_MASK_CLEARED]
                            .fetch_add(cleared, Ordering::Relaxed);
                        rt10(R_MASK_CLEARED, cleared);
                    }
                    if null != 0 {
                        REMAP_STATS[rt::remap::STAT_REMAP_NULL].fetch_add(null, Ordering::Relaxed);
                        rt10(R_REMAP_NULL, null);
                    }
                    if active != 0 {
                        REMAP_STATS[rt::remap::STAT_ACTIVE_MISS]
                            .fetch_add(active, Ordering::Relaxed);
                        rt10(R_ACTIVE_MISS, active);
                    }
                }
                if let Some(m) = manager() {
                    if !compact_q.is_empty() {
                        m.harvest_compact_queries(compact_q);
                    }
                    if !tables.is_empty() {
                        m.harvest_liveness(&tables);
                    }
                    m.return_scratch(s);
                } else {
                    for (pool, _, _) in compact_q {
                        pool.destroy(&self.b.dev);
                    }
                    s.destroy(&self.b.dev);
                }
            } else {
                for (pool, _, _) in compact_q {
                    pool.destroy(&self.b.dev);
                }
            }
        }
    }

    /// What the card work of one op leaves for the list's recorder.
    #[derive(Default)]
    pub(crate) struct Executed {
        /// Title ranges the builds read.
        pub named: Vec<Range>,
        /// `(title address, size)` of the postbuild sizes to store.
        pub postbuild: Vec<(u64, u64)>,
    }

    #[derive(Default)]
    struct SlotTrack {
        /// Console TLAS VA -> currently live heap slots naming it.
        by_va: HashMap<u64, Vec<u32>>,
        /// Heap slot -> console TLAS VA it currently names.
        by_slot: HashMap<u32, u64>,
    }

    impl SlotTrack {
        fn remove_slot(&mut self, slot: u32) {
            if let Some(old_va) = self.by_slot.remove(&slot) {
                if let Some(v) = self.by_va.get_mut(&old_va) {
                    if let Some(pos) = v.iter().position(|&s| s == slot) {
                        v.swap_remove(pos);
                    }
                    if v.is_empty() {
                        self.by_va.remove(&old_va);
                    }
                }
            }
        }

        fn set(&mut self, slot: u32, console_va: u64) {
            if let Some(&old_va) = self.by_slot.get(&slot) {
                if old_va == console_va {
                    return;
                }
                self.remove_slot(slot);
            }
            if console_va != 0 {
                self.by_slot.insert(slot, console_va);
                self.by_va.entry(console_va).or_default().push(slot);
            }
        }

        fn evict_range(&mut self, start: u64, end: u64) {
            let vas: Vec<u64> = self
                .by_va
                .keys()
                .copied()
                .filter(|&va| start <= va && va < end)
                .collect();
            for va in vas {
                if let Some(slots) = self.by_va.remove(&va) {
                    for s in slots {
                        if self.by_slot.get(&s) == Some(&va) {
                            self.by_slot.remove(&s);
                        }
                    }
                }
            }
        }
    }

    pub(super) struct VkRtManager {
        b: &'static Backend,
        /// Console structure address -> host structure (`BTreeMap` for O(log N)
        /// range eviction in `title_memory_freed`).
        as_map: RwLock<BTreeMap<u64, Entry>>,
        /// A built TLAS of no instances: what a view of a structure not yet
        /// built names (every ray misses).
        empty_tlas: Arc<Owned>,
        remap: RemapPass,
        /// Currently live heap slots that name a console TLAS.
        slots: Mutex<SlotTrack>,
        /// Replaced or evicted acceleration structures kept alive for a few
        /// frames so in-flight or concurrently recording command lists that
        /// read their address from the descriptor heap or push block never hit
        /// use-after-free before being submitted and retired.
        grace: Mutex<std::collections::VecDeque<(u64, Arc<Owned>)>>,
        /// Reusable completed `BuildScratch` buffers (capped in count and byte
        /// size so large spike allocations are freed instead of pinned), with
        /// `VICTORY_VK_RT_STOCK=0`.
        scratch_pool: Mutex<Vec<BuildScratch>>,
        /// The scratch chunks of finished recordings (`stock_on`).
        stock: Arc<ScratchStock>,
        /// Bumped (under the map's write lock) whenever a BLAS is added,
        /// replaced or removed: the key of `remap_cache`.
        blas_gen: AtomicU64,
        remap_cache: Mutex<RemapState>,
        /// `victory_vk::rt::CHUNK_STATS` at the last 10 s line.
        chunk_last: Mutex<[u64; 8]>,
        /// Frame index of the last periodic VRAM summary log.
        last_log_frame: AtomicU64,
        /// Frame index of the last TLAS liveness harvest (only evict idle
        /// BLASes once harvests are actively running).
        last_harvest_frame: AtomicU64,
        /// Frame index of the last idle-BLAS LRU sweep.
        last_sweep_frame: AtomicU64,
        /// Total BLASes evicted by TLAS liveness LRU.
        lru_evicted: AtomicU64,
        /// LRU-evicted BLASes kept (masked) with their recipes, and those
        /// named since, to build again (`recipes`). Lock order: `as_map`
        /// before this; never with `remap_cache` held.
        evicted: Mutex<super::recipes::Evicted>,
        /// Decoded title geometry by source (`VICTORY_VK_RT_DECODE_CACHE`).
        decode_cache: super::decode::DecodeCache,
        /// `victory_vk::rt::SIZES_STATS` at the last 10 s line.
        sizes_last: Mutex<[u64; 2]>,
        /// Reusable query pools for static BLAS compacted-size queries.
        compact_pools: Mutex<Vec<rt::CompactQueryPool>>,
        /// Completed static BLASes queued for asynchronous `COMPACT` copy:
        /// `(console_va, uncompacted_owned, compacted_size)`.
        compact_queue: Mutex<std::collections::VecDeque<(u64, Arc<Owned>, u64)>>,
        /// Frame index of the last `drain_compact_batch` execution (used to
        /// coalesce small trickle compactions into batches so `blas_gen` and
        /// `remap_cache` are not churned every frame).
        last_compact_frame: AtomicU64,
        /// Wave D: frame index of the last `drain_defrag_batch` pass.
        last_defrag_frame: AtomicU64,
    }

    static MGR: OnceLock<VkRtManager> = OnceLock::new();

    /// Returns the RT manager only if it has already been initialized.
    /// Eviction, slot-cleanup, and diagnostic hooks use this so they never
    /// lazily boot the Vulkan backend when no acceleration structures exist.
    pub(super) fn manager_if_made() -> Option<&'static VkRtManager> {
        MGR.get()
    }

    /// The manager, made at first use; `None` when hardware RT is not
    /// requested, the backend or the card cannot, or it could not be made
    /// (a few tries: the card's queue may be busy at the first).
    pub(super) fn manager() -> Option<&'static VkRtManager> {
        static INIT: Mutex<()> = Mutex::new(());
        static TRIES: AtomicU32 = AtomicU32::new(0);
        if !requested() {
            return None;
        }
        if let Some(m) = MGR.get() {
            return Some(m);
        }
        let _g = INIT.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(m) = MGR.get() {
            return Some(m);
        }
        if TRIES.load(Ordering::Relaxed) >= 8 {
            return None;
        }
        let b = crate::backend::vk()?;
        match VkRtManager::new(b) {
            Ok(m) => {
                tracing::info!(
                    "vk RT: structure builder on the card's RT cores (VICTORY_VK_HW_RT=1)"
                );
                Some(MGR.get_or_init(|| m))
            }
            Err(e) => {
                let n = TRIES.fetch_add(1, Ordering::Relaxed) + 1;
                tracing::warn!(error = %e, try_ = n, "vk RT: VICTORY_VK_HW_RT=1 requested, the manager could not be made");
                None
            }
        }
    }

    /// `RemapTable::build` panics when entries cannot be placed (more than 64
    /// of one hash); a title thread must not.
    /// Entries with host address 0 are evicted BLASes' masked keys
    /// (`RemapTable::build_with_masked`).
    fn remap_table(entries: &[(u64, u64)]) -> Option<RemapTable> {
        std::panic::catch_unwind(|| RemapTable::build_with_masked(entries)).ok()
    }

    impl VkRtManager {
        fn new(b: &'static Backend) -> Result<VkRtManager, String> {
            if !rt::supported(&b.dev) {
                return Err("the card has no acceleration structures and ray queries".into());
            }
            let h = b.submit.handle();
            if h.held(QueueKind::Graphics) {
                return Err("the graphics queue holds title work; trying again later".into());
            }
            let remap = RemapPass::new(&b.dev).map_err(|e| e.to_string())?;
            // The empty structure is built outside the title's order, once.
            let mut scratch = BuildScratch::new(&b.dev);
            let mut made = None;
            let ran = h.run_item_ex(QueueKind::Graphics, GpuEpoch::default(), &mut |_, cb| {
                made = Some(rt::build_tlas(&b.dev, cb, &mut scratch, &[]));
                rt::barrier(&b.dev, cb);
            });
            let done = match ran {
                Ok((_, _, e)) => h.wait_epoch(e, 10_000_000_000).map_err(|e| e.to_string()),
                Err(e) => Err(e.to_string()),
            };
            scratch.destroy(&b.dev);
            let tlas = match made {
                Some(Ok(t)) => t,
                Some(Err(e)) => return Err(format!("the empty structure: {e}")),
                None => return Err("the empty structure was not recorded".into()),
            };
            if !done? {
                // Leaked on purpose: the card may still use it.
                let _ = tlas;
                return Err("the empty structure's build timed out".into());
            }
            Ok(VkRtManager {
                b,
                as_map: RwLock::new(BTreeMap::new()),
                empty_tlas: Owned::new(b, tlas),
                remap,
                slots: Mutex::new(SlotTrack::default()),
                grace: Mutex::new(std::collections::VecDeque::new()),
                scratch_pool: Mutex::new(Vec::new()),
                stock: Arc::new(ScratchStock::new(&b.dev, stock_cap(), stock_cap() / 2)),
                blas_gen: AtomicU64::new(0),
                remap_cache: Mutex::new(RemapState::default()),
                chunk_last: Mutex::new([0; 8]),
                last_log_frame: AtomicU64::new(0),
                last_harvest_frame: AtomicU64::new(0),
                last_sweep_frame: AtomicU64::new(0),
                lru_evicted: AtomicU64::new(0),
                evicted: Mutex::new(super::recipes::Evicted::default()),
                decode_cache: super::decode::DecodeCache::new(),
                sizes_last: Mutex::new([0; 2]),
                compact_pools: Mutex::new(Vec::new()),
                compact_queue: Mutex::new(std::collections::VecDeque::new()),
                last_compact_frame: AtomicU64::new(0),
                last_defrag_frame: AtomicU64::new(0),
            })
        }

        /// Inserts `accel` at `dest_va`, deferring any previous structure at
        /// the exact same console address. (We intentionally do NOT evict
        /// neighbouring VAs using host `accel.size()`, because console RDNA2
        /// BVHs can be packed tighter than host Vulkan BVHs.)
        fn insert_entry(&self, dest_va: u64, entry: Entry) {
            let old = {
                let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
                let blas = entry.kind == AsKind::Blas;
                let delta = blas.then(|| (dest_va, entry.accel.address(), entry.accel.clone()));
                if blas {
                    self.evicted
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .built_by_title(dest_va);
                }
                let old = map.insert(dest_va, entry);
                let old_blas = old.as_ref().is_some_and(|o| o.kind == AsKind::Blas);
                if blas || old_blas {
                    let new_gen = self.blas_gen.fetch_add(1, Ordering::Release) + 1;
                    let mut st = self.remap_cache.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(d) = delta {
                        st.record_blas_deltas(new_gen, std::iter::once(d));
                    } else {
                        st.clear_pending();
                    }
                }
                old
            };
            self.defer_old(old);
        }

        /// Batch-inserts BLAS entries under a single `as_map.write()` lock and
        /// single `blas_gen` bump so `remap_for_tlas` can apply them
        /// incrementally. `rebuilt`: the entries are evicted BLASes built
        /// again from their recipes (`recipes::Evicted::take_wanted`); one
        /// the title freed meanwhile is not inserted.
        fn insert_blas_entries(&self, items: Vec<(u64, Entry)>, rebuilt: bool) {
            if items.is_empty() {
                return;
            }
            let mut olds = Vec::new();
            let (mut range_n, mut range_b) = (0u64, 0u64);
            {
                let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
                let mut ev = self.evicted.lock().unwrap_or_else(|e| e.into_inner());
                let mut changes = Vec::with_capacity(items.len());
                for (va, entry) in items {
                    debug_assert!(entry.kind == AsKind::Blas);
                    if rebuilt {
                        if !ev.rebuilt(va, true) {
                            // Freed while it was built: not kept.
                            olds.push(entry);
                            continue;
                        }
                        rt10(R_REBUILT_AFTER_EVICT, 1);
                    } else {
                        ev.built_by_title(va);
                    }
                    // Wave H16b (`VICTORY_VK_RT_RANGE_EVICT`): the BLASes
                    // whose arena range this one's live range proves freed
                    // (`stale_overlaps`), in this batch's order.
                    if entry.span > 0 {
                        for k in super::stale_overlaps(&map, va, entry.span, Entry::known_span) {
                            if let Some(e) = map.remove(&k) {
                                range_n += 1;
                                range_b += e.accel.size();
                                changes.push((k, 0, None));
                                olds.push(e);
                            }
                        }
                        // Evicted ones whose range it proves freed too.
                        let stale = ev.stale_overlaps(va, entry.span);
                        if !stale.is_empty() {
                            ev.forget(&stale);
                        }
                    }
                    changes.push((va, entry.accel.address(), Some(entry.accel.clone())));
                    if let Some(old) = map.insert(va, entry) {
                        olds.push(old);
                    }
                }
                drop(ev);
                if changes.is_empty() {
                    // Every rebuilt one was freed meanwhile: the map is as it was.
                    drop(map);
                    for old in olds {
                        self.defer_old(Some(old));
                    }
                    return;
                }
                let new_gen = self.blas_gen.fetch_add(1, Ordering::Release) + 1;
                let mut st = self.remap_cache.lock().unwrap_or_else(|e| e.into_inner());
                st.record_blas_changes(new_gen, changes.into_iter());
            }
            if range_n > 0 {
                H16B[H_RANGE_N].fetch_add(range_n, Ordering::Relaxed);
                H16B[H_RANGE_B].fetch_add(range_b, Ordering::Relaxed);
            }
            for old in olds {
                self.defer_old(Some(old));
            }
        }

        /// Reads back GPU-stamped bit-63 hits from completed remap tables and
        /// refreshes `Entry::last_used` under a shared read lock (zero stall).
        fn harvest_liveness(&self, tables: &[(usize, usize)]) {
            let now = crate::frame::current();
            let mut hits = Vec::new();
            for &(ptr_usize, word_len) in tables {
                if ptr_usize == 0 || word_len < 2 {
                    continue;
                }
                // SAFETY: `tables` points into `RtKeep`'s host-visible coherent
                // `BuildScratch::instances` chunk, which is still alive and
                // whose GPU command buffer has completed before `RtKeep::drop`.
                let words =
                    unsafe { std::slice::from_raw_parts(ptr_usize as *const u64, word_len) };
                for pair in words.chunks_exact(2) {
                    let console_va = pair[0];
                    if console_va != 0 && (pair[1] >> 63) != 0 {
                        hits.push(console_va);
                    }
                }
            }
            if !hits.is_empty() {
                let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
                // Hits on keys not in the map: evicted BLASes (masked, host
                // address 0) an instance named, queued to be built again.
                let mut absent = Vec::new();
                for va in hits {
                    if let Some(e) = map.get(&va) {
                        e.last_used.store(now, Ordering::Relaxed);
                    } else {
                        absent.push(va);
                    }
                }
                if !absent.is_empty() && super::recipes::rebuild_on() {
                    let mut ev = self.evicted.lock().unwrap_or_else(|e| e.into_inner());
                    let mut queued = 0u64;
                    for va in absent {
                        queued += u64::from(ev.named(va));
                    }
                    if queued > 0 {
                        rt10(R_NAMED_AFTER_EVICT, queued);
                    }
                }
                self.last_harvest_frame.store(now, Ordering::Relaxed);
            }
        }

        /// High-water cap (in MiB) above which idle BLASes (`>= 600` frames
        /// unused by any TLAS) may be evicted to bound multi-hour VRAM growth.
        /// Default: 1536 MiB (no idle eviction in normal play or benchmarks;
        /// `VICTORY_VK_RT_LRU_EVICT=0` or `VICTORY_VK_RT_LRU_EVICT_MB=0`
        /// disables idle eviction completely).
        fn lru_evict_cap_mb() -> u64 {
            static CAP: OnceLock<u64> = OnceLock::new();
            *CAP.get_or_init(|| {
                if std::env::var("VICTORY_VK_RT_LRU_EVICT")
                    .ok()
                    .is_some_and(|v| v.trim() == "0")
                {
                    return 0;
                }
                std::env::var("VICTORY_VK_RT_LRU_EVICT_MB")
                    .ok()
                    .and_then(|v| v.trim().parse().ok())
                    .unwrap_or(1536)
            })
        }

        /// 12-17 (`VICTORY_VK_RT_BLAS_PRESSURE_CAP_MB`, default 192; `0`: the
        /// normal cap always): the BLAS LRU cap while the card is at 95 % of
        /// its budget or more ([`victory_vk::mem::vram_pressure`], the last
        /// budget read: no Vulkan query here).
        ///
        /// **Why.** Over a 2.5 h session `blas_n` drifted from 666 (82 MB)
        /// to 18,068 (284 MB) with `lru_evicted=0`: live BLAS storage never
        /// reached the normal cap while the card sat over its budget and
        /// WDDM paged. Only idle BLASes (no TLAS for `BLAS_IDLE_FRAMES`)
        /// go, as under the normal cap; one named again is built again.
        fn pressure_cap_mb() -> u64 {
            static ENV: OnceLock<Option<u64>> = OnceLock::new();
            let env = *ENV.get_or_init(|| {
                std::env::var("VICTORY_VK_RT_BLAS_PRESSURE_CAP_MB")
                    .ok()
                    .and_then(|v| v.trim().parse().ok())
            });
            let default_mb = if victory_vk::mem::tight_vram() {
                128
            } else {
                192
            };
            env.unwrap_or(default_mb)
        }

        /// The BLAS LRU cap for a sweep: `normal` (0: no idle eviction at
        /// all), lowered to `pressure` (0: not lowered) while `pressed`.
        fn effective_cap_mb(normal: u64, pressure: u64, pressed: bool) -> u64 {
            if normal == 0 || !pressed || pressure == 0 {
                normal
            } else {
                normal.min(pressure)
            }
        }

        /// The cap [`Self::maybe_evict_idle`] uses now.
        fn lru_cap_now_mb() -> u64 {
            let pressed = victory_vk::mem::vram_pressure() >= victory_vk::mem::VramPressure::High;
            Self::effective_cap_mb(Self::lru_evict_cap_mb(), Self::pressure_cap_mb(), pressed)
        }

        /// Evicts idle BLASes (unreferenced by any TLAS for `BLAS_IDLE_FRAMES`
        /// frames) only when total live BLAS storage exceeds
        /// [`Self::lru_cap_now_mb`] (the normal cap, or under memory pressure
        /// the pressure cap), starting with the oldest entries until storage
        /// is back under the cap.
        fn maybe_evict_idle(&self) {
            const SWEEP_INTERVAL: u64 = 120;
            let blas_idle_frames: u64 = if victory_vk::mem::tight_vram() {
                240
            } else {
                600
            };
            let cap_mb = Self::lru_cap_now_mb();
            if cap_mb == 0 {
                return;
            }
            let cap_bytes = cap_mb << 20;
            let now = crate::frame::current();
            let last_harvest = self.last_harvest_frame.load(Ordering::Relaxed);
            if last_harvest == 0 || now.saturating_sub(last_harvest) > 120 {
                return;
            }
            let last_sweep = self.last_sweep_frame.load(Ordering::Relaxed);
            if now.saturating_sub(last_sweep) < SWEEP_INTERVAL {
                return;
            }
            if self
                .last_sweep_frame
                .compare_exchange(last_sweep, now, Ordering::Relaxed, Ordering::Relaxed)
                .is_err()
            {
                return;
            }
            // With rebuilds on (`recipes::rebuild_on`), only a BLAS with a
            // recipe goes: it is kept masked and built again when named.
            let rebuild = super::recipes::rebuild_on();
            let (mut total_bytes, mut stale): (u64, Vec<(u64, u64, u64)>) = {
                let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
                let mut total = 0u64;
                let mut stale = Vec::new();
                let mut no_recipe = 0u64;
                for (&va, e) in map.iter() {
                    if e.kind != AsKind::Blas {
                        continue;
                    }
                    let sz = e.accel.size();
                    total += sz;
                    let used = e.last_used.load(Ordering::Relaxed);
                    if now.saturating_sub(used) >= blas_idle_frames {
                        if rebuild && e.recipe_now().is_none() {
                            no_recipe += 1;
                            continue;
                        }
                        stale.push((used, va, sz));
                    }
                }
                if no_recipe > 0 {
                    super::recipes::EVICT_STATS[super::recipes::E_NO_RECIPE]
                        .fetch_add(no_recipe, Ordering::Relaxed);
                }
                (total, stale)
            };
            if total_bytes <= cap_bytes || stale.is_empty() {
                return;
            }
            // Evict least-recently-used idle BLASes first until back under cap.
            stale.sort_unstable_by_key(|&(used, _, _)| used);
            let mut to_evict = Vec::new();
            for (_, va, sz) in stale {
                if total_bytes <= cap_bytes {
                    break;
                }
                to_evict.push(va);
                total_bytes = total_bytes.saturating_sub(sz);
            }
            if to_evict.is_empty() {
                return;
            }
            let gone: Vec<Entry> = {
                let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
                let mut ev = self.evicted.lock().unwrap_or_else(|e| e.into_inner());
                let mut removed_vas = Vec::new();
                let gone: Vec<Entry> = to_evict
                    .into_iter()
                    .filter_map(|va| {
                        // Re-check under write lock in case a concurrent build
                        // or harvest refreshed this entry.
                        let still_stale = map.get(&va).is_some_and(|e| {
                            e.kind == AsKind::Blas
                                && now.saturating_sub(e.last_used.load(Ordering::Relaxed))
                                    >= blas_idle_frames
                                && (!rebuild || e.recipe_now().is_some())
                        });
                        if still_stale {
                            removed_vas.push(va);
                            let e = map.remove(&va)?;
                            // Kept masked in the remap table (the removal
                            // below leaves its key with host address 0) with
                            // what to build it again from.
                            if rebuild && let Some(r) = e.recipe_now() {
                                ev.evict(va, r);
                            }
                            Some(e)
                        } else {
                            None
                        }
                    })
                    .collect();
                drop(ev);
                if !gone.is_empty() {
                    let new_gen = self.blas_gen.fetch_add(1, Ordering::Release) + 1;
                    self.remap_cache
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .record_blas_removals(new_gen, removed_vas.into_iter());
                }
                gone
            };
            let n = gone.len() as u64;
            for e in gone {
                self.defer_old(Some(e));
            }
            if n > 0 {
                self.lru_evicted.fetch_add(n, Ordering::Relaxed);
            }
        }

        /// Pops a recycled `BuildScratch` from the pool or creates a fresh one.
        fn take_scratch(&self) -> BuildScratch {
            if stock_on() {
                return BuildScratch::with_stock(self.stock.clone());
            }
            let mut pool = self.scratch_pool.lock().unwrap_or_else(|e| e.into_inner());
            pool.pop().unwrap_or_else(|| BuildScratch::new(&self.b.dev))
        }

        /// Returns a completed `BuildScratch` to the pool if within count and
        /// byte caps; oversized spike scratches are freed immediately. One
        /// made with the stock gives its chunks back to it.
        fn return_scratch(&self, mut s: BuildScratch) {
            if s.stocked() {
                s.recycle(&self.b.dev);
                return;
            }
            const MAX_POOLED: usize = 4;
            const MAX_POOLED_BYTES: u64 = 16 << 20;
            let (dev_b, host_b) = s.bytes();
            if dev_b + host_b <= MAX_POOLED_BYTES {
                s.reset();
                let mut pool = self.scratch_pool.lock().unwrap_or_else(|e| e.into_inner());
                if pool.len() < MAX_POOLED {
                    pool.push(s);
                    return;
                }
            }
            s.destroy(&self.b.dev);
        }

        /// Periodic VRAM accounting for RT acceleration structures and scratch.
        fn maybe_log_memory(&self) {
            const INTERVAL_FRAMES: u64 = 250;
            let now = crate::frame::current();
            let last = self.last_log_frame.load(Ordering::Relaxed);
            if now.saturating_sub(last) < INTERVAL_FRAMES {
                return;
            }
            if self
                .last_log_frame
                .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
                .is_err()
            {
                return;
            }
            let (blas_n, blas_mb, blas_uniq_mb, tlas_n, tlas_mb) = {
                let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
                let (mut bn, mut bb, mut ub, mut tn, mut tb) = (0usize, 0u64, 0u64, 0usize, 0u64);
                let mut seen = std::collections::HashSet::with_capacity(map.len());
                for e in map.values() {
                    match e.kind {
                        AsKind::Blas => {
                            bn += 1;
                            let sz = e.accel.size();
                            bb += sz;
                            if seen.insert(Arc::as_ptr(&e.accel) as usize) {
                                ub += sz;
                            }
                        }
                        AsKind::Tlas => {
                            tn += 1;
                            tb += e.accel.size();
                        }
                    }
                }
                (
                    bn,
                    bb / (1024 * 1024),
                    ub / (1024 * 1024),
                    tn,
                    tb / (1024 * 1024),
                )
            };
            let (grace_n, grace_b) = {
                let g = self.grace.lock().unwrap_or_else(|e| e.into_inner());
                (g.len(), g.iter().map(|(_, a)| a.size()).sum::<u64>())
            };
            let (pool_n, pool_dev_b, pool_host_b) = {
                let p = self.scratch_pool.lock().unwrap_or_else(|e| e.into_inner());
                let (mut db, mut hb) = (0u64, 0u64);
                for s in p.iter() {
                    let (d, h) = s.bytes();
                    db += d;
                    hb += h;
                }
                (p.len(), db, hb)
            };
            let (stock_dev_b, stock_host_b, stock_n) = self.stock.held();
            tracing::info!(
                frame = now,
                blas_n,
                blas_mb,
                blas_uniq_mb,
                tlas_n,
                tlas_mb,
                grace_n,
                grace_mb = grace_b / (1024 * 1024),
                pool_n,
                pool_dev_mb = pool_dev_b / (1024 * 1024),
                pool_host_mb = pool_host_b / (1024 * 1024),
                stock_n,
                stock_dev_mb = stock_dev_b / (1024 * 1024),
                stock_host_mb = stock_host_b / (1024 * 1024),
                title_freed = STATS[S_EVICT].load(Ordering::Relaxed),
                lru_evicted = self.lru_evicted.load(Ordering::Relaxed),
                lru_cap_mb = Self::lru_cap_now_mb(),
                bvh_hook = crate::bvh_mem::free_hooked(),
                bvh_hook_freed = H16B[H_FREED_N].load(Ordering::Relaxed),
                bvh_hook_freed_mb = H16B[H_FREED_B].load(Ordering::Relaxed) / (1024 * 1024),
                bvh_frees = %format_args!("{:?}", crate::bvh_mem::counters()),
                range_evicted = H16B[H_RANGE_N].load(Ordering::Relaxed),
                range_evicted_mb = H16B[H_RANGE_B].load(Ordering::Relaxed) / (1024 * 1024),
                remap_misses = REMAP_STATS[rt::remap::STAT_REMAP_MISS].load(Ordering::Relaxed),
                remap_active_misses =
                    REMAP_STATS[rt::remap::STAT_ACTIVE_MISS].load(Ordering::Relaxed),
                blas_builds = STATS[S_BLAS].load(Ordering::Relaxed),
                tlas_builds = STATS[S_TLAS].load(Ordering::Relaxed),
                "vk RT: memory"
            );
        }

        /// The 10 s line: [`RT10`]'s counters (swapped to 0) and the scratch
        /// chunks allocated, freed and taken from the stock since the last.
        pub(super) fn log_10s(&self) {
            let c: [u64; R_N] = std::array::from_fn(|i| RT10[i].swap(0, Ordering::Relaxed));
            let tags = victory_vk::desc::heap::accel_tag_counts();
            let ch: [u64; 8] = {
                let now: [u64; 8] =
                    std::array::from_fn(|i| rt::CHUNK_STATS[i].load(Ordering::Relaxed));
                let mut last = self.chunk_last.lock().unwrap_or_else(|e| e.into_inner());
                let d = std::array::from_fn(|i| now[i].saturating_sub(last[i]));
                *last = now;
                d
            };
            let ms = |ns: u64| ns as f64 / 1e6;
            let mb = |b: u64| b as f64 / (1024.0 * 1024.0);
            let (stock_dev, stock_host, stock_n) = self.stock.held();
            let (dkept, dbytes, dused) = self.decode_cache.held();
            let sizes: [u64; 2] = {
                let now: [u64; 2] =
                    std::array::from_fn(|i| rt::SIZES_STATS[i].load(Ordering::Relaxed));
                let mut last = self.sizes_last.lock().unwrap_or_else(|e| e.into_inner());
                let d = std::array::from_fn(|i| now[i].saturating_sub(last[i]));
                *last = now;
                d
            };
            let skipped = STATS[S_SKIPPED].load(Ordering::Relaxed);
            let skip_why: [u64; 12] = std::array::from_fn(|i| SKIP_WHY[i].load(Ordering::Relaxed));
            let skip_why_sum: u64 = skip_why.iter().sum();
            tracing::info!(
                cbs = c[R_CBS],
                ops = c[R_OPS],
                ops_ms = %format_args!("{:.1}", ms(c[R_OPS_NS])),
                blas = %format_args!(
                    "new={} inplace={} refit={}",
                    c[R_BLAS_NEW], c[R_BLAS_INPLACE], c[R_BLAS_REFIT]
                ),
                title = %format_args!(
                    "update={} allow_update={} same_desc={} same_shape={}",
                    c[R_T_UPDATE], c[R_T_ALLOW], c[R_SAME_DESC], c[R_SAME_SHAPE]
                ),
                tlas = c[R_TLAS],
                tlas_calls = c[R_TLAS_BATCHES],
                tlas_inplace = c[R_TLAS_INPLACE],
                tlas_refresh = %format_args!(
                    "calls={} slots={} err={} tags=set:{}/zero:{}/cleared:{}",
                    c[R_REFRESH], c[R_REFRESH_SLOTS], c[R_REFRESH_ERR], tags[0], tags[1], tags[2]
                ),
                remap = %format_args!(
                    "made={} reused={} {:.1}ms",
                    c[R_REMAP_MADE], c[R_REMAP_REUSED], ms(c[R_REMAP_NS])
                ),
                decode = %format_args!("{} {:.1}ms", c[R_DECODE], ms(c[R_DECODE_NS])),
                as_made = c[R_AS_MADE],
                as_freed = c[R_AS_FREED],
                keep_drop = %format_args!("{} {:.1}ms", c[R_KEEP_DROP], ms(c[R_KEEP_DROP_NS])),
                chunks = %format_args!(
                    "alloc={}/{:.0}MB free={}/{:.0}MB reuse={}/{:.0}MB miss=fit:{}/empty:{}",
                    ch[0], mb(ch[1]), ch[2], mb(ch[3]), ch[4], mb(ch[5]), ch[6], ch[7]
                ),
                stock = %format_args!(
                    "{stock_n}/{:.0}MB+{:.0}MB{}",
                    mb(stock_dev),
                    mb(stock_host),
                    if stock_on() { "" } else { " off" }
                ),
                switches = %format_args!(
                    "inplace={} refit={} remap_cache={} tlas_batch={} tlas_inplace={} \
                     decode_cache={} skip_same={} sizes_cache={}",
                    u8::from(inplace_on()),
                    u8::from(refit_on()),
                    u8::from(remap_cache_on()),
                    u8::from(tlas_batch_on()),
                    u8::from(tlas_inplace_on()),
                    u8::from(super::decode::cache_on()),
                    u8::from(skip_same_on()),
                    u8::from(sizes_cache_on())
                ),
                dcache = %format_args!(
                    "hit={} miss={} fallback={} vq={} kept={}/{:.0}MB/{:.0}MB",
                    c[R_DECODE_HIT],
                    c[R_DECODE_MISS],
                    c[R_DECODE_FALLBACK],
                    c[R_VQ],
                    dkept,
                    mb(dbytes),
                    mb(dused)
                ),
                skip_same = %format_args!(
                    "skipped={} unknown={}",
                    c[R_BLAS_SKIP], c[R_SAME_UNKNOWN]
                ),
                sizes = %format_args!("hit={} miss={}", sizes[0], sizes[1]),
                w16a = %format_args!(
                    "on={} vq_memo={} decode_bar={} table_bar={} inputs_total=dev:{}/bar:{}/host_fallback:{} ops_adjacent={}",
                    u8::from(w16a_opt()),
                    c[R_VQ_MEMO],
                    c[R_DECODE_BAR],
                    c[R_TABLE_BAR],
                    rt::INPUT_STATS[0].load(Ordering::Relaxed),
                    rt::INPUT_STATS[1].load(Ordering::Relaxed),
                    rt::INPUT_STATS[2].load(Ordering::Relaxed),
                    c[R_OPS_ADJ]
                ),
                w17a = %format_args!(
                    "on={} rt_ops_in={} rt_batches={} rt_ops_merged={}",
                    u8::from(w17a_opt()),
                    c[R_W17_OPS_IN],
                    c[R_W17_BATCHES],
                    c[R_W17_MERGED]
                ),
                direct_vb = %format_args!(
                    "A_pc={}/{:.0}MB B_section={}/{:.0}MB C_card={}/{:.0}MB unresolved={}",
                    c[R_VB_CLASS],
                    mb(c[R_VB_CLASS_B]),
                    c[R_VB_CLASS + 1],
                    mb(c[R_VB_CLASS_B + 1]),
                    c[R_VB_CLASS + 2],
                    mb(c[R_VB_CLASS_B + 2]),
                    c[R_VB_CLASS + 3]
                ),
                tx = %format_args!(
                    "seen={} direct={} staged={} missing={}",
                    c[R_TX_SEEN],
                    c[R_TX_DIRECT],
                    c[R_TX_STAGED],
                    c[R_TX_MISSING]
                ),
                tx_opt = u8::from(transform_on()),
                flip_non_meshlet = c[R_FLIP_NON_MESHLET],
                skipped = %format_args!(
                    "total={} why_sum={} blas={}/{}/{} tlas={}/{}/{} geom={}/{}/{}/{}/{}/{}",
                    skipped,
                    skip_why_sum,
                    skip_why[W_BLAS_EMPTY],
                    skip_why[W_BLAS_INACTIVE],
                    skip_why[W_BLAS_ERR],
                    skip_why[W_TLAS_EMPTY],
                    skip_why[W_TLAS_RESOLVE],
                    skip_why[W_TLAS_ERR],
                    skip_why[W_GEOM_AABB],
                    skip_why[W_GEOM_VFMT16],
                    skip_why[W_GEOM_VFMT_OTHER],
                    skip_why[W_GEOM_IFMT53],
                    skip_why[W_GEOM_IFMT_OTHER],
                    skip_why[W_GEOM_RESOLVE],
                ),
                remap_misses = %format_args!(
                    "10s=miss:{}/mask_cleared:{}/active_miss:{}/null:{} total=miss:{}/mask_cleared:{}/active_miss:{}/null:{}",
                    c[R_REMAP_MISS],
                    c[R_MASK_CLEARED],
                    c[R_ACTIVE_MISS],
                    c[R_REMAP_NULL],
                    REMAP_STATS[rt::remap::STAT_REMAP_MISS].load(Ordering::Relaxed),
                    REMAP_STATS[rt::remap::STAT_MASK_CLEARED].load(Ordering::Relaxed),
                    REMAP_STATS[rt::remap::STAT_ACTIVE_MISS].load(Ordering::Relaxed),
                    REMAP_STATS[rt::remap::STAT_REMAP_NULL].load(Ordering::Relaxed),
                ),
                compact = %format_args!(
                    "on={} q={} done={} saved={:.0}MB(tot={:.0}MB) pend={}",
                    u8::from(rt::compact_on()),
                    c[R_COMPACT_QUERIED],
                    c[R_COMPACT_DONE],
                    mb(c[R_COMPACT_SAVED_B]),
                    mb(COMPACT_SAVED_TOTAL.load(Ordering::Relaxed)),
                    self.compact_queue.lock().unwrap_or_else(|e| e.into_inner()).len(),
                ),
                defrag = %{
                    let fills = rt::slab_fills(&self.b.dev);
                    let cap: u64 = fills.iter().map(|s| s.cap).sum();
                    let used: u64 = fills.iter().map(|s| s.used).sum();
                    format!(
                        "on={} slabs={} held={:.0}MB live={:.0}MB moved={} moved_mb={:.0} no_room={} swapped={}",
                        u8::from(rt::defrag_on()),
                        fills.len(),
                        mb(cap),
                        mb(used),
                        rt::DEFRAG_STATS[0].load(Ordering::Relaxed),
                        mb(rt::DEFRAG_STATS[1].load(Ordering::Relaxed)),
                        rt::DEFRAG_STATS[2].load(Ordering::Relaxed),
                        DEFRAG_SWAPPED.load(Ordering::Relaxed),
                    )
                },
                named_after_evict = c[R_NAMED_AFTER_EVICT],
                rebuilt_after_evict = c[R_REBUILT_AFTER_EVICT],
                evict = %format_args!(
                    "on={} held={} total=evicted:{}/named:{}/rebuilt:{}/forgotten:{}/no_recipe:{}",
                    u8::from(super::recipes::rebuild_on()),
                    self.evicted.lock().unwrap_or_else(|e| e.into_inner()).len(),
                    super::recipes::EVICT_STATS[super::recipes::E_EVICTED].load(Ordering::Relaxed),
                    super::recipes::EVICT_STATS[super::recipes::E_NAMED].load(Ordering::Relaxed),
                    super::recipes::EVICT_STATS[super::recipes::E_REBUILT].load(Ordering::Relaxed),
                    super::recipes::EVICT_STATS[super::recipes::E_FORGOTTEN].load(Ordering::Relaxed),
                    super::recipes::EVICT_STATS[super::recipes::E_NO_RECIPE].load(Ordering::Relaxed),
                ),
                "vk RT: 10 s"
            );
        }

        // ---- lookups -----------------------------------------------------

        pub(super) fn tlas_address(&self, console_va: u64) -> u64 {
            if console_va != 0 {
                let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
                if let Some(e) = map.get(&console_va)
                    && e.kind == AsKind::Tlas
                {
                    STATS[S_HIT].fetch_add(1, Ordering::Relaxed);
                    return e.accel.address();
                }
            }
            STATS[S_EMPTY].fetch_add(1, Ordering::Relaxed);
            self.empty_tlas.address()
        }

        pub(super) fn tlas_for_slot(&self, console_va: u64, heap_slot: u32) -> u64 {
            {
                let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
                slots.set(heap_slot, console_va);
            }
            self.tlas_address(console_va)
        }

        pub(super) fn forget_slot(&self, heap_slot: u32) {
            let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            slots.remove_slot(heap_slot);
        }

        pub(super) fn refresh_va_of(&self, heap_slot: u32) -> Option<u64> {
            let slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            slots.by_slot.get(&heap_slot).copied()
        }

        pub(super) fn copy_slots(&self, to: u32, from: u32, count: u32) {
            let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            let src_vas: Vec<Option<u64>> = (0..count)
                .map(|i| slots.by_slot.get(&(from + i)).copied())
                .collect();
            for (i, va) in src_vas.into_iter().enumerate() {
                let dst = to + i as u32;
                match va {
                    Some(v) => slots.set(dst, v),
                    None => slots.remove_slot(dst),
                }
            }
        }

        /// The heap slots naming `console_va` are written on `cb` (GPU timeline,
        /// after the TLAS build's barrier) so in-flight GPU work never reads an
        /// unbuilt TLAS.
        fn refresh_slots(
            &self,
            cb: vk::CommandBuffer,
            console_va: u64,
            address: vk::DeviceAddress,
        ) {
            let slots = self
                .slots
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .by_va
                .get(&console_va)
                .cloned()
                .unwrap_or_default();
            if slots.is_empty() {
                return;
            }
            if self.record_refresh(cb, &slots, console_va, address) {
                refresh_barrier(self.b, cb);
            }
        }

        /// The card's refresh of `slots` to the structure at `address`, for
        /// those still tagged `console_va` when it runs (run 1719: one the
        /// title gave to a texture since got the TLAS address over its image
        /// descriptor; `Heap::record_refresh_accel`). Whether anything was
        /// recorded (the caller's barrier follows).
        fn record_refresh(
            &self,
            cb: vk::CommandBuffer,
            slots: &[u32],
            console_va: u64,
            address: vk::DeviceAddress,
        ) -> bool {
            match self.b.heap.record_refresh_accel(
                &self.b.dev,
                cb,
                slots,
                accel_tag(console_va),
                address,
            ) {
                Ok(w) => {
                    if w {
                        rt10(R_REFRESH, 1);
                        rt10(R_REFRESH_SLOTS, slots.len() as u64);
                    }
                    w
                }
                Err(e) => {
                    rt10(R_REFRESH_ERR, 1);
                    static SAID: std::sync::Once = std::sync::Once::new();
                    SAID.call_once(|| {
                        tracing::warn!(error = %e, "vk RT: no TLAS slot refresh");
                    });
                    false
                }
            }
        }

        /// Keeps a replaced/evicted acceleration structure alive for 6 frames
        /// before allowing `Owned::drop` to schedule GPU-epoch destruction.
        fn defer_old(&self, old: Option<Entry>) {
            self.defer_accel(old.map(|e| e.accel));
        }

        fn defer_accel(&self, accel: Option<Arc<Owned>>) {
            const GRACE_FRAMES: u64 = 6;
            let now = crate::frame::current();
            let mut expired = Vec::new();
            {
                let mut g = self.grace.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(a) = accel {
                    g.push_back((now, a));
                }
                while let Some(&(f, _)) = g.front() {
                    if now.saturating_sub(f) >= GRACE_FRAMES {
                        if let Some((_, a)) = g.pop_front() {
                            expired.push(a);
                        }
                    } else {
                        break;
                    }
                }
            }
            drop(expired);
        }

        fn take_compact_pool(&self) -> Option<rt::CompactQueryPool> {
            const POOL_CAP: u32 = 256;
            if let Some(p) = self
                .compact_pools
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop()
            {
                return Some(p);
            }
            rt::CompactQueryPool::new(&self.b.dev, POOL_CAP).ok()
        }

        fn return_compact_pool(&self, pool: rt::CompactQueryPool) {
            const MAX_POOLS: usize = 16;
            let mut g = self.compact_pools.lock().unwrap_or_else(|e| e.into_inner());
            if g.len() < MAX_POOLS {
                g.push(pool);
            } else {
                drop(g);
                pool.destroy(&self.b.dev);
            }
        }

        /// Reads compacted BLAS sizes written into `RtKeep`'s completed
        /// `BuildScratch` and queues worthwhile candidates for async
        /// compaction in subsequent `execute_op` calls.
        fn harvest_compact_queries(
            &self,
            queries: Vec<(rt::CompactQueryPool, usize, Vec<(u64, Arc<Owned>)>)>,
        ) {
            const MAX_PENDING: usize = 4096;
            const MIN_SAVED_BYTES: u64 = 4096;
            let mut ready = Vec::new();
            for (pool, ptr_usize, items) in queries {
                if ptr_usize != 0 && !items.is_empty() {
                    // SAFETY: `ptr_usize` points to `items.len()` u64s inside
                    // `RtKeep`'s host-cached coherent scratch chunk, zeroed at
                    // record time and completed before `RtKeep::drop`.
                    let sizes =
                        unsafe { std::slice::from_raw_parts(ptr_usize as *const u64, items.len()) };
                    for ((va, owned), &compacted) in items.into_iter().zip(sizes) {
                        let raw = owned.size();
                        if compacted > 0
                            && compacted < raw.saturating_sub(MIN_SAVED_BYTES)
                            && compacted * 8 < raw * 7
                        {
                            ready.push((va, owned, compacted));
                        }
                    }
                }
                self.return_compact_pool(pool);
            }
            if ready.is_empty() {
                return;
            }
            let mut q = self.compact_queue.lock().unwrap_or_else(|e| e.into_inner());
            for item in ready {
                if q.len() >= MAX_PENDING {
                    break;
                }
                q.push_back(item);
            }
        }

        /// Drains a coalesced batch of queued static BLAS compaction candidates
        /// into `cb` via `vkCmdCopyAccelerationStructureKHR(COMPACT)`,
        /// atomically updates `as_map` + incremental `remap_cache` deltas, and
        /// defers the large uncompacted BLASes for reclamation.
        fn drain_compact_batch(&self, cb: vk::CommandBuffer, keep: &RtKeep) {
            const MIN_BATCH: usize = 24;
            const COMPACT_PER_OP: usize = 128;
            const MAX_DELAY_FRAMES: u64 = 15;
            if !rt::compact_on() {
                return;
            }
            let now = crate::frame::current();
            let mut cands = Vec::new();
            {
                let mut q = self.compact_queue.lock().unwrap_or_else(|e| e.into_inner());
                if q.is_empty() {
                    return;
                }
                let last = self.last_compact_frame.load(Ordering::Relaxed);
                if q.len() < MIN_BATCH && now.saturating_sub(last) < MAX_DELAY_FRAMES {
                    return;
                }
                self.last_compact_frame.store(now, Ordering::Relaxed);
                while cands.len() < COMPACT_PER_OP {
                    let Some(c) = q.pop_front() else { break };
                    cands.push(c);
                }
            }
            if cands.is_empty() {
                return;
            }
            let mut live: Vec<(u64, Arc<Owned>, u64)> = Vec::with_capacity(cands.len());
            {
                let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
                for (va, src, compacted_size) in cands {
                    if live.iter().any(|(v, _, _)| *v == va) {
                        continue;
                    }
                    if let Some(e) = map.get(&va)
                        && e.kind == AsKind::Blas
                        && !e.updatable
                        && !e.aliased
                        && Arc::ptr_eq(&e.accel, &src)
                        && src.accel().is_some()
                    {
                        live.push((va, src, compacted_size));
                    }
                }
            }
            if live.is_empty() {
                return;
            }
            let pairs: Vec<(&rt::Accel, u64)> = live
                .iter()
                .filter_map(|(_, src, sz)| src.accel().map(|a| (a, *sz)))
                .collect();
            if pairs.len() != live.len() {
                return;
            }
            let dests = match rt::compact_blas_batch(&self.b.dev, cb, &pairs) {
                Ok(d) => d,
                Err(_) => return,
            };
            let new_owned: Vec<Arc<Owned>> =
                dests.into_iter().map(|a| Owned::new(self.b, a)).collect();
            {
                let mut held = keep.held.lock().unwrap_or_else(|e| e.into_inner());
                for ((_, src, _), dst) in live.iter().zip(&new_owned) {
                    held.push(src.clone());
                    held.push(dst.clone());
                }
            }
            let mut olds = Vec::new();
            let mut done_n = 0u64;
            let mut saved_b = 0u64;
            {
                let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
                let mut deltas = Vec::with_capacity(live.len());
                for ((va, src, _), dst) in live.into_iter().zip(new_owned) {
                    if let Some(e) = map.get_mut(&va)
                        && e.kind == AsKind::Blas
                        && !e.updatable
                        && !e.aliased
                        && Arc::ptr_eq(&e.accel, &src)
                    {
                        let saved = src.size().saturating_sub(dst.size());
                        let old = std::mem::replace(&mut e.accel, dst.clone());
                        deltas.push((va, dst.address(), dst));
                        olds.push(old);
                        done_n += 1;
                        saved_b += saved;
                    }
                }
                if !deltas.is_empty() {
                    let new_gen = self.blas_gen.fetch_add(1, Ordering::Release) + 1;
                    let mut st = self.remap_cache.lock().unwrap_or_else(|e| e.into_inner());
                    st.record_blas_deltas(new_gen, deltas.into_iter());
                }
            }
            for old in olds {
                self.defer_accel(Some(old));
            }
            if done_n > 0 {
                rt10(R_COMPACT_DONE, done_n);
                rt10(R_COMPACT_SAVED_B, saved_b);
                COMPACT_SAVED_TOTAL.fetch_add(saved_b, Ordering::Relaxed);
            }
        }

        /// Wave D (`VICTORY_VK_RT_DEFRAG`, off; `rt::defrag_on`): every
        /// `VICTORY_VK_RT_DEFRAG_FRAMES` frames (default 60), the static
        /// BLASes of the slabs `rt::defrag_plan` names are cloned into fuller
        /// slabs (`rt::clone_blas_batch`, at most `VICTORY_VK_RT_DEFRAG_MB`,
        /// default 32, a pass) and the map swapped to the clones as
        /// [`Self::drain_compact_batch`] does: same filters (a static,
        /// non-aliased BLAS still in the map), same remap deltas, the
        /// originals retired after the card is done. BLASes waiting for
        /// compaction are left (that copy moves them anyway).
        fn drain_defrag_batch(&self, cb: vk::CommandBuffer, keep: &RtKeep) {
            const MOVE_PER_OP: usize = 256;
            if !rt::defrag_on() {
                return;
            }
            static CFG: OnceLock<(u64, u64)> = OnceLock::new();
            let &(every, cap) = CFG.get_or_init(|| {
                let num = |k: &str, d: u64| {
                    std::env::var(k)
                        .ok()
                        .and_then(|v| v.trim().parse::<u64>().ok())
                        .unwrap_or(d)
                };
                (
                    num("VICTORY_VK_RT_DEFRAG_FRAMES", 60).max(1),
                    num("VICTORY_VK_RT_DEFRAG_MB", 32).max(1) << 20,
                )
            });
            let now = crate::frame::current();
            let last = self.last_defrag_frame.load(Ordering::Relaxed);
            if now.saturating_sub(last) < every
                || self
                    .last_defrag_frame
                    .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
                    .is_err()
            {
                return;
            }
            let fills = rt::slab_fills(&self.b.dev);
            let victims = rt::defrag_plan(&fills, rt::defrag_fill_pm(), rt::DEFRAG_MAX_VICTIMS);
            if victims.is_empty() {
                return;
            }
            let queued: std::collections::HashSet<*const Owned> = self
                .compact_queue
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .map(|(_, o, _)| Arc::as_ptr(o))
                .collect();
            let mut live: Vec<(u64, Arc<Owned>)> = Vec::new();
            {
                let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
                let mut bytes = 0u64;
                for (&va, e) in map.iter() {
                    if live.len() >= MOVE_PER_OP || bytes >= cap {
                        break;
                    }
                    if e.kind != AsKind::Blas || e.updatable || e.aliased {
                        continue;
                    }
                    let Some(a) = e.accel.accel() else { continue };
                    if !a.slab_id().is_some_and(|id| victims.contains(&id))
                        || queued.contains(&Arc::as_ptr(&e.accel))
                    {
                        continue;
                    }
                    bytes += a.size;
                    live.push((va, e.accel.clone()));
                }
            }
            if live.is_empty() {
                return;
            }
            let srcs: Vec<&rt::Accel> = live.iter().filter_map(|(_, o)| o.accel()).collect();
            if srcs.len() != live.len() {
                return;
            }
            let Ok(dests) = rt::clone_blas_batch(&self.b.dev, cb, &srcs, &victims) else {
                return;
            };
            let mut moved: Vec<(u64, Arc<Owned>, Arc<Owned>)> = Vec::new();
            for ((va, src), dst) in live.into_iter().zip(dests) {
                if let Some(dst) = dst {
                    moved.push((va, src, Owned::new(self.b, dst)));
                }
            }
            if moved.is_empty() {
                return;
            }
            {
                let mut held = keep.held.lock().unwrap_or_else(|e| e.into_inner());
                for (_, src, dst) in &moved {
                    held.push(src.clone());
                    held.push(dst.clone());
                }
            }
            let mut olds = Vec::new();
            {
                let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
                let mut deltas = Vec::with_capacity(moved.len());
                for (va, src, dst) in moved {
                    if let Some(e) = map.get_mut(&va)
                        && e.kind == AsKind::Blas
                        && !e.updatable
                        && !e.aliased
                        && Arc::ptr_eq(&e.accel, &src)
                    {
                        let old = std::mem::replace(&mut e.accel, dst.clone());
                        deltas.push((va, dst.address(), dst));
                        olds.push(old);
                    }
                    // Else the entry changed since the read: the clone is
                    // only `keep`'s and goes with it.
                }
                if !deltas.is_empty() {
                    let new_gen = self.blas_gen.fetch_add(1, Ordering::Release) + 1;
                    let mut st = self.remap_cache.lock().unwrap_or_else(|e| e.into_inner());
                    st.record_blas_deltas(new_gen, deltas.into_iter());
                }
            }
            let n = olds.len() as u64;
            for old in olds {
                self.defer_accel(Some(old));
            }
            if n > 0 {
                DEFRAG_SWAPPED.fetch_add(n, Ordering::Relaxed);
            }
        }

        pub(super) fn title_memory_freed(&self, start: u64, len: u64) {
            if len == 0 {
                return;
            }
            let (n, tlas, _) = self.evict_span(start, len);
            if n > 0 {
                STATS[S_EVICT].fetch_add(n as u64, Ordering::Relaxed);
                tracing::debug!(
                    n,
                    tlas,
                    start,
                    len,
                    "vk RT: structures evicted (title memory freed)"
                );
            }
        }

        /// Wave H16b: the title's `xmem_free_bvh` of `[start, start + len)`
        /// (an arena range, a block, or the address alone: `bvh_mem`).
        pub(super) fn title_bvh_freed(&self, start: u64, len: u64) {
            if len == 0 {
                return;
            }
            let (n, _, bytes) = self.evict_span(start, len);
            if n > 0 {
                H16B[H_FREED_N].fetch_add(n as u64, Ordering::Relaxed);
                H16B[H_FREED_B].fetch_add(bytes, Ordering::Relaxed);
            }
        }

        /// Evicts every structure keyed in `[start, start + len)` (deferred,
        /// then retired after the submissions in flight: a TLAS built over a
        /// BLAS evicted here still holds it, `Owned::refs`), and the TLAS
        /// heap slots naming one there. Returns the structures evicted, the
        /// TLASes among them and their host bytes.
        fn evict_span(&self, start: u64, len: u64) -> (usize, usize, u64) {
            let end = start.saturating_add(len);
            // LRU-evicted BLASes kept there: their recipes and keys go (the
            // remap table's masked key is a plain miss from now on).
            {
                let mut ev = self.evicted.lock().unwrap_or_else(|e| e.into_inner());
                if ev.len() > 0 {
                    ev.forget_range(start, end);
                }
            }
            // O(log N) shared read-lock fast path: most unmaps/remaps do not
            // overlap any acceleration structure.
            {
                let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
                if map.range(start..end).next().is_none() {
                    return (0, 0, 0);
                }
            }
            let gone: Vec<Entry> = {
                let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
                let keys: Vec<u64> = map.range(start..end).map(|(&k, _)| k).collect();
                let mut removed_blas = Vec::new();
                let gone: Vec<Entry> = keys
                    .into_iter()
                    .filter_map(|k| {
                        let e = map.remove(&k)?;
                        if e.kind == AsKind::Blas {
                            removed_blas.push(k);
                        }
                        Some(e)
                    })
                    .collect();
                if !removed_blas.is_empty() {
                    let new_gen = self.blas_gen.fetch_add(1, Ordering::Release) + 1;
                    self.remap_cache
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .record_blas_removals(new_gen, removed_blas.into_iter());
                }
                gone
            };
            let (n, tlas, bytes) = (
                gone.len(),
                gone.iter().filter(|e| e.kind == AsKind::Tlas).count(),
                gone.iter().map(|e| e.accel.size()).sum::<u64>(),
            );
            for e in gone {
                self.defer_old(Some(e));
            }
            self.slots
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .evict_range(start, end);
            (n, tlas, bytes)
        }

        // ---- prebuild ----------------------------------------------------

        /// The sizes the title is told for `inp`.
        fn prebuild(
            &self,
            inp: &XboxBuildInputs,
            geometries: &[OwnedGeometry],
            out: &mut XboxPrebuildInfo,
        ) {
            let sizes = if inp.kind == 0 {
                rt::tlas_sizes(&self.b.dev, inp.num_descs)
            } else {
                let geoms: Vec<Geometry> = shape_geometries(geometries);
                if geoms.is_empty() {
                    return;
                }
                if crate::vkrt::w19a_bits() & crate::vkrt::W19A_STATIC_TRACE != 0 {
                    // Wave 19A: the larger of the two builds' sizes, so a
                    // structure built either way fits what the title was told.
                    let fast = rt::blas_sizes_static(&self.b.dev, &geoms);
                    let trace = rt::blas_sizes_static_as(&self.b.dev, &geoms, true);
                    match (fast, trace) {
                        (Ok(a), Ok(b)) => Ok(if b.structure > a.structure { b } else { a }),
                        (a, _) => a,
                    }
                } else {
                    rt::blas_sizes_static(&self.b.dev, &geoms)
                }
            };
            let Ok(sizes) = sizes else { return };
            // The title's scratch stays tiny: the host holds its own.
            out.result_data_max_size = told_size(sizes.structure);
            out.scratch_data_size = 256;
            out.update_scratch_data_size = 256;
        }

        // ---- ops ---------------------------------------------------------

        /// Records `op` on `cb` (the list's command buffer, outside a render
        /// pass); `snap` resolves the title's addresses. The structures made
        /// and used stay held by `keep`.
        pub(crate) fn execute_op(
            &self,
            snap: &mut Arc<AddrTable>,
            cb: vk::CommandBuffer,
            keep: &RtKeep,
            op: VkRtOp,
        ) -> Executed {
            let mut done = Executed::default();
            let mut guard = keep.scratch.lock().unwrap_or_else(|e| e.into_inner());
            let Some(scratch) = guard.as_mut() else {
                return done;
            };
            match op {
                VkRtOp::Build(builds) => {
                    // Async static BLAS compaction: drain up to 32 completed
                    // static BLASes before any TLAS build in this op so the
                    // TLAS immediately picks up their compacted addresses.
                    self.drain_compact_batch(cb, keep);
                    // Wave D: nearly-empty slabs' static BLASes move to
                    // fuller ones (before the TLAS builds, as above).
                    self.drain_defrag_batch(cb, keep);
                    // Wave 19A bit 4: the flags of the static BLASes built now.
                    rt::set_static_fast_trace(
                        crate::vkrt::w19a_bits() & crate::vkrt::W19A_STATIC_TRACE != 0,
                    );
                    // The op's barriers (`rt::OpBarriers`). Wave 36 (W36-1):
                    // a TLAS run after BLAS builds records its remap
                    // dispatches before their barrier, which then orders
                    // both before its builds (`build_tlas_batch`).
                    let dev = &self.b.dev;
                    card_stamp(dev, cb, "begin", [builds.len() as u32, 0, 0, 0]);
                    let mut bars = rt::OpBarriers::new(w36_on() && tlas_batch_on());
                    // Evicted BLASes an instance named since (`recipes`):
                    // built again from their recipes first, so this op's
                    // TLASes name them again.
                    if self.rebuild_wanted(snap, cb, scratch, keep, &mut done) {
                        bars.blas_built();
                    }
                    let mut i = 0;
                    while i < builds.len() {
                        if builds[i].is_tlas {
                            if let Some(b) = bars.tlas_run_begins() {
                                b.record(dev, cb);
                            }
                            if tlas_batch_on() {
                                let run = tlas_run(&builds[i..]);
                                self.build_tlas_batch(
                                    snap,
                                    cb,
                                    scratch,
                                    keep,
                                    &builds[i..i + run],
                                    &mut done,
                                    &mut bars,
                                );
                                // W36: a run that recorded no TLAS build left
                                // the BLAS barrier to come: now, before what
                                // follows (as at the run's start without W36).
                                if let Some(b) = bars.tlas_run_ends() {
                                    b.record(dev, cb);
                                }
                                i += run;
                                continue;
                            }
                            if !self.build_tlas(snap, cb, scratch, keep, &builds[i], &mut done) {
                                count(S_SKIPPED, "a structure build was skipped");
                            }
                            i += 1;
                        } else {
                            let start = i;
                            while i < builds.len() && !builds[i].is_tlas {
                                i += 1;
                            }
                            let built = self.build_blas_batch(
                                snap,
                                cb,
                                scratch,
                                keep,
                                &builds[start..i],
                                &mut done,
                                false,
                            );
                            if built > 0 {
                                bars.blas_built();
                            }
                        }
                    }
                    if let Some(b) = bars.op_ends() {
                        b.record(dev, cb);
                        card_stamp(dev, cb, "blas", take_blas_counts());
                    }
                }
                VkRtOp::Copy { dest, src, mode } => self.copy(cb, dest, src, mode),
            }
            done
        }

        /// Builds up to [`REBUILD_PER_OP`] evicted BLASes an instance named
        /// (`recipes::Evicted::take_wanted`) from their recipes on `cb`.
        /// One whose inputs do not resolve now stays evicted. Whether any
        /// was built (the caller's BLAS barrier follows).
        fn rebuild_wanted(
            &self,
            snap: &mut Arc<AddrTable>,
            cb: vk::CommandBuffer,
            scratch: &mut BuildScratch,
            keep: &RtKeep,
            done: &mut Executed,
        ) -> bool {
            const REBUILD_PER_OP: usize = 256;
            let recipes = {
                let mut ev = self.evicted.lock().unwrap_or_else(|e| e.into_inner());
                if !ev.any_wanted() {
                    return false;
                }
                ev.take_wanted(REBUILD_PER_OP)
            };
            if recipes.is_empty() {
                return false;
            }
            let builds: Vec<OwnedBuild> = recipes.iter().map(|r| (**r).clone()).collect();
            let built = self.build_blas_batch(snap, cb, scratch, keep, &builds, done, true);
            // Those not built (skipped, failed) stay evicted; `rebuilt` of
            // one built already returns false (no longer being built).
            let mut ev = self.evicted.lock().unwrap_or_else(|e| e.into_inner());
            for b in &builds {
                if ev.is_masked(b.dest_va) {
                    ev.rebuilt(b.dest_va, false);
                }
            }
            built > 0
        }

        /// A clone or compaction (and a deserialisation of a structure we
        /// hold): the destination names the source's host structure.
        fn copy(&self, cb: vk::CommandBuffer, dest: u64, src: u64, mode: u32) {
            // 0 CLONE, 1 COMPACT, 4 DESERIALIZE: 2 and 3 write console memory
            // we never use.
            if !matches!(mode, 0 | 1 | 4) {
                return;
            }
            let shared = {
                let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
                map.get(&src).map(|e| {
                    (
                        e.kind,
                        e.accel.clone(),
                        e.shape,
                        e.updatable,
                        e.desc.load(Ordering::Relaxed),
                        e.recipe_now(),
                    )
                })
            };
            let Some((kind, accel, shape, updatable, desc, recipe)) = shared else {
                return;
            };
            let address = accel.address();
            // The copy is built again from the source's recipe, at its own
            // address, if it is evicted.
            let recipe = recipe.map(|r| super::recipes::recipe_moved(&r, dest));
            let mut entry =
                Entry::new(kind, accel.clone(), shape, updatable, desc).with_recipe(recipe);
            // One structure, two addresses: neither is written in place.
            entry.aliased = true;
            self.insert_entry(dest, entry);
            if let Some(e) = self
                .as_map
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .get_mut(&src)
                .filter(|e| Arc::ptr_eq(&e.accel, &accel))
            {
                e.aliased = true;
            }
            if kind == AsKind::Tlas {
                self.refresh_slots(cb, dest, address);
            }
            count(S_COPY, "structure copies");
        }

        fn build_blas_batch(
            &self,
            snap: &mut Arc<AddrTable>,
            cb: vk::CommandBuffer,
            scratch: &mut BuildScratch,
            keep: &RtKeep,
            builds: &[OwnedBuild],
            done: &mut Executed,
            rebuilt: bool,
        ) -> usize {
            let refit = refit_on();
            let inplace = inplace_on();
            let skip_same = skip_same_on();
            // Wave 16A: this batch's readability checks ask once a region.
            let _memo = super::decode::MemoScope::begin(w16a_opt());
            let mut decoder = super::decode::Decoder {
                dev: &self.b.dev,
                scratch,
                cache: super::decode::cache_on().then_some(&self.decode_cache),
                blocks: Vec::new(),
            };
            let mut ready_builds: Vec<(&OwnedBuild, Vec<Range>)> = Vec::with_capacity(builds.len());
            let mut batch_geoms: Vec<Vec<Geometry>> = Vec::with_capacity(builds.len());
            // Per ready build: its content (`content_key`), when known.
            let mut contents: Vec<Option<u64>> = Vec::with_capacity(builds.len());
            for b in builds {
                if b.flags & TITLE_PERFORM_UPDATE != 0 {
                    rt10(R_T_UPDATE, 1);
                }
                if b.flags & TITLE_ALLOW_UPDATE != 0 {
                    rt10(R_T_ALLOW, 1);
                }
                if b.dest_va == 0 || b.geometries.is_empty() {
                    SKIP_WHY[W_BLAS_EMPTY].fetch_add(1, Ordering::Relaxed);
                    count(S_SKIPPED, "a structure build was skipped");
                    continue;
                }
                let mut named = Vec::new();
                let mut inactive = 0u64;
                let mut tokens: Vec<Option<u128>> = Vec::with_capacity(b.geometries.len());
                let mut geoms: Vec<Option<Geometry>> = b
                    .geometries
                    .iter()
                    .map(|g| {
                        // Wave 16A audit: the vertex buffer read as it is.
                        let direct_vb = match *g {
                            OwnedGeometry::Triangles {
                                vertex_buffer,
                                vertex_format,
                                ..
                            } if vertex_format != TITLE_QUANT24_VFMT => vertex_buffer,
                            _ => 0,
                        };
                        let (r, token) =
                            resolve_geometry_ext(g, true, Some(&mut decoder), |addr, len| {
                                let res = self.b.resolve(snap, addr, Some(len));
                                if addr == direct_vb {
                                    let slot = vb_class_slot(res.as_ref().ok().map(|r| r.class));
                                    rt10(R_VB_CLASS + slot, 1);
                                    rt10(R_VB_CLASS_B + slot, len);
                                }
                                let r = res.ok()?;
                                named.push(Range::new(addr, len));
                                Some(r.address)
                            });
                        tokens.push(token);
                        if r.is_none() {
                            inactive += 1;
                        }
                        r
                    })
                    .collect();
                // An inactive geometry (no triangles) keeps its place; it needs a
                // valid address to point at: the first real vertex buffer.
                let Some(spare) = geoms.iter().flatten().map(|g| g.vertices).next() else {
                    SKIP_WHY[W_BLAS_INACTIVE].fetch_add(1, Ordering::Relaxed);
                    count(S_SKIPPED, "a structure build was skipped");
                    continue;
                };
                let geoms: Vec<Geometry> = geoms
                    .drain(..)
                    .map(|g| g.unwrap_or_else(|| inactive_geometry(spare)))
                    .collect();
                if inactive > 0 {
                    STATS[S_INACTIVE].fetch_add(inactive, Ordering::Relaxed);
                }
                ready_builds.push((b, named));
                batch_geoms.push(geoms);
                contents.push(content_key(&tokens));
            }
            let super::decode::Decoder {
                scratch, blocks, ..
            } = decoder;
            if !blocks.is_empty() {
                keep.decoded
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .extend(blocks);
            }
            if batch_geoms.is_empty() {
                return 0;
            }
            // Per build: its shape, the title's descriptors, its content,
            // whether it is built updatable, the structures it writes in
            // place and refits from (held here, then by the recording), and
            // the structure already holding what it would build (not built).
            struct Plan {
                shape: u64,
                desc: u64,
                content: Option<u64>,
                updatable: bool,
                into: Option<Arc<Owned>>,
                from: Option<Arc<Owned>>,
                same: Option<Arc<Owned>>,
            }
            let plans: Vec<Plan> = {
                let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
                // An address written in place once per batch (the first).
                let mut taken: Vec<u64> = Vec::new();
                // Destinations of the batch's earlier requests: a later one at
                // the same address is always built (the earlier may change it).
                let mut seen: Vec<u64> = Vec::new();
                ready_builds
                    .iter()
                    .zip(&batch_geoms)
                    .zip(&contents)
                    .map(|(((b, _), geoms), &content)| {
                        let updatable = refit && b.flags & TITLE_ALLOW_UPDATE != 0;
                        let shape = shape_key(geoms, updatable);
                        let desc = desc_key(b);
                        // A rebuild never writes a structure in the map (one
                        // the title built there since is newer: the rebuild
                        // is dropped at insert).
                        let dest = map
                            .get(&b.dest_va)
                            .filter(|e| e.kind == AsKind::Blas && !rebuilt);
                        let first_here = !seen.contains(&b.dest_va);
                        seen.push(b.dest_va);
                        let mut same = None;
                        if let Some(e) = dest {
                            let same_desc = e.desc.load(Ordering::Relaxed) == desc;
                            if same_desc {
                                rt10(R_SAME_DESC, 1);
                            }
                            if e.shape == shape {
                                rt10(R_SAME_SHAPE, 1);
                            }
                            if same_desc && e.shape == shape && !e.aliased {
                                match content {
                                    Some(c)
                                        if skip_same
                                            && first_here
                                            && e.accel.accel().is_some()
                                            && e.content.load(Ordering::Relaxed) == c =>
                                    {
                                        same = Some(e.accel.clone());
                                    }
                                    Some(_) => {}
                                    None => rt10(R_SAME_UNKNOWN, 1),
                                }
                            }
                        }
                        if same.is_some() {
                            return Plan {
                                shape,
                                desc,
                                content,
                                updatable,
                                into: None,
                                from: None,
                                same,
                            };
                        }
                        // A refit source: the title's (or the destination
                        // itself), built updatable over the same shape.
                        let from = (updatable && b.flags & TITLE_PERFORM_UPDATE != 0)
                            .then(|| {
                                let src = if b.source_va != 0 {
                                    b.source_va
                                } else {
                                    b.dest_va
                                };
                                map.get(&src)
                            })
                            .flatten()
                            .filter(|e| e.kind == AsKind::Blas && e.updatable && e.shape == shape)
                            .map(|e| e.accel.clone());
                        // In place: the structure at the destination, of the
                        // same shape, no other address's, once per batch.
                        let into = dest
                            .filter(|e| {
                                (inplace || from.is_some())
                                    && e.shape == shape
                                    && !e.aliased
                                    && !taken.contains(&b.dest_va)
                            })
                            .map(|e| e.accel.clone());
                        if into.is_some() {
                            taken.push(b.dest_va);
                        }
                        Plan {
                            shape,
                            desc,
                            content,
                            updatable,
                            into,
                            from,
                            same: None,
                        }
                    })
                    .collect()
            };
            // The requests not built: the structure at their address stays,
            // used now, and gives their postbuild sizes.
            let mut held = keep.held.lock().unwrap_or_else(|e| e.into_inner());
            for ((b, _), p) in ready_builds.iter().zip(&plans) {
                let Some(owned) = &p.same else { continue };
                self.touch_entry(b.dest_va, owned, p.desc, p.content.unwrap_or(0), None);
                postbuild(b, owned.size(), done);
                held.push(owned.clone());
                rt10(R_BLAS_SKIP, 1);
            }
            drop(held);
            let jobs: Vec<BlasJob<'_>> = plans
                .iter()
                .zip(&batch_geoms)
                .filter(|(p, _)| p.same.is_none())
                .map(|(p, geoms)| BlasJob {
                    geometry: geoms,
                    updatable: p.updatable,
                    into: p.into.as_deref().and_then(Owned::accel),
                    update_from: p.from.as_deref().and_then(Owned::accel),
                })
                .collect();
            if jobs.is_empty() {
                return 0;
            }
            let n_jobs = jobs.len();
            if victory_vk::list::card_time::on() {
                BLAS_COUNTS.with(|c| {
                    let mut n = c.get();
                    for j in &jobs {
                        let refit = usize::from(j.update_from.is_some());
                        n[refit] += 1;
                        n[2 + refit] += j.geometry.iter().map(|g| g.triangles).sum::<u32>();
                    }
                    c.set(n);
                });
            }
            let opts = rt::JobOpts {
                cache_sizes: sizes_cache_on(),
            };
            let (outs, failed) = rt::build_blas_jobs_each(&self.b.dev, cb, scratch, &jobs, opts);
            drop(jobs);
            let built = outs.iter().flatten().count();
            if let Some(e) = failed {
                let lost = n_jobs - built;
                SKIP_WHY[W_BLAS_ERR].fetch_add(lost as u64, Ordering::Relaxed);
                tracing::warn!(
                    error = %e,
                    n = n_jobs,
                    lost,
                    "vk RT: a BLAS batch did not fit and was built in parts; the lost ones are built when an instance names them"
                );
                for _ in 0..lost {
                    count(S_SKIPPED, "a structure build was skipped");
                }
            }
            // The title's builds that could not be made, with their shapes.
            let mut lost: Vec<(&OwnedBuild, u64)> = Vec::new();
            let mut held = keep.held.lock().unwrap_or_else(|e| e.into_inner());
            let to_build = ready_builds
                .into_iter()
                .zip(plans)
                .filter(|(_, p)| p.same.is_none());
            let mut new_entries: Vec<(u64, Entry)> = Vec::new();
            let mut compact_cands: Vec<(u64, Arc<Owned>, vk::AccelerationStructureKHR)> =
                Vec::new();
            const COMPACT_MIN_BYTES: u64 = 16 * 1024;
            let do_compact = rt::compact_on();
            for (out, ((b, named), p)) in outs.into_iter().zip(to_build) {
                let Some(BlasOut { made, refit }) = out else {
                    lost.push((b, p.shape));
                    continue;
                };
                let content = p.content.unwrap_or(0);
                let size = match (made, p.into) {
                    (Some(accel), _) => {
                        let size = accel.size;
                        let handle = accel.handle;
                        let owned = Owned::new(self.b, accel);
                        held.push(owned.clone());
                        if do_compact && !p.updatable && size >= COMPACT_MIN_BYTES {
                            compact_cands.push((b.dest_va, owned.clone(), handle));
                        }
                        new_entries.push((
                            b.dest_va,
                            Entry::new(AsKind::Blas, owned, p.shape, p.updatable, p.desc)
                                .with_content(content)
                                .with_span(if b.is_rehydrate { 0 } else { b.span })
                                .with_recipe(super::recipes::recipe_of(b)),
                        ));
                        rt10(if refit { R_BLAS_REFIT } else { R_BLAS_NEW }, 1);
                        size
                    }
                    (None, Some(owned)) => {
                        let size = owned.size();
                        self.touch_entry(b.dest_va, &owned, p.desc, content, Some(b));
                        held.push(owned);
                        rt10(if refit { R_BLAS_REFIT } else { R_BLAS_INPLACE }, 1);
                        size
                    }
                    // In place needs an `into`; never without one.
                    (None, None) => continue,
                };
                // The card reads a refit's source: it lives until the list has run.
                if let Some(from) = p.from {
                    held.push(from);
                }
                done.named.extend(named);
                postbuild(b, size, done);
                count(S_BLAS, "BLAS builds");
            }
            drop(held);
            if !compact_cands.is_empty() {
                let mut cq = keep
                    .compact_queries
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let mut idx = 0;
                while idx < compact_cands.len() {
                    let Some(pool) = self.take_compact_pool() else {
                        break;
                    };
                    let end = (idx + pool.cap()).min(compact_cands.len());
                    let handles: Vec<vk::AccelerationStructureKHR> =
                        compact_cands[idx..end].iter().map(|(_, _, h)| *h).collect();
                    match rt::record_compact_size_queries(&self.b.dev, cb, &pool, scratch, &handles)
                    {
                        Ok(Some((ptr, n))) if n > 0 => {
                            let items: Vec<(u64, Arc<Owned>)> = compact_cands[idx..idx + n]
                                .iter()
                                .map(|(va, o, _)| (*va, o.clone()))
                                .collect();
                            rt10(R_COMPACT_QUERIED, n as u64);
                            cq.push((pool, ptr, items));
                        }
                        _ => self.return_compact_pool(pool),
                    }
                    idx = end;
                }
            }
            self.insert_blas_entries(new_entries, rebuilt);
            // A rebuild that failed stays evicted (`rebuild_wanted`).
            if !rebuilt {
                self.keep_lost(&lost);
            }
            built
        }

        /// The title's BLAS builds that could not be made, by their shapes:
        /// kept as evicted ones are, masked with their recipes, so that an
        /// instance naming one has it built then. A structure of the same
        /// shape the title refits goes on standing at its address: it is a
        /// frame old, and the next refit makes it good.
        fn keep_lost(&self, lost: &[(&OwnedBuild, u64)]) {
            if lost.is_empty() || !super::recipes::rebuild_on() {
                return;
            }
            let mut olds = Vec::new();
            {
                let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
                let mut ev = self.evicted.lock().unwrap_or_else(|e| e.into_inner());
                let mut masked = Vec::new();
                for &(b, shape) in lost {
                    let stands = map
                        .get(&b.dest_va)
                        .is_some_and(|e| e.kind == AsKind::Blas && e.updatable && e.shape == shape);
                    let Some(recipe) = super::recipes::recipe_of(b).filter(|_| !stands) else {
                        continue;
                    };
                    olds.extend(map.remove(&b.dest_va));
                    ev.evict(b.dest_va, recipe);
                    masked.push(b.dest_va);
                }
                drop(ev);
                if !masked.is_empty() {
                    let new_gen = self.blas_gen.fetch_add(1, Ordering::Release) + 1;
                    self.remap_cache
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .record_blas_removals(new_gen, masked.into_iter());
                }
            }
            for e in olds {
                self.defer_old(Some(e));
            }
        }

        /// The BLAS remap table of the current BLAS set and the BLASes it
        /// names: the cached one while no BLAS was added, replaced or removed
        /// since it was made (`remap_cache_on`), incrementally patched on
        /// additive/overwrite BLAS batches, else rebuilt from the map.
        /// `None`: the table cannot be placed.
        fn remap_for_tlas(&self) -> Option<(Arc<RemapTable>, Arc<RefSnap>)> {
            const MAX_REF_CHAIN_DEPTH: u32 = 64;
            let t0 = std::time::Instant::now();
            let cache = remap_cache_on();
            if !cache {
                // Switched off (an in-run A/B): pin nothing for it.
                let mut st = self.remap_cache.lock().unwrap_or_else(|e| e.into_inner());
                st.cache = None;
                st.clear_pending();
            }
            let (generation, entries, refs) = {
                let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
                // Read under the map's lock: every change bumps it under the
                // write lock, so the map is this generation's.
                let generation = self.blas_gen.load(Ordering::Acquire);
                if cache {
                    let mut st = self.remap_cache.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(c) = st.cache.as_ref().filter(|c| c.generation == generation) {
                        rt10(R_REMAP_REUSED, 1);
                        rt10(R_REMAP_NS, t0.elapsed().as_nanos() as u64);
                        return Some((c.table.clone(), c.refs.clone()));
                    }
                    // Fast path: incrementally patch the cached table with the
                    // few BLASes added/updated since `c.generation`, skipping
                    // the 11k-entry BTreeMap walk and full rehash.
                    let patched = st
                        .cache
                        .as_ref()
                        .filter(|c| {
                            st.pending_from == Some(c.generation)
                                && st.pending_to == generation
                                && c.refs.depth < MAX_REF_CHAIN_DEPTH
                        })
                        .and_then(|c| {
                            c.table
                                .clone_with_updates(&st.pending_pairs)
                                .map(|t| (t, c.refs.clone(), c.refs.depth))
                        });
                    if let Some((patched, prev_refs, prev_depth)) = patched {
                        let table = Arc::new(patched);
                        let added = std::mem::take(&mut st.pending_refs);
                        st.pending_pairs.clear();
                        let refs = Arc::new(RefSnap {
                            _prev: Some(prev_refs),
                            _added: added,
                            depth: prev_depth + 1,
                        });
                        st.cache = Some(RemapCache {
                            generation,
                            table: table.clone(),
                            refs: refs.clone(),
                        });
                        st.pending_from = Some(generation);
                        st.pending_to = generation;
                        rt10(R_REMAP_MADE, 1);
                        rt10(R_REMAP_NS, t0.elapsed().as_nanos() as u64);
                        return Some((table, refs));
                    }
                }
                let (mut entries, refs): (Vec<(u64, u64)>, Vec<Arc<Owned>>) = map
                    .iter()
                    .filter(|(_, e)| e.kind == AsKind::Blas)
                    .map(|(&va, e)| ((va, e.accel.address()), e.accel.clone()))
                    .unzip();
                // Evicted BLASes keep their key with host address 0: masked,
                // and stamped when named, so they are built again.
                {
                    let ev = self.evicted.lock().unwrap_or_else(|e| e.into_inner());
                    entries.extend(
                        ev.masked_keys()
                            .filter(|k| !map.contains_key(k))
                            .map(|k| (k, 0)),
                    );
                }
                (generation, entries, refs)
            };
            let Some(table) = remap_table(&entries) else {
                tracing::warn!(
                    entries = entries.len(),
                    "vk RT: the BLAS remap table cannot be placed"
                );
                return None;
            };
            let table = Arc::new(table);
            let refs = Arc::new(RefSnap {
                _prev: None,
                _added: refs,
                depth: 0,
            });
            if cache {
                let mut st = self.remap_cache.lock().unwrap_or_else(|e| e.into_inner());
                // Generations only grow: keep the newest.
                if st.cache.as_ref().is_none_or(|c| c.generation < generation) {
                    st.cache = Some(RemapCache {
                        generation,
                        table: table.clone(),
                        refs: refs.clone(),
                    });
                    if self.blas_gen.load(Ordering::Acquire) == generation {
                        st.pending_from = Some(generation);
                        st.pending_to = generation;
                        st.pending_pairs.clear();
                        st.pending_refs.clear();
                    } else {
                        st.clear_pending();
                    }
                }
            }
            rt10(R_REMAP_MADE, 1);
            rt10(R_REMAP_NS, t0.elapsed().as_nanos() as u64);
            Some((table, refs))
        }

        /// `tlas_inplace_on`: the host TLAS at `dest_va` when a build of
        /// `count` instances can go into it (a TLAS of this address alone,
        /// with room for them).
        fn inplace_tlas(&self, dest_va: u64, count: u32) -> Option<Arc<Owned>> {
            if !tlas_inplace_on() {
                return None;
            }
            let owned = {
                let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
                let e = map.get(&dest_va)?;
                if e.kind != AsKind::Tlas || e.aliased {
                    return None;
                }
                e.accel.clone()
            };
            owned.accel()?;
            let need = rt::tlas_sizes(&self.b.dev, count).ok()?.structure;
            (need <= owned.size()).then_some(owned)
        }

        /// The storage of a TLAS build at `dest_va`: the structure there
        /// (`inplace_tlas`) or a new one (with room for more when TLASes are
        /// rebuilt in place, [`tlas_capacity`]).
        fn tlas_storage(&self, dest_va: u64, count: u32) -> Result<TlasStorage, String> {
            if let Some(o) = self.inplace_tlas(dest_va, count) {
                return Ok(TlasStorage::InPlace(o));
            }
            let room = if tlas_inplace_on() {
                tlas_capacity(count)
            } else {
                count
            };
            rt::new_tlas(&self.b.dev, room)
                .map(TlasStorage::Fresh)
                .map_err(|e| e.to_string())
        }

        /// The size the title is told of TLAS build `b` (its postbuild
        /// requests): what `b`'s instances need, not the room a structure
        /// made for in-place rebuilds has (`storage`'s size when the driver
        /// cannot say, and when nothing asks).
        fn tlas_told(&self, b: &OwnedBuild, storage: &Accel) -> u64 {
            if b.postbuild.is_empty() || !tlas_inplace_on() {
                return storage.size;
            }
            rt::tlas_sizes(&self.b.dev, b.num_descs).map_or(storage.size, |s| s.structure)
        }

        /// After a TLAS build into `storage` at `dest_va` over the BLASes
        /// `refs`: the structure (a new one goes into the map, an old one
        /// names `refs` from now on, the BLASes it named before held by this
        /// recording), held by this recording; its address.
        fn tlas_built(
            &self,
            keep: &RtKeep,
            dest_va: u64,
            storage: TlasStorage,
            refs: &Arc<RefSnap>,
        ) -> vk::DeviceAddress {
            let owned = match storage {
                TlasStorage::Fresh(tlas) => {
                    let owned = Owned::with_refs(self.b, tlas, Some(refs.clone()));
                    self.insert_entry(
                        dest_va,
                        Entry::new(AsKind::Tlas, owned.clone(), 0, false, 0),
                    );
                    owned
                }
                TlasStorage::InPlace(owned) => {
                    rt10(R_TLAS_INPLACE, 1);
                    if let Some(old) = owned.swap_refs(refs.clone()) {
                        keep.held_refs
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push(old);
                    }
                    owned
                }
            };
            let address = owned.address();
            keep.held
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(owned);
            address
        }

        /// A build wrote `owned` in place at `dest_va`: its entry (if still
        /// `owned`'s) is used now and remembers the descriptors.
        /// `request`: the title's request just built in place here; its
        /// recipe replaces the entry's when its descriptors changed.
        fn touch_entry(
            &self,
            dest_va: u64,
            owned: &Arc<Owned>,
            desc: u64,
            content: u64,
            request: Option<&OwnedBuild>,
        ) {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            if let Some(e) = map.get(&dest_va)
                && Arc::ptr_eq(&e.accel, owned)
            {
                e.last_used
                    .store(crate::frame::current(), Ordering::Relaxed);
                if let Some(b) = request
                    && e.desc.load(Ordering::Relaxed) != desc
                {
                    *e.recipe.lock().unwrap_or_else(|e| e.into_inner()) =
                        super::recipes::recipe_of(b);
                }
                e.desc.store(desc, Ordering::Relaxed);
                e.content.store(content, Ordering::Relaxed);
            }
        }

        fn build_tlas(
            &self,
            snap: &mut Arc<AddrTable>,
            cb: vk::CommandBuffer,
            scratch: &mut BuildScratch,
            keep: &RtKeep,
            b: &OwnedBuild,
            done: &mut Executed,
        ) -> bool {
            let count_in = b.num_descs;
            if b.dest_va == 0 || count_in == 0 || b.instance_descs_va == 0 {
                SKIP_WHY[W_TLAS_EMPTY].fetch_add(1, Ordering::Relaxed);
                return false;
            }
            let bytes = u64::from(count_in) * 64;
            let Ok(src) = self.b.resolve(snap, b.instance_descs_va, Some(bytes)) else {
                SKIP_WHY[W_TLAS_RESOLVE].fetch_add(1, Ordering::Relaxed);
                return false;
            };
            // The console BLAS addresses the manager knows, and the host
            // structures they name (held by the list: a later rebuild of a
            // BLAS must not free what this TLAS is built over).
            let Some((table, refs)) = self.remap_for_tlas() else {
                SKIP_WHY[W_TLAS_ERR].fetch_add(1, Ordering::Relaxed);
                return false;
            };
            let dev = &self.b.dev;
            let mut liveness_table: Option<(usize, usize)> = None;
            let sample_liveness = crate::frame::current() % 64 == 0;
            let w16a = w16a_opt();
            let made = (|| -> Result<TlasStorage, String> {
                // Wave 16A: as `build_tlas_batch` (card memory for the table
                // unless sampled for liveness, and for the remapped records).
                let (table_va, table_at) = if w16a && !sample_liveness {
                    rt10(R_TABLE_BAR, 1);
                    scratch.stage_bar(dev, table.bytes(), 16)
                } else {
                    scratch.stage(dev, table.bytes(), 16)
                }
                .map_err(|e| e.to_string())?;
                let dst_va = if w16a {
                    scratch
                        .stage_device(dev, bytes, 16)
                        .map_err(|e| e.to_string())?
                } else {
                    scratch.stage(dev, bytes, 16).map_err(|e| e.to_string())?.0
                };
                // SAFETY: `table.bytes()` of host-visible coherent memory of
                // the scratch, 16-aligned (`stage`); the card reads it after
                // the submit.
                let words = unsafe {
                    std::slice::from_raw_parts_mut(table_at.cast::<u32>(), table.words().len() * 2)
                };
                table.write_to(words);
                if sample_liveness && !table_at.is_null() {
                    liveness_table = Some((table_at as usize, table.words().len()));
                }
                let tlas = self.tlas_storage(b.dest_va, count_in)?;
                // Ensure the title's GPU-written instance descriptors are visible
                // to the compute remap shader before `remap_and_build_tlas`,
                // and every earlier reader of an in-place TLAS is done
                // before the build writes it.
                let pre = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(
                        vk::PipelineStageFlags2::COMPUTE_SHADER
                            | vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
                    )
                    .dst_access_mask(vk::AccessFlags2::SHADER_READ)];
                // SAFETY: `cb` is recording outside a render pass.
                unsafe {
                    dev.device.cmd_pipeline_barrier2(
                        cb,
                        &vk::DependencyInfo::default().memory_barriers(&pre),
                    );
                }
                let (stats_va, stats_at) = scratch
                    .stage(dev, rt::remap::STATS_BYTES, 16)
                    .map_err(|e| e.to_string())?;
                // SAFETY: 16 bytes of host-visible coherent scratch memory.
                unsafe {
                    std::ptr::write_bytes(stats_at, 0, rt::remap::STATS_BYTES as usize);
                }
                if !stats_at.is_null() {
                    keep.remap_stats
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(stats_at as usize);
                }
                if let Err(e) = rt::remap::remap_and_build_tlas_with_stats(
                    dev,
                    cb,
                    &self.remap,
                    scratch,
                    tlas.accel(),
                    src.address,
                    dst_va,
                    table_va,
                    stats_va,
                    table.mask(),
                    count_in,
                ) {
                    tlas.discard(dev);
                    return Err(e.to_string());
                }
                rt::barrier(dev, cb);
                Ok(tlas)
            })();
            let tlas = match made {
                Ok(t) => t,
                Err(e) => {
                    tracing::warn!(error = %e, dest = %format_args!("{:#x}", b.dest_va), "vk RT: a TLAS build failed");
                    return false;
                }
            };
            let size = self.tlas_told(b, tlas.accel());
            if let Some(lt) = liveness_table {
                keep.liveness_tables
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(lt);
            }
            let address = self.tlas_built(keep, b.dest_va, tlas, &refs);
            self.refresh_slots(cb, b.dest_va, address);
            done.named.push(Range::new(b.instance_descs_va, bytes));
            postbuild(b, size, done);
            count(S_TLAS, "TLAS builds");
            rt10(R_TLAS, 1);
            self.maybe_evict_idle();
            self.maybe_log_memory();
            true
        }

        /// [`Self::build_tlas`] for a run of TLAS builds with distinct
        /// destinations ([`tlas_run`], `VICTORY_VK_RT_TLAS_BATCH`): the
        /// BLAS set cannot change inside the run, so one remap table serves
        /// every build; one pre-barrier orders the title's instance writes
        /// before every remap dispatch; one remap barrier, one build call
        /// over all of them, one build barrier; then the entries and the
        /// descriptor slots in title order behind one slot barrier. A build
        /// that cannot be prepared is skipped alone (as before); a failed
        /// build call skips the run.
        ///
        /// The barriers come from the op's `bars` ([`rt::OpBarriers`]). Wave
        /// 36 (W36-1): no pre-barrier (the op's entry barrier,
        /// `Recorder::external`, already orders the title's instance writes
        /// and every earlier reader of an in-place TLAS, and nothing the op
        /// recorded since writes either: BLAS builds, earlier runs' remaps,
        /// TLAS builds and slot refreshes write only host structures, fresh
        /// scratch blocks and the descriptor heap); and when the op's BLAS
        /// builds wait for their barrier, one barrier
        /// ([`rt::W36_MERGED_BARRIER`]) after the remap dispatches orders
        /// both before the TLAS builds. A run that records no build leaves
        /// the BLAS barrier to the caller.
        #[allow(clippy::too_many_arguments)]
        fn build_tlas_batch(
            &self,
            snap: &mut Arc<AddrTable>,
            cb: vk::CommandBuffer,
            scratch: &mut BuildScratch,
            keep: &RtKeep,
            builds: &[OwnedBuild],
            done: &mut Executed,
            bars: &mut rt::OpBarriers,
        ) {
            let skip = |n: usize| {
                for _ in 0..n {
                    count(S_SKIPPED, "a structure build was skipped");
                }
            };
            // The builds the instance records of can be found.
            let mut ready: Vec<(&OwnedBuild, vk::DeviceAddress)> = Vec::with_capacity(builds.len());
            for b in builds {
                if b.dest_va == 0 || b.num_descs == 0 || b.instance_descs_va == 0 {
                    SKIP_WHY[W_TLAS_EMPTY].fetch_add(1, Ordering::Relaxed);
                    skip(1);
                    continue;
                }
                let bytes = u64::from(b.num_descs) * 64;
                let Ok(src) = self.b.resolve(snap, b.instance_descs_va, Some(bytes)) else {
                    SKIP_WHY[W_TLAS_RESOLVE].fetch_add(1, Ordering::Relaxed);
                    skip(1);
                    continue;
                };
                ready.push((b, src.address));
            }
            if ready.is_empty() {
                return;
            }
            let Some((table, refs)) = self.remap_for_tlas() else {
                SKIP_WHY[W_TLAS_ERR].fetch_add(ready.len() as u64, Ordering::Relaxed);
                skip(ready.len());
                return;
            };
            let dev = &self.b.dev;
            let sample_liveness = crate::frame::current() % 64 == 0;
            // Wave 16A: the remap table in card memory (the remap pass
            // probes it for every instance), except on the frames whose
            // table the host reads back for liveness (write-combined).
            let w16a = w16a_opt();
            let staged = if w16a && !sample_liveness {
                rt10(R_TABLE_BAR, 1);
                scratch.stage_bar(dev, table.bytes(), 16)
            } else {
                scratch.stage(dev, table.bytes(), 16)
            };
            let (table_va, table_at) = match staged {
                Ok(x) => x,
                Err(e) => {
                    tracing::warn!(error = %e, n = ready.len(), "vk RT: a TLAS batch's remap table could not be placed");
                    SKIP_WHY[W_TLAS_ERR].fetch_add(ready.len() as u64, Ordering::Relaxed);
                    skip(ready.len());
                    return;
                }
            };
            // SAFETY: `table.bytes()` of host-visible coherent memory of the
            // scratch, 16-aligned (`stage`); the card reads it after the submit.
            let words = unsafe {
                std::slice::from_raw_parts_mut(table_at.cast::<u32>(), table.words().len() * 2)
            };
            table.write_to(words);
            // Each build's remapped records and its structure.
            struct Pending<'b> {
                b: &'b OwnedBuild,
                src: vk::DeviceAddress,
                dst_va: vk::DeviceAddress,
                tlas: TlasStorage,
            }
            let mut pending: Vec<Pending<'_>> = Vec::with_capacity(ready.len());
            for (b, src) in ready {
                let bytes = u64::from(b.num_descs) * 64;
                let made = (|| -> Result<(vk::DeviceAddress, TlasStorage), String> {
                    // Wave 16A: the remapped records only the card touches
                    // (the remap pass writes them, the builder reads them).
                    let dst_va = if w16a {
                        scratch
                            .stage_device(dev, bytes, 16)
                            .map_err(|e| e.to_string())?
                    } else {
                        scratch.stage(dev, bytes, 16).map_err(|e| e.to_string())?.0
                    };
                    let tlas = self.tlas_storage(b.dest_va, b.num_descs)?;
                    let one = rt::TlasFromBuffer {
                        storage: tlas.accel(),
                        instances_va: dst_va,
                        count: b.num_descs,
                    };
                    if let Err(e) = rt::check_tlas_from_buffer(dev, &one) {
                        tlas.discard(dev);
                        return Err(e.to_string());
                    }
                    Ok((dst_va, tlas))
                })();
                match made {
                    Ok((dst_va, tlas)) => pending.push(Pending {
                        b,
                        src,
                        dst_va,
                        tlas,
                    }),
                    Err(e) => {
                        tracing::warn!(error = %e, dest = %format_args!("{:#x}", b.dest_va), "vk RT: a TLAS build failed");
                        SKIP_WHY[W_TLAS_ERR].fetch_add(1, Ordering::Relaxed);
                        skip(1);
                    }
                }
            }
            if pending.is_empty() {
                return;
            }
            // The title's card-written instance records before every remap
            // dispatch, and every earlier reader of an in-place TLAS before
            // the builds (as `build_tlas`, once for the run;
            // `rt::PRE_REMAP_BARRIER`). Wave 36: the op's entry barrier is
            // that barrier (this function's doc).
            if let Some(b) = bars.before_remaps() {
                b.record(dev, cb);
            }
            let (stats_va, stats_at) = match scratch.stage(dev, rt::remap::STATS_BYTES, 16) {
                Ok((va, ptr)) => {
                    // SAFETY: 16 bytes of host-visible coherent scratch memory.
                    unsafe {
                        std::ptr::write_bytes(ptr, 0, rt::remap::STATS_BYTES as usize);
                    }
                    (va, ptr)
                }
                Err(_) => (0, std::ptr::null_mut()),
            };
            let mut i = 0;
            while i < pending.len() {
                let p = &pending[i];
                if let Err(e) = self.remap.record_with_stats(
                    dev,
                    cb,
                    p.src,
                    p.dst_va,
                    table_va,
                    stats_va,
                    table.mask(),
                    p.b.num_descs,
                ) {
                    tracing::warn!(error = %e, dest = %format_args!("{:#x}", p.b.dest_va), "vk RT: a TLAS build failed");
                    SKIP_WHY[W_TLAS_ERR].fetch_add(1, Ordering::Relaxed);
                    skip(1);
                    let p = pending.remove(i);
                    p.tlas.discard(dev);
                    continue;
                }
                i += 1;
            }
            if pending.is_empty() {
                return;
            }
            // The remap barrier (Wave 36, after BLAS builds: the BLAS
            // barrier and it as one).
            bars.after_remaps().record(dev, cb);
            card_stamp(dev, cb, "blas+remap", take_blas_counts());
            let all: Vec<rt::TlasFromBuffer<'_>> = pending
                .iter()
                .map(|p| rt::TlasFromBuffer {
                    storage: p.tlas.accel(),
                    instances_va: p.dst_va,
                    count: p.b.num_descs,
                })
                .collect();
            let built = rt::build_tlases_from_buffers(dev, cb, scratch, &all);
            drop(all);
            if let Err(e) = built {
                tracing::warn!(error = %e, n = pending.len(), "vk RT: a TLAS batch build failed");
                SKIP_WHY[W_TLAS_ERR].fetch_add(pending.len() as u64, Ordering::Relaxed);
                skip(pending.len());
                for p in pending {
                    p.tlas.discard(dev);
                }
                return;
            }
            rt::barrier(dev, cb);
            if victory_vk::list::card_time::on() {
                let instances = pending.iter().map(|p| p.b.num_descs).sum();
                card_stamp(dev, cb, "tlas", [pending.len() as u32, instances, 0, 0]);
            }
            rt10(R_TLAS_BATCHES, 1);
            if sample_liveness && !table_at.is_null() {
                keep.liveness_tables
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push((table_at as usize, table.words().len()));
            }
            if !stats_at.is_null() {
                keep.remap_stats
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(stats_at as usize);
            }
            let mut slots: Vec<(u64, vk::DeviceAddress)> = Vec::with_capacity(pending.len());
            for p in pending {
                let size = self.tlas_told(p.b, p.tlas.accel());
                let address = self.tlas_built(keep, p.b.dest_va, p.tlas, &refs);
                slots.push((p.b.dest_va, address));
                done.named.push(Range::new(
                    p.b.instance_descs_va,
                    u64::from(p.b.num_descs) * 64,
                ));
                postbuild(p.b, size, done);
                count(S_TLAS, "TLAS builds");
                rt10(R_TLAS, 1);
            }
            self.refresh_slots_batch(cb, &slots);
            self.maybe_evict_idle();
            self.maybe_log_memory();
        }

        /// [`Self::refresh_slots`] for several structures: every structure's
        /// tagged compare-and-swap refresh (`Heap::record_refresh_accel`), then
        /// one barrier. A slot refreshed twice (two builds of one structure in
        /// the call) gets a compute barrier between its two refreshes (title
        /// order: the later one wins).
        fn refresh_slots_batch(&self, cb: vk::CommandBuffer, built: &[(u64, vk::DeviceAddress)]) {
            let by: Vec<(Vec<u32>, u64, vk::DeviceAddress)> = {
                let g = self.slots.lock().unwrap_or_else(|e| e.into_inner());
                built
                    .iter()
                    .map(|(va, a)| (g.by_va.get(va).cloned().unwrap_or_default(), *va, *a))
                    .collect()
            };
            // Slots refreshed since the last barrier, and whether any was.
            let mut written: Vec<u32> = Vec::new();
            let mut any = false;
            for (slots, va, address) in by {
                if slots.is_empty() {
                    continue;
                }
                if slots.iter().any(|s| written.contains(s)) {
                    let mb = [vk::MemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .dst_access_mask(
                            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                        )];
                    // SAFETY: `cb` is recording outside a render pass.
                    unsafe {
                        self.b.dev.device.cmd_pipeline_barrier2(
                            cb,
                            &vk::DependencyInfo::default().memory_barriers(&mb),
                        );
                    }
                    written.clear();
                }
                if self.record_refresh(cb, &slots, va, address) {
                    written.extend_from_slice(&slots);
                    any = true;
                }
            }
            if any {
                refresh_barrier(self.b, cb);
                card_stamp(&self.b.dev, cb, "slots", [built.len() as u32, 0, 0, 0]);
            }
        }
    }

    std::thread_local! {
        /// The BLAS jobs recorded since the last [`take_blas_counts`]: new
        /// builds, refits, and the triangles of each.
        static BLAS_COUNTS: std::cell::Cell<[u32; 4]> = const { std::cell::Cell::new([0; 4]) };
    }

    fn take_blas_counts() -> [u32; 4] {
        BLAS_COUNTS.with(|c| c.replace([0; 4]))
    }

    /// A stamp inside a structure build (`VICTORY_VK_CARD_TIME=steps` with a
    /// dump: `card_time::rt_stamp`).
    #[inline]
    fn card_stamp(
        dev: &victory_vk::device::Device,
        cb: vk::CommandBuffer,
        what: &'static str,
        n: [u32; 4],
    ) {
        if victory_vk::list::card_time::on() {
            victory_vk::list::card_time::rt_stamp(&dev.device, cb, what, n);
        }
    }

    /// After the TLAS slot refreshes on `cb` (compute writes of binding 0):
    /// all later work reads the refreshed slots.
    fn refresh_barrier(b: &Backend, cb: vk::CommandBuffer) {
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(
                vk::AccessFlags2::SHADER_READ
                    | vk::AccessFlags2::SHADER_WRITE
                    | vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                    | vk::AccessFlags2::DESCRIPTOR_BUFFER_READ_EXT,
            )];
        // SAFETY: `cb` is recording outside a render pass.
        unsafe {
            b.dev
                .device
                .cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb));
        }
    }

    /// The postbuild sizes of `b` (`size` the structure's storage).
    fn postbuild(b: &OwnedBuild, size: u64, done: &mut Executed) {
        for &(dest, info_type) in &b.postbuild {
            if let Some(v) = postbuild_size(info_type, size) {
                done.postbuild.push((dest, v));
            }
        }
    }

    /// A geometry of no triangles that keeps its place (`GeometryIndex`).
    fn inactive_geometry(spare: vk::DeviceAddress) -> Geometry {
        Geometry {
            vertices: spare,
            vertex_stride: 12,
            vertex_format: vk::Format::R32G32B32_SFLOAT,
            max_vertex: 0,
            indices: None,
            triangles: 0,
            opaque: false,
            no_duplicate_any_hit: false,
            transform: None,
        }
    }

    /// The BLAS geometry of a console one, with `resolve(title address,
    /// bytes)` giving the card address of a buffer; `None`: the geometry
    /// cannot be given (an unsupported format, an empty or unresolved buffer,
    /// procedural primitives) and stays inactive. (Tests: the builds take
    /// [`resolve_geometry_ext`].)
    #[cfg(test)]
    pub(super) fn resolve_geometry(
        g: &OwnedGeometry,
        resolve: impl FnMut(u64, u64) -> Option<vk::DeviceAddress>,
    ) -> Option<Geometry> {
        resolve_geometry_ext(g, false, None, resolve).0
    }

    /// [`resolve_geometry_ext`] without a decoder, every address resolving
    /// to itself (tests).
    #[cfg(test)]
    pub(super) fn resolve_geometry_token(g: &OwnedGeometry) -> (Option<Geometry>, Option<u128>) {
        resolve_geometry_ext(g, false, None, |a, _| Some(a))
    }

    /// The content token of a geometry that stays inactive whatever title
    /// memory holds (procedural, no vertices).
    const INACTIVE_TOKEN: u128 = 0x1A_C71E;

    /// [`resolve_geometry`], decoding the title builder's own formats with
    /// `decode`, and the geometry's content token: `Some` only when what the
    /// card builds from is wholly known on the host (decoded sources hashed
    /// with `VICTORY_VK_RT_DECODE_CACHE`, or a geometry inactive by its
    /// descriptor alone); `None` when the card reads title memory as it is.
    fn resolve_geometry_ext(
        g: &OwnedGeometry,
        record_why: bool,
        mut decode: Option<&mut decode::Decoder<'_>>,
        mut resolve: impl FnMut(u64, u64) -> Option<vk::DeviceAddress>,
    ) -> (Option<Geometry>, Option<u128>) {
        let note = |idx: usize| {
            if record_why {
                SKIP_WHY[idx].fetch_add(1, Ordering::Relaxed);
            }
        };
        let OwnedGeometry::Triangles {
            flags,
            transform3x4,
            index_format,
            vertex_format: console_vfmt,
            index_count,
            vertex_count,
            index_buffer,
            vertex_buffer,
            vertex_stride,
        } = *g
        else {
            note(W_GEOM_AABB);
            return (None, Some(INACTIVE_TOKEN));
        };
        if vertex_count == 0 || vertex_buffer == 0 {
            note(W_GEOM_RESOLVE);
            return (None, Some(INACTIVE_TOKEN));
        }
        // Bit 15 of vertex_stride is the title's winding-flip flag for meshlet IBs.
        let flip_winding = (vertex_stride & 0x8000) != 0;
        if record_why && flip_winding && index_count > 0 && index_format != TITLE_MESHLET_IFMT {
            rt10(R_FLIP_NON_MESHLET, 1);
        }
        let (vertices, stride, vk_vfmt, vb_content) = if console_vfmt == TITLE_QUANT24_VFMT {
            let Some(d) = decode.as_deref_mut() else {
                note(W_GEOM_VFMT16);
                return (None, None);
            };
            let Some((addr, content)) = d.quant24_vb(vertex_buffer, vertex_count, vertex_stride)
            else {
                note(W_GEOM_VFMT16);
                return (None, None);
            };
            (addr, 12u64, vk::Format::R32G32B32_SFLOAT, content)
        } else {
            let Some(vf) = super::vertex_format(console_vfmt) else {
                note(W_GEOM_VFMT_OTHER);
                return (None, None);
            };
            let stride = (vertex_stride & 0x7FFF).max(vf.bytes);
            if stride % vf.align != 0 || vertex_buffer % vf.align != 0 {
                note(W_GEOM_RESOLVE);
                return (None, None);
            }
            let vertex_len = u64::from(vertex_count - 1) * stride + vf.bytes;
            let Some(addr) = resolve(vertex_buffer, vertex_len) else {
                note(W_GEOM_RESOLVE);
                return (None, None);
            };
            (addr, stride, vf.format, None)
        };
        let (indices, triangles, ib_content) = if index_count > 0 {
            if index_format == TITLE_MESHLET_IFMT {
                let Some(d) = decode.as_deref_mut() else {
                    note(W_GEOM_IFMT53);
                    return (None, None);
                };
                let Some((at, tris, content)) =
                    d.meshlet_ib(index_buffer, index_count, vertex_count, flip_winding)
                else {
                    note(W_GEOM_IFMT53);
                    return (None, None);
                };
                (Some((at, vk::IndexType::UINT16)), tris, content)
            } else {
                let Some((ty, index_bytes)) = super::index_type(index_format) else {
                    note(W_GEOM_IFMT_OTHER);
                    return (None, None);
                };
                let n = u64::from(index_count / 3) * 3;
                if index_buffer == 0 || index_buffer % index_bytes != 0 || n == 0 {
                    note(W_GEOM_RESOLVE);
                    return (None, None);
                }
                let Some(at) = resolve(index_buffer, n * index_bytes) else {
                    note(W_GEOM_RESOLVE);
                    return (None, None);
                };
                (Some((at, ty)), index_count / 3, None)
            }
        } else {
            (None, vertex_count / 3, Some(0))
        };
        if triangles == 0 {
            note(W_GEOM_RESOLVE);
            return (None, None);
        }
        // `VICTORY_VK_RT_TRANSFORM`: the descriptor's 3x4 matrix, where the
        // card reads it (16-byte aligned and resolved), else copied from title
        // memory into the build's scratch; unreadable or not finite: inactive
        // (not the untransformed geometry at the BLAS origin).
        let transform = if transform3x4 != 0 {
            if record_why {
                rt10(R_TX_SEEN, 1);
            }
            if transform_on() {
                let direct = if transform3x4 % 16 == 0 {
                    resolve(transform3x4, 48)
                } else {
                    None
                };
                let (at, which) = match direct {
                    Some(at) => (Some(at), R_TX_DIRECT),
                    None => match decode.as_mut().and_then(|d| d.transform3x4(transform3x4)) {
                        Some(at) => (Some(at), R_TX_STAGED),
                        None => (None, R_TX_MISSING),
                    },
                };
                if record_why {
                    rt10(which, 1);
                }
                let Some(at) = at else {
                    note(W_GEOM_RESOLVE);
                    return (None, None);
                };
                Some(at)
            } else {
                None
            }
        } else {
            None
        };
        let token = match (vb_content, ib_content) {
            // A matrix the card reads as it is (or one copied now) may change
            // with the same vertices: never "the same build".
            _ if transform.is_some() => None,
            (Some(v), Some(i)) => Some(v ^ i.rotate_left(64) ^ u128::from(triangles) << 1),
            _ => None,
        };
        (
            Some(Geometry {
                vertices,
                vertex_stride: stride,
                vertex_format: vk_vfmt,
                max_vertex: vertex_count - 1,
                indices,
                triangles,
                opaque: flags & 1 != 0,
                no_duplicate_any_hit: flags & 2 != 0,
                transform,
            }),
            token,
        )
    }

    /// The shapes of `geometries` (counts and formats, addresses 0), for the
    /// prebuild sizes; an inactive geometry is the same as at the build.
    fn shape_geometries(geometries: &[OwnedGeometry]) -> Vec<Geometry> {
        let shaped: Vec<Option<Geometry>> = geometries
            .iter()
            .map(|g| {
                let OwnedGeometry::Triangles {
                    flags,
                    transform3x4,
                    index_format,
                    vertex_format: console_vfmt,
                    index_count,
                    vertex_count,
                    vertex_stride,
                    ..
                } = *g
                else {
                    return None;
                };
                if vertex_count == 0 {
                    return None;
                }
                let (stride, vk_vfmt) = if console_vfmt == TITLE_QUANT24_VFMT {
                    (12u64, vk::Format::R32G32B32_SFLOAT)
                } else {
                    let vf = super::vertex_format(console_vfmt)?;
                    ((vertex_stride & 0x7FFF).max(vf.bytes), vf.format)
                };
                let (indices, triangles) = if index_count > 0 {
                    let ty = if index_format == TITLE_MESHLET_IFMT {
                        vk::IndexType::UINT16
                    } else {
                        super::index_type(index_format)?.0
                    };
                    (Some((0x1000, ty)), index_count / 3)
                } else {
                    (None, vertex_count / 3)
                };
                if triangles == 0 {
                    return None;
                }
                Some(Geometry {
                    vertices: 0x1000,
                    vertex_stride: stride,
                    vertex_format: vk_vfmt,
                    max_vertex: vertex_count - 1,
                    indices,
                    triangles,
                    opaque: flags & 1 != 0,
                    no_duplicate_any_hit: flags & 2 != 0,
                    // The size query reads only whether there is one.
                    transform: (transform3x4 != 0 && transform_on()).then_some(16),
                })
            })
            .collect();
        if shaped.iter().all(Option::is_none) {
            return Vec::new();
        }
        shaped
            .into_iter()
            .map(|g| g.unwrap_or_else(|| inactive_geometry(0x1000)))
            .collect()
    }

    /// The prebuild answer (`XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo`).
    pub(super) fn prebuild(
        inp: &XboxBuildInputs,
        geometries: &[OwnedGeometry],
        out: &mut XboxPrebuildInfo,
    ) {
        if let Some(m) = manager() {
            m.prebuild(inp, geometries, out);
        }
    }

    /// Records `op` into `rec` at this place of the title's list (called by
    /// `vklist::Side::record_rt_op`): the builds on its command buffer, then
    /// the postbuild sizes as value writes after them. `Some(keep)` is what
    /// the list must hold until it has run.
    pub(crate) fn record(
        b: &'static Backend,
        snap: &mut Arc<AddrTable>,
        rec: &mut Recorder,
        keep: &mut Option<Arc<RtKeep>>,
        op: VkRtOp,
    ) {
        let Some(m) = manager() else { return };
        let t0 = std::time::Instant::now();
        let keep = keep.get_or_insert_with(|| Arc::new(RtKeep::new(b)));
        // Wave 16A audit: nothing recorded since the previous op.
        if *keep.last_mark.lock().unwrap_or_else(|e| e.into_inner()) == Some(rec.work_mark()) {
            rt10(R_OPS_ADJ, 1);
        }
        let done = rec.external(|cb| m.execute_op(snap, cb, keep, op));
        rt10(R_OPS, 1);
        rt10(R_OPS_NS, t0.elapsed().as_nanos() as u64);
        let Some(done) = done else {
            return;
        };
        for r in done.named {
            rec.note_named_as(r, "rt-build");
        }
        for (address, size) in done.postbuild {
            if address % 8 != 0 {
                continue;
            }
            let Ok(r) = b.resolve(snap, address, Some(8)) else {
                continue;
            };
            rec.write_value_buf(
                victory_vk::list::ValueWrite {
                    address,
                    gpu: r.address,
                    value: size,
                    wide: true,
                },
                r.buffer,
                r.offset,
            );
        }
        *keep.last_mark.lock().unwrap_or_else(|e| e.into_inner()) = Some(rec.work_mark());
    }
}

#[cfg(all(windows, feature = "vk"))]
pub(crate) use host::record;

#[cfg(test)]
mod tests {
    use super::*;

    fn build(dest_va: u64, source_va: u64, is_tlas: bool) -> OwnedBuild {
        OwnedBuild {
            dest_va,
            source_va,
            is_tlas,
            is_rehydrate: false,
            flags: 0,
            num_descs: 0,
            instance_descs_va: 0,
            geometries: Vec::new(),
            postbuild: Vec::new(),
            span: 0,
        }
    }

    /// Wave H16b: a map of console address to an entry's known arena span
    /// (`None`: a TLAS, a rehydrate, an unknown span).
    fn spans(entries: &[(u64, Option<u64>)]) -> std::collections::BTreeMap<u64, Option<u64>> {
        entries.iter().copied().collect()
    }

    fn stale(map: &std::collections::BTreeMap<u64, Option<u64>>, va: u64, span: u64) -> Vec<u64> {
        let mut v = stale_overlaps(map, va, span, |s: &Option<u64>| *s);
        v.sort_unstable();
        v
    }

    #[test]
    fn h16b_range_eviction_keeps_neighbours_that_do_not_meet_the_new_range() {
        // Packed back to back: [0x1000, 0x1400), [0x1400, 0x2000), [0x2000, 0x2100).
        let map = spans(&[
            (0x1000, Some(0x400)),
            (0x1400, Some(0xc00)),
            (0x2000, Some(0x100)),
        ]);
        // A rebuild of the middle one in its own range touches neither neighbour.
        assert!(stale(&map, 0x1400, 0xc00).is_empty());
        // Nor does a new range right after the last one.
        assert!(stale(&map, 0x2100, 0x100).is_empty());
        // Nor one ending exactly where the first starts.
        assert!(stale(&map, 0x0f00, 0x100).is_empty());
        // A zero span (not an arena range start) evicts nothing.
        assert!(stale(&map, 0x1000, 0).is_empty());
    }

    #[test]
    fn h16b_range_eviction_evicts_enclosed_and_overlapping_freed_ranges() {
        let map = spans(&[
            (0x1000, Some(0x400)),
            (0x1400, Some(0x400)),
            (0x1800, Some(0x800)),
            (0x3000, Some(0x100)),
        ]);
        // A new range over [0x1000, 0x2000): the two inside it are dead; the
        // one at its own address is replaced by the insert, not returned.
        assert_eq!(stale(&map, 0x1000, 0x1000), vec![0x1400, 0x1800]);
        // A new range starting inside an old one: the old one reached past
        // its start (freed), the one after is inside it.
        assert_eq!(stale(&map, 0x1200, 0x400), vec![0x1000, 0x1400]);
        // A new range inside [0x1800, 0x2000): only that one.
        assert_eq!(stale(&map, 0x1900, 0x100), vec![0x1800]);
        // Far away: nothing.
        assert!(stale(&map, 0x8000, 0x1000).is_empty());
    }

    #[test]
    fn h16b_range_eviction_never_touches_unknown_spans_or_rehydrates() {
        // 0x1100: a structure the title placed inside a range of its own (a
        // sibling, span unknown); 0x1300: a rehydrate or TLAS (None).
        let map = spans(&[
            (0x1000, Some(0x400)),
            (0x1100, None),
            (0x1300, None),
            (0x2000, Some(0x100)),
        ]);
        // The range at 0x1000 rebuilt: its interior siblings stay.
        assert!(stale(&map, 0x1000, 0x400).is_empty());
        // A new range over [0x0800, 0x1800) proves the old 0x1000 range dead,
        // but not the unknown ones inside it.
        assert_eq!(stale(&map, 0x0800, 0x1000), vec![0x1000]);
        // The walk back skips unknown entries to reach a known one that
        // reaches past the new start.
        assert_eq!(stale(&map, 0x1380, 0x80), vec![0x1000]);
    }

    #[test]
    fn h16b_range_eviction_walk_back_stops_at_the_first_known_range_that_ends_before() {
        // A known range ending before 0x5000, then a stale one reaching past it.
        let map = spans(&[(0x1000, Some(0x100)), (0x4000, Some(0x2000))]);
        assert_eq!(stale(&map, 0x5000, 0x100), vec![0x4000]);
        // Past 64 unknown entries the walk gives up (bounded work).
        let mut entries: Vec<(u64, Option<u64>)> = vec![(0x1000, Some(0x10_0000))];
        entries.extend((0..80u64).map(|i| (0x2000 + i * 0x100, None)));
        let map = spans(&entries);
        assert!(stale(&map, 0x2000 + 80 * 0x100, 0x100).is_empty());
        // Within 64 it is found.
        let mut entries: Vec<(u64, Option<u64>)> = vec![(0x1000, Some(0x10_0000))];
        entries.extend((0..10u64).map(|i| (0x2000 + i * 0x100, None)));
        let map = spans(&entries);
        assert_eq!(stale(&map, 0x2000 + 10 * 0x100, 0x100), vec![0x1000]);
    }

    #[test]
    fn h16b_builds_carry_no_span_by_default() {
        // A rehydrate or a replayed build has no arena span: nothing evicts.
        assert_eq!(build(0x1000, 0, false).span, 0);
        assert_eq!(title_span(0x1000), 0, "no arena outside the title");
    }

    #[test]
    fn w17a_adjacent_blas_ops_join_one_batch() {
        let pending = vec![build(0x1000, 0, false), build(0x2000, 0x2000, false)];
        // Other BLASes, and a TLAS over them: they join.
        assert!(rt_may_join(&pending, &[build(0x3000, 0, false)]));
        assert!(rt_may_join(&pending, &[build(0x9000, 0, true)]));
        // A rebuild of a destination of the batch, or a refit from one: not.
        assert!(!rt_may_join(&pending, &[build(0x1000, 0, false)]));
        assert!(!rt_may_join(&pending, &[build(0x4000, 0x1000, false)]));
        // A build into what the batch refits from (its source): not.
        assert!(!rt_may_join(&pending, &[build(0x2000, 0, false)]));
        // Nothing joins a batch that ends with TLASes.
        let with_tlas = vec![build(0x1000, 0, false), build(0x9000, 0, true)];
        assert!(!rt_may_join(&with_tlas, &[build(0x3000, 0, false)]));
        // Null addresses never collide.
        assert!(rt_may_join(
            &[build(0x1000, 0, false)],
            &[build(0x3000, 0, false)]
        ));
    }

    #[test]
    fn the_console_abi_structs_have_the_dlls_sizes() {
        assert_eq!(size_of::<XboxBuildInputs>(), 0x18);
        assert_eq!(size_of::<XboxGeometryDesc>(), 0x38);
        assert_eq!(size_of::<XboxBuildDesc>(), 0x30);
        assert_eq!(size_of::<XboxPostbuildDesc>(), 0x10);
        assert_eq!(size_of::<XboxBatchedBuildDesc2>(), 0x50);
        assert_eq!(size_of::<XboxPrebuildInfo>(), 0x18);
    }

    #[test]
    fn told_sizes_are_256_multiples_and_postbuild_answers_only_sizes() {
        assert_eq!(told_size(0), 256);
        assert_eq!(told_size(257), 512);
        assert_eq!(told_size(1024), 1024);
        assert_eq!(postbuild_size(0, 300), Some(512));
        assert_eq!(postbuild_size(3, 10), Some(256));
        assert_eq!(postbuild_size(2, 10), None);
        assert_eq!(postbuild_size(1, 10), None);
    }

    #[test]
    fn an_inplace_tlas_has_room_for_the_next_power_of_two_instances() {
        assert_eq!(tlas_capacity(0), 256);
        assert_eq!(tlas_capacity(1), 256);
        assert_eq!(tlas_capacity(256), 256);
        assert_eq!(tlas_capacity(257), 512);
        assert_eq!(tlas_capacity(5000), 8192);
        assert_eq!(tlas_capacity(1 << 20), 1 << 20);
        // No power of two above: the count itself.
        assert_eq!(tlas_capacity(u32::MAX), u32::MAX);
        for n in [3u32, 300, 4097, 70_000] {
            assert!(tlas_capacity(n) >= n);
        }
    }

    #[test]
    fn root_tlas_slots_are_the_twelve_below_the_hosts_own_views() {
        assert!(!is_tlas_slot(229));
        assert!(is_tlas_slot(230));
        assert!(is_tlas_slot(241));
        assert!(!is_tlas_slot(242));
        assert_eq!(SLOT_TLAS_MAX - SLOT_TLAS_BASE + 1, 12);
    }

    #[test]
    fn a_triangle_descriptor_decodes_like_the_dlls_layout() {
        let g = XboxGeometryDesc {
            kind: 0,
            flags: 0xFF,
            data: [
                0x10,
                u64::from(6u32) << 32 | 57,
                u64::from(100u32) << 32 | 300,
                0x2000,
                0x3000,
                16,
            ],
        };
        assert_eq!(
            decode_geometry(&g),
            OwnedGeometry::Triangles {
                flags: 3,
                transform3x4: 0x10,
                index_format: 57,
                vertex_format: 6,
                index_count: 300,
                vertex_count: 100,
                index_buffer: 0x2000,
                vertex_buffer: 0x3000,
                vertex_stride: 16,
            }
        );
        let a = XboxGeometryDesc {
            kind: 1,
            flags: 2,
            data: [7, 0x4000, 24, 0, 0, 0],
        };
        assert_eq!(
            decode_geometry(&a),
            OwnedGeometry::Aabbs {
                flags: 2,
                count: 7,
                start_address: 0x4000,
                stride: 24,
            }
        );
    }

    #[cfg(feature = "vk")]
    #[test]
    fn console_formats_map_to_builder_formats_and_the_titles_own_are_refused() {
        use ash::vk::{Format, IndexType};
        let f = |c| vertex_format(c).map(|v| (v.format, v.bytes));
        assert_eq!(f(6), Some((Format::R32G32B32_SFLOAT, 12)));
        assert_eq!(f(2), Some((Format::R32G32B32_SFLOAT, 12)));
        assert_eq!(f(15), Some((Format::R32G32_SFLOAT, 8)));
        assert_eq!(f(10), Some((Format::R16G16B16A16_SFLOAT, 8)));
        assert_eq!(f(TITLE_QUANT24_VFMT), None, "quant24 is the title's");
        assert_eq!(f(0), None);
        assert_eq!(index_type(57), Some((IndexType::UINT16, 2)));
        assert_eq!(index_type(42), Some((IndexType::UINT32, 4)));
        assert_eq!(
            index_type(TITLE_MESHLET_IFMT),
            None,
            "meshlet ib is the title's"
        );
    }

    #[cfg(all(windows, feature = "vk"))]
    #[test]
    fn a_geometry_resolves_with_its_strides_and_stays_inactive_when_it_cannot() {
        use ash::vk::{Format, IndexType};
        let tri = |ifmt, icount, vfmt, vcount, stride| OwnedGeometry::Triangles {
            flags: 1,
            transform3x4: 0,
            index_format: ifmt,
            vertex_format: vfmt,
            index_count: icount,
            vertex_count: vcount,
            index_buffer: 0x2000,
            vertex_buffer: 0x3000,
            vertex_stride: stride,
        };
        let mut asked = Vec::new();
        let g = host::resolve_geometry(&tri(57, 9, 6, 4, 0x8010), |a, n| {
            asked.push((a, n));
            Some(a + 0x1_0000_0000)
        })
        .expect("a plain triangle list");
        assert_eq!(g.triangles, 3);
        assert_eq!(g.max_vertex, 3);
        assert_eq!(
            g.vertex_stride, 16,
            "the stride's high bit is not the stride"
        );
        assert_eq!(g.vertex_format, Format::R32G32B32_SFLOAT);
        assert_eq!(g.indices, Some((0x1_0000_2000, IndexType::UINT16)));
        assert_eq!(g.vertices, 0x1_0000_3000);
        assert!(g.opaque);
        // (4 - 1) * 16 + 12 vertex bytes, then 9 u16 indices (the vertices
        // are resolved first, as since the decode came in).
        assert_eq!(asked, [(0x3000, 60), (0x2000, 18)]);
        // No indices: a triangle list over the vertices.
        let g = host::resolve_geometry(&tri(0, 0, 6, 9, 12), |a, _| Some(a)).unwrap();
        assert_eq!((g.triangles, g.indices), (3, None));
        // The title's formats, nothing to read, and a buffer the card lacks.
        assert!(host::resolve_geometry(&tri(53, 9, 6, 4, 12), |a, _| Some(a)).is_none());
        assert!(host::resolve_geometry(&tri(57, 9, 16, 4, 8), |a, _| Some(a)).is_none());
        assert!(host::resolve_geometry(&tri(57, 9, 6, 0, 12), |a, _| Some(a)).is_none());
        assert!(host::resolve_geometry(&tri(57, 9, 6, 4, 12), |_, _| None).is_none());
        let aabb = OwnedGeometry::Aabbs {
            flags: 0,
            count: 1,
            start_address: 0x10,
            stride: 24,
        };
        assert!(host::resolve_geometry(&aabb, |a, _| Some(a)).is_none());
    }

    /// A6: the shape a BLAS is written in place or refit by ignores the
    /// addresses (they move every build) but not the counts, formats, index
    /// use, opacity or whether it is updatable; the census's descriptor key
    /// ignores `PERFORM_UPDATE` but not the geometry or the other flags.
    #[cfg(all(windows, feature = "vk"))]
    #[test]
    fn a_blas_shape_ignores_addresses_and_the_descriptor_key_ignores_perform_update() {
        use ash::vk::{Format, IndexType};
        use victory_vk::rt::Geometry;
        let g = Geometry {
            vertices: 0x1000,
            vertex_stride: 12,
            vertex_format: Format::R32G32B32_SFLOAT,
            max_vertex: 99,
            indices: Some((0x2000, IndexType::UINT16)),
            triangles: 40,
            opaque: true,
            no_duplicate_any_hit: false,
            transform: None,
        };
        let key = |g: Geometry, up| host::shape_key(&[g, g], up);
        let base = key(g, false);
        let moved = Geometry {
            vertices: 0x9000,
            indices: Some((0x7000, IndexType::UINT16)),
            ..g
        };
        assert_eq!(key(moved, false), base, "addresses are not the shape");
        let tx = |at| Geometry {
            transform: Some(at),
            ..g
        };
        assert_ne!(key(tx(0x4000), false), base, "having a transform is");
        assert_eq!(
            key(tx(0x4000), false),
            key(tx(16), false),
            "its address is not"
        );
        assert_ne!(key(g, true), base, "updatable is");
        assert_ne!(key(Geometry { triangles: 41, ..g }, false), base);
        assert_ne!(
            key(
                Geometry {
                    max_vertex: 98,
                    ..g
                },
                false
            ),
            base
        );
        assert_ne!(key(Geometry { opaque: false, ..g }, false), base);
        assert_ne!(
            key(
                Geometry {
                    indices: Some((0x2000, IndexType::UINT32)),
                    ..g
                },
                false
            ),
            base
        );
        assert_ne!(key(Geometry { indices: None, ..g }, false), base);
        assert_ne!(host::shape_key(&[g], false), base, "the geometry count is");

        let tri = OwnedGeometry::Triangles {
            flags: 1,
            transform3x4: 0,
            index_format: 57,
            vertex_format: 6,
            index_count: 9,
            vertex_count: 4,
            index_buffer: 0x2000,
            vertex_buffer: 0x3000,
            vertex_stride: 12,
        };
        let build = |flags, geometries: Vec<OwnedGeometry>| OwnedBuild {
            dest_va: 0x10_0000,
            source_va: 0,
            is_tlas: false,
            is_rehydrate: false,
            flags,
            num_descs: geometries.len() as u32,
            instance_descs_va: 0,
            geometries,
            postbuild: Vec::new(),
            span: 0,
        };
        let d = host::desc_key(&build(TITLE_ALLOW_UPDATE, vec![tri.clone()]));
        assert_eq!(
            host::desc_key(&build(
                TITLE_ALLOW_UPDATE | TITLE_PERFORM_UPDATE,
                vec![tri.clone()]
            )),
            d
        );
        assert_ne!(host::desc_key(&build(0, vec![tri])), d);
        let other = OwnedGeometry::Triangles {
            flags: 1,
            transform3x4: 0,
            index_format: 57,
            vertex_format: 6,
            index_count: 9,
            vertex_count: 4,
            index_buffer: 0x2000,
            vertex_buffer: 0x3100,
            vertex_stride: 12,
        };
        assert_ne!(host::desc_key(&build(TITLE_ALLOW_UPDATE, vec![other])), d);
    }

    /// `VICTORY_VK_RT_TLAS_BATCH`: a batch is the consecutive TLAS builds
    /// at the head, up to a BLAS build or a destination already in it (the
    /// later build of one address must land after the earlier one).
    #[cfg(all(windows, feature = "vk"))]
    #[test]
    fn a_tlas_batch_stops_at_a_blas_or_a_repeated_destination() {
        let b = |is_tlas: bool, dest_va: u64| OwnedBuild {
            dest_va,
            source_va: 0,
            is_tlas,
            is_rehydrate: false,
            flags: 0,
            num_descs: 1,
            instance_descs_va: 0x1000,
            geometries: Vec::new(),
            postbuild: Vec::new(),
            span: 0,
        };
        let run = |v: &[OwnedBuild]| host::tlas_run(v);
        assert_eq!(run(&[]), 0);
        assert_eq!(run(&[b(false, 0x10)]), 0, "a BLAS head is no TLAS run");
        assert_eq!(run(&[b(true, 0x10)]), 1);
        assert_eq!(run(&[b(true, 0x10), b(true, 0x20), b(true, 0x30)]), 3);
        assert_eq!(
            run(&[b(true, 0x10), b(true, 0x20), b(false, 0x30), b(true, 0x40)]),
            2,
            "stops at a BLAS"
        );
        assert_eq!(
            run(&[b(true, 0x10), b(true, 0x20), b(true, 0x10), b(true, 0x30)]),
            2,
            "stops at a repeated destination"
        );
        assert_eq!(
            run(&[b(true, 0x10), b(true, 0x10)]),
            1,
            "one address twice: one at a time"
        );
    }

    /// A build's content is known only when every geometry's is; it follows
    /// each token and their order, and is never 0 (unknown).
    #[cfg(all(windows, feature = "vk"))]
    #[test]
    fn a_build_content_needs_every_geometry_known_and_follows_each() {
        let k = host::content_key;
        assert_eq!(k(&[Some(1), None]), None);
        assert_eq!(k(&[None]), None);
        let a = k(&[Some(1), Some(2)]).unwrap();
        assert_eq!(Some(a), k(&[Some(1), Some(2)]));
        assert_ne!(Some(a), k(&[Some(2), Some(1)]));
        assert_ne!(Some(a), k(&[Some(1), Some(3)]));
        assert_ne!(Some(a), k(&[Some(1)]));
        assert_ne!(k(&[]), None);
        assert_ne!(k(&[]), Some(0));
    }

    /// Geometries the card reads from title memory as it is have no content
    /// token; those inactive by their descriptor alone have one.
    #[cfg(all(windows, feature = "vk"))]
    #[test]
    fn only_host_known_geometry_has_a_content_token() {
        let float_tri = OwnedGeometry::Triangles {
            flags: 1,
            transform3x4: 0,
            index_format: 57,
            vertex_format: 6,
            index_count: 9,
            vertex_count: 4,
            index_buffer: 0x1000,
            vertex_buffer: 0x2000,
            vertex_stride: 12,
        };
        let (g, t) = host::resolve_geometry_token(&float_tri);
        assert!(g.is_some());
        assert_eq!(t, None);
        let aabb = OwnedGeometry::Aabbs {
            flags: 0,
            count: 4,
            start_address: 0x1000,
            stride: 32,
        };
        let (g, t) = host::resolve_geometry_token(&aabb);
        assert!(g.is_none());
        assert!(t.is_some());
        let empty = OwnedGeometry::Triangles {
            flags: 0,
            transform3x4: 0,
            index_format: 0,
            vertex_format: 0,
            index_count: 0,
            vertex_count: 0,
            index_buffer: 0,
            vertex_buffer: 0,
            vertex_stride: 0,
        };
        assert!(host::resolve_geometry_token(&empty).1.is_some());
        // The title's own formats without a decoder: unknown.
        let quant = OwnedGeometry::Triangles {
            flags: 1,
            transform3x4: 0,
            index_format: 57,
            vertex_format: TITLE_QUANT24_VFMT,
            index_count: 9,
            vertex_count: 4,
            index_buffer: 0x1000,
            vertex_buffer: 0x2000,
            vertex_stride: 12,
        };
        assert_eq!(host::resolve_geometry_token(&quant), (None, None));
    }

    /// `VICTORY_VK_RT_TRANSFORM` (on by default): a descriptor's
    /// `Transform3x4` is given to the builder where the card reads it (16-byte
    /// aligned, resolved: its 48 bytes asked for, so the recording names
    /// them); one that cannot be had leaves the geometry inactive, not
    /// untransformed. A geometry with one has no content token (the matrix
    /// may change with the same vertices).
    #[cfg(all(windows, feature = "vk"))]
    #[test]
    fn a_transform3x4_is_read_where_it_is_or_leaves_the_geometry_inactive() {
        if std::env::var_os("VICTORY_VK_RT_TRANSFORM").is_some_and(|v| v == "0") {
            eprintln!("VICTORY_VK_RT_TRANSFORM=0: skipped");
            return;
        }
        let tri = |tx, icount| OwnedGeometry::Triangles {
            flags: 1,
            transform3x4: tx,
            index_format: 57,
            vertex_format: 6,
            index_count: icount,
            vertex_count: 3,
            index_buffer: 0x2000,
            vertex_buffer: 0x3000,
            vertex_stride: 12,
        };
        let mut asked = Vec::new();
        let g = host::resolve_geometry(&tri(0x4010, 3), |a, n| {
            asked.push((a, n));
            Some(a + 0x1_0000_0000)
        })
        .expect("resolved");
        assert_eq!(g.transform, Some(0x1_0000_4010));
        assert!(asked.contains(&(0x4010, 48)), "{asked:?}");
        let g = host::resolve_geometry(&tri(0, 3), |a, _| Some(a)).unwrap();
        assert_eq!(g.transform, None, "no matrix named");
        // Unaligned, or not resolved, and no copy to be had (no decoder here).
        assert!(host::resolve_geometry(&tri(0x4008, 3), |a, _| Some(a)).is_none());
        assert!(
            host::resolve_geometry(&tri(0x4010, 3), |a, _| (a != 0x4010).then_some(a)).is_none()
        );
        // No indices (known content 0) but float vertices read as they are:
        // no token either way; the matrix keeps it so.
        assert_eq!(host::resolve_geometry_token(&tri(0x4010, 0)).1, None);
    }

    /// The staged copy's source: 48 readable bytes, every value finite and
    /// at most 1e10 in magnitude.
    #[cfg(all(windows, feature = "vk"))]
    #[test]
    fn a_transform3x4_copy_needs_finite_readable_values() {
        let mut m: Box<[f32; 13]> = Box::new([
            1.0, 0.0, 0.0, 2.0, 0.0, 1.0, 0.0, -3.0, 0.0, 0.0, 1.0, 1e10, 0.0,
        ]);
        // (unaligned too: one float in)
        let at = |m: &[f32; 13], k: usize| m.as_ptr() as u64 + 4 * k as u64;
        let mut want = [0f32; 12];
        want.copy_from_slice(&m[..12]);
        assert_eq!(decode::read_transform3x4(at(&m, 0)), Some(want));
        assert!(decode::read_transform3x4(at(&m, 1)).is_some());
        m[5] = f32::NAN;
        assert_eq!(decode::read_transform3x4(at(&m, 0)), None);
        m[5] = f32::INFINITY;
        assert_eq!(decode::read_transform3x4(at(&m, 0)), None);
        m[5] = 2e10;
        assert_eq!(decode::read_transform3x4(at(&m, 0)), None);
        assert_eq!(decode::read_transform3x4(0), None, "null");
    }
}
