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
//! # What is not done yet (this step)
//! - Console geometry that needs the title's own decoders (`IndexFormat` 53,
//!   the meshlet-compressed index buffer; `VertexFormat` 16, the 24-24-16
//!   quantised positions) and procedural (AABB) geometry keep their place in
//!   the BLAS as an inactive geometry (`GeometryIndex` stays the title's).
//! - A per-geometry `Transform3x4` is ignored; in-place refits are full
//!   rebuilds; a TLAS names the BLASes known when it is *recorded*.
//! - The lifted traversal loops' root TLAS slots (`SLOT_TLAS_BASE..=_MAX`)
//!   are bound to the empty structure: this tree's translator does not emit
//!   `ray_queries.tlas_srvs` yet, which is what names the console TLAS of a
//!   slot.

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

/// `VICTORY_VK_HW_RT=1` (off by default) with the Vulkan backend selected:
/// the title's structure builder is ours and the structures are built on the
/// card's RT cores. Read once.
pub fn requested() -> bool {
    #[cfg(feature = "vk")]
    {
        use std::sync::OnceLock;
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            crate::backend::selected() == crate::backend::Backend::Vk
                && std::env::var_os("VICTORY_VK_HW_RT").is_some_and(|v| v == "1")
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
#[derive(Clone, Debug, PartialEq, Eq)]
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

/// One build request (a BLAS, a TLAS or a rehydrated BLAS).
// `source_va`, `is_rehydrate` and `flags` are read once in-place refits and
// the build flags are honoured (every build is a full one for now).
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
    if out
        .iter()
        .any(|g| matches!(g, OwnedGeometry::Aabbs { .. }))
    {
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
pub fn prebuild_info(inputs: *const XboxBuildInputs, _stream_desc: *const u8, out: *mut XboxPrebuildInfo) {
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
fn record_op(list: This, op: VkRtOp) {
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
    if let Some(m) = host::manager() {
        m.forget_slot(heap_slot);
    }
    let _ = heap_slot;
}

/// Mirrors a descriptor range copy `[from, from + count) -> [to, to + count)`
/// in the TLAS slot-refresh table so future GPU-timeline `refresh_slots`
/// updates reach copied slots too.
pub fn copy_slots(to: u32, from: u32, count: u32) {
    #[cfg(all(windows, feature = "vk"))]
    if let Some(m) = host::manager() {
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
    if let Some(m) = host::manager() {
        m.title_memory_freed(start, len);
    }
    let _ = start;
}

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
mod host {
    use std::collections::{BTreeMap, HashMap};
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::{Arc, Mutex, OnceLock, RwLock};

    use ash::vk;
    use victory_mem::{GpuEpoch, Range};
    use victory_vk::addr::AddrTable;
    use victory_vk::backend::Backend;
    use victory_vk::list::Recorder;
    use victory_vk::rt::remap::{RemapPass, RemapTable};
    use victory_vk::rt::{self, Accel, BuildScratch, Geometry};
    use victory_vk::submit::QueueKind;

    use super::*;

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
        /// BLAS buffer (runs 1567/1569 `CS_RaytracingResolve` UAF).
        _refs: Vec<Arc<Owned>>,
        b: &'static Backend,
    }

    impl Owned {
        fn new(b: &'static Backend, accel: Accel) -> Arc<Owned> {
            Self::with_refs(b, accel, Vec::new())
        }

        fn with_refs(b: &'static Backend, accel: Accel, refs: Vec<Arc<Owned>>) -> Arc<Owned> {
            Arc::new(Owned {
                accel: Some(accel),
                _refs: refs,
                b,
            })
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
    }

    /// What one recording keeps for its builds: their scratch and the
    /// structures they write or name, until the list has run its last
    /// execution (it goes with the `Executable`).
    pub(crate) struct RtKeep {
        b: &'static Backend,
        scratch: Mutex<Option<BuildScratch>>,
        held: Mutex<Vec<Arc<Owned>>>,
        /// `(mapped_u64_ptr, u64_word_len)` of host-visible remap tables inside
        /// `self.scratch` to scan for GPU-stamped bit-63 BLAS liveness hits
        /// once the command buffer finishes (in `Drop`, before `scratch` is
        /// reset/returned).
        liveness_tables: Mutex<Vec<(usize, usize)>>,
    }

    impl RtKeep {
        pub(crate) fn new(b: &'static Backend) -> RtKeep {
            let scratch = manager()
                .map(|m| m.take_scratch())
                .unwrap_or_else(|| BuildScratch::new(&b.dev));
            RtKeep {
                b,
                scratch: Mutex::new(Some(scratch)),
                held: Mutex::new(Vec::new()),
                liveness_tables: Mutex::new(Vec::new()),
            }
        }
    }

    impl Drop for RtKeep {
        fn drop(&mut self) {
            let tables = std::mem::take(
                self.liveness_tables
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
                // (or never saw it). Harvest GPU-stamped BLAS liveness while
                // the scratch mapping is still intact, then return to pool.
                if let Some(m) = manager() {
                    if !tables.is_empty() {
                        m.harvest_liveness(&tables);
                    }
                    m.return_scratch(s);
                } else {
                    s.destroy(&self.b.dev);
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
        /// size so large spike allocations are freed instead of pinned).
        scratch_pool: Mutex<Vec<BuildScratch>>,
        /// Frame index of the last periodic VRAM summary log.
        last_log_frame: AtomicU64,
        /// Frame index of the last TLAS liveness harvest (only evict idle
        /// BLASes once harvests are actively running).
        last_harvest_frame: AtomicU64,
        /// Frame index of the last idle-BLAS LRU sweep.
        last_sweep_frame: AtomicU64,
        /// Total BLASes evicted by TLAS liveness LRU.
        lru_evicted: AtomicU64,
    }

    /// The manager, made at first use; `None` when hardware RT is not
    /// requested, the backend or the card cannot, or it could not be made
    /// (a few tries: the card's queue may be busy at the first).
    pub(super) fn manager() -> Option<&'static VkRtManager> {
        static MGR: OnceLock<VkRtManager> = OnceLock::new();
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
                tracing::info!("vk RT: structure builder on the card's RT cores (VICTORY_VK_HW_RT=1)");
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
    fn remap_table(entries: &[(u64, u64)]) -> Option<RemapTable> {
        std::panic::catch_unwind(|| RemapTable::build(entries)).ok()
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
                std::mem::forget(tlas);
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
                last_log_frame: AtomicU64::new(0),
                last_harvest_frame: AtomicU64::new(0),
                last_sweep_frame: AtomicU64::new(0),
                lru_evicted: AtomicU64::new(0),
            })
        }

        /// Inserts `accel` at `dest_va`, deferring any previous structure at
        /// the exact same console address. (We intentionally do NOT evict
        /// neighbouring VAs using host `accel.size()`, because console RDNA2
        /// BVHs can be packed tighter than host Vulkan BVHs.)
        fn insert_entry(&self, dest_va: u64, kind: AsKind, accel: Arc<Owned>) {
            let now = crate::frame::current();
            let old = self
                .as_map
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .insert(
                    dest_va,
                    Entry {
                        kind,
                        accel,
                        last_used: AtomicU64::new(now),
                    },
                );
            self.defer_old(old);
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
                for va in hits {
                    if let Some(e) = map.get(&va) {
                        e.last_used.store(now, Ordering::Relaxed);
                    }
                }
                self.last_harvest_frame.store(now, Ordering::Relaxed);
            }
        }

        /// Periodically evicts BLASes that have not been referenced by any
        /// TLAS for `BLAS_IDLE_FRAMES` frames (immune to sub-allocator offsets
        /// and RDNA2-vs-Vulkan BVH size differences).
        fn maybe_evict_idle(&self) {
            const SWEEP_INTERVAL: u64 = 120;
            const BLAS_IDLE_FRAMES: u64 = 600;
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
            let stale: Vec<u64> = {
                let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
                map.iter()
                    .filter(|(_, e)| {
                        e.kind == AsKind::Blas
                            && now.saturating_sub(e.last_used.load(Ordering::Relaxed))
                                >= BLAS_IDLE_FRAMES
                    })
                    .map(|(&va, _)| va)
                    .collect()
            };
            if stale.is_empty() {
                return;
            }
            let gone: Vec<Entry> = {
                let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
                stale
                    .into_iter()
                    .filter_map(|va| {
                        // Re-check under write lock in case a concurrent build
                        // or harvest refreshed this entry.
                        let still_stale = map.get(&va).is_some_and(|e| {
                            e.kind == AsKind::Blas
                                && now.saturating_sub(e.last_used.load(Ordering::Relaxed))
                                    >= BLAS_IDLE_FRAMES
                        });
                        if still_stale { map.remove(&va) } else { None }
                    })
                    .collect()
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
            let mut pool = self.scratch_pool.lock().unwrap_or_else(|e| e.into_inner());
            pool.pop().unwrap_or_else(|| BuildScratch::new(&self.b.dev))
        }

        /// Returns a completed `BuildScratch` to the pool if within count and
        /// byte caps; oversized spike scratches are freed immediately.
        fn return_scratch(&self, mut s: BuildScratch) {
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
                (bn, bb / (1024 * 1024), ub / (1024 * 1024), tn, tb / (1024 * 1024))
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
                evicted = STATS[S_EVICT].load(Ordering::Relaxed),
                lru_evicted = self.lru_evicted.load(Ordering::Relaxed),
                blas_builds = STATS[S_BLAS].load(Ordering::Relaxed),
                tlas_builds = STATS[S_TLAS].load(Ordering::Relaxed),
                "vk RT: memory"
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
        fn refresh_slots(&self, cb: vk::CommandBuffer, console_va: u64, address: vk::DeviceAddress) {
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
            let mut wrote = false;
            for s in slots {
                if self.b.heap.record_write_accel(&self.b.dev, cb, s, address).is_ok() {
                    wrote = true;
                }
            }
            if wrote {
                let mb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(
                        vk::AccessFlags2::SHADER_READ
                            | vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                            | vk::AccessFlags2::DESCRIPTOR_BUFFER_READ_EXT,
                    )];
                // SAFETY: `cb` is recording outside a render pass.
                unsafe {
                    self.b.dev.device.cmd_pipeline_barrier2(
                        cb,
                        &vk::DependencyInfo::default().memory_barriers(&mb),
                    );
                }
            }
        }

        /// Keeps a replaced/evicted acceleration structure alive for 6 frames
        /// before allowing `Owned::drop` to schedule GPU-epoch destruction.
        fn defer_old(&self, old: Option<Entry>) {
            const GRACE_FRAMES: u64 = 6;
            let now = crate::frame::current();
            let mut expired = Vec::new();
            {
                let mut g = self.grace.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(e) = old {
                    g.push_back((now, e.accel));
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

        pub(super) fn title_memory_freed(&self, start: u64, len: u64) {
            if len == 0 {
                return;
            }
            let end = start.saturating_add(len);
            // O(log N) shared read-lock fast path: most unmaps/remaps do not
            // overlap any acceleration structure.
            {
                let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
                if map.range(start..end).next().is_none() {
                    return;
                }
            }
            let gone: Vec<Entry> = {
                let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
                let keys: Vec<u64> = map.range(start..end).map(|(&k, _)| k).collect();
                keys.into_iter().filter_map(|k| map.remove(&k)).collect()
            };
            let (n, tlas) = (gone.len(), gone.iter().filter(|e| e.kind == AsKind::Tlas).count());
            for e in gone {
                self.defer_old(Some(e));
            }
            self.slots
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .evict_range(start, end);
            if n > 0 {
                STATS[S_EVICT].fetch_add(n as u64, Ordering::Relaxed);
                tracing::debug!(n, tlas, start, len, "vk RT: structures evicted (title memory freed)");
            }
        }

        // ---- prebuild ----------------------------------------------------

        /// The sizes the title is told for `inp`.
        fn prebuild(&self, inp: &XboxBuildInputs, geometries: &[OwnedGeometry], out: &mut XboxPrebuildInfo) {
            let sizes = if inp.kind == 0 {
                rt::tlas_sizes(&self.b.dev, inp.num_descs)
            } else {
                let geoms: Vec<Geometry> = shape_geometries(geometries);
                if geoms.is_empty() {
                    return;
                }
                rt::blas_sizes_static(&self.b.dev, &geoms)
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
                    let mut blas_dirty = false;
                    let mut i = 0;
                    while i < builds.len() {
                        if builds[i].is_tlas {
                            if blas_dirty {
                                rt::barrier(&self.b.dev, cb);
                                blas_dirty = false;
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
                            );
                            if built > 0 {
                                blas_dirty = true;
                            }
                        }
                    }
                    if blas_dirty {
                        rt::barrier(&self.b.dev, cb);
                    }
                }
                VkRtOp::Copy { dest, src, mode } => self.copy(cb, dest, src, mode),
            }
            done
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
                map.get(&src).map(|e| (e.kind, e.accel.clone()))
            };
            let Some((kind, accel)) = shared else { return };
            let address = accel.address();
            self.insert_entry(dest, kind, accel);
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
        ) -> usize {
            let mut ready_builds: Vec<(&OwnedBuild, Vec<Range>)> = Vec::with_capacity(builds.len());
            let mut batch_geoms: Vec<Vec<Geometry>> = Vec::with_capacity(builds.len());
            for b in builds {
                if b.dest_va == 0 || b.geometries.is_empty() {
                    SKIP_WHY[W_BLAS_EMPTY].fetch_add(1, Ordering::Relaxed);
                    count(S_SKIPPED, "a structure build was skipped");
                    continue;
                }
                let mut named = Vec::new();
                let mut inactive = 0u64;
                let mut geoms: Vec<Option<Geometry>> = b
                    .geometries
                    .iter()
                    .map(|g| {
                        let r = resolve_geometry_ext(
                            g,
                            true,
                            Some((&self.b.dev, scratch)),
                            |addr, len| {
                                let r = self.b.resolve(snap, addr, Some(len)).ok()?;
                                named.push(Range::new(addr, len));
                                Some(r.address)
                            },
                        );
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
            }
            if batch_geoms.is_empty() {
                return 0;
            }
            let accels = match rt::build_blas_static_batch(&self.b.dev, cb, scratch, &batch_geoms) {
                Ok(a) => a,
                Err(e) => {
                    SKIP_WHY[W_BLAS_ERR].fetch_add(batch_geoms.len() as u64, Ordering::Relaxed);
                    tracing::warn!(error = %e, n = batch_geoms.len(), "vk RT: a BLAS batch build failed");
                    for _ in 0..batch_geoms.len() {
                        count(S_SKIPPED, "a structure build was skipped");
                    }
                    return 0;
                }
            };
            let built = accels.len();
            let mut held = keep.held.lock().unwrap_or_else(|e| e.into_inner());
            for (accel, (b, named)) in accels.into_iter().zip(ready_builds.into_iter()) {
                let size = accel.size;
                let owned = Owned::new(self.b, accel);
                held.push(owned.clone());
                self.insert_entry(b.dest_va, AsKind::Blas, owned);
                done.named.extend(named);
                postbuild(b, size, done);
                count(S_BLAS, "BLAS builds");
            }
            built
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
            let (entries, refs): (Vec<(u64, u64)>, Vec<Arc<Owned>>) = {
                let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
                map.iter()
                    .filter(|(_, e)| e.kind == AsKind::Blas)
                    .map(|(&va, e)| ((va, e.accel.address()), e.accel.clone()))
                    .unzip()
            };
            let Some(table) = remap_table(&entries) else {
                SKIP_WHY[W_TLAS_ERR].fetch_add(1, Ordering::Relaxed);
                tracing::warn!(entries = entries.len(), "vk RT: the BLAS remap table cannot be placed");
                return false;
            };
            let dev = &self.b.dev;
            let mut liveness_table: Option<(usize, usize)> = None;
            let sample_liveness = crate::frame::current() % 8 == 0;
            let made = (|| -> Result<Accel, String> {
                let (table_va, table_at) = scratch
                    .stage(dev, table.bytes(), 16)
                    .map_err(|e| e.to_string())?;
                let (dst_va, _) = scratch.stage(dev, bytes, 16).map_err(|e| e.to_string())?;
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
                let tlas = rt::new_tlas(dev, count_in).map_err(|e| e.to_string())?;
                // Ensure the title's GPU-written instance descriptors are visible
                // to the compute remap shader before `remap_and_build_tlas`.
                let pre = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_READ)];
                // SAFETY: `cb` is recording outside a render pass.
                unsafe {
                    dev.device.cmd_pipeline_barrier2(
                        cb,
                        &vk::DependencyInfo::default().memory_barriers(&pre),
                    );
                }
                if let Err(e) = rt::remap::remap_and_build_tlas(
                    dev,
                    cb,
                    &self.remap,
                    scratch,
                    &tlas,
                    src.address,
                    dst_va,
                    table_va,
                    table.mask(),
                    count_in,
                ) {
                    rt::destroy(dev, tlas);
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
            let size = tlas.size;
            let owned = Owned::with_refs(self.b, tlas, refs);
            let address = owned.address();
            {
                let mut held = keep.held.lock().unwrap_or_else(|e| e.into_inner());
                held.push(owned.clone());
            }
            if let Some(lt) = liveness_table {
                keep.liveness_tables
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(lt);
            }
            self.insert_entry(b.dest_va, AsKind::Tlas, owned);
            self.refresh_slots(cb, b.dest_va, address);
            done.named.push(Range::new(b.instance_descs_va, bytes));
            postbuild(b, size, done);
            count(S_TLAS, "TLAS builds");
            self.maybe_evict_idle();
            self.maybe_log_memory();
            true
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
        }
    }

    /// Readable byte length starting at `addr` (up to `max_bytes`), after
    /// materializing any soft-view mappings so `VirtualQuery` sees committed
    /// title memory.
    fn readable_len(addr: u64, max_bytes: u64) -> u64 {
        #[repr(C)]
        #[derive(Default)]
        struct MemBasicInfo {
            base_address: usize,
            allocation_base: usize,
            allocation_protect: u32,
            partition_id: u16,
            _pad: u16,
            region_size: usize,
            state: u32,
            protect: u32,
            ty: u32,
            _pad2: u32,
        }
        unsafe extern "system" {
            fn VirtualQuery(
                address: *const std::ffi::c_void,
                buffer: *mut MemBasicInfo,
                length: usize,
            ) -> usize;
        }
        const MEM_COMMIT: u32 = 0x1000;
        const PAGE_NOACCESS: u32 = 0x01;
        const PAGE_GUARD: u32 = 0x100;

        if addr == 0 || max_bytes == 0 {
            return 0;
        }
        let mut total = 0u64;
        let mut cur = addr;
        while total < max_bytes {
            let mut mbi = MemBasicInfo::default();
            // SAFETY: plain VirtualQuery into stack struct.
            let got = unsafe {
                VirtualQuery(cur as *const std::ffi::c_void, &mut mbi, size_of::<MemBasicInfo>())
            };
            if got == 0 || mbi.state != MEM_COMMIT {
                break;
            }
            let prot = mbi.protect;
            if (prot & PAGE_NOACCESS) != 0 || (prot & PAGE_GUARD) != 0 {
                break;
            }
            let region_end = (mbi.base_address as u64).saturating_add(mbi.region_size as u64);
            if region_end <= cur {
                break;
            }
            let avail = (region_end - cur).min(max_bytes - total);
            total += avail;
            cur += avail;
        }
        total
    }

    fn title_readable(addr: u64, len: u64) -> bool {
        len > 0 && readable_len(addr, len) >= len
    }

    /// The bits of `1e10` as an `f32`: components farther than this (or
    /// non-finite) become NaN so Vulkan AS builds treat the triangle as
    /// inactive rather than hanging/corrupting BVH bounds.
    const FAR_BITS: u32 = 0x5015_02F9;
    const NAN_BITS: u32 = 0x7FC0_0000;

    fn sane_position(p: [f32; 3]) -> [f32; 3] {
        if p.iter().any(|c| c.to_bits() & 0x7FFF_FFFF > FAR_BITS) {
            [f32::from_bits(NAN_BITS); 3]
        } else {
            p
        }
    }

    struct MeshletLayout {
        ib: u64,
        num_meshlets: u32,
        tris: u32,
        packed_tris_off: u64,
        vertex_indices_off: u64,
        max_vi_u16s: u64,
    }

    fn meshlet_layout(ib_va: u64, icount: u32) -> Option<MeshletLayout> {
        let ib = ib_va & !3;
        let req_tris = icount / 3;
        if ib == 0 || req_tris == 0 || !title_readable(ib, 12) {
            return None;
        }
        // SAFETY: `title_readable(ib, 12)` verified.
        let (w0, w1) = unsafe {
            let p = ib as *const u32;
            (p.read_unaligned(), p.add(1).read_unaligned())
        };
        let num_meshlets = w0 & 0x1_FFFF;
        let num_packed_tris = w1;
        let tris = req_tris.min(num_packed_tris);
        if num_meshlets == 0 || tris == 0 {
            return None;
        }
        let packed_tris_off = 12u64.checked_add(u64::from(num_meshlets) * 16)?;
        let vertex_indices_off = packed_tris_off.checked_add(u64::from(num_packed_tris) * 4)?;
        if !title_readable(ib, vertex_indices_off) {
            return None;
        }
        let vi_addr = ib.checked_add(vertex_indices_off)?;
        let max_vi_u16s = readable_len(vi_addr, (0x1_FFFF + 0x7F + 1) * 2) / 2;
        if max_vi_u16s == 0 {
            return None;
        }
        Some(MeshletLayout {
            ib,
            num_meshlets,
            tris,
            packed_tris_off,
            vertex_indices_off,
            max_vi_u16s,
        })
    }

    unsafe fn meshlet_triangle(l: &MeshletLayout, packed: u32) -> Option<[u64; 3]> {
        let i0_loc = packed & 0x7F;
        let i1_loc = (packed >> 7) & 0x7F;
        let i2_loc = (packed >> 14) & 0x7F;
        let meshlet_id = (packed >> 21) & 0x7FF;
        if meshlet_id >= l.num_meshlets {
            return None;
        }
        let m_off = 12u64 + u64::from(meshlet_id) * 16;
        // SAFETY: `meshlet_id < num_meshlets` is inside `[12, packed_tris_off)`.
        let (m0, m1) = unsafe {
            let mp = (l.ib + m_off) as *const u32;
            (mp.read_unaligned(), mp.add(1).read_unaligned())
        };
        let base_vi = ((m0 << 2) & 0x1_0000) | (m1 & 0xFFFF);
        let max_loc = i0_loc.max(i1_loc).max(i2_loc);
        if u64::from(base_vi + max_loc) >= l.max_vi_u16s {
            return None;
        }
        Some([
            u64::from(base_vi + i0_loc),
            u64::from(base_vi + i1_loc),
            u64::from(base_vi + i2_loc),
        ])
    }

    /// Decodes a title meshlet-compressed index buffer (`IndexFormat == 53`)
    /// directly into `scratch` as standard `UINT16` indices.
    fn decode_meshlet_ib(
        dev: &victory_vk::device::Device,
        scratch: &mut BuildScratch,
        ib_va: u64,
        icount: u32,
        vertex_count: u32,
        flip_winding: bool,
    ) -> Option<(vk::DeviceAddress, u32)> {
        if vertex_count == 0 {
            return None;
        }
        let l = meshlet_layout(ib_va, icount)?;
        let bytes = u64::from(l.tris) * 6;
        let (dst_va, dst_ptr) = scratch.stage(dev, bytes, 16).ok()?;
        let packed_ptr = (l.ib + l.packed_tris_off) as *const u32;
        let vi_ptr = (l.ib + l.vertex_indices_off) as *const u16;
        let out = dst_ptr.cast::<u16>();
        for t in 0..l.tris as usize {
            // SAFETY: `meshlet_layout` verified all packed triangles readable.
            let packed = unsafe { packed_ptr.add(t).read_unaligned() };
            // SAFETY: `l` is verified readable; `out` has `l.tris * 3` u16s.
            let (v0, v1, v2) = if let Some(v) = unsafe { meshlet_triangle(&l, packed) } {
                let (mut a, b, mut c) = unsafe {
                    (
                        vi_ptr.add(v[0] as usize).read_unaligned(),
                        vi_ptr.add(v[1] as usize).read_unaligned(),
                        vi_ptr.add(v[2] as usize).read_unaligned(),
                    )
                };
                if flip_winding {
                    std::mem::swap(&mut a, &mut c);
                }
                if u32::from(a) < vertex_count
                    && u32::from(b) < vertex_count
                    && u32::from(c) < vertex_count
                {
                    (a, b, c)
                } else {
                    (0, 0, 0)
                }
            } else {
                (0, 0, 0)
            };
            // SAFETY: `t * 3 + 2 < l.tris * 3`, host-visible coherent scratch.
            unsafe {
                out.add(t * 3).write(v0);
                out.add(t * 3 + 1).write(v1);
                out.add(t * 3 + 2).write(v2);
            }
        }
        Some((dst_va, l.tris))
    }

    /// Decodes a title 24-24-16 quantized vertex buffer (`VertexFormat == 16`,
    /// 8 bytes/vertex with 32-byte header at `vb_va - 0x20`) directly into
    /// `scratch` as `R32G32B32_SFLOAT` (`stride = 12`).
    fn decode_quant24_vb(
        dev: &victory_vk::device::Device,
        scratch: &mut BuildScratch,
        vb_va: u64,
        vcount: u32,
        stride: u64,
    ) -> Option<vk::DeviceAddress> {
        let actual_stride = (stride & 0x7FFF).max(8);
        if vb_va < 0x20 || vcount == 0 || !title_readable(vb_va - 0x20, 0x20) {
            return None;
        }
        let vbytes = u64::from(vcount.saturating_sub(1))
            .checked_mul(actual_stride)?
            .checked_add(8)?;
        if !title_readable(vb_va, vbytes) {
            return None;
        }
        // SAFETY: `title_readable(vb_va - 0x20, 0x20)` verified.
        let (bias, swizzle, scale) = unsafe {
            let h = (vb_va - 0x20) as *const u32;
            (
                [
                    f32::from_bits(h.read_unaligned()),
                    f32::from_bits(h.add(1).read_unaligned()),
                    f32::from_bits(h.add(2).read_unaligned()),
                ],
                h.add(3).read_unaligned(),
                [
                    f32::from_bits(h.add(4).read_unaligned()),
                    f32::from_bits(h.add(5).read_unaligned()),
                    f32::from_bits(h.add(6).read_unaligned()),
                ],
            )
        };
        if !bias.iter().all(|f| f.is_finite()) || !scale.iter().all(|f| f.is_finite()) {
            return None;
        }
        let bytes = u64::from(vcount) * 12;
        let (dst_va, dst_ptr) = scratch.stage(dev, bytes, 16).ok()?;
        let out = dst_ptr.cast::<f32>();
        for i in 0..vcount as usize {
            // SAFETY: `title_readable(vb_va, vbytes)` verified.
            let (w0, w1) = unsafe {
                let p = (vb_va + (i as u64) * actual_stride) as *const u32;
                (p.read_unaligned(), p.add(1).read_unaligned())
            };
            let q0 = w0 >> 8;
            let q1 = ((w1 & 0xFFFF) << 8) | (w0 & 0xFF);
            let q2 = w1 >> 16;
            let a = scale[0].mul_add(q0 as f32, bias[0]);
            let b = scale[1].mul_add(q1 as f32, bias[1]);
            let c = scale[2].mul_add(q2 as f32, bias[2]);
            let pos = sane_position(match swizzle {
                0 => [c, b, a],
                1 => [b, c, a],
                _ => [a, b, c],
            });
            // SAFETY: `i * 3 + 2 < vcount * 3`, host-visible coherent scratch.
            unsafe {
                out.add(i * 3).write(pos[0]);
                out.add(i * 3 + 1).write(pos[1]);
                out.add(i * 3 + 2).write(pos[2]);
            }
        }
        Some(dst_va)
    }

    /// The BLAS geometry of a console one, with `resolve(title address,
    /// bytes)` giving the card address of a buffer; `None`: the geometry
    /// cannot be given (an unsupported format, an empty or unresolved buffer,
    /// procedural primitives) and stays inactive.
    pub(super) fn resolve_geometry(
        g: &OwnedGeometry,
        resolve: impl FnMut(u64, u64) -> Option<vk::DeviceAddress>,
    ) -> Option<Geometry> {
        resolve_geometry_ext(g, false, None, resolve)
    }

    fn resolve_geometry_ext(
        g: &OwnedGeometry,
        record_why: bool,
        mut decode: Option<(&victory_vk::device::Device, &mut BuildScratch)>,
        mut resolve: impl FnMut(u64, u64) -> Option<vk::DeviceAddress>,
    ) -> Option<Geometry> {
        let note = |idx: usize| {
            if record_why {
                SKIP_WHY[idx].fetch_add(1, Ordering::Relaxed);
            }
        };
        let OwnedGeometry::Triangles {
            flags,
            index_format,
            vertex_format: console_vfmt,
            index_count,
            vertex_count,
            index_buffer,
            vertex_buffer,
            vertex_stride,
            ..
        } = *g
        else {
            note(W_GEOM_AABB);
            return None;
        };
        if vertex_count == 0 || vertex_buffer == 0 {
            note(W_GEOM_RESOLVE);
            return None;
        }
        // Bit 15 of vertex_stride is the title's winding-flip flag for meshlet IBs.
        let flip_winding = (vertex_stride & 0x8000) != 0;
        let (vertices, stride, vk_vfmt) = if console_vfmt == TITLE_QUANT24_VFMT {
            let Some((dev, scratch)) = decode.as_mut() else {
                note(W_GEOM_VFMT16);
                return None;
            };
            let Some(addr) = decode_quant24_vb(dev, scratch, vertex_buffer, vertex_count, vertex_stride)
            else {
                note(W_GEOM_VFMT16);
                return None;
            };
            (addr, 12u64, vk::Format::R32G32B32_SFLOAT)
        } else {
            let Some(vf) = super::vertex_format(console_vfmt) else {
                note(W_GEOM_VFMT_OTHER);
                return None;
            };
            let stride = (vertex_stride & 0x7FFF).max(vf.bytes);
            if stride % vf.align != 0 || vertex_buffer % vf.align != 0 {
                note(W_GEOM_RESOLVE);
                return None;
            }
            let vertex_len = u64::from(vertex_count - 1) * stride + vf.bytes;
            let Some(addr) = resolve(vertex_buffer, vertex_len) else {
                note(W_GEOM_RESOLVE);
                return None;
            };
            (addr, stride, vf.format)
        };
        let (indices, triangles) = if index_count > 0 {
            if index_format == TITLE_MESHLET_IFMT {
                let Some((dev, scratch)) = decode.as_mut() else {
                    note(W_GEOM_IFMT53);
                    return None;
                };
                let Some((at, tris)) = decode_meshlet_ib(
                    dev,
                    scratch,
                    index_buffer,
                    index_count,
                    vertex_count,
                    flip_winding,
                ) else {
                    note(W_GEOM_IFMT53);
                    return None;
                };
                (Some((at, vk::IndexType::UINT16)), tris)
            } else {
                let Some((ty, index_bytes)) = super::index_type(index_format) else {
                    note(W_GEOM_IFMT_OTHER);
                    return None;
                };
                let n = u64::from(index_count / 3) * 3;
                if index_buffer == 0 || index_buffer % index_bytes != 0 || n == 0 {
                    note(W_GEOM_RESOLVE);
                    return None;
                }
                let Some(at) = resolve(index_buffer, n * index_bytes) else {
                    note(W_GEOM_RESOLVE);
                    return None;
                };
                (Some((at, ty)), index_count / 3)
            }
        } else {
            (None, vertex_count / 3)
        };
        if triangles == 0 {
            note(W_GEOM_RESOLVE);
            return None;
        }
        Some(Geometry {
            vertices,
            vertex_stride: stride,
            vertex_format: vk_vfmt,
            max_vertex: vertex_count - 1,
            indices,
            triangles,
            opaque: flags & 1 != 0,
        })
    }

    /// The shapes of `geometries` (counts and formats, addresses 0), for the
    /// prebuild sizes; an inactive geometry is the same as at the build.
    fn shape_geometries(geometries: &[OwnedGeometry]) -> Vec<Geometry> {
        let shaped: Vec<Option<Geometry>> = geometries
            .iter()
            .map(|g| {
                let OwnedGeometry::Triangles {
                    flags,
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
    pub(super) fn prebuild(inp: &XboxBuildInputs, geometries: &[OwnedGeometry], out: &mut XboxPrebuildInfo) {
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
        let keep = keep.get_or_insert_with(|| Arc::new(RtKeep::new(b)));
        let Some(done) = rec.external(|cb| m.execute_op(snap, cb, keep, op)) else {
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
    }
}

#[cfg(all(windows, feature = "vk"))]
pub(crate) use host::record;

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(index_type(TITLE_MESHLET_IFMT), None, "meshlet ib is the title's");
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
        assert_eq!(g.vertex_stride, 16, "the stride's high bit is not the stride");
        assert_eq!(g.vertex_format, Format::R32G32B32_SFLOAT);
        assert_eq!(g.indices, Some((0x1_0000_2000, IndexType::UINT16)));
        assert_eq!(g.vertices, 0x1_0000_3000);
        assert!(g.opaque);
        // 9 u16 indices, then (4 - 1) * 16 + 12 vertex bytes.
        assert_eq!(asked, [(0x2000, 18), (0x3000, 60)]);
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
}
