//! One build request as the title's descriptors gave it, decoded, and the
//! formats the host's builder takes for the title's.

use super::*;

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
pub(super) fn title_span(dest_va: u64) -> u64 {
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
pub(super) unsafe fn read_geometries(inputs: &XboxBuildInputs) -> Vec<OwnedGeometry> {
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
pub(super) fn decode_geometry(g: &XboxGeometryDesc) -> OwnedGeometry {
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
