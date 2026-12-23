//! The title's geometries for the builder: addresses resolved, compressed
//! positions and indices decoded, transforms placed.

use super::*;

/// A geometry of no triangles that keeps its place (`GeometryIndex`).
pub(super) fn inactive_geometry(spare: vk::DeviceAddress) -> Geometry {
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
pub(in crate::vkrt) fn resolve_geometry(
    g: &OwnedGeometry,
    resolve: impl FnMut(u64, u64) -> Option<vk::DeviceAddress>,
) -> Option<Geometry> {
    resolve_geometry_ext(g, false, None, resolve).0
}

/// [`resolve_geometry_ext`] without a decoder, every address resolving
/// to itself (tests).
#[cfg(test)]
pub(in crate::vkrt) fn resolve_geometry_token(
    g: &OwnedGeometry,
) -> (Option<Geometry>, Option<u128>) {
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
pub(super) fn resolve_geometry_ext(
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
        let Some((addr, content)) = d.quant24_vb(vertex_buffer, vertex_count, vertex_stride) else {
            note(W_GEOM_VFMT16);
            return (None, None);
        };
        (addr, 12u64, vk::Format::R32G32B32_SFLOAT, content)
    } else {
        let Some(vf) = super::super::vertex_format(console_vfmt) else {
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
            let Some((ty, index_bytes)) = super::super::index_type(index_format) else {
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
pub(super) fn shape_geometries(geometries: &[OwnedGeometry]) -> Vec<Geometry> {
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
                let vf = super::super::vertex_format(console_vfmt)?;
                ((vertex_stride & 0x7FFF).max(vf.bytes), vf.format)
            };
            let (indices, triangles) = if index_count > 0 {
                let ty = if index_format == TITLE_MESHLET_IFMT {
                    vk::IndexType::UINT16
                } else {
                    super::super::index_type(index_format)?.0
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
