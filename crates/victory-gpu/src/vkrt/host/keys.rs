//! What makes two builds the same: shape, descriptors and content; and how
//! many TLAS builds one batch takes.

use super::*;

/// How many TLAS builds at the head of `builds` go into one batch: the
/// consecutive ones up to (not including) the first that names a
/// destination already in the run (a race inside one build call, and the
/// later build must win its slots). At least 1 when the head is a TLAS.
pub(in crate::vkrt) fn tlas_run(builds: &[OwnedBuild]) -> usize {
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
pub(in crate::vkrt) fn shape_key(geoms: &[Geometry], updatable: bool) -> u64 {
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
pub(in crate::vkrt) fn desc_key(b: &OwnedBuild) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::hash::DefaultHasher::new();
    (b.flags & !TITLE_PERFORM_UPDATE).hash(&mut h);
    b.geometries.hash(&mut h);
    h.finish()
}

/// The content of a BLAS build from its geometries' tokens
/// (`resolve_geometry_ext`): `None` if any is unknown; never 0.
pub(in crate::vkrt) fn content_key(tokens: &[Option<u128>]) -> Option<u64> {
    let mut bytes = Vec::with_capacity(tokens.len() * 16);
    for t in tokens {
        bytes.extend_from_slice(&(*t)?.to_le_bytes());
    }
    Some(twox_hash::XxHash3_128::oneshot(&bytes) as u64 | 1)
}
