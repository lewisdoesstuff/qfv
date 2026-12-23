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

#[cfg(windows)]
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
#[cfg(windows)]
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
#[cfg(windows)]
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
#[cfg(windows)]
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
#[cfg(windows)]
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
#[cfg(windows)]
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
    assert!(host::resolve_geometry(&tri(0x4010, 3), |a, _| (a != 0x4010).then_some(a)).is_none());
    // No indices (known content 0) but float vertices read as they are:
    // no token either way; the matrix keeps it so.
    assert_eq!(host::resolve_geometry_token(&tri(0x4010, 0)).1, None);
}

/// The staged copy's source: 48 readable bytes, every value finite and
/// at most 1e10 in magnitude.
#[cfg(windows)]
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
