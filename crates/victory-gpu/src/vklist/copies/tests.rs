use std::ffi::c_void;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use super::*;
use crate::fence::FENCE_IIDS;
use crate::list::{ALLOCATOR_IIDS, LIST_IIDS};
use crate::object::{HRESULT, Iid, S_OK, slot};
use crate::queue::for_tests::{queue, signal_fence};

const MIB: usize = 1 << 20;

// --- pure helpers ----------------------------------------------------------------------

fn extent(width: u32, height: u32, depth: u32) -> vk::Extent3D {
    vk::Extent3D {
        width,
        height,
        depth,
    }
}

// P6, vk-lead 12-02: a D3D12 subresource index is mip + layer * mips + plane * mips * layers;
// the plane picks the aspect (colour has one, depth with stencil has depth then stencil).
#[test]
fn vk_cpu_subresource_indexes_split_into_mip_layer_plane() {
    // Three mips, two layers: 0..2 are layer 0, 3..5 layer 1, 6..11 the second plane.
    let at = |i| split_subresource(i, 3, 2).unwrap();
    assert_eq!(
        at(0),
        Sub {
            mip: 0,
            level: 0,
            layer: 0,
            plane: 0
        }
    );
    assert_eq!(
        at(4),
        Sub {
            mip: 1,
            level: 1,
            layer: 1,
            plane: 0
        }
    );
    assert_eq!(
        at(8),
        Sub {
            mip: 2,
            level: 2,
            layer: 0,
            plane: 1
        }
    );
    assert_eq!(
        at(11),
        Sub {
            mip: 2,
            level: 2,
            layer: 1,
            plane: 1
        }
    );
    assert_eq!(split_subresource(0, 0, 2), None);
    assert_eq!(split_subresource(0, 2, 0), None);
    use vk::ImageAspectFlags as A;
    let both = A::DEPTH | A::STENCIL;
    assert_eq!(plane_aspect(A::COLOR, 0), Some(A::COLOR));
    assert_eq!(plane_aspect(A::COLOR, 1), None);
    assert_eq!(plane_aspect(A::DEPTH, 0), Some(A::DEPTH));
    assert_eq!(plane_aspect(both, 0), Some(A::DEPTH));
    assert_eq!(plane_aspect(both, 1), Some(A::STENCIL));
    assert_eq!(plane_aspect(both, 2), None);
    assert_eq!(aspects_of(vk::Format::R8G8B8A8_UNORM), A::COLOR);
    assert_eq!(aspects_of(vk::Format::D32_SFLOAT), A::DEPTH);
    assert_eq!(aspects_of(vk::Format::D24_UNORM_S8_UINT), both);
    assert_eq!(mip_extent(extent(64, 16, 1), 2), extent(16, 4, 1));
    assert_eq!(mip_extent(extent(64, 16, 1), 9), extent(1, 1, 1));
    assert_eq!(mip_extent(extent(8, 8, 8), 1), extent(4, 4, 4));
}

// P6, vk-lead 12-02: a texture copy's extent is the source box (none: the whole mip) cut to
// what both images have from their corners; nothing left is no copy.
// vk-lead 12-03 (run 1120): R32G32B32A32 <-> BC (16 bytes a texel, 16 a block) is a block
// r1z2 (run 1154): a D32S8 depth plane into a D32 image (an R32_TYPELESS depth buffer
// since r1w) goes through a buffer, 4 bytes a texel; so do D16 planes and stencil planes
// between formats. Planes stored otherwise (24-bit into 32-bit float depth), colour,
// and one format on both sides (a plain image copy) do not.
#[test]
fn vk_cpu_a_depth_plane_between_depth_formats_goes_through_a_buffer() {
    use vk::Format as F;
    use vk::ImageAspectFlags as A;
    assert_eq!(
        depth_trip_bytes(F::D32_SFLOAT_S8_UINT, F::D32_SFLOAT, A::DEPTH),
        Some(4)
    );
    assert_eq!(
        depth_trip_bytes(F::D32_SFLOAT, F::D32_SFLOAT_S8_UINT, A::DEPTH),
        Some(4)
    );
    assert_eq!(
        depth_trip_bytes(F::D16_UNORM_S8_UINT, F::D16_UNORM, A::DEPTH),
        Some(2)
    );
    assert_eq!(
        depth_trip_bytes(F::D24_UNORM_S8_UINT, F::D32_SFLOAT_S8_UINT, A::STENCIL),
        Some(1)
    );
    assert_eq!(
        depth_trip_bytes(F::D24_UNORM_S8_UINT, F::D32_SFLOAT, A::DEPTH),
        None
    );
    assert_eq!(
        depth_trip_bytes(F::D32_SFLOAT, F::D32_SFLOAT, A::DEPTH),
        None
    );
    assert_eq!(
        depth_trip_bytes(F::D32_SFLOAT_S8_UINT, F::R32_SFLOAT, A::DEPTH),
        None
    );
    assert_eq!(depth_trip_bytes(F::R32_SFLOAT, F::R32_UINT, A::COLOR), None);
}

/// AMD blocker 2: a D24S8 (DXGI 44-47) made as D32S8 is judged as the
/// D24S8 it is, so its copies are the ones a D24S8 image gets on a card
/// with D24S8: with another of its kind as one format; its depth never
/// into a real D32 or D32S8 (24-bit unorm against float); its stencil
/// through a buffer as before.
#[test]
fn vk_cpu_an_emulated_d24s8_copies_as_a_d24s8() {
    use vk::Format as F;
    use vk::ImageAspectFlags as A;
    let emu = copy_format(45, F::D32_SFLOAT_S8_UINT);
    assert_eq!(emu, F::D24_UNORM_S8_UINT);
    assert_eq!(
        copy_format(20, F::D32_SFLOAT_S8_UINT),
        F::D32_SFLOAT_S8_UINT
    );
    assert_eq!(copy_format(45, F::D24_UNORM_S8_UINT), F::D24_UNORM_S8_UINT);
    assert!(copy_compatible(
        45,
        emu,
        copy_format(44, F::D32_SFLOAT_S8_UINT)
    ));
    assert!(!copy_compatible(45, emu, F::D32_SFLOAT_S8_UINT));
    assert!(!copy_compatible(20, F::D32_SFLOAT_S8_UINT, emu));
    assert_eq!(depth_trip_bytes(emu, F::D32_SFLOAT_S8_UINT, A::DEPTH), None);
    assert_eq!(depth_trip_bytes(emu, F::D32_SFLOAT, A::DEPTH), None);
    assert_eq!(depth_trip_bytes(F::D32_SFLOAT, emu, A::DEPTH), None);
    assert_eq!(
        depth_trip_bytes(emu, F::D32_SFLOAT_S8_UINT, A::STENCIL),
        Some(1)
    );
}

// copy, nothing else is (same block, depth, other sizes); its extent is in source texels,
// cut in blocks to both images, a partial source edge block to its texels; a corner off the
// block grid is refused.
#[test]
fn vk_cpu_bc_block_copies_are_found_and_cut_in_blocks() {
    let e = |w, h| vk::Extent3D {
        width: w,
        height: h,
        depth: 1,
    };
    assert_eq!(
        block_copy(3, 77),
        Some(((1, 1), (4, 4))),
        "R32G32B32A32_UINT to BC3"
    );
    assert_eq!(block_copy(77, 3), Some(((4, 4), (1, 1))));
    assert_eq!(block_copy(28, 77), None, "4 bytes against 16");
    assert_eq!(
        block_copy(77, 74),
        None,
        "BC3 to BC2: one view family or none, not this"
    );
    assert_eq!(block_copy(3, 2), None, "both uncompressed");
    // 2x2 texels into an 8x8 BC image: 2x2 blocks, extent 2x2 source texels.
    assert_eq!(
        block_copy_extent(None, e(2, 2), (1, 1), [0, 0, 0], e(8, 8), (4, 4)),
        Ok(([0, 0, 0], e(2, 2)))
    );
    // Into a 4x4 at (4, 0): one block of room across.
    assert_eq!(
        block_copy_extent(None, e(2, 2), (1, 1), [4, 0, 0], e(8, 4), (4, 4)),
        Ok(([0, 0, 0], e(1, 1)))
    );
    // A 2x2 mip of BC (one partial block) into 1x1 texels: one block, 2x2 source texels.
    assert_eq!(
        block_copy_extent(None, e(2, 2), (4, 4), [0, 0, 0], e(1, 1), (1, 1)),
        Ok(([0, 0, 0], e(2, 2)))
    );
    // A texel into a 2x2 BC mip (its one partial block).
    assert_eq!(
        block_copy_extent(
            Some([1, 1, 0, 2, 2, 1]),
            e(2, 2),
            (1, 1),
            [0, 0, 0],
            e(2, 2),
            (4, 4)
        ),
        Ok(([1, 1, 0], e(1, 1)))
    );
    assert_eq!(
        block_copy_extent(None, e(2, 2), (1, 1), [2, 0, 0], e(8, 8), (4, 4)),
        Err(Why::Alignment),
        "a destination corner inside a block"
    );
    assert_eq!(
        block_copy_extent(None, e(2, 2), (1, 1), [8, 0, 0], e(8, 8), (4, 4)),
        Err(Why::Empty)
    );
}

#[test]
fn vk_cpu_copy_extents_are_cut_to_both_images() {
    let (src, dst) = (extent(16, 16, 1), extent(8, 8, 1));
    assert_eq!(
        copy_extent(None, src, [0; 3], dst),
        Some(([0, 0, 0], extent(8, 8, 1))),
        "a larger source is cut to the destination"
    );
    assert_eq!(
        copy_extent(Some([4, 4, 0, 12, 10, 1]), src, [2, 1, 0], dst),
        Some(([4, 4, 0], extent(6, 6, 1))),
        "the box (8 x 6) is cut to what the destination has from (2, 1)"
    );
    assert_eq!(
        copy_extent(Some([10, 0, 0, 40, 4, 1]), src, [0; 3], extent(64, 64, 1)),
        Some(([10, 0, 0], extent(6, 4, 1))),
        "a box past the source is cut to it"
    );
    assert_eq!(copy_extent(None, src, [8, 0, 0], dst), None, "no room");
    assert_eq!(
        copy_extent(Some([5, 0, 0, 5, 4, 1]), src, [0; 3], dst),
        None
    );
    assert_eq!(
        copy_extent(Some([6, 0, 0, 2, 4, 1]), src, [0; 3], dst),
        None,
        "an inverted box"
    );
    let a = ([0, 0, 0], extent(4, 4, 1));
    assert!(boxes_overlap(a, ([3, 3, 0], extent(4, 4, 1))));
    assert!(!boxes_overlap(a, ([4, 0, 0], extent(4, 4, 1))));
    assert!(!boxes_overlap(a, ([0, 0, 1], extent(4, 4, 1))));
}

// P6, vk-lead 12-02: a footprint in a buffer is planned as Vulkan takes it: the row pitch as a
// row length in texels, the footprint's height as the image height, the box's corner as a
// byte shift, and the bytes touched (rows pitched but the last).
#[test]
fn vk_cpu_footprints_plan_rows_boxes_and_spans() {
    let rgba = layout_of(28).unwrap();
    assert_eq!(
        rgba,
        Layout {
            block: (1, 1),
            block_bytes: 4
        }
    );
    let fp = Fp {
        offset: 0,
        format: 28,
        width: 16,
        height: 16,
        depth: 1,
        row_pitch: 256,
    };
    let subject = |e: vk::Extent3D| Subject {
        extent: e,
        aspect: vk::ImageAspectFlags::COLOR,
        mip: 1,
        layer: 3,
    };
    let whole = plan_footprint(
        Dir::ToImage,
        &fp,
        rgba,
        &subject(extent(16, 16, 1)),
        [0; 3],
        None,
    )
    .unwrap();
    assert_eq!(whole.region.buffer_row_length, 64);
    assert_eq!(whole.region.buffer_image_height, 16);
    assert_eq!(whole.region.image_extent, extent(16, 16, 1));
    assert_eq!(
        (
            whole.region.image_subresource.mip_level,
            whole.region.image_subresource.base_array_layer
        ),
        (1, 3)
    );
    assert_eq!((whole.shift, whole.span), (0, 15 * 256 + 64));
    // The footprint's own bytes, as the D3D12 path counts them.
    assert_eq!(
        Some(whole.span),
        victory_decode::texture::placed_bytes(28, 16, 16, 1, 256)
    );
    // An upload of a box of the footprint to (2, 3): the corner is a byte shift.
    let boxed = plan_footprint(
        Dir::ToImage,
        &fp,
        rgba,
        &subject(extent(16, 16, 1)),
        [2, 3, 0],
        Some([4, 4, 0, 12, 10, 1]),
    )
    .unwrap();
    assert_eq!(boxed.shift, 4 * 256 + 4 * 4);
    assert_eq!(boxed.region.image_extent, extent(8, 6, 1));
    assert_eq!(
        (boxed.region.image_offset.x, boxed.region.image_offset.y),
        (2, 3)
    );
    assert_eq!(boxed.span, 5 * 256 + 8 * 4);
    // A read back of a box of the image: the footprint (8 x 6) is the destination.
    let small = Fp {
        width: 8,
        height: 6,
        ..fp
    };
    let back = plan_footprint(
        Dir::ToBuffer,
        &small,
        rgba,
        &subject(extent(16, 16, 1)),
        [0; 3],
        Some([4, 4, 0, 12, 10, 1]),
    )
    .unwrap();
    assert_eq!(back.shift, 0);
    assert_eq!(back.region.image_extent, extent(8, 6, 1));
    assert_eq!(
        (back.region.image_offset.x, back.region.image_offset.y),
        (4, 4)
    );
    // A read back with no box takes the footprint's size from the image: cut to it.
    let cut = plan_footprint(
        Dir::ToBuffer,
        &small,
        rgba,
        &subject(extent(16, 16, 1)),
        [0; 3],
        None,
    )
    .unwrap();
    assert_eq!(cut.region.image_extent, extent(8, 6, 1));
    // Slices of a 3-D footprint: the front of the box is a slice shift.
    let slices = Fp {
        width: 4,
        height: 4,
        depth: 3,
        ..fp
    };
    let deep = plan_footprint(
        Dir::ToImage,
        &slices,
        rgba,
        &subject(extent(4, 4, 3)),
        [0; 3],
        Some([0, 0, 1, 4, 4, 3]),
    )
    .unwrap();
    assert_eq!(deep.shift, 4 * 256);
    assert_eq!(deep.span, 4 * 256 + 3 * 256 + 16, "two slices");
    // Block-compressed (BC7: 4 x 4 texels, 16 bytes): a 5 x 5 mip from an 8 x 8 footprint.
    let bc7 = layout_of(98).unwrap();
    assert_eq!((bc7.block, bc7.block_bytes), ((4, 4), 16));
    let bc = Fp {
        offset: 0,
        format: 98,
        width: 8,
        height: 8,
        depth: 1,
        row_pitch: 256,
    };
    let five = plan_footprint(
        Dir::ToImage,
        &bc,
        bc7,
        &subject(extent(5, 5, 1)),
        [0; 3],
        None,
    )
    .unwrap();
    assert_eq!(five.region.image_extent, extent(5, 5, 1));
    assert_eq!(five.region.buffer_row_length, 64);
    assert_eq!(five.span, 256 + 2 * 16, "two block rows of two blocks");
    assert_eq!(
        plan_footprint(
            Dir::ToImage,
            &bc,
            bc7,
            &subject(extent(8, 8, 1)),
            [0; 3],
            Some([2, 0, 0, 8, 8, 1])
        )
        .unwrap_err(),
        Why::Alignment,
        "a box that is not whole blocks"
    );
    // What it refuses.
    assert_eq!(
        plan_footprint(
            Dir::ToImage,
            &Fp {
                row_pitch: 250,
                ..fp
            },
            rgba,
            &subject(extent(16, 16, 1)),
            [0; 3],
            None
        )
        .unwrap_err(),
        Why::Alignment,
        "a pitch that is not whole texels"
    );
    assert_eq!(
        plan_footprint(
            Dir::ToImage,
            &Fp {
                row_pitch: 32,
                ..fp
            },
            rgba,
            &subject(extent(16, 16, 1)),
            [0; 3],
            None
        )
        .unwrap_err(),
        Why::Bounds,
        "rows shorter than the copy"
    );
    assert_eq!(
        plan_footprint(
            Dir::ToImage,
            &fp,
            rgba,
            &subject(extent(16, 16, 1)),
            [0; 3],
            Some([3, 0, 0, 3, 4, 1])
        )
        .unwrap_err(),
        Why::Empty
    );
    assert!(offset_ok(512, 4));
    assert!(!offset_ok(514, 2));
    assert!(!offset_ok(4, 16 + 8));
}

// P6, vk-lead 12-02: the title's barriers become the recorder's: a transition keeps its
// states, aliasing and unordered access are the barriers of their kind; the first half of a
// split barrier and a type this build does not know record nothing. An enhanced group is one
// global barrier of every stage and access.
#[test]
fn vk_cpu_title_barriers_become_console_barriers() {
    let transition = |flags: u32| TitleBarrier {
        kind: 0,
        flags,
        first: 0x1000,
        second: 0xffff_ffff | (0x400u64 << 32),
        last: 0x800,
    };
    assert_eq!(
        console_barrier(transition(0).decode()),
        Some(ConsoleBarrier::Transition {
            image: None,
            buffer: None,
            subresource: 0xffff_ffff,
            before: 0x400,
            after: 0x800
        })
    );
    assert_eq!(
        console_barrier(transition(1).decode()),
        None,
        "a split barrier's first half"
    );
    assert!(console_barrier(transition(2).decode()).is_some());
    let kind = |kind: u32| TitleBarrier {
        kind,
        flags: 0,
        first: 0x1000,
        second: 0,
        last: 0,
    };
    assert_eq!(
        console_barrier(kind(1).decode()),
        Some(ConsoleBarrier::Aliasing {
            before: None,
            after: None
        })
    );
    assert_eq!(console_barrier(kind(2).decode()), Some(UAV));
    assert_eq!(console_barrier(kind(9).decode()), None);
    // A transition that writes before reads after is a memory dependency; a group is one of
    // every stage and access.
    let (ss, sa, ds, da) = victory_vk::sync::Tracker::dependency(&[COARSE]).unwrap();
    assert_eq!(ss, vk::PipelineStageFlags2::ALL_COMMANDS);
    assert_eq!(ds, vk::PipelineStageFlags2::ALL_COMMANDS);
    assert!(sa.contains(vk::AccessFlags2::MEMORY_WRITE));
    assert!(da.contains(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE));
    let raw =
        victory_vk::sync::Tracker::dependency(&[console_barrier(transition(0).decode()).unwrap()]);
    assert!(raw.is_some_and(|d| d.1.contains(vk::AccessFlags2::TRANSFER_WRITE)));
}

// P6, vk-lead 12-02: a clear's rectangles are cut to the view and the empty ones dropped; the
// caller treats "had rectangles, none left" as nothing to clear (none given: all).
#[test]
fn vk_cpu_clear_rectangles_are_cut_to_the_view() {
    let rect = |left, top, right, bottom| RECT {
        left,
        top,
        right,
        bottom,
    };
    let view = vk::Extent2D {
        width: 64,
        height: 32,
    };
    let cut = clamp_rects(
        &[
            rect(8, 8, 24, 16),
            rect(-10, -10, 4, 4),
            rect(60, 30, 100, 100),
            rect(70, 0, 80, 10),
            rect(5, 5, 5, 20),
            rect(20, 20, 10, 30),
        ],
        view,
    );
    let got: Vec<(i32, i32, u32, u32)> = cut
        .iter()
        .map(|r| (r.offset.x, r.offset.y, r.extent.width, r.extent.height))
        .collect();
    assert_eq!(got, [(8, 8, 16, 8), (0, 0, 4, 4), (60, 30, 4, 2)]);
    assert!(clamp_rects(&[], view).is_empty());
}

// P6, vk-lead 12-02: CopyResource of two textures is a region per mip level with all the
// layers both have, each cut to the smaller mip extent.
#[test]
fn vk_cpu_whole_resource_copies_have_a_region_per_mip() {
    let regions = whole_regions(
        extent(16, 16, 1),
        extent(16, 8, 1),
        3,
        2,
        vk::ImageAspectFlags::COLOR,
        (0, 0),
    );
    let got: Vec<(u32, u32, u32, u32)> = regions
        .iter()
        .map(|r| {
            (
                r.src_subresource.mip_level,
                r.src_subresource.layer_count,
                r.extent.width,
                r.extent.height,
            )
        })
        .collect();
    assert_eq!(got, [(0, 2, 16, 8), (1, 2, 8, 4), (2, 2, 4, 2)]);
    assert!(regions.iter().all(|r| {
        let (d, s) = (r.dst_subresource, r.src_subresource);
        (
            d.aspect_mask,
            d.mip_level,
            d.base_array_layer,
            d.layer_count,
        ) == (
            s.aspect_mask,
            s.mip_level,
            s.base_array_layer,
            s.layer_count,
        )
    }));
}

// P6, vk-lead 12-02: a copy goes through between formats of one view family (the same texel
// size: UNORM and sRGB, or the console's 32-bit casts) and is refused (`copy_format`) between
// any others.
#[test]
fn vk_cpu_copy_formats_go_through_within_a_view_family() {
    use vk::Format as F;
    assert!(copy_compatible(28, F::R8G8B8A8_UNORM, F::R8G8B8A8_UNORM));
    assert!(copy_compatible(28, F::R8G8B8A8_UNORM, F::R8G8B8A8_SRGB));
    assert!(copy_compatible(41, F::R32_SFLOAT, F::R32_UINT));
    assert!(!copy_compatible(28, F::R8G8B8A8_UNORM, F::B8G8R8A8_UNORM));
    assert!(!copy_compatible(28, F::R8G8B8A8_UNORM, F::R16G16_UNORM));
    assert!(!copy_compatible(40, F::D32_SFLOAT, F::R32_SFLOAT));
}

// --- under vk, on the card ---------------------------------------------------------------

/// The card tests that share one vk child. The barrier test has a child of its own (it also
/// turns synchronization validation on).
const PLAIN: [&str; 6] = [
    "vklist::copies::tests::gpu_vk_buffer_copies_over_class_a_match_their_bytes",
    "vklist::copies::tests::gpu_vk_footprints_round_trip_through_two_mips_and_two_layers",
    "vklist::copies::tests::gpu_vk_clear_render_target_colours_only_its_rects",
    "vklist::copies::tests::gpu_vk_clear_depth_stencil_clears_each_plane_and_its_rects",
    "vklist::copies::tests::gpu_vk_resolve_of_a_four_sample_target_gives_its_colours",
    "vklist::copies::tests::gpu_vk_bc_blocks_go_from_an_uncompressed_texture_and_back",
];
const SYNC: &str = "vklist::copies::tests::gpu_vk_barriers_of_each_kind_then_write_after_read";

/// Runs the test in a child with the vk backend (latched once per process). `true` in the
/// child, where the test does its work. Run through `gpu-test.sh`.
fn in_vk(name: &str) -> bool {
    if crate::backend::on() {
        return true;
    }
    crate::test_child::run_in_child(
        "vkcopies",
        &PLAIN,
        &[("VICTORY_BACKEND", "vk"), ("VICTORY_VK_VVL", "1")],
        &format!("{name}: the backend is chosen once per process"),
    );
    false
}

/// As [`in_vk`], with synchronization validation on (a child of its own).
fn in_vk_sync(name: &str) -> bool {
    if crate::backend::on() && std::env::var("VICTORY_VK_VVL_SYNC").is_ok_and(|v| v == "1") {
        return true;
    }
    crate::test_child::run_in_child(
        "vkcopies-sync",
        &[SYNC],
        &[
            ("VICTORY_BACKEND", "vk"),
            ("VICTORY_VK_VVL", "1"),
            ("VICTORY_VK_VVL_SYNC", "1"),
        ],
        &format!("{name}: the backend is chosen once per process"),
    );
    false
}

fn backend() -> &'static Backend {
    crate::vk_arenas::register();
    crate::backend::vk().expect("the vk backend is made in the child")
}

fn vvl_clean() {
    let (errors, _warnings, first) = victory_vk::device::take_messages();
    assert_eq!(errors, 0, "validation errors: {first:?}");
}

/// 32 MiB of write-watched title memory, a class A reservation the card imports when it
/// first names an address in it. Never freed.
fn title() -> usize {
    static AT: OnceLock<usize> = OnceLock::new();
    *AT.get_or_init(|| {
        backend();
        let mem = victory_vk::platform::host_alloc(32 * MIB, true).expect("title memory");
        assert!(mem.write_watch, "the title's memory is write-watched");
        let (at, len) = (mem.ptr as usize, mem.len);
        crate::vk_arenas::on_reserved(at, len, 0x2004, 0x3000);
        crate::vk_arenas::on_committed(at, len);
        at
    })
}

/// The title writes `words` at `at`.
fn put_words(at: usize, words: &[u32]) {
    for (i, w) in words.iter().enumerate() {
        // SAFETY: inside the title memory of `title`, 4-aligned, nothing else uses it.
        unsafe { ((at + i * 4) as *mut u32).write_volatile(*w) };
    }
}

/// `n` words at `at`.
fn get_words(at: usize, n: usize) -> Vec<u32> {
    (0..n)
        // SAFETY: as `put_words`.
        .map(|i| unsafe { ((at + i * 4) as *const u32).read_volatile() })
        .collect()
}

fn release(o: This) -> u32 {
    slot::<extern "system" fn(This) -> u32>(o, 0x10)(o)
}

fn dev() -> This {
    crate::device::device()
}

/// Whether `done` became true within `limit` (polled).
fn within(limit: Duration, mut done: impl FnMut() -> bool) -> bool {
    let start = Instant::now();
    loop {
        if done() {
            return true;
        }
        if start.elapsed() >= limit {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn allocator() -> This {
    let mut a: This = std::ptr::null();
    let create =
        slot::<extern "system" fn(This, u32, *const Iid, *mut This) -> HRESULT>(dev(), 0x48);
    assert_eq!(create(dev(), 0, &ALLOCATOR_IIDS[0], &mut a), S_OK);
    a
}

fn new_list(allocator: This) -> This {
    let mut l: This = std::ptr::null();
    let create = slot::<
        extern "system" fn(This, u32, u32, This, This, *const Iid, *mut This) -> HRESULT,
    >(dev(), 0x60);
    assert_eq!(
        create(
            dev(),
            0,
            0,
            allocator,
            std::ptr::null(),
            &LIST_IIDS[0],
            &mut l
        ),
        S_OK
    );
    l
}

fn close(l: This) {
    assert_eq!(
        slot::<extern "system" fn(This) -> HRESULT>(l, 0x48)(l),
        S_OK
    );
}

fn fence() -> This {
    let mut f: This = std::ptr::null();
    assert_eq!(
        crate::fence::create(std::ptr::null(), 0, 0, &FENCE_IIDS[0], &mut f),
        S_OK
    );
    assert!(crate::fence::vk_of(f).is_some(), "a vk fence");
    f
}

fn completed(f: This) -> u64 {
    slot::<extern "system" fn(This) -> u64>(f, 0x40)(f)
}

/// Executes `lists` on a new graphics queue and waits (10 s) for a title fence the queue
/// signals behind them.
fn run(lists: &[This]) {
    let (q, f) = (queue(0), fence());
    crate::queue::for_tests::execute_lists(q, lists);
    assert_eq!(signal_fence(q, f, 1), S_OK);
    assert!(
        within(Duration::from_secs(10), || completed(f) == 1),
        "the lists ran and the fence reached 1"
    );
    assert_eq!(release(f), 0);
    assert_eq!(release(q), 0);
}

/// A buffer resource over title memory at `address` (device 0x428).
fn buffer_at(address: usize, bytes: u64) -> This {
    let mut desc = [0u32; 14];
    desc[0] = 1;
    desc[4] = bytes as u32;
    desc[5] = (bytes >> 32) as u32;
    desc[6] = 1;
    desc[7] = 1 | 1 << 16;
    desc[9] = 1;
    desc[11] = 1; // row-major
    type At = extern "system" fn(
        This,
        u64,
        *const [u32; 14],
        u32,
        *const c_void,
        *const Iid,
        *mut This,
    ) -> HRESULT;
    let mut out: This = std::ptr::null();
    assert_eq!(
        slot::<At>(dev(), 0x428)(
            dev(),
            address as u64,
            &desc,
            u32::MAX,
            std::ptr::null(),
            &crate::resource::PAGEABLE_IIDS[0],
            &mut out
        ),
        S_OK
    );
    out
}

/// A committed 2-D texture.
#[derive(Clone, Copy)]
struct Tex {
    format: u32,
    width: u32,
    height: u32,
    layers: u32,
    mips: u32,
    samples: u32,
    /// D3D12 resource flags: 1 render target, 2 depth stencil.
    flags: u32,
}

fn texture(t: Tex) -> This {
    texture_laid(t, 0)
}

/// [`texture`] in title layout `layout` (0: the library's pick, 1: linear).
fn texture_laid(t: Tex, layout: u32) -> This {
    let heap: [u32; 5] = [1, 0, 0, 0, 0];
    let mut desc = [0u32; 14];
    desc[0] = 3;
    desc[4] = t.width;
    desc[6] = t.height;
    desc[7] = t.layers | t.mips << 16;
    desc[8] = t.format;
    desc[9] = t.samples;
    desc[11] = layout;
    desc[12] = t.flags;
    let mut out: This = std::ptr::null();
    let create = slot::<
        extern "system" fn(
            This,
            *const [u32; 5],
            u32,
            *const [u32; 14],
            u32,
            *const u8,
            *const Iid,
            *mut This,
        ) -> HRESULT,
    >(dev(), 0xd8);
    assert_eq!(
        create(
            dev(),
            &heap,
            0,
            &desc,
            0,
            std::ptr::null(),
            &crate::resource::PAGEABLE_IIDS[0],
            &mut out
        ),
        S_OK
    );
    out
}

/// A render target view (device 0xa0) or a depth view (0xa8) at a descriptor slot of ours.
fn view(slot_at: u32, resource: This, memory: &mut Vec<u8>) -> u64 {
    memory.resize(256, 0);
    let handle = memory.as_mut_ptr() as u64;
    slot::<extern "system" fn(This, This, *const [u32; 6], u64)>(dev(), slot_at as usize)(
        dev(),
        resource,
        std::ptr::null(),
        handle,
    );
    handle
}

/// The title's placed footprint or subresource index in a copy location.
#[repr(C)]
#[derive(Clone, Copy)]
struct Loc {
    resource: This,
    kind: u32,
    /// The footprint's offset, or the subresource index.
    offset: u64,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
}

fn sub(resource: This, index: u32) -> Loc {
    Loc {
        resource,
        kind: 0,
        offset: u64::from(index),
        format: 0,
        width: 0,
        height: 0,
        depth: 0,
        row_pitch: 0,
    }
}

fn placed(buffer: This, offset: u64, format: u32, w: u32, h: u32, pitch: u32) -> Loc {
    Loc {
        resource: buffer,
        kind: 1,
        offset,
        format,
        width: w,
        height: h,
        depth: 1,
        row_pitch: pitch,
    }
}

fn copy_texture(l: This, dst: &Loc, src: &Loc, source_box: Option<[u32; 6]>) {
    slot::<extern "system" fn(This, *const Loc, u32, u32, u32, *const Loc, *const [u32; 6])>(
        l, 0x80,
    )(
        l,
        dst,
        0,
        0,
        0,
        src,
        source_box
            .as_ref()
            .map_or(std::ptr::null(), std::ptr::from_ref),
    );
}

fn copy_buffer(l: This, dst: This, dst_offset: u64, src: This, src_offset: u64, len: u64) {
    slot::<extern "system" fn(This, This, u64, This, u64, u64)>(l, 0x78)(
        l, dst, dst_offset, src, src_offset, len,
    );
}

/// A resource barrier as titles pass it.
#[repr(C)]
#[derive(Clone, Copy)]
struct B {
    kind: u32,
    flags: u32,
    first: This,
    second: u64,
    last: u64,
}

fn transition(resource: This, before: u32, after: u32) -> B {
    B {
        kind: 0,
        flags: 0,
        first: resource,
        second: 0xffff_ffff | u64::from(before) << 32,
        last: u64::from(after),
    }
}

fn barriers(l: This, list: &[B]) {
    slot::<extern "system" fn(This, u32, *const B) -> u32>(l, 0xd0)(
        l,
        list.len() as u32,
        list.as_ptr(),
    );
}

fn clear_rtv(l: This, handle: u64, color: [f32; 4], rects: &[[i32; 4]]) {
    slot::<extern "system" fn(This, u64, *const [f32; 4], u32, *const [i32; 4])>(l, 0x1a0)(
        l,
        handle,
        &color,
        rects.len() as u32,
        rects.as_ptr(),
    );
}

fn clear_dsv(l: This, handle: u64, flags: u32, depth: f32, stencil: u8, rects: &[[i32; 4]]) {
    slot::<extern "system" fn(This, u64, u32, f32, u8, u32, *const [i32; 4])>(l, 0x198)(
        l,
        handle,
        flags,
        depth,
        stencil,
        rects.len() as u32,
        rects.as_ptr(),
    );
}

/// States the barriers name.
const COPY_DEST: u32 = 0x400;
const COPY_SOURCE: u32 = 0x800;
const RENDER_TARGET: u32 = 0x4;
const DEPTH_WRITE: u32 = 0x10;
const RESOLVE_SOURCE: u32 = 0x2000;
const RESOLVE_DEST: u32 = 0x1000;

/// One subresource of a texture, read back by a direct copy once the card is idle (the
/// images rest in GENERAL): `bytes` per texel of `aspect`.
#[derive(Clone, Copy)]
struct Read {
    aspect: vk::ImageAspectFlags,
    mip: u32,
    layer: u32,
    width: u32,
    height: u32,
    bytes: u32,
}

fn read_texture(b: &Backend, resource: This, r: Read) -> Vec<u8> {
    let vt = crate::vk_tex::global()
        .lookup(&TexKey::Resource(resource as usize))
        .expect("the resource has its vk texture");
    let image = vt.texture().image;
    let dev = &b.dev;
    let len = u64::from(r.width) * u64::from(r.height) * u64::from(r.bytes);
    let back = dev
        .buffer(
            len,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .expect("a readback buffer");
    dev.once(|cb| {
        let region = [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: r.aspect,
                mip_level: r.mip,
                base_array_layer: r.layer,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: r.width,
                height: r.height,
                depth: 1,
            })];
        // SAFETY: both live until the wait inside `once`; the image has TRANSFER_SRC.
        unsafe {
            dev.device.cmd_copy_image_to_buffer(
                cb,
                image,
                vk::ImageLayout::GENERAL,
                back.buffer,
                &region,
            )
        };
        dev.host_read_barrier(cb);
    })
    .expect("the copy runs (10 s limit)");
    let out: Vec<u8> = back.words().iter().flat_map(|w| w.to_le_bytes()).collect();
    dev.free(&back);
    out
}

fn colour(r: u32, g: u32, b: u32) -> [u8; 4] {
    [r as u8, g as u8, b as u8, 255]
}

fn texel(image: &[u8], width: usize, x: usize, y: usize) -> [u8; 4] {
    let at = (y * width + x) * 4;
    [image[at], image[at + 1], image[at + 2], image[at + 3]]
}

const COLOR: Read = Read {
    aspect: vk::ImageAspectFlags::COLOR,
    mip: 0,
    layer: 0,
    width: 64,
    height: 64,
    bytes: 4,
};

// P6, vk-lead 12-02: buffer to buffer over class A memory, through the list's vtable:
// CopyBufferRegion, CopyMemoryToMemoryX and CopyResource (two buffers of other sizes: as
// many bytes as both have). The bytes match, the bytes around them are untouched, VVL clean.
#[test]
fn gpu_vk_buffer_copies_over_class_a_match_their_bytes() {
    if !in_vk("gpu_vk_buffer_copies_over_class_a_match_their_bytes") {
        return;
    }
    backend();
    let base = title();
    let pattern: Vec<u32> = (0..0x400u32)
        .map(|i| i.wrapping_mul(0x9e37_79b1) ^ 0x1234_5678)
        .collect();
    let (src_at, dst_at) = (base, base + 0x2_0000);
    put_words(src_at, &pattern);
    let (src, dst) = (buffer_at(src_at, 0x1_0000), buffer_at(dst_at, 0x1_0000));
    // CopyResource: a 4 KiB source into an 8 KiB destination.
    let (small_at, big_at) = (base + 0x4_0000, base + 0x5_0000);
    put_words(small_at, &pattern);
    let (small, big) = (buffer_at(small_at, 0x1000), buffer_at(big_at, 0x2000));
    // Mirror fix (12-19): an overlapping copy within one buffer is a memmove.
    put_words(dst_at + 0x3080, &pattern[..0x40]);
    let before = counts();
    let moves = COUNTS[K::OverlapMoves as usize].load(Relaxed);
    let same = COUNTS[K::OverlapSame as usize].load(Relaxed);
    let a = allocator();
    let l = new_list(a);
    copy_buffer(l, dst, 0x100, src, 0x40, 0x800);
    slot::<extern "system" fn(This, u64, u64, u64, u32)>(l, 0x1e0)(
        l,
        (dst_at + 0x1000) as u64,
        (src_at + 0x80) as u64,
        0x200,
        0,
    );
    slot::<extern "system" fn(This, This, This)>(l, 0x88)(l, big, small);
    // Copies that do nothing: past the buffer, and one range onto itself.
    copy_buffer(l, dst, 0xff00, src, 0, 0x400);
    copy_buffer(l, dst, 0x4000, dst, 0x4000, 0x100);
    // Overlapping ranges of one buffer: 0x100 bytes from +0x3080 down to +0x3000.
    copy_buffer(l, dst, 0x3000, dst, 0x3080, 0x100);
    close(l);
    run(&[l]);
    let words = |at: usize, n: usize| get_words(at, n);
    assert_eq!(
        words(dst_at + 0x100, 0x200),
        pattern[0x10..0x210],
        "CopyBufferRegion"
    );
    assert_eq!(
        words(dst_at + 0x1000, 0x80),
        pattern[0x20..0xa0],
        "CopyMemoryToMemoryX"
    );
    assert_eq!(words(big_at, 0x400), pattern, "CopyResource");
    assert!(
        words(big_at + 0x1000, 0x400).iter().all(|&w| w == 0),
        "past the smaller buffer: untouched"
    );
    assert!(
        words(dst_at, 0x40).iter().all(|&w| w == 0),
        "before the range"
    );
    assert!(
        words(dst_at + 0x900, 0x1c0).iter().all(|&w| w == 0),
        "between the ranges"
    );
    assert_eq!(
        words(dst_at + 0x3000, 0x40),
        pattern[..0x40],
        "the overlapping copy moved its source"
    );
    assert_eq!(
        words(dst_at + 0x3100, 0x20),
        pattern[0x20..0x40],
        "the source's tail past the destination: untouched"
    );
    let after = counts();
    assert_eq!(after.buffer_copies - before.buffer_copies, 4);
    assert_eq!(
        after.skipped[Why::Bounds as usize] - before.skipped[Why::Bounds as usize],
        1,
        "the copy past its buffer"
    );
    assert_eq!(
        after.skipped[Why::Overlap as usize] - before.skipped[Why::Overlap as usize],
        0,
        "no overlapping copy skipped"
    );
    assert_eq!(
        COUNTS[K::OverlapMoves as usize].load(Relaxed) - moves,
        1,
        "the overlapping copy, through the trip buffer"
    );
    assert_eq!(
        COUNTS[K::OverlapSame as usize].load(Relaxed) - same,
        1,
        "the range onto itself"
    );
    for o in [l, a, src, dst, small, big] {
        assert_eq!(release(o), 0);
    }
    vvl_clean();
}

// P6, vk-lead 12-02: a footprint in a title buffer goes into two subresources of a texture
// of two mips and two layers (mip 0 of layer 0, and mip 1 of layer 1: index 3) and comes
// back out through CopyTextureRegion into other title buffers, whole and as a box. The
// bytes match, the pitch gaps are untouched; read straight off the image the data sits in
// the right (mip, layer) and the others are zero. VVL clean.
#[test]
fn gpu_vk_footprints_round_trip_through_two_mips_and_two_layers() {
    if !in_vk("gpu_vk_footprints_round_trip_through_two_mips_and_two_layers") {
        return;
    }
    let b = backend();
    let base = title();
    let (up_at, rb_at) = (base + 0x8_0000, base + 0x9_0000);
    let word = |tag: u32, y: u32, x: u32| tag << 24 | y << 8 | x;
    for y in 0..16 {
        let row: Vec<u32> = (0..16).map(|x| word(0xa0, y, x)).collect();
        put_words(up_at + y as usize * 256, &row);
    }
    for y in 0..8 {
        let row: Vec<u32> = (0..8).map(|x| word(0xb0, y, x)).collect();
        put_words(up_at + 0x1000 + y as usize * 256, &row);
    }
    let (up, rb) = (buffer_at(up_at, 0x1_0000), buffer_at(rb_at, 0x1_0000));
    let tex = texture(Tex {
        format: 28,
        width: 16,
        height: 16,
        layers: 2,
        mips: 2,
        samples: 1,
        flags: 0,
    });
    let before = counts();
    let a = allocator();
    let l = new_list(a);
    copy_texture(l, &sub(tex, 0), &placed(up, 0, 28, 16, 16, 256), None);
    copy_texture(l, &sub(tex, 3), &placed(up, 0x1000, 28, 8, 8, 256), None);
    barriers(l, &[transition(tex, COPY_DEST, COPY_SOURCE)]);
    copy_texture(l, &placed(rb, 0, 28, 16, 16, 256), &sub(tex, 0), None);
    copy_texture(l, &placed(rb, 0x1000, 28, 8, 8, 256), &sub(tex, 3), None);
    copy_texture(
        l,
        &placed(rb, 0x2000, 28, 8, 6, 256),
        &sub(tex, 0),
        Some([4, 4, 0, 12, 10, 1]),
    );
    close(l);
    run(&[l]);
    for y in 0..16 {
        let row = get_words(rb_at + y * 256, 20);
        let want: Vec<u32> = (0..16).map(|x| word(0xa0, y as u32, x)).collect();
        assert_eq!(row[..16], want[..], "row {y} of mip 0, layer 0");
        assert_eq!(row[16..], [0; 4], "the pitch gap of row {y} is untouched");
    }
    for y in 0..8 {
        let row = get_words(rb_at + 0x1000 + y * 256, 8);
        let want: Vec<u32> = (0..8).map(|x| word(0xb0, y as u32, x)).collect();
        assert_eq!(row, want, "row {y} of mip 1, layer 1");
    }
    for y in 0..6 {
        let row = get_words(rb_at + 0x2000 + y * 256, 8);
        let want: Vec<u32> = (0..8).map(|x| word(0xa0, y as u32 + 4, x + 4)).collect();
        assert_eq!(row, want, "row {y} of the box (4, 4)");
    }
    // Where the data sits in the image: the footprints went to the (mip, layer) their
    // indexes name, nowhere else.
    let at = |mip, layer, size: u32| {
        read_texture(
            b,
            tex,
            Read {
                mip,
                layer,
                width: size,
                height: size,
                ..COLOR
            },
        )
    };
    let (m0l0, m1l1) = (at(0, 0, 16), at(1, 1, 8));
    for (y, x) in [(0u32, 0u32), (5, 9), (15, 15)] {
        let at = (y as usize * 16 + x as usize) * 4;
        assert_eq!(
            m0l0[at..at + 4],
            word(0xa0, y, x).to_le_bytes(),
            "mip 0, layer 0"
        );
    }
    for (y, x) in [(0u32, 0u32), (3, 6), (7, 7)] {
        let at = (y as usize * 8 + x as usize) * 4;
        assert_eq!(
            m1l1[at..at + 4],
            word(0xb0, y, x).to_le_bytes(),
            "mip 1, layer 1"
        );
    }
    assert!(
        at(0, 1, 16).iter().all(|&v| v == 0),
        "mip 0, layer 1 is empty"
    );
    assert!(
        at(1, 0, 8).iter().all(|&v| v == 0),
        "mip 1, layer 0 is empty"
    );
    let after = counts();
    assert_eq!(after.uploads - before.uploads, 2);
    assert_eq!(after.readbacks - before.readbacks, 3);
    assert_eq!(after.skipped, before.skipped, "nothing skipped");
    for o in [l, a, up, rb, tex] {
        assert_eq!(release(o), 0);
    }
    vvl_clean();
}

// P6, vk-lead 12-02: ClearRenderTargetView of a P2b target (made on first use) colours the
// whole view with no rectangles and only the rectangles otherwise (their right and bottom
// edges are outside); a rectangle partly outside is cut to the view and one wholly outside
// clears nothing. Read back, the colours match. VVL clean.
#[test]
fn gpu_vk_clear_render_target_colours_only_its_rects() {
    if !in_vk("gpu_vk_clear_render_target_colours_only_its_rects") {
        return;
    }
    let b = backend();
    let rt = texture(Tex {
        format: 28,
        width: 64,
        height: 64,
        layers: 1,
        mips: 1,
        samples: 1,
        flags: 1,
    });
    let mut memory = Vec::new();
    let handle = view(0xa0, rt, &mut memory);
    let before = counts();
    let a = allocator();
    let l = new_list(a);
    clear_rtv(l, handle, [1.0, 0.0, 0.0, 1.0], &[]);
    barriers(l, &[transition(rt, COPY_DEST, RENDER_TARGET)]);
    clear_rtv(
        l,
        handle,
        [0.0, 1.0, 0.0, 1.0],
        &[[8, 8, 24, 16], [40, 40, 56, 60]],
    );
    barriers(l, &[transition(rt, RENDER_TARGET, RENDER_TARGET)]);
    clear_rtv(l, handle, [1.0, 1.0, 0.0, 1.0], &[[56, -4, 80, 4]]);
    clear_rtv(l, handle, [0.0, 0.0, 1.0, 1.0], &[[100, 100, 120, 120]]);
    close(l);
    run(&[l]);
    let image = read_texture(b, rt, COLOR);
    let (red, green, yellow) = (colour(255, 0, 0), colour(0, 255, 0), colour(255, 255, 0));
    let px = |x, y| texel(&image, 64, x, y);
    for (x, y) in [(8, 8), (23, 8), (8, 15), (23, 15), (40, 40), (55, 59)] {
        assert_eq!(px(x, y), green, "inside a rectangle at ({x}, {y})");
    }
    for (x, y) in [
        (7, 8),
        (24, 8),
        (8, 7),
        (8, 16),
        (23, 16),
        (39, 40),
        (56, 40),
        (40, 60),
        (60, 60),
        (0, 0),
        (63, 63),
    ] {
        assert_eq!(px(x, y), red, "outside the rectangles at ({x}, {y})");
    }
    for (x, y) in [(56, 0), (63, 0), (56, 3), (63, 3)] {
        assert_eq!(
            px(x, y),
            yellow,
            "the rectangle cut to the view at ({x}, {y})"
        );
    }
    for (x, y) in [(55, 0), (56, 4), (63, 4)] {
        assert_eq!(px(x, y), red, "outside the cut rectangle at ({x}, {y})");
    }
    let after = counts();
    assert_eq!(after.color_clears - before.color_clears, 3);
    assert_eq!(
        after.skipped[Why::Empty as usize] - before.skipped[Why::Empty as usize],
        1,
        "the rectangle outside the view"
    );
    for o in [l, a, rt] {
        assert_eq!(release(o), 0);
    }
    vvl_clean();
}

// P6, vk-lead 12-02: ClearDepthStencilView of a depth-stencil texture (D32 with stencil):
// both planes with no rectangles, then only depth in a rectangle, then only stencil in
// another. Each plane read back holds its own clear where it was made.
#[test]
fn gpu_vk_clear_depth_stencil_clears_each_plane_and_its_rects() {
    if !in_vk("gpu_vk_clear_depth_stencil_clears_each_plane_and_its_rects") {
        return;
    }
    let b = backend();
    let ds = texture(Tex {
        format: 20,
        width: 64,
        height: 64,
        layers: 1,
        mips: 1,
        samples: 1,
        flags: 2,
    });
    let mut memory = Vec::new();
    let handle = view(0xa8, ds, &mut memory);
    let before = counts();
    let a = allocator();
    let l = new_list(a);
    clear_dsv(l, handle, 3, 0.5, 7, &[]);
    barriers(l, &[transition(ds, COPY_DEST, DEPTH_WRITE)]);
    clear_dsv(l, handle, 1, 0.25, 99, &[[0, 0, 32, 64]]);
    barriers(l, &[transition(ds, COPY_DEST, DEPTH_WRITE)]);
    clear_dsv(l, handle, 2, 0.75, 9, &[[32, 0, 64, 16]]);
    close(l);
    run(&[l]);
    let depth = read_texture(
        b,
        ds,
        Read {
            aspect: vk::ImageAspectFlags::DEPTH,
            ..COLOR
        },
    );
    let stencil = read_texture(
        b,
        ds,
        Read {
            aspect: vk::ImageAspectFlags::STENCIL,
            bytes: 1,
            ..COLOR
        },
    );
    for (x, y) in [(0usize, 0usize), (31, 0), (31, 63), (0, 63), (16, 40)] {
        let at = (y * 64 + x) * 4;
        let d = f32::from_le_bytes(depth[at..at + 4].try_into().unwrap());
        assert_eq!(d, 0.25, "depth in the left half at ({x}, {y})");
    }
    for (x, y) in [(32usize, 0usize), (63, 63), (32, 63), (50, 20)] {
        let at = (y * 64 + x) * 4;
        let d = f32::from_le_bytes(depth[at..at + 4].try_into().unwrap());
        assert_eq!(d, 0.5, "depth in the right half at ({x}, {y})");
    }
    for (x, y) in [(32usize, 0usize), (63, 15), (40, 8)] {
        assert_eq!(
            stencil[y * 64 + x],
            9,
            "stencil in its rectangle at ({x}, {y})"
        );
    }
    for (x, y) in [(0usize, 0usize), (31, 0), (32, 16), (63, 16), (63, 63)] {
        assert_eq!(stencil[y * 64 + x], 7, "stencil outside it at ({x}, {y})");
    }
    let after = counts();
    assert_eq!(after.depth_clears - before.depth_clears, 3);
    assert_eq!(after.skipped, before.skipped, "nothing skipped");
    for o in [l, a, ds] {
        assert_eq!(release(o), 0);
    }
    vvl_clean();
}

// P6, vk-lead 12-02: ResolveSubresource of a 4x multisampled target (cleared red, then its
// left half green) into a single-sample target of the same size and one of half the size
// (the console clips the source to the destination). The resolved colours match; VVL clean.
#[test]
fn gpu_vk_resolve_of_a_four_sample_target_gives_its_colours() {
    if !in_vk("gpu_vk_resolve_of_a_four_sample_target_gives_its_colours") {
        return;
    }
    let b = backend();
    let target = |size, samples| {
        texture(Tex {
            format: 28,
            width: size,
            height: size,
            layers: 1,
            mips: 1,
            samples,
            flags: 1,
        })
    };
    let (ms, whole, half) = (target(64, 4), target(64, 1), target(32, 1));
    let mut memory = Vec::new();
    let handle = view(0xa0, ms, &mut memory);
    let before = counts();
    let a = allocator();
    let l = new_list(a);
    clear_rtv(l, handle, [1.0, 0.0, 0.0, 1.0], &[]);
    barriers(l, &[transition(ms, COPY_DEST, RENDER_TARGET)]);
    clear_rtv(l, handle, [0.0, 1.0, 0.0, 1.0], &[[0, 0, 32, 64]]);
    barriers(
        l,
        &[
            transition(ms, RENDER_TARGET, RESOLVE_SOURCE),
            transition(whole, 0, RESOLVE_DEST),
            transition(half, 0, RESOLVE_DEST),
        ],
    );
    let resolve = |dst, src| {
        slot::<extern "system" fn(This, This, u32, This, u32, u32)>(l, 0x98)(l, dst, 0, src, 0, 28)
    };
    resolve(whole, ms);
    resolve(half, ms);
    close(l);
    run(&[l]);
    let image = read_texture(b, whole, COLOR);
    let (red, green) = (colour(255, 0, 0), colour(0, 255, 0));
    for (x, y) in [(0, 0), (31, 63), (16, 32)] {
        assert_eq!(
            texel(&image, 64, x, y),
            green,
            "the left half at ({x}, {y})"
        );
    }
    for (x, y) in [(32, 0), (63, 63), (48, 32)] {
        assert_eq!(texel(&image, 64, x, y), red, "the right half at ({x}, {y})");
    }
    let small = read_texture(
        b,
        half,
        Read {
            width: 32,
            height: 32,
            ..COLOR
        },
    );
    for (x, y) in [(0, 0), (31, 0), (31, 31), (0, 31)] {
        assert_eq!(
            texel(&small, 32, x, y),
            green,
            "the smaller destination is the source's corner at ({x}, {y})"
        );
    }
    let after = counts();
    assert_eq!(after.resolves - before.resolves, 2);
    assert_eq!(after.skipped, before.skipped, "nothing skipped");
    for o in [l, a, ms, whole, half] {
        assert_eq!(release(o), 0);
    }
    vvl_clean();
}

// P6, vk-lead 12-02: ResourceBarrier of each kind (a transition of a texture and of buffers,
// aliasing, an unordered access barrier of nothing and of a buffer) and an enhanced barrier
// group call, then a write-after-read sequence on one buffer: B is written, read into C,
// then written again from D, each step ordered by the title's barrier. Synchronization
// validation is on in this child: it is clean, and the bytes are those of the order.
#[test]
fn gpu_vk_barriers_of_each_kind_then_write_after_read() {
    if !in_vk_sync("gpu_vk_barriers_of_each_kind_then_write_after_read") {
        return;
    }
    // The title's newer layout (ID3D12Device11), which has the enhanced barrier call (0x490).
    let version = crate::device::CHECKED_VERSION;
    let level11 = crate::object::guid(
        0x5405c344,
        0xd457,
        0x444e,
        [0xb4, 0xdd, 0x23, 0x66, 0xe4, 0x5a, 0xee, 0x39],
    );
    let mut d: This = std::ptr::null();
    assert_eq!(
        crate::device::create(std::ptr::null(), &version, &level11, &mut d),
        S_OK
    );
    let base = title();
    let from_a: Vec<u32> = (0..0x100u32).map(|i| 0xa000_0000 | i).collect();
    let from_d: Vec<u32> = (0..0x100u32).map(|i| 0xd000_0000 | i).collect();
    let [a_at, b_at, c_at, d_at] = [0usize, 0x1000, 0x2000, 0x3000].map(|o| base + 0xc_0000 + o);
    put_words(a_at, &from_a);
    put_words(d_at, &from_d);
    let [ba, bb, bc, bd] = [a_at, b_at, c_at, d_at].map(|at| buffer_at(at, 0x400));
    let tex = texture(Tex {
        format: 28,
        width: 64,
        height: 64,
        layers: 1,
        mips: 1,
        samples: 1,
        flags: 1,
    });
    let before = counts();
    let a = allocator();
    let l = new_list(a);
    copy_buffer(l, bb, 0, ba, 0, 0x400);
    barriers(
        l,
        &[
            transition(bb, COPY_DEST, COPY_SOURCE),
            transition(tex, 0, RENDER_TARGET),
            B {
                kind: 1,
                flags: 0,
                first: std::ptr::null(),
                second: tex as u64,
                last: 0,
            },
            B {
                kind: 2,
                flags: 0,
                first: std::ptr::null(),
                second: 0,
                last: 0,
            },
            B {
                kind: 2,
                flags: 0,
                first: bb,
                second: 0,
                last: 0,
            },
        ],
    );
    copy_buffer(l, bc, 0, bb, 0, 0x400);
    // Write after read: B is read by the copy above; the barrier orders the next write.
    barriers(l, &[transition(bb, COPY_SOURCE, COPY_DEST)]);
    copy_buffer(l, bb, 0, bd, 0, 0x400);
    slot::<extern "system" fn(This, u32, *const u8)>(l, 0x490)(l, 2, std::ptr::null());
    close(l);
    run(&[l]);
    assert_eq!(
        get_words(c_at, 0x100),
        from_a,
        "C holds what B held when it was read"
    );
    assert_eq!(
        get_words(b_at, 0x100),
        from_d,
        "B holds what was written after the read"
    );
    let after = counts();
    assert_eq!(after.coarse_barriers - before.coarse_barriers, 2);
    assert_eq!(
        after.buffer_barriers - before.buffer_barriers,
        2,
        "two calls named buffers"
    );
    assert_eq!(after.buffer_copies - before.buffer_copies, 3);
    assert!(after.barriers - before.barriers >= 6 + 2);
    assert_eq!(after.unknown_barriers, before.unknown_barriers);
    assert_eq!(after.skipped, before.skipped, "nothing skipped");
    for o in [l, a, ba, bb, bc, bd, tex] {
        assert_eq!(release(o), 0);
    }
    vvl_clean();
}

// WP-M18 (vk-mem, 12-02; spec victory-notes/vk/mem-M18-high-band.md): a buffer to texture
// copy whose source is memory from the title heap (the region below 2^40, a class A slab),
// the case run 1117 skipped ("no card home") when the source lay in the Rust heap. The
// block is in the window, the card names it with no miss, the slab is imported once, the
// texels match, VVL clean. Passed on the card 12-02 (0.34 s).
// vk-lead 12-03 (run 1120: 971 R32G32B32A32_UINT -> BC3 copies refused a minute): texels of
// an R32G32B32A32_UINT texture go into a BC3 texture's blocks (mip 0, mip 1 = one block, mip
// 2 = one partial block) and back out into uncompressed textures; the 16-byte words come
// back as they went, VVL clean.
#[test]
fn gpu_vk_bc_blocks_go_from_an_uncompressed_texture_and_back() {
    if !in_vk("gpu_vk_bc_blocks_go_from_an_uncompressed_texture_and_back") {
        return;
    }
    let base = title();
    let (up_at, rb_at) = (base + 0xa_0000, base + 0xb_0000);
    let word = |y: u32, x: u32, k: u32| 0xbc << 24 | y << 16 | x << 8 | k;
    for y in 0..2u32 {
        let row: Vec<u32> = (0..2u32)
            .flat_map(|x| (0..4).map(move |k| word(y, x, k)))
            .collect();
        put_words(up_at + y as usize * 256, &row);
    }
    let (up, rb) = (buffer_at(up_at, 0x1_0000), buffer_at(rb_at, 0x1_0000));
    let plain = |w, h| {
        texture(Tex {
            format: 3,
            width: w,
            height: h,
            layers: 1,
            mips: 1,
            samples: 1,
            flags: 0,
        })
    };
    let src = plain(2, 2);
    let bc = texture(Tex {
        format: 77,
        width: 8,
        height: 8,
        layers: 1,
        mips: 3,
        samples: 1,
        flags: 0,
    });
    let (back0, back1, back2) = (plain(2, 2), plain(1, 1), plain(1, 1));
    let before = counts();
    let a = allocator();
    let l = new_list(a);
    copy_texture(l, &sub(src, 0), &placed(up, 0, 3, 2, 2, 256), None);
    barriers(l, &[transition(src, COPY_DEST, COPY_SOURCE)]);
    copy_texture(l, &sub(bc, 0), &sub(src, 0), None);
    copy_texture(l, &sub(bc, 1), &sub(src, 0), Some([1, 0, 0, 2, 1, 1]));
    copy_texture(l, &sub(bc, 2), &sub(src, 0), Some([0, 1, 0, 1, 2, 1]));
    barriers(l, &[transition(bc, COPY_DEST, COPY_SOURCE)]);
    copy_texture(l, &sub(back0, 0), &sub(bc, 0), None);
    copy_texture(l, &sub(back1, 0), &sub(bc, 1), None);
    copy_texture(l, &sub(back2, 0), &sub(bc, 2), None);
    barriers(
        l,
        &[
            transition(back0, COPY_DEST, COPY_SOURCE),
            transition(back1, COPY_DEST, COPY_SOURCE),
            transition(back2, COPY_DEST, COPY_SOURCE),
        ],
    );
    copy_texture(l, &placed(rb, 0, 3, 2, 2, 256), &sub(back0, 0), None);
    copy_texture(l, &placed(rb, 0x1000, 3, 1, 1, 256), &sub(back1, 0), None);
    copy_texture(l, &placed(rb, 0x2000, 3, 1, 1, 256), &sub(back2, 0), None);
    close(l);
    run(&[l]);
    let got = counts();
    assert_eq!(got.skipped, before.skipped, "nothing refused");
    for y in 0..2u32 {
        let want: Vec<u32> = (0..2u32)
            .flat_map(|x| (0..4).map(move |k| word(y, x, k)))
            .collect();
        assert_eq!(
            get_words(rb_at + y as usize * 256, 8),
            want,
            "row {y} back from mip 0"
        );
    }
    let texel = |y, x| (0..4).map(|k| word(y, x, k)).collect::<Vec<u32>>();
    assert_eq!(get_words(rb_at + 0x1000, 4), texel(0, 1), "back from mip 1");
    assert_eq!(
        get_words(rb_at + 0x2000, 4),
        texel(1, 0),
        "back from mip 2 (partial)"
    );
    for o in [l, a, up, rb, src, bc, back0, back1, back2] {
        assert_eq!(release(o), 0);
    }
    vvl_clean();
}

#[test]
fn gpu_vk_buffer_to_texture_copy_from_heap_memory() {
    const NAME: &str = "vklist::copies::tests::gpu_vk_buffer_to_texture_copy_from_heap_memory";
    if !crate::backend::on() {
        crate::test_child::run_in_child(
            "vkcopies-heap",
            &[NAME, "--exact"],
            &[("VICTORY_BACKEND", "vk"), ("VICTORY_VK_VVL", "1")],
            &format!("{NAME}: the backend is chosen once per process"),
        );
        return;
    }
    let b = backend();
    let block = crate::vk_heap::alloc(0x1_0000, 0x1_0000, crate::vk_heap::Purpose::Buffer)
        .expect("memory from the title heap");
    assert!(
        block.at >= 1 << 37 && block.at + 0x1_0000 <= 1 << 40,
        "the block is below 2^40 and above the pool window: {:#x}",
        block.at
    );
    let up_at = block.at as usize;
    let word = |y: u32, x: u32| 0xc0 << 24 | y << 8 | x;
    for y in 0..16 {
        let row: Vec<u32> = (0..16).map(|x| word(y, x)).collect();
        put_words(up_at + y as usize * 256, &row);
    }
    let up = buffer_at(up_at, 0x1_0000);
    let tex = texture(Tex {
        format: 28,
        width: 16,
        height: 16,
        layers: 1,
        mips: 1,
        samples: 1,
        flags: 0,
    });
    let missed = b.resolver.stats().missed();
    let before = counts();
    let a = allocator();
    let l = new_list(a);
    copy_texture(l, &sub(tex, 0), &placed(up, 0, 28, 16, 16, 256), None);
    close(l);
    run(&[l]);
    let got = read_texture(
        b,
        tex,
        Read {
            width: 16,
            height: 16,
            ..COLOR
        },
    );
    for (y, x) in [(0u32, 0u32), (5, 9), (15, 15)] {
        let at = (y as usize * 16 + x as usize) * 4;
        assert_eq!(
            got[at..at + 4],
            word(y, x).to_le_bytes(),
            "texel ({x}, {y})"
        );
    }
    let after = counts();
    assert_eq!(after.uploads - before.uploads, 1);
    assert_eq!(after.skipped, before.skipped, "nothing skipped");
    assert_eq!(
        b.resolver.stats().missed(),
        missed,
        "the card named the heap's memory without a miss"
    );
    for o in [l, a, up, tex] {
        assert_eq!(release(o), 0);
    }
    assert!(crate::vk_heap::free(block.at));
    vvl_clean();
}

// ---- vk texback (`crate::vk_texback`) ------------------------------------------------
