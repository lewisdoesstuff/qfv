//! Viewports, topologies and target slices as Vulkan has them.

use super::*;

// P5, vk-lead 12-02: a D3D12 viewport is given to Vulkan with a negative height (y = top +
// height), the depth range as given; a scissor rectangle is an offset and an extent (empty
// for an empty or inverted one).
#[test]
fn vk_cpu_viewports_have_a_negative_height_and_scissors_are_rectangles() {
    let v = viewport(&D3D12_VIEWPORT {
        TopLeftX: 10.0,
        TopLeftY: 20.0,
        Width: 640.0,
        Height: 360.0,
        MinDepth: 0.25,
        MaxDepth: 0.75,
    });
    assert_eq!(
        (v.x, v.y, v.width, v.height, v.min_depth, v.max_depth),
        (10.0, 380.0, 640.0, -360.0, 0.25, 0.75)
    );
    let s = scissor(&RECT {
        left: 1,
        top: 2,
        right: 11,
        bottom: 5,
    });
    assert_eq!(
        (s.offset.x, s.offset.y, s.extent.width, s.extent.height),
        (1, 2, 10, 3)
    );
    let empty = scissor(&RECT {
        left: 9,
        top: 9,
        right: 3,
        bottom: 9,
    });
    assert_eq!((empty.extent.width, empty.extent.height), (0, 0));
}

// P5, vk-lead 12-02: the title's topologies map to Vulkan's; the console's rectangle list is
// drawn as triangles by the pipeline's rectangle stage; fans, line loops, quads, quad strips,
// patches and a topology never set are refused (skipped with a count).
#[test]
fn vk_cpu_topologies_map_and_the_unsupported_are_refused() {
    use vk::PrimitiveTopology as T;
    assert_eq!(vk_topology(1), Some(T::POINT_LIST));
    assert_eq!(vk_topology(2), Some(T::LINE_LIST));
    assert_eq!(vk_topology(3), Some(T::LINE_STRIP));
    assert_eq!(vk_topology(4), Some(T::TRIANGLE_LIST));
    assert_eq!(vk_topology(5), Some(T::TRIANGLE_STRIP));
    assert_eq!(vk_topology(12), Some(T::TRIANGLE_LIST_WITH_ADJACENCY));
    assert_eq!(vk_topology(RECTANGLES), Some(T::TRIANGLE_LIST));
    // The console's fan (6), line loop (18), quads (19), quad strip (20); a patch list; none.
    for t in [6, 18, 19, 20, 33, 0] {
        assert_eq!(vk_topology(t), None, "topology {t}");
    }
}

// P5, vk-lead 12-02: the slice of a texture a render target or depth view covers, from the
// title's description words (D3D12_RENDER_TARGET_VIEW_DESC / D3D12_DEPTH_STENCIL_VIEW_DESC).
#[test]
fn vk_cpu_target_view_slices_follow_the_d3d12_descriptions() {
    let s = |mip, first, layers, array| Slice {
        mip,
        first,
        layers,
        array,
    };
    // Render targets: 2-D (a mip), 2-D array (mip, first, size), multisampled array (first,
    // size), 3-D (mip, first slice, count), the multisampled and unknown ones (the whole).
    assert_eq!(rtv_slice(&[28, 4, 3, 0, 0, 0]), s(3, 0, 1, false));
    assert_eq!(rtv_slice(&[28, 5, 1, 2, 3, 0]), s(1, 2, 3, true));
    assert_eq!(rtv_slice(&[28, 7, 4, 2, 0, 0]), s(0, 4, 2, true));
    assert_eq!(rtv_slice(&[28, 8, 2, 5, 7, 0]), s(2, 5, 7, true));
    assert_eq!(rtv_slice(&[28, 6, 0, 0, 0, 0]), s(0, 0, 1, false));
    assert_eq!(rtv_slice(&[28, 0, 9, 9, 9, 9]), s(0, 0, 1, false));
    // Depth views have their flags before the fields.
    assert_eq!(dsv_slice(&[45, 3, 0, 2, 0, 0]), s(2, 0, 1, false));
    assert_eq!(dsv_slice(&[45, 4, 0, 1, 2, 3]), s(1, 2, 3, true));
    assert_eq!(dsv_slice(&[45, 6, 0, 3, 2, 0]), s(0, 3, 2, true));
    assert_eq!(dsv_slice(&[45, 5, 0, 7, 7, 7]), s(0, 0, 1, false));
}

// r1z4: a rectangle draw's pipeline keys apart from the same pipeline's other draws (the
// key's `rect_list` flag, the geometry stage), and rectangle draws without a pipeline are
// counted by reason.
#[test]
fn vk_cpu_rect_draws_key_apart_and_the_lost_ones_are_counted() {
    use crate::vkpipe::{Bound, WHY_RECT_NO_STAGE, WHY_RECT_TITLE_GS};
    let plain = Bound::new(&[28], 0, 1);
    assert_ne!(plain, plain.clone().with_rects(true));
    assert_eq!(plain, plain.clone().with_rects(false));
    let lost = |c: C| COUNTS[c as usize].load(Relaxed);
    let before = [C::RectLostTitleGs, C::RectLostNoStage, C::RectLostOther].map(lost);
    rect_lost(WHY_RECT_TITLE_GS);
    rect_lost(&format!(
        "{WHY_RECT_NO_STAGE}: a rectangle list without a position"
    ));
    rect_lost("a pipeline that did not come");
    rect_lost("a pipeline that did not come");
    let after = [C::RectLostTitleGs, C::RectLostNoStage, C::RectLostOther].map(lost);
    assert_eq!(
        [0, 1, 2].map(|i| after[i] - before[i]),
        [1, 1, 2],
        "title geometry shader, no stage, other"
    );
}
