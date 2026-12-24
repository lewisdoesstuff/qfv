//! Draws on the card, rectangle lists among them.

use super::*;

// P5, vk-lead 12-02: a list made through the vtables draws into a P2b texture (a render
// target view of a committed texture, made on first use). A triangle over all of clip space
// in red, then one over the top half in green; read back by a copy, the top 32 rows are
// green and the bottom 32 red (the orientation: the title's clip y up is the image's
// row 0, by the viewport's negative height). VVL clean.
#[test]
fn gpu_vk_a_triangle_into_a_render_target_lands_in_the_right_rows() {
    if !in_vk() {
        return;
    }
    let b = backend();
    let (rt, mut rtv_memory) = (render_target(28), Vec::new());
    let handle = make_rtv(rt, Some([28, 4, 0, 0, 0, 0]), &mut rtv_memory);
    let pso = triangle_pso("rows");
    let a = allocator();
    let l = new_list(a, pso);
    let before = counts();
    set_targets(l, &handle);
    set_viewport(l, [0.0, 0.0, 64.0, 64.0, 0.0, 1.0]);
    set_scissor(l, [0, 0, 64, 64]);
    set_topology(l, 4);
    set_pipeline(l, pso);
    two_triangles(l, color(1.0, 0.0, 0.0, 1.0), color(0.0, 1.0, 0.0, 1.0));
    assert_eq!(close(l), S_OK);
    run(&[l]);
    let image = read_back(b, rt);
    let (red, green) = ([255, 0, 0, 255], [0, 255, 0, 255]);
    for x in [0, 8, 31, 32, 56, 63] {
        for y in [0, 8, 31] {
            assert_eq!(texel(&image, x, y), green, "the top half at ({x}, {y})");
        }
        for y in [32, 40, 63] {
            assert_eq!(texel(&image, x, y), red, "the bottom half at ({x}, {y})");
        }
    }
    let after = counts();
    assert_eq!(after.draws - before.draws, 2);
    assert_eq!(after.skipped, before.skipped, "nothing skipped");
    assert_eq!(after.target_failures, before.target_failures);
    for o in [l, a, pso, rt] {
        assert_eq!(release(o), 0);
    }
    vvl_clean();
}

// r1z3 (runs 1156, 1157: four draws at the scene load with pipelines of no target and no
// depth were skipped, and the title then read GPU output that was never written): a draw
// with nothing bound whose pipeline declares no target runs, in a pass with no
// attachments (VVL clean), and is counted; nothing is skipped.
#[test]
fn gpu_vk_a_draw_with_no_targets_runs_when_its_pipeline_wants_none() {
    if !in_vk() {
        return;
    }
    backend();
    let pso = triangle_pso_into("no targets", 0);
    let a = allocator();
    let l = new_list(a, pso);
    let before = counts();
    let none_before = COUNTS[C::NoAttachmentDraws as usize].load(Relaxed);
    set_viewport(l, [0.0, 0.0, 64.0, 64.0, 0.0, 1.0]);
    set_scissor(l, [0, 0, 64, 64]);
    set_topology(l, 4);
    set_pipeline(l, pso);
    two_triangles(l, color(1.0, 0.0, 0.0, 1.0), color(0.0, 1.0, 0.0, 1.0));
    assert_eq!(close(l), S_OK);
    run(&[l]);
    let after = counts();
    assert_eq!(after.draws - before.draws, 2);
    assert_eq!(after.skipped, before.skipped, "nothing skipped");
    assert_eq!(
        COUNTS[C::NoAttachmentDraws as usize].load(Relaxed) - none_before,
        2
    );
    for o in [l, a, pso] {
        assert_eq!(release(o), 0);
    }
    vvl_clean();
}

// P5, vk-lead 12-02: one PSO drawn into two sets of target formats (RGBA8 and BGRA8) asks
// the compile pool for two pipelines (P4's cache: a repeat of a set asks for none) and the
// pixels are right in both: red is [255, 0, 0, 255] in memory in the first and
// [0, 0, 255, 255] in the second.
#[test]
fn gpu_vk_one_pso_into_two_format_sets_makes_two_pipelines() {
    if !in_vk() {
        return;
    }
    let b = backend();
    let (rgba, bgra) = (render_target(28), render_target(87));
    let (mut m0, mut m1) = (Vec::new(), Vec::new());
    // One described, one not (the whole texture in its own format).
    let (h0, h1) = (
        make_rtv(rgba, Some([28, 4, 0, 0, 0, 0]), &mut m0),
        make_rtv(bgra, None, &mut m1),
    );
    let pso = triangle_pso("formats");
    let asks = || crate::pipeline::vk_of(pso).expect("a vk PSO").pool_asks();
    assert_eq!(asks(), 0, "no pipeline before a draw");
    let a = allocator();
    let l = new_list(a, pso);
    set_viewport(l, [0.0, 0.0, 64.0, 64.0, 0.0, 1.0]);
    set_scissor(l, [0, 0, 64, 64]);
    set_topology(l, 4);
    set_pipeline(l, pso);
    let (red, blue) = (color(1.0, 0.0, 0.0, 1.0), color(0.0, 0.0, 1.0, 1.0));
    set_targets(l, &h0);
    two_triangles(l, red, blue);
    assert_eq!(asks(), 1, "the first set asked once");
    set_targets(l, &h1);
    two_triangles(l, red, blue);
    assert_eq!(asks(), 2, "the second set asked once more");
    set_targets(l, &h0);
    two_triangles(l, red, blue);
    assert_eq!(asks(), 2, "a repeat of a set asks for nothing");
    assert_eq!(close(l), S_OK);
    run(&[l]);
    let (first, second) = (read_back(b, rgba), read_back(b, bgra));
    // Red under blue's top half: RGBA memory is r, g, b, a; BGRA's is b, g, r, a.
    assert_eq!(texel(&first, 8, 8), [0, 0, 255, 255], "RGBA, top");
    assert_eq!(texel(&first, 8, 56), [255, 0, 0, 255], "RGBA, bottom");
    assert_eq!(texel(&second, 8, 8), [255, 0, 0, 255], "BGRA, top");
    assert_eq!(texel(&second, 8, 56), [0, 0, 255, 255], "BGRA, bottom");
    for o in [l, a, pso, rgba, bgra] {
        assert_eq!(release(o), 0);
    }
    vvl_clean();
}

// r1z4 (run 1158: the composite of the title is a rectangle list of three vertices with
// COLOR and TEXCOORD, white and 0..1, over the whole target; it drew black under vk): a
// pipeline the title declares for rectangles (type 19) drawn with the rectangle list
// covers the whole target, and every attribute, position, colour and texture coordinates,
// continues linearly into the implied fourth corner. VVL clean.
#[test]
fn gpu_vk_a_rectangle_list_covers_its_four_corners_with_every_attribute() {
    if !in_vk() {
        return;
    }
    check_rect_draw("rect type", 19);
}

// r1z4: a pipeline declared for triangles (type 3) drawn with the console's rectangle list
// at the draw (IA topology 17) is a rectangle draw too: the pipeline for it gets the
// geometry stage. VVL clean.
#[test]
fn gpu_vk_a_rectangle_list_into_a_triangle_pipeline_is_completed_too() {
    if !in_vk() {
        return;
    }
    check_rect_draw("triangle type", 3);
}

/// The quad mask's counters: masks set, draws left out, in part, whole.
fn quads() -> [u64; QUAD_COUNTS] {
    QUAD_C.map(|c| COUNTS[c as usize].load(Relaxed))
}

// The title's level-of-detail fade (list method 0x470): the first draw with a mask that leaves
// pixels out is made whole, for the pipeline's other form is not there and nothing waits for it.
// Once it is, only the mask's pixels are drawn; another `SetPipelineState` draws them all again;
// and a draw with no pixel left is not made. VVL clean.
#[test]
fn gpu_vk_a_quad_mask_leaves_out_pixels_then_draws() {
    if !in_vk() {
        return;
    }
    let b = backend();
    let (rt, mut rtv_memory) = (render_target(28), Vec::new());
    let handle = make_rtv(rt, Some([28, 4, 0, 0, 0, 0]), &mut rtv_memory);
    let pso = triangle_pso("quad mask");
    let a = allocator();
    // A recording of `draws` after a clear in black, and what it leaves.
    let picture = |draws: &dyn Fn(This)| {
        let l = new_list(a, pso);
        set_targets(l, &handle);
        set_viewport(l, [0.0, 0.0, 64.0, 64.0, 0.0, 1.0]);
        set_scissor(l, [0, 0, 64, 64]);
        set_topology(l, 4);
        set_pipeline(l, pso);
        full_triangle(l, color(0.0, 0.0, 0.0, 1.0));
        draws(l);
        assert_eq!(close(l), S_OK);
        run(&[l]);
        assert_eq!(release(l), 0);
        read_back(b, rt)
    };
    let (red, green) = (color(1.0, 0.0, 0.0, 1.0), color(0.0, 1.0, 0.0, 1.0));
    let (is_red, is_green, is_black) = ([255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 0, 255]);
    let skipped = counts().skipped;
    // Pixels (1, 0) and (0, 1) of each quad.
    const PART: u64 = 0x0000_FFFF_FFFF_0000;
    let before = quads();
    let first = picture(&|l| {
        crate::list::state::quad_mask(l, PART);
        full_triangle(l, red);
    });
    for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1), (62, 63), (63, 63)] {
        assert_eq!(texel(&first, x, y), is_red, "whole, at ({x}, {y})");
    }
    let after = quads();
    assert_eq!([0, 1, 2, 3].map(|k| after[k] - before[k]), [1, 0, 0, 1]);

    let vk = crate::pipeline::vk_of(pso).expect("a vk PSO");
    let limit = Duration::from_secs(20);
    let there = || crate::vkpipe::faded(vk, &[28], 0, 1, false).is_some();
    assert!(within(limit, there), "the form that leaves pixels out");
    let known = || vk.writes_before_pixels().is_some();
    assert!(within(limit, known) && vk.writes_before_pixels() == Some(false));

    let before = quads();
    let part = picture(&|l| {
        crate::list::state::quad_mask(l, PART);
        full_triangle(l, red);
        // (the other half of a cross-fade)
        crate::list::state::quad_mask(l, !PART);
        full_triangle(l, green);
    });
    for (x, y) in (0..64).flat_map(|y| (0..64).map(move |x| (x, y))) {
        let want = if (x + y) % 2 == 1 { is_red } else { is_green };
        assert_eq!(texel(&part, x, y), want, "in part, at ({x}, {y})");
    }
    let after = quads();
    assert_eq!([0, 1, 2, 3].map(|k| after[k] - before[k]), [2, 0, 2, 0]);

    let before = quads();
    let none = picture(&|l| {
        crate::list::state::quad_mask(l, 0);
        full_triangle(l, red);
    });
    assert_eq!(texel(&none, 5, 5), is_black, "a draw with no pixel left");
    let again = picture(&|l| {
        crate::list::state::quad_mask(l, 0);
        set_pipeline(l, pso);
        full_triangle(l, red);
    });
    assert_eq!(
        texel(&again, 5, 5),
        is_red,
        "the mask goes with the pipeline"
    );
    let after = quads();
    assert_eq!([0, 1, 2, 3].map(|k| after[k] - before[k]), [2, 1, 0, 0]);
    assert_eq!(
        counts().skipped,
        skipped,
        "nothing skipped for want of a pipeline"
    );
    for o in [a, pso, rt] {
        assert_eq!(release(o), 0);
    }
    vvl_clean();
}
