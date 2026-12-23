//! Draws on the card, rectangle lists among them.

use super::*;

// P5, vk-lead 12-02: a list made through the vtables draws into a P2b texture (a render
// target view of a committed texture, made on first use). A triangle over all of clip space
// in red, then one over the top half in green; read back by a copy, the top 32 rows are
// green and the bottom 32 red (the orientation: the title's clip y up is the image's
// row 0, by the viewport's negative height). VVL clean.
#[test]
fn gpu_vk_a_triangle_into_a_render_target_lands_in_the_right_rows() {
    if !in_vk("gpu_vk_a_triangle_into_a_render_target_lands_in_the_right_rows") {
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
    if !in_vk("gpu_vk_a_draw_with_no_targets_runs_when_its_pipeline_wants_none") {
        return;
    }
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
    if !in_vk("gpu_vk_one_pso_into_two_format_sets_makes_two_pipelines") {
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

// r1z4 (run 1158: the composite of the title is a rectangle list of three vertices with
// COLOR and TEXCOORD, white and 0..1, over the whole target; it drew black under vk): a
// pipeline the title declares for rectangles (type 19) drawn with the rectangle list
// covers the whole target, and every attribute, position, colour and texture coordinates,
// continues linearly into the implied fourth corner. VVL clean.
#[test]
fn gpu_vk_a_rectangle_list_covers_its_four_corners_with_every_attribute() {
    if !in_vk("gpu_vk_a_rectangle_list_covers_its_four_corners_with_every_attribute") {
        return;
    }
    check_rect_draw("rect type", 19);
}

// r1z4: a pipeline declared for triangles (type 3) drawn with the console's rectangle list
// at the draw (IA topology 17) is a rectangle draw too: the pipeline for it gets the
// geometry stage. VVL clean.
#[test]
fn gpu_vk_a_rectangle_list_into_a_triangle_pipeline_is_completed_too() {
    if !in_vk("gpu_vk_a_rectangle_list_into_a_triangle_pipeline_is_completed_too") {
        return;
    }
    check_rect_draw("triangle type", 3);
}
