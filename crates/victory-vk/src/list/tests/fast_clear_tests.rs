//! Wave 19A: whole-target clears deferred into the next pass's `CLEAR` load
//! op (`PendingClear`), on the card: each case lands the same texels as the
//! clear recorded where the title asked for it, and VVL is clean. The
//! counts are process-wide; card tests run one at a time
//! (`--test-threads=1`).

use super::*;

fn counts() -> [u64; 4] {
    std::array::from_fn(|i| FAST_CLEAR_COUNTS[i].load(Ordering::Relaxed))
}

/// The change of each count since `before`.
fn since(before: [u64; 4]) -> [u64; 4] {
    let now = counts();
    std::array::from_fn(|i| now[i] - before[i])
}

const RED: u32 = 0xff00_00ff;

/// A title barrier that orders everything (the tests' readbacks).
fn all() -> crate::sync::ConsoleBarrier {
    crate::sync::ConsoleBarrier::Global {
        sync_before: 0,
        sync_after: 0,
        access_before: 0,
        access_after: 0,
    }
}

/// Clears both targets (fast), then binds them and draws the right half:
/// the clears are the pass's load ops; the left half holds the clear
/// colours, the right half the triangle's.
#[test]
fn vk_gpu_w19a_clear_before_bind_then_draw_is_the_load_op() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let w = world(dev, "w19a-fc-before");
    let _ = k.vvl_check();
    let before = counts();
    let mut r = w.recorder(dev);
    r.clear_color_as(&w.colors[0], [1.0, 0.0, 0.0, 1.0], &[], Some(FORMATS[0]));
    r.clear_color_as(&w.colors[1], [9.0, 0.0, 0.0, 0.0], &[], Some(FORMATS[1]));
    setup(&mut r, &w, (W / 2) as i32);
    r.draw(3, 1, 0, 0);
    w.run(dev, r.finish().unwrap());
    let d = since(before);
    assert_eq!(d[FC_COLOR], 2, "both clears became load ops");
    assert_eq!(d[FC_FLUSHED], 0, "none was recorded as a clear");
    let p = w.pixels(dev);
    for y in 0..H {
        for x in 0..W {
            let i = (y * W + x) as usize;
            if x < W / 2 {
                assert_eq!((p[0][i], p[1][i]), (RED, 9), "cleared ({x},{y})");
            } else {
                assert!(drawn(&p, x, y), "drawn ({x},{y})");
            }
        }
    }
    w.end(dev);
    k.vvl_check().unwrap();
}

/// A bound target cleared before the pass is open (fast), then a draw: the
/// clear is the load op (it would have been `vkCmdClearAttachments` at the
/// pass's start); a second clear of the same view folds into it.
#[test]
fn vk_gpu_w19a_clear_while_bound_then_draw_is_the_load_op() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let w = world(dev, "w19a-fc-bound");
    let _ = k.vvl_check();
    let before = counts();
    let mut r = w.recorder(dev);
    setup(&mut r, &w, 0);
    r.clear_color_as(&w.colors[1], [3.0, 0.0, 0.0, 0.0], &[], Some(FORMATS[1]));
    r.clear_color_as(&w.colors[1], [5.0, 0.0, 0.0, 0.0], &[], Some(FORMATS[1]));
    r.clear_color_as(&w.colors[0], [1.0, 0.0, 0.0, 1.0], &[], Some(FORMATS[0]));
    r.draw(3, 1, 0, 0);
    w.run(dev, r.finish().unwrap());
    let d = since(before);
    assert_eq!(d[FC_DEFERRED], 3);
    assert_eq!(d[FC_COLOR], 2, "the folded clear and the other one");
    assert_eq!(d[FC_FLUSHED], 0);
    let p = w.pixels(dev);
    for y in 0..H {
        for x in 0..W {
            let i = (y * W + x) as usize;
            if x < W / 2 {
                assert!(drawn(&p, x, y), "drawn ({x},{y})");
            } else {
                assert_eq!((p[0][i], p[1][i]), (RED, 5), "the later clear ({x},{y})");
            }
        }
    }
    w.end(dev);
    k.vvl_check().unwrap();
}

/// A deferred clear, then a copy out of the image (no pass): the clear is
/// recorded before the copy (after the title's barrier between them,
/// which then orders it), and the copy sees it.
#[test]
fn vk_gpu_w19a_clear_then_copy_records_the_clear_first() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let w = world(dev, "w19a-fc-copy");
    let _ = k.vvl_check();
    let before = counts();
    let mut r = w.recorder(dev);
    r.clear_color_as(&w.colors[1], [11.0, 0.0, 0.0, 0.0], &[], Some(FORMATS[1]));
    r.barrier(&[all()]);
    r.copy_image_to_buffer(
        w.back.buffer,
        w.colors[1].image,
        &[vk::BufferImageCopy2::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: W,
                height: H,
                depth: 1,
            })],
    );
    w.run(dev, r.finish().unwrap());
    let d = since(before);
    assert_eq!((d[FC_FLUSHED], d[FC_COLOR]), (1, 0));
    let n = (W * H) as usize;
    assert_eq!(&w.back.words()[..n], &vec![11; n][..]);
    w.end(dev);
    k.vvl_check().unwrap();
}

/// A deferred whole clear, then a clear of a rect of the same target: the
/// whole clear is recorded first, the rect's lands on top. Then a deferred
/// clear left at the list's end is recorded at its end.
#[test]
fn vk_gpu_w19a_partial_clear_and_list_end_record_the_deferred_clear() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let w = world(dev, "w19a-fc-rect");
    let _ = k.vvl_check();
    let before = counts();
    let mut r = w.recorder(dev);
    r.clear_color_as(&w.colors[1], [4.0, 0.0, 0.0, 0.0], &[], Some(FORMATS[1]));
    r.clear_color_as(
        &w.colors[1],
        [6.0, 0.0, 0.0, 0.0],
        &[half(0)],
        Some(FORMATS[1]),
    );
    // Deferred, then nothing more in the list.
    r.clear_color_as(&w.colors[0], [1.0, 0.0, 0.0, 1.0], &[], Some(FORMATS[0]));
    w.run(dev, r.finish().unwrap());
    let d = since(before);
    assert_eq!((d[FC_DEFERRED], d[FC_FLUSHED], d[FC_COLOR]), (2, 2, 0));
    let p = w.pixels(dev);
    for y in 0..H {
        for x in 0..W {
            let i = (y * W + x) as usize;
            let want = if x < W / 2 { 6 } else { 4 };
            assert_eq!((p[0][i], p[1][i]), (RED, want), "({x},{y})");
        }
    }
    w.end(dev);
    k.vvl_check().unwrap();
}

/// A view whose format is not the image's: never deferred (an image clear
/// goes by the image's format, a load op by the view's).
#[test]
fn vk_gpu_w19a_a_view_of_another_format_is_cleared_at_once() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let w = world(dev, "w19a-fc-fmt");
    let _ = k.vvl_check();
    let before = counts();
    let mut r = w.recorder(dev);
    r.clear_color_as(
        &w.colors[1],
        [2.0, 0.0, 0.0, 0.0],
        &[],
        Some(vk::Format::R32_SFLOAT),
    );
    r.barrier(&[all()]);
    w.run(dev, r.finish().unwrap());
    assert_eq!(since(before)[FC_DEFERRED], 0);
    assert_eq!(w.pixels(dev)[1], vec![2; (W * H) as usize]);
    w.end(dev);
    k.vvl_check().unwrap();
}

/// A D32S8 image (mip 0, two layers) and a view of layer `layer`.
struct Ds {
    image: vk::Image,
    mem: vk::DeviceMemory,
    views: [vk::ImageView; 2],
}

const DS: vk::Format = vk::Format::D32_SFLOAT_S8_UINT;

fn ds(dev: &Device) -> Ds {
    let d = &dev.device;
    let ci = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(DS)
        .extent(vk::Extent3D {
            width: W,
            height: H,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(2)
        .samples(vk::SampleCountFlags::TYPE_1)
        .usage(
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
        );
    // SAFETY: valid create infos; destroyed by `drop_ds`.
    unsafe {
        let image = d.create_image(&ci, None).unwrap();
        let req = d.get_image_memory_requirements(image);
        let ty = dev
            .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .unwrap();
        let mem = d
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(ty),
                None,
            )
            .unwrap();
        d.bind_image_memory(image, mem, 0).unwrap();
        let views = std::array::from_fn(|layer| {
            d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(DS)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(
                                vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
                            )
                            .level_count(1)
                            .base_array_layer(layer as u32)
                            .layer_count(1),
                    ),
                None,
            )
            .unwrap()
        });
        let prelude = crate::sync::Prelude::default();
        prelude.add_image(
            image,
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
            true,
        );
        dev.once(|cb| prelude.record(d, cb)).unwrap();
        Ds { image, mem, views }
    }
}

fn drop_ds(dev: &Device, x: Ds) {
    // SAFETY: idle (the lists were waited for); ours.
    unsafe {
        for v in x.views {
            dev.device.destroy_image_view(v, None);
        }
        dev.device.destroy_image(x.image, None);
        dev.device.free_memory(x.mem, None);
    }
}

fn ds_target(x: &Ds, layer: u32, read_only: bool) -> DepthTarget {
    DepthTarget {
        view: x.views[layer as usize],
        image: x.image,
        format: DS,
        extent: vk::Extent2D {
            width: W,
            height: H,
        },
        layers: 1,
        mip: 0,
        first_layer: layer,
        read_only,
    }
}

/// Both layers' depth (words `0..2n`) and stencil (bytes from word `2n`)
/// into `back`.
fn ds_out(r: &mut Recorder, back: vk::Buffer, x: &Ds) {
    let n = u64::from(W * H);
    let region = |aspect, at| {
        vk::BufferImageCopy2::default()
            .buffer_offset(at)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(aspect)
                    .layer_count(2),
            )
            .image_extent(vk::Extent3D {
                width: W,
                height: H,
                depth: 1,
            })
    };
    r.barrier(&[all()]);
    r.copy_image_to_buffer(
        back,
        x.image,
        &[
            region(vk::ImageAspectFlags::DEPTH, 0),
            region(vk::ImageAspectFlags::STENCIL, 2 * n * 4),
        ],
    );
}

/// Opens a pass over `t` alone (occlusion query `i` and nothing drawn): the
/// pass takes deferred clears of its view as load ops. The pass is ended
/// (no targets) after.
fn open_pass(r: &mut Recorder, q: &crate::query::QueryHeap, i: u32, t: DepthTarget) {
    r.set_targets(&[], Some(t));
    r.query_begin(q, i, false);
    r.query_end(q, i);
    r.set_targets(&[], None);
}

/// Depth/stencil: a depth-only and a stencil-only clear of one view fold
/// into one load op; a depth-only clear leaves the stencil plane; a clear
/// of a read-only bound target is recorded as a clear (not a load op).
#[test]
fn vk_gpu_w19a_depth_and_stencil_clears_become_load_ops_aspect_by_aspect() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let w = world(dev, "w19a-fc-ds");
    let _ = k.vvl_check();
    let x = ds(dev);
    let q = crate::query::QueryHeap::new(dev, crate::query::QueryKind::Occlusion, 2).unwrap();
    let n = (W * H) as usize;
    let unpack8 = |words: &[u32]| -> Vec<u32> {
        (0..2 * n)
            .map(|i| (words[i / 4] >> ((i % 4) * 8)) & 0xff)
            .collect()
    };
    // 1: both layers cleared whole the old way (depth 1, stencil 7).
    let mut r = w.recorder(dev);
    q.record_reset(dev, r.cb(), 0, 2);
    for layer in 0..2 {
        r.clear_depth(&ds_target(&x, layer, false), Some(1.0), Some(7), &[]);
    }
    r.barrier(&[all()]);
    // 2: layer 0: depth-only then stencil-only (folded, one load op);
    // layer 1: depth-only (its stencil stays 7).
    let before = counts();
    let t0 = ds_target(&x, 0, false);
    let t1 = ds_target(&x, 1, false);
    r.clear_depth_as(&t0, Some(0.25), None, &[], true);
    r.clear_depth_as(&t0, None, Some(3), &[], true);
    open_pass(&mut r, &q, 0, t0);
    r.clear_depth_as(&t1, Some(0.5), None, &[], true);
    open_pass(&mut r, &q, 1, t1);
    ds_out(&mut r, w.back.buffer, &x);
    w.run(dev, r.finish().unwrap());
    let d = since(before);
    assert_eq!((d[FC_DEFERRED], d[FC_DEPTH], d[FC_FLUSHED]), (3, 2, 0));
    {
        let o = w.back.words();
        let s = unpack8(&o[2 * n..]);
        assert!(
            o[..n].iter().all(|&v| v == 0.25f32.to_bits()),
            "layer 0 depth"
        );
        assert!(
            o[n..2 * n].iter().all(|&v| v == 0.5f32.to_bits()),
            "layer 1 depth"
        );
        assert!(s[..n].iter().all(|&v| v == 3), "layer 0 stencil");
        assert!(s[n..].iter().all(|&v| v == 7), "layer 1 stencil untouched");
    }
    // 3: a read-only bound target: its clear (deferred while bound) is not a
    // load op: recorded as a clear before the pass.
    let before = counts();
    let mut r = w.recorder(dev);
    q.record_reset(dev, r.cb(), 0, 2);
    let ro = ds_target(&x, 0, true);
    r.set_targets(&[], Some(ro));
    r.clear_depth_as(&ro, Some(0.75), Some(9), &[], true);
    r.query_begin(&q, 0, false);
    r.query_end(&q, 0);
    r.set_targets(&[], None);
    ds_out(&mut r, w.back.buffer, &x);
    w.run(dev, r.finish().unwrap());
    let d = since(before);
    assert_eq!((d[FC_DEFERRED], d[FC_DEPTH], d[FC_FLUSHED]), (1, 0, 1));
    {
        let o = w.back.words();
        let s = unpack8(&o[2 * n..]);
        assert!(
            o[..n].iter().all(|&v| v == 0.75f32.to_bits()),
            "read-only layer 0 depth"
        );
        assert!(s[..n].iter().all(|&v| v == 9), "read-only layer 0 stencil");
        assert!(
            o[n..2 * n].iter().all(|&v| v == 0.5f32.to_bits()),
            "layer 1 kept"
        );
    }
    q.destroy(dev);
    drop_ds(dev, x);
    w.end(dev);
    k.vvl_check().unwrap();
}

/// Objective 1 (`VICTORY_VK_CLEAR_FENCE`): the recorder's events (`FenceEv`)
/// in order.
fn fence_events(r: &Recorder) -> Vec<FenceEv> {
    r.fence_log.clone()
}

const EVERY: vk::AccessFlags2 = vk::AccessFlags2::from_raw(
    vk::AccessFlags2::MEMORY_READ.as_raw() | vk::AccessFlags2::MEMORY_WRITE.as_raw(),
);

/// Objective 1 (runs 2268/2279/2280): a deferred whole clear, flushed by a
/// rect clear of the same target (a pass of its own), then a `LOAD` pass
/// over the targets. With the clear fence, a barrier from each clear's
/// stage and write to every later stage and access comes between it and
/// what follows; without it (`dbebdf3f7`), none did.
#[test]
fn vk_gpu_obj1_clear_fence_orders_clears_before_the_next_pass() {
    use FenceEv::{Barrier, Clear, Pass};
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let w = world(dev, "obj1-fence-pass");
    let _ = k.vvl_check();
    for fence in [true, false] {
        let mut r = w.recorder(dev);
        r.clear_fence = fence;
        r.clear_color_as(&w.colors[1], [4.0, 0.0, 0.0, 0.0], &[], Some(FORMATS[1]));
        r.clear_color_as(
            &w.colors[1],
            [6.0, 0.0, 0.0, 0.0],
            &[half(0)],
            Some(FORMATS[1]),
        );
        setup(&mut r, &w, (W / 2) as i32);
        r.draw(3, 1, 0, 0);
        let got = fence_events(&r);
        let want = if fence {
            vec![
                Clear,
                Barrier(S::CLEAR, A::TRANSFER_WRITE, S::ALL_COMMANDS, EVERY),
                Clear,
                Barrier(
                    S::COLOR_ATTACHMENT_OUTPUT,
                    A::COLOR_ATTACHMENT_WRITE,
                    S::ALL_COMMANDS,
                    EVERY,
                ),
                Pass,
            ]
        } else {
            vec![Clear, Clear, Pass]
        };
        assert_eq!(got, want, "fence {fence}");
        w.run(dev, r.finish().unwrap());
        let p = w.pixels(dev);
        for y in 0..H {
            for x in 0..W {
                let i = (y * W + x) as usize;
                if x < W / 2 {
                    assert_eq!(p[1][i], 6, "the rect clear ({x},{y}) fence {fence}");
                } else {
                    assert!(drawn(&p, x, y), "drawn ({x},{y}) fence {fence}");
                }
            }
        }
    }
    w.end(dev);
    k.vvl_check().unwrap();
}

/// Objective 1: a direct image clear (a view of another format, never
/// deferred) queues the clear fence, and the title's RT -> SRV barrier
/// right after merges into it: one barrier, waiting for the clear and the
/// colour writes, before the copy that reads the target.
#[test]
fn vk_gpu_obj1_direct_clear_fence_merges_with_the_title_barrier() {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let w = world(dev, "obj1-fence-merge");
    let _ = k.vvl_check();
    let mut r = w.recorder(dev);
    r.clear_color_as(
        &w.colors[1],
        [2.0, 0.0, 0.0, 0.0],
        &[],
        Some(vk::Format::R32_SFLOAT),
    );
    assert_eq!(fence_events(&r), [FenceEv::Clear]);
    let (ss, sa, ds, da) = r.pending_barrier.expect("the clear fence is queued");
    assert_eq!(
        (ss, sa, ds, da),
        (S::CLEAR, A::TRANSFER_WRITE, S::ALL_COMMANDS, EVERY)
    );
    r.barrier(&[crate::sync::ConsoleBarrier::Transition {
        image: Some(w.colors[1].image),
        buffer: None,
        subresource: 0,
        before: crate::sync::state::RENDER_TARGET,
        after: crate::sync::state::COPY_SOURCE,
    }]);
    r.copy_image_to_buffer(
        w.back.buffer,
        w.colors[1].image,
        &[vk::BufferImageCopy2::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: W,
                height: H,
                depth: 1,
            })],
    );
    let ev = fence_events(&r);
    assert_eq!(ev.len(), 2, "one clear, one merged barrier: {ev:?}");
    let FenceEv::Barrier(ss, sa, ds, da) = ev[1] else {
        panic!("{ev:?}")
    };
    assert!(ss.contains(S::CLEAR | S::COLOR_ATTACHMENT_OUTPUT), "{ss:?}");
    assert!(
        sa.contains(A::TRANSFER_WRITE | A::COLOR_ATTACHMENT_WRITE),
        "{sa:?}"
    );
    assert_eq!((ds, da), (S::ALL_COMMANDS, EVERY));
    w.run(dev, r.finish().unwrap());
    let n = (W * H) as usize;
    // The clear goes by the view's format (`R32_UINT`, as in
    // `vk_gpu_w19a_a_view_of_another_format_is_cleared_at_once`).
    assert_eq!(&w.back.words()[..n], &vec![2; n][..]);
    w.end(dev);
    k.vvl_check().unwrap();
}

/// Objective 1: a list begins with shader writes outstanding (the console
/// doesn't flush between `ExecuteCommandLists`), so a sourced read-to-read
/// barrier at its head flushes them; the next one, with nothing
/// outstanding, records nothing.
#[test]
fn vk_gpu_obj1_a_read_to_read_barrier_at_a_lists_head_flushes_shader_writes() {
    use vk::AccessFlags2 as A;
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let w = world(dev, "obj1-head-dirty");
    let _ = k.vvl_check();
    let mut r = w.recorder(dev);
    assert_eq!(r.shader_dirty, crate::sync::LIST_START_DIRTY);
    let rr = crate::sync::ConsoleBarrier::Global {
        sync_before: crate::sync::barrier_sync::COMPUTE_SHADING,
        sync_after: crate::sync::barrier_sync::PIXEL_SHADING,
        access_before: crate::sync::barrier_access::SHADER_RESOURCE,
        access_after: crate::sync::barrier_access::SHADER_RESOURCE,
    };
    r.barrier(&[rr]);
    let (_, sa, _, da) = r.pending_barrier.expect("the head barrier flushes");
    assert!(sa.contains(A::SHADER_WRITE) && da == EVERY, "{sa:?} {da:?}");
    assert_eq!(r.shader_dirty & crate::sync::DIRTY_COMPUTE, 0);
    let before = r.pending_barrier;
    r.barrier(&[rr]);
    assert_eq!(
        r.pending_barrier, before,
        "read to read, nothing outstanding"
    );
    w.run(dev, r.finish().unwrap());
    w.end(dev);
    k.vvl_check().unwrap();
}

/// The title's barrier taking a render target that was a shader resource
/// to a render target (it has a dependency: the colour writes after wait
/// for the reads before).
fn to_rt(image: vk::Image) -> crate::sync::ConsoleBarrier {
    crate::sync::ConsoleBarrier::Transition {
        image: Some(image),
        buffer: None,
        subresource: 0,
        before: crate::sync::state::PIXEL_SHADER_RESOURCE,
        after: crate::sync::state::RENDER_TARGET,
    }
}

/// Wave 36 (W36-5): whole clears of both targets, the title's barrier,
/// then a pass over them: with W36 the clears wait past the barrier and
/// become the pass's load ops (no clear recorded, one barrier: the one
/// before the clears and the title's, merged); without it (24341385d) the
/// barrier records them, the clear fence after. The same texels either way.
#[test]
fn vk_gpu_w36_clears_wait_past_a_title_barrier_into_the_load_ops() {
    use FenceEv::{Barrier, Clear, Pass};
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let w = world(dev, "w36-fc-across");
    let _ = k.vvl_check();
    for on in [true, false] {
        let before = counts();
        let mut r = w.recorder(dev);
        r.w36 = on;
        r.clear_color_as(&w.colors[0], [1.0, 0.0, 0.0, 1.0], &[], Some(FORMATS[0]));
        r.clear_color_as(&w.colors[1], [9.0, 0.0, 0.0, 0.0], &[], Some(FORMATS[1]));
        r.barrier(&[to_rt(w.colors[0].image), to_rt(w.colors[1].image)]);
        assert_eq!(
            r.clears_after.is_some(),
            on,
            "the barrier waits behind them"
        );
        setup(&mut r, &w, (W / 2) as i32);
        r.draw(3, 1, 0, 0);
        let ev = fence_events(&r);
        if on {
            assert!(!ev.contains(&Clear), "{ev:?}");
            assert_eq!(
                ev.iter().filter(|e| matches!(e, Barrier(..))).count(),
                1,
                "{ev:?}"
            );
            assert_eq!(ev.last(), Some(&Pass), "{ev:?}");
        } else {
            assert_eq!(&ev[..2], &[Clear, Clear], "{ev:?}");
        }
        assert!(r.clears_after.is_none());
        w.run(dev, r.finish().unwrap());
        let d = since(before);
        if on {
            assert_eq!((d[FC_COLOR], d[FC_FLUSHED]), (2, 0), "load ops");
        } else {
            assert_eq!((d[FC_COLOR], d[FC_FLUSHED]), (0, 2), "recorded");
        }
        let p = w.pixels(dev);
        for y in 0..H {
            for x in 0..W {
                let i = (y * W + x) as usize;
                if x < W / 2 {
                    assert_eq!((p[0][i], p[1][i]), (RED, 9), "cleared ({x},{y}) on {on}");
                } else {
                    assert!(drawn(&p, x, y), "drawn ({x},{y}) on {on}");
                }
            }
        }
    }
    w.end(dev);
    k.vvl_check().unwrap();
}

/// Wave 36 (W36-5): two waiting clears, a barrier, then a pass over one of
/// the targets alone: not every clear can be its load op, so both are
/// recorded, in title order, the barrier after them (what W36 off records
/// too); and a clear deferred after a barrier records the ones before it
/// first, the barrier between.
#[test]
fn vk_gpu_w36_clears_not_all_taken_are_recorded_in_title_order() {
    use FenceEv::{Barrier, Clear, Pass};
    const BLUE: u32 = 0xffff_0000;
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let w = world(dev, "w36-fc-order");
    let _ = k.vvl_check();
    for on in [true, false] {
        let mut r = w.recorder(dev);
        r.w36 = on;
        r.clear_color_as(&w.colors[0], [1.0, 0.0, 0.0, 1.0], &[], Some(FORMATS[0]));
        r.clear_color_as(&w.colors[1], [7.0, 0.0, 0.0, 0.0], &[], Some(FORMATS[1]));
        r.barrier(&[to_rt(w.colors[0].image)]);
        // A pass over the first target alone (a rect clear inside it).
        r.set_targets(&w.colors[..1], None);
        r.clear_color_as(
            &w.colors[0],
            [0.0, 0.0, 1.0, 1.0],
            &[half(0)],
            Some(FORMATS[0]),
        );
        let ev = fence_events(&r);
        assert_eq!(
            &ev[..2],
            &[Clear, Clear],
            "both recorded first: {ev:?} on {on}"
        );
        assert!(matches!(ev[2], Barrier(..)), "{ev:?}");
        assert_eq!(ev[3], Pass, "{ev:?}");
        assert!(r.clears_after.is_none());
        w.run(dev, r.finish().unwrap());
        let p = w.pixels(dev);
        for y in 0..H {
            for x in 0..W {
                let i = (y * W + x) as usize;
                let c0 = if x < W / 2 { BLUE } else { RED };
                assert_eq!((p[0][i], p[1][i]), (c0, 7), "({x},{y}) on {on}");
            }
        }
    }
    // A clear deferred after the barrier: the first clear, the barrier,
    // then the second clear as the pass's load op.
    let before = counts();
    let mut r = w.recorder(dev);
    r.w36 = true;
    r.clear_color_as(&w.colors[1], [3.0, 0.0, 0.0, 0.0], &[], Some(FORMATS[1]));
    r.barrier(&[to_rt(w.colors[1].image)]);
    r.clear_color_as(&w.colors[0], [1.0, 0.0, 0.0, 1.0], &[], Some(FORMATS[0]));
    assert!(
        r.clears_after.is_none(),
        "recorded, the barrier pending after them"
    );
    setup(&mut r, &w, (W / 2) as i32);
    r.draw(3, 1, 0, 0);
    let ev = fence_events(&r);
    assert_eq!(ev[0], Clear, "{ev:?}");
    assert!(matches!(ev[1], Barrier(..)), "{ev:?}");
    assert_eq!(ev[2], Pass, "{ev:?}");
    w.run(dev, r.finish().unwrap());
    let d = since(before);
    assert_eq!((d[FC_COLOR], d[FC_FLUSHED]), (1, 1));
    let p = w.pixels(dev);
    for y in 0..H {
        for x in 0..W {
            let i = (y * W + x) as usize;
            if x < W / 2 {
                assert_eq!((p[0][i], p[1][i]), (RED, 3), "cleared ({x},{y})");
            } else {
                assert!(drawn(&p, x, y), "drawn ({x},{y})");
            }
        }
    }
    w.end(dev);
    k.vvl_check().unwrap();
}
