//! `VICTORY_VK_REC_LEAN`: a list recorded with it leaves the same state on the
//! command buffer at every draw and dispatch as one recorded without.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::ffi::{CStr, c_char, c_void};

use super::*;

/// The command buffer as the driver would have it.
#[derive(Clone, Debug, Default, PartialEq)]
struct Card {
    pipeline: [u64; 2],
    push: Vec<u8>,
    heaps: Vec<u64>,
    sets: BTreeMap<(i32, u32), (u64, u32, u64)>,
    index: Option<(u64, u64, i32)>,
    vertex: BTreeMap<u32, [u64; 4]>,
    fixed: BTreeMap<&'static str, Vec<u32>>,
}

/// One call: what it is, and all it reads.
type Seen = Vec<(&'static str, Card)>;

thread_local! {
    static CARD: RefCell<(Card, Seen)> = RefCell::default();
    static BINDS: Cell<u32> = const { Cell::new(0) };
}

type Cb = vk::CommandBuffer;

fn card(f: impl FnOnce(&mut Card)) {
    CARD.with(|c| f(&mut c.borrow_mut().0));
}

fn fixed(what: &'static str, v: Vec<u32>) {
    card(|c| {
        c.fixed.insert(what, v);
    });
}

fn call(what: &'static str) {
    CARD.with(|c| {
        let mut c = c.borrow_mut();
        let now = c.0.clone();
        c.1.push((what, now));
    });
}

unsafe fn list<'a, T>(n: u32, p: *const T) -> &'a [T] {
    // SAFETY: a Vulkan array argument.
    unsafe { std::slice::from_raw_parts(p, n as usize) }
}

unsafe extern "system" fn bind_pipeline(_: Cb, b: vk::PipelineBindPoint, p: vk::Pipeline) {
    use vk::Handle;
    card(|c| c.pipeline[b.as_raw() as usize] = p.as_raw());
}
unsafe extern "system" fn push(
    _: Cb,
    _: vk::PipelineLayout,
    _: vk::ShaderStageFlags,
    at: u32,
    n: u32,
    p: *const c_void,
) {
    // SAFETY: the pushed bytes.
    let v = unsafe { list(n, p.cast::<u8>()) };
    card(|c| {
        c.push.resize(PUSH_BLOCK, 0);
        c.push[at as usize..][..v.len()].copy_from_slice(v);
    });
}
unsafe extern "system" fn bind_index(_: Cb, b: vk::Buffer, at: u64, t: vk::IndexType) {
    use vk::Handle;
    card(|c| c.index = Some((b.as_raw(), at, t.as_raw())));
}
unsafe extern "system" fn bind_vertex(
    _: Cb,
    first: u32,
    n: u32,
    b: *const vk::Buffer,
    at: *const u64,
    size: *const u64,
    stride: *const u64,
) {
    use vk::Handle;
    BINDS.with(|x| x.set(x.get() + n));
    for i in 0..n {
        let k = i as usize;
        // SAFETY: four arrays of `n`.
        let v = unsafe {
            [
                (*b.add(k)).as_raw(),
                *at.add(k),
                *size.add(k),
                *stride.add(k),
            ]
        };
        card(|c| {
            c.vertex.insert(first + i, v);
        });
    }
}
unsafe extern "system" fn viewport(_: Cb, n: u32, v: *const vk::Viewport) {
    // SAFETY: a Vulkan array argument.
    let v = unsafe { list(n, v) };
    fixed("viewport", v.iter().map(|v| v.x.to_bits()).collect());
}
unsafe extern "system" fn scissor(_: Cb, n: u32, v: *const vk::Rect2D) {
    // SAFETY: a Vulkan array argument.
    let v = unsafe { list(n, v) };
    fixed("scissor", v.iter().map(|v| v.offset.x as u32).collect());
}
unsafe extern "system" fn topology(_: Cb, t: vk::PrimitiveTopology) {
    fixed("topology", vec![t.as_raw() as u32]);
}
unsafe extern "system" fn restart(_: Cb, on: vk::Bool32) {
    fixed("restart", vec![on]);
}
unsafe extern "system" fn blend(_: Cb, v: *const [f32; 4]) {
    // SAFETY: four floats.
    fixed("blend", unsafe { *v }.map(f32::to_bits).to_vec());
}
unsafe extern "system" fn stencil(_: Cb, _: vk::StencilFaceFlags, v: u32) {
    fixed("stencil", vec![v]);
}
unsafe extern "system" fn bounds(_: Cb, a: f32, b: f32) {
    fixed("bounds", vec![a.to_bits(), b.to_bits()]);
}
unsafe extern "system" fn begin_pass(_: Cb, _: *const vk::RenderingInfo<'_>) {
    call("pass");
}
unsafe extern "system" fn end_pass(_: Cb) {
    call("end of pass");
}
unsafe extern "system" fn barrier(_: Cb, _: *const vk::DependencyInfo<'_>) {
    call("barrier");
}
unsafe extern "system" fn draw(_: Cb, _: u32, _: u32, _: u32, _: u32) {
    call("draw");
}
unsafe extern "system" fn draw_indexed(_: Cb, _: u32, _: u32, _: u32, _: i32, _: u32) {
    call("indexed draw");
}
unsafe extern "system" fn dispatch(_: Cb, _: u32, _: u32, _: u32) {
    call("dispatch");
}
unsafe extern "system" fn bind_heaps(
    _: Cb,
    n: u32,
    v: *const vk::DescriptorBufferBindingInfoEXT<'_>,
) {
    // SAFETY: a Vulkan array argument.
    let v = unsafe { list(n, v) };
    card(|c| {
        c.heaps = v.iter().map(|b| b.address).collect();
        c.sets.clear();
    });
}
unsafe extern "system" fn set_offsets(
    _: Cb,
    b: vk::PipelineBindPoint,
    l: vk::PipelineLayout,
    first: u32,
    n: u32,
    which: *const u32,
    at: *const u64,
) {
    use vk::Handle;
    for i in 0..n {
        // SAFETY: two arrays of `n`.
        let (w, o) = unsafe { (*which.add(i as usize), *at.add(i as usize)) };
        card(|c| {
            c.sets.insert((b.as_raw(), first + i), (l.as_raw(), w, o));
        });
    }
}

/// The command `name`, logged; `None`: not one a recorder's calls use.
fn logged(name: &CStr) -> Option<*const c_void> {
    Some(match name.to_str().unwrap() {
        "vkCmdBindPipeline" => bind_pipeline as *const () as _,
        "vkCmdPushConstants" => push as *const () as _,
        "vkCmdBindIndexBuffer" => bind_index as *const () as _,
        "vkCmdBindVertexBuffers2" => bind_vertex as *const () as _,
        "vkCmdSetViewportWithCount" => viewport as *const () as _,
        "vkCmdSetScissorWithCount" => scissor as *const () as _,
        "vkCmdSetPrimitiveTopology" => topology as *const () as _,
        "vkCmdSetPrimitiveRestartEnable" => restart as *const () as _,
        "vkCmdSetBlendConstants" => blend as *const () as _,
        "vkCmdSetStencilReference" => stencil as *const () as _,
        "vkCmdSetDepthBounds" => bounds as *const () as _,
        "vkCmdBeginRendering" => begin_pass as *const () as _,
        "vkCmdEndRendering" => end_pass as *const () as _,
        "vkCmdPipelineBarrier2" => barrier as *const () as _,
        "vkCmdDraw" => draw as *const () as _,
        "vkCmdDrawIndexed" => draw_indexed as *const () as _,
        "vkCmdDispatch" => dispatch as *const () as _,
        "vkCmdBindDescriptorBuffersEXT" => bind_heaps as *const () as _,
        "vkCmdSetDescriptorBufferOffsetsEXT" => set_offsets as *const () as _,
        _ => return None,
    })
}

static REAL: OnceLock<vk::PFN_vkGetDeviceProcAddr> = OnceLock::new();

/// `vkGetDeviceProcAddr`: the logged commands, and the driver's own rest.
unsafe extern "system" fn proc_addr(d: vk::Device, name: *const c_char) -> vk::PFN_vkVoidFunction {
    // SAFETY: a function name; a pointer of the kind that was asked for.
    unsafe {
        match logged(CStr::from_ptr(name)) {
            Some(f) => Some(std::mem::transmute::<
                *const c_void,
                unsafe extern "system" fn(),
            >(f)),
            None => REAL.get()?(d, name),
        }
    }
}

/// Records the calls that `seed` gives: what each saw, the recorder's own
/// counts, and the vertex buffers bound.
fn record(
    (w, dev): (&World, &Device),
    pipes: (&[Pipeline], &[Pipeline]),
    b: vk::Buffer,
    lean: bool,
    seed: u64,
) -> (Seen, ListCounters, u32) {
    let real = dev.instance.fp_v1_0().get_device_proc_addr;
    REAL.get_or_init(|| real);
    let mut fns = dev.instance.fp_v1_0().clone();
    fns.get_device_proc_addr = proc_addr;
    let mut r = w.recorder(dev);
    // SAFETY: the driver's instance and device, some commands logged instead.
    unsafe {
        let d = ash::Device::load(&fns, dev.device.handle());
        let inst = ash::Instance::from_parts_1_3(
            dev.instance.handle(),
            fns,
            dev.instance.fp_v1_1().clone(),
            dev.instance.fp_v1_3().clone(),
        );
        r.dbuf = ash::ext::descriptor_buffer::Device::new(&inst, &d);
        r.dev = d;
    }
    r.lean = lean;
    CARD.with(|c| *c.borrow_mut() = Default::default());
    BINDS.with(|n| n.set(0));
    let mut s = seed | 1;
    let mut rnd = |n: u64| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) % n
    };
    setup(&mut r, w, 0);
    r.set_index_buffer(b, 0, 65536, vk::IndexType::UINT16);
    r.set_pipeline(&pipes.1[0]);
    let uav = ConsoleBarrier::Uav {
        image: None,
        buffer: None,
    };
    for _ in 0..600 {
        match rnd(18) {
            0 => r.set_pipeline(&pipes.0[rnd(pipes.0.len() as u64) as usize]),
            1 => r.set_pipeline(&pipes.1[rnd(pipes.1.len() as u64) as usize]),
            2 => r.set_user_data(
                Bind::Graphics,
                Stage::Pixel,
                rnd(4) as u32,
                &[rnd(3) as u32],
            ),
            3 => r.set_user_data(Bind::Graphics, Stage::Vertex, 0, &[rnd(3) as u32; 2]),
            4 => r.set_user_data(Bind::Compute, Stage::Compute, 0, &[rnd(3) as u32]),
            5 => r.set_root_view(
                Bind::Compute,
                Stage::Compute,
                rnd(2) as u32,
                0x1000 * (1 + rnd(3)),
            ),
            6 => r.set_root_view_range(
                Bind::Compute,
                Stage::Compute,
                rnd(2) as u32,
                0x1000 * (1 + rnd(3)),
                16 * rnd(3),
            ),
            7 => r.set_index_buffer(b, rnd(3) * 2, 64, vk::IndexType::UINT16),
            8 | 9 => {
                let views: Vec<_> = (0..1 + rnd(3))
                    .map(|_| (b, rnd(4) * 16, rnd(2) * 64, 16))
                    .collect();
                r.set_vertex_buffers([0, 2, 5, 29][rnd(4) as usize], &views);
            }
            10 => r.set_scissors(&[half(rnd(3) as i32)]),
            11 => match rnd(4) {
                0 => r.set_stencil_ref(rnd(3) as u32),
                1 => r.set_blend_factor([rnd(3) as f32; 4]),
                2 => r.set_depth_bounds(0.0, rnd(3) as f32),
                _ => r.set_topology(
                    [
                        vk::PrimitiveTopology::TRIANGLE_LIST,
                        vk::PrimitiveTopology::TRIANGLE_STRIP,
                    ][rnd(2) as usize],
                ),
            },
            12 => r.barrier_scoped(&[uav], false),
            13 if rnd(8) == 0 => {
                // As a new command buffer, or a library's commands.
                r.end_pass(PassEnd::External);
                r.st.reemit_all();
                card(|c| *c = Card::default());
            }
            13 if rnd(4) == 0 => {
                // As a helper program of the recorder's own.
                r.st.pipe_dirty[CMP] = true;
                r.st.heap_layout[CMP] = None;
                r.st.push_owner = None;
                card(|c| {
                    c.pipeline[1] = 1;
                    c.push.fill(0xEE);
                });
            }
            14 | 15 => r.dispatch(1, 1, 1),
            16 => r.draw(3, 1, 0, 0),
            _ => r.draw_indexed(3, 1, 0, 0, 0),
        }
    }
    r.end_pass(PassEnd::Segment);
    let counts = r.counters;
    drop(r);
    let seen = CARD.with(|c| std::mem::take(&mut c.borrow_mut().1));
    (seen, counts, BINDS.with(Cell::get))
}

#[test]
fn vk_gpu_p99_a_lean_list_leaves_the_same_state_at_every_call() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    // (With one layout for every program, and with one for each push size.)
    for one in [true, false] {
        let w = world_with(dev, if one { "lean-one" } else { "lean-each" }, one);
        let mut cut = w.tri;
        cut.strip_cut = true;
        cut.uav_writes = true;
        let graphics = [w.tri, cut];
        // (The driver never sees it: room words behind two views.)
        let mut rooms = counter_pipeline(&w);
        let part = &mut rooms.push[Stage::Compute as usize];
        (part.root_views, part.user_words) = (2, 1);
        (part.rooms, part.rooms_at) = (0b11, part.base + 20);
        rooms.push_bytes = rooms.push_bytes.max(u32::from(part.base) + 36);
        let compute = [
            rooms,
            counter_pipeline(&w),
            bounded_pipeline(&w, 0),
            bounded_pipeline(&w, 9),
        ];
        let buf = args_buffer(dev);
        let (mut calls, mut binds) = (0, [0; 2]);
        for seed in 1..60u64 {
            let seed = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let on = |lean| record((&w, dev), (&graphics, &compute), buf.buffer, lean, seed);
            let (was, now) = (on(false), on(true));
            assert_eq!(was.0.len(), now.0.len(), "seed {seed:#x}");
            for (i, (a, b)) in was.0.iter().zip(&now.0).enumerate() {
                // The set-2 records lie in chunks of their own.
                assert_eq!(a.0, b.0, "seed {seed:#x} call {i}");
                let strip = |c: &Card| {
                    let mut c = c.clone();
                    for ((_, set), v) in &mut c.sets {
                        if *set == 2 {
                            v.2 = 0;
                        }
                    }
                    c
                };
                assert_eq!(strip(&a.1), strip(&b.1), "seed {seed:#x} call {i} {}", a.0);
            }
            assert_eq!(was.1, now.1, "seed {seed:#x}: the counters");
            calls += was.0.len();
            binds[0] += was.2;
            binds[1] += now.2;
        }
        assert!(calls > 5000, "{calls} calls");
        assert!(binds[1] < binds[0], "fewer vertex buffers bound: {binds:?}");
        dev.free(&buf);
        w.end(dev);
    }
    k.vvl_check().unwrap();
}

#[test]
fn vk_cpu_shadow_reset_for_reuse_clears_all_touched_state() {
    use ash::vk::Handle;
    let mut rooms = rooms::take();
    let mut st = Shadow::new(&mut rooms);
    let mut rv = [RvRec::new(Vec::new()), RvRec::new(Vec::new())];
    let mut wp = WrittenPages::new();

    // Dirty every shadowed field.
    st.pipeline[GFX] = Some(Pipeline {
        pipeline: vk::Pipeline::from_raw(42),
        layout: vk::PipelineLayout::from_raw(7),
        bind_point: vk::PipelineBindPoint::GRAPHICS,
        optimised: true,
        push: Default::default(),
        push_bytes: 64,
        robust: false,
        strip_cut: true,
        uav_writes: true,
        has_dynamic_stride: true,
        uses_ray_query: false,
    });
    st.args.stage(GFX, Stage::Vertex as usize).words[0] = 0x1234;
    st.args.stage(CMP, Stage::Compute as usize).views[2] = 0xDEAD_BEEF;
    st.colors.push(ColorTarget {
        view: vk::ImageView::from_raw(1),
        image: vk::Image::from_raw(2),
        format: vk::Format::R8G8B8A8_UNORM,
        extent: vk::Extent2D {
            width: 64,
            height: 64,
        },
        layers: 1,
        mip: 0,
        first_layer: 0,
    });
    st.viewports.push(vk::Viewport::default());
    st.scissors.push(vk::Rect2D::default());
    st.topology = vk::PrimitiveTopology::LINE_STRIP;
    st.blend = [0.1, 0.2, 0.3, 0.4];
    st.stencil_ref = 9;
    st.depth_bounds = (0.25, 0.75);
    st.index = Some((vk::Buffer::from_raw(3), 16, 256, vk::IndexType::UINT32));
    for slot in [0usize, 5, 17, 31] {
        let v = (vk::Buffer::from_raw(10 + slot as u64), 64, 1024, 32);
        st.vertex[slot] = Some(v);
        st.vertex_args.put(slot, v);
    }
    st.push_whole = [false; 2];
    st.pipe_dirty = [false; 2];
    st.args_dirty = [false; 2];
    st.args_dirty_stages = [0; 2];
    st.vb_strides_valid = false;
    st.push_owner = Some(GFX);
    st.push_memo
        .hold(vk::PipelineLayout::from_raw(7), &[1, 2, 3, 4]);
    st.heap_layout = [Some(vk::PipelineLayout::from_raw(7)); 2];
    st.rv_buf = Some(0x9000);
    st.rv_bound = [Some((vk::PipelineLayout::from_raw(7), 64)); 2];
    st.restart = Some(true);
    st.dirty = 0;

    rv[0].have = true;
    rv[0].ring = 3;
    rv[0].at = 128;
    rv[0].valid = (1 << 0) | (1 << 7) | (1 << 15);
    rv[0].content[0] = (0x1000, 64);
    rv[0].content[7] = (0x2000, 128);
    rv[0].content[15] = (0x3000, 256);
    rv[0].shadow.resize(128, 0xAA);

    wp.add(victory_mem::Range::new(0x10_0000, 0x4000));
    assert!(!wp.is_empty());

    // Reset in place.
    st.reset_for_reuse();
    for r in &mut rv {
        r.reset();
    }
    wp.clear();

    // Verify 100% equivalence to a freshly constructed Shadow / RvRec / WrittenPages.
    assert!(st.pipeline.iter().all(Option::is_none));
    assert!(st.colors.is_empty() && st.depth.is_none());
    assert!(st.viewports.is_empty() && st.scissors.is_empty());
    assert_eq!(st.topology, vk::PrimitiveTopology::TRIANGLE_LIST);
    assert_eq!(st.blend, [1.0; 4]);
    assert_eq!(st.stencil_ref, 0);
    assert_eq!(st.depth_bounds, (0.0, 1.0));
    assert!(st.index.is_none());
    assert!(st.vertex.iter().all(Option::is_none));
    assert_eq!(st.vertex_args.set_mask(), 0);
    assert_eq!(st.push_whole, [true; 2]);
    assert_eq!(st.pipe_dirty, [true; 2]);
    assert_eq!(st.args_dirty, [true; 2]);
    assert_eq!(st.args_dirty_stages, [u8::MAX; 2]);
    assert!(st.vb_strides_valid);
    assert!(st.push_owner.is_none());
    assert!(
        !st.push_memo
            .holds(vk::PipelineLayout::from_raw(7), &[1, 2, 3, 4])
    );
    assert_eq!(st.heap_layout, [None; 2]);
    assert!(st.rv_buf.is_none());
    assert_eq!(st.rv_bound, [None; 2]);
    assert!(st.restart.is_none());
    assert_eq!(st.dirty, D_ALL);
    let fresh_args = StageArgs::default();
    for b in 0..2 {
        for s in 0..6 {
            assert_eq!(st.args[b][s].views, fresh_args.views);
            assert_eq!(st.args[b][s].ranges, fresh_args.ranges);
            assert_eq!(st.args[b][s].words, fresh_args.words);
        }
    }
    assert!(!rv[0].have && rv[0].valid == 0 && rv[0].shadow.is_empty());
    assert!(rv[0].content.iter().all(|&c| c == (0, 0)));
    assert!(wp.is_empty());
}

#[test]
fn vk_cpu_vb_stride_keep_state_machine() {
    use ash::vk::Handle;
    let v0 = (vk::Buffer::from_raw(10), 0, 1024, 32);
    let v1 = (vk::Buffer::from_raw(11), 16, 2048, 64);

    let mut st = Shadow::new(&mut rooms::take());
    st.vertex[0] = Some(v0);
    st.vertex[1] = Some(v1);
    st.vertex_args.put(0, v0);
    st.vertex_args.put(1, v1);
    // Simulate having flushed both slots on an initial dynamic-stride draw.
    st.vertex_args.drain_changed();
    st.dirty = 0;
    assert_eq!(st.vertex_args.set_mask(), 0b11);
    assert_eq!(st.vertex_args.changed_mask(), 0);

    // Dynamic -> Dynamic (keep=true): stays valid, does NOT forget or dirty D_VERTEX.
    st.on_gfx_pipeline_bound(true, true);
    assert!(st.vb_strides_valid);
    assert_eq!(st.vertex_args.changed_mask(), 0);
    assert_eq!(st.dirty & D_VERTEX, 0);

    // Dynamic -> Non-dynamic (keep=true): marks strides invalid, no forget / D_VERTEX yet.
    st.on_gfx_pipeline_bound(false, true);
    assert!(!st.vb_strides_valid);
    assert_eq!(st.vertex_args.changed_mask(), 0);
    assert_eq!(st.dirty & D_VERTEX, 0);

    // Non-dynamic -> Non-dynamic (keep=true): stays invalid, still no forget.
    st.on_gfx_pipeline_bound(false, true);
    assert!(!st.vb_strides_valid);
    assert_eq!(st.vertex_args.changed_mask(), 0);
    assert_eq!(st.dirty & D_VERTEX, 0);

    // Non-dynamic -> Dynamic (keep=true): restores validity AND forgets all set slots
    // with D_VERTEX so their dynamic strides are re-emitted before the draw.
    st.on_gfx_pipeline_bound(true, true);
    assert!(st.vb_strides_valid);
    assert_eq!(st.vertex_args.changed_mask(), 0b11);
    assert_ne!(st.dirty & D_VERTEX, 0);
    st.vertex_args.drain_changed();
    st.dirty = 0;

    // Returning to Dynamic when no vertex buffers are set: restores validity without D_VERTEX.
    let mut empty = Shadow::new(&mut rooms::take());
    empty.dirty = 0;
    empty.on_gfx_pipeline_bound(false, true);
    assert!(!empty.vb_strides_valid);
    empty.on_gfx_pipeline_bound(true, true);
    assert!(empty.vb_strides_valid);
    assert_eq!(empty.vertex_args.changed_mask(), 0);
    assert_eq!(empty.dirty & D_VERTEX, 0);

    // `reemit_all` resets `vb_strides_valid` to true and marks D_VERTEX.
    empty.on_gfx_pipeline_bound(false, true);
    assert!(!empty.vb_strides_valid);
    empty.reemit_all();
    assert!(empty.vb_strides_valid);
    assert_ne!(empty.dirty & D_VERTEX, 0);

    // Escape hatch (`keep=false`): forgets vertex_args on every switch.
    st.on_gfx_pipeline_bound(true, false);
    assert!(st.vb_strides_valid);
    assert_eq!(st.vertex_args.changed_mask(), 0b11);
}

#[test]
fn vk_cpu_args_dirty_stages_matches_full_stage_scan() {
    use ash::vk::Handle;
    let mut rooms = rooms::take();
    let mut st = Shadow::new(&mut rooms);
    let layout = vk::PipelineLayout::from_raw(7);
    let mut push = [crate::shader::pipeline::StagePush::default(); 6];
    // Vertex: base 0, 1 view (0..8), 2 words (8..16)
    push[Stage::Vertex as usize] = crate::shader::pipeline::StagePush {
        base: 0,
        root_views: 1,
        user_words: 2,
        bounded: 0,
        rooms: 0,
        rooms_at: 0,
    };
    // Pixel: base 16, 1 view (16..24), 2 words (24..32)
    push[Stage::Pixel as usize] = crate::shader::pipeline::StagePush {
        base: 16,
        root_views: 1,
        user_words: 2,
        bounded: 0,
        rooms: 0,
        rooms_at: 0,
    };
    let p = Pipeline {
        pipeline: vk::Pipeline::from_raw(1),
        layout,
        bind_point: vk::PipelineBindPoint::GRAPHICS,
        optimised: true,
        push,
        push_bytes: 32,
        robust: false,
        strip_cut: false,
        uav_writes: false,
        has_dynamic_stride: true,
        uses_ray_query: false,
    };
    st.pipeline[GFX] = Some(p);
    st.facts[GFX] = lean::Facts::of(&p, false);
    st.args.stage(GFX, Stage::Vertex as usize).views[0] = 0x1122_3344_5566_7788;
    st.args.stage(GFX, Stage::Vertex as usize).words[..2].copy_from_slice(&[10, 20]);
    st.args.stage(GFX, Stage::Pixel as usize).views[0] = 0x99AA_BBCC_DDEE_FF00;
    st.args.stage(GFX, Stage::Pixel as usize).words[..2].copy_from_slice(&[30, 40]);

    // Build initial full 32B block and hold it in push_memo.
    let build_full = |st: &Shadow, p: &Pipeline| -> [u8; 32] {
        let mut buf = [0u8; 32];
        for s in [Stage::Vertex as usize, Stage::Pixel as usize] {
            let sp = &p.push[s];
            let part = &st.args[GFX][s];
            let base = usize::from(sp.base);
            buf[base..base + 8].copy_from_slice(&part.views[0].to_le_bytes());
            buf[base + 8..base + 12].copy_from_slice(&part.words[0].to_le_bytes());
            buf[base + 12..base + 16].copy_from_slice(&part.words[1].to_le_bytes());
        }
        buf
    };
    let initial = build_full(&st, &p);
    st.push_memo.hold(layout, &initial);
    st.push_owner = Some(GFX);
    st.push_whole[GFX] = false;
    st.args_dirty[GFX] = false;
    st.args_dirty_stages[GFX] = 0;

    // Modify ONLY Pixel word 1 -> only Stage::Pixel bit is dirty; Vertex is skipped.
    st.args.stage(GFX, Stage::Pixel as usize).words[1] = 999;
    st.args_dirty[GFX] = true;
    st.args_dirty_stages[GFX] |= 1 << (Stage::Pixel as usize);

    let mut filtered_parts = st.facts[GFX].parts & st.args_dirty_stages[GFX];
    assert_eq!(filtered_parts, 1 << (Stage::Pixel as usize));
    let held = st.push_memo.held(layout, 32).unwrap();
    while filtered_parts != 0 {
        let s = filtered_parts.trailing_zeros() as usize;
        filtered_parts &= filtered_parts - 1;
        let sp = &p.push[s];
        let part = &st.args[GFX][s];
        let base = usize::from(sp.base);
        held[base..base + 8].copy_from_slice(&part.views[0].to_le_bytes());
        held[base + 8..base + 12].copy_from_slice(&part.words[0].to_le_bytes());
        held[base + 12..base + 16].copy_from_slice(&part.words[1].to_le_bytes());
    }
    let expected = build_full(&st, &p);
    assert_eq!(st.push_memo.held(layout, 32).unwrap(), &expected);
}
