//! The card tests' pipelines, targets and draws.

use super::*;

// --- P5b on the card ------------------------------------------------------------------------

pub(super) fn put(buf: &mut [u8], at: usize, v: u32) {
    buf[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

pub(super) fn words(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A stream of subobjects, each `(type, offset of its data, data)` in a slot of the size
/// the title's streams give it.
fn stream_of(subs: &[(u32, usize, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    for (kind, at, data) in subs {
        let (len, _) = crate::pipeline::subobject(*kind).expect("a sized subobject");
        let mut s = vec![0u8; len];
        s[..4].copy_from_slice(&kind.to_le_bytes());
        s[*at..*at + data.len()].copy_from_slice(data);
        out.extend(s);
    }
    out
}

/// A shader subobject's data: the bytecode's pointer and size.
fn bytecode(code: &[u8]) -> Vec<u8> {
    let mut d = (code.as_ptr() as u64).to_le_bytes().to_vec();
    d.extend((code.len() as u64).to_le_bytes());
    d
}

/// D3D12_BLEND_DESC with the defaults in all eight targets (blending off, all channels).
fn blend_default() -> Vec<u8> {
    let mut b = vec![0u8; 328];
    for i in 0..8 {
        let at = 8 + i * 40;
        for (field, v) in [(8, 2), (12, 1), (16, 1), (20, 2), (24, 1), (28, 1), (32, 4)] {
            put(&mut b, at + field, v);
        }
        b[at + 36] = 0xf;
    }
    b
}

/// D3D12_DEPTH_STENCIL_DESC1 with the depth and stencil tests off.
fn depth_off() -> Vec<u8> {
    let mut b = vec![0u8; 56];
    put(&mut b, 8, 4);
    b[16] = 0xff;
    b[17] = 0xff;
    for face in 0..2 {
        for (k, v) in [1u32, 1, 1, 8].into_iter().enumerate() {
            put(&mut b, 20 + face * 16 + k * 4, v);
        }
    }
    b
}

/// The translation of a stage of `dxil` whose user data are root constants: `user_data`
/// is `(root slot, dword)` per user-data word, in order.
fn translated_stage(stage: HwStage, dxil: Vec<u8>, user_data: &[(u8, u32)]) -> Translated {
    Translated {
        host: HostShader {
            stage,
            dxil,
            user_data: user_data
                .iter()
                .enumerate()
                .map(|(i, &(slot, dword))| user(i as u32, slot, RootType::Constants, dword))
                .collect(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            record_srvs: Vec::new(),
            half_views: Vec::new(),
        },
        used: Vec::new(),
        stores: true,
    }
}

/// The graphics pipeline the title makes of the triangle shaders: no culling, no depth,
/// no blending, a triangle list declared into one RGBA8 target. Root constants: slot 0
/// is the vertex shader's `ud.x` (0: covers all, 1: the top half), slot 1 the pixel
/// shader's colour (four floats as bits).
pub(super) fn triangle_pso(tag: &str) -> This {
    triangle_pso_into(tag, 1)
}

/// [`triangle_pso`] declared into `count` targets (0: none, a pipeline that only
/// writes UAVs as far as the targets go).
pub(super) fn triangle_pso_into(tag: &str, count: u32) -> This {
    let vs = format!("p5 test container: triangle vertex {tag}").into_bytes();
    let ps = format!("p5 test container: triangle pixel {tag}").into_bytes();
    prime_translation(
        "vertex",
        &vs,
        translated_stage(HwStage::Vs, hex(VS_TRI), &[(0, 0)]),
    );
    prime_translation(
        "pixel",
        &ps,
        translated_stage(
            HwStage::Ps,
            hex(PS_COLOR),
            &[(1, 0), (1, 1), (1, 2), (1, 3)],
        ),
    );
    let raster = words(&[3, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0]);
    let mut targets = words(&[28, 0, 0, 0, 0, 0, 0, 0]);
    targets.extend(count.to_le_bytes());
    let stream = stream_of(&[
        (1, 8, bytecode(&vs)),
        (2, 8, bytecode(&ps)),
        (8, 4, blend_default()),
        (9, 4, u32::MAX.to_le_bytes().to_vec()),
        (10, 4, raster),
        (21, 4, depth_off()),
        (14, 4, 3u32.to_le_bytes().to_vec()),
        (15, 4, targets),
        (16, 4, 0u32.to_le_bytes().to_vec()),
        (17, 4, words(&[1, 0])),
    ]);
    let desc = StreamDesc {
        size: stream.len(),
        stream: stream.as_ptr(),
    };
    let mut p: This = std::ptr::null();
    assert_eq!(
        create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
        S_OK
    );
    p
}

/// A committed 64 x 64 render target texture of DXGI `format` (the title's
/// `CreateCommittedResource`, the description's words).
pub(super) fn render_target(format: u32) -> This {
    let heap: [u32; 5] = [1, 0, 0, 0, 0];
    let mut desc = [0u32; 14];
    desc[0] = 3; // 2-D
    desc[4] = 64; // width (low word of 64 bits)
    desc[6] = 64; // height
    desc[7] = 1 | 1 << 16; // one slice, one mip
    desc[8] = format;
    desc[9] = 1; // samples
    desc[12] = 1; // allow render target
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

/// `CreateRenderTargetView` of `resource` at a descriptor slot of ours (`words`: the
/// description, none: the whole texture in its own format); returns the slot's handle.
pub(super) fn make_rtv(resource: This, words: Option<[u32; 6]>, slot_memory: &mut Vec<u8>) -> u64 {
    slot_memory.resize(256, 0);
    let handle = slot_memory.as_mut_ptr() as u64;
    slot::<extern "system" fn(This, This, *const [u32; 6], u64)>(dev(), 0xa0)(
        dev(),
        resource,
        words.as_ref().map_or(std::ptr::null(), std::ptr::from_ref),
        handle,
    );
    handle
}

pub(super) fn set_targets(l: This, handle: &u64) {
    slot::<extern "system" fn(This, u32, *const u64, i32, *const u64)>(l, 0x190)(
        l,
        1,
        handle,
        0,
        std::ptr::null(),
    );
}
pub(super) fn set_topology(l: This, topology: u32) {
    slot::<extern "system" fn(This, u32)>(l, 0xa0)(l, topology);
}
pub(super) fn set_viewport(l: This, v: [f32; 6]) {
    slot::<extern "system" fn(This, u32, *const [f32; 6])>(l, 0xa8)(l, 1, &v);
}
pub(super) fn set_scissor(l: This, r: [i32; 4]) {
    slot::<extern "system" fn(This, u32, *const [i32; 4])>(l, 0xb0)(l, 1, &r);
}
fn graphics_constants(l: This, root: u32, values: &[u32]) {
    slot::<extern "system" fn(This, u32, u32, *const u32, u32)>(l, 0x140)(
        l,
        root,
        values.len() as u32,
        values.as_ptr(),
        0,
    );
}
fn draw(l: This, vertices: u32) {
    slot::<extern "system" fn(This, u32, u32, u32, u32)>(l, 0x60)(l, vertices, 1, 0, 0);
}

/// The colour as the pixel shader's user data.
pub(super) fn color(r: f32, g: f32, b: f32, a: f32) -> [u32; 4] {
    [r.to_bits(), g.to_bits(), b.to_bits(), a.to_bits()]
}

/// Draws into the bound target: a triangle over all of it in `under`, then one over its
/// top half in `over`.
pub(super) fn two_triangles(l: This, under: [u32; 4], over: [u32; 4]) {
    for (variant, colour) in [(0, under), (1, over)] {
        graphics_constants(l, 0, &[variant]);
        graphics_constants(l, 1, &colour);
        draw(l, 3);
    }
}

/// Draws a triangle over all of the bound target in `colour`.
pub(super) fn full_triangle(l: This, colour: [u32; 4]) {
    graphics_constants(l, 0, &[0]);
    graphics_constants(l, 1, &colour);
    draw(l, 3);
}

/// The 64 x 64 texels of `resource`'s vk texture, read back by a copy once the card is
/// idle (the images rest in GENERAL).
pub(super) fn read_back(b: &Backend, resource: This) -> Vec<u8> {
    let vt = crate::vk_tex::global()
        .lookup(&TexKey::Resource(resource as usize))
        .expect("the resource has its vk texture");
    let image = vt.texture().image;
    let dev = &b.dev;
    let len = 64 * 64 * 4;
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
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: 64,
                height: 64,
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

/// The four bytes of texel (`x`, `y`).
pub(super) fn texel(image: &[u8], x: usize, y: usize) -> [u8; 4] {
    let at = (y * 64 + x) * 4;
    [image[at], image[at + 1], image[at + 2], image[at + 3]]
}

/// The pipeline the title makes for the rectangle shaders: vertices of 24 bytes (POSITION
/// float3 at 0, COLOR RGBA8 at 12, TEXCOORD float2 at 16) in slot 0, no culling, no depth,
/// no blending, `topology_type` declared (19: the console's rectangles; 3: triangles), one
/// RGBA8 target.
fn rect_pso(tag: &str, topology_type: u32) -> This {
    let vs = format!("r1z4 test container: rect vertex {tag}").into_bytes();
    let ps = format!("r1z4 test container: rect pixel {tag}").into_bytes();
    prime_translation(
        "vertex",
        &vs,
        translated_stage(HwStage::Vs, hex(VS_RECT), &[]),
    );
    prime_translation(
        "pixel",
        &ps,
        translated_stage(HwStage::Ps, hex(PS_RECT), &[]),
    );
    // {name, index, format, slot, offset, class, step rate} of 32 bytes each.
    static NAMES: [&[u8]; 3] = [b"POSITION\0", b"COLOR\0", b"TEXCOORD\0"];
    let elements: Vec<u8> = [(0u32, 6u32, 0u32), (0, 28, 12), (0, 16, 16)]
        .iter()
        .zip(NAMES)
        .flat_map(|(&(index, format, offset), name)| {
            let mut e = (name.as_ptr() as u64).to_le_bytes().to_vec();
            e.extend(words(&[index, format, 0, offset, 0, 0]));
            e
        })
        .collect();
    // The layout subobject: the elements' pointer and their count (at +8 and +16).
    let mut layout = (elements.as_ptr() as u64).to_le_bytes().to_vec();
    layout.extend(3u32.to_le_bytes());
    let raster = words(&[3, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0]);
    let mut targets = words(&[28, 0, 0, 0, 0, 0, 0, 0]);
    targets.extend(1u32.to_le_bytes());
    let stream = stream_of(&[
        (1, 8, bytecode(&vs)),
        (2, 8, bytecode(&ps)),
        (8, 4, blend_default()),
        (9, 4, u32::MAX.to_le_bytes().to_vec()),
        (10, 4, raster),
        (21, 4, depth_off()),
        (12, 8, layout),
        (14, 4, topology_type.to_le_bytes().to_vec()),
        (15, 4, targets),
        (16, 4, 0u32.to_le_bytes().to_vec()),
        (17, 4, words(&[1, 0])),
    ]);
    let desc = StreamDesc {
        size: stream.len(),
        stream: stream.as_ptr(),
    };
    let mut p: This = std::ptr::null();
    assert_eq!(
        create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
        S_OK
    );
    // The description's element array and names are read at creation.
    drop(elements);
    p
}

/// `IASetVertexBuffers` of one view.
fn set_vertex_buffer(l: This, slot_index: u32, address: u64, size: u32, stride: u32) {
    let view = VertexView {
        address,
        size,
        stride,
    };
    slot::<extern "system" fn(This, u32, u32, *const VertexView)>(l, 0x180)(
        l, slot_index, 1, &view,
    );
}

/// The three vertices of a rectangle that covers the whole target: top left, bottom left,
/// bottom right; the implied fourth is the top right, `v0 + v2 - v1`. Per vertex:
/// position (x, y, 0), RGBA8 colour, texture coordinates.
/// Colour R is 1 - s and G is t, the texture coordinates are (s, 1 - t), where s and t are
/// the fractions across and down the target: every attribute is linear over it, so the
/// fourth vertex's values are `v0 + v2 - v1` of each.
fn rect_vertices() -> Vec<u32> {
    let vertex = |x: f32, y: f32, rgba: [u8; 4], u: f32, v: f32| {
        [
            x.to_bits(),
            y.to_bits(),
            0f32.to_bits(),
            u32::from_le_bytes(rgba),
            u.to_bits(),
            v.to_bits(),
        ]
    };
    [
        vertex(-1.0, 1.0, [255, 0, 0, 255], 0.0, 1.0),
        vertex(-1.0, -1.0, [255, 255, 0, 255], 0.0, 0.0),
        vertex(1.0, -1.0, [0, 255, 0, 255], 1.0, 0.0),
    ]
    .concat()
}

/// Draws three vertices of [`rect_vertices`] as a rectangle list (IA topology 17) with a
/// pipeline of `topology_type`, and checks that every texel of the target is the
/// interpolant of the rectangle's four corners, the fourth included: the texel is
/// (1 - s, t, s, 1 - t) in RGBA, s and t the fractions of the texel centre.
pub(super) fn check_rect_draw(name: &str, topology_type: u32) {
    let b = backend();
    let (rt, mut rtv_memory) = (render_target(28), Vec::new());
    let handle = make_rtv(rt, Some([28, 4, 0, 0, 0, 0]), &mut rtv_memory);
    let pso = rect_pso(name, topology_type);
    let at = title() + 0x40000;
    put_words(at, &rect_vertices());
    let a = allocator();
    let l = new_list(a, pso);
    let before = counts();
    let rects = |c: C| COUNTS[c as usize].load(Relaxed);
    let (draws, lost) = (
        rects(C::RectDraws),
        rects(C::RectLostTitleGs) + rects(C::RectLostNoStage) + rects(C::RectLostOther),
    );
    set_targets(l, &handle);
    set_viewport(l, [0.0, 0.0, 64.0, 64.0, 0.0, 1.0]);
    set_scissor(l, [0, 0, 64, 64]);
    set_topology(l, RECTANGLES);
    set_vertex_buffer(l, 0, at as u64, 72, 24);
    set_pipeline(l, pso);
    draw(l, 3);
    assert_eq!(close(l), S_OK);
    run(&[l]);
    let image = read_back(b, rt);
    let mut worst = 0i32;
    for y in 0..64usize {
        for x in 0..64usize {
            let (s, t) = ((x as f32 + 0.5) / 64.0, (y as f32 + 0.5) / 64.0);
            let want = [1.0 - s, t, s, 1.0 - t].map(|c| (c * 255.0).round() as i32);
            let got = texel(&image, x, y).map(i32::from);
            for c in 0..4 {
                worst = worst.max((got[c] - want[c]).abs());
            }
            assert!(
                (0..4).all(|c| (got[c] - want[c]).abs() <= 4),
                "{name}: texel ({x}, {y}) is {got:?}, not {want:?}"
            );
        }
    }
    eprintln!("{name}: all 4096 texels within {worst} of the rectangle's interpolants");
    let after = counts();
    assert_eq!(after.draws - before.draws, 1);
    assert_eq!(after.skipped, before.skipped, "nothing skipped");
    assert_eq!(after.target_failures, before.target_failures);
    assert_eq!(
        rects(C::RectDraws) - draws,
        1,
        "one rectangle-list draw counted"
    );
    assert_eq!(
        rects(C::RectLostTitleGs) + rects(C::RectLostNoStage) + rects(C::RectLostOther),
        lost,
        "none lost"
    );
    for o in [l, a, pso, rt] {
        assert_eq!(release(o), 0);
    }
    vvl_clean();
}
