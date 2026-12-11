//! Wave 18A: the depth twins' copies with no buffer between, on the card:
//! maintenance8's direct copies (D16 <-> R16, D32S8's depth <-> R32 and
//! stencil <-> R8) and the D24 programs (`twin_copy`), each bit-exact both
//! ways (the D24 programs: a 16-bit value round-trips exactly, the stencil
//! plane is untouched).

use super::*;

/// The D24 value of a 16-bit depth (`programs::DEPTH24`'s `to24`).
fn to24(c: u32) -> u32 {
    c * 256 + (c + 128) / 257
}

/// The 16-bit value of a D24 one (`programs::DEPTH24`'s `to16`).
fn to16(d: u32) -> u32 {
    ((u64::from(d & 0xff_ffff) * 65535 + 8_388_607) / 16_777_215) as u32
}

/// A device-local image of `format`, `w` x `h`, `layers` layers, in GENERAL
/// (zeroed).
fn image(
    dev: &Device,
    format: vk::Format,
    (w, h, layers): (u32, u32, u32),
    usage: vk::ImageUsageFlags,
) -> (vk::Image, vk::DeviceMemory) {
    let d = &dev.device;
    let ci = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D {
            width: w,
            height: h,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(layers)
        .samples(vk::SampleCountFlags::TYPE_1)
        .usage(usage | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST);
    // SAFETY: valid create infos; the caller destroys them.
    let (img, mem) = unsafe {
        let img = d.create_image(&ci, None).unwrap();
        let req = d.get_image_memory_requirements(img);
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
        d.bind_image_memory(img, mem, 0).unwrap();
        (img, mem)
    };
    let prelude = crate::sync::Prelude::default();
    prelude.add_image(img, crate::tex::image_aspect(format), true);
    dev.once(|cb| prelude.record(d, cb)).unwrap();
    (img, mem)
}

fn drop_image(dev: &Device, (img, mem): (vk::Image, vk::DeviceMemory)) {
    // SAFETY: idle (the lists were waited for); ours.
    unsafe {
        dev.device.destroy_image(img, None);
        dev.device.free_memory(mem, None);
    }
}

/// A buffer <-> image region of `aspect`, layer `layer`, at `at`.
fn region(
    at: u64,
    aspect: vk::ImageAspectFlags,
    layer: u32,
    (w, h): (u32, u32),
) -> vk::BufferImageCopy2<'static> {
    vk::BufferImageCopy2::default()
        .buffer_offset(at)
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(aspect)
                .base_array_layer(layer)
                .layer_count(1),
        )
        .image_extent(vk::Extent3D {
            width: w,
            height: h,
            depth: 1,
        })
}

/// An image <-> image region of layer `layer`, `src` aspect into `dst`.
fn copy(
    src: vk::ImageAspectFlags,
    dst: vk::ImageAspectFlags,
    layer: u32,
    (w, h): (u32, u32),
) -> vk::ImageCopy2<'static> {
    let at = |a| {
        vk::ImageSubresourceLayers::default()
            .aspect_mask(a)
            .base_array_layer(layer)
            .layer_count(1)
    };
    vk::ImageCopy2::default()
        .src_subresource(at(src))
        .dst_subresource(at(dst))
        .extent(vk::Extent3D {
            width: w,
            height: h,
            depth: 1,
        })
}

/// `n` 16-bit values packed two to a word.
fn pack16(v: &[u32]) -> Vec<u32> {
    v.chunks(2)
        .map(|c| (c[0] & 0xffff) | (c.get(1).copied().unwrap_or(0) << 16))
        .collect()
}

fn unpack16(w: &[u32], n: usize) -> Vec<u32> {
    (0..n)
        .map(|i| (w[i / 2] >> ((i % 2) * 16)) & 0xffff)
        .collect()
}

fn pack8(v: &[u32]) -> Vec<u32> {
    v.chunks(4)
        .map(|c| {
            c.iter()
                .enumerate()
                .fold(0u32, |a, (i, &b)| a | ((b & 0xff) << (i * 8)))
        })
        .collect()
}

fn unpack8(w: &[u32], n: usize) -> Vec<u32> {
    (0..n).map(|i| (w[i / 4] >> ((i % 4) * 8)) & 0xff).collect()
}

/// maintenance8: D16 (two layers) into R16 and back, D32S8's depth plane
/// into R32 and back, its stencil plane into R8 and back, each one
/// `vkCmdCopyImage` with no buffer, bit for bit (VVL clean with the feature
/// on). Skipped on a device without maintenance8.
#[test]
fn vk_gpu_maint8_copies_depth_and_stencil_planes_with_their_colour_twins() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    if !dev.has_maintenance8() {
        eprintln!("SKIPPED (no VK_KHR_maintenance8)");
        return;
    }
    let w = world(dev, "maint8-twin");
    let _ = k.vvl_check();
    const TW: u32 = 24;
    const TH: u32 = 10;
    let n = (TW * TH) as usize;
    let size = (TW, TH);
    let d16 = image(
        dev,
        vk::Format::D16_UNORM,
        (TW, TH, 2),
        vk::ImageUsageFlags::empty(),
    );
    let r16 = image(
        dev,
        vk::Format::R16_UNORM,
        (TW, TH, 2),
        vk::ImageUsageFlags::STORAGE,
    );
    let ds = image(
        dev,
        vk::Format::D32_SFLOAT_S8_UINT,
        (TW, TH, 1),
        vk::ImageUsageFlags::empty(),
    );
    let r32 = image(
        dev,
        vk::Format::R32_SFLOAT,
        (TW, TH, 1),
        vk::ImageUsageFlags::STORAGE,
    );
    let r8 = image(
        dev,
        vk::Format::R8_UNORM,
        (TW, TH, 1),
        vk::ImageUsageFlags::STORAGE,
    );
    let src = dev
        .buffer(
            1 << 16,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            host(),
        )
        .unwrap();
    let dst = dev
        .buffer(
            1 << 16,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            host(),
        )
        .unwrap();
    // Layout of both buffers (words): D16 layer 0 at 0, layer 1 at 1024,
    // D32 at 2048, S8 at 4096.
    let (l0, l1, dz, st) = (0usize, 1024usize, 2048usize, 4096usize);
    let a16: Vec<u32> = (0..n as u32).map(|i| (i * 2654 + 17) & 0xffff).collect();
    let b16: Vec<u32> = (0..n as u32).map(|i| (i * 977 + 40001) & 0xffff).collect();
    let z: Vec<u32> = (0..n as u32)
        .map(|i| (i as f32 / (n as f32 + 3.0)).to_bits())
        .collect();
    let s8: Vec<u32> = (0..n as u32).map(|i| (i * 13 + 5) & 0xff).collect();
    {
        let wd = src.words();
        wd[l0..l0 + n / 2].copy_from_slice(&pack16(&a16));
        wd[l1..l1 + n / 2].copy_from_slice(&pack16(&b16));
        wd[dz..dz + n].copy_from_slice(&z);
        wd[st..st + n / 4].copy_from_slice(&pack8(&s8));
    }
    use vk::ImageAspectFlags as A;
    let at = |words: usize| (words * 4) as u64;
    // Into the depth texture through a buffer (the test's setup), then
    // into the twins by direct copies, then the twins out.
    let mut r = w.recorder(dev);
    r.copy_buffer_to_image(
        d16.0,
        src.buffer,
        &[
            region(at(l0), A::DEPTH, 0, size),
            region(at(l1), A::DEPTH, 1, size),
        ],
    );
    r.copy_buffer_to_image(
        ds.0,
        src.buffer,
        &[
            region(at(dz), A::DEPTH, 0, size),
            region(at(st), A::STENCIL, 0, size),
        ],
    );
    r.full_barrier();
    r.copy_image(
        r16.0,
        d16.0,
        &[
            copy(A::DEPTH, A::COLOR, 0, size),
            copy(A::DEPTH, A::COLOR, 1, size),
        ],
    );
    r.copy_image(r32.0, ds.0, &[copy(A::DEPTH, A::COLOR, 0, size)]);
    r.copy_image(r8.0, ds.0, &[copy(A::STENCIL, A::COLOR, 0, size)]);
    r.full_barrier();
    r.copy_image_to_buffer(
        dst.buffer,
        r16.0,
        &[
            region(at(l0), A::COLOR, 0, size),
            region(at(l1), A::COLOR, 1, size),
        ],
    );
    r.copy_image_to_buffer(dst.buffer, r32.0, &[region(at(dz), A::COLOR, 0, size)]);
    r.copy_image_to_buffer(dst.buffer, r8.0, &[region(at(st), A::COLOR, 0, size)]);
    w.run(dev, r.finish().unwrap());
    {
        let o = dst.words();
        assert_eq!(unpack16(&o[l0..], n), a16, "D16 layer 0 into R16");
        assert_eq!(unpack16(&o[l1..], n), b16, "D16 layer 1 into R16");
        assert_eq!(&o[dz..dz + n], &z[..], "D32 into R32");
        assert_eq!(unpack8(&o[st..], n), s8, "S8 into R8");
    }
    // New values into the twins, back into the depth texture by direct
    // copies, then the depth planes out through their aspects.
    let c16: Vec<u32> = (0..n as u32).map(|i| (i * 31 + 7) & 0xffff).collect();
    let y: Vec<u32> = (0..n as u32)
        .map(|i| (1.0 - i as f32 / (n as f32 + 9.0)).to_bits())
        .collect();
    let t8: Vec<u32> = (0..n as u32)
        .map(|i| 255u32.wrapping_sub(i * 3) & 0xff)
        .collect();
    {
        let wd = src.words();
        wd[l0..l0 + n / 2].copy_from_slice(&pack16(&c16));
        wd[l1..l1 + n / 2].copy_from_slice(&pack16(&a16));
        wd[dz..dz + n].copy_from_slice(&y);
        wd[st..st + n / 4].copy_from_slice(&pack8(&t8));
        dst.words()[..8192].fill(0);
    }
    let mut r = w.recorder(dev);
    r.copy_buffer_to_image(
        r16.0,
        src.buffer,
        &[
            region(at(l0), A::COLOR, 0, size),
            region(at(l1), A::COLOR, 1, size),
        ],
    );
    r.copy_buffer_to_image(r32.0, src.buffer, &[region(at(dz), A::COLOR, 0, size)]);
    r.copy_buffer_to_image(r8.0, src.buffer, &[region(at(st), A::COLOR, 0, size)]);
    r.full_barrier();
    r.copy_image(
        d16.0,
        r16.0,
        &[
            copy(A::COLOR, A::DEPTH, 0, size),
            copy(A::COLOR, A::DEPTH, 1, size),
        ],
    );
    r.copy_image(ds.0, r32.0, &[copy(A::COLOR, A::DEPTH, 0, size)]);
    r.copy_image(ds.0, r8.0, &[copy(A::COLOR, A::STENCIL, 0, size)]);
    r.full_barrier();
    r.copy_image_to_buffer(
        dst.buffer,
        d16.0,
        &[
            region(at(l0), A::DEPTH, 0, size),
            region(at(l1), A::DEPTH, 1, size),
        ],
    );
    r.copy_image_to_buffer(
        dst.buffer,
        ds.0,
        &[
            region(at(dz), A::DEPTH, 0, size),
            region(at(st), A::STENCIL, 0, size),
        ],
    );
    w.run(dev, r.finish().unwrap());
    {
        let o = dst.words();
        assert_eq!(unpack16(&o[l0..], n), c16, "R16 back into D16 layer 0");
        assert_eq!(unpack16(&o[l1..], n), a16, "R16 back into D16 layer 1");
        assert_eq!(&o[dz..dz + n], &y[..], "R32 back into D32");
        assert_eq!(unpack8(&o[st..], n), t8, "R8 back into S8");
    }
    dev.free(&src);
    dev.free(&dst);
    for i in [d16, r16, ds, r32, r8] {
        drop_image(dev, i);
    }
    w.end(dev);
    k.vvl_check().unwrap();
}

/// The D24 programs: a D24S8 texture's depth plane (D24 values of 16-bit
/// ones, and raw rasterised-style values) into an R16 twin by one dispatch,
/// new twin values back by one draw, and into the twin again: the 16-bit
/// values round-trip exactly, a raw D24 value lands within one unit of the
/// integer conversion, the D24 values written back are within one unit of
/// `to24`, and the stencil plane keeps every byte. Odd sizes (not a
/// multiple of the 8x8 groups), layer 1 of two.
#[test]
fn vk_gpu_twin_programs_round_trip_a_d24_plane_and_keep_its_stencil() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let w = world(dev, "twin-d24");
    let _ = k.vvl_check();
    const TW: u32 = 37;
    const TH: u32 = 19;
    let n = (TW * TH) as usize;
    let size = (TW, TH);
    let extent = vk::Extent2D {
        width: TW,
        height: TH,
    };
    let layer = 1;
    let r = w.recorder(dev);
    let ok = r.twin_programs_ok(false) && r.twin_programs_ok(true);
    w.run(dev, r.finish().unwrap());
    if !ok {
        eprintln!("SKIPPED (no push descriptors or no twin programs)");
        w.end(dev);
        return;
    }
    let depth_format = vk::Format::D24_UNORM_S8_UINT;
    let twin_format = vk::Format::R16_UNORM;
    let ds = image(
        dev,
        depth_format,
        (TW, TH, 2),
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
    );
    let tw = image(
        dev,
        twin_format,
        (TW, TH, 2),
        vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
    );
    let bufs = || {
        dev.buffer(
            1 << 16,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            host(),
        )
        .unwrap()
    };
    let (src, dst) = (bufs(), bufs());
    // Words: depth at 0, stencil at 4096, twin at 6144.
    let (dz, st, tz) = (0usize, 4096usize, 6144usize);
    // Even texels: D24 values of 16-bit ones; odd texels: raw 24-bit values
    // (as a rasteriser leaves them), the edges among them.
    let c: Vec<u32> = (0..n as u32)
        .map(|i| match i {
            0 => 0,
            1 => 0xff_ffff,
            2 => 0xffff,
            _ => (i.wrapping_mul(2_654_435_761) >> 8) & 0xffff,
        })
        .collect();
    let d24: Vec<u32> = (0..n)
        .map(|i| {
            if i % 2 == 0 {
                to24(c[i])
            } else if i == 1 {
                0xff_ffff
            } else {
                (i as u32).wrapping_mul(2_246_822_519) >> 8
            }
        })
        .collect();
    let s8: Vec<u32> = (0..n as u32).map(|i| (i * 29 + 3) & 0xff).collect();
    {
        let wd = src.words();
        wd[dz..dz + n].copy_from_slice(&d24);
        wd[st..st + n.div_ceil(4)].copy_from_slice(&pack8(&s8));
    }
    use vk::ImageAspectFlags as A;
    let at = |words: usize| (words * 4) as u64;
    let mut r = w.recorder(dev);
    r.copy_buffer_to_image(
        ds.0,
        src.buffer,
        &[
            region(at(dz), A::DEPTH, layer, size),
            region(at(st), A::STENCIL, layer, size),
        ],
    );
    r.full_barrier();
    assert!(r.depth_into_twin(ds.0, depth_format, tw.0, twin_format, 0, layer, extent));
    r.full_barrier();
    r.copy_image_to_buffer(dst.buffer, tw.0, &[region(at(tz), A::COLOR, layer, size)]);
    w.run(dev, r.finish().unwrap());
    let got = unpack16(&dst.words()[tz..], n);
    let mut off = 0;
    for i in 0..n {
        let want = to16(d24[i]);
        if i % 2 == 0 {
            assert_eq!(
                got[i], c[i],
                "texel {i}: a 16-bit value's D24 into the twin"
            );
        } else {
            assert!(
                got[i].abs_diff(want) <= 1,
                "texel {i}: raw D24 {:#x} gave {} (integer conversion {want})",
                d24[i],
                got[i]
            );
            off += u32::from(got[i] != want);
        }
    }
    eprintln!(
        "raw D24 values off the integer conversion by one: {off} of {}",
        n / 2
    );
    // New 16-bit values into the twin, back into the depth plane by the
    // draw, then both planes out and the twin filled again from the depth.
    let e16: Vec<u32> = (0..n as u32)
        .map(|i| match i {
            0 => 0xffff,
            1 => 0,
            _ => (i * 40_503 + 11) & 0xffff,
        })
        .collect();
    {
        let wd = src.words();
        wd[tz..tz + n.div_ceil(2)].copy_from_slice(&pack16(&e16));
        // Zeros to clear the twin's layer with (below).
        wd[st + 512..st + 512 + n.div_ceil(2)].fill(0);
        dst.words()[..8192].fill(0);
    }
    let mut r = w.recorder(dev);
    r.copy_buffer_to_image(tw.0, src.buffer, &[region(at(tz), A::COLOR, layer, size)]);
    r.full_barrier();
    assert!(r.twin_into_depth(
        ds.0,
        depth_format,
        tw.0,
        twin_format,
        0,
        layer,
        extent,
        true
    ));
    r.full_barrier();
    r.copy_image_to_buffer(
        dst.buffer,
        ds.0,
        &[
            region(at(dz), A::DEPTH, layer, size),
            region(at(st), A::STENCIL, layer, size),
        ],
    );
    // Clear the twin's layer, then into it again from the depth plane.
    r.copy_buffer_to_image(
        tw.0,
        src.buffer,
        &[region(at(st + 512), A::COLOR, layer, size)],
    );
    r.full_barrier();
    assert!(r.depth_into_twin(ds.0, depth_format, tw.0, twin_format, 0, layer, extent));
    r.full_barrier();
    r.copy_image_to_buffer(dst.buffer, tw.0, &[region(at(tz), A::COLOR, layer, size)]);
    w.run(dev, r.finish().unwrap());
    let o = dst.words();
    let back: Vec<u32> = o[dz..dz + n].iter().map(|d| d & 0xff_ffff).collect();
    let mut exact = 0;
    for i in 0..n {
        assert!(
            back[i].abs_diff(to24(e16[i])) <= 1,
            "texel {i}: {} written back as {:#x}, to24 {:#x}",
            e16[i],
            back[i],
            to24(e16[i])
        );
        assert_eq!(
            to16(back[i]),
            e16[i],
            "texel {i}: the 16-bit value survives"
        );
        exact += u32::from(back[i] == to24(e16[i]));
    }
    eprintln!("D24 values written back equal to to24: {exact} of {n}");
    assert_eq!(unpack8(&o[st..], n), s8, "the stencil plane is untouched");
    assert_eq!(
        unpack16(&o[tz..], n),
        e16,
        "the twin values round-trip through the depth plane"
    );
    dev.free(&src);
    dev.free(&dst);
    drop_image(dev, ds);
    drop_image(dev, tw);
    w.end(dev);
    k.vvl_check().unwrap();
}

/// Wave 19A: `depth_to_depth` (r1z2 bit 2) copies one depth plane into
/// another of a format that stores depth alike, by a draw: D32S8 -> D32 and
/// D32 -> D32S8 (layer 1, at offsets, odd sizes, 0, 1 and tiny values among
/// them); every copied texel bit for bit, the texels outside the box and
/// the destination's stencil plane untouched (VVL clean). (`vkCmdCopyImage`
/// between the two formats copied the D32S8 texels raw on the 3070 Ti:
/// probe 12-11. A D24S8 <-> X8_D24 pair was also bit-exact there, but the
/// test helpers' `tex::image_aspect` has X8_D24 as colour: D32 only.)
#[test]
fn vk_gpu_w19a_depth_to_depth_copies_bit_exact_and_keeps_the_stencil() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let w = world(dev, "w19a-d2d");
    let _ = k.vvl_check();
    let r = w.recorder(dev);
    let ok = r.twin_programs_ok(true);
    w.run(dev, r.finish().unwrap());
    if !ok {
        eprintln!("SKIPPED (no push descriptors or no twin programs)");
        w.end(dev);
        return;
    }
    const TW: u32 = 37;
    const TH: u32 = 19;
    let n = (TW * TH) as usize;
    let size = (TW, TH);
    let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
    let bufs = || {
        dev.buffer(
            1 << 16,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            host(),
        )
        .unwrap()
    };
    let (src, dst) = (bufs(), bufs());
    use vk::ImageAspectFlags as A;
    let at = |words: usize| (words * 4) as u64;
    // Words: depth A at 0, depth B at 2048, stencil at 4096, depth out at
    // 8192, stencil out at 12288.
    let (za, zb, st, out, st_out) = (0usize, 2048usize, 4096usize, 8192usize, 12288usize);
    let z = |i: u32, k: f32| (i as f32 / (n as f32 + k)).to_bits();
    let box_from = vk::Offset2D { x: 3, y: 2 };
    let box_to = vk::Offset2D { x: 5, y: 1 };
    let ext = vk::Extent2D {
        width: 29,
        height: 15,
    };
    let in_box = |x: u32, y: u32, o: vk::Offset2D| {
        x >= o.x as u32
            && y >= o.y as u32
            && x < o.x as u32 + ext.width
            && y < o.y as u32 + ext.height
    };
    for (pair, (sf, df, mask)) in [
        (
            vk::Format::D32_SFLOAT_S8_UINT,
            vk::Format::D32_SFLOAT,
            u32::MAX,
        ),
        (
            vk::Format::D32_SFLOAT,
            vk::Format::D32_SFLOAT_S8_UINT,
            u32::MAX,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let fmt_ok = |f| {
            // SAFETY: a plain query of the device's physical device.
            let p = unsafe {
                dev.instance
                    .get_physical_device_format_properties(dev.pdev, f)
            };
            p.optimal_tiling_features
                .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
        };
        if !fmt_ok(sf) || !fmt_ok(df) {
            eprintln!("pair {pair}: {sf:?} -> {df:?} SKIPPED (not a depth target here)");
            continue;
        }
        let s = image(dev, sf, (TW, TH, 2), usage);
        let d = image(dev, df, (TW, TH, 2), usage);
        // D24: 24-bit values (the high byte zero); D32: floats in [0, 1],
        // the edges and tiny (normal) values among them.
        let a: Vec<u32> = (0..n as u32)
            .map(|i| {
                if mask == u32::MAX {
                    match i % 97 {
                        0 => 0,
                        1 => 1.0f32.to_bits(),
                        2 => 1.0e-30f32.to_bits(),
                        3 => (1.0f32 - f32::EPSILON / 2.0).to_bits(),
                        _ => z(i, 3.0),
                    }
                } else {
                    (i.wrapping_mul(2_654_435_761) >> 8) & mask
                }
            })
            .collect();
        let b: Vec<u32> = (0..n as u32)
            .map(|i| {
                if mask == u32::MAX {
                    z(n as u32 - i, 9.0)
                } else {
                    (i * 40_503 + 11) & mask
                }
            })
            .collect();
        let s8: Vec<u32> = (0..n as u32).map(|i| (i * 29 + 3) & 0xff).collect();
        {
            let wd = src.words();
            wd[za..za + n].copy_from_slice(&a);
            wd[zb..zb + n].copy_from_slice(&b);
            wd[st..st + n.div_ceil(4)].copy_from_slice(&pack8(&s8));
            dst.words()[..16384].fill(0);
        }
        let has_s = |f| f == vk::Format::D32_SFLOAT_S8_UINT || f == vk::Format::D24_UNORM_S8_UINT;
        let mut r = w.recorder(dev);
        r.copy_buffer_to_image(s.0, src.buffer, &[region(at(za), A::DEPTH, 1, size)]);
        let mut fill = vec![region(at(zb), A::DEPTH, 1, size)];
        if has_s(df) {
            fill.push(region(at(st), A::STENCIL, 1, size));
        }
        r.copy_buffer_to_image(d.0, src.buffer, &fill);
        r.full_barrier();
        assert!(
            r.depth_to_depth((s.0, sf, 0, 1), box_from, (d.0, df, 0, 1), box_to, ext),
            "pair {pair}: recorded"
        );
        r.full_barrier();
        let mut back = vec![region(at(out), A::DEPTH, 1, size)];
        if has_s(df) {
            back.push(region(at(st_out), A::STENCIL, 1, size));
        }
        r.copy_image_to_buffer(dst.buffer, d.0, &back);
        w.run(dev, r.finish().unwrap());
        let o = dst.words();
        for y in 0..TH {
            for x in 0..TW {
                let i = (y * TW + x) as usize;
                let want = if in_box(x, y, box_to) {
                    let (sx, sy) = (
                        x as i32 - box_to.x + box_from.x,
                        y as i32 - box_to.y + box_from.y,
                    );
                    a[(sy as u32 * TW + sx as u32) as usize]
                } else {
                    b[i]
                };
                assert_eq!(
                    o[out + i] & mask,
                    want,
                    "pair {pair} {sf:?} -> {df:?}: texel ({x},{y})"
                );
            }
        }
        if has_s(df) {
            assert_eq!(
                unpack8(&o[st_out..], n),
                s8,
                "pair {pair}: the stencil plane is untouched"
            );
        }
        drop_image(dev, s);
        drop_image(dev, d);
    }
    dev.free(&src);
    dev.free(&dst);
    w.end(dev);
    k.vvl_check().unwrap();
}
