//! AMD blocker 2 (12-16): the title's D24S8 on `D32_SFLOAT_S8_UINT` images
//! (`fmt::d24s8_as_d32s8`), on the card: `programs::DEPTH24F` agrees bit for
//! bit with the CPU conversion (`fmt::unorm24_to_f32` / `f32_to_unorm24`)
//! over every 24-bit value; raw D24 depths and stencil bytes go into a D32S8
//! image and come back exactly, and read as D24's depths; the twin
//! programs (`twin_copy`) and the twins' buffer route (`Recorder::depth24_as`)
//! round-trip 16-bit twins through a D32S8 plane and keep its stencil. Each
//! makes its D32S8 images itself, so it runs (and holds) with or without
//! `VICTORY_VK_FORCE_D32S8=1`; run under VVL with sync validation.

use super::*;
use crate::fmt::{f32_to_unorm24, unorm24_to_f32};

const D32S8: vk::Format = vk::Format::D32_SFLOAT_S8_UINT;
const R16: vk::Format = vk::Format::R16_UNORM;

fn to24(c: u32) -> u32 {
    c * 256 + (c + 128) / 257
}

fn to16(d: u32) -> u32 {
    ((u64::from(d & 0xff_ffff) * 65535 + 8_388_607) / 16_777_215) as u32
}

/// A device-local 2D image of `format`, `w` x `h`, `layers` layers, in
/// GENERAL (zeroed), and its memory.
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

fn storage_buf(dev: &Device, bytes: u64) -> Buf {
    dev.buffer(
        bytes,
        vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::STORAGE_BUFFER,
        host(),
    )
    .unwrap()
}

/// The device made by the test kit follows `VICTORY_VK_FORCE_D32S8` (and,
/// unforced, the card: an NVIDIA card has D24S8, so the table is as
/// before). Says what the depth bias gets.
#[test]
fn vk_gpu_d24s8_fallback_follows_the_device() {
    let Some(k) = Kit::for_test() else { return };
    let on = crate::fmt::d24s8_as_d32s8();
    let forced = crate::fmt::force_d32s8();
    eprintln!(
        "vendor {:#06x}: fallback {on} (forced {forced}), depth bias control {:?}",
        k.dev.props.vendor_id,
        crate::shader::pipeline::d24_bias()
    );
    let want = if on {
        vk::Format::D32_SFLOAT_S8_UINT
    } else {
        vk::Format::D24_UNORM_S8_UINT
    };
    for dxgi in 44..=47 {
        assert_eq!(crate::fmt::from_dxgi(dxgi).unwrap().vk, want, "{dxgi}");
    }
    if forced {
        assert!(on, "VICTORY_VK_FORCE_D32S8=1 on a card with D32S8");
    } else if k.dev.props.vendor_id == crate::device::NVIDIA {
        assert!(!on, "an NVIDIA card keeps D24S8");
        assert_eq!(crate::shader::pipeline::d24_bias(), None);
    }
    if !on {
        assert_eq!(crate::shader::pipeline::d24_bias(), None);
    }
}

/// `DEPTH24F` modes 2 and 3 over all 2^24 values (the top byte set to
/// garbage, as a packed D24S8 word's stencil): bit for bit the CPU's
/// `unorm24_to_f32`, and back to the 24-bit value; out-of-range floats
/// clamp as `f32_to_unorm24` does.
#[test]
fn vk_gpu_d24s8_fallback_program_matches_the_cpu_for_every_value() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let w = world(dev, "d24f-all");
    let _ = k.vvl_check();
    const N: usize = 1 << 24;
    let specials: [f32; 8] = [-1.0, -0.0, f32::NAN, 2.0, f32::INFINITY, 0.5, 1e-30, 1.0];
    let buf = storage_buf(dev, ((N + 64) * 4) as u64);
    {
        let wd = buf.words();
        for (u, v) in wd[..N].iter_mut().enumerate() {
            *v = (u as u32) | (((u as u32).wrapping_mul(2_654_435_761) >> 24) << 24);
        }
        for (i, f) in specials.iter().enumerate() {
            wd[N + i] = f.to_bits();
        }
    }
    let mut r = w.recorder(dev);
    assert!(r.d24_raw_f32(buf.address, N as u32, true));
    r.full_barrier();
    w.run(dev, r.finish().unwrap());
    let mut bad = 0;
    for (u, &got) in buf.words()[..N].iter().enumerate() {
        let want = unorm24_to_f32(u as u32).to_bits();
        if got != want {
            if bad < 8 {
                eprintln!("u {u:#x}: card {got:#010x}, cpu {want:#010x}");
            }
            bad += 1;
        }
    }
    assert_eq!(bad, 0, "24-bit values to f32 off the CPU's");
    let mut r = w.recorder(dev);
    assert!(r.d24_raw_f32(buf.address, (N + specials.len()) as u32, false));
    r.full_barrier();
    w.run(dev, r.finish().unwrap());
    let wd = buf.words();
    for (u, &got) in wd[..N].iter().enumerate() {
        assert_eq!(got, u as u32, "u {u:#x} back from f32");
    }
    for (i, f) in specials.iter().enumerate() {
        assert_eq!(wd[N + i], f32_to_unorm24(*f), "f {f:e}");
    }
    dev.free(&buf);
    w.end(dev);
    k.vvl_check().unwrap();
}

/// Raw D24 depths (packed D24S8 words: 24-bit unorm low, stencil high)
/// into a D32S8 image (the depth converted by `d24_raw_f32`, the stencil
/// bytes into the stencil aspect), sampled into an R16 twin, then both
/// planes copied out and the depth converted back: every 24-bit depth and
/// every stencil byte exactly as uploaded (+-0), the image holds exactly the
/// CPU's f32 of each, and the sampled depth is D24's (16-bit values exact, a
/// raw value within one unit of the integer conversion). Layer 1 of two,
/// odd sizes.
#[test]
fn vk_gpu_d24s8_fallback_raw_d24_round_trips_through_a_d32s8_image() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let w = world(dev, "d32s8-raw");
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
    let ok = r.twin_programs_ok(false);
    w.run(dev, r.finish().unwrap());
    if !ok {
        eprintln!("SKIPPED (no push descriptors or no twin programs)");
        w.end(dev);
        return;
    }
    let ds = image(
        dev,
        D32S8,
        (TW, TH, 2),
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
    );
    let tw = image(
        dev,
        R16,
        (TW, TH, 2),
        vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
    );
    let buf = storage_buf(dev, 1 << 16);
    // Words: depth at 0, stencil at 4096, twin at 6144.
    let (dz, st, tz) = (0usize, 4096usize, 6144usize);
    let c: Vec<u32> = (0..n as u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 8) & 0xffff)
        .collect();
    let d24: Vec<u32> = (0..n)
        .map(|i| match i {
            0 => 0,
            1 => 0xff_ffff,
            2 => 0x80_0000,
            3 => 1,
            4 => 0xff_fffe,
            _ if i % 2 == 0 => to24(c[i]),
            _ => (i as u32).wrapping_mul(2_246_822_519) >> 8,
        })
        .collect();
    let s8: Vec<u32> = (0..n as u32).map(|i| (i * 29 + 3) & 0xff).collect();
    {
        let wd = buf.words();
        wd[..8192].fill(0);
        // Packed as a D24S8 word: the top byte is the stencil, ignored.
        for i in 0..n {
            wd[dz + i] = d24[i] | (s8[i] << 24);
        }
        wd[st..st + n.div_ceil(4)].copy_from_slice(&pack8(&s8));
    }
    use vk::ImageAspectFlags as A;
    let at = |words: usize| (words * 4) as u64;
    let mut r = w.recorder(dev);
    assert!(r.d24_raw_f32(buf.address, n as u32, true));
    r.full_barrier();
    r.copy_buffer_to_image(
        ds.0,
        buf.buffer,
        &[
            region(at(dz), A::DEPTH, layer, size),
            region(at(st), A::STENCIL, layer, size),
        ],
    );
    r.full_barrier();
    assert!(r.depth_into_twin(ds.0, D32S8, tw.0, R16, 0, layer, extent));
    r.full_barrier();
    r.copy_image_to_buffer(buf.buffer, tw.0, &[region(at(tz), A::COLOR, layer, size)]);
    w.run(dev, r.finish().unwrap());
    let twin = unpack16(&buf.words()[tz..], n);
    let mut off = 0;
    for i in 0..n {
        let want = to16(d24[i]);
        if i >= 5 && i % 2 == 0 {
            assert_eq!(twin[i], c[i], "texel {i}: a 16-bit value's D24 sampled");
        } else {
            assert!(
                twin[i].abs_diff(want) <= 1,
                "texel {i}: D24 {:#x} sampled as {} (integer conversion {want})",
                d24[i],
                twin[i]
            );
            off += u32::from(twin[i] != want);
        }
    }
    eprintln!("raw D24 values sampled one off the integer conversion: {off}");
    // Both planes out: the depth as the image holds it, then converted back.
    buf.words()[..6144].fill(0);
    let mut r = w.recorder(dev);
    r.copy_image_to_buffer(
        buf.buffer,
        ds.0,
        &[
            region(at(dz), A::DEPTH, layer, size),
            region(at(st), A::STENCIL, layer, size),
        ],
    );
    w.run(dev, r.finish().unwrap());
    let held: Vec<u32> = buf.words()[dz..dz + n].to_vec();
    for i in 0..n {
        assert_eq!(
            held[i],
            unorm24_to_f32(d24[i]).to_bits(),
            "texel {i}: the image holds the CPU's f32 of {:#x}",
            d24[i]
        );
    }
    assert_eq!(f32::from_bits(held[1]), 1.0);
    assert_eq!(f32::from_bits(held[0]), 0.0);
    let mut r = w.recorder(dev);
    assert!(r.d24_raw_f32(buf.address, n as u32, false));
    r.full_barrier();
    w.run(dev, r.finish().unwrap());
    let o = buf.words();
    assert_eq!(&o[dz..dz + n], &d24[..], "every 24-bit depth back exactly");
    assert_eq!(unpack8(&o[st..], n), s8, "every stencil byte back");
    dev.free(&buf);
    drop_image(dev, ds);
    drop_image(dev, tw);
    w.end(dev);
    k.vvl_check().unwrap();
}

/// The twin programs on a D32S8 plane standing in for D24 (`bits24`, as
/// victory-gpu's twins pass for it): new 16-bit twin values back into the
/// depth plane by the draw, the plane out (D24's values within one unit of
/// `to24`, each giving the 16-bit value back), into the twin again from the
/// plane (every value exact), and the stencil plane untouched.
#[test]
fn vk_gpu_d24s8_fallback_twin_programs_round_trip_on_d32s8() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let w = world(dev, "d32s8-twin");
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
    let ds = image(
        dev,
        D32S8,
        (TW, TH, 2),
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
    );
    let tw = image(
        dev,
        R16,
        (TW, TH, 2),
        vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
    );
    let buf = storage_buf(dev, 1 << 16);
    let (dz, st, tz) = (0usize, 4096usize, 6144usize);
    let e16: Vec<u32> = (0..n as u32)
        .map(|i| match i {
            0 => 0xffff,
            1 => 0,
            2 => 0x8000,
            _ => (i * 40_503 + 11) & 0xffff,
        })
        .collect();
    let s8: Vec<u32> = (0..n as u32).map(|i| (i * 53 + 7) & 0xff).collect();
    {
        let wd = buf.words();
        wd[..8192].fill(0);
        wd[st..st + n.div_ceil(4)].copy_from_slice(&pack8(&s8));
        wd[tz..tz + n.div_ceil(2)].copy_from_slice(&pack16(&e16));
    }
    use vk::ImageAspectFlags as A;
    let at = |words: usize| (words * 4) as u64;
    let mut r = w.recorder(dev);
    r.copy_buffer_to_image(ds.0, buf.buffer, &[region(at(st), A::STENCIL, layer, size)]);
    r.copy_buffer_to_image(tw.0, buf.buffer, &[region(at(tz), A::COLOR, layer, size)]);
    r.full_barrier();
    assert!(r.twin_into_depth(ds.0, D32S8, tw.0, R16, 0, layer, extent, true));
    r.full_barrier();
    r.copy_image_to_buffer(
        buf.buffer,
        ds.0,
        &[
            region(at(dz), A::DEPTH, layer, size),
            region(at(st + 1024), A::STENCIL, layer, size),
        ],
    );
    w.run(dev, r.finish().unwrap());
    // The depth as f32, then as D24 (the program's conversion).
    let mut r = w.recorder(dev);
    assert!(r.d24_raw_f32(buf.address, n as u32, false));
    r.full_barrier();
    w.run(dev, r.finish().unwrap());
    let back: Vec<u32> = buf.words()[dz..dz + n].to_vec();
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
    assert_eq!(
        unpack8(&buf.words()[st + 1024..], n),
        s8,
        "the stencil plane is untouched"
    );
    // Clear the twin's layer, then into it again from the depth plane.
    buf.words()[tz..tz + 2048].fill(0);
    let mut r = w.recorder(dev);
    r.copy_buffer_to_image(tw.0, buf.buffer, &[region(at(tz), A::COLOR, layer, size)]);
    r.full_barrier();
    assert!(r.depth_into_twin(ds.0, D32S8, tw.0, R16, 0, layer, extent));
    r.full_barrier();
    r.copy_image_to_buffer(buf.buffer, tw.0, &[region(at(tz), A::COLOR, layer, size)]);
    w.run(dev, r.finish().unwrap());
    assert_eq!(
        unpack16(&buf.words()[tz..], n),
        e16,
        "the twin values round-trip through the D32S8 plane"
    );
    dev.free(&buf);
    drop_image(dev, ds);
    drop_image(dev, tw);
    w.end(dev);
    k.vvl_check().unwrap();
}

/// The twins' buffer route on a D32S8 plane standing in for D24 (what
/// victory-gpu's `Twin::record_copy` does where the programs can't run):
/// 16-bit twin values through `depth24_as(.., full_f32)` into float depths
/// (bit for bit the CPU's f32 of `to24`), into the depth aspect, out again
/// and back to 16 bits: every value exact. And the same route on a real
/// D24S8 plane with `programs::DEPTH24` (the NVIDIA path, unchanged).
#[test]
fn vk_gpu_d24s8_fallback_buffer_route_round_trips_on_d32s8() {
    let Some(k) = Kit::for_test() else { return };
    let w = world(&k.dev, "d32s8-route");
    let _ = k.vvl_check();
    buffer_route(&k.dev, &w, D32S8, true);
    buffer_route(&k.dev, &w, vk::Format::D24_UNORM_S8_UINT, false);
    w.end(&k.dev);
    k.vvl_check().unwrap();
}

fn buffer_route(dev: &Device, w: &World, format: vk::Format, full_f32: bool) {
    const TW: u32 = 37;
    const TH: u32 = 19;
    let n = (TW * TH) as usize;
    let size = (TW, TH);
    let ds = image(
        dev,
        format,
        (TW, TH, 1),
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
    );
    let buf = storage_buf(dev, 1 << 16);
    // Words: the 16-bit side at 0, the 32-bit side at 1024 (as the twin's
    // buffer: `full` after the half).
    let (half, full) = (0usize, 1024usize);
    let e16: Vec<u32> = (0..n as u32)
        .map(|i| match i {
            0 => 0xffff,
            1 => 0,
            _ => (i * 40_503 + 11) & 0xffff,
        })
        .collect();
    let pairs = n.div_ceil(2) as u32;
    {
        let wd = buf.words();
        wd[..8192].fill(0);
        wd[half..half + n.div_ceil(2)].copy_from_slice(&pack16(&e16));
    }
    use vk::ImageAspectFlags as A;
    let at = |words: usize| (words * 4) as u64;
    let (ha, fa) = (buf.address + at(half), buf.address + at(full));
    let mut r = w.recorder(dev);
    assert!(r.depth24_as(ha, fa, pairs, true, full_f32));
    r.full_barrier();
    r.copy_buffer_to_image(ds.0, buf.buffer, &[region(at(full), A::DEPTH, 0, size)]);
    w.run(dev, r.finish().unwrap());
    for i in 0..n {
        let want = if full_f32 {
            unorm24_to_f32(to24(e16[i])).to_bits()
        } else {
            to24(e16[i])
        };
        assert_eq!(
            buf.words()[full + i],
            want,
            "{format:?} texel {i}: to24({:#x}) as the plane's buffer layout",
            e16[i]
        );
    }
    buf.words()[..8192].fill(0);
    let mut r = w.recorder(dev);
    r.copy_image_to_buffer(buf.buffer, ds.0, &[region(at(full), A::DEPTH, 0, size)]);
    r.full_barrier();
    assert!(r.depth24_as(ha, fa, pairs, false, full_f32));
    r.full_barrier();
    w.run(dev, r.finish().unwrap());
    assert_eq!(
        unpack16(&buf.words()[half..], n),
        e16,
        "every 16-bit value through the {format:?} plane"
    );
    dev.free(&buf);
    drop_image(dev, ds);
}
