//! DLSS on Vulkan: an `R16G16B16A16_SFLOAT` image packed into an R9G9B9E5
//! image (`E5B9G9R9_UFLOAT_PACK32`, made `MUTABLE_FORMAT | EXTENDED_USAGE`
//! listing `R32_UINT`, as victory-gpu makes the title's) through its
//! `R32_UINT` storage view by `rgb9e5::record_rgb9e5_pack`, bit for bit
//! against the spec's formulas.

use super::*;
use crate::list::rgb9e5::{record_rgb9e5_pack, rgb9e5_pack_ok, rgb9e5_reference};

/// The f32 an f16 stands for (subnormals, infinities and NaNs too).
fn f16_value(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = i32::from((h >> 10) & 0x1f);
    let m = f32::from(h & 0x3ff);
    sign * match e {
        0 => m * 2f32.powi(-24),
        31 if m == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

/// A device-local 2D image, one level and layer, in GENERAL, with
/// `formats` listed (mutable) when given.
fn image(
    dev: &Device,
    format: vk::Format,
    formats: &[vk::Format],
    (w, h): (u32, u32),
    usage: vk::ImageUsageFlags,
) -> (vk::Image, vk::DeviceMemory) {
    let d = &dev.device;
    let mut list = vk::ImageFormatListCreateInfo::default().view_formats(formats);
    let mut ci = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D {
            width: w,
            height: h,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .usage(usage | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST);
    if !formats.is_empty() {
        ci = ci
            .flags(vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE)
            .push_next(&mut list);
    }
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
    prelude.add_image(img, vk::ImageAspectFlags::COLOR, true);
    dev.once(|cb| prelude.record(d, cb)).unwrap();
    (img, mem)
}

/// A storage view of `img` in `format`.
fn storage_view(dev: &Device, img: vk::Image, format: vk::Format) -> vk::ImageView {
    let mut only = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::STORAGE);
    let ci = vk::ImageViewCreateInfo::default()
        .image(img)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1),
        )
        .push_next(&mut only);
    // SAFETY: a live image of ours; destroyed by the test.
    unsafe { dev.device.create_image_view(&ci, None) }.unwrap()
}

fn region((w, h): (u32, u32)) -> vk::BufferImageCopy2<'static> {
    vk::BufferImageCopy2::default()
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .layer_count(1),
        )
        .image_extent(vk::Extent3D {
            width: w,
            height: h,
            depth: 1,
        })
}

/// Every f16 pattern as the red channel (with green and blue other
/// patterns), and a last row of chosen texels: 0, 1, 12.5, small values,
/// negatives, NaN, +inf, the largest f16 (clamped to 65408) and the
/// mantissa carry (511.75 -> exp 25, 256). The size is not a multiple of
/// the 8x8 groups. Each texel bit for bit as `rgb9e5_reference`; an f16
/// subnormal may come back flushed to zero (counted, not an error).
#[test]
fn vk_gpu_rgb9e5_pack_writes_exact_bits_through_an_r32_view() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    if !rgb9e5_pack_ok(dev) {
        eprintln!("SKIPPED (no push descriptors or no R9G9B9E5 packer)");
        return;
    }
    let w = world(dev, "rgb9e5");
    let _ = k.vvl_check();
    const TW: u32 = 256;
    const TH: u32 = 257;
    let n = (TW * TH) as usize;
    let size = (TW, TH);
    let half = |v: f32| -> u16 {
        // The chosen values are all exact f16s; find the pattern.
        (0..=u16::MAX)
            .find(|&h| f16_value(h).to_bits() == v.to_bits())
            .unwrap_or_else(|| panic!("{v} is not an f16"))
    };
    let chosen: Vec<[u16; 3]> = vec![
        [0, 0, 0],
        [half(1.0), half(1.0), half(1.0)],
        [half(12.5), half(0.5), half(0.0)],
        [half(0.0), half(12.5), half(2048.0)],
        [half(2f32.powi(-10)), half(2f32.powi(-14)), half(0.375)],
        [half(-1.0), half(1.0), 0x8000],
        [0x7e00, half(2.0), 0xfe00],
        [0x7c00, half(3.0), 0xfc00],
        [0x7bff, half(65504.0), half(1.0)],
        [half(511.75), half(1.0), half(0.25)],
        [half(255.875), half(255.75), half(127.9375)],
        [half(1.0), half(0.0009765625), half(65504.0)],
    ];
    let texels: Vec<[u16; 4]> = (0..n)
        .map(|i| {
            let row = i / TW as usize;
            if row + 1 == TH as usize {
                let c = chosen[(i % TW as usize) % chosen.len()];
                [c[0], c[1], c[2], 0x3c00]
            } else {
                let p = i as u32;
                [
                    p as u16,
                    (p.wrapping_mul(7919) >> 3) as u16,
                    (p.wrapping_mul(104_729) >> 5) as u16,
                    0x3c00,
                ]
            }
        })
        .collect();
    let bytes = (n * 8) as u64;
    let bufs = || {
        dev.buffer(
            bytes,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            host(),
        )
        .unwrap()
    };
    let (src, dst) = (bufs(), bufs());
    {
        let wd = src.words();
        for (i, t) in texels.iter().enumerate() {
            wd[i * 2] = u32::from(t[0]) | (u32::from(t[1]) << 16);
            wd[i * 2 + 1] = u32::from(t[2]) | (u32::from(t[3]) << 16);
        }
        dst.words()[..n].fill(0xdead_beef);
    }
    let rgba = image(
        dev,
        vk::Format::R16G16B16A16_SFLOAT,
        &[],
        size,
        vk::ImageUsageFlags::STORAGE,
    );
    let packed = image(
        dev,
        vk::Format::E5B9G9R9_UFLOAT_PACK32,
        crate::fmt::view_family(67),
        size,
        vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
    );
    let src_view = storage_view(dev, rgba.0, vk::Format::R16G16B16A16_SFLOAT);
    let dst_view = storage_view(dev, packed.0, vk::Format::R32_UINT);
    let mut r = w.recorder(dev);
    r.copy_buffer_to_image(rgba.0, src.buffer, &[region(size)]);
    let extent = vk::Extent2D {
        width: TW,
        height: TH,
    };
    let ok = r
        .external_foreign(|cb| record_rgb9e5_pack(dev, cb, src_view, dst_view, extent))
        .unwrap();
    assert!(ok, "the packer recorded nothing");
    r.copy_image_to_buffer(dst.buffer, packed.0, &[region(size)]);
    w.run(dev, r.finish().unwrap());
    let got = &dst.words()[..n];
    let (mut flushed, mut checked) = (0, 0);
    for (i, t) in texels.iter().enumerate() {
        let rgb = [t[0], t[1], t[2]].map(f16_value);
        let want = rgb9e5_reference(rgb);
        if got[i] == want {
            checked += 1;
            continue;
        }
        let sub = |h: u16| h & 0x7c00 == 0 && h & 0x3ff != 0;
        let ftz = [t[0], t[1], t[2]].map(|h| if sub(h) { 0.0 } else { f16_value(h) });
        assert!(
            [t[0], t[1], t[2]].into_iter().any(sub) && got[i] == rgb9e5_reference(ftz),
            "texel {i} ({}, {}): f16 {:04x} {:04x} {:04x} = {rgb:?}: got {:#010x}, want {want:#010x}",
            i % TW as usize,
            i / TW as usize,
            t[0],
            t[1],
            t[2],
            got[i]
        );
        flushed += 1;
    }
    eprintln!("{checked} texels exact, {flushed} with an f16 subnormal read as 0");
    // The chosen row, spelled out.
    let last = (TH as usize - 1) * TW as usize;
    let at = |c: usize| got[last + c];
    assert_eq!(at(0), 0, "0");
    assert_eq!(at(1), (16 << 27) | (256 << 18) | (256 << 9) | 256, "1.0");
    // 12.5: floor(log2) 3, exp 19, step 2^-5: 400 (and 0.5: 16).
    assert_eq!(at(2), (19 << 27) | (16 << 9) | 400, "12.5, 0.5, 0");
    assert_eq!(at(5), (16 << 27) | (256 << 9), "-1, 1, -0");
    assert_eq!(at(6), (17 << 27) | (256 << 9), "NaN, 2, -NaN");
    // +inf clamps to 65408 = 511 * 2^7; 3 / 2^7 rounds to 0.
    assert_eq!(at(7), (31 << 27) | 511, "+inf, 3, -inf");
    assert_eq!(at(9) >> 27, 25, "511.75: the carry");
    assert_eq!(at(9) & 0x1ff, 256, "511.75: the carry");
    dev.free(&src);
    dev.free(&dst);
    // SAFETY: idle (the list was waited for); ours.
    unsafe {
        dev.device.destroy_image_view(src_view, None);
        dev.device.destroy_image_view(dst_view, None);
        for (img, mem) in [rgba, packed] {
            dev.device.destroy_image(img, None);
            dev.device.free_memory(mem, None);
        }
    }
    w.end(dev);
    k.vvl_check().unwrap();
}
