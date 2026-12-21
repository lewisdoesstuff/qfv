//! Wave C: DLSS Ray Reconstruction's guides (`rr_guides::record_rr_prep`)
//! against the CPU reference over every selection case (fresh A, fresh B,
//! held, stale, another generation, the counter's wrap), the bias mask's
//! truth table (`record_mask_combine`), and the card-side stamps
//! (`record_stamp`) choosing the copy, with an sRGB target copied raw into
//! the UNORM set. Run under the validation layers (and their
//! synchronization checks through `VK_LAYER_ENABLES`).

use super::*;
use crate::list::rr_guides::reference::{self, Inputs, Texel};
use crate::list::rr_guides::*;

/// The f32 an f16 stands for.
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

/// A device-local 2D image in GENERAL (one level and layer).
fn image(
    dev: &Device,
    format: vk::Format,
    (w, h): (u32, u32),
    usage: vk::ImageUsageFlags,
) -> (vk::Image, vk::DeviceMemory, vk::ImageView) {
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
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .usage(usage | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST);
    // SAFETY: valid create infos; the test destroys them.
    let (img, mem, view) = unsafe {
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
        let view = d
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .level_count(1)
                            .layer_count(1),
                    ),
                None,
            )
            .unwrap();
        (img, mem, view)
    };
    let prelude = crate::sync::Prelude::default();
    prelude.add_image(img, vk::ImageAspectFlags::COLOR, true);
    dev.once(|cb| prelude.record(d, cb)).unwrap();
    (img, mem, view)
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

fn destroy(dev: &Device, imgs: &[(vk::Image, vk::DeviceMemory, vk::ImageView)]) {
    // SAFETY: idle (every list was waited for); ours.
    unsafe {
        for &(img, mem, view) in imgs {
            dev.device.destroy_image_view(view, None);
            dev.device.destroy_image(img, None);
            dev.device.free_memory(mem, None);
        }
    }
}

/// A small deterministic generator.
struct Rng(u32);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 8) as f32 / (1 << 24) as f32
    }
    fn byte(&mut self) -> u8 {
        (self.next() >> 24) as u8
    }
}

const W: u32 = 37;
const H: u32 = 29;
const HW: u32 = 19;
const HH: u32 = 15;
/// The reactive mask is smaller than the render (its fetches clamp).
const RW: u32 = 30;
const RH: u32 = 21;

/// The synthetic inputs, as bytes for the card and floats for the
/// reference.
struct Scene {
    /// RT0..2 of sets A and B, RGBA8 bytes.
    gb: [[Vec<[u8; 4]>; 3]; 2],
    hit: [Vec<f32>; 2],
    depth: Vec<f32>,
    color: Vec<[f32; 4]>,
    reactive: Vec<f32>,
    transparency: Vec<[f32; 4]>,
}

fn scene() -> Scene {
    let mut r = Rng(0x2545_f491);
    let n = (W * H) as usize;
    let mut set = |sky: u32| -> [Vec<[u8; 4]>; 3] {
        let mut rt0 = Vec::with_capacity(n);
        let mut rt1 = Vec::with_capacity(n);
        let mut rt2 = Vec::with_capacity(n);
        for i in 0..n {
            if (i as u32 + sky) % 11 == 0 {
                // No surface: all three zero.
                rt0.push([0, 0, 0, 0]);
                rt1.push([0, 0, 0, 0]);
                rt2.push([0, 0, 0, 0]);
                continue;
            }
            rt0.push([r.byte(), r.byte(), r.byte(), 255]);
            let (a, b) = (
                r.unit() * std::f32::consts::TAU,
                r.unit() * std::f32::consts::PI,
            );
            let nrm = [b.sin() * a.cos(), b.sin() * a.sin(), b.cos()];
            let e = reference::oct24_encode(nrm);
            rt1.push([r.byte(), e[0], e[1], e[2]]);
            rt2.push([r.byte(), r.byte(), r.byte(), 255]);
        }
        [rt0, rt1, rt2]
    };
    let gb = [set(0), set(5)];
    let mut hits = || -> Vec<f32> {
        (0..HW * HH)
            .map(|i| match i % 17 {
                0 => 0.0,
                1 => -3.5,
                2 => f32::NAN,
                _ => 0.5 + r.unit() * 50.0,
            })
            .collect()
    };
    let hit = [hits(), hits()];
    // Depth in 8x8 blocks of distinct planes (no knife-edge for the depth
    // test), some blocks of sky (0, reversed).
    let depth = (0..n as u32)
        .map(|i| {
            let (x, y) = (i % W, i / W);
            match (x / 8 + 3 * (y / 8)) % 4 {
                0 => 0.0,
                1 => 0.001,
                2 => 0.0005,
                _ => 0.01,
            }
        })
        .collect();
    let color = (0..n)
        .map(|_| [r.unit() * 20.0, r.unit() * 20.0, r.unit() * 20.0, 1.0])
        .collect();
    let pick = |r: &mut Rng| [0.1, 0.3, 0.7, 0.9][(r.next() >> 30) as usize];
    let reactive = (0..RW * RH)
        .map(|i| if i % 23 == 0 { f32::NAN } else { pick(&mut r) })
        .collect();
    let transparency = (0..n)
        .map(|i| {
            if i % 29 == 0 {
                [f32::INFINITY, 0.0, 0.0, 0.0]
            } else {
                [pick(&mut r), 0.0, 0.0, pick(&mut r)]
            }
        })
        .collect();
    Scene {
        gb,
        hit,
        depth,
        color,
        reactive,
        transparency,
    }
}

fn unorm(b: [u8; 4]) -> [f32; 4] {
    b.map(|v| f32::from(v) / 255.0)
}

fn close(got: f32, want: f32) -> bool {
    if want.is_nan() {
        return got.is_nan();
    }
    (got - want).abs() <= 2e-3 * want.abs().max(1.0) + want.abs() * 2f32.powi(-10)
}

/// One evaluation's case: the state words and the push block's moving parts.
struct Case {
    name: &'static str,
    state: [u32; 18],
    eval: u32,
    gens: u32,
    hold: u32,
    flags: u32,
    /// The counters it adds: guides fresh, held, stale; hit fresh, none.
    adds: [u32; 5],
}

#[test]
fn vk_gpu_rr_prep_matches_reference() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    if let Some(why) = rr_prep_refusal(dev) {
        eprintln!("SKIPPED ({why})");
        return;
    }
    let w = world(dev, "rr-prep");
    let _ = k.vvl_check();
    let s = scene();
    let n = (W * H) as usize;
    use vk::Format as F;
    use vk::ImageUsageFlags as U;
    let sampled = U::SAMPLED;
    let gb: Vec<_> = (0..6)
        .map(|_| image(dev, F::R8G8B8A8_UNORM, (W, H), sampled))
        .collect();
    let hits: Vec<_> = (0..2)
        .map(|_| image(dev, F::R32_SFLOAT, (HW, HH), sampled))
        .collect();
    let depth = image(dev, F::R32_SFLOAT, (W, H), sampled);
    let color = image(dev, F::R32G32B32A32_SFLOAT, (W, H), sampled);
    let reactive = image(dev, F::R32_SFLOAT, (RW, RH), sampled);
    let transp = image(dev, F::R32G32B32A32_SFLOAT, (W, H), sampled);
    let out_usage = U::STORAGE | U::SAMPLED;
    let albedo = image(dev, F::R16G16B16A16_SFLOAT, (W, H), out_usage);
    let specular = image(dev, F::R16G16B16A16_SFLOAT, (W, H), out_usage);
    let normals = image(dev, F::R16G16B16A16_SFLOAT, (W, H), out_usage);
    let hit_out = image(dev, F::R16_SFLOAT, (W, H), out_usage);
    let bias = image(dev, F::R8_UNORM, (W, H), out_usage);
    let host_buf = |bytes: u64, usage: vk::BufferUsageFlags| {
        dev.buffer(
            bytes,
            usage | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            host(),
        )
        .unwrap()
    };
    let state = host_buf(STATE_BYTES, vk::BufferUsageFlags::STORAGE_BUFFER);
    // Uploads: one staging buffer per input.
    let mut uploads = Vec::new();
    {
        let mut up = |img: vk::Image, size: (u32, u32), words: Vec<u32>| {
            let b = host_buf(words.len() as u64 * 4, vk::BufferUsageFlags::empty());
            b.words()[..words.len()].copy_from_slice(&words);
            uploads.push((b, img, size));
        };
        for (set, rts) in s.gb.iter().enumerate() {
            for (rt, texels) in rts.iter().enumerate() {
                up(
                    gb[set * 3 + rt].0,
                    (W, H),
                    texels.iter().map(|t| u32::from_le_bytes(*t)).collect(),
                );
            }
        }
        for (slot, h) in s.hit.iter().enumerate() {
            up(
                hits[slot].0,
                (HW, HH),
                h.iter().map(|v| v.to_bits()).collect(),
            );
        }
        up(
            depth.0,
            (W, H),
            s.depth.iter().map(|v| v.to_bits()).collect(),
        );
        up(
            color.0,
            (W, H),
            s.color.iter().flatten().map(|v| v.to_bits()).collect(),
        );
        up(
            reactive.0,
            (RW, RH),
            s.reactive.iter().map(|v| v.to_bits()).collect(),
        );
        up(
            transp.0,
            (W, H),
            s.transparency
                .iter()
                .flatten()
                .map(|v| v.to_bits())
                .collect(),
        );
    }
    let mut r = w.recorder(dev);
    for (b, img, size) in &uploads {
        r.copy_buffer_to_image(*img, b.buffer, &[region(*size)]);
    }
    w.run(dev, r.finish().unwrap());
    for (b, _, _) in &uploads {
        dev.free(b);
    }
    let outs = [
        host_buf(n as u64 * 8, vk::BufferUsageFlags::empty()),
        host_buf(n as u64 * 8, vk::BufferUsageFlags::empty()),
        host_buf(n as u64 * 8, vk::BufferUsageFlags::empty()),
        host_buf(
            (n as u64 * 2).div_ceil(4) * 4,
            vk::BufferUsageFlags::empty(),
        ),
        host_buf((n as u64).div_ceil(4) * 4, vk::BufferUsageFlags::empty()),
    ];
    let binds = RrPrepBinds {
        gb: [[gb[0].2, gb[1].2, gb[2].2], [gb[3].2, gb[4].2, gb[5].2]],
        hit: [hits[0].2, hits[1].2],
        depth: depth.2,
        color: color.2,
        reactive: reactive.2,
        transparency: transp.2,
        albedo: albedo.2,
        specular: specular.2,
        normals: normals.2,
        hit_out: hit_out.2,
        bias: bias.2,
        state: state.buffer,
    };
    let all = F_CAMERA | F_DEPTH | F_DEPTH_INV | F_SRGB;
    let st = |a: [u32; 3], b: [u32; 3], ha: [u32; 3], hb: [u32; 3]| {
        let mut w = [0u32; 18];
        w[1..4].copy_from_slice(&a);
        w[4..7].copy_from_slice(&b);
        w[7..10].copy_from_slice(&ha);
        w[10..13].copy_from_slice(&hb);
        // Counters start at a value, to see the adds.
        w[13..18].copy_from_slice(&[100, 200, 300, 400, 500]);
        w
    };
    let gens = 1 | (1 << 16);
    let cases = [
        Case {
            name: "fresh A, masks merged",
            state: st([4, 1, 1], [0, 0, 0], [4, 1, 1], [0, 0, 0]),
            eval: 5,
            gens,
            hold: 1,
            flags: all | F_REACTIVE | F_TRANSP | F_TRANSP_ALPHA,
            adds: [1, 0, 0, 1, 0],
        },
        Case {
            name: "fresh B (a later copy), luminance mask, hit B",
            state: st([3, 1, 1], [4, 2, 1], [3, 1, 1], [4, 2, 1]),
            eval: 5,
            gens,
            hold: 1,
            flags: all | F_LUMA,
            adds: [1, 0, 0, 1, 0],
        },
        Case {
            name: "held one evaluation, reactive only, not inverted",
            state: st([3, 1, 1], [0, 0, 0], [3, 1, 1], [0, 0, 0]),
            eval: 5,
            gens,
            hold: 1,
            flags: F_CAMERA | F_DEPTH | F_REACTIVE,
            adds: [0, 1, 0, 1, 0],
        },
        Case {
            name: "stale: neutral guides",
            state: st([2, 1, 1], [0, 0, 0], [2, 1, 1], [0, 0, 0]),
            eval: 5,
            gens,
            hold: 1,
            flags: all | F_TRANSP,
            adds: [0, 0, 1, 0, 1],
        },
        Case {
            name: "another generation: neutral guides",
            state: st([4, 1, 2], [0, 0, 0], [4, 1, 1], [0, 0, 0]),
            eval: 5,
            gens,
            hold: 1,
            flags: all,
            adds: [0, 0, 1, 1, 0],
        },
        Case {
            name: "the wrap: A newer by copy number, no hit",
            state: st(
                [u32::MAX, 5, 3],
                [u32::MAX, 3, 3],
                [u32::MAX, 5, 9],
                [0, 0, 0],
            ),
            eval: 0,
            gens: 3 | (9 << 16),
            hold: 0,
            flags: all | F_NO_HIT,
            adds: [1, 0, 0, 0, 1],
        },
    ];
    let back = [1.0f32, 0.2, -0.1];
    let bl = (back[0] * back[0] + back[1] * back[1] + back[2] * back[2]).sqrt();
    let back = back.map(|v| v / bl);
    // right = up x back-ish, orthonormal enough for the reference (both
    // sides use the same numbers).
    let right = [-back[1], back[0], 0.0];
    let rl = (right[0] * right[0] + right[1] * right[1]).sqrt();
    let right = right.map(|v| v / rl);
    let up = [
        back[1] * right[2] - back[2] * right[1],
        back[2] * right[0] - back[0] * right[2],
        back[0] * right[1] - back[1] * right[0],
    ];
    let gb_f: [[Vec<[f32; 4]>; 3]; 2] =
        s.gb.clone()
            .map(|set| set.map(|rt| rt.into_iter().map(unorm).collect()));
    for c in &cases {
        state.words()[..18].copy_from_slice(&c.state);
        let push = RrPush {
            size: [W, H],
            hit_size: [HW - 2, HH - 1],
            r_max: [RW - 1, RH - 1],
            t_max: [W - 1, H - 1],
            right_sx: [right[0], right[1], right[2], 1.3],
            up_sy: [up[0], up[1], up[2], 2.2],
            back_near: [back[0], back[1], back[2], 0.1],
            far_plane: 1000.0,
            flags: c.flags,
            eval: c.eval,
            gens: c.gens,
            hold: c.hold,
        };
        let mut r = w.recorder(dev);
        let ok = r
            .external_foreign(|cb| record_rr_prep(dev, cb, &binds, &push))
            .unwrap();
        assert!(ok, "{}: nothing recorded", c.name);
        for (o, img) in outs
            .iter()
            .zip([&albedo, &specular, &normals, &hit_out, &bias])
        {
            r.copy_image_to_buffer(o.buffer, img.0, &[region((W, H))]);
        }
        w.run(dev, r.finish().unwrap());
        let inputs = Inputs {
            size: push.size,
            hit_size: push.hit_size,
            r_max: push.r_max,
            t_max: push.t_max,
            right_sx: push.right_sx,
            up_sy: push.up_sy,
            back_near: push.back_near,
            far_plane: push.far_plane,
            flags: c.flags,
            eval: c.eval,
            gens: c.gens,
            hold: c.hold,
            state: &c.state,
            gb: [
                [&gb_f[0][0], &gb_f[0][1], &gb_f[0][2]],
                [&gb_f[1][0], &gb_f[1][1], &gb_f[1][2]],
            ],
            hit: [&s.hit[0], &s.hit[1]],
            hit_w: HW,
            depth: &s.depth,
            color: &s.color,
            reactive: &s.reactive,
            reactive_w: RW,
            transparency: &s.transparency,
            transparency_w: W,
        };
        let half = |b: &crate::device::Buf, i: usize| {
            let w = b.words()[i / 2];
            f16_value(if i % 2 == 0 {
                w as u16
            } else {
                (w >> 16) as u16
            })
        };
        let rgba = |b: &crate::device::Buf, i: usize| -> [f32; 4] {
            std::array::from_fn(|k| half(b, i * 4 + k))
        };
        let byte = |b: &crate::device::Buf, i: usize| (b.words()[i / 4] >> ((i % 4) * 8)) as u8;
        let (mut checked, mut hits_on) = (0, 0);
        for y in 0..H {
            for x in 0..W {
                let i = (y * W + x) as usize;
                let want: Texel = reference::texel(&inputs, x, y);
                let got = Texel {
                    albedo: rgba(&outs[0], i),
                    specular: rgba(&outs[1], i),
                    normals: rgba(&outs[2], i),
                    hit: half(&outs[3], i),
                    bias: f32::from(byte(&outs[4], i)) / 255.0,
                };
                let ok = (0..4).all(|k| {
                    close(got.albedo[k], want.albedo[k])
                        && close(got.specular[k], want.specular[k])
                        && close(got.normals[k], want.normals[k])
                }) && close(got.hit, want.hit)
                    && (got.bias - want.bias).abs() <= 1.0 / 255.0 + 1e-6;
                assert!(
                    ok,
                    "{}: texel ({x}, {y}): got {got:?}, want {want:?}",
                    c.name
                );
                hits_on += usize::from(want.hit < reference::SKY_HIT);
                checked += 1;
            }
        }
        let after = &state.words()[..18];
        assert_eq!(after[0], c.eval, "{}: the last evaluation", c.name);
        let adds: Vec<u32> = (0..5).map(|k| after[13 + k] - c.state[13 + k]).collect();
        assert_eq!(adds, c.adds, "{}: counters", c.name);
        eprintln!(
            "{}: {checked} texels as the reference, {hits_on} with a hit",
            c.name
        );
    }
    for o in &outs {
        dev.free(o);
    }
    dev.free(&state);
    let mut imgs = gb;
    imgs.extend(hits);
    imgs.extend([
        depth, color, reactive, transp, albedo, specular, normals, hit_out, bias,
    ]);
    destroy(dev, &imgs);
    w.end(dev);
    k.vvl_check().unwrap();
}

#[test]
fn vk_gpu_mask_combine_truth_table() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    if !mask_combine_ok(dev) {
        eprintln!("SKIPPED (no mask_combine program)");
        return;
    }
    let w = world(dev, "mask-combine");
    let _ = k.vvl_check();
    use vk::Format as F;
    use vk::ImageUsageFlags as U;
    // Every pair of these as (r, t.x), with t.w the next value.
    let vals = [
        0.0,
        0.25,
        0.49,
        0.5,
        0.51,
        1.0,
        2.0,
        -1.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let m = vals.len() as u32;
    let (tw, th) = (m * m, 1u32);
    let (rw, rh) = (m * m - 3, 1u32);
    let reactive = image(dev, F::R32_SFLOAT, (rw, rh), U::SAMPLED);
    let transp = image(dev, F::R32G32B32A32_SFLOAT, (tw, th), U::SAMPLED);
    let out = image(dev, F::R8_UNORM, (tw, th), U::STORAGE | U::SAMPLED);
    let buf = |bytes: u64| {
        dev.buffer(
            bytes,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            host(),
        )
        .unwrap()
    };
    let rv: Vec<f32> = (0..rw).map(|i| vals[(i / m) as usize]).collect();
    let tv: Vec<[f32; 4]> = (0..tw)
        .map(|i| {
            let a = vals[(i % m) as usize];
            let b = vals[((i + 1) % m) as usize];
            [a, 0.0, 0.0, b]
        })
        .collect();
    let rb = buf(u64::from(rw) * 4);
    let tb = buf(u64::from(tw) * 16);
    let ob = buf(u64::from(tw).div_ceil(4) * 4);
    rb.words()[..rw as usize].copy_from_slice(&rv.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    tb.words()[..tw as usize * 4]
        .copy_from_slice(&tv.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>());
    let mut r = w.recorder(dev);
    r.copy_buffer_to_image(reactive.0, rb.buffer, &[region((rw, rh))]);
    r.copy_buffer_to_image(transp.0, tb.buffer, &[region((tw, th))]);
    w.run(dev, r.finish().unwrap());
    for flags in [
        0,
        M_TRANSP_ALPHA,
        M_NO_REACTIVE,
        M_NO_TRANSP,
        M_TRANSP_ALPHA | M_NO_TRANSP,
    ] {
        let push = MaskPush {
            size: [tw, th],
            r_max: [rw - 1, rh - 1],
            t_max: [tw - 1, th - 1],
            flags,
        };
        let binds = MaskBinds {
            reactive: reactive.2,
            transparency: transp.2,
            mask_out: out.2,
        };
        let mut r = w.recorder(dev);
        assert!(
            r.external_foreign(|cb| record_mask_combine(dev, cb, &binds, &push))
                .unwrap()
        );
        r.copy_image_to_buffer(ob.buffer, out.0, &[region((tw, th))]);
        w.run(dev, r.finish().unwrap());
        for i in 0..tw {
            let rx = i.min(rw - 1);
            let want = reference::mask(rv[rx as usize], tv[i as usize], flags);
            let got = (ob.words()[(i / 4) as usize] >> ((i % 4) * 8)) as u8;
            assert_eq!(
                f32::from(got) / 255.0,
                want,
                "flags {flags}: r {} t {:?}",
                rv[rx as usize],
                tv[i as usize]
            );
        }
    }
    for b in [&rb, &tb, &ob] {
        dev.free(b);
    }
    destroy(dev, &[reactive, transp, out]);
    w.end(dev);
    k.vvl_check().unwrap();
}

/// The runtime's copy shape: an sRGB target copied raw into the UNORM set
/// with its stamp ([`record_stamp`]), then `rr_prep`. Two copies (A then
/// B), evaluations between: the program takes the newer copy, holds it one
/// evaluation, then writes neutral guides; the counters say so; and the
/// albedo is the sRGB decode of the target's raw bytes.
#[test]
fn vk_gpu_rr_gbuffer_copy_stamps() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    if let Some(why) = rr_prep_refusal(dev) {
        eprintln!("SKIPPED ({why})");
        return;
    }
    let w = world(dev, "rr-stamps");
    let _ = k.vvl_check();
    use vk::Format as F;
    use vk::ImageUsageFlags as U;
    let (sw, sh) = (16u32, 8u32);
    let n = (sw * sh) as usize;
    // The title's targets: RT0 sRGB (two contents, one per copy), RT1, RT2.
    let src = [
        image(
            dev,
            F::R8G8B8A8_SRGB,
            (sw, sh),
            U::SAMPLED | U::COLOR_ATTACHMENT,
        ),
        image(dev, F::R8G8B8A8_UNORM, (sw, sh), U::SAMPLED),
        image(dev, F::R8G8B8A8_UNORM, (sw, sh), U::SAMPLED),
    ];
    let sets: Vec<_> = (0..6)
        .map(|_| image(dev, F::R8G8B8A8_UNORM, (sw, sh), U::SAMPLED))
        .collect();
    let dummy = image(dev, F::R8G8B8A8_UNORM, (1, 1), U::SAMPLED);
    let out_usage = U::STORAGE | U::SAMPLED;
    let albedo = image(dev, F::R16G16B16A16_SFLOAT, (sw, sh), out_usage);
    let specular = image(dev, F::R16G16B16A16_SFLOAT, (sw, sh), out_usage);
    let normals = image(dev, F::R16G16B16A16_SFLOAT, (sw, sh), out_usage);
    let hit_out = image(dev, F::R16_SFLOAT, (sw, sh), out_usage);
    let bias = image(dev, F::R8_UNORM, (sw, sh), out_usage);
    let buf = |bytes: u64, usage: vk::BufferUsageFlags| {
        dev.buffer(
            bytes,
            usage | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            host(),
        )
        .unwrap()
    };
    let state = buf(STATE_BYTES, vk::BufferUsageFlags::STORAGE_BUFFER);
    state.words()[..32].fill(0);
    let up = buf(n as u64 * 4, vk::BufferUsageFlags::empty());
    let out = buf(n as u64 * 8, vk::BufferUsageFlags::empty());
    let fill = |r: &mut Box<Recorder>, img: vk::Image, word: u32| {
        up.words()[..n].fill(word);
        r.copy_buffer_to_image(img, up.buffer, &[region((sw, sh))]);
    };
    // RT1: gloss 0 (rough), normal +z; RT2: specular 128.
    let nz = reference::oct24_encode([0.0, 0.0, 1.0]);
    let mut r = w.recorder(dev);
    fill(
        &mut r,
        src[1].0,
        u32::from_le_bytes([0, nz[0], nz[1], nz[2]]),
    );
    w.run(dev, r.finish().unwrap());
    let mut r = w.recorder(dev);
    fill(&mut r, src[2].0, u32::from_le_bytes([128, 128, 128, 255]));
    w.run(dev, r.finish().unwrap());
    let binds = RrPrepBinds {
        gb: [
            [sets[0].2, sets[1].2, sets[2].2],
            [sets[3].2, sets[4].2, sets[5].2],
        ],
        hit: [dummy.2, dummy.2],
        depth: dummy.2,
        color: dummy.2,
        reactive: dummy.2,
        transparency: dummy.2,
        albedo: albedo.2,
        specular: specular.2,
        normals: normals.2,
        hit_out: hit_out.2,
        bias: bias.2,
        state: state.buffer,
    };
    // The runtime's copy: the three targets into set `set`, then the stamp.
    let copy = |r: &mut Box<Recorder>, set: usize, k: u32| {
        r.external_foreign(|cb| {
            let layer = vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .layer_count(1);
            let reg = [vk::ImageCopy::default()
                .src_subresource(layer)
                .dst_subresource(layer)
                .extent(vk::Extent3D {
                    width: sw,
                    height: sh,
                    depth: 1,
                })];
            for rt in 0..3 {
                // SAFETY: a recording command buffer; live images in GENERAL.
                unsafe {
                    dev.device.cmd_copy_image(
                        cb,
                        src[rt].0,
                        vk::ImageLayout::GENERAL,
                        sets[set * 3 + rt].0,
                        vk::ImageLayout::GENERAL,
                        &reg,
                    )
                };
            }
            record_stamp(
                dev,
                cb,
                state.buffer,
                if set == 0 { STATE_GB_A } else { STATE_GB_B },
                k,
                1,
            );
        })
        .unwrap();
    };
    let eval = |r: &mut Box<Recorder>, e: u32| {
        let push = RrPush {
            size: [sw, sh],
            flags: F_SRGB,
            eval: e,
            gens: 1,
            hold: 1,
            ..Default::default()
        };
        assert!(
            r.external_foreign(|cb| record_rr_prep(dev, cb, &binds, &push))
                .unwrap()
        );
        r.copy_image_to_buffer(out.buffer, albedo.0, &[region((sw, sh))]);
    };
    let albedo_red = || {
        let w = out.words()[0];
        f16_value(w as u16)
    };
    // Copy 1 (RT0 = 200) into A, then evaluation 1: fresh A.
    let mut r = w.recorder(dev);
    fill(&mut r, src[0].0, u32::from_le_bytes([200, 10, 10, 255]));
    copy(&mut r, 0, 1);
    eval(&mut r, 1);
    w.run(dev, r.finish().unwrap());
    let want_a = reference::srgb_to_linear(200.0 / 255.0);
    assert!(
        close(albedo_red(), want_a),
        "A: {} vs {want_a}",
        albedo_red()
    );
    assert_eq!(
        state.words()[1..4],
        [0, 1, 1],
        "A's stamp: after no evaluation"
    );
    // Copy 2 (RT0 = 60) into B, evaluation 2: fresh B.
    let mut r = w.recorder(dev);
    fill(&mut r, src[0].0, u32::from_le_bytes([60, 10, 10, 255]));
    copy(&mut r, 1, 2);
    eval(&mut r, 2);
    w.run(dev, r.finish().unwrap());
    let want_b = reference::srgb_to_linear(60.0 / 255.0);
    assert!(
        close(albedo_red(), want_b),
        "B: {} vs {want_b}",
        albedo_red()
    );
    assert_eq!(
        state.words()[4..7],
        [1, 2, 1],
        "B's stamp: after evaluation 1"
    );
    // No copy: evaluation 3 holds B; evaluation 4 is stale (neutral).
    let mut r = w.recorder(dev);
    eval(&mut r, 3);
    w.run(dev, r.finish().unwrap());
    assert!(close(albedo_red(), want_b), "held: {}", albedo_red());
    let mut r = w.recorder(dev);
    eval(&mut r, 4);
    w.run(dev, r.finish().unwrap());
    assert!(
        close(albedo_red(), reference::UNWRITTEN),
        "stale: {}",
        albedo_red()
    );
    let c = &state.words()[13..18];
    assert_eq!(c, [2, 1, 1, 0, 4], "fresh, held, stale; hit fresh, none");
    assert_eq!(state.words()[0], 4);
    dev.free(&state);
    dev.free(&up);
    dev.free(&out);
    let mut imgs: Vec<_> = src.into_iter().collect();
    imgs.extend(sets);
    imgs.extend([dummy, albedo, specular, normals, hit_out, bias]);
    destroy(dev, &imgs);
    w.end(dev);
    k.vvl_check().unwrap();
}
