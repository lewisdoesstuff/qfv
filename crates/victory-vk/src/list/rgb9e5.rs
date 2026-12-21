//! An R9G9B9E5 image written by a program (DLSS on Vulkan, victory-gpu
//! `vklist::dlss`): `VK_FORMAT_E5B9G9R9_UFLOAT_PACK32` has no storage (nor
//! blit-destination) support on the cards, so the writer renders into an
//! `R16G16B16A16_SFLOAT` image and [`record_rgb9e5_pack`] packs that into
//! an `R32_UINT` storage view of the R9G9B9E5 image (legal where the image
//! was made `MUTABLE_FORMAT | EXTENDED_USAGE` listing `R32_UINT`, as
//! `fmt::view_family(67)` has it, with `STORAGE` usage).
//!
//! The encoding is `EXT_texture_shared_exponent`'s (D3D's
//! `DXGI_FORMAT_R9G9B9E5_SHAREDEXP`), N = 9, B = 15, Emax = 31, evaluated
//! exactly: each channel clamped to `[0, 65408]` (NaN and negatives to 0,
//! +inf to 65408), `exp = max(-16, floor(log2(max))) + 16`, one more when
//! `floor(max / 2^(exp - 24) + 0.5)` is 512, and each channel
//! `floor(c / 2^(exp - 24) + 0.5)`. The program does it in integers from the
//! float bits (the clamp by the bits' order, `floor(log2)` the exponent
//! field, the rounding an integer shift with half added), so no float
//! comparison, `log2` or min/max of the driver's can change a bit. The
//! tests check it against [`rgb9e5_reference`] (the spec's formulas in f64)
//! on the CPU and on the card.
//!
//! Source (glslang 16.1 on t3, `~/vb/vktools/native/bin/glslang -V
//! --target-env vulkan1.3 -x`; `spirv-val --target-env vulkan1.3` clean):
//!
//! ```glsl
//! #version 460
//! layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
//! layout(set = 0, binding = 0, rgba16f) uniform readonly image2D src;
//! layout(set = 0, binding = 1, r32ui) uniform writeonly uimage2D dst;
//! layout(push_constant) uniform P { uvec2 size; } p;
//! // A channel's bits: NaN and negative (sign set) -> 0, above 65408 (+inf
//! // too) -> 65408 (0x477f8000). Non-negative floats order as their bits.
//! uint clamped(float c) {
//!     uint b = floatBitsToUint(c);
//!     return b > 0x7f800000u ? 0u : min(b, 0x477f8000u);
//! }
//! // floor(c / 2^(e - 24) + 0.5) of the clamped channel `b`, exactly.
//! uint mant(uint b, uint e) {
//!     uint be = b >> 23;
//!     uint m = b & 0x7fffffu;
//!     if (be == 0u) { be = 1u; } else { m |= 0x800000u; }
//!     uint shift = min(e + 126u - be, 25u);
//!     return (m + (1u << (shift - 1u))) >> shift;
//! }
//! void main() {
//!     uvec2 xy = gl_GlobalInvocationID.xy;
//!     if (xy.x >= p.size.x || xy.y >= p.size.y) { return; }
//!     vec4 c = imageLoad(src, ivec2(xy));
//!     uint r = clamped(c.r);
//!     uint g = clamped(c.g);
//!     uint b = clamped(c.b);
//!     uint top = max(r, max(g, b));
//!     uint e = uint(max(int(top >> 23) - 111, 0));
//!     if (mant(top, e) == 512u) { e += 1u; }
//!     uint rm = min(mant(r, e), 511u);
//!     uint gm = min(mant(g, e), 511u);
//!     uint bm = min(mant(b, e), 511u);
//!     imageStore(dst, ivec2(xy), uvec4((e << 27) | (bm << 18) | (gm << 9) | rm, 0u, 0u, 0u));
//! }
//! ```
//!
//! `shift` is at least 15 (`e >= top's exponent - 111`, a channel's
//! exponent at most top's) and capped at 25, past which every 24-bit
//! mantissa rounds to 0. `exp` stays at most 31: 65408 is `511 * 2^7`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;

use crate::shader::pipeline::WithRobustness;

use crate::device::Device;

/// What [`record_rgb9e5_pack`] did, for victory-gpu's lines: `[dispatches,
/// refused (no push descriptors or no program)]`.
pub static RGB9E5_PACK_COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The program, made at the first use on a device and kept for the process
/// (one device per process, as `twin_copy`'s).
struct Packer {
    device: vk::Device,
    /// Kept with the layout made from it (never destroyed, as it).
    #[allow(dead_code)]
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

fn packer(d: &Device) -> Option<&'static Packer> {
    static P: OnceLock<Option<Packer>> = OnceLock::new();
    let p = P.get_or_init(|| make(&d.device)).as_ref()?;
    (p.device == d.device.handle()).then_some(p)
}

fn make(d: &ash::Device) -> Option<Packer> {
    let bindings = [0, 1].map(|b| {
        vk::DescriptorSetLayoutBinding::default()
            .binding(b)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
    });
    // SAFETY: valid create infos; everything made here is kept for the
    // process.
    let set_layout = unsafe {
        d.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default()
                .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
                .bindings(&bindings),
            None,
        )
    }
    .map_err(|r| tracing::warn!(?r, "vk: no R9G9B9E5 packer set layout"))
    .ok()?;
    let push = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .size(8)];
    let sets = [set_layout];
    // SAFETY: as above.
    let layout = unsafe {
        d.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&sets)
                .push_constant_ranges(&push),
            None,
        )
    }
    .map_err(|r| tracing::warn!(?r, "vk: no R9G9B9E5 packer layout"))
    .ok()?;
    // SAFETY: SPIR-V from glslang (above), spirv-val clean.
    let cs = unsafe {
        d.create_shader_module(
            &vk::ShaderModuleCreateInfo::default().code(RGB9E5_PACK),
            None,
        )
    }
    .map_err(|r| tracing::warn!(?r, "vk: no R9G9B9E5 packer module"))
    .ok()?;
    let mut rob = crate::shader::pipeline::robustness(false);
    let ci = [vk::ComputePipelineCreateInfo::default()
        .stage(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(cs)
                .name(c"main")
                .with_robustness(&mut rob),
        )
        .layout(layout)];
    // SAFETY: valid create info; the module outlives the call.
    let made = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) };
    // SAFETY: the pipeline (if made) holds what it needs.
    unsafe { d.destroy_shader_module(cs, None) };
    let pipeline = match made {
        Ok(p) => p[0],
        Err((_, r)) => {
            tracing::warn!(?r, "vk: no R9G9B9E5 packer program");
            return None;
        }
    };
    Some(Packer {
        device: d.handle(),
        set_layout,
        layout,
        pipeline,
    })
}

/// Whether [`record_rgb9e5_pack`] can record on `dev` (push descriptors
/// on, the program made).
pub fn rgb9e5_pack_ok(dev: &Device) -> bool {
    dev.push_desc.is_some() && packer(dev).is_some()
}

/// Records into `cb` the packing of `src` (a storage view of an
/// `R16G16B16A16_SFLOAT` image) into `dst` (an `R32_UINT` storage view of
/// an R9G9B9E5 image), `extent` texels from the origin, both in `GENERAL`.
/// Binds a compute pipeline, pushes set 0 and 8 bytes of push constants:
/// the caller sets its own state again afterwards
/// (`list::Recorder::external_foreign` does) and orders the dispatch with
/// barriers. False if nothing was recorded.
pub fn record_rgb9e5_pack(
    dev: &Device,
    cb: vk::CommandBuffer,
    src: vk::ImageView,
    dst: vk::ImageView,
    extent: vk::Extent2D,
) -> bool {
    let (Some(p), Some(push)) = (packer(dev), dev.push_desc.as_ref()) else {
        RGB9E5_PACK_COUNTS[1].fetch_add(1, Ordering::Relaxed);
        return false;
    };
    let src_info = [vk::DescriptorImageInfo::default()
        .image_view(src)
        .image_layout(vk::ImageLayout::GENERAL)];
    let dst_info = [vk::DescriptorImageInfo::default()
        .image_view(dst)
        .image_layout(vk::ImageLayout::GENERAL)];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&src_info),
        vk::WriteDescriptorSet::default()
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&dst_info),
    ];
    let mut pc = [0u8; 8];
    pc[0..4].copy_from_slice(&extent.width.to_le_bytes());
    pc[4..8].copy_from_slice(&extent.height.to_le_bytes());
    // SAFETY: a recording command buffer of `dev` outside a render pass;
    // our pipeline and layout; the caller's views are alive until the
    // commands have run, their images in GENERAL.
    unsafe {
        dev.device
            .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.pipeline);
        push.cmd_push_descriptor_set(cb, vk::PipelineBindPoint::COMPUTE, p.layout, 0, &writes);
        dev.device
            .cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
        dev.device
            .cmd_dispatch(cb, extent.width.div_ceil(8), extent.height.div_ceil(8), 1);
    }
    RGB9E5_PACK_COUNTS[0].fetch_add(1, Ordering::Relaxed);
    true
}

/// The R9G9B9E5 bits of `rgb` by the spec's formulas (f64; every step is
/// exact for f32 inputs: powers of two, and a 24-bit mantissa shifted).
#[cfg(test)]
pub(crate) fn rgb9e5_reference(rgb: [f32; 3]) -> u32 {
    const MAX: f64 = 511.0 / 512.0 * 65536.0;
    let c = rgb.map(|v| {
        let v = f64::from(v);
        if v.is_nan() || v <= 0.0 {
            0.0
        } else {
            v.min(MAX)
        }
    });
    let top = c[0].max(c[1]).max(c[2]);
    // floor(log2(top)) of a positive f64 (all are normal here), exactly.
    let log = if top == 0.0 {
        i32::MIN
    } else {
        ((top.to_bits() >> 52) & 0x7ff) as i32 - 1023
    };
    let mut exp = log.max(-16) + 16;
    let scale = |e: i32| 2f64.powi(e - 24);
    if (top / scale(exp) + 0.5).floor() == 512.0 {
        exp += 1;
    }
    let m = c.map(|v| ((v / scale(exp) + 0.5).floor() as u32).min(511));
    ((exp as u32) << 27) | (m[2] << 18) | (m[1] << 9) | m[0]
}

/// The program's integer steps on the CPU (the source above, line for
/// line), to hold them to [`rgb9e5_reference`] over many more values than
/// the card test.
#[cfg(test)]
fn rgb9e5_as_program(rgb: [f32; 3]) -> u32 {
    let clamped = |c: f32| {
        let b = c.to_bits();
        if b > 0x7f80_0000 {
            0
        } else {
            b.min(0x477f_8000)
        }
    };
    let mant = |b: u32, e: u32| {
        let mut be = b >> 23;
        let mut m = b & 0x7f_ffff;
        if be == 0 {
            be = 1;
        } else {
            m |= 0x80_0000;
        }
        let shift = (e + 126 - be).min(25);
        (m + (1 << (shift - 1))) >> shift
    };
    let [r, g, b] = rgb.map(clamped);
    let top = r.max(g).max(b);
    let mut e = ((top >> 23) as i32 - 111).max(0) as u32;
    if mant(top, e) == 512 {
        e += 1;
    }
    let [rm, gm, bm] = [r, g, b].map(|c| mant(c, e).min(511));
    (e << 27) | (bm << 18) | (gm << 9) | rm
}

/// The value R9G9B9E5 bits stand for (the spec's decode).
#[cfg(test)]
pub(crate) fn rgb9e5_decode(bits: u32) -> [f64; 3] {
    let e = (bits >> 27) as i32;
    let s = 2f64.powi(e - 24);
    [0, 9, 18].map(|at| f64::from((bits >> at) & 0x1ff) * s)
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
mod tests {
    use super::*;

    /// Known encodings (by hand from the spec), the edges, and the
    /// program's integer steps equal to the spec's formulas over every
    /// pattern class: zeros, signs, NaNs, infinities, subnormals, the
    /// clamp, the carry and a sweep of finite values.
    #[test]
    fn vk_cpu_rgb9e5_program_steps_match_the_spec() {
        let f = rgb9e5_reference;
        // 1.0: exp 16, mantissa 1.0 / 2^(16 - 24) = 256.
        assert_eq!(
            f([1.0, 1.0, 1.0]),
            (16 << 27) | (256 << 18) | (256 << 9) | 256
        );
        assert_eq!(f([0.0, 0.0, 0.0]), 0);
        // NaN and negatives are 0; +inf and anything above clamp to 65408.
        assert_eq!(f([f32::NAN, -1.0, -0.0]), 0);
        let top = (31 << 27) | (511 << 18) | (511 << 9) | 511;
        assert_eq!(f([f32::INFINITY, 1e9, 65408.0]), top);
        // 12.5: floor(log2) 3, exp 19, mantissa 12.5 * 2^5 = 400.
        assert_eq!(f([12.5, 0.0, 0.0]), (19 << 27) | 400);
        // The carry: 511.8 rounds to 512 at exp 24 (step 1), so exp 25
        // and 511.8 / 2 rounds to 256.
        let carry = 511.8f32;
        assert_eq!(f([carry, 0.0, 0.0]) >> 27, 25);
        assert_eq!(f([carry, 0.0, 0.0]) & 0x1ff, 256);
        // The smallest step (2^-24) and below half of it.
        assert_eq!(f([2f32.powi(-24), 0.0, 0.0]), 1);
        assert_eq!(f([2f32.powi(-26), 0.0, 0.0]), 0);
        let mut vals: Vec<f32> = vec![
            0.0,
            -0.0,
            f32::NAN,
            -f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::from_bits(0x007f_ffff),
            65408.0,
            65407.99,
            65535.0,
            65536.0,
            511.5,
            511.49,
            0.999_999_9,
            1.0,
            2f32.powi(-16),
            2f32.powi(-17),
            2f32.powi(-24),
            1.5 * 2f32.powi(-25),
            12.5,
        ];
        let mut x = 0x1234_5678u32;
        for _ in 0..20_000 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            vals.push(f32::from_bits(x));
            // Finite values of every useful exponent, often near a step.
            let e = (x >> 8) % 48;
            vals.push((x & 0xffff) as f32 * 2f32.powi(e as i32 - 40));
        }
        for (i, &a) in vals.iter().enumerate() {
            for rgb in [
                [a, 0.0, 0.0],
                [0.0, a, 0.0],
                [0.0, 0.0, a],
                [
                    a,
                    vals[(i * 7 + 3) % vals.len()],
                    vals[(i * 13 + 5) % vals.len()],
                ],
            ] {
                assert_eq!(
                    rgb9e5_as_program(rgb),
                    f(rgb),
                    "{rgb:?} ({:#x} {:#x} {:#x})",
                    rgb[0].to_bits(),
                    rgb[1].to_bits(),
                    rgb[2].to_bits()
                );
            }
        }
        // Every encoding of a finite value decodes to within half a step
        // of the clamped value (the largest channel).
        for &a in &vals {
            if !a.is_finite() || a <= 0.0 {
                continue;
            }
            let bits = f([a, 0.0, 0.0]);
            let step = 2f64.powi((bits >> 27) as i32 - 24);
            let want = f64::from(a).min(65408.0);
            assert!(
                (rgb9e5_decode(bits)[0] - want).abs() <= step / 2.0,
                "{a}: {bits:#x}"
            );
        }
    }

    /// The program's words are SPIR-V for Vulkan 1.3's 1.6, one compute
    /// entry point `main` of 8x8x1, two storage images and no capability
    /// past `Shader` (the format is named: no read-without-format).
    #[test]
    fn vk_cpu_rgb9e5_program_is_the_expected_spirv() {
        let w = RGB9E5_PACK;
        assert_eq!(w[0], 0x0723_0203, "magic");
        assert_eq!(w[1], 0x0001_0600, "SPIR-V 1.6");
        let mut at = 5;
        let (mut caps, mut entry, mut size, mut images) = (Vec::new(), None, None, 0);
        while at < w.len() {
            let (n, op) = ((w[at] >> 16) as usize, w[at] & 0xffff);
            assert!(n > 0 && at + n <= w.len(), "instruction at word {at}");
            let ins = &w[at..at + n];
            match op {
                17 => caps.push(ins[1]),
                15 => entry = Some(ins[1]),
                16 if ins[2] == 17 => size = Some([ins[3], ins[4], ins[5]]),
                25 => images += 1,
                _ => {}
            }
            at += n;
        }
        assert_eq!(caps, [1], "Shader only");
        assert_eq!(entry, Some(5), "GLCompute");
        assert_eq!(size, Some([8, 8, 1]));
        assert_eq!(images, 2, "rgba16f and r32ui");
    }
}

/// `RGB9E5_PACK` above (`record_rgb9e5_pack`).
pub(crate) const RGB9E5_PACK: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x000000c7, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0009000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x0000004d, 0x00000054, 0x0000006b,
    0x000000b2, 0x00060010, 0x00000004, 0x00000011, 0x00000008, 0x00000008, 0x00000001, 0x00030003,
    0x00000002, 0x000001cc, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00050005, 0x0000000b,
    0x6d616c63, 0x28646570, 0x003b3166, 0x00030005, 0x0000000a, 0x00000063, 0x00050005, 0x00000011,
    0x746e616d, 0x3b317528, 0x003b3175, 0x00030005, 0x0000000f, 0x00000062, 0x00030005, 0x00000010,
    0x00000065, 0x00030005, 0x00000013, 0x00000062, 0x00030005, 0x00000025, 0x00006562, 0x00030005,
    0x0000002a, 0x0000006d, 0x00040005, 0x00000037, 0x66696873, 0x00000074, 0x00030005, 0x0000004a,
    0x00007978, 0x00080005, 0x0000004d, 0x475f6c67, 0x61626f6c, 0x766e496c, 0x7461636f, 0x496e6f69,
    0x00000044, 0x00030005, 0x00000052, 0x00000050, 0x00050006, 0x00000052, 0x00000000, 0x657a6973,
    0x00000000, 0x00030005, 0x00000054, 0x00000070, 0x00030005, 0x00000068, 0x00000063, 0x00030005,
    0x0000006b, 0x00637273, 0x00030005, 0x00000071, 0x00000072, 0x00040005, 0x00000072, 0x61726170,
    0x0000006d, 0x00030005, 0x00000076, 0x00000067, 0x00040005, 0x00000077, 0x61726170, 0x0000006d,
    0x00030005, 0x0000007b, 0x00000062, 0x00040005, 0x0000007c, 0x61726170, 0x0000006d, 0x00030005,
    0x00000081, 0x00706f74, 0x00030005, 0x00000087, 0x00000065, 0x00040005, 0x0000008f, 0x61726170,
    0x0000006d, 0x00040005, 0x00000091, 0x61726170, 0x0000006d, 0x00030005, 0x0000009a, 0x00006d72,
    0x00040005, 0x0000009b, 0x61726170, 0x0000006d, 0x00040005, 0x0000009d, 0x61726170, 0x0000006d,
    0x00030005, 0x000000a2, 0x00006d67, 0x00040005, 0x000000a3, 0x61726170, 0x0000006d, 0x00040005,
    0x000000a5, 0x61726170, 0x0000006d, 0x00030005, 0x000000a9, 0x00006d62, 0x00040005, 0x000000aa,
    0x61726170, 0x0000006d, 0x00040005, 0x000000ac, 0x61726170, 0x0000006d, 0x00030005, 0x000000b2,
    0x00747364, 0x00040047, 0x0000004d, 0x0000000b, 0x0000001c, 0x00030047, 0x00000052, 0x00000002,
    0x00050048, 0x00000052, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x0000006b, 0x00000018,
    0x00040047, 0x0000006b, 0x00000021, 0x00000000, 0x00040047, 0x0000006b, 0x00000022, 0x00000000,
    0x00030047, 0x000000b2, 0x00000019, 0x00040047, 0x000000b2, 0x00000021, 0x00000001, 0x00040047,
    0x000000b2, 0x00000022, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
    0x00030016, 0x00000006, 0x00000020, 0x00040020, 0x00000007, 0x00000007, 0x00000006, 0x00040015,
    0x00000008, 0x00000020, 0x00000000, 0x00040021, 0x00000009, 0x00000008, 0x00000007, 0x00040020,
    0x0000000d, 0x00000007, 0x00000008, 0x00050021, 0x0000000e, 0x00000008, 0x0000000d, 0x0000000d,
    0x0004002b, 0x00000008, 0x00000017, 0x7f800000, 0x00020014, 0x00000018, 0x0004002b, 0x00000008,
    0x0000001d, 0x00000000, 0x0004002b, 0x00000008, 0x00000020, 0x477f8000, 0x00040015, 0x00000027,
    0x00000020, 0x00000001, 0x0004002b, 0x00000027, 0x00000028, 0x00000017, 0x0004002b, 0x00000008,
    0x0000002c, 0x007fffff, 0x0004002b, 0x00000008, 0x00000032, 0x00000001, 0x0004002b, 0x00000008,
    0x00000034, 0x00800000, 0x0004002b, 0x00000008, 0x00000039, 0x0000007e, 0x0004002b, 0x00000008,
    0x0000003d, 0x00000019, 0x00040017, 0x00000048, 0x00000008, 0x00000002, 0x00040020, 0x00000049,
    0x00000007, 0x00000048, 0x00040017, 0x0000004b, 0x00000008, 0x00000003, 0x00040020, 0x0000004c,
    0x00000001, 0x0000004b, 0x0004003b, 0x0000004c, 0x0000004d, 0x00000001, 0x0003001e, 0x00000052,
    0x00000048, 0x00040020, 0x00000053, 0x00000009, 0x00000052, 0x0004003b, 0x00000053, 0x00000054,
    0x00000009, 0x0004002b, 0x00000027, 0x00000055, 0x00000000, 0x00040020, 0x00000056, 0x00000009,
    0x00000008, 0x00040017, 0x00000066, 0x00000006, 0x00000004, 0x00040020, 0x00000067, 0x00000007,
    0x00000066, 0x00090019, 0x00000069, 0x00000006, 0x00000001, 0x00000000, 0x00000000, 0x00000000,
    0x00000002, 0x00000002, 0x00040020, 0x0000006a, 0x00000000, 0x00000069, 0x0004003b, 0x0000006a,
    0x0000006b, 0x00000000, 0x00040017, 0x0000006e, 0x00000027, 0x00000002, 0x0004002b, 0x00000008,
    0x0000007d, 0x00000002, 0x0004002b, 0x00000027, 0x0000008b, 0x0000006f, 0x0004002b, 0x00000008,
    0x00000094, 0x00000200, 0x0004002b, 0x00000008, 0x000000a0, 0x000001ff, 0x00090019, 0x000000b0,
    0x00000008, 0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000002, 0x00000021, 0x00040020,
    0x000000b1, 0x00000000, 0x000000b0, 0x0004003b, 0x000000b1, 0x000000b2, 0x00000000, 0x0004002b,
    0x00000027, 0x000000b7, 0x0000001b, 0x0004002b, 0x00000027, 0x000000ba, 0x00000012, 0x0004002b,
    0x00000027, 0x000000be, 0x00000009, 0x00040017, 0x000000c3, 0x00000008, 0x00000004, 0x0004002b,
    0x00000008, 0x000000c5, 0x00000008, 0x0006002c, 0x0000004b, 0x000000c6, 0x000000c5, 0x000000c5,
    0x00000032, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x0004003b, 0x00000049, 0x0000004a, 0x00000007, 0x0004003b, 0x00000067, 0x00000068, 0x00000007,
    0x0004003b, 0x0000000d, 0x00000071, 0x00000007, 0x0004003b, 0x00000007, 0x00000072, 0x00000007,
    0x0004003b, 0x0000000d, 0x00000076, 0x00000007, 0x0004003b, 0x00000007, 0x00000077, 0x00000007,
    0x0004003b, 0x0000000d, 0x0000007b, 0x00000007, 0x0004003b, 0x00000007, 0x0000007c, 0x00000007,
    0x0004003b, 0x0000000d, 0x00000081, 0x00000007, 0x0004003b, 0x0000000d, 0x00000087, 0x00000007,
    0x0004003b, 0x0000000d, 0x0000008f, 0x00000007, 0x0004003b, 0x0000000d, 0x00000091, 0x00000007,
    0x0004003b, 0x0000000d, 0x0000009a, 0x00000007, 0x0004003b, 0x0000000d, 0x0000009b, 0x00000007,
    0x0004003b, 0x0000000d, 0x0000009d, 0x00000007, 0x0004003b, 0x0000000d, 0x000000a2, 0x00000007,
    0x0004003b, 0x0000000d, 0x000000a3, 0x00000007, 0x0004003b, 0x0000000d, 0x000000a5, 0x00000007,
    0x0004003b, 0x0000000d, 0x000000a9, 0x00000007, 0x0004003b, 0x0000000d, 0x000000aa, 0x00000007,
    0x0004003b, 0x0000000d, 0x000000ac, 0x00000007, 0x0004003d, 0x0000004b, 0x0000004e, 0x0000004d,
    0x0007004f, 0x00000048, 0x0000004f, 0x0000004e, 0x0000004e, 0x00000000, 0x00000001, 0x0003003e,
    0x0000004a, 0x0000004f, 0x00050041, 0x0000000d, 0x00000050, 0x0000004a, 0x0000001d, 0x0004003d,
    0x00000008, 0x00000051, 0x00000050, 0x00060041, 0x00000056, 0x00000057, 0x00000054, 0x00000055,
    0x0000001d, 0x0004003d, 0x00000008, 0x00000058, 0x00000057, 0x000500ae, 0x00000018, 0x00000059,
    0x00000051, 0x00000058, 0x000400a8, 0x00000018, 0x0000005a, 0x00000059, 0x000300f7, 0x0000005c,
    0x00000000, 0x000400fa, 0x0000005a, 0x0000005b, 0x0000005c, 0x000200f8, 0x0000005b, 0x00050041,
    0x0000000d, 0x0000005d, 0x0000004a, 0x00000032, 0x0004003d, 0x00000008, 0x0000005e, 0x0000005d,
    0x00060041, 0x00000056, 0x0000005f, 0x00000054, 0x00000055, 0x00000032, 0x0004003d, 0x00000008,
    0x00000060, 0x0000005f, 0x000500ae, 0x00000018, 0x00000061, 0x0000005e, 0x00000060, 0x000200f9,
    0x0000005c, 0x000200f8, 0x0000005c, 0x000700f5, 0x00000018, 0x00000062, 0x00000059, 0x00000005,
    0x00000061, 0x0000005b, 0x000300f7, 0x00000064, 0x00000000, 0x000400fa, 0x00000062, 0x00000063,
    0x00000064, 0x000200f8, 0x00000063, 0x000100fd, 0x000200f8, 0x00000064, 0x0004003d, 0x00000069,
    0x0000006c, 0x0000006b, 0x0004003d, 0x00000048, 0x0000006d, 0x0000004a, 0x0004007c, 0x0000006e,
    0x0000006f, 0x0000006d, 0x00050062, 0x00000066, 0x00000070, 0x0000006c, 0x0000006f, 0x0003003e,
    0x00000068, 0x00000070, 0x00050041, 0x00000007, 0x00000073, 0x00000068, 0x0000001d, 0x0004003d,
    0x00000006, 0x00000074, 0x00000073, 0x0003003e, 0x00000072, 0x00000074, 0x00050039, 0x00000008,
    0x00000075, 0x0000000b, 0x00000072, 0x0003003e, 0x00000071, 0x00000075, 0x00050041, 0x00000007,
    0x00000078, 0x00000068, 0x00000032, 0x0004003d, 0x00000006, 0x00000079, 0x00000078, 0x0003003e,
    0x00000077, 0x00000079, 0x00050039, 0x00000008, 0x0000007a, 0x0000000b, 0x00000077, 0x0003003e,
    0x00000076, 0x0000007a, 0x00050041, 0x00000007, 0x0000007e, 0x00000068, 0x0000007d, 0x0004003d,
    0x00000006, 0x0000007f, 0x0000007e, 0x0003003e, 0x0000007c, 0x0000007f, 0x00050039, 0x00000008,
    0x00000080, 0x0000000b, 0x0000007c, 0x0003003e, 0x0000007b, 0x00000080, 0x0004003d, 0x00000008,
    0x00000082, 0x00000071, 0x0004003d, 0x00000008, 0x00000083, 0x00000076, 0x0004003d, 0x00000008,
    0x00000084, 0x0000007b, 0x0007000c, 0x00000008, 0x00000085, 0x00000001, 0x00000029, 0x00000083,
    0x00000084, 0x0007000c, 0x00000008, 0x00000086, 0x00000001, 0x00000029, 0x00000082, 0x00000085,
    0x0003003e, 0x00000081, 0x00000086, 0x0004003d, 0x00000008, 0x00000088, 0x00000081, 0x000500c2,
    0x00000008, 0x00000089, 0x00000088, 0x00000028, 0x0004007c, 0x00000027, 0x0000008a, 0x00000089,
    0x00050082, 0x00000027, 0x0000008c, 0x0000008a, 0x0000008b, 0x0007000c, 0x00000027, 0x0000008d,
    0x00000001, 0x0000002a, 0x0000008c, 0x00000055, 0x0004007c, 0x00000008, 0x0000008e, 0x0000008d,
    0x0003003e, 0x00000087, 0x0000008e, 0x0004003d, 0x00000008, 0x00000090, 0x00000081, 0x0003003e,
    0x0000008f, 0x00000090, 0x0004003d, 0x00000008, 0x00000092, 0x00000087, 0x0003003e, 0x00000091,
    0x00000092, 0x00060039, 0x00000008, 0x00000093, 0x00000011, 0x0000008f, 0x00000091, 0x000500aa,
    0x00000018, 0x00000095, 0x00000093, 0x00000094, 0x000300f7, 0x00000097, 0x00000000, 0x000400fa,
    0x00000095, 0x00000096, 0x00000097, 0x000200f8, 0x00000096, 0x0004003d, 0x00000008, 0x00000098,
    0x00000087, 0x00050080, 0x00000008, 0x00000099, 0x00000098, 0x00000032, 0x0003003e, 0x00000087,
    0x00000099, 0x000200f9, 0x00000097, 0x000200f8, 0x00000097, 0x0004003d, 0x00000008, 0x0000009c,
    0x00000071, 0x0003003e, 0x0000009b, 0x0000009c, 0x0004003d, 0x00000008, 0x0000009e, 0x00000087,
    0x0003003e, 0x0000009d, 0x0000009e, 0x00060039, 0x00000008, 0x0000009f, 0x00000011, 0x0000009b,
    0x0000009d, 0x0007000c, 0x00000008, 0x000000a1, 0x00000001, 0x00000026, 0x0000009f, 0x000000a0,
    0x0003003e, 0x0000009a, 0x000000a1, 0x0004003d, 0x00000008, 0x000000a4, 0x00000076, 0x0003003e,
    0x000000a3, 0x000000a4, 0x0004003d, 0x00000008, 0x000000a6, 0x00000087, 0x0003003e, 0x000000a5,
    0x000000a6, 0x00060039, 0x00000008, 0x000000a7, 0x00000011, 0x000000a3, 0x000000a5, 0x0007000c,
    0x00000008, 0x000000a8, 0x00000001, 0x00000026, 0x000000a7, 0x000000a0, 0x0003003e, 0x000000a2,
    0x000000a8, 0x0004003d, 0x00000008, 0x000000ab, 0x0000007b, 0x0003003e, 0x000000aa, 0x000000ab,
    0x0004003d, 0x00000008, 0x000000ad, 0x00000087, 0x0003003e, 0x000000ac, 0x000000ad, 0x00060039,
    0x00000008, 0x000000ae, 0x00000011, 0x000000aa, 0x000000ac, 0x0007000c, 0x00000008, 0x000000af,
    0x00000001, 0x00000026, 0x000000ae, 0x000000a0, 0x0003003e, 0x000000a9, 0x000000af, 0x0004003d,
    0x000000b0, 0x000000b3, 0x000000b2, 0x0004003d, 0x00000048, 0x000000b4, 0x0000004a, 0x0004007c,
    0x0000006e, 0x000000b5, 0x000000b4, 0x0004003d, 0x00000008, 0x000000b6, 0x00000087, 0x000500c4,
    0x00000008, 0x000000b8, 0x000000b6, 0x000000b7, 0x0004003d, 0x00000008, 0x000000b9, 0x000000a9,
    0x000500c4, 0x00000008, 0x000000bb, 0x000000b9, 0x000000ba, 0x000500c5, 0x00000008, 0x000000bc,
    0x000000b8, 0x000000bb, 0x0004003d, 0x00000008, 0x000000bd, 0x000000a2, 0x000500c4, 0x00000008,
    0x000000bf, 0x000000bd, 0x000000be, 0x000500c5, 0x00000008, 0x000000c0, 0x000000bc, 0x000000bf,
    0x0004003d, 0x00000008, 0x000000c1, 0x0000009a, 0x000500c5, 0x00000008, 0x000000c2, 0x000000c0,
    0x000000c1, 0x00070050, 0x000000c3, 0x000000c4, 0x000000c2, 0x0000001d, 0x0000001d, 0x0000001d,
    0x00050063, 0x000000b3, 0x000000b5, 0x000000c4, 0x00002000, 0x000100fd, 0x00010038, 0x00050036,
    0x00000008, 0x0000000b, 0x00000000, 0x00000009, 0x00030037, 0x00000007, 0x0000000a, 0x000200f8,
    0x0000000c, 0x0004003b, 0x0000000d, 0x00000013, 0x00000007, 0x0004003b, 0x0000000d, 0x0000001a,
    0x00000007, 0x0004003d, 0x00000006, 0x00000014, 0x0000000a, 0x0004007c, 0x00000008, 0x00000015,
    0x00000014, 0x0003003e, 0x00000013, 0x00000015, 0x0004003d, 0x00000008, 0x00000016, 0x00000013,
    0x000500ac, 0x00000018, 0x00000019, 0x00000016, 0x00000017, 0x000300f7, 0x0000001c, 0x00000000,
    0x000400fa, 0x00000019, 0x0000001b, 0x0000001e, 0x000200f8, 0x0000001b, 0x0003003e, 0x0000001a,
    0x0000001d, 0x000200f9, 0x0000001c, 0x000200f8, 0x0000001e, 0x0004003d, 0x00000008, 0x0000001f,
    0x00000013, 0x0007000c, 0x00000008, 0x00000021, 0x00000001, 0x00000026, 0x0000001f, 0x00000020,
    0x0003003e, 0x0000001a, 0x00000021, 0x000200f9, 0x0000001c, 0x000200f8, 0x0000001c, 0x0004003d,
    0x00000008, 0x00000022, 0x0000001a, 0x000200fe, 0x00000022, 0x00010038, 0x00050036, 0x00000008,
    0x00000011, 0x00000000, 0x0000000e, 0x00030037, 0x0000000d, 0x0000000f, 0x00030037, 0x0000000d,
    0x00000010, 0x000200f8, 0x00000012, 0x0004003b, 0x0000000d, 0x00000025, 0x00000007, 0x0004003b,
    0x0000000d, 0x0000002a, 0x00000007, 0x0004003b, 0x0000000d, 0x00000037, 0x00000007, 0x0004003d,
    0x00000008, 0x00000026, 0x0000000f, 0x000500c2, 0x00000008, 0x00000029, 0x00000026, 0x00000028,
    0x0003003e, 0x00000025, 0x00000029, 0x0004003d, 0x00000008, 0x0000002b, 0x0000000f, 0x000500c7,
    0x00000008, 0x0000002d, 0x0000002b, 0x0000002c, 0x0003003e, 0x0000002a, 0x0000002d, 0x0004003d,
    0x00000008, 0x0000002e, 0x00000025, 0x000500aa, 0x00000018, 0x0000002f, 0x0000002e, 0x0000001d,
    0x000300f7, 0x00000031, 0x00000000, 0x000400fa, 0x0000002f, 0x00000030, 0x00000033, 0x000200f8,
    0x00000030, 0x0003003e, 0x00000025, 0x00000032, 0x000200f9, 0x00000031, 0x000200f8, 0x00000033,
    0x0004003d, 0x00000008, 0x00000035, 0x0000002a, 0x000500c5, 0x00000008, 0x00000036, 0x00000035,
    0x00000034, 0x0003003e, 0x0000002a, 0x00000036, 0x000200f9, 0x00000031, 0x000200f8, 0x00000031,
    0x0004003d, 0x00000008, 0x00000038, 0x00000010, 0x00050080, 0x00000008, 0x0000003a, 0x00000038,
    0x00000039, 0x0004003d, 0x00000008, 0x0000003b, 0x00000025, 0x00050082, 0x00000008, 0x0000003c,
    0x0000003a, 0x0000003b, 0x0007000c, 0x00000008, 0x0000003e, 0x00000001, 0x00000026, 0x0000003c,
    0x0000003d, 0x0003003e, 0x00000037, 0x0000003e, 0x0004003d, 0x00000008, 0x0000003f, 0x0000002a,
    0x0004003d, 0x00000008, 0x00000040, 0x00000037, 0x00050082, 0x00000008, 0x00000041, 0x00000040,
    0x00000032, 0x000500c4, 0x00000008, 0x00000042, 0x00000032, 0x00000041, 0x00050080, 0x00000008,
    0x00000043, 0x0000003f, 0x00000042, 0x0004003d, 0x00000008, 0x00000044, 0x00000037, 0x000500c2,
    0x00000008, 0x00000045, 0x00000043, 0x00000044, 0x000200fe, 0x00000045, 0x00010038,
];
