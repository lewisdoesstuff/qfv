//! AMD blocker 2 (12-16): the depth bias of a D24S8 target made as D32S8,
//! on the card. A full-target triangle at a constant depth `z` with a
//! constant bias `B` into a D32S8 image: with `VK_EXT_depth_bias_control`'s
//! float or forced-unorm representation and
//! [`super::pipeline::depth_bias_constant`]'s factor, the depth written is
//! `z + B * 2^-24` (D24's offset) at every depth; without it, the float
//! target's own `B * 2^(e - 23)` (printed). Raw ash (no resource heap), so
//! it runs on lavapipe too.

use ash::vk;

use super::pipeline::{WithRobustness, d24_bias, depth_bias_constant, robustness};
use crate::device::Device;
use crate::testkit::Kit;

/// `gl_Position = (full-target triangle, p.z, 1)`; no fragment stage.
/// glslang 16.1 on t3 (`-V --target-env vulkan1.3 -x`):
///
/// ```glsl
/// #version 460
/// layout(push_constant) uniform P { float z; } p;
/// void main() {
///     vec2 uv = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
///     gl_Position = vec4(uv * 2.0 - 1.0, p.z, 1.0);
/// }
/// ```
const BIAS_VS: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x00000030, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0008000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000c, 0x0000001d, 0x00000027,
    0x00030003, 0x00000002, 0x000001cc, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00030005,
    0x00000009, 0x00007675, 0x00060005, 0x0000000c, 0x565f6c67, 0x65747265, 0x646e4978, 0x00007865,
    0x00060005, 0x0000001b, 0x505f6c67, 0x65567265, 0x78657472, 0x00000000, 0x00060006, 0x0000001b,
    0x00000000, 0x505f6c67, 0x7469736f, 0x006e6f69, 0x00070006, 0x0000001b, 0x00000001, 0x505f6c67,
    0x746e696f, 0x657a6953, 0x00000000, 0x00070006, 0x0000001b, 0x00000002, 0x435f6c67, 0x4470696c,
    0x61747369, 0x0065636e, 0x00070006, 0x0000001b, 0x00000003, 0x435f6c67, 0x446c6c75, 0x61747369,
    0x0065636e, 0x00030005, 0x0000001d, 0x00000000, 0x00030005, 0x00000025, 0x00000050, 0x00040006,
    0x00000025, 0x00000000, 0x0000007a, 0x00030005, 0x00000027, 0x00000070, 0x00040047, 0x0000000c,
    0x0000000b, 0x0000002a, 0x00030047, 0x0000001b, 0x00000002, 0x00050048, 0x0000001b, 0x00000000,
    0x0000000b, 0x00000000, 0x00050048, 0x0000001b, 0x00000001, 0x0000000b, 0x00000001, 0x00050048,
    0x0000001b, 0x00000002, 0x0000000b, 0x00000003, 0x00050048, 0x0000001b, 0x00000003, 0x0000000b,
    0x00000004, 0x00030047, 0x00000025, 0x00000002, 0x00050048, 0x00000025, 0x00000000, 0x00000023,
    0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006,
    0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000002, 0x00040020, 0x00000008, 0x00000007,
    0x00000007, 0x00040015, 0x0000000a, 0x00000020, 0x00000001, 0x00040020, 0x0000000b, 0x00000001,
    0x0000000a, 0x0004003b, 0x0000000b, 0x0000000c, 0x00000001, 0x0004002b, 0x0000000a, 0x0000000e,
    0x00000001, 0x0004002b, 0x0000000a, 0x00000010, 0x00000002, 0x00040017, 0x00000017, 0x00000006,
    0x00000004, 0x00040015, 0x00000018, 0x00000020, 0x00000000, 0x0004002b, 0x00000018, 0x00000019,
    0x00000001, 0x0004001c, 0x0000001a, 0x00000006, 0x00000019, 0x0006001e, 0x0000001b, 0x00000017,
    0x00000006, 0x0000001a, 0x0000001a, 0x00040020, 0x0000001c, 0x00000003, 0x0000001b, 0x0004003b,
    0x0000001c, 0x0000001d, 0x00000003, 0x0004002b, 0x0000000a, 0x0000001e, 0x00000000, 0x0004002b,
    0x00000006, 0x00000020, 0x40000000, 0x0004002b, 0x00000006, 0x00000022, 0x3f800000, 0x0003001e,
    0x00000025, 0x00000006, 0x00040020, 0x00000026, 0x00000009, 0x00000025, 0x0004003b, 0x00000026,
    0x00000027, 0x00000009, 0x00040020, 0x00000028, 0x00000009, 0x00000006, 0x00040020, 0x0000002e,
    0x00000003, 0x00000017, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
    0x00000005, 0x0004003b, 0x00000008, 0x00000009, 0x00000007, 0x0004003d, 0x0000000a, 0x0000000d,
    0x0000000c, 0x000500c4, 0x0000000a, 0x0000000f, 0x0000000d, 0x0000000e, 0x000500c7, 0x0000000a,
    0x00000011, 0x0000000f, 0x00000010, 0x0004006f, 0x00000006, 0x00000012, 0x00000011, 0x0004003d,
    0x0000000a, 0x00000013, 0x0000000c, 0x000500c7, 0x0000000a, 0x00000014, 0x00000013, 0x00000010,
    0x0004006f, 0x00000006, 0x00000015, 0x00000014, 0x00050050, 0x00000007, 0x00000016, 0x00000012,
    0x00000015, 0x0003003e, 0x00000009, 0x00000016, 0x0004003d, 0x00000007, 0x0000001f, 0x00000009,
    0x0005008e, 0x00000007, 0x00000021, 0x0000001f, 0x00000020, 0x00050050, 0x00000007, 0x00000023,
    0x00000022, 0x00000022, 0x00050083, 0x00000007, 0x00000024, 0x00000021, 0x00000023, 0x00050041,
    0x00000028, 0x00000029, 0x00000027, 0x0000001e, 0x0004003d, 0x00000006, 0x0000002a, 0x00000029,
    0x00050051, 0x00000006, 0x0000002b, 0x00000024, 0x00000000, 0x00050051, 0x00000006, 0x0000002c,
    0x00000024, 0x00000001, 0x00070050, 0x00000017, 0x0000002d, 0x0000002b, 0x0000002c, 0x0000002a,
    0x00000022, 0x00050041, 0x0000002e, 0x0000002f, 0x0000001d, 0x0000001e, 0x0003003e, 0x0000002f,
    0x0000002d, 0x000100fd, 0x00010038,
];

const D32S8: vk::Format = vk::Format::D32_SFLOAT_S8_UINT;
const SIDE: u32 = 8;

/// Draws the triangle at `z` with constant bias `b` (the D24 path's factor
/// and structure when `d24`) into a fresh D32S8 image cleared to 0 and
/// returns the depths written.
fn draw_biased(dev: &Device, z: f32, b: f32, d24: bool) -> Vec<f32> {
    let d = &dev.device;
    let (factor, rep) = depth_bias_constant(b, d24, d24_bias());
    let mut rep = rep;
    // SAFETY: valid create infos; everything made here is destroyed below,
    // after the one-shot submit has finished.
    unsafe {
        let ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(D32S8)
            .extent(vk::Extent3D {
                width: SIDE,
                height: SIDE,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .usage(
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
            );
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
        let aspects = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(aspects)
            .level_count(1)
            .layer_count(1);
        let view = d
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(D32S8)
                    .subresource_range(range),
                None,
            )
            .unwrap();
        let module = d
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(BIAS_VS), None)
            .unwrap();
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX)
            .size(4)];
        let layout = d
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
                None,
            )
            .unwrap();
        // As every pipeline of ours: the stage says its robustness.
        let mut rob = robustness(false);
        let stages = [vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(module)
            .name(c"main")
            .with_robustness(&mut rob)];
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: SIDE as f32,
            height: SIDE as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let sc = [vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: SIDE,
                height: SIDE,
            },
        }];
        let vps = vk::PipelineViewportStateCreateInfo::default()
            .viewports(&vp)
            .scissors(&sc);
        let mut rs = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0)
            .depth_bias_enable(true)
            .depth_bias_constant_factor(factor)
            .depth_bias_clamp(0.0)
            .depth_bias_slope_factor(0.0);
        if let Some(rep) = rep.as_mut() {
            rs = rs.push_next(rep);
        }
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let ds = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::ALWAYS);
        let mut rendering =
            vk::PipelineRenderingCreateInfo::default().depth_attachment_format(D32S8);
        let pci = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vps)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .layout(layout)
            .push_next(&mut rendering)];
        let pipe = d
            .create_graphics_pipelines(vk::PipelineCache::null(), &pci, None)
            .map_err(|(_, r)| r)
            .unwrap()[0];
        let buf = dev
            .buffer(
                u64::from(SIDE * SIDE * 4),
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .unwrap();
        dev.once(|cb| {
            let to_att = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(img)
                .subresource_range(range)];
            d.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default().image_memory_barriers(&to_att),
            );
            let att = vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::GENERAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: 0.0,
                        stencil: 0,
                    },
                });
            let info = vk::RenderingInfo::default()
                .render_area(sc[0])
                .layer_count(1)
                .depth_attachment(&att);
            d.cmd_begin_rendering(cb, &info);
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
            d.cmd_push_constants(
                cb,
                layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                &z.to_le_bytes(),
            );
            d.cmd_draw(cb, 3, 1, 0, 0);
            d.cmd_end_rendering(cb);
            let done = [vk::MemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
            d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&done));
            let region = [vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::DEPTH)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width: SIDE,
                    height: SIDE,
                    depth: 1,
                })];
            d.cmd_copy_image_to_buffer(cb, img, vk::ImageLayout::GENERAL, buf.buffer, &region);
            let host = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&host));
        })
        .unwrap();
        let got: Vec<f32> = buf.words()[..(SIDE * SIDE) as usize]
            .iter()
            .map(|&w| f32::from_bits(w))
            .collect();
        dev.free(&buf);
        d.destroy_pipeline(pipe, None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_shader_module(module, None);
        d.destroy_image_view(view, None);
        d.destroy_image(img, None);
        d.free_memory(mem, None);
        got
    }
}

/// With a representation on (the D24S8 fallback on a card with
/// `VK_EXT_depth_bias_control`: the float one, else the forced-unorm one),
/// a D24 target's constant bias moves the depth by `B * 2^-24` at every
/// depth (D24's step; exactly with `depthBiasExact`), where a plain D32
/// bias moves it by `B * 2^(e - 23)`; with zero bias nothing moves.
/// Skipped (the plain bias printed) where the device has neither
/// representation or the fallback is off. VVL clean.
#[test]
fn vk_gpu_d24_bias_on_d32s8_is_d24s_step_at_every_depth() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let _ = k.vvl_check();
    let on = d24_bias();
    eprintln!(
        "fallback {}, representation {on:?}",
        crate::fmt::d24s8_as_d32s8()
    );
    for z in [0.75f32, 0.25, 0.01] {
        let plain = draw_biased(dev, z, 1000.0, false);
        eprintln!(
            "z {z}: plain D32 bias of 1000 moved the depth by {:e} ({:.3} x 2^-24)",
            plain[0] - z,
            (plain[0] - z) * 16_777_216.0
        );
        assert!(plain.iter().all(|&d| d == plain[0] && d > z));
        let none = draw_biased(dev, z, 0.0, on.is_some());
        assert!(none.iter().all(|&d| d == z), "z {z}: no bias, no move");
        if on.is_none() {
            continue;
        }
        for b in [1.0f32, 1000.0, -200.0] {
            let got = draw_biased(dev, z, b, true);
            let want = z + b / 16_777_216.0;
            eprintln!(
                "z {z} bias {b}: {:e} (want {want:e}, {:.3} x 2^-24)",
                got[0],
                (got[0] - z) * 16_777_216.0
            );
            for (i, &g) in got.iter().enumerate() {
                if on.is_some_and(|b| b.exact) {
                    assert_eq!(g, want, "z {z} bias {b} texel {i}: exact");
                } else {
                    assert!(
                        (g - want).abs() <= want * f32::EPSILON,
                        "z {z} bias {b} texel {i}: {g:e} against {want:e}"
                    );
                }
            }
        }
    }
    if on.is_none() {
        eprintln!("SKIPPED the D24 cases (no depth bias representation on this device)");
    }
    k.vvl_check().unwrap();
}
