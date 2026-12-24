//! Draws with pixels of each quad left out (`victory_vk::shader::quad_fade`), over a depth buffer.

use ash::vk;
use victory_vk::device::Device;
use victory_vk::shader::pipeline::{WithRobustness, robustness};
use victory_vk::shader::quad_fade;

use super::vulkan::{COLOR, Made, Shape, extent, moved, region, text};
use super::{HostShader, root_layout, spirv};

const DEPTH: vk::Format = vk::Format::D32_SFLOAT;

/// A square of `size` pixels at depth 1/2 with the pixel program of `front` (its vertex program
/// first; none: a pipeline of depth alone) for the `pixels` of each quad, then one behind it with
/// that of `behind` for all: what the colour target, cleared to zeros, holds after that. Both test
/// for less and write their depth. The vertex programs pass a float4 position through.
pub(super) fn draw(
    dev: &Device,
    front: &[&HostShader],
    pixels: u32,
    behind: &[&HostShader],
    size: u32,
) -> Result<Vec<[f32; 4]>, String> {
    let card = &dev.device;
    let mut runs = Vec::new();
    for (stages, mask, z) in [(front, Some(pixels), 0.5), (behind, None, 0.75)] {
        let mut made = Made::new(dev);
        let mut push = 0;
        let mut programs = Vec::new();
        for &s in stages {
            let mut root = root_layout(s);
            root.push_base = push;
            push = (push + root.push_bytes()).next_multiple_of(4);
            programs.push(spirv(s, &root)?.0);
        }
        // The word after the programs' own, as the backend has it.
        let mut block = vec![0u32; push as usize / 4];
        if let Some(mask) = mask {
            match &mut programs[..] {
                [_, pixel] => {
                    *pixel =
                        quad_fade::masked(pixel, push, true).map_err(|e| format!("mask: {e}"))?;
                }
                _ => programs.push(quad_fade::mask_only(push)),
            }
            block.push(mask);
        }
        made.layout(&[], block.len() as u32 * 4)?;
        let stages = [vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT];
        let modules: Result<Vec<_>, String> = programs.iter().map(|p| made.module(p)).collect();
        let modules = modules?;
        let mut robust = [robustness(false), robustness(false)];
        let stages: Vec<_> = modules
            .iter()
            .zip(stages)
            .zip(&mut robust)
            .map(|((&module, stage), robust)| {
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(stage)
                    .module(module)
                    .name(c"main")
                    .with_robustness(robust)
            })
            .collect();
        made.pipeline = pipeline(dev, &made, &stages, size, programs.len() == 2)?;
        let corners = [[-1f32, -1.], [-1., 3.], [3., -1.]].map(|[x, y]| [x, y, z, 1.]);
        let corners: Vec<u32> = corners.as_flattened().iter().map(|x| x.to_bits()).collect();
        let usage = vk::BufferUsageFlags::VERTEX_BUFFER;
        let vertices = made.buffer(corners.len() * 4, usage, &corners)?;
        runs.push((made, vertices, block));
    }
    let mut made = Made::new(dev);
    let shape = Shape {
        w: size,
        h: size,
        levels: 1,
        faces: 1,
    };
    let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC;
    let (image, view) = made.image(shape, usage)?;
    let depth = vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
    let (depth_image, depth_view) = made.image_of(shape, depth, DEPTH)?;
    let texels = (size * size) as usize;
    let back = made.buffer(texels * 16, vk::BufferUsageFlags::TRANSFER_DST, &[])?;
    dev.once(|cb| {
        use vk::ImageLayout as L;
        let color = vk::ImageAspectFlags::COLOR;
        let (target, deep) = (L::COLOR_ATTACHMENT_OPTIMAL, L::DEPTH_ATTACHMENT_OPTIMAL);
        moved(dev, cb, image, color, L::UNDEFINED, target);
        let aspect = vk::ImageAspectFlags::DEPTH;
        moved(dev, cb, depth_image, aspect, L::UNDEFINED, deep);
        let attachment = |view, layout, clear| {
            vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(layout)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(clear)
        };
        let colors = [attachment(view, target, vk::ClearValue::default())];
        let far = vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth: 1.0,
                stencil: 0,
            },
        };
        let depth = attachment(depth_view, deep, far);
        let pass = vk::RenderingInfo::default()
            .render_area(area(size))
            .layer_count(1)
            .color_attachments(&colors)
            .depth_attachment(&depth);
        // SAFETY: recording; what is bound is ours and lives until the run is over.
        unsafe {
            card.cmd_begin_rendering(cb, &pass);
            for (made, vertices, block) in &runs {
                card.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, made.pipeline);
                if !block.is_empty() {
                    let bytes: Vec<u8> = block.iter().flat_map(|w| w.to_le_bytes()).collect();
                    let all = vk::ShaderStageFlags::ALL;
                    card.cmd_push_constants(cb, made.layout, all, 0, &bytes);
                }
                card.cmd_bind_vertex_buffers(cb, 0, &[made.buffers[*vertices].buffer], &[0]);
                card.cmd_draw(cb, 3, 1, 0, 0);
            }
            card.cmd_end_rendering(cb);
        }
        moved(dev, cb, image, color, target, L::TRANSFER_SRC_OPTIMAL);
        // SAFETY: recording; ours.
        unsafe {
            card.cmd_copy_image_to_buffer(
                cb,
                image,
                L::TRANSFER_SRC_OPTIMAL,
                made.buffers[back].buffer,
                &[region(0, 0, 0, size, size)],
            )
        };
        dev.host_read_barrier(cb);
    })?;
    Ok(made.buffers[back].words()[..4 * texels]
        .chunks_exact(4)
        .map(|t| [0, 1, 2, 3].map(|k| f32::from_bits(t[k])))
        .collect())
}

fn area(size: u32) -> vk::Rect2D {
    let extent = extent(size, size);
    vk::Rect2D {
        offset: vk::Offset2D::default(),
        extent: vk::Extent2D {
            width: extent.width,
            height: extent.height,
        },
    }
}

fn pipeline(
    dev: &Device,
    made: &Made,
    stages: &[vk::PipelineShaderStageCreateInfo],
    size: u32,
    writes_color: bool,
) -> Result<vk::Pipeline, String> {
    let attributes = [vk::VertexInputAttributeDescription::default().format(COLOR)];
    let bindings = [vk::VertexInputBindingDescription::default().stride(16)];
    let input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attributes);
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    // (upside down: the title's clip space has y up)
    let viewports = [vk::Viewport {
        x: 0.0,
        y: size as f32,
        width: size as f32,
        height: -(size as f32),
        min_depth: 0.0,
        max_depth: 1.0,
    }];
    let scissors = [area(size)];
    let viewport = vk::PipelineViewportStateCreateInfo::default()
        .viewports(&viewports)
        .scissors(&scissors);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .cull_mode(vk::CullModeFlags::NONE)
        .line_width(1.0);
    let samples = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::LESS);
    let mask = if writes_color {
        vk::ColorComponentFlags::RGBA
    } else {
        vk::ColorComponentFlags::empty()
    };
    let targets = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(mask)];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&targets);
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&[COLOR])
        .depth_attachment_format(DEPTH);
    let info = [vk::GraphicsPipelineCreateInfo::default()
        .stages(stages)
        .vertex_input_state(&input)
        .input_assembly_state(&assembly)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&samples)
        .depth_stencil_state(&depth)
        .color_blend_state(&blend)
        .layout(made.layout)
        .push_next(&mut rendering)];
    // SAFETY: valid create info.
    let p = unsafe {
        let none = vk::PipelineCache::null();
        dev.device.create_graphics_pipelines(none, &info, None)
    };
    p.map(|p| p[0])
        .map_err(|(_, e)| format!("graphics pipeline: {}", text(e)))
}
