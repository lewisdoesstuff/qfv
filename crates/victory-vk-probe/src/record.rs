//! V0.3a: CPU cost of recording draws, the same shape as the D3D12 bench
//! (`local/drawfloor30` indirect/drawfloor2.rs, gpu/STATUS.md "U2 load split"):
//! 3,200 draws a list, median of 7, µs of CPU a draw for record + end + submit,
//! quiet and under the same busy-thread loads. Per draw: two push-constant
//! blocks (vertex and pixel, 16 dwords each: the root constants), three
//! descriptor-buffer set offsets (the three tables; buffers would be device
//! addresses in the push block, so no root CBV calls), and the draw.
//! Modes: one pipeline; a pipeline switch every 2nd / every draw; shader
//! objects (VS+PS bound) every draw. Then 6 threads recording at once.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use ash::vk;

use crate::ctx::{Ctx, words};
use crate::{report, spv};

const DRAWS: usize = 3200;
const RUNS: usize = 7;
const VARIANTS: usize = 16;
const SETS: usize = 3;

pub struct Rig {
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    pipes: Vec<vk::Pipeline>,
    shaders: Vec<(vk::ShaderEXT, vk::ShaderEXT)>,
    target: (vk::Image, vk::DeviceMemory, vk::ImageView),
    tex: (vk::Image, vk::DeviceMemory, vk::ImageView),
    desc: crate::ctx::Buf,
    set_size: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Way {
    /// One pipeline for the list.
    Plain,
    /// A pipeline switch every n-th draw.
    Pso(usize),
    /// Shader objects bound every draw.
    Objects,
    /// Switches at the house's rate: 3,786 of 6,440 draws.
    House,
}

pub fn rig(c: &Ctx) -> Result<Rig, String> {
    let d = &c.device;
    let dbuf = c.dbuf.as_ref().ok_or("no descriptor buffer")?;
    let binding = [vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
        .descriptor_count(1024)
        .stage_flags(vk::ShaderStageFlags::ALL)];
    // SAFETY: valid create info.
    let set_layout = unsafe {
        d.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default()
                .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT)
                .bindings(&binding),
            None,
        )
    }
    .map_err(|e| e.to_string())?;
    // SAFETY: our layout.
    let raw_size = unsafe { dbuf.get_descriptor_set_layout_size(set_layout) };
    let mut props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
    // SAFETY: plain query.
    unsafe { c.instance.get_physical_device_properties2(c.pdev, &mut p2) };
    let set_size = raw_size.next_multiple_of(props.descriptor_buffer_offset_alignment.max(1));
    let sets = [set_layout; SETS];
    let push = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
        .size(128)];
    // SAFETY: valid create info.
    let layout = unsafe {
        d.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&sets)
                .push_constant_ranges(&push),
            None,
        )
    }
    .map_err(|e| e.to_string())?;
    // Target.
    let ici = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk::Format::R8G8B8A8_UNORM)
        .extent(vk::Extent3D {
            width: 256,
            height: 256,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT);
    // SAFETY: valid create info.
    let image = unsafe { d.create_image(&ici, None) }.map_err(|e| e.to_string())?;
    // SAFETY: our image.
    let req = unsafe { d.get_image_memory_requirements(image) };
    let ty = c
        .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        .ok_or("no device memory")?;
    // SAFETY: valid allocate info.
    let mem = unsafe {
        d.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(ty),
            None,
        )
    }
    .map_err(|e| e.to_string())?;
    // SAFETY: fresh image and memory.
    unsafe { d.bind_image_memory(image, mem, 0) }.map_err(|e| e.to_string())?;
    let range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    // SAFETY: valid create info.
    let view = unsafe {
        d.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .subresource_range(range),
            None,
        )
    }
    .map_err(|e| e.to_string())?;
    c.once(|cb| {
        crate::family::transition(
            c,
            image,
            cb,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        )
    })?;
    // Descriptor memory: 24 copies of the set; slot 0 of each names a 1x1 sampled image (the pixel stage reads index 0).
    let desc = c.buffer(
        set_size * 24,
        vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    let ici = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk::Format::R8G8B8A8_UNORM)
        .extent(vk::Extent3D {
            width: 1,
            height: 1,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST);
    // SAFETY: valid create info.
    let tex = unsafe { d.create_image(&ici, None) }.map_err(|e| e.to_string())?;
    // SAFETY: our image.
    let treq = unsafe { d.get_image_memory_requirements(tex) };
    // SAFETY: valid allocate info.
    let tmem = unsafe {
        d.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(treq.size)
                .memory_type_index(
                    c.memory_type(treq.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                        .ok_or("no device memory")?,
                ),
            None,
        )
    }
    .map_err(|e| e.to_string())?;
    // SAFETY: fresh image and memory.
    unsafe { d.bind_image_memory(tex, tmem, 0) }.map_err(|e| e.to_string())?;
    // SAFETY: valid create info.
    let tview = unsafe {
        d.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(tex)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .subresource_range(range),
            None,
        )
    }
    .map_err(|e| e.to_string())?;
    c.once(|cb| {
        crate::family::transition(
            c,
            tex,
            cb,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        let v = vk::ClearColorValue {
            float32: [1.0, 1.0, 1.0, 1.0],
        };
        // SAFETY: recording; image in transfer layout.
        unsafe {
            d.cmd_clear_color_image(cb, tex, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &v, &[range])
        };
        crate::family::transition(
            c,
            tex,
            cb,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
    })?;
    let info = vk::DescriptorImageInfo::default()
        .image_view(tview)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    // SAFETY: our layout.
    let off0 = unsafe { dbuf.get_descriptor_set_layout_binding_offset(set_layout, 0) };
    for copy in 0..24u64 {
        let get = vk::DescriptorGetInfoEXT::default()
            .ty(vk::DescriptorType::SAMPLED_IMAGE)
            .data(vk::DescriptorDataEXT {
                p_sampled_image: &info,
            });
        // SAFETY: mapped descriptor memory in range.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(
                desc.mapped.add((copy * set_size + off0) as usize),
                props.sampled_image_descriptor_size,
            )
        };
        // SAFETY: valid get info.
        unsafe { dbuf.get_descriptor(&get, dst) };
    }
    let vs = c.shader_module(spv::draw_vert())?;
    let fs = c.shader_module(spv::draw_frag())?;
    let mut pipes = Vec::new();
    for v in 0..VARIANTS {
        let value = (v as f32 * 0.01).to_le_bytes();
        let entry = [vk::SpecializationMapEntry {
            constant_id: 0,
            offset: 0,
            size: 4,
        }];
        let spec = vk::SpecializationInfo::default()
            .map_entries(&entry)
            .data(&value);
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vs)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fs)
                .name(c"main")
                .specialization_info(&spec),
        ];
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let att = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let cbs = vk::PipelineColorBlendStateCreateInfo::default().attachments(&att);
        let dyns = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let ds = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyns);
        let formats = [vk::Format::R8G8B8A8_UNORM];
        let mut rend =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
        let ci = [vk::GraphicsPipelineCreateInfo::default()
            .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .color_blend_state(&cbs)
            .dynamic_state(&ds)
            .layout(layout)
            .push_next(&mut rend)];
        // SAFETY: valid create info.
        let p = unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &ci, None) }
            .map_err(|(_, e)| format!("pipeline: {e}"))?;
        pipes.push(p[0]);
    }
    // SAFETY: modules no longer needed.
    unsafe {
        d.destroy_shader_module(vs, None);
        d.destroy_shader_module(fs, None);
    }
    let mut shaders = Vec::new();
    if let Some(so) = &c.so {
        let vsw = spv::draw_vert();
        let fsw = spv::draw_frag();
        for v in 0..VARIANTS {
            let value = (v as f32 * 0.01).to_le_bytes();
            let entry = [vk::SpecializationMapEntry {
                constant_id: 0,
                offset: 0,
                size: 4,
            }];
            let spec = vk::SpecializationInfo::default()
                .map_entries(&entry)
                .data(&value);
            let ci = [
                vk::ShaderCreateInfoEXT::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .next_stage(vk::ShaderStageFlags::FRAGMENT)
                    .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                    .code(vsw)
                    .name(c"main")
                    .set_layouts(&sets)
                    .push_constant_ranges(&push),
                vk::ShaderCreateInfoEXT::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                    .code(fsw)
                    .name(c"main")
                    .set_layouts(&sets)
                    .push_constant_ranges(&push)
                    .specialization_info(&spec),
            ];
            // SAFETY: valid create info.
            let s = unsafe { so.create_shaders(&ci, None) }
                .map_err(|(_, e)| format!("shader objects: {e}"))?;
            shaders.push((s[0], s[1]));
        }
    }
    let _ = words;
    Ok(Rig {
        layout,
        set_layout,
        pipes,
        shaders,
        target: (image, mem, view),
        tex: (tex, tmem, tview),
        desc,
        set_size,
    })
}

impl Rig {
    pub fn destroy(&self, c: &Ctx) {
        let d = &c.device;
        // SAFETY: idle; ours.
        unsafe {
            for p in &self.pipes {
                d.destroy_pipeline(*p, None);
            }
            if let Some(so) = &c.so {
                for (a, b) in &self.shaders {
                    so.destroy_shader(*a, None);
                    so.destroy_shader(*b, None);
                }
            }
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            d.destroy_image_view(self.target.2, None);
            d.destroy_image(self.target.0, None);
            d.free_memory(self.target.1, None);
            d.destroy_image_view(self.tex.2, None);
            d.destroy_image(self.tex.0, None);
            d.free_memory(self.tex.1, None);
        }
        c.free(&self.desc);
    }
}

/// One thread's list: pool, buffer, fence.
pub struct Lane {
    pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    fence: vk::Fence,
}

impl Lane {
    pub fn new(c: &Ctx) -> Result<Lane, String> {
        let d = &c.device;
        // SAFETY: valid create infos.
        unsafe {
            let pool = d
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(c.family),
                    None,
                )
                .map_err(|e| e.to_string())?;
            let cb = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(|e| e.to_string())?[0];
            let fence = d
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| e.to_string())?;
            Ok(Lane { pool, cb, fence })
        }
    }
    pub fn destroy(&self, c: &Ctx) {
        // SAFETY: idle; ours.
        unsafe {
            c.device.destroy_fence(self.fence, None);
            c.device.destroy_command_pool(self.pool, None);
        }
    }
}

/// (reset µs, record+end µs, submit µs) for one list of `draws` draws.
pub fn pass(
    c: &Ctx,
    rig: &Rig,
    lane: &Lane,
    way: Way,
    draws: usize,
    submit_lock: &std::sync::Mutex<()>,
) -> Result<(f64, f64, f64), String> {
    let d = &c.device;
    let dbuf = c.dbuf.as_ref().ok_or("no descriptor buffer")?;
    let so = c.so.as_ref();
    let cb = lane.cb;
    // SAFETY: lists of ours, waited for before reuse.
    unsafe {
        let t0 = Instant::now();
        d.reset_command_pool(lane.pool, vk::CommandPoolResetFlags::empty())
            .map_err(|e| e.to_string())?;
        let t1 = Instant::now();
        d.begin_command_buffer(
            cb,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )
        .map_err(|e| e.to_string())?;
        let att = [vk::RenderingAttachmentInfo::default()
            .image_view(rig.target.2)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)];
        let area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: 256,
                height: 256,
            },
        };
        d.cmd_begin_rendering(
            cb,
            &vk::RenderingInfo::default()
                .render_area(area)
                .layer_count(1)
                .color_attachments(&att),
        );
        let vp = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: 256.0,
            height: 256.0,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let bind = [vk::DescriptorBufferBindingInfoEXT::default()
            .address(rig.desc.address)
            .usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT)];
        dbuf.cmd_bind_descriptor_buffers(cb, &bind);
        if way == Way::Objects {
            let so = so.ok_or("no shader objects")?;
            d.cmd_set_viewport_with_count(cb, &vp);
            d.cmd_set_scissor_with_count(cb, &[area]);
            d.cmd_set_rasterizer_discard_enable(cb, false);
            d.cmd_set_cull_mode(cb, vk::CullModeFlags::NONE);
            d.cmd_set_front_face(cb, vk::FrontFace::COUNTER_CLOCKWISE);
            d.cmd_set_depth_test_enable(cb, false);
            d.cmd_set_depth_write_enable(cb, false);
            d.cmd_set_depth_bias_enable(cb, false);
            d.cmd_set_stencil_test_enable(cb, false);
            d.cmd_set_primitive_topology(cb, vk::PrimitiveTopology::TRIANGLE_LIST);
            d.cmd_set_primitive_restart_enable(cb, false);
            d.cmd_set_depth_bounds_test_enable(cb, false);
            so.cmd_set_polygon_mode(cb, vk::PolygonMode::FILL);
            so.cmd_set_rasterization_samples(cb, vk::SampleCountFlags::TYPE_1);
            so.cmd_set_sample_mask(cb, vk::SampleCountFlags::TYPE_1, &[!0]);
            so.cmd_set_alpha_to_coverage_enable(cb, false);
            so.cmd_set_color_blend_enable(cb, 0, &[vk::FALSE]);
            so.cmd_set_color_write_mask(cb, 0, &[vk::ColorComponentFlags::RGBA]);
            so.cmd_set_vertex_input(cb, &[], &[]);
            if c.feats.core.features.depth_clamp != 0 {
                so.cmd_set_depth_clamp_enable(cb, false);
            }
            if c.feats.core.features.logic_op != 0 {
                so.cmd_set_logic_op_enable(cb, false);
            }
            if c.feats.core.features.alpha_to_one != 0 {
                so.cmd_set_alpha_to_one_enable(cb, false);
            }
        } else {
            d.cmd_set_viewport(cb, 0, &vp);
            d.cmd_set_scissor(cb, 0, &[area]);
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, rig.pipes[0]);
        }
        let mut k = [0f32; 16];
        let mut q = [0f32; 16];
        q[0] = 1.0;
        q[1] = f32::from_bits(0);
        let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        let house_every = 6440.0 / 3786.0;
        let mut last_switch = 0usize;
        for i in 0..draws {
            match way {
                Way::Plain => {}
                Way::Pso(n) => {
                    if i % n == 0 {
                        d.cmd_bind_pipeline(
                            cb,
                            vk::PipelineBindPoint::GRAPHICS,
                            rig.pipes[(i / n) % VARIANTS],
                        );
                    }
                }
                Way::House => {
                    let s = (i as f64 / house_every) as usize;
                    if s != last_switch || i == 0 {
                        last_switch = s;
                        d.cmd_bind_pipeline(
                            cb,
                            vk::PipelineBindPoint::GRAPHICS,
                            rig.pipes[s % VARIANTS],
                        );
                    }
                }
                Way::Objects => {
                    let (a, b) = rig.shaders[i % VARIANTS];
                    so.unwrap_unchecked().cmd_bind_shaders(
                        cb,
                        &[vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT],
                        &[a, b],
                    );
                }
            }
            k[0] = (i % 97) as f32 * 0.01;
            k[1] = (i % 89) as f32 * 0.01;
            d.cmd_push_constants(cb, rig.layout, stages, 0, crate::ctx::bytes_of(&k));
            d.cmd_push_constants(cb, rig.layout, stages, 64, crate::ctx::bytes_of(&q));
            let o = (i % 8) as u64 * rig.set_size;
            dbuf.cmd_set_descriptor_buffer_offsets(
                cb,
                vk::PipelineBindPoint::GRAPHICS,
                rig.layout,
                0,
                &[0, 0, 0],
                &[o, o + 8 * rig.set_size, o + 16 * rig.set_size],
            );
            d.cmd_draw(cb, 3, 1, 0, 0);
        }
        d.cmd_end_rendering(cb);
        d.end_command_buffer(cb).map_err(|e| e.to_string())?;
        let t2 = Instant::now();
        let cbs = [cb];
        {
            let _g = submit_lock.lock().unwrap_or_else(|e| e.into_inner());
            d.queue_submit(
                c.queue,
                &[vk::SubmitInfo::default().command_buffers(&cbs)],
                lane.fence,
            )
            .map_err(|e| format!("submit: {e}"))?;
        }
        let t3 = Instant::now();
        d.wait_for_fences(&[lane.fence], true, 10_000_000_000)
            .map_err(|e| format!("wait: {e}"))?;
        d.reset_fences(&[lane.fence]).map_err(|e| e.to_string())?;
        Ok((
            (t1 - t0).as_secs_f64() * 1e6,
            (t2 - t1).as_secs_f64() * 1e6,
            (t3 - t2).as_secs_f64() * 1e6,
        ))
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// One row: µs a draw (record + end + submit) per way, median of RUNS.
fn table(c: &Ctx, rig: &Rig, label: &str) -> Result<(), String> {
    let lane = Lane::new(c)?;
    let lock = std::sync::Mutex::new(());
    let mut row = Vec::new();
    for way in [
        Way::Plain,
        Way::Pso(2),
        Way::Pso(1),
        Way::House,
        Way::Objects,
    ] {
        if way == Way::Objects && rig.shaders.is_empty() {
            continue;
        }
        let _ = pass(c, rig, &lane, way, DRAWS, &lock)?; // warm-up
        let mut per = Vec::new();
        let mut reset = Vec::new();
        for _ in 0..RUNS {
            let (r, rec, sub) = pass(c, rig, &lane, way, DRAWS, &lock)?;
            per.push((rec + sub) / DRAWS as f64);
            reset.push(r);
        }
        row.push(format!("{way:?}={:.3}", median(per)));
        if way == Way::Pso(1) {
            report(
                &format!("record.reset_us.{label}"),
                format!("{:.1}", median(reset)),
            );
        }
    }
    report(&format!("record.us_per_draw.{label}"), row.join(" "));
    lane.destroy(c);
    Ok(())
}

fn touch(buf: &mut [u8], round: usize) {
    let mut i = (round * 4096) % 64;
    while i < buf.len() {
        buf[i] = buf[i].wrapping_add(1);
        i += 64;
    }
}

/// Runs `f` while `threads` busy threads run (memory: 4 MB touched a round).
fn under_load<R>(threads: usize, memory: bool, f: impl FnOnce() -> R) -> R {
    let stop = AtomicBool::new(false);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut buf = vec![0u8; if memory { 4 << 20 } else { 64 }];
                let mut r = 0usize;
                let mut x = 1u64;
                while !stop.load(Ordering::Relaxed) {
                    if memory {
                        touch(&mut buf, r);
                    } else {
                        for _ in 0..10_000 {
                            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                        }
                        std::hint::black_box(x);
                    }
                    r += 1;
                }
            });
        }
        let r = f();
        stop.store(true, Ordering::Relaxed);
        r
    })
}

/// `threads` lists recorded at once, the house's draws split between them;
/// returns per-thread µs a draw (median over threads and runs) and the
/// longest thread's ms.
fn parallel(c: &Ctx, rig: &Rig, threads: usize, way: Way) -> Result<(f64, f64), String> {
    let lanes: Vec<Lane> = (0..threads)
        .map(|_| Lane::new(c))
        .collect::<Result<_, _>>()?;
    let lock = std::sync::Mutex::new(());
    let draws = 6440 / threads;
    let mut per = Vec::new();
    let mut wall = Vec::new();
    for run in 0..=RUNS {
        let results: Vec<Result<(f64, f64, f64), String>> = std::thread::scope(|s| {
            let hs: Vec<_> = lanes
                .iter()
                .map(|lane| {
                    let lock = &lock;
                    s.spawn(move || pass(c, rig, lane, way, draws, lock))
                })
                .collect();
            hs.into_iter()
                .map(|h| h.join().unwrap_or_else(|_| Err("panicked".into())))
                .collect()
        });
        if run == 0 {
            continue; // warm-up
        }
        let mut longest = 0f64;
        for r in results {
            let (_, rec, sub) = r?;
            per.push((rec + sub) / draws as f64);
            longest = longest.max(rec + sub);
        }
        wall.push(longest / 1e3);
    }
    for l in &lanes {
        l.destroy(c);
    }
    Ok((median(per), median(wall)))
}

pub fn run(c: &Ctx) -> Result<(), String> {
    let rig = rig(c)?;
    table(c, &rig, "quiet")?;
    let n = std::thread::available_parallelism().map_or(12, |n| n.get());
    for (threads, memory) in [(n - 1, false), (n / 2 - 1, true), (n - 1, true)] {
        let label = format!("{threads}{}", if memory { "mem" } else { "reg" });
        under_load(threads, memory, || table(c, &rig, &label))?;
    }
    // Six recording threads at once (the house's 6,440 draws, 3,786 switches),
    // quiet and with the other six logical processors moving memory.
    let (q, qw) = parallel(c, &rig, 6, Way::House)?;
    report(
        "record.6threads.quiet",
        format!("{q:.3} us/draw per thread, {qw:.2} ms longest list"),
    );
    let (l, lw) = under_load(n.saturating_sub(7), true, || {
        parallel(c, &rig, 6, Way::House)
    })?;
    report(
        &format!("record.6threads.{}mem", n.saturating_sub(7)),
        format!("{l:.3} us/draw per thread, {lw:.2} ms longest list"),
    );
    rig.destroy(c);
    Ok(())
}
