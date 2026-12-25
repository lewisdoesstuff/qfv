//! What victory-vk's test kit does not run: compute programs that sample (a sampler heap, cubes
//! and mip levels), and draws. Both follow the backend's binding model
//! (`victory_vk::shader::layout`): the view heap in set 0, the sampler heap in set 1, both in
//! descriptor buffers, and each stage's user data in its part of the push block.

use ash::vk;
use victory_vk::device::{Buf, Device};
use victory_vk::shader::layout::RootLayout;
use victory_vk::shader::pipeline::{WithRobustness, robustness};

use super::{Dispatch, Draw, HostShader, HwStage, Sampler, View, module, root_layout, spirv};

/// Descriptors of each heap here.
const HEAP: u32 = 64;
pub(super) const COLOR: vk::Format = vk::Format::R32G32B32A32_SFLOAT;
const HOST: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
    vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw()
        | vk::MemoryPropertyFlags::HOST_COHERENT.as_raw(),
);

/// Everything made for one program or run, destroyed with it.
pub(super) struct Made<'d> {
    dev: &'d Device,
    pub(super) buffers: Vec<Buf>,
    images: Vec<(vk::Image, vk::DeviceMemory)>,
    views: Vec<vk::ImageView>,
    samplers: Vec<vk::Sampler>,
    modules: Vec<vk::ShaderModule>,
    sets: Vec<vk::DescriptorSetLayout>,
    pub(super) layout: vk::PipelineLayout,
    pub(super) pipeline: vk::Pipeline,
}

impl Drop for Made<'_> {
    fn drop(&mut self) {
        let d = &self.dev.device;
        for b in &self.buffers {
            self.dev.free(b);
        }
        // SAFETY: ours, and idle (`Device::once` waits for what it submits).
        unsafe {
            for &v in &self.views {
                d.destroy_image_view(v, None);
            }
            for &(image, memory) in &self.images {
                d.destroy_image(image, None);
                d.free_memory(memory, None);
            }
            for &s in &self.samplers {
                d.destroy_sampler(s, None);
            }
            for &m in &self.modules {
                d.destroy_shader_module(m, None);
            }
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            for &s in &self.sets {
                d.destroy_descriptor_set_layout(s, None);
            }
        }
    }
}

pub(super) fn text(e: vk::Result) -> String {
    e.to_string()
}

/// An image's shape: `faces` 6 for a cube.
#[derive(Clone, Copy)]
pub(super) struct Shape {
    pub(super) w: u32,
    pub(super) h: u32,
    pub(super) levels: u32,
    pub(super) faces: u32,
}

impl<'d> Made<'d> {
    pub(super) fn new(dev: &'d Device) -> Made<'d> {
        Made {
            dev,
            buffers: Vec::new(),
            images: Vec::new(),
            views: Vec::new(),
            samplers: Vec::new(),
            modules: Vec::new(),
            sets: Vec::new(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
        }
    }

    /// A mapped buffer of `size` bytes holding `words`, then zeros.
    pub(super) fn buffer(
        &mut self,
        size: usize,
        usage: vk::BufferUsageFlags,
        words: &[u32],
    ) -> Result<usize, String> {
        let b = self.dev.buffer(size.max(16) as u64, usage, HOST)?;
        b.words().fill(0);
        b.words()[..words.len()].copy_from_slice(words);
        self.buffers.push(b);
        Ok(self.buffers.len() - 1)
    }

    pub(super) fn image(
        &mut self,
        s: Shape,
        usage: vk::ImageUsageFlags,
    ) -> Result<(vk::Image, vk::ImageView), String> {
        self.image_of(s, usage, COLOR)
    }

    pub(super) fn image_of(
        &mut self,
        s: Shape,
        usage: vk::ImageUsageFlags,
        format: vk::Format,
    ) -> Result<(vk::Image, vk::ImageView), String> {
        let d = &self.dev.device;
        let (flags, ty) = if s.faces == 6 {
            (
                vk::ImageCreateFlags::CUBE_COMPATIBLE,
                vk::ImageViewType::CUBE,
            )
        } else {
            (vk::ImageCreateFlags::empty(), vk::ImageViewType::TYPE_2D)
        };
        let info = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(extent(s.w, s.h))
            .mip_levels(s.levels)
            .array_layers(s.faces)
            .samples(vk::SampleCountFlags::TYPE_1)
            .usage(usage);
        // SAFETY: valid create info; bound below.
        let image = unsafe { d.create_image(&info, None) }.map_err(text)?;
        // SAFETY: our image.
        let need = unsafe { d.get_image_memory_requirements(image) };
        let ty_index = self
            .dev
            .memory_type(need.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .ok_or("no device memory")?;
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(need.size)
            .memory_type_index(ty_index);
        // SAFETY: valid allocate info; a fresh image and memory.
        let memory = unsafe { d.allocate_memory(&alloc, None) }.map_err(text)?;
        self.images.push((image, memory));
        // SAFETY: as above.
        unsafe { d.bind_image_memory(image, memory, 0) }.map_err(text)?;
        let info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(ty)
            .format(format)
            .subresource_range(whole(
                if usage.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT) {
                    vk::ImageAspectFlags::DEPTH
                } else {
                    vk::ImageAspectFlags::COLOR
                },
            ));
        // SAFETY: valid create info.
        let view = unsafe { d.create_image_view(&info, None) }.map_err(text)?;
        self.views.push(view);
        Ok((image, view))
    }

    fn sampler(&mut self, s: Sampler) -> Result<vk::Sampler, String> {
        let clamp = vk::SamplerAddressMode::CLAMP_TO_EDGE;
        let info = vk::SamplerCreateInfo::default()
            .mipmap_mode(match s {
                Sampler::Point => vk::SamplerMipmapMode::NEAREST,
                Sampler::LinearMips => vk::SamplerMipmapMode::LINEAR,
            })
            .address_mode_u(clamp)
            .address_mode_v(clamp)
            .address_mode_w(clamp)
            .max_lod(vk::LOD_CLAMP_NONE);
        // SAFETY: valid create info.
        let s = unsafe { self.dev.device.create_sampler(&info, None) }.map_err(text)?;
        self.samplers.push(s);
        Ok(s)
    }

    /// The pipeline layout of `sets` and a push block of `push` bytes.
    pub(super) fn layout(&mut self, sets: &[vk::DescriptorType], push: u32) -> Result<(), String> {
        let d = &self.dev.device;
        for &ty in sets {
            let list = [
                vk::DescriptorType::SAMPLED_IMAGE,
                vk::DescriptorType::STORAGE_BUFFER,
            ];
            let lists = [vk::MutableDescriptorTypeListEXT::default().descriptor_types(&list)];
            let mut mutable = vk::MutableDescriptorTypeCreateInfoEXT::default()
                .mutable_descriptor_type_lists(&lists);
            let binding = [vk::DescriptorSetLayoutBinding::default()
                .descriptor_type(ty)
                .descriptor_count(HEAP)
                .stage_flags(vk::ShaderStageFlags::ALL)];
            let mut info = vk::DescriptorSetLayoutCreateInfo::default()
                .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT)
                .bindings(&binding);
            if ty == vk::DescriptorType::MUTABLE_EXT {
                info = info.push_next(&mut mutable);
            }
            // SAFETY: valid create info.
            let set = unsafe { d.create_descriptor_set_layout(&info, None) }.map_err(text)?;
            self.sets.push(set);
        }
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::ALL)
            .size(push.max(4))];
        let info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&self.sets)
            .push_constant_ranges(&push);
        // SAFETY: valid create info.
        self.layout = unsafe { d.create_pipeline_layout(&info, None) }.map_err(text)?;
        Ok(())
    }

    pub(super) fn module(&mut self, words: &[u32]) -> Result<vk::ShaderModule, String> {
        let info = vk::ShaderModuleCreateInfo::default().code(words);
        // SAFETY: valid SPIR-V.
        let m = unsafe { self.dev.device.create_shader_module(&info, None) }.map_err(text)?;
        self.modules.push(m);
        Ok(m)
    }

    /// The compute pipeline of `words`, over the layout made before.
    pub(super) fn compute(
        &mut self,
        words: &[u32],
        flags: vk::PipelineCreateFlags,
    ) -> Result<(), String> {
        let mut robust = robustness(false);
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(self.module(words)?)
            .name(c"main")
            .with_robustness(&mut robust);
        let info = [vk::ComputePipelineCreateInfo::default()
            .flags(flags)
            .stage(stage)
            .layout(self.layout)];
        // SAFETY: valid create info.
        let p = unsafe {
            let none = vk::PipelineCache::null();
            self.dev.device.create_compute_pipelines(none, &info, None)
        };
        self.pipeline = p.map_err(|(_, e)| format!("compute pipeline: {e}"))?[0];
        Ok(())
    }
}

pub(super) fn extent(width: u32, height: u32) -> vk::Extent3D {
    vk::Extent3D {
        width,
        height,
        depth: 1,
    }
}

fn whole(aspect_mask: vk::ImageAspectFlags) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask,
        base_mip_level: 0,
        level_count: vk::REMAINING_MIP_LEVELS,
        base_array_layer: 0,
        layer_count: vk::REMAINING_ARRAY_LAYERS,
    }
}

/// The copy between a buffer at byte `offset` and level `level` of layer `layer`, `w` x `h`.
pub(super) fn region(offset: u64, level: u32, layer: u32, w: u32, h: u32) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .buffer_offset(offset)
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: level,
            base_array_layer: layer,
            layer_count: 1,
        })
        .image_extent(extent(w, h))
}

/// Everything before, then `image` from layout `from` to `to`, then everything after.
pub(super) fn moved(
    dev: &Device,
    cb: vk::CommandBuffer,
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    from: vk::ImageLayout,
    to: vk::ImageLayout,
) {
    let any = vk::PipelineStageFlags2::ALL_COMMANDS;
    let barrier = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(any)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(any)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
        .old_layout(from)
        .new_layout(to)
        .image(image)
        .subresource_range(whole(aspect))];
    let info = vk::DependencyInfo::default().image_memory_barriers(&barrier);
    // SAFETY: recording command buffer.
    unsafe { dev.device.cmd_pipeline_barrier2(cb, &info) };
}

/// A compute program with a sampler heap.
pub struct Sampled {
    made: Made<'static>,
    /// Bytes of its push block.
    push: usize,
}

impl Sampled {
    pub(super) fn new(
        dev: &'static Device,
        words: &[u32],
        root: &RootLayout,
    ) -> Result<Sampled, String> {
        if !root.root_views.is_empty() {
            return Err("root views in a program that samples".into());
        }
        let mut made = Made::new(dev);
        let sets = [vk::DescriptorType::MUTABLE_EXT, vk::DescriptorType::SAMPLER];
        made.layout(&sets, root.push_bytes())?;
        made.compute(words, vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)?;
        let push = root.push_bytes() as usize;
        Ok(Sampled { made, push })
    }

    /// [`super::Host::dispatch`] with textures, cubes and raw UAVs.
    pub(super) fn dispatch(&self, d: &Dispatch) -> Result<Vec<Vec<u32>>, String> {
        let dev = self.made.dev;
        let dbuf = dev.dbuf.as_ref().ok_or("no descriptor buffer")?;
        let mut limits = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut query = vk::PhysicalDeviceProperties2::default().push_next(&mut limits);
        // SAFETY: a plain query.
        unsafe {
            dev.instance
                .get_physical_device_properties2(dev.pdev, &mut query)
        };
        let mut run = Made::new(dev);
        // The heaps, one descriptor buffer each.
        let heaps = [
            vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT,
            vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT,
        ];
        let mut strides = [0; 2];
        for (k, usage) in heaps.into_iter().enumerate() {
            // SAFETY: our layout.
            let size = unsafe { dbuf.get_descriptor_set_layout_size(self.made.sets[k]) };
            strides[k] = size as usize / HEAP as usize;
            run.buffer(size as usize, usage, &[])?;
        }
        let write = |run: &Made, heap: usize, at: usize, info: vk::DescriptorGetInfoEXT, size| {
            let to = at * strides[heap];
            assert!(to + size <= run.buffers[heap].size as usize);
            // SAFETY: mapped, and in the buffer (above); `size` is the driver's for the type.
            unsafe {
                let to = run.buffers[heap].mapped.add(to);
                dbuf.get_descriptor(&info, std::slice::from_raw_parts_mut(to, size));
            }
        };
        let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let mut uploads = Vec::new();
        let mut uavs = Vec::new();
        for (at, view) in d.views.iter().enumerate() {
            let (shape, texels) = match *view {
                View::RawUav(n) => {
                    let b = run.buffer(n as usize * 4, storage, &[])?;
                    uavs.push((b, n as usize));
                    let info = vk::DescriptorAddressInfoEXT::default()
                        .address(run.buffers[b].address)
                        .range(u64::from(n) * 4);
                    let data = vk::DescriptorDataEXT {
                        p_storage_buffer: &info,
                    };
                    let ty = vk::DescriptorType::STORAGE_BUFFER;
                    let info = vk::DescriptorGetInfoEXT::default().ty(ty).data(data);
                    write(&run, 0, at, info, limits.storage_buffer_descriptor_size);
                    continue;
                }
                View::Texture(w, h, t) => (
                    Shape {
                        w,
                        h,
                        levels: 1,
                        faces: 1,
                    },
                    t,
                ),
                View::TextureLevels(w, h, levels, t) => (
                    Shape {
                        w,
                        h,
                        levels,
                        faces: 1,
                    },
                    t,
                ),
                View::CubeLevels(n, levels, t) => (
                    Shape {
                        w: n,
                        h: n,
                        levels,
                        faces: 6,
                    },
                    t,
                ),
                _ => return Err("a view a sampling program has no use for here".into()),
            };
            let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
            let (image, image_view) = run.image(shape, usage)?;
            let words: Vec<u32> = texels.iter().flat_map(|t| t.map(f32::to_bits)).collect();
            let from = vk::BufferUsageFlags::TRANSFER_SRC;
            let staging = run.buffer(words.len() * 4, from, &words)?;
            let mut regions = Vec::new();
            let mut offset = 0;
            for face in 0..shape.faces {
                for level in 0..shape.levels {
                    let (w, h) = ((shape.w >> level).max(1), (shape.h >> level).max(1));
                    regions.push(region(offset, level, face, w, h));
                    offset += u64::from(w * h) * 16;
                }
            }
            assert_eq!(offset as usize, words.len() * 4, "the texels of {at}");
            uploads.push((image, run.buffers[staging].buffer, regions));
            let info = vk::DescriptorImageInfo::default()
                .image_view(image_view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            let data = vk::DescriptorDataEXT {
                p_sampled_image: &info,
            };
            let ty = vk::DescriptorType::SAMPLED_IMAGE;
            let info = vk::DescriptorGetInfoEXT::default().ty(ty).data(data);
            write(&run, 0, at, info, limits.sampled_image_descriptor_size);
        }
        for (at, &s) in d.samplers.iter().enumerate() {
            let sampler = run.sampler(s)?;
            let data = vk::DescriptorDataEXT {
                p_sampler: &sampler,
            };
            let ty = vk::DescriptorType::SAMPLER;
            let info = vk::DescriptorGetInfoEXT::default().ty(ty).data(data);
            write(&run, 1, at, info, limits.sampler_descriptor_size);
        }
        let mut push: Vec<u8> = d.user_data.iter().flat_map(|w| w.to_le_bytes()).collect();
        push.resize(self.push, 0);
        dev.once(|cb| {
            use vk::ImageLayout as L;
            for (image, from, regions) in &uploads {
                moved(
                    dev,
                    cb,
                    *image,
                    vk::ImageAspectFlags::COLOR,
                    L::UNDEFINED,
                    L::TRANSFER_DST_OPTIMAL,
                );
                // SAFETY: recording; ours.
                unsafe {
                    dev.device.cmd_copy_buffer_to_image(
                        cb,
                        *from,
                        *image,
                        L::TRANSFER_DST_OPTIMAL,
                        regions,
                    )
                };
                let read = L::SHADER_READ_ONLY_OPTIMAL;
                moved(
                    dev,
                    cb,
                    *image,
                    vk::ImageAspectFlags::COLOR,
                    L::TRANSFER_DST_OPTIMAL,
                    read,
                );
            }
            let bind = [0, 1].map(|k| {
                vk::DescriptorBufferBindingInfoEXT::default()
                    .address(run.buffers[k].address)
                    .usage(heaps[k])
            });
            let (compute, layout) = (vk::PipelineBindPoint::COMPUTE, self.made.layout);
            let [x, y, z] = d.groups;
            // SAFETY: recording; what is bound is ours and lives until the run is over.
            unsafe {
                dbuf.cmd_bind_descriptor_buffers(cb, &bind);
                dbuf.cmd_set_descriptor_buffer_offsets(cb, compute, layout, 0, &[0, 1], &[0, 0]);
                dev.device
                    .cmd_bind_pipeline(cb, compute, self.made.pipeline);
                let all = vk::ShaderStageFlags::ALL;
                dev.device.cmd_push_constants(cb, layout, all, 0, &push);
                dev.device.cmd_dispatch(cb, x, y, z);
            }
            dev.host_read_barrier(cb);
        })?;
        Ok(uavs
            .iter()
            .map(|&(b, n)| run.buffers[b].words()[..n].to_vec())
            .collect())
    }
}

/// [`super::Host::draw`].
pub(super) fn draw(
    dev: &Device,
    stages: &[&HostShader],
    d: &Draw,
    (w, h): (u32, u32),
) -> Result<Vec<[f32; 4]>, String> {
    let mut made = Made::new(dev);
    // Each stage's part of the push block after the one before it.
    let mut push = 0;
    let mut modules = Vec::new();
    for &s in stages {
        let mut root = root_layout(s);
        root.push_base = push;
        push = (push + root.push_bytes()).next_multiple_of(8);
        let (words, _) = spirv(s, &root)?;
        if !victory_vk::shader::reflect::reflect(&words)?
            .bindings
            .is_empty()
        {
            return Err("descriptors in a draw".into());
        }
        let stage = match s.stage {
            HwStage::Vs | HwStage::Es => vk::ShaderStageFlags::VERTEX,
            HwStage::Gs => vk::ShaderStageFlags::GEOMETRY,
            HwStage::Ms => vk::ShaderStageFlags::MESH_EXT,
            HwStage::Ps => vk::ShaderStageFlags::FRAGMENT,
            other => return Err(format!("{other:?} in a draw")),
        };
        modules.push((stage, made.module(&words)?));
    }
    made.layout(&[], push)?;
    let mut robust: Vec<_> = stages.iter().map(|_| robustness(false)).collect();
    let infos: Vec<_> = modules
        .iter()
        .zip(&mut robust)
        .map(|(&(stage, module), robust)| {
            vk::PipelineShaderStageCreateInfo::default()
                .stage(stage)
                .module(module)
                .name(c"main")
                .with_robustness(robust)
        })
        .collect();
    // The first stage's inputs, 32-bit floats packed in their order.
    let mut stride = 0;
    let mut attributes = Vec::new();
    if let Draw::Triangle(_) = d {
        for e in module(stages[0]).inputs.iter().filter(|e| e.kind == 0) {
            attributes.push(vk::VertexInputAttributeDescription {
                location: e.row.unwrap_or(0),
                binding: 0,
                format: [
                    vk::Format::R32_SFLOAT,
                    vk::Format::R32G32_SFLOAT,
                    vk::Format::R32G32B32_SFLOAT,
                    COLOR,
                ][usize::from(e.cols) - 1],
                offset: stride,
            });
            stride += 4 * u32::from(e.cols);
        }
    }
    let bindings = [vk::VertexInputBindingDescription {
        binding: 0,
        stride,
        input_rate: vk::VertexInputRate::VERTEX,
    }];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attributes);
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    // (upside down: the title's clip space has y up)
    let viewports = [vk::Viewport {
        x: 0.0,
        y: h as f32,
        width: w as f32,
        height: -(h as f32),
        min_depth: 0.0,
        max_depth: 1.0,
    }];
    let area = vk::Rect2D {
        offset: vk::Offset2D::default(),
        extent: vk::Extent2D {
            width: w,
            height: h,
        },
    };
    let scissors = [area];
    let viewport = vk::PipelineViewportStateCreateInfo::default()
        .viewports(&viewports)
        .scissors(&scissors);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .cull_mode(vk::CullModeFlags::NONE)
        .line_width(1.0);
    let samples = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let targets = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&targets);
    let mut rendering =
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&[COLOR]);
    let info = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&infos)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&assembly)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&samples)
        .color_blend_state(&blend)
        .layout(made.layout)
        .push_next(&mut rendering)];
    // SAFETY: valid create info.
    let p = unsafe {
        dev.device
            .create_graphics_pipelines(vk::PipelineCache::null(), &info, None)
    };
    made.pipeline = p.map_err(|(_, e)| format!("graphics pipeline: {e}"))?[0];

    let shape = Shape {
        w,
        h,
        levels: 1,
        faces: 1,
    };
    let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC;
    let (image, view) = made.image(shape, usage)?;
    let texels = (w * h) as usize;
    let back = made.buffer(texels * 16, vk::BufferUsageFlags::TRANSFER_DST, &[])?;
    let vertices = match d {
        Draw::Triangle(v) => {
            let words: Vec<u32> = v.iter().map(|x| x.to_bits()).collect();
            assert_eq!(words.len() * 4, 3 * stride as usize, "three vertices");
            Some(made.buffer(words.len() * 4, vk::BufferUsageFlags::VERTEX_BUFFER, &words)?)
        }
        Draw::MeshGroups(_) => None,
    };
    dev.once(|cb| {
        use vk::ImageLayout as L;
        let target = L::COLOR_ATTACHMENT_OPTIMAL;
        let color = vk::ImageAspectFlags::COLOR;
        moved(dev, cb, image, color, L::UNDEFINED, target);
        let attachment = [vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(target)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)];
        let pass = vk::RenderingInfo::default()
            .render_area(area)
            .layer_count(1)
            .color_attachments(&attachment);
        let card = &dev.device;
        let zeros = vec![0u8; push.max(4) as usize];
        // SAFETY: recording; what is bound is ours and lives until the run is over.
        unsafe {
            card.cmd_begin_rendering(cb, &pass);
            card.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, made.pipeline);
            card.cmd_push_constants(cb, made.layout, vk::ShaderStageFlags::ALL, 0, &zeros);
            match *d {
                Draw::Triangle(_) => {
                    let b = &made.buffers[vertices.expect("a triangle's vertices")];
                    card.cmd_bind_vertex_buffers(cb, 0, &[b.buffer], &[0]);
                    card.cmd_draw(cb, 3, 1, 0, 0);
                }
                Draw::MeshGroups(n) => {
                    ash::ext::mesh_shader::Device::new(&dev.instance, card)
                        .cmd_draw_mesh_tasks(cb, n, 1, 1);
                }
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
                &[region(0, 0, 0, w, h)],
            )
        };
        dev.host_read_barrier(cb);
    })?;
    Ok(made.buffers[back].words()[..4 * texels]
        .chunks_exact(4)
        .map(|t| [0, 1, 2, 3].map(|k| f32::from_bits(t[k])))
        .collect())
}
