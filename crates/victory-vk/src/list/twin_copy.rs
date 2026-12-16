//! Wave 18A (`VICTORY_VK_MAINT8_TWIN`, victory-gpu `vk_tex::twin`): a depth
//! plane and its colour twin copied by our own programs, with no buffer
//! between, where a copy can't (a D24 plane and its R16 twin, the console's
//! 16-bit depth with stencil, 118-120, made D24S8 on the card).
//!
//! - Into the twin ([`Recorder::depth_into_twin`]): one dispatch samples the
//!   depth plane (a depth-aspect view) and stores `round(depth * 65535)` in
//!   the twin (a storage view in its own format). For a D24 value that came
//!   from a 16-bit one (`to24`, below) this is that 16-bit value exactly; a
//!   value the card rasterised may round the other way from the integer
//!   conversion of `programs::DEPTH24` only within a float step of a
//!   halfway point (one unit of 16 bits).
//! - Back ([`Recorder::twin_into_depth`]): one full-screen triangle writes
//!   the depth (`to24(c)` for a D24 plane, `c / 65535` for a D16 one) with
//!   the depth test `ALWAYS`; the stencil plane is not an attachment and
//!   keeps its bytes. A twin value goes back into the twin unchanged (the
//!   D24 value is mid-way between two 16-bit steps).
//!
//! Image descriptors are pushed (`VK_KHR_push_descriptor`); the views are the
//! recording's (`CmdArena::views`, destroyed once the list has run). Our
//! pipelines replace the title's state, so everything is emitted again
//! afterwards ([`Shadow::reemit_all`], as at a new command buffer). The
//! caller orders the programs with barriers (the twins' full barriers).
//!
//! Sources (glslang 16.1 on t3, `~/vb/vktools/native/bin/glslang -V
//! --target-env vulkan1.3 -x`):
//!
//! ```glsl
//! // TWIN_INTO (compute)
//! #version 460
//! #extension GL_EXT_samplerless_texture_functions : require
//! layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
//! layout(set = 0, binding = 0) uniform texture2D depth_plane;
//! layout(set = 0, binding = 1) uniform writeonly image2D twin;
//! layout(push_constant) uniform P { uvec2 size; } p;
//! void main() {
//!     uvec2 xy = gl_GlobalInvocationID.xy;
//!     if (xy.x >= p.size.x || xy.y >= p.size.y) { return; }
//!     float d = clamp(texelFetch(depth_plane, ivec2(xy), 0).r, 0.0, 1.0);
//!     float c = floor(d * 65535.0 + 0.5);
//!     imageStore(twin, ivec2(xy), vec4(c / 65535.0, 0.0, 0.0, 0.0));
//! }
//! // TWIN_BACK_VS (vertex)
//! #version 460
//! void main() {
//!     vec2 uv = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
//!     gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
//! }
//! // TWIN_BACK_FS (fragment)
//! #version 460
//! #extension GL_EXT_samplerless_texture_functions : require
//! layout(set = 0, binding = 2) uniform texture2D twin;
//! layout(push_constant) uniform P { uint bits24; } p;
//! void main() {
//!     float t = texelFetch(twin, ivec2(gl_FragCoord.xy), 0).r;
//!     uint c = uint(clamp(t, 0.0, 1.0) * 65535.0 + 0.5);
//!     if (p.bits24 != 0u) {
//!         uint d = c * 256u + (c + 128u) / 257u;
//!         gl_FragDepth = float(d) * (1.0 / 16777215.0);
//!     } else {
//!         gl_FragDepth = float(c) * (1.0 / 65535.0);
//!     }
//! }
//! // D2D_FS (fragment; Wave 19A, `Recorder::depth_to_depth`)
//! #version 460
//! #extension GL_EXT_samplerless_texture_functions : require
//! layout(set = 0, binding = 2) uniform texture2D src_depth;
//! layout(push_constant) uniform P { ivec2 delta; } p;
//! void main() {
//!     gl_FragDepth = texelFetch(src_depth, ivec2(gl_FragCoord.xy) + p.delta, 0).r;
//! }
//! ```
//!
//! Wave 19A (`VICTORY_VK_W19A_OPT` bit 2, victory-gpu's r1z2 copies): a depth
//! plane between two formats that store it alike (D32S8 <-> D32, D24S8 <->
//! X8_D24) by one full-screen triangle ([`Recorder::depth_to_depth`]) in
//! place of a trip through a buffer: `TWIN_BACK_VS` and `D2D_FS`, the depth
//! test `ALWAYS`, the destination's stencil plane not an attachment (kept).
//! `vkCmdCopyImage` between the two formats is not valid (the card copies
//! the 8-byte D32S8 texels raw; probe 12-11).

use super::*;

/// Wave 18A: what the twin programs did, for victory-gpu's 10 s line:
/// `[dispatches into twins, draws back into depth planes, refused (no
/// programs, a view or the family)]`.
pub static TWIN_PROGRAM_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The programs, made at the first use on a device and kept for the process
/// (one device per process, as `programs::DEPTH24`'s).
struct Programs {
    device: vk::Device,
    /// Kept with the layouts made from it (never destroyed, as they).
    #[allow(dead_code)]
    set_layout: vk::DescriptorSetLayout,
    into_layout: vk::PipelineLayout,
    into: vk::Pipeline,
    back_layout: vk::PipelineLayout,
    vs: vk::ShaderModule,
    fs: vk::ShaderModule,
    /// The back pipelines, one per depth format.
    back: Mutex<Vec<(vk::Format, vk::Pipeline)>>,
    /// Wave 19A: the depth-to-depth program's layout (8 bytes of push),
    /// fragment module and pipelines (one per destination format).
    d2d_layout: vk::PipelineLayout,
    d2d_fs: vk::ShaderModule,
    d2d: Mutex<Vec<(vk::Format, vk::Pipeline)>>,
}

/// Wave 19A: what [`Recorder::depth_to_depth`] did, for victory-gpu's 10 s
/// line: `[copies, bytes written, refused]`.
pub static D2D_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn programs(d: &crate::device::Device) -> Option<&'static Programs> {
    static P: OnceLock<Option<Programs>> = OnceLock::new();
    let p = P.get_or_init(|| make(&d.device)).as_ref()?;
    (p.device == d.device.handle()).then_some(p)
}

fn module(d: &ash::Device, code: &[u32]) -> Option<vk::ShaderModule> {
    // SAFETY: SPIR-V from glslang (above).
    unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None) }
        .map_err(|r| tracing::warn!(?r, "vk: no twin program module"))
        .ok()
}

fn make(d: &ash::Device) -> Option<Programs> {
    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(2)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
    ];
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
    .map_err(|r| tracing::warn!(?r, "vk: no twin program set layout"))
    .ok()?;
    let layout = |stage: vk::ShaderStageFlags, size: u32| {
        let push = [vk::PushConstantRange::default()
            .stage_flags(stage)
            .size(size)];
        let sets = [set_layout];
        // SAFETY: as above.
        unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&sets)
                    .push_constant_ranges(&push),
                None,
            )
        }
        .map_err(|r| tracing::warn!(?r, "vk: no twin program layout"))
        .ok()
    };
    let into_layout = layout(vk::ShaderStageFlags::COMPUTE, 8)?;
    let back_layout = layout(vk::ShaderStageFlags::FRAGMENT, 4)?;
    let d2d_layout = layout(vk::ShaderStageFlags::FRAGMENT, 8)?;
    let cs = module(d, TWIN_INTO)?;
    let mut rob = crate::shader::pipeline::robustness(false);
    let ci = [vk::ComputePipelineCreateInfo::default()
        .stage(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(cs)
                .name(c"main")
                .with_robustness(&mut rob),
        )
        .layout(into_layout)];
    // SAFETY: valid create info; the module outlives the call.
    let made = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) };
    // SAFETY: the pipeline (if made) holds what it needs.
    unsafe { d.destroy_shader_module(cs, None) };
    let into = match made {
        Ok(p) => p[0],
        Err((_, r)) => {
            tracing::warn!(?r, "vk: no twin into program");
            return None;
        }
    };
    Some(Programs {
        device: d.handle(),
        set_layout,
        into_layout,
        into,
        back_layout,
        vs: module(d, TWIN_BACK_VS)?,
        fs: module(d, TWIN_BACK_FS)?,
        back: Mutex::new(Vec::new()),
        d2d_layout,
        d2d_fs: module(d, D2D_FS)?,
        d2d: Mutex::new(Vec::new()),
    })
}

impl Programs {
    /// The back pipeline for a depth plane of `format` (made at its first
    /// use).
    fn back_for(&self, d: &ash::Device, format: vk::Format) -> Option<vk::Pipeline> {
        self.depth_writer(d, &self.back, self.fs, self.back_layout, format)
    }

    /// Wave 19A: the depth-to-depth pipeline into a plane of `format`.
    fn d2d_for(&self, d: &ash::Device, format: vk::Format) -> Option<vk::Pipeline> {
        self.depth_writer(d, &self.d2d, self.d2d_fs, self.d2d_layout, format)
    }

    /// A full-screen pipeline of `fs` (layout `layout`) writing a depth
    /// plane of `format` alone, kept in `made` (made at its first use).
    fn depth_writer(
        &self,
        d: &ash::Device,
        made: &Mutex<Vec<(vk::Format, vk::Pipeline)>>,
        fs: vk::ShaderModule,
        layout: vk::PipelineLayout,
        format: vk::Format,
    ) -> Option<vk::Pipeline> {
        let mut g = lock(made);
        if let Some(&(_, p)) = g.iter().find(|(f, _)| *f == format) {
            return Some(p);
        }
        let mut rob_v = crate::shader::pipeline::robustness(false);
        let mut rob_f = crate::shader::pipeline::robustness(false);
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(self.vs)
                .name(c"main")
                .with_robustness(&mut rob_v),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fs)
                .name(c"main")
                .with_robustness(&mut rob_f),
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
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let ds = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::ALWAYS)
            .min_depth_bounds(0.0)
            .max_depth_bounds(1.0);
        let cb = vk::PipelineColorBlendStateCreateInfo::default();
        let dynamic = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
        // The depth plane alone: no stencil attachment, so the stencil
        // plane keeps its bytes.
        let mut rendering =
            vk::PipelineRenderingCreateInfo::default().depth_attachment_format(format);
        let ci = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&cb)
            .dynamic_state(&dy)
            .layout(layout)
            .push_next(&mut rendering)];
        // SAFETY: valid create info; the modules are alive (kept).
        let made = unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &ci, None) };
        match made {
            Ok(p) => {
                g.push((format, p[0]));
                Some(p[0])
            }
            Err((_, r)) => {
                tracing::warn!(?r, ?format, "vk: no depth-writing twin program");
                None
            }
        }
    }
}

impl Recorder {
    /// Wave 18A: a 2D view of mip `mip`, layer `layer` of `image` in
    /// `format`, for `usage` alone, held by the recording (destroyed once its
    /// list has run). `None`: it could not be made (the recording fails
    /// nothing; the caller goes the old way).
    fn own_view(
        &mut self,
        image: vk::Image,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
        usage: vk::ImageUsageFlags,
        mip: u32,
        layer: u32,
    ) -> Option<vk::ImageView> {
        let arena = self.arena.as_mut()?;
        let mut only = vk::ImageViewUsageCreateInfo::default().usage(usage);
        let ci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(aspect)
                    .base_mip_level(mip)
                    .level_count(1)
                    .base_array_layer(layer)
                    .layer_count(1),
            )
            .push_next(&mut only);
        // SAFETY: valid create info; the image is alive while the list is
        // recorded and run (the caller holds it).
        match unsafe { self.dev.create_image_view(&ci, None) } {
            Ok(v) => {
                if crate::desc::grave::on() {
                    crate::desc::grave::twin_made(v, image);
                }
                // vk-w24a: its header index is not ours to read: the image's
                // memory is held for the age limit once it goes.
                if crate::desc::tic_hold::on() {
                    crate::desc::tic_hold::leaving(v, image, None);
                }
                arena.views.push(v);
                Some(v)
            }
            Err(r) => {
                tracing::warn!(?r, ?format, "vk: no view for a twin program");
                None
            }
        }
    }

    /// Wave 18A: whether the twin programs can run on this recording (the
    /// device has push descriptors; graphics family for
    /// [`Self::twin_into_depth`]).
    pub fn twin_programs_ok(&self, back: bool) -> bool {
        let dev = self.dev_ref.get();
        self.fail.is_none()
            && dev.push_desc.is_some()
            && !(back && self.compute_only)
            && programs(dev).is_some()
    }

    /// Wave 18A: samples the depth plane of mip `mip`, layer `layer` of
    /// `depth` (`depth_format`) and stores it in the same subresource of
    /// `twin` (`twin_format`, a 16-bit unorm), `extent` texels. The caller
    /// orders it with barriers. False if nothing was recorded (go the old
    /// way).
    #[allow(clippy::too_many_arguments)]
    pub fn depth_into_twin(
        &mut self,
        depth: vk::Image,
        depth_format: vk::Format,
        twin: vk::Image,
        twin_format: vk::Format,
        mip: u32,
        layer: u32,
        extent: vk::Extent2D,
    ) -> bool {
        if !self.twin_programs_ok(false) {
            TWIN_PROGRAM_COUNTS[2].fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let dev = self.dev_ref.get();
        let (Some(p), Some(push)) = (programs(dev), dev.push_desc.clone()) else {
            return false;
        };
        let (Some(src), Some(dst)) = (
            self.own_view(
                depth,
                depth_format,
                vk::ImageAspectFlags::DEPTH,
                vk::ImageUsageFlags::SAMPLED,
                mip,
                layer,
            ),
            self.own_view(
                twin,
                twin_format,
                vk::ImageAspectFlags::COLOR,
                vk::ImageUsageFlags::STORAGE,
                mip,
                layer,
            ),
        ) else {
            TWIN_PROGRAM_COUNTS[2].fetch_add(1, Ordering::Relaxed);
            return false;
        };
        self.may_write = true;
        self.end_pass(PassEnd::Copy);
        self.flush_barrier();
        self.seg_work += 1;
        let src_info = [vk::DescriptorImageInfo::default()
            .image_view(src)
            .image_layout(vk::ImageLayout::GENERAL)];
        let dst_info = [vk::DescriptorImageInfo::default()
            .image_view(dst)
            .image_layout(vk::ImageLayout::GENERAL)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&src_info),
            vk::WriteDescriptorSet::default()
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&dst_info),
        ];
        let mut pc = [0u8; 8];
        pc[0..4].copy_from_slice(&extent.width.to_le_bytes());
        pc[4..8].copy_from_slice(&extent.height.to_le_bytes());
        // SAFETY: recording outside a pass; our pipeline, layout and views
        // (alive until the list has run); the images rest in GENERAL.
        unsafe {
            self.dev
                .cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::COMPUTE, p.into);
            push.cmd_push_descriptor_set(
                self.cb,
                vk::PipelineBindPoint::COMPUTE,
                p.into_layout,
                0,
                &writes,
            );
            self.dev.cmd_push_constants(
                self.cb,
                p.into_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &pc,
            );
            self.dev.cmd_dispatch(
                self.cb,
                extent.width.div_ceil(8),
                extent.height.div_ceil(8),
                1,
            );
        }
        // Our pipeline, set and push block replaced the title's state.
        self.st.reemit_all();
        TWIN_PROGRAM_COUNTS[0].fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Wave 18A: writes the depth plane of mip `mip`, layer `layer` of
    /// `depth` (`depth_format`, whose stencil plane, if any, is untouched)
    /// from the same subresource of `twin` (`twin_format`, a 16-bit unorm):
    /// `to24` of each value for a 24-bit plane (`bits24`), else the value.
    /// Graphics family only. The caller orders it with barriers. False if
    /// nothing was recorded (go the old way).
    #[allow(clippy::too_many_arguments)]
    pub fn twin_into_depth(
        &mut self,
        depth: vk::Image,
        depth_format: vk::Format,
        twin: vk::Image,
        twin_format: vk::Format,
        mip: u32,
        layer: u32,
        extent: vk::Extent2D,
        bits24: bool,
    ) -> bool {
        if !self.twin_programs_ok(true) {
            TWIN_PROGRAM_COUNTS[2].fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let dev = self.dev_ref.get();
        let (Some(p), Some(push)) = (programs(dev), dev.push_desc.clone()) else {
            return false;
        };
        let Some(pipe) = p.back_for(&self.dev, depth_format) else {
            TWIN_PROGRAM_COUNTS[2].fetch_add(1, Ordering::Relaxed);
            return false;
        };
        let (Some(att), Some(src)) = (
            self.own_view(
                depth,
                depth_format,
                crate::tex::image_aspect(depth_format),
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
                mip,
                layer,
            ),
            self.own_view(
                twin,
                twin_format,
                vk::ImageAspectFlags::COLOR,
                vk::ImageUsageFlags::SAMPLED,
                mip,
                layer,
            ),
        ) else {
            TWIN_PROGRAM_COUNTS[2].fetch_add(1, Ordering::Relaxed);
            return false;
        };
        self.may_write = true;
        self.end_pass(PassEnd::Copy);
        self.flush_barrier();
        self.seg_work += 1;
        let src_info = [vk::DescriptorImageInfo::default()
            .image_view(src)
            .image_layout(vk::ImageLayout::GENERAL)];
        let writes = [vk::WriteDescriptorSet::default()
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(&src_info)];
        let area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent,
        };
        let depth_att = vk::RenderingAttachmentInfo::default()
            .image_view(att)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        let info = vk::RenderingInfo::default()
            .render_area(area)
            .layer_count(1)
            .depth_attachment(&depth_att);
        let viewport = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: extent.width as f32,
            height: extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let pc = u32::from(bits24).to_le_bytes();
        // SAFETY: recording outside a pass (ended above); our pipeline,
        // layout and views (alive until the list has run); the images rest
        // in GENERAL.
        unsafe {
            self.dev.cmd_begin_rendering(self.cb, &info);
            self.dev
                .cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::GRAPHICS, pipe);
            push.cmd_push_descriptor_set(
                self.cb,
                vk::PipelineBindPoint::GRAPHICS,
                p.back_layout,
                0,
                &writes,
            );
            self.dev.cmd_push_constants(
                self.cb,
                p.back_layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                &pc,
            );
            self.dev.cmd_set_viewport(self.cb, 0, &viewport);
            self.dev.cmd_set_scissor(self.cb, 0, &[area]);
            self.dev.cmd_draw(self.cb, 3, 1, 0, 0);
            self.dev.cmd_end_rendering(self.cb);
        }
        // Graphics stages ran: a later barrier waits for them (not narrowed
        // to compute and transfer, `StageTrack`).
        self.stages.pass_began(true);
        // Our pipeline, set, push block and dynamic state replaced the
        // title's.
        self.st.reemit_all();
        TWIN_PROGRAM_COUNTS[1].fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Wave 19A: copies `extent` depth texels from mip `src_mip`, layer
    /// `src_layer` of `src` (`src_format`, its depth plane) at `src_at` into
    /// mip `dst_mip`, layer `dst_layer` of `dst` (`dst_format`) at `dst_at`,
    /// by one full-screen triangle writing the depth (`D2D_FS`); a stencil
    /// plane of `dst` keeps its bytes. For two formats that store depth
    /// alike (32-bit float, or 24-bit unorm): the value lands bit for bit
    /// (tests). In place of a copy: it is ordered as one, after the copy
    /// stage of the barriers before it and before the copy stage of those
    /// after (own barriers each side). `src` needs `SAMPLED` usage, `dst`
    /// `DEPTH_STENCIL_ATTACHMENT`. False if nothing was recorded (go the old
    /// way).
    #[allow(clippy::too_many_arguments)]
    pub fn depth_to_depth(
        &mut self,
        src: (vk::Image, vk::Format, u32, u32),
        src_at: vk::Offset2D,
        dst: (vk::Image, vk::Format, u32, u32),
        dst_at: vk::Offset2D,
        extent: vk::Extent2D,
    ) -> bool {
        let (src, src_format, src_mip, src_layer) = src;
        let (dst, dst_format, dst_mip, dst_layer) = dst;
        if extent.width == 0 || extent.height == 0 || !self.twin_programs_ok(true) {
            D2D_COUNTS[2].fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let dev = self.dev_ref.get();
        let (Some(p), Some(push)) = (programs(dev), dev.push_desc.clone()) else {
            D2D_COUNTS[2].fetch_add(1, Ordering::Relaxed);
            return false;
        };
        let Some(pipe) = p.d2d_for(&self.dev, dst_format) else {
            D2D_COUNTS[2].fetch_add(1, Ordering::Relaxed);
            return false;
        };
        let (Some(att), Some(view)) = (
            self.own_view(
                dst,
                dst_format,
                ds_aspects(dst_format),
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
                dst_mip,
                dst_layer,
            ),
            self.own_view(
                src,
                src_format,
                vk::ImageAspectFlags::DEPTH,
                vk::ImageUsageFlags::SAMPLED,
                src_mip,
                src_layer,
            ),
        ) else {
            D2D_COUNTS[2].fetch_add(1, Ordering::Relaxed);
            return false;
        };
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        const FRAG: S = S::from_raw(
            S::FRAGMENT_SHADER.as_raw()
                | S::EARLY_FRAGMENT_TESTS.as_raw()
                | S::LATE_FRAGMENT_TESTS.as_raw(),
        );
        self.may_write = true;
        self.end_pass(PassEnd::Copy);
        // The title's barriers before a copy reach the copy stage: the draw
        // waits for that (an execution chain) and sees what they made
        // visible.
        self.queue_barrier(
            S::ALL_TRANSFER,
            A::NONE,
            FRAG,
            A::SHADER_SAMPLED_READ
                | A::DEPTH_STENCIL_ATTACHMENT_READ
                | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
        );
        self.flush_barrier();
        self.crumb_op(crate::sync::CrumbOp::CopyImage, 0);
        let src_info = [vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let writes = [vk::WriteDescriptorSet::default()
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(&src_info)];
        let area = vk::Rect2D {
            offset: dst_at,
            extent,
        };
        let depth_att = vk::RenderingAttachmentInfo::default()
            .image_view(att)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        let info = vk::RenderingInfo::default()
            .render_area(area)
            .layer_count(1)
            .depth_attachment(&depth_att);
        let viewport = [vk::Viewport {
            x: dst_at.x as f32,
            y: dst_at.y as f32,
            width: extent.width as f32,
            height: extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let mut pc = [0u8; 8];
        pc[0..4].copy_from_slice(&(src_at.x - dst_at.x).to_le_bytes());
        pc[4..8].copy_from_slice(&(src_at.y - dst_at.y).to_le_bytes());
        // SAFETY: recording outside a pass (ended above); our pipeline,
        // layout and views (alive until the list has run); the images rest
        // in GENERAL; the area is inside the destination's mip (the caller's
        // copy extent).
        unsafe {
            self.dev.cmd_begin_rendering(self.cb, &info);
            self.dev
                .cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::GRAPHICS, pipe);
            push.cmd_push_descriptor_set(
                self.cb,
                vk::PipelineBindPoint::GRAPHICS,
                p.d2d_layout,
                0,
                &writes,
            );
            self.dev.cmd_push_constants(
                self.cb,
                p.d2d_layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                &pc,
            );
            self.dev.cmd_set_viewport(self.cb, 0, &viewport);
            self.dev.cmd_set_scissor(self.cb, 0, &[area]);
            self.dev.cmd_draw(self.cb, 3, 1, 0, 0);
            self.dev.cmd_end_rendering(self.cb);
        }
        self.stages.pass_began(true);
        self.st.reemit_all();
        // Its reads and writes before the copy stage of the barriers after
        // (which order the copy's destination and source for later work).
        self.queue_barrier(
            FRAG,
            A::DEPTH_STENCIL_ATTACHMENT_WRITE,
            S::ALL_TRANSFER,
            A::TRANSFER_READ | A::TRANSFER_WRITE,
        );
        D2D_COUNTS[0].fetch_add(1, Ordering::Relaxed);
        D2D_COUNTS[1].fetch_add(
            u64::from(extent.width) * u64::from(extent.height) * 4,
            Ordering::Relaxed,
        );
        true
    }
}

pub(super) const TWIN_INTO: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x0000004c, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
    0x00000038, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e,
    0x00000000, 0x00000001, 0x0009000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000c,
    0x00000016, 0x0000002f, 0x00000043, 0x00060010, 0x00000004, 0x00000011, 0x00000008, 0x00000008,
    0x00000001, 0x00030003, 0x00000002, 0x000001cc, 0x000b0004, 0x455f4c47, 0x735f5458, 0x6c706d61,
    0x656c7265, 0x745f7373, 0x75747865, 0x665f6572, 0x74636e75, 0x736e6f69, 0x00000000, 0x00040005,
    0x00000004, 0x6e69616d, 0x00000000, 0x00030005, 0x00000009, 0x00007978, 0x00080005, 0x0000000c,
    0x475f6c67, 0x61626f6c, 0x766e496c, 0x7461636f, 0x496e6f69, 0x00000044, 0x00030005, 0x00000014,
    0x00000050, 0x00050006, 0x00000014, 0x00000000, 0x657a6973, 0x00000000, 0x00030005, 0x00000016,
    0x00000070, 0x00030005, 0x0000002c, 0x00000064, 0x00050005, 0x0000002f, 0x74706564, 0x6c705f68,
    0x00656e61, 0x00030005, 0x0000003a, 0x00000063, 0x00040005, 0x00000043, 0x6e697774, 0x00000000,
    0x00040047, 0x0000000c, 0x0000000b, 0x0000001c, 0x00030047, 0x00000014, 0x00000002, 0x00050048,
    0x00000014, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x0000002f, 0x00000021, 0x00000000,
    0x00040047, 0x0000002f, 0x00000022, 0x00000000, 0x00030047, 0x00000043, 0x00000019, 0x00040047,
    0x00000043, 0x00000021, 0x00000001, 0x00040047, 0x00000043, 0x00000022, 0x00000000, 0x00020013,
    0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000,
    0x00040017, 0x00000007, 0x00000006, 0x00000002, 0x00040020, 0x00000008, 0x00000007, 0x00000007,
    0x00040017, 0x0000000a, 0x00000006, 0x00000003, 0x00040020, 0x0000000b, 0x00000001, 0x0000000a,
    0x0004003b, 0x0000000b, 0x0000000c, 0x00000001, 0x00020014, 0x0000000f, 0x0004002b, 0x00000006,
    0x00000010, 0x00000000, 0x00040020, 0x00000011, 0x00000007, 0x00000006, 0x0003001e, 0x00000014,
    0x00000007, 0x00040020, 0x00000015, 0x00000009, 0x00000014, 0x0004003b, 0x00000015, 0x00000016,
    0x00000009, 0x00040015, 0x00000017, 0x00000020, 0x00000001, 0x0004002b, 0x00000017, 0x00000018,
    0x00000000, 0x00040020, 0x00000019, 0x00000009, 0x00000006, 0x0004002b, 0x00000006, 0x00000020,
    0x00000001, 0x00030016, 0x0000002a, 0x00000020, 0x00040020, 0x0000002b, 0x00000007, 0x0000002a,
    0x00090019, 0x0000002d, 0x0000002a, 0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000001,
    0x00000000, 0x00040020, 0x0000002e, 0x00000000, 0x0000002d, 0x0004003b, 0x0000002e, 0x0000002f,
    0x00000000, 0x00040017, 0x00000032, 0x00000017, 0x00000002, 0x00040017, 0x00000034, 0x0000002a,
    0x00000004, 0x0004002b, 0x0000002a, 0x00000037, 0x00000000, 0x0004002b, 0x0000002a, 0x00000038,
    0x3f800000, 0x0004002b, 0x0000002a, 0x0000003c, 0x477fff00, 0x0004002b, 0x0000002a, 0x0000003e,
    0x3f000000, 0x00090019, 0x00000041, 0x0000002a, 0x00000001, 0x00000000, 0x00000000, 0x00000000,
    0x00000002, 0x00000000, 0x00040020, 0x00000042, 0x00000000, 0x00000041, 0x0004003b, 0x00000042,
    0x00000043, 0x00000000, 0x0004002b, 0x00000006, 0x0000004a, 0x00000008, 0x0006002c, 0x0000000a,
    0x0000004b, 0x0000004a, 0x0000004a, 0x00000020, 0x00050036, 0x00000002, 0x00000004, 0x00000000,
    0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x00000008, 0x00000009, 0x00000007, 0x0004003b,
    0x0000002b, 0x0000002c, 0x00000007, 0x0004003b, 0x0000002b, 0x0000003a, 0x00000007, 0x0004003d,
    0x0000000a, 0x0000000d, 0x0000000c, 0x0007004f, 0x00000007, 0x0000000e, 0x0000000d, 0x0000000d,
    0x00000000, 0x00000001, 0x0003003e, 0x00000009, 0x0000000e, 0x00050041, 0x00000011, 0x00000012,
    0x00000009, 0x00000010, 0x0004003d, 0x00000006, 0x00000013, 0x00000012, 0x00060041, 0x00000019,
    0x0000001a, 0x00000016, 0x00000018, 0x00000010, 0x0004003d, 0x00000006, 0x0000001b, 0x0000001a,
    0x000500ae, 0x0000000f, 0x0000001c, 0x00000013, 0x0000001b, 0x000400a8, 0x0000000f, 0x0000001d,
    0x0000001c, 0x000300f7, 0x0000001f, 0x00000000, 0x000400fa, 0x0000001d, 0x0000001e, 0x0000001f,
    0x000200f8, 0x0000001e, 0x00050041, 0x00000011, 0x00000021, 0x00000009, 0x00000020, 0x0004003d,
    0x00000006, 0x00000022, 0x00000021, 0x00060041, 0x00000019, 0x00000023, 0x00000016, 0x00000018,
    0x00000020, 0x0004003d, 0x00000006, 0x00000024, 0x00000023, 0x000500ae, 0x0000000f, 0x00000025,
    0x00000022, 0x00000024, 0x000200f9, 0x0000001f, 0x000200f8, 0x0000001f, 0x000700f5, 0x0000000f,
    0x00000026, 0x0000001c, 0x00000005, 0x00000025, 0x0000001e, 0x000300f7, 0x00000028, 0x00000000,
    0x000400fa, 0x00000026, 0x00000027, 0x00000028, 0x000200f8, 0x00000027, 0x000100fd, 0x000200f8,
    0x00000028, 0x0004003d, 0x0000002d, 0x00000030, 0x0000002f, 0x0004003d, 0x00000007, 0x00000031,
    0x00000009, 0x0004007c, 0x00000032, 0x00000033, 0x00000031, 0x0007005f, 0x00000034, 0x00000035,
    0x00000030, 0x00000033, 0x00000002, 0x00000018, 0x00050051, 0x0000002a, 0x00000036, 0x00000035,
    0x00000000, 0x0008000c, 0x0000002a, 0x00000039, 0x00000001, 0x0000002b, 0x00000036, 0x00000037,
    0x00000038, 0x0003003e, 0x0000002c, 0x00000039, 0x0004003d, 0x0000002a, 0x0000003b, 0x0000002c,
    0x00050085, 0x0000002a, 0x0000003d, 0x0000003b, 0x0000003c, 0x00050081, 0x0000002a, 0x0000003f,
    0x0000003d, 0x0000003e, 0x0006000c, 0x0000002a, 0x00000040, 0x00000001, 0x00000008, 0x0000003f,
    0x0003003e, 0x0000003a, 0x00000040, 0x0004003d, 0x00000041, 0x00000044, 0x00000043, 0x0004003d,
    0x00000007, 0x00000045, 0x00000009, 0x0004007c, 0x00000032, 0x00000046, 0x00000045, 0x0004003d,
    0x0000002a, 0x00000047, 0x0000003a, 0x00050088, 0x0000002a, 0x00000048, 0x00000047, 0x0000003c,
    0x00070050, 0x00000034, 0x00000049, 0x00000048, 0x00000037, 0x00000037, 0x00000037, 0x00040063,
    0x00000044, 0x00000046, 0x00000049, 0x000100fd, 0x00010038,
];

pub(super) const TWIN_BACK_VS: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x0000002b, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000c, 0x0000001d, 0x00030003,
    0x00000002, 0x000001cc, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00030005, 0x00000009,
    0x00007675, 0x00060005, 0x0000000c, 0x565f6c67, 0x65747265, 0x646e4978, 0x00007865, 0x00060005,
    0x0000001b, 0x505f6c67, 0x65567265, 0x78657472, 0x00000000, 0x00060006, 0x0000001b, 0x00000000,
    0x505f6c67, 0x7469736f, 0x006e6f69, 0x00070006, 0x0000001b, 0x00000001, 0x505f6c67, 0x746e696f,
    0x657a6953, 0x00000000, 0x00070006, 0x0000001b, 0x00000002, 0x435f6c67, 0x4470696c, 0x61747369,
    0x0065636e, 0x00070006, 0x0000001b, 0x00000003, 0x435f6c67, 0x446c6c75, 0x61747369, 0x0065636e,
    0x00030005, 0x0000001d, 0x00000000, 0x00040047, 0x0000000c, 0x0000000b, 0x0000002a, 0x00030047,
    0x0000001b, 0x00000002, 0x00050048, 0x0000001b, 0x00000000, 0x0000000b, 0x00000000, 0x00050048,
    0x0000001b, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x0000001b, 0x00000002, 0x0000000b,
    0x00000003, 0x00050048, 0x0000001b, 0x00000003, 0x0000000b, 0x00000004, 0x00020013, 0x00000002,
    0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007,
    0x00000006, 0x00000002, 0x00040020, 0x00000008, 0x00000007, 0x00000007, 0x00040015, 0x0000000a,
    0x00000020, 0x00000001, 0x00040020, 0x0000000b, 0x00000001, 0x0000000a, 0x0004003b, 0x0000000b,
    0x0000000c, 0x00000001, 0x0004002b, 0x0000000a, 0x0000000e, 0x00000001, 0x0004002b, 0x0000000a,
    0x00000010, 0x00000002, 0x00040017, 0x00000017, 0x00000006, 0x00000004, 0x00040015, 0x00000018,
    0x00000020, 0x00000000, 0x0004002b, 0x00000018, 0x00000019, 0x00000001, 0x0004001c, 0x0000001a,
    0x00000006, 0x00000019, 0x0006001e, 0x0000001b, 0x00000017, 0x00000006, 0x0000001a, 0x0000001a,
    0x00040020, 0x0000001c, 0x00000003, 0x0000001b, 0x0004003b, 0x0000001c, 0x0000001d, 0x00000003,
    0x0004002b, 0x0000000a, 0x0000001e, 0x00000000, 0x0004002b, 0x00000006, 0x00000020, 0x40000000,
    0x0004002b, 0x00000006, 0x00000022, 0x3f800000, 0x0004002b, 0x00000006, 0x00000025, 0x00000000,
    0x00040020, 0x00000029, 0x00000003, 0x00000017, 0x00050036, 0x00000002, 0x00000004, 0x00000000,
    0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x00000008, 0x00000009, 0x00000007, 0x0004003d,
    0x0000000a, 0x0000000d, 0x0000000c, 0x000500c4, 0x0000000a, 0x0000000f, 0x0000000d, 0x0000000e,
    0x000500c7, 0x0000000a, 0x00000011, 0x0000000f, 0x00000010, 0x0004006f, 0x00000006, 0x00000012,
    0x00000011, 0x0004003d, 0x0000000a, 0x00000013, 0x0000000c, 0x000500c7, 0x0000000a, 0x00000014,
    0x00000013, 0x00000010, 0x0004006f, 0x00000006, 0x00000015, 0x00000014, 0x00050050, 0x00000007,
    0x00000016, 0x00000012, 0x00000015, 0x0003003e, 0x00000009, 0x00000016, 0x0004003d, 0x00000007,
    0x0000001f, 0x00000009, 0x0005008e, 0x00000007, 0x00000021, 0x0000001f, 0x00000020, 0x00050050,
    0x00000007, 0x00000023, 0x00000022, 0x00000022, 0x00050083, 0x00000007, 0x00000024, 0x00000021,
    0x00000023, 0x00050051, 0x00000006, 0x00000026, 0x00000024, 0x00000000, 0x00050051, 0x00000006,
    0x00000027, 0x00000024, 0x00000001, 0x00070050, 0x00000017, 0x00000028, 0x00000026, 0x00000027,
    0x00000025, 0x00000022, 0x00050041, 0x00000029, 0x0000002a, 0x0000001d, 0x0000001e, 0x0003003e,
    0x0000002a, 0x00000028, 0x000100fd, 0x00010038,
];

pub(super) const TWIN_BACK_FS: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x00000045, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0009000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000b, 0x0000000f, 0x00000028,
    0x0000003b, 0x00030010, 0x00000004, 0x00000007, 0x00030010, 0x00000004, 0x0000000c, 0x00030003,
    0x00000002, 0x000001cc, 0x000b0004, 0x455f4c47, 0x735f5458, 0x6c706d61, 0x656c7265, 0x745f7373,
    0x75747865, 0x665f6572, 0x74636e75, 0x736e6f69, 0x00000000, 0x00040005, 0x00000004, 0x6e69616d,
    0x00000000, 0x00030005, 0x00000008, 0x00000074, 0x00040005, 0x0000000b, 0x6e697774, 0x00000000,
    0x00060005, 0x0000000f, 0x465f6c67, 0x43676172, 0x64726f6f, 0x00000000, 0x00030005, 0x0000001c,
    0x00000063, 0x00030005, 0x00000026, 0x00000050, 0x00050006, 0x00000026, 0x00000000, 0x73746962,
    0x00003432, 0x00030005, 0x00000028, 0x00000070, 0x00030005, 0x00000030, 0x00000064, 0x00060005,
    0x0000003b, 0x465f6c67, 0x44676172, 0x68747065, 0x00000000, 0x00040047, 0x0000000b, 0x00000021,
    0x00000002, 0x00040047, 0x0000000b, 0x00000022, 0x00000000, 0x00040047, 0x0000000f, 0x0000000b,
    0x0000000f, 0x00030047, 0x00000026, 0x00000002, 0x00050048, 0x00000026, 0x00000000, 0x00000023,
    0x00000000, 0x00040047, 0x0000003b, 0x0000000b, 0x00000016, 0x00020013, 0x00000002, 0x00030021,
    0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040020, 0x00000007, 0x00000007,
    0x00000006, 0x00090019, 0x00000009, 0x00000006, 0x00000001, 0x00000000, 0x00000000, 0x00000000,
    0x00000001, 0x00000000, 0x00040020, 0x0000000a, 0x00000000, 0x00000009, 0x0004003b, 0x0000000a,
    0x0000000b, 0x00000000, 0x00040017, 0x0000000d, 0x00000006, 0x00000004, 0x00040020, 0x0000000e,
    0x00000001, 0x0000000d, 0x0004003b, 0x0000000e, 0x0000000f, 0x00000001, 0x00040017, 0x00000010,
    0x00000006, 0x00000002, 0x00040015, 0x00000013, 0x00000020, 0x00000001, 0x00040017, 0x00000014,
    0x00000013, 0x00000002, 0x0004002b, 0x00000013, 0x00000016, 0x00000000, 0x00040015, 0x00000018,
    0x00000020, 0x00000000, 0x0004002b, 0x00000018, 0x00000019, 0x00000000, 0x00040020, 0x0000001b,
    0x00000007, 0x00000018, 0x0004002b, 0x00000006, 0x0000001e, 0x00000000, 0x0004002b, 0x00000006,
    0x0000001f, 0x3f800000, 0x0004002b, 0x00000006, 0x00000021, 0x477fff00, 0x0004002b, 0x00000006,
    0x00000023, 0x3f000000, 0x0003001e, 0x00000026, 0x00000018, 0x00040020, 0x00000027, 0x00000009,
    0x00000026, 0x0004003b, 0x00000027, 0x00000028, 0x00000009, 0x00040020, 0x00000029, 0x00000009,
    0x00000018, 0x00020014, 0x0000002c, 0x0004002b, 0x00000018, 0x00000032, 0x00000100, 0x0004002b,
    0x00000018, 0x00000035, 0x00000080, 0x0004002b, 0x00000018, 0x00000037, 0x00000101, 0x00040020,
    0x0000003a, 0x00000003, 0x00000006, 0x0004003b, 0x0000003a, 0x0000003b, 0x00000003, 0x0004002b,
    0x00000006, 0x0000003e, 0x33800001, 0x0004002b, 0x00000006, 0x00000043, 0x37800080, 0x00050036,
    0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x00000007,
    0x00000008, 0x00000007, 0x0004003b, 0x0000001b, 0x0000001c, 0x00000007, 0x0004003b, 0x0000001b,
    0x00000030, 0x00000007, 0x0004003d, 0x00000009, 0x0000000c, 0x0000000b, 0x0004003d, 0x0000000d,
    0x00000011, 0x0000000f, 0x0007004f, 0x00000010, 0x00000012, 0x00000011, 0x00000011, 0x00000000,
    0x00000001, 0x0004006e, 0x00000014, 0x00000015, 0x00000012, 0x0007005f, 0x0000000d, 0x00000017,
    0x0000000c, 0x00000015, 0x00000002, 0x00000016, 0x00050051, 0x00000006, 0x0000001a, 0x00000017,
    0x00000000, 0x0003003e, 0x00000008, 0x0000001a, 0x0004003d, 0x00000006, 0x0000001d, 0x00000008,
    0x0008000c, 0x00000006, 0x00000020, 0x00000001, 0x0000002b, 0x0000001d, 0x0000001e, 0x0000001f,
    0x00050085, 0x00000006, 0x00000022, 0x00000020, 0x00000021, 0x00050081, 0x00000006, 0x00000024,
    0x00000022, 0x00000023, 0x0004006d, 0x00000018, 0x00000025, 0x00000024, 0x0003003e, 0x0000001c,
    0x00000025, 0x00050041, 0x00000029, 0x0000002a, 0x00000028, 0x00000016, 0x0004003d, 0x00000018,
    0x0000002b, 0x0000002a, 0x000500ab, 0x0000002c, 0x0000002d, 0x0000002b, 0x00000019, 0x000300f7,
    0x0000002f, 0x00000000, 0x000400fa, 0x0000002d, 0x0000002e, 0x00000040, 0x000200f8, 0x0000002e,
    0x0004003d, 0x00000018, 0x00000031, 0x0000001c, 0x00050084, 0x00000018, 0x00000033, 0x00000031,
    0x00000032, 0x0004003d, 0x00000018, 0x00000034, 0x0000001c, 0x00050080, 0x00000018, 0x00000036,
    0x00000034, 0x00000035, 0x00050086, 0x00000018, 0x00000038, 0x00000036, 0x00000037, 0x00050080,
    0x00000018, 0x00000039, 0x00000033, 0x00000038, 0x0003003e, 0x00000030, 0x00000039, 0x0004003d,
    0x00000018, 0x0000003c, 0x00000030, 0x00040070, 0x00000006, 0x0000003d, 0x0000003c, 0x00050085,
    0x00000006, 0x0000003f, 0x0000003d, 0x0000003e, 0x0003003e, 0x0000003b, 0x0000003f, 0x000200f9,
    0x0000002f, 0x000200f8, 0x00000040, 0x0004003d, 0x00000018, 0x00000041, 0x0000001c, 0x00040070,
    0x00000006, 0x00000042, 0x00000041, 0x00050085, 0x00000006, 0x00000044, 0x00000042, 0x00000043,
    0x0003003e, 0x0000003b, 0x00000044, 0x000200f9, 0x0000002f, 0x000200f8, 0x0000002f, 0x000100fd,
    0x00010038,
];

/// Wave 19A: `D2D_FS` above (`depth_to_depth`).
pub(super) const D2D_FS: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x00000022, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0009000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000008, 0x0000000b, 0x0000000f,
    0x00000018, 0x00030010, 0x00000004, 0x00000007, 0x00030010, 0x00000004, 0x0000000c, 0x00030003,
    0x00000002, 0x000001cc, 0x000b0004, 0x455f4c47, 0x735f5458, 0x6c706d61, 0x656c7265, 0x745f7373,
    0x75747865, 0x665f6572, 0x74636e75, 0x736e6f69, 0x00000000, 0x00040005, 0x00000004, 0x6e69616d,
    0x00000000, 0x00060005, 0x00000008, 0x465f6c67, 0x44676172, 0x68747065, 0x00000000, 0x00050005,
    0x0000000b, 0x5f637273, 0x74706564, 0x00000068, 0x00060005, 0x0000000f, 0x465f6c67, 0x43676172,
    0x64726f6f, 0x00000000, 0x00030005, 0x00000016, 0x00000050, 0x00050006, 0x00000016, 0x00000000,
    0x746c6564, 0x00000061, 0x00030005, 0x00000018, 0x00000070, 0x00040047, 0x00000008, 0x0000000b,
    0x00000016, 0x00040047, 0x0000000b, 0x00000021, 0x00000002, 0x00040047, 0x0000000b, 0x00000022,
    0x00000000, 0x00040047, 0x0000000f, 0x0000000b, 0x0000000f, 0x00030047, 0x00000016, 0x00000002,
    0x00050048, 0x00000016, 0x00000000, 0x00000023, 0x00000000, 0x00020013, 0x00000002, 0x00030021,
    0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040020, 0x00000007, 0x00000003,
    0x00000006, 0x0004003b, 0x00000007, 0x00000008, 0x00000003, 0x00090019, 0x00000009, 0x00000006,
    0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x00040020, 0x0000000a,
    0x00000000, 0x00000009, 0x0004003b, 0x0000000a, 0x0000000b, 0x00000000, 0x00040017, 0x0000000d,
    0x00000006, 0x00000004, 0x00040020, 0x0000000e, 0x00000001, 0x0000000d, 0x0004003b, 0x0000000e,
    0x0000000f, 0x00000001, 0x00040017, 0x00000010, 0x00000006, 0x00000002, 0x00040015, 0x00000013,
    0x00000020, 0x00000001, 0x00040017, 0x00000014, 0x00000013, 0x00000002, 0x0003001e, 0x00000016,
    0x00000014, 0x00040020, 0x00000017, 0x00000009, 0x00000016, 0x0004003b, 0x00000017, 0x00000018,
    0x00000009, 0x0004002b, 0x00000013, 0x00000019, 0x00000000, 0x00040020, 0x0000001a, 0x00000009,
    0x00000014, 0x00040015, 0x0000001f, 0x00000020, 0x00000000, 0x0004002b, 0x0000001f, 0x00000020,
    0x00000000, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x0004003d, 0x00000009, 0x0000000c, 0x0000000b, 0x0004003d, 0x0000000d, 0x00000011, 0x0000000f,
    0x0007004f, 0x00000010, 0x00000012, 0x00000011, 0x00000011, 0x00000000, 0x00000001, 0x0004006e,
    0x00000014, 0x00000015, 0x00000012, 0x00050041, 0x0000001a, 0x0000001b, 0x00000018, 0x00000019,
    0x0004003d, 0x00000014, 0x0000001c, 0x0000001b, 0x00050080, 0x00000014, 0x0000001d, 0x00000015,
    0x0000001c, 0x0007005f, 0x0000000d, 0x0000001e, 0x0000000c, 0x0000001d, 0x00000002, 0x00000019,
    0x00050051, 0x00000006, 0x00000021, 0x0000001e, 0x00000000, 0x0003003e, 0x00000008, 0x00000021,
    0x000100fd, 0x00010038,
];
