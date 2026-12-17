//! The interface plane of a two-plane `PresentX` (`VICTORY_VK_PRESENT_PLANES`,
//! on; `=0` off): laid over the flip's picture in the swapchain image.
//!
//! On the console a present lists up to two display planes
//! (`D3D12XBOX_PRESENT_PLANES_MAX`), and the display hardware blends them:
//! plane 0 (the scene) behind, plane 1 (the interface: menus, the account
//! picker, loading screens, the HUD) in front. The GDK's overlay notes say
//! the planes' colour is **premultiplied alpha**, and a plane left out is
//! black with alpha 0. The host showed plane 0 alone, so a title that draws
//! its interface into plane 1 (the Series S profile) showed a black screen
//! wherever only the interface was drawn.
//!
//! Here the flip (`present::record_flip`) blits plane 0 as always, then one
//! full-screen triangle samples plane 1 (bilinear, its source rectangle) into
//! the swapchain image over its destination rectangle, blended `ONE,
//! ONE_MINUS_SRC_ALPHA` (premultiplied "over"); the image's alpha is kept.
//! The image descriptor is pushed (`VK_KHR_push_descriptor`); the two views
//! are the flip's own, destroyed once it has passed ([`ViewsHold`]). A
//! one-plane present records nothing new.
//!
//! Sources (glslang 16.6 on t3, `~/vb/vktools/native/bin/glslang -V
//! --target-env vulkan1.3`):
//!
//! ```glsl
//! // PLANE_VS (vertex)
//! #version 460
//! layout(location = 0) out vec2 uv;
//! void main() {
//!     vec2 t = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
//!     uv = t;
//!     gl_Position = vec4(t * 2.0 - 1.0, 0.0, 1.0);
//! }
//! // PLANE_FS (fragment)
//! #version 460
//! layout(location = 0) in vec2 uv;
//! layout(location = 0) out vec4 color;
//! layout(set = 0, binding = 0) uniform sampler2D ui;
//! layout(push_constant) uniform P { vec2 offset; vec2 scale; uint flags; } p;
//! vec3 encode_srgb(vec3 c) {
//!     return mix(1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, c * 12.92, lessThanEqual(c, vec3(0.0031308)));
//! }
//! vec3 decode_srgb(vec3 c) {
//!     return mix(pow((c + 0.055) / 1.055, vec3(2.4)), c / 12.92, lessThanEqual(c, vec3(0.04045)));
//! }
//! void main() {
//!     vec4 c = clamp(texture(ui, p.offset + uv * p.scale), 0.0, 1.0);
//!     if ((p.flags & 1u) != 0u) { c.rgb = encode_srgb(c.rgb); }
//!     if ((p.flags & 2u) != 0u) { c.rgb = decode_srgb(c.rgb); }
//!     color = c;
//! }
//! ```

use std::sync::Arc;

use ash::vk;

use crate::device::Device;
use crate::error::{Error, Result};
use crate::shader::pipeline::WithRobustness;

/// `VICTORY_VK_PRESENT_PLANES`: a present's interface plane is laid over the
/// picture (on; `=0` off: plane 0 alone, as before). Read once.
pub fn planes_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VICTORY_VK_PRESENT_PLANES").is_ok_and(|v| v.trim() == "0"))
}

/// Lay-overs prepared for flips so far ([`Composite::prepare`]).
static LAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Lay-overs prepared for flips so far (an interface plane laid over the
/// picture).
pub fn laid() -> u64 {
    LAID.load(std::sync::atomic::Ordering::Relaxed)
}

/// The interface plane of a flip: plane 1's first resource (an image in
/// `GENERAL`, its first mip and layer), where it is read from and where it
/// goes, and what keeps it alive until the flip has run.
pub struct FlipPlane {
    pub image: vk::Image,
    pub extent: vk::Extent2D,
    pub format: vk::Format,
    /// The source rectangle in texels, `[left, top, right, bottom]`
    /// (`pSrcViewRects[0]`); `None`: the whole image.
    pub src: Option<[i32; 4]>,
    /// The destination, `[left, top, right, bottom]` in 0..=1 of the
    /// picture (`pDestPlacementBase`); `None`: all of it.
    pub dest: Option<[f32; 4]>,
    /// The image was made with `SAMPLED` usage (else it is not laid over).
    pub sampled: bool,
    pub keep: Option<Box<dyn std::any::Any + Send + Sync>>,
}

/// The fragment program's push constants: the source window in 0..=1 of
/// the plane (`offset + uv * scale`), and [`FLAG_ENCODE`] / [`FLAG_DECODE`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Push {
    pub offset: [f32; 2],
    pub scale: [f32; 2],
    pub flags: u32,
}

/// The plane's view decodes sRGB: encode it back (the display reads the
/// bytes as they are).
pub const FLAG_ENCODE: u32 = 1;
/// The target encodes sRGB: decode first, so it stores what was sampled.
pub const FLAG_DECODE: u32 = 2;
/// Bytes of [`Push`].
const PUSH_BYTES: u32 = 20;

impl Push {
    fn bytes(&self) -> [u8; PUSH_BYTES as usize] {
        let mut b = [0u8; PUSH_BYTES as usize];
        let words = [
            self.offset[0].to_bits(),
            self.offset[1].to_bits(),
            self.scale[0].to_bits(),
            self.scale[1].to_bits(),
            self.flags,
        ];
        for (c, w) in b.chunks_exact_mut(4).zip(words) {
            c.copy_from_slice(&w.to_le_bytes());
        }
        b
    }
}

/// One flip's lay-over, as `record_flip` records it (between the blit and
/// the stats overlay). The views are the flip's ([`ViewsHold`]).
#[derive(Clone, Copy, Debug)]
pub struct CompositeDraw {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub push_set: vk::PFN_vkCmdPushDescriptorSetKHR,
    /// Plane 1, sampled in `GENERAL`.
    pub src_view: vk::ImageView,
    /// The swapchain image as a colour attachment.
    pub dst_view: vk::ImageView,
    pub viewport: vk::Viewport,
    /// The destination rectangle in pixels (the scissor and render area).
    pub area: vk::Rect2D,
    pub push: Push,
}

/// The flip's two views, destroyed when it has passed (the flip's holds
/// keep them ahead of the plane's image).
pub struct ViewsHold {
    dev: Arc<Device>,
    views: [vk::ImageView; 2],
}

impl Drop for ViewsHold {
    fn drop(&mut self) {
        for v in self.views {
            // SAFETY: ours; dropped once the flip that used them has passed
            // (or was never queued).
            unsafe { self.dev.device.destroy_image_view(v, None) };
        }
    }
}

/// Whether `format` is an sRGB format (its views decode / encode).
fn srgb(format: vk::Format) -> bool {
    use vk::Format as F;
    matches!(
        format,
        F::R8G8B8A8_SRGB | F::B8G8R8A8_SRGB | F::A8B8G8R8_SRGB_PACK32 | F::R8G8B8_SRGB
    )
}

/// Where plane 1 goes in an image of `image` whose picture fills `picture`
/// (`[x0, y0, x1, y1]`, the blit's rectangle): its destination `dest`
/// (0..=1 of the picture; `None`: all of it) as a viewport, and the pixels
/// it covers inside the image as the scissor. `None` when nothing is left
/// (an empty or inverted rectangle, or one wholly outside).
pub fn place(
    picture: [i32; 4],
    dest: Option<[f32; 4]>,
    image: vk::Extent2D,
) -> Option<(vk::Viewport, vk::Rect2D)> {
    let [l, t, r, b] = dest.unwrap_or([0.0, 0.0, 1.0, 1.0]);
    if !(l.is_finite() && t.is_finite() && r.is_finite() && b.is_finite()) || r <= l || b <= t {
        return None;
    }
    let (pw, ph) = (
        (picture[2] - picture[0]) as f32,
        (picture[3] - picture[1]) as f32,
    );
    let x0 = picture[0] as f32 + l * pw;
    let y0 = picture[1] as f32 + t * ph;
    let x1 = picture[0] as f32 + r * pw;
    let y1 = picture[1] as f32 + b * ph;
    let viewport = vk::Viewport {
        x: x0,
        y: y0,
        width: x1 - x0,
        height: y1 - y0,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let clip = |v: f32, max: u32| (v.round().max(0.0) as u32).min(max);
    let (sx0, sy0) = (clip(x0, image.width), clip(y0, image.height));
    let (sx1, sy1) = (clip(x1, image.width), clip(y1, image.height));
    if sx1 <= sx0 || sy1 <= sy0 {
        return None;
    }
    let area = vk::Rect2D {
        offset: vk::Offset2D {
            x: sx0 as i32,
            y: sy0 as i32,
        },
        extent: vk::Extent2D {
            width: sx1 - sx0,
            height: sy1 - sy0,
        },
    };
    Some((viewport, area))
}

/// The source window of plane 1 in 0..=1 of its image, `(offset, scale)`,
/// for its texel rectangle `src` (`None`, or one not inside the image: the
/// whole image).
pub fn window(src: Option<[i32; 4]>, extent: vk::Extent2D) -> ([f32; 2], [f32; 2]) {
    let (w, h) = (extent.width.max(1) as f32, extent.height.max(1) as f32);
    match src {
        Some([l, t, r, b])
            if l >= 0
                && t >= 0
                && r > l
                && b > t
                && r as u32 <= extent.width
                && b as u32 <= extent.height =>
        {
            (
                [l as f32 / w, t as f32 / h],
                [(r - l) as f32 / w, (b - t) as f32 / h],
            )
        }
        _ => ([0.0, 0.0], [1.0, 1.0]),
    }
}

/// The programs, the layouts and the sampler; one pipeline per target
/// format. Kept with the flip (dropped only once the device idled, as the
/// magenta watch).
pub struct Composite {
    dev: Arc<Device>,
    push_set: vk::PFN_vkCmdPushDescriptorSetKHR,
    sampler: vk::Sampler,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    vs: vk::ShaderModule,
    fs: vk::ShaderModule,
    pipelines: Vec<(vk::Format, vk::Pipeline)>,
    /// Per plane format: whether its optimal tiling samples with a linear
    /// filter.
    formats: std::collections::HashMap<i32, bool>,
}

impl Drop for Composite {
    fn drop(&mut self) {
        let d = &self.dev.device;
        // SAFETY: ours; dropped only once nothing recorded with them is in
        // flight (the flip goes after an idle).
        unsafe {
            for &(_, p) in &self.pipelines {
                d.destroy_pipeline(p, None);
            }
            d.destroy_shader_module(self.vs, None);
            d.destroy_shader_module(self.fs, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            d.destroy_sampler(self.sampler, None);
        }
    }
}

impl Composite {
    /// The sampler, the layouts and the modules (the pipelines are made at
    /// their first use). Needs `VK_KHR_push_descriptor`.
    pub fn new(dev: &Arc<Device>) -> Result<Composite> {
        let push = dev
            .push_desc
            .as_ref()
            .ok_or(Error::Unsupported("VK_KHR_push_descriptor"))?;
        let push_set = push.fp().cmd_push_descriptor_set_khr;
        let d = &dev.device;
        let sci = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .max_lod(0.0);
        // SAFETY: valid create infos; each object made here is destroyed by
        // `Drop` (or below, when a later one fails).
        let sampler =
            unsafe { d.create_sampler(&sci, None) }.map_err(|r| Error::vk("vkCreateSampler", r))?;
        let mut c = Composite {
            dev: dev.clone(),
            push_set,
            sampler,
            set_layout: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            vs: vk::ShaderModule::null(),
            fs: vk::ShaderModule::null(),
            pipelines: Vec::new(),
            formats: std::collections::HashMap::new(),
        };
        let samplers = [sampler];
        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .immutable_samplers(&samplers)];
        // SAFETY: as above (`c` destroys what is made if a later step fails).
        unsafe {
            c.set_layout = d
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default()
                        .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
                        .bindings(&bindings),
                    None,
                )
                .map_err(|r| Error::vk("vkCreateDescriptorSetLayout", r))?;
            let sets = [c.set_layout];
            let ranges = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                .size(PUSH_BYTES)];
            c.layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&sets)
                        .push_constant_ranges(&ranges),
                    None,
                )
                .map_err(|r| Error::vk("vkCreatePipelineLayout", r))?;
            c.vs = d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(PLANE_VS), None)
                .map_err(|r| Error::vk("vkCreateShaderModule", r))?;
            c.fs = d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(PLANE_FS), None)
                .map_err(|r| Error::vk("vkCreateShaderModule", r))?;
        }
        Ok(c)
    }

    /// The pipeline drawing into a target of `format` (made at its first
    /// use).
    fn pipeline_for(&mut self, format: vk::Format) -> Option<vk::Pipeline> {
        if let Some(&(_, p)) = self.pipelines.iter().find(|(f, _)| *f == format) {
            return Some(p);
        }
        let d = &self.dev.device;
        let mut rob_vs = crate::shader::pipeline::robustness(false);
        let mut rob_fs = crate::shader::pipeline::robustness(false);
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(self.vs)
                .name(c"main")
                .with_robustness(&mut rob_vs),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(self.fs)
                .name(c"main")
                .with_robustness(&mut rob_fs),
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
        // Premultiplied "over": colour = plane + picture * (1 - plane.a);
        // the image's alpha is left as the blit wrote it.
        let blend = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ZERO)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(
                vk::ColorComponentFlags::R
                    | vk::ColorComponentFlags::G
                    | vk::ColorComponentFlags::B,
            )];
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend);
        let dynamic = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
        let formats = [format];
        let mut rendering =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
        let ci = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .color_blend_state(&cb)
            .dynamic_state(&dy)
            .layout(self.layout)
            .push_next(&mut rendering)];
        // SAFETY: valid create info; the modules and layout are ours.
        match unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &ci, None) } {
            Ok(p) => {
                self.pipelines.push((format, p[0]));
                Some(p[0])
            }
            Err((_, r)) => {
                tracing::warn!(?r, ?format, "vk: no interface-plane pipeline");
                None
            }
        }
    }

    /// One flip's lay-over of `plane` into `dst` (a `format` image of
    /// `extent`, the picture blitted into `picture`), and the views the flip
    /// must hold until it has passed. `None` (plane 0 is shown alone) when
    /// the plane cannot be sampled with a linear filter, its rectangle is
    /// empty, or a view or the pipeline could not be made.
    pub fn prepare(
        &mut self,
        plane: &FlipPlane,
        dst: vk::Image,
        format: vk::Format,
        extent: vk::Extent2D,
        picture: [i32; 4],
    ) -> Option<(CompositeDraw, ViewsHold)> {
        if !plane.sampled || plane.extent.width == 0 || plane.extent.height == 0 {
            return None;
        }
        let dev = &self.dev;
        let filters = *self
            .formats
            .entry(plane.format.as_raw())
            .or_insert_with(|| {
                // SAFETY: a plain query of the physical device.
                let p = unsafe {
                    dev.instance
                        .get_physical_device_format_properties(dev.pdev, plane.format)
                };
                p.optimal_tiling_features.contains(
                    vk::FormatFeatureFlags::SAMPLED_IMAGE
                        | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR,
                )
            });
        if !filters {
            return None;
        }
        let (viewport, area) = place(picture, plane.dest, extent)?;
        let pipeline = self.pipeline_for(format)?;
        let dev = &self.dev;
        let view = |image: vk::Image, format: vk::Format, usage: vk::ImageUsageFlags| {
            let mut usage = vk::ImageViewUsageCreateInfo::default().usage(usage);
            let ci = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .level_count(1)
                        .layer_count(1),
                )
                .push_next(&mut usage);
            // SAFETY: valid create info; the caller's flip keeps the image.
            unsafe { dev.device.create_image_view(&ci, None) }.ok()
        };
        let src_view = view(plane.image, plane.format, vk::ImageUsageFlags::SAMPLED)?;
        let Some(dst_view) = view(dst, format, vk::ImageUsageFlags::COLOR_ATTACHMENT) else {
            // SAFETY: just made; nothing uses it.
            unsafe { dev.device.destroy_image_view(src_view, None) };
            return None;
        };
        let (offset, scale) = window(plane.src, plane.extent);
        LAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let flags = if srgb(plane.format) { FLAG_ENCODE } else { 0 }
            | if srgb(format) { FLAG_DECODE } else { 0 };
        Some((
            CompositeDraw {
                pipeline,
                layout: self.layout,
                push_set: self.push_set,
                src_view,
                dst_view,
                viewport,
                area,
                push: Push {
                    offset,
                    scale,
                    flags,
                },
            },
            ViewsHold {
                dev: dev.clone(),
                views: [src_view, dst_view],
            },
        ))
    }
}

/// Records `c` into `cb`: the draw alone. The caller has the target in
/// `COLOR_ATTACHMENT_OPTIMAL` with the blit's writes made visible to the
/// colour stage, and the plane's earlier writes visible to the fragment
/// stage's sampled reads.
pub fn record(d: &ash::Device, cb: vk::CommandBuffer, c: &CompositeDraw) {
    let att = [vk::RenderingAttachmentInfo::default()
        .image_view(c.dst_view)
        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
        .load_op(vk::AttachmentLoadOp::LOAD)
        .store_op(vk::AttachmentStoreOp::STORE)];
    let info = vk::RenderingInfo::default()
        .render_area(c.area)
        .layer_count(1)
        .color_attachments(&att);
    let image = [vk::DescriptorImageInfo::default()
        .image_view(c.src_view)
        .image_layout(vk::ImageLayout::GENERAL)];
    let write = [vk::WriteDescriptorSet::default()
        .dst_binding(0)
        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
        .image_info(&image)];
    let push = c.push.bytes();
    // SAFETY: `cb` is recording outside a render pass; the pipeline, layout
    // and views live until the flip has passed (`ViewsHold`, the
    // `Composite` dropped only after an idle); the arrays outlive the calls.
    unsafe {
        d.cmd_begin_rendering(cb, &info);
        d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, c.pipeline);
        (c.push_set)(
            cb,
            vk::PipelineBindPoint::GRAPHICS,
            c.layout,
            0,
            write.len() as u32,
            write.as_ptr(),
        );
        d.cmd_push_constants(cb, c.layout, vk::ShaderStageFlags::FRAGMENT, 0, &push);
        d.cmd_set_viewport(cb, 0, &[c.viewport]);
        d.cmd_set_scissor(cb, 0, &[c.area]);
        d.cmd_draw(cb, 3, 1, 0, 0);
        d.cmd_end_rendering(cb);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ext(width: u32, height: u32) -> vk::Extent2D {
        vk::Extent2D { width, height }
    }

    #[test]
    fn vk_cpu_plane_push_is_20_bytes_in_the_programs_order() {
        let p = Push {
            offset: [0.25, 0.5],
            scale: [0.75, 1.0],
            flags: FLAG_ENCODE | FLAG_DECODE,
        };
        let b = p.bytes();
        assert_eq!(b.len(), 20);
        assert_eq!(&b[0..4], &0.25f32.to_le_bytes());
        assert_eq!(&b[4..8], &0.5f32.to_le_bytes());
        assert_eq!(&b[8..12], &0.75f32.to_le_bytes());
        assert_eq!(&b[12..16], &1.0f32.to_le_bytes());
        assert_eq!(&b[16..20], &3u32.to_le_bytes());
        assert_eq!(PLANE_VS[0], 0x0723_0203);
        assert_eq!(PLANE_FS[0], 0x0723_0203);
    }

    /// The plane fills the picture's rectangle by default, a part of it as
    /// its destination says, and nothing for an empty or outside one.
    #[test]
    fn vk_cpu_plane_placement() {
        let image = ext(1920, 1080);
        let (vp, area) = place([0, 0, 1920, 1080], None, image).unwrap();
        assert_eq!(
            (vp.x, vp.y, vp.width, vp.height),
            (0.0, 0.0, 1920.0, 1080.0)
        );
        assert_eq!(area.offset, vk::Offset2D { x: 0, y: 0 });
        assert_eq!(area.extent, image);
        // Inside bars (`fit_rect`): the picture's rectangle.
        let (vp, area) = place([0, 140, 1920, 940], None, image).unwrap();
        assert_eq!((vp.y, vp.height), (140.0, 800.0));
        assert_eq!(area.offset.y, 140);
        assert_eq!(area.extent, ext(1920, 800));
        // The right half.
        let (vp, area) = place([0, 0, 1920, 1080], Some([0.5, 0.0, 1.0, 1.0]), image).unwrap();
        assert_eq!((vp.x, vp.width), (960.0, 960.0));
        assert_eq!(area.offset.x, 960);
        assert_eq!(area.extent, ext(960, 1080));
        // Past the image: clipped.
        let (_, area) = place([0, 0, 1920, 1080], Some([0.5, 0.5, 1.5, 1.5]), image).unwrap();
        assert_eq!(area.extent, ext(960, 540));
        assert!(place([0, 0, 1920, 1080], Some([0.5, 0.0, 0.5, 1.0]), image).is_none());
        assert!(place([0, 0, 1920, 1080], Some([1.0, 0.0, 2.0, 1.0]), image).is_none());
        assert!(place([0, 0, 1920, 1080], Some([f32::NAN, 0.0, 1.0, 1.0]), image).is_none());
    }

    #[test]
    fn vk_cpu_plane_source_window() {
        let e = ext(1920, 1080);
        assert_eq!(window(None, e), ([0.0, 0.0], [1.0, 1.0]));
        assert_eq!(
            window(Some([0, 0, 1920, 1080]), e),
            ([0.0, 0.0], [1.0, 1.0])
        );
        assert_eq!(
            window(Some([960, 0, 1920, 540]), e),
            ([0.5, 0.0], [0.5, 0.5])
        );
        // Not inside the image, or empty: the whole image.
        assert_eq!(
            window(Some([0, 0, 3840, 2160]), e),
            ([0.0, 0.0], [1.0, 1.0])
        );
        assert_eq!(window(Some([10, 0, 10, 1080]), e), ([0.0, 0.0], [1.0, 1.0]));
        assert_eq!(window(Some([-1, 0, 10, 1080]), e), ([0.0, 0.0], [1.0, 1.0]));
    }

    /// A 4x4 scene (opaque red-ish) and a 4x4 interface plane (left half
    /// premultiplied at alpha 128, right half clear) flipped by
    /// `record_flip` into an 8x8 B8G8R8A8 image as a swapchain image: the
    /// left half is the plane over the scene (`plane + scene * (1 - a)`),
    /// the right half the scene alone, the alpha the scene's. VVL-clean
    /// (sync validation with `VICTORY_VK_VVL_SYNC=1`).
    #[test]
    fn vk_gpu_plane_is_laid_over_the_scene_premultiplied() {
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        k.validate_spirv_module(PLANE_VS).unwrap();
        k.validate_spirv_module(PLANE_FS).unwrap();
        let dev = Arc::new(
            Device::new(crate::device::Options {
                heap: false,
                ..Default::default()
            })
            .unwrap(),
        );
        if !dev.enabled.iter().any(|e| e == "VK_KHR_swapchain") {
            eprintln!("SKIPPED: no VK_KHR_swapchain (the flip ends in PRESENT_SRC)");
            return;
        }
        let d = &dev.device;
        let mut made: Vec<(vk::Image, vk::DeviceMemory)> = Vec::new();
        let mut image = |w: u32, h: u32, format: vk::Format, usage: vk::ImageUsageFlags| {
            let ici = vk::ImageCreateInfo::default()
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
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(usage);
            // SAFETY: valid create info; memory bound below; freed at the end.
            let image = unsafe { d.create_image(&ici, None) }.unwrap();
            // SAFETY: our image.
            let req = unsafe { d.get_image_memory_requirements(image) };
            let ty = dev
                .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .unwrap();
            // SAFETY: valid allocate info; fresh image and memory.
            let mem = unsafe {
                let mem = d
                    .allocate_memory(
                        &vk::MemoryAllocateInfo::default()
                            .allocation_size(req.size)
                            .memory_type_index(ty),
                        None,
                    )
                    .unwrap();
                d.bind_image_memory(image, mem, 0).unwrap();
                mem
            };
            made.push((image, mem));
            image
        };
        use vk::ImageUsageFlags as U;
        let rgba = vk::Format::R8G8B8A8_UNORM;
        let bgra = vk::Format::B8G8R8A8_UNORM;
        let scene = image(4, 4, rgba, U::TRANSFER_SRC | U::TRANSFER_DST);
        let ui = image(4, 4, rgba, U::SAMPLED | U::TRANSFER_DST);
        let dst = image(
            8,
            8,
            bgra,
            U::TRANSFER_DST | U::COLOR_ATTACHMENT | U::TRANSFER_SRC,
        );
        const SCENE: [u8; 4] = [200, 40, 40, 255];
        const UI: [u8; 4] = [0, 64, 128, 128];
        let up = dev
            .buffer(
                128,
                vk::BufferUsageFlags::TRANSFER_SRC,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .unwrap();
        let down = dev
            .buffer(
                8 * 8 * 4,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .unwrap();
        let texels: Vec<u8> = (0..16)
            .flat_map(|_| SCENE)
            .chain((0..16u32).flat_map(|i| if i % 4 < 2 { UI } else { [0; 4] }))
            .collect();
        // SAFETY: mapped, 128 bytes long.
        unsafe { std::ptr::copy_nonoverlapping(texels.as_ptr(), up.mapped, texels.len()) };
        let mut c = Composite::new(&dev).unwrap();
        let plane = FlipPlane {
            image: ui,
            extent: ext(4, 4),
            format: rgba,
            src: None,
            dest: None,
            sampled: true,
            keep: None,
        };
        let (draw, views) = c
            .prepare(&plane, dst, bgra, ext(8, 8), [0, 0, 8, 8])
            .unwrap();
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let layers = vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .layer_count(1);
        let op = crate::device::present::PresentOp {
            src: scene,
            src_extent: ext(4, 4),
            dst,
            dst_extent: ext(8, 8),
            filter: vk::Filter::NEAREST,
            fit: None,
            swapchain: vk::SwapchainKHR::null(),
            index: 0,
            acquired: vk::Semaphore::null(),
            done: vk::Semaphore::null(),
            ui: Some(draw),
            overlay: None,
            watch: None,
            value: 0,
        };
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        // The title's two images written by copies and left in GENERAL, then
        // the flip as the submitter records it.
        dev.once(|cb| {
            let to_general = [scene, ui].map(|image| {
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(S::NONE)
                    .dst_stage_mask(S::COPY)
                    .dst_access_mask(A::TRANSFER_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .image(image)
                    .subresource_range(range)
            });
            let region = |offset: u64| {
                [vk::BufferImageCopy::default()
                    .buffer_offset(offset)
                    .image_subresource(layers)
                    .image_extent(vk::Extent3D {
                        width: 4,
                        height: 4,
                        depth: 1,
                    })]
            };
            // SAFETY: recording; our images and buffer, alive.
            unsafe {
                d.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_general),
                );
                d.cmd_copy_buffer_to_image(
                    cb,
                    up.buffer,
                    scene,
                    vk::ImageLayout::GENERAL,
                    &region(0),
                );
                d.cmd_copy_buffer_to_image(
                    cb,
                    up.buffer,
                    ui,
                    vk::ImageLayout::GENERAL,
                    &region(64),
                );
            }
            crate::device::present::record_flip(d, cb, &op);
        })
        .unwrap();
        // Read back (the flip's submission has finished: the fence).
        dev.once(|cb| {
            let to_src = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(S::ALL_COMMANDS)
                .src_access_mask(A::NONE)
                .dst_stage_mask(S::COPY)
                .dst_access_mask(A::TRANSFER_READ)
                .old_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .image(dst)
                .subresource_range(range)];
            let region = [vk::BufferImageCopy::default()
                .image_subresource(layers)
                .image_extent(vk::Extent3D {
                    width: 8,
                    height: 8,
                    depth: 1,
                })];
            let to_host = [vk::BufferMemoryBarrier2::default()
                .src_stage_mask(S::COPY)
                .src_access_mask(A::TRANSFER_WRITE)
                .dst_stage_mask(S::HOST)
                .dst_access_mask(A::HOST_READ)
                .buffer(down.buffer)
                .size(vk::WHOLE_SIZE)];
            // SAFETY: recording; ours.
            unsafe {
                d.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_src),
                );
                d.cmd_copy_image_to_buffer(
                    cb,
                    dst,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    down.buffer,
                    &region,
                );
                d.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().buffer_memory_barriers(&to_host),
                );
            }
        })
        .unwrap();
        let mut px = vec![0u8; 8 * 8 * 4];
        // SAFETY: mapped, 256 bytes, written by the finished copy.
        unsafe { std::ptr::copy_nonoverlapping(down.mapped, px.as_mut_ptr(), px.len()) };
        // B8G8R8A8: [b, g, r, a]. Columns 0..=2 sample the plane's left half
        // only, 5..=7 its right half only (bilinear at a 2x upscale).
        let over = |p: u8, s: u8| f32::from(p) + f32::from(s) * (1.0 - 128.0 / 255.0);
        let want_left = [
            over(UI[2], SCENE[2]),
            over(UI[1], SCENE[1]),
            over(UI[0], SCENE[0]),
        ];
        for y in 0..8 {
            for x in (0..3).chain(5..8) {
                let at = (y * 8 + x) * 4;
                let got = &px[at..at + 4];
                if x < 3 {
                    for (ch, want) in want_left.iter().enumerate() {
                        let diff = (f32::from(got[ch]) - want).abs();
                        assert!(
                            diff <= 1.5,
                            "({x},{y}) channel {ch}: {got:?} want {want_left:?}"
                        );
                    }
                } else {
                    assert_eq!(&got[..3], &[SCENE[2], SCENE[1], SCENE[0]], "({x},{y})");
                }
                assert_eq!(got[3], 255, "({x},{y}): the scene's alpha is kept");
            }
        }
        k.vvl_check().unwrap();
        drop(views);
        drop(c);
        dev.free(&up);
        dev.free(&down);
        for (image, mem) in made {
            // SAFETY: idle (both one-shot submits were waited for); ours.
            unsafe {
                d.destroy_image(image, None);
                d.free_memory(mem, None);
            }
        }
    }
}

#[rustfmt::skip]
const PLANE_VS: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x0000002e, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0008000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000c, 0x00000018, 0x00000020,
    0x00030003, 0x00000002, 0x000001cc, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00030005,
    0x00000009, 0x00000074, 0x00060005, 0x0000000c, 0x565f6c67, 0x65747265, 0x646e4978, 0x00007865,
    0x00030005, 0x00000018, 0x00007675, 0x00060005, 0x0000001e, 0x505f6c67, 0x65567265, 0x78657472,
    0x00000000, 0x00060006, 0x0000001e, 0x00000000, 0x505f6c67, 0x7469736f, 0x006e6f69, 0x00070006,
    0x0000001e, 0x00000001, 0x505f6c67, 0x746e696f, 0x657a6953, 0x00000000, 0x00070006, 0x0000001e,
    0x00000002, 0x435f6c67, 0x4470696c, 0x61747369, 0x0065636e, 0x00070006, 0x0000001e, 0x00000003,
    0x435f6c67, 0x446c6c75, 0x61747369, 0x0065636e, 0x00030005, 0x00000020, 0x00000000, 0x00040047,
    0x0000000c, 0x0000000b, 0x0000002a, 0x00040047, 0x00000018, 0x0000001e, 0x00000000, 0x00030047,
    0x0000001e, 0x00000002, 0x00050048, 0x0000001e, 0x00000000, 0x0000000b, 0x00000000, 0x00050048,
    0x0000001e, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x0000001e, 0x00000002, 0x0000000b,
    0x00000003, 0x00050048, 0x0000001e, 0x00000003, 0x0000000b, 0x00000004, 0x00020013, 0x00000002,
    0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007,
    0x00000006, 0x00000002, 0x00040020, 0x00000008, 0x00000007, 0x00000007, 0x00040015, 0x0000000a,
    0x00000020, 0x00000001, 0x00040020, 0x0000000b, 0x00000001, 0x0000000a, 0x0004003b, 0x0000000b,
    0x0000000c, 0x00000001, 0x0004002b, 0x0000000a, 0x0000000e, 0x00000001, 0x0004002b, 0x0000000a,
    0x00000010, 0x00000002, 0x00040020, 0x00000017, 0x00000003, 0x00000007, 0x0004003b, 0x00000017,
    0x00000018, 0x00000003, 0x00040017, 0x0000001a, 0x00000006, 0x00000004, 0x00040015, 0x0000001b,
    0x00000020, 0x00000000, 0x0004002b, 0x0000001b, 0x0000001c, 0x00000001, 0x0004001c, 0x0000001d,
    0x00000006, 0x0000001c, 0x0006001e, 0x0000001e, 0x0000001a, 0x00000006, 0x0000001d, 0x0000001d,
    0x00040020, 0x0000001f, 0x00000003, 0x0000001e, 0x0004003b, 0x0000001f, 0x00000020, 0x00000003,
    0x0004002b, 0x0000000a, 0x00000021, 0x00000000, 0x0004002b, 0x00000006, 0x00000023, 0x40000000,
    0x0004002b, 0x00000006, 0x00000025, 0x3f800000, 0x0004002b, 0x00000006, 0x00000028, 0x00000000,
    0x00040020, 0x0000002c, 0x00000003, 0x0000001a, 0x00050036, 0x00000002, 0x00000004, 0x00000000,
    0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x00000008, 0x00000009, 0x00000007, 0x0004003d,
    0x0000000a, 0x0000000d, 0x0000000c, 0x000500c4, 0x0000000a, 0x0000000f, 0x0000000d, 0x0000000e,
    0x000500c7, 0x0000000a, 0x00000011, 0x0000000f, 0x00000010, 0x0004006f, 0x00000006, 0x00000012,
    0x00000011, 0x0004003d, 0x0000000a, 0x00000013, 0x0000000c, 0x000500c7, 0x0000000a, 0x00000014,
    0x00000013, 0x00000010, 0x0004006f, 0x00000006, 0x00000015, 0x00000014, 0x00050050, 0x00000007,
    0x00000016, 0x00000012, 0x00000015, 0x0003003e, 0x00000009, 0x00000016, 0x0004003d, 0x00000007,
    0x00000019, 0x00000009, 0x0003003e, 0x00000018, 0x00000019, 0x0004003d, 0x00000007, 0x00000022,
    0x00000009, 0x0005008e, 0x00000007, 0x00000024, 0x00000022, 0x00000023, 0x00050050, 0x00000007,
    0x00000026, 0x00000025, 0x00000025, 0x00050083, 0x00000007, 0x00000027, 0x00000024, 0x00000026,
    0x00050051, 0x00000006, 0x00000029, 0x00000027, 0x00000000, 0x00050051, 0x00000006, 0x0000002a,
    0x00000027, 0x00000001, 0x00070050, 0x0000001a, 0x0000002b, 0x00000029, 0x0000002a, 0x00000028,
    0x00000025, 0x00050041, 0x0000002c, 0x0000002d, 0x00000020, 0x00000021, 0x0003003e, 0x0000002d,
    0x0000002b, 0x000100fd, 0x00010038,
];
#[rustfmt::skip]
const PLANE_FS: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x00000080, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0009000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x0000003d, 0x00000043, 0x0000004a,
    0x0000007e, 0x00030010, 0x00000004, 0x00000007, 0x00030003, 0x00000002, 0x000001cc, 0x00040005,
    0x00000004, 0x6e69616d, 0x00000000, 0x00070005, 0x0000000b, 0x6f636e65, 0x735f6564, 0x28626772,
    0x3b336676, 0x00000000, 0x00030005, 0x0000000a, 0x00000063, 0x00070005, 0x0000000e, 0x6f636564,
    0x735f6564, 0x28626772, 0x3b336676, 0x00000000, 0x00030005, 0x0000000d, 0x00000063, 0x00030005,
    0x00000039, 0x00000063, 0x00030005, 0x0000003d, 0x00006975, 0x00030005, 0x00000041, 0x00000050,
    0x00050006, 0x00000041, 0x00000000, 0x7366666f, 0x00007465, 0x00050006, 0x00000041, 0x00000001,
    0x6c616373, 0x00000065, 0x00050006, 0x00000041, 0x00000002, 0x67616c66, 0x00000073, 0x00030005,
    0x00000043, 0x00000070, 0x00030005, 0x0000004a, 0x00007675, 0x00040005, 0x00000061, 0x61726170,
    0x0000006d, 0x00040005, 0x00000073, 0x61726170, 0x0000006d, 0x00040005, 0x0000007e, 0x6f6c6f63,
    0x00000072, 0x00040047, 0x0000003d, 0x00000021, 0x00000000, 0x00040047, 0x0000003d, 0x00000022,
    0x00000000, 0x00030047, 0x00000041, 0x00000002, 0x00050048, 0x00000041, 0x00000000, 0x00000023,
    0x00000000, 0x00050048, 0x00000041, 0x00000001, 0x00000023, 0x00000008, 0x00050048, 0x00000041,
    0x00000002, 0x00000023, 0x00000010, 0x00040047, 0x0000004a, 0x0000001e, 0x00000000, 0x00040047,
    0x0000007e, 0x0000001e, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
    0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000003, 0x00040020,
    0x00000008, 0x00000007, 0x00000007, 0x00040021, 0x00000009, 0x00000007, 0x00000008, 0x0004002b,
    0x00000006, 0x00000010, 0x3f870a3d, 0x0004002b, 0x00000006, 0x00000012, 0x3ed55555, 0x0006002c,
    0x00000007, 0x00000013, 0x00000012, 0x00000012, 0x00000012, 0x0004002b, 0x00000006, 0x00000016,
    0x3d6147ae, 0x0004002b, 0x00000006, 0x0000001a, 0x414eb852, 0x0004002b, 0x00000006, 0x0000001d,
    0x3b4d2e1c, 0x0006002c, 0x00000007, 0x0000001e, 0x0000001d, 0x0000001d, 0x0000001d, 0x00020014,
    0x0000001f, 0x00040017, 0x00000020, 0x0000001f, 0x00000003, 0x0004002b, 0x00000006, 0x0000002a,
    0x4019999a, 0x0006002c, 0x00000007, 0x0000002b, 0x0000002a, 0x0000002a, 0x0000002a, 0x0004002b,
    0x00000006, 0x00000031, 0x3d25aee6, 0x0006002c, 0x00000007, 0x00000032, 0x00000031, 0x00000031,
    0x00000031, 0x00040017, 0x00000037, 0x00000006, 0x00000004, 0x00040020, 0x00000038, 0x00000007,
    0x00000037, 0x00090019, 0x0000003a, 0x00000006, 0x00000001, 0x00000000, 0x00000000, 0x00000000,
    0x00000001, 0x00000000, 0x0003001b, 0x0000003b, 0x0000003a, 0x00040020, 0x0000003c, 0x00000000,
    0x0000003b, 0x0004003b, 0x0000003c, 0x0000003d, 0x00000000, 0x00040017, 0x0000003f, 0x00000006,
    0x00000002, 0x00040015, 0x00000040, 0x00000020, 0x00000000, 0x0005001e, 0x00000041, 0x0000003f,
    0x0000003f, 0x00000040, 0x00040020, 0x00000042, 0x00000009, 0x00000041, 0x0004003b, 0x00000042,
    0x00000043, 0x00000009, 0x00040015, 0x00000044, 0x00000020, 0x00000001, 0x0004002b, 0x00000044,
    0x00000045, 0x00000000, 0x00040020, 0x00000046, 0x00000009, 0x0000003f, 0x00040020, 0x00000049,
    0x00000001, 0x0000003f, 0x0004003b, 0x00000049, 0x0000004a, 0x00000001, 0x0004002b, 0x00000044,
    0x0000004c, 0x00000001, 0x0004002b, 0x00000006, 0x00000052, 0x00000000, 0x0004002b, 0x00000006,
    0x00000053, 0x3f800000, 0x0004002b, 0x00000044, 0x00000057, 0x00000002, 0x00040020, 0x00000058,
    0x00000009, 0x00000040, 0x0004002b, 0x00000040, 0x0000005b, 0x00000001, 0x0004002b, 0x00000040,
    0x0000005d, 0x00000000, 0x00040020, 0x00000065, 0x00000007, 0x00000006, 0x0004002b, 0x00000040,
    0x0000006a, 0x00000002, 0x00040020, 0x0000007d, 0x00000003, 0x00000037, 0x0004003b, 0x0000007d,
    0x0000007e, 0x00000003, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
    0x00000005, 0x0004003b, 0x00000038, 0x00000039, 0x00000007, 0x0004003b, 0x00000008, 0x00000061,
    0x00000007, 0x0004003b, 0x00000008, 0x00000073, 0x00000007, 0x0004003d, 0x0000003b, 0x0000003e,
    0x0000003d, 0x00050041, 0x00000046, 0x00000047, 0x00000043, 0x00000045, 0x0004003d, 0x0000003f,
    0x00000048, 0x00000047, 0x0004003d, 0x0000003f, 0x0000004b, 0x0000004a, 0x00050041, 0x00000046,
    0x0000004d, 0x00000043, 0x0000004c, 0x0004003d, 0x0000003f, 0x0000004e, 0x0000004d, 0x00050085,
    0x0000003f, 0x0000004f, 0x0000004b, 0x0000004e, 0x00050081, 0x0000003f, 0x00000050, 0x00000048,
    0x0000004f, 0x00050057, 0x00000037, 0x00000051, 0x0000003e, 0x00000050, 0x00070050, 0x00000037,
    0x00000054, 0x00000052, 0x00000052, 0x00000052, 0x00000052, 0x00070050, 0x00000037, 0x00000055,
    0x00000053, 0x00000053, 0x00000053, 0x00000053, 0x0008000c, 0x00000037, 0x00000056, 0x00000001,
    0x0000002b, 0x00000051, 0x00000054, 0x00000055, 0x0003003e, 0x00000039, 0x00000056, 0x00050041,
    0x00000058, 0x00000059, 0x00000043, 0x00000057, 0x0004003d, 0x00000040, 0x0000005a, 0x00000059,
    0x000500c7, 0x00000040, 0x0000005c, 0x0000005a, 0x0000005b, 0x000500ab, 0x0000001f, 0x0000005e,
    0x0000005c, 0x0000005d, 0x000300f7, 0x00000060, 0x00000000, 0x000400fa, 0x0000005e, 0x0000005f,
    0x00000060, 0x000200f8, 0x0000005f, 0x0004003d, 0x00000037, 0x00000062, 0x00000039, 0x0008004f,
    0x00000007, 0x00000063, 0x00000062, 0x00000062, 0x00000000, 0x00000001, 0x00000002, 0x0003003e,
    0x00000061, 0x00000063, 0x00050039, 0x00000007, 0x00000064, 0x0000000b, 0x00000061, 0x00050041,
    0x00000065, 0x00000066, 0x00000039, 0x0000005d, 0x00050051, 0x00000006, 0x00000067, 0x00000064,
    0x00000000, 0x0003003e, 0x00000066, 0x00000067, 0x00050041, 0x00000065, 0x00000068, 0x00000039,
    0x0000005b, 0x00050051, 0x00000006, 0x00000069, 0x00000064, 0x00000001, 0x0003003e, 0x00000068,
    0x00000069, 0x00050041, 0x00000065, 0x0000006b, 0x00000039, 0x0000006a, 0x00050051, 0x00000006,
    0x0000006c, 0x00000064, 0x00000002, 0x0003003e, 0x0000006b, 0x0000006c, 0x000200f9, 0x00000060,
    0x000200f8, 0x00000060, 0x00050041, 0x00000058, 0x0000006d, 0x00000043, 0x00000057, 0x0004003d,
    0x00000040, 0x0000006e, 0x0000006d, 0x000500c7, 0x00000040, 0x0000006f, 0x0000006e, 0x0000006a,
    0x000500ab, 0x0000001f, 0x00000070, 0x0000006f, 0x0000005d, 0x000300f7, 0x00000072, 0x00000000,
    0x000400fa, 0x00000070, 0x00000071, 0x00000072, 0x000200f8, 0x00000071, 0x0004003d, 0x00000037,
    0x00000074, 0x00000039, 0x0008004f, 0x00000007, 0x00000075, 0x00000074, 0x00000074, 0x00000000,
    0x00000001, 0x00000002, 0x0003003e, 0x00000073, 0x00000075, 0x00050039, 0x00000007, 0x00000076,
    0x0000000e, 0x00000073, 0x00050041, 0x00000065, 0x00000077, 0x00000039, 0x0000005d, 0x00050051,
    0x00000006, 0x00000078, 0x00000076, 0x00000000, 0x0003003e, 0x00000077, 0x00000078, 0x00050041,
    0x00000065, 0x00000079, 0x00000039, 0x0000005b, 0x00050051, 0x00000006, 0x0000007a, 0x00000076,
    0x00000001, 0x0003003e, 0x00000079, 0x0000007a, 0x00050041, 0x00000065, 0x0000007b, 0x00000039,
    0x0000006a, 0x00050051, 0x00000006, 0x0000007c, 0x00000076, 0x00000002, 0x0003003e, 0x0000007b,
    0x0000007c, 0x000200f9, 0x00000072, 0x000200f8, 0x00000072, 0x0004003d, 0x00000037, 0x0000007f,
    0x00000039, 0x0003003e, 0x0000007e, 0x0000007f, 0x000100fd, 0x00010038, 0x00050036, 0x00000007,
    0x0000000b, 0x00000000, 0x00000009, 0x00030037, 0x00000008, 0x0000000a, 0x000200f8, 0x0000000c,
    0x0004003d, 0x00000007, 0x00000011, 0x0000000a, 0x0007000c, 0x00000007, 0x00000014, 0x00000001,
    0x0000001a, 0x00000011, 0x00000013, 0x0005008e, 0x00000007, 0x00000015, 0x00000014, 0x00000010,
    0x00060050, 0x00000007, 0x00000017, 0x00000016, 0x00000016, 0x00000016, 0x00050083, 0x00000007,
    0x00000018, 0x00000015, 0x00000017, 0x0004003d, 0x00000007, 0x00000019, 0x0000000a, 0x0005008e,
    0x00000007, 0x0000001b, 0x00000019, 0x0000001a, 0x0004003d, 0x00000007, 0x0000001c, 0x0000000a,
    0x000500bc, 0x00000020, 0x00000021, 0x0000001c, 0x0000001e, 0x000600a9, 0x00000007, 0x00000022,
    0x00000021, 0x0000001b, 0x00000018, 0x000200fe, 0x00000022, 0x00010038, 0x00050036, 0x00000007,
    0x0000000e, 0x00000000, 0x00000009, 0x00030037, 0x00000008, 0x0000000d, 0x000200f8, 0x0000000f,
    0x0004003d, 0x00000007, 0x00000025, 0x0000000d, 0x00060050, 0x00000007, 0x00000026, 0x00000016,
    0x00000016, 0x00000016, 0x00050081, 0x00000007, 0x00000027, 0x00000025, 0x00000026, 0x00060050,
    0x00000007, 0x00000028, 0x00000010, 0x00000010, 0x00000010, 0x00050088, 0x00000007, 0x00000029,
    0x00000027, 0x00000028, 0x0007000c, 0x00000007, 0x0000002c, 0x00000001, 0x0000001a, 0x00000029,
    0x0000002b, 0x0004003d, 0x00000007, 0x0000002d, 0x0000000d, 0x00060050, 0x00000007, 0x0000002e,
    0x0000001a, 0x0000001a, 0x0000001a, 0x00050088, 0x00000007, 0x0000002f, 0x0000002d, 0x0000002e,
    0x0004003d, 0x00000007, 0x00000030, 0x0000000d, 0x000500bc, 0x00000020, 0x00000033, 0x00000030,
    0x00000032, 0x000600a9, 0x00000007, 0x00000034, 0x00000033, 0x0000002f, 0x0000002c, 0x000200fe,
    0x00000034, 0x00010038,
];
