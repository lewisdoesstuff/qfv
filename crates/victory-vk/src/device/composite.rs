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
//!
//! **HDR10 (Wave B).** A PQ scene (`DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020`)
//! is blitted bit for bit onto an HDR10 swapchain (`crate::hdr`); a blend
//! of the SDR interface plane in the blend unit would mix PQ code values, so
//! over a PQ scene the plane is laid by a second program, `HDR_FS`
//! ([`Composite::prepare_hdr`]), over the plane's rectangle with no blend:
//! it samples the scene (binding 1, at the blitted picture's place) and the
//! plane (binding 0), decodes the scene's PQ to linear BT.2020 light, the
//! plane's premultiplied sRGB to straight colour, linear BT.709, BT.2020 and
//! paper white (`VICTORY_HDR_PAPER_WHITE`), composites `plane * a + scene *
//! (1 - a)` in linear light and PQ-encodes the result. Where the plane is
//! clear the scene's texel is written back as it was sampled (no round trip).
//! A scene image the program cannot sample (no `SAMPLED` usage) falls back
//! to the blend unit with the plane PQ-encoded first ([`HDR_BLEND_PQ`]). A
//! PQ scene on an SDR swapchain (the surface has no HDR10) is tone-mapped to
//! sRGB over the whole picture ([`HDR_OUT_SDR`], `crate::hdr::shoulder`). An
//! SDR flip records exactly what it did before. `HDR_FS`'s source, compiled
//! as above (`-S frag`):
//!
//! ```glsl
//! #version 460
//! layout(location = 0) out vec4 color;
//! layout(set = 0, binding = 0) uniform sampler2D ui;
//! layout(set = 0, binding = 1) uniform sampler2D scene;
//! layout(push_constant) uniform P {
//!     vec4 ui_rect; vec4 picture; vec2 offset; vec2 scale; float paper; uint flags;
//! } p;
//! const float M1 = 0.1593017578125;
//! const float M2 = 78.84375;
//! const float C1 = 0.8359375;
//! const float C2 = 18.8515625;
//! const float C3 = 18.6875;
//! vec3 pq_decode(vec3 e) {
//!     vec3 ep = pow(clamp(e, 0.0, 1.0), vec3(1.0 / M2));
//!     return pow(max(ep - C1, 0.0) / (C2 - C3 * ep), vec3(1.0 / M1));
//! }
//! vec3 pq_encode(vec3 l) {
//!     vec3 lp = pow(clamp(l, 0.0, 1.0), vec3(M1));
//!     return pow((C1 + C2 * lp) / (1.0 + C3 * lp), vec3(M2));
//! }
//! vec3 srgb_decode(vec3 c) {
//!     return mix(pow((c + 0.055) / 1.055, vec3(2.4)), c / 12.92, lessThanEqual(c, vec3(0.04045)));
//! }
//! vec3 srgb_encode(vec3 c) {
//!     return mix(1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, c * 12.92, lessThanEqual(c, vec3(0.0031308)));
//! }
//! const mat3 TO2020 = mat3(0.627404, 0.069097, 0.016392,
//!                          0.329282, 0.919540, 0.088013,
//!                          0.043314, 0.011361, 0.895595);
//! const mat3 TO709 = mat3(1.660491, -0.124550, -0.018151,
//!                         -0.587641, 1.132900, -0.100579,
//!                         -0.072850, -0.008349, 1.118730);
//! vec3 shoulder(vec3 x) {
//!     vec3 y = 0.75 + 0.25 * (1.0 - exp(-(x - 0.75) / 0.25));
//!     return mix(y, max(x, 0.0), lessThanEqual(x, vec3(0.75)));
//! }
//! void main() {
//!     vec2 px = gl_FragCoord.xy;
//!     vec4 u = vec4(0.0);
//!     if ((p.flags & 2u) != 0u) {
//!         vec2 t = (px - p.ui_rect.xy) / p.ui_rect.zw;
//!         if (all(greaterThanEqual(t, vec2(0.0))) && all(lessThanEqual(t, vec2(1.0)))) {
//!             u = clamp(texture(ui, p.offset + t * p.scale), 0.0, 1.0);
//!         }
//!     }
//!     vec3 ui_light = vec3(0.0);
//!     if (u.a > 0.0) {
//!         vec3 straight = clamp(u.rgb / u.a, 0.0, 1.0);
//!         if ((p.flags & 16u) != 0u) {
//!             ui_light = pq_decode(straight) * u.a;
//!         } else {
//!             vec3 lin = (p.flags & 1u) != 0u ? straight : srgb_decode(straight);
//!             ui_light = TO2020 * lin * (p.paper * u.a);
//!         }
//!     }
//!     if ((p.flags & 8u) != 0u) {
//!         vec3 straight = u.a > 0.0 ? ui_light / u.a : vec3(0.0);
//!         color = vec4(pq_encode(straight) * u.a, u.a);
//!         return;
//!     }
//!     vec4 s = texture(scene, (px - p.picture.xy) / p.picture.zw);
//!     bool sdr = (p.flags & 4u) != 0u;
//!     if (!sdr && u.a <= 0.0) {
//!         color = s;
//!         return;
//!     }
//!     vec3 light = ui_light + pq_decode(s.rgb) * (1.0 - u.a);
//!     if (sdr) {
//!         vec3 x = max(TO709 * light, 0.0) / p.paper;
//!         color = vec4(srgb_encode(clamp(shoulder(x), 0.0, 1.0)), 1.0);
//!     } else {
//!         color = vec4(pq_encode(light), 1.0);
//!     }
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
    /// The plane's `DXGI_COLOR_SPACE_TYPE` (`crate::hdr::COLOR_SPACE_SDR`
    /// or `COLOR_SPACE_HDR10`), as the title passed it.
    pub color_space: u32,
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

/// `HDR_FS`'s push constants: the plane's destination and the picture in
/// pixels (`x0, y0, width, height`), the plane's source window, paper white
/// / 10000 and the `HDR_*` flags.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HdrPush {
    pub ui_rect: [f32; 4],
    pub picture: [f32; 4],
    pub offset: [f32; 2],
    pub scale: [f32; 2],
    pub paper: f32,
    pub flags: u32,
}

/// The plane's view decodes sRGB: its samples are linear already.
pub const HDR_UI_LINEAR: u32 = 1;
/// There is an interface plane (binding 0); else only the scene is drawn.
pub const HDR_HAS_UI: u32 = 2;
/// The target is an SDR swapchain: the light is tone-mapped to sRGB.
pub const HDR_OUT_SDR: u32 = 4;
/// No scene read: the plane PQ-encoded and premultiplied, for the blend
/// unit (the scene image cannot be sampled).
pub const HDR_BLEND_PQ: u32 = 8;
/// The plane itself is PQ (`COLOR_SPACE_HDR10`), not SDR.
pub const HDR_UI_PQ: u32 = 16;
/// Bytes of [`HdrPush`].
const HDR_PUSH_BYTES: u32 = 56;

impl HdrPush {
    fn bytes(&self) -> [u8; HDR_PUSH_BYTES as usize] {
        let mut b = [0u8; HDR_PUSH_BYTES as usize];
        let words = [
            self.ui_rect[0].to_bits(),
            self.ui_rect[1].to_bits(),
            self.ui_rect[2].to_bits(),
            self.ui_rect[3].to_bits(),
            self.picture[0].to_bits(),
            self.picture[1].to_bits(),
            self.picture[2].to_bits(),
            self.picture[3].to_bits(),
            self.offset[0].to_bits(),
            self.offset[1].to_bits(),
            self.scale[0].to_bits(),
            self.scale[1].to_bits(),
            self.paper.to_bits(),
            self.flags,
        ];
        for (c, w) in b.chunks_exact_mut(4).zip(words) {
            c.copy_from_slice(&w.to_le_bytes());
        }
        b
    }
}

/// A lay-over's push constants: the SDR plane program's or `HDR_FS`'s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PushData {
    Plane(Push),
    Hdr(HdrPush),
}

impl PushData {
    /// The bytes pushed, and how many of them there are.
    fn bytes(&self) -> ([u8; HDR_PUSH_BYTES as usize], usize) {
        let mut b = [0u8; HDR_PUSH_BYTES as usize];
        match self {
            PushData::Plane(p) => {
                b[..PUSH_BYTES as usize].copy_from_slice(&p.bytes());
                (b, PUSH_BYTES as usize)
            }
            PushData::Hdr(p) => (p.bytes(), HDR_PUSH_BYTES as usize),
        }
    }
}

/// One flip's lay-over, as `record_flip` records it (between the blit and
/// the stats overlay). The views are the flip's ([`ViewsHold`]).
#[derive(Clone, Copy, Debug)]
pub struct CompositeDraw {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub push_set: vk::PFN_vkCmdPushDescriptorSetKHR,
    /// Plane 1 (or, for a PQ scene alone on an SDR swapchain, the scene),
    /// sampled in `GENERAL` (binding 0).
    pub src_view: vk::ImageView,
    /// `HDR_FS` only: the scene, sampled in `GENERAL` (binding 1).
    pub scene_view: Option<vk::ImageView>,
    /// The swapchain image as a colour attachment.
    pub dst_view: vk::ImageView,
    pub viewport: vk::Viewport,
    /// The destination rectangle in pixels (the scissor and render area).
    pub area: vk::Rect2D,
    pub push: PushData,
}

/// The flip's views (two or three; null ones are skipped), destroyed when
/// it has passed (the flip's holds keep them ahead of the plane's image).
pub struct ViewsHold {
    dev: Arc<Device>,
    views: [vk::ImageView; 3],
}

impl Drop for ViewsHold {
    fn drop(&mut self) {
        for v in self.views {
            if v == vk::ImageView::null() {
                continue;
            }
            // SAFETY: ours; dropped once the flip that used them has passed
            // (or was never queued).
            unsafe { self.dev.device.destroy_image_view(v, None) };
        }
    }
}

/// What a PQ flip's `HDR_FS` lay-over writes into the swapchain image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HdrOut {
    /// An HDR10 swapchain: PQ code values.
    Pq,
    /// An SDR swapchain (no HDR10 on the surface): sRGB, tone-mapped.
    Sdr,
}

/// The scene of a PQ flip as `HDR_FS` samples it: the title's back buffer
/// (`GENERAL`, its first mip and layer).
#[derive(Clone, Copy, Debug)]
pub struct HdrScene {
    pub image: vk::Image,
    pub extent: vk::Extent2D,
    pub format: vk::Format,
    /// Made with `SAMPLED` usage.
    pub sampled: bool,
}

/// The programs a pipeline of the lay-over runs: the SDR plane program
/// (premultiplied blend), `HDR_FS` writing (no blend), or `HDR_FS` with
/// [`HDR_BLEND_PQ`] (premultiplied blend).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Plane,
    Hdr,
    HdrBlend,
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
    /// `HDR_FS`'s set (the plane and the scene) and pipeline layouts, and
    /// its module.
    hdr_set_layout: vk::DescriptorSetLayout,
    hdr_layout: vk::PipelineLayout,
    hdr_fs: vk::ShaderModule,
    pipelines: Vec<(vk::Format, Kind, vk::Pipeline)>,
    /// Per plane format: whether its optimal tiling samples with a linear
    /// filter.
    formats: std::collections::HashMap<i32, bool>,
}

impl Drop for Composite {
    fn drop(&mut self) {
        let d = &self.dev.device;
        // SAFETY: ours; dropped only once nothing recorded with them is in
        // flight (the flip goes after an idle). Null handles (a `new` that
        // failed part way) are ignored by the destroy calls.
        unsafe {
            for &(_, _, p) in &self.pipelines {
                d.destroy_pipeline(p, None);
            }
            d.destroy_shader_module(self.vs, None);
            d.destroy_shader_module(self.fs, None);
            d.destroy_shader_module(self.hdr_fs, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_pipeline_layout(self.hdr_layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            d.destroy_descriptor_set_layout(self.hdr_set_layout, None);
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
            hdr_set_layout: vk::DescriptorSetLayout::null(),
            hdr_layout: vk::PipelineLayout::null(),
            hdr_fs: vk::ShaderModule::null(),
            pipelines: Vec::new(),
            formats: std::collections::HashMap::new(),
        };
        let samplers = [sampler];
        let hdr_bindings = [0, 1].map(|binding| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                .immutable_samplers(&samplers)
        });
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
            c.hdr_set_layout = d
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default()
                        .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
                        .bindings(&hdr_bindings),
                    None,
                )
                .map_err(|r| Error::vk("vkCreateDescriptorSetLayout", r))?;
            let hdr_sets = [c.hdr_set_layout];
            let hdr_ranges = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                .size(HDR_PUSH_BYTES)];
            c.hdr_layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&hdr_sets)
                        .push_constant_ranges(&hdr_ranges),
                    None,
                )
                .map_err(|r| Error::vk("vkCreatePipelineLayout", r))?;
            c.hdr_fs = d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(HDR_FS), None)
                .map_err(|r| Error::vk("vkCreateShaderModule", r))?;
        }
        Ok(c)
    }

    /// Whether `format`'s optimal tiling samples with a linear filter
    /// (asked once per format).
    fn filters(&mut self, format: vk::Format) -> bool {
        let dev = &self.dev;
        *self.formats.entry(format.as_raw()).or_insert_with(|| {
            // SAFETY: a plain query of the physical device.
            let p = unsafe {
                dev.instance
                    .get_physical_device_format_properties(dev.pdev, format)
            };
            p.optimal_tiling_features.contains(
                vk::FormatFeatureFlags::SAMPLED_IMAGE
                    | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR,
            )
        })
    }

    /// The pipeline of `kind` drawing into a target of `format` (made at
    /// its first use).
    fn pipeline_for(&mut self, format: vk::Format, kind: Kind) -> Option<vk::Pipeline> {
        if let Some(&(_, _, p)) = self
            .pipelines
            .iter()
            .find(|(f, k, _)| *f == format && *k == kind)
        {
            return Some(p);
        }
        let (fs, layout) = match kind {
            Kind::Plane => (self.fs, self.layout),
            Kind::Hdr | Kind::HdrBlend => (self.hdr_fs, self.hdr_layout),
        };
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
                .module(fs)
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
        // the image's alpha is left as the blit wrote it. `HDR_FS` without
        // the blend writes the colour it composited itself.
        let blend = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(kind != Kind::Hdr)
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
            .layout(layout)
            .push_next(&mut rendering)];
        // SAFETY: valid create info; the modules and layout are ours.
        match unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &ci, None) } {
            Ok(p) => {
                self.pipelines.push((format, kind, p[0]));
                Some(p[0])
            }
            Err((_, r)) => {
                tracing::warn!(?r, ?format, ?kind, "vk: no interface-plane pipeline");
                None
            }
        }
    }

    /// A view of `image` (its first mip and layer) as `format` for `usage`.
    fn view(
        &self,
        image: vk::Image,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> Option<vk::ImageView> {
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
        unsafe { self.dev.device.create_image_view(&ci, None) }.ok()
    }

    /// A PQ flip's lay-over (`HDR_FS`) into `dst` (a `format` image of
    /// `extent`, the scene blitted into `picture` as it is): with `out`
    /// [`HdrOut::Pq`], `plane` (if any) composited over the scene in linear
    /// light over the plane's rectangle (the blend unit's fallback when the
    /// scene cannot be sampled); with [`HdrOut::Sdr`], the whole picture
    /// tone-mapped to sRGB, the plane composited in. `paper_nits`: where SDR
    /// white goes. `None` when there is nothing to draw (no plane on a PQ
    /// target), what is needed cannot be sampled, or a view or the pipeline
    /// could not be made: the blit is shown as it is.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_hdr(
        &mut self,
        scene: &HdrScene,
        plane: Option<&FlipPlane>,
        dst: vk::Image,
        format: vk::Format,
        extent: vk::Extent2D,
        picture: [i32; 4],
        out: HdrOut,
        paper_nits: f32,
    ) -> Option<(CompositeDraw, ViewsHold)> {
        let plane = plane.filter(|p| {
            p.sampled && p.extent.width > 0 && p.extent.height > 0 && self.filters(p.format)
        });
        let scene_ok = scene.sampled
            && scene.extent.width > 0
            && scene.extent.height > 0
            && self.filters(scene.format);
        // The program encodes sRGB itself: an sRGB target would encode twice.
        if out == HdrOut::Sdr && srgb(format) {
            return None;
        }
        let kind = match (out, plane.is_some(), scene_ok) {
            (HdrOut::Pq, false, _) => return None,
            (HdrOut::Pq, true, true) => Kind::Hdr,
            (HdrOut::Pq, true, false) => Kind::HdrBlend,
            (HdrOut::Sdr, _, true) => Kind::Hdr,
            (HdrOut::Sdr, _, false) => return None,
        };
        let pic = place(picture, None, extent)?;
        let ui = match plane {
            Some(p) => Some(place(picture, p.dest, extent)?),
            None => None,
        };
        // Drawn over the plane's rectangle on a PQ target, the whole
        // picture on an SDR one.
        let (viewport, area) = match out {
            HdrOut::Pq => ui?,
            HdrOut::Sdr => pic,
        };
        let pipeline = self.pipeline_for(format, kind)?;
        let mut flags = if out == HdrOut::Sdr { HDR_OUT_SDR } else { 0 };
        if kind == Kind::HdrBlend {
            flags |= HDR_BLEND_PQ;
        }
        let (ui_rect, offset, scale) = match (plane, ui) {
            (Some(p), Some((vp, _))) => {
                flags |= HDR_HAS_UI;
                if srgb(p.format) {
                    flags |= HDR_UI_LINEAR;
                }
                if crate::hdr::is_hdr10(p.color_space) {
                    flags |= HDR_UI_PQ;
                }
                let (offset, scale) = window(p.src, p.extent);
                ([vp.x, vp.y, vp.width, vp.height], offset, scale)
            }
            _ => ([0.0, 0.0, 1.0, 1.0], [0.0, 0.0], [1.0, 1.0]),
        };
        let (pvp, _) = pic;
        let push = HdrPush {
            ui_rect,
            picture: [pvp.x, pvp.y, pvp.width, pvp.height],
            offset,
            scale,
            paper: paper_nits / crate::hdr::PQ_MAX_NITS,
            flags,
        };
        // Binding 0: the plane (or, alone, the scene); binding 1: the scene
        // (the blend fallback never reads it: the plane again).
        let mut made: Vec<vk::ImageView> = Vec::with_capacity(3);
        let undo = |made: &[vk::ImageView]| {
            for &v in made {
                // SAFETY: just made here; nothing uses them.
                unsafe { self.dev.device.destroy_image_view(v, None) };
            }
        };
        let ui_view = match plane {
            Some(p) => {
                let v = self.view(p.image, p.format, vk::ImageUsageFlags::SAMPLED)?;
                made.push(v);
                Some(v)
            }
            None => None,
        };
        let scene_view = if kind == Kind::Hdr {
            match self.view(scene.image, scene.format, vk::ImageUsageFlags::SAMPLED) {
                Some(v) => {
                    made.push(v);
                    Some(v)
                }
                None => {
                    undo(&made);
                    return None;
                }
            }
        } else {
            None
        };
        let Some(dst_view) = self.view(dst, format, vk::ImageUsageFlags::COLOR_ATTACHMENT) else {
            undo(&made);
            return None;
        };
        made.push(dst_view);
        let src_view = ui_view.or(scene_view)?;
        let bound_scene = scene_view.unwrap_or(src_view);
        LAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut views = [vk::ImageView::null(); 3];
        views[..made.len()].copy_from_slice(&made);
        Some((
            CompositeDraw {
                pipeline,
                layout: self.hdr_layout,
                push_set: self.push_set,
                src_view,
                scene_view: Some(bound_scene),
                dst_view,
                viewport,
                area,
                push: PushData::Hdr(push),
            },
            ViewsHold {
                dev: self.dev.clone(),
                views,
            },
        ))
    }

    /// Composites a premultiplied SDR RGBA8 overlay plane (e.g. our in-game
    /// menu) over `dst` (`format`, `extent`), working in both SDR (`Kind::Plane`)
    /// and HDR10 (`Kind::HdrBlend` with PQ encoding at `paper_nits`).
    pub fn prepare_overlay_plane(
        &mut self,
        plane: &FlipPlane,
        dst: vk::Image,
        format: vk::Format,
        extent: vk::Extent2D,
        hdr10: bool,
        paper_nits: f32,
    ) -> Option<(CompositeDraw, ViewsHold)> {
        let full = [0, 0, extent.width as i32, extent.height as i32];
        if !hdr10 {
            return self.prepare(plane, dst, format, extent, full);
        }
        if !plane.sampled
            || plane.extent.width == 0
            || plane.extent.height == 0
            || !self.filters(plane.format)
        {
            return None;
        }
        let (viewport, area) = place(full, plane.dest, extent)?;
        let pipeline = self.pipeline_for(format, Kind::HdrBlend)?;
        let (offset, scale) = window(plane.src, plane.extent);
        let mut flags = HDR_HAS_UI | HDR_BLEND_PQ;
        if srgb(plane.format) {
            flags |= HDR_UI_LINEAR;
        }
        let push = HdrPush {
            ui_rect: [viewport.x, viewport.y, viewport.width, viewport.height],
            picture: [0.0, 0.0, extent.width as f32, extent.height as f32],
            offset,
            scale,
            paper: paper_nits / crate::hdr::PQ_MAX_NITS,
            flags,
        };
        let src_view = self.view(plane.image, plane.format, vk::ImageUsageFlags::SAMPLED)?;
        let Some(dst_view) = self.view(dst, format, vk::ImageUsageFlags::COLOR_ATTACHMENT) else {
            // SAFETY: just made; nothing uses it.
            unsafe { self.dev.device.destroy_image_view(src_view, None) };
            return None;
        };
        Some((
            CompositeDraw {
                pipeline,
                layout: self.hdr_layout,
                push_set: self.push_set,
                src_view,
                scene_view: Some(src_view),
                dst_view,
                viewport,
                area,
                push: PushData::Hdr(push),
            },
            ViewsHold {
                dev: self.dev.clone(),
                views: [src_view, dst_view, vk::ImageView::null()],
            },
        ))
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
        if !self.filters(plane.format) {
            return None;
        }
        let (viewport, area) = place(picture, plane.dest, extent)?;
        let pipeline = self.pipeline_for(format, Kind::Plane)?;
        let dev = &self.dev;
        let src_view = self.view(plane.image, plane.format, vk::ImageUsageFlags::SAMPLED)?;
        let Some(dst_view) = self.view(dst, format, vk::ImageUsageFlags::COLOR_ATTACHMENT) else {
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
                scene_view: None,
                dst_view,
                viewport,
                area,
                push: PushData::Plane(Push {
                    offset,
                    scale,
                    flags,
                }),
            },
            ViewsHold {
                dev: dev.clone(),
                views: [src_view, dst_view, vk::ImageView::null()],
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
    let scene = [vk::DescriptorImageInfo::default()
        .image_view(c.scene_view.unwrap_or(c.src_view))
        .image_layout(vk::ImageLayout::GENERAL)];
    let write = [
        vk::WriteDescriptorSet::default()
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&image),
        vk::WriteDescriptorSet::default()
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&scene),
    ];
    // The SDR plane program has binding 0 only.
    let writes = if c.scene_view.is_some() { 2 } else { 1 };
    let (push, push_len) = c.push.bytes();
    let push = &push[..push_len];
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
            writes,
            write.as_ptr(),
        );
        d.cmd_push_constants(cb, c.layout, vk::ShaderStageFlags::FRAGMENT, 0, push);
        d.cmd_set_viewport(cb, 0, &[c.viewport]);
        d.cmd_set_scissor(cb, 0, &[c.area]);
        d.cmd_draw(cb, 3, 1, 0, 0);
        d.cmd_end_rendering(cb);
    }
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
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
        assert_eq!(HDR_FS[0], 0x0723_0203);
        // The SDR program's push is what it always was: 20 bytes.
        let (bytes, len) = PushData::Plane(p).bytes();
        assert_eq!(len, 20);
        assert_eq!(&bytes[..20], &b);
    }

    /// `HDR_FS`'s push: 56 bytes in the program's order (vec4, vec4, vec2,
    /// vec2, float, uint at offsets 0, 16, 32, 40, 48, 52).
    #[test]
    fn vk_cpu_hdr_push_is_56_bytes_in_the_programs_order() {
        let p = HdrPush {
            ui_rect: [1.0, 2.0, 3.0, 4.0],
            picture: [5.0, 6.0, 7.0, 8.0],
            offset: [0.25, 0.5],
            scale: [0.75, 1.0],
            paper: 0.015,
            flags: HDR_HAS_UI | HDR_UI_LINEAR,
        };
        let (b, len) = PushData::Hdr(p).bytes();
        assert_eq!(len, 56);
        let f = |at: usize| f32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
        assert_eq!([f(0), f(4), f(8), f(12)], [1.0, 2.0, 3.0, 4.0]);
        assert_eq!([f(16), f(20), f(24), f(28)], [5.0, 6.0, 7.0, 8.0]);
        assert_eq!([f(32), f(36), f(40), f(44)], [0.25, 0.5, 0.75, 1.0]);
        assert_eq!(f(48), 0.015);
        assert_eq!(&b[52..56], &3u32.to_le_bytes());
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
            color_space: crate::hdr::COLOR_SPACE_SDR,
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
            menu_upload: None,
            menu: None,
            overlay: None,
            watch: None,
            value: 0,
            color_space: crate::hdr::COLOR_SPACE_SDR,
            pace: None,
            flip_ns: 0,
            paced: false,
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

    /// Wave B: a 4x4 PQ scene (A2B10G10R10, codes 600/500/400) and a 4x4
    /// SDR interface plane (left half premultiplied at alpha 128, right half
    /// clear) flipped by `record_flip` into an 8x8 A2B10G10R10 image as an
    /// HDR10 swapchain image, three ways:
    /// 1. `HDR_FS` (the scene sampled): the left half is the plane over the
    ///    scene in linear light at paper white 150, PQ-encoded (the CPU's
    ///    `crate::hdr` math, within 2 codes); the right half the scene's
    ///    texel bit for bit; alpha the scene's.
    /// 2. The blend fallback (the scene not sampled): the plane PQ-encoded
    ///    and blended over the scene's code values.
    /// 3. No plane, an 8x8 B8G8R8A8 SDR target: the scene tone-mapped to
    ///    sRGB (`crate::hdr::shoulder`), within 2.
    ///
    /// VVL-clean (sync validation with `VICTORY_VK_VVL_SYNC=1`).
    #[test]
    fn vk_gpu_hdr_plane_is_composited_in_linear_light_over_pq() {
        use crate::hdr::{
            BT709_TO_BT2020, BT2020_TO_BT709, PQ_MAX_NITS, mul, pq_decode, pq_encode, shoulder,
            srgb_decode, srgb_encode,
        };
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        k.validate_spirv_module(HDR_FS).unwrap();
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
        let ten = vk::Format::A2B10G10R10_UNORM_PACK32;
        let rgba = vk::Format::R8G8B8A8_UNORM;
        let bgra = vk::Format::B8G8R8A8_UNORM;
        // SAFETY: a plain query.
        let props = unsafe {
            dev.instance
                .get_physical_device_format_properties(dev.pdev, ten)
        };
        use vk::FormatFeatureFlags as Ff;
        if !props.optimal_tiling_features.contains(
            Ff::COLOR_ATTACHMENT | Ff::SAMPLED_IMAGE_FILTER_LINEAR | Ff::BLIT_SRC | Ff::BLIT_DST,
        ) {
            eprintln!("SKIPPED: A2B10G10R10 is not a filtered, blittable colour target here");
            return;
        }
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
        let scene = image(4, 4, ten, U::TRANSFER_SRC | U::TRANSFER_DST | U::SAMPLED);
        let ui = image(4, 4, rgba, U::SAMPLED | U::TRANSFER_DST);
        let target = U::TRANSFER_DST | U::COLOR_ATTACHMENT | U::TRANSFER_SRC;
        let dst_pq = image(8, 8, ten, target);
        let dst_blend = image(8, 8, ten, target);
        let dst_sdr = image(8, 8, bgra, target);
        const CODES: [u32; 3] = [600, 500, 400];
        let scene_texel = CODES[0] | (CODES[1] << 10) | (CODES[2] << 20) | (3 << 30);
        const UI: [u8; 4] = [0, 64, 128, 128];
        let up = dev
            .buffer(
                128,
                vk::BufferUsageFlags::TRANSFER_SRC,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .unwrap();
        let texels: Vec<u8> = (0..16)
            .flat_map(|_| scene_texel.to_le_bytes())
            .chain((0..16u32).flat_map(|i| if i % 4 < 2 { UI } else { [0; 4] }))
            .collect();
        // SAFETY: mapped, 128 bytes long.
        unsafe { std::ptr::copy_nonoverlapping(texels.as_ptr(), up.mapped, texels.len()) };
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let layers = vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .layer_count(1);
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        // The title's two images written by copies and left in GENERAL.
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
        })
        .unwrap();
        let mut c = Composite::new(&dev).unwrap();
        let plane = FlipPlane {
            image: ui,
            extent: ext(4, 4),
            format: rgba,
            src: None,
            dest: None,
            sampled: true,
            color_space: crate::hdr::COLOR_SPACE_SDR,
            keep: None,
        };
        const PAPER: f32 = 150.0;
        // One flip of the scene into `dst` (a `format` image) with the
        // lay-over `prepare_hdr` gives; the image read back as texels.
        let mut flip = |dst: vk::Image,
                        format: vk::Format,
                        sampled: bool,
                        plane: Option<&FlipPlane>,
                        out: HdrOut|
         -> Vec<u32> {
            let hs = HdrScene {
                image: scene,
                extent: ext(4, 4),
                format: ten,
                sampled,
            };
            let (draw, views) = c
                .prepare_hdr(&hs, plane, dst, format, ext(8, 8), [0, 0, 8, 8], out, PAPER)
                .unwrap();
            assert!(draw.scene_view.is_some());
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
                menu_upload: None,
                menu: None,
                overlay: None,
                watch: None,
                value: 0,
                color_space: crate::hdr::COLOR_SPACE_HDR10,
                pace: None,
                flip_ns: 0,
                paced: false,
            };
            dev.once(|cb| crate::device::present::record_flip(d, cb, &op))
                .unwrap();
            let down = dev
                .buffer(
                    8 * 8 * 4,
                    vk::BufferUsageFlags::TRANSFER_DST,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )
                .unwrap();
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
            dev.free(&down);
            drop(views);
            px.chunks_exact(4)
                .map(|t| u32::from_le_bytes([t[0], t[1], t[2], t[3]]))
                .collect()
        };
        let a = f32::from(UI[3]) / 255.0;
        let scene_light = CODES.map(|c| pq_decode(c as f32 / 1023.0));
        let straight = [UI[0], UI[1], UI[2]].map(|c| (f32::from(c) / 255.0 / a).clamp(0.0, 1.0));
        // The plane's light, straight (not premultiplied), 1.0 = 10000 nits.
        let ui_light = mul(&BT709_TO_BT2020, straight.map(srgb_decode))
            .map(|c| c.max(0.0) * PAPER / PQ_MAX_NITS);
        let code = |t: u32, i: u32| (t >> (10 * i)) & 0x3ff;
        let check = |px: &[u32], want_left: [f32; 3], what: &str| {
            for y in 0..8 {
                for x in (0..3).chain(5..8) {
                    let t = px[y * 8 + x];
                    assert_eq!(t >> 30, 3, "{what} ({x},{y}): the scene's alpha is kept");
                    if x < 3 {
                        for (i, want) in want_left.iter().enumerate() {
                            let got = code(t, i as u32) as f32;
                            assert!(
                                (got - want * 1023.0).abs() <= 2.0,
                                "{what} ({x},{y}) channel {i}: {got} want {}",
                                want * 1023.0
                            );
                        }
                    } else {
                        assert_eq!(t, scene_texel, "{what} ({x},{y}): the scene as it was");
                    }
                }
            }
        };
        // 1. Linear light.
        let px = flip(dst_pq, ten, true, Some(&plane), HdrOut::Pq);
        let want: [f32; 3] =
            std::array::from_fn(|i| pq_encode(ui_light[i] * a + scene_light[i] * (1.0 - a)));
        check(&px, want, "linear light");
        // In linear light the half-covered plane is brighter than a blend of
        // its PQ code values would make it (PQ is concave in light): the
        // composite did not happen in code space.
        let code_blend = pq_encode(ui_light[1]) * a + (CODES[1] as f32 / 1023.0) * (1.0 - a);
        assert!(code(px[0], 1) as f32 > code_blend * 1023.0 + 4.0);
        // 2. The blend fallback (the scene not sampled).
        let px = flip(dst_blend, ten, false, Some(&plane), HdrOut::Pq);
        let want: [f32; 3] = std::array::from_fn(|i| {
            pq_encode(ui_light[i]) * a + (CODES[i] as f32 / 1023.0) * (1.0 - a)
        });
        check(&px, want, "blend fallback");
        // 3. The scene alone, tone-mapped onto an SDR target.
        let px = flip(dst_sdr, bgra, true, None, HdrOut::Sdr);
        let rgb = mul(&BT2020_TO_BT709, scene_light)
            .map(|c| srgb_encode(shoulder(c.max(0.0) * PQ_MAX_NITS / PAPER)) * 255.0);
        for (i, t) in px.iter().enumerate() {
            // B8G8R8A8: blue in the low byte.
            let got = [(t >> 16) & 0xff, (t >> 8) & 0xff, t & 0xff].map(|c| c as f32);
            for ch in 0..3 {
                assert!(
                    (got[ch] - rgb[ch]).abs() <= 2.0,
                    "sdr texel {i} channel {ch}: {got:?} want {rgb:?}"
                );
            }
        }
        // A PQ target with no plane: nothing to lay over.
        let hs = HdrScene {
            image: scene,
            extent: ext(4, 4),
            format: ten,
            sampled: true,
        };
        assert!(
            c.prepare_hdr(
                &hs,
                None,
                dst_pq,
                ten,
                ext(8, 8),
                [0, 0, 8, 8],
                HdrOut::Pq,
                PAPER
            )
            .is_none()
        );
        // 4. In-game menu overlay (`prepare_overlay_plane` + `MenuUpload`):
        //    upload from staging (`first_use = true`, then steady `None`, then
        //    update `first_use = false`) and composite onto both HDR10 and SDR.
        let menu_img = image(4, 4, rgba, U::SAMPLED | U::TRANSFER_DST);
        let menu_stage = dev
            .buffer(
                64,
                vk::BufferUsageFlags::TRANSFER_SRC,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .unwrap();
        let menu_px: Vec<u8> = (0..16u32)
            .flat_map(|i| if i % 4 < 2 { UI } else { [0; 4] })
            .collect();
        // SAFETY: mapped, 64 bytes.
        unsafe { std::ptr::copy_nonoverlapping(menu_px.as_ptr(), menu_stage.mapped, 64) };
        let menu_plane = FlipPlane {
            image: menu_img,
            extent: ext(4, 4),
            format: rgba,
            src: None,
            dest: None,
            sampled: true,
            color_space: crate::hdr::COLOR_SPACE_SDR,
            keep: None,
        };
        let mut run_menu_flip =
            |dst: vk::Image, format: vk::Format, hdr10: bool, upload: Option<bool>| -> Vec<u32> {
                let (draw, views) = c
                    .prepare_overlay_plane(&menu_plane, dst, format, ext(8, 8), hdr10, PAPER)
                    .unwrap();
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
                    ui: None,
                    menu_upload: upload.map(|first_use| crate::device::present::MenuUpload {
                        buffer: menu_stage.buffer,
                        image: menu_img,
                        extent: ext(4, 4),
                        first_use,
                    }),
                    menu: Some(draw),
                    overlay: None,
                    watch: None,
                    value: 0,
                    color_space: if hdr10 {
                        crate::hdr::COLOR_SPACE_HDR10
                    } else {
                        crate::hdr::COLOR_SPACE_SDR
                    },
                    pace: None,
                    flip_ns: 0,
                    paced: false,
                };
                dev.once(|cb| crate::device::present::record_flip(d, cb, &op))
                    .unwrap();
                let down = dev
                    .buffer(
                        8 * 8 * 4,
                        vk::BufferUsageFlags::TRANSFER_DST,
                        vk::MemoryPropertyFlags::HOST_VISIBLE
                            | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )
                    .unwrap();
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
                // SAFETY: mapped, 256 bytes, written by finished copy.
                unsafe { std::ptr::copy_nonoverlapping(down.mapped, px.as_mut_ptr(), px.len()) };
                dev.free(&down);
                drop(views);
                px.chunks_exact(4)
                    .map(|t| u32::from_le_bytes([t[0], t[1], t[2], t[3]]))
                    .collect()
            };
        let want_pq_menu: [f32; 3] = std::array::from_fn(|i| {
            pq_encode(ui_light[i]) * a + (CODES[i] as f32 / 1023.0) * (1.0 - a)
        });
        // First HDR10 flip: upload with first_use = true (UNDEFINED -> GENERAL).
        let px_hdr1 = run_menu_flip(dst_blend, ten, true, Some(true));
        check(&px_hdr1, want_pq_menu, "menu HDR10 first upload");
        // Second HDR10 flip: steady frame (no upload, reuses uploaded MenuImage).
        let px_hdr2 = run_menu_flip(dst_blend, ten, true, None);
        check(&px_hdr2, want_pq_menu, "menu HDR10 steady reuse");
        // Third flip: dirty re-upload (first_use = false, GENERAL -> TRANSFER_DST -> GENERAL) onto SDR.
        let px_sdr = run_menu_flip(dst_sdr, bgra, false, Some(false));
        // Left side of SDR target must differ from right side (menu composited over scene).
        assert_ne!(
            px_sdr[0], px_sdr[7],
            "menu SDR overlay must be visible on left"
        );
        dev.free(&menu_stage);
        k.vvl_check().unwrap();
        drop(c);
        dev.free(&up);
        for (image, mem) in made {
            // SAFETY: idle (every one-shot submit was waited for); ours.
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
#[rustfmt::skip]
const HDR_FS: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x00000197, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x000a000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000090, 0x00000099, 0x000000c2,
    0x00000130, 0x0000013f, 0x00030010, 0x00000004, 0x00000007, 0x00030003, 0x00000002, 0x000001cc,
    0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00060005, 0x0000000b, 0x645f7170, 0x646f6365,
    0x66762865, 0x00003b33, 0x00030005, 0x0000000a, 0x00000065, 0x00060005, 0x0000000e, 0x655f7170,
    0x646f636e, 0x66762865, 0x00003b33, 0x00030005, 0x0000000d, 0x0000006c, 0x00070005, 0x00000011,
    0x62677273, 0x6365645f, 0x2865646f, 0x3b336676, 0x00000000, 0x00030005, 0x00000010, 0x00000063,
    0x00070005, 0x00000014, 0x62677273, 0x636e655f, 0x2865646f, 0x3b336676, 0x00000000, 0x00030005,
    0x00000013, 0x00000063, 0x00060005, 0x00000017, 0x756f6873, 0x7265646c, 0x33667628, 0x0000003b,
    0x00030005, 0x00000016, 0x00000078, 0x00030005, 0x00000019, 0x00007065, 0x00030005, 0x00000035,
    0x0000706c, 0x00030005, 0x00000072, 0x00000079, 0x00030005, 0x0000008d, 0x00007870, 0x00060005,
    0x00000090, 0x465f6c67, 0x43676172, 0x64726f6f, 0x00000000, 0x00030005, 0x00000094, 0x00000075,
    0x00030005, 0x00000097, 0x00000050, 0x00050006, 0x00000097, 0x00000000, 0x725f6975, 0x00746365,
    0x00050006, 0x00000097, 0x00000001, 0x74636970, 0x00657275, 0x00050006, 0x00000097, 0x00000002,
    0x7366666f, 0x00007465, 0x00050006, 0x00000097, 0x00000003, 0x6c616373, 0x00000065, 0x00050006,
    0x00000097, 0x00000004, 0x65706170, 0x00000072, 0x00050006, 0x00000097, 0x00000005, 0x67616c66,
    0x00000073, 0x00030005, 0x00000099, 0x00000070, 0x00030005, 0x000000a5, 0x00000074, 0x00030005,
    0x000000c2, 0x00006975, 0x00050005, 0x000000d2, 0x6c5f6975, 0x74686769, 0x00000000, 0x00050005,
    0x000000db, 0x61727473, 0x74686769, 0x00000000, 0x00040005, 0x000000ec, 0x61726170, 0x0000006d,
    0x00030005, 0x000000f3, 0x006e696c, 0x00040005, 0x000000fe, 0x61726170, 0x0000006d, 0x00050005,
    0x00000121, 0x61727473, 0x74686769, 0x00000000, 0x00040005, 0x00000130, 0x6f6c6f63, 0x00000072,
    0x00040005, 0x00000131, 0x61726170, 0x0000006d, 0x00030005, 0x0000013e, 0x00000073, 0x00040005,
    0x0000013f, 0x6e656373, 0x00000065, 0x00030005, 0x0000014d, 0x00726473, 0x00040005, 0x0000015f,
    0x6867696c, 0x00000074, 0x00040005, 0x00000161, 0x61726170, 0x0000006d, 0x00030005, 0x0000016d,
    0x00000078, 0x00040005, 0x00000183, 0x61726170, 0x0000006d, 0x00040005, 0x00000189, 0x61726170,
    0x0000006d, 0x00040005, 0x00000190, 0x61726170, 0x0000006d, 0x00040047, 0x00000090, 0x0000000b,
    0x0000000f, 0x00030047, 0x00000097, 0x00000002, 0x00050048, 0x00000097, 0x00000000, 0x00000023,
    0x00000000, 0x00050048, 0x00000097, 0x00000001, 0x00000023, 0x00000010, 0x00050048, 0x00000097,
    0x00000002, 0x00000023, 0x00000020, 0x00050048, 0x00000097, 0x00000003, 0x00000023, 0x00000028,
    0x00050048, 0x00000097, 0x00000004, 0x00000023, 0x00000030, 0x00050048, 0x00000097, 0x00000005,
    0x00000023, 0x00000034, 0x00040047, 0x000000c2, 0x00000021, 0x00000000, 0x00040047, 0x000000c2,
    0x00000022, 0x00000000, 0x00040047, 0x00000130, 0x0000001e, 0x00000000, 0x00040047, 0x0000013f,
    0x00000021, 0x00000001, 0x00040047, 0x0000013f, 0x00000022, 0x00000000, 0x00020013, 0x00000002,
    0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007,
    0x00000006, 0x00000003, 0x00040020, 0x00000008, 0x00000007, 0x00000007, 0x00040021, 0x00000009,
    0x00000007, 0x00000008, 0x0004002b, 0x00000006, 0x0000001b, 0x00000000, 0x0004002b, 0x00000006,
    0x0000001c, 0x3f800000, 0x0004002b, 0x00000006, 0x00000020, 0x3c4fcdac, 0x0006002c, 0x00000007,
    0x00000021, 0x00000020, 0x00000020, 0x00000020, 0x0004002b, 0x00000006, 0x00000024, 0x3f560000,
    0x0004002b, 0x00000006, 0x00000029, 0x4196d000, 0x0004002b, 0x00000006, 0x0000002a, 0x41958000,
    0x0004002b, 0x00000006, 0x00000030, 0x40c8e06b, 0x0006002c, 0x00000007, 0x00000031, 0x00000030,
    0x00000030, 0x00000030, 0x0004002b, 0x00000006, 0x0000003a, 0x3e232000, 0x0006002c, 0x00000007,
    0x0000003b, 0x0000003a, 0x0000003a, 0x0000003a, 0x0004002b, 0x00000006, 0x00000046, 0x429db000,
    0x0006002c, 0x00000007, 0x00000047, 0x00000046, 0x00000046, 0x00000046, 0x0004002b, 0x00000006,
    0x0000004c, 0x3d6147ae, 0x0004002b, 0x00000006, 0x0000004f, 0x3f870a3d, 0x0004002b, 0x00000006,
    0x00000052, 0x4019999a, 0x0006002c, 0x00000007, 0x00000053, 0x00000052, 0x00000052, 0x00000052,
    0x0004002b, 0x00000006, 0x00000056, 0x414eb852, 0x0004002b, 0x00000006, 0x0000005a, 0x3d25aee6,
    0x0006002c, 0x00000007, 0x0000005b, 0x0000005a, 0x0000005a, 0x0000005a, 0x00020014, 0x0000005c,
    0x00040017, 0x0000005d, 0x0000005c, 0x00000003, 0x0004002b, 0x00000006, 0x00000063, 0x3ed55555,
    0x0006002c, 0x00000007, 0x00000064, 0x00000063, 0x00000063, 0x00000063, 0x0004002b, 0x00000006,
    0x0000006c, 0x3b4d2e1c, 0x0006002c, 0x00000007, 0x0000006d, 0x0000006c, 0x0000006c, 0x0000006c,
    0x0004002b, 0x00000006, 0x00000073, 0x3f400000, 0x0004002b, 0x00000006, 0x00000074, 0x3e800000,
    0x0006002c, 0x00000007, 0x00000086, 0x00000073, 0x00000073, 0x00000073, 0x00040017, 0x0000008b,
    0x00000006, 0x00000002, 0x00040020, 0x0000008c, 0x00000007, 0x0000008b, 0x00040017, 0x0000008e,
    0x00000006, 0x00000004, 0x00040020, 0x0000008f, 0x00000001, 0x0000008e, 0x0004003b, 0x0000008f,
    0x00000090, 0x00000001, 0x00040020, 0x00000093, 0x00000007, 0x0000008e, 0x0007002c, 0x0000008e,
    0x00000095, 0x0000001b, 0x0000001b, 0x0000001b, 0x0000001b, 0x00040015, 0x00000096, 0x00000020,
    0x00000000, 0x0008001e, 0x00000097, 0x0000008e, 0x0000008e, 0x0000008b, 0x0000008b, 0x00000006,
    0x00000096, 0x00040020, 0x00000098, 0x00000009, 0x00000097, 0x0004003b, 0x00000098, 0x00000099,
    0x00000009, 0x00040015, 0x0000009a, 0x00000020, 0x00000001, 0x0004002b, 0x0000009a, 0x0000009b,
    0x00000005, 0x00040020, 0x0000009c, 0x00000009, 0x00000096, 0x0004002b, 0x00000096, 0x0000009f,
    0x00000002, 0x0004002b, 0x00000096, 0x000000a1, 0x00000000, 0x0004002b, 0x0000009a, 0x000000a7,
    0x00000000, 0x00040020, 0x000000a8, 0x00000009, 0x0000008e, 0x0005002c, 0x0000008b, 0x000000b2,
    0x0000001b, 0x0000001b, 0x00040017, 0x000000b3, 0x0000005c, 0x00000002, 0x0005002c, 0x0000008b,
    0x000000b9, 0x0000001c, 0x0000001c, 0x00090019, 0x000000bf, 0x00000006, 0x00000001, 0x00000000,
    0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x0003001b, 0x000000c0, 0x000000bf, 0x00040020,
    0x000000c1, 0x00000000, 0x000000c0, 0x0004003b, 0x000000c1, 0x000000c2, 0x00000000, 0x0004002b,
    0x0000009a, 0x000000c4, 0x00000002, 0x00040020, 0x000000c5, 0x00000009, 0x0000008b, 0x0004002b,
    0x0000009a, 0x000000c9, 0x00000003, 0x0006002c, 0x00000007, 0x000000d3, 0x0000001b, 0x0000001b,
    0x0000001b, 0x0004002b, 0x00000096, 0x000000d4, 0x00000003, 0x00040020, 0x000000d5, 0x00000007,
    0x00000006, 0x0004002b, 0x00000096, 0x000000e7, 0x00000010, 0x0004002b, 0x00000096, 0x000000f6,
    0x00000001, 0x00040018, 0x00000102, 0x00000007, 0x00000003, 0x0004002b, 0x00000006, 0x00000103,
    0x3f209d8c, 0x0004002b, 0x00000006, 0x00000104, 0x3d8d82ba, 0x0004002b, 0x00000006, 0x00000105,
    0x3c864884, 0x0006002c, 0x00000007, 0x00000106, 0x00000103, 0x00000104, 0x00000105, 0x0004002b,
    0x00000006, 0x00000107, 0x3ea897a6, 0x0004002b, 0x00000006, 0x00000108, 0x3f6b66f9, 0x0004002b,
    0x00000006, 0x00000109, 0x3db44029, 0x0006002c, 0x00000007, 0x0000010a, 0x00000107, 0x00000108,
    0x00000109, 0x0004002b, 0x00000006, 0x0000010b, 0x3d316a05, 0x0004002b, 0x00000006, 0x0000010c,
    0x3c3a237d, 0x0004002b, 0x00000006, 0x0000010d, 0x3f6545b7, 0x0006002c, 0x00000007, 0x0000010e,
    0x0000010b, 0x0000010c, 0x0000010d, 0x0006002c, 0x00000102, 0x0000010f, 0x00000106, 0x0000010a,
    0x0000010e, 0x0004002b, 0x0000009a, 0x00000112, 0x00000004, 0x00040020, 0x00000113, 0x00000009,
    0x00000006, 0x0004002b, 0x00000096, 0x0000011c, 0x00000008, 0x00040020, 0x0000012f, 0x00000003,
    0x0000008e, 0x0004003b, 0x0000012f, 0x00000130, 0x00000003, 0x0004003b, 0x000000c1, 0x0000013f,
    0x00000000, 0x0004002b, 0x0000009a, 0x00000142, 0x00000001, 0x00040020, 0x0000014c, 0x00000007,
    0x0000005c, 0x0004002b, 0x00000096, 0x00000150, 0x00000004, 0x0004002b, 0x00000006, 0x0000016e,
    0x3fd48af8, 0x0004002b, 0x00000006, 0x0000016f, 0xbdff1412, 0x0004002b, 0x00000006, 0x00000170,
    0xbc94b168, 0x0006002c, 0x00000007, 0x00000171, 0x0000016e, 0x0000016f, 0x00000170, 0x0004002b,
    0x00000006, 0x00000172, 0xbf166fa4, 0x0004002b, 0x00000006, 0x00000173, 0x3f9102de, 0x0004002b,
    0x00000006, 0x00000174, 0xbdcdfc5d, 0x0006002c, 0x00000007, 0x00000175, 0x00000172, 0x00000173,
    0x00000174, 0x0004002b, 0x00000006, 0x00000176, 0xbd953261, 0x0004002b, 0x00000006, 0x00000177,
    0xbc08ca3e, 0x0004002b, 0x00000006, 0x00000178, 0x3f8f328b, 0x0006002c, 0x00000007, 0x00000179,
    0x00000176, 0x00000177, 0x00000178, 0x0006002c, 0x00000102, 0x0000017a, 0x00000171, 0x00000175,
    0x00000179, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x0004003b, 0x0000008c, 0x0000008d, 0x00000007, 0x0004003b, 0x00000093, 0x00000094, 0x00000007,
    0x0004003b, 0x0000008c, 0x000000a5, 0x00000007, 0x0004003b, 0x00000008, 0x000000d2, 0x00000007,
    0x0004003b, 0x00000008, 0x000000db, 0x00000007, 0x0004003b, 0x00000008, 0x000000ec, 0x00000007,
    0x0004003b, 0x00000008, 0x000000f3, 0x00000007, 0x0004003b, 0x00000008, 0x000000f9, 0x00000007,
    0x0004003b, 0x00000008, 0x000000fe, 0x00000007, 0x0004003b, 0x00000008, 0x00000121, 0x00000007,
    0x0004003b, 0x00000008, 0x00000125, 0x00000007, 0x0004003b, 0x00000008, 0x00000131, 0x00000007,
    0x0004003b, 0x00000093, 0x0000013e, 0x00000007, 0x0004003b, 0x0000014c, 0x0000014d, 0x00000007,
    0x0004003b, 0x00000008, 0x0000015f, 0x00000007, 0x0004003b, 0x00000008, 0x00000161, 0x00000007,
    0x0004003b, 0x00000008, 0x0000016d, 0x00000007, 0x0004003b, 0x00000008, 0x00000183, 0x00000007,
    0x0004003b, 0x00000008, 0x00000189, 0x00000007, 0x0004003b, 0x00000008, 0x00000190, 0x00000007,
    0x0004003d, 0x0000008e, 0x00000091, 0x00000090, 0x0007004f, 0x0000008b, 0x00000092, 0x00000091,
    0x00000091, 0x00000000, 0x00000001, 0x0003003e, 0x0000008d, 0x00000092, 0x0003003e, 0x00000094,
    0x00000095, 0x00050041, 0x0000009c, 0x0000009d, 0x00000099, 0x0000009b, 0x0004003d, 0x00000096,
    0x0000009e, 0x0000009d, 0x000500c7, 0x00000096, 0x000000a0, 0x0000009e, 0x0000009f, 0x000500ab,
    0x0000005c, 0x000000a2, 0x000000a0, 0x000000a1, 0x000300f7, 0x000000a4, 0x00000000, 0x000400fa,
    0x000000a2, 0x000000a3, 0x000000a4, 0x000200f8, 0x000000a3, 0x0004003d, 0x0000008b, 0x000000a6,
    0x0000008d, 0x00050041, 0x000000a8, 0x000000a9, 0x00000099, 0x000000a7, 0x0004003d, 0x0000008e,
    0x000000aa, 0x000000a9, 0x0007004f, 0x0000008b, 0x000000ab, 0x000000aa, 0x000000aa, 0x00000000,
    0x00000001, 0x00050083, 0x0000008b, 0x000000ac, 0x000000a6, 0x000000ab, 0x00050041, 0x000000a8,
    0x000000ad, 0x00000099, 0x000000a7, 0x0004003d, 0x0000008e, 0x000000ae, 0x000000ad, 0x0007004f,
    0x0000008b, 0x000000af, 0x000000ae, 0x000000ae, 0x00000002, 0x00000003, 0x00050088, 0x0000008b,
    0x000000b0, 0x000000ac, 0x000000af, 0x0003003e, 0x000000a5, 0x000000b0, 0x0004003d, 0x0000008b,
    0x000000b1, 0x000000a5, 0x000500be, 0x000000b3, 0x000000b4, 0x000000b1, 0x000000b2, 0x0004009b,
    0x0000005c, 0x000000b5, 0x000000b4, 0x000300f7, 0x000000b7, 0x00000000, 0x000400fa, 0x000000b5,
    0x000000b6, 0x000000b7, 0x000200f8, 0x000000b6, 0x0004003d, 0x0000008b, 0x000000b8, 0x000000a5,
    0x000500bc, 0x000000b3, 0x000000ba, 0x000000b8, 0x000000b9, 0x0004009b, 0x0000005c, 0x000000bb,
    0x000000ba, 0x000200f9, 0x000000b7, 0x000200f8, 0x000000b7, 0x000700f5, 0x0000005c, 0x000000bc,
    0x000000b5, 0x000000a3, 0x000000bb, 0x000000b6, 0x000300f7, 0x000000be, 0x00000000, 0x000400fa,
    0x000000bc, 0x000000bd, 0x000000be, 0x000200f8, 0x000000bd, 0x0004003d, 0x000000c0, 0x000000c3,
    0x000000c2, 0x00050041, 0x000000c5, 0x000000c6, 0x00000099, 0x000000c4, 0x0004003d, 0x0000008b,
    0x000000c7, 0x000000c6, 0x0004003d, 0x0000008b, 0x000000c8, 0x000000a5, 0x00050041, 0x000000c5,
    0x000000ca, 0x00000099, 0x000000c9, 0x0004003d, 0x0000008b, 0x000000cb, 0x000000ca, 0x00050085,
    0x0000008b, 0x000000cc, 0x000000c8, 0x000000cb, 0x00050081, 0x0000008b, 0x000000cd, 0x000000c7,
    0x000000cc, 0x00050057, 0x0000008e, 0x000000ce, 0x000000c3, 0x000000cd, 0x00070050, 0x0000008e,
    0x000000cf, 0x0000001b, 0x0000001b, 0x0000001b, 0x0000001b, 0x00070050, 0x0000008e, 0x000000d0,
    0x0000001c, 0x0000001c, 0x0000001c, 0x0000001c, 0x0008000c, 0x0000008e, 0x000000d1, 0x00000001,
    0x0000002b, 0x000000ce, 0x000000cf, 0x000000d0, 0x0003003e, 0x00000094, 0x000000d1, 0x000200f9,
    0x000000be, 0x000200f8, 0x000000be, 0x000200f9, 0x000000a4, 0x000200f8, 0x000000a4, 0x0003003e,
    0x000000d2, 0x000000d3, 0x00050041, 0x000000d5, 0x000000d6, 0x00000094, 0x000000d4, 0x0004003d,
    0x00000006, 0x000000d7, 0x000000d6, 0x000500ba, 0x0000005c, 0x000000d8, 0x000000d7, 0x0000001b,
    0x000300f7, 0x000000da, 0x00000000, 0x000400fa, 0x000000d8, 0x000000d9, 0x000000da, 0x000200f8,
    0x000000d9, 0x0004003d, 0x0000008e, 0x000000dc, 0x00000094, 0x0008004f, 0x00000007, 0x000000dd,
    0x000000dc, 0x000000dc, 0x00000000, 0x00000001, 0x00000002, 0x00050041, 0x000000d5, 0x000000de,
    0x00000094, 0x000000d4, 0x0004003d, 0x00000006, 0x000000df, 0x000000de, 0x00060050, 0x00000007,
    0x000000e0, 0x000000df, 0x000000df, 0x000000df, 0x00050088, 0x00000007, 0x000000e1, 0x000000dd,
    0x000000e0, 0x00060050, 0x00000007, 0x000000e2, 0x0000001b, 0x0000001b, 0x0000001b, 0x00060050,
    0x00000007, 0x000000e3, 0x0000001c, 0x0000001c, 0x0000001c, 0x0008000c, 0x00000007, 0x000000e4,
    0x00000001, 0x0000002b, 0x000000e1, 0x000000e2, 0x000000e3, 0x0003003e, 0x000000db, 0x000000e4,
    0x00050041, 0x0000009c, 0x000000e5, 0x00000099, 0x0000009b, 0x0004003d, 0x00000096, 0x000000e6,
    0x000000e5, 0x000500c7, 0x00000096, 0x000000e8, 0x000000e6, 0x000000e7, 0x000500ab, 0x0000005c,
    0x000000e9, 0x000000e8, 0x000000a1, 0x000300f7, 0x000000eb, 0x00000000, 0x000400fa, 0x000000e9,
    0x000000ea, 0x000000f2, 0x000200f8, 0x000000ea, 0x0004003d, 0x00000007, 0x000000ed, 0x000000db,
    0x0003003e, 0x000000ec, 0x000000ed, 0x00050039, 0x00000007, 0x000000ee, 0x0000000b, 0x000000ec,
    0x00050041, 0x000000d5, 0x000000ef, 0x00000094, 0x000000d4, 0x0004003d, 0x00000006, 0x000000f0,
    0x000000ef, 0x0005008e, 0x00000007, 0x000000f1, 0x000000ee, 0x000000f0, 0x0003003e, 0x000000d2,
    0x000000f1, 0x000200f9, 0x000000eb, 0x000200f8, 0x000000f2, 0x00050041, 0x0000009c, 0x000000f4,
    0x00000099, 0x0000009b, 0x0004003d, 0x00000096, 0x000000f5, 0x000000f4, 0x000500c7, 0x00000096,
    0x000000f7, 0x000000f5, 0x000000f6, 0x000500ab, 0x0000005c, 0x000000f8, 0x000000f7, 0x000000a1,
    0x000300f7, 0x000000fb, 0x00000000, 0x000400fa, 0x000000f8, 0x000000fa, 0x000000fd, 0x000200f8,
    0x000000fa, 0x0004003d, 0x00000007, 0x000000fc, 0x000000db, 0x0003003e, 0x000000f9, 0x000000fc,
    0x000200f9, 0x000000fb, 0x000200f8, 0x000000fd, 0x0004003d, 0x00000007, 0x000000ff, 0x000000db,
    0x0003003e, 0x000000fe, 0x000000ff, 0x00050039, 0x00000007, 0x00000100, 0x00000011, 0x000000fe,
    0x0003003e, 0x000000f9, 0x00000100, 0x000200f9, 0x000000fb, 0x000200f8, 0x000000fb, 0x0004003d,
    0x00000007, 0x00000101, 0x000000f9, 0x0003003e, 0x000000f3, 0x00000101, 0x0004003d, 0x00000007,
    0x00000110, 0x000000f3, 0x00050091, 0x00000007, 0x00000111, 0x0000010f, 0x00000110, 0x00050041,
    0x00000113, 0x00000114, 0x00000099, 0x00000112, 0x0004003d, 0x00000006, 0x00000115, 0x00000114,
    0x00050041, 0x000000d5, 0x00000116, 0x00000094, 0x000000d4, 0x0004003d, 0x00000006, 0x00000117,
    0x00000116, 0x00050085, 0x00000006, 0x00000118, 0x00000115, 0x00000117, 0x0005008e, 0x00000007,
    0x00000119, 0x00000111, 0x00000118, 0x0003003e, 0x000000d2, 0x00000119, 0x000200f9, 0x000000eb,
    0x000200f8, 0x000000eb, 0x000200f9, 0x000000da, 0x000200f8, 0x000000da, 0x00050041, 0x0000009c,
    0x0000011a, 0x00000099, 0x0000009b, 0x0004003d, 0x00000096, 0x0000011b, 0x0000011a, 0x000500c7,
    0x00000096, 0x0000011d, 0x0000011b, 0x0000011c, 0x000500ab, 0x0000005c, 0x0000011e, 0x0000011d,
    0x000000a1, 0x000300f7, 0x00000120, 0x00000000, 0x000400fa, 0x0000011e, 0x0000011f, 0x00000120,
    0x000200f8, 0x0000011f, 0x00050041, 0x000000d5, 0x00000122, 0x00000094, 0x000000d4, 0x0004003d,
    0x00000006, 0x00000123, 0x00000122, 0x000500ba, 0x0000005c, 0x00000124, 0x00000123, 0x0000001b,
    0x000300f7, 0x00000127, 0x00000000, 0x000400fa, 0x00000124, 0x00000126, 0x0000012d, 0x000200f8,
    0x00000126, 0x0004003d, 0x00000007, 0x00000128, 0x000000d2, 0x00050041, 0x000000d5, 0x00000129,
    0x00000094, 0x000000d4, 0x0004003d, 0x00000006, 0x0000012a, 0x00000129, 0x00060050, 0x00000007,
    0x0000012b, 0x0000012a, 0x0000012a, 0x0000012a, 0x00050088, 0x00000007, 0x0000012c, 0x00000128,
    0x0000012b, 0x0003003e, 0x00000125, 0x0000012c, 0x000200f9, 0x00000127, 0x000200f8, 0x0000012d,
    0x0003003e, 0x00000125, 0x000000d3, 0x000200f9, 0x00000127, 0x000200f8, 0x00000127, 0x0004003d,
    0x00000007, 0x0000012e, 0x00000125, 0x0003003e, 0x00000121, 0x0000012e, 0x0004003d, 0x00000007,
    0x00000132, 0x00000121, 0x0003003e, 0x00000131, 0x00000132, 0x00050039, 0x00000007, 0x00000133,
    0x0000000e, 0x00000131, 0x00050041, 0x000000d5, 0x00000134, 0x00000094, 0x000000d4, 0x0004003d,
    0x00000006, 0x00000135, 0x00000134, 0x0005008e, 0x00000007, 0x00000136, 0x00000133, 0x00000135,
    0x00050041, 0x000000d5, 0x00000137, 0x00000094, 0x000000d4, 0x0004003d, 0x00000006, 0x00000138,
    0x00000137, 0x00050051, 0x00000006, 0x00000139, 0x00000136, 0x00000000, 0x00050051, 0x00000006,
    0x0000013a, 0x00000136, 0x00000001, 0x00050051, 0x00000006, 0x0000013b, 0x00000136, 0x00000002,
    0x00070050, 0x0000008e, 0x0000013c, 0x00000139, 0x0000013a, 0x0000013b, 0x00000138, 0x0003003e,
    0x00000130, 0x0000013c, 0x000100fd, 0x000200f8, 0x00000120, 0x0004003d, 0x000000c0, 0x00000140,
    0x0000013f, 0x0004003d, 0x0000008b, 0x00000141, 0x0000008d, 0x00050041, 0x000000a8, 0x00000143,
    0x00000099, 0x00000142, 0x0004003d, 0x0000008e, 0x00000144, 0x00000143, 0x0007004f, 0x0000008b,
    0x00000145, 0x00000144, 0x00000144, 0x00000000, 0x00000001, 0x00050083, 0x0000008b, 0x00000146,
    0x00000141, 0x00000145, 0x00050041, 0x000000a8, 0x00000147, 0x00000099, 0x00000142, 0x0004003d,
    0x0000008e, 0x00000148, 0x00000147, 0x0007004f, 0x0000008b, 0x00000149, 0x00000148, 0x00000148,
    0x00000002, 0x00000003, 0x00050088, 0x0000008b, 0x0000014a, 0x00000146, 0x00000149, 0x00050057,
    0x0000008e, 0x0000014b, 0x00000140, 0x0000014a, 0x0003003e, 0x0000013e, 0x0000014b, 0x00050041,
    0x0000009c, 0x0000014e, 0x00000099, 0x0000009b, 0x0004003d, 0x00000096, 0x0000014f, 0x0000014e,
    0x000500c7, 0x00000096, 0x00000151, 0x0000014f, 0x00000150, 0x000500ab, 0x0000005c, 0x00000152,
    0x00000151, 0x000000a1, 0x0003003e, 0x0000014d, 0x00000152, 0x0004003d, 0x0000005c, 0x00000153,
    0x0000014d, 0x000400a8, 0x0000005c, 0x00000154, 0x00000153, 0x000300f7, 0x00000156, 0x00000000,
    0x000400fa, 0x00000154, 0x00000155, 0x00000156, 0x000200f8, 0x00000155, 0x00050041, 0x000000d5,
    0x00000157, 0x00000094, 0x000000d4, 0x0004003d, 0x00000006, 0x00000158, 0x00000157, 0x000500bc,
    0x0000005c, 0x00000159, 0x00000158, 0x0000001b, 0x000200f9, 0x00000156, 0x000200f8, 0x00000156,
    0x000700f5, 0x0000005c, 0x0000015a, 0x00000154, 0x00000120, 0x00000159, 0x00000155, 0x000300f7,
    0x0000015c, 0x00000000, 0x000400fa, 0x0000015a, 0x0000015b, 0x0000015c, 0x000200f8, 0x0000015b,
    0x0004003d, 0x0000008e, 0x0000015d, 0x0000013e, 0x0003003e, 0x00000130, 0x0000015d, 0x000100fd,
    0x000200f8, 0x0000015c, 0x0004003d, 0x00000007, 0x00000160, 0x000000d2, 0x0004003d, 0x0000008e,
    0x00000162, 0x0000013e, 0x0008004f, 0x00000007, 0x00000163, 0x00000162, 0x00000162, 0x00000000,
    0x00000001, 0x00000002, 0x0003003e, 0x00000161, 0x00000163, 0x00050039, 0x00000007, 0x00000164,
    0x0000000b, 0x00000161, 0x00050041, 0x000000d5, 0x00000165, 0x00000094, 0x000000d4, 0x0004003d,
    0x00000006, 0x00000166, 0x00000165, 0x00050083, 0x00000006, 0x00000167, 0x0000001c, 0x00000166,
    0x0005008e, 0x00000007, 0x00000168, 0x00000164, 0x00000167, 0x00050081, 0x00000007, 0x00000169,
    0x00000160, 0x00000168, 0x0003003e, 0x0000015f, 0x00000169, 0x0004003d, 0x0000005c, 0x0000016a,
    0x0000014d, 0x000300f7, 0x0000016c, 0x00000000, 0x000400fa, 0x0000016a, 0x0000016b, 0x0000018f,
    0x000200f8, 0x0000016b, 0x0004003d, 0x00000007, 0x0000017b, 0x0000015f, 0x00050091, 0x00000007,
    0x0000017c, 0x0000017a, 0x0000017b, 0x00060050, 0x00000007, 0x0000017d, 0x0000001b, 0x0000001b,
    0x0000001b, 0x0007000c, 0x00000007, 0x0000017e, 0x00000001, 0x00000028, 0x0000017c, 0x0000017d,
    0x00050041, 0x00000113, 0x0000017f, 0x00000099, 0x00000112, 0x0004003d, 0x00000006, 0x00000180,
    0x0000017f, 0x00060050, 0x00000007, 0x00000181, 0x00000180, 0x00000180, 0x00000180, 0x00050088,
    0x00000007, 0x00000182, 0x0000017e, 0x00000181, 0x0003003e, 0x0000016d, 0x00000182, 0x0004003d,
    0x00000007, 0x00000184, 0x0000016d, 0x0003003e, 0x00000183, 0x00000184, 0x00050039, 0x00000007,
    0x00000185, 0x00000017, 0x00000183, 0x00060050, 0x00000007, 0x00000186, 0x0000001b, 0x0000001b,
    0x0000001b, 0x00060050, 0x00000007, 0x00000187, 0x0000001c, 0x0000001c, 0x0000001c, 0x0008000c,
    0x00000007, 0x00000188, 0x00000001, 0x0000002b, 0x00000185, 0x00000186, 0x00000187, 0x0003003e,
    0x00000189, 0x00000188, 0x00050039, 0x00000007, 0x0000018a, 0x00000014, 0x00000189, 0x00050051,
    0x00000006, 0x0000018b, 0x0000018a, 0x00000000, 0x00050051, 0x00000006, 0x0000018c, 0x0000018a,
    0x00000001, 0x00050051, 0x00000006, 0x0000018d, 0x0000018a, 0x00000002, 0x00070050, 0x0000008e,
    0x0000018e, 0x0000018b, 0x0000018c, 0x0000018d, 0x0000001c, 0x0003003e, 0x00000130, 0x0000018e,
    0x000200f9, 0x0000016c, 0x000200f8, 0x0000018f, 0x0004003d, 0x00000007, 0x00000191, 0x0000015f,
    0x0003003e, 0x00000190, 0x00000191, 0x00050039, 0x00000007, 0x00000192, 0x0000000e, 0x00000190,
    0x00050051, 0x00000006, 0x00000193, 0x00000192, 0x00000000, 0x00050051, 0x00000006, 0x00000194,
    0x00000192, 0x00000001, 0x00050051, 0x00000006, 0x00000195, 0x00000192, 0x00000002, 0x00070050,
    0x0000008e, 0x00000196, 0x00000193, 0x00000194, 0x00000195, 0x0000001c, 0x0003003e, 0x00000130,
    0x00000196, 0x000200f9, 0x0000016c, 0x000200f8, 0x0000016c, 0x000100fd, 0x00010038, 0x00050036,
    0x00000007, 0x0000000b, 0x00000000, 0x00000009, 0x00030037, 0x00000008, 0x0000000a, 0x000200f8,
    0x0000000c, 0x0004003b, 0x00000008, 0x00000019, 0x00000007, 0x0004003d, 0x00000007, 0x0000001a,
    0x0000000a, 0x00060050, 0x00000007, 0x0000001d, 0x0000001b, 0x0000001b, 0x0000001b, 0x00060050,
    0x00000007, 0x0000001e, 0x0000001c, 0x0000001c, 0x0000001c, 0x0008000c, 0x00000007, 0x0000001f,
    0x00000001, 0x0000002b, 0x0000001a, 0x0000001d, 0x0000001e, 0x0007000c, 0x00000007, 0x00000022,
    0x00000001, 0x0000001a, 0x0000001f, 0x00000021, 0x0003003e, 0x00000019, 0x00000022, 0x0004003d,
    0x00000007, 0x00000023, 0x00000019, 0x00060050, 0x00000007, 0x00000025, 0x00000024, 0x00000024,
    0x00000024, 0x00050083, 0x00000007, 0x00000026, 0x00000023, 0x00000025, 0x00060050, 0x00000007,
    0x00000027, 0x0000001b, 0x0000001b, 0x0000001b, 0x0007000c, 0x00000007, 0x00000028, 0x00000001,
    0x00000028, 0x00000026, 0x00000027, 0x0004003d, 0x00000007, 0x0000002b, 0x00000019, 0x0005008e,
    0x00000007, 0x0000002c, 0x0000002b, 0x0000002a, 0x00060050, 0x00000007, 0x0000002d, 0x00000029,
    0x00000029, 0x00000029, 0x00050083, 0x00000007, 0x0000002e, 0x0000002d, 0x0000002c, 0x00050088,
    0x00000007, 0x0000002f, 0x00000028, 0x0000002e, 0x0007000c, 0x00000007, 0x00000032, 0x00000001,
    0x0000001a, 0x0000002f, 0x00000031, 0x000200fe, 0x00000032, 0x00010038, 0x00050036, 0x00000007,
    0x0000000e, 0x00000000, 0x00000009, 0x00030037, 0x00000008, 0x0000000d, 0x000200f8, 0x0000000f,
    0x0004003b, 0x00000008, 0x00000035, 0x00000007, 0x0004003d, 0x00000007, 0x00000036, 0x0000000d,
    0x00060050, 0x00000007, 0x00000037, 0x0000001b, 0x0000001b, 0x0000001b, 0x00060050, 0x00000007,
    0x00000038, 0x0000001c, 0x0000001c, 0x0000001c, 0x0008000c, 0x00000007, 0x00000039, 0x00000001,
    0x0000002b, 0x00000036, 0x00000037, 0x00000038, 0x0007000c, 0x00000007, 0x0000003c, 0x00000001,
    0x0000001a, 0x00000039, 0x0000003b, 0x0003003e, 0x00000035, 0x0000003c, 0x0004003d, 0x00000007,
    0x0000003d, 0x00000035, 0x0005008e, 0x00000007, 0x0000003e, 0x0000003d, 0x00000029, 0x00060050,
    0x00000007, 0x0000003f, 0x00000024, 0x00000024, 0x00000024, 0x00050081, 0x00000007, 0x00000040,
    0x0000003f, 0x0000003e, 0x0004003d, 0x00000007, 0x00000041, 0x00000035, 0x0005008e, 0x00000007,
    0x00000042, 0x00000041, 0x0000002a, 0x00060050, 0x00000007, 0x00000043, 0x0000001c, 0x0000001c,
    0x0000001c, 0x00050081, 0x00000007, 0x00000044, 0x00000043, 0x00000042, 0x00050088, 0x00000007,
    0x00000045, 0x00000040, 0x00000044, 0x0007000c, 0x00000007, 0x00000048, 0x00000001, 0x0000001a,
    0x00000045, 0x00000047, 0x000200fe, 0x00000048, 0x00010038, 0x00050036, 0x00000007, 0x00000011,
    0x00000000, 0x00000009, 0x00030037, 0x00000008, 0x00000010, 0x000200f8, 0x00000012, 0x0004003d,
    0x00000007, 0x0000004b, 0x00000010, 0x00060050, 0x00000007, 0x0000004d, 0x0000004c, 0x0000004c,
    0x0000004c, 0x00050081, 0x00000007, 0x0000004e, 0x0000004b, 0x0000004d, 0x00060050, 0x00000007,
    0x00000050, 0x0000004f, 0x0000004f, 0x0000004f, 0x00050088, 0x00000007, 0x00000051, 0x0000004e,
    0x00000050, 0x0007000c, 0x00000007, 0x00000054, 0x00000001, 0x0000001a, 0x00000051, 0x00000053,
    0x0004003d, 0x00000007, 0x00000055, 0x00000010, 0x00060050, 0x00000007, 0x00000057, 0x00000056,
    0x00000056, 0x00000056, 0x00050088, 0x00000007, 0x00000058, 0x00000055, 0x00000057, 0x0004003d,
    0x00000007, 0x00000059, 0x00000010, 0x000500bc, 0x0000005d, 0x0000005e, 0x00000059, 0x0000005b,
    0x000600a9, 0x00000007, 0x0000005f, 0x0000005e, 0x00000058, 0x00000054, 0x000200fe, 0x0000005f,
    0x00010038, 0x00050036, 0x00000007, 0x00000014, 0x00000000, 0x00000009, 0x00030037, 0x00000008,
    0x00000013, 0x000200f8, 0x00000015, 0x0004003d, 0x00000007, 0x00000062, 0x00000013, 0x0007000c,
    0x00000007, 0x00000065, 0x00000001, 0x0000001a, 0x00000062, 0x00000064, 0x0005008e, 0x00000007,
    0x00000066, 0x00000065, 0x0000004f, 0x00060050, 0x00000007, 0x00000067, 0x0000004c, 0x0000004c,
    0x0000004c, 0x00050083, 0x00000007, 0x00000068, 0x00000066, 0x00000067, 0x0004003d, 0x00000007,
    0x00000069, 0x00000013, 0x0005008e, 0x00000007, 0x0000006a, 0x00000069, 0x00000056, 0x0004003d,
    0x00000007, 0x0000006b, 0x00000013, 0x000500bc, 0x0000005d, 0x0000006e, 0x0000006b, 0x0000006d,
    0x000600a9, 0x00000007, 0x0000006f, 0x0000006e, 0x0000006a, 0x00000068, 0x000200fe, 0x0000006f,
    0x00010038, 0x00050036, 0x00000007, 0x00000017, 0x00000000, 0x00000009, 0x00030037, 0x00000008,
    0x00000016, 0x000200f8, 0x00000018, 0x0004003b, 0x00000008, 0x00000072, 0x00000007, 0x0004003d,
    0x00000007, 0x00000075, 0x00000016, 0x00060050, 0x00000007, 0x00000076, 0x00000073, 0x00000073,
    0x00000073, 0x00050083, 0x00000007, 0x00000077, 0x00000075, 0x00000076, 0x0004007f, 0x00000007,
    0x00000078, 0x00000077, 0x00060050, 0x00000007, 0x00000079, 0x00000074, 0x00000074, 0x00000074,
    0x00050088, 0x00000007, 0x0000007a, 0x00000078, 0x00000079, 0x0006000c, 0x00000007, 0x0000007b,
    0x00000001, 0x0000001b, 0x0000007a, 0x00060050, 0x00000007, 0x0000007c, 0x0000001c, 0x0000001c,
    0x0000001c, 0x00050083, 0x00000007, 0x0000007d, 0x0000007c, 0x0000007b, 0x0005008e, 0x00000007,
    0x0000007e, 0x0000007d, 0x00000074, 0x00060050, 0x00000007, 0x0000007f, 0x00000073, 0x00000073,
    0x00000073, 0x00050081, 0x00000007, 0x00000080, 0x0000007f, 0x0000007e, 0x0003003e, 0x00000072,
    0x00000080, 0x0004003d, 0x00000007, 0x00000081, 0x00000072, 0x0004003d, 0x00000007, 0x00000082,
    0x00000016, 0x00060050, 0x00000007, 0x00000083, 0x0000001b, 0x0000001b, 0x0000001b, 0x0007000c,
    0x00000007, 0x00000084, 0x00000001, 0x00000028, 0x00000082, 0x00000083, 0x0004003d, 0x00000007,
    0x00000085, 0x00000016, 0x000500bc, 0x0000005d, 0x00000087, 0x00000085, 0x00000086, 0x000600a9,
    0x00000007, 0x00000088, 0x00000087, 0x00000084, 0x00000081, 0x000200fe, 0x00000088, 0x00010038,
];
