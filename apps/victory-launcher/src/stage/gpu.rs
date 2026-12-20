//! GPU resources for the lighting stage: the render targets, the blit and
//! the resolve.
//!
//! After `examples/cursed-settings/src/gfx/gpu.rs` of anomalyco/rune (MIT,
//! rev 236a3623bb42), without its frame timer and node layer.

use rune::compose::DeviceKey;
use rune_fx::{FxOptions, FxRenderer};
use rune_light::LightRenderer;

/// Everything is drawn in linear light at 16 bits and dithered once, at the
/// resolve.
pub(super) const HDR: rune_gpu::TextureFormat = rune_gpu::TextureFormat::Rgba16Float;

pub(super) struct Tex {
    pub(super) tex: rune_gpu::Texture,
    pub(super) view: rune_gpu::TextureView,
}

fn tex(
    device: &rune_gpu::Device,
    label: &str,
    size: (u32, u32),
    usage: rune_gpu::TextureUsages,
) -> Tex {
    let tex = device.create_texture(&rune_gpu::TextureDescriptor {
        label: Some(label),
        size: rune_gpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: rune_gpu::TextureDimension::D2,
        format: HDR,
        usage,
        view_formats: &[],
    });
    let view = tex.create_view(&Default::default());
    Tex { tex, view }
}

const SHADERS: &str = r#"
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<uniform> alpha: vec4f;

struct V { @builtin(position) pos: vec4f }

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> V {
    let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
    var o: V;
    o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}
fn u01(n: u32) -> f32 { return f32(pcg(n) >> 8u) * (1.0 / 16777216.0); }
fn to_srgb(c: vec3f) -> vec3f {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3f(0.0)), vec3f(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3f(0.0031308));
}
fn from_srgb(c: vec3f) -> vec3f {
    let lo = c / 12.92;
    let hi = pow((max(c, vec3f(0.0)) + 0.055) / 1.055, vec3f(2.4));
    return select(hi, lo, c <= vec3f(0.04045));
}
fn dithered(pos: vec2f) -> vec3f {
    let ip = vec2u(pos);
    let c = textureLoad(src, vec2i(ip), 0);
    let n = u01(ip.x + pcg(ip.y)) + u01(ip.x * 7919u + pcg(ip.y + 104729u)) - 1.0;
    return clamp(to_srgb(clamp(c.rgb, vec3f(0.0), vec3f(1.0))) + vec3f(n / 255.0), vec3f(0.0), vec3f(1.0));
}

// Linear HDR scene -> 8-bit target with TPDF dither, once.
@fragment
fn fs_resolve_srgb(in: V) -> @location(0) vec4f { return vec4f(from_srgb(dithered(in.pos.xy)), 1.0); }
@fragment
fn fs_resolve_unorm(in: V) -> @location(0) vec4f { return vec4f(dithered(in.pos.xy), 1.0); }

// The lit window over the scene (alpha.y = 1: the source is sRGB-encoded).
@fragment
fn fs_blit(in: V) -> @location(0) vec4f {
    let c = textureLoad(src, vec2i(in.pos.xy), 0);
    let rgb = select(c.rgb, from_srgb(c.rgb), alpha.y > 0.5);
    return vec4f(rgb * alpha.x, alpha.x);
}
"#;

pub(super) struct Fullscreen {
    pub(super) pipeline: rune_gpu::RenderPipeline,
    bgl: rune_gpu::BindGroupLayout,
}

fn fullscreen(
    device: &rune_gpu::Device,
    module: &rune_gpu::ShaderModule,
    entry: &str,
    format: rune_gpu::TextureFormat,
    blend: Option<rune_gpu::BlendState>,
) -> Fullscreen {
    let bgl = device.create_bind_group_layout(&rune_gpu::BindGroupLayoutDescriptor {
        label: Some(entry),
        entries: &[
            rune_gpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: rune_gpu::ShaderStages::FRAGMENT,
                ty: rune_gpu::BindingType::Texture {
                    sample_type: rune_gpu::TextureSampleType::Float { filterable: false },
                    view_dimension: rune_gpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            rune_gpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: rune_gpu::ShaderStages::FRAGMENT,
                ty: rune_gpu::BindingType::Buffer {
                    ty: rune_gpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let layout = device.create_pipeline_layout(&rune_gpu::PipelineLayoutDescriptor {
        label: Some(entry),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&rune_gpu::RenderPipelineDescriptor {
        label: Some(entry),
        layout: Some(&layout),
        vertex: rune_gpu::VertexState {
            module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(rune_gpu::FragmentState {
            module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            targets: &[Some(rune_gpu::ColorTargetState {
                format,
                blend,
                write_mask: rune_gpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    });
    Fullscreen { pipeline, bgl }
}

pub(super) struct Res {
    pub(super) device_key: DeviceKey,
    pub(super) size: (u32, u32),
    pub(super) format: rune_gpu::TextureFormat,
    /// The frame in linear light: the lit window, the effects, the menus.
    pub(super) scene: Tex,
    /// The scene as it was before an effect that reads what is behind it.
    pub(super) backdrop: Tex,
    /// The window without its text: what the lights fall on.
    pub(super) base: Tex,
    /// The glyphs alone.
    pub(super) text: Tex,
    /// rune-light's output.
    pub(super) lit: Tex,
    pub(super) light: Option<LightRenderer>,
    pub(super) fx: FxRenderer,
    pub(super) resolve: Fullscreen,
    pub(super) blit: Fullscreen,
    pub(super) resolve_bg: rune_gpu::BindGroup,
    pub(super) blit_bg: rune_gpu::BindGroup,
    pub(super) blit_alpha: rune_gpu::Buffer,
}

impl Res {
    pub(super) fn new(
        device: &rune_gpu::Device,
        device_key: DeviceKey,
        size: (u32, u32),
        format: rune_gpu::TextureFormat,
        ui: &mut rune::render::Renderer,
    ) -> Res {
        use rune_gpu::TextureUsages as U;
        ui.add_format(device, HDR);
        let rt = U::RENDER_ATTACHMENT | U::TEXTURE_BINDING;
        let scene = tex(device, "launcher scene", size, rt | U::COPY_SRC);
        let backdrop = tex(
            device,
            "launcher backdrop",
            size,
            U::TEXTURE_BINDING | U::COPY_DST,
        );
        let base = tex(device, "launcher base", size, rt);
        let text = tex(device, "launcher text", size, rt);
        let lit = tex(device, "launcher lit", size, rt);
        let module = device.create_shader_module(rune_gpu::ShaderModuleDescriptor {
            label: Some("launcher stage"),
            source: rune_gpu::ShaderSource::Wgsl(SHADERS.into()),
        });
        let resolve = fullscreen(
            device,
            &module,
            if format.is_srgb() {
                "fs_resolve_srgb"
            } else {
                "fs_resolve_unorm"
            },
            format,
            None,
        );
        let blit = fullscreen(
            device,
            &module,
            "fs_blit",
            HDR,
            Some(rune_gpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
        );
        let blit_alpha = device.create_buffer(&rune_gpu::BufferDescriptor {
            label: Some("launcher blit alpha"),
            size: 16,
            usage: rune_gpu::BufferUsages::UNIFORM | rune_gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = |f: &Fullscreen, v: &rune_gpu::TextureView| {
            device.create_bind_group(&rune_gpu::BindGroupDescriptor {
                label: None,
                layout: &f.bgl,
                entries: &[
                    rune_gpu::BindGroupEntry {
                        binding: 0,
                        resource: rune_gpu::BindingResource::TextureView(v),
                    },
                    rune_gpu::BindGroupEntry {
                        binding: 1,
                        resource: blit_alpha.as_entire_binding(),
                    },
                ],
            })
        };
        let resolve_bg = bind(&resolve, &scene.view);
        let blit_bg = bind(&blit, &lit.view);
        Res {
            device_key,
            size,
            format,
            light: None,
            fx: FxRenderer::new(device, HDR, FxOptions { dither: false }),
            scene,
            backdrop,
            base,
            text,
            lit,
            resolve,
            blit,
            resolve_bg,
            blit_bg,
            blit_alpha,
        }
    }
}

pub(super) fn pass<'e>(
    enc: &'e mut rune_gpu::CommandEncoder,
    view: &'e rune_gpu::TextureView,
    clear: Option<[f32; 4]>,
) -> rune_gpu::RenderPass<'e> {
    let load = clear.map_or(rune_gpu::LoadOp::Load, |c| {
        rune_gpu::LoadOp::Clear(rune_gpu::Color {
            r: c[0] as f64,
            g: c[1] as f64,
            b: c[2] as f64,
            a: c[3] as f64,
        })
    });
    enc.begin_render_pass(&rune_gpu::RenderPassDescriptor {
        label: Some("launcher stage"),
        color_attachments: &[Some(rune_gpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: rune_gpu::Operations {
                load,
                store: rune_gpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}
