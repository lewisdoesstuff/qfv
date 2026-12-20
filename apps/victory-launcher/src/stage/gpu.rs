//! GPU resources for the lighting stage: the render targets, the blit, the
//! Apple-"hello"-style cursive QFV calligraphic intro pass, and the resolve.
//!
//! After `examples/cursed-settings/src/gfx/gpu.rs` of anomalyco/rune (MIT,
//! rev 236a3623bb42), extended with the intro glyph reveal pass.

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
@group(0) @binding(1) var<uniform> params: vec4f;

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

// The lit window over the scene (params.y = 1: the source is sRGB-encoded).
@fragment
fn fs_blit(in: V) -> @location(0) vec4f {
    let c = textureLoad(src, vec2i(in.pos.xy), 0);
    let rgb = select(c.rgb, from_srgb(c.rgb), params.y > 0.5);
    return vec4f(rgb * params.x, params.x);
}

// ---- Full-window silky frosted glass blur + pen-tip light ----
// glass.params = (radius_px, presence, pen_light, sheen_p)
// glass.pen    = (pen_x_px, pen_y_px, inv_w, inv_h)
struct GlassUniform {
    params: vec4f,
    pen: vec4f,
}
@group(0) @binding(0) var glass_src: texture_2d<f32>;
@group(0) @binding(1) var<uniform> gu: GlassUniform;

fn load_clamped(p: vec2f, dim: vec2i) -> vec3f {
    let ip = clamp(vec2i(round(p)), vec2i(0, 0), dim - vec2i(1, 1));
    return textureLoad(glass_src, ip, 0).rgb;
}

@fragment
fn fs_glass_blur_h(in: V) -> @location(0) vec4f {
    let dim = vec2i(textureDimensions(glass_src));
    let r = gu.params.x;
    if (r <= 0.25) {
        return vec4f(load_clamped(in.pos.xy, dim), 1.0);
    }
    var acc = vec3f(0.0);
    var wsum = 0.0;
    for (var i = -12; i <= 12; i = i + 1) {
        let f = f32(i) / 12.0;
        let w = exp(-2.6 * f * f);
        acc += load_clamped(in.pos.xy + vec2f(f * r, 0.0), dim) * w;
        wsum += w;
    }
    return vec4f(acc / wsum, 1.0);
}

@fragment
fn fs_glass_blur_v(in: V) -> @location(0) vec4f {
    let dim = vec2i(textureDimensions(glass_src));
    let r = gu.params.x;
    let presence = gu.params.y;
    var acc = vec3f(0.0);
    var wsum = 0.0;
    if (r <= 0.25) {
        acc = load_clamped(in.pos.xy, dim);
        wsum = 1.0;
    } else {
        for (var i = -12; i <= 12; i = i + 1) {
            let f = f32(i) / 12.0;
            let w = exp(-2.6 * f * f);
            acc += load_clamped(in.pos.xy + vec2f(0.0, f * r), dim) * w;
            wsum += w;
        }
    }
    var rgb = acc / wsum;

    // Cool-graphite frosted glass tint + subtle diagonal studio reflection.
    let uv = in.pos.xy * gu.pen.zw;
    let frost_tint = vec3f(0.036, 0.052, 0.068);
    rgb = mix(rgb, frost_tint, 0.44 * presence);

    // Gentle glass pane sheen sweeping diagonally across the whole window.
    let diag = uv.x * 0.72 + uv.y * 0.28;
    let pane_sheen = exp(-pow((diag - (0.28 + gu.params.w * 0.35)) / 0.22, 2.0));
    rgb += vec3f(0.11, 0.17, 0.23) * pane_sheen * 0.20 * presence;

    // Soft sky-cobalt luminous bloom on the frosted glass right behind the
    // moving calligraphic pen tip as Q -> F -> V writes on.
    let d_pen = length((in.pos.xy - gu.pen.xy) * gu.pen.w);
    let pen_halo = exp(-d_pen * d_pen * 18.0) * gu.params.z * presence;
    let pen_core = exp(-d_pen * d_pen * 90.0) * gu.params.z * presence;
    rgb += vec3f(0.12, 0.34, 0.56) * pen_halo * 0.36;
    rgb += vec3f(0.30, 0.58, 0.84) * pen_core * 0.22;

    return vec4f(rgb, 1.0);
}

// ---- Startup Apple-"hello"-style cursive QFV calligraphic reveal ----
// params2:
//   rect = (x0, y0, w, h) in device px
//   anim = (draw_p, alpha, sheen_p, lift_px)
struct IntroUniform {
    rect: vec4f,
    anim: vec4f,
}
@group(0) @binding(0) var intro_tex: texture_2d<f32>;
@group(0) @binding(1) var<uniform> iu: IntroUniform;

fn seg_proj(p: vec2f, a: vec2f, b: vec2f) -> vec2f {
    // Aspect-corrected distance so QFV's ~1.956:1 box is isotropic.
    let asp = vec2f(1.956, 1.0);
    let pa = (p - a) * asp;
    let ba = (b - a) * asp;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    let d = length(pa - ba * h);
    return vec2f(d, h);
}

// Ordered calligraphic stroke segments for Kaushan Script "Q", "F", "V"
// in normalized [0, 1] x [0, 1] UV of QFV's viewBox (28 -760 2021 1033).
fn qfv_stroke_time(uv: vec2f) -> f32 {
    var segs_a = array<vec2f, 20>(
        // Q oval (counter-clockwise from upper-right)
        vec2f(0.342, 0.118), vec2f(0.238, 0.058), vec2f(0.149, 0.174), vec2f(0.093, 0.387),
        vec2f(0.079, 0.629), vec2f(0.149, 0.745), vec2f(0.261, 0.663), vec2f(0.340, 0.460),
        // Q bottom flourish (left to right)
        vec2f(0.016, 0.833), vec2f(0.083, 0.757), vec2f(0.182, 0.811), vec2f(0.281, 0.915),
        // F top bar
        vec2f(0.454, 0.079), vec2f(0.570, 0.075),
        // F stem
        vec2f(0.538, 0.126), vec2f(0.488, 0.382), vec2f(0.442, 0.605),
        // F mid bar
        vec2f(0.422, 0.401),
        // V downstroke + upstroke
        vec2f(0.738, 0.050), vec2f(0.764, 0.757)
    );
    var segs_b = array<vec2f, 20>(
        vec2f(0.238, 0.058), vec2f(0.149, 0.174), vec2f(0.093, 0.387), vec2f(0.079, 0.629),
        vec2f(0.149, 0.745), vec2f(0.261, 0.663), vec2f(0.340, 0.460), vec2f(0.373, 0.208),
        vec2f(0.083, 0.757), vec2f(0.182, 0.811), vec2f(0.281, 0.915), vec2f(0.346, 0.862),
        vec2f(0.570, 0.075), vec2f(0.708, 0.062),
        vec2f(0.488, 0.382), vec2f(0.442, 0.605), vec2f(0.409, 0.773),
        vec2f(0.612, 0.382),
        vec2f(0.752, 0.765), vec2f(0.975, 0.077)
    );
    var t0 = array<f32, 20>(
        0.00, 0.04, 0.08, 0.12, 0.16, 0.20, 0.24, 0.28,
        0.33, 0.36, 0.39, 0.42,
        0.47, 0.52,
        0.57, 0.61, 0.65,
        0.69,
        0.78, 0.89
    );
    var t1 = array<f32, 20>(
        0.04, 0.08, 0.12, 0.16, 0.20, 0.24, 0.28, 0.32,
        0.36, 0.39, 0.42, 0.45,
        0.52, 0.56,
        0.61, 0.65, 0.68,
        0.76,
        0.89, 1.00
    );

    var best_d = 1e9;
    var best_t = 0.0;
    for (var i = 0u; i < 20u; i = i + 1u) {
        let r = seg_proj(uv, segs_a[i], segs_b[i]);
        if (r.x < best_d) {
            best_d = r.x;
            best_t = mix(t0[i], t1[i], r.y);
        }
    }
    return best_t;
}

@fragment
fn fs_intro_qfv(in: V) -> @location(0) vec4f {
    let alpha_all = iu.anim.y;
    if (alpha_all <= 0.001) {
        return vec4f(0.0);
    }
    let sample_pos = vec2f(in.pos.x, in.pos.y + iu.anim.w);
    let dim = vec2f(textureDimensions(intro_tex));
    if (sample_pos.x < 0.0 || sample_pos.y < 0.0 || sample_pos.x >= dim.x || sample_pos.y >= dim.y) {
        return vec4f(0.0);
    }
    let g = textureLoad(intro_tex, vec2i(sample_pos), 0);
    // Soft shadow offset slightly below-right so the cursive QFV sits cleanly
    // on top of the frosted glass pane.
    let sh_pos = sample_pos - vec2f(2.0, 4.0);
    let g_sh = select(
        vec4f(0.0),
        textureLoad(intro_tex, vec2i(sh_pos), 0),
        sh_pos.x >= 0.0 && sh_pos.y >= 0.0 && sh_pos.x < dim.x && sh_pos.y < dim.y,
    );
    if (g.a <= 0.002 && g_sh.a <= 0.002) {
        return vec4f(0.0);
    }
    let uv = (sample_pos - iu.rect.xy) / max(iu.rect.zw, vec2f(1.0));
    let t_pix = qfv_stroke_time(uv);
    let draw_p = iu.anim.x;

    // Smooth calligraphic brush edge.
    let reveal = smoothstep(t_pix - 0.022, t_pix + 0.042, draw_p);
    if (reveal <= 0.001) {
        return vec4f(0.0);
    }

    // Luminous pen-tip highlight traveling just behind the writing edge.
    let dt = draw_p - t_pix;
    let tip = exp(-pow((dt - 0.015) / 0.058, 2.0))
        * smoothstep(0.0, 0.06, draw_p)
        * (1.0 - smoothstep(0.96, 1.12, draw_p));

    // Finishing glass sheen gliding diagonally across the completed mark.
    let sheen_p = iu.anim.z;
    let diag = uv.x * 0.78 + uv.y * 0.22;
    let sheen = exp(-pow((diag - sheen_p) / 0.12, 2.0))
        * smoothstep(0.0, 0.15, sheen_p)
        * (1.0 - smoothstep(0.95, 1.25, sheen_p));

    // Crisp luminous white-pearl ink with subtle sky-teal edge tint.
    let pearl = vec3f(0.94, 0.96, 0.99);
    let sky = vec3f(0.36, 0.76, 1.00);
    let teal = vec3f(0.28, 0.84, 0.78);
    let base_ink = mix(pearl, mix(sky, teal, uv.x), 0.12 + 0.08 * uv.y);
    let lit_ink = base_ink
        + mix(sky, vec3f(1.0, 0.98, 0.94), 0.60) * tip * 0.90
        + vec3f(0.88, 0.96, 1.0) * sheen * 0.70;

    let sh_a = g_sh.a * reveal * alpha_all * 0.34;
    let fg_a = g.a * reveal * alpha_all;
    let out_a = fg_a + sh_a * (1.0 - fg_a);
    let out_rgb = lit_ink * fg_a + vec3f(0.01, 0.02, 0.03) * sh_a * (1.0 - fg_a);
    return vec4f(out_rgb, out_a);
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
    /// Dedicated target holding only the centered intro QFV glyph.
    pub(super) intro: Tex,
    /// rune-light's output.
    pub(super) lit: Tex,
    pub(super) light: Option<LightRenderer>,
    pub(super) fx: FxRenderer,
    pub(super) resolve: Fullscreen,
    pub(super) blit: Fullscreen,
    pub(super) glass_blur_h: Fullscreen,
    pub(super) glass_blur_v: Fullscreen,
    pub(super) intro_draw: Fullscreen,
    pub(super) resolve_bg: rune_gpu::BindGroup,
    pub(super) blit_bg: rune_gpu::BindGroup,
    pub(super) glass_h_bg: rune_gpu::BindGroup,
    pub(super) glass_v_bg: rune_gpu::BindGroup,
    pub(super) intro_bg: rune_gpu::BindGroup,
    pub(super) blit_alpha: rune_gpu::Buffer,
    pub(super) glass_uniform: rune_gpu::Buffer,
    pub(super) intro_uniform: rune_gpu::Buffer,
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
        let intro = tex(device, "launcher intro", size, rt);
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
        let glass_blur_h = fullscreen(device, &module, "fs_glass_blur_h", HDR, None);
        let glass_blur_v = fullscreen(device, &module, "fs_glass_blur_v", HDR, None);
        let intro_draw = fullscreen(
            device,
            &module,
            "fs_intro_qfv",
            HDR,
            Some(rune_gpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
        );
        let blit_alpha = device.create_buffer(&rune_gpu::BufferDescriptor {
            label: Some("launcher blit alpha"),
            size: 16,
            usage: rune_gpu::BufferUsages::UNIFORM | rune_gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let glass_uniform = device.create_buffer(&rune_gpu::BufferDescriptor {
            label: Some("launcher glass uniform"),
            size: 32,
            usage: rune_gpu::BufferUsages::UNIFORM | rune_gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let intro_uniform = device.create_buffer(&rune_gpu::BufferDescriptor {
            label: Some("launcher intro uniform"),
            size: 32,
            usage: rune_gpu::BufferUsages::UNIFORM | rune_gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = |f: &Fullscreen, v: &rune_gpu::TextureView, buf: &rune_gpu::Buffer| {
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
                        resource: buf.as_entire_binding(),
                    },
                ],
            })
        };
        let resolve_bg = bind(&resolve, &scene.view, &blit_alpha);
        let blit_bg = bind(&blit, &lit.view, &blit_alpha);
        let glass_h_bg = bind(&glass_blur_h, &scene.view, &glass_uniform);
        let glass_v_bg = bind(&glass_blur_v, &lit.view, &glass_uniform);
        let intro_bg = bind(&intro_draw, &intro.view, &intro_uniform);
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
            intro,
            lit,
            resolve,
            blit,
            glass_blur_h,
            glass_blur_v,
            intro_draw,
            resolve_bg,
            blit_bg,
            glass_h_bg,
            glass_v_bg,
            intro_bg,
            blit_alpha,
            glass_uniform,
            intro_uniform,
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
