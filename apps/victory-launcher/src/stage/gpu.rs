//! GPU resources for the lighting stage: the render targets, the blit, the
//! full-window frosted glass blur, the all-emissive Apple-"hello"-style
//! cursive QFV calligraphic intro passes, and the resolve.
//!
//! After `examples/cursed-settings/src/gfx/gpu.rs` of anomalyco/rune (MIT,
//! rev 236a3623bb42), extended with the frosted glass and emissive QFV passes.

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

// ---- Full-window silky frosted glass blur + emissive bloom ----
// gu.params = (glass_radius_px, presence, glow_radius_px, sheen_p)
// gu.extra  = (inv_w, inv_h, glow_strength, 0.0)
struct GlassUniform {
    params: vec4f,
    extra: vec4f,
}
@group(0) @binding(0) var glass_src: texture_2d<f32>;
@group(0) @binding(1) var<uniform> gu: GlassUniform;

fn load_clamped(p: vec2f, dim: vec2i) -> vec4f {
    let ip = clamp(vec2i(round(p)), vec2i(0, 0), dim - vec2i(1, 1));
    return textureLoad(glass_src, ip, 0);
}

@fragment
fn fs_glass_blur_h(in: V) -> @location(0) vec4f {
    let dim = vec2i(textureDimensions(glass_src));
    let r = gu.params.x;
    if (r <= 0.25) {
        return vec4f(load_clamped(in.pos.xy, dim).rgb, 1.0);
    }
    var acc = vec3f(0.0);
    var wsum = 0.0;
    for (var i = -12; i <= 12; i = i + 1) {
        let f = f32(i) / 12.0;
        let w = exp(-2.6 * f * f);
        acc += load_clamped(in.pos.xy + vec2f(f * r, 0.0), dim).rgb * w;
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
        acc = load_clamped(in.pos.xy, dim).rgb;
        wsum = 1.0;
    } else {
        for (var i = -12; i <= 12; i = i + 1) {
            let f = f32(i) / 12.0;
            let w = exp(-2.6 * f * f);
            acc += load_clamped(in.pos.xy + vec2f(0.0, f * r), dim).rgb * w;
            wsum += w;
        }
    }
    var rgb = acc / wsum;

    // Calm dark-graphite frosted glass tint + subtle diagonal pane sheen.
    let uv = in.pos.xy * gu.extra.xy;
    let frost_tint = vec3f(0.032, 0.044, 0.056);
    rgb = mix(rgb, frost_tint, 0.48 * presence);

    let diag = uv.x * 0.72 + uv.y * 0.28;
    let pane_sheen = exp(-pow((diag - (0.30 + gu.params.w * 0.28)) / 0.24, 2.0));
    rgb += vec3f(0.09, 0.14, 0.19) * pane_sheen * 0.18 * presence;

    return vec4f(rgb, 1.0);
}

// Separable Gaussian bloom of the revealed QFV stroke: every drawn pixel
// radiates soft cobalt-pearl light onto the frosted glass behind it.
@fragment
fn fs_glow_blur_h(in: V) -> @location(0) vec4f {
    let dim = vec2i(textureDimensions(glass_src));
    let r = gu.params.z;
    var acc = vec4f(0.0);
    var wsum = 0.0;
    for (var i = -12; i <= 12; i = i + 1) {
        let f = f32(i) / 12.0;
        let w = exp(-2.4 * f * f);
        acc += load_clamped(in.pos.xy + vec2f(f * r, 0.0), dim) * w;
        wsum += w;
    }
    return acc / wsum;
}

@fragment
fn fs_glow_blur_v(in: V) -> @location(0) vec4f {
    let dim = vec2i(textureDimensions(glass_src));
    let r = gu.params.z;
    var wide = vec4f(0.0);
    var tight = vec4f(0.0);
    var w_wide = 0.0;
    var w_tight = 0.0;
    for (var i = -12; i <= 12; i = i + 1) {
        let f = f32(i) / 12.0;
        let s = load_clamped(in.pos.xy + vec2f(0.0, f * r), dim);
        let ww = exp(-2.2 * f * f);
        let wt = exp(-10.5 * f * f);
        wide += s * ww;
        tight += s * wt;
        w_wide += ww;
        w_tight += wt;
    }
    let broad = wide / w_wide;
    let near = tight / w_tight;
    let k = gu.extra.z;
    // Cool sky-cobalt outer aura + soft pearl-blue inner halo around every
    // drawn stroke segment.
    let halo = vec3f(0.20, 0.56, 0.92) * broad.a * 0.62 * k
        + vec3f(0.55, 0.82, 1.00) * near.a * 0.52 * k;
    return vec4f(halo, 0.0);
}

// ---- Startup Apple-"hello"-style cursive QFV calligraphic reveal ----
// iu.rect = (x0, y0, w, h) in device px
// iu.anim = (draw_p, alpha, sheen_p, lift_px)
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

// Writes the revealed calligraphic portion of QFV (premultiplied HDR) into
// `res.base`, which feeds both the emissive line bloom and final foreground.
@fragment
fn fs_intro_stroke(in: V) -> @location(0) vec4f {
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
    if (g.a <= 0.002) {
        return vec4f(0.0);
    }
    let uv = (sample_pos - iu.rect.xy) / max(iu.rect.zw, vec2f(1.0));
    let t_pix = qfv_stroke_time(uv);
    let draw_p = iu.anim.x;

    let reveal = smoothstep(t_pix - 0.024, t_pix + 0.044, draw_p);
    if (reveal <= 0.001) {
        return vec4f(0.0);
    }

    // Gentle diagonal reflection gliding across the completed emissive mark.
    let sheen_p = iu.anim.z;
    let diag = uv.x * 0.78 + uv.y * 0.22;
    let sheen = exp(-pow((diag - sheen_p) / 0.14, 2.0))
        * smoothstep(0.0, 0.15, sheen_p)
        * (1.0 - smoothstep(0.95, 1.25, sheen_p));

    // Luminous white-pearl emissive stroke with a refined cobalt-teal tint.
    let pearl = vec3f(0.98, 0.99, 1.00);
    let sky = vec3f(0.45, 0.80, 1.00);
    let teal = vec3f(0.36, 0.88, 0.84);
    let ink = mix(pearl, mix(sky, teal, uv.x), 0.14 + 0.06 * uv.y)
        + vec3f(0.35, 0.45, 0.55) * sheen;

    let a = g.a * reveal * alpha_all;
    return vec4f(ink * a, a);
}

// Composites the crisp emissive QFV foreground (`res.base`) onto the glass.
@fragment
fn fs_intro_composite(in: V) -> @location(0) vec4f {
    return textureLoad(src, vec2i(in.pos.xy), 0);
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
    /// The window without its text: what the lights fall on (also reused for
    /// the revealed intro stroke after `LightRenderer` finishes).
    pub(super) base: Tex,
    /// The glyphs alone.
    pub(super) text: Tex,
    /// Dedicated target holding only the centered intro QFV glyph.
    pub(super) intro: Tex,
    /// rune-light's output (also reused as horizontal blur intermediate).
    pub(super) lit: Tex,
    pub(super) light: Option<LightRenderer>,
    pub(super) fx: FxRenderer,
    pub(super) resolve: Fullscreen,
    pub(super) blit: Fullscreen,
    pub(super) glass_blur_h: Fullscreen,
    pub(super) glass_blur_v: Fullscreen,
    pub(super) glow_blur_h: Fullscreen,
    pub(super) glow_blur_v: Fullscreen,
    pub(super) intro_stroke: Fullscreen,
    pub(super) intro_composite: Fullscreen,
    pub(super) resolve_bg: rune_gpu::BindGroup,
    pub(super) blit_bg: rune_gpu::BindGroup,
    pub(super) glass_h_bg: rune_gpu::BindGroup,
    pub(super) glass_v_bg: rune_gpu::BindGroup,
    pub(super) glow_h_bg: rune_gpu::BindGroup,
    pub(super) glow_v_bg: rune_gpu::BindGroup,
    pub(super) intro_stroke_bg: rune_gpu::BindGroup,
    pub(super) intro_comp_bg: rune_gpu::BindGroup,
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
        let additive = rune_gpu::BlendState {
            color: rune_gpu::BlendComponent {
                src_factor: rune_gpu::BlendFactor::One,
                dst_factor: rune_gpu::BlendFactor::One,
                operation: rune_gpu::BlendOperation::Add,
            },
            alpha: rune_gpu::BlendComponent {
                src_factor: rune_gpu::BlendFactor::Zero,
                dst_factor: rune_gpu::BlendFactor::One,
                operation: rune_gpu::BlendOperation::Add,
            },
        };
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
        let glow_blur_h = fullscreen(device, &module, "fs_glow_blur_h", HDR, None);
        let glow_blur_v = fullscreen(device, &module, "fs_glow_blur_v", HDR, Some(additive));
        let intro_stroke = fullscreen(device, &module, "fs_intro_stroke", HDR, None);
        let intro_composite = fullscreen(
            device,
            &module,
            "fs_intro_composite",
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
        let glow_h_bg = bind(&glow_blur_h, &base.view, &glass_uniform);
        let glow_v_bg = bind(&glow_blur_v, &lit.view, &glass_uniform);
        let intro_stroke_bg = bind(&intro_stroke, &intro.view, &intro_uniform);
        let intro_comp_bg = bind(&intro_composite, &base.view, &blit_alpha);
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
            glow_blur_h,
            glow_blur_v,
            intro_stroke,
            intro_composite,
            resolve_bg,
            blit_bg,
            glass_h_bg,
            glass_v_bg,
            glow_h_bg,
            glow_v_bg,
            intro_stroke_bg,
            intro_comp_bg,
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
