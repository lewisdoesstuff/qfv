//! The lighting stage (Graphite): element-driven `rune-light` global
//! illumination (active Launch CTA, live resolution preview frame, status LED,
//! and warming beam softly light neighboring dark surfaces — no trailing
//! cursor spotlight) plus a startup intro where an all-emissive cursive QFV
//! writes itself onto a full-window frosted Rune Liquid Glass pane before
//! focusing into the workspace.
//!
//! Once the intro finishes (and no shader job is running), the stage stops
//! requesting frames so an idle launcher draws zero frames.

mod gpu;

use rune::compose::{Compositor, Frame, is_glyph};
use rune::render::{Instance, Kind};
use rune_fx::{Fx, FxFrame, FxLayer, FxSlot, LensParams, Rect, Shape, ShimmerParams, rgb};
use rune_light::{Gi, Light, LightRenderer, Prim, Scene as LightScene, Settings, TextPolicy};
use rune_motion::{Animated, Spring};

use crate::theme::{mark_material, mat};
use gpu::{HDR, Res, pass};

/// Total duration of the startup glass + emissive cursive QFV intro, in seconds.
pub const INTRO_SECONDS: f64 = 2.00;

/// The Launch button's corner radius (`ui::cta`), in points.
pub const CTA_RADIUS: f32 = 7.0;

/// What the stage reads from the app.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Cues {
    /// A game runs, or effects are turned down: no shimmer.
    pub calm: bool,
    /// The Launch button can be pressed.
    pub cta_ready: bool,
    /// A shader job runs: a sheen crosses the progress beam.
    pub warming: bool,
    /// Draw the plain window, without lights or effects
    /// (`VICTORY_LAUNCHER_FX=0`).
    pub plain: bool,
    /// Startup cursive-QFV glass intro is active.
    pub intro: bool,
}

/// The app state the stage is attached to.
pub trait Staged: 'static {
    fn cues(&self) -> Cues;
}

pub struct Stage {
    res: Option<Res>,
    animating: bool,
    /// The Launch button's readiness and shader job state, eased.
    cta: Animated<f32>,
    warm: Animated<f32>,
    cued: bool,
}

impl Default for Stage {
    fn default() -> Self {
        Stage {
            res: None,
            animating: false,
            cta: Animated::new(0.0),
            warm: Animated::new(0.0),
            cued: false,
        }
    }
}

/// sRGB hex to linear rgb.
fn lin(h: u32) -> [f32; 3] {
    let c = rune::Color::srgb(h);
    [c.r, c.g, c.b]
}

/// How much a fill glows: nothing for dark Graphite surfaces, full for
/// saturated accents.
fn glow_of(rgb: [f32; 3]) -> f32 {
    let hi = rgb[0].max(rgb[1]).max(rgb[2]);
    ((hi - 0.10) / 0.45).clamp(0.0, 1.0)
}

/// How a marked rect stands on the window (device px) — matte Graphite slabs
/// illuminated by localized emissive elements (like Rune's `Scene::Gi`).
fn prim(ins: &Instance, material: u8, s: f32) -> Option<Prim> {
    if ins.fill[3] < 0.02 {
        return None;
    }
    let a = ins.fill[3].max(1e-4);
    let rgb = [ins.fill[0] / a, ins.fill[1] / a, ins.fill[2] / a];
    let p = Prim::from_rune(ins.rect, ins.radii).albedo(rgb);
    Some(match material {
        mat::CARD => p.raised(2.5 * s).bevel(3.2 * s, 0.7 * s).gloss(0.26, 0.60),
        mat::SLAB => p.raised(1.5 * s).bevel(2.2 * s, 0.5 * s).gloss(0.22, 0.64),
        mat::CONTROL => p
            .on(2.5 * s)
            .raised(1.8 * s)
            .bevel(2.4 * s, 0.7 * s)
            .gloss(0.42, 0.46),
        mat::KNOB => p
            .on(4.0 * s)
            .raised(2.0 * s)
            .bevel(2.4 * s, 0.9 * s)
            .gloss(0.65, 0.32),
        mat::EMISSIVE => {
            let g = glow_of(rgb) * ins.fill[3];
            let p = p
                .on(2.5 * s)
                .raised(1.6 * s)
                .bevel(2.2 * s, 0.7 * s)
                .gloss(0.55, 0.34)
                .emissive([rgb[0] * g * 0.34, rgb[1] * g * 0.34, rgb[2] * g * 0.34]);
            if g > 0.04 { p.unlit() } else { p }
        }
        mat::EMISSIVE_SOFT => {
            let g = glow_of(rgb) * ins.fill[3].max(0.55);
            p.on(1.5 * s).raised(1.0 * s).gloss(0.40, 0.45).emissive([
                rgb[0] * g * 0.42,
                rgb[1] * g * 0.42,
                rgb[2] * g * 0.42,
            ])
        }
        mat::EMISSIVE_LAMP => {
            let g = glow_of(rgb) * ins.fill[3];
            p.on(2.0 * s)
                .raised(1.2 * s)
                .emissive([rgb[0] * g * 1.10, rgb[1] * g * 1.10, rgb[2] * g * 1.10])
                .unlit()
        }
        mat::WELL => p.gloss(0.32, 0.50),
        _ => return None,
    })
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Intro animation curves at time `t` (in seconds, 0..INTRO_SECONDS).
/// Starts already frosted (`glass_presence = 1.0`) at `t = 0.0` so frame 0
/// never flashes an unblurred workspace or complete QFV mark.
struct IntroCurves {
    active: bool,
    /// Full-window frosted glass & Liquid Glass optical presence (1 -> 0).
    glass_presence: f32,
    /// Calligraphic stroke draw progress (0..1.15).
    draw_p: f32,
    /// Gentle diagonal glass sheen position (-0.2..1.35).
    sheen_p: f32,
    /// Overall QFV mark & emissive glow alpha.
    mark_alpha: f32,
    /// Gentle upward settle lift (points) as the mark dissolves.
    lift_pt: f32,
}

fn intro_curves(active: bool, t: f32) -> IntroCurves {
    if !active || t >= INTRO_SECONDS as f32 {
        return IntroCurves {
            active: false,
            glass_presence: 0.0,
            draw_p: 1.2,
            sheen_p: 1.4,
            mark_alpha: 0.0,
            lift_pt: 0.0,
        };
    }
    // Already frosted on frame 0; smoothly un-blurs and un-lenses at the end.
    let exit_glass = 1.0 - smooth(1.42, 1.98, t);
    let exit_mark = 1.0 - smooth(1.40, 1.82, t);

    // Graceful write-on of Q -> F -> V from 0.10s to 1.20s.
    let raw_draw = ((t - 0.10) / 1.10).clamp(0.0, 1.15);
    let draw_eased = if raw_draw <= 1.0 {
        let e = raw_draw * raw_draw * (3.0 - 2.0 * raw_draw);
        raw_draw * 0.45 + e * 0.55
    } else {
        raw_draw
    };
    let sheen_p = -0.20 + ((t - 1.12) / 0.42).clamp(0.0, 1.55);
    let lift_pt = smooth(1.38, 1.82, t) * 10.0;

    IntroCurves {
        active: true,
        glass_presence: exit_glass.clamp(0.0, 1.0),
        draw_p: draw_eased,
        sheen_p,
        mark_alpha: (smooth(0.08, 0.18, t) * exit_mark).clamp(0.0, 1.0),
        lift_pt,
    }
}

impl<S: Staged> Compositor<S> for Stage {
    fn animating(&self) -> bool {
        self.animating
    }

    fn release_gpu(&mut self) {
        self.res = None;
    }

    fn render(&mut self, f: &mut Frame<'_, S>) {
        let cues = f.rt.state.cues();
        if cues.plain {
            self.res = None;
            self.animating = false;
            f.draw_ui();
            return;
        }
        let device_key = f.device_key();
        if self
            .res
            .as_ref()
            .is_none_or(|r| r.device_key != device_key || r.size != f.size || r.format != f.format)
        {
            self.res = None;
            self.res = Some(Res::new(f.device, device_key, f.size, f.format, f.ui));
        }
        f.device.poll(rune_gpu::PollType::Poll).ok();
        let Some(res) = self.res.as_mut() else {
            return;
        };
        let rt = &mut *f.rt;
        let scale = rt.env().scale;
        let now = rt.t;
        let t = now as f32;
        let (w, h) = f.size;
        let (wp, hp) = (w as f32 / scale, h as f32 / scale);
        let vp = Rect::new(0.0, 0.0, wp, hp);
        let rect = |rt: &rune::Runtime<S>, k: &str| {
            rt.presented(k)
                .filter(|(r, a)| r[2] > 0.0 && r[3] > 0.0 && *a > 0.01)
                .map(|(r, a)| (Rect::new(r[0], r[1], r[2], r[3]), a))
        };
        let beam_rect = rect(rt, "beam-fill");
        let intro_mark_rect = rect(rt, "intro-mark");
        let intro = intro_curves(cues.intro, t);
        let mut anim = intro.active;

        // ---- eased cues
        let (cta_to, warm_to) = (
            if cues.cta_ready { 1.0 } else { 0.0 },
            if cues.warming { 1.0 } else { 0.0 },
        );
        if std::mem::replace(&mut self.cued, true) {
            self.cta.animate_to(cta_to, Spring::new(0.55, 0.0), now);
            self.warm.animate_to(warm_to, Spring::new(0.65, 0.0), now);
        } else {
            self.cta.set(cta_to);
            self.warm.set(warm_to);
        }
        anim |= !self.cta.is_settled(now) || !self.warm.is_settled(now);
        let warm_k = self.warm.sample(now).clamp(0.0, 1.0);

        // ---- partition Rune's instances
        let clear = rt.clear_color();
        let paint = rt.paint_buffers_mut();
        let inst = paint.instances;
        let marks = paint.marks;

        let (mut base, mut text, mut top, mut intro_inst) = (
            Vec::with_capacity(inst.len()),
            Vec::<Instance>::new(),
            Vec::<Instance>::new(),
            Vec::<Instance>::new(),
        );
        let mut prims: Vec<Prim> = Vec::new();
        let mut scope = (1.0f32, rune::render::NO_CLIP);
        let mut scopes = Vec::new();
        for (i, ins) in inst.iter().enumerate() {
            let kind = ins.kind();
            if kind == Some(Kind::Layer) {
                scopes.push(scope);
                let layer_opacity = if ins.fill[3].is_finite() {
                    ins.fill[3].clamp(0.0, 1.0)
                } else {
                    1.0
                };
                scope = (scope.0 * layer_opacity, meet(scope.1, ins.clip));
                continue;
            }
            if kind == Some(Kind::LayerEnd) {
                scope = scopes.pop().unwrap_or((1.0, rune::render::NO_CLIP));
                continue;
            }
            let mut flat = *ins;
            flat.scale_opacity(scope.0);
            flat.clip = meet(flat.clip, scope.1);
            let ins = &flat;
            let m = marks.get(i).copied().unwrap_or(0);
            let material = mark_material(m);
            if material == mat::INTRO_MARK {
                intro_inst.push(*ins);
                continue;
            }
            if material == mat::OVERLAY {
                top.push(*ins);
                continue;
            }
            if is_glyph(ins) {
                text.push(*ins);
                continue;
            }
            base.push(*ins);
            if !matches!(kind, Some(Kind::Rect | Kind::Gradient)) {
                continue;
            }
            if let Some(p) = prim(ins, material, scale) {
                prims.push(p);
            }
        }

        // ---- calm studio lighting + element-driven GI (no cursor spotlight)
        let px = |x: f32, y: f32| (x * scale, y * scale);
        let lights = [
            // Overhead cool-daylight studio key from upper-left.
            {
                let (x, y) = px(wp * 0.24, -340.0);
                Light::point(x, y, 580.0 * scale)
                    .color(lin(0xdcecff))
                    .intensity(4.8 * scale * scale)
                    .radius(46.0 * scale)
                    .range(3400.0 * scale)
                    .specular(0.80)
            },
            // Restrained warm studio fill from upper-right.
            {
                let (x, y) = px(wp * 0.86, -290.0);
                Light::point(x, y, 520.0 * scale)
                    .color(lin(0xffe1c4))
                    .intensity(1.9 * scale * scale)
                    .radius(44.0 * scale)
                    .range(3000.0 * scale)
                    .specular(0.65)
            },
            // Subtle cool rim from lower-right toward the inspector & Launch key.
            {
                let (x, y) = px(wp + 310.0, hp * 0.80);
                Light::point(x, y, 360.0 * scale)
                    .color(lin(0x78d2f4))
                    .intensity(2.6 * scale * scale)
                    .radius(30.0 * scale)
                    .range(2800.0 * scale)
                    .specular(0.75)
            },
        ];

        let settings = Settings {
            ambient: [0.92, 0.93, 0.96],
            exposure: 1.0,
            text: TextPolicy {
                floor: 0.94,
                ceiling: 1.15,
                lit: 1.0,
                specular: 0.05,
            },
            // Element-driven GI: active Launch CTA, internal resolution box,
            // status LED, and warming beam softly light neighbouring surfaces.
            gi: Some(Gi {
                strength: 0.72,
                air: 0.08,
                bounce: 0.22,
                absorption: 0.36,
                emission: 1.0,
            }),
            background_gloss: 0.16,
            background_roughness: 0.72,
            contact_ao: 0.36,
            rim: 0.24,
            albedo_floor: 0.04,
            time: t,
            ..Default::default()
        };

        // ---- effect layers (only active warming sheen + intro window glass)
        let mut layers: Vec<FxLayer> = Vec::new();
        let mut slots: Vec<FxSlot> = Vec::new();
        let mut needs_bd: Vec<bool> = Vec::new();
        let mut push = |layer: FxLayer, slot: FxSlot, layers: &mut Vec<FxLayer>| {
            needs_bd.push(layer.fx.needs_backdrop());
            slots.push(slot);
            layers.push(layer.reduced(cues.calm));
        };
        let plain_slot = || FxSlot::default().scale(scale);

        // Live progress beam sheen while shaders are warming.
        if let Some((r, a)) = beam_rect
            && warm_k > 0.003
        {
            push(
                Fx::shimmer(ShimmerParams {
                    color: rgb(0xe4fff8),
                    period: 1.8,
                    band: 26.0,
                    intensity: 0.36,
                    pause: 0.3,
                    ..Default::default()
                })
                .on(Shape::capsule(r.x, r.y, r.w, r.h))
                .over()
                .at(t)
                .opacity(a * warm_k),
                plain_slot(),
                &mut layers,
            );
        }

        // Startup intro: full-window Rune Liquid Glass optical edge refraction
        // over the smooth 2-pass Gaussian frosted glass (no floating inner box).
        if intro.active && intro.glass_presence > 0.003 {
            let angle = -2.35 + intro.draw_p.min(1.0) * 0.75;
            push(
                Fx::lens(LensParams {
                    bevel: 24.0,
                    depth: 14.0,
                    dispersion: 0.16,
                    magnification: 1.015,
                    presence: intro.glass_presence,
                    frost: 0.0,
                    shadow: 0.0,
                    rim: 1.35,
                    light_angle: angle,
                    tint: rgb(0x88ccff),
                    tint_amount: 0.03 * intro.glass_presence,
                    ..Default::default()
                })
                .on(Shape::rounded(vp.x, vp.y, vp.w, vp.h, 0.0))
                .over()
                .at(t),
                plain_slot(),
                &mut layers,
            );
        }

        anim |= warm_k > 0.003 && cues.warming;

        // ---- upload and draw
        let ranges = f.ui.prepare_lists(
            f.device,
            f.queue,
            paint.atlas,
            &[&base, &text, &top, &intro_inst],
            f.size,
        );
        res.fx.prepare_with_encoder(
            f.device,
            f.queue,
            &mut *f.encoder,
            &FxFrame {
                viewport: [w, h],
                scale,
                layers: &layers,
                backdrop: Some(&res.backdrop.view),
                sources: &[],
            },
            &slots,
        );
        let enc = &mut *f.encoder;
        let a = clear[3].max(1e-4);
        {
            let mut p = pass(
                enc,
                &res.base.view,
                Some([clear[0] / a, clear[1] / a, clear[2] / a, 1.0]),
            );
            f.ui.draw_range(&mut p, HDR, ranges[0].clone());
        }
        {
            let mut p = pass(enc, &res.text.view, Some([0.0; 4]));
            f.ui.draw_range(&mut p, HDR, ranges[1].clone());
        }
        if intro.active && !intro_inst.is_empty() {
            let mut p = pass(enc, &res.intro.view, Some([0.0; 4]));
            f.ui.draw_range(&mut p, HDR, ranges[3].clone());
        }
        let light = res
            .light
            .get_or_insert_with(|| LightRenderer::new(f.device, f.queue, w, h, HDR));
        let lit_drawn = light.render(
            f.device,
            f.queue,
            enc,
            &LightScene {
                prims: &prims,
                lights: &lights,
                settings,
                emission: None,
            },
            &res.base.view,
            &res.text.view,
            &res.lit.view,
        );
        f.queue.write_buffer(
            &res.blit_alpha,
            0,
            bytemuck::cast_slice(&[1.0f32, LIT_IS_SRGB, 0.0, 0.0]),
        );
        let mut rp = pass(enc, &res.scene.view, Some(clear)).forget_lifetime();
        if lit_drawn {
            rp.set_pipeline(&res.blit.pipeline);
            rp.set_bind_group(0, &res.blit_bg, &[]);
            rp.draw(0..3, 0..1);
        } else {
            f.ui.draw_range(&mut rp, HDR, ranges[0].clone());
            f.ui.draw_range(&mut rp, HDR, ranges[1].clone());
        }
        // Silky 2-pass Gaussian frosted glass over the entire window during
        // the startup intro (reuses `res.lit` as the intermediate pass).
        if intro.active && intro.glass_presence > 0.003 {
            drop(rp);
            f.queue.write_buffer(
                &res.glass_uniform,
                0,
                bytemuck::cast_slice(&[
                    20.0 * scale * intro.glass_presence,
                    intro.glass_presence,
                    24.0 * scale,
                    intro.sheen_p.clamp(0.0, 1.0),
                    1.0 / (w.max(1) as f32),
                    1.0 / (h.max(1) as f32),
                    intro.mark_alpha,
                    0.0,
                ]),
            );
            {
                let mut p = pass(enc, &res.lit.view, None);
                p.set_pipeline(&res.glass_blur_h.pipeline);
                p.set_bind_group(0, &res.glass_h_bg, &[]);
                p.draw(0..3, 0..1);
            }
            rp = pass(enc, &res.scene.view, None).forget_lifetime();
            rp.set_pipeline(&res.glass_blur_v.pipeline);
            rp.set_bind_group(0, &res.glass_v_bg, &[]);
            rp.draw(0..3, 0..1);
        }
        for i in 0..layers.len() {
            if needs_bd[i] {
                drop(rp);
                enc.copy_texture_to_texture(
                    rune_gpu::TexelCopyTextureInfo {
                        texture: &res.scene.tex,
                        mip_level: 0,
                        origin: rune_gpu::Origin3d::ZERO,
                        aspect: rune_gpu::TextureAspect::All,
                    },
                    rune_gpu::TexelCopyTextureInfo {
                        texture: &res.backdrop.tex,
                        mip_level: 0,
                        origin: rune_gpu::Origin3d::ZERO,
                        aspect: rune_gpu::TextureAspect::All,
                    },
                    rune_gpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                );
                rp = pass(enc, &res.scene.view, None).forget_lifetime();
            }
            res.fx.draw_layer(&mut rp, i);
        }
        // All-emissive cursive QFV line: draw revealed stroke into `res.base`,
        // blur it into an additive emissive halo onto the frosted glass, then
        // composite the crisp luminous stroke on top.
        if intro.active
            && intro.mark_alpha > 0.002
            && !intro_inst.is_empty()
            && let Some((mr, _)) = intro_mark_rect
        {
            drop(rp);
            f.queue.write_buffer(
                &res.intro_uniform,
                0,
                bytemuck::cast_slice(&[
                    mr.x * scale,
                    mr.y * scale,
                    mr.w * scale,
                    mr.h * scale,
                    intro.draw_p,
                    intro.mark_alpha,
                    intro.sheen_p,
                    intro.lift_pt * scale,
                ]),
            );
            {
                let mut p = pass(enc, &res.base.view, Some([0.0; 4]));
                p.set_pipeline(&res.intro_stroke.pipeline);
                p.set_bind_group(0, &res.intro_stroke_bg, &[]);
                p.draw(0..3, 0..1);
            }
            {
                let mut p = pass(enc, &res.lit.view, Some([0.0; 4]));
                p.set_pipeline(&res.glow_blur_h.pipeline);
                p.set_bind_group(0, &res.glow_h_bg, &[]);
                p.draw(0..3, 0..1);
            }
            rp = pass(enc, &res.scene.view, None).forget_lifetime();
            rp.set_pipeline(&res.glow_blur_v.pipeline);
            rp.set_bind_group(0, &res.glow_v_bg, &[]);
            rp.draw(0..3, 0..1);
            rp.set_pipeline(&res.intro_composite.pipeline);
            rp.set_bind_group(0, &res.intro_comp_bg, &[]);
            rp.draw(0..3, 0..1);
        }
        drop(rp);
        {
            let mut p = pass(enc, f.target, Some([0.0, 0.0, 0.0, 1.0]));
            p.set_pipeline(&res.resolve.pipeline);
            p.set_bind_group(0, &res.resolve_bg, &[]);
            p.draw(0..3, 0..1);
            // Menus and tooltips go on the finished frame, in the window's
            // own format.
            f.ui.draw_range(&mut p, f.format, ranges[2].clone());
        }
        self.animating = anim;
    }
}

/// The part two clips (`[x0, y0, x1, y1]`) share.
fn meet(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ]
}

/// Whether rune-light's output in the 16-bit target is sRGB-encoded (1.0)
/// or linear (0.0), for the blit.
const LIT_IS_SRGB: f32 = 1.0;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::hex;

    #[test]
    fn only_bright_fills_glow() {
        for dark in [
            hex::BASE,
            hex::BASE_DEEP,
            hex::CARD,
            hex::CONTROL,
            hex::INPUT,
        ] {
            assert_eq!(glow_of(lin(dark)), 0.0, "{dark:06x}");
        }
        for bright in [hex::ACCENT, hex::LAGOON, hex::SUCCESS, hex::CAUTION] {
            assert_eq!(glow_of(lin(bright)), 1.0, "{bright:06x}");
        }
        let mid = glow_of([0.3, 0.05, 0.2]);
        assert!(mid > 0.0 && mid < 1.0);
    }

    #[test]
    fn a_layer_clips_what_is_inside_it() {
        let page = [0.0, 74.0, 780.0, 478.0];
        assert_eq!(meet(rune::render::NO_CLIP, page), page);
        assert_eq!(
            meet([400.0, 500.0, 700.0, 530.0], page),
            [400.0, 500.0, 700.0, 478.0]
        );
    }

    #[test]
    fn intro_starts_frosted_and_settles() {
        let start = intro_curves(true, 0.0);
        assert!(start.active);
        assert_eq!(start.glass_presence, 1.0);
        assert_eq!(start.draw_p, 0.0);
        assert_eq!(start.mark_alpha, 0.0);

        let mid = intro_curves(true, 0.65);
        assert!(mid.active);
        assert_eq!(mid.glass_presence, 1.0);
        assert!(mid.draw_p > 0.3 && mid.draw_p < 0.8);
        assert_eq!(mid.mark_alpha, 1.0);

        let end = intro_curves(true, INTRO_SECONDS as f32);
        assert!(!end.active);
        assert_eq!(end.glass_presence, 0.0);
        assert_eq!(end.mark_alpha, 0.0);
    }
}
