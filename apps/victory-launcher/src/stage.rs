//! The lighting stage (Graphite): disciplined studio lighting over matte
//! charcoal surfaces, a softly lit recessed resolution well, subtle satin
//! control bevels, and an Apple-"hello"-style startup intro where cursive QFV
//! writes itself across a refractive Rune glass plaque before optically
//! un-lensing into the workspace.
//!
//! Nothing here moves by itself for long: once the intro finishes and the
//! pointer rests, the stage stops requesting frames so an idle launcher draws
//! zero frames.

mod gpu;

use rune::compose::{Compositor, Frame, is_glyph};
use rune::render::{Instance, Kind};
use rune_fx::{Fx, FxFrame, FxLayer, FxSlot, LensParams, Rect, Shape, ShimmerParams, rgb};
use rune_light::{Gi, Light, LightRenderer, Prim, Scene as LightScene, Settings, TextPolicy};
use rune_motion::{Animated, Spring, Vec2};

use crate::theme::{mark_material, mat};
use gpu::{HDR, Res, pass};

/// How long subtle lights keep drifting after the last movement, in seconds.
const DRIFT_SECONDS: f64 = 6.0;

/// Total duration of the startup glass + cursive QFV intro, in seconds.
pub const INTRO_SECONDS: f64 = 1.65;

/// The Launch button's corner radius (`ui::cta`), in points.
pub const CTA_RADIUS: f32 = 7.0;

/// What the stage reads from the app.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Cues {
    /// A game runs, or effects are turned down: no drift, no shimmer.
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
    /// The pointer light's position (points) and strength.
    torch: Animated<Vec2>,
    torch_on: Animated<f32>,
    torch_seen: bool,
    last_pointer: Option<(f32, f32)>,
    /// A fingerprint of the frame's instances: the content moved when it
    /// changes.
    last_print: u64,
    /// Rune's clock at the last movement.
    stirred: f64,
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
            torch: Animated::new(Vec2 { x: 0.0, y: 0.0 }),
            torch_on: Animated::new(0.0),
            torch_seen: false,
            last_pointer: None,
            last_print: 0,
            stirred: 0.0,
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

/// How much a fill glows: nothing for dark Graphite surfaces, restrained lift
/// for saturated accents.
fn glow_of(rgb: [f32; 3]) -> f32 {
    let hi = rgb[0].max(rgb[1]).max(rgb[2]);
    ((hi - 0.10) / 0.45).clamp(0.0, 1.0)
}

/// How a marked rect stands on the window (device px) — sleek matte Graphite
/// elevations rather than thick glossy glass pillows.
fn prim(ins: &Instance, material: u8, s: f32) -> Option<Prim> {
    if ins.fill[3] < 0.02 {
        return None;
    }
    let a = ins.fill[3].max(1e-4);
    let rgb = [ins.fill[0] / a, ins.fill[1] / a, ins.fill[2] / a];
    let p = Prim::from_rune(ins.rect, ins.radii).albedo(rgb);
    Some(match material {
        mat::CARD => p.raised(2.5 * s).bevel(3.2 * s, 0.7 * s).gloss(0.24, 0.62),
        mat::SLAB => p.raised(1.5 * s).bevel(2.2 * s, 0.5 * s).gloss(0.20, 0.66),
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
                .emissive([rgb[0] * g * 0.13, rgb[1] * g * 0.13, rgb[2] * g * 0.13]);
            if g > 0.04 { p.unlit() } else { p }
        }
        mat::WELL => p.gloss(0.28, 0.54),
        _ => return None,
    })
}

/// A cheap fingerprint of the instances' places and colours.
fn fingerprint(inst: &[Instance]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ inst.len() as u64;
    for i in inst {
        for v in i.rect.iter().chain(i.fill.iter()) {
            h = (h ^ v.to_bits() as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Approximate UV position of the calligraphic pen tip along Q -> F -> V
/// (`draw_p` in 0..1) so a real `rune-light` point light tracks the stroke.
fn qfv_pen_uv(draw_p: f32) -> (f32, f32) {
    const KNOTS: &[(f32, f32, f32)] = &[
        (0.00, 0.328, 0.111),
        (0.08, 0.149, 0.174),
        (0.16, 0.079, 0.629),
        (0.24, 0.261, 0.663),
        (0.32, 0.373, 0.208),
        (0.33, 0.016, 0.833),
        (0.45, 0.346, 0.862),
        (0.47, 0.454, 0.079),
        (0.56, 0.691, 0.066),
        (0.57, 0.538, 0.126),
        (0.68, 0.409, 0.773),
        (0.69, 0.422, 0.401),
        (0.76, 0.612, 0.382),
        (0.78, 0.738, 0.050),
        (0.89, 0.752, 0.765),
        (1.00, 0.975, 0.077),
    ];
    let p = draw_p.clamp(0.0, 1.0);
    for w in KNOTS.windows(2) {
        let (t0, x0, y0) = w[0];
        let (t1, x1, y1) = w[1];
        if p <= t1 {
            let f = if t1 > t0 { (p - t0) / (t1 - t0) } else { 0.0 };
            return (x0 + (x1 - x0) * f, y0 + (y1 - y0) * f);
        }
    }
    (0.975, 0.077)
}

/// Intro animation curves at time `t` (in seconds, 0..INTRO_SECONDS).
struct IntroCurves {
    active: bool,
    /// Full-window frosted glass & Liquid Glass optical presence (0..1).
    glass_presence: f32,
    /// Calligraphic stroke draw progress (0..1.18 so final stroke settles).
    draw_p: f32,
    /// Final diagonal glass sheen position (-0.2..1.35).
    sheen_p: f32,
    /// Overall QFV mark alpha.
    mark_alpha: f32,
    /// Gentle upward settle lift (points) as the mark dissolves.
    lift_pt: f32,
    /// Moving pen-tip light strength (0..1).
    pen_light: f32,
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
            pen_light: 0.0,
        };
    }
    let enter = smooth(0.0, 0.22, t);
    let exit_glass = 1.0 - smooth(1.06, 1.62, t);
    let exit_mark = 1.0 - smooth(1.10, 1.46, t);

    // Smooth ease-in-out write-on of Q -> F -> V from 0.08s to 0.98s.
    let raw_draw = ((t - 0.08) / 0.90).clamp(0.0, 1.15);
    let draw_eased = if raw_draw <= 1.0 {
        let e = raw_draw * raw_draw * (3.0 - 2.0 * raw_draw);
        raw_draw * 0.45 + e * 0.55
    } else {
        raw_draw
    };
    let sheen_p = -0.20 + ((t - 0.88) / 0.38).clamp(0.0, 1.55);
    let pen_light = smooth(0.06, 0.16, t) * (1.0 - smooth(0.92, 1.16, t));
    let lift_pt = smooth(1.08, 1.48, t) * 12.0;

    IntroCurves {
        active: true,
        glass_presence: (enter * exit_glass).clamp(0.0, 1.0),
        draw_p: draw_eased,
        sheen_p,
        mark_alpha: (smooth(0.04, 0.14, t) * exit_mark).clamp(0.0, 1.0),
        lift_pt,
        pen_light,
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
        let pointer = rt.pointer();
        let rect = |rt: &rune::Runtime<S>, k: &str| {
            rt.presented(k)
                .filter(|(r, a)| r[2] > 0.0 && r[3] > 0.0 && *a > 0.01)
                .map(|(r, a)| (Rect::new(r[0], r[1], r[2], r[3]), a))
        };
        let cta_rect = rect(rt, "cta");
        let beam_rect = rect(rt, "beam-fill");
        let res_well_rect = rect(rt, "res-well");
        let intro_mark_rect = rect(rt, "intro-mark");
        let intro = intro_curves(cues.intro, t);
        let mut anim = intro.active;

        // ---- pointer light and eased cues
        let moved = std::mem::replace(&mut self.last_pointer, pointer) != pointer;
        if let Some((x, y)) = pointer {
            let to = Vec2 { x, y };
            if self.torch_seen {
                self.torch.animate_to(to, Spring::new(0.38, 0.0), now);
            } else {
                self.torch.set(to);
                self.torch_seen = true;
            }
            self.torch_on.animate_to(1.0, Spring::new(0.45, 0.0), now);
        } else {
            self.torch_on.animate_to(0.0, Spring::new(0.85, 0.0), now);
        }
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
        anim |= !self.torch.is_settled(now)
            || !self.torch_on.is_settled(now)
            || !self.cta.is_settled(now)
            || !self.warm.is_settled(now);
        let torch = self.torch.sample(now);
        let torch_on = self.torch_on.sample(now).clamp(0.0, 1.0);
        let cta_k = self.cta.sample(now).clamp(0.0, 1.0);
        let warm_k = self.warm.sample(now).clamp(0.0, 1.0);

        // ---- partition Rune's instances
        let clear = rt.clear_color();
        let paint = rt.paint_buffers_mut();
        let inst = paint.instances;
        let marks = paint.marks;
        let print = fingerprint(inst);
        let content_moved = std::mem::replace(&mut self.last_print, print) != print;
        if moved || content_moved || now < 0.05 {
            self.stirred = now;
        }
        let since = (now - self.stirred) as f32;
        let drift = if cues.calm {
            0.0
        } else {
            1.0 - smooth(DRIFT_SECONDS as f32 * 0.65, DRIFT_SECONDS as f32, since)
        };
        anim |= drift > 0.0 && !cues.calm;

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

        // ---- Graphite studio lights (device px)
        let px = |x: f32, y: f32| (x * scale, y * scale);
        let sway = |speed: f32, phase: f32| (t * speed + phase).sin() * drift;
        let mut lights: Vec<Light> = Vec::with_capacity(5);
        {
            // Soft cool studio key light from upper-left.
            let (x, y) = px(
                wp * 0.24 + sway(0.18, 0.0) * wp * 0.03,
                -340.0 + sway(0.14, 1.1) * 14.0,
            );
            lights.push(
                Light::point(x, y, 580.0 * scale)
                    .color(lin(0xdcecff))
                    .intensity(5.2 * scale * scale)
                    .radius(42.0 * scale)
                    .range(3400.0 * scale)
                    .specular(0.85),
            );
            // Restrained warm studio fill from upper-right (avoids sterile grey).
            let (x, y) = px(wp * 0.86 + sway(0.13, 2.3) * wp * 0.03, -290.0);
            lights.push(
                Light::point(x, y, 520.0 * scale)
                    .color(lin(0xffe1c4))
                    .intensity(2.1 * scale * scale)
                    .radius(40.0 * scale)
                    .range(3000.0 * scale)
                    .specular(0.70),
            );
            // Subtle sky-teal accent rim from lower-right toward the inspector & CTA.
            let (x, y) = px(wp + 310.0, hp * 0.80 + sway(0.16, 4.0) * hp * 0.04);
            lights.push(
                Light::point(x, y, 360.0 * scale)
                    .color(lin(0x78d2f4))
                    .intensity(3.4 * scale * scale)
                    .radius(28.0 * scale)
                    .range(2800.0 * scale)
                    .specular(0.85),
            );
        }
        // Moving specular light tracking the calligraphic pen tip during intro!
        if intro.active
            && intro.pen_light > 0.005
            && let Some((mr, _)) = intro_mark_rect
        {
            let (pu, pv) = qfv_pen_uv(intro.draw_p);
            let (x, y) = px(mr.x + mr.w * pu, mr.y + mr.h * pv);
            lights.push(
                Light::point(x, y, 120.0 * scale)
                    .color(lin(0x9cdbff))
                    .intensity(1.85 * scale * scale * intro.pen_light)
                    .radius(14.0 * scale)
                    .range(920.0 * scale)
                    .specular(1.8),
            );
        } else if torch_on > 0.003 {
            let (x, y) = px(torch.x, torch.y - 6.0);
            lights.push(
                Light::point(x, y, 108.0 * scale)
                    .color(lin(0xe8f4ff))
                    .intensity(0.24 * scale * scale)
                    .radius(10.0 * scale)
                    .range(520.0 * scale)
                    .specular(1.25)
                    .scaled(torch_on),
            );
        }

        let settings = Settings {
            ambient: [0.95, 0.96, 0.98],
            exposure: 1.0,
            text: TextPolicy {
                floor: 0.94,
                ceiling: 1.15,
                lit: 1.0,
                specular: 0.05,
            },
            gi: Some(Gi {
                strength: 0.42,
                air: 0.06,
                bounce: 0.14,
                absorption: 0.45,
                emission: 0.75,
            }),
            background_gloss: 0.16,
            background_roughness: 0.72,
            contact_ao: 0.34,
            rim: 0.22,
            albedo_floor: 0.04,
            time: t,
            ..Default::default()
        };

        // ---- effect layers (all over the lit Graphite scene)
        let mut layers: Vec<FxLayer> = Vec::new();
        let mut slots: Vec<FxSlot> = Vec::new();
        let mut needs_bd: Vec<bool> = Vec::new();
        let mut push = |layer: FxLayer, slot: FxSlot, layers: &mut Vec<FxLayer>| {
            needs_bd.push(layer.fx.needs_backdrop());
            slots.push(slot);
            layers.push(layer.reduced(cues.calm));
        };
        let plain_slot = || FxSlot::default().scale(scale);

        // Subtle satin sheen inside the live resolution diagram well on motion.
        if let Some((r, a)) = res_well_rect
            && !intro.active
            && drift > 0.0
        {
            push(
                Fx::shimmer(ShimmerParams {
                    color: rgb(0xb8e4ff),
                    period: 5.5,
                    band: 40.0,
                    intensity: 0.10,
                    pause: 1.2,
                    feather: 8.0,
                    ..Default::default()
                })
                .on(Shape::rounded(
                    r.x,
                    r.y,
                    r.w,
                    r.h,
                    crate::ui::widgets::R_CONTROL,
                ))
                .over()
                .at(t)
                .opacity(a * drift),
                plain_slot(),
                &mut layers,
            );
        }

        // Subtle satin reflection on the Launch key when ready.
        if let Some((r, a)) = cta_rect
            && !intro.active
            && cta_k > 0.003
            && drift > 0.0
        {
            push(
                Fx::shimmer(ShimmerParams {
                    color: rgb(0xeaf7ff),
                    period: 4.8,
                    band: 42.0,
                    intensity: 0.20,
                    pause: 0.9,
                    feather: 5.0,
                    ..Default::default()
                })
                .on(Shape::rounded(r.x, r.y, r.w, r.h, CTA_RADIUS))
                .over()
                .at(t)
                .opacity(a * cta_k * drift),
                plain_slot(),
                &mut layers,
            );
        }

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
        // layered over the smooth 2-pass Gaussian frosted glass (no inner box).
        if intro.active && intro.glass_presence > 0.003 {
            let angle = -2.35 + intro.draw_p.min(1.0) * 1.1;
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

        for l in &layers {
            anim |= !cues.calm && (drift > 0.0 || intro.active) && l.is_animating();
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
            let (pen_x, pen_y) = if let Some((mr, _)) = intro_mark_rect {
                let (pu, pv) = qfv_pen_uv(intro.draw_p);
                ((mr.x + mr.w * pu) * scale, (mr.y + mr.h * pv) * scale)
            } else {
                (w as f32 * 0.5, h as f32 * 0.5)
            };
            f.queue.write_buffer(
                &res.glass_uniform,
                0,
                bytemuck::cast_slice(&[
                    20.0 * scale * intro.glass_presence,
                    intro.glass_presence,
                    intro.pen_light,
                    intro.sheen_p.clamp(0.0, 1.0),
                    pen_x,
                    pen_y,
                    1.0 / (w.max(1) as f32),
                    1.0 / (h.max(1) as f32),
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
        // Composite the Apple-"hello" calligraphic QFV stroke over the glass plaque.
        if intro.active
            && intro.mark_alpha > 0.002
            && !intro_inst.is_empty()
            && let Some((mr, _)) = intro_mark_rect
        {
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
            rp.set_pipeline(&res.intro_draw.pipeline);
            rp.set_bind_group(0, &res.intro_bg, &[]);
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
    fn the_drift_eases_out() {
        let end = DRIFT_SECONDS as f32;
        assert_eq!(smooth(end * 0.65, end, 0.0), 0.0);
        assert_eq!(smooth(end * 0.65, end, end), 1.0);
        let mid = smooth(end * 0.65, end, end * 0.82);
        assert!(mid > 0.2 && mid < 0.8);
    }

    #[test]
    fn intro_curves_progress_and_settle() {
        let mid = intro_curves(true, 0.55);
        assert!(mid.active);
        assert!(mid.glass_presence > 0.9);
        assert!(mid.draw_p > 0.3 && mid.draw_p < 0.8);
        assert!(mid.pen_light > 0.5);

        let end = intro_curves(true, INTRO_SECONDS as f32);
        assert!(!end.active);
        assert_eq!(end.glass_presence, 0.0);
        assert_eq!(end.mark_alpha, 0.0);
    }
}
