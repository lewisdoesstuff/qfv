//! The lighting stage: Rune lays the window out as usual; this draws it.
//!
//! Every frame the window's rectangles become a lit scene (rune-light): the
//! cards and controls stand on the window as short bevelled slabs (by their
//! `El::mark`, `theme::mat`), and three lights fall on them: the sun, low on
//! the upper left; its coral afterglow on the upper right; the water's cool
//! light from the lower right. A fourth, faint, follows the pointer. What is
//! lit in the accent (a switch that is on, the progress beam, the Launch
//! button) is a light source too and tints the surfaces beside it. There
//! are no halos: the only light is the light the scene computes.
//!
//! Effect layers (rune-fx) are few: the dusk under everything, and a sheen
//! that crosses the progress beam while a shader job runs and the Launch
//! button while the lights move. The frame is resolved once, dithered.
//!
//! Nothing here moves by itself for long: the lights drift for a few seconds
//! after the pointer or the window's content last moved and then come to
//! rest, and they hold still while a game runs, so an idle launcher draws no
//! frames.
//!
//! The shape of the compositor is `examples/cursed-settings/src/gfx.rs` of
//! anomalyco/rune (MIT, rev 236a3623bb42).

mod gpu;

use rune::compose::{Compositor, Frame, is_glyph};
use rune::render::{Instance, Kind};
use rune_fx::{
    Fx, FxFrame, FxLayer, FxSlot, MeshGradientParams, Rect, Shape, ShimmerParams, Stops, rgb,
};
use rune_light::{Gi, Light, LightRenderer, Prim, Scene as LightScene, Settings, TextPolicy};
use rune_motion::{Animated, Spring, Vec2};

use crate::theme::{mark_material, mat};
use gpu::{HDR, Res, pass};

/// How long the lights keep drifting after the last movement, in seconds
/// (they ease to rest over the last third).
const DRIFT_SECONDS: f64 = 9.0;

/// What the stage reads from the app.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Cues {
    /// A game runs, or effects are turned down: no drift, no flowing metal.
    pub calm: bool,
    /// The Launch button can be pressed.
    pub cta_ready: bool,
    /// A shader job runs: a sheen crosses the beam.
    pub warming: bool,
    /// Draw the plain window, without lights or effects
    /// (`VICTORY_LAUNCHER_FX=0`).
    pub plain: bool,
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
    /// The Launch button's readiness, eased.
    cta: Animated<f32>,
    warm: Animated<f32>,
    /// The two cues have been read once.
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

/// How much a fill glows: nothing for the dark surfaces, all for a
/// saturated accent. Rune springs colours, so a switch turning off cools
/// through this instead of cutting.
fn glow_of(rgb: [f32; 3]) -> f32 {
    let hi = rgb[0].max(rgb[1]).max(rgb[2]);
    ((hi - 0.10) / 0.45).clamp(0.0, 1.0)
}

/// How a marked rect stands on the window (device px).
fn prim(ins: &Instance, material: u8, s: f32) -> Option<Prim> {
    if ins.fill[3] < 0.02 {
        return None;
    }
    let a = ins.fill[3].max(1e-4);
    let rgb = [ins.fill[0] / a, ins.fill[1] / a, ins.fill[2] / a];
    let p = Prim::from_rune(ins.rect, ins.radii).albedo(rgb);
    Some(match material {
        mat::CARD => p.raised(6.0 * s).bevel(7.0 * s, 1.7 * s).gloss(0.5, 0.42),
        mat::SLAB => p.raised(3.5 * s).bevel(5.0 * s, 1.2 * s).gloss(0.42, 0.5),
        mat::CONTROL => p
            .on(6.0 * s)
            .raised(2.5 * s)
            .bevel(3.5 * s, 1.1 * s)
            .gloss(0.6, 0.36),
        mat::KNOB => p
            .on(8.5 * s)
            .raised(2.5 * s)
            .bevel(3.0 * s, 1.3 * s)
            .gloss(0.78, 0.26),
        mat::EMISSIVE => {
            let g = glow_of(rgb) * ins.fill[3];
            let p = p
                .on(6.0 * s)
                .raised(1.5 * s)
                .bevel(2.0 * s, 0.6 * s)
                .gloss(0.5, 0.4)
                .emissive([rgb[0] * g * 0.22, rgb[1] * g * 0.22, rgb[2] * g * 0.22]);
            if g > 0.04 { p.unlit() } else { p }
        }
        mat::WELL => p.gloss(0.2, 0.7),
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
        let mut anim = false;

        // ---- what moves by itself: the pointer's light and two eased cues
        let moved = std::mem::replace(&mut self.last_pointer, pointer) != pointer;
        if let Some((x, y)) = pointer {
            let to = Vec2 { x, y };
            if self.torch_seen {
                self.torch.animate_to(to, Spring::new(0.42, 0.0), now);
            } else {
                self.torch.set(to);
                self.torch_seen = true;
            }
            self.torch_on.animate_to(1.0, Spring::new(0.5, 0.0), now);
        } else {
            self.torch_on.animate_to(0.0, Spring::new(0.9, 0.0), now);
        }
        let (cta_to, warm_to) = (
            if cues.cta_ready { 1.0 } else { 0.0 },
            if cues.warming { 1.0 } else { 0.0 },
        );
        if std::mem::replace(&mut self.cued, true) {
            self.cta.animate_to(cta_to, Spring::new(0.6, 0.0), now);
            self.warm.animate_to(warm_to, Spring::new(0.7, 0.0), now);
        } else {
            // The first frame shows things as they are.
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
        // The drift's strength: full for two thirds of its time, then down.
        let since = (now - self.stirred) as f32;
        let drift = if cues.calm {
            0.0
        } else {
            1.0 - smooth(DRIFT_SECONDS as f32 * 0.66, DRIFT_SECONDS as f32, since)
        };
        anim |= drift > 0.0 && !cues.calm;

        let (mut base, mut text, mut top) = (
            Vec::with_capacity(inst.len()),
            Vec::<Instance>::new(),
            Vec::<Instance>::new(),
        );
        let mut prims: Vec<Prim> = Vec::new();
        // Layers are flattened, as cursed-settings does: the lighting splits
        // glyphs from their backgrounds, so a layer cannot be composited
        // whole. Its opacity and its clip go to what is inside it (a layer's
        // contents carry no clip of their own: a menu button's label inside
        // the scrolled page would otherwise be drawn over the dock).
        let mut scope = (1.0f32, rune::render::NO_CLIP);
        let mut scopes = Vec::new();
        for (i, ins) in inst.iter().enumerate() {
            // (`kind()`, not the raw field: inside a scroll view it also
            // carries the view's tag.)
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
            if material == mat::OVERLAY {
                top.push(*ins);
                continue;
            }
            if is_glyph(ins) {
                text.push(*ins);
                continue;
            }
            base.push(*ins);
            // A rect, or one with a gradient over it.
            if !matches!(kind, Some(Kind::Rect | Kind::Gradient)) {
                continue;
            }
            if let Some(p) = prim(ins, material, scale) {
                prims.push(p);
            }
        }

        // ---- lights (device px)
        let px = |x: f32, y: f32| (x * scale, y * scale);
        let sway = |speed: f32, phase: f32| (t * speed + phase).sin() * drift;
        let mut lights: Vec<Light> = Vec::with_capacity(4);
        // A light's strength is its irradiance 200 device px away, falling
        // with the square of the distance: the three that light the whole
        // window stand high and are strong, the pointer's is near and weak.
        {
            // The sun, low over the header's left.
            let (x, y) = px(
                wp * 0.18 + sway(0.21, 0.0) * wp * 0.05,
                -300.0 + sway(0.17, 1.3) * 20.0,
            );
            lights.push(
                Light::point(x, y, 520.0 * scale)
                    .color(lin(0xffc79a))
                    .intensity(8.0 * scale * scale)
                    .radius(34.0 * scale)
                    .range(3200.0 * scale)
                    .specular(1.3),
            );
            // Its afterglow, further right.
            let (x, y) = px(wp * 0.82 + sway(0.15, 2.1) * wp * 0.06, -280.0);
            lights.push(
                Light::point(x, y, 460.0 * scale)
                    .color(lin(0xffa39a))
                    .intensity(3.2 * scale * scale)
                    .radius(36.0 * scale)
                    .range(3000.0 * scale)
                    .specular(1.1),
            );
            // The water: a cool rim from the lower right.
            let (x, y) = px(wp + 300.0, hp * 0.84 + sway(0.19, 4.0) * hp * 0.05);
            lights.push(
                Light::point(x, y, 330.0 * scale)
                    .color(lin(0x8fd3e6))
                    .intensity(5.0 * scale * scale)
                    .radius(24.0 * scale)
                    .range(3000.0 * scale)
                    .specular(1.0),
            );
        }
        if torch_on > 0.003 {
            let (x, y) = px(torch.x, torch.y - 6.0);
            lights.push(
                Light::point(x, y, 96.0 * scale)
                    .color([1.0, 0.92, 0.86])
                    .intensity(0.34 * scale * scale)
                    .radius(9.0 * scale)
                    .range(620.0 * scale)
                    .specular(1.6)
                    .scaled(torch_on),
            );
        }
        let settings = Settings {
            ambient: [0.92, 0.92, 0.98],
            exposure: 1.0,
            text: TextPolicy {
                floor: 0.92,
                ceiling: 1.22,
                lit: 1.0,
                specular: 0.08,
            },
            gi: Some(Gi {
                strength: 0.7,
                air: 0.10,
                bounce: 0.2,
                absorption: 0.4,
                emission: 1.0,
            }),
            background_gloss: 0.34,
            background_roughness: 0.6,
            contact_ao: 0.42,
            rim: 0.34,
            albedo_floor: 0.045,
            time: t,
            ..Default::default()
        };

        // ---- effect layers: the dusk goes below the window's rects, the rest over the lit frame
        let mut layers: Vec<FxLayer> = Vec::new();
        let mut slots: Vec<FxSlot> = Vec::new();
        let mut needs_bd: Vec<bool> = Vec::new();
        let mut push = |layer: FxLayer, slot: FxSlot, layers: &mut Vec<FxLayer>| {
            needs_bd.push(layer.fx.needs_backdrop());
            slots.push(slot);
            layers.push(layer.reduced(cues.calm));
        };
        let plain_slot = || FxSlot::default().scale(scale);
        // The dusk: a slow gradient the whole window stands on.
        push(
            Fx::fill(MeshGradientParams {
                colors: Stops::hex(&[0x0a0c19, 0x111532, 0x2a1836, 0x0c1a33, 0x1a1430]),
                drift: 0.10,
                speed: 0.10,
                sharpness: 1.35,
                warp: 0.42,
                ..MeshGradientParams::dusk()
            })
            .on(Shape::rounded(vp.x, vp.y, vp.w, vp.h, 0.0))
            .at(t),
            plain_slot(),
            &mut layers,
        );
        // Everything after the dusk goes over the lit frame.
        let under = 1;
        if let Some((r, a)) = cta_rect
            && cta_k > 0.003
            && drift > 0.0
        {
            // Light slides across the Launch button while the lights move.
            push(
                Fx::shimmer(ShimmerParams {
                    color: rgb(0xfff4e2),
                    period: 4.2,
                    band: 44.0,
                    intensity: 0.26,
                    pause: 0.6,
                    feather: 4.0,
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
        if let Some((r, a)) = beam_rect
            && warm_k > 0.003
        {
            // A sheen crosses the beam while the job runs.
            push(
                Fx::shimmer(ShimmerParams {
                    color: rgb(0xfff1dc),
                    period: 1.8,
                    band: 26.0,
                    intensity: 0.42,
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
        for l in &layers {
            anim |= !cues.calm && drift > 0.0 && l.is_animating();
        }
        // The beam's sheen keeps moving while a shader job runs.
        anim |= warm_k > 0.003 && cues.warming;

        // ---- upload and draw
        let ranges = f.ui.prepare_lists(
            f.device,
            f.queue,
            paint.atlas,
            &[&base, &text, &top],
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
            for i in 0..under {
                res.fx.draw_layer(&mut p, i);
            }
            f.ui.draw_range(&mut p, HDR, ranges[0].clone());
        }
        {
            let mut p = pass(enc, &res.text.view, Some([0.0; 4]));
            f.ui.draw_range(&mut p, HDR, ranges[1].clone());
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
        for i in under..layers.len() {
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
        drop(rp);
        {
            let mut p = pass(enc, f.target, Some([0.0, 0.0, 0.0, 1.0]));
            p.set_pipeline(&res.resolve.pipeline);
            p.set_bind_group(0, &res.resolve_bg, &[]);
            p.draw(0..3, 0..1);
            // Menus and tooltips go on the finished frame, in the window's
            // own format: Rune's colours are sRGB-encoded, the scene is
            // linear, and drawn there they come out too light.
            f.ui.draw_range(&mut p, f.format, ranges[2].clone());
        }
        self.animating = anim;
    }
}

/// The Launch button's corner radius (`ui::cta`), in points.
pub const CTA_RADIUS: f32 = 12.0;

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
        // The surfaces are dark: no glow. The accents are saturated: all of it.
        for dark in [hex::BASE, hex::CARD, hex::CONTROL, hex::INPUT] {
            assert_eq!(glow_of(lin(dark)), 0.0, "{dark:06x}");
        }
        for bright in [hex::ACCENT, hex::CORAL, hex::SUCCESS, hex::SUN] {
            assert_eq!(glow_of(lin(bright)), 1.0, "{bright:06x}");
        }
        // Between them a colour spring passes through part of it.
        let mid = glow_of([0.3, 0.05, 0.2]);
        assert!(mid > 0.0 && mid < 1.0);
    }

    #[test]
    fn a_layer_clips_what_is_inside_it() {
        let page = [0.0, 74.0, 780.0, 478.0];
        // Unclipped contents take the layer's clip; clipped ones the part in both.
        assert_eq!(meet(rune::render::NO_CLIP, page), page);
        assert_eq!(
            meet([400.0, 500.0, 700.0, 530.0], page),
            [400.0, 500.0, 700.0, 478.0]
        );
    }

    #[test]
    fn the_drift_eases_out() {
        let end = DRIFT_SECONDS as f32;
        assert_eq!(smooth(end * 0.66, end, 0.0), 0.0);
        assert_eq!(smooth(end * 0.66, end, end), 1.0);
        let mid = smooth(end * 0.66, end, end * 0.83);
        assert!(mid > 0.2 && mid < 0.8);
    }
}
