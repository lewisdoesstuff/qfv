//! The launcher's look: Graphite — a matte charcoal-slate desktop work
//! surface with disciplined color accents (sky-cobalt primary actions,
//! teal-cyan internal render & focus cues, emerald readiness checks, and
//! warm amber shader-warming feedback). Bundled Geist & Geist Mono faces.

use std::sync::OnceLock;

use rune::{Color, TextStyle};
use rune_kit::{Kit, PaletteSeed};

/// The colours, linear (as Rune's `Color` is).
pub struct Pal {
    /// The matte graphite workspace ground.
    pub base: Color,
    /// Deeper graphite for the top toolbar and persistent right inspector.
    pub base_deep: Color,
    /// Lifted matte panels and cards.
    pub card: Color,
    pub card_stroke: Color,
    /// Subtle top edge highlight on cards and dividers.
    pub card_edge: Color,
    pub control: Color,
    pub control_stroke: Color,
    /// Sunk wells: inputs, logs, tracks, and the live resolution diagram.
    pub input: Color,
    pub text: Color,
    pub text_secondary: Color,
    pub text_tertiary: Color,
    /// Emerald: ready checks and core-ready state.
    pub success: Color,
    /// Warm amber: shader warming and stale cache cues.
    pub caution: Color,
    /// Coral-red: errors and force-stop actions.
    pub critical: Color,
    /// Primary sky-cobalt accent: Launch button, active toggles, output frame.
    pub accent: Color,
    /// Lighter sky highlight for satin button top edges and active rims.
    pub accent_hi: Color,
    /// Deeper cobalt for satin button depth.
    pub accent_lo: Color,
    /// Teal-cyan: keyboard focus, internal render frame, and info cues.
    pub lagoon: Color,
}

/// sRGB hex values, kept beside the linear colours for tests and GPU effects.
pub mod hex {
    pub const BASE: u32 = 0x1d2023;
    pub const BASE_DEEP: u32 = 0x15181b;
    pub const CARD: u32 = 0x25292d;
    pub const CARD_STROKE: u32 = 0x34393f;
    pub const CARD_EDGE: u32 = 0x454c54;
    pub const CONTROL: u32 = 0x2c3137;
    pub const CONTROL_STROKE: u32 = 0x4b535c;
    pub const INPUT: u32 = 0x131619;
    pub const TEXT: u32 = 0xf2f5f7;
    pub const TEXT_SECONDARY: u32 = 0xb7c0c8;
    pub const TEXT_TERTIARY: u32 = 0x8b96a0;
    pub const SUCCESS: u32 = 0x5fd4a0;
    pub const CAUTION: u32 = 0xf5be62;
    pub const CRITICAL: u32 = 0xf5837a;
    pub const ACCENT: u32 = 0x6ec2ff;
    pub const ACCENT_HI: u32 = 0x9cd7ff;
    pub const ACCENT_LO: u32 = 0x479ee8;
    pub const LAGOON: u32 = 0x56d0c4;
    /// Deep ink on bright accents.
    pub const ON_ACCENT: u32 = 0x0c1c2b;
}

pub fn pal() -> &'static Pal {
    static PAL: OnceLock<Pal> = OnceLock::new();
    PAL.get_or_init(|| Pal {
        base: Color::srgb(hex::BASE),
        base_deep: Color::srgb(hex::BASE_DEEP),
        card: Color::srgb(hex::CARD),
        card_stroke: Color::srgb(hex::CARD_STROKE),
        card_edge: Color::srgb(hex::CARD_EDGE),
        control: Color::srgb(hex::CONTROL),
        control_stroke: Color::srgb(hex::CONTROL_STROKE),
        input: Color::srgb(hex::INPUT),
        text: Color::srgb(hex::TEXT),
        text_secondary: Color::srgb(hex::TEXT_SECONDARY),
        text_tertiary: Color::srgb(hex::TEXT_TERTIARY),
        success: Color::srgb(hex::SUCCESS),
        caution: Color::srgb(hex::CAUTION),
        critical: Color::srgb(hex::CRITICAL),
        accent: Color::srgb(hex::ACCENT),
        accent_hi: Color::srgb(hex::ACCENT_HI),
        accent_lo: Color::srgb(hex::ACCENT_LO),
        lagoon: Color::srgb(hex::LAGOON),
    })
}

/// Satin cobalt-to-sky sheen (top to bottom) for the Launch CTA.
pub fn cta_gradient() -> [(f32, Color); 3] {
    let p = pal();
    [
        (0.0, Color::srgb(0x7acaff)),
        (0.50, p.accent),
        (1.0, p.accent_lo),
    ]
}

/// Progress beam gradient: sky-cobalt flowing into teal and emerald.
pub fn beam_gradient() -> [(f32, Color); 3] {
    let p = pal();
    [(0.0, p.accent), (0.55, p.lagoon), (1.0, p.success)]
}

/// Bundled Vercel Geist & Geist Mono variable fonts (SIL OFL 1.1; see
/// `assets/fonts/OFL.txt`).
pub const FONTS: &[&[u8]] = &[
    include_bytes!("../assets/fonts/Geist-Variable.ttf"),
    include_bytes!("../assets/fonts/GeistMono-Variable.ttf"),
];

/// The faces, by name: bundled Geist / Geist Mono first, falling back to
/// Windows' own Segoe UI Variable / Cascadia Mono and Rune's built-in Inter.
pub const FAMILIES: (&str, &str) = (
    "Geist, Segoe UI Variable Text, Segoe UI Variable, Segoe UI, Inter",
    "Geist Mono, Cascadia Mono, Consolas, ui-monospace",
);

/// The type scale: one family, hierarchy by weight and colour. The mono
/// face is for what gets copied or read as a file (the log, paths, the
/// environment).
pub mod ty {
    use super::TextStyle;
    pub const TAB: TextStyle = TextStyle::new(13.5, 520.0).lh(18.0);
    pub const SECTION: TextStyle = TextStyle::new(14.5, 620.0).lh(20.0);
    pub const TITLE: TextStyle = TextStyle::new(13.5, 540.0).lh(18.0);
    pub const BODY: TextStyle = TextStyle::new(13.0, 420.0).lh(18.0);
    pub const SMALL: TextStyle = TextStyle::new(12.0, 430.0).lh(16.0);
    pub const SMALL_STRONG: TextStyle = TextStyle::new(12.0, 580.0).lh(16.0);
    pub const BUTTON: TextStyle = TextStyle::new(13.0, 560.0).lh(18.0);
    /// The Launch button's words.
    pub const HERO: TextStyle = TextStyle::new(15.0, 650.0).lh(20.0);
    /// The Play tab's headline.
    pub const HEADLINE: TextStyle = TextStyle::new(26.0, 640.0).lh(32.0).tracking(-0.45);
    pub const FIGURE: TextStyle = TextStyle::new(17.5, 600.0).lh(22.0).features("'tnum' 1");
    pub const MONO: TextStyle = TextStyle::new(12.0, 450.0).lh(17.0).mono();
}

/// How an element stands on the window when the lights are on, as its
/// `El::mark`. Bit 31 keeps every explicit mark non-zero (0 inherits the
/// parent's).
pub fn mk(material: u8) -> u32 {
    (1 << 31) | ((material as u32) << 16)
}

pub fn mark_material(m: u32) -> u8 {
    ((m >> 16) & 0xFF) as u8
}

pub mod mat {
    /// Flat: lit, casts nothing.
    pub const NONE: u8 = 0;
    /// A subtle matte panel.
    pub const CARD: u8 = 1;
    /// A control on a card: button, field, switch track.
    pub const CONTROL: u8 = 2;
    /// A knob or a selected pill riding on a control.
    pub const KNOB: u8 = 3;
    /// A satin accent element (Launch button, active switch, progress beam).
    pub const EMISSIVE: u8 = 4;
    /// The header and the right inspector slab.
    pub const SLAB: u8 = 5;
    /// A sunk well (resolution diagram, text fields, the log).
    pub const WELL: u8 = 6;
    /// Drawn above the lighting, as designed (menus, tooltips).
    pub const OVERLAY: u8 = 7;
    /// Drawn into the dedicated intro glyph target for the calligraphic reveal.
    pub const INTRO_MARK: u8 = 8;
    /// Soft localized emissive (resolution diagram internal frame, active tab mark).
    pub const EMISSIVE_SOFT: u8 = 9;
    /// Focused hardware LED lamp (header status indicator dot).
    pub const EMISSIVE_LAMP: u8 = 10;
}

/// The component kit's tokens, from this palette (menus, sliders, fields).
pub fn kit() -> Kit {
    let p = pal();
    let mut k = Kit::from_palette(PaletteSeed {
        bg: p.card,
        fg: p.text,
        accent: p.accent,
    });
    k.c.border_focus = p.lagoon;
    k
}

fn channels(rgb: u32) -> (f32, f32, f32) {
    (
        ((rgb >> 16) & 0xff) as f32,
        ((rgb >> 8) & 0xff) as f32,
        (rgb & 0xff) as f32,
    )
}

fn luma(rgb: u32) -> f32 {
    let (r, g, b) = channels(rgb);
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// Ink on an accent: dark on the bright ones, white on the deep ones.
pub fn on_accent(rgb: u32) -> Color {
    if luma(rgb) > 110.0 {
        Color::srgb(hex::ON_ACCENT)
    } else {
        Color::WHITE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accents_are_readable() {
        // Dark ink on the bright accents, white on the deep ones.
        let dark = Color::srgb(hex::ON_ACCENT);
        for bright in [
            hex::ACCENT,
            hex::ACCENT_HI,
            hex::ACCENT_LO,
            hex::LAGOON,
            hex::CAUTION,
        ] {
            assert_eq!(on_accent(bright), dark, "{bright:06x}");
            // At least 4.5 to 1 against the ink (WCAG AA for small text).
            assert!(contrast(bright, hex::ON_ACCENT) >= 4.5, "{bright:06x}");
        }
        assert_eq!(on_accent(0x101060), Color::WHITE);
        // The three inks on a card, strongest first, all readable.
        assert!(contrast(hex::TEXT, hex::CARD) > contrast(hex::TEXT_SECONDARY, hex::CARD));
        assert!(contrast(hex::TEXT_SECONDARY, hex::CARD) > contrast(hex::TEXT_TERTIARY, hex::CARD));
        assert!(contrast(hex::TEXT_TERTIARY, hex::CARD) >= 4.5);
        // The states' colours read as text on a card too.
        for tone in [
            hex::SUCCESS,
            hex::CAUTION,
            hex::CRITICAL,
            hex::LAGOON,
            hex::ACCENT,
        ] {
            assert!(contrast(tone, hex::CARD) >= 4.5, "{tone:06x}");
        }
    }

    /// WCAG relative luminance.
    fn lum(rgb: u32) -> f32 {
        let (r, g, b) = channels(rgb);
        let lin = |v: f32| {
            let v = v / 255.0;
            if v <= 0.04045 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        };
        0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
    }

    fn contrast(a: u32, b: u32) -> f32 {
        let (hi, lo) = if lum(a) > lum(b) {
            (lum(a), lum(b))
        } else {
            (lum(b), lum(a))
        };
        (hi + 0.05) / (lo + 0.05)
    }

    #[test]
    fn marks_round_trip_and_are_never_zero() {
        for material in [
            mat::NONE,
            mat::CARD,
            mat::EMISSIVE,
            mat::EMISSIVE_SOFT,
            mat::EMISSIVE_LAMP,
            mat::OVERLAY,
            mat::INTRO_MARK,
        ] {
            assert_eq!(mark_material(mk(material)), material);
            assert_ne!(mk(material), 0);
        }
    }
}
