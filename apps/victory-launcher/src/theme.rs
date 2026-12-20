//! The launcher's look: the hour after sunset on the coast. Night-navy
//! surfaces, warm white ink, and one motif, the horizon: a band running from
//! the sun's amber through coral to flamingo. The band is used in three
//! places only (the line under the header with the chosen tab's mark, the
//! progress beam, the Launch button); the rest is quiet and takes its colour
//! from the lights (`stage`). Also here: the type scale and the marks that
//! tell the stage how each element stands on the window.

use std::sync::OnceLock;

use rune::{Color, TextStyle};
use rune_kit::{Kit, PaletteSeed};

/// The colours, linear (as Rune's `Color` is).
pub struct Pal {
    /// The window, and the darker band behind the launch dock.
    pub base: Color,
    pub base_deep: Color,
    pub card: Color,
    pub card_stroke: Color,
    /// A card's raised top edge.
    pub card_edge: Color,
    pub control: Color,
    pub control_hover: Color,
    pub control_stroke: Color,
    /// Wells: text fields, the log, a switch's track when off.
    pub input: Color,
    pub text: Color,
    pub text_secondary: Color,
    pub text_tertiary: Color,
    pub success: Color,
    pub caution: Color,
    pub critical: Color,
    /// The accent, and the horizon band's far end: flamingo.
    pub accent: Color,
    /// The band's middle: coral.
    pub coral: Color,
    /// The band's near end: the sun.
    pub sun: Color,
    /// The water's colour: keyboard focus, and notes that only inform.
    pub lagoon: Color,
}

/// sRGB hex values, kept beside the linear colours for the tests and the
/// effects (which take hex).
pub mod hex {
    pub const BASE: u32 = 0x0b0d1a;
    pub const BASE_DEEP: u32 = 0x080a14;
    pub const CARD: u32 = 0x151829;
    pub const CARD_STROKE: u32 = 0x262a42;
    pub const CARD_EDGE: u32 = 0x363b5a;
    pub const CONTROL: u32 = 0x1f2338;
    pub const CONTROL_HOVER: u32 = 0x282d47;
    pub const CONTROL_STROKE: u32 = 0x3a4062;
    pub const INPUT: u32 = 0x0e101e;
    pub const TEXT: u32 = 0xf4efe9;
    pub const TEXT_SECONDARY: u32 = 0xb9bccf;
    pub const TEXT_TERTIARY: u32 = 0x8a8ea8;
    pub const SUCCESS: u32 = 0x5cd6a0;
    pub const CAUTION: u32 = 0xffc35e;
    pub const CRITICAL: u32 = 0xff7a6b;
    pub const ACCENT: u32 = 0xff5285;
    pub const CORAL: u32 = 0xff7a5c;
    pub const SUN: u32 = 0xffb45c;
    pub const LAGOON: u32 = 0x4fd6c8;
    /// Ink on the accent.
    pub const ON_ACCENT: u32 = 0x1d0b16;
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
        control_hover: Color::srgb(hex::CONTROL_HOVER),
        control_stroke: Color::srgb(hex::CONTROL_STROKE),
        input: Color::srgb(hex::INPUT),
        text: Color::srgb(hex::TEXT),
        text_secondary: Color::srgb(hex::TEXT_SECONDARY),
        text_tertiary: Color::srgb(hex::TEXT_TERTIARY),
        success: Color::srgb(hex::SUCCESS),
        caution: Color::srgb(hex::CAUTION),
        critical: Color::srgb(hex::CRITICAL),
        accent: Color::srgb(hex::ACCENT),
        coral: Color::srgb(hex::CORAL),
        sun: Color::srgb(hex::SUN),
        lagoon: Color::srgb(hex::LAGOON),
    })
}

/// The horizon band, left to right, for `El::linear_gradient`.
pub fn horizon() -> [(f32, Color); 3] {
    let p = pal();
    [(0.0, p.sun), (0.55, p.coral), (1.0, p.accent)]
}

/// The faces, by name: Windows' own (Segoe UI Variable since Windows 11,
/// Segoe UI before it; Cascadia Mono, or Consolas, for code). No font file
/// is shipped: the repository holds text only (docs/asset-policy.md), and a
/// Windows-only window reads best in the system's face. Rune's built-in
/// Inter stands behind them if neither is installed.
pub const FAMILIES: (&str, &str) = (
    "Segoe UI Variable Text, Segoe UI Variable, Segoe UI, Inter",
    "Cascadia Mono, Consolas, ui-monospace",
);

/// The type scale: one family, hierarchy by weight and colour. The mono
/// face is for what gets copied or read as a file (the log, paths, the
/// environment).
pub mod ty {
    use super::TextStyle;
    pub const TAB: TextStyle = TextStyle::new(13.5, 540.0).lh(18.0);
    pub const SECTION: TextStyle = TextStyle::new(13.0, 600.0).lh(18.0);
    pub const TITLE: TextStyle = TextStyle::new(13.5, 540.0).lh(18.0);
    pub const BODY: TextStyle = TextStyle::new(13.0, 420.0).lh(18.0);
    pub const SMALL: TextStyle = TextStyle::new(12.0, 420.0).lh(16.0);
    pub const SMALL_STRONG: TextStyle = TextStyle::new(12.0, 560.0).lh(16.0);
    pub const BUTTON: TextStyle = TextStyle::new(13.0, 560.0).lh(18.0);
    /// The Launch button's words.
    pub const HERO: TextStyle = TextStyle::new(15.5, 640.0).lh(20.0);
    /// The Play tab's headline.
    pub const HEADLINE: TextStyle = TextStyle::new(24.0, 640.0).lh(30.0).tracking(-0.3);
    pub const FIGURE: TextStyle = TextStyle::new(18.0, 600.0).lh(24.0).features("'tnum' 1");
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
    /// A raised, bevelled card.
    pub const CARD: u8 = 1;
    /// A control on a card: button, field, switch track.
    pub const CONTROL: u8 = 2;
    /// A knob or a selected pill riding on a control.
    pub const KNOB: u8 = 3;
    /// A glowing part: it keeps its colour and lights its neighbours.
    pub const EMISSIVE: u8 = 4;
    /// The header and the dock: wide, low slabs.
    pub const SLAB: u8 = 5;
    /// A sunk well (text fields, the log): no shadow of its own.
    pub const WELL: u8 = 6;
    /// Drawn above the lighting, as designed (menus, tooltips).
    pub const OVERLAY: u8 = 7;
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
        for bright in [hex::ACCENT, hex::CORAL, hex::SUN, hex::LAGOON] {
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
        for tone in [hex::SUCCESS, hex::CAUTION, hex::CRITICAL, hex::LAGOON] {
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
        for material in [mat::NONE, mat::CARD, mat::EMISSIVE, mat::OVERLAY] {
            assert_eq!(mark_material(mk(material)), material);
            assert_ne!(mk(material), 0);
        }
    }
}
