//! A stand-in for the indirect diffuse light while rays do not run
//! (Belobug 0603123 and 4f45ab8; `VICTORY_AMBIENT`, off by default). Under
//! Vulkan `vklist` fills the image with [`packed`] after the program.
//!
//! The title's indirect diffuse light comes from probes it fills
//! by tracing rays, which do not run here yet. The program that resolves
//! them (`CS_ScreenProbes_TemporalResolve_*`) then works on inputs nothing
//! wrote: Belobug saw it leave whatever their memory held (bright magenta
//! on translucent surfaces, blocks of colour indoors), and next to nothing
//! where the memory was clear, so that whatever the sun does not reach
//! directly was black. Right after that program, its output (an R9G9B9E5
//! image held as 32-bit integers) is replaced by a constant, or raised to a
//! floor; the title's lighting then applies it with the surfaces' colours.
//! The light in these images does not go with the title's exposure, so the
//! constant is the same in every shot.
//!
//! - `VICTORY_AMBIENT=<level>`: the image is the constant (4f45ab8; 0.6
//!   looked balanced in Belobug's runs).
//! - `VICTORY_AMBIENT=floor:<level>`: pixels darker than the constant are
//!   raised to it (0603123; keeps what the resolve wrote, garbage or not).
//! - unset, `off` or `0`: the title's own output.
//!
//! shortcut: a stopgap, not parity: the same light everywhere, from
//! everywhere. It goes once rays run (`local/fx-rt`).

use std::sync::OnceLock;

/// The programs it follows, by the start of their name (the container
/// holds it).
pub(crate) const PROGRAM: &[u8] = b"CS_ScreenProbes_TemporalResolve";
/// Where they write the indirect diffuse light: root parameter and place in
/// its table (dwords).
pub(crate) const LIGHT: (u8, u32) = (1, 176);

/// What the pass does: replace the image by the constant, or raise it to a
/// floor; and the level.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Mode {
    pub(crate) floor: bool,
    pub(crate) level: f32,
}

/// `VICTORY_AMBIENT`'s value as a mode; `None`: off.
fn parse(value: Option<&str>) -> Option<Mode> {
    let value = value?.trim();
    let (floor, level) = match value.strip_prefix("floor:") {
        Some(level) => (true, level),
        None => (false, value),
    };
    let level: f32 = level.trim().parse().ok()?;
    (level.is_finite() && level > 0.0).then_some(Mode { floor, level })
}

/// The stand-in light's colour (with the level).
const TINT: [f32; 3] = [1.0, 0.98, 0.94];

/// `level * tint` packed as R9G9B9E5, for vk's fill.
pub(crate) fn packed(level: f32) -> u32 {
    let c = TINT.map(|t| (t * level).clamp(0.0, 65408.0));
    let most = c.iter().copied().fold(0.0f32, f32::max);
    let mut e = (most.max(1e-9).log2().floor() as i32 + 16).clamp(0, 31);
    let mut scale = (24 - e) as f32;
    if most * scale.exp2() >= 511.5 {
        e = (e + 1).min(31);
        scale = (24 - e) as f32;
    }
    let m = c.map(|x| ((x * scale.exp2() + 0.5) as u32).min(511));
    m[0] | m[1] << 9 | m[2] << 18 | (e as u32) << 27
}

/// The mode, if on.
pub(crate) fn mode() -> Option<Mode> {
    static MODE: OnceLock<Option<Mode>> = OnceLock::new();
    *MODE.get_or_init(|| parse(std::env::var("VICTORY_AMBIENT").ok().as_deref()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// vk's fill value unpacks (as the title reads R9G9B9E5) to the tinted level.
    #[test]
    fn vk_cpu_the_packed_light_unpacks_to_the_tinted_level() {
        for level in [0.6f32, 0.05, 3.0] {
            let v = packed(level);
            let e = (v >> 27) as f32 - 24.0;
            let got = [v & 511, (v >> 9) & 511, (v >> 18) & 511].map(|m| m as f32 * e.exp2());
            for (g, t) in got.iter().zip(TINT) {
                let want = t * level;
                assert!((g - want).abs() <= want * 0.01, "{level}: {got:?}");
            }
        }
    }

    /// Off unless a level above 0 is given; `floor:` picks the floor.
    #[test]
    fn the_switch_reads_a_level_and_a_mode() {
        for off in [
            None,
            Some(""),
            Some("off"),
            Some("0"),
            Some("-1"),
            Some("nan"),
        ] {
            assert_eq!(parse(off), None, "{off:?}");
        }
        assert_eq!(
            parse(Some("0.6")),
            Some(Mode {
                floor: false,
                level: 0.6
            })
        );
        assert_eq!(
            parse(Some(" floor:0.25 ")),
            Some(Mode {
                floor: true,
                level: 0.25
            })
        );
    }
}
