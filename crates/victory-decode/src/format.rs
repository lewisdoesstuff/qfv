//! E2: format rules both host paths apply to the console's formats: the PC
//! format of a title format, the stand-ins for formats a host may refuse as
//! targets, typeless families, and the sRGB and depth pairs.

/// A format as the host has it. The console's 16-bit depth with stencil
/// (and its typeless views) has no PC format: the 24-bit ones stand in.
pub fn pc_format(format: u32) -> u32 {
    match format {
        118 => 45,
        119 => 46,
        120 => 47,
        other => other,
    }
}

/// Target formats a host may refuse, each with its stand-in. The console's
/// GPU renders to and writes as unordered access the 16-bit colour formats
/// B5G5R5A1 (86) and B4G4R4A4 (115), and a host that refuses either refuses
/// the whole texture: 8-bit RGBA (28) stands in for both (every 4-bit level
/// exact, every 5-bit level within 1/510). R9G9B9E5 (67), which no PC GPU
/// does, gets 16-bit float RGBA (10), with at least its precision and range.
pub const STAND_INS: [(u32, u32); 3] = [(86, 28), (115, 28), (67, 10)];

/// The format of a render or unordered-access target for `format`, given
/// which entries of [`STAND_INS`] the host refused (`refused[i]` for entry
/// `i`): the stand-in for a refused one, else `format` itself.
pub fn target_format(format: u32, refused: [bool; 3]) -> u32 {
    match STAND_INS.iter().position(|&(f, _)| f == format) {
        Some(i) if refused[i] => STAND_INS[i].1,
        _ => format,
    }
}

/// Whether a host copy in format `host` of a title texture whose PC format
/// is `own` is the stand-in `target` (what [`target_format`] gave `own`).
pub fn stands_in(own: u32, target: u32, host: u32) -> bool {
    target != own && host == target
}

/// The format a view of a title texture must name when its host copy is in
/// format `host` (the title's `own` format, its target format `target`):
/// `own` when the host copy is typeless, `None` when the host copy is typed
/// (its own format, or the stand-in target).
pub fn view_format(own: u32, host: u32, target: u32) -> Option<u32> {
    (host != own && host != target).then_some(own)
}

/// The typeless format of a format's family (itself if it has none).
pub fn family(format: u32) -> u32 {
    const FAMILIES: [(u32, u32); 22] = [
        (1, 4),
        (5, 8),
        (9, 14),
        (15, 18),
        (19, 22),
        (23, 25),
        (27, 32),
        (33, 38),
        (39, 43),
        (44, 47),
        (48, 52),
        (53, 59),
        (60, 65),
        (70, 72),
        (73, 75),
        (76, 78),
        (79, 81),
        (82, 84),
        (90, 91),
        (92, 93),
        (94, 96),
        (97, 99),
    ];
    match format {
        87 => 90,
        88 => 92,
        f => FAMILIES
            .iter()
            .find(|&&(first, last)| (first..=last).contains(&f))
            .map_or(f, |&(first, _)| first),
    }
}

/// sRGB formats and their linear twins.
pub const SRGB: [(u32, u32); 3] = [(29, 28), (91, 87), (93, 88)];

/// Depth formats with their typeless family: depth textures that shaders
/// read are made typeless on the host, which only allows views of typeless
/// depth resources.
pub const DEPTH_FORMATS: [(u32, u32); 4] = [(20, 19), (40, 39), (45, 44), (55, 53)];

#[cfg(test)]
mod tests {
    use super::*;

    /// resource.rs `pc_format`: the 16-bit depth-stencil formats stand in
    /// with the 24-bit ones; other formats pass.
    #[test]
    fn vk_cpu_pc_format_maps_the_depth_stencil_stand_ins() {
        assert_eq!(
            [118, 119, 120, 28, 999].map(pc_format),
            [45, 46, 47, 28, 999]
        );
    }

    /// resource.rs `target_format` (doc and body): only a refused stand-in
    /// is replaced, by the format its table names.
    #[test]
    fn vk_cpu_target_format_substitutes_only_refused_formats() {
        assert_eq!(target_format(86, [true, false, false]), 28);
        assert_eq!(target_format(86, [false, false, false]), 86);
        assert_eq!(target_format(115, [false, true, false]), 28);
        assert_eq!(target_format(67, [false, false, true]), 10);
        assert_eq!(target_format(67, [true, true, false]), 67, "not refused");
        assert_eq!(target_format(28, [true, true, true]), 28, "not a stand-in");
    }

    /// resource.rs `family` (its table), `DEPTH_FORMATS` and `SRGB`.
    #[test]
    fn vk_cpu_families_and_pairs() {
        assert_eq!(family(87), 90);
        assert_eq!(family(88), 92);
        assert_eq!(family(28), 27, "the 32-bit family starts at 27");
        assert_eq!(family(40), 39);
        assert_eq!(family(999), 999, "no family");
        assert_eq!(DEPTH_FORMATS[1], (40, 39));
        assert_eq!(SRGB[0], (29, 28));
    }

    /// resource.rs `view_format` (typed host copies get no view format) and
    /// `stands_in`.
    #[test]
    fn vk_cpu_view_format_and_stand_in_checks() {
        assert_eq!(view_format(40, 39, 40), Some(40), "typeless host copy");
        assert_eq!(view_format(28, 28, 28), None, "typed host copy");
        assert_eq!(view_format(86, 28, 28), None, "a stand-in target is typed");
        assert!(stands_in(86, 28, 28));
        assert!(!stands_in(86, 28, 86), "the host kept the title's format");
        assert!(!stands_in(28, 28, 28), "no stand-in for a plain format");
    }
}
