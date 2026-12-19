//! Which shaders of an archive `victory translate --warm` translates first.
//!
//! A first visit to a new area hitches on every shader it translates there
//! and then. The shaders that every area uses are worth translating before
//! the ones a single mission or cutscene needs, so when the whole archive is
//! translated and the run is stopped early, what is done is what matters
//! most. Order, first to last:
//!
//! 1. [`Tier::Listed`]: shaders a pipeline list names (a preset, or the runs'
//!    own record, `vk-warm.txt`), in the list's order. The presets order
//!    their pipelines by how many areas use them.
//! 2. [`Tier::Compute`]: compute programs (lighting, probes, post effects,
//!    culling: the big ones, which stall longest), the common systems' first.
//! 3. [`Tier::Common`]: shaders whose effect or program name says a system
//!    every area draws (characters, vehicles, terrain, water, sky, ...).
//! 4. [`Tier::Plain`]: everything else, in archive order.
//! 5. [`Tier::Rare`]: studio, cutscene and mission programs.
//!
//! Only names and hashes are read; no shader code is looked at.

/// The coarse order; later tiers are translated after earlier ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Tier {
    Listed,
    Compute,
    Common,
    Plain,
    Rare,
}

/// A shader's place in the order: smaller is earlier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Rank {
    pub tier: Tier,
    /// Within the tier: a list's position, or a common system's place in
    /// [`COMMON`] (the tiers without one use 0).
    pub sub: u32,
}

impl Rank {
    /// Shaders ranked at or before this are "the core": what a stopped
    /// run should already have translated.
    pub fn is_core(self) -> bool {
        self.tier <= Tier::Common
    }
}

/// Systems every area draws, the most common first. A word of a shader's
/// name matches one when it is the word (two letters or fewer), starts with
/// it (three or four), or holds it (five or more); a word with an `_` is
/// looked for in the whole name.
pub const COMMON: &[&str] = &[
    "gta_default",
    "deferred",
    "standard",
    "ped",
    "vehicle",
    "terrain",
    "water",
    "sky",
    "cloud",
    "tree",
    "foliage",
    "grass",
    "lighting",
    "shadow",
    "probe",
    "scattering",
    "indirect",
    "postfx",
    "taa",
    "ui",
    "glass",
    "decal",
    "prop",
    "weapon",
    "hair",
    "im",
    "rage",
];

/// Programs only a studio, a cutscene or a mission draws.
const RARE: &[&str] = &["cutscene", "studio", "mission"];

/// `PS_Name_1234abcd_Wrapped`, `effect:CS_Name_..`: the words of a shader's
/// name, lower case.
fn words(name: &str) -> Vec<String> {
    name.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_ascii_lowercase)
        .collect()
}

fn word_matches(word: &str, key: &str) -> bool {
    match key.len() {
        0..=2 => word == key,
        3..=4 => word.starts_with(key),
        _ => word.contains(key),
    }
}

/// The index in [`COMMON`] of the first system `name` says it belongs to.
pub fn common_system(name: &str) -> Option<usize> {
    let whole = name.to_ascii_lowercase();
    let words = words(name);
    COMMON.iter().position(|key| {
        if key.contains('_') {
            whole.contains(key)
        } else {
            words.iter().any(|w| word_matches(w, key))
        }
    })
}

/// Whether the name is one only a studio, cutscene or mission draws.
pub fn is_rare(name: &str) -> bool {
    let words = words(name);
    RARE.iter().any(|key| words.iter().any(|w| w.contains(key)))
}

/// Whether a record is a compute program: the archive's record kind for
/// them (`0x3c`), or a name that says it (`effect:CS_Name_..`).
pub fn is_compute(name: Option<&str>, kind: Option<u8>) -> bool {
    if kind == Some(0x3c) {
        return true;
    }
    name.is_some_and(|n| {
        let program = n.rsplit(':').next().unwrap_or(n);
        program.starts_with("CS") || program.contains("CS_")
    })
}

/// A shader's rank. `name` and `kind` are the archive record's (a container
/// found as is has neither); `listed` is its place in the pipeline lists, if
/// they name it.
pub fn rank(name: Option<&str>, kind: Option<u8>, listed: Option<usize>) -> Rank {
    if let Some(at) = listed {
        return Rank {
            tier: Tier::Listed,
            sub: u32::try_from(at).unwrap_or(u32::MAX),
        };
    }
    let system = name.and_then(common_system);
    let sub = system.map_or(COMMON.len() as u32, |s| s as u32);
    if is_compute(name, kind) {
        return Rank {
            tier: Tier::Compute,
            sub,
        };
    }
    if name.is_some_and(is_rare) {
        return Rank {
            tier: Tier::Rare,
            sub: 0,
        };
    }
    match system {
        Some(_) => Rank {
            tier: Tier::Common,
            sub,
        },
        None => Rank {
            tier: Tier::Plain,
            sub: 0,
        },
    }
}

/// The indexes `0..keys.len()` ordered by `keys` (stable: equal ranks keep
/// archive order).
pub fn order(keys: &[Rank]) -> Vec<usize> {
    let mut at: Vec<usize> = (0..keys.len()).collect();
    at.sort_by_key(|&i| keys[i]);
    at
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(name: &str) -> Rank {
        rank(Some(name), None, None)
    }

    #[test]
    fn listed_shaders_go_first_in_the_lists_order() {
        let a = rank(Some("PS_Obscure_1234abcd_Wrapped"), None, Some(7));
        let b = rank(Some("PS_Obscure_1234abcd_Wrapped"), None, Some(3));
        let common = r("PS_PedStandard_1234abcd_Wrapped");
        let compute = rank(Some("probe:CS_Gather_1234abcd_Wrapped"), None, None);
        assert!(b < a);
        assert!(a < compute);
        assert!(a < common);
        assert_eq!(a.tier, Tier::Listed);
    }

    #[test]
    fn compute_before_common_before_plain_before_rare() {
        let compute = r("lighting_pass:CS_ProbeFilter_5d7d2ce6_Wrapped");
        let common = r("PS_WaterRiver_5d7d2ce6_Wrapped");
        let plain = r("PS_Blorp_5d7d2ce6_Wrapped");
        let rare = r("PS_StudioCutsceneFace_5d7d2ce6_Wrapped");
        assert_eq!(compute.tier, Tier::Compute);
        assert_eq!(common.tier, Tier::Common);
        assert_eq!(plain.tier, Tier::Plain);
        assert_eq!(rare.tier, Tier::Rare);
        assert!(compute < common && common < plain && plain < rare);
        assert!(compute.is_core() && common.is_core());
        assert!(!plain.is_core() && !rare.is_core());
    }

    #[test]
    fn a_compute_record_kind_is_compute_whatever_its_name() {
        assert!(is_compute(None, Some(0x3c)));
        assert!(!is_compute(None, Some(0x32)));
        assert!(!is_compute(None, None));
        assert!(is_compute(
            Some("CSComputeSkinningPed_1c34db0a_Wrapped"),
            None
        ));
        assert!(is_compute(
            Some("exposure:BlurDownsampleCS_1813527e_Wrapped"),
            None
        ));
        // A pixel shader of an effect called "cs..." is not compute.
        assert!(!is_compute(
            Some("csm_effect:PS_Shade_1813527e_Wrapped"),
            None
        ));
        assert!(!is_compute(Some("PS_Shade_1813527e_Wrapped"), None));
    }

    #[test]
    fn the_common_systems_are_found_in_names() {
        for (name, system) in [
            ("ped_standard_shiny:PS_Skin_aa_Wrapped", "standard"),
            ("PS_PedBlend_aa_Wrapped", "ped"),
            ("cascadeshadows_draw:CS_Render_aa_Wrapped", "shadow"),
            ("trees_standard_wet:PS_Leaf_aa_Wrapped", "standard"),
            ("PS_Trees_Billboard_aa_Wrapped", "tree"),
            ("WaterSimulation:CS_Splash_aa_Wrapped", "water"),
            ("PS_Vehicle_Paint_aa_Wrapped", "vehicle"),
            ("PS_GTA_Default_Lit_aa_Wrapped", "gta_default"),
            ("im:CS_Downsample_aa_Wrapped", "im"),
            ("PS_PostFxBlur_aa_Wrapped", "postfx"),
        ] {
            let at = common_system(name).unwrap_or_else(|| panic!("{name}"));
            // The first system in COMMON order that the name says.
            assert!(
                at <= COMMON.iter().position(|k| *k == system).unwrap(),
                "{name}"
            );
        }
        // Short keys match whole words only: no "im" in "image" or "simple",
        // no "ui" in "build".
        for name in [
            "PS_Image_aa_Wrapped",
            "PS_Simple_aa_Wrapped",
            "PS_Build_aa_Wrapped",
        ] {
            assert_eq!(common_system(name), None, "{name}");
        }
    }

    #[test]
    fn common_systems_keep_their_order_within_a_tier() {
        let ped = r("PS_Ped_aa_Wrapped");
        let sky = r("PS_Sky_aa_Wrapped");
        let ui = r("PS_Ui_aa_Wrapped");
        assert!(ped < sky && sky < ui);
    }

    #[test]
    fn core_shaders_rank_ahead_of_obscure_ones() {
        // A mixed archive: the order puts what every area uses first.
        let names = [
            "PS_Obscure_aa_Wrapped",          // 0: plain
            "PS_CutsceneFace_aa_Wrapped",     // 1: rare
            "PS_Ped_aa_Wrapped",              // 2: common
            "lighting:CS_Cluster_aa_Wrapped", // 3: compute
            "PS_Whatever_aa_Wrapped",         // 4: plain
            "PS_Terrain_aa_Wrapped",          // 5: common
        ];
        let keys: Vec<Rank> = names.iter().map(|n| r(n)).collect();
        // Listed: #4 is on a list, at place 0.
        let mut keys = keys;
        keys[4] = rank(Some(names[4]), None, Some(0));
        assert_eq!(order(&keys), vec![4, 3, 2, 5, 0, 1]);
    }

    #[test]
    fn equal_ranks_keep_archive_order() {
        let keys = [
            r("PS_A_aa_Wrapped"),
            r("PS_B_aa_Wrapped"),
            r("PS_C_aa_Wrapped"),
        ];
        assert_eq!(order(&keys), vec![0, 1, 2]);
        // A container found as is, with no name, is plain.
        assert_eq!(rank(None, None, None).tier, Tier::Plain);
    }
}
