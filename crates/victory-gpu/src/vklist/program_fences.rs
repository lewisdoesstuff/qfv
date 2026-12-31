//! Barriers after named programs: the reflections' temporal resolve, whose
//! history later passes read, and the programs a switch names.

pub(super) fn fenced_programs() -> &'static [(String, bool, bool)] {
    static P: std::sync::OnceLock<Vec<(String, bool, bool)>> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        let raw: Vec<String> = std::env::var("VICTORY_VK_FENCE_PROGRAMS")
            .map(|v| {
                v.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .collect()
            })
            .unwrap_or_default();
        if !raw.is_empty() {
            tracing::warn!(programs = ?raw, "vk: full barriers around these programs' dispatches (VICTORY_VK_FENCE_PROGRAMS, diagnostic)");
        }
        raw.into_iter()
            .map(|w| match (w.strip_suffix('<'), w.strip_suffix('>')) {
                (Some(x), _) => (x.to_owned(), true, false),
                (_, Some(x)) => (x.to_owned(), false, true),
                _ => (w, true, true),
            })
            .collect()
    })
}

/// The reflections' temporal resolve (compute) whose history later passes
/// sample through typed views.
const TEMPORAL_RESOLVE: &str = "c89f7bd38af4f529";

/// `ComputeSceneHistogramDepthWeightedCS` (compute), which sums into the
/// exposure histogram cleared immediately beforehand by `d511f57ab09c0a90`
/// with no compute UAV -> UAV barrier between them.
const EXPOSURE_SUMS: &str = "214cae4f6e1ef745";

/// `VICTORY_VK_TEMPORAL_RESOLVE_BARRIER` (default on; `=0`: none, as
/// before): whether a dispatch of `hash` is the temporal resolve
/// ([`TEMPORAL_RESOLVE`]), followed by a compute-write -> all-shading-read
/// barrier. Ported from dagorhir-larpiest/dagorhir 03af73832 (`draw.rs`,
/// on Blackwell there; on every card here: one barrier a frame).
///
/// `is`: whether it is ([`is_temporal_resolve`]).
pub(super) fn temporal_resolve_barrier(is: bool) -> bool {
    is && crate::toggled!("VICTORY_VK_TEMPORAL_RESOLVE_BARRIER", on)
}

/// Whether the shader of `hash` is the temporal resolve.
pub(super) fn is_temporal_resolve(hash: &str) -> bool {
    hash.starts_with(TEMPORAL_RESOLVE)
}

/// `VICTORY_VK_EXPOSURE_SUMS_BARRIER` (default on; `=0`: none, as before):
/// whether a dispatch of `hash` is `ComputeSceneHistogramDepthWeightedCS`
/// ([`EXPOSURE_SUMS`]), preceded by a compute UAV -> UAV memory barrier so
/// the preceding clear (`d511f57ab09c0a90`) is visible to the histogram
/// sums. Adapted from `sanzaru-js/Bedrock` (`crates/larp-gpu/src/barriers.rs`
/// `Wait::ExposureSums`, GPL-3.0-or-later; originally from Tequila v0.7.1 /
/// larp-more-better v0.6.1).
///
/// `is`: whether it is ([`is_exposure_sums`]).
pub(super) fn exposure_sums_barrier(is: bool) -> bool {
    is && crate::toggled!("VICTORY_VK_EXPOSURE_SUMS_BARRIER", on)
}

/// Whether the shader of `hash` is `ComputeSceneHistogramDepthWeightedCS`.
pub(super) fn is_exposure_sums(hash: &str) -> bool {
    hash.starts_with(EXPOSURE_SUMS)
}

/// `VICTORY_VK_FENCE_PROGRAMS=<hash prefix>,..` (diagnostic, main 12-12,
/// the brightness flash: the exposure chain's histogram is empty on ~4% of
/// frames with the same constants): whether a dispatch of this program gets
/// a full barrier before and after it, to tell a missing barrier from the
/// rest. `<hash>`: both; `<hash><`: before only; `<hash>>`: after only.
pub(super) fn fenced_program(hash: &str) -> (bool, bool) {
    let (mut before, mut after) = (false, false);
    for (prefix, b, a) in fenced_programs() {
        if hash.starts_with(prefix.as_str()) {
            before |= *b;
            after |= *a;
        }
    }
    (before, after)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_exposure_histogram_sums_match() {
        assert!(is_exposure_sums("214cae4f6e1ef745"));
        assert!(is_exposure_sums("214cae4f6e1ef745.cs"));
        for other in [
            "d511f57ab09c0a90",
            "5e436c09d90ed218",
            "e622b718b6d9b057",
            "214cae4f6e1ef744",
            "",
        ] {
            assert!(!is_exposure_sums(other), "{other}");
        }
    }

    #[test]
    fn exposure_sums_barrier_respects_flag() {
        assert!(!exposure_sums_barrier(false));
        assert!(exposure_sums_barrier(true));
    }
}
