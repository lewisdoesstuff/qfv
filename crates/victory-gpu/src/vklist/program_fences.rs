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

/// `VICTORY_VK_TEMPORAL_RESOLVE_BARRIER` (default on; `=0`: none, as
/// before): whether a dispatch of `hash` is the temporal resolve
/// ([`TEMPORAL_RESOLVE`]), followed by a compute-write -> all-shading-read
/// barrier. Ported from dagorhir-larpiest/dagorhir 03af73832 (`draw.rs`,
/// on Blackwell there; on every card here: one barrier a frame).
pub(super) fn temporal_resolve_barrier(hash: &str) -> bool {
    hash.starts_with(TEMPORAL_RESOLVE) && crate::toggled!("VICTORY_VK_TEMPORAL_RESOLVE_BARRIER", on)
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
