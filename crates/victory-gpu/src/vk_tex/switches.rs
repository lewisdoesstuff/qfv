//! Switches read by more than one part.

use super::*;

/// `VICTORY_VK_TEX_GUARDS=0`: class B texture sources are not write-guarded
/// (WP-M20b). **On by default** again since run 1140: the logo stall of runs
/// 1127-1131 (a ReadFile into a guarded page failed and the title retried it
/// forever) is fixed by WP-M20e (kernel writes announced to the engine), and
/// 1140 streamed 41k guarded textures with less host pressure than 1139 with
/// them off.
pub(crate) fn source_guards_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_TEX_GUARDS").map_or(true, |v| v != "0"))
}

/// `VICTORY_VK_INITIAL_MARK=0`: a new texture's source is not marked for its
/// first upload (WP-M20b's initial mark off; the other A/B switch). On by
/// default.
pub(crate) fn initial_marks_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_INITIAL_MARK").map_or(true, |v| v != "0"))
}

/// `VICTORY_VK_TEX_BUDGET_VERBOSE=1` (read once): the periodic texture-budget
/// audit runs in full (overlap clusters, levels over unmapped pages). Off by
/// default since run 1624, where the full pass took ~0.7-1.1 s of a worker
/// every 5 s over ~227k textures; the lean pass keeps every figure a decision
/// reads (superseded flags, slots and last use of the superseded).
pub(crate) fn budget_verbose() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_TEX_BUDGET_VERBOSE").is_ok_and(|v| v == "1"))
}

/// Superseded, sampled-only textures no heap slot names are shrunk to their
/// coarsest level (main 12-03; always on since the Stage 0 cleanup, runs
/// 2072..2089).
pub(crate) fn super_shrink_on() -> bool {
    true
}

/// Frames since a superseded texture was last named before it is shrunk
/// (`VICTORY_VK_TEX_SHRINK_FRAMES`, default 60).
pub(super) fn super_shrink_frames() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_VK_TEX_SHRINK_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(15)
    })
}

/// `VICTORY_VK_RESIDENCY=1`: the residency step runs from [`title_entry`], a
/// texture is made at the levels the title has mapped, the step follows the
/// title's maps and unmaps, and the device-local budget drives the pressure
/// shrink (WP-M17). Always on (Stage 0 cleanup, runs 2072..2089).
pub(crate) fn residency_on() -> bool {
    true
}
