//! The host's early depth-stencil test: which pixel programs declare it, and the switches that
//! decide (`VICTORY_EARLY_DEPTH` and its guards).

use super::*;

/// `DB_SHADER_CONTROL.DEPTH_BEFORE_SHADER` of a console pixel program: the depth and stencil
/// tests (and the depth write) run before the program, as HLSL's `[earlydepthstencil]` asks.
pub(crate) const DEPTH_BEFORE_SHADER: u32 = 1 << 12;
/// `DB_SHADER_CONTROL`'s Z_EXPORT_ENABLE, STENCIL_TEST_VAL_EXPORT_ENABLE and
/// STENCIL_OP_VAL_EXPORT_ENABLE: the program writes depth or stencil.
const DEPTH_STENCIL_EXPORT: u32 = 0b111;
/// `DB_SHADER_CONTROL`'s KILL_ENABLE: the program may kill (discard) pixels.
pub(crate) const KILL_ENABLE: u32 = 1 << 6;
/// `DB_SHADER_CONTROL`'s MASK_EXPORT_ENABLE: the program writes its own coverage.
pub(crate) const MASK_EXPORT_ENABLE: u32 = 1 << 8;

#[cfg(test)]
thread_local! {
    /// [`early_depth`] for the tests of one thread.
    pub(crate) static EARLY_DEPTH_FOR_TESTS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// [`early_depth_coverage_late`] and [`early_depth_kill_late`] for the tests of one thread.
    pub(crate) static EARLY_DEPTH_GUARDS_FOR_TESTS: std::cell::Cell<Option<(bool, bool)>> = const { std::cell::Cell::new(None) };
}

/// Whether a pixel program whose console code tests depth and stencil before it runs
/// ([`DEPTH_BEFORE_SHADER`]) gets the host's early depth-stencil test too: DXIL shader flag
/// ForceEarlyDepthStencil, and on the direct SPIR-V route `OpExecutionMode EarlyFragmentTests`
/// (`emit_spirv/stages.rs`). Without it the host tests after the program wherever the program
/// writes to unordered views or discards, and its writes to unordered views land for pixels
/// the depth test then rejects. The title's transparent pass (glass) keeps its nearest depth
/// and motion with 64-bit atomics into a texture that a later full-screen draw writes into
/// the scene depth and motion vectors with the depth test off: glass behind a character's head
/// took the head's place there, and the passes that pick their effect by each pixel's distance
/// read those pixels at the glass's distance; in play, objects showed through characters'
/// heads and hair (vk Bug 2, video 1000001830.mp4).
/// Programs that write depth or stencil themselves keep the late test, and so, by default,
/// do those the two guards name ([`early_depth_coverage_late`], [`early_depth_kill_late`]).
/// From trustno1-coder/VIctory-NVIDIA 41b4a056 and this project's 96a082ae1 (the D3D12
/// tree's port, with the guards), ported to the vk tree. On by default; `VICTORY_EARLY_DEPTH=0`
/// gives every program the late test, as before. Read once: part of the translation
/// ([`translation_settings`]' ` early-depth=<rule>`, only when on).
pub fn early_depth() -> bool {
    #[cfg(test)]
    if let Some(on) = EARLY_DEPTH_FOR_TESTS.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EARLY_DEPTH").is_none_or(|v| v != "0"))
}

/// Whether a pixel program that writes its coverage (`DB_SHADER_CONTROL`'s
/// [`MASK_EXPORT_ENABLE`], or `SV_Coverage` in its outputs) keeps the late test under
/// [`early_depth`]. With the early test the host writes the depth of every covered sample
/// before the program runs, so the samples the program then drops from its coverage (alpha to
/// coverage as hair, foliage and fences use it) would keep a depth and lose their colour.
/// From trustno1-coder/VIctory-NVIDIA PR #2043 (NotADonky43, merge 1683d1699d), adapted there
/// from fxceless/victory-fork#907 (6f358fc6). On by default;
/// `VICTORY_EARLY_DEPTH_COVERAGE_LATE=0` gives these programs the early test too. Read once;
/// part of the translation ([`early_depth_rule`]).
pub fn early_depth_coverage_late() -> bool {
    #[cfg(test)]
    if let Some((coverage, _)) = EARLY_DEPTH_GUARDS_FOR_TESTS.with(std::cell::Cell::get) {
        return coverage;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_EARLY_DEPTH_COVERAGE_LATE").is_none_or(|v| v != "0")
    })
}

/// Whether a pixel program that may discard ([`KILL_ENABLE`]) and writes no unordered views
/// keeps the late test under [`early_depth`]. With the early test the host writes depth before
/// the program runs, so a pixel the program then discards keeps its depth and loses its
/// colour: the title fades models in with a dither as they come into view, and every model
/// the camera turned to showed black holes for about half a second. The console tests before
/// the program and writes after its kills; with no unordered views the late test differs from
/// that in speed only. Glass, which writes its depth and motion with atomics, keeps the early
/// test and with it the hair fix. From duckey-dev/VIctory-Duckey e762481474. On by default;
/// `VICTORY_EARLY_DEPTH_KILL_LATE=0` gives these programs the early test too. Read once; part
/// of the translation ([`early_depth_rule`]).
pub fn early_depth_kill_late() -> bool {
    #[cfg(test)]
    if let Some((_, kill)) = EARLY_DEPTH_GUARDS_FOR_TESTS.with(std::cell::Cell::get) {
        return kill;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EARLY_DEPTH_KILL_LATE").is_none_or(|v| v != "0"))
}

/// The switches [`early_depth_of`] decides by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EarlyDepthRule {
    /// [`early_depth`]
    pub on: bool,
    /// [`early_depth_coverage_late`]
    pub coverage_late: bool,
    /// [`early_depth_kill_late`]
    pub kill_late: bool,
}

impl EarlyDepthRule {
    /// The rule this run translates by.
    pub(crate) fn now() -> Self {
        Self {
            on: early_depth(),
            coverage_late: early_depth_coverage_late(),
            kill_late: early_depth_kill_late(),
        }
    }

    /// One bit a switch: 1 [`early_depth`], 2 [`early_depth_coverage_late`], 4
    /// [`early_depth_kill_late`]; 0 whenever [`early_depth`] is off (the guards then change
    /// nothing).
    pub(crate) fn bits(self) -> u8 {
        if !self.on {
            return 0;
        }
        1 | (u8::from(self.coverage_late) << 1) | (u8::from(self.kill_late) << 2)
    }
}

/// The early depth rule this run translates by ([`EarlyDepthRule::bits`]): 7 by default, 0
/// with `VICTORY_EARLY_DEPTH=0`. [`translation_settings`] keys on it.
pub fn early_depth_rule() -> u8 {
    EarlyDepthRule::now().bits()
}

/// What a pixel program gets of its console code's early depth test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EarlyDepth {
    /// The console code tests after the program (or it is no pixel program).
    NotAsked,
    /// The host's early test ([`early_depth`] on).
    Given,
    /// The late test: [`early_depth`] is off.
    Off,
    /// The late test: the program writes depth or stencil, which the early test would not take.
    Exports,
    /// The late test: the program writes its coverage ([`early_depth_coverage_late`]).
    Coverage,
    /// The late test: the program may discard and writes no unordered views
    /// ([`early_depth_kill_late`]).
    Discards,
}

/// [`EarlyDepth`] of a pixel program with `db_shader_control` and these outputs, which writes
/// to unordered views or not (`writes_uavs`, `lower::writes_uavs`), under `rule`. Pure, for
/// testing.
pub(crate) fn early_depth_of(
    db_shader_control: u32,
    outputs: &[container::SigElement],
    writes_uavs: bool,
    rule: EarlyDepthRule,
) -> EarlyDepth {
    if db_shader_control & DEPTH_BEFORE_SHADER == 0 {
        EarlyDepth::NotAsked
    } else if db_shader_control & DEPTH_STENCIL_EXPORT != 0
        // (SV_Depth, SV_DepthGreaterEqual, SV_DepthLessEqual, SV_StencilRef)
        || outputs.iter().any(|o| (17..=20).contains(&o.kind))
    {
        EarlyDepth::Exports
    } else if !rule.on {
        EarlyDepth::Off
    } else if rule.coverage_late
        // (SV_Coverage)
        && (db_shader_control & MASK_EXPORT_ENABLE != 0 || outputs.iter().any(|o| o.kind == 14))
    {
        EarlyDepth::Coverage
    } else if rule.kill_late && db_shader_control & KILL_ENABLE != 0 && !writes_uavs {
        EarlyDepth::Discards
    } else {
        EarlyDepth::Given
    }
}

/// [`early_depth_counts`] (index 0) and [`early_depth_counts_spirv`] (index 1).
pub(super) static EARLY_DEPTH_COUNTS: [[std::sync::atomic::AtomicU64; 5]; 2] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 5] }; 2];

/// Pixel programs translated to DXIL since the start whose console code tests depth before
/// them ([`early_depth`]): given the host's early test, left with the late one because the
/// switch is off, because they write depth or stencil, because they write their coverage
/// ([`early_depth_coverage_late`]), because they may discard and write no unordered views
/// ([`early_depth_kill_late`]). (Translations served from the shader cache are not counted.)
pub fn early_depth_counts() -> [u64; 5] {
    EARLY_DEPTH_COUNTS[0]
        .each_ref()
        .map(|n| n.load(std::sync::atomic::Ordering::Relaxed))
}

/// [`early_depth_counts`] of the translations for the direct SPIR-V emitter
/// (`emit_spirv::translate_spirv`, the vk route): `given` is the modules declaring
/// `EarlyFragmentTests`. (Those served from the SPIR-V cache are not counted.)
pub fn early_depth_counts_spirv() -> [u64; 5] {
    EARLY_DEPTH_COUNTS[1]
        .each_ref()
        .map(|n| n.load(std::sync::atomic::Ordering::Relaxed))
}
