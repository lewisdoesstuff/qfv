//! Reads of another lane of a pixel's quad reach helper lanes.
//!
//! The console runs a pixel shader in whole-quad mode: the pixels of a quad
//! that the triangle does not cover (at its edges) and discarded ones run
//! as helpers, in EXEC, and a quad permutation (`v_mov_b32_dpp quad_perm`,
//! `ds_swizzle_b32` with a quad pattern) reads them like any lane. A
//! derivative the title takes by hand this way is the difference of two
//! lanes of the quad.
//!
//! Host wave operations (`WaveReadLaneAt`) leave helper lanes out: on AMD
//! they read 0 from one, so at a triangle's edge such a derivative was the
//! whole value, the texture read that used it took its smallest level, and
//! the edges showed as lines on car paint, glass and skin (Belobug 03629f3).
//! Quad operations (`QuadReadLaneAt`) do read helper lanes, so in a pixel
//! shader a read that stays in the quad goes through them.
//!
//! DPP8 (`v_mov_b32_dpp8` and the like) picks, for each lane of a group of
//! eight, any lane of the group. When every lane picks in its own half of
//! the eight, its own quad, it is a quad read too (each quad may permute
//! its own way), and goes the same way: before, a pixel shader with one
//! failed to translate ("a cross-lane operation outside compute").
//! `VICTORY_DPP8_QUAD=0` leaves DPP8 out of quad reads, as before (part of
//! the translation too).
//!
//! `VICTORY_QUAD_HELPERS=0` reads through wave operations, as before. Part of
//! the translation: the shader cache keys on it.

/// Whether a pixel shader's reads within its quad go through quad
/// operations (on unless `VICTORY_QUAD_HELPERS=0`).
pub(super) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUAD_HELPERS").is_none_or(|v| v != "0"))
}

/// Whether DPP8 within quads is a quad read in a pixel shader (on unless
/// `VICTORY_DPP8_QUAD=0`, which leaves such shaders untranslated, as
/// before quadlod29).
pub(super) fn dpp8_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DPP8_QUAD").is_none_or(|v| v != "0"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`on`], for its thread only.
    pub(super) static TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the DPP8 selection `sel` (three bits a lane, lane 0 lowest) has
/// every lane of the eight pick a lane of its own quad: lanes 0-3 among
/// 0-3, lanes 4-7 among 4-7.
pub(super) fn dpp8_in_quads(sel: u32) -> bool {
    (0..8).all(|lane| (sel >> (3 * lane) & 7) >> 2 == lane >> 2)
}

#[cfg(test)]
mod dpp8_tests {
    use super::dpp8_in_quads;

    /// `sel` of the picks of lanes 0..8.
    fn sel(picks: [u32; 8]) -> u32 {
        picks
            .iter()
            .enumerate()
            .fold(0, |s, (lane, &p)| s | p << (3 * lane))
    }

    #[test]
    fn dpp8_stays_in_quads_only_when_each_half_picks_in_itself() {
        assert!(dpp8_in_quads(sel([0, 1, 2, 3, 4, 5, 6, 7])));
        // Each quad its own permutation.
        assert!(dpp8_in_quads(sel([1, 0, 3, 2, 7, 7, 4, 5])));
        assert!(dpp8_in_quads(sel([3, 3, 3, 3, 4, 4, 4, 4])));
        // Lane 0 reads lane 4; lane 7 reads lane 0.
        assert!(!dpp8_in_quads(sel([4, 1, 2, 3, 4, 5, 6, 7])));
        assert!(!dpp8_in_quads(sel([0, 1, 2, 3, 4, 5, 6, 0])));
        // Halves swapped.
        assert!(!dpp8_in_quads(sel([4, 5, 6, 7, 0, 1, 2, 3])));
    }
}
