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

#[cfg(test)]
thread_local! {
    /// A test's choice for [`on`], for its thread only.
    pub(super) static TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}
