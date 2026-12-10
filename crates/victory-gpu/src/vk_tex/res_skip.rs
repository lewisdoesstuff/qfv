//! vk-tex-super-and-res-opt: the residency step leaves alone the textures
//! the fast retire is about to take (`VICTORY_VK_RES_SKIP_RETIRABLE`).
//!
//! Run 1963 (house-pan, `df547ffb9`, `VICTORY_VK_TEX_RETIRE_FRAMES=12`): the
//! step began ~5,400 swaps every 10 s on the title's entries (`begin_ms`
//! ~1.9 s a 10 s, `residency_ms` ~2.4 s), nearly all of them shrinks that
//! needed no pressure: ~60% superseded shrinks (phase 3b: a superseded
//! texture no slot names, to its coarsest level) and ~35% presence shrinks
//! (the title unmapped its finer levels). Pressure shrinks were ~1 pick a
//! 10 s. Each shrink makes an image, copies the kept levels into it and
//! retires the old one.
//!
//! A superseded texture no slot names whose source newer textures cover
//! whole is exactly what `retire` unlinks at its next pass (~2 s with the
//! fast retire), and its image goes then. Shrinking it first is an image, a
//! copy and a retire for an image that is dropped a moment later. With the
//! switch on:
//!
//! - **3b** leaves such a texture out of its list (the audit builds it),
//! - **3a** (presence) drops the wait of such a texture instead of shrinking
//!   it,
//!
//! when the retire is on. A texture the retire puts back (a slot named it
//! meanwhile) is an ordinary texture again: the next audit pass and the next
//! unmap decide for it as before.

use super::*;

/// `VICTORY_VK_RES_SKIP_RETIRABLE` (on, `=0` off; flippable in an in-run
/// A/B). With `VICTORY_VK_TEX_RETIRE_PARTIAL` (run 1985, A/B by lap):
/// house-fast-l -2.9 ms mean, house-fast-r even; superseded shrinks 0.
pub(super) fn on() -> bool {
    crate::toggled!("VICTORY_VK_RES_SKIP_RETIRABLE", on)
}

/// Superseded shrinks left out of the list (3b), all time.
pub(super) static SUPER_SKIPPED: AtomicU64 = AtomicU64::new(0);
/// Presence shrinks dropped (3a), all time.
pub(super) static PRESENCE_SKIPPED: AtomicU64 = AtomicU64::new(0);
/// Presence shrinks begun on a superseded texture, and on one no slot
/// names that newer textures cover whole, all time (the split of 3a).
pub(super) static PRESENCE_SUPER: AtomicU64 = AtomicU64::new(0);
pub(super) static PRESENCE_RETIRABLE: AtomicU64 = AtomicU64::new(0);
/// Textures the retire dropped that were held small by a superseded shrink
/// (the shrink was for nothing), all time.
pub(super) static RETIRED_HELD_SMALL: AtomicU64 = AtomicU64::new(0);

/// Whether the retire will take `t` at its next pass (as far as the last
/// audit pass saw: superseded, no slot, covered whole; the retire's own
/// re-checks decide).
pub(super) fn retirable(t: &VkTexture) -> bool {
    retire::on()
        && t.sampled_only
        && matches!(t.key(), TexKey::Resource(_))
        && t.superseded_unslotted.load(Relaxed)
        && (t.covered_whole.load(Relaxed) || retire::partial_on())
        && !t.copy_src.load(Relaxed)
}

/// The books line's part.
pub(super) fn books() -> String {
    format!(
        "on={} super_skipped={} presence_skipped={} presence_super={} presence_retirable={} retired_held_small={}",
        on(),
        SUPER_SKIPPED.load(Relaxed),
        PRESENCE_SKIPPED.load(Relaxed),
        PRESENCE_SUPER.load(Relaxed),
        PRESENCE_RETIRABLE.load(Relaxed),
        RETIRED_HELD_SMALL.load(Relaxed),
    )
}
