//! A lock-free filter of the textures whose image does not hold every level.

use super::*;

/// Lock-free filter of the texture ids whose image does not hold every level
/// (made or swapped with `first_level > 0`; cleared by a swap back to level
/// 0). Lets `note_use_id` (throttled to once per 8-frame epoch) skip
/// `self.by_id` (the `table` lock) for full-res textures while queueing
/// actively-drawn shrunk textures (e.g. player clothing, nearby trees) into
/// `resid.grow` so they can promote back to mip 0. One bit per id, dense
/// (vk-note-use-lockfree: the old 64K-bit table aliased ids 64Ki apart, and
/// with ~230k ids in a run most of its bits were set). Ids past the dense
/// table always read "maybe" (the old filter's safe side).
static SHRUNK_BITS: victory_mem::dense::DenseAtomic<AtomicU64> =
    victory_mem::dense::DenseAtomic::new();

#[inline]
pub(crate) fn mark_shrunk(id: TextureId) {
    if let Some(w) = SHRUNK_BITS.entry(u64::from(id.0 >> 6)) {
        w.fetch_or(1u64 << (id.0 & 63), Relaxed);
    }
}

#[inline]
pub(crate) fn clear_shrunk(id: TextureId) {
    if let Some(w) = SHRUNK_BITS.get(u64::from(id.0 >> 6)) {
        let bit = 1u64 << (id.0 & 63);
        if w.load(Relaxed) & bit != 0 {
            w.fetch_and(!bit, Relaxed);
        }
    }
}

#[inline]
pub(crate) fn is_maybe_shrunk(id: TextureId) -> bool {
    let wi = u64::from(id.0 >> 6);
    if wi >= victory_mem::dense::CAP {
        return true;
    }
    SHRUNK_BITS
        .get(wi)
        .is_some_and(|w| w.load(Relaxed) & (1u64 << (id.0 & 63)) != 0)
}
