//! A list's resolved pipelines, direct-mapped by key: a repeat bind finds its
//! pipeline without asking the pipeline object.

use super::*;

/// Wave 12B: entries of a [`PipeCache`] (direct-mapped).
pub(super) const PIPE_CACHE: usize = 16;

/// Wave 12B: a list's resolved pipelines, by key, direct-mapped: the
/// pipelines its draws and dispatches waited for (a compile-pool lookup and
/// two clock reads each) while the title alternated between more than the
/// one `last_gfx_pipe` kept. A pipeline a recording used stays alive until
/// the list has run (the title keeps its pipeline state objects), so an
/// entry holds for the recording; emptied at each begin.
pub(super) struct PipeCache<K> {
    pub(super) slots: [Option<(K, Pipeline)>; PIPE_CACHE],
}

impl<K: PartialEq + Copy> PipeCache<K> {
    pub(super) fn new() -> Self {
        PipeCache {
            slots: [None; PIPE_CACHE],
        }
    }

    pub(super) fn clear(&mut self) {
        self.slots = [None; PIPE_CACHE];
    }

    pub(super) fn get(&self, at: usize, key: &K) -> Option<Pipeline> {
        match &self.slots[at % PIPE_CACHE] {
            Some((k, p)) if k == key => Some(*p),
            _ => None,
        }
    }

    pub(super) fn put(&mut self, at: usize, key: K, p: Pipeline) {
        self.slots[at % PIPE_CACHE] = Some((key, p));
    }
}

/// A graphics pipeline's key in a [`PipeCache`]: the title's pipeline, the
/// bound colour formats (up to 8) and their count, the depth format, the
/// sample count and the rectangle draws (as `last_gfx_pipe`'s). The forms
/// that leave pixels out ([`crate::vkpipe::faded`]) are in a cache of their
/// own, by the same key.
pub(super) type GfxKey = (usize, [u32; 8], u8, u32, u32, bool);

/// The slot of a [`PipeCache`] for `key`.
pub(super) fn gfx_slot(key: &GfxKey) -> usize {
    let mut h = (key.0 >> 4) as u64;
    for f in key.1 {
        h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ u64::from(f);
    }
    h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ u64::from(key.3) ^ (u64::from(key.4) << 8);
    ((h ^ (h >> 29)) as usize).wrapping_add(usize::from(key.5))
}

/// The slot of a [`PipeCache`] for a title pipeline at `address`.
pub(super) fn pipe_slot(address: usize) -> usize {
    (address >> 4) ^ (address >> 12)
}
