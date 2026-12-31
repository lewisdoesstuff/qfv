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
///
/// It must not outlive the recording: the compile pool destroys pipelines that
/// nobody has asked it for in a while (`CompilePool::get` is the asking).
///
/// The slots are made when the first pipeline goes in, and an emptied cache keeps
/// them: each says for which filling it is.
pub(super) struct PipeCache<K, const N: usize = PIPE_CACHE> {
    slots: Vec<Option<(u64, K, Pipeline)>>,
    filling: u64,
}

/// Entries of the graphics pipelines' cache. In a drive a list draws with more
/// than [`PIPE_CACHE`] of them: 399,000 of 939,000 looks in 10 s found another
/// key in their slot, or none.
pub(super) const GFX_CACHE: usize = 64;

/// Entries of the compute pipelines' cache (matching [`GFX_CACHE`] to cut
/// thrashing in compute-heavy command lists).
pub(super) const CMP_CACHE: usize = 64;

impl<K: PartialEq + Copy, const N: usize> PipeCache<K, N> {
    pub(super) fn new() -> Self {
        PipeCache {
            slots: Vec::new(),
            filling: 0,
        }
    }

    pub(super) fn clear(&mut self) {
        self.filling += 1;
    }

    pub(super) fn get(&self, at: usize, key: &K) -> Option<Pipeline> {
        [at, at ^ 1].into_iter().find_map(|at| {
            let (_, k, p) = self.filled(at)?;
            (k == key).then_some(*p)
        })
    }

    /// The entry of this filling at `at`.
    fn filled(&self, at: usize) -> Option<&(u64, K, Pipeline)> {
        let entry = self.slots.get(at % N)?.as_ref()?;
        (entry.0 == self.filling).then_some(entry)
    }

    pub(super) fn put(&mut self, at: usize, key: K, p: Pipeline) {
        if self.slots.is_empty() {
            self.slots.resize(N, None);
        }
        // Two keys of one slot may both stay, the later one beside it.
        let taken = self.filled(at).is_some_and(|e| e.1 != key);
        let at = if taken && self.filled(at ^ 1).is_none() {
            at ^ 1
        } else {
            at
        };
        self.slots[at % N] = Some((self.filling, key, p));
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
    // The high bits: a product's low ones come of the low bits of the address alone,
    // and pipelines lie at multiples of their size.
    let h = (h ^ (h >> 29)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    ((h >> 40) as usize).wrapping_add(usize::from(key.5))
}

/// The slot of a [`PipeCache`] for a title pipeline at `address`.
pub(super) fn pipe_slot(address: usize) -> usize {
    (address >> 4) ^ (address >> 12)
}
