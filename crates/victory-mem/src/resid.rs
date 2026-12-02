//! Texture residency **policy** (WP-20, Sonnet under vk-mem): which levels a
//! texture should hold and which levels to drop under budget pressure. The
//! Vulkan mechanism (make or promote the image, null the views, retire)
//! stays in victory-vk `mem/residency.rs` and acts on these answers
//! (proposal S8 in `vk/mem-signatures-2026-12-02.md`).
//!
//! - **Levels on demand** (L6, L31): a texture holds only the levels whose
//!   title bytes are present, as one unbroken run from some level down to
//!   the mip tail; the tail (levels `tail_first..`) is all or nothing.
//!   With every level eager, run 361 took +3.6 GB and broke the picture.
//! - **Use stamps:** a submission that names a texture's view stamps it with
//!   the frame. Stamping is batched (one lock per submission, not per
//!   view).
//! - **Eviction:** drops the finest resident levels of the least recently
//!   used textures, never one used within `min_age` frames and never the
//!   tail, until enough bytes are freed. A texture with dropped levels
//!   grows back when it is used again ([`ResidencyPolicy::to_grow`]).
//!
//! Internal mutex; every method `&self`.

use crate::TextureId;

/// What a texture holds now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resident {
    /// Finest level held (0 = all).
    pub first_level: u32,
    /// Bytes of the levels held.
    pub bytes: u64,
    pub last_used_frame: u32,
}

/// One eviction step for the backend to carry out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Eviction {
    pub texture: TextureId,
    /// The texture keeps levels `new_first..` only.
    pub new_first: u32,
    /// Bytes this frees.
    pub freed: u64,
}

pub struct ResidencyPolicy {
    // (implementation: WP-20)
}

impl ResidencyPolicy {
    pub fn new() -> ResidencyPolicy {
        todo!("WP-20")
    }

    /// Starts tracking `t`: `level_bytes[i]` is level `i`'s size; levels
    /// `tail_first..` are the mip tail (`tail_first <= level_bytes.len()`).
    /// No level is present yet; nothing is resident.
    pub fn track(&self, t: TextureId, level_bytes: &[u64], tail_first: u32) {
        todo!("WP-20")
    }

    /// Stops tracking `t` (destroyed).
    pub fn forget(&self, t: TextureId) {
        todo!("WP-20")
    }

    /// The title's bytes of `level` are now present (mapped and written) or
    /// gone (unmapped).
    pub fn set_present(&self, t: TextureId, level: u32, present: bool) {
        todo!("WP-20")
    }

    /// The finest level `t` should hold: the smallest `l` such that every
    /// level from `l` to the end is present. `None` while any tail level is
    /// missing (then the texture holds nothing and views read a null).
    pub fn wanted(&self, t: TextureId) -> Option<u32> {
        todo!("WP-20")
    }

    /// The backend made `t` hold levels `first..` (`None`: nothing).
    pub fn set_resident(&self, t: TextureId, first: Option<u32>) {
        todo!("WP-20")
    }

    pub fn resident(&self, t: TextureId) -> Option<Resident> {
        todo!("WP-20")
    }

    /// A submission in `frame` named these textures' views.
    pub fn stamp(&self, ts: &[TextureId], frame: u32) {
        todo!("WP-20")
    }

    /// Textures used since `since` (wrapping frame clock) that hold coarser
    /// levels than `wanted` (or nothing while something is wanted): `(t,
    /// wanted first level)`, up to `limit`, most recently used first.
    pub fn to_grow(&self, since: u32, limit: usize) -> Vec<(TextureId, u32)> {
        todo!("WP-20")
    }

    /// Picks drops that free at least `bytes` (or everything allowed):
    /// textures not used within `min_age` frames of `now`, least recently
    /// used first; from each, its finest levels one at a time down to (not
    /// including) the tail. Does not change state: the backend calls
    /// `set_resident` as it carries each out.
    pub fn pick_evictions(&self, now: u32, min_age: u32, bytes: u64) -> Vec<Eviction> {
        todo!("WP-20")
    }

    /// Bytes held by every tracked texture.
    pub fn resident_bytes(&self) -> u64 {
        todo!("WP-20")
    }
}

impl Default for ResidencyPolicy {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const T: TextureId = TextureId(1);
    const U: TextureId = TextureId(2);
    // 4 levels: 64, 16, 4 bytes, then a 2-level tail (1 + 1).
    const LEVELS: [u64; 5] = [64, 16, 4, 1, 1];

    fn tracked(p: &ResidencyPolicy, t: TextureId) {
        p.track(t, &LEVELS, 3);
    }

    #[test]
    #[ignore = "WP-20: not built yet"]
    fn wanted_is_the_unbroken_run_down_to_a_whole_tail() {
        let p = ResidencyPolicy::new();
        tracked(&p, T);
        assert_eq!(p.wanted(T), None);
        p.set_present(T, 3, true);
        assert_eq!(p.wanted(T), None); // half a tail is nothing
        p.set_present(T, 4, true);
        assert_eq!(p.wanted(T), Some(3));
        p.set_present(T, 0, true); // level 0 without 1 and 2: a broken run
        assert_eq!(p.wanted(T), Some(3));
        p.set_present(T, 1, true);
        p.set_present(T, 2, true);
        assert_eq!(p.wanted(T), Some(0));
        p.set_present(T, 1, false);
        assert_eq!(p.wanted(T), Some(2));
    }

    #[test]
    #[ignore = "WP-20: not built yet"]
    fn resident_bytes_follow_set_resident() {
        let p = ResidencyPolicy::new();
        tracked(&p, T);
        tracked(&p, U);
        p.set_resident(T, Some(1)); // 16 + 4 + 1 + 1
        p.set_resident(U, Some(3)); // tail only
        assert_eq!(p.resident(T).unwrap().bytes, 22);
        assert_eq!(p.resident_bytes(), 24);
        p.set_resident(T, None);
        assert_eq!(p.resident(T), None);
        p.forget(U);
        assert_eq!(p.resident_bytes(), 0);
    }

    #[test]
    #[ignore = "WP-20: not built yet"]
    fn evictions_take_the_coldest_finest_levels_and_never_the_tail() {
        let p = ResidencyPolicy::new();
        for t in [T, U] {
            tracked(&p, t);
            for l in 0..5 {
                p.set_present(t, l, true);
            }
            p.set_resident(t, Some(0));
        }
        p.stamp(&[T], 10);
        p.stamp(&[U], 50);
        // U was used 10 frames ago: protected by min_age 20. T gives level 0.
        assert_eq!(
            p.pick_evictions(60, 20, 50),
            vec![Eviction {
                texture: T,
                new_first: 1,
                freed: 64
            }]
        );
        // Ask for more than T can give: T down to its tail, nothing of U.
        let e = p.pick_evictions(60, 20, 1000);
        assert_eq!(e.iter().map(|e| e.freed).sum::<u64>(), 84);
        assert!(e.iter().all(|e| e.texture == T && e.new_first <= 3));
        // Both cold: the least recently used goes first.
        let e = p.pick_evictions(200, 20, 70);
        assert_eq!(e[0].texture, T);
        assert_eq!(e[1].texture, T);
    }

    #[test]
    #[ignore = "WP-20: not built yet"]
    fn a_used_texture_below_its_wanted_levels_grows_back() {
        let p = ResidencyPolicy::new();
        tracked(&p, T);
        for l in 0..5 {
            p.set_present(T, l, true);
        }
        p.set_resident(T, Some(2)); // evicted earlier
        assert!(p.to_grow(5, 10).is_empty()); // not used since frame 5
        p.stamp(&[T], 7);
        assert_eq!(p.to_grow(5, 10), vec![(T, 0)]);
        p.set_resident(T, Some(0));
        assert!(p.to_grow(5, 10).is_empty());
    }
}
