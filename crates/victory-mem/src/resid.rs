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
//!
//! **Frame clock:** frames are `u32` and wrap. Every age is
//! `now.wrapping_sub(last)`; a stamp "ahead" of `now` (age above
//! `i32::MAX`) counts as just used. `to_grow` has no `now`, so the policy
//! keeps the newest frame it was stamped with (`clock`) and measures
//! `since` and each texture's last use against it. A `since` ahead of the
//! clock matches nothing.
//!
//! **Tail:** a texture whose `tail_first` equals its level count has no
//! tail; its last level then stands in for one, so it is never evicted and
//! `wanted` needs it present. A texture with no levels is never wanted.
//!
//! **Untracked ids and bad arguments** are ignored, never a panic:
//! `set_present`/`set_resident`/`forget`/`stamp` of an id that is not tracked
//! do nothing, a level out of range is ignored, `set_resident(Some(first))`
//! with `first` past the last level counts as `None`, and `track` of an id
//! that is already tracked starts it over (nothing present, nothing
//! resident).

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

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

/// One tracked texture.
struct Tex {
    level_bytes: Vec<u64>,
    /// First level of the tail, clamped to `0..=len`.
    tail_first: u32,
    /// `present[i]`: the title's bytes of level `i` are there.
    present: Vec<bool>,
    /// Finest level the backend holds; `None` = nothing.
    resident_first: Option<u32>,
    /// Bytes of `resident_first..` (kept in step with it).
    resident_bytes: u64,
    last_used: u32,
    /// `false` until the first stamp (then `last_used` means nothing).
    stamped: bool,
}

impl Tex {
    fn levels(&self) -> u32 {
        self.level_bytes.len() as u32
    }

    /// First level of what is never evicted and must be present to hold
    /// anything: the tail, or the last level when there is no tail.
    fn floor(&self) -> u32 {
        self.tail_first.min(self.levels().saturating_sub(1))
    }

    fn bytes_from(&self, first: u32) -> u64 {
        self.level_bytes
            .get(first as usize..)
            .map_or(0, |s| s.iter().sum())
    }

    fn wanted(&self) -> Option<u32> {
        let floor = self.floor() as usize;
        if self.present.is_empty() || !self.present[floor..].iter().all(|&p| p) {
            return None;
        }
        let mut l = floor;
        while l > 0 && self.present[l - 1] {
            l -= 1;
        }
        Some(l as u32)
    }
}

#[derive(Default)]
struct Inner {
    textures: HashMap<TextureId, Tex>,
    /// Sum of every `resident_bytes`.
    total: u64,
    /// The newest frame any stamp named (wrapping order).
    clock: u32,
    any_stamp: bool,
}

pub struct ResidencyPolicy {
    inner: Mutex<Inner>,
    /// Textures `to_grow_among` has examined, all-time. A counter, not a
    /// log: the test of "no full scan" reads the difference around a call.
    grow_visited: AtomicU64,
}

/// Is `a` the same frame as `b` or later, on the wrapping clock?
fn at_or_after(a: u32, b: u32) -> bool {
    a.wrapping_sub(b) <= i32::MAX as u32
}

impl ResidencyPolicy {
    pub fn new() -> ResidencyPolicy {
        ResidencyPolicy {
            inner: Mutex::new(Inner::default()),
            grow_visited: AtomicU64::new(0),
        }
    }

    /// The newest frame any stamp named (what `to_grow` and the backend's
    /// residency step measure ages against); 0 before the first stamp.
    pub fn clock(&self) -> u32 {
        self.lock().clock
    }

    /// Textures [`ResidencyPolicy::to_grow_among`] has examined since the
    /// policy was made (WP-20b: a call must cost the candidates, never every
    /// tracked texture).
    pub fn grow_visited(&self) -> u64 {
        self.grow_visited.load(Ordering::Relaxed)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        // The state has no invariant a panic elsewhere can leave half-made
        // across the lock (every method finishes its edit before it can
        // panic), so a poisoned lock is still good.
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Starts tracking `t`: `level_bytes[i]` is level `i`'s size; levels
    /// `tail_first..` are the mip tail (`tail_first <= level_bytes.len()`).
    /// No level is present yet; nothing is resident.
    pub fn track(&self, t: TextureId, level_bytes: &[u64], tail_first: u32) {
        let tex = Tex {
            level_bytes: level_bytes.to_vec(),
            tail_first: tail_first.min(level_bytes.len() as u32),
            present: vec![false; level_bytes.len()],
            resident_first: None,
            resident_bytes: 0,
            last_used: 0,
            stamped: false,
        };
        let mut g = self.lock();
        if let Some(old) = g.textures.insert(t, tex) {
            g.total -= old.resident_bytes;
        }
    }

    /// Stops tracking `t` (destroyed).
    pub fn forget(&self, t: TextureId) {
        let mut g = self.lock();
        if let Some(old) = g.textures.remove(&t) {
            g.total -= old.resident_bytes;
        }
    }

    /// The title's bytes of `level` are now present (mapped and written) or
    /// gone (unmapped).
    pub fn set_present(&self, t: TextureId, level: u32, present: bool) {
        if let Some(tex) = self.lock().textures.get_mut(&t) {
            if let Some(p) = tex.present.get_mut(level as usize) {
                *p = present;
            }
        }
    }

    /// The finest level `t` should hold: the smallest `l` such that every
    /// level from `l` to the end is present. `None` while any tail level is
    /// missing (then the texture holds nothing and views read a null).
    pub fn wanted(&self, t: TextureId) -> Option<u32> {
        self.lock().textures.get(&t).and_then(Tex::wanted)
    }

    /// The backend made `t` hold levels `first..` (`None`: nothing).
    pub fn set_resident(&self, t: TextureId, first: Option<u32>) {
        let mut g = self.lock();
        let Inner {
            textures, total, ..
        } = &mut *g;
        let Some(tex) = textures.get_mut(&t) else {
            return;
        };
        let first = first.filter(|&f| f < tex.levels());
        let bytes = first.map_or(0, |f| tex.bytes_from(f));
        *total = *total - tex.resident_bytes + bytes;
        tex.resident_first = first;
        tex.resident_bytes = bytes;
    }

    pub fn resident(&self, t: TextureId) -> Option<Resident> {
        let g = self.lock();
        let tex = g.textures.get(&t)?;
        Some(Resident {
            first_level: tex.resident_first?,
            bytes: tex.resident_bytes,
            last_used_frame: tex.last_used,
        })
    }

    /// A submission in `frame` named these textures' views.
    pub fn stamp(&self, ts: &[TextureId], frame: u32) {
        let mut g = self.lock();
        if !g.any_stamp || !at_or_after(g.clock, frame) {
            g.clock = frame;
            g.any_stamp = true;
        }
        for t in ts {
            if let Some(tex) = g.textures.get_mut(t) {
                // A late, older stamp never moves the last use back.
                if !tex.stamped || at_or_after(frame, tex.last_used) {
                    tex.last_used = frame;
                    tex.stamped = true;
                }
            }
        }
    }

    /// Textures used since `since` (wrapping frame clock) that hold coarser
    /// levels than `wanted` (or nothing while something is wanted): `(t,
    /// wanted first level)`, up to `limit`, most recently used first.
    pub fn to_grow(&self, since: u32, limit: usize) -> Vec<(TextureId, u32)> {
        let g = self.lock();
        if limit == 0 || !g.any_stamp || !at_or_after(g.clock, since) {
            return Vec::new();
        }
        let window = g.clock.wrapping_sub(since);
        let mut hits: Vec<(u32, TextureId, u32)> = Vec::new();
        for (&id, tex) in &g.textures {
            if !tex.stamped {
                continue;
            }
            let age = g.clock.wrapping_sub(tex.last_used);
            if age > window {
                continue; // last used before `since`
            }
            let Some(want) = tex.wanted() else { continue };
            if tex.resident_first.is_none_or(|have| have > want) {
                hits.push((age, id, want));
            }
        }
        hits.sort_unstable_by_key(|&(age, id, _)| (age, id));
        hits.truncate(limit);
        hits.into_iter().map(|(_, id, want)| (id, want)).collect()
    }

    /// [`ResidencyPolicy::to_grow`] over a candidate set instead of every
    /// tracked texture (WP-20b, vk-lead's call 6): `candidates` are the
    /// textures the recorder noted as used while not fully resident. Same
    /// answer as `to_grow` restricted to them, same order (most recently
    /// used first, then id), up to `limit`; an id twice in `candidates`
    /// counts once; an id that is not tracked, never stamped, used before
    /// `since`, with nothing wanted, or already holding what is wanted is
    /// left out. Examines only the candidates (each bumps
    /// [`ResidencyPolicy::grow_visited`] once): the cost is the set's size,
    /// whatever is tracked.
    ///
    /// The body phase replaces `to_grow` with this (the old scan has no
    /// other caller); until then both exist so the tree's tests keep passing.
    pub fn to_grow_among(
        &self,
        since: u32,
        limit: usize,
        candidates: &[TextureId],
    ) -> Vec<(TextureId, u32)> {
        todo!("WP-20b")
    }

    /// Picks drops that free at least `bytes` (or everything allowed):
    /// textures not used within `min_age` frames of `now`, least recently
    /// used first; from each, its finest levels one at a time down to (not
    /// including) the tail. Does not change state: the backend calls
    /// `set_resident` as it carries each out.
    pub fn pick_evictions(&self, now: u32, min_age: u32, bytes: u64) -> Vec<Eviction> {
        let mut out = Vec::new();
        if bytes == 0 {
            return out;
        }
        let g = self.lock();
        // (age, id): never-stamped textures are the oldest of all.
        let mut eligible: Vec<(u64, TextureId, &Tex)> = Vec::new();
        for (&id, tex) in &g.textures {
            let Some(first) = tex.resident_first else {
                continue;
            };
            if first >= tex.floor() {
                continue; // nothing but the tail
            }
            let age = if tex.stamped {
                let age = now.wrapping_sub(tex.last_used);
                if age < min_age || age > i32::MAX as u32 {
                    continue; // used lately (or stamped ahead of `now`)
                }
                u64::from(age)
            } else {
                u64::MAX
            };
            eligible.push((age, id, tex));
        }
        eligible.sort_unstable_by_key(|&(age, id, _)| (std::cmp::Reverse(age), id));
        let mut freed = 0u64;
        'textures: for (_, id, tex) in eligible {
            let first = tex.resident_first.unwrap_or(0);
            for level in first..tex.floor() {
                let b = tex.level_bytes[level as usize];
                out.push(Eviction {
                    texture: id,
                    new_first: level + 1,
                    freed: b,
                });
                freed = freed.saturating_add(b);
                if freed >= bytes {
                    break 'textures;
                }
            }
        }
        out
    }

    /// Bytes held by every tracked texture.
    pub fn resident_bytes(&self) -> u64 {
        self.lock().total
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

    fn all_present_and_resident(p: &ResidencyPolicy, t: TextureId) {
        tracked(p, t);
        for l in 0..5 {
            p.set_present(t, l, true);
        }
        p.set_resident(t, Some(0));
    }

    #[test]
    fn frame_clock_wraps_near_u32_max() {
        let p = ResidencyPolicy::new();
        all_present_and_resident(&p, T);
        all_present_and_resident(&p, U);
        // T used at MAX-5, U at 3 (8 frames later, after the wrap).
        p.stamp(&[T], u32::MAX - 5);
        p.stamp(&[U], 3);
        assert_eq!(p.resident(U).unwrap().last_used_frame, 3);
        // At now = 10: T is 16 old, U is 7 old. min_age 10 protects U only.
        let e = p.pick_evictions(10, 10, 1);
        assert_eq!(e.len(), 1);
        assert_eq!(e[0].texture, T);
        // min_age 20 protects both.
        assert!(p.pick_evictions(10, 20, 1000).is_empty());
        // Both cold: T (older across the wrap) goes first.
        let e = p.pick_evictions(100, 10, 70);
        assert_eq!((e[0].texture, e[1].texture), (T, T));
        let e = p.pick_evictions(100, 10, 1000);
        assert_eq!(e.iter().filter(|e| e.texture == T).count(), 3);
        assert_eq!(e[3].texture, U);
        // A stamp ahead of `now` (a submission in flight) is just used.
        p.stamp(&[T], 20);
        assert!(p.pick_evictions(10, 5, 1000).iter().all(|e| e.texture == U));
        assert_eq!(p.pick_evictions(10, 5, 1000).len(), 3);
        // Grow-back across the wrap: `since` before it, stamps on both sides.
        let p = ResidencyPolicy::new();
        for t in [T, U] {
            tracked(&p, t);
            for l in 0..5 {
                p.set_present(t, l, true);
            }
            p.set_resident(t, Some(3));
        }
        p.stamp(&[T], u32::MAX - 1);
        p.stamp(&[U], 2);
        assert_eq!(p.to_grow(u32::MAX - 3, 10), vec![(U, 0), (T, 0)]);
        assert_eq!(p.to_grow(0, 10), vec![(U, 0)]);
        assert_eq!(p.to_grow(u32::MAX - 3, 1), vec![(U, 0)]);
        // `since` ahead of the clock matches nothing.
        assert!(p.to_grow(3, 10).is_empty());
        // An older stamp arriving late does not move the last use back.
        p.stamp(&[U], u32::MAX - 100);
        assert_eq!(p.resident(U).unwrap().last_used_frame, 2);
    }

    #[test]
    fn forget_and_track_of_the_same_id() {
        let p = ResidencyPolicy::new();
        all_present_and_resident(&p, T);
        p.stamp(&[T], 9);
        assert_eq!(p.resident_bytes(), 86);
        // Tracking again starts over: nothing present, resident or used.
        tracked(&p, T);
        assert_eq!(p.wanted(T), None);
        assert_eq!(p.resident(T), None);
        assert_eq!(p.resident_bytes(), 0);
        assert!(p.to_grow(0, 10).is_empty());
        // Forget, then the same id again: fresh, and the old state is gone.
        all_present_and_resident(&p, T);
        p.forget(T);
        p.forget(T); // twice is fine
        assert_eq!(p.resident(T), None);
        assert_eq!(p.wanted(T), None);
        assert_eq!(p.resident_bytes(), 0);
        assert!(p.pick_evictions(1000, 0, 1000).is_empty());
        p.set_present(T, 0, true); // untracked: ignored
        p.set_resident(T, Some(0));
        p.stamp(&[T], 3);
        assert_eq!(p.resident_bytes(), 0);
        tracked(&p, T);
        assert_eq!(p.wanted(T), None);
        assert_eq!(p.resident(T), None);
        assert!(p.to_grow(0, 10).is_empty());
    }

    #[test]
    fn totals_stay_in_step_and_bad_arguments_are_ignored() {
        let p = ResidencyPolicy::new();
        tracked(&p, T);
        tracked(&p, U);
        p.set_resident(T, Some(0));
        p.set_resident(U, Some(2));
        assert_eq!(p.resident_bytes(), 86 + 6);
        p.set_resident(T, Some(0)); // same again: no double count
        assert_eq!(p.resident_bytes(), 92);
        p.set_resident(T, Some(9)); // past the last level: nothing
        assert_eq!(p.resident(T), None);
        assert_eq!(p.resident_bytes(), 6);
        tracked(&p, U); // re-track drops U's bytes
        assert_eq!(p.resident_bytes(), 0);
        p.set_present(T, 99, true); // out of range
        assert_eq!(p.wanted(T), None);
        // Nothing to give: zero bytes asked, or only tails held.
        p.set_resident(T, Some(3));
        assert!(p.pick_evictions(1000, 0, 0).is_empty());
        assert!(p.pick_evictions(1000, 0, 1000).is_empty());
    }

    #[test]
    fn no_tail_and_no_levels() {
        let p = ResidencyPolicy::new();
        // Three levels, no tail: the last level stands in for one.
        p.track(T, &[8, 4, 2], 3);
        assert_eq!(p.wanted(T), None);
        p.set_present(T, 2, true);
        assert_eq!(p.wanted(T), Some(2));
        p.set_present(T, 1, true);
        assert_eq!(p.wanted(T), Some(1));
        p.set_resident(T, Some(0));
        let e = p.pick_evictions(100, 0, 1000);
        assert_eq!(e.iter().map(|e| e.freed).sum::<u64>(), 12); // never level 2
        assert_eq!(e.last().unwrap().new_first, 2);
        // A tail_first past the end is clamped; no levels at all is fine.
        p.track(U, &[], 7);
        assert_eq!(p.wanted(U), None);
        p.set_resident(U, Some(0));
        assert_eq!(p.resident(U), None);
        p.stamp(&[U], 1);
        assert!(p.to_grow(0, 10).is_empty());
    }

    #[test]
    fn never_stamped_textures_are_the_first_to_go_and_never_grow() {
        let p = ResidencyPolicy::new();
        all_present_and_resident(&p, T);
        all_present_and_resident(&p, U);
        p.stamp(&[U], 100);
        let e = p.pick_evictions(150, 10, 1);
        assert_eq!(e[0].texture, T);
        p.set_resident(T, Some(2));
        assert!(p.to_grow(0, 10).is_empty()); // T was never used
    }

    // ---- WP-20b: the grow candidate set (ignored until the body) ----

    /// `n` textures, all present, resident from level 2 (so each wants a
    /// grow), ids `10..10 + n`, stamped at frame `10 + i`.
    fn evicted_ones(p: &ResidencyPolicy, n: u32) -> Vec<TextureId> {
        (0..n)
            .map(|i| {
                let t = TextureId(10 + i);
                tracked(p, t);
                for l in 0..5 {
                    p.set_present(t, l, true);
                }
                p.set_resident(t, Some(2));
                p.stamp(&[t], 10 + i);
                t
            })
            .collect()
    }

    #[test]
    #[ignore = "WP-20b: to_grow_among"]
    fn to_grow_among_answers_for_the_candidates_only() {
        let p = ResidencyPolicy::new();
        let all = evicted_ones(&p, 6);
        let cand = [all[1], all[4], all[2]];
        // Most recently used first (4, 2, 1), whatever order they were noted.
        assert_eq!(
            p.to_grow_among(0, 10, &cand),
            vec![(all[4], 0), (all[2], 0), (all[1], 0)]
        );
        // `limit` cuts that list.
        assert_eq!(p.to_grow_among(0, 2, &cand), vec![(all[4], 0), (all[2], 0)]);
        assert!(p.to_grow_among(0, 0, &cand).is_empty());
        assert!(p.to_grow_among(0, 10, &[]).is_empty());
    }

    #[test]
    #[ignore = "WP-20b: to_grow_among"]
    fn to_grow_among_agrees_with_to_grow_on_the_candidates() {
        // The same set of textures, once through the scan and once as the
        // candidate set: the same answer (so the swap loses nothing).
        let p = ResidencyPolicy::new();
        let all = evicted_ones(&p, 8);
        p.set_resident(all[3], Some(0)); // holds all it wants: no grow
        p.set_present(all[5], 1, false); // wants only level 2: already there
        let scan = p.to_grow(12, 100);
        let ids: Vec<_> = all.clone();
        assert_eq!(p.to_grow_among(12, 100, &ids), scan);
    }

    #[test]
    #[ignore = "WP-20b: to_grow_among"]
    fn to_grow_among_leaves_out_what_it_should() {
        let p = ResidencyPolicy::new();
        let all = evicted_ones(&p, 3);
        let unstamped = TextureId(50);
        tracked(&p, unstamped);
        for l in 0..5 {
            p.set_present(unstamped, l, true);
        }
        let unknown = TextureId(99);
        let cand = [all[0], unstamped, unknown, all[1], all[1]];
        // `since` 11: all[0] (stamped 10) is older; the unstamped and the
        // untracked have no use; all[1] twice counts once.
        assert_eq!(p.to_grow_among(11, 10, &cand), vec![(all[1], 0)]);
        // A candidate that already holds what is wanted is left out.
        p.set_resident(all[1], Some(0));
        assert!(p.to_grow_among(11, 10, &cand).is_empty());
    }

    #[test]
    #[ignore = "WP-20b: to_grow_among"]
    fn to_grow_among_costs_the_candidates_not_the_tracked_set() {
        // The "no full scan" check without a clock: how many textures the
        // call examined, with a small and with a large tracked set.
        for tracked_n in [8u32, 20_000] {
            let p = ResidencyPolicy::new();
            let all = evicted_ones(&p, tracked_n);
            let cand = [all[0], all[3], all[7]];
            let before = p.grow_visited();
            let got = p.to_grow_among(0, 100, &cand);
            assert_eq!(got.len(), 3);
            assert_eq!(
                p.grow_visited() - before,
                3,
                "{tracked_n} tracked: examined the candidates only"
            );
            // A repeated id is examined once (the set is deduped first or
            // the repeat is skipped; either way at most 3).
            let before = p.grow_visited();
            p.to_grow_among(0, 100, &[all[0], all[0], all[0]]);
            assert!(p.grow_visited() - before <= 3);
        }
        // `to_grow` (the scan) examines nothing it counts: the counter is
        // the candidate path's alone.
        let p = ResidencyPolicy::new();
        evicted_ones(&p, 5);
        let _ = p.to_grow(0, 10);
        assert_eq!(p.grow_visited(), 0);
    }

    #[test]
    fn clock_is_the_newest_stamp() {
        let p = ResidencyPolicy::new();
        assert_eq!(p.clock(), 0);
        let all = evicted_ones(&p, 3); // stamped 10, 11, 12
        assert_eq!(p.clock(), 12);
        p.stamp(&[all[0]], 5); // a late, older stamp
        assert_eq!(p.clock(), 12);
    }
}
