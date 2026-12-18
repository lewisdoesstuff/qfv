//! BLAS build recipes and the evicted BLASes built again when named.
//!
//! Ported in shape from upstream `sandbar/main` `crates/victory-gpu/src/hwrt.rs`
//! (`BlasLru`, PR #3706 dyshay, 121d0dc8c "hwrt: BLAS memory budget, least
//! recently named out, fence-safe"; GPL-3.0): every BLAS built from a title
//! request keeps that request as its recipe (a full build: no update, no
//! refit source, no postbuild sizes); an idle BLAS evicted past the memory
//! cap keeps its key in the remap table with host address 0 (the instance is
//! masked, and the remap pass still stamps bit 63 of the slot when an
//! instance names it); a stamp harvested on an evicted key queues it, and the
//! next structure op builds it again from its recipe. The title freeing the
//! structure's memory forgets the recipe and the key.
//!
//! **Why (12-17 playtest, 2.5 h):** `6f9893bb5`'s 192 MB pressure cap evicted
//! 32,726 BLASes with nothing to build them from; 1.44M visible instances
//! were masked for good (RT shadows, GI and reflections lost them).
//!
//! Platform-neutral bookkeeping only (the manager holds it under a mutex);
//! the CPU tests below pin its rules.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{OwnedBuild, TITLE_PERFORM_UPDATE};

/// Counters since the start: `[evicted with a recipe, named after eviction,
/// rebuilt after eviction, forgotten while evicted (title freed),
/// evicted without a recipe (kept live instead)]`.
pub(crate) static EVICT_STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
pub(crate) const E_EVICTED: usize = 0;
pub(crate) const E_NAMED: usize = 1;
pub(crate) const E_REBUILT: usize = 2;
pub(crate) const E_FORGOTTEN: usize = 3;
pub(crate) const E_NO_RECIPE: usize = 4;

/// `VICTORY_VK_RT_EVICT_REBUILD` (default on; `=0`: an evicted BLAS is gone
/// for good, as `6f9893bb5`): evicted BLASes keep their recipe and key, and
/// are built again when an instance names them.
pub(crate) fn rebuild_on() -> bool {
    crate::toggled!("VICTORY_VK_RT_EVICT_REBUILD", on)
}

/// The recipe a BLAS request leaves: what it is built again from after an
/// eviction. `None` for a TLAS or a request with no geometry.
pub(crate) fn recipe_of(b: &OwnedBuild) -> Option<Arc<OwnedBuild>> {
    if b.is_tlas || b.dest_va == 0 || b.geometries.is_empty() {
        return None;
    }
    let mut r = b.clone();
    r.flags &= !TITLE_PERFORM_UPDATE;
    r.source_va = 0;
    // Never told again: the title read its sizes at its own build.
    r.postbuild = Vec::new();
    Some(Arc::new(r))
}

/// The recipe of `src` given to a copy at `dest`.
pub(crate) fn recipe_moved(src: &OwnedBuild, dest: u64) -> Arc<OwnedBuild> {
    let mut r = src.clone();
    r.dest_va = dest;
    Arc::new(r)
}

/// The evicted BLASes and those queued or being built again.
#[derive(Default)]
pub(crate) struct Evicted {
    /// Evicted, not named since: key -> recipe.
    evicted: BTreeMap<u64, Arc<OwnedBuild>>,
    /// Evicted keys an instance named since (in `evicted` still).
    wanted: Vec<u64>,
    wanted_set: HashSet<u64>,
    /// Taken to be built again, not yet back in the map.
    rebuilding: BTreeMap<u64, Arc<OwnedBuild>>,
}

impl Evicted {
    /// `key` (built from `recipe`) was evicted.
    pub(crate) fn evict(&mut self, key: u64, recipe: Arc<OwnedBuild>) {
        self.rebuilding.remove(&key);
        self.evicted.insert(key, recipe);
        EVICT_STATS[E_EVICTED].fetch_add(1, Ordering::Relaxed);
    }

    /// Whether `key` is evicted (or being built again): masked in the
    /// remap table.
    pub(crate) fn is_masked(&self, key: u64) -> bool {
        self.evicted.contains_key(&key) || self.rebuilding.contains_key(&key)
    }

    /// The keys the remap table keeps with host address 0.
    pub(crate) fn masked_keys(&self) -> impl Iterator<Item = u64> + '_ {
        self.evicted.keys().chain(self.rebuilding.keys()).copied()
    }

    /// Evicted keys held.
    pub(crate) fn len(&self) -> usize {
        self.evicted.len() + self.rebuilding.len()
    }

    /// An instance named `key` (its remap slot came back stamped): queued
    /// to be built again if it is evicted and not queued yet. Whether it
    /// was queued now.
    pub(crate) fn named(&mut self, key: u64) -> bool {
        if !self.evicted.contains_key(&key) || !self.wanted_set.insert(key) {
            return false;
        }
        self.wanted.push(key);
        EVICT_STATS[E_NAMED].fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Whether any key is queued to be built again.
    pub(crate) fn any_wanted(&self) -> bool {
        !self.wanted.is_empty()
    }

    /// Up to `most` queued keys' recipes, oldest named first; they stay
    /// masked until [`Self::rebuilt`].
    pub(crate) fn take_wanted(&mut self, most: usize) -> Vec<Arc<OwnedBuild>> {
        let n = self.wanted.len().min(most);
        let mut out = Vec::with_capacity(n);
        for key in self.wanted.drain(..n) {
            self.wanted_set.remove(&key);
            if let Some(r) = self.evicted.remove(&key) {
                self.rebuilding.insert(key, r.clone());
                out.push(r);
            }
        }
        out
    }

    /// A build taken by [`Self::take_wanted`] is done (`ok`: it went into
    /// the map). Whether `key` is still wanted: `false` if the title freed
    /// it meanwhile (the caller takes the new structure out again).
    pub(crate) fn rebuilt(&mut self, key: u64, ok: bool) -> bool {
        let Some(r) = self.rebuilding.remove(&key) else {
            return false;
        };
        if ok {
            EVICT_STATS[E_REBUILT].fetch_add(1, Ordering::Relaxed);
        } else {
            // Not built (its inputs did not resolve): stays evicted and is
            // queued again when named again.
            self.evicted.insert(key, r);
        }
        true
    }

    /// The title built `key` itself: no longer evicted.
    pub(crate) fn built_by_title(&mut self, key: u64) {
        if self.evicted.remove(&key).is_some() && self.wanted_set.remove(&key) {
            self.wanted.retain(|&k| k != key);
        }
        self.rebuilding.remove(&key);
    }

    /// The title freed `[start, end)`: every evicted key inside is
    /// forgotten. The keys forgotten.
    pub(crate) fn forget_range(&mut self, start: u64, end: u64) -> Vec<u64> {
        let mut gone: Vec<u64> = self.evicted.range(start..end).map(|(&k, _)| k).collect();
        gone.extend(self.rebuilding.range(start..end).map(|(&k, _)| k));
        self.forget(&gone);
        gone
    }

    /// Forgets `keys` (the title freed them).
    pub(crate) fn forget(&mut self, keys: &[u64]) {
        let mut n = 0u64;
        for k in keys {
            n += u64::from(self.evicted.remove(k).is_some());
            n += u64::from(self.rebuilding.remove(k).is_some());
            if self.wanted_set.remove(k) {
                self.wanted.retain(|w| w != k);
            }
        }
        if n > 0 {
            EVICT_STATS[E_FORGOTTEN].fetch_add(n, Ordering::Relaxed);
        }
    }

    /// The evicted keys a BLAS built at `va` over the arena range `[va, va
    /// + span)` proves freed (Wave H16b `stale_overlaps`, with each
    /// recipe's own span).
    pub(crate) fn stale_overlaps(&self, va: u64, span: u64) -> Vec<u64> {
        let known = |r: &Arc<OwnedBuild>| (!r.is_rehydrate && r.span > 0).then_some(r.span);
        let mut out = super::stale_overlaps(&self.evicted, va, span, known);
        out.extend(super::stale_overlaps(&self.rebuilding, va, span, known));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vkrt::{OwnedGeometry, TITLE_ALLOW_UPDATE};

    fn blas(va: u64, span: u64) -> OwnedBuild {
        OwnedBuild {
            dest_va: va,
            source_va: va,
            is_tlas: false,
            is_rehydrate: false,
            flags: TITLE_ALLOW_UPDATE | TITLE_PERFORM_UPDATE,
            num_descs: 1,
            instance_descs_va: 0,
            geometries: vec![OwnedGeometry::Triangles {
                flags: 1,
                transform3x4: 0,
                index_format: 0,
                vertex_format: 2,
                index_count: 0,
                vertex_count: 3,
                index_buffer: 0,
                vertex_buffer: 0x1_0000,
                vertex_stride: 12,
            }],
            postbuild: vec![(0x2000, 0)],
            span,
        }
    }

    #[test]
    fn vk_rt_recipe_is_a_full_build_without_postbuild() {
        let r = recipe_of(&blas(0x10_0000, 0)).unwrap();
        assert_eq!(r.flags & TITLE_PERFORM_UPDATE, 0);
        assert_ne!(r.flags & TITLE_ALLOW_UPDATE, 0);
        assert_eq!(r.source_va, 0);
        assert!(r.postbuild.is_empty());
        let mut t = blas(0x20_0000, 0);
        t.is_tlas = true;
        assert!(recipe_of(&t).is_none());
        let moved = recipe_moved(&r, 0x30_0000);
        assert_eq!(moved.dest_va, 0x30_0000);
    }

    #[test]
    fn vk_rt_evicted_key_named_is_wanted_once_and_rebuilt() {
        let mut ev = Evicted::default();
        let key = 0x10_0000;
        ev.evict(key, recipe_of(&blas(key, 0)).unwrap());
        assert!(ev.is_masked(key));
        assert_eq!(ev.masked_keys().collect::<Vec<_>>(), vec![key]);
        // A key never evicted is not wanted.
        assert!(!ev.named(0x99_0000));
        assert!(ev.named(key));
        // Named again before it is taken: queued once.
        assert!(!ev.named(key));
        let got = ev.take_wanted(16);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].dest_va, key);
        // Still masked while it is being built.
        assert!(ev.is_masked(key));
        assert!(!ev.any_wanted());
        assert!(ev.rebuilt(key, true));
        assert!(!ev.is_masked(key));
        assert_eq!(ev.len(), 0);
    }

    #[test]
    fn vk_rt_failed_rebuild_stays_evicted() {
        let mut ev = Evicted::default();
        let key = 0x10_0000;
        ev.evict(key, recipe_of(&blas(key, 0)).unwrap());
        assert!(ev.named(key));
        assert_eq!(ev.take_wanted(1).len(), 1);
        assert!(ev.rebuilt(key, false));
        assert!(ev.is_masked(key));
        assert!(ev.named(key));
    }

    #[test]
    fn vk_rt_freed_evicted_key_is_forgotten() {
        let mut ev = Evicted::default();
        let (a, b, c) = (0x10_0000, 0x10_1000, 0x20_0000);
        for k in [a, b, c] {
            ev.evict(k, recipe_of(&blas(k, 0)).unwrap());
        }
        assert!(ev.named(b));
        let gone = ev.forget_range(0x10_0000, 0x11_0000);
        assert_eq!(gone, vec![a, b]);
        assert!(!ev.is_masked(a) && !ev.is_masked(b));
        assert!(ev.is_masked(c));
        // The forgotten key's queue entry went with it.
        assert!(ev.take_wanted(16).is_empty());
        assert!(!ev.named(a));
    }

    #[test]
    fn vk_rt_freed_while_rebuilding_is_not_kept() {
        let mut ev = Evicted::default();
        let key = 0x10_0000;
        ev.evict(key, recipe_of(&blas(key, 0)).unwrap());
        assert!(ev.named(key));
        assert_eq!(ev.take_wanted(4).len(), 1);
        ev.forget(&[key]);
        // The caller takes the new structure out again.
        assert!(!ev.rebuilt(key, true));
        assert!(!ev.is_masked(key));
    }

    #[test]
    fn vk_rt_title_build_ends_the_eviction() {
        let mut ev = Evicted::default();
        let key = 0x10_0000;
        ev.evict(key, recipe_of(&blas(key, 0)).unwrap());
        assert!(ev.named(key));
        ev.built_by_title(key);
        assert!(!ev.is_masked(key));
        assert!(ev.take_wanted(4).is_empty());
    }

    #[test]
    fn vk_rt_evicted_range_overlap_is_stale() {
        let mut ev = Evicted::default();
        // An evicted BLAS over [0x10_0000, 0x10_4000).
        ev.evict(0x10_0000, recipe_of(&blas(0x10_0000, 0x4000)).unwrap());
        // A new live range meeting it proves it freed.
        assert_eq!(ev.stale_overlaps(0x10_2000, 0x1000), vec![0x10_0000]);
        // One after it does not.
        assert!(ev.stale_overlaps(0x10_4000, 0x1000).is_empty());
    }
}
