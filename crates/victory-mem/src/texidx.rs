//! Textures over title memory, by title virtual range, for invalidation
//! (review A4, L29: 125 of ~1,091 sampled textures change in place).
//! Owner: vk-mem (WP-M1b, Haiku body).
//!
//! **Keyed by virtual range, for every class** (review re-2, C-new-1.1):
//! - class A and C writes are logged by virtual range and looked up here
//!   directly;
//! - class B writes are logged by physical page (momentary views), and the
//!   drain looks them up at every virtual page the physical page shows at
//!   (`PageTable::aliases`): a texture's own range stays mapped while the
//!   texture lives, so its alias is always there;
//! - a texture can be watched before its finer levels are mapped (levels on
//!   demand): the watch is the virtual extent, not the pages.
//!
//! Dirty reports are byte ranges of title memory, not subresource masks:
//! the texture layer maps bytes to subresources with its own layout (no
//! 64-subresource limit, arrays and cubes included).
//!
//! Textures may overlap (aliased placed textures); each is reported.
//! Watch and forget run on texture create and destroy (title threads);
//! lookups run on the submitting thread's drain. Internal lock, `&self`.

use std::sync::{Mutex, MutexGuard};

use crate::fxhash::FxHashMap;
use crate::{Range, TextureId};

/// Wave 27: `addr >> REGION_SHIFT` is the bucket key: 64 KiB pages (32×
/// finer than 2 MiB) + inline `(TextureId, Range)` per bucket + FxHashMap.
const REGION_SHIFT: u32 = 16;

#[derive(Default)]
struct Inner {
    extents: FxHashMap<TextureId, Range>,
    /// 64 KiB region → `(texture, extent)` pairs whose extent touches it.
    buckets: FxHashMap<u64, Vec<(TextureId, Range)>>,
}

impl Inner {
    /// The regions an extent touches. Callers skip empty extents.
    #[inline]
    fn regions(extent: Range) -> std::ops::RangeInclusive<u64> {
        (extent.start >> REGION_SHIFT)..=((extent.end - 1) >> REGION_SHIFT)
    }

    fn bucket(&mut self, t: TextureId, extent: Range) {
        if extent.is_empty() {
            return;
        }
        for r in Self::regions(extent) {
            self.buckets.entry(r).or_default().push((t, extent));
        }
    }

    fn unbucket(&mut self, t: TextureId, extent: Range) {
        if extent.is_empty() {
            return;
        }
        for r in Self::regions(extent) {
            if let Some(entries) = self.buckets.get_mut(&r) {
                entries.retain(|&(id, _)| id != t);
                if entries.is_empty() {
                    self.buckets.remove(&r);
                }
            }
        }
    }
}

pub struct TextureIndex {
    inner: Mutex<Inner>,
}

impl TextureIndex {
    pub fn new() -> TextureIndex {
        TextureIndex {
            inner: Mutex::new(Inner::default()),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        // A panic while holding the lock leaves the maps consistent (each
        // edit below is a whole-step update), so recover the guard.
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Texture `t` lies over title memory `extent` (its whole placed size).
    /// Watching a texture already watched replaces its extent.
    pub fn watch(&self, t: TextureId, extent: Range) {
        let mut g = self.lock();
        if let Some(old) = g.extents.remove(&t) {
            g.unbucket(t, old);
        }
        g.extents.insert(t, extent);
        g.bucket(t, extent);
    }

    /// Texture `t` is gone. Forgetting one never watched is a no-op.
    pub fn forget(&self, t: TextureId) {
        let mut g = self.lock();
        if let Some(old) = g.extents.remove(&t) {
            g.unbucket(t, old);
        }
    }

    /// The textures over `range`, each with the part of `range` inside its
    /// extent, ordered by `TextureId`. Cost: the 2 MiB regions `range`
    /// touches plus the textures over them.
    pub fn over(&self, range: Range) -> Vec<(TextureId, Range)> {
        if range.is_empty() {
            return Vec::new();
        }
        let g = self.lock();
        let r0 = range.start >> REGION_SHIFT;
        let r1 = (range.end - 1) >> REGION_SHIFT;
        if r0 == r1 {
            let Some(v) = g.buckets.get(&r0) else {
                return Vec::new();
            };
            let mut out: Vec<(TextureId, Range)> = v
                .iter()
                .filter_map(|&(id, ext)| ext.intersect(&range).map(|part| (id, part)))
                .collect();
            out.sort_unstable_by_key(|(id, _)| *id);
            return out;
        }
        let mut seen: Vec<(TextureId, Range)> = Vec::new();
        for r in r0..=r1 {
            if let Some(v) = g.buckets.get(&r) {
                for &(id, ext) in v {
                    if let Some(part) = ext.intersect(&range) {
                        seen.push((id, part));
                    }
                }
            }
        }
        seen.sort_unstable_by_key(|(id, _)| *id);
        seen.dedup_by_key(|(id, _)| *id);
        seen
    }

    /// Batched [`over`](TextureIndex::over) over `ranges` under **one** lock
    /// of the texture index.
    pub fn over_many(&self, ranges: &[Range]) -> Vec<(TextureId, Range)> {
        if ranges.is_empty() {
            return Vec::new();
        }
        let g = self.lock();
        if g.buckets.is_empty() {
            return Vec::new();
        }
        let mut out: Vec<(TextureId, Range)> = Vec::new();
        let mut multi: Vec<(TextureId, Range)> = Vec::new();
        for &range in ranges {
            if range.is_empty() {
                continue;
            }
            let r0 = range.start >> REGION_SHIFT;
            let r1 = (range.end - 1) >> REGION_SHIFT;
            if r0 == r1 {
                if let Some(v) = g.buckets.get(&r0) {
                    for &(id, ext) in v {
                        if let Some(part) = ext.intersect(&range) {
                            out.push((id, part));
                        }
                    }
                }
                continue;
            }
            multi.clear();
            for r in r0..=r1 {
                if let Some(v) = g.buckets.get(&r) {
                    for &(id, ext) in v {
                        if let Some(part) = ext.intersect(&range) {
                            multi.push((id, part));
                        }
                    }
                }
            }
            if multi.is_empty() {
                continue;
            }
            multi.sort_unstable_by_key(|(id, _)| *id);
            multi.dedup_by_key(|(id, _)| *id);
            out.extend_from_slice(&multi);
        }
        out
    }

    /// Texture `t`'s watched extent (`None`: not watched).
    pub fn extent(&self, t: TextureId) -> Option<Range> {
        self.lock().extents.get(&t).copied()
    }

    /// Textures watched.
    pub fn len(&self) -> usize {
        self.lock().extents.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Default for TextureIndex {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn over_clips_to_each_texture_and_reports_overlaps() {
        let x = TextureIndex::new();
        x.watch(TextureId(2), Range::new(0x1000, 0x3000));
        x.watch(TextureId(1), Range::new(0x2000, 0x4000)); // aliases t2
        x.watch(TextureId(3), Range::new(0x10_0000, 0x1000));
        assert_eq!(
            x.over(Range::new(0x2800, 0x1000)),
            vec![
                (TextureId(1), Range::new(0x2800, 0x1000)),
                (TextureId(2), Range::new(0x2800, 0x1000)),
            ]
        );
        assert_eq!(
            x.over(Range::new(0x3800, 0x1000)),
            vec![
                (TextureId(1), Range::new(0x3800, 0x1000)),
                (TextureId(2), Range::new(0x3800, 0x800)),
            ]
        );
        assert!(x.over(Range::new(0x8000, 0x1000)).is_empty());
    }

    #[test]
    fn forget_and_rewatch() {
        let x = TextureIndex::new();
        x.watch(TextureId(1), Range::new(0x1000, 0x1000));
        x.watch(TextureId(1), Range::new(0x40_0000, 0x1000)); // moved
        assert!(x.over(Range::new(0x1000, 0x1000)).is_empty());
        assert_eq!(x.len(), 1);
        x.forget(TextureId(1));
        x.forget(TextureId(9));
        assert!(x.over(Range::new(0x40_0000, 0x1000)).is_empty());
        assert!(x.is_empty());
    }

    #[test]
    fn a_texture_spanning_many_regions_is_found_from_each() {
        let x = TextureIndex::new();
        let ext = Range::new(0x1F_F000, 0x60_2000); // crosses 4 regions
        x.watch(TextureId(5), ext);
        for at in [0x1F_F000u64, 0x20_0000, 0x50_0000, 0x80_0000] {
            assert_eq!(
                x.over(Range::new(at, 0x100)),
                vec![(TextureId(5), Range::new(at, 0x100))],
                "at {at:#x}"
            );
        }
        assert!(x.over(Range::new(ext.end, 0x100)).is_empty());
    }
}
