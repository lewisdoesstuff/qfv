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

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

use crate::fxhash::FxHashMap;
use crate::{PAGE, Range, TextureId};

/// Wave 27: `addr >> REGION_SHIFT` is the bucket key: 64 KiB pages (32×
/// finer than 2 MiB) + inline `(TextureId, Range)` per bucket + FxHashMap.
const REGION_SHIFT: u32 = 16;

/// The 64 KiB pages [`TextureIndex::full_bits`] answers for: title
/// addresses below 2^37 (the sparse pool's range), 2^21 pages, a 256 KiB
/// bitmap.
const FULL_PAGES: u64 = 1 << (37 - 16);

#[derive(Default)]
struct Inner {
    extents: FxHashMap<TextureId, Range>,
    /// 64 KiB region → `(texture, extent)` pairs whose extent touches it.
    buckets: FxHashMap<u64, Vec<(TextureId, Range)>>,
    /// 64 KiB page → how many extents cover all of it (pages with none are
    /// left out). Mirrored in `TextureIndex::full`.
    cover: FxHashMap<u64, u32>,
}

/// The pages `extent` covers whole, as `[first, end)` page numbers (empty
/// when it covers none), clipped to [`FULL_PAGES`].
fn whole_pages(extent: Range) -> (u64, u64) {
    let first = extent.start.div_ceil(PAGE);
    let end = (extent.end / PAGE).min(FULL_PAGES);
    (first, end.max(first))
}

impl Inner {
    /// The regions an extent touches. Callers skip empty extents.
    #[inline]
    fn regions(extent: Range) -> std::ops::RangeInclusive<u64> {
        (extent.start >> REGION_SHIFT)..=((extent.end - 1) >> REGION_SHIFT)
    }

    /// Adds `t` to the buckets of `extent`'s regions; `made(r)` for each
    /// region whose bucket this makes.
    fn bucket(&mut self, t: TextureId, extent: Range, mut made: impl FnMut(u64)) {
        if extent.is_empty() {
            return;
        }
        for r in Self::regions(extent) {
            let v = self.buckets.entry(r).or_default();
            if v.is_empty() {
                made(r);
            }
            v.push((t, extent));
        }
    }

    /// Takes `t` out of the buckets of `extent`'s regions; `dropped(r)` for
    /// each region whose bucket this empties (and drops).
    fn unbucket(&mut self, t: TextureId, extent: Range, mut dropped: impl FnMut(u64)) {
        if extent.is_empty() {
            return;
        }
        for r in Self::regions(extent) {
            if let Some(entries) = self.buckets.get_mut(&r) {
                entries.retain(|&(id, _)| id != t);
                if entries.is_empty() {
                    self.buckets.remove(&r);
                    dropped(r);
                }
            }
        }
    }
}

pub struct TextureIndex {
    inner: Mutex<Inner>,
    /// One bit per 64 KiB page below 2^37: some watched extent covers all of
    /// it (`Inner::cover` above 0). Written under `inner`'s lock, read
    /// without it ([`full_bits`](TextureIndex::full_bits)).
    full: Box<[AtomicU64]>,
    /// Wave 28B: one bit per 64 KiB region below 2^37: `Inner::buckets` has
    /// an entry for it (some watched extent touches it). Written under
    /// `inner`'s lock with the bucket, read without it
    /// ([`any_at`](TextureIndex::any_at)).
    any: Box<[AtomicU64]>,
}

impl TextureIndex {
    pub fn new() -> TextureIndex {
        TextureIndex {
            inner: Mutex::new(Inner::default()),
            full: (0..FULL_PAGES / 64).map(|_| AtomicU64::new(0)).collect(),
            any: (0..FULL_PAGES / 64).map(|_| AtomicU64::new(0)).collect(),
        }
    }

    /// Wave 28B: whether some watched texture's extent touches the 64 KiB
    /// region of `va` now (lock-free; a bucket that comes or goes meanwhile
    /// may or may not be seen). Addresses at or past 2^37 always answer
    /// `true` (no bit: look them up).
    #[inline]
    pub fn any_at(&self, va: u64) -> bool {
        let region = va >> REGION_SHIFT;
        if region >= FULL_PAGES {
            return true;
        }
        self.any[(region / 64) as usize].load(Ordering::Acquire) >> (region % 64) & 1 != 0
    }

    /// Sets or clears `region`'s [`any_at`](TextureIndex::any_at) bit (under
    /// `inner`'s lock, as its bucket is made or dropped).
    fn mark_any(&self, region: u64, set: bool) {
        if region >= FULL_PAGES {
            return;
        }
        let (word, bit) = (&self.any[(region / 64) as usize], 1u64 << (region % 64));
        if set {
            word.fetch_or(bit, Ordering::Release);
        } else {
            word.fetch_and(!bit, Ordering::Release);
        }
    }

    /// Tests: the `any` bits are the buckets' regions exactly.
    #[cfg(test)]
    pub(crate) fn check_any(&self) {
        let g = self.lock();
        for (w, word) in self.any.iter().enumerate() {
            let mut bits = word.load(Ordering::Relaxed);
            while bits != 0 {
                let b = bits.trailing_zeros() as u64;
                bits &= bits - 1;
                assert!(
                    g.buckets.contains_key(&(w as u64 * 64 + b)),
                    "an any bit without a bucket"
                );
            }
        }
        for &r in g.buckets.keys() {
            if r < FULL_PAGES {
                assert!(
                    self.any[(r / 64) as usize].load(Ordering::Relaxed) >> (r % 64) & 1 != 0,
                    "a bucket without its any bit"
                );
            }
        }
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        // A panic while holding the lock leaves the maps consistent (each
        // edit below is a whole-step update), so recover the guard.
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Counts `extent`'s whole pages in or out of `g.cover`, and sets or
    /// clears their bits in `full` as a count leaves or reaches 0.
    fn cover(&self, g: &mut Inner, extent: Range, add: bool) {
        let (first, end) = whole_pages(extent);
        for p in first..end {
            let bit = 1u64 << (p % 64);
            let word = &self.full[(p / 64) as usize];
            if add {
                let n = g.cover.entry(p).or_default();
                *n += 1;
                if *n == 1 {
                    word.fetch_or(bit, Ordering::Release);
                }
            } else if let Some(n) = g.cover.get_mut(&p) {
                *n -= 1;
                if *n == 0 {
                    g.cover.remove(&p);
                    word.fetch_and(!bit, Ordering::Release);
                }
            }
        }
    }

    /// Pages `first_page..first_page + 64` (64 KiB page numbers, `va >> 16`)
    /// as bits, bit `k` for page `first_page + k`: set when some watched
    /// extent covers all of the page. Pages at or past 2^37 read 0. Lock-free.
    pub fn full_bits(&self, first_page: u64) -> u64 {
        let word = |w: u64| {
            self.full
                .get(usize::try_from(w).unwrap_or(usize::MAX))
                .map_or(0, |a| a.load(Ordering::Acquire))
        };
        let (w, s) = (first_page / 64, first_page % 64);
        if s == 0 {
            word(w)
        } else {
            word(w) >> s | word(w + 1) << (64 - s)
        }
    }

    /// Texture `t` lies over title memory `extent` (its whole placed size).
    /// Watching a texture already watched replaces its extent.
    pub fn watch(&self, t: TextureId, extent: Range) {
        let mut g = self.lock();
        if let Some(old) = g.extents.remove(&t) {
            g.unbucket(t, old, |r| self.mark_any(r, false));
            self.cover(&mut g, old, false);
        }
        g.extents.insert(t, extent);
        g.bucket(t, extent, |r| self.mark_any(r, true));
        self.cover(&mut g, extent, true);
    }

    /// Texture `t` is gone. Forgetting one never watched is a no-op.
    pub fn forget(&self, t: TextureId) {
        let mut g = self.lock();
        if let Some(old) = g.extents.remove(&t) {
            g.unbucket(t, old, |r| self.mark_any(r, false));
            self.cover(&mut g, old, false);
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

    /// Wave 23B ([`crate::w23b`]): [`over_many`](Self::over_many), the same
    /// answer in the same order, with the last 64 KiB region's bucket kept
    /// between ranges (the drain's ranges are sorted and mostly a region
    /// apiece, so neighbours share one: one map probe instead of one each).
    pub fn over_many_sorted(&self, ranges: &[Range]) -> Vec<(TextureId, Range)> {
        if ranges.is_empty() {
            return Vec::new();
        }
        let g = self.lock();
        if g.buckets.is_empty() {
            return Vec::new();
        }
        let mut out: Vec<(TextureId, Range)> = Vec::new();
        let mut multi: Vec<(TextureId, Range)> = Vec::new();
        let mut last: Option<(u64, Option<&Vec<(TextureId, Range)>>)> = None;
        for &range in ranges {
            if range.is_empty() {
                continue;
            }
            let r0 = range.start >> REGION_SHIFT;
            let r1 = (range.end - 1) >> REGION_SHIFT;
            if r0 == r1 {
                let bucket = match last {
                    Some((k, b)) if k == r0 => b,
                    _ => {
                        let b = g.buckets.get(&r0);
                        last = Some((r0, b));
                        b
                    }
                };
                if let Some(v) = bucket {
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

    /// vk-cut-sparse-dup: a page's bit is set while some extent covers all
    /// of it; partly covered pages stay clear; overlapping extents count.
    #[test]
    fn full_bits_mark_pages_wholly_under_textures() {
        let x = TextureIndex::new();
        let p = |n: u64| n * PAGE;
        // Texture 1: from the middle of page 64 to the end of page 67:
        // pages 65..=67 whole.
        x.watch(TextureId(1), Range::new(p(64) + 0x100, p(4) - 0x100));
        assert_eq!(x.full_bits(64), 0b1110);
        // Unaligned reads see the same bits.
        assert_eq!(x.full_bits(63), 0b1110 << 1);
        assert_eq!(x.full_bits(66), 0b11);
        // Texture 2 over pages 66..=69 whole: the overlap counts twice.
        x.watch(TextureId(2), Range::new(p(66), p(4)));
        assert_eq!(x.full_bits(64), 0b11_1110);
        x.forget(TextureId(1));
        assert_eq!(x.full_bits(64), 0b11_1100);
        // A re-watch to a smaller extent drops the old pages.
        x.watch(TextureId(2), Range::new(p(69), p(1)));
        assert_eq!(x.full_bits(64), 0b10_0000);
        x.forget(TextureId(2));
        assert_eq!(x.full_bits(64), 0);
        // Past 2^37: nothing, and no panic.
        x.watch(TextureId(3), Range::new(1 << 37, p(2)));
        assert_eq!(x.full_bits(FULL_PAGES), 0);
        assert_eq!(x.full_bits(FULL_PAGES - 1), 0);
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
