//! T3.2 (`vk/STRUCTURAL-REWRITES-PLAN-2026-12-08.md` §6): what the card
//! reads of title memory outside class B, seen at `begin_submission`.
//!
//! - **Phase 0 meter** ([`NamedMeter`], off until the backend turns it on):
//!   bytes of class A (in place) memory the released lists name, by 16 MiB
//!   bucket. A name is a range the card may read through the host import
//!   over PCIe; the buckets named most every frame are the candidates for
//!   Phase B (VRAM mirrors) and C (BAR homes). Each range is clamped to its
//!   home (a root view to a buffer's end names "everything after").
//! - **Class C texture refresh** ([`ClassCRefresh`], off until the backend
//!   sets a cap): class C memory (a BAR arena at the title's address) cannot
//!   be guarded (`VirtualProtect` is refused there, error 87) and is too slow
//!   to read or hash on the CPU, so a texture sourced there never learns that
//!   its bytes changed. With the refresh on, every submission that names a
//!   registered class C texture marks the named part of it dirty, up to a
//!   byte cap a submission (a fair rotation decides who waits), and the
//!   upload reads the arena on the card.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::fxhash::FxHashMap;
use crate::{Range, TextureId};

/// The meter's bucket: 16 MiB.
pub const BUCKET_SHIFT: u32 = 24;

/// Class A bytes named, by bucket, since the last take.
#[derive(Default)]
pub struct NamedMeter {
    on: AtomicBool,
    buckets: Mutex<FxHashMap<u64, u64>>,
    /// Frames seen since the last take (first, last).
    frames: Mutex<Option<(u32, u32)>>,
}

impl NamedMeter {
    pub fn set_on(&self, on: bool) {
        self.on.store(on, Ordering::Relaxed);
    }

    pub fn is_on(&self) -> bool {
        self.on.load(Ordering::Relaxed)
    }

    /// Adds `ranges` (class A, already clamped to their homes) named in a
    /// submission of `frame`.
    pub fn note(&self, frame: u32, ranges: &[Range]) {
        {
            let mut f = self.frames.lock().unwrap_or_else(|e| e.into_inner());
            *f = Some(match *f {
                Some((first, last)) => (first.min(frame), last.max(frame)),
                None => (frame, frame),
            });
        }
        if ranges.is_empty() {
            return;
        }
        let mut b = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
        for r in ranges {
            add_by_bucket(&mut b, *r);
        }
    }

    /// The buckets `(start address, bytes)` and the frames they cover, reset.
    pub fn take(&self) -> (Vec<(u64, u64)>, u64) {
        let b = std::mem::take(&mut *self.buckets.lock().unwrap_or_else(|e| e.into_inner()));
        let frames = self
            .frames
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .map_or(0, |(first, last)| u64::from(last - first) + 1);
        (
            b.into_iter().map(|(k, v)| (k << BUCKET_SHIFT, v)).collect(),
            frames,
        )
    }
}

/// Adds `r`'s bytes to the buckets it spans.
fn add_by_bucket(b: &mut FxHashMap<u64, u64>, r: Range) {
    let mut at = r.start;
    while at < r.end {
        let key = at >> BUCKET_SHIFT;
        let next = ((key + 1) << BUCKET_SHIFT).min(r.end);
        *b.entry(key).or_default() += next - at;
        at = next;
    }
}

/// Counters of the class C refresh and of texture-guard refusals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClassCCounters {
    /// Textures registered for the refresh now.
    pub registered: u64,
    /// Marks made and their bytes, all time.
    pub marks: u64,
    pub bytes: u64,
    /// Marks left for a later submission by the cap, all time.
    pub capped: u64,
    /// `guard_texture_source` refusals by the source's class, all time:
    /// [class A, class C, no home]. (Class B is guarded.)
    pub refused: [u64; 3],
}

/// The class C textures and the refresh's state.
#[derive(Default)]
pub struct ClassCRefresh {
    /// Bytes a submission may mark; 0 = off.
    cap: AtomicU64,
    inner: Mutex<Inner>,
    marks: AtomicU64,
    bytes: AtomicU64,
    capped: AtomicU64,
    refused: [AtomicU64; 3],
}

#[derive(Default)]
struct Inner {
    /// Registered textures and their source extents.
    textures: FxHashMap<TextureId, Range>,
    /// The rotation: the texture id the next capped pass starts after.
    cursor: u32,
}

impl ClassCRefresh {
    pub fn set_cap(&self, bytes: u64) {
        self.cap.store(bytes, Ordering::Relaxed);
    }

    pub fn is_on(&self) -> bool {
        self.cap.load(Ordering::Relaxed) != 0
    }

    /// Counts a refused texture guard: `class` is the source's home class.
    pub fn refused(&self, class: Option<crate::Class>) {
        let i = match class {
            Some(crate::Class::InPlace) => 0,
            Some(crate::Class::CardArena) => 1,
            Some(crate::Class::Section) => return,
            None => 2,
        };
        self.refused[i].fetch_add(1, Ordering::Relaxed);
    }

    /// Registers texture `id` over `extent` (replacing an earlier one).
    pub fn register(&self, id: TextureId, extent: Range) {
        if extent.is_empty() {
            return;
        }
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .textures
            .insert(id, extent);
    }

    pub fn forget(&self, id: TextureId) {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .textures
            .remove(&id);
    }

    /// Whether any texture is registered (a cheap test before collecting).
    pub fn any(&self) -> bool {
        self.is_on()
            && !self
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .textures
                .is_empty()
    }

    /// The marks for a submission that names the class C ranges `named`:
    /// each registered texture whose extent a name overlaps, over the union
    /// of the overlaps' hull, within the cap. Textures are visited in id
    /// order starting after the rotation's cursor, so a texture the cap
    /// left out comes first next time.
    pub fn select(&self, named: &[Range]) -> Vec<(TextureId, Range)> {
        let cap = self.cap.load(Ordering::Relaxed);
        if cap == 0 || named.is_empty() {
            return Vec::new();
        }
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.textures.is_empty() {
            return Vec::new();
        }
        let mut hits: Vec<(TextureId, Range)> = Vec::new();
        for (&id, &ext) in &inner.textures {
            let mut hull: Option<Range> = None;
            for n in named {
                let s = n.start.max(ext.start);
                let e = n.end.min(ext.end);
                if s < e {
                    hull = Some(match hull {
                        Some(h) => Range {
                            start: h.start.min(s),
                            end: h.end.max(e),
                        },
                        None => Range { start: s, end: e },
                    });
                }
            }
            if let Some(h) = hull {
                hits.push((id, h));
            }
        }
        if hits.is_empty() {
            return hits;
        }
        // The rotation: ids after the cursor first, then the rest.
        let cursor = inner.cursor;
        hits.sort_by_key(|(id, _)| (id.0 <= cursor, id.0));
        let mut out = Vec::with_capacity(hits.len());
        let mut used = 0u64;
        let mut last = None;
        for (id, r) in hits {
            let len = r.end - r.start;
            // One texture over the cap alone still goes (else it would never).
            if used + len > cap && !out.is_empty() {
                self.capped.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            used += len;
            last = Some(id.0);
            out.push((id, r));
        }
        if let Some(l) = last {
            inner.cursor = l;
        }
        drop(inner);
        self.marks.fetch_add(out.len() as u64, Ordering::Relaxed);
        self.bytes.fetch_add(used, Ordering::Relaxed);
        out
    }

    pub fn counters(&self) -> ClassCCounters {
        ClassCCounters {
            registered: self
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .textures
                .len() as u64,
            marks: self.marks.load(Ordering::Relaxed),
            bytes: self.bytes.load(Ordering::Relaxed),
            capped: self.capped.load(Ordering::Relaxed),
            refused: std::array::from_fn(|i| self.refused[i].load(Ordering::Relaxed)),
        }
    }
}

/// Both parts, one field of the engine.
#[derive(Default)]
pub struct GpuRead {
    pub meter: NamedMeter,
    pub class_c: ClassCRefresh,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(start: u64, end: u64) -> Range {
        Range { start, end }
    }

    #[test]
    fn named_meter_buckets_split_at_16_mib_and_count_frames() {
        let m = NamedMeter::default();
        m.note(10, &[r(0x0f0_0000, 0x110_0000)]);
        m.note(12, &[r(0x200_0000, 0x200_1000)]);
        let (mut b, frames) = m.take();
        b.sort_unstable();
        assert_eq!(frames, 3);
        assert_eq!(
            b,
            vec![
                (0, 0x10_0000),
                (0x100_0000, 0x10_0000),
                (0x200_0000, 0x1000)
            ]
        );
        assert_eq!(m.take(), (Vec::new(), 0), "reset by the take");
    }

    #[test]
    fn class_c_refresh_is_off_without_a_cap() {
        let c = ClassCRefresh::default();
        c.register(TextureId(1), r(0x1000, 0x2000));
        assert!(!c.any());
        assert!(c.select(&[r(0x1000, 0x2000)]).is_empty());
    }

    #[test]
    fn class_c_refresh_marks_the_named_part_of_named_textures() {
        let c = ClassCRefresh::default();
        c.set_cap(1 << 20);
        c.register(TextureId(1), r(0x1000, 0x5000));
        c.register(TextureId(2), r(0x8000, 0x9000));
        let got = c.select(&[r(0x0, 0x2000), r(0x4000, 0x4800), r(0x20000, 0x30000)]);
        assert_eq!(got, vec![(TextureId(1), r(0x1000, 0x4800))]);
        let k = c.counters();
        assert_eq!(
            (k.registered, k.marks, k.bytes, k.capped),
            (2, 1, 0x3800, 0)
        );
        c.forget(TextureId(1));
        assert!(c.select(&[r(0x0, 0x2000)]).is_empty());
    }

    #[test]
    fn class_c_refresh_cap_rotates_so_every_texture_gets_a_turn() {
        let c = ClassCRefresh::default();
        // Room for two 4 KiB textures a submission.
        c.set_cap(0x2000);
        for i in 1..=5u32 {
            let at = u64::from(i) << 16;
            c.register(TextureId(i), r(at, at + 0x1000));
        }
        let all = [r(0, 1 << 20)];
        let ids = |v: Vec<(TextureId, Range)>| v.into_iter().map(|(t, _)| t.0).collect::<Vec<_>>();
        assert_eq!(ids(c.select(&all)), vec![1, 2]);
        assert_eq!(ids(c.select(&all)), vec![3, 4]);
        assert_eq!(ids(c.select(&all)), vec![5, 1]);
        assert_eq!(c.counters().capped, 9);
    }

    #[test]
    fn class_c_refresh_lets_one_texture_over_the_cap_through() {
        let c = ClassCRefresh::default();
        c.set_cap(0x100);
        c.register(TextureId(7), r(0, 0x10000));
        assert_eq!(c.select(&[r(0, 0x10000)]).len(), 1);
    }

    #[test]
    fn refusals_are_counted_by_class() {
        let c = ClassCRefresh::default();
        c.refused(Some(crate::Class::InPlace));
        c.refused(Some(crate::Class::CardArena));
        c.refused(Some(crate::Class::CardArena));
        c.refused(None);
        c.refused(Some(crate::Class::Section));
        assert_eq!(c.counters().refused, [1, 2, 1]);
    }
}
