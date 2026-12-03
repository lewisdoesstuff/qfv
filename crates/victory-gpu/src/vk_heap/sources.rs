//! WP-M20a: the memory a texture's source bytes live in, by class, and the
//! set of texture source ranges the CPU-write harvest reads the write watch
//! over (spec: the lead's brief, run 1120; design in
//! `victory-notes/vk/mem-M20a-class-a-harvest.md`).
//!
//! # Why
//!
//! Under vk a texture is uploaded again only when the engine marks it. The CPU
//! writes the engine learns of are DirectStorage, the copy-back, and what
//! `Heap::harvest_writes` reads from the write watch. Run 1120's intro movie
//! (Bink 2) stayed green: the planes the title writes with the CPU lay in its
//! own `XMemVirtualAlloc` reservations (class A, `MEM_WRITE_WATCH` since xmem
//! reserves them so), and nothing read those bits.
//!
//! # What
//!
//! - [`SourceClass`]: where a texture's source address lies when the texture is
//!   made (the counters' key, and which of them are write-watched).
//! - [`SourceRanges`]: for the two watched classes (a title's class A
//!   reservation, the heap's `Other` region), the source range of each live
//!   texture, merged at 4 KiB granularity, never across a reservation (two
//!   reservations that touch may differ in being watched, and one
//!   `GetWriteWatch` call must lie inside one). The harvest asks the kernel
//!   about those runs only, not about whole reservations: a 64 MB region that
//!   holds no texture costs nothing.
//! - A reservation the OS refuses to watch (`GetWriteWatch` fails: xmem
//!   watches only the reservations it places itself, and a title reservation at
//!   a fixed address is not) is remembered by `(base, len)`: its ranges are
//!   dropped and new ones over it are not kept. (A reservation freed and made
//!   again at the same place and size, then watched, stays unread until the
//!   process ends: noted, not handled.)

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard};

/// The write watch's granularity, and ours.
pub(crate) const GRAIN: u64 = 4096;

/// Where a texture's source bytes are, by the memory's owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SourceClass {
    /// A reservation the title made through xmem, class A: committed,
    /// ordinary host memory. Write-watched when xmem placed it (no address
    /// asked for).
    TitleReservation,
    /// The title heap's `Other` region (`vk_heap`): write-watched.
    HeapOther,
    /// The title heap's `Buffer` region: not write-watched.
    HeapBuffer,
    /// A class B placeholder (the pool): the guards see the CPU's writes.
    ClassB,
    /// A class C arena (card memory mapped at the title's address).
    ClassC,
    /// A source address no recorded reservation and no heap region covers
    /// (the Rust heap, or memory the glue was never told of).
    Unhomed,
    /// The texture has no source (a render target, depth, a layout we cannot
    /// detile): nothing to upload.
    NoSource,
}

impl SourceClass {
    pub(crate) const COUNT: usize = 7;
    pub(crate) const ALL: [SourceClass; SourceClass::COUNT] = [
        SourceClass::TitleReservation,
        SourceClass::HeapOther,
        SourceClass::HeapBuffer,
        SourceClass::ClassB,
        SourceClass::ClassC,
        SourceClass::Unhomed,
        SourceClass::NoSource,
    ];

    /// Index into the counters' per-class arrays (the order of [`ALL`]).
    pub(crate) fn index(self) -> usize {
        self as usize
    }

    /// A short name for the logs.
    pub(crate) fn name(self) -> &'static str {
        match self {
            SourceClass::TitleReservation => "class A title reservation",
            SourceClass::HeapOther => "vk heap Other",
            SourceClass::HeapBuffer => "vk heap Buffer",
            SourceClass::ClassB => "class B",
            SourceClass::ClassC => "class C",
            SourceClass::Unhomed => "unhomed",
            SourceClass::NoSource => "no source",
        }
    }

    /// The slot of the classes whose CPU writes the harvest reads.
    pub(crate) fn watched(self) -> Option<usize> {
        match self {
            SourceClass::TitleReservation => Some(0),
            SourceClass::HeapOther => Some(1),
            _ => None,
        }
    }
}

/// The classes the harvest reads, in slot order.
pub(crate) const WATCHED: [SourceClass; 2] =
    [SourceClass::TitleReservation, SourceClass::HeapOther];

/// One run to ask the write watch about: merged source ranges inside one
/// reservation `[res, res + res_len)`. `start` and `end` are 4 KiB aligned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Run {
    pub res: u64,
    pub res_len: u64,
    pub start: u64,
    pub end: u64,
}

#[derive(Clone, Copy)]
struct Entry {
    slot: usize,
    res: u64,
    start: u64,
}

#[derive(Default)]
struct Inner {
    /// Texture id -> where its range is filed.
    by_id: HashMap<u64, Entry>,
    /// Per slot: `(reservation, start, id)` -> `(end, reservation length)`.
    ordered: [BTreeMap<(u64, u64, u64), (u64, u64)>; 2],
    /// Per slot: the merged runs, `None` when a change made them stale.
    merged: [Option<Arc<Vec<Run>>>; 2],
    /// Reservations the OS refused to watch, by `(base, len)`.
    unwatched: HashSet<(u64, u64)>,
}

/// The texture source ranges of the two watched classes.
#[derive(Default)]
pub(crate) struct SourceRanges {
    inner: Mutex<Inner>,
}

impl SourceRanges {
    pub(crate) fn new() -> SourceRanges {
        SourceRanges::default()
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Files the source of texture `id`: `[at, at + bytes)` rounded out to
    /// 4 KiB and clipped to its reservation `[res, res + res_len)`. Replaces
    /// the id's earlier range. `false`: not kept (a class the harvest doesn't
    /// read, a reservation known not to be watched, or nothing left after the
    /// clip).
    pub(crate) fn add(
        &self,
        id: u64,
        class: SourceClass,
        (res, res_len): (u64, u64),
        at: u64,
        bytes: u64,
    ) -> bool {
        let Some(slot) = class.watched() else {
            return false;
        };
        let start = at.max(res) & !(GRAIN - 1);
        let end = at
            .saturating_add(bytes.max(1))
            .next_multiple_of(GRAIN)
            .min(res.saturating_add(res_len));
        let mut g = self.lock();
        g.take(id);
        if start >= end || g.unwatched.contains(&(res, res_len)) {
            return false;
        }
        g.ordered[slot].insert((res, start, id), (end, res_len));
        g.merged[slot] = None;
        g.by_id.insert(id, Entry { slot, res, start });
        true
    }

    /// Forgets the range of texture `id` (Release). Whether it had one.
    pub(crate) fn remove(&self, id: u64) -> bool {
        self.lock().take(id)
    }

    /// The merged runs of `class` (shared: no copy per harvest while nothing
    /// changed). Empty for a class the harvest doesn't read.
    pub(crate) fn runs(&self, class: SourceClass) -> Arc<Vec<Run>> {
        let Some(slot) = class.watched() else {
            return Arc::new(Vec::new());
        };
        let mut g = self.lock();
        if let Some(m) = &g.merged[slot] {
            return m.clone();
        }
        let mut out: Vec<Run> = Vec::new();
        for (&(res, start, _), &(end, res_len)) in &g.ordered[slot] {
            match out.last_mut() {
                Some(r) if r.res == res && start <= r.end => r.end = r.end.max(end),
                _ => out.push(Run {
                    res,
                    res_len,
                    start,
                    end,
                }),
            }
        }
        let out = Arc::new(out);
        g.merged[slot] = Some(out.clone());
        out
    }

    /// The OS refused to watch the reservation `[res, res + res_len)`: its
    /// ranges go (in every slot), and none is kept over it again. How many
    /// textures' ranges were dropped.
    pub(crate) fn refuse(&self, res: u64, res_len: u64) -> usize {
        let mut g = self.lock();
        g.unwatched.insert((res, res_len));
        let mut dropped = 0;
        for slot in 0..2 {
            let keys: Vec<(u64, u64, u64)> = g.ordered[slot]
                .range((res, 0, 0)..=(res, u64::MAX, u64::MAX))
                .map(|(&k, _)| k)
                .collect();
            for k in keys {
                g.ordered[slot].remove(&k);
                g.by_id.remove(&k.2);
                g.merged[slot] = None;
                dropped += 1;
            }
        }
        dropped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const R: (u64, u64) = (0x10_0000, 0x10_0000);

    /// Ranges are rounded out to 4 KiB and clipped to their reservation; a
    /// class the harvest does not read keeps nothing.
    #[test]
    fn a_range_is_rounded_out_to_4k_and_clipped_to_its_reservation() {
        let s = SourceRanges::new();
        assert!(s.add(1, SourceClass::TitleReservation, R, R.0 + 0x10, 0x20));
        assert!(s.add(
            2,
            SourceClass::TitleReservation,
            R,
            R.0 + R.1 - 0x800,
            0x4000
        ));
        let runs = s.runs(SourceClass::TitleReservation);
        assert_eq!(
            runs.iter().map(|r| (r.start, r.end)).collect::<Vec<_>>(),
            vec![(R.0, R.0 + 0x1000), (R.0 + R.1 - 0x1000, R.0 + R.1)]
        );
        for c in [
            SourceClass::HeapBuffer,
            SourceClass::ClassB,
            SourceClass::ClassC,
            SourceClass::Unhomed,
            SourceClass::NoSource,
        ] {
            assert!(!s.add(9, c, R, R.0, 0x1000), "{c:?}");
            assert!(s.runs(c).is_empty());
        }
        // The two watched classes are kept apart.
        assert!(s.add(3, SourceClass::HeapOther, R, R.0, 0x1000));
        assert_eq!(s.runs(SourceClass::HeapOther).len(), 1);
        assert_eq!(s.runs(SourceClass::TitleReservation).len(), 2);
    }

    /// Adding an id again moves its range; removing is idempotent; the merged
    /// runs are shared until something changes.
    #[test]
    fn an_id_has_one_range_and_the_runs_are_rebuilt_only_after_a_change() {
        let s = SourceRanges::new();
        s.add(1, SourceClass::HeapOther, R, R.0, 0x1000);
        let a = s.runs(SourceClass::HeapOther);
        assert!(Arc::ptr_eq(&a, &s.runs(SourceClass::HeapOther)));
        s.add(1, SourceClass::HeapOther, R, R.0 + 0x8000, 0x1000);
        let b = s.runs(SourceClass::HeapOther);
        assert_eq!(b.len(), 1);
        assert_eq!(b[0].start, R.0 + 0x8000);
        assert!(s.remove(1));
        assert!(!s.remove(1));
        assert!(s.runs(SourceClass::HeapOther).is_empty());
    }
}

impl Inner {
    /// Removes the range filed for `id`; whether there was one.
    fn take(&mut self, id: u64) -> bool {
        let Some(e) = self.by_id.remove(&id) else {
            return false;
        };
        self.ordered[e.slot].remove(&(e.res, e.start, id));
        self.merged[e.slot] = None;
        true
    }
}
