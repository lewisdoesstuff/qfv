//! The presence feed (WP-M17; design `vk/wp-m17-residency-live-2026-12-02.md`
//! §1): which textures had pages of their title range mapped or unmapped.
//!
//! The title streams its own textures: it writes pool pages and maps them
//! into its tiled textures with `CopyPageMappings`. A level of a class B
//! texture is *present* when every 64 KiB page of its source range, all
//! layers, is mapped in the page table. xmem's `mapped` and `unmapped` hooks
//! call [`Engine::presence_changed`](crate::Engine::presence_changed); this
//! queues the textures over the range, deduped (a burst of maps over one
//! texture is one entry), and the backend's residency step drains it with
//! [`Engine::take_presence_changed`](crate::Engine::take_presence_changed) and
//! recomputes presence for those textures only, through
//! [`Engine::levels_present`](crate::Engine::levels_present).
//!
//! The queue is **off** until the backend turns it on (residency off: nothing
//! drains it, so nothing may fill it). It is a leaf lock: the hooks call it
//! under xmem's `PHYSICAL` lock and take nothing after it.

use std::collections::BTreeSet;

use crate::TextureId;
use crate::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use crate::sync::{Mutex, PoisonError};

pub struct PresenceFeed {
    on: AtomicBool,
    queued: Mutex<BTreeSet<TextureId>>,
    /// `presence_changed` calls that queued at least one texture, all-time.
    calls: AtomicU64,
}

impl PresenceFeed {
    pub fn new() -> PresenceFeed {
        PresenceFeed {
            on: AtomicBool::new(false),
            queued: Mutex::new(BTreeSet::new()),
            calls: AtomicU64::new(0),
        }
    }

    /// Turns the queue on or off. Off drops what was queued.
    pub fn set_on(&self, on: bool) {
        self.on.store(on, Ordering::Release);
        if !on {
            self.queued
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clear();
        }
    }

    pub fn is_on(&self) -> bool {
        self.on.load(Ordering::Acquire)
    }

    /// Queues `ids` (a no-op while off).
    pub(crate) fn push(&self, ids: impl IntoIterator<Item = TextureId>) {
        if !self.is_on() {
            return;
        }
        let mut q = self.queued.lock().unwrap_or_else(PoisonError::into_inner);
        let mut any = false;
        for id in ids {
            any = true;
            q.insert(id);
        }
        drop(q);
        if any {
            self.calls.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The textures queued since the last take, in id order.
    pub fn take(&self) -> Vec<TextureId> {
        std::mem::take(&mut *self.queued.lock().unwrap_or_else(PoisonError::into_inner))
            .into_iter()
            .collect()
    }

    /// Textures waiting.
    pub fn len(&self) -> usize {
        self.queued
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Calls that queued something, all-time.
    pub fn calls(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }
}

impl Default for PresenceFeed {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ArenaId, Class, Engine, Home, Kind, PAGE, PhysPage, Range, SectionId};

    const POOL: Range = Range::new(1 << 34, 1 << 30);
    const A: u64 = 1 << 34;

    fn engine() -> Engine {
        let e = Engine::new(POOL);
        e.edit_ranges(|t| {
            t.insert(
                POOL,
                Home {
                    class: Class::Section,
                    kind: Kind::CardOnly,
                    arena: ArenaId(1),
                    offset: 0,
                },
            )
            .unwrap()
        });
        e
    }

    fn pg(page: u32) -> PhysPage {
        PhysPage {
            section: SectionId(1),
            page,
        }
    }

    /// Four levels of one layer: level 0 = 4 pages, level 1 = 2 pages, level
    /// 2 = 1 page, level 3 = a quarter page that shares page 7 with level 4
    /// (the tail: levels 3 and 4 share their bytes).
    fn subs(base: u64) -> Vec<(u64, u64)> {
        let _ = base;
        vec![
            (0, 4 * PAGE),
            (4 * PAGE, 2 * PAGE),
            (6 * PAGE, PAGE),
            (7 * PAGE, PAGE / 4),
            (7 * PAGE + PAGE / 4, PAGE / 4),
        ]
    }

    fn map(e: &Engine, first_page: u64, n: u64) {
        for k in 0..n {
            e.map(A + (first_page + k) * PAGE, pg((first_page + k) as u32));
        }
    }

    #[test]
    fn a_level_is_present_when_every_page_of_it_is_mapped() {
        let e = engine();
        let s = subs(A);
        // Nothing mapped.
        assert_eq!(e.levels_present(A, &s, 5), vec![false; 5]);
        // The tail page and level 2's page.
        map(&e, 6, 2);
        assert_eq!(
            e.levels_present(A, &s, 5),
            vec![false, false, true, true, true]
        );
        // Half of level 1 (page 4 of 4..6): partial is not present.
        map(&e, 4, 1);
        assert_eq!(
            e.levels_present(A, &s, 5),
            vec![false, false, true, true, true]
        );
        map(&e, 5, 1);
        assert_eq!(
            e.levels_present(A, &s, 5),
            vec![false, true, true, true, true]
        );
        // Level 0 with a hole at page 2.
        map(&e, 0, 2);
        map(&e, 3, 1);
        assert_eq!(
            e.levels_present(A, &s, 5),
            vec![false, true, true, true, true]
        );
        map(&e, 2, 1);
        assert_eq!(e.levels_present(A, &s, 5), vec![true; 5]);
        // An unmap takes it back.
        e.unmap(A + 5 * PAGE);
        assert_eq!(
            e.levels_present(A, &s, 5),
            vec![true, false, true, true, true]
        );
    }

    #[test]
    fn a_level_needs_the_pages_of_every_layer() {
        let e = engine();
        // Two layers of two levels (`layer * mips + mip`): layer 0 at pages
        // 0 (level 0) and 1 (level 1); layer 1 at pages 2 and 3.
        let s = vec![(0, PAGE), (PAGE, PAGE), (2 * PAGE, PAGE), (3 * PAGE, PAGE)];
        map(&e, 0, 2); // layer 0 only
        assert_eq!(e.levels_present(A, &s, 2), vec![false, false]);
        map(&e, 3, 1); // layer 1's level 1
        assert_eq!(e.levels_present(A, &s, 2), vec![false, true]);
        map(&e, 2, 1);
        assert_eq!(e.levels_present(A, &s, 2), vec![true, true]);
    }

    #[test]
    fn class_a_and_c_and_no_home_are_always_present() {
        let e = Engine::new(Range::new(0, 1 << 37));
        let (a, c) = (0x1000_0000u64, 0x1800_0000u64);
        e.edit_ranges(|t| {
            for (at, class, kind) in [
                (a, Class::InPlace, Kind::PcCached),
                (c, Class::CardArena, Kind::CardMapped),
            ] {
                t.insert(
                    Range::new(at, 64 * PAGE),
                    Home {
                        class,
                        kind,
                        arena: ArenaId(2),
                        offset: 0,
                    },
                )
                .unwrap();
            }
        });
        let s = subs(0);
        for at in [a, c, 0x3000_0000] {
            assert_eq!(e.levels_present(at, &s, 5), vec![true; 5], "{at:#x}");
        }
    }

    #[test]
    fn an_empty_subresource_and_no_levels_are_harmless() {
        let e = engine();
        assert!(e.levels_present(A, &[], 0).is_empty());
        assert_eq!(e.levels_present(A, &[], 3), vec![true; 3]);
        assert_eq!(e.levels_present(A, &[(0, 0)], 1), vec![true]);
    }

    #[test]
    fn the_feed_queues_the_textures_over_a_range_once_and_only_while_on() {
        let e = engine();
        e.textures.watch(TextureId(1), Range::new(A, 8 * PAGE));
        e.textures
            .watch(TextureId(2), Range::new(A + 4 * PAGE, 4 * PAGE));
        e.textures
            .watch(TextureId(3), Range::new(A + 64 * PAGE, PAGE));
        // Off: nothing is kept.
        e.presence_changed(Range::new(A, PAGE));
        assert!(e.take_presence_changed().is_empty());
        e.presence.set_on(true);
        // A burst of maps over the same texture is one entry; ids in order.
        for k in 0..500u64 {
            e.presence_changed(Range::new(A + (k % 4) * PAGE, PAGE));
        }
        e.presence_changed(Range::new(A + 5 * PAGE, PAGE)); // T1 and T2
        e.presence_changed(Range::new(A, 0)); // empty
        e.presence_changed(Range::new(A + 200 * PAGE, PAGE)); // nobody
        assert_eq!(e.take_presence_changed(), vec![TextureId(1), TextureId(2)]);
        assert!(e.take_presence_changed().is_empty(), "taken once");
        // Turning it off drops what is queued.
        e.presence_changed(Range::new(A + 64 * PAGE, PAGE));
        e.presence.set_on(false);
        assert!(e.take_presence_changed().is_empty());
    }
}
