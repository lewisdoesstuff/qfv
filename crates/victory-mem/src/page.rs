//! The physical page table (class B): which physical section page shows at
//! each 64 KiB virtual page, its aliases, its card backing, which virtual
//! pages are bound to which backing, and when each backed page was last
//! named. Owner: vk-mem (WP-M1 interface, Haiku body).
//!
//! **Naming-by-bound** (Mythos, `stage3-section-views-2026-11-30.md`
//! ~l.303): a page gets card backing when it is first *named* to the card.
//! Naming sets a bit (no lock, no lookup). The submission backs and fills
//! the pages named for the first time, before the lists that named them run.
//! A page never named is CPU memory: no backing, no push. (The pool is
//! 6.3 GB mapped; the card can't hold it all and never reads most of it.)
//!
//! Two kinds of name (stage3 ~l.331, run 785 notes):
//! - **per-use names** ([`PageTable::name`]): root, vertex, index, copy and
//!   indirect addresses. They come again with every submission that uses
//!   them, so a page not named for a while is cold.
//! - **pins** ([`PageTable::pin`]/[`PageTable::unpin`]): a heap descriptor
//!   names its range once, at its create call, and is then used for minutes
//!   without the CPU seeing it. A pinned virtual page is never cold, and a
//!   physical page mapped later at a pinned address (`CopyPageMappings`) is
//!   named by the map itself.
//!
//! **Concurrency** (review re-2, C-new-1.2). Every method takes `&self`; the
//! backend holds a plain `PageTable`, never a `Mutex<PageTable>`.
//! - **Lock-free, any thread:** [`phys_at`](PageTable::phys_at),
//!   [`resolve`](PageTable::resolve), [`for_each_run`](PageTable::for_each_run),
//!   [`name`](PageTable::name), [`pin`](PageTable::pin),
//!   [`unpin`](PageTable::unpin), [`pinned`](PageTable::pinned). They read
//!   and write only the flat atomic arrays below (no lock, no allocation
//!   except `resolve`'s result, no hashing).
//! - **Cold path, internal mutex:** `map`/`unmap` (xmem, ~560 a second) and
//!   everything about backing, aliases, binds and stamps.
//! - **Submission sequence:** `take_newly_named`, `set_backing`,
//!   `take_binds`, `cold`, `clear_backing` and `drop_section` are called by
//!   one thread at a time, in submission order (the backend's submit path).
//!   They are memory-safe from any thread (internal mutex), but the bind
//!   order they produce is the submission order they are called in.
//!
//! **Flat arrays** (allocated zeroed, so untouched parts cost no memory):
//! for a window of `n = len / PAGE` virtual pages (the sparse pool's
//! 112 GiB from 2^34: 1,835,008 pages):
//! - `map`: `n × AtomicU64`, 14 MiB; 0 = unmapped, else
//!   `(section + 1) << 32 | page` (so `SectionId(u32::MAX)` is refused);
//! - `named`: `n` bits (224 KiB) set by `name`/`pin`, plus a summary word per
//!   64 words, so `take_newly_named` scans only words that have a bit set;
//! - `pins`: `n × AtomicU32`, 7 MiB.
//!
//! **Binds.** There is one path for sparse binds: every change of what a
//! virtual page should be bound to is queued here, in call order, and the
//! backend drains them with [`PageTable::take_binds`] at submission (L25:
//! binds follow the page table in submission order). `map` never binds by
//! itself (review re-2 C-new-1.4: no `Option<Backing>` return). The
//! invariant: a virtual page is bound to the zero page, to the backing of
//! the physical page mapped there, or (after an unmap) to the backing of
//! the physical page last mapped there while that backing lives. So a
//! backing that goes ([`clear_backing`](PageTable::clear_backing),
//! [`drop_section`](PageTable::drop_section)) first queues a zero bind at
//! every virtual page still bound to it, and its memory may be reused only
//! after those binds.

use crate::{PAGE, PhysPage, PhysRange, Range, SectionId};

/// The card backing of a physical page (backend-defined: block + page).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Backing {
    pub block: u32,
    pub page: u32,
}

/// One sparse bind for the backend to make, in [`PageTable::take_binds`]
/// order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bind {
    /// The 64 KiB virtual page (title address).
    pub va: u64,
    /// What to bind there; `None` = the pool's zero page (never "unbound":
    /// pages stay bound, condition 1).
    pub to: Option<Backing>,
}

/// What the submission must do for pages named since the last take.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct NewlyNamed {
    /// Physical pages that need backing, in address order of their first
    /// named alias, each once: allocate, zero or fill from current bytes,
    /// then [`PageTable::set_backing`] (which queues the binds at every
    /// alias).
    pub back: Vec<PhysPage>,
    /// Named virtual pages with no physical page mapped (counted, R11; the
    /// card reads the zero page there).
    pub unmapped: u32,
    /// Named pages that were already backed (their stamp was refreshed).
    pub stamped: u32,
}

/// Exact counters (for the frame log).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PageCounters {
    /// Virtual pages with a physical page mapped.
    pub mapped: u64,
    /// Physical pages with card backing.
    pub backed: u64,
    /// Virtual pages with a pin count above 0.
    pub pinned: u64,
    /// Names (per-use or pin) that fell outside the window, all time (class A
    /// and C ranges are expected here; they need no backing).
    pub outside: u64,
}

/// Class B's page table. See the module doc for which methods are
/// lock-free.
pub struct PageTable {
    // (implementation: WP-M1)
    // - window: Range
    // - map: Box<[AtomicU64]>, named: Box<[AtomicU64]>, summary: Box<[AtomicU64]>,
    //   pins: Box<[AtomicU32]>, outside: AtomicU64
    // - inner: Mutex<Inner> { aliases by PhysPage, backing + last-named frame
    //   by PhysPage, which backing each virtual page is bound to (and the
    //   reverse, for clear_backing), per-section index for drop_section,
    //   the bind queue }
}

impl PageTable {
    /// A table for the virtual `window` (both ends 64 KiB aligned; the
    /// sparse pool's title range). Panics on an unaligned or empty window.
    pub fn new(window: Range) -> PageTable {
        todo!("WP-M1")
    }

    /// The virtual window this table covers.
    pub fn window(&self) -> Range {
        todo!("WP-M1")
    }

    // ---- xmem (any thread, cold path) ------------------------------------

    /// xmem mapped physical page `phys` at the 64 KiB virtual page `va`
    /// (replacing what showed there, as `CopyPageMappings` does). Returns
    /// the physical page that showed there before.
    ///
    /// Queues a bind at `va` if `phys` is backed (to its backing), or if
    /// `va` is bound to another backing (to the zero page). If `va` is
    /// pinned, sets its named bit, so the next take backs `phys`.
    pub fn map(&self, va: u64, phys: PhysPage) -> Option<PhysPage> {
        todo!("WP-M1")
    }

    /// xmem unmapped the virtual page `va`; returns what showed there.
    /// Queues no bind (the binding stays until the backing goes or `va` is
    /// mapped again; nothing names an unmapped page).
    pub fn unmap(&self, va: u64) -> Option<PhysPage> {
        todo!("WP-M1")
    }

    // ---- lock-free, any thread -------------------------------------------

    /// The physical page at `va`, if mapped (record-time resolution).
    pub fn phys_at(&self, va: u64) -> Option<PhysPage> {
        todo!("WP-M1")
    }

    /// Calls `f` for each 64 KiB piece of `range` inside the window, in
    /// address order: `(va of the piece, Some(run))` where a physical page
    /// is mapped, `(va, None)` where none is. Parts of `range` outside the
    /// window are skipped. No allocation (the write log's record path).
    pub fn for_each_run(&self, range: Range, f: impl FnMut(u64, Option<PhysRange>)) {
        todo!("WP-M1")
    }

    /// `range` as physical runs (one per mapped page touched; unmapped
    /// pieces left out). Allocates: for tests and cold paths.
    pub fn resolve(&self, range: Range) -> Vec<PhysRange> {
        todo!("WP-M1")
    }

    /// The card names `range` for one use (any thread; sets bits only).
    /// Parts outside the window are counted in `outside` and ignored.
    pub fn name(&self, range: Range) {
        todo!("WP-M1")
    }

    /// A heap descriptor names `range` for as long as it lives: counts +1 on
    /// every virtual page it touches and names them.
    pub fn pin(&self, range: Range) {
        todo!("WP-M1")
    }

    /// The descriptor that pinned `range` is overwritten or gone. An unpin
    /// below 0 is a caller bug: debug builds panic, release saturates at 0.
    pub fn unpin(&self, range: Range) {
        todo!("WP-M1")
    }

    /// Whether the virtual page holding `va` is pinned.
    pub fn pinned(&self, va: u64) -> bool {
        todo!("WP-M1")
    }

    // ---- submission sequence ---------------------------------------------

    /// Takes the virtual pages named since the last take, resolves each to
    /// its physical page now, and returns the physical pages that need
    /// backing. Backed pages named again get `frame` as their last-named
    /// stamp (the frame clock for [`cold`](PageTable::cold)).
    ///
    /// Contract with the backend: a submission's pages are guaranteed
    /// backed only if their names were set after the previous take. So the
    /// submit path names each list's `Recorded::named` itself, right before
    /// this call; record-time names are only an early hint. (A list executed
    /// twice, or recorded before an earlier submission's take, is then still
    /// covered.)
    ///
    /// Cost: proportional to the summary words plus the named words, not to
    /// the window.
    pub fn take_newly_named(&self, frame: u32) -> NewlyNamed {
        todo!("WP-M1")
    }

    /// Records the backing made for `phys` (stamped with the frame of the
    /// take that asked for it) and queues a bind at every virtual page
    /// `phys` shows at.
    pub fn set_backing(&self, phys: PhysPage, b: Backing) {
        todo!("WP-M1")
    }

    /// Takes the queued binds, in the order they were queued.
    pub fn take_binds(&self) -> Vec<Bind> {
        todo!("WP-M1")
    }

    pub fn backing(&self, phys: PhysPage) -> Option<Backing> {
        todo!("WP-M1")
    }

    /// Every virtual page `phys` shows at now, ascending.
    pub fn aliases(&self, phys: PhysPage) -> Vec<u64> {
        todo!("WP-M1")
    }

    /// Up to `limit` backed physical pages last named before
    /// `now - frames` (wrapping arithmetic on the frame clock), oldest stamp
    /// first, never one with a pinned alias. The budget reclaims their
    /// backing (after `OwnershipTable::split_reclaim`: card-owned pages are
    /// copied back first).
    pub fn cold(&self, now: u32, frames: u32, limit: usize) -> Vec<PhysPage> {
        todo!("WP-M1")
    }

    /// Forgets the backing of `pages` (budget reclaim). Skips pages that
    /// have a pinned alias or are named since the last take (they will be
    /// needed). For every backing it forgets, queues a zero bind at each
    /// virtual page still bound to it. Returns the backings forgotten: the
    /// backend frees them after those binds and after the last submission
    /// that could read them. The pages become CPU memory until named again.
    pub fn clear_backing(&self, pages: &[PhysPage]) -> Vec<(PhysPage, Backing)> {
        todo!("WP-M1")
    }

    /// xmem freed section `s`: unmaps its pages everywhere, forgets them,
    /// queues zero binds as `clear_backing` does, and returns its backed
    /// pages for the backend to free (as `clear_backing`). The caller also
    /// calls `OwnershipTable::drop_section`.
    pub fn drop_section(&self, s: SectionId) -> Vec<(PhysPage, Backing)> {
        todo!("WP-M1")
    }

    pub fn counters(&self) -> PageCounters {
        todo!("WP-M1")
    }
}

/// The virtual page holding `addr`.
pub const fn page_of(addr: u64) -> u64 {
    addr & !(PAGE - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: Range = Range::new(1 << 34, 1 << 30);
    const A: u64 = 1 << 34;

    fn p(s: u32, page: u32) -> PhysPage {
        PhysPage {
            section: SectionId(s),
            page,
        }
    }
    fn b(page: u32) -> Backing {
        Backing { block: 0, page }
    }

    #[test]
    #[ignore = "WP-M1: not built yet"]
    fn aliases_share_one_backing_and_binds_come_only_from_the_queue() {
        let t = PageTable::new(W);
        assert_eq!(t.map(A, p(1, 7)), None);
        assert!(t.take_binds().is_empty()); // unbacked: nothing to bind
        t.set_backing(p(1, 7), b(3));
        assert_eq!(
            t.take_binds(),
            vec![Bind {
                va: A,
                to: Some(b(3))
            }]
        );
        assert_eq!(t.map(A + 0x100_0000, p(1, 7)), None);
        assert_eq!(
            t.take_binds(),
            vec![Bind {
                va: A + 0x100_0000,
                to: Some(b(3))
            }]
        );
        assert_eq!(t.aliases(p(1, 7)), vec![A, A + 0x100_0000]);
    }

    #[test]
    #[ignore = "WP-M1: not built yet"]
    fn a_momentary_map_resolves_at_record_time() {
        let t = PageTable::new(W);
        t.map(A + 0x10_0000, p(2, 1));
        let r = t.resolve(Range::new(A + 0x10_0100, 0x40));
        assert_eq!(t.unmap(A + 0x10_0000), Some(p(2, 1)));
        assert_eq!(
            r,
            vec![PhysRange {
                page: p(2, 1),
                offset: 0x100,
                len: 0x40
            }]
        );
        assert_eq!(t.phys_at(A + 0x10_0000), None);
    }

    #[test]
    #[ignore = "WP-M1: not built yet"]
    fn for_each_run_splits_at_pages_and_reports_holes() {
        let t = PageTable::new(W);
        t.map(A, p(1, 0));
        t.map(A + 2 * PAGE, p(1, 9));
        let mut got = Vec::new();
        t.for_each_run(Range::new(A + PAGE - 0x10, PAGE + 0x20), |va, r| {
            got.push((va, r))
        });
        assert_eq!(
            got,
            vec![
                (
                    A,
                    Some(PhysRange {
                        page: p(1, 0),
                        offset: (PAGE - 0x10) as u32,
                        len: 0x10
                    })
                ),
                (A + PAGE, None),
                (
                    A + 2 * PAGE,
                    Some(PhysRange {
                        page: p(1, 9),
                        offset: 0,
                        len: 0x10
                    })
                ),
            ]
        );
        // Outside the window: skipped.
        let mut n = 0;
        t.for_each_run(Range::new(0x1000, 0x1000), |_, _| n += 1);
        assert_eq!(n, 0);
    }

    #[test]
    #[ignore = "WP-M1: not built yet"]
    fn only_named_pages_ask_for_backing_once() {
        let t = PageTable::new(W);
        t.map(A, p(1, 0));
        t.map(A + PAGE, p(1, 1));
        t.map(A + 2 * PAGE, p(1, 1)); // an alias of the same page
        t.name(Range::new(A + PAGE, 0x100));
        t.name(Range::new(A + 2 * PAGE, 0x100));
        t.name(Range::new(A + 5 * PAGE, 0x100)); // nothing mapped there
        t.name(Range::new(0x1000, 0x100)); // outside the window (class A)
        let n = t.take_newly_named(1);
        assert_eq!(n.back, vec![p(1, 1)]);
        assert_eq!(n.unmapped, 1);
        assert_eq!(t.counters().outside, 1);
        assert_eq!(t.take_newly_named(2), NewlyNamed::default());
    }

    #[test]
    #[ignore = "WP-M1: not built yet"]
    fn cold_skips_pinned_and_recently_named_pages() {
        let t = PageTable::new(W);
        for i in 0..3u32 {
            t.map(A + u64::from(i) * PAGE, p(1, i));
            t.name(Range::new(A + u64::from(i) * PAGE, 4));
        }
        let n = t.take_newly_named(10);
        for (i, ph) in n.back.iter().enumerate() {
            t.set_backing(*ph, b(i as u32));
        }
        t.pin(Range::new(A + PAGE, 4)); // page 1: pinned
        t.name(Range::new(A + 2 * PAGE, 4)); // page 2: named again at 20
        t.take_newly_named(20);
        assert_eq!(t.cold(30, 15, 10), vec![p(1, 0)]);
        assert_eq!(t.cold(40, 15, 10), vec![p(1, 0), p(1, 2)]);
        t.unpin(Range::new(A + PAGE, 4));
        assert_eq!(t.cold(40, 15, 1), vec![p(1, 0)]); // limit, oldest first
    }

    #[test]
    #[ignore = "WP-M1: not built yet"]
    fn clear_backing_zero_binds_every_bound_alias_and_renaming_backs_again() {
        let t = PageTable::new(W);
        t.map(A, p(1, 0));
        t.map(A + PAGE, p(1, 0));
        t.name(Range::new(A, 4));
        assert_eq!(t.take_newly_named(1).back, vec![p(1, 0)]);
        t.set_backing(p(1, 0), b(5));
        t.take_binds();
        t.unmap(A + PAGE); // still bound to b(5) until the backing goes
        assert_eq!(t.clear_backing(&[p(1, 0)]), vec![(p(1, 0), b(5))]);
        let mut z = t.take_binds();
        z.sort_by_key(|x| x.va);
        assert_eq!(
            z,
            vec![
                Bind { va: A, to: None },
                Bind {
                    va: A + PAGE,
                    to: None
                }
            ]
        );
        assert_eq!(t.backing(p(1, 0)), None);
        t.name(Range::new(A, 4));
        assert_eq!(t.take_newly_named(2).back, vec![p(1, 0)]);
    }

    #[test]
    #[ignore = "WP-M1: not built yet"]
    fn clear_backing_skips_pinned_and_freshly_named_pages() {
        let t = PageTable::new(W);
        t.map(A, p(1, 0));
        t.map(A + PAGE, p(1, 1));
        t.name(Range::new(A, 2 * PAGE));
        for ph in t.take_newly_named(1).back {
            t.set_backing(ph, b(ph.page));
        }
        t.pin(Range::new(A, 4));
        t.name(Range::new(A + PAGE, 4)); // named since the last take
        assert!(t.clear_backing(&[p(1, 0), p(1, 1)]).is_empty());
    }

    #[test]
    #[ignore = "WP-M1: not built yet"]
    fn a_page_mapped_at_a_pinned_address_is_named_by_the_map() {
        let t = PageTable::new(W);
        t.pin(Range::new(A, PAGE));
        t.take_newly_named(1); // nothing mapped yet: counted unmapped
        t.map(A, p(3, 4)); // CopyPageMappings under a live descriptor
        assert_eq!(t.take_newly_named(2).back, vec![p(3, 4)]);
    }

    #[test]
    #[ignore = "WP-M1: not built yet"]
    fn a_remap_over_a_bound_page_binds_the_new_page_or_zero() {
        let t = PageTable::new(W);
        t.map(A, p(1, 0));
        t.name(Range::new(A, 4));
        t.take_newly_named(1);
        t.set_backing(p(1, 0), b(1));
        t.take_binds();
        assert_eq!(t.map(A, p(1, 1)), Some(p(1, 0))); // unbacked newcomer
        assert_eq!(t.take_binds(), vec![Bind { va: A, to: None }]);
        t.map(A + PAGE, p(1, 0));
        t.take_binds();
        assert_eq!(t.map(A, p(1, 0)), Some(p(1, 1))); // backed again
        assert_eq!(
            t.take_binds(),
            vec![Bind {
                va: A,
                to: Some(b(1))
            }]
        );
    }

    #[test]
    #[ignore = "WP-M1: not built yet"]
    fn drop_section_forgets_every_page_and_returns_backing() {
        let t = PageTable::new(W);
        t.map(A, p(7, 0));
        t.map(A + PAGE, p(7, 1));
        t.map(A + 2 * PAGE, p(8, 0));
        t.name(Range::new(A, 3 * PAGE));
        for ph in t.take_newly_named(1).back {
            t.set_backing(ph, b(ph.section.0 * 10 + ph.page));
        }
        t.take_binds();
        let mut gone = t.drop_section(SectionId(7));
        gone.sort_by_key(|x| x.0);
        assert_eq!(gone, vec![(p(7, 0), b(70)), (p(7, 1), b(71))]);
        assert_eq!(t.phys_at(A), None);
        assert_eq!(t.phys_at(A + 2 * PAGE), Some(p(8, 0)));
        assert_eq!(t.take_binds().len(), 2);
        assert_eq!(t.counters().backed, 1);
    }

    #[test]
    #[ignore = "WP-M1: not built yet"]
    fn names_from_many_threads_during_maps_are_all_taken() {
        use std::sync::Arc;
        let t = Arc::new(PageTable::new(W));
        for i in 0..4096u64 {
            t.map(A + i * PAGE, p(1, i as u32));
        }
        let hs: Vec<_> = (0..8u64)
            .map(|k| {
                let t = t.clone();
                std::thread::spawn(move || {
                    for i in (k..4096).step_by(8) {
                        t.name(Range::new(A + i * PAGE + 8, 8));
                    }
                })
            })
            .collect();
        hs.into_iter().for_each(|h| h.join().unwrap());
        assert_eq!(t.take_newly_named(1).back.len(), 4096);
    }

    /// 100k random operations against a naive model (WP-M1's own test).
    #[test]
    #[ignore = "WP-M1: not built yet"]
    fn random_ops_match_a_naive_model() {
        use std::collections::{BTreeMap, BTreeSet};
        let t = PageTable::new(W);
        let mut map: BTreeMap<u64, PhysPage> = BTreeMap::new();
        let mut backed: BTreeMap<PhysPage, Backing> = BTreeMap::new();
        let mut named: BTreeSet<u64> = BTreeSet::new();
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = |m: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % m
        };
        for step in 0..100_000u32 {
            let va = A + rnd(256) * PAGE;
            let ph = p(1 + rnd(4) as u32, rnd(64) as u32);
            match rnd(6) {
                0 | 1 => {
                    assert_eq!(t.map(va, ph), map.insert(va, ph));
                }
                2 => {
                    assert_eq!(t.unmap(va), map.remove(&va));
                }
                3 => {
                    t.name(Range::new(va, 1));
                    named.insert(va);
                }
                4 => {
                    let n = t.take_newly_named(step);
                    let want: BTreeSet<PhysPage> = named
                        .iter()
                        .filter_map(|v| map.get(v))
                        .filter(|q| !backed.contains_key(q))
                        .copied()
                        .collect();
                    let got: BTreeSet<PhysPage> = n.back.iter().copied().collect();
                    assert_eq!(got, want, "step {step}");
                    assert_eq!(n.back.len(), want.len(), "duplicates at step {step}");
                    for q in n.back {
                        let bk = b(step);
                        t.set_backing(q, bk);
                        backed.insert(q, bk);
                    }
                    named.clear();
                }
                _ => {
                    assert_eq!(t.phys_at(va), map.get(&va).copied());
                    assert_eq!(t.backing(ph), backed.get(&ph).copied());
                }
            }
            t.take_binds();
        }
        assert_eq!(t.counters().mapped, map.len() as u64);
    }
}
