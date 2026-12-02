//! Page ownership between the title's CPU and the card (review A3, re-2
//! C-new-2; design: `stage3-section-views-2026-11-30.md` ~l.425-435,
//! "ownership by page with a fetch before the CPU's first touch"). Owner:
//! vk-mem + Sonnet (WP-M3).
//!
//! A backed class B page is one of:
//! - **CPU-owned** (the default; pages never seen are CPU-owned): its bytes
//!   in title memory are current; the card's backing is refreshed from
//!   logged writes before the card reads.
//! - **GPU-owned** since an epoch: the card wrote it (a UAV, copy or render
//!   destination); title memory is stale until a copy-back after the epoch.
//!   A claim covers the whole 64 KiB page even when the card wrote part of
//!   it: the backing is the whole current page (filled when backed, kept
//!   current by pushes), so a whole-page copy-back is right.
//! - **Mixed**: GPU-owned, and exact CPU writes were pushed into it since
//!   the claim (they go *before* the card's next claim in the same
//!   submission, run 942; never widened to the page, run 498).
//! - **Fetching**: a CPU reader asked for it; the copy-back is in flight.
//!   Other readers wait for it ([`OwnershipTable::wait_fetched`]); they
//!   never skip the wait and read stale bytes (re-2 C-new-2.1).
//!
//! **Invariants.**
//! 1. Push before claim: at a submission, `plan_push` runs on the drained
//!    writes before `note_gpu_write` claims that submission's card writes.
//! 2. Push before copy-back (mixed pages, re-2 C-new-2.2): a copy-back of a
//!    page first pushes the page's logged, undrained CPU writes
//!    ([`CopyBackPlan::push_first`], from `WriteLog::pending_on`) in the
//!    same card work, ahead of the card → staging copy. So the whole-page
//!    copy can't overwrite CPU bytes that were never pushed.
//! 3. While a page is Fetching, no CPU writer touches its title bytes: the
//!    title's own stores are held by the fetch-before-touch guard; our
//!    writers (HLE, DirectStorage completion) acquire first. A write that
//!    breaks this is counted (`writes_while_fetching`), not hidden.
//! 4. Reclaim never drops a card-owned page's backing without its copy-back
//!    ([`OwnershipTable::split_reclaim`]).
//!
//! Costs follow the pages both sides touch in a frame: 11 at the house, 248
//! at mission1's world entry. Internal mutex + condvar; every method takes
//! `&self` (called from the submitting thread and from CPU readers).

use std::time::Duration;

use crate::log::WriteLog;
use crate::{GpuEpoch, PhysPage, PhysRange, SectionId};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Owner {
    Cpu,
    Gpu(GpuEpoch),
    Mixed(GpuEpoch),
    /// A copy-back is in flight; it waits for this epoch.
    Fetching(GpuEpoch),
}

/// What a CPU reader must do before touching title bytes.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct CopyBackPlan {
    /// Pages this caller must copy from card backing to title memory (now
    /// Fetching; the caller ends with `finish_cpu_acquire(&fetch)`).
    pub fetch: Vec<PhysPage>,
    /// The epoch the copies must wait for (the latest claim among `fetch`).
    pub after: GpuEpoch,
    /// Logged CPU runs on `fetch` pages not yet pushed: pushed to the card
    /// ahead of the copy-back, in the same card work (invariant 2).
    pub push_first: Vec<(PhysRange, bool)>,
    /// Pages another reader is already fetching: `wait_fetched` on them.
    pub wait: Vec<PhysPage>,
}

impl CopyBackPlan {
    /// Nothing to fetch or wait for: the title bytes are current.
    pub fn is_empty(&self) -> bool {
        self.fetch.is_empty() && self.wait.is_empty()
    }
}

/// What a drain may push to the card.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct PushPlan {
    /// CPU-written runs to push. On card-owned pages: the exact runs as
    /// written. On CPU-owned pages runs may be bridged across small gaps
    /// (the title bytes there are current, so a wider copy is still right).
    pub runs: Vec<PhysRange>,
    /// Runs dropped because the card owns the page and the CPU write has no
    /// exact range (counted and reported).
    pub refused: Vec<PhysRange>,
}

/// Cold pages split for reclaim (invariant 4).
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Reclaimable {
    /// CPU-owned: the backing can go now.
    pub now: Vec<PhysPage>,
    /// Card-owned (or Fetching): copy back first (`acquire_for_cpu`), then
    /// reclaim; or leave them backed.
    pub copy_back_first: Vec<PhysPage>,
}

/// Exact counters (for the frame log).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OwnCounters {
    pub gpu_owned: u64,
    pub mixed: u64,
    pub fetching: u64,
    /// Pages fetched (copy-backs finished), all time.
    pub fetched: u64,
    /// Inexact runs refused on card-owned pages, all time.
    pub refused: u64,
    /// CPU writes planned for a Fetching page, all time (invariant 3).
    pub writes_while_fetching: u64,
}

pub struct OwnershipTable {
    // (implementation: WP-M3: Mutex<HashMap<PhysPage, Owner>> holding only
    //  non-CPU pages, a per-section index for drop_section, a Condvar for
    //  wait_fetched, counters)
}

impl OwnershipTable {
    pub fn new() -> OwnershipTable {
        todo!("WP-M3")
    }

    pub fn owner(&self, page: PhysPage) -> Owner {
        todo!("WP-M3")
    }

    /// The card writes these runs in the submission that ends at `epoch`
    /// (called at submit, after that submission's `plan_push`). Each touched
    /// page becomes `Gpu(epoch)` (a later claim replaces an earlier one; the
    /// epoch is the max, queue by queue). A Fetching page claimed again
    /// becomes `Gpu` and its fetch, when finished, leaves it `Gpu`.
    pub fn note_gpu_write(&self, runs: &[PhysRange], epoch: GpuEpoch) {
        todo!("WP-M3")
    }

    /// A CPU reader (title fetch-before-touch, HLE, DirectStorage) needs
    /// `runs`. Card-owned pages among them become Fetching and go in
    /// `fetch`, with their undrained CPU writes from `log` in `push_first`;
    /// pages already Fetching go in `wait`; CPU-owned pages need nothing.
    ///
    /// `overwrite`: the caller will overwrite every byte of `runs` without
    /// reading them (DirectStorage). Pages the runs cover whole then need no
    /// copy-back: they become CPU-owned at once. Partly covered pages are
    /// fetched as usual.
    pub fn acquire_for_cpu(
        &self,
        runs: &[PhysRange],
        overwrite: bool,
        log: &WriteLog,
    ) -> CopyBackPlan {
        todo!("WP-M3")
    }

    /// The copy-back of `pages` has landed in title memory: Fetching pages
    /// become CPU-owned (pages claimed again meanwhile stay card-owned) and
    /// waiters wake.
    pub fn finish_cpu_acquire(&self, pages: &[PhysPage]) {
        todo!("WP-M3")
    }

    /// Waits until none of `pages` is Fetching, up to `timeout`. Returns
    /// whether that happened (false on timeout: the caller reports it; on
    /// device loss the backend calls `finish_cpu_acquire` on everything to
    /// release waiters).
    pub fn wait_fetched(&self, pages: &[PhysPage], timeout: Duration) -> bool {
        todo!("WP-M3")
    }

    /// The CPU's drained writes, filtered for pushing (`exact`: the producer
    /// gave exact byte ranges). Exact runs always go (on a card-owned page
    /// they make it Mixed); inexact runs on card-owned pages are refused.
    pub fn plan_push(&self, writes: &[(PhysRange, bool)]) -> PushPlan {
        todo!("WP-M3")
    }

    /// Splits cold pages for reclaim (invariant 4).
    pub fn split_reclaim(&self, pages: &[PhysPage]) -> Reclaimable {
        todo!("WP-M3")
    }

    /// The page lost its backing or is gone: it is CPU-owned from now on
    /// (title memory is its only copy). Wakes waiters.
    pub fn forget_page(&self, page: PhysPage) {
        todo!("WP-M3")
    }

    /// xmem freed section `s`: forgets every page of it. Wakes waiters.
    pub fn drop_section(&self, s: SectionId) {
        todo!("WP-M3")
    }

    pub fn counters(&self) -> OwnCounters {
        todo!("WP-M3")
    }
}

impl Default for OwnershipTable {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page::{Backing, PageTable};
    use crate::table::RangeTable;
    use crate::{ArenaId, Class, Home, Kind, Range};
    use std::sync::Arc;

    fn pg(page: u32) -> PhysPage {
        PhysPage {
            section: SectionId(1),
            page,
        }
    }
    fn run(page: u32, offset: u32, len: u32) -> PhysRange {
        PhysRange {
            page: pg(page),
            offset,
            len,
        }
    }
    const E1: GpuEpoch = GpuEpoch([1, 0, 0]);
    const E5: GpuEpoch = GpuEpoch([5, 0, 0]);

    #[test]
    #[ignore = "WP-M3: not built yet"]
    fn a_card_written_page_is_fetched_after_its_epoch_then_cpu_owned() {
        let o = OwnershipTable::new();
        let log = WriteLog::new();
        o.note_gpu_write(&[run(3, 0x100, 0x10)], E5); // part of the page
        let p = o.acquire_for_cpu(&[run(3, 0x10, 4)], false, &log);
        assert_eq!((p.fetch.clone(), p.after), (vec![pg(3)], E5));
        assert!(p.wait.is_empty() && p.push_first.is_empty());
        assert_eq!(o.owner(pg(3)), Owner::Fetching(E5));
        o.finish_cpu_acquire(&p.fetch);
        assert_eq!(o.owner(pg(3)), Owner::Cpu);
        assert!(o.acquire_for_cpu(&[run(3, 0, 4)], false, &log).is_empty());
        assert_eq!(o.counters().fetched, 1);
    }

    #[test]
    #[ignore = "WP-M3: not built yet"]
    fn inexact_cpu_writes_never_overwrite_card_bytes() {
        let o = OwnershipTable::new();
        o.note_gpu_write(&[run(4, 0, 0x1_0000)], E1);
        let p = o.plan_push(&[(run(4, 0, 0x1_0000), false), (run(4, 0x20, 8), true)]);
        assert_eq!(p.runs, vec![run(4, 0x20, 8)]);
        assert_eq!(p.refused, vec![run(4, 0, 0x1_0000)]);
        assert_eq!(o.owner(pg(4)), Owner::Mixed(E1));
        assert_eq!(o.counters().refused, 1);
    }

    #[test]
    #[ignore = "WP-M3: not built yet"]
    fn cpu_owned_pages_push_everything() {
        let o = OwnershipTable::new();
        let p = o.plan_push(&[(run(1, 0, 0x1_0000), false), (run(2, 0x20, 8), true)]);
        let bytes: u64 = p.runs.iter().map(|r| u64::from(r.len)).sum();
        assert!(bytes >= 0x1_0000 + 8);
        assert!(p.refused.is_empty());
        assert!(p.runs.iter().all(|r| r.page == pg(1) || r.page == pg(2)));
    }

    #[test]
    #[ignore = "WP-M3: not built yet"]
    fn a_second_reader_waits_for_the_first_fetch() {
        let o = Arc::new(OwnershipTable::new());
        let log = WriteLog::new();
        o.note_gpu_write(&[run(5, 0, 4)], E5);
        let first = o.acquire_for_cpu(&[run(5, 0, 4)], false, &log);
        assert_eq!(first.fetch, vec![pg(5)]);
        let second = o.acquire_for_cpu(&[run(5, 8, 4)], false, &log);
        assert!(second.fetch.is_empty());
        assert_eq!(second.wait, vec![pg(5)]);
        assert!(!o.wait_fetched(&second.wait, Duration::from_millis(10)));
        let waiter = {
            let o = o.clone();
            std::thread::spawn(move || o.wait_fetched(&[pg(5)], Duration::from_secs(10)))
        };
        std::thread::sleep(Duration::from_millis(20));
        o.finish_cpu_acquire(&first.fetch);
        assert!(waiter.join().unwrap());
        assert_eq!(o.owner(pg(5)), Owner::Cpu);
    }

    #[test]
    #[ignore = "WP-M3: not built yet"]
    fn a_page_claimed_again_while_fetching_stays_card_owned() {
        let o = OwnershipTable::new();
        let log = WriteLog::new();
        o.note_gpu_write(&[run(6, 0, 4)], E1);
        let p = o.acquire_for_cpu(&[run(6, 0, 4)], false, &log);
        o.note_gpu_write(&[run(6, 0, 4)], E5);
        o.finish_cpu_acquire(&p.fetch);
        assert_eq!(o.owner(pg(6)), Owner::Gpu(E5));
    }

    #[test]
    #[ignore = "WP-M3: not built yet"]
    fn copy_back_pushes_undrained_cpu_writes_first() {
        // Invariant 2: an exact CPU write logged after the last drain sits on
        // a card-owned page; the copy-back must push it first.
        let pool = Range::new(1 << 34, 1 << 30);
        let mut ranges = RangeTable::new();
        ranges
            .insert(
                pool,
                Home {
                    class: Class::Section,
                    kind: Kind::CardOnly,
                    arena: ArenaId(1),
                    offset: 0,
                },
            )
            .unwrap();
        let pages = PageTable::new(pool);
        pages.map(pool.start, pg(7));
        pages.set_backing(pg(7), Backing { block: 0, page: 0 });
        let log = WriteLog::new();
        let o = OwnershipTable::new();
        o.note_gpu_write(&[run(7, 0, 0x1_0000)], E1);
        log.record(
            &ranges,
            &pages,
            Range::new(pool.start + 0x40, 8),
            crate::Producer::Hle,
        );
        let p = o.acquire_for_cpu(&[run(7, 0x1000, 4)], false, &log);
        assert_eq!(p.fetch, vec![pg(7)]);
        assert_eq!(p.push_first, vec![(run(7, 0x40, 8), true)]);
    }

    #[test]
    #[ignore = "WP-M3: not built yet"]
    fn an_overwrite_of_whole_pages_needs_no_copy_back() {
        let o = OwnershipTable::new();
        let log = WriteLog::new();
        o.note_gpu_write(&[run(8, 0, 4), run(9, 0, 4)], E5);
        let p = o.acquire_for_cpu(&[run(8, 0, 0x1_0000), run(9, 0, 0x100)], true, &log);
        assert_eq!(p.fetch, vec![pg(9)]); // 9 is only partly overwritten
        assert_eq!(o.owner(pg(8)), Owner::Cpu);
    }

    #[test]
    #[ignore = "WP-M3: not built yet"]
    fn reclaim_split_and_cleanup() {
        let o = OwnershipTable::new();
        let log = WriteLog::new();
        o.note_gpu_write(&[run(1, 0, 4)], E1);
        o.note_gpu_write(&[run(2, 0, 4)], E1);
        let f = o.acquire_for_cpu(&[run(2, 0, 4)], false, &log);
        assert_eq!(f.fetch, vec![pg(2)]);
        let r = o.split_reclaim(&[pg(0), pg(1), pg(2)]);
        assert_eq!(r.now, vec![pg(0)]);
        assert_eq!(r.copy_back_first, vec![pg(1), pg(2)]);
        o.forget_page(pg(1));
        assert_eq!(o.owner(pg(1)), Owner::Cpu);
        let other = PhysPage {
            section: SectionId(2),
            page: 0,
        };
        o.note_gpu_write(
            &[PhysRange {
                page: other,
                offset: 0,
                len: 4,
            }],
            E1,
        );
        o.drop_section(SectionId(1));
        assert_eq!(o.owner(pg(2)), Owner::Cpu);
        assert!(o.wait_fetched(&[pg(2)], Duration::from_millis(1)));
        assert_eq!(o.owner(other), Owner::Gpu(E1));
    }

    #[test]
    #[ignore = "WP-M3: not built yet"]
    fn mixed_pages_over_two_submissions() {
        // Submission 1: the card claims page 1. Between: exact and inexact
        // CPU writes. Submission 2: push (exact only), then the card claims
        // page 1 again; a reader then waits for submission 2's epoch.
        let o = OwnershipTable::new();
        let log = WriteLog::new();
        o.note_gpu_write(&[run(1, 0, 0x100)], E1);
        let p = o.plan_push(&[(run(1, 0x200, 0x10), true), (run(1, 0, 0x1_0000), false)]);
        assert_eq!(p.runs, vec![run(1, 0x200, 0x10)]);
        assert_eq!(o.owner(pg(1)), Owner::Mixed(E1));
        o.note_gpu_write(&[run(1, 0x300, 0x10)], E5);
        assert_eq!(o.owner(pg(1)), Owner::Gpu(E5));
        let c = o.acquire_for_cpu(&[run(1, 0, 4)], false, &log);
        assert_eq!(c.after, E5);
        o.finish_cpu_acquire(&c.fetch);
        // After the fetch the page is the CPU's: inexact writes push again.
        let p = o.plan_push(&[(run(1, 0, 0x1_0000), false)]);
        assert!(p.refused.is_empty());
    }
}
