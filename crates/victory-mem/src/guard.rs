//! The CPU's touches of backed class B pages: write guards and
//! fetch-before-touch (S6, owner vk-mem; package WP-M6). **Policy only:**
//! which pages to protect, how, and what a fault means. xmem (victory-hle)
//! protects every CPU view of a physical page (it alone knows them all,
//! the 0x4 aliases included) and routes faults here. The backend does the
//! copy-back work (S9) through [`CopyBackExec`].
//!
//! **Why guards, not hooks only** (evidence, `vk/mem-guards-2026-12-02.md`):
//! the pool's title stores through the 0x4 alias are ~193 blocks a frame
//! from 38–43 sites (run 910); known non-title writers tell 68.9% of the
//! pool's re-taken bytes and guards the rest (run 1023); the 0x2404 hook
//! spec (10 sites) is unbuilt. Hooks stay the preferred source: a hooked
//! extent is exempt once its coverage check reads ~100%.
//!
//! **What is guarded.** Only **backed** pages: a page the card never named
//! is CPU memory and costs nothing (the D3D12 path guarded every copy).
//! - CPU-owned backed page: **write guard** (read-only) per 4 KiB unit. A
//!   write faults once, is logged as `Producer::Guard` for that unit, and
//!   the unit opens until it is pushed (re-armed at the submission that
//!   pushes it).
//! - Card-owned page: **no access**. Any touch faults into a fetch
//!   (copy-back), after which the page is CPU-owned and write-guarded.
//!
//! **Faults must not be per frame** (run 661: ~330 faults a frame at ~32 µs
//! = ~11 ms on title threads). Two rules:
//! - **Hot units stay open:** a unit that faulted in at least
//!   [`HOT_HITS`] of the last [`HOT_WINDOW`] submissions is not re-armed;
//!   it is pushed every submission, and re-armed once in [`HOT_RECHECK`]
//!   submissions to see whether it is still hot.
//! - **Same-value stores push nothing:** a unit's pushed bytes are hashed;
//!   a push whose hash matches the last one is dropped (run 910: ~95% of
//!   the pool's title-store bytes are unchanged).
//!
//! The fault path takes only this table's lock (never the page table's or
//! the log's buffer locks of other threads), never allocates on the open
//! path, and never waits on the submitting thread except for a fetch.

use crate::own::CopyBackPlan;
use crate::{PhysPage, PhysRange};

/// The guard unit (the OS page).
pub const UNIT: u32 = 0x1000;
/// Units per 64 KiB physical page.
pub const UNITS: u32 = (crate::PAGE as u32) / UNIT;
/// A unit faulting in this many of the last [`HOT_WINDOW`] submissions is hot.
pub const HOT_HITS: u32 = 3;
pub const HOT_WINDOW: u32 = 4;
/// A hot unit is re-armed once in this many submissions.
pub const HOT_RECHECK: u32 = 64;

/// Protection for xmem to set on every CPU view of a physical page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Protect {
    /// Read-write: no guard.
    Open,
    /// Read-only: writes fault (CPU-owned, backed).
    WriteGuard,
    /// No access: any touch faults (card-owned).
    NoAccess,
}

/// One protection change: units of `page` (bit `i` = bytes
/// `[i * UNIT, (i + 1) * UNIT)`) to set to `to`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuardOp {
    pub page: PhysPage,
    pub units: u16,
    pub to: Protect,
}

/// What [`GuardTable::on_touch`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hit {
    /// A write to a write-guarded unit: open these units.
    Opened(GuardOp),
    /// A touch of a no-access (card-owned) page: fetch it.
    NoAccess,
    /// Not guarded by us.
    NotOurs,
}

/// What `Engine::on_touch` did (it composes [`Hit`] with ownership, the
/// write log, the protector and the copy-back). In every case but
/// `NotOurs` the protections are already set: the handler resumes the
/// faulting thread.
#[derive(Debug, PartialEq, Eq)]
pub enum Touch {
    /// A write to a write-guarded unit: logged and opened.
    Opened(GuardOp),
    /// A touch of a card-owned page: this copy-back ran and landed; the
    /// page is CPU-owned and write-guarded.
    Fetch(CopyBackPlan),
    /// Another thread was fetching these pages; waited until it landed.
    Wait(Vec<PhysPage>),
    /// The copy-back or the wait failed (device loss, timeout): reported;
    /// the handler resumes the thread on stale bytes rather than hang it.
    Failed,
    /// Not ours (the page isn't guarded by us): pass the fault on.
    NotOurs,
}

/// The backend's copy-back (S9): push `plan.push_first`, copy `plan.fetch`
/// from card backing into title memory after `plan.after`, and return when
/// the bytes have landed. Called on the faulting thread. Returns false on
/// device loss.
pub trait CopyBackExec: Send + Sync {
    fn copy_back(&self, plan: &CopyBackPlan) -> bool;
}

/// Exact counters (for the frame log).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GuardCounters {
    pub write_faults: u64,
    pub fetch_faults: u64,
    pub not_ours: u64,
    /// Hot units now (open, pushed every submission).
    pub hot_units: u64,
    /// Units whose push was dropped because the bytes were unchanged.
    pub same_value_drops: u64,
    /// Pages guarded now (any protection other than Open).
    pub guarded_pages: u64,
}

pub struct GuardTable {
    // (implementation: WP-M6: Mutex<HashMap<PhysPage, PageGuard>> where
    //  PageGuard = { protect: Protect, armed: u16, open: u16,
    //  history: [u16; HOT_WINDOW] (fault bits per submission), hot: u16,
    //  hashes: [u64; UNITS] for hot or pushed units }, plus counters)
}

impl GuardTable {
    pub fn new() -> GuardTable {
        todo!("WP-M6")
    }

    // ---- fault path (title threads) ---------------------------------------

    /// A CPU touch at `offset` in `page` faulted (`write`: a store). A
    /// write to a write-guarded unit opens it (`Opened`; the caller logs
    /// `Producer::Guard` for the unit); a read of a write-guarded page is
    /// `NotOurs`; any touch of a no-access page is `NoAccess`.
    pub fn on_touch(&self, page: PhysPage, offset: u32, write: bool) -> Hit {
        todo!("WP-M6")
    }

    /// The fetch of `pages` landed: they become CPU-owned and write-guarded
    /// (the caller then sets these ops).
    pub fn finish_fetch(&self, pages: &[PhysPage]) -> Vec<GuardOp> {
        todo!("WP-M6")
    }

    // ---- submission sequence ------------------------------------------------

    /// At a submission, after `plan_push`: `backed` are pages backed in this
    /// submission (write-guard them); `pushed` the runs pushed (re-arm their
    /// units unless hot; the hot ones stay open and are recorded as written
    /// for the next submission). Returns the protection changes, and the
    /// hot units to push next time as `Producer::Guard` runs.
    pub fn after_push(
        &self,
        backed: &[PhysPage],
        pushed: &[PhysRange],
    ) -> (Vec<GuardOp>, Vec<PhysRange>) {
        todo!("WP-M6")
    }

    /// The card claimed these pages (`end_submission`): no access.
    pub fn claimed(&self, pages: &[PhysPage]) -> Vec<GuardOp> {
        todo!("WP-M6")
    }

    /// The pages lost their backing or are gone: open, forgotten.
    pub fn forget(&self, pages: &[PhysPage]) -> Vec<GuardOp> {
        todo!("WP-M6")
    }

    /// Same-value filter for one push of `run`, whose bytes are `bytes`:
    /// whether they differ from the last push of the same units (whole
    /// units only; partial units always count as changed). Records the new
    /// hash.
    pub fn changed(&self, run: PhysRange, bytes: &[u8]) -> bool {
        todo!("WP-M6")
    }

    pub fn protection(&self, page: PhysPage) -> Protect {
        todo!("WP-M6")
    }

    pub fn counters(&self) -> GuardCounters {
        todo!("WP-M6")
    }
}

impl Default for GuardTable {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GpuEpoch, SectionId};

    fn pg(page: u32) -> PhysPage {
        PhysPage {
            section: SectionId(1),
            page,
        }
    }
    fn unit_run(page: u32, unit: u32) -> PhysRange {
        PhysRange {
            page: pg(page),
            offset: unit * UNIT,
            len: UNIT,
        }
    }

    #[test]
    #[ignore = "WP-M6: not built yet"]
    fn unbacked_pages_are_never_guarded() {
        let g = GuardTable::new();
        assert_eq!(g.protection(pg(1)), Protect::Open);
        assert_eq!(g.on_touch(pg(1), 0, true), Hit::NotOurs);
    }

    #[test]
    #[ignore = "WP-M6: not built yet"]
    fn a_backed_page_faults_once_per_unit_until_pushed() {
        let g = GuardTable::new();
        let (ops, _) = g.after_push(&[pg(1)], &[]);
        assert_eq!(
            ops,
            vec![GuardOp {
                page: pg(1),
                units: 0xFFFF,
                to: Protect::WriteGuard
            }]
        );
        assert_eq!(
            g.on_touch(pg(1), 0x2010, true),
            Hit::Opened(GuardOp {
                page: pg(1),
                units: 1 << 2,
                to: Protect::Open
            })
        );
        // A read of a write-guarded page is not a fault of ours.
        assert_eq!(g.on_touch(pg(1), 0x5000, false), Hit::NotOurs);
        // Pushed: the unit is armed again.
        let (ops, hot) = g.after_push(&[], &[unit_run(1, 2)]);
        assert!(hot.is_empty());
        assert_eq!(
            ops,
            vec![GuardOp {
                page: pg(1),
                units: 1 << 2,
                to: Protect::WriteGuard
            }]
        );
        assert_eq!(g.counters().write_faults, 1);
    }

    #[test]
    #[ignore = "WP-M6: not built yet"]
    fn a_hot_unit_stays_open_and_is_rechecked_once_in_64() {
        let g = GuardTable::new();
        g.after_push(&[pg(1)], &[]);
        // Faults in HOT_HITS consecutive submissions: hot.
        for _ in 0..HOT_HITS {
            assert!(matches!(g.on_touch(pg(1), 0, true), Hit::Opened(_)));
            g.after_push(&[], &[unit_run(1, 0)]);
        }
        assert_eq!(g.counters().hot_units, 1);
        // Hot: no re-arm, and pushed every submission without a fault.
        let mut rearmed_at = None;
        for i in 0..HOT_RECHECK + 1 {
            let (ops, hot) = g.after_push(&[], &[unit_run(1, 0)]);
            if ops.iter().any(|o| o.to == Protect::WriteGuard) {
                rearmed_at = Some(i);
                break;
            }
            assert_eq!(hot, vec![unit_run(1, 0)]);
        }
        assert!(
            rearmed_at.is_some(),
            "a hot unit is re-armed within HOT_RECHECK"
        );
    }

    #[test]
    #[ignore = "WP-M6: not built yet"]
    fn a_unit_that_cools_is_not_hot_any_more() {
        let g = GuardTable::new();
        g.after_push(&[pg(1)], &[]);
        for _ in 0..HOT_HITS {
            g.on_touch(pg(1), 0, true);
            g.after_push(&[], &[unit_run(1, 0)]);
        }
        // Re-armed at the recheck and never written again: not hot.
        for _ in 0..HOT_RECHECK + HOT_WINDOW + 1 {
            g.after_push(&[], &[]);
        }
        assert_eq!(g.counters().hot_units, 0);
        assert_eq!(g.protection(pg(1)), Protect::WriteGuard);
    }

    #[test]
    #[ignore = "WP-M6: not built yet"]
    fn claimed_pages_are_no_access_and_a_touch_fetches_then_write_guards() {
        let g = GuardTable::new();
        g.after_push(&[pg(4)], &[]);
        assert_eq!(
            g.claimed(&[pg(4)]),
            vec![GuardOp {
                page: pg(4),
                units: 0xFFFF,
                to: Protect::NoAccess
            }]
        );
        // The touch's plan comes from ownership (Engine::on_touch composes
        // them); here the table only says "fetch" for a no-access page.
        assert!(g.on_touch(pg(4), 8, false) == Hit::NoAccess);
        assert_eq!(
            g.finish_fetch(&[pg(4)]),
            vec![GuardOp {
                page: pg(4),
                units: 0xFFFF,
                to: Protect::WriteGuard
            }]
        );
        assert_eq!(g.protection(pg(4)), Protect::WriteGuard);
        assert_eq!(g.counters().fetch_faults, 1);
        let _ = GpuEpoch::default();
    }

    #[test]
    #[ignore = "WP-M6: not built yet"]
    fn same_value_pushes_are_dropped() {
        let g = GuardTable::new();
        let a = vec![7u8; UNIT as usize];
        let mut b = a.clone();
        b[100] = 8;
        assert!(g.changed(unit_run(1, 3), &a)); // first push: changed
        assert!(!g.changed(unit_run(1, 3), &a)); // the same bytes again
        assert!(g.changed(unit_run(1, 3), &b));
        let part = PhysRange {
            page: pg(1),
            offset: 3 * UNIT,
            len: 16,
        };
        assert!(g.changed(part, &b[..16])); // partial units always count
        assert!(g.changed(part, &b[..16]));
        assert_eq!(g.counters().same_value_drops, 1);
    }

    #[test]
    #[ignore = "WP-M6: not built yet"]
    fn forgotten_pages_open_and_stop_faulting() {
        let g = GuardTable::new();
        g.after_push(&[pg(2)], &[]);
        assert_eq!(
            g.forget(&[pg(2)]),
            vec![GuardOp {
                page: pg(2),
                units: 0xFFFF,
                to: Protect::Open
            }]
        );
        assert_eq!(g.on_touch(pg(2), 0, true), Hit::NotOurs);
        assert_eq!(g.counters().guarded_pages, 0);
    }
}
