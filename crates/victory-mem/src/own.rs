//! Page ownership between the title's CPU and the card (review A3; design:
//! `stage3-section-views-2026-11-30.md` ~l.425-435, "ownership by page with
//! a fetch before the CPU's first touch"). Owner: vk-mem + Sonnet (WP-M3).
//!
//! A backed class B page is one of:
//! - **CPU-owned**: its bytes in title memory are current; the card's
//!   backing is refreshed from logged writes before the card reads.
//! - **GPU-owned** since an epoch: the card wrote it (a UAV, copy or render
//!   destination); title memory is stale until a copy-back after the epoch.
//! - **Mixed**: both wrote in the same frame; CPU writes are known by exact
//!   byte ranges (hooks) and pushed *before* the card's claim in the same
//!   submission (run 942), never widened to the page (run 498).
//!
//! Costs follow the pages both sides touch in a frame: 11 at the house, 248
//! at mission1's world entry.

use crate::{GpuEpoch, PhysPage, PhysRange};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Owner {
    Cpu,
    Gpu(GpuEpoch),
    Mixed(GpuEpoch),
}

/// What a CPU reader must wait for and fetch.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct CopyBackPlan {
    /// Pages to copy from card backing to title memory.
    pub pages: Vec<PhysPage>,
    /// The epoch the copies must wait for.
    pub after: GpuEpoch,
}

/// What a drain may push to the card.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct PushPlan {
    /// CPU-written runs to push (whole runs; never widened).
    pub runs: Vec<PhysRange>,
    /// Runs dropped because the card owns the page and the CPU write has no
    /// exact range (counted and reported).
    pub refused: Vec<PhysRange>,
}

pub struct OwnershipTable {
    // (implementation: WP-M3)
}

impl OwnershipTable {
    pub fn new() -> OwnershipTable {
        todo!("WP-M3")
    }

    pub fn owner(&self, page: PhysPage) -> Owner {
        todo!("WP-M3")
    }

    /// The card writes these runs in the submission that ends at `epoch`
    /// (called at submit for UAV, copy and render destinations).
    pub fn note_gpu_write(&mut self, runs: &[PhysRange], epoch: GpuEpoch) {
        todo!("WP-M3")
    }

    /// A CPU reader (title fetch-before-touch, HLE) needs `runs`: what to
    /// copy back and after which epoch. The pages become CPU-owned once the
    /// copy lands.
    pub fn acquire_for_cpu(&mut self, runs: &[PhysRange]) -> CopyBackPlan {
        todo!("WP-M3")
    }

    /// The CPU's logged writes, filtered for pushing (`exact`: the producer
    /// gave exact byte ranges, a hook or DirectStorage).
    pub fn plan_push(&mut self, writes: &[(PhysRange, bool)]) -> PushPlan {
        todo!("WP-M3")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SectionId;

    fn run(page: u32, offset: u32, len: u32) -> PhysRange {
        PhysRange {
            page: PhysPage {
                section: SectionId(1),
                page,
            },
            offset,
            len,
        }
    }

    #[test]
    #[ignore = "WP-M3: not built yet"]
    fn a_card_written_page_is_fetched_after_its_epoch() {
        let mut o = OwnershipTable::new();
        let e = GpuEpoch([5, 0, 0]);
        o.note_gpu_write(&[run(3, 0, 0x1_0000)], e);
        let p = o.acquire_for_cpu(&[run(3, 0x10, 4)]);
        assert_eq!(p.after, e);
        assert_eq!(
            p.pages,
            vec![PhysPage {
                section: SectionId(1),
                page: 3
            }]
        );
    }

    #[test]
    #[ignore = "WP-M3: not built yet"]
    fn inexact_cpu_writes_never_overwrite_card_bytes() {
        let mut o = OwnershipTable::new();
        o.note_gpu_write(&[run(4, 0, 0x1_0000)], GpuEpoch([1, 0, 0]));
        let p = o.plan_push(&[(run(4, 0, 0x1_0000), false), (run(4, 0x20, 8), true)]);
        assert_eq!(p.runs, vec![run(4, 0x20, 8)]);
        assert_eq!(p.refused.len(), 1);
    }
}
