//! The memory half of a release. Package: WP-M9 (owner vk-mem since the
//! 12-02 rebalance; vk-lead reviews). It runs when work is **released** to
//! Vulkan, not at the title's submit: held work has neither pushed nor
//! begun a submission. [`crate::submit::Submitter::submit`] does, per
//! release, in this order, under the submitter's lock:
//!
//! 1. [`MemRelease::before`] with the lists whose first segment is in this
//!    release: steps 1-5 of the `submit.rs` module doc
//!    - `engine.begin_submission(frame, named)`, `named` being every list's
//!      `Recorded::named`;
//!    - `plan.back` backed from the sparse pool, `engine.backed` for each
//!      page;
//!    - `engine.arm(&plan)` **before any byte is copied**;
//!    - the fills (each newly backed page: its current bytes, or zero if
//!      its section is gone) and the pushes (`plan.push.runs`; a run of
//!      whole guard units is dropped when `engine.guards.changed` says
//!      every unit is unchanged) copied into the up staging ring. Title
//!      bytes are read **only** through `engine.with_page_bytes` (xmem's own
//!      section views), never at title addresses: a mixed or card-owned
//!      page is no-access there. A copy targets the page's backing through
//!      one of its addresses in the pool (`engine.pages.aliases`). An
//!      `Exhausted` ring never defers a copy (the card would read stale
//!      bytes): the rest goes into a one-off host-visible buffer, freed
//!      through `Retire` at the release epoch and counted;
//!    - `engine.take_binds()` into the sparse pool; if it then has binds
//!      pending, `reserve` once and `SparsePool::flush` on that slot
//!      (the transfer queue is touched only here: the submitter's lock
//!      makes it externally synchronised).
//! 2. The submitter records [`MemRelease::record`] (the copies and one
//!    dependency making them visible to everything after) first in the
//!    release's prelude command buffer, then the creation prelude, the
//!    clamps and the lists' segments. Graphics and compute wait on
//!    [`Prepared::binds_at`] when it is set (fills and pushes go through
//!    pool addresses the binds just made).
//! 3. It submits, then [`MemRelease::after`] with `epoch`: the queue's
//!    reserved value for the **last** segment of those lists (it may still
//!    be held) and the other queues' last values handed to Vulkan. Step 7:
//!    `engine.end_submission` with the lists' `gpu_writes`,
//!    `staging.commit` of this release's tickets, `plan.free` backings and
//!    overflow buffers through `Retire` at that epoch (the free closure
//!    calls `SparsePool::reclaim`).

use std::sync::{Arc, Mutex};

use ash::vk;
use victory_mem::{GpuEpoch, Range, TextureId};

use crate::device::Device;
use crate::error::Result;
use crate::list::Recorded;
use crate::mem::sparse::SparsePool;
use crate::mem::staging::StagingRing;
use crate::submit::Retire;

/// A transfer-queue timeline value for sparse binds. Submit hands one out
/// only when asked (`SparsePool::pending`), and makes the release's
/// graphics/compute work wait on it. (Agreed vk-mem ↔ vk-lead 12-02.)
#[derive(Clone, Copy, Debug)]
pub struct TransferSlot {
    pub queue: vk::Queue,
    /// The transfer timeline.
    pub semaphore: vk::Semaphore,
    /// The value the binds signal (reserved by submit: always signalled).
    pub value: u64,
    /// Graphics and compute: each timeline's semaphore and the last value
    /// already handed to Vulkan when `reserve` was called (never a held or
    /// reserved-only one). A batch holding a remap waits on both.
    pub readers: [(vk::Semaphore, u64); 2],
}

/// One release's memory numbers, for the frame log.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemCounters {
    /// Pages backed (`plan.back`) and bytes filled into them.
    pub backed_pages: u64,
    pub filled_bytes: u64,
    /// Bytes pushed, and bytes of whole guard units dropped as unchanged.
    pub pushed_bytes: u64,
    pub unchanged_bytes: u64,
    /// Inexact runs refused on card-owned pages (`plan.push.refused`).
    pub refused_runs: u64,
    /// Writes with no home, and named pages with nothing mapped.
    pub homeless_writes: u64,
    pub unmapped_named: u64,
    /// Pages whose section was gone when their bytes were read (filled with
    /// zero, or their push skipped).
    pub gone_pages: u64,
    /// Bytes copied through a one-off buffer because the ring was full.
    pub overflow_bytes: u64,
    /// Sparse binds sent.
    pub binds: u64,
}

/// What `before` prepared for `record` and `after`.
pub struct Prepared {
    /// The transfer timeline value the release's sparse binds signal
    /// (`None`: no binds this release).
    pub binds_at: Option<u64>,
    /// Textures whose title bytes a write touched (the plan's): the glue
    /// re-uploads them (`tex::dirty_subresources`, `tex::record_upload`).
    pub dirty_textures: Vec<(TextureId, Range)>,
    pub counters: MemCounters,
    // (WP-M9: the plan's free list, staged tickets, the copies to record,
    // overflow buffers)
}

/// The engine, staging ring and sparse pool, as the release uses them.
pub struct MemRelease {
    // (WP-M9)
}

impl MemRelease {
    pub fn new(
        engine: Arc<victory_mem::Engine>,
        staging: Arc<StagingRing>,
        sparse: Arc<Mutex<SparsePool>>,
    ) -> MemRelease {
        todo!("WP-M9")
    }

    /// Step 1 of the module doc for `lists` (in release order). `reserve`
    /// gives a transfer timeline value; call it at most once, and only if
    /// the sparse pool has binds pending.
    pub fn before(
        &self,
        dev: &Device,
        lists: &[&Recorded],
        frame: u32,
        reserve: &mut dyn FnMut() -> TransferSlot,
    ) -> Result<Prepared> {
        todo!("WP-M9")
    }

    /// Records the fills and pushes into `cb` (the release's first command
    /// buffer, before anything else), then one dependency that makes them
    /// visible to every later command.
    pub fn record(&self, dev: &ash::Device, cb: vk::CommandBuffer, p: &Prepared) {
        todo!("WP-M9")
    }

    /// Step 3 of the module doc, once the release is submitted at `epoch`.
    pub fn after(&self, p: Prepared, lists: &[&Recorded], epoch: GpuEpoch, retire: &Retire) {
        todo!("WP-M9")
    }
}
