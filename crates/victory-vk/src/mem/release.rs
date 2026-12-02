//! The memory half of a release (owner: vk-mem, rebalance 12-02; vk-lead
//! reviews). [`crate::submit::Submitter::submit`] does, per release, in
//! this order:
//!
//! 1. [`MemRelease::before`] with the released lists: steps 1-5 of the
//!    `submit.rs` module doc (`engine.begin_submission` with the lists'
//!    `named`; back `plan.back` from the sparse pool and `engine.backed`;
//!    `engine.arm` **before any byte is copied**; fills and pushes into the
//!    staging ring; `engine.take_binds` into the sparse pool, flushed on the
//!    transfer queue at a timeline value `reserve` hands out);
//! 2. reserves the epoch, then records [`MemRelease::record`] (the pushes
//!    and fills) first in the release's prelude command buffer, then the
//!    creation prelude, the clamps and the lists' segments; graphics and
//!    compute wait on [`Prepared::binds_at`] when it is set;
//! 3. submits, then [`MemRelease::after`] with the epoch: step 7
//!    (`engine.end_submission` with the lists' `gpu_writes`,
//!    `staging.commit` of the tickets, `plan.free` backings through
//!    `Retire` at that epoch).

use std::sync::{Arc, Mutex};

use ash::vk;
use victory_mem::GpuEpoch;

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
    /// already handed to Vulkan (never a held or reserved-only one). A batch
    /// holding a remap waits on both.
    pub readers: [(vk::Semaphore, u64); 2],
}

/// What `before` prepared for `record` and `after`.
pub struct Prepared {
    /// The transfer timeline value the release's sparse binds signal
    /// (`None`: no binds this release).
    pub binds_at: Option<u64>,
    // (implementation: vk-mem: the plan, staged tickets, pushes and fills)
}

/// The engine, staging ring and sparse pool, as the release uses them.
pub struct MemRelease {
    // (implementation: vk-mem)
}

impl MemRelease {
    pub fn new(
        engine: Arc<victory_mem::Engine>,
        staging: Arc<StagingRing>,
        sparse: Arc<Mutex<SparsePool>>,
    ) -> MemRelease {
        todo!("vk-mem")
    }

    /// Steps 1-5 for `lists` (in release order). `reserve` gives a transfer
    /// timeline value; call it at most once, and only if binds are flushed.
    pub fn before(
        &self,
        dev: &Device,
        lists: &[&Recorded],
        frame: u32,
        reserve: &mut dyn FnMut() -> TransferSlot,
    ) -> Result<Prepared> {
        todo!("vk-mem")
    }

    /// Records the pushes and fills into `cb` (the release's first command
    /// buffer, before anything else), with the dependency that makes them
    /// visible to the lists.
    pub fn record(&self, dev: &ash::Device, cb: vk::CommandBuffer, p: &Prepared) {
        todo!("vk-mem")
    }

    /// Step 7, once the release is submitted at `epoch`.
    pub fn after(&self, p: Prepared, lists: &[&Recorded], epoch: GpuEpoch, retire: &Retire) {
        todo!("vk-mem")
    }
}
