//! Class B: section views as sparse buffer pages. **Hard seam, vk-lead.**
//!
//! - One 128 GiB sparse buffer (`SPARSE_BINDING | RESIDENCY | ALIASED`),
//!   indexed by title address − [`POOL_BASE`] (title addresses lie between
//!   2^34 and 2^37), every 2 MiB region pre-touched at start (condition 1).
//! - A physical page gets card backing when it is first named (the
//!   engine's `SubmissionPlan::back`): allocated from backing blocks,
//!   zero-filled or filled from its current bytes; the engine then hands
//!   the binds at every alias (`take_binds`, S3). Aliases share the backing (probe Q2: 9 aliases correct;
//!   9,216 binds 37.6 ms to the fence; a 950-page remap 4.2 ms).
//! - Pages stay bound; a remap replaces the binding, never unbinds.
//! - A remap of an address that a submission in flight may read waits for
//!   that submission (graphics → bind → graphics: 0.14 ms round trip, Q2).
//! - Sparse buffers take device-local memory only (Q2): cold pages give
//!   back their backing and become CPU memory again; they don't spill.

use ash::vk;
use victory_mem::{ArenaId, Backing, Bind, GpuEpoch, PhysPage};

use crate::device::Device;
use crate::error::Result;

/// Title address of the pool buffer's byte 0.
pub const POOL_BASE: u64 = 1 << 34;
/// The pool buffer's size (covers title addresses up to 2^37).
pub const POOL_SIZE: u64 = (1 << 37) - POOL_BASE;

pub struct SparsePool {
    pub arena: ArenaId,
    pub buffer: vk::Buffer,
    pub address: vk::DeviceAddress,
    // (vk-lead: backing blocks, page → backing, pending binds)
}

impl SparsePool {
    /// The pool buffer, every 2 MiB region bound once to one zeroed page (pre-touch).
    pub fn new(dev: &Device, arena: ArenaId) -> Result<SparsePool> {
        todo!("vk-lead (hard seam)")
    }

    /// Allocates backing for `pages` (the engine's `plan.back`), returning
    /// each page's backing for `engine.backed` and the fills to record (zero,
    /// or from the page's current title bytes through the staging ring).
    /// The binds come later, from `engine.take_binds()` (S3): this queues
    /// none.
    pub fn back(&mut self, dev: &Device, pages: &[PhysPage]) -> Result<Vec<(PhysPage, Backing)>> {
        todo!("vk-lead (hard seam)")
    }

    /// Queues the engine's binds in order: `to: None` binds the pool's zero
    /// page (never unbound, condition 1).
    pub fn bind(&mut self, binds: &[Bind]) {
        todo!("vk-lead (hard seam)")
    }

    /// Frees `backings` (reclaimed by the engine) once their zero binds have
    /// been sent and `after` (the last submission that could read them) has
    /// passed.
    pub fn reclaim(&mut self, backings: &[Backing], after: GpuEpoch) {
        todo!("vk-lead (hard seam)")
    }

    /// Sends the queued binds on the transfer queue. `in_flight`: the epoch
    /// of the latest submission that may read a remapped address (the binds
    /// wait for it; fresh binds don't). Returns the epoch readers wait for.
    pub fn flush(&mut self, dev: &Device, in_flight: GpuEpoch) -> Result<GpuEpoch> {
        todo!("vk-lead (hard seam)")
    }

    pub fn destroy(self, dev: &Device) {
        todo!("vk-lead (hard seam)")
    }
}
