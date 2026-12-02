//! Class B: section views as sparse buffer pages. **Hard seam, vk-lead.**
//!
//! - One 128 GiB sparse buffer (`SPARSE_BINDING | RESIDENCY | ALIASED`),
//!   indexed by title address − [`POOL_BASE`] (title addresses lie between
//!   2^34 and 2^37), every 2 MiB region pre-touched at start (condition 1).
//! - A physical page gets card backing when it is first named
//!   (`victory_mem::PageTable::take_newly_named`): allocated from backing
//!   blocks, zero-filled or filled from its current bytes, then bound at
//!   every alias. Aliases share the backing (probe Q2: 9 aliases correct;
//!   9,216 binds 37.6 ms to the fence; a 950-page remap 4.2 ms).
//! - Pages stay bound; a remap replaces the binding, never unbinds.
//! - A remap of an address that a submission in flight may read waits for
//!   that submission (graphics → bind → graphics: 0.14 ms round trip, Q2).
//! - Sparse buffers take device-local memory only (Q2): cold pages give
//!   back their backing and become CPU memory again; they don't spill.

use ash::vk;
use victory_mem::{ArenaId, GpuEpoch, PhysPage};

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

    /// Backs `pages` (newly named): allocates backing, records the zero fill
    /// or the fill from title memory on `upload`, queues the binds at every alias.
    pub fn back(&mut self, dev: &Device, pages: &[(PhysPage, Vec<u64>)]) -> Result<()> {
        todo!("vk-lead (hard seam)")
    }

    /// Queues binding virtual page `va` to `phys`'s backing (a new alias or
    /// an xmem remap; replaces, never unbinds).
    pub fn bind(&mut self, va: u64, backing: victory_mem::page::Backing) {
        todo!("vk-lead (hard seam)")
    }

    /// Gives back the backing of cold pages (budget pressure).
    pub fn reclaim(&mut self, pages: &[PhysPage], after: GpuEpoch) {
        todo!("vk-lead (hard seam)")
    }

    /// Sends the queued binds on the sparse queue. `in_flight`: the epoch
    /// of the latest submission that may read a remapped address (the binds
    /// wait for it; fresh binds don't). Returns the epoch readers wait for.
    pub fn flush(&mut self, dev: &Device, in_flight: GpuEpoch) -> Result<GpuEpoch> {
        todo!("vk-lead (hard seam)")
    }
}
