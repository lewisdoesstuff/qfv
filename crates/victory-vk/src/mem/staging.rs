//! The staging ring: write-combined host-visible slabs for uploads (class B
//! pushes, texture data detiled on the CPU) and host-cached slabs for
//! copy-backs, recycled by timeline. No per-upload allocation: on D3D12,
//! creating and releasing staging buffers cost 117 ms in one frame (run
//! 383) before `STAGING_SLABS`. Package: WP-19 (Haiku, t3-OK).
//!
//! **Epochs come at submission** (re-review 2 C-new-3.4). A recording
//! thread takes space before anyone knows which submission (and so which
//! epoch) will carry it, and holdback may delay that submission. So
//! [`StagingRing::take`] hands out a [`Ticket`]; the recorder keeps it in
//! `Recorded::staged`; the submitter calls [`StagingRing::commit`] with the
//! epoch when the list is *released* to a queue. Space is never recycled
//! before its ticket is committed and its epoch has passed. A recording
//! that is dropped unsubmitted gives its space back with
//! [`StagingRing::cancel`].

use ash::vk;

use crate::device::Device;
use crate::error::Result;

/// A claim on ring space until its submission's epoch passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Ticket(pub u64);

/// A piece of a slab: where to write on the CPU, where the card reads.
#[derive(Clone, Copy, Debug)]
pub struct Staged {
    pub ptr: *mut u8,
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub len: u64,
    pub ticket: Ticket,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    /// CPU writes, card reads (write-combined).
    Up,
    /// Card writes, CPU reads (host-cached).
    Down,
}

pub struct StagingRing {
    // (implementation: WP-19)
}

impl StagingRing {
    /// `slab` bytes per slab, at most `max_slabs` slabs per direction.
    pub fn new(dev: &Device, slab: u64, max_slabs: u32) -> Result<StagingRing> {
        todo!("WP-19")
    }

    /// `len` bytes aligned to `align`. `Exhausted` (counted) when every slab
    /// is in flight or uncommitted: the caller splits the upload over
    /// submissions, it never blocks a title thread. Many threads may take
    /// at once.
    pub fn take(&self, dir: Direction, len: u64, align: u64) -> Result<Staged> {
        todo!("WP-19")
    }

    /// The submission carrying `tickets` was released to a queue and ends at
    /// `epoch`.
    pub fn commit(&self, tickets: &[Ticket], epoch: victory_mem::GpuEpoch) {
        todo!("WP-19")
    }

    /// `tickets` will never be submitted: their space is free now.
    pub fn cancel(&self, tickets: &[Ticket]) {
        todo!("WP-19")
    }

    /// Frees the committed pieces whose epochs `done` has passed.
    pub fn recycle(&self, done: victory_mem::GpuEpoch) {
        todo!("WP-19")
    }

    /// (bytes taken and not yet free, `Exhausted` refusals) per direction.
    pub fn counts(&self) -> [(u64, u64); 2] {
        todo!("WP-19")
    }

    pub fn destroy(self, dev: &Device) {
        todo!("WP-19")
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "WP-19: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_ring_recycles_by_epoch_and_refuses_when_full() {
        todo!("WP-19")
    }
}
