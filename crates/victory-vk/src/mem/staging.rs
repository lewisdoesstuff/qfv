//! The staging ring: write-combined host-visible slabs for uploads (class B
//! pushes, texture data detiled on the CPU) and host-cached slabs for
//! copy-backs, recycled by timeline. No per-upload allocation: on D3D12,
//! creating and releasing staging buffers cost 117 ms in one frame (run
//! 383) before `STAGING_SLABS`. Package: WP-19 (Haiku, t3-OK).

use ash::vk;

use crate::device::Device;
use crate::error::Result;

/// A piece of a slab: where to write on the CPU, where the card reads.
#[derive(Clone, Copy, Debug)]
pub struct Staged {
    pub ptr: *mut u8,
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub len: u64,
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

    /// `len` bytes aligned to `align` for use in the submission that ends at
    /// `epoch`. `Exhausted` (counted) when every slab is in flight: the
    /// caller splits the upload over submissions, it never blocks a title thread.
    pub fn take(
        &self,
        dir: Direction,
        len: u64,
        align: u64,
        epoch: victory_mem::GpuEpoch,
    ) -> Result<Staged> {
        todo!("WP-19")
    }

    /// Frees the pieces whose epochs `done` has passed.
    pub fn recycle(&self, done: victory_mem::GpuEpoch) {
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
