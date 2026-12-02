//! Image memory: 16–32 MiB blocks sub-allocated per memory type, and an
//! aliasing pool for render targets whose lifetimes don't overlap
//! (`VICTORY_ALIAS_TARGETS` saves ~1 GB on D3D12; built after M2's first
//! picture gate, interface now). Package: WP-14 (needs WP-03).

use ash::vk;

use crate::device::Device;
use crate::error::Result;

/// A place in an image arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImagePlace {
    pub memory: vk::DeviceMemory,
    pub offset: u64,
    pub size: u64,
    pub block: u32,
}

pub struct ImageArena {
    // (implementation: WP-14)
}

impl ImageArena {
    pub fn new(block_bytes: u64) -> ImageArena {
        todo!("WP-14")
    }

    /// Memory for `req` (from `vkGetImageMemoryRequirements`), zero-filled
    /// before first use by the caller's creation prelude.
    pub fn alloc(&mut self, dev: &Device, req: vk::MemoryRequirements) -> Result<ImagePlace> {
        todo!("WP-14")
    }

    /// Returns a place (called by the retire queue, after the image's last use).
    pub fn free(&mut self, dev: &Device, place: ImagePlace) {
        todo!("WP-14")
    }

    /// (bytes from the driver, bytes in use).
    pub fn counters(&self) -> (u64, u64) {
        todo!("WP-14")
    }
}

/// Render targets sharing memory when their lifetimes don't overlap.
pub struct AliasPool {
    // (implementation: after M2's first picture gate)
}

impl AliasPool {
    pub fn new() -> AliasPool {
        todo!("WP-14b (after M2 picture gate)")
    }

    /// Memory for a target used in `[first_use, last_use]` (frame-relative
    /// submission order); targets with disjoint spans may share it.
    pub fn place(
        &mut self,
        dev: &Device,
        req: vk::MemoryRequirements,
        first_use: u32,
        last_use: u32,
    ) -> Result<ImagePlace> {
        todo!("WP-14b (after M2 picture gate)")
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "WP-14: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_alloc_free_churn_never_leaks_a_block() {
        todo!("WP-14")
    }
}
