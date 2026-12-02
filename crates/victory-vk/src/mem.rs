//! vk_mem: victory-mem's homes as Vulkan memory.
//!
//! | class | home | here |
//! |---|---|---|
//! | A in place (`0x2004`, `0x22004`) | the title's PC pages | [`HostImport`]: `VK_EXT_external_memory_host` |
//! | C card arena (`0x2404` class C) | card memory at the title's address | [`BarArena`]: ReBAR `DEVICE_LOCAL\|HOST_VISIBLE`, Option E pieces as host imports |
//! | B sections (`0x801`, `0x8404`, ...) | card pages | [`SparsePool`]: 64 GiB sparse `VkBuffer`s |
//! | (textures) | card | [`ImageArena`]: 16–32 MiB sub-allocated, aliasable |
//!
//! Packages: WP-12 (host import), WP-13 (BAR arena), WP-14 (image arenas,
//! budget), WP-15 (sparse coalescer, CPU only). **Hard seam, vk-lead:** the
//! sparse pool's bind ordering ([`SparsePool::bind`] / [`SparsePool::flush`])
//! and the CPU→card memory ordering ([`crate::sync`]).
//!
//! M0 condition 1 (as written in vk/M0-2026-12-02.md): "Pre-touch the
//! sparse pool's 2 MiB regions; keep pages bound and remap rather than
//! unbind." (950 pages: 3.4–4.4 ms to the fence for already-mapped regions,
//! 17–23 ms for fresh ones.)

use ash::vk;
use victory_mem::{ArenaId, Range};

use crate::device::Device;
use crate::error::Result;

/// Bytes of one sparse page (the card's sparse block: 64 KiB on NVIDIA).
pub const SPARSE_PAGE: u64 = 0x1_0000;

/// A title range imported as card-readable host memory (class A, and
/// class C's Option E pieces).
pub struct HostImport {
    pub arena: ArenaId,
    pub memory: vk::DeviceMemory,
    pub buffer: vk::Buffer,
    pub address: vk::DeviceAddress,
    /// The imported title range (aligned to `minImportedHostPointerAlignment`).
    pub range: Range,
}

impl HostImport {
    /// Imports `[ptr, ptr + len)` of title memory. `ptr` and `len` must be
    /// aligned to the import alignment (4 KiB on NVIDIA; asserted). The
    /// title keeps writing it; nothing is copied.
    pub fn new(dev: &Device, arena: ArenaId, ptr: *mut u8, len: u64) -> Result<HostImport> {
        todo!("WP-12")
    }

    pub fn destroy(self, dev: &Device) {
        todo!("WP-12")
    }
}

/// Class C: card memory the title's CPU writes through the BAR, placed at
/// the title's address by xmem (the address is xmem's choice; this holds
/// the Vulkan side).
pub struct BarArena {
    pub arena: ArenaId,
    pub memory: vk::DeviceMemory,
    pub buffer: vk::Buffer,
    pub address: vk::DeviceAddress,
    pub mapped: *mut u8,
    pub len: u64,
}

impl BarArena {
    /// `len` bytes of `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` memory,
    /// mapped. Fails (`Unsupported`) without ReBAR.
    pub fn new(dev: &Device, arena: ArenaId, len: u64) -> Result<BarArena> {
        todo!("WP-13")
    }

    pub fn destroy(self, dev: &Device) {
        todo!("WP-13")
    }
}

/// A sub-allocated image arena (16–32 MiB blocks; textures and targets).
pub struct ImageArena {
    // (implementation: WP-14)
}

/// A place in an image arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImagePlace {
    pub memory: vk::DeviceMemory,
    pub offset: u64,
    pub size: u64,
    pub block: u32,
}

impl ImageArena {
    pub fn new(block_bytes: u64) -> ImageArena {
        todo!("WP-14")
    }

    /// Memory for `req` (from `vkGetImageMemoryRequirements`).
    pub fn alloc(&mut self, dev: &Device, req: vk::MemoryRequirements) -> Result<ImagePlace> {
        todo!("WP-14")
    }

    /// Returns a place; the block is freed when empty and over budget.
    pub fn free(&mut self, dev: &Device, place: ImagePlace) {
        todo!("WP-14")
    }

    /// Bytes allocated from the driver / in use.
    pub fn counters(&self) -> (u64, u64) {
        todo!("WP-14")
    }
}

/// `VK_EXT_memory_budget` (plus the WDDM figure on Windows), per heap.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Budget {
    pub device_local_budget: u64,
    pub device_local_usage: u64,
    pub host_budget: u64,
    pub host_usage: u64,
}

pub fn budget(dev: &Device) -> Budget {
    todo!("WP-14")
}

/// One page run to bind: `pages` sparse pages from `buffer_page` in the
/// pool's buffer to `memory_page` in its backing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BindRun {
    pub buffer_page: u64,
    pub memory: u32,
    pub memory_page: u64,
    pub pages: u64,
}

/// Coalesces single-page binds into runs (adjacent in both the buffer and
/// the same backing), keeping the last bind of a page when it repeats.
/// CPU only (WP-15).
pub fn coalesce(binds: &[(u64, u32, u64)]) -> Vec<BindRun> {
    todo!("WP-15")
}

/// Class B: section views as sparse buffer pages.
pub struct SparsePool {
    pub arena: ArenaId,
    pub buffer: vk::Buffer,
    pub address: vk::DeviceAddress,
    pub size: u64,
    // (implementation: vk-lead; backing blocks, page map, pending runs)
}

impl SparsePool {
    /// A `size`-byte sparse buffer (64 GiB by default), every 2 MiB region
    /// of its first `pretouch` bytes bound once at creation (condition 1).
    pub fn new(dev: &Device, arena: ArenaId, size: u64, pretouch: u64) -> Result<SparsePool> {
        todo!("vk-lead (hard seam)")
    }

    /// Queues binding `pages` buffer pages at `at` to the section pages
    /// xmem mapped there (remaps a page that is already bound; never
    /// unbinds, condition 1).
    pub fn bind(&mut self, at: u64, backing: &[(u32, u64)]) {
        todo!("vk-lead (hard seam)")
    }

    /// Sends the queued binds on the sparse queue, ordered before the next
    /// submission that reads them (timeline signal, waited by
    /// [`crate::submit`]). Returns the timeline value the binds signal.
    pub fn flush(&mut self, dev: &Device) -> Result<u64> {
        todo!("vk-lead (hard seam)")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "WP-15: not built yet"]
    fn vk_cpu_coalesce_joins_runs_and_keeps_the_last_bind() {
        let binds = [
            (10, 0, 100),
            (11, 0, 101),
            (12, 0, 102),
            (13, 1, 103),
            (11, 0, 200),
        ];
        let runs = coalesce(&binds);
        assert_eq!(
            runs,
            vec![
                BindRun {
                    buffer_page: 10,
                    memory: 0,
                    memory_page: 100,
                    pages: 1
                },
                BindRun {
                    buffer_page: 11,
                    memory: 0,
                    memory_page: 200,
                    pages: 1
                },
                BindRun {
                    buffer_page: 12,
                    memory: 0,
                    memory_page: 102,
                    pages: 1
                },
                BindRun {
                    buffer_page: 13,
                    memory: 1,
                    memory_page: 103,
                    pages: 1
                },
            ]
        );
        let long: Vec<_> = (0..512).map(|i| (1000 + i, 2, 7000 + i)).collect();
        assert_eq!(
            coalesce(&long),
            vec![BindRun {
                buffer_page: 1000,
                memory: 2,
                memory_page: 7000,
                pages: 512
            }]
        );
    }

    #[test]
    #[ignore = "WP-12: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_host_import_is_read_by_the_card_in_place() {
        // WP-12: import a 1 MiB page-aligned host allocation (platform::host_alloc),
        // write a pattern on the CPU, copy it on the card into a device buffer,
        // read back: equal. Then write again without re-import: the card sees it.
        todo!("WP-12")
    }
}
