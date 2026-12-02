//! Class C: ReBAR card memory (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`)
//! placed at the title's own address, whole (no kind split: Option E failed
//! twice). Package: WP-13 (Sonnet; Windows-only checks).
//!
//! **Probe Q1 (12-02, 5070 Ti):** `vkAllocateMemory` + `vkMapMemory` made
//! *inside* xmem's squeeze land at the chosen address on the first try for
//! 32 MiB to 2.3 GB (small allocations are sub-allocated and miss, as in
//! D3D12 under 48 MiB). Mapping alone inside the squeeze never lands: the
//! address is fixed at allocation. The bytes are card memory and read at
//! full speed, **provided the squeeze leaves 512 MiB spare** (none spare: a
//! one-time ~230 ms stall on the card's first reads). Port the method from
//! victory-gpu's `squeeze.rs` / `vram_home::place_at` through
//! [`crate::platform::place`].

use ash::vk;
use victory_mem::ArenaId;

use crate::device::Device;
use crate::error::Result;

/// Address space left free in the squeeze while the memory is made (Q1).
pub const SQUEEZE_SPARE: u64 = 512 << 20;
/// Smallest arena that places reliably (Q1).
pub const MIN_PLACED: u64 = 32 << 20;

pub struct BarArena {
    pub arena: ArenaId,
    pub memory: vk::DeviceMemory,
    pub buffer: vk::Buffer,
    pub address: vk::DeviceAddress,
    /// The title's address (= the mapping).
    pub at: u64,
    pub len: u64,
}

impl BarArena {
    /// `len` bytes (≥ [`MIN_PLACED`]) of ReBAR memory mapped exactly at `at`,
    /// zero-filled on the card, the buffer ending on a guard page. Up to
    /// `tries` attempts; a miss leaves the title's reservation as it was.
    /// `Unsupported` without ReBAR or on Linux.
    pub fn place(dev: &Device, arena: ArenaId, at: u64, len: u64, tries: u32) -> Result<BarArena> {
        todo!("WP-13")
    }

    pub fn retire(self, retire: &crate::submit::Retire, last: victory_mem::GpuEpoch) {
        todo!("WP-13")
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "WP-13: not built yet (vk_gpu; Windows-only)"]
    fn vk_gpu_bar_arena_lands_at_the_address_and_round_trips() {
        // As victory-vk-probe's place::vk_placed and place::spare: 64 MiB and 2.3 GB
        // placed, CPU write → card read and card fill → CPU read at the address,
        // card reads at full speed from the first copy.
        todo!("WP-13")
    }
}
