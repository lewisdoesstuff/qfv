//! Class A: title (or our own) PC memory the card reads in place
//! (`VK_EXT_external_memory_host`). Also used for the title-fence slab
//! (`submit::FenceSlab`). Package: WP-12 (t3-OK without write watch;
//! Windows also with it).

use ash::vk;
use victory_mem::{ArenaId, Range};

use crate::device::Device;
use crate::error::Result;

/// A title range imported as card-readable host memory.
pub struct HostImport {
    pub arena: ArenaId,
    pub memory: vk::DeviceMemory,
    pub buffer: vk::Buffer,
    pub address: vk::DeviceAddress,
    /// The imported range (aligned to `minImportedHostPointerAlignment`,
    /// 4 KiB on NVIDIA; asserted). The buffer ends on a guard page (review
    /// D3): reads past the range stay inside the import.
    pub range: Range,
}

impl HostImport {
    /// Imports `[ptr, ptr + len)`. Nothing is copied; the title keeps writing it.
    pub fn new(dev: &Device, arena: ArenaId, ptr: *mut u8, len: u64) -> Result<HostImport> {
        todo!("WP-12")
    }

    /// Hands the import to the retire queue (freed after `last`).
    pub fn retire(self, retire: &crate::submit::Retire, last: victory_mem::GpuEpoch) {
        todo!("WP-12")
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "WP-12: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_host_import_is_read_by_the_card_in_place() {
        // Import a 1 MiB page-aligned host allocation (platform::host_alloc), write
        // a pattern on the CPU, copy it on the card into a device buffer, read back:
        // equal. Write again without re-import: the card sees it.
        todo!("WP-12")
    }
}
