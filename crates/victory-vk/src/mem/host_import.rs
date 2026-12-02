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
    /// 4 KiB on NVIDIA). No guard page past it (D3, open: the next page
    /// isn't ours to import).
    pub range: Range,
}

impl HostImport {
    /// Imports `[ptr, ptr + len)`. Nothing is copied; the title keeps writing
    /// it. `ptr` and `len` must be multiples of the import alignment (`Other`
    /// otherwise; nothing is rounded silently). The buffer's usage covers
    /// what the card does with title memory: storage, uniform, index,
    /// vertex, indirect, transfer source and destination, device address.
    pub fn new(dev: &Device, arena: ArenaId, ptr: *mut u8, len: u64) -> Result<HostImport> {
        todo!("WP-12")
    }

    /// Hands the import to the retire queue (freed after `last`).
    pub fn retire(self, retire: &crate::submit::Retire, last: victory_mem::GpuEpoch) {
        todo!("WP-12")
    }

    /// Frees it now (the caller knows the card is done: tests, teardown).
    pub fn destroy(self, dev: &Device) {
        todo!("WP-12")
    }
}

#[cfg(test)]
mod tests {
    use ash::vk;
    use victory_mem::{ArenaId, Range};

    use super::HostImport;
    use crate::platform::{host_alloc, host_free};
    use crate::testkit::Kit;

    #[test]
    #[ignore = "WP-12: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_host_import_is_read_by_the_card_in_place() {
        let Some(k) = Kit::for_test() else { return };
        let d = &k.dev;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let dst = d
            .buffer(0x1_0000, vk::BufferUsageFlags::TRANSFER_DST, host)
            .unwrap();
        // With and without write watch (Linux has none; Windows both).
        for watch in [false, true] {
            let a = host_alloc(1 << 20, watch).unwrap();
            // SAFETY: ours, `len` bytes.
            let title = unsafe { std::slice::from_raw_parts_mut(a.ptr, a.len) };
            for (i, b) in title.iter_mut().enumerate() {
                *b = (i * 7 + 3) as u8;
            }
            let imp = HostImport::new(d, ArenaId(9), a.ptr, a.len as u64).unwrap();
            assert_eq!(imp.range, Range::new(a.ptr as u64, a.len as u64));
            assert_ne!(imp.address, 0);
            let copy = |from: u64| {
                d.once(|cb| {
                    let r = [vk::BufferCopy::default().src_offset(from).size(0x1_0000)];
                    // SAFETY: recording; both buffers live.
                    unsafe { d.device.cmd_copy_buffer(cb, imp.buffer, dst.buffer, &r) };
                    d.host_read_barrier(cb);
                })
                .unwrap();
                // SAFETY: mapped, 64 KiB.
                unsafe { std::slice::from_raw_parts(dst.mapped, 0x1_0000) }.to_vec()
            };
            // The card reads the title's bytes where they are.
            assert_eq!(copy(0x1_0000), title[0x1_0000..0x2_0000]);
            // A title write after the import is seen with no copy step.
            title[0x3_0000..0x3_0010].fill(0xEE);
            assert_eq!(copy(0x3_0000), title[0x3_0000..0x4_0000]);
            // The card writes into the import; the title sees it in place.
            d.once(|cb| {
                // SAFETY: recording; the import lives.
                unsafe {
                    d.device
                        .cmd_fill_buffer(cb, imp.buffer, 0x5_0000, 4096, 0xA5A5_A5A5)
                };
                d.host_read_barrier(cb);
            })
            .unwrap();
            assert!(title[0x5_0000..0x5_1000].iter().all(|&b| b == 0xA5));
            assert_eq!(title[0x5_1000], ((0x5_1000 * 7 + 3) & 0xFF) as u8);
            // A pointer off the import alignment is refused, not rounded.
            // SAFETY: inside our allocation (never dereferenced here).
            let odd = unsafe { a.ptr.add(100) };
            assert!(HostImport::new(d, ArenaId(10), odd, 4096).is_err());
            imp.destroy(d);
            host_free(a);
        }
        d.free(&dst);
        k.vvl_check().unwrap();
    }
}
