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
//!
//! **First squeeze stall** (re-review 2 E3-13): the first squeeze in a
//! process stalls ~10.6 s in the driver (q1q3.log:16, q1b.log:4; the same
//! as `vram_home.rs` J4 on D3D12). [`BarArena::warm`] pays it once at
//! device start-up, off the title's threads.
//!
//! **Under [`MIN_PLACED`]** the driver sub-allocates and placement misses:
//! such a class C arena is refused here (`Unsupported`), and the backend
//! serves it as class A (host import of the title's pages) instead.
//!
//! **No guard page** past the title's range (D3, open): the page after
//! `at + len` isn't ours to map.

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
    /// One small placement and release at start-up, so the driver's
    /// first-squeeze stall (~10.6 s) is paid before the title runs. Run on
    /// the backend's start-up thread; `Unsupported` without ReBAR or on Linux
    /// (then a no-op for the caller).
    pub fn warm(dev: &Device) -> Result<std::time::Duration> {
        todo!("WP-13")
    }

    /// `len` bytes (≥ [`MIN_PLACED`]) of ReBAR memory mapped exactly at `at`,
    /// zero-filled on the card. Up to `tries` attempts; a miss leaves the
    /// title's reservation as it was. `Unsupported` without ReBAR, on Linux,
    /// or under `MIN_PLACED`.
    pub fn place(dev: &Device, arena: ArenaId, at: u64, len: u64, tries: u32) -> Result<BarArena> {
        todo!("WP-13")
    }

    pub fn retire(self, retire: &crate::submit::Retire, last: victory_mem::GpuEpoch) {
        todo!("WP-13")
    }

    /// Frees it now (the caller knows the card is done: tests, teardown);
    /// the title's range is reserved again as it was before `place`.
    pub fn destroy(self, dev: &Device) {
        todo!("WP-13")
    }
}

#[cfg(test)]
mod tests {
    #[cfg(windows)]
    use ash::vk;
    use victory_mem::ArenaId;

    use super::BarArena;
    #[cfg(windows)]
    use super::MIN_PLACED;
    use crate::testkit::Kit;

    /// A free hole of `len` bytes in this process's address space (reserved,
    /// then released, so its address is known and free).
    #[cfg(windows)]
    fn hole(len: usize) -> u64 {
        use windows_sys::Win32::System::Memory::{
            MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
        };
        // SAFETY: a fresh reservation, released at once.
        unsafe {
            let p = VirtualAlloc(std::ptr::null(), len, MEM_RESERVE, PAGE_NOACCESS);
            assert!(!p.is_null());
            VirtualFree(p, 0, MEM_RELEASE);
            p as u64
        }
    }

    #[test]
    #[ignore = "WP-13: not built yet (vk_gpu; Windows-only)"]
    fn vk_gpu_bar_arena_lands_at_the_address_and_round_trips() {
        let Some(k) = Kit::for_test() else { return };
        let d = &k.dev;
        #[cfg(not(windows))]
        {
            assert!(BarArena::place(d, ArenaId(7), 1 << 36, 64 << 20, 3).is_err());
            assert!(BarArena::warm(d).is_err());
        }
        #[cfg(windows)]
        {
            let stall = BarArena::warm(d).unwrap();
            eprintln!("first-squeeze warm: {stall:?}");
            let host =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let dst = d
                .buffer(1 << 20, vk::BufferUsageFlags::TRANSFER_DST, host)
                .unwrap();
            for len in [64u64 << 20, 1 << 30] {
                let at = hole(len as usize);
                let b = BarArena::place(d, ArenaId(7), at, len, 3).unwrap();
                assert_eq!((b.at, b.len), (at, len));
                assert_ne!(b.address, 0);
                // Zero-filled, and the CPU writes at the title's address.
                // SAFETY: the arena is mapped at `at`, `len` bytes.
                let cpu = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, len as usize) };
                assert!(cpu[..4096].iter().all(|&x| x == 0));
                assert!(cpu[(len as usize) - 4096..].iter().all(|&x| x == 0));
                for (i, x) in cpu[0x10_0000..0x20_0000].iter_mut().enumerate() {
                    *x = (i * 13 + 1) as u8;
                }
                // The card reads it; the first copy is not the 230 ms stall.
                let t = std::time::Instant::now();
                d.once(|cb| {
                    let r = [vk::BufferCopy::default()
                        .src_offset(0x10_0000)
                        .size(1 << 20)];
                    // SAFETY: recording; both buffers live.
                    unsafe { d.device.cmd_copy_buffer(cb, b.buffer, dst.buffer, &r) };
                    d.host_read_barrier(cb);
                })
                .unwrap();
                assert!(
                    t.elapsed() < std::time::Duration::from_millis(100),
                    "{:?}",
                    t.elapsed()
                );
                // SAFETY: mapped, 1 MiB.
                let got = unsafe { std::slice::from_raw_parts(dst.mapped, 1 << 20) };
                assert_eq!(got, &cpu[0x10_0000..0x20_0000]);
                // The card writes; the CPU reads it at the title's address.
                d.once(|cb| {
                    // SAFETY: recording; the arena lives.
                    unsafe {
                        d.device
                            .cmd_fill_buffer(cb, b.buffer, 0x30_0000, 4096, 0x5A5A_5A5A)
                    };
                    d.host_read_barrier(cb);
                })
                .unwrap();
                assert!(cpu[0x30_0000..0x30_1000].iter().all(|&x| x == 0x5A));
                b.destroy(d);
            }
            // Under MIN_PLACED: refused (the backend serves it as class A).
            let at = hole(16 << 20);
            assert!(BarArena::place(d, ArenaId(8), at, MIN_PLACED / 2, 3).is_err());
            d.free(&dst);
        }
        k.vvl_check().unwrap();
    }
}
