//! The Windows-only pieces, behind one thin interface, so the rest of the
//! crate builds and tests natively on Linux (t3's RTX 3070 Ti). Linux gets
//! stubs that say "not here" (`None` / [`Error::Unsupported`]); nothing
//! else in the crate may use `windows-sys` or `#[cfg(windows)]`.
//!
//! - Win32 surface (`VK_KHR_win32_surface`) for [`crate::device::present`];
//! - write-watch host allocations (class A host import with write watch);
//! - `VirtualQuery` (start-up / verification only: 3.1 ms inside class C);
//! - the WDDM budget (DXGI `QueryVideoMemoryInfo`, beside `VK_EXT_memory_budget`).
//!
//! Package: WP-03.

use ash::vk;

#[cfg(not(windows))]
use crate::error::Error;
use crate::error::Result;

/// A window to present to (Win32: HWND + HINSTANCE).
#[derive(Clone, Copy, Debug)]
pub struct Window {
    pub hwnd: isize,
    pub hinstance: isize,
}

/// The instance extensions presenting needs on this platform (Win32:
/// `VK_KHR_surface` + `VK_KHR_win32_surface`; Linux: none, headless).
pub fn surface_extensions() -> &'static [&'static std::ffi::CStr] {
    imp::surface_extensions()
}

/// A surface for `window`.
pub fn create_surface(
    entry: &ash::Entry,
    instance: &ash::Instance,
    window: Window,
) -> Result<vk::SurfaceKHR> {
    imp::create_surface(entry, instance, window)
}

/// Host memory the card can import (`VK_EXT_external_memory_host`),
/// allocated with write watch where the platform has it.
#[derive(Debug)]
pub struct HostAlloc {
    pub ptr: *mut u8,
    pub len: usize,
    pub write_watch: bool,
}

/// Allocates `len` bytes (rounded to the import granularity) for import,
/// with write watch if `watch` and the platform has it.
pub fn host_alloc(len: usize, watch: bool) -> Result<HostAlloc> {
    imp::host_alloc(len, watch)
}

/// Frees a [`HostAlloc`].
pub fn host_free(a: HostAlloc) {
    imp::host_free(a)
}

/// The OS's view of `addr` (`VirtualQuery`): base, size, committed. Never
/// on a per-frame path; per-frame questions go to `victory_mem::RangeTable`.
pub fn query(addr: u64) -> Option<victory_mem::platform::OsRegion> {
    victory_mem::platform::region_of(addr)
}

/// The OS video-memory budget and use, bytes (WDDM local segment).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OsBudget {
    pub budget: u64,
    pub usage: u64,
}

/// The WDDM budget for the card with this LUID; `None` on Linux (use
/// `VK_EXT_memory_budget` alone there).
pub fn os_budget(luid: [u8; 8]) -> Option<OsBudget> {
    imp::os_budget(luid)
}

/// Makes something mapped at exactly `at` (`len` bytes): every other free
/// range of the address space that could hold it is reserved while `make`
/// runs (`spare` bytes left free for the driver: 512 MiB, probe Q1), up to
/// `tries` times; a result that lands elsewhere is kept aside until the end
/// and then dropped. The method of victory-gpu's `squeeze.rs` (WP-13 ports
/// it). Windows only; `Unsupported` on Linux.
pub fn place<T>(
    at: u64,
    len: u64,
    spare: u64,
    tries: u32,
    make: &mut dyn FnMut() -> Result<(T, u64)>,
) -> Result<T> {
    #[cfg(windows)]
    {
        todo!("WP-13: squeeze_sparing + placed, from victory-gpu/src/squeeze.rs")
    }
    #[cfg(not(windows))]
    {
        Err(Error::Unsupported(
            "placing memory at an address (Windows only)",
        ))
    }
}

#[cfg(windows)]
mod imp {
    use super::*;

    pub fn surface_extensions() -> &'static [&'static std::ffi::CStr] {
        &[ash::khr::surface::NAME, ash::khr::win32_surface::NAME]
    }

    pub fn create_surface(
        entry: &ash::Entry,
        instance: &ash::Instance,
        window: Window,
    ) -> Result<vk::SurfaceKHR> {
        todo!("WP-03")
    }

    pub fn host_alloc(len: usize, watch: bool) -> Result<HostAlloc> {
        todo!("WP-03: VirtualAlloc(MEM_RESERVE|MEM_COMMIT|MEM_WRITE_WATCH if watch)")
    }

    pub fn host_free(a: HostAlloc) {
        todo!("WP-03")
    }

    pub fn os_budget(luid: [u8; 8]) -> Option<OsBudget> {
        todo!(
            "WP-03: IDXGIAdapter3::QueryVideoMemoryInfo (windows-sys has no DXGI: raw COM or skip)"
        )
    }
}

#[cfg(not(windows))]
mod imp {
    use super::*;

    pub fn surface_extensions() -> &'static [&'static std::ffi::CStr] {
        &[]
    }

    pub fn create_surface(_: &ash::Entry, _: &ash::Instance, _: Window) -> Result<vk::SurfaceKHR> {
        Err(Error::Unsupported("presenting (Linux: headless)"))
    }

    pub fn host_alloc(len: usize, watch: bool) -> Result<HostAlloc> {
        todo!("WP-03: mmap, page-aligned; write_watch always false")
    }

    pub fn host_free(a: HostAlloc) {
        todo!("WP-03: munmap")
    }

    pub fn os_budget(_: [u8; 8]) -> Option<OsBudget> {
        None
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "WP-03: not built yet"]
    fn vk_cpu_host_alloc_is_page_aligned_and_frees() {
        let a = super::host_alloc(100_000, false).unwrap();
        assert_eq!(a.ptr as usize % 4096, 0);
        assert!(a.len >= 100_000);
        // SAFETY: ours, `len` bytes.
        unsafe { a.ptr.write_bytes(0xAB, a.len) };
        super::host_free(a);
    }
}
