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
//! Package: WP-03 (pilot, 12-02): `host_alloc`/`host_free` on both OSes and
//! `create_surface` on Windows. Not WP-03: `os_budget` (raw COM; WP-14) and
//! `place` (WP-13).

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
/// allocated with write watch where the platform has it. `ptr` is 64 KiB
/// aligned and `len` a multiple of 64 KiB (Windows' allocation grain; more
/// than NVIDIA's import alignment of 4 KiB); the bytes start zeroed.
#[derive(Debug)]
pub struct HostAlloc {
    pub ptr: *mut u8,
    pub len: usize,
    pub write_watch: bool,
}

/// Allocates `len` bytes (rounded up to 64 KiB) for import, with write watch
/// if `watch` and the platform has it (`write_watch` says whether it is
/// on). `len == 0` is an error. Windows: one `VirtualAlloc` (reserve and
/// commit, `PAGE_READWRITE`, `MEM_WRITE_WATCH` if asked). Linux:
/// `std::alloc::alloc_zeroed` with a 64 KiB `Layout` (no `libc`).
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
/// `VK_EXT_memory_budget` alone there). Package: WP-14, not the pilot.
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
        todo!(
            "WP-03: VirtualAlloc(MEM_RESERVE|MEM_COMMIT|MEM_WRITE_WATCH if watch, PAGE_READWRITE)"
        )
    }

    pub fn host_free(a: HostAlloc) {
        todo!("WP-03")
    }

    pub fn os_budget(luid: [u8; 8]) -> Option<OsBudget> {
        todo!(
            "WP-14: IDXGIAdapter3::QueryVideoMemoryInfo (windows-sys has no DXGI: raw COM or skip)"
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
        todo!("WP-03: std::alloc::alloc_zeroed, Layout align 64 KiB; write_watch always false")
    }

    pub fn host_free(a: HostAlloc) {
        todo!("WP-03: std::alloc::dealloc with the same Layout")
    }

    pub fn os_budget(_: [u8; 8]) -> Option<OsBudget> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GRAIN: usize = 64 * 1024;

    #[test]
    #[ignore = "WP-03: not built yet"]
    fn vk_cpu_host_alloc_is_aligned_rounded_zeroed_and_frees() {
        for len in [1, 4096, 100_000, GRAIN, GRAIN + 1, 32 << 20] {
            let a = host_alloc(len, false).unwrap();
            assert_eq!(a.ptr as usize % GRAIN, 0, "{len}: not 64 KiB aligned");
            assert_eq!(
                a.len,
                len.div_ceil(GRAIN) * GRAIN,
                "{len}: not rounded to 64 KiB"
            );
            assert!(!a.write_watch);
            // SAFETY: ours, `len` bytes.
            let bytes = unsafe { std::slice::from_raw_parts_mut(a.ptr, a.len) };
            assert!(bytes.iter().all(|&b| b == 0), "{len}: not zeroed");
            bytes.fill(0xAB);
            host_free(a);
        }
        // Many in a row: nothing leaks badly enough to fail (8 GiB in all).
        for _ in 0..256 {
            let a = host_alloc(32 << 20, false).unwrap();
            // SAFETY: ours.
            unsafe { a.ptr.write(1) };
            host_free(a);
        }
    }

    #[test]
    #[ignore = "WP-03: not built yet"]
    fn vk_cpu_host_alloc_refuses_zero_bytes() {
        assert!(host_alloc(0, false).is_err());
        assert!(host_alloc(0, true).is_err());
    }

    /// Windows: write watch is on when asked, and sees exactly the pages
    /// written. Linux: there is none; `write_watch` says so.
    #[test]
    #[ignore = "WP-03: not built yet"]
    fn vk_cpu_write_watch_when_asked() {
        let a = host_alloc(16 * 4096, true).unwrap();
        #[cfg(not(windows))]
        assert!(!a.write_watch);
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Memory::GetWriteWatch;
            // WRITE_WATCH_FLAG_RESET (not in windows-sys 0.61).
            const WRITE_WATCH_FLAG_RESET: u32 = 1;
            assert!(a.write_watch);
            let mut addrs = [std::ptr::null_mut(); 64];
            let mut count = addrs.len();
            let mut grain = 0u32;
            // SAFETY: our region; the out arrays are as long as `count` says.
            let reset = unsafe {
                GetWriteWatch(
                    WRITE_WATCH_FLAG_RESET,
                    a.ptr.cast(),
                    a.len,
                    addrs.as_mut_ptr(),
                    &mut count,
                    &mut grain,
                )
            };
            assert_eq!(reset, 0);
            for page in [1usize, 5, 9] {
                // SAFETY: inside our region.
                unsafe { a.ptr.add(page * 4096 + 17).write(7) };
            }
            let mut count = addrs.len();
            // SAFETY: as above.
            let r = unsafe {
                GetWriteWatch(
                    0,
                    a.ptr.cast(),
                    a.len,
                    addrs.as_mut_ptr(),
                    &mut count,
                    &mut grain,
                )
            };
            assert_eq!(r, 0);
            assert_eq!(grain, 4096);
            let mut got: Vec<usize> = addrs[..count]
                .iter()
                .map(|&p| (p as usize - a.ptr as usize) / 4096)
                .collect();
            got.sort_unstable();
            assert_eq!(got, [1, 5, 9]);
        }
        host_free(a);
        let b = host_alloc(4096, false).unwrap();
        assert!(!b.write_watch, "no write watch unless asked");
        host_free(b);
    }

    /// Windows: a surface for a (hidden) window, which the device's queue
    /// family can present to. Linux: `Unsupported`.
    #[test]
    #[ignore = "WP-03: not built yet (vk_gpu; Windows and t3)"]
    fn vk_gpu_surface_for_a_hidden_window() {
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let d = &k.dev;
        #[cfg(not(windows))]
        {
            let w = Window {
                hwnd: 1,
                hinstance: 1,
            };
            assert!(matches!(
                create_surface(&d.entry, &d.instance, w),
                Err(crate::error::Error::Unsupported(_))
            ));
            assert!(surface_extensions().is_empty());
        }
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
            use windows_sys::Win32::UI::WindowsAndMessaging::{
                CreateWindowExW, DestroyWindow, WS_OVERLAPPEDWINDOW,
            };
            let class: Vec<u16> = "STATIC\0".encode_utf16().collect();
            // SAFETY: plain Win32 calls; the window is ours and destroyed below.
            let (hwnd, hinstance) = unsafe {
                let inst = GetModuleHandleW(std::ptr::null());
                let hwnd = CreateWindowExW(
                    0,
                    class.as_ptr(),
                    class.as_ptr(),
                    WS_OVERLAPPEDWINDOW,
                    0,
                    0,
                    640,
                    480,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    inst,
                    std::ptr::null(),
                );
                (hwnd, inst)
            };
            assert!(!hwnd.is_null());
            let w = Window {
                hwnd: hwnd as isize,
                hinstance: hinstance as isize,
            };
            let surface = create_surface(&d.entry, &d.instance, w).unwrap();
            assert_ne!(surface, vk::SurfaceKHR::null());
            let si = ash::khr::surface::Instance::new(&d.entry, &d.instance);
            // SAFETY: our surface and the device's own family.
            let ok = unsafe { si.get_physical_device_surface_support(d.pdev, d.family, surface) };
            assert_eq!(ok, Ok(true));
            // SAFETY: ours, unused.
            unsafe {
                si.destroy_surface(surface, None);
                DestroyWindow(hwnd);
            }
            let names: Vec<_> = surface_extensions().to_vec();
            assert!(names.contains(&ash::khr::surface::NAME));
            assert!(names.contains(&ash::khr::win32_surface::NAME));
        }
        k.vvl_check().unwrap();
    }
}
