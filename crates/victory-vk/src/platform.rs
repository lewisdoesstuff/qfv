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

/// Allocation grain: the Windows allocation granularity, and the alignment
/// and rounding [`HostAlloc`] promises.
const GRAIN: usize = 64 * 1024;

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

/// Allocates `len` bytes (rounded up to 64 KiB) at an address `>= min_addr`
/// for `VK_EXT_external_memory_host` import (e.g. `mips` slabs above
/// `victory-mem`'s `[0, 2^37)` page-table window). Windows: `VirtualAlloc2`
/// with `MEM_ADDRESS_REQUIREMENTS { LowestStartingAddress: min_addr }`.
/// Non-Windows: [`host_alloc`] (64 KiB aligned; caller checks address bounds).
pub fn host_alloc_above(len: usize, min_addr: u64) -> Result<HostAlloc> {
    imp::host_alloc_above(len, min_addr)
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

/// What WDDM's memory manager (VidMm) says of the card's own memory and of
/// this process's allocations in it: `D3DKMTQueryStatistics`, the figures of
/// Task Manager's "Dedicated GPU memory" and the only ones here that see a
/// **demotion**. `VK_EXT_memory_budget`'s heap usage and DXGI's
/// `CurrentUsage` count an allocation the same whether its bytes are on the
/// card or were moved to the PC's memory (playtest 12-23: usage under the
/// budget, `shared` flat, and every frame reading demoted memory over PCIe).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WddmResidency {
    /// The card's memory: its size, and the bytes resident in it by every
    /// process.
    pub segment_limit: u64,
    pub segment_resident: u64,
    /// Bytes ever evicted from it, by every process (since boot).
    pub segment_evicted: u64,
    /// This process's bytes in it.
    pub local: u64,
    /// This process's bytes in every other segment (the PC's memory the card
    /// reads over the bus): its system-memory allocations, and whatever of
    /// its card memory was demoted.
    pub elsewhere: u64,
}

/// [`WddmResidency`] for the card with this LUID; `None` on Linux, or when
/// the system refuses the query. A handful of system calls (~10 us): once a
/// second or so, never per frame.
pub fn wddm_residency(luid: [u8; 8]) -> Option<WddmResidency> {
    imp::wddm_residency(luid)
}

/// One segment's two query results (the segment's, this process's in it),
/// as the words of `D3DKMT_QUERYSTATISTICS_RESULT`.
type SegmentWords = (Option<[u64; 97]>, Option<[u64; 97]>);

/// [`WddmResidency`] from the raw words of every segment (d3dkmthk.h):
/// `SEGMENT_INFORMATION` = CommitLimit, BytesCommitted, BytesResident,
/// TotalBytesEvicted, two counts, Aperture; `PROCESS_SEGMENT_INFORMATION` =
/// BytesCommitted first. The card's memory is the largest segment that isn't
/// an aperture.
#[cfg_attr(not(windows), allow(dead_code))]
fn wddm_sum(all: &[SegmentWords]) -> Option<WddmResidency> {
    let card = |s: &[u64; 97]| s[5] as u32 == 0 && s[0] > 0;
    let (at, seg) = all
        .iter()
        .enumerate()
        .filter_map(|(i, (s, _))| s.as_ref().filter(|s| card(s)).map(|s| (i, s)))
        .max_by_key(|(_, s)| s[0])?;
    Some(WddmResidency {
        segment_limit: seg[0],
        segment_resident: seg[2],
        segment_evicted: seg[3],
        local: all[at].1?[0],
        elsewhere: all
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != at)
            .filter_map(|(_, (_, p))| p.map(|p| p[0]))
            .sum(),
    })
}

/// Sets a Win32 event (a title's `SetEventOnCompletion` handle, as an
/// integer; `submit`'s watcher). Linux has no title events: nothing.
pub fn set_event(handle: usize) {
    #[cfg(windows)]
    {
        // SAFETY: the title gave this handle for its completion wait and
        // keeps it open until the wait is done (D3D12's contract); setting a
        // closed one only fails.
        unsafe {
            windows_sys::Win32::System::Threading::SetEvent(
                handle as windows_sys::Win32::Foundation::HANDLE,
            )
        };
    }
    #[cfg(not(windows))]
    let _ = handle;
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
        imp::place(at, len, spare, tries, make)
    }
    #[cfg(not(windows))]
    {
        Err(Error::Unsupported(
            "placing memory at an address (Windows only)",
        ))
    }
}

/// A free address for `len` bytes (a multiple of 64 KiB) inside
/// `[lowest, highest)`: the base is 64 KiB aligned, the whole range
/// `[base, base + len)` lies in the window and is free address space now
/// (`VirtualQuery`), or `None` when no such range exists (the window is full,
/// or `len` is more than any free piece of it holds). Which of several
/// candidates is returned is not specified. Nothing is reserved: the caller
/// squeezes and places at once (`place`, class C's [`crate::mem::bar`]).
/// Windows only; `None` on Linux (no address-space map here), as `place`
/// is `Unsupported`. Package: WP-M10 (Q4, vk-mem's class C glue; built on
/// the private `free_ranges`).
pub fn target(len: u64, lowest: u64, highest: u64) -> Option<u64> {
    #[cfg(windows)]
    let free = imp::free_ranges(lowest, highest);
    #[cfg(not(windows))]
    let free = Vec::new();
    pick_target(&free, len, lowest, highest)
}

/// [`target`]'s choice over a list of free ranges `(base, size)` as
/// `free_ranges` reports them (64 KiB aligned, ascending; the first may begin
/// before `lowest`, as `VirtualQuery` rounds a region's base down). The
/// platform-neutral part, so Linux tests it: a candidate lies wholly inside
/// one free range *and* inside `[lowest, highest)`; its base is `lowest`
/// rounded up to 64 KiB at the least.
pub(crate) fn pick_target(free: &[(u64, u64)], len: u64, lowest: u64, highest: u64) -> Option<u64> {
    const G: u64 = GRAIN as u64;
    if len == 0 {
        return None;
    }
    free.iter().find_map(|&(base, size)| {
        let start = base.max(lowest).checked_next_multiple_of(G)?;
        let end = base.saturating_add(size).min(highest);
        (start.checked_add(len)? <= end).then_some(start)
    })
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
        let loader = ash::khr::win32_surface::Instance::new(entry, instance);
        let info = vk::Win32SurfaceCreateInfoKHR::default()
            .hinstance(window.hinstance as usize as _)
            .hwnd(window.hwnd as usize as _);
        // SAFETY: `entry` and `instance` are live (the caller holds them) and
        // `info` lives across the call. The window handles are the caller's;
        // they must outlive the surface, whose owner destroys it first.
        unsafe { loader.create_win32_surface(&info, None) }
            .map_err(|r| crate::error::Error::vk("vkCreateWin32SurfaceKHR", r))
    }

    pub fn host_alloc(len: usize, watch: bool) -> Result<HostAlloc> {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        // MEM_WRITE_WATCH (winnt.h value; not in windows-sys 0.61).
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        if len == 0 {
            return Err(crate::error::Error::Other("host_alloc: zero bytes".into()));
        }
        let len = len
            .checked_next_multiple_of(GRAIN)
            .ok_or(crate::error::Error::Exhausted("host address space"))?;
        let mut kind = MEM_RESERVE | MEM_COMMIT;
        if watch {
            kind |= MEM_WRITE_WATCH;
        }
        // SAFETY: a new region at no fixed address, `len` bytes, read-write.
        // The returned pointer is checked for null before any use.
        let p = unsafe { VirtualAlloc(std::ptr::null(), len, kind, PAGE_READWRITE) };
        if p.is_null() {
            return Err(crate::error::Error::Exhausted("host memory (VirtualAlloc)"));
        }
        Ok(HostAlloc {
            ptr: p.cast(),
            len,
            write_watch: watch,
        })
    }

    pub fn host_alloc_above(len: usize, min_addr: u64) -> Result<HostAlloc> {
        use windows_sys::Win32::System::Memory as mem;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        if len == 0 {
            return Err(crate::error::Error::Other(
                "host_alloc_above: zero bytes".into(),
            ));
        }
        let len = len
            .checked_next_multiple_of(GRAIN)
            .ok_or(crate::error::Error::Exhausted("host address space"))?;
        let mut requirements = mem::MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: min_addr as *mut std::ffi::c_void,
            HighestEndingAddress: std::ptr::null_mut(),
            Alignment: 0,
        };
        let mut parameter = mem::MEM_EXTENDED_PARAMETER::default();
        parameter.Anonymous1._bitfield = mem::MemExtendedParameterAddressRequirements as u64;
        parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
        // SAFETY: fresh private reservation+commit at an OS-chosen address
        // >= `min_addr`; `requirements` outlives the call; freed by `host_free`
        // (`VirtualFree(..., MEM_RELEASE)`).
        let p = unsafe {
            mem::VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                len,
                mem::MEM_RESERVE | mem::MEM_COMMIT,
                mem::PAGE_READWRITE,
                &mut parameter,
                1,
            )
        };
        if p.is_null() {
            return Err(crate::error::Error::Exhausted(
                "host memory above page window (VirtualAlloc2)",
            ));
        }
        Ok(HostAlloc {
            ptr: p.cast(),
            len,
            write_watch: false,
        })
    }

    pub fn host_free(a: HostAlloc) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        // SAFETY: `a.ptr` is the base of the region `host_alloc` reserved, and
        // `a` is consumed here, so the region is released once. MEM_RELEASE
        // takes size 0 (the whole region).
        let ok = unsafe { VirtualFree(a.ptr.cast(), 0, MEM_RELEASE) };
        debug_assert!(ok != 0, "VirtualFree failed");
    }

    use std::ffi::c_void;

    // dxgi.dll's one entry point we need; everything else is COM through
    // vtables (windows-sys has no DXGI). Vtable slots from dxgi1_4.h, counted
    // through IUnknown (3), IDXGIObject (4), IDXGIFactory (5), IDXGIFactory1
    // (2), IDXGIFactory2 (11), IDXGIFactory3 (1), IDXGIAdapter (3),
    // IDXGIAdapter1 (1), IDXGIAdapter2 (1), IDXGIAdapter3.
    #[link(name = "dxgi")]
    unsafe extern "system" {
        fn CreateDXGIFactory1(riid: *const Guid, factory: *mut *mut c_void) -> i32;
    }

    const IID_IDXGI_FACTORY4: Guid = Guid {
        data1: 0x1bc6_ea02,
        data2: 0xef36,
        data3: 0x464f,
        data4: [0xbf, 0x0c, 0x21, 0xca, 0x39, 0xe5, 0x16, 0x8a],
    };
    const IID_IDXGI_ADAPTER3: Guid = Guid {
        data1: 0x6459_67a4,
        data2: 0x1392,
        data3: 0x4310,
        data4: [0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd],
    };
    /// IUnknown::Release.
    const SLOT_RELEASE: usize = 2;
    /// IDXGIFactory4::EnumAdapterByLuid.
    const SLOT_ENUM_ADAPTER_BY_LUID: usize = 26;
    /// IDXGIAdapter3::QueryVideoMemoryInfo.
    const SLOT_QUERY_VIDEO_MEMORY_INFO: usize = 14;
    /// DXGI_MEMORY_SEGMENT_GROUP_LOCAL.
    const SEGMENT_GROUP_LOCAL: u32 = 0;

    #[repr(C)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    /// A LUID as DXGI takes it (by value).
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Luid {
        low: u32,
        high: i32,
    }

    /// `D3DKMT_QUERYSTATISTICS` on x64 (d3dkmthk.h, SDK 10.0.26100: 0x328
    /// bytes): the query's kind, the adapter, the process, the result union
    /// at 24 and the segment asked for at 0x320.
    #[repr(C, align(8))]
    struct QueryStatistics {
        ty: u32,
        luid: Luid,
        process: *mut c_void,
        result: [u64; 97],
        segment: u32,
        pad: u32,
    }
    const _: () = assert!(size_of::<QueryStatistics>() == 0x328);
    const _: () = assert!(std::mem::offset_of!(QueryStatistics, result) == 24);
    const _: () = assert!(std::mem::offset_of!(QueryStatistics, segment) == 0x320);

    const STATS_ADAPTER: u32 = 0;
    const STATS_SEGMENT: u32 = 3;
    const STATS_PROCESS_SEGMENT: u32 = 4;

    #[link(name = "gdi32", kind = "raw-dylib")]
    unsafe extern "system" {
        fn D3DKMTQueryStatistics(q: *mut QueryStatistics) -> i32;
    }

    /// One `D3DKMTQueryStatistics`: the result union's words.
    fn statistics(ty: u32, luid: Luid, segment: u32) -> Option<[u64; 97]> {
        let mut q = QueryStatistics {
            ty,
            luid,
            // The process queries need a handle; the others ignore it.
            // SAFETY: a pseudo handle, never closed.
            process: unsafe { windows_sys::Win32::System::Threading::GetCurrentProcess() },
            result: [0; 97],
            segment,
            pad: 0,
        };
        // SAFETY: `q` is a whole D3DKMT_QUERYSTATISTICS (the size is
        // asserted above) and outlives the call, which only fills `result`.
        (unsafe { D3DKMTQueryStatistics(&mut q) } >= 0).then_some(q.result)
    }

    pub fn wddm_residency(luid: [u8; 8]) -> Option<WddmResidency> {
        let luid = Luid {
            low: u32::from_le_bytes([luid[0], luid[1], luid[2], luid[3]]),
            high: i32::from_le_bytes([luid[4], luid[5], luid[6], luid[7]]),
        };
        // D3DKMT_QUERYSTATISTICS_ADAPTER_INFORMATION::NbSegments.
        let segments = (statistics(STATS_ADAPTER, luid, 0)?[0] as u32).min(32);
        let all: Vec<_> = (0..segments)
            .map(|i| {
                (
                    statistics(STATS_SEGMENT, luid, i),
                    statistics(STATS_PROCESS_SEGMENT, luid, i),
                )
            })
            .collect();
        super::wddm_sum(&all)
    }

    #[repr(C)]
    #[derive(Default)]
    struct VideoMemoryInfo {
        budget: u64,
        current_usage: u64,
        available_for_reservation: u64,
        current_reservation: u64,
    }

    type EnumAdapterByLuidFn =
        unsafe extern "system" fn(*mut c_void, Luid, *const Guid, *mut *mut c_void) -> i32;
    type QueryVideoMemoryInfoFn =
        unsafe extern "system" fn(*mut c_void, u32, u32, *mut VideoMemoryInfo) -> i32;
    type ReleaseFn = unsafe extern "system" fn(*mut c_void) -> u32;

    /// The method in vtable slot `index` of the COM object `obj`, as `F`.
    ///
    /// SAFETY: `obj` must be a live COM interface pointer, slot `index` must
    /// exist on that interface, and `F` must be the function type of that slot.
    unsafe fn method<F: Copy>(obj: *mut c_void, index: usize) -> F {
        // SAFETY: a COM object begins with a pointer to its vtable, and the
        // caller guarantees slot `index` exists in it.
        let slot = unsafe { *(*(obj as *const *const *const c_void)).add(index) };
        // SAFETY: `F` is a function pointer type, the same size as `slot`.
        unsafe { std::mem::transmute_copy::<*const c_void, F>(&slot) }
    }

    /// Releases one reference to `obj`.
    ///
    /// SAFETY: `obj` must be a live COM interface pointer that the caller
    /// will not use again.
    unsafe fn release(obj: *mut c_void) {
        // SAFETY: IUnknown::Release is slot 2 of every DXGI interface.
        let f: ReleaseFn = unsafe { method(obj, SLOT_RELEASE) };
        // SAFETY: `obj` is live and this is the last use of it.
        unsafe { f(obj) };
    }

    /// Top of the user address space (64 KiB aligned), as in victory-gpu's
    /// `squeeze.rs`.
    const TOP: u64 = 0x7FFF_FFFE_0000;

    /// Free ranges of the user address space in `[from, to)`, 64 KiB
    /// aligned, as `(base, size)`.
    pub(super) fn free_ranges(from: u64, to: u64) -> Vec<(u64, u64)> {
        use windows_sys::Win32::System::Memory::{
            MEM_FREE, MEMORY_BASIC_INFORMATION, VirtualQuery,
        };
        const G: u64 = GRAIN as u64;
        let mut out = Vec::new();
        let mut at = from;
        while at < to {
            // SAFETY: an all-zero MEMORY_BASIC_INFORMATION is a valid value
            // (plain integers and pointers).
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a plain query into a structure of ours, of the size we
            // pass; `at` need not be committed.
            let got = unsafe {
                VirtualQuery(
                    at as usize as *const std::ffi::c_void,
                    &mut info,
                    size_of::<MEMORY_BASIC_INFORMATION>(),
                )
            };
            if got == 0 || info.RegionSize == 0 {
                break;
            }
            let base = info.BaseAddress as usize as u64;
            let end = base.saturating_add(info.RegionSize as u64).min(to);
            if info.State == MEM_FREE {
                let b = (base + G - 1) & !(G - 1);
                let e = end & !(G - 1);
                if e > b {
                    out.push((b, e - b));
                }
            }
            at = base.saturating_add(info.RegionSize as u64);
        }
        out
    }

    /// Reserves `[base, base + size)`, halving on refusal (another thread
    /// may have taken part of it since the query). Pieces under `least` are
    /// left free.
    fn reserve(base: u64, size: u64, least: u64, kept: &mut Vec<usize>) {
        use windows_sys::Win32::System::Memory::{MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc};
        const G: u64 = GRAIN as u64;
        if size < least.max(G) {
            return;
        }
        // SAFETY: reserving free address space with no access; a refusal
        // returns null and changes nothing.
        let p = unsafe {
            VirtualAlloc(
                base as usize as *const std::ffi::c_void,
                size as usize,
                MEM_RESERVE,
                PAGE_NOACCESS,
            )
        };
        if !p.is_null() {
            kept.push(p as usize);
            return;
        }
        if size <= G {
            return;
        }
        let half = (size / 2).next_multiple_of(G);
        if half >= size {
            return;
        }
        reserve(base, half, least, kept);
        reserve(base + half, size - half, least, kept);
    }

    /// Reservations made by [`squeeze_sparing`], released when dropped.
    struct Squeezed {
        kept: Vec<usize>,
    }

    impl Drop for Squeezed {
        fn drop(&mut self) {
            use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
            for &p in &self.kept {
                // SAFETY: `p` is the base of a reservation `reserve` made and
                // nothing else frees; MEM_RELEASE takes size 0.
                unsafe { VirtualFree(p as *mut std::ffi::c_void, 0, MEM_RELEASE) };
            }
        }
    }

    /// Reserves every free range that could hold `least` bytes, except the
    /// hole `[at, at + len)`; the pieces beside the hole are reserved
    /// whatever their size (else the mapping could start just before it).
    /// `spare` bytes (less than `len`) stay free at the start of the first
    /// free range away from the hole that has room for them: too small for
    /// the mapping, room for what the driver needs while it makes the memory
    /// (probe Q1: without them the card's first reads stall ~230 ms).
    fn squeeze_sparing(at: u64, len: u64, least: u64, spare: u64) -> Squeezed {
        const G: u64 = GRAIN as u64;
        let mut spare = spare.next_multiple_of(G);
        let mut kept = Vec::new();
        let (hb, he) = (at, at + len);
        for (b, s) in free_ranges(G, TOP) {
            let e = b + s;
            let holds_hole = hb < e && he > b;
            if s < least && !holds_hole {
                continue;
            }
            if !holds_hole {
                if spare > 0 && s > spare + G {
                    reserve(b + spare, s - spare, G, &mut kept);
                    spare = 0;
                } else {
                    reserve(b, s, least, &mut kept);
                }
            } else {
                if hb > b {
                    reserve(b, hb - b, G, &mut kept);
                }
                if e > he {
                    reserve(he, e - he, G, &mut kept);
                }
            }
        }
        Squeezed { kept }
    }

    pub fn place<T>(
        at: u64,
        len: u64,
        spare: u64,
        tries: u32,
        make: &mut dyn FnMut() -> Result<(T, u64)>,
    ) -> Result<T> {
        const G: u64 = GRAIN as u64;
        if at % G != 0 || len == 0 || len % G != 0 || at.checked_add(len).is_none_or(|e| e > TOP) {
            return Err(crate::error::Error::Other(format!(
                "place: {at:#x} + {len:#x} is not a 64 KiB aligned range of the user address space"
            )));
        }
        let squeezed = squeeze_sparing(at, len, len, spare.min(len.saturating_sub(G)));
        // Results that landed elsewhere: kept (their addresses stay taken)
        // until the squeeze is gone, then dropped.
        let mut aside = Vec::new();
        let mut outcome = Err(crate::error::Error::Unsupported(
            "memory did not land at the requested address",
        ));
        for _ in 0..tries {
            match make() {
                Ok((x, p)) if p == at => {
                    outcome = Ok(x);
                    break;
                }
                Ok((x, _)) => aside.push(x),
                Err(e) => {
                    outcome = Err(e);
                    break;
                }
            }
        }
        drop(squeezed);
        drop(aside);
        outcome
    }

    pub fn os_budget(luid: [u8; 8]) -> Option<OsBudget> {
        let luid = Luid {
            low: u32::from_le_bytes([luid[0], luid[1], luid[2], luid[3]]),
            high: i32::from_le_bytes([luid[4], luid[5], luid[6], luid[7]]),
        };
        let mut factory: *mut c_void = std::ptr::null_mut();
        // SAFETY: the IID is a static, and `factory` is a valid out pointer.
        let hr = unsafe { CreateDXGIFactory1(&IID_IDXGI_FACTORY4, &mut factory) };
        if hr < 0 || factory.is_null() {
            return None;
        }
        let mut adapter: *mut c_void = std::ptr::null_mut();
        // SAFETY: `factory` is live (created above, released below). The
        // slot and its signature are IDXGIFactory4::EnumAdapterByLuid's.
        let hr = unsafe {
            let f: EnumAdapterByLuidFn = method(factory, SLOT_ENUM_ADAPTER_BY_LUID);
            f(factory, luid, &IID_IDXGI_ADAPTER3, &mut adapter)
        };
        // SAFETY: our reference to the factory; not used after this.
        unsafe { release(factory) };
        if hr < 0 || adapter.is_null() {
            return None;
        }
        let mut info = VideoMemoryInfo::default();
        // SAFETY: `adapter` is a live IDXGIAdapter3 (from EnumAdapterByLuid
        // with its IID). Node 0 is this adapter's own node; `info` is a valid
        // out pointer.
        let hr = unsafe {
            let f: QueryVideoMemoryInfoFn = method(adapter, SLOT_QUERY_VIDEO_MEMORY_INFO);
            f(adapter, 0, SEGMENT_GROUP_LOCAL, &mut info)
        };
        // SAFETY: our reference to the adapter; not used after this.
        unsafe { release(adapter) };
        if hr < 0 {
            return None;
        }
        Some(OsBudget {
            budget: info.budget,
            usage: info.current_usage,
        })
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
        use std::alloc::{Layout, alloc_zeroed};
        // Linux has no write watch: the request is ignored, and `write_watch`
        // says so.
        let _ = watch;
        if len == 0 {
            return Err(Error::Other("host_alloc: zero bytes".into()));
        }
        let len = len
            .checked_next_multiple_of(GRAIN)
            .ok_or(Error::Exhausted("host address space"))?;
        let layout = Layout::from_size_align(len, GRAIN)
            .map_err(|_| Error::Exhausted("host address space"))?;
        // SAFETY: `layout` has a nonzero size (`len` >= 1 after rounding) and
        // a power-of-two alignment. The pointer is checked for null below.
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(Error::Exhausted("host memory"));
        }
        Ok(HostAlloc {
            ptr,
            len,
            write_watch: false,
        })
    }

    pub fn host_alloc_above(len: usize, _min_addr: u64) -> Result<HostAlloc> {
        host_alloc(len, false)
    }

    pub fn host_free(a: HostAlloc) {
        use std::alloc::{Layout, dealloc};
        // `host_alloc` rounded `a.len` to GRAIN, so this is the layout it used.
        let layout = Layout::from_size_align(a.len, GRAIN)
            .expect("host_free: layout that host_alloc accepted");
        // SAFETY: `a.ptr` came from `alloc_zeroed` with this same layout, and
        // `a` is consumed here, so it is freed once.
        unsafe { dealloc(a.ptr, layout) };
    }

    pub fn os_budget(_: [u8; 8]) -> Option<OsBudget> {
        None
    }

    pub fn wddm_residency(_: [u8; 8]) -> Option<WddmResidency> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GRAIN: usize = 64 * 1024;

    #[test]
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
    fn vk_cpu_host_alloc_refuses_zero_bytes() {
        assert!(host_alloc(0, false).is_err());
        assert!(host_alloc(0, true).is_err());
    }

    const G: u64 = 64 * 1024;
    const MIB: u64 = 1 << 20;

    /// `target`'s choice is a 64 KiB aligned base whose whole range lies in
    /// one free range and in the window (the platform-neutral part).
    #[test]
    fn vk_cpu_pick_target_gives_an_aligned_range_inside_one_free_range() {
        let free = [(MIB, 64 * MIB)];
        let t = pick_target(&free, 4 * MIB, 0, 1 << 40).unwrap();
        assert_eq!(t % G, 0);
        assert!(t >= MIB && t + 4 * MIB <= 65 * MIB, "{t:#x}");
        // Exactly the free range fits; a byte-granule more does not.
        assert_eq!(pick_target(&free, 64 * MIB, 0, 1 << 40), Some(MIB));
        assert_eq!(pick_target(&free, 64 * MIB + G, 0, 1 << 40), None);
        // Two free ranges with a taken gap between: a range never spans it.
        let gap = [(0, 3 * MIB), (4 * MIB, 3 * MIB)];
        assert_eq!(pick_target(&gap, 4 * MIB, 0, 1 << 40), None);
        let t = pick_target(&gap, 2 * MIB, 0, 1 << 40).unwrap();
        assert!(t + 2 * MIB <= 3 * MIB || (t >= 4 * MIB && t + 2 * MIB <= 7 * MIB));
        // Nothing free at all.
        assert_eq!(pick_target(&[], G, 0, 1 << 40), None);
    }

    /// The window clips the free ranges, at both ends (`highest` exclusive),
    /// including a first free range that begins below `lowest`.
    #[test]
    fn vk_cpu_pick_target_stays_inside_the_window() {
        let free = [(0, 256 * MIB)];
        let (lo, hi) = (32 * MIB, 40 * MIB);
        let t = pick_target(&free, 4 * MIB, lo, hi).unwrap();
        assert!(t >= lo && t + 4 * MIB <= hi, "{t:#x}");
        // Exactly the window; one granule more than the window.
        assert_eq!(pick_target(&free, 8 * MIB, lo, hi), Some(lo));
        assert_eq!(pick_target(&free, 8 * MIB + G, lo, hi), None);
        // `lowest` off the grain rounds up; the result is still inside.
        let t = pick_target(&free, 4 * MIB, lo + 0x1000, hi).unwrap();
        assert!(
            t % G == 0 && t >= lo + 0x1000 && t + 4 * MIB <= hi,
            "{t:#x}"
        );
        // Free space only outside the window is no help.
        let outside = [(0, 8 * MIB), (100 * MIB, 8 * MIB)];
        assert_eq!(pick_target(&outside, G, lo, hi), None);
        // Free space only partly inside: just the inside part counts.
        let edge = [(30 * MIB, 4 * MIB), (39 * MIB, 4 * MIB)];
        assert_eq!(pick_target(&edge, 2 * MIB, lo, hi), Some(32 * MIB));
        assert_eq!(pick_target(&edge, 3 * MIB, lo, hi), None);
    }

    /// The real address space (Windows): a hole we hold half of. The result
    /// is aligned, in the window, and really free (we reserve it); a window
    /// we hold entirely is full (`None`); `len` over what is free is `None`.
    #[cfg(windows)]
    #[test]
    fn vk_cpu_target_is_free_aligned_inside_the_window_or_none() {
        use windows_sys::Win32::System::Memory::{
            MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
        };
        let reserve = |at: u64, len: u64| -> u64 {
            // SAFETY: reserving address space with no access; null on refusal.
            let p = unsafe {
                VirtualAlloc(
                    at as usize as *const _,
                    len as usize,
                    MEM_RESERVE,
                    PAGE_NOACCESS,
                )
            };
            p as usize as u64
        };
        let release = |p: u64| {
            // SAFETY: the base of a reservation made above.
            unsafe { VirtualFree(p as usize as *mut _, 0, MEM_RELEASE) };
        };
        // A free hole of 128 MiB, found by reserving and releasing.
        let hole = reserve(0, 128 * MIB);
        assert_ne!(hole, 0);
        release(hole);
        // Hold its first half; the second half is the only free part.
        let held = reserve(hole, 64 * MIB);
        assert_eq!(held, hole, "the hole was taken meanwhile");
        let (lo, hi) = (hole, hole + 128 * MIB);
        let t = target(16 * MIB, lo, hi).expect("free space in the second half");
        assert_eq!(t % G, 0);
        assert!(t >= hole + 64 * MIB && t + 16 * MIB <= hi, "{t:#x}");
        // Really free: reserving exactly there works.
        let got = reserve(t, 16 * MIB);
        assert_eq!(got, t);
        release(got);
        // The window we hold entirely is full; so is one too small for len.
        assert_eq!(target(G, hole, hole + 64 * MIB), None);
        assert_eq!(target(96 * MIB, lo, hi), None, "only 64 MiB is free");
        release(held);
    }

    /// Linux has no address-space map: `None`, as `place` is `Unsupported`.
    #[cfg(not(windows))]
    #[test]
    fn vk_cpu_target_is_none_without_an_address_space_map() {
        assert_eq!(target(4 * MIB, 0, 1 << 40), None);
    }

    /// Windows: write watch is on when asked, and sees exactly the pages
    /// written. Linux: there is none; `write_watch` says so.
    #[test]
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
