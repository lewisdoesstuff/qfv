//! `xmem.dll`: console memory, served from host memory. The GPU side works
//! from CPU addresses (unified memory), so memory types and bandwidth
//! classes change nothing here; what constrains addresses (alignment,
//! 2 MiB pages, address-bit limits) is honoured.
#![allow(non_snake_case)]
// Title code calls these through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc, dealloc};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

use victory_gpu::title_timeline::{self, Title};
use victory_mem::PhysPage;
use victory_mem::ceiling::{self, AtCeiling, Ceiling, at_ceiling};
use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_COMMITMENT_LIMIT, HANDLE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER, MEM_FREE,
    MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE,
    MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile3,
    MemExtendedParameterAddressRequirements, PAGE_NOACCESS, PAGE_READWRITE, SEC_COMMIT,
    SEC_RESERVE, UnmapViewOfFile2, VirtualAlloc, VirtualAlloc2, VirtualFree, VirtualQueryEx,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32GetPerformanceInfo, K32GetProcessMemoryInfo, PERFORMANCE_INFORMATION,
    PROCESS_MEMORY_COUNTERS,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;
use windows_sys::core::BOOL;

use crate::{HleModule, hle_export};

// The vk backend's memory engine: feed, guards, fault handler (WP-M7).
mod engine;
// The title's statements of final ranges (streamed chunks, the write-combined heap).
pub mod finals;
// Hybrid No-UMA Layer B3/B4: private VirtualAlloc2 slabs for Class-B geometry.
pub mod hybrid_geom;
// The title's 2 MiB pages, served as such.
pub(crate) mod large;
mod ring;
// Capture and replay of title memory's shape (`victory_gpu::trace`).
pub mod trace;

const MIB: usize = 1 << 20;

/// Whether we run under Wine (its ntdll exports `wine_get_version`).
pub(crate) fn on_wine() -> bool {
    static WINE: LazyLock<bool> = LazyLock::new(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: plain lookups in ntdll, always loaded.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    });
    *WINE
}

/// Standard memory the title has handed to the system.
static TRANSFERRED: AtomicUsize = AtomicUsize::new(0);

/// Pre-reserved contiguous placeholder below 4 GiB so host/Vulkan init (e.g.
/// a 700+ MB pipeline cache blob or 2.2 GB ReBAR Class C mapping) cannot
/// fragment low 4 GiB VA before the title requests its 185 MiB 32-bit heap.
static LOW_32BIT_RESERVE: Mutex<Option<(usize, usize)>> = Mutex::new(None);

/// Reserves a contiguous placeholder below 4 GiB at process startup (zero
/// commit / zero RAM), held until an `ADDRESS_32BIT` allocation needs it.
pub fn pre_reserve_low_32bit() {
    let mut slot = LOW_32BIT_RESERVE.lock().unwrap_or_else(|e| e.into_inner());
    if slot.is_some() {
        return;
    }
    for mb in [256usize, 200] {
        let size = mb * MIB;
        let mut req = MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: std::ptr::null_mut(),
            HighestEndingAddress: u32::MAX as *mut c_void,
            Alignment: 0,
        };
        let mut param = MEM_EXTENDED_PARAMETER::default();
        param.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
        param.Anonymous2.Pointer = (&raw mut req).cast();
        // SAFETY: reserving an unbacked placeholder below 4 GiB; `req` outlives the call.
        let at = unsafe {
            VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null_mut(),
                size,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                &raw mut param,
                1,
            )
        };
        if !at.is_null() {
            tracing::info!(
                at = format_args!("{at:p}"),
                mb,
                "xmem: pre-reserved low 32-bit VA"
            );
            *slot = Some((at as usize, size));
            return;
        }
    }
    tracing::warn!("xmem: could not pre-reserve low 32-bit VA at startup");
}

/// The free parts of the vk pool window `[2^34, 2^37)` held at start-up as
/// placeholders (`pre_reserve_window`), half-open and sorted. The title's
/// placeholders are carved out of them (`window_take`).
static WINDOW_RESERVE: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// Windows' allocation granularity: reservations start on it.
const GRANULE: usize = 64 << 10;

/// Main 12-12 (a tester's 4080 PC, Discord running): something in the
/// process took address space in `[64 GiB, 128 GiB)` before the title
/// asked, so its third pool placeholder (6.1 GB) found no room in the vk
/// pool window and the title stopped on its own breakpoint at start-up.
/// Under vk the window's free parts are held from the start, before images,
/// Vulkan or injected overlays load, and the title's placeholders are carved
/// out of them (lowest address first, as Windows placed them before).
/// Opt-in: `VICTORY_VK_WINDOW_RESERVE=1`.
pub fn pre_reserve_window() {
    // Off unless `VICTORY_VK_WINDOW_RESERVE=1` (main 12-12: on by default it moved
    // other start-up allocations down into [4 GiB, 16 GiB) on this PC, so a small
    // title block took 0x100000000 and uploads of title textures there crashed;
    // runs 2182/2183).
    if !std::env::var("VICTORY_VK_WINDOW_RESERVE").is_ok_and(|v| v == "1") {
        return;
    }
    let Some((lo, hi)) = victory_gpu::vk_placeholder_window(1 << 32, (1usize << 40) - 1) else {
        return;
    };
    let (start, end) = (lo, hi + 1);
    let mut held = WINDOW_RESERVE.lock().unwrap_or_else(|e| e.into_inner());
    if !held.is_empty() {
        return;
    }
    let mut at = start;
    let mut taken = 0usize;
    while at < end {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of our own process into a local.
        let got = unsafe {
            VirtualQueryEx(
                GetCurrentProcess(),
                at as *const c_void,
                &raw mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if got == 0 {
            break;
        }
        let region_end = (info.BaseAddress as usize + info.RegionSize).min(end);
        if info.State == MEM_FREE {
            let s = at.next_multiple_of(GRANULE);
            let e = region_end / GRANULE * GRANULE;
            if e > s {
                // SAFETY: an unbacked placeholder over free address space.
                let p = unsafe {
                    VirtualAlloc2(
                        GetCurrentProcess(),
                        s as *mut c_void,
                        e - s,
                        MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                        PAGE_NOACCESS,
                        std::ptr::null_mut(),
                        0,
                    )
                };
                if p as usize == s {
                    held.push((s, e));
                    taken += e - s;
                }
            }
        }
        at = region_end;
    }
    tracing::info!(
        parts = held.len(),
        gb = taken >> 30,
        window_gb = (end - start) >> 30,
        "xmem: the vk pool window's free address space held for the title's placeholders (VICTORY_VK_WINDOW_RESERVE)"
    );
}

/// An address of `size` bytes (aligned to `align`, inside `[lowest,
/// highest]`) carved out of the held window and given back to Windows, for
/// the caller to reserve at once; `None` if no held part fits.
fn window_take(size: usize, align: usize, lowest: usize, highest: usize) -> Option<usize> {
    let align = align.max(GRANULE);
    let size = size.next_multiple_of(GRANULE);
    let mut held = WINDOW_RESERVE.lock().unwrap_or_else(|e| e.into_inner());
    for i in 0..held.len() {
        let (s, e) = held[i];
        let at = s.max(lowest).next_multiple_of(align);
        let Some(last) = at.checked_add(size) else {
            continue;
        };
        if last > e || last - 1 > highest {
            continue;
        }
        // SAFETY: `[s, e)` is one placeholder of ours; each split keeps both
        // parts placeholders, then the carved part is released.
        let ok = unsafe {
            (s == at
                || VirtualFree(
                    s as *mut c_void,
                    at - s,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                ) != 0)
                && (last == e
                    || VirtualFree(
                        at as *mut c_void,
                        size,
                        MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                    ) != 0)
                && VirtualFree(at as *mut c_void, 0, MEM_RELEASE) != 0
        };
        if !ok {
            tracing::warn!(
                at = format_args!("{at:#x}"),
                size,
                "xmem: a part of the held vk pool window could not be split off; left to Windows"
            );
            return None;
        }
        let mut rest = Vec::with_capacity(2);
        if s < at {
            rest.push((s, at));
        }
        if last < e {
            rest.push((last, e));
        }
        held.splice(i..=i, rest);
        return Some(at);
    }
    None
}

/// The free address space held right after the title's last pool
/// placeholder Windows placed (`hold_ahead`), half-open: the title's next
/// placeholders are carved from its start (`ahead_take`).
static AHEAD: Mutex<Option<(usize, usize)>> = Mutex::new(None);

/// Main 12-12 (a tester's 4080 PC): the title's first two pool placeholders
/// (24 GiB each) found room at 16 and 40 GiB, but between them and its third
/// (6.1 GB, ~3.6 s of Vulkan and service start-up later) something took the
/// pool window above 64 GiB, so the third found none and the title stopped
/// on its own breakpoint. Holding the whole window from the start
/// (`pre_reserve_window`) moved other start-up allocations on this PC, so
/// only the space right after each placeholder Windows placed is held:
/// `VICTORY_VK_WINDOW_AHEAD_MB` (10 GiB by default, enough for the title's
/// third and fourth, 6.1 + 3.6 GB, which land there on this PC anyway;
/// 0 = off).
fn ahead_bytes() -> usize {
    static BYTES: LazyLock<usize> = LazyLock::new(|| {
        std::env::var("VICTORY_VK_WINDOW_AHEAD_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(10 << 10)
            << 20
    });
    *BYTES
}

/// A held remainder smaller than this is given back after a carve.
const AHEAD_KEEP_MIN: usize = 1 << 30;

/// Gives the whole held block back (no-op without one).
fn ahead_release(held: &mut Option<(usize, usize)>, why: &str) {
    if let Some((s, e)) = held.take() {
        // SAFETY: `[s, e)` is one placeholder of ours, nothing mapped in it.
        unsafe {
            VirtualFree(s as *mut c_void, 0, MEM_RELEASE);
        }
        tracing::info!(
            at = format_args!("{s:#x}"),
            mb = (e - s) >> 20,
            why,
            "xmem: the address space held after a pool placeholder given back"
        );
    }
}

/// `size` bytes (aligned to `align`) carved from the start of the held block
/// and given back to Windows, for the caller to reserve at once. A request
/// that does not fit there gives the whole block back first, so Windows places
/// it as it would have without the hold; `None` then (or without a held block).
fn ahead_take(size: usize, align: usize, lowest: usize, highest: usize) -> Option<usize> {
    let mut held = AHEAD.lock().unwrap_or_else(|e| e.into_inner());
    let (s, e) = (*held)?;
    let align = align.max(GRANULE);
    let size = size.next_multiple_of(GRANULE);
    let at = s.max(lowest).next_multiple_of(align);
    let Some(last) = at.checked_add(size) else {
        ahead_release(&mut held, "a placeholder that does not fit it");
        return None;
    };
    if last > e || last - 1 > highest {
        ahead_release(&mut held, "a placeholder that does not fit it");
        return None;
    }
    // SAFETY: `[s, e)` is one placeholder of ours: split out `[s, at)` (if an
    // alignment prefix is needed) and `[at, last)` (both parts stay
    // placeholders), then release the prefix (if any) and the carved part.
    if s < at {
        let split_prefix = unsafe {
            VirtualFree(
                s as *mut c_void,
                at - s,
                MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            ) != 0
        };
        if !split_prefix {
            tracing::warn!(
                at = format_args!("{at:#x}"),
                size,
                "xmem: the held space after a pool placeholder could not be split for alignment; given back whole"
            );
            ahead_release(&mut held, "alignment split refused");
            return None;
        }
        unsafe {
            VirtualFree(s as *mut c_void, 0, MEM_RELEASE);
        }
        *held = Some((at, e));
    }
    let split = last == e
        || unsafe {
            VirtualFree(
                at as *mut c_void,
                size,
                MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            ) != 0
        };
    if !split {
        tracing::warn!(
            at = format_args!("{at:#x}"),
            size,
            "xmem: the held space after a pool placeholder could not be split; given back whole"
        );
        ahead_release(&mut held, "split refused");
        return None;
    }
    // SAFETY: `[at, last)` is now a placeholder of its own.
    unsafe {
        VirtualFree(at as *mut c_void, 0, MEM_RELEASE);
    }
    *held = (last < e).then_some((last, e));
    if e - last < AHEAD_KEEP_MIN {
        ahead_release(&mut held, "the rest is small");
    }
    Some(at)
}

/// Holds up to [`ahead_bytes`] of free address space from `from` (inside
/// the window, up to `highest`) as a placeholder, unless a block is held.
fn hold_ahead(from: usize, highest: usize) {
    let bytes = ahead_bytes();
    if bytes == 0 {
        return;
    }
    let mut held = AHEAD.lock().unwrap_or_else(|e| e.into_inner());
    if held.is_some() {
        return;
    }
    let s = from.next_multiple_of(GRANULE);
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a query of our own process into a local.
    let got = unsafe {
        VirtualQueryEx(
            GetCurrentProcess(),
            s as *const c_void,
            &raw mut info,
            size_of::<MEMORY_BASIC_INFORMATION>(),
        )
    };
    if got == 0 || info.State != MEM_FREE {
        return;
    }
    let free_end = info.BaseAddress as usize + info.RegionSize;
    let e = free_end
        .min(s.saturating_add(bytes))
        .min(highest.saturating_add(1))
        / GRANULE
        * GRANULE;
    if e <= s {
        return;
    }
    // SAFETY: an unbacked placeholder over free address space.
    let p = unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            s as *mut c_void,
            e - s,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            std::ptr::null_mut(),
            0,
        )
    };
    if p as usize == s {
        *held = Some((s, e));
        tracing::info!(
            at = format_args!("{s:#x}"),
            mb = (e - s) >> 20,
            "xmem: the address space after a pool placeholder held for the title's next ones (VICTORY_VK_WINDOW_AHEAD_MB)"
        );
    }
}

/// What holds the vk pool window, for the log when a placeholder found no
/// room in it: the regions that are not free, largest first.
fn log_window_users() {
    let Some((lo, hi)) = victory_gpu::vk_placeholder_window(1 << 32, (1usize << 40) - 1) else {
        return;
    };
    let mut regions: Vec<(usize, usize, u32, u32)> = Vec::new();
    let mut at = lo;
    while at <= hi {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of our own process into a local.
        let got = unsafe {
            VirtualQueryEx(
                GetCurrentProcess(),
                at as *const c_void,
                &raw mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if got == 0 || info.RegionSize == 0 {
            break;
        }
        if info.State != MEM_FREE {
            regions.push((
                info.AllocationBase as usize,
                info.RegionSize,
                info.State,
                info.Type,
            ));
        }
        at = info.BaseAddress as usize + info.RegionSize;
    }
    let held: Vec<(usize, usize)> = WINDOW_RESERVE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    regions.sort_by_key(|r| std::cmp::Reverse(r.1));
    for (base, len, state, ty) in regions.iter().take(24) {
        let ours = held.iter().any(|&(s, e)| *base >= s && *base < e);
        tracing::warn!(
            allocation_base = format_args!("{base:#x}"),
            mb = len >> 20,
            state = format_args!("{state:#x}"),
            kind = format_args!("{ty:#x}"),
            held_window = ours,
            "xmem: the vk pool window is held here"
        );
    }
}

// Console additions to the host's flags.
/// 2 MiB pages; the host reads this bit as large pages, which need a
/// privilege.
const PAGES_2M: u32 = 0x2000_0000;
/// With `PAGES_2M`: 64 KiB pages; the host reads it as AWE memory.
const PAGES_64K_BIT: u32 = 0x40_0000;
const PAGES_64K: u32 = PAGES_2M | PAGES_64K_BIT;
/// The host's protection constants and `PAGE_GUARD`. Above them the console
/// adds GPU access bits (0x800-0x40000). Write-combining and uncached are
/// dropped too: our GPU side reads this memory through the CPU.
const HOST_PROTECTION: u32 = 0x1ff;
/// XMem flags of memory both processors reach: all of ours.
const GRAPHICS: u64 = 3;
/// XMem flag bit of 32-bit graphics memory.
const ADDRESS_32BIT: u64 = 4;
/// The host's write watching (not in windows-sys' memory module).
const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// The addresses XMem `flags` allow, first and last: the low 4 GiB for
/// 32-bit memory; else from 4 GiB (kept for 32-bit requests, which the
/// title's big pools would otherwise crowd out) up to 46 down to 40 bits
/// from the field at bit 12, or 40 bits without one: the console keeps
/// title memory there, and its ray-tracing structures must be (
/// the title's BVH builder refuses one above; the title asks for its GPU heap
/// with no field). Decision 0001.
fn address_range(flags: u64) -> (usize, usize) {
    let bits = match (flags & ADDRESS_32BIT, flags >> 12 & 7) {
        (0, 0) => 40,
        (0, field) => 47 - field,
        _ => return (0, u32::MAX as usize),
    };
    (1 << 32, (1 << bits) - 1)
}

pub extern "system" fn XMemVirtualAlloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
) -> *mut c_void {
    let at = virtual_alloc(
        base,
        size,
        kind,
        flags,
        protect,
        victory_gpu::title_memory_committed,
    );
    trace::virtual_alloc(base as usize, size, kind, flags, protect, at as usize);
    at
}

fn virtual_alloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
    on_commit: impl FnOnce(usize, usize),
) -> *mut c_void {
    // As the title asked, for the GPU side (the class of the memory's home
    // on the card).
    let (asked_kind, asked_protect) = (kind, protect);
    let (mut lowest, mut highest) = address_range(flags);
    // A placeholder is reserved in the sparse
    // pool's window (`[2^34, 2^37)`): its class B home is its offset there.
    let mut in_window = false;
    if kind & PAGES_64K == PAGES_64K
        && kind & MEM_COMMIT == 0
        && let Some(window) = victory_gpu::vk_placeholder_window(lowest, highest)
    {
        (lowest, highest) = window;
        in_window = true;
    }
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: lowest as *mut c_void,
        HighestEndingAddress: highest as *mut c_void,
        Alignment: if kind & (PAGES_2M | PAGES_64K_BIT) == PAGES_2M {
            2 * MIB
        } else {
            0
        },
    };
    let mut protect = match protect & HOST_PROTECTION {
        0 => PAGE_NOACCESS,
        p => p,
    };
    // A reservation of 64 KiB pages takes physical pages later
    // (`XMemMapPhysicalPages`); on the host only a placeholder can.
    // shortcut: committing part of such a reservation later would fail
    // (the title's 23 calls never do); replace that part of the
    // placeholder then.
    let placeholder = kind & PAGES_64K == PAGES_64K && kind & MEM_COMMIT == 0;
    if placeholder {
        if kind & MEM_REPLACE_PLACEHOLDER != 0 {
            tracing::info!(
                at = format_args!("{:#x}", base as usize),
                size,
                mb = size >> 20,
                protect = format_args!("{asked_protect:#x}"),
                "xmem: placeholder split"
            );
            // Stage 1's P-C (`VICTORY_RING_HOME`): the title's 0x8404 ring,
            // split off a placeholder, becomes an arena shared with the card
            // at its address.
            if ring::ring_split(asked_protect, size) {
                ring::carve_ring(base as usize, size, asked_protect);
            } else if ring::wc_split(base as usize, asked_protect, size) {
                ring::carve_wc_bar(base as usize, size, asked_protect);
            } else if ring::cached_split(base as usize, asked_protect, size) {
                ring::carve_cached_inplace(base as usize, size, asked_protect);
            }
            // Part of a placeholder the title split: it stays one.
            return base;
        }
        protect = PAGE_NOACCESS;
    }
    let mut kind = kind & !(PAGES_2M | PAGES_64K_BIT);
    if placeholder {
        kind |= MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
    }
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // Address requirements apply to reservations at an address of our choice.
    let constrained = base.is_null();
    if constrained {
        kind |= MEM_RESERVE;
        // The GPU side copies only the pages the title wrote since its last
        // copy (`victory_gpu`, decision 0007); placeholders cannot be
        // watched (their physical-page views are copied whole).
        if kind & MEM_RESERVE_PLACEHOLDER == 0 {
            kind |= MEM_WRITE_WATCH;
        }
    }
    // The replay (`trace`): the address the capture got, freed of the
    // replay's guard over it; the reservation is made there, as it was.
    let forced = if constrained {
        trace::take_forced()
    } else {
        None
    };
    if let Some(f) = forced {
        trace::release_guard(f);
        (lowest, highest) = (f, f + size);
    }
    // DLSS's start may hold the title's window (CUDA's reservations,
    // `victory_gpu::streamline::window`): wait here (after `vk_placeholder_window`
    // and placeholder-split hooks, which may initialise `backend::vk()` and
    // trigger Streamline's hand-over fence on the same thread).
    let _open = victory_gpu::streamline::window::wait_open();
    // SAFETY: the title's own arguments, cleaned of console bits; the
    // parameter points at `requirements`, which outlives the call.
    let allocate = |parameter: &mut MEM_EXTENDED_PARAMETER| unsafe {
        if let Some(f) = forced {
            return VirtualAlloc2(
                GetCurrentProcess(),
                f as *mut c_void,
                size,
                kind,
                protect,
                std::ptr::null_mut(),
                0,
            );
        }
        VirtualAlloc2(
            GetCurrentProcess(),
            base,
            size,
            kind,
            protect,
            if constrained {
                parameter
            } else {
                std::ptr::null_mut()
            },
            constrained.into(),
        )
    };
    // Step 2 (`victory_gpu::vram_home_reserve`, `VICTORY_VRAM_HOME`): class
    // C, reserved and committed at once at an address of our choosing, is
    // a GPU_UPLOAD heap mapped there (the card's memory); if it is not
    // placed, as before.
    let mut at =
        if constrained && !placeholder && victory_gpu::vram_home_class_c(asked_protect, asked_kind)
        {
            victory_gpu::vram_home_reserve(size, lowest, highest)
                .map_or(std::ptr::null_mut(), |a| a as *mut c_void)
        } else {
            std::ptr::null_mut()
        };
    // H32: memory the runtime maps there itself (its frees are not the
    // title's `VirtualFree`): never a tracked title region.
    let vram_home = !at.is_null();
    // A placeholder in the vk pool window: carved out of the space held
    // after the title's last one (`hold_ahead`), then reserved there at once.
    let mut from_ahead = false;
    if at.is_null()
        && constrained
        && placeholder
        && in_window
        && forced.is_none()
        && let Some(w) = ahead_take(size, requirements.Alignment, lowest, highest)
    {
        // SAFETY: the title's arguments at an address just given back.
        at = unsafe {
            VirtualAlloc2(
                GetCurrentProcess(),
                w as *mut c_void,
                size,
                kind,
                protect,
                std::ptr::null_mut(),
                0,
            )
        };
        from_ahead = !at.is_null();
        if at.is_null() {
            tracing::warn!(
                at = format_args!("{w:#x}"),
                size,
                "xmem: a placeholder's address after the last one was taken before it was reserved; left to Windows"
            );
        }
    }
    // A placeholder in the vk pool window: carved out of the window held at
    // start-up (`pre_reserve_window`), then reserved there at once.
    if at.is_null()
        && constrained
        && placeholder
        && forced.is_none()
        && let Some(w) = window_take(size, requirements.Alignment, lowest, highest)
    {
        // SAFETY: the title's arguments at an address just given back.
        at = unsafe {
            VirtualAlloc2(
                GetCurrentProcess(),
                w as *mut c_void,
                size,
                kind,
                protect,
                std::ptr::null_mut(),
                0,
            )
        };
        if at.is_null() {
            tracing::warn!(
                at = format_args!("{w:#x}"),
                size,
                "xmem: a placeholder's carved address was taken before it was reserved; left to Windows"
            );
        }
    }
    // A pool asked for in 2 MiB pages, in 2 MiB pages of the host's.
    if at.is_null() && constrained && !placeholder && forced.is_none() {
        at = large::reserve(size, asked_kind, asked_protect, flags, &mut parameter);
    }
    if at.is_null() {
        at = allocate(&mut parameter);
    }
    // If a 32-bit request failed because host/Vulkan init fragmented the low
    // 4 GiB VA, release our startup reservation and immediately claim it.
    if at.is_null() && constrained && (flags & ADDRESS_32BIT != 0) {
        let mut slot = LOW_32BIT_RESERVE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((res_base, res_size)) = slot.take() {
            // SAFETY: `res_base` came from `VirtualAlloc2` in `pre_reserve_low_32bit`.
            unsafe {
                VirtualFree(res_base as *mut c_void, 0, MEM_RELEASE);
            }
            at = allocate(&mut parameter);
            tracing::info!(
                res_base = format_args!("{res_base:#x}"),
                res_mb = res_size >> 20,
                at = format_args!("{at:p}"),
                size,
                "xmem: handed off pre-reserved low 32-bit VA"
            );
        }
    }
    if at.is_null() && constrained && placeholder {
        victory_gpu::vk_placeholder_refused(size);
        log_window_users();
    }
    // The space right after a placeholder Windows placed is held for the
    // title's next ones.
    if !at.is_null() && constrained && placeholder && in_window && forced.is_none() && !from_ahead {
        hold_ahead(at as usize + size, highest);
    }
    // H32 (`victory_mem::committed`'s verified cache): a reservation of the
    // title's own (not a placeholder, which views are mapped into, nor the
    // card's memory): it goes only by the title's `VirtualFree`, which is
    // bracketed (`memory::going`).
    if !at.is_null() && kind & MEM_RESERVE != 0 && !placeholder && !vram_home {
        victory_mem::committed::note_title_region(at as u64, size as u64);
    }
    if base.is_null() && !at.is_null() {
        victory_gpu::title_memory_reserved(at as usize, size, asked_protect, asked_kind);
        // Its extent, for the ring's home (`ring`): the rest of it after the
        // ring's split.
        if kind & MEM_RESERVE_PLACEHOLDER != 0 {
            ring::reserved(at as usize, size);
        }
    }
    if base.is_null() {
        // Placeholder reservations are rare (WP-M15: info, so a run proves
        // the title's 32-bit heap's flags); the rest stay at debug.
        macro_rules! alloc_event {
            ($level:ident) => {
                tracing::$level!(
                    size,
                    kind = format_args!("{kind:#x}"),
                    asked_kind = format_args!("{asked_kind:#x}"),
                    flags = format_args!("{flags:#x}"),
                    at = format_args!("{at:p}"),
                    "XMemVirtualAlloc"
                )
            };
        }
        if kind & MEM_RESERVE_PLACEHOLDER != 0 {
            alloc_event!(info);
        } else {
            alloc_event!(debug);
        }
    }
    // Memory committed for the title: the GPU side homes it for the card.
    if !at.is_null() && kind & MEM_COMMIT != 0 {
        // Windows rounds a fixed commit's address down to a page. The
        // caller's last byte can be in the next 64 KiB watch block.
        let start = if base.is_null() { at } else { base };
        on_commit(start as usize, size);
        // W43: known committed for class A uploads (`victory_mem::committed`).
        victory_mem::committed::note_committed(start as u64, size as u64, protect);
    }
    at
}

/// `MEMORY_BASIC_INFORMATION` (the console's first 0x30 bytes are the
/// same), then the XMem flags and tag.
#[repr(C)]
pub struct BasicInformation {
    host: MEMORY_BASIC_INFORMATION,
    flags: u64,
    tag_code: u32,
    tag: [u8; 4],
}

// shortcut: every committed page reports graphics memory and no tag, since
// all of it is GPU-reachable here (the title's BVH builder, the
// only caller, wants graphics memory); remember the flags of
// `XMemVirtualAlloc` regions if a title tells CPU-only memory apart.
pub extern "system" fn XMemVirtualQuery(
    process: HANDLE,
    address: *const c_void,
    out: *mut BasicInformation,
) -> BOOL {
    let size = size_of::<MEMORY_BASIC_INFORMATION>();
    // SAFETY: the title passes room for the whole structure; the host
    // fails on a null one.
    unsafe {
        if VirtualQueryEx(process, address, out.cast(), size) == 0 {
            return 0;
        }
        let info = &mut *out;
        info.flags = if info.host.State == MEM_COMMIT {
            GRAPHICS
        } else {
            0
        };
        info.tag_code = 0;
        info.tag = [0; 4];
    }
    1
}

// `XMemAlloc` attributes: alignment as log2 (5 bits at 24, 4 bytes and up
// from 2), then the memory type, then bit 33: a 32-bit address.
const ALIGNMENT_SHIFT: u64 = 24;
const ALLOC_32BIT: u64 = 1 << 33;
/// Our block header: the block's size and alignment, just below the
/// pointer handed out.
const HEADER: usize = 2 * size_of::<usize>();

fn layout(size: usize, attributes: u64) -> Option<Layout> {
    // An alignment of at least 16 leaves room for the header.
    let align = 1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f).max(4);
    Layout::from_size_align(size.checked_add(align)?, align).ok()
}

type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
type FreeRoutine = extern "system" fn(*mut c_void, u64);

/// The allocation and free routines the title's exe exports as
/// `__XMemAllocationHooks__` (the title does): `XMemAlloc` and
/// `XMemFree` call them, for the title's own calls and its middleware's;
/// the `…Default` exports do not.
fn hooks() -> [usize; 2] {
    static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let at = match AT.get() {
        Some(&at) => at,
        // Looked up once the title is mapped, which is before it runs.
        None => match crate::runtime::main_image() {
            Some(base) => *AT.get_or_init(|| {
                use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
                // SAFETY: a mapped image and a NUL-terminated name.
                let at = unsafe {
                    GetProcAddress(base as _, c"__XMemAllocationHooks__".as_ptr().cast())
                }
                .map_or(0, |f| f as usize);
                tracing::info!(found = at != 0, "xmem allocation hooks");
                at
            }),
            None => 0,
        },
    };
    if at == 0 {
        return [0; 2];
    }
    // SAFETY: the export is two routine pointers.
    unsafe { (at as *const [usize; 2]).read() }
}

/// The title's general allocator, for middleware too: its hook if it has
/// one, else [`XMemAllocDefault`].
pub extern "system" fn XMemAlloc(size: usize, attributes: u64) -> *mut c_void {
    match hooks()[0] {
        0 => XMemAllocDefault(size, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let alloc: AllocRoutine = unsafe { std::mem::transmute(hook) };
            alloc(size, attributes)
        }
    }
}

/// See [`XMemAlloc`].
pub extern "system" fn XMemFree(address: *mut c_void, attributes: u64) {
    match hooks()[1] {
        0 => XMemFreeDefault(address, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let free: FreeRoutine = unsafe { std::mem::transmute(hook) };
            free(address, attributes)
        }
    }
}

/// The system allocator behind [`XMemAlloc`].
pub extern "system" fn XMemAllocDefault(size: usize, attributes: u64) -> *mut c_void {
    if attributes & ALLOC_32BIT != 0 {
        return XMemVirtualAlloc(
            std::ptr::null_mut(),
            size,
            MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | ADDRESS_32BIT,
            PAGE_READWRITE,
        );
    }
    let Some(layout) = layout(size, attributes) else {
        return std::ptr::null_mut();
    };
    // The block comes from the title heap (WP-M18):
    // below 2^40 and homed for the card. The host heap's addresses lie above
    // 2^40, unlike the console's, and nothing homes them.
    // shortcut (D3D12 and a refused vk request): the host heap's addresses
    // lie above 2^40; nothing seen builds ray-tracing structures in this
    // memory (the title uses its GPU heap).
    let block = match victory_gpu::vk_heap_alloc(layout.size(), layout.align(), attributes) {
        Some(at) => at as *mut u8,
        None => {
            // SAFETY: the layout has a non-zero size.
            let block = unsafe { alloc(layout) };
            if !block.is_null() {
                victory_gpu::vk_heap_fell_back(layout.size(), block as usize, attributes);
                // H33 (`victory_mem::committed::note_live_block`): a live
                // block is committed until `XMemFreeDefault` takes it back.
                victory_mem::committed::note_live_block(block as u64, layout.size() as u64);
            }
            block
        }
    };
    if block.is_null() {
        return block.cast();
    }
    // SAFETY: the block holds the alignment (at least the header) and then
    // `size` bytes.
    unsafe {
        let user = block.add(layout.align());
        user.sub(HEADER)
            .cast::<[usize; 2]>()
            .write([layout.size(), layout.align()]);
        user.cast()
    }
}

/// Frees what [`XMemAllocDefault`] returned, given the same attributes.
pub extern "system" fn XMemFreeDefault(address: *mut c_void, attributes: u64) {
    if address.is_null() {
        return;
    }
    // SAFETY: the address came from `XMemAlloc` with these attributes: a
    // whole reservation, or a header-prefixed block.
    unsafe {
        if attributes & ALLOC_32BIT != 0 {
            // W43: out of the table before it goes (H32: until it has).
            let going = super::memory::going(address, 0, true);
            VirtualFree(address, 0, MEM_RELEASE);
            drop(going);
            return;
        }
        let user = address.cast::<u8>();
        let [size, align] = user.sub(HEADER).cast::<[usize; 2]>().read();
        // A block of the title heap (vk) goes back there.
        if victory_gpu::vk_heap_free(user.sub(align) as usize) {
            return;
        }
        // H33: out of the table before the heap may decommit its pages.
        victory_mem::committed::forget_live_block(user.sub(align) as u64, size as u64);
        dealloc(
            user.sub(align),
            Layout::from_size_align_unchecked(size, align),
        );
    }
}

/// A retail console has no tools memory.
pub extern "system" fn XMemIsToolsMemAvailable() -> BOOL {
    0
}

// Physical pages: on the console, 64 KiB frames a title maps into its own
// reservations, at more than one address if it likes. Here each allocation
// is a pagefile-backed section, its pages are 64 KiB slices of it, and a
// mapping is a view of consecutive slices in place of a host placeholder.

const PAGE: usize = 64 << 10;

/// Lock-free committed-page bitset for [`Section::alias`] (1 bit per 64 KiB
/// page; a 64 MiB section is 16 `AtomicU64` words = 128 B). Hot reads in
/// `commit_in_alias` / `commit_pages_in_alias` do a single `Acquire` load with
/// zero mutex or SipHash overhead; only the first commit of a page takes `lock`.
struct CommittedBits {
    bits: Box<[std::sync::atomic::AtomicU64]>,
    lock: Mutex<()>,
}

impl CommittedBits {
    fn new(pages: usize) -> Self {
        let words = pages.div_ceil(64).max(1);
        let bits = (0..words)
            .map(|_| std::sync::atomic::AtomicU64::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            bits,
            lock: Mutex::new(()),
        }
    }

    #[inline]
    fn is_set(&self, page: usize) -> bool {
        self.bits
            .get(page >> 6)
            .is_some_and(|w| w.load(Ordering::Acquire) & (1u64 << (page & 63)) != 0)
    }

    #[inline]
    fn all_set(&self, mut pages: std::ops::Range<usize>) -> bool {
        pages.all(|p| self.is_set(p))
    }

    fn set_range(&self, pages: std::ops::Range<usize>) {
        for p in pages {
            if let Some(w) = self.bits.get(p >> 6) {
                w.fetch_or(1u64 << (p & 63), Ordering::Release);
            }
        }
    }
}

/// A section, our own view of all of it once one was needed
/// ([`Section::alias`]; 0: none yet), and the pages committed in that view
/// (they stay committed while the view lives).
struct Section(
    HANDLE,
    std::sync::OnceLock<usize>,
    CommittedBits,
    /// Pages of the section committed by a title view's mapping (`map`),
    /// with [`map_cuts`], or by a write or read of ours ([`alias_cuts`]).
    CommittedBits,
    /// The vk memory engine's id of the section (`engine`; 0: never told it).
    std::sync::atomic::AtomicU32,
    /// Its place in the order sections were made (`trace`: the replay
    /// makes them again in the same order and finds them by it).
    u64,
);

// SAFETY: a section handle may be used from any thread.
unsafe impl Send for Section {}
// SAFETY: as above.
unsafe impl Sync for Section {}

impl Section {
    /// Our view of the whole section, made on first use (reserved: the
    /// pages written through it are committed first,
    /// [`Section::commit_in_alias`]).
    fn alias(&self) -> Option<usize> {
        let at = *self.1.get_or_init(|| {
            use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
            // SAFETY: our section; the view is ours until the section goes.
            unsafe { MapViewOfFile(self.0, FILE_MAP_WRITE, 0, 0, 0) }.Value as usize
        });
        (at != 0).then_some(at)
    }

    /// Commits bytes `[to, to + n)` of our view of the section (at
    /// `alias`), whole pages, each once while the view lives: a system call
    /// per write was most of the cost of a write through it.
    fn commit_in_alias(&self, alias: usize, to: usize, n: usize) -> bool {
        let (first, last) = (to & !(PAGE - 1), (to + n).next_multiple_of(PAGE));
        let pages = (first - alias) / PAGE..(last - alias) / PAGE;
        if self.2.all_set(pages.clone()) {
            return true;
        }
        // A title view's mapping committed them: the section's, so ours too
        // ([`map_cuts`]). No call, and no wait for the lock.
        if alias_cuts() && self.3.all_set(pages.clone()) {
            super::dstorage::prof::add(
                super::dstorage::prof::Phase::AliasCommitSkipped,
                std::time::Duration::ZERO,
                last - first,
            );
            self.2.set_range(pages);
            return true;
        }
        // (A DirectStorage worker commits under it, and the release that reads
        // the next page waits.)
        let _g = at_ceiling(|| self.2.lock.lock().unwrap_or_else(|e| e.into_inner()));
        if !self.2.all_set(pages.clone()) {
            if !commit(first, last - first) {
                return false;
            }
            // And a title view that shows them later need not.
            if alias_cuts() {
                self.3.set_range(pages.clone());
            }
            self.2.set_range(pages);
        }
        true
    }

    /// Wave 28B + Wave F: lock-free bitset check for whole pages `pages` in
    /// the section's alias, taking `self.2.lock` only on the cold first commit.
    fn commit_pages_in_alias(
        &self,
        alias: usize,
        pages: impl Iterator<Item = u32>,
        mut f: impl FnMut(bool),
    ) {
        for p in pages {
            if self.2.is_set(p as usize) {
                f(true);
            } else {
                f(self.commit_in_alias(alias, alias + p as usize * PAGE, PAGE));
            }
        }
    }
}

/// Whether DirectStorage writes physical pages through the section's one
/// long-lived view of ours ([`Section::alias`]) instead of a view mapped and
/// unmapped for each request (on by default since runs 161 and 173;
/// `VICTORY_DSTORAGE_SECTION_VIEW=0`: a view each, as before). A view per
/// request costs a map, a commit, a soft fault on each 4 KiB page written and
/// an unmap that flushes every core's TLB, each under the process's
/// address-space lock, which the vk engine's guards (`VirtualProtect`) and
/// the title's mapping calls take too.
fn section_views() -> bool {
    match SECTION_VIEWS.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on =
                std::env::var("VICTORY_DSTORAGE_SECTION_VIEW").map_or(true, |v| v.trim() != "0");
            SECTION_VIEWS.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

/// [`section_views`]: 0 not read yet, 1 off, 2 on (tests set it).
static SECTION_VIEWS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

impl Drop for Section {
    fn drop(&mut self) {
        engine::dropped(self);
        if let Some(&at) = self.1.get()
            && at != 0
        {
            use windows_sys::Win32::System::Memory::UnmapViewOfFile;
            // SAFETY: our own view of the section, used by nothing now (what
            // uses it holds the section: a slice, or a `View`).
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: at as *mut c_void,
                })
            };
        }
        // SAFETY: our handle; views keep the section alive on their own.
        unsafe { CloseHandle(self.0) };
    }
}

/// Where a page lives, or what a view starts with: a section and a page
/// index in it.
#[derive(Clone)]
struct Slice {
    section: Arc<Section>,
    index: usize,
}

impl Slice {
    /// The key in `Physical::shown` of the page `k` pages after this one.
    fn key(&self, k: usize) -> (usize, usize) {
        (Arc::as_ptr(&self.section) as usize, self.index + k)
    }
}

#[derive(Default)]
struct Physical {
    next_page: usize,
    pages: HashMap<usize, Slice>,
    /// Mapped views by address: their length and what they show.
    views: BTreeMap<usize, (usize, Slice)>,
    /// Where each page shows: by its section and its index there, the
    /// address of that page in every view that shows it now ([`shown_at`];
    /// as upstream's c75fdba keeps it). The title maps pages where the
    /// card reads them and has them filled afterwards by DirectStorage,
    /// which writes through views of our own.
    shown: HashMap<(usize, usize), Vec<usize>>,
    /// Pages the ring's arena shows (`ring`, `VICTORY_RING_HOME`): by
    /// address, the page. Not views: the arena holds a copy of each.
    homed: BTreeMap<usize, Slice>,
    /// Emptied lists of [`shown`](Self::shown), for the next pages mapped: a
    /// page unmapped and one mapped were a block freed and a block taken.
    spare: Vec<Vec<usize>>,
    /// The memory of [`unmap`]'s list of views.
    hit: Vec<usize>,
}

/// The most of [`Physical::spare`] (some 50 bytes each).
const SPARE_LISTS: usize = 4096;

impl Physical {
    /// The addresses that show the page `key`, to add one.
    fn shown_mut(&mut self, key: (usize, usize)) -> &mut Vec<usize> {
        let spare = &mut self.spare;
        (self.shown.entry(key)).or_insert_with(|| spare.pop().unwrap_or_default())
    }

    /// The page `key` no longer shows at `at`.
    fn shown_no_more(&mut self, key: (usize, usize), at: usize) {
        if let std::collections::hash_map::Entry::Occupied(mut e) = self.shown.entry(key) {
            e.get_mut().retain(|&a| a != at);
            if e.get().is_empty() {
                let list = e.remove();
                if self.spare.len() < SPARE_LISTS {
                    self.spare.push(list);
                }
            }
        }
    }
}

static PHYSICAL: LazyLock<Mutex<Physical>> = LazyLock::new(|| {
    Mutex::new(Physical {
        // Page numbers are opaque to titles; 0 stays unused.
        next_page: 0x10_0000,
        ..Default::default()
    })
});

/// A change of what title memory shows: the page table, then the GPU
/// side's remapping lock, held until dropped. Counted for the DirectStorage
/// summary: the wait for each (`map_lock_wait`, `remap_wait`).
struct Changing {
    physical: AtCeiling<MutexGuard<'static, Physical>>,
    _remapping: victory_gpu::Remapping,
    /// The title changes mappings on a thread below its job threads, which
    /// the frame's threads then wait for (last: the locks go first).
    _ceiling: Ceiling,
}

impl Changing {
    fn new() -> Changing {
        use super::dstorage::prof::{Phase, timed};
        let _ceiling = ceiling::raise();
        let physical = timed(Phase::MapLockWait, 0, physical);
        let _remapping = timed(Phase::RemapWait, 0, victory_gpu::title_memory_remapping);
        Changing {
            physical,
            _remapping,
            _ceiling,
        }
    }
}

impl std::ops::Deref for Changing {
    type Target = Physical;
    fn deref(&self) -> &Physical {
        &self.physical
    }
}

impl std::ops::DerefMut for Changing {
    fn deref_mut(&mut self) -> &mut Physical {
        &mut self.physical
    }
}

/// Fewer system calls a change of mapping (`VICTORY_MAP_CUTS`, on; `=0`
/// off): a view of section pages that a view has committed already is not
/// committed again. Run 173: in the world each one-page call took 0.2-5 ms in
/// the kernel, one title thread busy with nothing else for minutes, and one
/// scatter call of 1,300 pages took 7 s. Run 2887 (`drive-heavy`, on): half
/// the long frames, and none over 100 ms.
///
/// **A committed page stays committed** for as long as its bit
/// (`Section`'s) lives:
/// - The commit of a section made with `SEC_RESERVE` is the section's, seen
///   through every view of it, and Windows has no way to take it back: a view's
///   pages cannot be decommitted (`VirtualFree` refuses), and unmapping a view
///   leaves the section's pages as they are. A title's `VirtualFree` is that
///   same call. (`serial_a_section_page_stays_committed_whatever_its_views_do`.)
/// - The section lives while any slice of it does. The bits are in the same
///   `Section`, so freed pages (`XMemFreePhysicalPages`) take them along, and a
///   new allocation has a new section and no bits.
/// - A bit is set only after the commit of its page succeeded, under
///   `PHYSICAL`'s lock, which every map holds.
///
/// A new view starts read-write whatever another view's protection is, as the
/// left out commit would have made it.
fn map_cuts() -> bool {
    match MAP_CUTS.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var("VICTORY_MAP_CUTS").map_or(true, |v| v.trim() != "0");
            MAP_CUTS.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

/// `VICTORY_ALIAS_CUTS` (on; `=0` off; needs [`map_cuts`]): the same between
/// the title's views and our own view of the section ([`Section::alias`]): what
/// one has committed the other does not commit again. A release read each new
/// page of the title's through our view, and committed it there first, a call
/// a page on `vk-pipe-submit` under the process's address-space lock, although
/// the mapping of the page had done it.
///
/// Our view is older than most of those commits. A page committed through one
/// view is committed in every other, whenever that was made
/// (`serial_a_section_page_stays_committed_whatever_its_views_do` commits
/// through one of two views that are there already).
fn alias_cuts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    map_cuts()
        && *ON.get_or_init(|| std::env::var("VICTORY_ALIAS_CUTS").map_or(true, |v| v.trim() != "0"))
}

/// `VICTORY_MAP_CUTS`: 0 not read yet, 1 off, 2 on (tests set it).
static MAP_CUTS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// H18a `VICTORY_REMAP_OPT` (on by default; `=0` off): **a change of
/// mapping that changes nothing returns at once**, under the page table's
/// lock alone (not the GPU side's `MAPPING` write lock; no system call but
/// one `VirtualQuery` for a page [`engine::fresh`] cannot tell of). Each page asked for is shown at its address
/// already by a view of the same section page, committed read-write (what
/// the change would leave: the title may have protected it, and the GPU
/// side's guards make pages read-only; such a page takes the full change,
/// which opens it); or, for an unmap, nothing shows there. Before, the view
/// holding the page was unmapped whole and mapped again (the rest of it
/// too, if larger; four system calls a one-page view), with every notice of
/// new contents (texture marks, read-backs dropped, acceleration structures
/// evicted) for bytes that did not change. Microbench (1,000 one-page
/// calls, `serial_remap_opt_microbench_1000_remaps`): 33 -> 2.1 us a call.
///
/// Tried and left out (same microbench): no placeholder split before a map
/// into the exact hole the change's unmap left (one failing `VirtualFree`
/// fewer a real remap) was 0.96-0.97x, no gain.
fn remap_opt() -> bool {
    match REMAP_OPT.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = !matches!(
                std::env::var("VICTORY_REMAP_OPT").as_deref().map(str::trim),
                Ok("0") | Ok("off")
            );
            REMAP_OPT.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

/// `VICTORY_REMAP_OPT`: 0 not read yet, 1 off, 2 on (tests set it).
static REMAP_OPT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// H18a counters since the last line: changes that changed nothing (maps,
/// unmaps), and the pages of those.
static REMAP_SAME: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

/// [`REMAP_SAME`]'s line, every ~10 s, on whichever thread counts.
fn remap_same_line() {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    if cfg!(test) {
        return; // the line takes the counts, which a test compares
    }
    let secs = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let Some(t) = *last else {
            *last = Some(std::time::Instant::now());
            return;
        };
        if t.elapsed().as_secs_f64() < 10.0 {
            return;
        }
        *last = Some(std::time::Instant::now());
        t.elapsed().as_secs_f64().max(1e-3)
    };
    let c = REMAP_SAME.each_ref().map(|a| a.swap(0, Ordering::Relaxed));
    tracing::info!(
        same_maps = c[0],
        same_unmaps = c[1],
        same_pages = c[2],
        secs = format_args!("{secs:.1}"),
        "xmem remaps (VICTORY_REMAP_OPT): changes that changed nothing, skipped"
    );
}

/// Whether `[at, at + len)` is one committed read-write region (one
/// `VirtualQuery`): what a fresh view leaves there.
fn committed_read_write(at: usize, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::VirtualQuery;
    // SAFETY: plain data; zero is a valid value.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a query of our own address space into a live structure.
    let n = unsafe {
        VirtualQuery(
            at as *const c_void,
            &mut info,
            size_of::<MEMORY_BASIC_INFORMATION>(),
        )
    };
    n != 0
        && info.State == MEM_COMMIT
        && info.Protect == PAGE_READWRITE
        && info.BaseAddress as usize <= at
        && info.BaseAddress as usize + info.RegionSize >= at + len
}

/// Whether the page shown at `at` is what a fresh view of it would be, as far
/// as the title can tell: read-write, or guarded ahead of its arm.
///
/// [`engine::fresh`] says it for most pages; the rest ask Windows.
fn as_a_fresh_view(at: usize) -> bool {
    match engine::fresh(at) {
        Some(fresh) => fresh,
        None => committed_read_write(at, PAGE) || engine::left_prearmed(at),
    }
}

/// Whether a view shows `slice`'s pages over all of `[at, at + len)` now.
fn shows(physical: &Physical, at: usize, len: usize, slice: &Slice) -> bool {
    physical
        .views
        .range(..=at)
        .next_back()
        .is_some_and(|(&base, (size, s))| {
            at + len <= base + size
                && Arc::ptr_eq(&s.section, &slice.section)
                && s.index + (at - base) / PAGE == slice.index
        })
}

/// Whether nothing shows over `[at, at + len)`: no view, no page of the
/// ring's arena.
fn shows_nothing(physical: &Physical, at: usize, len: usize) -> bool {
    let Some(end) = at.checked_add(len) else {
        return false;
    };
    let holding = physical
        .views
        .range(..=at)
        .next_back()
        .is_some_and(|(&base, (size, _))| base + size > at);
    !holding
        && physical.views.range(at + 1..end).next().is_none()
        && physical.homed.range(at..end).next().is_none()
}

/// [`remap_opt`] 1: whether [`map_pages_in`] of `n` pages at `base` would
/// change nothing (see there). A page number unknown, or the ring's arena:
/// no (the full change says so, or copies).
fn map_changes_nothing(physical: &Physical, base: usize, n: usize, pages: *const usize) -> bool {
    if n == 0 || base % PAGE != 0 || victory_gpu::ring_home_inside(base, n * PAGE) {
        return false;
    }
    if pages.is_null() {
        return shows_nothing(physical, base, n * PAGE);
    }
    // SAFETY: the title passes `n` page numbers.
    let pages = unsafe { std::slice::from_raw_parts(pages, n) };
    pages.iter().enumerate().all(|(k, p)| {
        let at = base + k * PAGE;
        physical
            .pages
            .get(p)
            .is_some_and(|s| shows(physical, at, PAGE, s) && as_a_fresh_view(at))
    })
}

/// How many of the `n` physical pages numbered at `pages` have been mapped or
/// written since they were allocated (a report's).
///
/// # Safety
/// `n` page numbers are readable at `pages`.
pub unsafe fn pages_touched(pages: *const usize, n: usize) -> usize {
    // SAFETY: the caller's promise.
    let pages = unsafe { std::slice::from_raw_parts(pages, n) };
    let physical = physical();
    pages
        .iter()
        .filter_map(|p| physical.pages.get(p))
        .filter(|s| s.section.2.is_set(s.index) || s.section.3.is_set(s.index))
        .count()
}

/// The page table, its holder at the ceiling (`VICTORY_MEM_PROTECT_CEILING`):
/// the title's mapping calls, DirectStorage's workers and the card's page
/// mappings all take it.
fn physical() -> AtCeiling<MutexGuard<'static, Physical>> {
    at_ceiling(|| match PHYSICAL.try_lock() {
        Ok(physical) => physical,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            // A DirectStorage worker's wait, for its debug summary.
            let since = std::time::Instant::now();
            let physical = PHYSICAL.lock().unwrap_or_else(|e| e.into_inner());
            super::dstorage::prof::lock_wait(super::dstorage::prof::Phase::PhysicalLock, since);
            physical
        }
    })
}

/// `count` is in and out (pages wanted, pages given); all or nothing here.
pub extern "system" fn XMemAllocatePhysicalPages(
    flags: u64,
    count: *mut usize,
    pages: *mut usize,
) -> BOOL {
    if count.is_null() || pages.is_null() {
        return 0;
    }
    // SAFETY: checked non-null.
    let n = unsafe { *count };
    // Overflow and zero guard; each section's own size is a part of it.
    if n.checked_mul(PAGE).filter(|&s| s > 0).is_none() {
        return 0;
    }
    // Pagefile-backed sections, their pages committed when first mapped or
    // written (`commit`): the title asks for 6.1 GiB at once, which a busy
    // host often cannot commit (error 1450). One section for the whole
    // call, or with `VICTORY_SECTION_SPLIT_MB` sections of at most that.
    let per = section_split_pages().unwrap_or(n).max(1);
    let mut sections = Vec::with_capacity(n.div_ceil(per));
    for start in (0..n).step_by(per) {
        let bytes = (n - start).min(per) * PAGE;
        // SAFETY: plain section creation.
        let handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                // Under Wine a committed section is a sparse file, free until
                // touched, and committing a reserved one page by page costs a
                // wineserver request each that scans every range committed so
                // far: commit it whole there.
                PAGE_READWRITE | if on_wine() { SEC_COMMIT } else { SEC_RESERVE },
                (bytes as u64 >> 32) as u32,
                bytes as u32,
                std::ptr::null(),
            )
        };
        if handle.is_null() {
            let error = std::io::Error::last_os_error();
            tracing::warn!(n, %error, "XMemAllocatePhysicalPages failed");
            // All or nothing: the sections made so far close with `sections`.
            // SAFETY: checked non-null.
            unsafe { count.write(0) };
            return 0;
        }
        let sec_pages = (n - start).min(per);
        let section = Arc::new(Section(
            handle,
            std::sync::OnceLock::new(),
            CommittedBits::new(sec_pages),
            CommittedBits::new(sec_pages),
            Default::default(),
            trace::next_ordinal(),
        ));
        trace::made(&section);
        sections.push(section);
    }
    tracing::debug!(
        n,
        sections = sections.len(),
        flags = format_args!("{flags:#x}"),
        "XMemAllocatePhysicalPages"
    );
    let mut physical = physical();
    let first = physical.next_page;
    physical.next_page += n * FRAMES;
    for index in 0..n {
        let slice = Slice {
            section: sections[index / per].clone(),
            index: index % per,
        };
        let number = first + index * FRAMES;
        physical.pages.insert(number, slice);
        // SAFETY: the title passes room for `n` page numbers.
        unsafe { pages.add(index).write(number) };
    }
    drop(physical);
    trace::alloc_physical(flags, n, first);
    1
}

/// Pages a section holds at most (`VICTORY_SECTION_SPLIT_MB=n`: n MiB,
/// 64 by default since runs 212/213; `=0`: one section for each
/// allocation, as before). Runs 212/213 (same exe, off/on): world 173 ->
/// 96 s, DS idle 134 -> 87 s after it, settled 3.2 -> 2.1 min, 171 -> 160
/// ms a frame; a view mapped in the world 65-1,900 us -> 3-18 us. The kernel's
/// large-page rebuild (`MiRebuildLargePages`, a System worker thread)
/// moves pages of ours, and to move a page of a section it walks every
/// view of that section (`MiTrimSection`) holding the section's view lock,
/// which mapping or unmapping any view of that section waits for. The
/// title's 6.1 GiB pool is one section with ~150k views (one a page where
/// the title maps them one by one): run 195's trace has that walk on one
/// core for the whole minute, and the title's map/unmap calls (0.1-4 ms
/// each in the world) waiting on it. Smaller sections make each walk
/// shorter and leave the other sections' views free meanwhile. A run of
/// pages across two sections is two views.
fn section_split_pages() -> Option<usize> {
    let pages = match SECTION_SPLIT.load(Ordering::Relaxed) {
        usize::MAX => {
            let mb = split_mb(std::env::var("VICTORY_SECTION_SPLIT_MB").ok().as_deref());
            let pages = (mb << 20) / PAGE;
            SECTION_SPLIT.store(pages, Ordering::Relaxed);
            pages
        }
        pages => pages,
    };
    (pages > 0).then_some(pages)
}

/// MiB a section holds at most for a value of `VICTORY_SECTION_SPLIT_MB`
/// (unset or not a number: 64; 0: no split).
fn split_mb(value: Option<&str>) -> usize {
    value.and_then(|v| v.trim().parse().ok()).unwrap_or(64)
}

/// [`section_split_pages`]: `usize::MAX` not read yet, 0 off (tests set it).
static SECTION_SPLIT: AtomicUsize = AtomicUsize::new(usize::MAX);

/// Page numbers count 4 KiB frames, so a 64 KiB page's is a multiple of
/// 16: the title keeps them as 21-bit `number >> 4` and rebuilds
/// them with `<< 4` (128 GiB of pages at most).
const FRAMES: usize = PAGE >> 12;

/// Pages still mapped stay readable through their views until unmapped.
pub extern "system" fn XMemFreePhysicalPages(n: usize, pages: *const usize) -> BOOL {
    if pages.is_null() {
        return 0;
    }
    let _up = ceiling::raise();
    // The sections the vk backend's readers held on to are let go here, not
    // on its threads (`engine::empty_graveyard`).
    engine::empty_graveyard();
    // SAFETY: the title passes `n` page numbers.
    trace::free_physical(unsafe { std::slice::from_raw_parts(pages, n) });
    let mut physical = physical();
    for i in 0..n {
        // SAFETY: the title passes `n` page numbers.
        physical.pages.remove(&unsafe { *pages.add(i) });
    }
    1
}

/// A view of our own on consecutive slices of one section, committed and
/// writable, unmapped when dropped. A write through it changes what the
/// title's views of the slices show with no write at their addresses: who
/// writes says so ([`pages_written`], [`Written::notify`]).
struct View {
    at: MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
    /// A part of the section's long-lived view of ours, held alive by
    /// this ([`section_views`]): not unmapped when dropped.
    shared: Option<Arc<Section>>,
}

impl View {
    /// `n` slices from `slice` on: a part of the section's view of ours
    /// with [`section_views`], else a view mapped for them.
    fn map(slice: &Slice, n: usize) -> Option<View> {
        use super::dstorage::prof::{Phase, timed};
        if section_views()
            && let Some(alias) = timed(Phase::PageMap, 0, || slice.section.alias())
        {
            let len = n * PAGE;
            let at = alias + slice.index * PAGE;
            let committed = timed(Phase::PageCommit, len, || {
                slice.section.commit_in_alias(alias, at, len)
            });
            return committed.then(|| View {
                at: MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: at as *mut c_void,
                },
                len,
                shared: Some(slice.section.clone()),
            });
        }
        Self::map_own(slice, n)
    }

    /// Maps a view of `n` slices from `slice` on, ours alone.
    fn map_own(slice: &Slice, n: usize) -> Option<View> {
        use super::dstorage::prof::{Phase, timed};
        use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
        let (offset, len) = ((slice.index * PAGE) as u64, n * PAGE);
        // SAFETY: slices of a section we own; the view is ours until dropped.
        let at = timed(Phase::PageMap, len, || unsafe {
            MapViewOfFile(
                slice.section.0,
                FILE_MAP_WRITE,
                (offset >> 32) as u32,
                offset as u32,
                len,
            )
        });
        if at.Value.is_null() {
            return None;
        }
        let view = View {
            at,
            len,
            shared: None,
        };
        timed(Phase::PageCommit, len, || commit(at.Value as usize, len)).then_some(view)
    }

    /// Bytes `[from, from + n)` of the view (only those: a section's view
    /// is shared by every request writing to the section, each to bytes of
    /// its own).
    fn bytes(&mut self, from: usize, n: usize) -> &mut [u8] {
        assert!(from <= self.len && n <= self.len - from);
        // SAFETY: the view holds `len` committed read-write bytes, these
        // ours alone while `self` lives (other views of the slices only
        // alias them, as the console's do, and a request writes only its
        // own destination).
        unsafe { std::slice::from_raw_parts_mut(self.at.Value.cast::<u8>().add(from), n) }
    }
}

impl Drop for View {
    fn drop(&mut self) {
        use super::dstorage::prof::{Phase, timed};
        use windows_sys::Win32::System::Memory::UnmapViewOfFile;
        if self.shared.is_none() {
            // SAFETY: our view.
            timed(Phase::PageUnmap, self.len, || unsafe {
                UnmapViewOfFile(self.at)
            });
        }
    }
}

/// The pages behind bytes `[offset, offset + len)` of `pages` (64 KiB
/// each), as runs of consecutive slices of one section: each run's first
/// slice and its length in pages. One look at the page table, which the
/// title's own mapping calls share with every DirectStorage worker. `None`
/// if a page is unknown or `pages` ends early.
fn runs(pages: &[usize], offset: usize, len: usize) -> Option<Vec<(Slice, usize)>> {
    let end = offset.checked_add(len)?;
    let pages = pages.get(offset / PAGE..end.div_ceil(PAGE))?;
    let _up = ceiling::raise();
    let physical = physical();
    let mut runs: Vec<(Slice, usize)> = Vec::new();
    for page in pages {
        let slice = physical.pages.get(page)?;
        match runs.last_mut() {
            Some((first, n))
                if Arc::ptr_eq(&first.section, &slice.section)
                    && slice.index == first.index + *n =>
            {
                *n += 1;
            }
            _ => runs.push((slice.clone(), 1)),
        }
    }
    Some(runs)
}

/// Whether every page under `[offset, offset + len)` is known (a write that
/// fails with them known is a host failure).
pub(crate) fn pages_known(pages: &[usize], offset: usize, len: usize) -> bool {
    runs(pages, offset, len).is_some()
}

/// Copies `data` into physical pages, from `offset` bytes into the first,
/// whether or not they are mapped anywhere (DirectStorage destinations).
/// One view per run of consecutive pages, not one per page: each view
/// costs a map, a commit and an unmap (which flushes every core's TLB).
/// False if a page is unknown or the host fails.
pub(crate) fn write_physical(pages: &[usize], offset: usize, data: &[u8]) -> bool {
    use super::dstorage::prof::{Phase, timed};
    let Some(runs) = timed(Phase::PageTable, 0, || runs(pages, offset, data.len())) else {
        return false;
    };
    let (mut within, mut done) = (offset % PAGE, 0);
    for (slice, n) in &runs {
        let Some(mut view) = View::map(slice, *n) else {
            return false;
        };
        let k = (n * PAGE - within).min(data.len() - done);
        // No guard sees this write: the engine hears of it before it.
        engine::will_write(slice, within, k);
        timed(Phase::Copy, k, || {
            view.bytes(within, k).copy_from_slice(&data[done..done + k])
        });
        (within, done) = (0, done + k);
    }
    true
}

/// Bytes `[offset, offset + len)` of physical pages, writable in place
/// until dropped: DirectStorage decodes into it instead of a buffer it
/// would then copy.
pub(crate) struct PageWindow {
    view: View,
    within: usize,
    len: usize,
}

impl PageWindow {
    pub(crate) fn bytes(&mut self) -> &mut [u8] {
        let (within, len) = (self.within, self.len);
        self.view.bytes(within, len)
    }
}

/// A window on bytes `[offset, offset + len)` of `pages` when they are
/// consecutive pages of one allocation (how titles usually hand them out);
/// `None` otherwise (pages of several allocations, out of order, or
/// unknown, or a host failure), which `write_physical` then handles or
/// reports.
///
/// With it, what the caller will have written ([`Written`], to be told once the
/// bytes are there), with [`one_lookup`].
pub(crate) fn page_window(
    pages: &[usize],
    offset: usize,
    len: usize,
) -> Option<(PageWindow, Option<Written>)> {
    use super::dstorage::prof::{Phase, timed};
    let _up = ceiling::raise();
    let runs = timed(Phase::PageTable, 0, || runs(pages, offset, len))?;
    let [(slice, n)] = runs.as_slice() else {
        return None;
    };
    let view = View::map(slice, *n)?;
    // The caller writes it with no guard to see it: the engine hears of
    // the write before it.
    engine::will_write(slice, offset % PAGE, len);
    let window = PageWindow {
        view,
        within: offset % PAGE,
        len,
    };
    Some((
        window,
        one_lookup().then(|| Written::of(slice, offset % PAGE, len)),
    ))
}

/// `VICTORY_XMEM_ONE_LOOKUP` (on; `=0`: as before, a second look after the
/// write): a request's pages are looked up once, for its window and for what it
/// tells after. The page table's lock is one, for every DirectStorage worker,
/// the title's mapping calls and the card's page mappings, and a worker below
/// normal raises itself for each take of it (three system calls).
///
/// A page the title frees while a read into it is under way is told all the
/// same: `Written` holds its section, as it does for plain destinations.
fn one_lookup() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_XMEM_ONE_LOOKUP").map_or(true, |v| v.trim() != "0"))
}

/// The title addresses that show bytes `[offset, offset + len)` of `pages`
/// now, byte for byte, as runs (address, bytes) in address order: a write
/// to the pages through a view of our own ([`page_window`],
/// [`write_physical`]) lands there too, and nothing that watches those
/// addresses sees it (the memory engine's guards fault only on a write at
/// the guarded address itself). Empty if no view shows them. Byte for byte,
/// not by whole pages: the title packs several small textures into one
/// page and fills each with a request of its own.
pub(crate) fn shown_at(pages: &[usize], offset: usize, len: usize) -> Vec<(usize, usize)> {
    let Some(end) = offset.checked_add(len) else {
        return Vec::new();
    };
    let first = offset / PAGE;
    let Some(touched) = pages.get(first..end.div_ceil(PAGE)) else {
        return Vec::new();
    };
    let mut pieces: Vec<(usize, usize)> = Vec::new();
    {
        let physical = physical();
        for (i, page) in touched.iter().enumerate() {
            let Some(addresses) = physical
                .pages
                .get(page)
                .and_then(|slice| physical.shown.get(&slice.key(0)))
            else {
                continue;
            };
            // The bytes of this page that the write covers.
            let lo = if i == 0 { offset % PAGE } else { 0 };
            let hi = (end - (first + i) * PAGE).min(PAGE);
            pieces.extend(addresses.iter().map(|&at| (at + lo, hi - lo)));
        }
    }
    pieces.sort_unstable();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (at, bytes) in pieces {
        match runs.last_mut() {
            Some((start, n)) if *start + *n == at => *n += bytes,
            _ => runs.push((at, bytes)),
        }
    }
    runs
}

/// As [`shown_at`], keeping where each run's bytes are in the write: runs
/// (title address, offset in the write, bytes), merged only where both the
/// address and the write's offset go on together, in address order. For an
/// offer of the write's bytes at each title span showing them
/// (DirectStorage, `VICTORY_VK_GPU_BCPACK_DIRECT`).
pub(crate) fn shown_spans(
    pages: &[usize],
    offset: usize,
    len: usize,
) -> Vec<(usize, usize, usize)> {
    let Some(end) = offset.checked_add(len) else {
        return Vec::new();
    };
    let first = offset / PAGE;
    let Some(touched) = pages.get(first..end.div_ceil(PAGE)) else {
        return Vec::new();
    };
    let mut pieces: Vec<(usize, usize, usize)> = Vec::new();
    {
        let physical = physical();
        for (i, page) in touched.iter().enumerate() {
            let Some(addresses) = physical
                .pages
                .get(page)
                .and_then(|slice| physical.shown.get(&slice.key(0)))
            else {
                continue;
            };
            let lo = if i == 0 { offset % PAGE } else { 0 };
            let hi = (end - (first + i) * PAGE).min(PAGE);
            let at_in_write = (first + i) * PAGE + lo - offset;
            pieces.extend(addresses.iter().map(|&at| (at + lo, at_in_write, hi - lo)));
        }
    }
    merge_spans(pieces)
}

/// [`shown_spans`]'s merge: sorted by address, a piece joins the run before
/// it when it starts where that run ends, in the title's addresses and in
/// the write alike.
fn merge_spans(mut pieces: Vec<(usize, usize, usize)>) -> Vec<(usize, usize, usize)> {
    pieces.sort_unstable();
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    for (at, w, bytes) in pieces {
        match runs.last_mut() {
            Some((a, rw, n)) if *a + *n == at && *rw + *n == w => *n += bytes,
            _ => runs.push((at, w, bytes)),
        }
    }
    runs
}

/// Bytes `[offset, offset + len)` of `pages` have been written through a
/// view of our own: the memory engine is told of the pages, and the GPU
/// side at every title address that shows them
/// (`victory_gpu::title_memory_written`). Call when the bytes are there, and without the page table's lock ([`shown_at`]
/// takes and leaves it).
pub(crate) fn pages_written(pages: &[usize], offset: usize, len: usize) {
    let up = ceiling::raise();
    // The ring's arena holds copies of its pages (`ring`): the bytes there.
    ring::storage_written(pages, offset, len);
    // The vk backend's memory engine, when there is one.
    engine::written(pages, offset, len);
    for (at, bytes) in shown_at(pages, offset, len) {
        victory_gpu::title_memory_written(at, bytes);
    }
    drop(up);
    if engine::prearms() {
        let runs = runs(pages, offset, len).unwrap_or_default();
        engine::prearm_written(
            runs.iter()
                .flat_map(|(first, n)| {
                    let page = engine::page_of(first);
                    (0..*n as u32).map(move |k| PhysPage {
                        page: page.page + k,
                        ..page
                    })
                })
                .collect(),
        );
    }
}

/// Bytes written through views of our own (DirectStorage's), gathered over
/// many requests and told once ([`Written::notify`], what
/// [`pages_written`] does for one request): by page (its section and index
/// there), the byte ranges written in it, merged. `VICTORY_VK_DS_BATCH_NOTIFY`
/// gathers a queue's requests here until the status entry behind them.
///
/// Holds the pages' sections: drop it (or notify) outside the DirectStorage
/// scheduler's lock, since a section's last hold closes it.
#[derive(Default)]
pub(crate) struct Written {
    pages: BTreeMap<(usize, usize), (Slice, Vec<(u32, u32)>)>,
    /// Requests (or windows) added, for the batch summary.
    adds: u64,
    /// Run once the writes are told ([`Written::notify`]), in order: what
    /// must come after the GPU side heard of them (DirectStorage's offers
    /// of the card's copy, `VICTORY_VK_GPU_BCPACK_DIRECT`, which a later
    /// notification of the same bytes would drop). Dropped untold, never
    /// run.
    after: Vec<Box<dyn FnOnce() + Send>>,
}

impl Written {
    /// Bytes `[within, within + len)` of the consecutive slices from `first`
    /// on (`within < PAGE`), one request.
    fn of(first: &Slice, within: usize, len: usize) -> Written {
        let mut written = Written {
            adds: 1,
            ..Written::default()
        };
        for k in 0..(within + len).div_ceil(PAGE) {
            let slice = Slice {
                section: first.section.clone(),
                index: first.index + k,
            };
            let lo = if k == 0 { within } else { 0 };
            written.add(slice, lo, (within + len - k * PAGE).min(PAGE));
        }
        written
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.pages.is_empty() && self.after.is_empty()
    }

    /// `f` runs at the end of [`Written::notify`].
    pub(crate) fn after_notify(&mut self, f: Box<dyn FnOnce() + Send>) {
        self.after.push(f);
    }

    /// Requests added, and merged ranges.
    pub(crate) fn counts(&self) -> (u64, usize) {
        (self.adds, self.pages.values().map(|(_, r)| r.len()).sum())
    }

    /// [`pages_written`]'s bytes, to be told later. Unknown pages are left
    /// out, as there.
    pub(crate) fn add_pages(&mut self, pages: &[usize], offset: usize, len: usize) {
        let Some(end) = offset.checked_add(len) else {
            return;
        };
        let first = offset / PAGE;
        let Some(touched) = pages.get(first..end.div_ceil(PAGE)) else {
            return;
        };
        let mut found = Vec::with_capacity(touched.len());
        {
            let _up = ceiling::raise();
            let physical = physical();
            for (i, page) in touched.iter().enumerate() {
                let Some(slice) = physical.pages.get(page) else {
                    continue;
                };
                let lo = if i == 0 { offset % PAGE } else { 0 };
                let hi = (end - (first + i) * PAGE).min(PAGE);
                found.push((slice.clone(), lo, hi));
            }
        }
        self.adds += 1;
        for (slice, lo, hi) in found {
            self.add(slice, lo, hi);
        }
    }

    /// Bytes `[lo, hi)` of `slice`'s page (`hi <= PAGE`).
    fn add(&mut self, slice: Slice, lo: usize, hi: usize) {
        if hi <= lo {
            return;
        }
        let ranges = &mut self
            .pages
            .entry(slice.key(0))
            .or_insert((slice, Vec::new()))
            .1;
        merge_range(ranges, lo as u32, hi as u32);
    }

    /// Adds everything `other` holds.
    pub(crate) fn merge(&mut self, mut other: Written) {
        if self.pages.is_empty() {
            let adds = self.adds;
            let mut after = std::mem::take(&mut self.after);
            after.append(&mut other.after);
            *self = other;
            self.adds += adds;
            self.after = after;
            return;
        }
        self.adds += other.adds;
        self.after.append(&mut other.after);
        for (_, (slice, ranges)) in other.pages {
            for (lo, hi) in ranges {
                self.add(slice.clone(), lo as usize, hi as usize);
            }
        }
    }

    /// Tells everything once, as [`pages_written`] does for each request:
    /// the ring's arena, the vk memory engine (one record), and the GPU
    /// side at every title address that shows the bytes (runs merged
    /// across requests). Takes the page table's lock itself: call without
    /// it.
    ///
    /// Then the pages are guarded ahead of the release that gives them to the
    /// card (`engine::prearm_written`), before the title hears that they are
    /// there: at the thread's own priority, but for the locks.
    pub(crate) fn notify(mut self) {
        let after = std::mem::take(&mut self.after);
        let pages: Vec<PhysPage> = if engine::prearms() {
            self.pages
                .values()
                .map(|(s, _)| engine::page_of(s))
                .collect()
        } else {
            Vec::new()
        };
        self.notify_pages();
        if !pages.is_empty() {
            engine::prearm_written(pages);
        }
        for f in after {
            f();
        }
    }

    fn notify_pages(self) {
        if self.pages.is_empty() {
            return;
        }
        let _up = ceiling::raise();
        let lean = {
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ON.get_or_init(|| {
                std::env::var("VICTORY_XMEM_WRITTEN_LEAN")
                    .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"))
            })
        };
        let ranges: Vec<(Slice, usize, usize)> = if lean {
            let mut out = Vec::with_capacity(self.pages.len());
            for (slice, page_ranges) in self.pages.into_values() {
                let mut iter = page_ranges.into_iter().peekable();
                while let Some((lo, hi)) = iter.next() {
                    // Move the owned `Slice` into the last range (avoids an
                    // atomic `Arc::clone` on the common single-range page).
                    let s = if iter.peek().is_none() {
                        out.push((slice, lo as usize, hi as usize));
                        break;
                    } else {
                        slice.clone()
                    };
                    out.push((s, lo as usize, hi as usize));
                }
            }
            out
        } else {
            self.pages
                .into_values()
                .flat_map(|(slice, ranges)| {
                    ranges
                        .into_iter()
                        .map(move |(lo, hi)| (slice.clone(), lo as usize, hi as usize))
                })
                .collect()
        };
        ring::storage_written_slices(&ranges);
        engine::written_slices(&ranges);
        let mut pieces: Vec<(usize, usize)> = if lean {
            Vec::with_capacity(ranges.len())
        } else {
            Vec::new()
        };
        {
            let physical = physical();
            for (slice, lo, hi) in &ranges {
                if let Some(addresses) = physical.shown.get(&slice.key(0)) {
                    pieces.extend(addresses.iter().map(|&at| (at + lo, hi - lo)));
                }
            }
        }
        pieces.sort_unstable();
        let mut runs: Vec<(usize, usize)> = if lean {
            Vec::with_capacity(pieces.len().min(64))
        } else {
            Vec::new()
        };
        for (at, bytes) in pieces {
            match runs.last_mut() {
                Some((start, n)) if *start + *n >= at => *n = (*n).max(at + bytes - *start),
                _ => runs.push((at, bytes)),
            }
        }
        for (at, bytes) in runs {
            victory_gpu::title_memory_written(at, bytes);
        }
    }
}

/// Adds `[lo, hi)` to sorted, disjoint `ranges`, merged with every range it
/// overlaps or touches.
pub(crate) fn merge_range(ranges: &mut Vec<(u32, u32)>, lo: u32, hi: u32) {
    let at = ranges.partition_point(|r| r.1 < lo);
    let mut merged = (lo, hi);
    let mut end = at;
    while end < ranges.len() && ranges[end].0 <= hi {
        merged = (merged.0.min(ranges[end].0), merged.1.max(ranges[end].1));
        end += 1;
    }
    ranges.splice(at..end, [merged]);
}

/// Wave H11d: monotonic bounding box `[VIEWS_LO, VIEWS_HI)` of all mapped
/// physical views so `address_window` skips locking the global `PHYSICAL`
/// mutex on plain heap/staging DirectStorage destinations (~32k/10s) outside it.
static VIEWS_LO: AtomicUsize = AtomicUsize::new(usize::MAX);
static VIEWS_HI: AtomicUsize = AtomicUsize::new(0);

/// Wave H13a: a multi-view plain DirectStorage destination whose covering
/// `physical.views` map to non-consecutive section pages or multiple sections.
/// Holds `Arc<Section>` clones so copies go directly through each section's
/// permanent read-write `alias()` without holding `PHYSICAL` or calling
/// `VirtualProtect` on the title's write-guarded aliases.
pub(crate) struct ScatteredAddress {
    /// `(slice, byte_offset_within_slice_first_page, byte_len)`.
    segs: Vec<(Slice, usize, usize)>,
}

impl ScatteredAddress {
    /// Copies `data` into the underlying physical pages through each section's
    /// permanent read-write alias. Returns `false` if any alias commit fails.
    pub(crate) fn write(&self, data: &[u8]) -> bool {
        let mut done = 0usize;
        for (slice, within, seg_len) in &self.segs {
            let take = (*seg_len).min(data.len().saturating_sub(done));
            if take == 0 {
                break;
            }
            let Some(alias) = slice.section.alias() else {
                return false;
            };
            let to = alias + slice.index * PAGE + *within;
            if !slice.section.commit_in_alias(alias, to, take) {
                return false;
            }
            // SAFETY: `[to, to + take)` is committed inside our permanent
            // read-write view of `slice.section`, mapping the exact physical
            // pages backing the title's destination.
            unsafe {
                std::ptr::copy_nonoverlapping(data[done..].as_ptr(), to as *mut u8, take);
            }
            done += take;
        }
        true
    }
}

/// Wave H13a: resolved destination for a plain (`PAGE_DESTINATION == 0`)
/// DirectStorage write covered whole by physical-page views.
pub(crate) enum AddressTarget {
    /// Zero-copy contiguous window in one section's read-write alias.
    Contiguous(PageWindow, Written),
    /// Non-contiguous / multi-section physical views written through each
    /// section's permanent read-write alias (zero `VirtualProtect`).
    Scattered(ScatteredAddress, Written),
}

/// Title memory `[at, at + len)` when it is covered whole by one or more views
/// of physical pages (`VICTORY_VK_DS_PLAIN_VIEW`): returns either a zero-copy
/// contiguous [`PageWindow`] (including multi-view runs over consecutive pages
/// of one section) or a [`ScatteredAddress`] that writes directly through each
/// section's permanent read-write alias, avoiding `kernel_will_write` and
/// subsequent `arm` `VirtualProtect` TLB shootdowns. `None` if any byte is
/// uncovered (plain heap/staging memory) or on host mapping failure.
pub(crate) fn address_target(at: usize, len: usize) -> Option<AddressTarget> {
    use super::dstorage::prof::{Phase, timed};
    let end = at.checked_add(len)?;
    if len == 0 {
        return None;
    }
    let lo = VIEWS_LO.load(Ordering::Acquire);
    let hi = VIEWS_HI.load(Ordering::Acquire);
    if at < lo || end > hi {
        return None;
    }
    let _up = ceiling::raise();
    let segs: Vec<(Slice, usize, usize)> = timed(Phase::PageTable, 0, || {
        let physical = physical();
        let mut out: Vec<(Slice, usize, usize)> = Vec::new();
        let mut cur = at;
        while cur < end {
            let (&start, (view_len, slice)) = physical.views.range(..=cur).next_back()?;
            let view_end = start + *view_len;
            if cur >= view_end {
                return None;
            }
            let chunk_end = view_end.min(end);
            let rel = cur - start;
            let seg_slice = Slice {
                section: slice.section.clone(),
                index: slice.index + rel / PAGE,
            };
            out.push((seg_slice, rel % PAGE, chunk_end - cur));
            cur = chunk_end;
        }
        Some(out)
    })?;
    if segs.is_empty() {
        return None;
    }
    // Check whether all segments form one strictly contiguous run in a single section.
    let (ref first_slice, first_within, first_len) = segs[0];
    let mut contiguous = true;
    if segs.len() > 1 {
        let mut expected_end_bytes = first_within + first_len;
        for (seg_slice, seg_within, seg_len) in &segs[1..] {
            if !Arc::ptr_eq(&seg_slice.section, &first_slice.section)
                || !expected_end_bytes.is_multiple_of(PAGE)
                || *seg_within != 0
                || seg_slice.index != first_slice.index + expected_end_bytes / PAGE
            {
                contiguous = false;
                break;
            }
            expected_end_bytes += *seg_len;
        }
    }
    if contiguous {
        let n = (first_within + len).div_ceil(PAGE);
        let view = View::map(first_slice, n)?;
        // As `page_window`: the engine hears of the write before it.
        engine::will_write(first_slice, first_within, len);
        let written = Written::of(first_slice, first_within, len);
        return Some(AddressTarget::Contiguous(
            PageWindow {
                view,
                within: first_within,
                len,
            },
            written,
        ));
    }
    if !section_views() {
        return None;
    }
    // Verify every section's permanent read-write alias is available before
    // telling the engine about the write.
    for (seg_slice, _, _) in &segs {
        seg_slice.section.alias()?;
    }
    let mut will_runs: Vec<(Slice, usize, usize)> = Vec::new();
    let mut written = Written::default();
    written.adds = 1;
    for (seg_slice, seg_within, seg_len) in &segs {
        let n = (*seg_within + *seg_len).div_ceil(PAGE);
        for k in 0..n {
            let lo = if k == 0 { *seg_within } else { 0 };
            let hi = (*seg_within + *seg_len - k * PAGE).min(PAGE);
            let page_slice = Slice {
                section: seg_slice.section.clone(),
                index: seg_slice.index + k,
            };
            will_runs.push((page_slice.clone(), lo, hi));
            written.add(page_slice, lo, hi);
        }
    }
    engine::will_write_slices(&will_runs);
    Some(AddressTarget::Scattered(ScatteredAddress { segs }, written))
}

/// Whether title memory at `at` lies in a view of physical pages (for the
/// DirectStorage summary: plain destinations that could be written through
/// a view of our own).
pub(crate) fn in_view(at: usize) -> bool {
    let _up = ceiling::raise();
    let physical = physical();
    physical
        .views
        .range(..=at)
        .next_back()
        .is_some_and(|(&start, (len, _))| at < start + len)
}

/// Maps `n` pages at `address`, in place of what is mapped there; null
/// `pages` unmaps. Returns `address`, or null if a page or the host fails.
pub extern "system" fn XMemMapPhysicalPages(
    address: *mut c_void,
    n: usize,
    pages: *const usize,
) -> *mut c_void {
    use super::dstorage::prof::{Phase, timed};
    // A count whose bytes overflow, or run past the address space, maps
    // nothing (after upstream PR #2552).
    let Some(bytes) = n
        .checked_mul(PAGE)
        .filter(|&b| (address as usize).checked_add(b).is_some())
    else {
        tracing::warn!(n, "XMemMapPhysicalPages: a range past the address space");
        return std::ptr::null_mut();
    };
    let _up = ceiling::raise();
    let _title = title_timeline::span(Title::XmemRemap);
    timed(Phase::MapPhysCall, bytes, || {
        map_physical_pages(address, n, pages)
    })
}

/// [`XMemMapPhysicalPages`], uncounted (its scatter form counts itself).
fn map_physical_pages(address: *mut c_void, n: usize, pages: *const usize) -> *mut c_void {
    trace::map_physical(address as usize, n, pages);
    // H18a: a change that changes nothing, under the page table alone.
    if remap_opt() && map_changes_nothing(&physical(), address as usize, n, pages) {
        REMAP_SAME[usize::from(pages.is_null())].fetch_add(1, Ordering::Relaxed);
        REMAP_SAME[2].fetch_add(n, Ordering::Relaxed);
        remap_same_line();
        return address;
    }
    // Until the pages are mapped again: `unmap` takes whole views away and
    // maps what stays of them again, and a mapped view is a reservation
    // until it is committed. A read of title memory in place must not fall
    // into that gap (`victory_gpu::title_memory_remapping`).
    map_pages_in(&mut Changing::new(), address, n, pages)
}

/// [`map_physical_pages`] within a change already under way.
fn map_pages_in(
    physical: &mut Physical,
    address: *mut c_void,
    n: usize,
    pages: *const usize,
) -> *mut c_void {
    let base = address as usize;
    unmap(physical, base, n * PAGE);
    if pages.is_null() {
        return address;
    }
    // SAFETY: the title passes `n` page numbers.
    let pages = unsafe { std::slice::from_raw_parts(pages, n) };
    let mut i = 0;
    while i < n {
        let Some(first) = physical.pages.get(&pages[i]).cloned() else {
            tracing::warn!(page = pages[i], "XMemMapPhysicalPages: unknown page");
            return std::ptr::null_mut();
        };
        // One view per run of consecutive slices of one section.
        let run = 1 + pages[i + 1..]
            .iter()
            .zip(1..)
            .take_while(|&(page, k)| {
                physical.pages.get(page).is_some_and(|s| {
                    Arc::ptr_eq(&s.section, &first.section) && s.index == first.index + k
                })
            })
            .count();
        if !map(physical, base + i * PAGE, run * PAGE, first) {
            return std::ptr::null_mut();
        }
        i += run;
    }
    address
}

/// One page at each address; null `pages`, or a page number 0, unmaps
/// (the title passes 0 for addresses to clear).
pub extern "system" fn XMemMapPhysicalPagesScatter(
    addresses: *const *mut c_void,
    n: usize,
    pages: *const usize,
) -> BOOL {
    if addresses.is_null() {
        return 0;
    }
    use super::dstorage::prof::{Phase, timed};
    // Once for the call, not twice a page.
    let _up = ceiling::raise();
    let _title = title_timeline::span(Title::XmemRemap);
    timed(Phase::ScatterCall, n * PAGE, || {
        map_scatter(addresses, n, pages)
    })
}

/// [`XMemMapPhysicalPagesScatter`], uncounted.
fn map_scatter(addresses: *const *mut c_void, n: usize, pages: *const usize) -> BOOL {
    // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
    let entry = |i: usize| unsafe {
        (
            *addresses.add(i) as usize,
            if pages.is_null() || *pages.add(i) == 0 {
                std::ptr::null()
            } else {
                pages.add(i)
            },
        )
    };
    // One page an entry: entries at consecutive addresses are not one view,
    // since each address may be a placeholder of its own (pages unmapped one
    // by one leave one each, and a view cannot span two: run 179 stopped at
    // the first such scatter call).
    for i in 0..n {
        let (address, page) = entry(i);
        if map_physical_pages(address as *mut c_void, 1, page).is_null() {
            return 0;
        }
    }
    1
}

/// Maps the physical pages shown at `[from, from + len)` at `to` as well,
/// in place of what `to` shows; `from` 0 unmaps. The GPU's page-mapping
/// copies (`victory_gpu`, queue `CopyPageMappingsBatchX`):
/// the title maps pages into a pool view, then has the GPU map them into its tiled
/// heap. Page by page; false if a source page is not mapped physical memory.
pub fn map_alias(to: u64, from: u64, len: u64) -> bool {
    use super::dstorage::prof::{Phase, timed};
    let _up = ceiling::raise();
    let _title = title_timeline::span(Title::XmemRemap);
    timed(Phase::AliasCall, len as usize, || {
        map_alias_now(to, from, len)
    })
}

/// [`map_alias`], uncounted.
fn map_alias_now(to: u64, from: u64, len: u64) -> bool {
    let (to, from, len) = (to as usize, from as usize, len as usize);
    // H18a: a copy that changes nothing, under the page table alone.
    if remap_opt() && alias_changes_nothing(&physical(), to, from, len) {
        REMAP_SAME[usize::from(from == 0)].fetch_add(1, Ordering::Relaxed);
        REMAP_SAME[2].fetch_add(len.div_ceil(PAGE), Ordering::Relaxed);
        remap_same_line();
        return true;
    }
    // As in `XMemMapPhysicalPages`: no read in place meets the gap.
    let mut physical = Changing::new();
    if victory_gpu::ring_home_inside(to, len) {
        ring::queue_remap(to);
    }
    unmap(&mut physical, to, len);
    for k in (0..len).step_by(PAGE) {
        if from == 0 {
            break;
        }
        let Some(slice) = slice_shown(&physical, from + k) else {
            return false;
        };
        if !map(&mut physical, to + k, PAGE, slice) {
            return false;
        }
    }
    true
}

/// The section page shown at `at` (a view's, or the ring arena's copy).
fn slice_shown(physical: &Physical, at: usize) -> Option<Slice> {
    physical
        .views
        .range(..=at)
        .next_back()
        .filter(|(base, (size, _))| at < *base + size)
        .map(|(base, (_, s))| Slice {
            index: s.index + (at - base) / PAGE,
            section: s.section.clone(),
        })
        .or_else(|| ring::slice_at(physical, at))
}

/// [`remap_opt`] 1 for [`map_alias`]: whether the copy would change
/// nothing (every page of `[from, from + len)` shown at `[to, ..)` already,
/// committed read-write; or, `from` 0, nothing shown there). A source page
/// not shown, or the ring's arena at `to`: no (the full copy says so).
fn alias_changes_nothing(physical: &Physical, to: usize, from: usize, len: usize) -> bool {
    if len == 0
        || len % PAGE != 0
        || to % PAGE != 0
        || from % PAGE != 0
        || victory_gpu::ring_home_inside(to, len)
    {
        return false;
    }
    if from == 0 {
        return shows_nothing(physical, to, len);
    }
    // Overlapping ranges: the full copy unmaps its own source first.
    if from < to.saturating_add(len) && to < from.saturating_add(len) {
        return false;
    }
    (0..len).step_by(PAGE).all(|k| {
        slice_shown(physical, from + k)
            .is_some_and(|s| shows(physical, to + k, PAGE, &s) && as_a_fresh_view(to + k))
    })
}

/// Maps `slice` and the slices after it over `[base, base + len)`, which
/// must lie in one placeholder.
fn map(physical: &mut Physical, base: usize, len: usize, slice: Slice) -> bool {
    map_view(physical, base, len, slice, true)
}

/// [`map`]. `fresh` is false for what stays of a view that [`unmap`] cut:
/// the same pages at the same addresses, a new OS view only (the vk memory
/// engine keeps its page table for them).
fn map_view(physical: &mut Physical, base: usize, len: usize, slice: Slice, fresh: bool) -> bool {
    use super::dstorage::prof::Phase;
    use super::dstorage::prof::timed;
    // The ring's arena holds no placeholder: its pages are copies (`ring`).
    if victory_gpu::ring_home_inside(base, len) {
        return ring::map_into(physical, base, len, slice);
    }
    let kernel = std::time::Instant::now();
    // SAFETY: splits the placeholder around the range (failing harmlessly
    // when the range is the whole placeholder), then maps the section
    // there; both act only on placeholders.
    timed(Phase::MapVirtualFree, len, || unsafe {
        VirtualFree(
            base as *mut c_void,
            len,
            MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
        )
    });
    // SAFETY: as above.
    let view = timed(Phase::MapView, len, || unsafe {
        MapViewOfFile3(
            slice.section.0,
            GetCurrentProcess(),
            base as *const c_void,
            (slice.index * PAGE) as u64,
            len,
            MEM_REPLACE_PLACEHOLDER,
            PAGE_READWRITE,
            std::ptr::null_mut(),
            0,
        )
    });
    if view.Value as usize != base {
        tracing::warn!(
            address = format_args!("{base:#x}"),
            len,
            error = %std::io::Error::last_os_error(),
            "mapping physical pages failed (not a placeholder?)"
        );
        return false;
    }
    // The section's pages this view shows, not committed again once a view has
    // committed them ([`map_cuts`]).
    let shown = slice.index..slice.index + len.div_ceil(PAGE);
    let cut = map_cuts();
    let committed = cut && slice.section.3.all_set(shown.clone());
    if committed {
        super::dstorage::prof::add(Phase::MapCommitSkipped, std::time::Duration::ZERO, len);
    } else if !timed(Phase::MapCommit, len, || commit(base, len)) {
        // SAFETY: the view just mapped, back to a placeholder.
        unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) };
        return false;
    } else if cut {
        slice.section.3.set_range(shown);
    }
    victory_mem::committed::note_committed(base as u64, len as u64, PAGE_READWRITE);
    super::dstorage::prof::add(Phase::MapKernel, kernel.elapsed(), len);
    // New contents there.
    timed(Phase::MapNotify, len, || {
        victory_gpu::title_memory_remapped(base, len)
    });
    let census = victory_gpu::pool_census_on();
    let class = if census {
        victory_gpu::pool_census_class(base)
    } else {
        0
    };
    if census {
        MAPS[class][0].fetch_add(1, Ordering::Relaxed);
        MAPS[class][1].fetch_add(len.div_ceil(PAGE), Ordering::Relaxed);
    }
    for k in 0..len.div_ceil(PAGE) {
        let key = slice.key(k);
        // A page the ring's arena shows too: its bytes are the arena's.
        if !physical.homed.is_empty()
            && let Some(at) = physical.shown.get(&key)
            && let Some(&homed) = at.iter().find(|a| physical.homed.contains_key(a))
        {
            ring::aliased(homed, base + k * PAGE);
        }
        let at = physical.shown_mut(key);
        if census && !at.is_empty() {
            MAPS[class][4].fetch_add(1, Ordering::Relaxed);
        }
        at.push(base + k * PAGE);
    }
    engine::mapped(base, len, &slice, fresh);
    VIEWS_LO.fetch_min(base, Ordering::Release);
    VIEWS_HI.fetch_max(base.saturating_add(len), Ordering::Release);
    physical.views.insert(base, (len, slice));
    super::dstorage::prof::VIEWS.store(physical.views.len(), Ordering::Relaxed);
    alias_census(physical);
    true
}

/// `VICTORY_POOL_CENSUS=1` (U4 of the CPU redesign): every ~10 s, how many
/// of the title's physical pages show at more than one address now, and at
/// how many in all.
/// U4's mappings since the last line, by class (0x801, 0x8404, 0x2404,
/// other): map calls, pages mapped, unmap calls, pages unmapped, pages
/// mapped that showed somewhere already.
static MAPS: [[AtomicUsize; 5]; 5] = [const { [const { AtomicUsize::new(0) }; 5] }; 5];

fn alias_census(physical: &Physical) {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    if !victory_gpu::pool_census_on() {
        return;
    }
    let secs = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let Some(t) = *last else {
            *last = Some(std::time::Instant::now());
            return;
        };
        if t.elapsed().as_secs_f64() < 5.0 {
            return;
        }
        *last = Some(std::time::Instant::now());
        t.elapsed().as_secs_f64().max(1e-3)
    };
    // By class of the page's first address: pages, aliased pages, the most
    // addresses for one page.
    let mut by = [[0usize; 3]; 5];
    for at in physical.shown.values() {
        let Some(&first) = at.first() else { continue };
        let c = victory_gpu::pool_census_class(first);
        by[c][0] += 1;
        if at.len() > 1 {
            by[c][1] += 1;
        }
        by[c][2] = by[c][2].max(at.len());
    }
    let names = ["0x801 pool", "0x8404 ring", "0x2404 views", "0x4", "other"];
    let rows: Vec<String> = (0..5)
        .map(|c| {
            let m = MAPS[c].each_ref().map(|a| a.swap(0, Ordering::Relaxed) as f64 / secs);
            format!(
                "{}: {} pages shown ({} MB), {} at more than one address (at most {}); a second: {:.1} maps ({:.1} pages a call), {:.1} unmaps ({:.1} pages a call), {:.1} pages mapped that showed elsewhere already",
                names[c],
                by[c][0],
                (by[c][0] * PAGE) >> 20,
                by[c][1],
                by[c][2],
                m[0],
                m[1] / m[0].max(1e-9),
                m[2],
                m[3] / m[2].max(1e-9),
                m[4]
            )
        })
        .collect();
    tracing::info!(
        "pool census mappings ({} views): {}",
        physical.views.len(),
        rows.join("; ")
    );
}

/// Commits the section pages a view shows (once per page, whichever view).
fn commit(base: usize, len: usize) -> bool {
    if on_wine() {
        return true; // sections are committed whole there
    }
    // SAFETY: `[base, base + len)` is a view of a reserved section.
    if !unsafe { VirtualAlloc(base as *const c_void, len, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
        return true;
    }
    let error = std::io::Error::last_os_error();
    if error.raw_os_error() == Some(ERROR_COMMITMENT_LIMIT as i32) {
        let mut info = PERFORMANCE_INFORMATION {
            cb: size_of::<PERFORMANCE_INFORMATION>() as u32,
            ..Default::default()
        };
        // SAFETY: the buffer and size describe a writable PERFORMANCE_INFORMATION.
        let queried = unsafe { K32GetPerformanceInfo(&mut info, info.cb) } != 0;
        victory_loader::log_crash(&commit_limit_message(len, &error, queried.then_some(&info)));
    } else {
        tracing::warn!(len, %error, "committing physical pages failed");
    }
    false
}

fn commit_limit_message(
    len: usize,
    error: &std::io::Error,
    info: Option<&PERFORMANCE_INFORMATION>,
) -> String {
    let mut message = format!(
        "VIctory: Windows commit limit reached while committing {len} bytes of physical pages: {error}.\n"
    );
    if let Some(info) = info {
        use std::fmt::Write;

        let committed = info.CommitTotal * info.PageSize / MIB;
        let limit = info.CommitLimit * info.PageSize / MIB;
        let _ = writeln!(
            message,
            "System commit: {committed} MiB of {limit} MiB in use."
        );
    }
    message.push_str(
        "Close other applications or increase the Windows paging file size, then retry.\n",
    );
    message
}

/// Returns `[base, base + len)` to placeholders; views reaching past it
/// are mapped again outside it.
fn unmap(physical: &mut Physical, base: usize, len: usize) {
    // No bytes: no view to return. The search below would still find the
    // view holding `base` and cut it in two there, and its range of views
    // starting inside would run backwards (which `BTreeMap` panics on).
    if len == 0 {
        return;
    }
    if victory_gpu::pool_census_on() {
        let class = victory_gpu::pool_census_class(base);
        MAPS[class][2].fetch_add(1, Ordering::Relaxed);
        MAPS[class][3].fetch_add(len.div_ceil(PAGE), Ordering::Relaxed);
    }
    let end = base + len;
    // The ring's pages there (`ring`): copies, not views.
    if !physical.homed.is_empty() {
        ring::unmap_in(physical, base, end);
    }
    // Views do not overlap: the one holding `base`, then those starting
    // inside (the GPU's page mappings make one view per page).
    let first = physical
        .views
        .range(..=base)
        .next_back()
        .filter(|(at, (size, _))| *at + size > base)
        .map(|(at, _)| *at);
    let mut hit = std::mem::take(&mut physical.hit);
    hit.extend(first);
    hit.extend(physical.views.range(base + 1..end).map(|(at, _)| *at));
    for at in hit.drain(..) {
        let Some((size, slice)) = physical.views.remove(&at) else {
            continue;
        };
        super::dstorage::prof::VIEWS.store(physical.views.len(), Ordering::Relaxed);
        // The vk memory engine: the view leaves its resolver before the OS
        // view goes.
        engine::unmapped(at, size, &slice, base, end);
        for k in 0..size.div_ceil(PAGE) {
            physical.shown_no_more(slice.key(k), at + k * PAGE);
        }
        use super::dstorage::prof::{Phase, timed};
        timed(Phase::MapNotify, size, || {
            victory_gpu::title_memory_remapped(at, size)
        });
        // H32: bracketed until the view is gone (`committed::going`).
        let going = victory_mem::committed::going(at as u64, size as u64);
        // SAFETY: a view we mapped; it becomes a placeholder again.
        timed(Phase::MapUnmapView, size, || unsafe {
            UnmapViewOfFile2(
                GetCurrentProcess(),
                MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: at as *mut c_void,
                },
                MEM_PRESERVE_PLACEHOLDER,
            )
        });
        drop(going);
        // What stays of the view is mapped again (its kernel and notice
        // time count in those phases too).
        let kept = (base.saturating_sub(at)) + (at + size).saturating_sub(end);
        timed(Phase::MapResplit, kept, || {
            if at < base {
                map_view(physical, at, base - at, slice.clone(), false);
            }
            if at + size > end {
                let index = slice.index + (end - at) / PAGE;
                map_view(
                    physical,
                    end,
                    at + size - end,
                    Slice { index, ..slice },
                    false,
                );
            }
        });
    }
    physical.hit = hit;
}

/// The oldest layout we know; newer titles pass other flag values (Minecraft
/// 0x20000001) and read the same leading fields.
#[repr(C)]
#[derive(Debug, Default)]
pub struct WorkingSet {
    pub title_limit: usize,
    pub title_used: usize,
    pub tools_limit: usize,
    pub tools_used: usize,
    pub stack_used: u32,
    pub physical_pages: u32,
    pub gpu_optimal_limit: usize,
    pub gpu_optimal_used: usize,
    pub tools_gpu_optimal_limit: usize,
    pub tools_gpu_optimal_used: usize,
    pub kernel_pool_used: u32,
    pub kernel_pool_limit: u32,
}

/// The title's budget and our process's commit as what it uses. No tools
/// memory: a retail console.
// shortcut: all fields are filled whatever the flags ask for, and use is
// not split by bandwidth class (GPU-optimal use reads 0); track
// allocations per class if a title budgets from that field.
pub extern "system" fn XMemGetWorkingSetStatistics(_which: u32, out: *mut WorkingSet) -> BOOL {
    if out.is_null() {
        return 0;
    }
    let mut counters = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
    let (gpu_optimal, standard) = victory_gpu::console::current().title_memory();
    let stats = WorkingSet {
        title_limit: gpu_optimal + standard - TRANSFERRED.load(Ordering::Relaxed),
        title_used: counters.PagefileUsage,
        gpu_optimal_limit: gpu_optimal,
        ..Default::default()
    };
    // What the title is told, logged at the first asking and at every
    // 1,024th: "used" is all the process has committed, the layer's own
    // memory and the card's included (27 GB in run 60's gameplay against a
    // limit of 13.5 GB). A title that budgets its streaming from these two
    // figures believes it is far over its limit.
    // shortcut: the figure is not yet the title's own memory alone (its
    // heaps and the pages it mapped); count those if this line shows the
    // title asking.
    static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let asked = ASKED.fetch_add(1, Ordering::Relaxed);
    if asked.is_multiple_of(1024) {
        tracing::info!(
            asked = asked + 1,
            which = _which,
            limit_mb = stats.title_limit >> 20,
            used_mb = stats.title_used >> 20,
            "the title asks how much memory it uses"
        );
    }
    // SAFETY: checked non-null; the title passes room for the structure.
    unsafe { out.write(stats) };
    1
}

/// Hands title memory (standard, in 2 MiB pages) to the system. The other
/// transfers involve tools memory, which a retail console has none of.
pub extern "system" fn XMemTransferMemory(kind: u32, size: usize) -> BOOL {
    const TITLE_TO_SYSTEM: u32 = 0;
    tracing::info!(kind, size, "XMemTransferMemory");
    if size == 0 {
        return 1;
    }
    let Some(size) = size.checked_next_multiple_of(2 * MIB) else {
        return 0;
    };
    let standard = victory_gpu::console::current().title_memory().1;
    let moved = kind == TITLE_TO_SYSTEM
        && TRANSFERRED
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |t| {
                t.checked_add(size).filter(|&t| t <= standard)
            })
            .is_ok();
    moved.into()
}

/// The physical pages `[address, address + len)` shows, for the GPU
/// side's count of targets sharing memory (`victory_gpu::set_physical_pages_of`):
/// each mapped page's key (its section and index there), in address order.
fn physical_pages_of(address: usize, len: usize, out: &mut Vec<(usize, usize)>) {
    let physical = physical();
    let end = address.saturating_add(len);
    let mut at = address & !(PAGE - 1);
    while at < end {
        if let Some((&start, (view_len, slice))) = physical.views.range(..=at).next_back()
            && at < start + view_len
        {
            out.push(slice.key((at - start) / PAGE));
        }
        at += PAGE;
    }
}

pub(crate) fn module() -> HleModule {
    victory_gpu::set_physical_pages_of(physical_pages_of);
    // The vk backend's memory engine, once it exists.
    engine::register();
    // A capture's view of title memory (`VICTORY_TRACE_OUT`).
    trace::register();
    HleModule {
        name: "xmem",
        dlls: &["xmem.dll"],
        exports: vec![
            hle_export!(XMemAlloc),
            hle_export!(XMemFree),
            hle_export!(XMemAllocDefault),
            hle_export!(XMemFreeDefault),
            hle_export!(XMemIsToolsMemAvailable),
            hle_export!(XMemAllocatePhysicalPages),
            hle_export!(XMemFreePhysicalPages),
            hle_export!(XMemMapPhysicalPages),
            hle_export!(XMemMapPhysicalPagesScatter),
            hle_export!(XMemVirtualAlloc),
            hle_export!(XMemVirtualQuery),
            hle_export!(XMemGetWorkingSetStatistics),
            hle_export!(XMemTransferMemory),
        ],
    }
}

/// Tests: heap blocks taken (`[blocks, bytes]`), by a thread and by all.
/// Nothing is counted in builds with an allocator of victory-gpu's.
#[cfg(test)]
pub(crate) mod heap_count {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    thread_local!(static MINE: Cell<[u64; 2]> = const { Cell::new([0; 2]) });
    static ALL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

    /// What this thread took in `f`.
    pub(crate) fn counted(f: impl FnOnce()) -> [u64; 2] {
        let was = MINE.get();
        f();
        let is = MINE.get();
        [is[0] - was[0], is[1] - was[1]]
    }

    pub(crate) fn all() -> [u64; 2] {
        [ALL[0].load(Relaxed), ALL[1].load(Relaxed)]
    }

    #[cfg(not(any(feature = "mimalloc", feature = "diagnostics")))]
    mod heap {
        use super::*;
        use std::alloc::{GlobalAlloc, Layout, System};

        struct Counting;

        // SAFETY: the system's allocator, counted. (`realloc` is the default one:
        // a block taken and one freed.)
        unsafe impl GlobalAlloc for Counting {
            unsafe fn alloc(&self, l: Layout) -> *mut u8 {
                let was = MINE.get();
                MINE.set([was[0] + 1, was[1] + l.size() as u64]);
                ALL[0].fetch_add(1, Relaxed);
                ALL[1].fetch_add(l.size() as u64, Relaxed);
                // SAFETY: the caller's contract, passed on.
                unsafe { System.alloc(l) }
            }

            unsafe fn dealloc(&self, at: *mut u8, l: Layout) {
                // SAFETY: as above.
                unsafe { System.dealloc(at, l) }
            }
        }

        #[global_allocator]
        static HEAP: Counting = Counting;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shown_spans_merge_only_where_address_and_write_go_on_together() {
        // A write of three pages; pages 0 and 1 shown back to back at A,
        // page 2 at B, and page 1 also at C.
        let (a, b, c) = (
            0x10_0000_0000usize,
            0x20_0000_0000usize,
            0x30_0000_0000usize,
        );
        let runs = merge_spans(vec![
            (b, 2 * PAGE, PAGE),
            (a + PAGE, PAGE, PAGE),
            (c, PAGE, PAGE),
            (a, 0, PAGE),
        ]);
        assert_eq!(
            runs,
            vec![(a, 0, 2 * PAGE), (b, 2 * PAGE, PAGE), (c, PAGE, PAGE)]
        );
        // Adjacent addresses holding pages out of the write's order stay
        // apart (their slab bytes are not adjacent).
        let runs = merge_spans(vec![(a, PAGE, PAGE), (a + PAGE, 0, PAGE)]);
        assert_eq!(runs, vec![(a, PAGE, PAGE), (a + PAGE, 0, PAGE)]);
        // Unknown pages: nothing shown.
        assert!(shown_spans(&[usize::MAX - 7], 0, PAGE).is_empty());
    }

    #[test]
    fn work_after_a_notify_runs_after_it_merged_and_never_when_dropped() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};
        let ran = Arc::new(AtomicUsize::new(0));
        let mut w = Written::default();
        assert!(w.is_empty());
        let r = ran.clone();
        w.after_notify(Box::new(move || {
            r.fetch_add(1, Ordering::SeqCst);
        }));
        assert!(!w.is_empty());
        let mut other = Written::default();
        let r = ran.clone();
        other.after_notify(Box::new(move || {
            r.fetch_add(10, Ordering::SeqCst);
        }));
        w.merge(other);
        w.notify();
        assert_eq!(ran.load(Ordering::SeqCst), 11);
        let mut dropped = Written::default();
        let r = ran.clone();
        dropped.after_notify(Box::new(move || {
            r.fetch_add(100, Ordering::SeqCst);
        }));
        drop(dropped);
        assert_eq!(ran.load(Ordering::SeqCst), 11);
    }

    /// H33 (`victory_mem::committed::note_live_block`): a block
    /// `XMemAllocDefault` takes from the Rust heap (no vk title heap here) is
    /// known committed while the title holds it, header and all, and taken
    /// out when `XMemFreeDefault` gives it back.
    #[test]
    fn a_default_block_is_known_committed_until_it_is_freed() {
        use victory_mem::committed;
        if !committed::live_blocks_enabled() {
            return;
        }
        let size = 256usize << 10;
        let before = committed::live_block_totals();
        let p = XMemAllocDefault(size, 0);
        assert!(!p.is_null());
        assert!(committed::known_committed(p as u64, size as u64));
        assert!(committed::known_committed(p as u64 - HEADER as u64, 16));
        XMemFreeDefault(p, 0);
        let after = committed::live_block_totals();
        assert!(after[0] > before[0] && after[2] > before[2]);
        assert!(after[1] - before[1] >= size as u64);
    }

    #[test]
    fn commit_notifications_cover_both_blocks_of_an_unaligned_request() {
        let reservation = XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            MEM_RESERVE,
            0,
            PAGE_NOACCESS,
        );
        assert!(!reservation.is_null());
        let first = reservation as usize;
        let boundary = first + PAGE;
        let mut notified = None;
        let at = virtual_alloc(
            (boundary - 1) as _,
            2,
            MEM_COMMIT,
            0,
            PAGE_READWRITE,
            |start, size| {
                notified = Some(start..start + size);
            },
        );
        assert!(!at.is_null());
        assert!((at as usize) < boundary - 1);
        assert_eq!(query((boundary - 1) as _).host.State, MEM_COMMIT);
        assert_eq!(query(boundary as _).host.State, MEM_COMMIT);
        // SAFETY: this test owns the entire reservation.
        assert_ne!(unsafe { VirtualFree(reservation, 0, MEM_RELEASE) }, 0);
        let range = notified.expect("a successful commit notifies the GPU watch");
        assert_eq!(
            range.start / PAGE..range.end.div_ceil(PAGE),
            first / PAGE..first / PAGE + 2
        );
    }

    #[test]
    fn commit_notification_uses_the_chosen_address_for_a_null_request() {
        let mut notified = None;
        let at = virtual_alloc(
            std::ptr::null_mut(),
            PAGE,
            MEM_COMMIT,
            0,
            PAGE_READWRITE,
            |start, size| {
                notified = Some((start, size));
            },
        );
        assert!(!at.is_null());
        // SAFETY: this test owns the entire reservation.
        assert_ne!(unsafe { VirtualFree(at, 0, MEM_RELEASE) }, 0);
        assert_eq!(notified, Some((at as usize, PAGE)));
    }

    fn query(address: *const c_void) -> BasicInformation {
        // SAFETY: plain data; zero is a valid value.
        let mut info: BasicInformation = unsafe { std::mem::zeroed() };
        // SAFETY: a pseudo handle needs no closing.
        let process = unsafe { GetCurrentProcess() };
        assert_eq!(XMemVirtualQuery(process, address, &mut info), 1);
        info
    }

    #[test]
    fn alloc_honours_alignment_and_frees() {
        for (field, align) in [(0, 16), (4, 16), (0xc, 4096), (0x10, 64 * 1024)] {
            let attributes = field << ALIGNMENT_SHIFT | 1 << 29; // a graphics type
            let p = XMemAlloc(100, attributes);
            assert!(!p.is_null());
            assert_eq!(p as usize % align, 0, "field {field:#x}");
            // SAFETY: 100 bytes were allocated.
            unsafe { p.cast::<u8>().write_bytes(0xab, 100) };
            XMemFree(p, attributes);
        }
        let p = XMemAlloc(4096, ALLOC_32BIT);
        assert!(!p.is_null() && (p as usize) < 1 << 32);
        XMemFree(p, ALLOC_32BIT);
    }

    #[test]
    fn virtual_alloc_meets_console_constraints() {
        const GPU_READ_WRITE: u32 = 0x2000;
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            4 * MIB,
            PAGES_2M | MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | 7 << 12, // 40-bit addresses
            PAGE_READWRITE | GPU_READ_WRITE,
        );
        assert!(!p.is_null());
        assert_eq!(p as usize % (2 * MIB), 0);
        assert!((p as usize) < 1 << 40);
        let info = query(p);
        assert_eq!(info.host.State, MEM_COMMIT);
        assert_eq!(info.host.Protect, PAGE_READWRITE);
        assert_eq!(info.flags & GRAPHICS, GRAPHICS);
        // Write-watched, for the GPU side's copies.
        let (mut found, mut count, mut granularity) = ([0usize; 4], 4, 0);
        // SAFETY: room for `count` addresses.
        let watched = unsafe {
            windows_sys::Win32::System::Memory::GetWriteWatch(
                0,
                p,
                4 * MIB,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        };
        assert_eq!(watched, 0);
        // SAFETY: our own reservation.
        assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
        assert_eq!(query(p).flags, 0);
        // No address field: above the 32-bit range and below 2^40, where
        // the console keeps it.
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            16 << 30,
            MEM_RESERVE,
            GRAPHICS,
            PAGE_NOACCESS,
        );
        assert!(!p.is_null() && (p as usize) >= 1 << 32, "{p:p}");
        assert!((p as usize) + (16 << 30) <= 1 << 40, "{p:p}");
        // SAFETY: our own reservation.
        assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn transfers_shrink_the_title_budget() {
        let mut before = WorkingSet::default();
        assert_eq!(XMemGetWorkingSetStatistics(0x2000_0001, &mut before), 1);
        assert!(before.title_used > 0);
        assert_eq!(XMemTransferMemory(0, 128 * MIB - 1), 1);
        assert_eq!(XMemTransferMemory(2, MIB), 0, "no tools memory");
        let standard = victory_gpu::console::current().title_memory().1;
        assert_eq!(XMemTransferMemory(0, standard), 0, "over budget");
        let mut after = WorkingSet::default();
        XMemGetWorkingSetStatistics(0x2000_0001, &mut after);
        assert_eq!(before.title_limit - after.title_limit, 128 * MIB);
    }

    #[test]
    fn statistics_have_the_console_layout() {
        assert_eq!(size_of::<WorkingSet>(), 0x50);
        assert_eq!(size_of::<BasicInformation>(), 0x40);
        assert_eq!(std::mem::offset_of!(WorkingSet, gpu_optimal_limit), 0x28);
    }

    #[test]
    fn commit_limit_report_includes_request_and_system_commit() {
        let error = std::io::Error::from_raw_os_error(ERROR_COMMITMENT_LIMIT as i32);
        let info = PERFORMANCE_INFORMATION {
            CommitTotal: 512,
            CommitLimit: 768,
            PageSize: 4096,
            ..Default::default()
        };
        let report = commit_limit_message(4 * MIB, &error, Some(&info));
        assert!(report.contains("4194304 bytes"));
        assert!(report.contains("2 MiB of 3 MiB in use"));
        let fallback = commit_limit_message(4 * MIB, &error, None);
        for report in [&report, &fallback] {
            assert!(report.contains("os error 1455"));
            assert!(report.contains("Windows paging file size"));
        }
        assert!(!fallback.contains("System commit:"));
    }

    /// A write through our own view of the pages lands whatever protection
    /// the title's view of them has (the vk engine's guards make it
    /// read-only), and leaves that protection as it is.
    #[test]
    fn writes_through_our_own_view_pass_the_title_views_protection() {
        use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
        let mut pages = [0usize; 2];
        let mut n = 2;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        // Pages 1 and 0, in that order: two views.
        let addresses = [a, a.wrapping_byte_add(PAGE)];
        let swapped = [pages[1], pages[0]];
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 2, swapped.as_ptr()),
            1
        );
        let mut old = 0;
        // SAFETY: a mapped view of ours.
        assert_ne!(
            unsafe { VirtualProtect(a, PAGE, PAGE_READONLY, &mut old) },
            0
        );
        // A write across both pages lands, through the right slices.
        let data: Vec<u8> = (0..32u8).collect();
        assert!(write_physical(&swapped, PAGE - 16, &data));
        let at = a as usize + PAGE - 16;
        // SAFETY: both pages are mapped (the first read-only).
        let landed = unsafe { std::slice::from_raw_parts(at as *const u8, 32) };
        assert_eq!(landed, &data[..]);
        assert_eq!(query(a).host.Protect, PAGE_READONLY);
        // SAFETY: as above.
        unsafe { VirtualProtect(a, PAGE, PAGE_READWRITE, &mut old) };
        assert_eq!(XMemMapPhysicalPages(a, 2, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    #[test]
    fn physical_pages_map_alias_and_unmap() {
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        assert_eq!(n, 3);
        // Packed into 21 bits as `number >> 4`, as the title keeps them.
        for p in pages {
            assert_eq!((p >> 4 & 0x1f_ffff) << 4, p);
        }
        // Reservations of 64 KiB pages, as titles make them for mapping.
        let reserve = || {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                3 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            )
        };
        let (a, b) = (reserve(), reserve());
        assert!(!a.is_null() && !b.is_null());
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);

        // The same page at a second address shows the same bytes.
        assert_eq!(
            XMemMapPhysicalPages(at(b, 1), 1, pages[2..].as_ptr()),
            at(b, 1)
        );
        // SAFETY: both pages are mapped read-write.
        unsafe {
            at(a, 2).cast::<u8>().write(7);
            assert_eq!(at(b, 1).cast::<u8>().read(), 7);
            a.cast::<u8>().write(1);
        }
        // Writes into pages (DirectStorage's) show through their views.
        assert!(write_physical(&pages[2..], 1, &[9]));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { at(b, 1).cast::<u8>().add(1).read() }, 9);

        // Unmapping the middle page keeps its neighbours.
        assert_eq!(
            XMemMapPhysicalPages(at(a, 1), 1, std::ptr::null()),
            at(a, 1)
        );
        assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(at(a, 2)).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { at(a, 2).cast::<u8>().read() }, 7);

        // A scattered page lands in the hole.
        let addresses = [at(a, 1)];
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, pages.as_ptr()),
            1
        );
        // SAFETY: page 0 is now mapped at both `a` and `a + PAGE`.
        assert_eq!(unsafe { at(a, 1).cast::<u8>().read() }, 1);
        // Page number 0 unmaps.
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, [0usize].as_ptr()),
            1
        );
        assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
        // The GPU's page-mapping copy: what `a + 2 pages` shows, at `b`.
        assert!(map_alias(b as u64, at(a, 2) as u64, PAGE as u64));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { b.cast::<u8>().read() }, 7);
        assert!(map_alias(b as u64, 0, PAGE as u64));
        assert_eq!(query(b).host.State, MEM_RESERVE);
        assert!(!map_alias(b as u64, at(a, 1) as u64, PAGE as u64));
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
        assert_eq!(XMemIsToolsMemAvailable(), 0);
    }

    /// A thread that reads a mapped page in place, as the GPU side reads a
    /// texture, never meets the moment in which the runtime has taken the
    /// page's view away to map it again: mapping the same pages at the same
    /// address unmaps the view and maps a new one, and without the lock the
    /// reader faults on a page "reserved, never committed" (the crashes of
    /// runs 71 and 74).
    #[test]
    fn a_read_in_place_never_meets_the_gap_of_a_remapping() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            3 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        // SAFETY: mapped read-write.
        unsafe { a.cast::<u8>().write(1) };
        let first = a as usize;
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let reader = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut reads = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    let _reading = victory_gpu::title_memory_reading();
                    // SAFETY: the page is mapped whenever no change of
                    // mapping is under way, and none is while `_reading`
                    // is held.
                    assert_eq!(unsafe { (first as *const u8).read_volatile() }, 1);
                    reads += 1;
                }
                reads
            })
        };
        for _ in 0..2000 {
            // The same pages at the same address: the view goes and comes
            // back, with the same bytes.
            assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        }
        stop.store(true, Ordering::Relaxed);
        assert!(reader.join().expect("the reader never faulted") > 0);
        assert_eq!(XMemMapPhysicalPages(a, 3, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn mapping_no_pages_changes_nothing() {
        let pages = allocate(2);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        // SAFETY: both pages are mapped read-write.
        unsafe { a.cast::<u8>().write(5) };
        let second = a.wrapping_byte_add(PAGE);

        // A count of 0 at the start of a view, inside it and past it: with
        // pages, without (an unmap), and as the GPU's page-mapping copy.
        for at in [a, second, a.wrapping_byte_add(2 * PAGE)] {
            assert_eq!(XMemMapPhysicalPages(at, 0, pages.as_ptr()), at);
            assert_eq!(XMemMapPhysicalPages(at, 0, std::ptr::null()), at);
            assert!(map_alias(at as u64, a as u64, 0));
            assert!(map_alias(at as u64, 0, 0));
        }

        // The view is still the one view it was.
        let view = physical().views.get(&(a as usize)).map(|v| v.0);
        assert_eq!(view, Some(2 * PAGE));
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(second).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { a.cast::<u8>().read() }, 5);

        // A count of 1 still unmaps that page alone.
        assert_eq!(XMemMapPhysicalPages(second, 1, std::ptr::null()), second);
        assert_eq!(query(second).host.State, MEM_RESERVE);
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(XMemMapPhysicalPages(a, 1, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    /// `n` pages of one new allocation.
    fn allocate(n: usize) -> Vec<usize> {
        let (mut pages, mut given) = (vec![0; n], n);
        assert_eq!(
            XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
            1
        );
        assert_eq!(given, n);
        pages
    }

    /// The bytes of one page, through a view of our own.
    fn page_bytes(page: usize) -> Vec<u8> {
        let slice = physical().pages.get(&page).cloned().expect("known page");
        View::map_own(&slice, 1)
            .expect("mapped")
            .bytes(0, PAGE)
            .to_vec()
    }

    #[test]
    fn runs_group_consecutive_pages_of_one_allocation() {
        let (a, b) = (allocate(3), allocate(1));
        let lengths = |pages: &[usize], offset, len| {
            runs(pages, offset, len).map(|r| r.iter().map(|&(_, n)| n).collect::<Vec<_>>())
        };
        assert_eq!(lengths(&a, 0, 3 * PAGE), Some(vec![3]));
        // Only the pages the bytes reach.
        assert_eq!(lengths(&a, PAGE + 5, 10), Some(vec![1]));
        assert_eq!(lengths(&a, PAGE - 1, 2), Some(vec![2]));
        assert_eq!(lengths(&a, 0, 0), Some(vec![]));
        // Out of order, or across allocations: one run each.
        assert_eq!(
            lengths(&[a[0], a[2], a[1]], 0, 3 * PAGE),
            Some(vec![1, 1, 1])
        );
        assert_eq!(lengths(&[a[1], a[2], b[0]], 0, 3 * PAGE), Some(vec![2, 1]));
        // A slice that follows on in another section starts a run.
        assert_eq!(lengths(&[b[0], a[1]], 0, 2 * PAGE), Some(vec![1, 1]));
        // Too few pages for the bytes, or an unknown one.
        assert_eq!(lengths(&a, 0, 3 * PAGE + 1), None);
        assert_eq!(lengths(&[a[0], 0x10], 0, 2 * PAGE), None);
        assert_eq!(lengths(&a, usize::MAX, 2), None);
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn writes_cross_runs_and_allocations() {
        let (a, b) = (allocate(2), allocate(1));
        let pages = [a[0], a[1], b[0]];
        let data: Vec<u8> = (0..2 * PAGE + 64).map(|i| (i * 7 % 251) as u8).collect();
        let offset = PAGE - 32;
        // Past the third page: the second run is too short.
        assert!(!write_physical(&pages, offset, &data));
        assert!(write_physical(&pages, offset, &data[..2 * PAGE]));
        let seen: Vec<u8> = pages.iter().flat_map(|&p| page_bytes(p)).collect();
        assert!(seen[..offset].iter().all(|&b| b == 0), "before the offset");
        assert_eq!(seen[offset..offset + 2 * PAGE], data[..2 * PAGE]);
        assert!(seen[offset + 2 * PAGE..].iter().all(|&b| b == 0), "after");
        assert!(
            !write_physical(&[a[0], 0x10], 0, &data[..PAGE + 1]),
            "unknown page"
        );
        assert_eq!(XMemFreePhysicalPages(2, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    /// Pages say where the title has them mapped, byte for byte (after
    /// fork PR #571's test; its runs are whole pages).
    #[test]
    fn pages_say_where_they_are_mapped() {
        let pages = allocate(3);
        let reserve = |n: usize| {
            let at = XMemVirtualAlloc(
                std::ptr::null_mut(),
                n * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            );
            assert!(!at.is_null());
            at
        };
        // `b` keeps a page unmapped at either end, so that no run at `b`
        // ever touches one at `a`, wherever the host puts the two.
        let (a, b) = (reserve(3), reserve(4));
        assert!(shown_at(&pages, 0, 3 * PAGE).is_empty(), "mapped nowhere");
        // All three at `a`; the last two at `b`, from its second page on.
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        let second = b.wrapping_byte_add(PAGE);
        assert_eq!(XMemMapPhysicalPages(second, 2, pages[1..].as_ptr()), second);
        let (a, second) = (a as usize, second as usize);
        let sorted = |mut runs: Vec<(usize, usize)>| {
            runs.sort_unstable();
            runs
        };
        assert_eq!(shown_at(&pages, 0, PAGE), vec![(a, PAGE)]);
        // A request for part of a page names those bytes alone.
        assert_eq!(shown_at(&pages, 0x4000, 0x3000), vec![(a + 0x4000, 0x3000)]);
        // Across two pages, shown at two addresses each: one run at each.
        assert_eq!(
            shown_at(&pages, PAGE + 1, PAGE),
            sorted(vec![(a + PAGE + 1, PAGE), (second + 1, PAGE)])
        );
        // A page unmapped in the middle of a view: the rest still shows.
        let middle = (a + PAGE) as *mut c_void;
        assert_eq!(XMemMapPhysicalPages(middle, 1, std::ptr::null()), middle);
        assert_eq!(
            shown_at(&pages, 0, 3 * PAGE),
            sorted(vec![(a, PAGE), (a + 2 * PAGE, PAGE), (second, 2 * PAGE)])
        );
        // Too few pages for the bytes: nothing (the write fails too).
        assert!(shown_at(&pages, 0, 3 * PAGE + 1).is_empty());
        for (at, n) in [(a, 3), (second, 2)] {
            let at = at as *mut c_void;
            assert_eq!(XMemMapPhysicalPages(at, n, std::ptr::null()), at);
        }
        assert!(shown_at(&pages, 0, 3 * PAGE).is_empty());
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn page_windows_cover_one_run_in_place() {
        let (a, b) = (allocate(3), allocate(1));
        let (mut window, _) = page_window(&a, PAGE + 3, PAGE).expect("one run");
        assert_eq!(window.bytes().len(), PAGE);
        window.bytes().fill(0x5a);
        drop(window);
        let (second, third) = (page_bytes(a[1]), page_bytes(a[2]));
        assert!(second[..3].iter().all(|&b| b == 0));
        assert!(second[3..].iter().all(|&b| b == 0x5a));
        assert!(third[..3].iter().all(|&b| b == 0x5a));
        assert!(third[3..].iter().all(|&b| b == 0));
        // Several runs, or an unknown page: no window.
        assert!(page_window(&[a[0], b[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[a[1], a[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[0x10], 0, 1).is_none());
        // One page of several is still one run.
        assert!(page_window(&[a[0], b[0]], 0, PAGE).is_some());
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn a_map_past_the_address_space_maps_nothing() {
        let page = [0x10usize];
        assert!(XMemMapPhysicalPages(usize::MAX as *mut c_void, 1, page.as_ptr()).is_null());
        assert!(XMemMapPhysicalPages(PAGE as *mut c_void, usize::MAX / 2, page.as_ptr()).is_null());
    }

    #[test]
    fn cut_calls_map_and_unmap_as_the_full_ones() {
        // Either way gives the same mappings (other tests may run meanwhile
        // with it on; that is fine for them too).
        MAP_CUTS.store(2, Ordering::Relaxed);
        let pages = allocate(4);
        let at = XMemVirtualAlloc(
            std::ptr::null_mut(),
            6 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        ) as usize;
        assert_ne!(at, 0);
        let a = |k: usize| (at + k * PAGE) as *mut c_void;
        // Committed once by this view ...
        assert_eq!(XMemMapPhysicalPages(a(0), 2, pages.as_ptr()), a(0));
        // SAFETY: mapped just now.
        unsafe { a(1).cast::<u8>().write(7) };
        assert_eq!(XMemMapPhysicalPages(a(0), 2, std::ptr::null()), a(0));
        // ... then shown elsewhere with no commit of its own: still
        // committed, and writable, with what was written.
        assert_eq!(XMemMapPhysicalPages(a(4), 2, pages.as_ptr()), a(4));
        assert_eq!(query(a(5)).host.State, MEM_COMMIT);
        // SAFETY: mapped just now.
        unsafe {
            assert_eq!(a(5).cast::<u8>().read(), 7);
            a(5).cast::<u8>().write(9);
        }
        assert_eq!(page_bytes(pages[1])[0], 9);
        assert_eq!(XMemMapPhysicalPages(a(4), 2, std::ptr::null()), a(4));
        // Pages unmapped one by one leave a placeholder each; a scatter call
        // over consecutive addresses there still maps (run 179 stopped at
        // the first such call when they went as one view).
        for k in 0..3 {
            assert_eq!(XMemMapPhysicalPages(a(k), 1, &pages[k]), a(k));
        }
        for k in 0..3 {
            assert_eq!(XMemMapPhysicalPages(a(k), 1, std::ptr::null()), a(k));
        }
        // One view over them fails (what the title would see as a failed
        // mapping): the reason scatter entries go one page at a time.
        assert!(XMemMapPhysicalPages(a(0), 3, pages.as_ptr()).is_null());
        assert_eq!(XMemMapPhysicalPages(a(0), 3, std::ptr::null()), a(0));
        let addresses = [a(0), a(1), a(2), a(4), a(5)];
        let list = [pages[0], pages[1], pages[3], pages[2], pages[2]];
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 5, list.as_ptr()),
            1
        );
        for (&address, &page) in addresses.iter().zip(&list) {
            assert_eq!(query(address).host.State, MEM_COMMIT);
            let slice = physical().pages.get(&page).cloned().unwrap();
            let shown =
                physical()
                    .views
                    .range(..=address as usize)
                    .next_back()
                    .map(|(base, (_, s))| {
                        (
                            s.index + (address as usize - base) / PAGE,
                            Arc::as_ptr(&s.section),
                        )
                    });
            assert_eq!(shown, Some((slice.index, Arc::as_ptr(&slice.section))));
        }
        assert_eq!(query(a(3)).host.State, MEM_RESERVE);
        let clear = [0usize, 0, 0];
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses[1..4].as_ptr(), 3, clear.as_ptr()),
            1
        );
        assert_eq!(query(a(0)).host.State, MEM_COMMIT);
        for k in [1, 2, 4] {
            assert_eq!(query(a(k)).host.State, MEM_RESERVE);
        }
        assert_eq!(query(a(5)).host.State, MEM_COMMIT);
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 5, std::ptr::null()),
            1
        );
        for address in addresses {
            assert_eq!(query(address).host.State, MEM_RESERVE);
        }
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
        MAP_CUTS.store(0, Ordering::Relaxed);
    }

    /// What [`map_cuts`] rests on, of Windows itself: a page of a
    /// `SEC_RESERVE` section committed through one view is committed in every
    /// other, before and after that view goes, read-write in a new one whatever
    /// the protection of the old, and nothing decommits it.
    #[test]
    fn serial_a_section_page_stays_committed_whatever_its_views_do() {
        use windows_sys::Win32::System::Memory::{
            FILE_MAP_WRITE, MEM_DECOMMIT, MapViewOfFile, PAGE_READONLY, UnmapViewOfFile,
            VirtualProtect,
        };
        // SAFETY: a section, its views and plain queries, all ours; bytes are
        // touched only where the page was seen committed.
        unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_RESERVE,
                0,
                (4 * PAGE) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = || MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 0);
            let at = |v: MEMORY_MAPPED_VIEW_ADDRESS, p: usize| v.Value.wrapping_byte_add(p * PAGE);
            let state = |p: *mut c_void| query(p).host.State;
            let (a, b) = (view(), view());
            assert!(!a.Value.is_null() && !b.Value.is_null());
            assert_eq!(state(at(b, 1)), MEM_RESERVE);
            assert!(!VirtualAlloc(at(a, 1), PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
            at(a, 1).cast::<u8>().write(7);
            assert_eq!(state(at(b, 1)), MEM_COMMIT, "through the other view");
            assert_eq!(state(at(b, 2)), MEM_RESERVE, "that page alone");
            for v in [a, b] {
                assert_eq!(VirtualFree(at(v, 1), PAGE, MEM_DECOMMIT), 0, "refused");
            }
            let mut old = 0;
            assert_ne!(VirtualProtect(at(a, 1), PAGE, PAGE_READONLY, &mut old), 0);
            assert_ne!(UnmapViewOfFile(a), 0);
            assert_ne!(UnmapViewOfFile(b), 0);
            // No view at all, then a new one.
            let c = view();
            assert_eq!(state(at(c, 1)), MEM_COMMIT);
            assert_eq!(query(at(c, 1)).host.Protect, PAGE_READWRITE);
            assert_eq!(at(c, 1).cast::<u8>().read(), 7);
            at(c, 1).cast::<u8>().write(9);
            assert_ne!(UnmapViewOfFile(c), 0);
            CloseHandle(section);
        }
    }

    /// A page that either the title's view or ours has committed counts as
    /// committed for both, and no other page does.
    #[test]
    fn a_commit_counts_for_the_titles_views_and_ours() {
        let bits = |p: usize| {
            let slice = physical().pages.get(&p).cloned().unwrap();
            let s = &slice.section;
            (s.2.is_set(slice.index), s.3.is_set(slice.index))
        };
        let pages = allocate(4);
        let at = XMemVirtualAlloc(
            std::ptr::null_mut(),
            4 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        // Written through our view first, then mapped.
        assert!(write_physical(&pages[..1], 0, &[7; 16]));
        // (Unless another test has the switch elsewhere just now.)
        if alias_cuts() {
            assert_eq!(bits(pages[0]), (true, true));
        }
        assert_eq!(bits(pages[1]), (false, false));
        assert_eq!(XMemMapPhysicalPages(at, 1, pages.as_ptr()), at);
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { at.cast::<u8>().read() }, 7);
        // Mapped first, then written through ours.
        let two = at.wrapping_byte_add(PAGE);
        assert_eq!(XMemMapPhysicalPages(two, 1, pages[1..].as_ptr()), two);
        assert!(write_physical(&pages[1..2], PAGE - 16, &[9; 16]));
        assert_eq!(bits(pages[1]), (true, true));
        // SAFETY: as above.
        unsafe {
            assert_eq!(two.cast::<u8>().add(PAGE - 1).read(), 9);
            assert_eq!(two.cast::<u8>().read(), 0);
        }
        assert_eq!(bits(pages[2]), (false, false));
        assert_eq!(XMemMapPhysicalPages(at, 4, std::ptr::null()), at);
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    /// What a commit of ours costs of a page that a title view has committed,
    /// against the look at its bit. On Windows only (wine commits a section
    /// whole and makes no call): `--ignored --nocapture`, release build.
    #[test]
    #[ignore]
    fn serial_alias_cuts_microbench() {
        const N: usize = 512;
        let pages = allocate(N);
        let at = XMemVirtualAlloc(
            std::ptr::null_mut(),
            N * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert_eq!(XMemMapPhysicalPages(at, N, pages.as_ptr()), at);
        let slices: Vec<Slice> = {
            let physical = physical();
            pages.iter().map(|p| physical.pages[p].clone()).collect()
        };
        let us = |f: &dyn Fn(&Slice, usize)| {
            let t = std::time::Instant::now();
            for s in &slices {
                f(s, s.section.alias().unwrap());
            }
            t.elapsed().as_secs_f64() * 1e6 / N as f64
        };
        let cut = us(&|s, a| assert!(s.section.commit_in_alias(a, a + s.index * PAGE, PAGE)));
        let call = us(&|s, a| assert!(commit(a + s.index * PAGE, PAGE)));
        eprintln!("bench a page of our view: committed again {call:.2} us, by its bit {cut:.2} us");
        assert_eq!(XMemMapPhysicalPages(at, N, std::ptr::null()), at);
        assert_eq!(XMemFreePhysicalPages(N, pages.as_ptr()), 1);
    }

    /// Pages freed and allocated again are a new section's: committed anew.
    #[test]
    fn a_new_allocation_has_no_committed_pages() {
        let committed = |p: usize| {
            let slice = physical().pages.get(&p).cloned().unwrap();
            slice.section.3.is_set(slice.index)
        };
        for _ in 0..2 {
            let pages = allocate(2);
            assert!(!committed(pages[0]) && !committed(pages[1]));
            let at = XMemVirtualAlloc(
                std::ptr::null_mut(),
                2 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            );
            assert_eq!(XMemMapPhysicalPages(at, 1, pages.as_ptr()), at);
            assert!(!committed(pages[1]), "not mapped, not committed");
            // (Unless another test has the switch elsewhere just now.)
            if map_cuts() {
                assert!(committed(pages[0]));
            }
            assert_eq!(XMemMapPhysicalPages(at, 1, std::ptr::null()), at);
            assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
        }
    }

    /// Mappings as the title makes them take nothing from the heap here once the
    /// lists are there: two small blocks for a page mapped anew are left, of
    /// `victory_mem::committed`'s span sets (and some nodes of its trees).
    #[test]
    fn serial_remaps_keep_their_lists() {
        let _serial = engine::tests::serial_guard();
        const N: usize = 16;
        let pages = allocate(2 * N);
        // (Pages unmapped one by one leave a placeholder each, which no larger
        // view spans: a range for each kind.)
        let range = || {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                N * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            )
        };
        let (split, at, far) = (range(), range(), range());
        let addresses: Vec<*mut c_void> =
            (0..N).map(|k| split.wrapping_byte_add(k * PAGE)).collect();
        let none = std::ptr::null();
        let scatter = |i: usize| {
            let pages = pages[(i % 2) * N..].as_ptr();
            assert_eq!(XMemMapPhysicalPagesScatter(addresses.as_ptr(), N, pages), 1);
        };
        let whole = |i: usize| {
            let pages = pages[(i % 2) * N..].as_ptr();
            assert_eq!(XMemMapPhysicalPages(at, N, pages), at);
            assert_eq!(XMemMapPhysicalPages(at, N, none), at);
        };
        let alias = |i: usize| {
            if i == 0 {
                assert_eq!(XMemMapPhysicalPages(at, N, pages.as_ptr()), at);
            }
            assert!(map_alias(far as u64, at as u64, (N * PAGE) as u64));
            assert!(map_alias(far as u64, 0, (N * PAGE) as u64));
        };
        let kinds: [(&str, &dyn Fn(usize)); 3] =
            [("scatter", &scatter), ("pages", &whole), ("alias", &alias)];
        for (name, f) in kinds {
            (0..4).for_each(f);
            const ROUNDS: usize = 40;
            let t = std::time::Instant::now();
            let [n, bytes] = heap_count::counted(|| (0..ROUNDS).for_each(f));
            let us = t.elapsed().as_secs_f64() * 1e6 / ROUNDS as f64;
            eprintln!(
                "bench {name}, {N} pages: {:.1} blocks, {:.0} bytes, {us:.0} us a round",
                n as f64 / ROUNDS as f64,
                bytes as f64 / ROUNDS as f64
            );
            assert!(n <= (5 * N / 2 * ROUNDS) as u64, "{name}: {n} blocks");
        }
        for at in [split, at] {
            assert_eq!(XMemMapPhysicalPages(at, N, none), at);
        }
        assert_eq!(XMemFreePhysicalPages(2 * N, pages.as_ptr()), 1);
    }

    #[test]
    fn section_split_is_64_mb_unless_told() {
        assert_eq!(split_mb(None), 64);
        assert_eq!(split_mb(Some("x")), 64);
        assert_eq!(split_mb(Some(" 128 ")), 128);
        assert_eq!(split_mb(Some("0")), 0);
    }

    #[test]
    fn split_sections_map_and_write_across_their_seams() {
        // Two pages a section (other tests may run meanwhile with it on;
        // that is fine for them too).
        SECTION_SPLIT.store(2, Ordering::Relaxed);
        let pages = allocate(5);
        SECTION_SPLIT.store(0, Ordering::Relaxed);
        let section = |p: usize| Arc::as_ptr(&physical().pages.get(&p).unwrap().section);
        assert_eq!(section(pages[0]), section(pages[1]));
        assert_ne!(section(pages[1]), section(pages[2]));
        assert_eq!(section(pages[2]), section(pages[3]));
        assert_ne!(section(pages[3]), section(pages[4]));
        // Runs stop at the seams.
        let lengths =
            runs(&pages, 0, 5 * PAGE).map(|r| r.iter().map(|&(_, n)| n).collect::<Vec<_>>());
        assert_eq!(lengths, Some(vec![2, 2, 1]));
        // Mapped as one range: three views, one address range.
        let at = XMemVirtualAlloc(
            std::ptr::null_mut(),
            5 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!at.is_null());
        assert_eq!(XMemMapPhysicalPages(at, 5, pages.as_ptr()), at);
        // SAFETY: five pages mapped just now.
        let title = unsafe { std::slice::from_raw_parts_mut(at.cast::<u8>(), 5 * PAGE) };
        title.fill(0x11);
        // A DirectStorage write across a seam, then read where the title
        // sees it and through views of our own.
        let data: Vec<u8> = (0..2 * PAGE).map(|i| (i % 253) as u8).collect();
        assert!(
            page_window(&pages, PAGE + 7, 2 * PAGE).is_none(),
            "two sections"
        );
        assert!(write_physical(&pages, PAGE + 7, &data));
        assert_eq!(title[PAGE + 7..3 * PAGE + 7], data[..]);
        assert_eq!(title[PAGE + 6], 0x11);
        assert_eq!(title[3 * PAGE + 7], 0x11);
        assert_eq!(page_bytes(pages[2])[..], data[PAGE - 7..2 * PAGE - 7]);
        assert_eq!(XMemMapPhysicalPages(at, 5, std::ptr::null()), at);
        assert_eq!(XMemFreePhysicalPages(5, pages.as_ptr()), 1);
    }

    /// The mapping tests above, with the vk memory engine attached (its
    /// window over addresses nothing here maps at, so the feed runs and
    /// guards nothing): mapping, aliasing, unmapping and cutting views work
    /// as before.
    #[test]
    fn serial_mapping_works_with_an_engine_attached() {
        let _serial = engine::tests::serial_guard();
        let engine = Arc::new(victory_mem::Engine::new(victory_mem::Range::new(
            1 << 44,
            PAGE as u64,
        )));
        engine::attach(engine);
        physical_pages_map_alias_and_unmap();
        mapping_no_pages_changes_nothing();
        pages_say_where_they_are_mapped();
        cut_calls_map_and_unmap_as_the_full_ones();
        split_sections_map_and_write_across_their_seams();
    }

    #[test]
    fn section_views_write_what_own_views_do() {
        // Either way gives the same bytes (other tests may run meanwhile
        // with it on; that is fine for them too).
        SECTION_VIEWS.store(2, Ordering::Relaxed);
        let (a, b) = (allocate(3), allocate(1));
        // A window, twice on the same page (small textures share pages):
        // each writes its own bytes only.
        for (offset, byte) in [(PAGE + 3, 0x5a), (PAGE / 2, 0x33)] {
            let (mut window, _) = page_window(&a, offset, PAGE / 4).expect("one run");
            assert!(window.view.shared.is_some());
            window.bytes().fill(byte);
        }
        let (first, second) = (page_bytes(a[0]), page_bytes(a[1]));
        assert!(first[..PAGE / 2].iter().all(|&b| b == 0));
        assert!(
            first[PAGE / 2..PAGE / 2 + PAGE / 4]
                .iter()
                .all(|&b| b == 0x33)
        );
        assert!(first[PAGE / 2 + PAGE / 4..].iter().all(|&b| b == 0));
        assert!(second[..3].iter().all(|&b| b == 0));
        assert!(second[3..3 + PAGE / 4].iter().all(|&b| b == 0x5a));
        assert!(second[3 + PAGE / 4..].iter().all(|&b| b == 0));
        // Across runs and sections, as `write_physical` with views of its own.
        let pages = [a[2], b[0]];
        let data: Vec<u8> = (0..PAGE + 64).map(|i| (i * 7 % 251) as u8).collect();
        assert!(write_physical(&pages, PAGE - 32, &data[..PAGE]));
        let seen: Vec<u8> = pages.iter().flat_map(|&p| page_bytes(p)).collect();
        assert!(seen[..PAGE - 32].iter().all(|&b| b == 0));
        assert_eq!(seen[PAGE - 32..2 * PAGE - 32], data[..PAGE]);
        // A title view of the pages sees the bytes too.
        let at = XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!at.is_null());
        assert_eq!(XMemMapPhysicalPages(at, 2, a.as_ptr()), at);
        // SAFETY: just mapped, two pages.
        let shown = unsafe { std::slice::from_raw_parts(at.cast::<u8>(), 2 * PAGE) };
        assert_eq!(shown[PAGE / 2], 0x33);
        assert_eq!(shown[PAGE + 3], 0x5a);
        assert_eq!(XMemMapPhysicalPages(at, 2, std::ptr::null()), at);
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
        SECTION_VIEWS.store(0, Ordering::Relaxed);
    }

    /// H18a: what the title sees at each page of `[at, at + n pages)`: the
    /// section page shown (by its key), its state and protection, and its
    /// first and last words.
    fn seen(at: *mut c_void, n: usize) -> Vec<(Option<(usize, usize)>, u32, u32, u64, u64)> {
        (0..n)
            .map(|k| {
                let a = at as usize + k * PAGE;
                let key = slice_shown(&physical(), a).map(|s| s.key(0));
                let q = query(a as *const c_void).host;
                let words = if q.State == MEM_COMMIT {
                    // SAFETY: committed, and readable when the protection says so.
                    unsafe {
                        (
                            std::ptr::read_volatile(a as *const u64),
                            std::ptr::read_volatile((a + PAGE - 8) as *const u64),
                        )
                    }
                } else {
                    (0, 0)
                };
                (key, q.State, q.Protect, words.0, words.1)
            })
            .collect()
    }

    /// H18a (`VICTORY_REMAP_OPT`): one script of remaps, run with the
    /// switch off and on over fresh pages, leaves every page exactly as the
    /// title sees it (the section page shown, its state and protection, its
    /// bytes) the same both ways, after every step. On: a remap of the page
    /// already shown (in a larger view, too) and an unmap of nothing change
    /// nothing and are counted; a page the title protected read-only is
    /// remapped in full (and so read-write again, as before); real remaps
    /// and a GPU page copy go the full way. Process-global switch: `serial_`.
    #[test]
    fn serial_remap_opt_changes_nothing_the_title_can_see() {
        use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
        let _serial = engine::tests::serial_guard();
        const N: usize = 6;
        let script = |on: bool| {
            REMAP_OPT.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            let mut pages = [0usize; N];
            let mut n = N;
            assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
            let a = XMemVirtualAlloc(
                std::ptr::null_mut(),
                (N + 2) * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            );
            assert!(!a.is_null());
            let at = |k: usize| a.wrapping_byte_add(k * PAGE);
            let mut states = Vec::new();
            // Pages 0..4 as one view; their bytes.
            assert_eq!(XMemMapPhysicalPages(a, 4, pages.as_ptr()), a);
            for k in 0..4 {
                // SAFETY: mapped read-write.
                unsafe {
                    at(k).cast::<u64>().write(0x1000 + k as u64);
                    at(k + 1).cast::<u64>().sub(1).write(0x2000 + k as u64);
                }
            }
            states.push(seen(a, N + 2));
            let same = REMAP_SAME.each_ref().map(|c| c.load(Ordering::Relaxed));
            // 1. The page already shown, inside the 4-page view.
            assert_eq!(XMemMapPhysicalPages(at(1), 1, pages[1..].as_ptr()), at(1));
            states.push(seen(a, N + 2));
            // 2. Two pages already shown, as one call.
            assert_eq!(XMemMapPhysicalPages(at(2), 2, pages[2..].as_ptr()), at(2));
            states.push(seen(a, N + 2));
            // 3. An unmap of nothing (pages 5, 6 were never mapped).
            assert_eq!(XMemMapPhysicalPages(at(5), 2, std::ptr::null()), at(5));
            states.push(seen(a, N + 2));
            if on {
                let now = REMAP_SAME.each_ref().map(|c| c.load(Ordering::Relaxed));
                assert!(now[0] >= same[0] + 2, "two maps that changed nothing");
                assert!(now[1] > same[1], "an unmap of nothing");
                // Not cut: still one view of four pages.
                assert_eq!(
                    physical().views.get(&(a as usize)).map(|v| v.0),
                    Some(4 * PAGE)
                );
            }
            // 4. The title protects page 0 read-only, then maps it again:
            // the full change (read-write again, both ways).
            let mut old = 0;
            // SAFETY: a mapped view of ours.
            assert_ne!(
                unsafe { VirtualProtect(a, PAGE, PAGE_READONLY, &mut old) },
                0
            );
            assert_eq!(XMemMapPhysicalPages(a, 1, pages.as_ptr()), a);
            assert_eq!(query(a).host.Protect, PAGE_READWRITE);
            states.push(seen(a, N + 2));
            // 5. Real remaps: page 4, then 5, then 4 again at page 3's
            // address (the first cuts the view of pages 1-3).
            for &p in &[4usize, 5, 4] {
                assert_eq!(XMemMapPhysicalPages(at(3), 1, pages[p..].as_ptr()), at(3));
                // SAFETY: mapped read-write.
                unsafe { at(3).cast::<u64>().write(0x3000 + p as u64) };
                states.push(seen(a, N + 2));
            }
            // 6. A scatter of the page shown, and a GPU page copy of what
            // page 2 shows to page 6, twice (the second changes nothing).
            let addresses = [at(2)];
            assert_eq!(
                XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, pages[2..].as_ptr()),
                1
            );
            states.push(seen(a, N + 2));
            for _ in 0..2 {
                assert!(map_alias(at(6) as u64, at(2) as u64, PAGE as u64));
                states.push(seen(a, N + 2));
            }
            // 7. Everything away (an unmap over views and holes).
            assert_eq!(XMemMapPhysicalPages(a, N + 2, std::ptr::null()), a);
            states.push(seen(a, N + 2));
            assert_eq!(XMemFreePhysicalPages(N, pages.as_ptr()), 1);
            // Keys name sections by address: compare them as "which of
            // this run's pages", in order of first sight.
            let mut names: Vec<(usize, usize)> = Vec::new();
            states
                .into_iter()
                .map(|step| {
                    step.into_iter()
                        .map(|(key, state, protect, w0, w1)| {
                            let name = key.map(|k| match names.iter().position(|&x| x == k) {
                                Some(i) => i,
                                None => {
                                    names.push(k);
                                    names.len() - 1
                                }
                            });
                            (name, state, protect, w0, w1)
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        };
        let off = script(false);
        let on = script(true);
        REMAP_OPT.store(0, Ordering::Relaxed);
        assert_eq!(off.len(), on.len());
        for (i, (a, b)) in off.iter().zip(&on).enumerate() {
            assert_eq!(a, b, "step {i}: what the title sees, switch off vs on");
        }
    }

    /// H18a microbench (`VICTORY_REMAP_OPT` off vs on, 1,000 remaps each):
    /// (a) remaps of the page already shown at a random one of 64 one-page
    /// views (what changes nothing); (b) real remaps, two pages in turn at
    /// one address (the switch must cost them nothing measurable). Every
    /// remap checked (the page shown, its bytes); the times printed, and (a)
    /// on must be at least 3x faster (no system call but a `VirtualQuery`).
    /// Off and on in turn, 100 calls a block, the first of each pair
    /// alternating. This PC, 12-15: (a) 32 -> 2.1 us a call (15x); (b)
    /// 38-41 us both ways (0.96-1.04x, noise).
    /// Times real system calls: `serial_`.
    #[test]
    fn serial_remap_opt_microbench_1000_remaps() {
        let _serial = engine::tests::serial_guard();
        const VIEWS: usize = 64;
        const CALLS: usize = 1000;
        let mut pages = [0usize; VIEWS + 2];
        let mut n = pages.len();
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            (VIEWS + 1) * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        let at = |k: usize| a.wrapping_byte_add(k * PAGE);
        for k in 0..VIEWS {
            assert_eq!(XMemMapPhysicalPages(at(k), 1, pages[k..].as_ptr()), at(k));
            // SAFETY: mapped read-write.
            unsafe { at(k).cast::<u64>().write(k as u64 + 1) };
        }
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // Off and on in turn, in blocks of 100 (no drift between the two).
        const BLOCK: usize = 100;
        let mut same = |on: bool| {
            REMAP_OPT.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            let t = std::time::Instant::now();
            for _ in 0..BLOCK {
                let k = (next() % VIEWS as u64) as usize;
                assert_eq!(XMemMapPhysicalPages(at(k), 1, pages[k..].as_ptr()), at(k));
                // SAFETY: mapped read-write.
                assert_eq!(unsafe { at(k).cast::<u64>().read() }, k as u64 + 1);
            }
            t.elapsed()
        };
        let (mut same_off, mut same_on) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
        for r in 0..CALLS / BLOCK {
            // Which goes first alternates too (the kernel's deferred work
            // of a block falls on the next).
            if r % 2 == 0 {
                same_off += same(false);
                same_on += same(true);
            } else {
                same_on += same(true);
                same_off += same(false);
            }
        }
        let swap = |on: bool| {
            REMAP_OPT.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            let t = std::time::Instant::now();
            for i in 0..BLOCK {
                let p = VIEWS + (i & 1);
                assert_eq!(
                    XMemMapPhysicalPages(at(VIEWS), 1, pages[p..].as_ptr()),
                    at(VIEWS)
                );
                // SAFETY: mapped read-write.
                unsafe {
                    let w = at(VIEWS).cast::<u64>();
                    w.write(p as u64);
                    assert_eq!(w.read(), p as u64);
                }
            }
            t.elapsed()
        };
        let (mut swap_off, mut swap_on) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
        for r in 0..CALLS / BLOCK {
            if r % 2 == 0 {
                swap_off += swap(false);
                swap_on += swap(true);
            } else {
                swap_on += swap(true);
                swap_off += swap(false);
            }
        }
        REMAP_OPT.store(0, Ordering::Relaxed);
        let us = |d: std::time::Duration| d.as_secs_f64() * 1e6 / CALLS as f64;
        eprintln!(
            "H18a remap microbench, {CALLS} calls each: same page off {:.2} us/call, on {:.2} us/call ({:.1}x); real remap off {:.2} us/call, on {:.2} us/call ({:.2}x)",
            us(same_off),
            us(same_on),
            same_off.as_secs_f64() / same_on.as_secs_f64().max(1e-9),
            us(swap_off),
            us(swap_on),
            swap_off.as_secs_f64() / swap_on.as_secs_f64().max(1e-9),
        );
        assert!(
            same_on * 3 < same_off,
            "a remap that changes nothing: {same_on:?} on vs {same_off:?} off"
        );
        assert_eq!(XMemMapPhysicalPages(a, VIEWS + 1, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(pages.len(), pages.as_ptr()), 1);
    }
}
