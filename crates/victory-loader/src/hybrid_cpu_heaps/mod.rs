//! Hybrid No-UMA Layer B1: move verified pure-CPU title allocations off
//! `xmem` (`MEM_WRITE_WATCH` / GPU tracking) and the DStorage page-pool arena
//! onto plain Windows `VirtualAlloc2(..., PAGE_READWRITE)` memory.
//!
//! Reference: `SavageCore/EngineHook` commit `a0f91fcef` (GPL-3.0-or-later):
//! - `crates/enginehook-adapter/src/cpu_heaps/{mod,first_use}.rs`
//! - `crates/enginehook-adapter/src/cpu_alloc_sites/{mod,scratch,fxdb,audio}.rs`
//!
//! **Intentionally NOT bypassed in Layer B1 (kept on `xmem`):**
//! - `cpu_heaps` slot 0 (`0x1e1d181`, 1,172 MiB, `0x22004`): QFV's Vulkan
//!   backend host-imports this arena (`arena 1`, `0x100000000`).
//! - `cpu_heaps` slot 2 (`0x1e1d4d6`, 2,199 MiB, `0x2404`): Class C placed on
//!   the card (`arena 2`); reserved for Layer B2 on-demand 2 MiB commit.
//! - `arena_cpu_buffer` (`0x1962d61` / `0x186cd84`): can back downloaded
//!   textures created over the block.
//! - `streaming_physical_pages_skip` (`0x1d488bf`): skipped console page table
//!   call kept untouched.
//!
//! **Switches (all default ON; `=0` off):**
//! - `VICTORY_HYBRID_CPU_HEAPS=0`: disable all Layer B1 hooks.
//! - `VICTORY_HYBRID_SLOT4_FIRST_USE=0`: leave slot 4 (563 MiB) on `xmem`.
//! - `VICTORY_HYBRID_SLOT5=0`: leave slot 5 (596 MiB, verified 0 GPU refs in
//!   run 3212) on `xmem`.
//! - `VICTORY_HYBRID_STREAMING_CPU_HEAP=0`: leave the 20 MiB streaming CPU heap
//!   on `xmem`.
//! - `VICTORY_HYBRID_AUDIO_CPU_BUFFERS=0`: leave the 13 MiB audio CPU buffers
//!   on `xmem`.
//! - `VICTORY_HYBRID_SCRATCH_HEAP=0`: leave the ~900 MiB scratch host block on
//!   the DStorage page-pool arena.
//! - `VICTORY_HYBRID_FXDB_BUFFER=0`: leave transient FXDB file buffers on the
//!   DStorage page-pool arena.

use std::sync::atomic::{AtomicBool, Ordering};

/// Retail `1.0.2.1` executable BLAKE3 prefix (same as `title_hooks::BUILD`).
pub const BUILD: &str = "b99f876b74d4a77f";

/// Whether the slot 4 (563 MiB) first-use hook was installed this run.
static SLOT4_FIRST_USE_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Whether the slot 5 (596 MiB) pure-CPU heap hook was installed this run.
static SLOT5_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Minimum reported `ullTotalPhys` to allow 2 MiB non-pageable large pages
/// for `slot5` (22 GiB catches nominal 24 GB PCs whose firmware reserves
/// ~200–500 MiB below 24 GiB, while excluding ≤16 GB systems).
#[cfg(any(all(windows, target_arch = "x86_64"), test))]
pub(crate) const LARGE_PAGES_MIN_PHYS_BYTES: u64 = 22 << 30;

/// Returns `true` if `slot5` should attempt 2 MiB large pages (no
/// `MEM_WRITE_WATCH`) instead of 4 KiB pageable pages.
#[cfg(any(all(windows, target_arch = "x86_64"), test))]
pub(crate) fn slot5_wants_large_pages(total_phys_bytes: u64, title_large_pages_on: bool) -> bool {
    title_large_pages_on && total_phys_bytes >= LARGE_PAGES_MIN_PHYS_BYTES
}

/// Returns `true` if slot 4 (563 MiB) is managed by Layer B1's first-use hook.
pub fn slot4_first_use_active() -> bool {
    SLOT4_FIRST_USE_ACTIVE.load(Ordering::Acquire)
}

/// Returns `true` if slot 5 (596 MiB) is managed by Layer B1 (off `xmem` /
/// `MEM_WRITE_WATCH`).
pub fn slot5_active() -> bool {
    SLOT5_ACTIVE.load(Ordering::Acquire)
}

/// Verified call-site bytes from retail `game_scarlett_master.exe` (`1.0.2.1`).
pub(crate) struct Site {
    #[cfg_attr(not(test), allow(dead_code))]
    pub name: &'static str,
    pub rva: usize,
    pub bytes: [u8; 5],
}

pub(crate) const SITE_SLOT4_ALLOC: Site = Site {
    name: "cpu_heap_arena_slot4",
    rva: 0x1e1_d369,
    bytes: [0xe8, 0x52, 0x29, 0x12, 0x04],
};
pub(crate) const SITE_SLOT5_ALLOC: Site = Site {
    name: "cpu_heap_arena_slot5",
    rva: 0x1e1_d288,
    bytes: [0xe8, 0x33, 0x2a, 0x12, 0x04],
};
pub(crate) const SITE_CONSTRUCT_SLOTS_4_5: Site = Site {
    name: "cpu_heap_construct_slots_4_5",
    rva: 0x1e1_d3e5,
    bytes: [0xe8, 0x86, 0x6d, 0xef, 0xff],
};
pub(crate) const SITE_STREAMING_CPU_HEAP_ALLOC: Site = Site {
    name: "streaming_cpu_heap_alloc",
    rva: 0x5ba_6c30,
    bytes: [0xe8, 0x8b, 0x90, 0x39, 0x00],
};
pub(crate) const SITE_AUDIO_FIRST_ALLOC: Site = Site {
    name: "audio_cpu_buffer_first_alloc",
    rva: 0x1d6_e64f,
    bytes: [0xe8, 0x6c, 0x16, 0x1d, 0x04],
};
pub(crate) const SITE_AUDIO_SECOND_ALLOC: Site = Site {
    name: "audio_cpu_buffer_second_alloc",
    rva: 0x1d6_e67a,
    bytes: [0xe8, 0x41, 0x16, 0x1d, 0x04],
};
pub(crate) const SITE_SCRATCH_ALLOC: Site = Site {
    name: "streaming_scratch_heap_alloc",
    rva: 0x374_f3b4,
    bytes: [0xe8, 0x57, 0x39, 0x21, 0xfe],
};
pub(crate) const SITE_SCRATCH_FREE: Site = Site {
    name: "streaming_scratch_heap_free",
    rva: 0x1eb_9ffb,
    bytes: [0xe8, 0xc0, 0x29, 0x9b, 0xff],
};
pub(crate) const SITE_FXDB_ALLOC: Site = Site {
    name: "fxdb_file_buffer_alloc",
    rva: 0x5ca_c859,
    bytes: [0xe8, 0xd2, 0x7a, 0x36, 0xff],
};
pub(crate) const SITE_FXDB_FREE: Site = Site {
    name: "fxdb_file_buffer_free",
    rva: 0x5ca_c8dc,
    bytes: [0xe8, 0x7f, 0x22, 0x2e, 0xff],
};

/// All Layer B1 patched call sites (used by retail-exe unit tests).
#[cfg(test)]
pub(crate) const ALL_SITES: &[Site] = &[
    SITE_SLOT4_ALLOC,
    SITE_SLOT5_ALLOC,
    SITE_CONSTRUCT_SLOTS_4_5,
    SITE_STREAMING_CPU_HEAP_ALLOC,
    SITE_AUDIO_FIRST_ALLOC,
    SITE_AUDIO_SECOND_ALLOC,
    SITE_SCRATCH_ALLOC,
    SITE_SCRATCH_FREE,
    SITE_FXDB_ALLOC,
    SITE_FXDB_FREE,
];

/// Enabled switches for Layer B1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Enabled {
    pub slot4_first_use: bool,
    pub slot5: bool,
    pub streaming_cpu_heap: bool,
    pub audio_cpu_buffers: bool,
    pub scratch_heap: bool,
    pub fxdb_buffer: bool,
}

fn is_off(v: &str) -> bool {
    ["0", "off", "false", "no"]
        .iter()
        .any(|o| v.trim().eq_ignore_ascii_case(o))
}

fn switch_on(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) => {
            let v = v.trim();
            if v.is_empty() { default } else { !is_off(v) }
        }
        Err(_) => default,
    }
}

impl Enabled {
    pub fn from_env() -> Option<Self> {
        if !switch_on("VICTORY_HYBRID_CPU_HEAPS", true) {
            return None;
        }
        Some(Self {
            slot4_first_use: switch_on("VICTORY_HYBRID_SLOT4_FIRST_USE", true),
            slot5: switch_on("VICTORY_HYBRID_SLOT5", true),
            streaming_cpu_heap: switch_on("VICTORY_HYBRID_STREAMING_CPU_HEAP", true),
            audio_cpu_buffers: switch_on("VICTORY_HYBRID_AUDIO_CPU_BUFFERS", true),
            scratch_heap: switch_on("VICTORY_HYBRID_SCRATCH_HEAP", true),
            fxdb_buffer: switch_on("VICTORY_HYBRID_FXDB_BUFFER", true),
        })
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
mod imp {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Mutex, OnceLock};

    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, HANDLE};
    use windows_sys::Win32::System::Memory::{
        GetLargePageMinimum, MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER,
        MEM_RELEASE, MEM_RESERVE, MemExtendedParameterAddressRequirements, PAGE_READWRITE,
        VirtualAlloc, VirtualAlloc2, VirtualFree,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    use super::{
        SITE_AUDIO_FIRST_ALLOC, SITE_AUDIO_SECOND_ALLOC, SITE_CONSTRUCT_SLOTS_4_5, SITE_FXDB_ALLOC,
        SITE_FXDB_FREE, SITE_SCRATCH_ALLOC, SITE_SCRATCH_FREE, SITE_SLOT4_ALLOC, SITE_SLOT5_ALLOC,
        SITE_STREAMING_CPU_HEAP_ALLOC, slot5_wants_large_pages,
    };
    use crate::peng_cpu::patch::{Arena, check_bytes, retarget_call};

    const MIB: u64 = 1 << 20;
    const ARENA_ALIGNMENT: usize = 2 << 20;
    const FIRST_PAGE: usize = 4096;
    const MEM_LARGE_PAGES: u32 = 0x2000_0000;

    // Engine RVAs resolved against `image_base` before patching.
    const XMEM_ALLOC_RVA: usize = 0x5f3_fcc0;
    const CONSTRUCT_RVA: usize = 0x1d1_4170;
    const HEAP_TABLE_RVA: usize = 0x618_7fe0;
    const HEAP_ALLOCATE_RVA: usize = 0x4db_8160;
    const SCRATCH_ALLOC_RVA: usize = 0x196_2d10;
    const SCRATCH_FREE_RVA: usize = 0x186_c9c0;
    const FXDB_ALLOC_RVA: usize = 0x501_4330;
    const FXDB_FREE_RVA: usize = 0x4f8_eb60;

    // Known XMemVirtualAlloc shapes from EngineHook (a0f91fcef).
    const ARENA_TYPE: u32 = 0x2000_3000;
    const ARENA_FLAGS: u32 = 0x183;
    const ARENA_PROTECT: u32 = 0x2_2004;
    const CPU_TYPE: u32 = 0x2040_3000;
    const CPU_FLAGS: u32 = 0x181;
    const CPU_PROTECT: u32 = 0x4;

    // Original function pointers for fail-soft pass-through.
    static ORIG_XMEM_ALLOC: AtomicUsize = AtomicUsize::new(0);
    static ORIG_CONSTRUCT: AtomicUsize = AtomicUsize::new(0);
    static ENGINE_TABLE: AtomicUsize = AtomicUsize::new(0);
    static ORIG_HEAP_ALLOCATE: AtomicUsize = AtomicUsize::new(0);
    static ORIG_SCRATCH_ALLOC: AtomicUsize = AtomicUsize::new(0);
    static ORIG_SCRATCH_FREE: AtomicUsize = AtomicUsize::new(0);
    static ORIG_FXDB_ALLOC: AtomicUsize = AtomicUsize::new(0);
    static ORIG_FXDB_FREE: AtomicUsize = AtomicUsize::new(0);

    // Accounting for boot summary logging.
    static BYTES_SLOT4_RESERVED: AtomicU64 = AtomicU64::new(0);
    static BYTES_SLOT5: AtomicU64 = AtomicU64::new(0);
    static BYTES_STREAMING_CPU_HEAP: AtomicU64 = AtomicU64::new(0);
    static BYTES_AUDIO_CPU_BUFFERS: AtomicU64 = AtomicU64::new(0);
    static BYTES_SCRATCH_HEAP: AtomicU64 = AtomicU64::new(0);
    static BYTES_FXDB_BUFFERS: AtomicU64 = AtomicU64::new(0);

    // Slot 4 first-use state & Slot 5 one-shot base.
    const TABLE_BEFORE: usize = 1;
    const TABLE_METHODS: usize = 39;
    static SLOT4_BASE: AtomicUsize = AtomicUsize::new(0);
    static SLOT4_SIZE: AtomicUsize = AtomicUsize::new(0);
    static SLOT5_BASE: AtomicUsize = AtomicUsize::new(0);
    static SLOT4_TABLE: [AtomicUsize; TABLE_BEFORE + TABLE_METHODS] =
        [const { AtomicUsize::new(0) }; TABLE_BEFORE + TABLE_METHODS];

    // Live block tracking for DStorage-arena bypasses (scratch & fxdb).
    static SCRATCH_BLOCKS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
    static FXDB_BLOCKS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

    type XMemAllocFn = unsafe extern "system" fn(usize, usize, u32, u32, u32) -> *mut c_void;
    type ConstructFn = unsafe extern "system" fn(*mut usize, usize, usize) -> usize;
    type HeapAllocateFn = unsafe extern "system" fn(*mut usize, u64, u64) -> *mut c_void;
    type ScratchAllocFn = unsafe extern "system" fn(usize, u8) -> *mut c_void;
    type ScratchFreeFn = unsafe extern "system" fn(usize);
    type FxdbAllocFn = unsafe extern "system" fn(usize, u32) -> *mut c_void;
    type FxdbFreeFn = unsafe extern "system" fn(usize, usize, u32);

    fn os_reserve_2m(size: usize, kind: u32) -> *mut c_void {
        let mut req = MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: std::ptr::null_mut(),
            HighestEndingAddress: std::ptr::null_mut(),
            Alignment: ARENA_ALIGNMENT,
        };
        let mut param = MEM_EXTENDED_PARAMETER::default();
        param.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
        param.Anonymous2.Pointer = (&raw mut req).cast();
        // SAFETY: fresh allocation in this process; `req` and `param` outlive the call.
        unsafe {
            VirtualAlloc2(
                std::ptr::null_mut(),
                std::ptr::null(),
                size,
                kind,
                PAGE_READWRITE,
                &mut param,
                1,
            )
        }
    }

    fn os_alloc_plain(size: usize) -> *mut c_void {
        os_reserve_2m(size, MEM_RESERVE | MEM_COMMIT)
    }

    fn total_phys_bytes() -> u64 {
        #[repr(C)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }
        // SAFETY: `MemoryStatusEx` is plain-old-data with `dw_length` set to its exact byte size.
        let mut m: MemoryStatusEx = unsafe { std::mem::zeroed() };
        m.dw_length = std::mem::size_of::<MemoryStatusEx>() as u32;
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 {
            m.ull_total_phys
        } else {
            0
        }
    }

    /// Enables `SeLockMemoryPrivilege` on this process token (same logic as
    /// `victory_hle::modules::xmem::large::privilege`). Returns `false` if the
    /// account does not hold the privilege.
    fn enable_lock_memory_privilege() -> bool {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Luid {
            low_part: u32,
            high_part: i32,
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct LuidAndAttributes {
            luid: Luid,
            attributes: u32,
        }
        #[repr(C)]
        struct TokenPrivileges {
            privilege_count: u32,
            privileges: [LuidAndAttributes; 1],
        }
        const TOKEN_QUERY: u32 = 0x0008;
        const TOKEN_ADJUST_PRIVILEGES: u32 = 0x0020;
        const SE_PRIVILEGE_ENABLED: u32 = 0x0000_0002;
        #[link(name = "advapi32")]
        unsafe extern "system" {
            fn OpenProcessToken(
                process_handle: HANDLE,
                desired_access: u32,
                token_handle: *mut HANDLE,
            ) -> i32;
            fn LookupPrivilegeValueW(
                lp_system_name: *const u16,
                lp_name: *const u16,
                lp_luid: *mut Luid,
            ) -> i32;
            fn AdjustTokenPrivileges(
                token_handle: HANDLE,
                disable_all_privileges: i32,
                new_state: *const TokenPrivileges,
                buffer_length: u32,
                previous_state: *mut TokenPrivileges,
                return_length: *mut u32,
            ) -> i32;
        }
        static HELD: OnceLock<bool> = OnceLock::new();
        *HELD.get_or_init(|| {
            let name: Vec<u16> = "SeLockMemoryPrivilege\0".encode_utf16().collect();
            let mut token: HANDLE = std::ptr::null_mut();
            // SAFETY: our own process token, NUL-terminated UTF-16 name, and
            // plain-old-data structs; handle is closed once.
            unsafe {
                if OpenProcessToken(
                    GetCurrentProcess(),
                    TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY,
                    &mut token,
                ) == 0
                {
                    return false;
                }
                let mut new = TokenPrivileges {
                    privilege_count: 1,
                    privileges: [LuidAndAttributes {
                        luid: Luid {
                            low_part: 0,
                            high_part: 0,
                        },
                        attributes: SE_PRIVILEGE_ENABLED,
                    }],
                };
                let ok = LookupPrivilegeValueW(
                    std::ptr::null(),
                    name.as_ptr(),
                    &mut new.privileges[0].luid,
                ) != 0
                    && AdjustTokenPrivileges(
                        token,
                        0,
                        &new,
                        0,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                    ) != 0
                    // `AdjustTokenPrivileges` returns non-zero even when the
                    // privilege wasn't granted; `GetLastError() == 0` confirms.
                    && GetLastError() == 0;
                CloseHandle(token);
                ok
            }
        })
    }

    /// Allocates `size` bytes backed by 2 MiB large pages with NO
    /// `MEM_WRITE_WATCH`. Returns null if large pages are unavailable or
    /// `size` is not a multiple of 2 MiB.
    fn os_alloc_large_2m(size: usize) -> *mut c_void {
        // SAFETY: plain system query.
        let min_large = unsafe { GetLargePageMinimum() };
        if min_large != ARENA_ALIGNMENT
            || size == 0
            || !size.is_multiple_of(ARENA_ALIGNMENT)
            || !enable_lock_memory_privilege()
        {
            return std::ptr::null_mut();
        }
        os_reserve_2m(size, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES)
    }

    fn commit_range(base: usize, bytes: usize) -> bool {
        // SAFETY: committing pages inside a reservation we own.
        !unsafe { VirtualAlloc(base as *const c_void, bytes, MEM_COMMIT, PAGE_READWRITE) }.is_null()
    }

    unsafe fn call_orig_xmem(
        addr: usize,
        size: usize,
        type_: u32,
        flags: u32,
        protect: u32,
    ) -> *mut c_void {
        let orig = ORIG_XMEM_ALLOC.load(Ordering::Acquire);
        // SAFETY: verified target RVA from retail image.
        unsafe {
            std::mem::transmute::<usize, XMemAllocFn>(orig)(addr, size, type_, flags, protect)
        }
    }

    fn log_moved(what: &str, bytes: usize, base: usize, extra: &str) {
        let total = BYTES_SLOT4_RESERVED.load(Ordering::Relaxed)
            + BYTES_SLOT5.load(Ordering::Relaxed)
            + BYTES_STREAMING_CPU_HEAP.load(Ordering::Relaxed)
            + BYTES_AUDIO_CPU_BUFFERS.load(Ordering::Relaxed)
            + BYTES_SCRATCH_HEAP.load(Ordering::Relaxed)
            + BYTES_FXDB_BUFFERS.load(Ordering::Relaxed);
        tracing::info!(
            what,
            mb = bytes as u64 / MIB,
            bytes,
            base = format_args!("{base:#x}"),
            total_moved_mb = total / MIB,
            extra,
            "hybrid_cpu_heaps: moved pure-CPU allocation off xmem/write-watch"
        );
    }

    unsafe extern "system" fn slot5_alloc(
        addr: usize,
        size: usize,
        type_: u32,
        flags: u32,
        protect: u32,
    ) -> *mut c_void {
        if addr != 0
            || size == 0
            || type_ != ARENA_TYPE
            || flags != ARENA_FLAGS
            || protect != ARENA_PROTECT
            || SLOT5_BASE.load(Ordering::Acquire) != 0
        {
            tracing::warn!(
                addr = format_args!("{addr:#x}"),
                size,
                type_ = format_args!("{type_:#x}"),
                flags = format_args!("{flags:#x}"),
                protect = format_args!("{protect:#x}"),
                "hybrid_cpu_heaps: slot5 shape unexpected; falling back to xmem"
            );
            return unsafe { call_orig_xmem(addr, size, type_, flags, protect) };
        }
        let title_large_pages_on =
            std::env::var_os("VICTORY_TITLE_LARGE_PAGES").is_none_or(|v| v != "0");
        let total_phys = total_phys_bytes();
        let want_large = slot5_wants_large_pages(total_phys, title_large_pages_on);
        let (base, extra) = if want_large {
            let lp = os_alloc_large_2m(size);
            if !lp.is_null() {
                (lp, "2 MiB large pages RW (no MEM_WRITE_WATCH)")
            } else {
                (
                    os_alloc_plain(size),
                    "4 KiB pageable pages RW (no MEM_WRITE_WATCH; 2 MiB large pages unavailable)",
                )
            }
        } else {
            (
                os_alloc_plain(size),
                "4 KiB pageable pages RW (no MEM_WRITE_WATCH; <24 GiB RAM or VICTORY_TITLE_LARGE_PAGES=0)",
            )
        };
        if base.is_null() {
            tracing::warn!(
                size,
                "hybrid_cpu_heaps: slot5 VirtualAlloc2 failed; falling back to xmem"
            );
            return unsafe { call_orig_xmem(addr, size, type_, flags, protect) };
        }
        SLOT5_BASE.store(base as usize, Ordering::Release);
        BYTES_SLOT5.store(size as u64, Ordering::Relaxed);
        log_moved("slot5-cpu-heap", size, base as usize, extra);
        base
    }

    unsafe extern "system" fn slot4_alloc(
        addr: usize,
        size: usize,
        type_: u32,
        flags: u32,
        protect: u32,
    ) -> *mut c_void {
        if addr != 0
            || size == 0
            || type_ != ARENA_TYPE
            || flags != ARENA_FLAGS
            || protect != ARENA_PROTECT
            || SLOT4_BASE.load(Ordering::Acquire) != 0
        {
            tracing::warn!(
                addr = format_args!("{addr:#x}"),
                size,
                type_ = format_args!("{type_:#x}"),
                flags = format_args!("{flags:#x}"),
                protect = format_args!("{protect:#x}"),
                "hybrid_cpu_heaps: slot4 shape unexpected; falling back to xmem"
            );
            return unsafe { call_orig_xmem(addr, size, type_, flags, protect) };
        }
        let base = os_reserve_2m(size, MEM_RESERVE);
        if base.is_null() {
            tracing::warn!(
                size,
                "hybrid_cpu_heaps: slot4 VirtualAlloc2(MEM_RESERVE) failed; falling back to xmem"
            );
            return unsafe { call_orig_xmem(addr, size, type_, flags, protect) };
        }
        if !commit_range(base as usize, FIRST_PAGE.min(size)) {
            // SAFETY: releasing the reservation we just made.
            unsafe { VirtualFree(base, 0, MEM_RELEASE) };
            tracing::warn!(
                size,
                "hybrid_cpu_heaps: slot4 first-page commit failed; falling back to xmem"
            );
            return unsafe { call_orig_xmem(addr, size, type_, flags, protect) };
        }
        SLOT4_SIZE.store(size, Ordering::Relaxed);
        SLOT4_BASE.store(base as usize, Ordering::Release);
        BYTES_SLOT4_RESERVED.store(size as u64, Ordering::Relaxed);
        log_moved(
            "slot4-first-use",
            size,
            base as usize,
            "reserved without MEM_WRITE_WATCH; 4 KiB committed until first block",
        );
        base
    }

    unsafe extern "system" fn slot4_first_allocation(
        object: *mut usize,
        size: u64,
        alignment: u64,
    ) -> *mut c_void {
        let base = SLOT4_BASE.load(Ordering::Acquire);
        let bytes = SLOT4_SIZE.load(Ordering::Relaxed);
        if base != 0 {
            if !commit_range(base, bytes) {
                tracing::error!(
                    base = format_args!("{base:#x}"),
                    arena_mb = bytes as u64 / MIB,
                    size,
                    alignment,
                    "hybrid_cpu_heaps: slot4 on-demand full commit failed"
                );
            } else if SLOT4_BASE
                .compare_exchange(base, 0, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                tracing::info!(
                    base = format_args!("{base:#x}"),
                    arena_mb = bytes as u64 / MIB,
                    size,
                    alignment,
                    "hybrid_cpu_heaps: slot4 committed on first block allocation"
                );
            }
        }
        let table = ENGINE_TABLE.load(Ordering::Acquire);
        let allocate = ORIG_HEAP_ALLOCATE.load(Ordering::Acquire);
        // SAFETY: restoring the engine's original vtable pointer on the live heap object.
        unsafe {
            (*object.cast::<AtomicUsize>()).store(table, Ordering::Release);
            std::mem::transmute::<usize, HeapAllocateFn>(allocate)(object, size, alignment)
        }
    }

    unsafe extern "system" fn construct_slots_4_5(
        object: *mut usize,
        arena: usize,
        size: usize,
    ) -> usize {
        let orig = ORIG_CONSTRUCT.load(Ordering::Acquire);
        // SAFETY: verified constructor RVA with title's arguments.
        let answer =
            unsafe { std::mem::transmute::<usize, ConstructFn>(orig)(object, arena, size) };
        let waiting = SLOT4_BASE.load(Ordering::Acquire);
        if arena != 0 && arena == waiting {
            // SAFETY: constructor just populated `object`; first word is its vtable.
            unsafe {
                let table = object.read();
                let expected = ENGINE_TABLE.load(Ordering::Acquire);
                let allocate = ORIG_HEAP_ALLOCATE.load(Ordering::Acquire);
                if table != expected || (table as *const usize).read() != allocate {
                    tracing::warn!(
                        table = format_args!("{table:#x}"),
                        expected = format_args!("{expected:#x}"),
                        "hybrid_cpu_heaps: slot4 vtable mismatch; committing whole now"
                    );
                    let _ = commit_range(waiting, SLOT4_SIZE.load(Ordering::Relaxed));
                    SLOT4_BASE.store(0, Ordering::Release);
                    return answer;
                }
                for (i, entry) in SLOT4_TABLE.iter().enumerate() {
                    entry.store(
                        (table as *const usize).sub(TABLE_BEFORE).add(i).read(),
                        Ordering::Relaxed,
                    );
                }
                SLOT4_TABLE[TABLE_BEFORE].store(
                    slot4_first_allocation as *const () as usize,
                    Ordering::Release,
                );
                object.write(SLOT4_TABLE[TABLE_BEFORE].as_ptr() as usize);
            }
        }
        answer
    }

    unsafe extern "system" fn streaming_cpu_heap_alloc(
        addr: usize,
        size: usize,
        type_: u32,
        flags: u32,
        protect: u32,
    ) -> *mut c_void {
        if addr != 0
            || size == 0
            || type_ != CPU_TYPE
            || flags != CPU_FLAGS
            || protect != CPU_PROTECT
        {
            tracing::warn!(
                addr = format_args!("{addr:#x}"),
                size,
                type_ = format_args!("{type_:#x}"),
                flags = format_args!("{flags:#x}"),
                protect = format_args!("{protect:#x}"),
                "hybrid_cpu_heaps: streaming-cpu-heap shape unexpected; falling back to xmem"
            );
            return unsafe { call_orig_xmem(addr, size, type_, flags, protect) };
        }
        let base = os_alloc_plain(size);
        if base.is_null() {
            return unsafe { call_orig_xmem(addr, size, type_, flags, protect) };
        }
        BYTES_STREAMING_CPU_HEAP.fetch_add(size as u64, Ordering::Relaxed);
        log_moved(
            "streaming-cpu-heap",
            size,
            base as usize,
            "plain VirtualAlloc2 RW",
        );
        base
    }

    unsafe extern "system" fn audio_cpu_alloc(
        addr: usize,
        size: usize,
        type_: u32,
        flags: u32,
        protect: u32,
    ) -> *mut c_void {
        if addr != 0
            || size == 0
            || type_ != CPU_TYPE
            || flags != CPU_FLAGS
            || protect != CPU_PROTECT
        {
            tracing::warn!(
                addr = format_args!("{addr:#x}"),
                size,
                type_ = format_args!("{type_:#x}"),
                flags = format_args!("{flags:#x}"),
                protect = format_args!("{protect:#x}"),
                "hybrid_cpu_heaps: audio-cpu-buffers shape unexpected; falling back to xmem"
            );
            return unsafe { call_orig_xmem(addr, size, type_, flags, protect) };
        }
        let base = os_alloc_plain(size);
        if base.is_null() {
            return unsafe { call_orig_xmem(addr, size, type_, flags, protect) };
        }
        BYTES_AUDIO_CPU_BUFFERS.fetch_add(size as u64, Ordering::Relaxed);
        log_moved(
            "audio-cpu-buffers",
            size,
            base as usize,
            "plain VirtualAlloc2 RW",
        );
        base
    }

    unsafe extern "system" fn scratch_alloc(size: usize, kind: u8) -> *mut c_void {
        if kind != 1 || size == 0 {
            let orig = ORIG_SCRATCH_ALLOC.load(Ordering::Acquire);
            return unsafe { std::mem::transmute::<usize, ScratchAllocFn>(orig)(size, kind) };
        }
        let base = os_alloc_plain(size);
        if base.is_null() {
            let orig = ORIG_SCRATCH_ALLOC.load(Ordering::Acquire);
            return unsafe { std::mem::transmute::<usize, ScratchAllocFn>(orig)(size, kind) };
        }
        SCRATCH_BLOCKS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((base as usize, size));
        BYTES_SCRATCH_HEAP.fetch_add(size as u64, Ordering::Relaxed);
        log_moved(
            "streaming-scratch-heap",
            size,
            base as usize,
            "plain VirtualAlloc2 RW (bypassed page pool)",
        );
        base
    }

    unsafe extern "system" fn scratch_free(base: usize) {
        if base == 0 {
            return;
        }
        let mine = {
            let mut book = SCRATCH_BLOCKS.lock().unwrap_or_else(|e| e.into_inner());
            book.iter()
                .position(|&(b, _)| b == base)
                .map(|i| book.swap_remove(i))
        };
        if let Some((_, _size)) = mine {
            // SAFETY: base was allocated by `scratch_alloc`.
            unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) };
        } else {
            let orig = ORIG_SCRATCH_FREE.load(Ordering::Acquire);
            // SAFETY: not ours; pass through to original arena free.
            unsafe { std::mem::transmute::<usize, ScratchFreeFn>(orig)(base) };
        }
    }

    unsafe extern "system" fn fxdb_alloc(size: usize, class: u32) -> *mut c_void {
        if class != 0 || size == 0 {
            let orig = ORIG_FXDB_ALLOC.load(Ordering::Acquire);
            return unsafe { std::mem::transmute::<usize, FxdbAllocFn>(orig)(size, class) };
        }
        let base = os_alloc_plain(size);
        if base.is_null() {
            let orig = ORIG_FXDB_ALLOC.load(Ordering::Acquire);
            return unsafe { std::mem::transmute::<usize, FxdbAllocFn>(orig)(size, class) };
        }
        FXDB_BLOCKS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((base as usize, size));
        BYTES_FXDB_BUFFERS.fetch_add(size as u64, Ordering::Relaxed);
        log_moved(
            "fxdb-file-buffer",
            size,
            base as usize,
            "plain VirtualAlloc2 RW (bypassed page pool)",
        );
        base
    }

    unsafe extern "system" fn fxdb_free(base: usize, size: usize, class: u32) {
        if base == 0 {
            return;
        }
        let mine = {
            let mut book = FXDB_BLOCKS.lock().unwrap_or_else(|e| e.into_inner());
            book.iter()
                .position(|&(b, s)| b == base && s == size)
                .map(|i| book.swap_remove(i))
        };
        if mine.is_some() {
            // SAFETY: base was allocated by `fxdb_alloc`.
            unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) };
        } else {
            let orig = ORIG_FXDB_FREE.load(Ordering::Acquire);
            // SAFETY: not ours; pass through to original arena free.
            unsafe { std::mem::transmute::<usize, FxdbFreeFn>(orig)(base, size, class) };
        }
    }

    pub unsafe fn install(base: usize, size: usize, enabled: super::Enabled) {
        ORIG_XMEM_ALLOC.store(base + XMEM_ALLOC_RVA, Ordering::Release);
        ORIG_CONSTRUCT.store(base + CONSTRUCT_RVA, Ordering::Release);
        ENGINE_TABLE.store(base + HEAP_TABLE_RVA, Ordering::Release);
        ORIG_HEAP_ALLOCATE.store(base + HEAP_ALLOCATE_RVA, Ordering::Release);
        ORIG_SCRATCH_ALLOC.store(base + SCRATCH_ALLOC_RVA, Ordering::Release);
        ORIG_SCRATCH_FREE.store(base + SCRATCH_FREE_RVA, Ordering::Release);
        ORIG_FXDB_ALLOC.store(base + FXDB_ALLOC_RVA, Ordering::Release);
        ORIG_FXDB_FREE.store(base + FXDB_FREE_RVA, Ordering::Release);

        let Some(mut arena) = Arena::near(base, size) else {
            tracing::warn!("hybrid_cpu_heaps: no executable memory within rel32 reach; skipped");
            return;
        };

        let mut installed = Vec::new();
        let mut skipped = Vec::new();

        // SAFETY: caller guarantees mapped image and no title thread running yet.
        unsafe {
            if enabled.slot4_first_use {
                let both_ok =
                    check_bytes(base, size, SITE_SLOT4_ALLOC.rva, &SITE_SLOT4_ALLOC.bytes).is_ok()
                        && check_bytes(
                            base,
                            size,
                            SITE_CONSTRUCT_SLOTS_4_5.rva,
                            &SITE_CONSTRUCT_SLOTS_4_5.bytes,
                        )
                        .is_ok();
                if both_ok {
                    match (
                        retarget_call(
                            base,
                            size,
                            &mut arena,
                            SITE_SLOT4_ALLOC.rva,
                            SITE_SLOT4_ALLOC.bytes,
                            slot4_alloc as *const () as usize,
                        ),
                        retarget_call(
                            base,
                            size,
                            &mut arena,
                            SITE_CONSTRUCT_SLOTS_4_5.rva,
                            SITE_CONSTRUCT_SLOTS_4_5.bytes,
                            construct_slots_4_5 as *const () as usize,
                        ),
                    ) {
                        (Ok(()), Ok(())) => {
                            super::SLOT4_FIRST_USE_ACTIVE.store(true, Ordering::Release);
                            installed.push("slot4-first-use(563MiB)");
                        }
                        (r1, r2) => {
                            tracing::warn!(?r1, ?r2, "hybrid_cpu_heaps: slot4 patch failed");
                            skipped.push("slot4-first-use");
                        }
                    }
                } else {
                    tracing::warn!("hybrid_cpu_heaps: slot4 bytes differ; skipped");
                    skipped.push("slot4-first-use");
                }
            }

            if enabled.slot5 {
                match retarget_call(
                    base,
                    size,
                    &mut arena,
                    SITE_SLOT5_ALLOC.rva,
                    SITE_SLOT5_ALLOC.bytes,
                    slot5_alloc as *const () as usize,
                ) {
                    Ok(()) => {
                        super::SLOT5_ACTIVE.store(true, Ordering::Release);
                        installed.push("slot5-cpu-heap(596MiB)");
                    }
                    Err(why) => {
                        tracing::warn!(why, "hybrid_cpu_heaps: slot5 skipped");
                        skipped.push("slot5-cpu-heap");
                    }
                }
            }

            if enabled.streaming_cpu_heap {
                match retarget_call(
                    base,
                    size,
                    &mut arena,
                    SITE_STREAMING_CPU_HEAP_ALLOC.rva,
                    SITE_STREAMING_CPU_HEAP_ALLOC.bytes,
                    streaming_cpu_heap_alloc as *const () as usize,
                ) {
                    Ok(()) => installed.push("streaming-cpu-heap(20MiB)"),
                    Err(why) => {
                        tracing::warn!(why, "hybrid_cpu_heaps: streaming-cpu-heap skipped");
                        skipped.push("streaming-cpu-heap");
                    }
                }
            }

            if enabled.audio_cpu_buffers {
                let both_ok = check_bytes(
                    base,
                    size,
                    SITE_AUDIO_FIRST_ALLOC.rva,
                    &SITE_AUDIO_FIRST_ALLOC.bytes,
                )
                .is_ok()
                    && check_bytes(
                        base,
                        size,
                        SITE_AUDIO_SECOND_ALLOC.rva,
                        &SITE_AUDIO_SECOND_ALLOC.bytes,
                    )
                    .is_ok();
                if both_ok {
                    match (
                        retarget_call(
                            base,
                            size,
                            &mut arena,
                            SITE_AUDIO_FIRST_ALLOC.rva,
                            SITE_AUDIO_FIRST_ALLOC.bytes,
                            audio_cpu_alloc as *const () as usize,
                        ),
                        retarget_call(
                            base,
                            size,
                            &mut arena,
                            SITE_AUDIO_SECOND_ALLOC.rva,
                            SITE_AUDIO_SECOND_ALLOC.bytes,
                            audio_cpu_alloc as *const () as usize,
                        ),
                    ) {
                        (Ok(()), Ok(())) => installed.push("audio-cpu-buffers(13MiB)"),
                        (r1, r2) => {
                            tracing::warn!(?r1, ?r2, "hybrid_cpu_heaps: audio patch failed");
                            skipped.push("audio-cpu-buffers");
                        }
                    }
                } else {
                    tracing::warn!("hybrid_cpu_heaps: audio bytes differ; skipped");
                    skipped.push("audio-cpu-buffers");
                }
            }

            if enabled.scratch_heap {
                let both_ok = check_bytes(
                    base,
                    size,
                    SITE_SCRATCH_ALLOC.rva,
                    &SITE_SCRATCH_ALLOC.bytes,
                )
                .is_ok()
                    && check_bytes(base, size, SITE_SCRATCH_FREE.rva, &SITE_SCRATCH_FREE.bytes)
                        .is_ok();
                if both_ok {
                    match (
                        retarget_call(
                            base,
                            size,
                            &mut arena,
                            SITE_SCRATCH_ALLOC.rva,
                            SITE_SCRATCH_ALLOC.bytes,
                            scratch_alloc as *const () as usize,
                        ),
                        retarget_call(
                            base,
                            size,
                            &mut arena,
                            SITE_SCRATCH_FREE.rva,
                            SITE_SCRATCH_FREE.bytes,
                            scratch_free as *const () as usize,
                        ),
                    ) {
                        (Ok(()), Ok(())) => installed.push("streaming-scratch-heap(~900MiB)"),
                        (r1, r2) => {
                            tracing::warn!(?r1, ?r2, "hybrid_cpu_heaps: scratch patch failed");
                            skipped.push("streaming-scratch-heap");
                        }
                    }
                } else {
                    tracing::warn!("hybrid_cpu_heaps: scratch bytes differ; skipped");
                    skipped.push("streaming-scratch-heap");
                }
            }

            if enabled.fxdb_buffer {
                let both_ok = check_bytes(base, size, SITE_FXDB_ALLOC.rva, &SITE_FXDB_ALLOC.bytes)
                    .is_ok()
                    && check_bytes(base, size, SITE_FXDB_FREE.rva, &SITE_FXDB_FREE.bytes).is_ok();
                if both_ok {
                    match (
                        retarget_call(
                            base,
                            size,
                            &mut arena,
                            SITE_FXDB_ALLOC.rva,
                            SITE_FXDB_ALLOC.bytes,
                            fxdb_alloc as *const () as usize,
                        ),
                        retarget_call(
                            base,
                            size,
                            &mut arena,
                            SITE_FXDB_FREE.rva,
                            SITE_FXDB_FREE.bytes,
                            fxdb_free as *const () as usize,
                        ),
                    ) {
                        (Ok(()), Ok(())) => installed.push("fxdb-file-buffer"),
                        (r1, r2) => {
                            tracing::warn!(?r1, ?r2, "hybrid_cpu_heaps: fxdb patch failed");
                            skipped.push("fxdb-file-buffer");
                        }
                    }
                } else {
                    tracing::warn!("hybrid_cpu_heaps: fxdb bytes differ; skipped");
                    skipped.push("fxdb-file-buffer");
                }
            }
        }

        if let Err(why) = arena.seal() {
            tracing::error!(why, "hybrid_cpu_heaps: failed to seal trampoline arena");
        }
        tracing::info!(
            installed = ?installed,
            skipped = ?skipped,
            "hybrid_cpu_heaps: Layer B1 installed (SavageCore/EngineHook a0f91fcef, GPL-3.0-or-later); slot0(1172MiB)/slot2(2200MiB) kept on xmem"
        );
    }
}

/// Installs Layer B1 pure-CPU allocation hooks into the mapped title image at
/// `base` (`size` bytes).
///
/// # Safety
/// The title's image of `size` bytes is mapped at `base`, its imports are bound,
/// and no title thread runs its code yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install_asked(base: usize, size: usize, hash: &str) {
    let Some(enabled) = Enabled::from_env() else {
        tracing::info!("hybrid_cpu_heaps: all off (VICTORY_HYBRID_CPU_HEAPS=0)");
        return;
    };
    if !hash.starts_with(BUILD) {
        tracing::info!("hybrid_cpu_heaps: skipped (build mismatch)");
        return;
    }
    // SAFETY: caller's contract.
    unsafe { imp::install(base, size, enabled) };
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
pub unsafe fn install_asked(_base: usize, _size: usize, _hash: &str) {}

#[cfg(test)]
mod tests;
