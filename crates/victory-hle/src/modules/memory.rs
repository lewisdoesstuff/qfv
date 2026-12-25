//! W43 (`VICTORY_VK_CLASS_A_FAST_COMMIT`, on; `=0`: not served, the title
//! binds the host's): the title's own `VirtualAlloc`, `VirtualFree`,
//! `VirtualFreeEx` and `VirtualProtect` (`api-ms-win-core-memory-*`), each
//! the host's call unchanged, with what it does to committed memory noted
//! in [`victory_mem::committed`] so class A uploads need not ask Windows
//! (victory-vk `tex::commit`).
//!
//! The title frees its `XMemVirtualAlloc` memory with `VirtualFree` (there
//! is no `XMemVirtualFree`); its exe imports `VirtualFree` (pull30's note).
//! Memory that goes (decommit, release, a protection that cannot be read)
//! is taken out of the table before the host call; memory committed
//! readable is noted after the host call succeeded.
#![allow(non_snake_case)]
// Title code calls these through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;

use victory_mem::committed;
use windows_sys::Win32::Foundation::HANDLE;
use windows_sys::Win32::System::Memory as mem;
use windows_sys::Win32::System::Threading::GetCurrentProcess;
use windows_sys::core::BOOL;

use super::xmem::large;
use crate::{HleModule, hle_export};

/// `[address, address + size)`, or with a size of 0 from `address` to the
/// end of its allocation (what `VirtualFree` takes then: a release, or a
/// decommit of a whole allocation from its base). The walk is one
/// `VirtualQuery` per region of the allocation, as long as the host's own
/// free of it walks.
pub(crate) fn freed_span(address: *const c_void, size: usize) -> (usize, usize) {
    if size != 0 {
        return (address as usize, size);
    }
    let at = address as usize;
    // SAFETY: plain data filled in by the query.
    let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size; the address is only
    // looked up, never read.
    if unsafe { mem::VirtualQuery(address, &mut info, size_of_val(&info)) } == 0 {
        return (at, 0);
    }
    let base = info.AllocationBase;
    let mut end = at;
    loop {
        // SAFETY: as above.
        let n = unsafe { mem::VirtualQuery(end as *const c_void, &mut info, size_of_val(&info)) };
        if n == 0 || info.AllocationBase != base || info.RegionSize == 0 {
            break;
        }
        end = info.BaseAddress as usize + info.RegionSize;
    }
    (at, end - at)
}

/// `[address, address + size)` (size 0: the allocation) is about to go
/// (`release`: the whole reservation). Keep the result across the host
/// call (H32: `committed::going`).
pub(crate) fn going(
    address: *const c_void,
    size: usize,
    release: bool,
) -> Option<committed::Going> {
    if !committed::enabled() {
        return None;
    }
    let (at, len) = freed_span(address, size);
    // H32: kept by the caller until the host call has returned.
    Some(if release {
        committed::going_release(at as u64, len as u64)
    } else {
        committed::going(at as u64, len as u64)
    })
}

pub extern "system" fn VirtualAlloc(
    address: *const c_void,
    size: usize,
    kind: u32,
    protect: u32,
) -> *mut c_void {
    // A commit over committed pages that cannot be read: gone first (H32:
    // bracketed until the host call returned).
    let going = (kind & mem::MEM_COMMIT != 0
        && !address.is_null()
        && !committed::readable_protect(protect))
    .then(|| committed::going(address as u64, size as u64));
    // SAFETY: the title's own arguments, to the host's call.
    let at = unsafe { mem::VirtualAlloc(address, size, kind, protect) };
    drop(going);
    // H32: a reservation of the title's own: it goes only by the
    // `VirtualFree`s below (bracketed), so the verified cache may hold
    // spans inside it. `at` is the reservation's base, `size` within it.
    if !at.is_null() && kind & mem::MEM_RESERVE != 0 {
        committed::note_title_region(at as u64, size as u64);
    }
    if !at.is_null() && kind & mem::MEM_COMMIT != 0 {
        // Windows rounds a fixed commit's address down to a page; the
        // caller's bytes are what was asked.
        let start = if address.is_null() {
            at as u64
        } else {
            address as u64
        };
        committed::note_committed(start, size as u64, protect);
    }
    at
}

pub extern "system" fn VirtualFree(address: *mut c_void, size: usize, kind: u32) -> BOOL {
    let _going = going(address, size, kind & mem::MEM_RELEASE != 0);
    if kind & mem::MEM_RELEASE != 0 {
        large::releasing(address as usize);
    }
    // SAFETY: the title's own arguments, to the host's call.
    let ok = unsafe { mem::VirtualFree(address, size, kind) };
    if ok == 0 {
        large::refused("VirtualFree", address as usize, size);
    }
    ok
}

pub extern "system" fn VirtualFreeEx(
    process: HANDLE,
    address: *mut c_void,
    size: usize,
    kind: u32,
) -> BOOL {
    // SAFETY: a pseudo handle, nothing to close.
    let ours = process == unsafe { GetCurrentProcess() };
    let _going = ours
        .then(|| going(address, size, kind & mem::MEM_RELEASE != 0))
        .flatten();
    if ours && kind & mem::MEM_RELEASE != 0 {
        large::releasing(address as usize);
    }
    // SAFETY: the title's own arguments, to the host's call.
    unsafe { mem::VirtualFreeEx(process, address, size, kind) }
}

pub extern "system" fn VirtualProtect(
    address: *const c_void,
    size: usize,
    protect: u32,
    old: *mut u32,
) -> BOOL {
    // Made unreadable: gone first (H32: bracketed until the call returned).
    let readable = committed::readable_protect(protect);
    let going = (!readable).then(|| committed::going(address as u64, size as u64));
    // SAFETY: the title's own arguments, to the host's call.
    let ok = unsafe { mem::VirtualProtect(address, size, protect, old) };
    drop(going);
    if ok == 0 {
        large::refused("VirtualProtect", address as usize, size);
    }
    // H32: made readable. `VirtualProtect` changes committed pages only
    // (`STATUS_NOT_COMMITTED` otherwise, all or nothing), so on success the
    // range is committed and readable, as after a readable commit.
    if ok != 0 && readable {
        committed::note_committed(address as u64, size as u64, protect);
    }
    ok
}

/// Served only with the switch on ([`committed::enabled`]).
pub(crate) fn serving() -> bool {
    committed::enabled()
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "memory",
        dlls: &["api-ms-win-core-memory-*", "kernel32.dll", "kernelbase.dll"],
        exports: vec![
            hle_export!(VirtualAlloc),
            hle_export!(VirtualFree),
            hle_export!(VirtualFreeEx),
            hle_export!(VirtualProtect),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const K64: usize = 64 << 10;

    /// Each call is the host's, and the table follows: committed readable
    /// is known, a decommit, a no-access protection and a release are not.
    #[test]
    fn the_calls_are_the_hosts_and_the_table_follows_them() {
        if !committed::enabled() {
            return;
        }
        let known = |p: *const c_void, n: usize| committed::known_committed(p as u64, n as u64);
        // SAFETY: an allocation of the test's own, released at the end.
        unsafe {
            let base = VirtualAlloc(
                std::ptr::null(),
                8 * K64,
                mem::MEM_RESERVE,
                mem::PAGE_NOACCESS,
            );
            assert!(!base.is_null());
            assert!(!known(base, K64), "reserved only");
            let c = VirtualAlloc(base, 4 * K64, mem::MEM_COMMIT, mem::PAGE_READWRITE);
            assert_eq!(c, base);
            assert!(known(base, 4 * K64));
            assert!(!known(base, 4 * K64 + 1), "past the commit");
            base.cast::<u8>().add(5).write(7);
            // A decommit in the middle.
            assert_ne!(
                VirtualFree(base.cast::<u8>().add(K64).cast(), K64, mem::MEM_DECOMMIT),
                0
            );
            assert!(!known(base, 4 * K64));
            assert!(known(base, K64));
            assert!(known(base.cast::<u8>().add(2 * K64).cast(), 2 * K64));
            // Unreadable, then readable again (H32: a successful readable
            // protection is of committed pages: known again).
            let mut old = 0;
            let p3 = base.cast::<u8>().add(3 * K64).cast::<c_void>();
            assert_ne!(VirtualProtect(p3, 100, mem::PAGE_NOACCESS, &mut old), 0);
            assert_eq!(old, mem::PAGE_READWRITE);
            assert!(!known(p3, 1));
            assert!(known(base.cast::<u8>().add(2 * K64).cast(), K64));
            assert_ne!(VirtualProtect(p3, 100, mem::PAGE_READWRITE, &mut old), 0);
            assert!(known(p3, 1));
            // A readable protection of reserved pages fails and notes
            // nothing (H32: the rule above).
            let p5 = base.cast::<u8>().add(5 * K64).cast::<c_void>();
            assert_eq!(VirtualProtect(p5, 100, mem::PAGE_READWRITE, &mut old), 0);
            assert!(!known(p5, 1));
            // A release of the whole allocation (size 0) takes all of it.
            assert!(known(base, K64));
            assert_eq!(freed_span(base, 0), (base as usize, 8 * K64));
            assert_ne!(
                VirtualFreeEx(GetCurrentProcess(), base, 0, mem::MEM_RELEASE),
                0
            );
            assert!(!known(base, 1));
            assert!(!known(base.cast::<u8>().add(2 * K64).cast(), 1));
        }
    }

    /// A reserve and commit at once is known from the address Windows gave.
    #[test]
    fn a_reserve_and_commit_is_known_until_released() {
        if !committed::enabled() {
            return;
        }
        // An allocation of the test's own, released below.
        let p = VirtualAlloc(
            std::ptr::null(),
            3 * K64 + 10,
            mem::MEM_RESERVE | mem::MEM_COMMIT,
            mem::PAGE_READWRITE,
        );
        assert!(!p.is_null());
        assert!(committed::known_committed(p as u64, 3 * K64 as u64 + 10));
        assert_ne!(VirtualFree(p, 0, mem::MEM_RELEASE), 0);
        assert!(!committed::known_committed(p as u64, 1));
    }
}
