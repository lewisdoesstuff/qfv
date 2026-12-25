//! `VICTORY_TITLE_LARGE_PAGES` (on by default, `=0` off): the title's own
//! 2 MiB pages.
//!
//! The title reserves and commits its large pools in one call and asks for
//! 2 MiB pages (`PAGES_2M`). Served from 4 KiB pages, their hot part does not
//! fit the processor's second-level TLB: it holds 2,048 entries, 8 MiB at
//! 4 KiB a page, and the title's samples spread over 26,000 pages of the two
//! pools and only ~660 stretches of 2 MiB. Here the host gives what was asked.
//! City walk, four runs with it against three without: 15 +-3 thread-ms and
//! 1.1 +-0.25 ms (p50) less a frame. In the drive and in the house the frame
//! time is the same and the processor time ~8 thread-ms less (one run each).
//!
//! Such memory is locked and always committed, so it is taken only for a pool
//! whose size is a whole number of 2 MiB pages, and never for write-combined
//! memory. It needs "Lock pages in memory"; without the right, or without
//! enough unbroken memory, the pool is made as before.
//!
//! The host refuses to change the protection of, or to give back, a part of
//! a large page. Nothing of ours guards these pools (they are class A), and
//! the title has not been seen to do either ([`refused`] would say so). They
//! are write-watched as other memory of the title's, but the kernel answers
//! for 2 MiB at a time: the texture side is told
//! (`victory_gpu::title_memory_large`) and tells writes apart by content.

use std::ffi::c_void;
use std::sync::{LazyLock, Mutex, MutexGuard};

use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, HANDLE, SetLastError};
use windows_sys::Win32::System::Memory::{
    GetLargePageMinimum, MEM_COMMIT, MEM_EXTENDED_PARAMETER, MEM_RESERVE, PAGE_READWRITE,
    VirtualAlloc2,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use super::{MEM_WRITE_WATCH, MIB, PAGES_2M, PAGES_64K_BIT};

/// The host's flag (not in windows-sys' memory module).
const MEM_LARGE_PAGES: u32 = 0x2000_0000;
/// The console's write-combining bit.
const WRITE_COMBINE: u32 = 0x400;

/// The switch; and the title's `VirtualFree` must come through us
/// (`modules::memory`), or a pool could go while its textures are read.
fn on() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        std::env::var_os("VICTORY_TITLE_LARGE_PAGES").is_none_or(|v| v != "0")
            && crate::modules::memory::serving()
            && !super::on_wine()
    });
    *ON
}

/// The pools made in large pages, `(base, size)`.
static POOLS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

fn pools() -> MutexGuard<'static, Vec<(usize, usize)>> {
    POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title releases the reservation at `at`: called before it goes.
pub(crate) fn releasing(at: usize) {
    let mut pools = pools();
    if let Some(k) = pools.iter().position(|p| p.0 == at) {
        pools.swap_remove(k);
        victory_gpu::title_memory_large_gone(at);
    }
}

/// The host refused `what` of the title's over `[at, at + size)`: said if it
/// is a part of a large-page pool, where 4 KiB pages would have allowed it.
/// The title may ask for the host's error next: it is left as it was.
pub(crate) fn refused(what: &str, at: usize, size: usize) {
    // SAFETY: the calling thread's last error, read here and put back below.
    let error = unsafe { GetLastError() };
    if pools().iter().any(|&(b, l)| at >= b && at - b < l) {
        tracing::error!(
            at = format_args!("{at:#x}"),
            size,
            error,
            "xmem: the host refused the title's {what} in a pool of 2 MiB pages; VICTORY_TITLE_LARGE_PAGES=0 allows it"
        );
    }
    // SAFETY: as above.
    unsafe { SetLastError(error) };
}

/// Whether a request (the console's bits as asked) is for a pool that large
/// pages can serve: committed whole, in 2 MiB pages, cached.
fn fits(size: usize, asked_kind: u32, asked_protect: u32) -> bool {
    asked_kind & PAGES_2M != 0
        && asked_kind & PAGES_64K_BIT == 0
        && asked_kind & MEM_COMMIT != 0
        && asked_protect & WRITE_COMBINE == 0
        && asked_protect & 0xff == PAGE_READWRITE
        && size != 0
        && size.is_multiple_of(2 * MIB)
}

/// Turns "Lock pages in memory" on for this process; `false` if the account
/// does not hold it.
fn privilege() -> bool {
    use windows_sys::Win32::Security::{
        AdjustTokenPrivileges, LUID_AND_ATTRIBUTES, LookupPrivilegeValueW, SE_PRIVILEGE_ENABLED,
        TOKEN_ADJUST_PRIVILEGES, TOKEN_PRIVILEGES, TOKEN_QUERY,
    };
    use windows_sys::Win32::System::Threading::OpenProcessToken;
    static HELD: LazyLock<bool> = LazyLock::new(|| {
        let name: Vec<u16> = "SeLockMemoryPrivilege\0".encode_utf16().collect();
        let mut token: HANDLE = std::ptr::null_mut();
        // SAFETY: our own token, plain data, and a name ending in a 0; the
        // handle is closed once.
        unsafe {
            if OpenProcessToken(
                GetCurrentProcess(),
                TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY,
                &mut token,
            ) == 0
            {
                return false;
            }
            let mut new = TOKEN_PRIVILEGES {
                PrivilegeCount: 1,
                Privileges: [LUID_AND_ATTRIBUTES {
                    Luid: std::mem::zeroed(),
                    Attributes: SE_PRIVILEGE_ENABLED,
                }],
            };
            let ok = LookupPrivilegeValueW(
                std::ptr::null(),
                name.as_ptr(),
                &mut new.Privileges[0].Luid,
            ) != 0
                && AdjustTokenPrivileges(
                    token,
                    0,
                    &new,
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ) != 0
                // It succeeds without granting; the last error tells.
                && GetLastError() == 0;
            CloseHandle(token);
            ok
        }
    });
    *HELD
}

/// `size` bytes in the host's large pages, write-watched, or null with the
/// host's error.
fn make(size: usize, parameter: &mut MEM_EXTENDED_PARAMETER) -> Result<*mut c_void, u32> {
    #[cfg(test)]
    if let Some(error) = tests::REFUSE.get() {
        return Err(error);
    }
    // SAFETY: a new allocation at an address of the host's choosing within
    // the requirements, which outlive the call.
    unsafe {
        let at = VirtualAlloc2(
            GetCurrentProcess(),
            std::ptr::null(),
            size,
            MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES | MEM_WRITE_WATCH,
            PAGE_READWRITE,
            parameter,
            1,
        );
        if at.is_null() {
            Err(GetLastError())
        } else {
            Ok(at)
        }
    }
}

/// The pool in large pages, or null: then the caller makes it as before.
/// `parameter` holds the address requirements (2 MiB alignment among them).
pub(super) fn reserve(
    size: usize,
    asked_kind: u32,
    asked_protect: u32,
    flags: u64,
    parameter: &mut MEM_EXTENDED_PARAMETER,
) -> *mut c_void {
    if asked_kind & PAGES_2M == 0 || asked_kind & PAGES_64K_BIT != 0 {
        return std::ptr::null_mut();
    }
    let fits = fits(size, asked_kind, asked_protect);
    // SAFETY: a plain query.
    let page = unsafe { GetLargePageMinimum() };
    let allowed = on() && fits && page == 2 * MIB && privilege();
    let began = std::time::Instant::now();
    let made = if allowed {
        make(size, parameter)
    } else {
        Ok(std::ptr::null_mut())
    };
    let (at, error) = match made {
        Ok(at) => (at, 0),
        Err(error) => (std::ptr::null_mut(), error),
    };
    tracing::info!(
        mb = size >> 20,
        kind = format_args!("{asked_kind:#x}"),
        protect = format_args!("{asked_protect:#x}"),
        flags = format_args!("{flags:#x}"),
        fits,
        on = on(),
        // Asked only when it decides something.
        right = on() && fits && privilege(),
        at = format_args!("{at:p}"),
        error,
        ms = began.elapsed().as_millis() as u64,
        "xmem: a pool the title asked for in 2 MiB pages (VICTORY_TITLE_LARGE_PAGES; null: made in 4 KiB pages)"
    );
    if !at.is_null() {
        pools().push((at as usize, size));
        victory_gpu::title_memory_large(at as usize, size);
    }
    at
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use windows_sys::Win32::System::Memory::{
        GetWriteWatch, MEM_DECOMMIT, MEM_RELEASE, PAGE_READONLY,
    };

    use super::super::XMemVirtualAlloc;
    use super::*;
    use crate::modules::memory::{VirtualFree, VirtualProtect};

    thread_local! {
        /// The host's error the next large allocations of this thread get.
        pub(super) static REFUSE: Cell<Option<u32>> = const { Cell::new(None) };
    }

    const KIND: u32 = PAGES_2M | MEM_RESERVE | MEM_COMMIT;

    fn pool() -> *mut c_void {
        // As the title asks for its pools (run 2771).
        XMemVirtualAlloc(std::ptr::null_mut(), 4 * MIB, KIND, 0x183, 0x2_2004)
    }

    fn is_pool(at: *mut c_void) -> bool {
        pools().iter().any(|p| p.0 == at as usize)
    }

    /// The pages written since the last call, and the kernel's grain.
    fn written(at: *mut c_void) -> (Vec<usize>, u32) {
        let (mut found, mut count, mut grain) = ([0usize; 16], 16, 0);
        // SAFETY: room for `count` addresses; our own reservation.
        let failed = unsafe {
            GetWriteWatch(
                1,
                at,
                4 * MIB,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut grain,
            )
        };
        assert_eq!(failed, 0, "write-watched");
        let pages = found[..count].iter().map(|p| p - at as usize).collect();
        (pages, grain)
    }

    /// Everything the title and the texture side may do to a pool in 4 KiB
    /// pages works on this one; then it goes.
    fn works_in_4k(at: *mut c_void) {
        assert!(!at.is_null());
        assert_eq!(at as usize % (2 * MIB), 0);
        assert!(!is_pool(at));
        written(at);
        // SAFETY: inside the pool, committed read-write.
        unsafe { at.cast::<u8>().add(0x5010).write(1) };
        assert_eq!(written(at), (vec![0x5000], 0x1000));
        let part = at.cast::<u8>().wrapping_add(0x3000).cast::<c_void>();
        let mut old = 0;
        assert_ne!(VirtualProtect(part, 0x1000, PAGE_READONLY, &mut old), 0);
        assert_ne!(VirtualProtect(part, 0x1000, PAGE_READWRITE, &mut old), 0);
        assert_eq!(old, PAGE_READONLY);
        assert_ne!(VirtualFree(part, 0x1000, MEM_DECOMMIT), 0);
        assert_ne!(VirtualFree(at, 0, MEM_RELEASE), 0);
    }

    /// Takes "Lock pages in memory" away from this process for good, as an
    /// account that was never given it.
    fn give_up_the_right() {
        use windows_sys::Win32::Security::{
            AdjustTokenPrivileges, LUID_AND_ATTRIBUTES, LookupPrivilegeValueW,
            SE_PRIVILEGE_REMOVED, TOKEN_ADJUST_PRIVILEGES, TOKEN_PRIVILEGES,
        };
        use windows_sys::Win32::System::Threading::OpenProcessToken;
        let name: Vec<u16> = "SeLockMemoryPrivilege\0".encode_utf16().collect();
        // SAFETY: our own token and plain data; a right we never had is
        // refused with an error, which is as good.
        unsafe {
            let mut token: HANDLE = std::ptr::null_mut();
            assert_ne!(
                OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES, &mut token),
                0
            );
            let mut new = TOKEN_PRIVILEGES {
                PrivilegeCount: 1,
                Privileges: [LUID_AND_ATTRIBUTES {
                    Luid: std::mem::zeroed(),
                    Attributes: SE_PRIVILEGE_REMOVED,
                }],
            };
            let luid = &mut new.Privileges[0].Luid;
            assert_ne!(
                LookupPrivilegeValueW(std::ptr::null(), name.as_ptr(), luid),
                0
            );
            let (no, null) = (std::ptr::null_mut(), std::ptr::null_mut());
            assert_ne!(AdjustTokenPrivileges(token, 0, &new, 0, no, null), 0);
            CloseHandle(token);
        }
    }

    /// An account without "Lock pages in memory" gets the pool it always got.
    /// The right is a process's, so the test runs itself in one of its own.
    #[test]
    fn without_the_right_a_pool_is_made_in_4k_pages() {
        const CHILD: &str = "VICTORY_TEST_NO_LOCK_RIGHT";
        if std::env::var_os(CHILD).is_some() {
            give_up_the_right();
            assert!(on(), "the switch is on: only the right is missing");
            assert!(!privilege());
            works_in_4k(pool());
            // Asked again and again, as at every pool: still no crash.
            for _ in 0..8 {
                works_in_4k(pool());
            }
            return;
        }
        let name = std::thread::current().name().unwrap().to_owned();
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &name, "--nocapture", "--test-threads=1"])
            .env(CHILD, "1")
            .env_remove("VICTORY_TITLE_LARGE_PAGES")
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success() && said.contains("1 passed"),
            "{said}{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    /// The host has no unbroken memory left (1450, as in run 2764), or refuses
    /// for another reason: 4 KiB pages; and the next pool is asked for anew.
    #[test]
    fn a_refused_pool_is_made_in_4k_pages() {
        const NO_SYSTEM_RESOURCES: u32 = 1450;
        const NOT_ENOUGH_MEMORY: u32 = 8;
        const INVALID_PARAMETER: u32 = 87;
        for error in [NO_SYSTEM_RESOURCES, NOT_ENOUGH_MEMORY, INVALID_PARAMETER] {
            REFUSE.set(Some(error));
            let at = pool();
            REFUSE.set(None);
            works_in_4k(at);
        }
        // With the right and unbroken memory (neither is sure here) a pool in
        // 2 MiB pages: told to the texture side, and forgotten when it goes.
        let at = pool();
        assert!(!at.is_null());
        if is_pool(at) {
            written(at);
            // SAFETY: inside the pool, committed read-write.
            unsafe { at.cast::<u8>().add(2 * MIB + 0x5010).write(1) };
            assert_eq!(written(at), (vec![2 * MIB], 2 << 20));
        }
        assert_ne!(VirtualFree(at, 0, MEM_RELEASE), 0);
        assert!(!is_pool(at));
    }

    #[test]
    fn only_whole_cached_committed_pools_fit() {
        let kind = PAGES_2M | MEM_RESERVE | MEM_COMMIT;
        assert!(fits(1172 * MIB, kind, 0x2_2004));
        // Write-combined, not committed, 64 KiB pages, a broken size, not
        // read-write, 4 KiB pages.
        assert!(!fits(2200 * MIB, kind, 0x2404));
        assert!(!fits(2 * MIB, PAGES_2M | MEM_RESERVE, 4));
        assert!(!fits(2 * MIB, kind | PAGES_64K_BIT, 4));
        assert!(!fits(563 * MIB, kind, 4));
        assert!(!fits(2 * MIB, kind, 2));
        assert!(!fits(2 * MIB, MEM_RESERVE | MEM_COMMIT, 4));
        assert!(!fits(0, kind, 4));
    }
}
