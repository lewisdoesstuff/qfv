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
//! `VICTORY_TITLE_LARGE_PAGES_EARLY` (on by default, `=0` off): the pools are
//! taken at the title's first reservation, all at once ([`Early`]). The title
//! asks for them over some seconds, and the longer the PC has run and the more
//! Vulkan and DLSS have allocated by then, the less unbroken memory is left:
//! in run 2983 the 596 MB pool, asked for 6 s after the first, was refused.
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
    GetLargePageMinimum, MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER, MEM_RELEASE,
    MEM_RESERVE, MemExtendedParameterAddressRequirements, PAGE_READWRITE, VirtualAlloc2,
    VirtualFree,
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

/// Whether the user explicitly opted into `VICTORY_TITLE_LARGE_PAGES=1`,
/// overriding the `< 24 GiB` RAM gate on large non-pageable pools (`slot0` /
/// `slot5`).
fn explicit_on() -> bool {
    static EXPLICIT: LazyLock<bool> = LazyLock::new(|| {
        std::env::var("VICTORY_TITLE_LARGE_PAGES")
            .ok()
            .is_some_and(|v| v.trim() == "1")
    });
    *EXPLICIT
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

/// The sizes of the pools the title asks for, once each. (Another build's or
/// console's pools of other sizes are made when asked for, as ever, and these
/// go back unused.)
const EARLY: [usize; 3] = [1172 * MIB, 596 * MIB, 32 * MIB];
/// `slot5` (`0x1e1_d288`) pool size: omitted from [`EARLY`] when Layer B1
/// manages `slot5` off `xmem` or on `< 24 GiB` RAM PCs.
const SLOT5_EARLY_SIZE: usize = 596 * MIB;
/// Minimum reported `ullTotalPhys` to lock large (`>= 596 MiB`, including
/// `1172 MiB` `slot0`) non-pageable 2 MiB pools (22 GiB catches nominal 24 GB
/// PCs with firmware reservations while keeping `<= 16 GB` systems pageable).
const LARGE_PAGES_MIN_PHYS_BYTES: u64 = 22 << 30;
/// How long a pool nobody asked for is held. It is locked memory.
const EARLY_FOR: std::time::Duration = std::time::Duration::from_secs(30);
/// Where they may lie, first and last address: below the window that the
/// title's placeholders must find room in (`[2^34, 2^37)`), else above it.
const EARLY_AT: [(usize, usize); 2] = [(1 << 32, (1 << 34) - 1), (1 << 37, (1 << 40) - 1)];

fn total_phys_bytes() -> u64 {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: `MEMORYSTATUSEX` is plain-old-data with `dwLength` set to its size.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 {
        m.ullTotalPhys
    } else {
        0
    }
}

/// Whether locking `size` bytes of non-pageable 2 MiB large pages is allowed
/// on a system with `total_phys_bytes` physical RAM. Pools `>= 596 MiB`
/// (`slot5` and `1172 MiB` `slot0`) require `>= 22 GiB` physical RAM unless
/// `VICTORY_TITLE_LARGE_PAGES=1` (`explicit_override`) was set explicitly.
fn size_allowed_for_ram(size: usize, total_phys_bytes: u64, explicit_override: bool) -> bool {
    if explicit_override || total_phys_bytes >= LARGE_PAGES_MIN_PHYS_BYTES {
        return true;
    }
    size < SLOT5_EARLY_SIZE
}

/// Filters [`EARLY`] so `596 MiB` (`slot5`) is never pre-locked when
/// `hybrid_cpu_heaps` manages `slot5` off `xmem`, and neither `slot0`
/// (`1172 MiB`) nor `slot5` (`596 MiB`) is pre-locked on `< 24 GiB` RAM PCs
/// unless `VICTORY_TITLE_LARGE_PAGES=1` was set explicitly.
fn early_sizes_for(
    slot5_active: bool,
    total_phys_bytes: u64,
    explicit_override: bool,
) -> Vec<usize> {
    EARLY
        .iter()
        .copied()
        .filter(|&size| {
            !(slot5_active && size == SLOT5_EARLY_SIZE)
                && size_allowed_for_ram(size, total_phys_bytes, explicit_override)
        })
        .collect()
}

/// Pools in large pages that the title has not asked for yet, `(base, size)`.
#[derive(Default)]
struct Early(Vec<(usize, usize)>);

impl Early {
    /// Takes the pools of `sizes` with `make` (size, first and last address);
    /// one that is refused in one place is tried in the next.
    fn fill(
        &mut self,
        sizes: &[usize],
        mut make: impl FnMut(usize, (usize, usize)) -> Option<usize>,
    ) {
        for &size in sizes {
            let at = EARLY_AT.iter().find_map(|&range| make(size, range));
            self.0.extend(at.map(|at| (at, size)));
        }
    }

    /// The pool of exactly `size` within `[lowest, highest]`, if held.
    fn take(&mut self, size: usize, lowest: usize, highest: usize) -> Option<usize> {
        let fits =
            |&(at, len): &(usize, usize)| len == size && at >= lowest && at + (len - 1) <= highest;
        let k = self.0.iter().position(fits)?;
        Some(self.0.swap_remove(k).0)
    }
}

static HELD_EARLY: Mutex<Early> = Mutex::new(Early(Vec::new()));

fn held_early() -> MutexGuard<'static, Early> {
    HELD_EARLY.lock().unwrap_or_else(|e| e.into_inner())
}

/// Once, at the title's first reservation through [`reserve`]: the pools of
/// [`EARLY`], and a thread that gives back after [`EARLY_FOR`] what was not
/// asked for.
fn take_early() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if std::env::var_os("VICTORY_TITLE_LARGE_PAGES_EARLY").is_some_and(|v| v == "0") {
            return;
        }
        let began = std::time::Instant::now();
        let slot5_active = victory_loader::hybrid_cpu_heaps::slot5_active();
        let total_phys = total_phys_bytes();
        let sizes = early_sizes_for(slot5_active, total_phys, explicit_on());
        let mut held = held_early();
        held.fill(&sizes, |size, (lowest, highest)| {
            let mut requirements = MEM_ADDRESS_REQUIREMENTS {
                LowestStartingAddress: lowest as *mut c_void,
                HighestEndingAddress: highest as *mut c_void,
                Alignment: 2 * MIB,
            };
            let mut parameter = MEM_EXTENDED_PARAMETER::default();
            parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
            parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
            let made = make(size, &mut parameter);
            tracing::info!(
                mb = size >> 20,
                from = format_args!("{lowest:#x}"),
                at = format_args!("{:#x}", made.unwrap_or(std::ptr::null_mut()) as usize),
                error = made.err().unwrap_or(0),
                "xmem: a pool in 2 MiB pages taken before the title asks (VICTORY_TITLE_LARGE_PAGES_EARLY)"
            );
            made.ok().map(|at| at as usize)
        });
        tracing::info!(
            pools = held.0.len(),
            ms = began.elapsed().as_millis() as u64,
            "xmem: the title's pools taken early"
        );
        let release = || {
            std::thread::sleep(EARLY_FOR);
            release_early();
        };
        let watcher = (!held.0.is_empty()).then(|| {
            std::thread::Builder::new()
                .name("xmem-early".into())
                .spawn(release)
        });
        drop(held);
        if let Some(Err(_)) = watcher {
            // Nobody would give them back.
            release_early();
        }
    });
}

/// Gives back the pools the title has not asked for.
fn release_early() {
    let left = std::mem::take(&mut held_early().0);
    for (at, size) in left {
        // SAFETY: a reservation of ours that nobody was given.
        let ok = unsafe { VirtualFree(at as *mut c_void, 0, MEM_RELEASE) } != 0;
        tracing::info!(
            mb = size >> 20,
            at = format_args!("{at:#x}"),
            ok,
            "xmem: a pool taken early that the title did not ask for, given back"
        );
    }
}

/// The addresses a caller's requirements allow, first and last.
fn allowed_range(parameter: &MEM_EXTENDED_PARAMETER) -> (usize, usize) {
    // SAFETY: the caller of `reserve` made it with address requirements, which
    // outlive the call.
    let r = unsafe { &*(parameter.Anonymous2.Pointer as *const MEM_ADDRESS_REQUIREMENTS) };
    let highest = match r.HighestEndingAddress as usize {
        0 => usize::MAX,
        h => h,
    };
    (r.LowestStartingAddress as usize, highest)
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
    // SAFETY: a plain query.
    let page = unsafe { GetLargePageMinimum() };
    let served = || on() && page == 2 * MIB && privilege();
    if served() {
        take_early();
    }
    if asked_kind & PAGES_2M == 0 || asked_kind & PAGES_64K_BIT != 0 {
        return std::ptr::null_mut();
    }
    let fits = fits(size, asked_kind, asked_protect);
    let ram_ok = size_allowed_for_ram(size, total_phys_bytes(), explicit_on());
    let allowed = fits && ram_ok && served();
    let began = std::time::Instant::now();
    let mut early = false;
    let made = if allowed {
        let (lowest, highest) = allowed_range(parameter);
        match held_early().take(size, lowest, highest) {
            Some(at) => {
                early = true;
                Ok(at as *mut c_void)
            }
            None => make(size, parameter),
        }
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
        ram_ok,
        on = on(),
        // Asked only when it decides something.
        right = on() && fits && ram_ok && privilege(),
        at = format_args!("{at:p}"),
        early,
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

    /// The pools taken early: each in the first place that has room, given out
    /// once, by its exact size and only where the title may have it.
    #[test]
    fn early_pools_are_given_out_once_by_size_and_place() {
        let (low, high) = (EARLY_AT[0].0, EARLY_AT[1].0);
        let mut early = Early::default();
        let mut asked = Vec::new();
        early.fill(&EARLY, |size, (from, to)| {
            asked.push((size / MIB, from));
            assert!(to - from >= size);
            match size / MIB {
                // Refused below the window, then everywhere.
                596 => (from == high).then_some(high),
                32 => None,
                _ => Some(low),
            }
        });
        assert_eq!(
            asked,
            [(1172, low), (596, low), (596, high), (32, low), (32, high)]
        );
        assert_eq!(early.0, [(low, 1172 * MIB), (high, 596 * MIB)]);
        let any = (1 << 32, (1 << 40) - 1);
        // Another size, the pool refused, and addresses it does not lie in.
        assert_eq!(early.take(1170 * MIB, any.0, any.1), None);
        assert_eq!(early.take(32 * MIB, any.0, any.1), None);
        assert_eq!(early.take(596 * MIB, any.0, high + 596 * MIB - 2), None);
        assert_eq!(early.take(1172 * MIB, low + 1, any.1), None);
        assert_eq!(
            early.take(596 * MIB, any.0, high + 596 * MIB - 1),
            Some(high)
        );
        assert_eq!(early.take(596 * MIB, any.0, any.1), None, "once");
        assert_eq!(early.take(1172 * MIB, any.0, any.1), Some(low));
        assert!(early.0.is_empty());
    }

    /// What the title does not ask for goes back to the host.
    #[test]
    fn serial_early_pools_nobody_asked_for_are_released() {
        use windows_sys::Win32::System::Memory::{
            MEM_FREE, MEMORY_BASIC_INFORMATION, VirtualAlloc, VirtualQuery,
        };
        // SAFETY: a new reservation, looked at once it is gone.
        unsafe {
            let at = VirtualAlloc(std::ptr::null(), 4 * MIB, MEM_RESERVE, PAGE_READWRITE);
            assert!(!at.is_null());
            // (A size no other test's pool has.)
            held_early().0.push((at as usize, 6 * MIB));
            release_early();
            assert!(held_early().0.is_empty());
            let mut info = MEMORY_BASIC_INFORMATION::default();
            assert_ne!(VirtualQuery(at, &mut info, size_of_val(&info)), 0);
            assert_eq!(info.State, MEM_FREE);
        }
        release_early();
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

    #[test]
    fn early_sizes_and_slot0_gate_respect_ram_and_override() {
        const GIB: u64 = 1 << 30;
        // 32 GiB / 64 GiB: slot0 (1172 MiB) allowed; slot5 omitted when active.
        assert_eq!(
            early_sizes_for(true, 32 * GIB, false),
            vec![1172 * MIB, 32 * MIB]
        );
        assert_eq!(
            early_sizes_for(true, 64 * GIB, false),
            vec![1172 * MIB, 32 * MIB]
        );
        assert_eq!(
            early_sizes_for(false, LARGE_PAGES_MIN_PHYS_BYTES, false),
            vec![1172 * MIB, 596 * MIB, 32 * MIB]
        );
        assert_eq!(
            early_sizes_for(false, 32 * GIB, false),
            vec![1172 * MIB, 596 * MIB, 32 * MIB]
        );
        // <= 16 GiB (or 0): both slot0 (1172 MiB) and slot5 (596 MiB) stay pageable.
        assert_eq!(early_sizes_for(false, 0, false), vec![32 * MIB]);
        assert_eq!(early_sizes_for(false, 16 * GIB, false), vec![32 * MIB]);
        assert_eq!(early_sizes_for(true, 16 * GIB, false), vec![32 * MIB]);
        assert!(!size_allowed_for_ram(1172 * MIB, 16 * GIB, false));
        assert!(!size_allowed_for_ram(596 * MIB, 16 * GIB, false));
        assert!(size_allowed_for_ram(32 * MIB, 16 * GIB, false));
        // Explicit `VICTORY_TITLE_LARGE_PAGES=1` override re-enables slot0 on 16 GiB.
        assert!(size_allowed_for_ram(1172 * MIB, 16 * GIB, true));
        assert_eq!(
            early_sizes_for(true, 16 * GIB, true),
            vec![1172 * MIB, 32 * MIB]
        );
        assert_eq!(
            early_sizes_for(false, 16 * GIB, true),
            vec![1172 * MIB, 596 * MIB, 32 * MIB]
        );
    }
}
