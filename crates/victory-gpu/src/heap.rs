//! Where the Rust side's blocks come from: mimalloc (per-thread caches)
//! unless `VICTORY_ALLOC=system` asks for the process heap, which the title
//! and the drivers share. The choice is read once, at the first allocation,
//! before any block is handed out, so every block goes back to the
//! allocator it came from.
//!
//! mimalloc under our allocator is trustno1-coder/VIctory-NVIDIA PR 11
//! (Dastano); the way back to the process heap is ours.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

/// 0: not read yet, 1: mimalloc, 2: the process heap.
static CHOICE: AtomicU8 = AtomicU8::new(0);

/// True when `VICTORY_ALLOC=system` was set when the process started.
#[inline]
fn system() -> bool {
    match CHOICE.load(Relaxed) {
        1 => false,
        2 => true,
        _ => read(),
    }
}

/// The first allocation reads the switch; a thread that loses the race
/// takes the winner's answer (both read the same environment).
#[cold]
fn read() -> bool {
    let wanted = if asked_system() { 2 } else { 1 };
    match CHOICE.compare_exchange(0, wanted, Relaxed, Relaxed) {
        Ok(_) => wanted == 2,
        Err(set) => set == 2,
    }
}

/// `name` as a wide string ending in a 0.
const fn wide<const N: usize>(name: &str) -> [u16; N] {
    let bytes = name.as_bytes();
    let mut out = [0u16; N];
    let mut i = 0;
    while i < bytes.len() {
        out[i] = bytes[i] as u16;
        i += 1;
    }
    out
}

/// `VICTORY_ALLOC` is `system` (any case). Read without allocating: this
/// runs inside the allocator.
#[cfg(windows)]
fn asked_system() -> bool {
    use windows_sys::Win32::System::Environment::GetEnvironmentVariableW;
    const NAME: [u16; 14] = wide::<14>("VICTORY_ALLOC");
    let mut value = [0u16; 16];
    // SAFETY: NAME ends in a 0 and the buffer's length is the one passed.
    let n =
        unsafe { GetEnvironmentVariableW(NAME.as_ptr(), value.as_mut_ptr(), value.len() as u32) };
    n == 6
        && value[..6]
            .iter()
            .zip(b"system")
            .all(|(&w, &b)| w == u16::from(b) || w == u16::from(b.to_ascii_uppercase()))
}

#[cfg(not(windows))]
fn asked_system() -> bool {
    let _ = wide::<1>;
    false
}

/// `VICTORY_LARGE_PAGES` (reaudit 12-01; on by default, `=0` off): mimalloc
/// takes its memory in large OS pages (2 MiB) when the account holds "Lock
/// pages in memory". Runs 1015 against 1027 and 1034 against 1030: -3 ms
/// wall and -15 to -17 process thread-ms at the house; the picture is clean
/// on 998865eca. mimalloc reads its options and takes the privilege in its
/// own start-up callback, before `main`; so this switch is read in a TLS
/// callback that runs before it (`.CRT$XLA1` sorts before mimalloc's and
/// Rust's `.CRT$XLB`), which sets `MIMALLOC_ALLOW_LARGE_OS_PAGES=1` in the
/// process environment unless the switch is 0 or the variable is set
/// already. Without the privilege mimalloc falls back to normal pages
/// (and says so on stderr); [`large_pages_line`] logs what was granted.
#[cfg(all(windows, feature = "mimalloc", not(test)))]
mod early {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

    /// 0: the callback did not run, 1: it set the variable, 2: off by the
    /// switch, 3: the variable was set already.
    pub(super) static DID: AtomicU8 = AtomicU8::new(0);

    fn variable(name: &[u16], value: &mut [u16; 8]) -> Option<usize> {
        use windows_sys::Win32::System::Environment::GetEnvironmentVariableW;
        // SAFETY: `name` ends in a 0 and the buffer's length is the one passed.
        let n = unsafe {
            GetEnvironmentVariableW(name.as_ptr(), value.as_mut_ptr(), value.len() as u32)
        };
        (n != 0).then_some(n as usize)
    }

    /// The TLS callback: at process attach only.
    unsafe extern "system" fn at_start(_: *mut c_void, reason: u32, _: *mut c_void) {
        use windows_sys::Win32::System::Environment::SetEnvironmentVariableW;
        const DLL_PROCESS_ATTACH: u32 = 1;
        if reason != DLL_PROCESS_ATTACH || DID.load(Relaxed) != 0 {
            return;
        }
        const SWITCH: [u16; 20] = super::wide::<20>("VICTORY_LARGE_PAGES");
        const MIMALLOC: [u16; 30] = super::wide::<30>("MIMALLOC_ALLOW_LARGE_OS_PAGES");
        let mut value = [0u16; 8];
        if variable(&SWITCH, &mut value) == Some(1) && value[0] == u16::from(b'0') {
            DID.store(2, Relaxed);
            return;
        }
        if variable(&MIMALLOC, &mut value).is_some() {
            DID.store(3, Relaxed);
            return;
        }
        const ONE: [u16; 2] = super::wide::<2>("1");
        // SAFETY: both strings end in a 0.
        unsafe { SetEnvironmentVariableW(MIMALLOC.as_ptr(), ONE.as_ptr()) };
        DID.store(1, Relaxed);
    }

    #[used]
    #[unsafe(link_section = ".CRT$XLA1")]
    static AT_START: unsafe extern "system" fn(*mut c_void, u32, *mut c_void) = at_start;
}

/// With the allocator line: whether large pages were asked for and whether
/// a fresh 8 MiB block landed in them (`QueryWorkingSetEx`, bit 23).
#[cfg(all(windows, feature = "mimalloc"))]
pub(crate) fn large_pages_line() {
    use windows_sys::Win32::System::Memory::GetLargePageMinimum;
    use windows_sys::Win32::System::ProcessStatus::{
        K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    #[cfg(not(test))]
    let did = early::DID.load(Relaxed);
    #[cfg(test)]
    let did = 0u8;
    let asked = std::env::var_os("MIMALLOC_ALLOW_LARGE_OS_PAGES").is_some_and(|v| v != "0");
    let block = vec![1u8; 8 << 20];
    // SAFETY: plain data.
    let mut info: PSAPI_WORKING_SET_EX_INFORMATION = unsafe { std::mem::zeroed() };
    info.VirtualAddress = block.as_ptr() as *mut _;
    // SAFETY: one entry of the size given; our own process.
    let ok = unsafe {
        K32QueryWorkingSetEx(
            GetCurrentProcess(),
            (&mut info as *mut PSAPI_WORKING_SET_EX_INFORMATION).cast(),
            size_of_val(&info) as u32,
        )
    } != 0;
    // SAFETY: plain data the query filled in.
    let large = ok && unsafe { info.VirtualAttributes.Flags } >> 23 & 1 != 0;
    drop(block);
    // SAFETY: a plain query.
    let minimum = unsafe { GetLargePageMinimum() } >> 10;
    tracing::info!(
        "large OS pages (VICTORY_LARGE_PAGES, on by default; =0 off): {}; MIMALLOC_ALLOW_LARGE_OS_PAGES {}; a fresh 8 MiB block {} in large pages (the system's are {} KiB)",
        match did {
            1 => "on, set at start",
            2 => "off by the switch",
            3 => "the variable was set by whoever started us",
            _ => "the start-up callback did not run",
        },
        u8::from(asked),
        if large { "is" } else { "is not" },
        minimum
    );
}

/// Which allocator the Rust side uses, for the log.
#[allow(dead_code)]
pub(crate) fn name() -> &'static str {
    if system() {
        "the process heap (VICTORY_ALLOC=system)"
    } else {
        "mimalloc (VICTORY_ALLOC=system gives the process heap)"
    }
}

/// mimalloc, or the process heap when `VICTORY_ALLOC=system`.
pub(crate) struct Chosen;

// SAFETY: every call goes unchanged to one allocator, the same one for the
// whole run (picked before the first block), so each block is released and
// grown by the allocator that made it.
unsafe impl GlobalAlloc for Chosen {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        unsafe {
            let at = if system() {
                System.alloc(layout)
            } else {
                mimalloc::MiMalloc.alloc(layout)
            };
            #[cfg(all(windows, feature = "mimalloc", not(feature = "diagnostics")))]
            if crate::alloc_profile::every() != 0 {
                crate::alloc_profile::made(at, layout.size());
            }
            at
        }
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        unsafe {
            let at = if system() {
                System.alloc_zeroed(layout)
            } else {
                mimalloc::MiMalloc.alloc_zeroed(layout)
            };
            #[cfg(all(windows, feature = "mimalloc", not(feature = "diagnostics")))]
            if crate::alloc_profile::every() != 0 {
                crate::alloc_profile::made(at, layout.size());
            }
            at
        }
    }

    #[inline]
    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract, passed on.
        unsafe {
            #[cfg(all(windows, feature = "mimalloc", not(feature = "diagnostics")))]
            if crate::alloc_profile::every() != 0 {
                crate::alloc_profile::freed(at);
            }
            if system() {
                System.dealloc(at, layout)
            } else {
                mimalloc::MiMalloc.dealloc(at, layout)
            }
        }
    }

    #[inline]
    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        unsafe {
            #[cfg(all(windows, feature = "mimalloc", not(feature = "diagnostics")))]
            if crate::alloc_profile::every() != 0 {
                crate::alloc_profile::freed(at);
            }
            let moved = if system() {
                System.realloc(at, layout, size)
            } else {
                mimalloc::MiMalloc.realloc(at, layout, size)
            };
            #[cfg(all(windows, feature = "mimalloc", not(feature = "diagnostics")))]
            if crate::alloc_profile::every() != 0 {
                crate::alloc_profile::made(moved, size);
            }
            moved
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_name_is_a_wide_string_ending_in_a_zero() {
        let name = wide::<14>("VICTORY_ALLOC");
        assert_eq!(name[0], u16::from(b'V'));
        assert_eq!(name[12], u16::from(b'C'));
        assert_eq!(name[13], 0);
    }

    #[test]
    fn blocks_go_back_to_the_allocator_that_made_them() {
        let layout = Layout::from_size_align(4096, 64).unwrap();
        // SAFETY: a non-zero layout; the block is grown and released with
        // the layout it has.
        unsafe {
            let at = Chosen.alloc_zeroed(layout);
            assert!(!at.is_null());
            assert_eq!(at as usize % 64, 0);
            assert!(std::slice::from_raw_parts(at, 4096).iter().all(|&b| b == 0));
            let grown = Chosen.realloc(at, layout, 1 << 20);
            assert!(!grown.is_null());
            Chosen.dealloc(grown, Layout::from_size_align(1 << 20, 64).unwrap());
        }
        assert_ne!(CHOICE.load(Relaxed), 0);
    }
}
