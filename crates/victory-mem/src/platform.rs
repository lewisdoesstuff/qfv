//! The OS pieces victory-mem may use, behind one interface: Windows does
//! them, Linux (t3) stubs them so everything else builds and tests there.
//!
//! None of these is on a per-frame path (rule 3): `region_of` is for
//! verification and start-up only; per-frame questions go to the
//! [`crate::RangeTable`].

/// What the OS says about an address (start-up / verification only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OsRegion {
    pub base: u64,
    pub size: u64,
    pub committed: bool,
    pub large_pages: bool,
}

/// The OS's account of `addr` (Windows: one `VirtualQuery`, 3.1 ms inside
/// class C: never per frame). `None` on Linux.
pub fn region_of(addr: u64) -> Option<OsRegion> {
    imp::region_of(addr)
}

/// Pages written since the last reset, for a range allocated with write
/// watch (Windows `GetWriteWatch`); `None` where there is no write watch
/// (Linux). Only class A start-up checks and the diag guard-verify mode use
/// it; class B never does.
pub fn written_pages(base: u64, len: u64, reset: bool) -> Option<Vec<u64>> {
    imp::written_pages(base, len, reset)
}

#[cfg(windows)]
mod imp {
    use super::OsRegion;

    pub fn region_of(addr: u64) -> Option<OsRegion> {
        todo!("WP-M4: VirtualQuery")
    }

    pub fn written_pages(base: u64, len: u64, reset: bool) -> Option<Vec<u64>> {
        todo!("WP-M4: GetWriteWatch")
    }
}

#[cfg(not(windows))]
mod imp {
    use super::OsRegion;

    pub fn region_of(_addr: u64) -> Option<OsRegion> {
        None
    }

    pub fn written_pages(_base: u64, _len: u64, _reset: bool) -> Option<Vec<u64>> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(not(windows))]
    fn linux_stubs_answer_none() {
        let x = 0u64;
        let at = &x as *const u64 as u64;
        assert_eq!(region_of(at), None);
        assert_eq!(written_pages(at, 8, false), None);
    }

    /// WP-M4: write watch sees exactly the pages written, and a reset clears it.
    #[test]
    #[cfg(windows)]
    #[ignore = "WP-M4: not built yet"]
    fn write_watch_sees_exactly_three_written_pages() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000; // not in windows-sys
        const LEN: usize = 16 * 4096;
        // SAFETY: a fresh private allocation, freed below.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                LEN,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as *mut u8;
        assert!(!base.is_null());
        let b = base as u64;
        assert_eq!(written_pages(b, LEN as u64, true), Some(vec![]));
        for page in [1usize, 5, 9] {
            // SAFETY: inside the committed range.
            unsafe { base.add(page * 4096 + 7).write_volatile(1) };
        }
        assert_eq!(
            written_pages(b, LEN as u64, true),
            Some(vec![b + 4096, b + 5 * 4096, b + 9 * 4096])
        );
        assert_eq!(written_pages(b, LEN as u64, false), Some(vec![]));
        let r = region_of(b + 4096).unwrap();
        assert!(r.committed);
        assert!(r.base <= b + 4096 && b + 4096 < r.base + r.size);
        // SAFETY: allocated above.
        unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) };
    }
}
