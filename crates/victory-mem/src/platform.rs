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
