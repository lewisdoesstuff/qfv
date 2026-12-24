//! The reserved range the read blocks are committed in, and the blocks taken
//! from the system where it has none.

use super::*;

/// `VICTORY_VK_MIPS_SPACE` (default on; `0`: every block its own OS
/// allocation, as before): the read blocks come out of one address range
/// reserved once above the page window ([`Space`]).
fn space_on() -> bool {
    crate::toggled!("VICTORY_VK_MIPS_SPACE", on)
}

/// Address space reserved for the read blocks (`VICTORY_VK_MIPS_SPACE_GB`,
/// 4-1024, default 64). Reserved only: it costs no memory.
fn space_bytes() -> usize {
    std::env::var("VICTORY_VK_MIPS_SPACE_GB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(64, |gb| gb.clamp(4, 1024))
        << 30
}

/// Where the read blocks are in one reserved range: the next address never
/// given out, the given-back addresses by size, and each live block's size.
///
/// **Why.** A block must be above the memory engine's page window
/// ([`os_alloc`]), and the OS's own choice of address is below it, so every
/// pool miss paid a `VirtualAlloc2` search from that bound through an
/// address space of ~125,000 allocations: 7-25 ms a miss (4K city drive,
/// 12-19: 300 misses took 2.2 s of one 10 s window on the title's streaming
/// thread, 557 took 5.9 s; single `residency_update` calls of 1-4 s). Inside
/// a range reserved once, a block is a commit at a known address.
///
/// Address bookkeeping only (no OS call here), so it is tested as it is.
#[derive(Default)]
pub(super) struct Space {
    pub(super) base: usize,
    pub(super) len: usize,
    /// Offset of the first byte never given out.
    pub(super) next: usize,
    /// Given-back offsets by block size.
    pub(super) free: HashMap<usize, Vec<usize>>,
    /// Live blocks: offset to size.
    live: HashMap<usize, usize>,
}

/// The granularity of the space's blocks (the OS's allocation granularity).
const SPACE_STEP: usize = 64 << 10;

impl Space {
    pub(super) fn new(base: usize, len: usize) -> Space {
        Space {
            base,
            len,
            ..Space::default()
        }
    }

    /// An address for a block of `cap` bytes; none when the range is used up.
    pub(super) fn take(&mut self, cap: usize) -> Option<usize> {
        let cap = cap.max(1).next_multiple_of(SPACE_STEP);
        let off = match self.free.get_mut(&cap).and_then(Vec::pop) {
            Some(off) => off,
            None => {
                let off = self.next;
                if cap > self.len - off {
                    return None;
                }
                self.next = off + cap;
                off
            }
        };
        self.live.insert(off, cap);
        Some(self.base + off)
    }

    /// The block at `at` is given back: its size, or none when `at` is no
    /// live block of the space.
    pub(super) fn give(&mut self, at: usize) -> Option<usize> {
        let off = at.checked_sub(self.base).filter(|&o| o < self.len)?;
        let cap = self.live.remove(&off)?;
        self.free.entry(cap).or_default().push(off);
        Some(cap)
    }

    pub(super) fn holds(&self, at: usize) -> bool {
        at >= self.base && at - self.base < self.len
    }
}

/// Blocks committed in the space and commits that failed, in all.
pub(super) static SPACE_BLOCKS: AtomicU64 = AtomicU64::new(0);
pub(super) static SPACE_REFUSED: AtomicU64 = AtomicU64::new(0);

#[cfg(windows)]
fn space() -> Option<&'static Mutex<Space>> {
    static SPACE: OnceLock<Option<Mutex<Space>>> = OnceLock::new();
    SPACE
        .get_or_init(|| {
            use windows_sys::Win32::System::Memory as mem;
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            if !space_on() {
                return None;
            }
            let len = space_bytes();
            let lowest = victory_vk::mem::sparse::POOL_BASE + victory_vk::mem::sparse::POOL_SIZE;
            let mut requirements = mem::MEM_ADDRESS_REQUIREMENTS {
                LowestStartingAddress: lowest as *mut std::ffi::c_void,
                HighestEndingAddress: std::ptr::null_mut(),
                Alignment: 0,
            };
            let mut parameter = mem::MEM_EXTENDED_PARAMETER::default();
            parameter.Anonymous1._bitfield = mem::MemExtendedParameterAddressRequirements as u64;
            parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
            // SAFETY: a reservation of ours at an address of the OS's choice
            // above `lowest`; the parameter points at `requirements`, which
            // outlives the call.
            let p = unsafe {
                mem::VirtualAlloc2(
                    GetCurrentProcess(),
                    std::ptr::null(),
                    len,
                    mem::MEM_RESERVE,
                    mem::PAGE_NOACCESS,
                    &mut parameter,
                    1,
                )
            };
            if p.is_null() {
                tracing::warn!(
                    gb = len >> 30,
                    "mips: no address range for the read blocks (VICTORY_VK_MIPS_SPACE); each block is its own allocation"
                );
                return None;
            }
            tracing::info!(
                base = format_args!("{:#x}", p as usize),
                gb = len >> 30,
                "mips: read blocks come out of one reserved address range (VICTORY_VK_MIPS_SPACE=0: each its own allocation)"
            );
            Some(Mutex::new(Space::new(p as usize, len)))
        })
        .as_ref()
}

/// A block of `cap` bytes committed in the space (zeroed: its pages are
/// fresh or were decommitted); none with no space, or when it is used up.
#[cfg(windows)]
fn space_alloc(cap: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory as mem;
    let space = space()?;
    let at = space.lock().unwrap_or_else(|e| e.into_inner()).take(cap)?;
    // SAFETY: `at..at + cap` is inside our reservation and no live block.
    let p = unsafe { mem::VirtualAlloc(at as *const _, cap, mem::MEM_COMMIT, mem::PAGE_READWRITE) };
    if p.is_null() {
        SPACE_REFUSED.fetch_add(1, Relaxed);
        space.lock().unwrap_or_else(|e| e.into_inner()).give(at);
        return None;
    }
    SPACE_BLOCKS.fetch_add(1, Relaxed);
    Some(at)
}

/// Gives a block of the space back (its pages decommitted); false when `at`
/// is not in the space.
#[cfg(windows)]
fn space_free(at: usize) -> bool {
    use windows_sys::Win32::System::Memory as mem;
    let Some(space) = space() else {
        return false;
    };
    let mut g = space.lock().unwrap_or_else(|e| e.into_inner());
    if !g.holds(at) {
        return false;
    }
    // Decommitted under the lock: the address is given out again only after.
    if let Some(cap) = g.live.get(&(at - g.base)).copied() {
        // SAFETY: a live block of ours, freed only once.
        unsafe { mem::VirtualFree(at as *mut _, cap, mem::MEM_DECOMMIT) };
        g.give(at);
    }
    true
}

/// A fresh block of `cap` bytes, zeroed, above the memory engine's page
/// window.
pub(super) fn os_alloc(cap: usize) -> Option<usize> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory as mem;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        if let Some(at) = space_alloc(cap) {
            return Some(at);
        }
        // Above the memory engine's page window: an address inside it
        // that no home names is "homeless" to the upload path, which
        // leaves every subresource not done (run 1997: 316903 homeless
        // uploads, no level of any handle ever uploaded). Outside it a
        // source is read in place.
        let lowest = victory_vk::mem::sparse::POOL_BASE + victory_vk::mem::sparse::POOL_SIZE;
        // A bounded VirtualAlloc2 search for every miss can cost 10-30 ms
        // per call in a busy address space. Try the OS's ordinary allocation
        // hint first. Never publish a pointer in the engine's page window.
        if crate::toggled!("VICTORY_VK_MIPS_FAST_ALLOC", on) {
            // SAFETY: Windows chooses a fresh private range. Successful
            // allocations have the same VirtualFree contract as below.
            let p = unsafe {
                mem::VirtualAlloc(
                    std::ptr::null(),
                    cap,
                    mem::MEM_COMMIT | mem::MEM_RESERVE,
                    mem::PAGE_READWRITE,
                )
            };
            if !p.is_null() && p as u64 >= lowest {
                return Some(p as usize);
            }
            if !p.is_null() {
                os_free(p as usize, cap);
            }
        }
        let mut requirements = mem::MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: lowest as *mut std::ffi::c_void,
            HighestEndingAddress: std::ptr::null_mut(),
            Alignment: 0,
        };
        let mut parameter = mem::MEM_EXTENDED_PARAMETER::default();
        parameter.Anonymous1._bitfield = mem::MemExtendedParameterAddressRequirements as u64;
        parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
        // SAFETY: a fresh allocation of ours at an address of the OS's
        // choice; the parameter points at `requirements`, which outlives
        // the call.
        let p = unsafe {
            mem::VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                cap,
                mem::MEM_COMMIT | mem::MEM_RESERVE,
                mem::PAGE_READWRITE,
                &mut parameter,
                1,
            )
        };
        (!p.is_null()).then_some(p as usize)
    }
    #[cfg(not(windows))]
    {
        let layout = std::alloc::Layout::from_size_align(cap, 4096).ok()?;
        // SAFETY: a non-zero size.
        let p = unsafe { std::alloc::alloc_zeroed(layout) };
        (!p.is_null()).then_some(p as usize)
    }
}

/// Frees [`os_alloc`]'s block.
pub(super) fn os_free(at: usize, cap: usize) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        let _ = cap;
        if space_free(at) {
            return;
        }
        // SAFETY: `os_alloc`'s allocation, freed only once.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }
    #[cfg(not(windows))]
    {
        if let Ok(layout) = std::alloc::Layout::from_size_align(cap, 4096) {
            // SAFETY: `os_alloc`'s allocation, freed only once.
            unsafe { std::alloc::dealloc(at as *mut u8, layout) };
        }
    }
}
