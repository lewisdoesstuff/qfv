//! Plain `VirtualAlloc` block allocator with bounded size-class reuse cache.
//!
//! Reference: `SavageCore/EngineHook` commit `a0f91fcef` (GPL-3.0-or-later),
//! `crates/enginehook-adapter/src/streamed_chunks/memory.rs`.
//!
//! Each block is its own `VirtualAlloc(..., MEM_RESERVE | MEM_COMMIT,
//! PAGE_READWRITE)` allocation so:
//! - base addresses are 64 KiB aligned (compatible with the granule index);
//! - individual 4 KiB pages inside a live block can be `MEM_DECOMMIT`ed on
//!   tail give-backs, page-count cuts, and post-upload `TxdStore` reclaim;
//! - whole un-decommitted blocks up to 4 MiB are cached for reuse (capped at
//!   [`MAX_CACHED_BYTES`]) to avoid churn on Windows VAD locks.

#[cfg(windows)]
use std::ffi::c_void;
#[cfg(windows)]
use std::sync::Mutex;
#[cfg(windows)]
use std::sync::atomic::{AtomicU64, Ordering};

pub(super) const PAGE: usize = 0x1000;
const GRANULE_PAGES: usize = 16;
const MAX_CLASS_PAGES: usize = 1024;
pub const MAX_CACHED_BYTES: usize = 128 << 20;
/// Blocks up to 15 pages are reused as-is, matching the console arena's
/// sub-64 KiB reuse semantics. Larger reused blocks are zeroed.
pub const REUSED_AS_IS_PAGES: usize = 15;
const CLASSES: usize = GRANULE_PAGES + MAX_CLASS_PAGES / GRANULE_PAGES - 1;

/// Committed page count for an ask of `pages` 4 KiB pages.
pub(super) fn class_pages(pages: usize) -> usize {
    if pages <= GRANULE_PAGES || pages > MAX_CLASS_PAGES {
        pages
    } else {
        pages.next_multiple_of(GRANULE_PAGES)
    }
}

fn class_index(class: usize) -> Option<usize> {
    match class {
        1..=GRANULE_PAGES => Some(class - 1),
        _ if class <= MAX_CLASS_PAGES && class.is_multiple_of(GRANULE_PAGES) => {
            Some(class / GRANULE_PAGES + GRANULE_PAGES - 2)
        }
        _ => None,
    }
}

#[cfg(windows)]
struct Cache {
    free: [Vec<usize>; CLASSES],
    bytes: usize,
}

#[cfg(windows)]
impl Cache {
    const fn new() -> Self {
        Self {
            free: [const { Vec::new() }; CLASSES],
            bytes: 0,
        }
    }
}

#[cfg(windows)]
static CACHE: Mutex<Cache> = Mutex::new(Cache::new());
#[cfg(windows)]
static CACHE_HITS: AtomicU64 = AtomicU64::new(0);
#[cfg(windows)]
static OS_ALLOCS: AtomicU64 = AtomicU64::new(0);

#[cfg(windows)]
pub(super) fn stats() -> (u64, u64) {
    (
        CACHE_HITS.load(Ordering::Relaxed),
        OS_ALLOCS.load(Ordering::Relaxed),
    )
}

/// Allocates or reuses a committed `PAGE_READWRITE` block for `pages` 4 KiB
/// pages. Returns `(base, committed_pages)`.
#[cfg(windows)]
pub(super) fn take(pages: usize, loaded_bytes: usize) -> Option<(usize, usize)> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
    };

    let class = class_pages(pages);
    if class == 0 {
        return None;
    }
    if let Some(index) = class_index(class) {
        let reused = {
            let mut cache = CACHE.lock().unwrap_or_else(|p| p.into_inner());
            let base = cache.free[index].pop();
            if base.is_some() {
                cache.bytes -= class * PAGE;
            }
            base
        };
        if let Some(base) = reused {
            CACHE_HITS.fetch_add(1, Ordering::Relaxed);
            if class > REUSED_AS_IS_PAGES {
                let loaded = loaded_bytes.min(pages * PAGE);
                let rest = pages * PAGE - loaded;
                if rest > 0 {
                    // SAFETY: exclusive committed RW block of `class >= pages` pages.
                    unsafe { std::ptr::write_bytes((base + loaded) as *mut u8, 0, rest) };
                }
            }
            return Some((base, class));
        }
    }
    // SAFETY: fresh process-private VirtualAlloc allocation.
    let base = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            class * PAGE,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
    };
    if base.is_null() {
        return None;
    }
    OS_ALLOCS.fetch_add(1, Ordering::Relaxed);
    Some((base as usize, class))
}

/// Returns a block from [`take`]. Whole blocks that fit in [`MAX_CACHED_BYTES`]
/// are cached; anything else (including any block with decommitted pages) is
/// released to the OS via `MEM_RELEASE`.
#[cfg(windows)]
pub(super) fn give(base: usize, class: usize, whole: bool) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};

    if whole && let Some(index) = class_index(class) {
        let mut cache = CACHE.lock().unwrap_or_else(|p| p.into_inner());
        if cache.bytes + class * PAGE <= MAX_CACHED_BYTES {
            cache.bytes += class * PAGE;
            cache.free[index].push(base);
            return true;
        }
    }
    // SAFETY: allocation base returned by `take`, released once.
    unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) != 0 }
}

/// Decommits `[addr, addr + bytes)` inside a live `VirtualAlloc` block.
#[cfg(windows)]
pub(super) fn decommit(addr: usize, bytes: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, VirtualFree};
    if bytes == 0 {
        return true;
    }
    // SAFETY: caller guarantees `[addr, addr + bytes)` lies within committed
    // pages of a live block owned by this module.
    unsafe { VirtualFree(addr as *mut c_void, bytes, MEM_DECOMMIT) != 0 }
}
