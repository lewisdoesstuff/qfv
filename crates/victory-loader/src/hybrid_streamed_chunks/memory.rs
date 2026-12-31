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
//! - whole un-decommitted blocks up to 4 MiB are cached for reuse (with a
//!   RAM-aware dynamic cap) to avoid churn on Windows VAD locks.

#[cfg(windows)]
use std::ffi::c_void;
#[cfg(windows)]
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
#[cfg(windows)]
use std::sync::{Mutex, OnceLock};

pub(super) const PAGE: usize = 0x1000;
const GRANULE_PAGES: usize = 16;
const MAX_CLASS_PAGES: usize = 1024;
const MIB: usize = 1 << 20;
const GIB: u64 = 1 << 30;
const MAX_CONFIG_MB: usize = 2048;
const MIN_TRIM_BYTES: usize = 64 * MIB;
const TRIM_STEP_BYTES: usize = 64 * MIB;
const LOW_FREE_BYTES: u64 = 4 * GIB;
const RECOVER_FREE_BYTES: u64 = 5 * GIB;
const MEM_CHECK_INTERVAL_GIVES: u64 = 512;

fn default_cache_mb(total_phys_bytes: u64) -> usize {
    if total_phys_bytes >= 60 * GIB {
        512
    } else if total_phys_bytes >= 30 * GIB {
        384
    } else if total_phys_bytes >= 22 * GIB {
        192
    } else {
        128
    }
}

#[cfg(windows)]
fn phys_memory() -> Option<(u64, u64)> {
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
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    ok.then_some((m.ull_avail_phys, m.ull_total_phys))
}

#[cfg(windows)]
static EFFECTIVE_CAP_BYTES: AtomicUsize = AtomicUsize::new(usize::MAX);
#[cfg(windows)]
static GIVES_SINCE_CHECK: AtomicU64 = AtomicU64::new(0);

#[cfg(windows)]
fn max_cap_bytes() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        let total_phys = phys_memory().map_or(0, |(_, total)| total);
        let default_mb = default_cache_mb(total_phys);
        let mb = std::env::var("VICTORY_HYBRID_CHUNKS_CACHE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(default_mb, |n| n.min(MAX_CONFIG_MB));
        let bytes = mb * MIB;
        EFFECTIVE_CAP_BYTES.store(bytes, Ordering::Relaxed);
        tracing::info!(
            cache_mb = mb,
            total_phys_gb = total_phys / GIB,
            "hybrid_streamed_chunks: Class-A reuse cache cap configured (VICTORY_HYBRID_CHUNKS_CACHE_MB)"
        );
        bytes
    })
}

#[cfg(windows)]
fn maybe_adjust_cap_and_trim() -> usize {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};

    let max_cap = max_cap_bytes();
    let min_cap = MIN_TRIM_BYTES.min(max_cap);
    let cur = EFFECTIVE_CAP_BYTES.load(Ordering::Relaxed).min(max_cap);
    let n = GIVES_SINCE_CHECK.fetch_add(1, Ordering::Relaxed);
    if !n.is_multiple_of(MEM_CHECK_INTERVAL_GIVES) || max_cap <= min_cap {
        return cur;
    }
    let Some((avail, _)) = phys_memory() else {
        return cur;
    };
    if avail < LOW_FREE_BYTES && cur > min_cap {
        let deficit = (LOW_FREE_BYTES - avail) as usize;
        let drop_bytes = deficit.max(TRIM_STEP_BYTES);
        let next = cur.saturating_sub(drop_bytes).max(min_cap);
        if EFFECTIVE_CAP_BYTES
            .compare_exchange(cur, next, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            let mut to_release = Vec::new();
            {
                let mut cache = CACHE.lock().unwrap_or_else(|p| p.into_inner());
                // Evict larger classes first so we free memory with fewest VAD ops.
                for idx in (0..CLASSES).rev() {
                    let class = index_to_class(idx);
                    while cache.bytes > next {
                        let Some(base) = cache.free[idx].pop() else {
                            break;
                        };
                        cache.bytes = cache.bytes.saturating_sub(class * PAGE);
                        to_release.push(base);
                    }
                    if cache.bytes <= next {
                        break;
                    }
                }
            }
            for base in to_release {
                // SAFETY: allocation base returned by `take`, released once.
                unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) };
            }
            tracing::info!(
                avail_mb = avail / (MIB as u64),
                new_cap_mb = next / MIB,
                "hybrid_streamed_chunks: Class-A reuse cache trimmed for low free physical RAM"
            );
            return next;
        }
    } else if avail >= RECOVER_FREE_BYTES && cur < max_cap {
        let next = cur.saturating_add(TRIM_STEP_BYTES).min(max_cap);
        if EFFECTIVE_CAP_BYTES
            .compare_exchange(cur, next, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            return next;
        }
    }
    EFFECTIVE_CAP_BYTES.load(Ordering::Relaxed).min(max_cap)
}

fn index_to_class(index: usize) -> usize {
    if index < GRANULE_PAGES {
        index + 1
    } else {
        (index + 2 - GRANULE_PAGES) * GRANULE_PAGES
    }
}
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

/// Returns a block from [`take`]. Whole blocks that fit in the RAM-aware
/// reuse cache cap are cached; anything else (including any block with
/// decommitted pages) is released to the OS via `MEM_RELEASE`.
#[cfg(windows)]
pub(super) fn give(base: usize, class: usize, whole: bool) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};

    if whole && let Some(index) = class_index(class) {
        let cap = maybe_adjust_cap_and_trim();
        let mut cache = CACHE.lock().unwrap_or_else(|p| p.into_inner());
        if cache.bytes + class * PAGE <= cap {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_cache_mb_scales_with_physical_ram() {
        assert_eq!(default_cache_mb(0), 128);
        assert_eq!(default_cache_mb(16 * GIB), 128);
        assert_eq!(default_cache_mb(24 * GIB), 192);
        assert_eq!(default_cache_mb(32 * GIB), 384);
        assert_eq!(default_cache_mb(64 * GIB), 512);
    }

    #[test]
    fn index_to_class_inverts_class_index() {
        for idx in 0..CLASSES {
            let class = index_to_class(idx);
            assert_eq!(class_index(class), Some(idx));
        }
    }
}
