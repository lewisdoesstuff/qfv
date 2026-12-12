//! The title's address window around DLSS's start: CUDA, which NGX starts
//! through NVAPI, reserves 36 GB and 16 GB for its own addressing when it
//! starts (`cuInit`), at fixed addresses inside the title's window
//! (0xf00000000 and 0x1800000000 on NVIDIA's drivers of 2026-11), and under
//! vk the title's placeholders live in `[2^34, 2^37)` and its other memory in
//! `[4 GiB, 2^40)` (`victory-hle`'s `xmem`). While a [`Fence`] stands, every
//! free run of that window is reserved by us, so CUDA puts its room above it.
//!
//! Ported from SandBar (`sandbar/main` 4c96e7487 and 0fd6d571f,
//! `crates/victory-gpu/src/window.rs`, GPL-3.0), with the window widened to
//! the vk backend's 40 bits. Title reservations that come while a fence
//! stands wait for it ([`wait_open`], called by `xmem`'s allocator); only
//! with `VICTORY_DLSS=1` is anything here ever used.

use std::cell::Cell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

use windows_sys::Win32::System::Memory::{
    MEM_FREE, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualAlloc,
    VirtualFree, VirtualQuery,
};
use windows_sys::Win32::System::Threading::GetCurrentThreadId;

/// The title's window to fence around CUDA init: `[4 GiB, 2^37)` (124 GiB,
/// matching SandBar). Under vk the title's sparse placeholders live in
/// `[2^34, 2^37)`, and CUDA's fixed 36 GB + 16 GB reservations sit inside
/// `[4 GiB, 2^37)` (`0xf_0000_0000`, `0x18_0000_0000`). Fencing up to `2^40`
/// (1 TiB) starves `cuInit(0)` with `CUDA_ERROR_OUT_OF_MEMORY (2)`; fencing
/// `[4 GiB, 2^37)` forces CUDA cleanly above `2^37` while letting `cuInit`
/// succeed.
pub const TITLE: (usize, usize) = (1 << 32, (1 << 37) - 1);

/// The system's allocation granularity, the least alignment of a reservation.
const GRANULARITY: usize = 64 << 10;

/// Held for writing while a [`Fence`] stands.
static FENCE: RwLock<()> = RwLock::new(());
/// The thread that holds [`FENCE`] (0: none).
static FENCED_BY: AtomicU32 = AtomicU32::new(0);
/// A fence was ever made: only then do title reservations look at [`FENCE`].
static EVER: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// How many [`OpenGuard`]s this thread currently holds, so `fence_title`
    /// never self-deadlocks upgrading a read lock on the same thread.
    static READ_DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// Guard returned by [`wait_open`], tracking per-thread read-lock depth.
pub struct OpenGuard {
    _guard: RwLockReadGuard<'static, ()>,
}

impl Drop for OpenGuard {
    fn drop(&mut self) {
        READ_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

fn current_thread() -> u32 {
    // SAFETY: plain call.
    unsafe { GetCurrentThreadId() }
}

/// For the title's reservations (`xmem`): while a fence stands on another
/// thread, waits for it and holds it open until the guard goes. `None`
/// (nothing taken) unless DLSS ever fenced, so a run without it is as
/// before.
pub fn wait_open() -> Option<OpenGuard> {
    if !EVER.load(Relaxed) || FENCED_BY.load(Relaxed) == current_thread() {
        return None;
    }
    let guard = FENCE.read().unwrap_or_else(|e| e.into_inner());
    READ_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
    Some(OpenGuard { _guard: guard })
}

/// The regions of `[from, highest]`: (start, length, free).
fn regions(from: usize, highest: usize) -> impl Iterator<Item = (usize, usize, bool)> {
    let mut at = from;
    std::iter::from_fn(move || {
        if at > highest {
            return None;
        }
        // SAFETY: a query of our own address space into a local.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: as above.
        let got = unsafe {
            VirtualQuery(
                at as *const c_void,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if got == 0 || info.RegionSize == 0 {
            return None;
        }
        let start = info.BaseAddress as usize;
        let len = info.RegionSize;
        at = start.saturating_add(len);
        Some((start, len, info.State == MEM_FREE))
    })
}

/// The bytes free in [`TITLE`].
pub fn title_free() -> usize {
    let (lowest, highest) = TITLE;
    regions(lowest, highest)
        .filter(|r| r.2)
        .map(|(start, len, _)| {
            start
                .saturating_add(len)
                .min(highest + 1)
                .saturating_sub(start.max(lowest))
        })
        .sum()
}

/// Every free run of [`TITLE`] reserved for the moment; given back when
/// dropped. Meanwhile the title's reservations on other threads wait
/// ([`wait_open`]).
pub struct Fence {
    pieces: Vec<usize>,
    _held: RwLockWriteGuard<'static, ()>,
}

/// Fences [`TITLE`]; `None` with `VICTORY_FENCE_DLSS_START=0`.
pub fn fence_title() -> Option<Fence> {
    if !crate::toggled!("VICTORY_FENCE_DLSS_START", on) {
        return None;
    }
    if READ_DEPTH.with(Cell::get) > 0 {
        tracing::warn!(
            "DLSS: fence_title called while this thread already holds wait_open; skipping fence to avoid self-deadlock"
        );
        return None;
    }
    EVER.store(true, Relaxed);
    let held = FENCE.write().unwrap_or_else(|e| e.into_inner());
    FENCED_BY.store(current_thread(), Relaxed);
    let (lowest, highest) = TITLE;
    let free: Vec<(usize, usize)> = regions(lowest, highest)
        .filter(|&(_, _, free)| free)
        .filter_map(|(start, len, _)| {
            // Whole allocation units only, and inside the window.
            let at = start.max(lowest).checked_add(GRANULARITY - 1)? & !(GRANULARITY - 1);
            let end = start.saturating_add(len).min(highest.saturating_add(1)) & !(GRANULARITY - 1);
            (end > at).then_some((at, end - at))
        })
        .collect();
    let mut pieces = Vec::with_capacity(free.len());
    let mut bytes = 0usize;
    for (at, len) in free {
        // SAFETY: address space only, at a free run the walk just found;
        // refused if it has been taken since.
        let got =
            unsafe { VirtualAlloc(at as *const c_void, len, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        if got == at {
            pieces.push(at);
            bytes += len;
        }
    }
    tracing::info!(
        pieces = pieces.len(),
        gb = bytes >> 30,
        "DLSS: the title's window [4 GiB, 2^37) held, so that CUDA reserves its own room above it (VICTORY_FENCE_DLSS_START=0: not)"
    );
    Some(Fence {
        pieces,
        _held: held,
    })
}

impl Drop for Fence {
    fn drop(&mut self) {
        for &at in &self.pieces {
            // SAFETY: our own reservation, nothing in it.
            unsafe { VirtualFree(at as *mut c_void, 0, MEM_RELEASE) };
        }
        FENCED_BY.store(0, Relaxed);
        tracing::info!(
            free_mb = title_free() >> 20,
            "DLSS: the title's window given back"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// While fenced, (almost) nothing is free in the window; once dropped
    /// the room is back. Title reservations on this thread do not wait.
    #[test]
    fn serial_a_fence_holds_the_whole_window_and_gives_it_back() {
        let before = title_free();
        let fence = fence_title().expect("on by default");
        assert!(
            title_free() < before / 1000,
            "{} of {before} bytes still free",
            title_free()
        );
        assert!(wait_open().is_none(), "the fencing thread never waits");
        drop(fence);
        assert!(
            title_free() + (64 << 20) >= before,
            "{} of {before} bytes back",
            title_free()
        );
        assert!(
            wait_open().is_some(),
            "other reservations look once a fence was made"
        );
    }
}
