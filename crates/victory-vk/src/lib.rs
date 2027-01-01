//! victory-vk: the Vulkan host backend (`VICTORY_BACKEND=vk`).
//! Plan: victory-notes/redesign/major-redesign-plan-2026-12-02.md (Stage 2);
//! gate: victory-notes/vk/M0-2026-12-02.md; packages: victory-notes/vk/WORK-PACKAGES.md.
//!
//! Platform rule: this crate builds and tests natively on Linux (t3's RTX 3070 Ti)
//! as well as on Windows; Windows-only pieces live behind [`platform`] (with
//! Linux stubs), and nothing else uses `#[cfg(windows)]`.
//!
//! Test names: CPU tests `vk_cpu_…`; card tests `vk_gpu_…`, which open the
//! card only through a GPU lock (`VICTORY_GPU_LOCK=1`: gpu-test.sh here,
//! t3-gpu-test.sh on t3). A package's tests are `#[ignore]`d until it lands.
//!
//! Hard seams (vk-lead only): [`sync`] (barriers, memory ordering, device
//! loss), [`submit`] (order, holdback, fences, retirement), [`mem::sparse`]
//! (sparse ordering and backing), `shader::pipeline::Layouts` and the
//! multi-stage remap in `shader::layout`, the indirect clamp contract, the
//! [`backend`] integration and victory-gpu's seam. victory-mem's interfaces
//! belong to vk-mem.
//!
//! Revised 12-02 after Neon's review: vk/review-triage-2026-12-02.md.

#![allow(unused_variables)] // skeleton: goes when the last todo!() does

pub mod addr;
pub mod addr_report;
pub mod backend;
/// BCPack's entropy stage on the card (DirectStorage, B2 Phase 2a).
pub mod bcpack_gpu;
/// H17b: the CBV access microbench (test builds only).
#[cfg(test)]
pub(crate) mod bench_cbv;
/// How even the intervals between presents are (every 10 s in the log).
pub mod cadence;
pub mod desc;
pub mod device;
/// `VK_EXT_device_generated_commands` (Vulkan 1.3.296+) bindings and wrapper.
pub mod dgc;
pub mod error;
/// The card-feeding threads above the title's job threads (`VICTORY_VK_FEED_PRIO`).
pub mod feed_prio;
/// DLSS Frame Generation's present side (pacing, metering, the vk-warp seam).
pub mod fg;
pub mod fmt;
/// Native HDR10 output (Wave B): the colour math of the flip's HDR10 paths.
pub mod hdr;
/// The card and driver a backend would run on, without a device (the warm stamp).
pub mod identity;
pub mod list;
/// T2.3 v2: lock ranks (invariants I2/I3 of the pipelined submit).
pub mod lockrank;
pub mod magenta;
pub mod mem;
pub mod mempath;
/// Running totals for victory-gpu's frame trace (`VICTORY_VK_FRAME_TRACE=1`).
pub mod pace;
pub mod pipe;
pub mod platform;
/// When a finished flip goes to the display (`VICTORY_VK_PRESENT_PACE`).
pub mod present_pace;
#[cfg(all(test, windows))]
mod present_probe;
/// `VK_EXT_present_timing`: when each flip reached the screen.
pub mod present_timing;
pub mod produced;
pub mod query;
pub mod rt;
#[cfg(test)]
pub(crate) mod rung05;
pub mod shader;
pub mod submit;
pub mod submit_busy;
pub(crate) mod submit_core;
pub mod submit_hold;
pub(crate) mod submit_present;
pub(crate) mod submit_pump;
pub(crate) mod submit_qsub;
pub(crate) mod submit_scratch;
pub mod sync;
pub mod testkit;
pub mod tex;
#[cfg(all(test, windows))]
mod tex_wc_bench;
pub mod vram;
/// Wave 36 (`VICTORY_VK_W36_OPT`): the switch, its counters and the
/// background drop of retired structure sets.
pub mod w36;

pub use ash::vk::Format;
pub use error::{Error, Result};

/// Hooks for victory-gpu's frame capture (`VICTORY_TRACE_OUT`): unset, each
/// is one relaxed load.
pub mod trace_hook {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    static NAMED: AtomicUsize = AtomicUsize::new(0);

    /// `f` hears every title range a recording names (`None`: no one).
    pub fn set_named(f: Option<fn(u64, u64)>) {
        NAMED.store(f.map_or(0, |f| f as usize), Relaxed);
    }

    /// A recording named `[start, start + len)`.
    #[inline]
    pub fn named(start: u64, len: u64) {
        let h = NAMED.load(Relaxed);
        if h != 0 {
            // SAFETY: only `set_named` stores here, a `fn(u64, u64)`.
            let f: fn(u64, u64) = unsafe { std::mem::transmute::<usize, fn(u64, u64)>(h) };
            f(start, len);
        }
    }
}

/// The 10 s lines' epoch (`victory replay`): bumping it makes each line say
/// its totals at its next chance, so a replay's measured loops get lines of
/// their own.
static STATS_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Starts a new stats epoch (see [`STATS_EPOCH`]).
pub fn bump_stats_epoch() {
    STATS_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Whether a line whose last epoch is `seen` is due now (and notes the
/// epoch): one relaxed load when nothing changed.
pub fn stats_due(seen: &std::sync::atomic::AtomicU64) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let e = STATS_EPOCH.load(Relaxed);
    e != seen.load(Relaxed) && seen.swap(e, Relaxed) != e
}
/// The memory engine crate, so users of the seam name the same types.
pub use victory_mem;

/// Wave 35: set the current thread's Windows scheduling priority (`-1` =
/// `THREAD_PRIORITY_BELOW_NORMAL`, `+1` = `THREAD_PRIORITY_ABOVE_NORMAL`,
/// `+2` = `THREAD_PRIORITY_HIGHEST`, matching title threads at priority 10).
/// Gated by `VICTORY_VK_THREAD_PRIORITY` (default on; `=0` off).
pub(crate) fn set_current_thread_priority(prio: i32) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("VICTORY_VK_THREAD_PRIORITY").as_deref() != Ok("0")) {
        return;
    }
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentThread() -> *mut core::ffi::c_void;
            fn SetThreadPriority(thread: *mut core::ffi::c_void, priority: i32) -> i32;
        }
        // SAFETY: `GetCurrentThread` returns a valid pseudo-handle for this thread.
        unsafe {
            let _ = SetThreadPriority(GetCurrentThread(), prio);
        }
    }
    #[cfg(not(windows))]
    {
        let _ = prio;
    }
}

/// The current thread is one of a warm's (`victory warm`): below normal
/// priority, so the PC stays usable while every processor compiles.
pub fn warm_thread() {
    set_current_thread_priority(-1);
}

/// The current thread does work that nothing waits for: below normal priority.
pub fn background_thread() {
    set_current_thread_priority(-1);
}

/// The gating chain's Windows priority (`vk-pipe-submit`, `vk-qsub`,
/// `vk-present`, `vk-submit-watch`, `vk-ring-ww`): `VICTORY_VK_SUBMIT_PRIO`,
/// default 2 (`THREAD_PRIORITY_HIGHEST`, priority 10, level with the title's
/// job threads); also `15` (time critical, for A/B) or `1` (the old
/// `ABOVE_NORMAL`, 9). Any other value reads as the default.
pub fn submit_thread_priority() -> i32 {
    static P: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *P.get_or_init(|| parse_submit_prio(std::env::var("VICTORY_VK_SUBMIT_PRIO").ok().as_deref()))
}

/// [`submit_thread_priority`]'s reading of the switch's value.
pub fn parse_submit_prio(v: Option<&str>) -> i32 {
    v.map(str::trim)
        .and_then(|s| s.parse::<i32>().ok())
        .filter(|p| matches!(p, -2..=2 | 15))
        .unwrap_or(2)
}

/// Sets the calling thread to [`submit_thread_priority`] (unless
/// `VICTORY_VK_THREAD_PRIORITY=0`).
pub fn raise_gating_thread() {
    set_current_thread_priority(submit_thread_priority());
}

#[cfg(test)]
mod submit_prio_tests {
    #[test]
    fn submit_prio_values() {
        use super::parse_submit_prio as p;
        assert_eq!(p(None), 2);
        assert_eq!(p(Some("2")), 2);
        assert_eq!(p(Some(" 15 ")), 15);
        assert_eq!(p(Some("1")), 1);
        assert_eq!(p(Some("0")), 0);
        assert_eq!(p(Some("7")), 2);
        assert_eq!(p(Some("x")), 2);
    }
}
