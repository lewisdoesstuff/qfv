//! The title's list-recording threads raised to `THREAD_PRIORITY_HIGHEST`
//! (`VICTORY_RECORD_PRIORITY`, on unless `=0` / `off`; flips in-run with
//! `VICTORY_AB`).
//!
//! Ported from ka1qux/clancy-larp (GPL-3.0), commit 0d66ded:
//! `crates/clancy-gpu/src/list.rs` (`raise_recording_thread`) and
//! `perf_flags.rs` (`record_priority`). A thread that resets a list records
//! the title's frame. On the console the title keeps those threads on cores
//! of their own; here they share the cores with its job threads, which it
//! runs at `HIGHEST` (title priority 10; victory-vk `lib.rs`), and which
//! then take the processor from them while the frame's recording waits.
//! Below `HIGHEST` a recording thread is raised to it; a priority at or
//! above it is never lowered.
//!
//! Asked at a thread's first reset and every [`EVERY`] resets after it (a
//! priority the title sets again later is raised again; Clancy asks at every
//! reset, a `GetThreadPriority` system call each). In an A/B phase with the
//! switch off a thread raised here goes back to the priority it had.
//!
//! Our audio decoding threads stay below normal (victory-hle
//! `apu::audio_thread_below_normal`, `VICTORY_AUDIO_PRIORITY`, measured):
//! Clancy raises its XMA decoder with its recording threads, which is not
//! ported. Test builds leave their threads as they are (`list::reset`).
#![cfg_attr(test, allow(dead_code))]

use std::cell::Cell;
use std::sync::OnceLock;

use windows_sys::Win32::System::Threading::{
    GetCurrentThread, GetCurrentThreadId, GetThreadPriority, SetThreadPriority,
    THREAD_PRIORITY_HIGHEST,
};

/// The switch.
const NAME: &str = "VICTORY_RECORD_PRIORITY";

/// Resets between two looks at a thread's priority.
const EVERY: u32 = 64;

/// `THREAD_PRIORITY_ERROR_RETURN` (`MAXLONG`).
const ERROR_RETURN: i32 = i32::MAX;

/// Recording threads raised (said for the first few).
static RAISED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

thread_local! {
    /// This thread's resets since its last look.
    static RESETS: Cell<u32> = const { Cell::new(0) };
    /// The priority this thread had when it was raised here (`None`: not
    /// raised by us).
    static BEFORE: Cell<Option<i32>> = const { Cell::new(None) };
}

/// The switch at start: on unless `0` / `off`.
fn on_at_start() -> bool {
    std::env::var_os(NAME).is_none_or(|v| {
        let v = v.to_string_lossy();
        let v = v.trim();
        v != "0" && !v.eq_ignore_ascii_case("off")
    })
}

/// The switch now: its A/B phase, else what it was at start.
fn on_now() -> bool {
    static AT: OnceLock<Result<bool, u32>> = OnceLock::new();
    match *AT.get_or_init(|| {
        let at = match crate::ab::bit(NAME) {
            Some(bit) => Err(bit),
            None => Ok(on_at_start()),
        };
        tracing::info!(
            switch = ?at,
            "record priority: the title's recording threads at THREAD_PRIORITY_HIGHEST ({NAME}; Ok = fixed, Err = A/B bit)"
        );
        at
    }) {
        Ok(on) => on,
        Err(bit) => crate::ab::on(bit),
    }
}

/// A list reset, on the title's thread that records it.
pub(crate) fn on_reset() {
    let n = RESETS.with(|r| {
        let n = r.get();
        r.set(if n + 1 >= EVERY { 0 } else { n + 1 });
        n
    });
    if n != 0 {
        return;
    }
    if on_now() {
        raise();
    } else {
        restore();
    }
}

fn raise() {
    // SAFETY: the pseudo handle of the calling thread.
    unsafe {
        let me = GetCurrentThread();
        let now = GetThreadPriority(me);
        if now == ERROR_RETURN || now >= THREAD_PRIORITY_HIGHEST {
            return;
        }
        if SetThreadPriority(me, THREAD_PRIORITY_HIGHEST) == 0 {
            return;
        }
        // The first priority it had before we raised it (a priority the
        // title lowered it to since is not the one to give back).
        if BEFORE.with(Cell::get).is_none() {
            BEFORE.with(|b| b.set(Some(now)));
        }
        let raised = RAISED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if raised <= 16 || raised.is_power_of_two() {
            tracing::info!(
                thread = GetCurrentThreadId(),
                from = now,
                raised,
                "record priority: a recording thread raised to THREAD_PRIORITY_HIGHEST"
            );
        }
    }
}

/// An A/B phase with the switch off: a thread raised here goes back.
fn restore() {
    let Some(before) = BEFORE.with(Cell::take) else {
        return;
    };
    // SAFETY: the pseudo handle of the calling thread.
    unsafe {
        let me = GetCurrentThread();
        if GetThreadPriority(me) == THREAD_PRIORITY_HIGHEST {
            SetThreadPriority(me, before);
        }
    }
}
