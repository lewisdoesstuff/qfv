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
use std::collections::HashSet;
use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::System::Threading::{
    GetCurrentThread, GetCurrentThreadId, GetThreadPriority, SetThreadPriority,
    THREAD_PRIORITY_HIGHEST, THREAD_PRIORITY_TIME_CRITICAL,
};

/// The switch.
const NAME: &str = "VICTORY_RECORD_PRIORITY";

/// Resets between two looks at a thread's priority.
const EVERY: u32 = 64;

/// `THREAD_PRIORITY_ERROR_RETURN` (`MAXLONG`).
const ERROR_RETURN: i32 = i32::MAX;

/// Recording threads raised (said for the first few).
static RAISED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Thread IDs that must remain at `THREAD_PRIORITY_HIGHEST` (`+2`) when
/// `VICTORY_JOB_PRIORITY_SEPARATE` lowers non-render job workers to `+1`
/// (the 5RT recording threads and the render thread calling ExecuteCommandLists).
fn protected_tids() -> &'static Mutex<HashSet<u32>> {
    static TIDS: OnceLock<Mutex<HashSet<u32>>> = OnceLock::new();
    TIDS.get_or_init(|| Mutex::new(HashSet::new()))
}

pub(crate) fn note_protected_tid(tid: u32) {
    if tid == 0 {
        return;
    }
    let mut set = protected_tids().lock().unwrap_or_else(|e| e.into_inner());
    set.insert(tid);
}

#[allow(dead_code)]
pub(crate) fn note_protected_current() {
    thread_local! {
        static NOTED: Cell<bool> = const { Cell::new(false) };
    }
    if NOTED.with(Cell::get) {
        return;
    }
    NOTED.with(|c| c.set(true));
    // SAFETY: returns the calling thread's ID.
    note_protected_tid(unsafe { GetCurrentThreadId() });
}

pub(crate) fn is_protected_tid(tid: u32) -> bool {
    protected_tids()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&tid)
}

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

/// Wave D (`VICTORY_RECORD_TIME_CRITICAL`, off; flips in-run with
/// `VICTORY_AB`): the recording threads at `THREAD_PRIORITY_TIME_CRITICAL`
/// (15) instead of `HIGHEST`, on top of [`NAME`] (nothing without it).
/// From dagorhir-larpiest/dagorhir 2a22c234243050876863518f8277df9823231cae
/// (GPL-3.0; `docs/environment-variables.md` `LARP_RECORD_PRIORITY`, default
/// `15` there). Off here until an A/B says otherwise: on the 6-core 5600X a
/// time-critical thread preempts the title's job threads and our pool alike.
const TC_NAME: &str = "VICTORY_RECORD_TIME_CRITICAL";

/// The time-critical switch now: its A/B phase, else what it was at start
/// (off unless set and not `0` / `off`).
fn tc_now() -> bool {
    static AT: OnceLock<Result<bool, u32>> = OnceLock::new();
    match *AT.get_or_init(|| {
        let at = match crate::ab::bit(TC_NAME) {
            Some(bit) => Err(bit),
            None => Ok(std::env::var_os(TC_NAME).is_some_and(|v| {
                let v = v.to_string_lossy();
                let v = v.trim();
                v != "0" && !v.eq_ignore_ascii_case("off")
            })),
        };
        tracing::info!(
            switch = ?at,
            "record priority: TIME_CRITICAL instead of HIGHEST ({TC_NAME}; Ok = fixed, Err = A/B bit)"
        );
        at
    }) {
        Ok(on) => on,
        Err(bit) => crate::ab::on(bit),
    }
}

/// The priority recording threads are raised to now.
fn target() -> i32 {
    if tc_now() {
        THREAD_PRIORITY_TIME_CRITICAL
    } else {
        THREAD_PRIORITY_HIGHEST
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
    // SAFETY: returns the calling thread's ID.
    note_protected_tid(unsafe { GetCurrentThreadId() });
    if on_now() {
        raise(target());
    } else {
        restore();
    }
}

fn raise(to: i32) {
    // SAFETY: the pseudo handle of the calling thread.
    unsafe {
        let me = GetCurrentThread();
        let now = GetThreadPriority(me);
        if now == ERROR_RETURN || now == to {
            return;
        }
        // Never lower a priority the title set itself; a time-critical one
        // we set comes back down to HIGHEST when the switch goes off.
        if now > to && !(now == THREAD_PRIORITY_TIME_CRITICAL && BEFORE.with(Cell::get).is_some()) {
            return;
        }
        if SetThreadPriority(me, to) == 0 {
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
                to,
                raised,
                "record priority: a recording thread raised (2 HIGHEST, 15 TIME_CRITICAL)"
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
        let now = GetThreadPriority(me);
        if now == THREAD_PRIORITY_HIGHEST || now == THREAD_PRIORITY_TIME_CRITICAL {
            SetThreadPriority(me, before);
        }
    }
}

#[cfg(test)]
mod tests;
