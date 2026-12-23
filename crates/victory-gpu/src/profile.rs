#![cfg_attr(not(feature = "diagnostics"), allow(dead_code))]

//! Where the layer's threads spend their time: a sampling profiler
//! (`VICTORY_PROFILE=1`, diagnostics builds; off otherwise).
//!
//! The log's own counters say how long the phases of a frame take, not
//! what a thread does inside them: in the graphics driver, in a kernel
//! call, waiting for a lock. A thread of ours ([`run()`]) looks, a thousand
//! times a second (`VICTORY_PROFILE_HZ`), at the threads that matter:
//!
//! * the submitting thread and the recording threads, which name
//!   themselves by what they call ([`seen`]: `ExecuteCommandLists`, a
//!   list's methods);
//! * our workers, by the names we start them with (`victory-pipelines-N`,
//!   `victory-wide-N`, `victory-late-wait`) and the title's main thread;
//! * the busiest of the other threads (the title's own).
//!
//! A look ([`Sampler::capture`]) suspends the thread, reads its registers
//! and copies the used part of its stack with the kernel's own read, and
//! lets it go: between the two nothing of ours takes a lock, allocates or
//! reads memory that may be gone. The stack is walked afterwards, in the
//! copy ([`Sampler::walk`]), by each image's unwind data (the Windows
//! loader registered it for title images too), every read checked to stay
//! inside the copy. A thread that has used no processor cycles since the
//! last look is where it was: it is not suspended again.
//!
//! Names are found when the report is written, not when a sample is
//! taken ([`Symbols`]): our executable through its PDB (inlined calls
//! too), system and driver code by export or `module+offset`, title code
//! as `title+offset` of the function's start.
//!
//! The report is written every `VICTORY_PROFILE_EVERY` seconds (30) and at
//! exit to `VICTORY_PROFILE_OUT` (`%TEMP%\victory_profile_<pid>.txt`), the
//! stacks for a flame graph beside it (`.folded`). Per kind of thread:
//! time by module, by function (own and with what it calls), where it
//! waited and for which of our functions, the hottest lines of ours. Times
//! are milliseconds per presented frame ([`frame`]).
//!
//! `VICTORY_PROFILE_LONG_MS=<ms>` (off): the samples are split by the frame
//! they fell in, from one present to the next ([`Sampler::boundary`]). Those
//! of frames that took at least that long go to a second report beside the
//! first, `<out>-long` (and its `.folded`), whose times are per long frame;
//! the first then holds the other frames alone. One run gives what the
//! threads do in long frames and in the others, with the same settings.

use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt::Write as _;
use std::hash::{BuildHasherDefault, Hasher};
use std::path::PathBuf;
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

mod report;
mod roles;
mod run;
mod sampler;
mod symbols;
mod tree;
mod walk;

#[cfg(test)]
use report::*;
pub(crate) use roles::*;
pub(crate) use run::*;
use sampler::*;
use symbols::*;
use tree::*;
#[cfg(test)]
use walk::*;

use windows_sys::Win32::Foundation::{
    CloseHandle, DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE, HMODULE, LocalFree,
};
use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, CONTEXT_CONTROL_AMD64, CONTEXT_INTEGER_AMD64, GetThreadContext, IMAGEHLP_LINEW64,
    IMAGEHLP_MODULEW64, ReadProcessMemory, RtlLookupFunctionEntry, RtlVirtualUnwind, SYMBOL_INFOW,
    UNW_FLAG_NHANDLER,
};
use windows_sys::Win32::System::LibraryLoader::{
    GetModuleFileNameW, GetModuleHandleW, GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32,
    LoadLibraryExA,
};
use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
use windows_sys::Win32::System::ProcessStatus::{
    K32EnumProcessModules, K32GetModuleInformation, MODULEINFO,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentThread, GetCurrentThreadId, GetThreadDescription, GetThreadId,
    GetThreadTimes, OpenThread, ResumeThread, SetThreadPriority, SuspendThread, THREAD_GET_CONTEXT,
    THREAD_PRIORITY_TIME_CRITICAL, THREAD_QUERY_INFORMATION, THREAD_QUERY_LIMITED_INFORMATION,
    THREAD_SUSPEND_RESUME, WaitForSingleObject,
};

#[link(name = "kernel32", kind = "raw-dylib")]
unsafe extern "system" {
    /// The processor cycles a thread has used so far.
    fn QueryThreadCycleTime(thread: HANDLE, cycles: *mut u64) -> i32;
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    /// The thread of `process` after `thread` (null: the first), opened
    /// with `access`; an NTSTATUS, not zero after the last.
    fn NtGetNextThread(
        process: HANDLE,
        thread: HANDLE,
        access: u32,
        attributes: u32,
        flags: u32,
        next: *mut HANDLE,
    ) -> i32;
    /// `(thread, class, out, size, written)`: an NTSTATUS.
    fn NtQueryInformationThread(
        thread: HANDLE,
        class: i32,
        information: *mut c_void,
        size: u32,
        written: *mut u32,
    ) -> i32;
}

// ---------------------------------------------------------------------
// What the layer's threads tell the profiler.
// ---------------------------------------------------------------------

/// 0: not asked yet, [`OFF`], [`ON`].
static STATE: AtomicU8 = AtomicU8::new(0);
const OFF: u8 = 1;
const ON: u8 = 2;

/// Frames presented since the profiler started.
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// What a thread was seen doing.
#[derive(Clone, Copy)]
pub(crate) enum Seen {
    /// It called `ExecuteCommandLists` ([`crate::vkq::execute`]).
    Submit = 0,
    /// It called a list's method ([`crate::list::vk_side`]).
    Record = 1,
}

/// A thread that called [`seen`], and how often for each [`Seen`]. A line
/// of the cache each: the recording threads count here at every list call.
#[repr(align(64))]
struct Known {
    thread: AtomicU32,
    seen: [AtomicU64; 2],
}

const KNOWN: usize = 64;
static KNOWN_THREADS: [Known; KNOWN] = [const {
    Known {
        thread: AtomicU32::new(0),
        seen: [const { AtomicU64::new(0) }; 2],
    }
}; KNOWN];

/// Submissions after which a thread is a submitting thread, and list calls
/// after which it is a recording thread: a thread that reads a texture
/// back once while the world loads is neither.
const SUBMITS: u64 = 8;
const LIST_CALLS: u64 = 64;

thread_local! {
    /// This thread's place in [`KNOWN_THREADS`], plus one; 0 before it has
    /// one, 255 if there was none left.
    static MINE: Cell<u8> = const { Cell::new(0) };
}

/// Whether the profiler runs; the first call reads `VICTORY_PROFILE` and
/// starts it.
#[inline]
fn on() -> bool {
    match STATE.load(Relaxed) {
        ON => true,
        OFF => false,
        _ => decide(),
    }
}

#[cold]
fn decide() -> bool {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let started = Config::from_env().is_some_and(start);
        let state = if started { ON } else { OFF };
        STATE.store(state, Relaxed);
    });
    STATE.load(Relaxed) == ON
}

/// The calling thread was seen doing `what`: it is followed once it has
/// done so often enough. Costs a load when the profiler is off.
#[inline]
pub(crate) fn seen(what: Seen) {
    if !on() {
        return;
    }
    let known = match MINE.with(Cell::get) {
        0 => match claim() {
            Some(known) => known,
            None => return,
        },
        255 => return,
        at => &KNOWN_THREADS[usize::from(at) - 1],
    };
    known.seen[what as usize].fetch_add(1, Relaxed);
}

/// A place in [`KNOWN_THREADS`] for the calling thread.
#[cold]
fn claim() -> Option<&'static Known> {
    // SAFETY: a plain query.
    let id = unsafe { GetCurrentThreadId() };
    for (at, known) in KNOWN_THREADS.iter().enumerate() {
        if known
            .thread
            .compare_exchange(0, id, Relaxed, Relaxed)
            .is_ok()
        {
            known.seen[0].store(0, Relaxed);
            known.seen[1].store(0, Relaxed);
            MINE.with(|m| m.set(at as u8 + 1));
            return Some(known);
        }
    }
    MINE.with(|m| m.set(255));
    None
}

/// A frame was presented.
#[inline]
pub(crate) fn frame() {
    if on() {
        FRAMES.fetch_add(1, Relaxed);
    }
}

#[cfg(test)]
mod tests;
