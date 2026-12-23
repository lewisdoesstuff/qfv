//! Where making pipelines spends its time: thread time by kind of work,
//! summed for the whole process ([`totals`], what `victory warm` says when it
//! ends), and with `VICTORY_WARM_TIMES=<file>` one CSV line for every piece of
//! work (kind, start, length and CPU time in ms, the program's hash, its size,
//! and what else there is to say), which `victory warm`'s children append to too.

use std::fmt::Write as _;
use std::fs::File;
use std::io::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// A kind of work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Work {
    /// A console program looked at: what the host binds for it.
    Translate,
    /// Its SPIR-V written.
    Spirv,
    /// SPIR-V rewritten (`guard_simplify`, `mesh_hoist`).
    Rewrite,
    /// The translation caches read and written.
    Cache,
    /// `vkCreateShaderModule`.
    Module,
    /// `vkCreateComputePipelines`.
    Compute,
    /// `vkCreateGraphicsPipelines`, whole pipelines.
    Graphics,
    /// `vkCreateGraphicsPipelines`, a shader library primed.
    Library,
    /// The driver's blob loaded or saved.
    Blob,
}

const KINDS: usize = 9;

/// The kinds' names, by number.
pub const NAMES: [&str; KINDS] = [
    "translate",
    "spirv",
    "rewrite",
    "cache",
    "module",
    "compute",
    "graphics",
    "library",
    "blob",
];

/// When a piece of work began: the clock and this thread's CPU time (a warm
/// runs more threads than the CPU has, so the clock alone says little).
#[derive(Clone, Copy, Debug)]
pub struct Began {
    at: Instant,
    cpu: Duration,
}

impl Began {
    pub fn now() -> Began {
        Began {
            at: Instant::now(),
            cpu: thread_cpu(),
        }
    }

    pub fn elapsed(&self) -> Duration {
        self.at.elapsed()
    }
}

/// This thread's CPU time (zero where the host has no call for it).
fn thread_cpu() -> Duration {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
        let zero = FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        };
        let (mut made, mut ended, mut kernel, mut user) = (zero, zero, zero, zero);
        // SAFETY: this thread's own pseudo handle and four locals to write to.
        let ok = unsafe {
            GetThreadTimes(
                GetCurrentThread(),
                &mut made,
                &mut ended,
                &mut kernel,
                &mut user,
            )
        };
        if ok != 0 {
            let ticks =
                |t: FILETIME| u64::from(t.dwHighDateTime) << 32 | u64::from(t.dwLowDateTime);
            return Duration::from_nanos((ticks(kernel) + ticks(user)) * 100);
        }
    }
    Duration::ZERO
}

static NS: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static CPU: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static COUNT: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];

fn epoch() -> Instant {
    static AT: OnceLock<Instant> = OnceLock::new();
    *AT.get_or_init(Instant::now)
}

fn file() -> Option<&'static Mutex<File>> {
    static FILE: OnceLock<Option<Mutex<File>>> = OnceLock::new();
    FILE.get_or_init(|| {
        epoch();
        let path = std::env::var_os("VICTORY_WARM_TIMES").filter(|v| !v.is_empty())?;
        File::options()
            .create(true)
            .append(true)
            .open(path)
            .ok()
            .map(Mutex::new)
    })
    .as_ref()
}

/// Books work of `kind` that began at `since` and ends now: `hash` names what
/// was worked on, `size` its words or bytes; `detail` is asked for only when
/// the lines are written. Returns its length.
pub fn note(
    kind: Work,
    since: Began,
    hash: &dyn std::fmt::Display,
    size: usize,
    detail: impl FnOnce() -> String,
) -> Duration {
    let took = since.elapsed();
    let cpu = thread_cpu().saturating_sub(since.cpu);
    CPU[kind as usize].fetch_add(cpu.as_nanos() as u64, Ordering::Relaxed);
    NS[kind as usize].fetch_add(took.as_nanos() as u64, Ordering::Relaxed);
    COUNT[kind as usize].fetch_add(1, Ordering::Relaxed);
    if let Some(f) = file() {
        let start = since.at.saturating_duration_since(epoch()).as_secs_f64() * 1e3;
        let mut line = String::new();
        let _ = writeln!(
            line,
            "{},{},{start:.1},{:.2},{:.1},{hash},{size},{}",
            std::process::id(),
            NAMES[kind as usize],
            took.as_secs_f64() * 1e3,
            cpu.as_secs_f64() * 1e3,
            detail().replace([',', '\n'], " ")
        );
        let _ = f
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .write_all(line.as_bytes());
    }
    took
}

/// Writes a line of the caller's own, if lines are written.
pub fn line(what: std::fmt::Arguments<'_>) {
    if let Some(f) = file() {
        let line = format!("{},{what}\n", std::process::id());
        let _ = f
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .write_all(line.as_bytes());
    }
}

/// Whether the lines are written (`VICTORY_WARM_TIMES`).
pub fn logged() -> bool {
    file().is_some()
}

/// Thread time, CPU time and pieces of work so far, by kind.
pub fn totals() -> [(Duration, Duration, u64); KINDS] {
    std::array::from_fn(|i| {
        (
            Duration::from_nanos(NS[i].load(Ordering::Relaxed)),
            Duration::from_nanos(CPU[i].load(Ordering::Relaxed)),
            COUNT[i].load(Ordering::Relaxed),
        )
    })
}

/// [`totals`] in words: `translate 12.3 s (400), ...`, the kinds that ran.
pub fn said() -> String {
    let mut out = String::new();
    for (name, (t, cpu, n)) in NAMES.iter().zip(totals()) {
        if n > 0 {
            let sep = if out.is_empty() { "" } else { ", " };
            let _ = write!(
                out,
                "{sep}{name} {:.1} s of CPU in {:.1} s ({n})",
                cpu.as_secs_f64(),
                t.as_secs_f64()
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_work_is_summed_by_kind() {
        let before = totals()[Work::Module as usize];
        let t = Began::now();
        std::thread::sleep(Duration::from_millis(2));
        let took = note(Work::Module, t, &"aa", 4, || {
            unreachable!("no file, no detail")
        });
        assert!(took >= Duration::from_millis(2));
        let after = totals()[Work::Module as usize];
        assert!(after.2 > before.2);
        assert!(after.0 >= before.0 + Duration::from_millis(2));
        assert!(said().contains("module "));
    }
}
