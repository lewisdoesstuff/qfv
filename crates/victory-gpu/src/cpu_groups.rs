//! The process's processor time by thread group, with the frame line (main
//! 11-30, after run 948: our defer pool runs beside the title's own job
//! workers; does it take their time?). Every thread of the process is
//! looked at once a line (a snapshot of the system's threads, every ~2 s):
//! its user + kernel time since the last line goes to its group, by its
//! name: our pool (`victory-defer-*`), our submitting thread, victory-ecl,
//! our other threads (`victory-*`), and the rest by their own names (the
//! title's, the driver's, the runtime's), digits dropped so a numbered set
//! is one group. Release builds too.

#![cfg(windows)]

use std::collections::HashMap;
use std::sync::Mutex;

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};

struct Thread {
    id: u32,
    handle: usize,
    group: String,
    /// User + kernel µs at the last line.
    last: u64,
    alive: bool,
}

static THREADS: Mutex<Vec<Thread>> = Mutex::new(Vec::new());

fn name_of(handle: HANDLE) -> String {
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::System::Threading::GetThreadDescription;
    let mut name = std::ptr::null_mut();
    // SAFETY: the system allocates the string; we free it with LocalFree.
    unsafe {
        if GetThreadDescription(handle, &mut name) < 0 || name.is_null() {
            return String::new();
        }
        let len = (0..).take_while(|&i| *name.add(i) != 0).count();
        let text = String::from_utf16_lossy(std::slice::from_raw_parts(name, len));
        LocalFree(name.cast());
        text
    }
}

/// A thread's group, from its name.
pub(crate) fn group_of(name: &str) -> String {
    if name.starts_with("victory-defer") {
        return "our defer pool".into();
    }
    if name == "victory-submit" {
        return "victory-submit".into();
    }
    if name == "victory-ecl" {
        return "victory-ecl".into();
    }
    if name.starts_with("victory") {
        return "our other threads".into();
    }
    if name.is_empty() {
        return "(no name)".into();
    }
    let g: String = name
        .chars()
        .filter(|c| !c.is_ascii_digit())
        .collect::<String>()
        .trim_end_matches(['-', '_', ' ', '#', ':'])
        .to_string();
    if g.is_empty() { "(digits)".into() } else { g }
}

fn spent(handle: HANDLE) -> u64 {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::GetThreadTimes;
    let zero = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: an open thread handle and four valid out pointers.
    if unsafe { GetThreadTimes(handle, &mut created, &mut exited, &mut kernel, &mut user) } == 0 {
        return 0;
    }
    let us = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32 | u64::from(t.dwLowDateTime)) / 10;
    us(user) + us(kernel)
}

/// The line: each group's processor ms a frame since the last, biggest
/// first (the first line only learns the threads).
pub(crate) fn line(frames: f64) {
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcessId, OpenThread, THREAD_QUERY_LIMITED_INFORMATION,
    };
    if frames <= 0.0 {
        return;
    }
    let mut threads = THREADS.lock().unwrap_or_else(|e| e.into_inner());
    let first = threads.is_empty();
    // SAFETY: plain queries and a snapshot of the system's threads.
    let (process, snapshot) = unsafe {
        (
            GetCurrentProcessId(),
            CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0),
        )
    };
    if snapshot == INVALID_HANDLE_VALUE {
        return;
    }
    let mut seen = Vec::new();
    // SAFETY: zeroed is a valid THREADENTRY32; its size is set before use.
    let mut entry: THREADENTRY32 = unsafe { std::mem::zeroed() };
    entry.dwSize = size_of::<THREADENTRY32>() as u32;
    // SAFETY: `snapshot` is open; `entry` is sized.
    let mut more = unsafe { Thread32First(snapshot, &mut entry) } != 0;
    while more {
        if entry.th32OwnerProcessID == process {
            seen.push(entry.th32ThreadID);
        }
        // SAFETY: as above.
        more = unsafe { Thread32Next(snapshot, &mut entry) } != 0;
    }
    // SAFETY: we opened it.
    unsafe { CloseHandle(snapshot) };
    for t in threads.iter_mut() {
        t.alive = seen.contains(&t.id);
    }
    let mut by: HashMap<String, (u64, u32)> = HashMap::new();
    for t in threads.iter_mut().filter(|t| t.alive) {
        // A name set after the thread was first seen.
        if t.group == "(no name)" {
            t.group = group_of(&name_of(t.handle as HANDLE));
        }
        let now = spent(t.handle as HANDLE);
        let g = by.entry(t.group.clone()).or_default();
        g.0 += now.saturating_sub(t.last);
        g.1 += 1;
        t.last = now;
    }
    // Gone: their handles closed (their last stretch is not counted).
    threads.retain(|t| {
        if !t.alive {
            // SAFETY: we opened it.
            unsafe { CloseHandle(t.handle as HANDLE) };
        }
        t.alive
    });
    for id in seen {
        if threads.iter().any(|t| t.id == id) {
            continue;
        }
        // SAFETY: opens a thread of our own process, for queries only.
        let handle = unsafe { OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, id) };
        if handle.is_null() {
            continue;
        }
        threads.push(Thread {
            id,
            handle: handle as usize,
            group: group_of(&name_of(handle)),
            last: spent(handle),
            alive: true,
        });
    }
    drop(threads);
    if first {
        return;
    }
    let mut groups: Vec<(String, (u64, u32))> = by.into_iter().collect();
    groups.sort_by(|a, b| b.1.0.cmp(&a.1.0));
    let text: Vec<String> = groups
        .iter()
        .take(10)
        .map(|(g, (us, n))| format!("{g} ({n}) {:.1}", *us as f64 / 1000.0 / frames))
        .collect();
    tracing::info!(
        "processor ms a frame by thread group (threads): {}",
        text.join(", ")
    );
}

#[cfg(test)]
mod tests {
    #[test]
    fn threads_are_grouped_by_name() {
        use super::group_of;
        assert_eq!(group_of("victory-defer-3"), "our defer pool");
        assert_eq!(group_of("victory-submit"), "victory-submit");
        assert_eq!(group_of("victory-ecl"), "victory-ecl");
        assert_eq!(group_of("victory-window"), "our other threads");
        assert_eq!(group_of("Job Worker 12"), "Job Worker");
        assert_eq!(group_of("worker_7"), "worker");
        assert_eq!(group_of(""), "(no name)");
        assert_eq!(group_of("42"), "(digits)");
    }
}
