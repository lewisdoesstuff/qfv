//! The process's processor time per frame, split between our threads
//! (named `victory-*`) and all others (the title's, the driver's, the
//! runtime's), for the release frame line (`VICTORY_HEAP_PRIORITY`'s A/B:
//! whether a thread of ours at the title's priority starves the title).
//! Once a line: a snapshot of the process's threads, each new one opened
//! and named once, then each thread's processor time since the last line
//! (`GetThreadTimes`: ticks of ~15.6 ms, summed over a second of threads
//! it is close). A thread that ended since the last line loses its last
//! part.

use std::collections::HashMap;
use std::sync::Mutex;

struct Seen {
    handle: usize,
    ours: bool,
    heap_pass: bool,
    /// User + kernel time at the last line, microseconds.
    last: u64,
}

static THREADS: Mutex<Option<HashMap<u32, Seen>>> = Mutex::new(None);

fn name_of(handle: windows_sys::Win32::Foundation::HANDLE) -> String {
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

fn time_of(handle: windows_sys::Win32::Foundation::HANDLE) -> u64 {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::GetThreadTimes;
    let zero = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: an open thread handle and four valid out pointers.
    unsafe { GetThreadTimes(handle, &mut created, &mut exited, &mut kernel, &mut user) };
    let us = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32 | u64::from(t.dwLowDateTime)) / 10;
    us(user) + us(kernel)
}

/// Processor ms per frame since the last call: our threads, the others,
/// and of ours the heap pass's thread (`victory-heap-pass`).
pub(crate) fn per_frame(frames: f64) -> (f64, f64, f64) {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcessId, OpenThread, THREAD_QUERY_LIMITED_INFORMATION,
    };
    let mut threads = THREADS.lock().unwrap_or_else(|e| e.into_inner());
    let threads = threads.get_or_insert_with(HashMap::new);
    // SAFETY: plain queries and a snapshot of the system's threads.
    let (process, snapshot) = unsafe {
        (
            GetCurrentProcessId(),
            CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0),
        )
    };
    if snapshot == INVALID_HANDLE_VALUE {
        return (0.0, 0.0, 0.0);
    }
    let mut alive = Vec::new();
    // SAFETY: zeroed is a valid THREADENTRY32; its size is set before use.
    let mut entry: THREADENTRY32 = unsafe { std::mem::zeroed() };
    entry.dwSize = size_of::<THREADENTRY32>() as u32;
    // SAFETY: `snapshot` is open; `entry` is sized.
    let mut more = unsafe { Thread32First(snapshot, &mut entry) } != 0;
    while more {
        if entry.th32OwnerProcessID == process {
            alive.push(entry.th32ThreadID);
        }
        // SAFETY: as above.
        more = unsafe { Thread32Next(snapshot, &mut entry) } != 0;
    }
    // SAFETY: we opened it.
    unsafe { CloseHandle(snapshot) };
    let (mut ours, mut others, mut heap) = (0u64, 0u64, 0u64);
    for &id in &alive {
        let seen = match threads.get_mut(&id) {
            Some(seen) => seen,
            None => {
                // SAFETY: opens a thread of our own process to query it.
                let handle = unsafe { OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, id) };
                if handle.is_null() {
                    continue;
                }
                let name = name_of(handle);
                threads.entry(id).or_insert(Seen {
                    handle: handle as usize,
                    ours: name.starts_with("victory"),
                    heap_pass: name == "victory-heap-pass",
                    last: 0,
                })
            }
        };
        let now = time_of(seen.handle as windows_sys::Win32::Foundation::HANDLE);
        let spent = now.saturating_sub(seen.last);
        seen.last = now;
        if seen.ours {
            ours += spent;
            if seen.heap_pass {
                heap += spent;
            }
        } else {
            others += spent;
        }
    }
    threads.retain(|id, seen| {
        let keep = alive.contains(id);
        if !keep {
            // SAFETY: we opened it.
            unsafe { CloseHandle(seen.handle as windows_sys::Win32::Foundation::HANDLE) };
        }
        keep
    });
    let ms = |us: u64| us as f64 / 1e3 / frames.max(1.0);
    (ms(ours), ms(others), ms(heap))
}

#[cfg(test)]
mod tests {
    /// A busy thread named as ours is counted as ours.
    #[test]
    fn a_busy_thread_of_ours_is_counted_as_ours() {
        let _ = super::per_frame(1.0);
        let busy = std::thread::Builder::new()
            .name("victory-cpu-split-test".into())
            .spawn(|| {
                let began = std::time::Instant::now();
                let mut x = 0u64;
                while began.elapsed() < std::time::Duration::from_millis(120) {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                }
                std::hint::black_box(x);
                // Stay alive until looked at.
                std::thread::sleep(std::time::Duration::from_millis(400));
            })
            .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(200));
        let (ours, _, heap) = super::per_frame(1.0);
        assert!(ours >= 30.0, "ours {ours}");
        assert_eq!(heap, 0.0);
        busy.join().unwrap();
    }
}
