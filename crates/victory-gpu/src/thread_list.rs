//! The process's threads for the processor-time lines (`crate::cpu_groups`,
//! `crate::cpu_split`).
//!
//! The lines took a snapshot of every thread on the system
//! (`CreateToolhelp32Snapshot`) each time they ran, on the title's present
//! call. That made the long frames at the house: from runs 960/965 on,
//! 67-78% of the frames over 93 ms fell within 0.1 s of the 5-second line
//! block, and such frames went from 0.1-0.2% (948, 955) to 1.5% (969), each
//! ~36 ms over two frames (cpath, main 12-01).
//!
//! `VICTORY_CPU_LINES_QUICK` (toggled!, on; `=0` off): the list is the last snapshot,
//! taken again at most every 30 s on a thread of its own
//! (`victory-threads`), never on the caller's. A thread made since is
//! counted from the next snapshot on; one that ended keeps its last times.
//! With it off, a snapshot every call, as before. Run 971 (in-run A/B, 9
//! cycles): frames over 93 ms 1.74% off, 0.16% on; p99 -23.6 ms, wall -1.2
//! +-1.8.

#![cfg(windows)]

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

/// Whether the lines take the kept list.
pub(crate) fn quick() -> bool {
    crate::toggled!("VICTORY_CPU_LINES_QUICK", on)
}

/// How old the kept list may be.
const FRESH: std::time::Duration = std::time::Duration::from_secs(30);

static KEPT: Mutex<Option<(std::time::Instant, Arc<Vec<u32>>)>> = Mutex::new(None);
static TAKING: AtomicBool = AtomicBool::new(false);

/// The ids of this process's threads (`None`: not known yet, or the
/// snapshot failed; the line then skips this time).
pub(crate) fn ids() -> Option<Arc<Vec<u32>>> {
    if !quick() {
        return snapshot().map(Arc::new);
    }
    let kept = KEPT.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let stale = kept.as_ref().is_none_or(|(at, _)| at.elapsed() >= FRESH);
    if stale && !TAKING.swap(true, Relaxed) {
        let spawned = std::thread::Builder::new()
            .name("victory-threads".into())
            .spawn(|| {
                if let Some(ids) = snapshot() {
                    *KEPT.lock().unwrap_or_else(|e| e.into_inner()) =
                        Some((std::time::Instant::now(), Arc::new(ids)));
                }
                TAKING.store(false, Relaxed);
            });
        if spawned.is_err() {
            TAKING.store(false, Relaxed);
        }
    }
    kept.map(|(_, ids)| ids)
}

/// A snapshot of the system's threads, this process's ids.
fn snapshot() -> Option<Vec<u32>> {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    // SAFETY: plain queries and a snapshot of the system's threads.
    let (process, snapshot) = unsafe {
        (
            GetCurrentProcessId(),
            CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0),
        )
    };
    if snapshot == INVALID_HANDLE_VALUE {
        return None;
    }
    let mut ids = Vec::new();
    // SAFETY: zeroed is a valid THREADENTRY32; its size is set before use.
    let mut entry: THREADENTRY32 = unsafe { std::mem::zeroed() };
    entry.dwSize = size_of::<THREADENTRY32>() as u32;
    // SAFETY: `snapshot` is open; `entry` is sized.
    let mut more = unsafe { Thread32First(snapshot, &mut entry) } != 0;
    while more {
        if entry.th32OwnerProcessID == process {
            ids.push(entry.th32ThreadID);
        }
        // SAFETY: as above.
        more = unsafe { Thread32Next(snapshot, &mut entry) } != 0;
    }
    // SAFETY: we opened it.
    unsafe { CloseHandle(snapshot) };
    Some(ids)
}

#[cfg(test)]
mod tests {
    /// This thread is in a fresh snapshot.
    #[test]
    fn a_snapshot_holds_this_thread() {
        // SAFETY: a plain query.
        let me = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        assert!(super::snapshot().expect("a snapshot").contains(&me));
    }
}
