//! A memory line every second (`VICTORY_MEMORY_SECOND=1`; off by default):
//! the process's private bytes and working set, the PC's free memory and
//! commit, the process's page faults and the PC's hard page reads a second.
//!
//! The memory line comes once in five seconds and runq's machine line once,
//! when measuring starts. Run 402 slid from 14 fps to 1 in its last minute
//! and hung before the world, with staging made and let go by the hundreds
//! a frame: whether the PC was paging then needs the memory second by
//! second (hangs-2026-11-26.md, "402 the lead-in").

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::System::Performance::{
    PDH_FMT_COUNTERVALUE, PDH_FMT_DOUBLE, PDH_HCOUNTER, PDH_HQUERY, PdhAddEnglishCounterW,
    PdhCollectQueryData, PdhGetFormattedCounterValue, PdhOpenQueryW,
};

/// Whether the line is said.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MEMORY_SECOND").is_some_and(|v| v == "1"))
}

/// The PC's hard page reads a second (`\Memory\Pages Input/sec`): a PDH
/// query and its counter, sampled once a line.
struct Pdh(PDH_HQUERY, PDH_HCOUNTER);

// SAFETY: PDH handles may be used from any thread; the mutex keeps one at a
// time.
unsafe impl Send for Pdh {}

fn pdh() -> Option<&'static Mutex<Pdh>> {
    static PDH: OnceLock<Option<Mutex<Pdh>>> = OnceLock::new();
    PDH.get_or_init(|| {
        let path: Vec<u16> = "\\Memory\\Pages Input/sec\0".encode_utf16().collect();
        let mut query: PDH_HQUERY = std::ptr::null_mut();
        let mut counter: PDH_HCOUNTER = std::ptr::null_mut();
        // SAFETY: out-parameters of the calls; a NUL-ended path.
        unsafe {
            if PdhOpenQueryW(std::ptr::null(), 0, &mut query) != 0
                || PdhAddEnglishCounterW(query, path.as_ptr(), 0, &mut counter) != 0
            {
                return None;
            }
            // A rate needs two samples: the first is taken here.
            PdhCollectQueryData(query);
        }
        Some(Mutex::new(Pdh(query, counter)))
    })
    .as_ref()
}

/// Hard page reads a second since the last asking; `None` if PDH could not
/// be had.
fn hard_reads() -> Option<f64> {
    let pdh = pdh()?.lock().unwrap_or_else(|e| e.into_inner());
    let mut value = PDH_FMT_COUNTERVALUE::default();
    // SAFETY: live handles and an out-parameter.
    let ok = unsafe {
        PdhCollectQueryData(pdh.0) == 0
            && PdhGetFormattedCounterValue(pdh.1, PDH_FMT_DOUBLE, std::ptr::null_mut(), &mut value)
                == 0
    };
    // SAFETY: the value was asked for as a double.
    ok.then(|| unsafe { value.Anonymous.doubleValue })
}

/// The memory line, once a second with the frame lines.
pub(crate) fn line() {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetPerformanceInfo, K32GetProcessMemoryInfo, PERFORMANCE_INFORMATION,
        PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if !on() {
        return;
    }
    static LAST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    // SAFETY: plain data the calls fill in, sized structures, our own process.
    let (c, p) = unsafe {
        let mut c: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
        c.cb = size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb);
        let mut p: PERFORMANCE_INFORMATION = std::mem::zeroed();
        p.cb = size_of::<PERFORMANCE_INFORMATION>() as u32;
        K32GetPerformanceInfo(&mut p, p.cb);
        (c, p)
    };
    let now = crate::host::now_ms();
    let faults = u64::from(c.PageFaultCount);
    let (then, before) = (LAST[0].swap(now, Relaxed), LAST[1].swap(faults, Relaxed));
    let seconds = (now.saturating_sub(then) as f64 / 1000.0).max(1e-3);
    let per_second = if then == 0 {
        0.0
    } else {
        faults.saturating_sub(before) as f64 / seconds
    };
    let mb = |n: usize| (n as u64 * p.PageSize as u64) >> 20;
    tracing::info!(
        "memory this second (VICTORY_MEMORY_SECOND): the process {} MB private, {} MB in memory, {per_second:.0} page faults a second; \
         the PC {} MB free, {} MB committed of {} MB; hard page reads {} a second",
        c.PagefileUsage as u64 >> 20,
        c.WorkingSetSize as u64 >> 20,
        mb(p.PhysicalAvailable),
        mb(p.CommitTotal),
        mb(p.CommitLimit),
        hard_reads().map_or_else(|| "?".to_owned(), |r| format!("{r:.0}")),
    );
}

#[cfg(test)]
mod tests {
    /// The PC's hard page reads can be asked for (a rate, from the second
    /// sample on).
    #[test]
    fn hard_page_reads_are_read() {
        let first = super::hard_reads();
        std::thread::sleep(std::time::Duration::from_millis(200));
        let second = super::hard_reads();
        assert!(
            first.is_some() && second.is_some_and(|r| r >= 0.0),
            "{first:?} {second:?}"
        );
    }
}
