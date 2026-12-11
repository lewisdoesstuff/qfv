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

/// The PC's paging counters, sampled once a line through one PDH query:
/// hard page reads (all of them, pagefile and mapped files alike), pages
/// written out (the pagefile and dirty mapped pages), faults met from the
/// file cache, the pagefile's use in percent, bytes read from and written to
/// disk, disk reads a second, and the disks' queue now. Pages read with few
/// written and the pagefile flat is file I/O (data files streaming in);
/// pages written and the pagefile filling is memory pressure. Disk bytes
/// over disk reads is the size of a read; the queue says how many are in
/// flight (the user saw GB/s write spikes while loading, reads idle).
const COUNTERS: [&str; 8] = [
    r"\Memory\Pages Input/sec",
    r"\Memory\Pages Output/sec",
    r"\Memory\Cache Faults/sec",
    r"\Paging File(_Total)\% Usage",
    r"\PhysicalDisk(_Total)\Disk Read Bytes/sec",
    r"\PhysicalDisk(_Total)\Disk Write Bytes/sec",
    r"\PhysicalDisk(_Total)\Disk Reads/sec",
    r"\PhysicalDisk(_Total)\Current Disk Queue Length",
];

struct Pdh(PDH_HQUERY, Vec<PDH_HCOUNTER>);

// SAFETY: PDH handles may be used from any thread; the mutex keeps one at a
// time.
unsafe impl Send for Pdh {}

fn pdh() -> Option<&'static Mutex<Pdh>> {
    static PDH: OnceLock<Option<Mutex<Pdh>>> = OnceLock::new();
    PDH.get_or_init(|| {
        let mut query: PDH_HQUERY = std::ptr::null_mut();
        // SAFETY: an out-parameter.
        if unsafe { PdhOpenQueryW(std::ptr::null(), 0, &mut query) } != 0 {
            return None;
        }
        let mut counters = Vec::new();
        for path in COUNTERS {
            let path: Vec<u16> = path.encode_utf16().chain([0]).collect();
            let mut counter: PDH_HCOUNTER = std::ptr::null_mut();
            // SAFETY: a live query, a NUL-ended path and an out-parameter; a
            // counter that cannot be had stays null and reads as unknown.
            if unsafe { PdhAddEnglishCounterW(query, path.as_ptr(), 0, &mut counter) } != 0 {
                counter = std::ptr::null_mut();
            }
            counters.push(counter);
        }
        // A rate needs two samples: the first is taken here.
        // SAFETY: a live query.
        unsafe { PdhCollectQueryData(query) };
        Some(Mutex::new(Pdh(query, counters)))
    })
    .as_ref()
}

/// [`COUNTERS`] since the last asking (`None` each for one PDH could not
/// give).
fn paging() -> [Option<f64>; 8] {
    let mut out = [None; 8];
    let Some(pdh) = pdh() else { return out };
    let pdh = pdh.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: a live query.
    if unsafe { PdhCollectQueryData(pdh.0) } != 0 {
        return out;
    }
    for (slot, &counter) in out.iter_mut().zip(&pdh.1) {
        if counter.is_null() {
            continue;
        }
        let mut value = PDH_FMT_COUNTERVALUE::default();
        // SAFETY: a live counter and an out-parameter; the value was asked
        // for as a double.
        unsafe {
            if PdhGetFormattedCounterValue(
                counter,
                PDH_FMT_DOUBLE,
                std::ptr::null_mut(),
                &mut value,
            ) == 0
            {
                *slot = Some(value.Anonymous.doubleValue);
            }
        }
    }
    out
}

/// Hard page reads a second since the last asking.
#[cfg(test)]
fn hard_reads() -> Option<f64> {
    paging()[0]
}

/// This process's file I/O from its start (not mapped views): bytes read,
/// bytes written, reads, writes.
fn io_counts() -> [u64; 4] {
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetProcessIoCounters, IO_COUNTERS,
    };
    // SAFETY: plain data the call fills in, our own process.
    unsafe {
        let mut io: IO_COUNTERS = std::mem::zeroed();
        GetProcessIoCounters(GetCurrentProcess(), &mut io);
        [
            io.ReadTransferCount,
            io.WriteTransferCount,
            io.ReadOperationCount,
            io.WriteOperationCount,
        ]
    }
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
    let now = crate::title_mem::now_ms();
    let faults = u64::from(c.PageFaultCount);
    let (then, before) = (LAST[0].swap(now, Relaxed), LAST[1].swap(faults, Relaxed));
    let seconds = (now.saturating_sub(then) as f64 / 1000.0).max(1e-3);
    let per_second = if then == 0 {
        0.0
    } else {
        faults.saturating_sub(before) as f64 / seconds
    };
    let mb = |n: usize| (n as u64 * p.PageSize as u64) >> 20;
    static IO: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    let io = io_counts();
    let rate: Vec<f64> = (0..4)
        .map(|k| io[k].saturating_sub(IO[k].swap(io[k], Relaxed)) as f64 / seconds)
        .collect();
    let mib = (1 << 20) as f64;
    let [
        input,
        output,
        cache,
        pagefile,
        disk_read,
        disk_write,
        disk_reads,
        queue,
    ] = paging();
    let n = |v: Option<f64>| v.map_or_else(|| "?".to_owned(), |v| format!("{v:.0}"));
    let per_read = match (disk_read, disk_reads) {
        (Some(b), Some(r)) if r >= 1.0 => format!("{:.0}", b / r / 1024.0),
        _ => "?".to_owned(),
    };
    tracing::info!(
        concat!(
            "memory this second (VICTORY_MEMORY_SECOND): the process {} MB private, {} MB in memory, {:.0} page faults a second, ",
            "files read {:.1} MB in {:.0} reads and written {:.1} MB in {:.0} writes a second; ",
            "the PC {} MB free, {} MB committed of {} MB; hard page reads {} a second, pages written out {}, cache faults {}, ",
            "the pagefile {}% used; disks: {} MB read in {} reads ({} KB each), {} MB written a second, {} in their queues"
        ),
        c.PagefileUsage as u64 >> 20,
        c.WorkingSetSize as u64 >> 20,
        per_second,
        rate[0] / mib,
        rate[2],
        rate[1] / mib,
        rate[3],
        mb(p.PhysicalAvailable),
        mb(p.CommitTotal),
        mb(p.CommitLimit),
        n(input),
        n(output),
        n(cache),
        pagefile.map_or_else(|| "?".to_owned(), |v| format!("{v:.1}")),
        n(disk_read.map(|b| b / mib)),
        n(disk_reads),
        per_read,
        n(disk_write.map(|b| b / mib)),
        queue.map_or_else(|| "?".to_owned(), |v| format!("{v:.0}")),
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
