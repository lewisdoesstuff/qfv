//! Diagnostics: how fast the relay's fetches of card copies' pieces run,
//! beside the card's memory as the system counts it and the PC's free
//! memory and commit, once a frame line (also with no fetches).
//!
//! Run 450 (cell) melted down for ~100 s: the waits for these fetches went
//! from 2.5-3.5 to 17-133 ms a frame with the same ~700 pieces, and the
//! card stood idle behind us. The suspect is the system's video memory
//! manager paging (card memory at ~13.8 of ~14.8 GB, 5-6.6 GB of the PC's
//! shared memory in use): this line says ms per MB fetched beside the use
//! of both memories against their budgets, so the next meltdown shows
//! whether the rate falls with the memory near its budget.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Fetches, their microseconds and bytes, since the last line; the
/// slowest fetch's microseconds per MB.
static FETCHES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// A fetch of `bytes` that took `us` from its start to its merge.
pub(crate) fn note(us: u64, bytes: u64) {
    FETCHES[0].fetch_add(1, Relaxed);
    FETCHES[1].fetch_add(us, Relaxed);
    FETCHES[2].fetch_add(bytes, Relaxed);
    if bytes >= 1 << 16 {
        FETCHES[3].fetch_max(us * (1 << 20) / bytes, Relaxed);
    }
}

/// Per frame over `frames`, with the memory as it is now.
pub(crate) fn line(frames: f64) {
    let [n, us, bytes, worst] = [0, 1, 2, 3].map(|i| FETCHES[i].swap(0, Relaxed));
    let mb = bytes as f64 / (1 << 20) as f64;
    let ms = us as f64 / 1000.0;
    let memory = crate::host::host().and_then(|h| h.video_memory()).map_or(
        String::from("unknown"),
        |[budget, used, shared_budget, shared]| {
            let m = |b: u64| b / (1 << 20);
            format!(
                "card {} of {} MB ({:.0}%), shared {} of {} MB",
                m(used),
                m(budget),
                100.0 * used as f64 / budget.max(1) as f64,
                m(shared),
                m(shared_budget)
            )
        },
    );
    let (free, commit, limit) = system_memory();
    let g = |b: u64| b / (1 << 20);
    tracing::info!(
        "card copies' fetches per frame: {:.1} fetches, {:.1} MB, {:.1} ms ({:.2} ms per MB; slowest {:.2} ms per MB); memory now: {memory};          the PC: {} MB free, {} of {} MB committed",
        n as f64 / frames,
        mb / frames,
        ms / frames,
        if mb > 0.0 { ms / mb } else { 0.0 },
        worst as f64 / 1000.0,
        g(free),
        g(commit),
        g(limit)
    );
}

/// The PC's memory in bytes: physical memory free, the commit charge and
/// its limit (page file included).
fn system_memory() -> (u64, u64, u64) {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    unsafe { GlobalMemoryStatusEx(&mut m) };
    (
        m.ullAvailPhys,
        m.ullTotalPageFile.saturating_sub(m.ullAvailPageFile),
        m.ullTotalPageFile,
    )
}
