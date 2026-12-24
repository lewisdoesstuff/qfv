//! Running totals for victory-gpu's frame trace (`VICTORY_VK_FRAME_TRACE=1`).
//!
//! Every value here counts up from the start and is never reset (unlike the
//! 10 s lines' counters, which are swapped to zero when they print). The
//! trace reads them all at each of the title's presents; the differences
//! since the present before are that frame's. Each add is one relaxed
//! atomic add, so the counters are on in every build; the timings around
//! them are only at places that run at most a few times a frame.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// What is counted. `…Ns` are nanoseconds, the rest are counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum P {
    /// `Backend::present`: waiting for frame N-2's flip to pass on the card.
    FlipN2WaitNs,
    /// `Backend::present`: waiting for the `vk-present` thread to return
    /// the previous present (`wait_presents_issued`).
    FlipHandoffNs,
    /// `Backend::present`: `vkAcquireNextImageKHR` (`acquire_within`).
    FlipAcquireNs,
    /// `Backend::present` as a whole, and how many.
    FlipNs,
    Flips,
    /// Flips skipped because the previous present was still in the driver
    /// (`VICTORY_VK_PRESENT_SKIP`).
    FlipsSkipped,
    /// `vkQueuePresentKHR` (whichever thread calls it), and how many.
    PresKhrNs,
    PresKhrCalls,
    /// The present gate's wait for the flip's blit before it.
    PresentGateNs,
    /// `vkQueueSubmit2` in the submitter's release: the queue lock, the call.
    QsubLockNs,
    QsubCallNs,
    /// The glue's release hook (dirty-texture re-uploads under `st`).
    ReleaseHookNs,
    /// `CompilePool::on_frame`: its time, the pipelines it destroyed after
    /// their retire delay, and the cold ones it evicted.
    PipeOnFrameNs,
    PipeDestroyed,
    PipeEvicted,
    /// Evicted pipelines a recording asked for again (an urgent re-make).
    PipeRecreated,
    /// `vk memory path: budget reclaim of cold pages`: its time and runs.
    MemReclaimNs,
    MemReclaims,
    /// vk-submit-pace (`VICTORY_VK_SUBMIT_MAX_AHEAD`): the submitting
    /// thread's sleeps for its queue's depth, and how many.
    SubmitPaceNs,
    SubmitPaces,
    Count,
}

const N: usize = P::Count as usize;

static TOTAL: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

/// Adds `n` to `p`'s total.
#[inline]
pub fn add(p: P, n: u64) {
    TOTAL[p as usize].fetch_add(n, Relaxed);
}

/// Adds the time since `t0` (ns) to `p`'s total.
#[inline]
pub fn add_since(p: P, t0: std::time::Instant) {
    add(p, t0.elapsed().as_nanos() as u64);
}

/// `p`'s total so far.
pub fn total(p: P) -> u64 {
    TOTAL[p as usize].load(Relaxed)
}

/// Every total, in `P` order.
pub fn snapshot() -> [u64; N] {
    std::array::from_fn(|i| TOTAL[i].load(Relaxed))
}

/// How many totals there are.
pub const COUNT: usize = N;

/// Whether each flip notes when the card finished it ([`flip_done`]); set
/// by the trace when it starts.
static FLIP_TIMES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The card's flip completions not yet taken (ns on [`now_ns`]'s clock).
static FLIPS_DONE: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());

/// Turns the flips' completion times on or off.
pub fn set_flip_times(on: bool) {
    FLIP_TIMES.store(on, Relaxed);
}

/// Whether flips note their completion times.
pub fn flip_times() -> bool {
    FLIP_TIMES.load(Relaxed)
}

/// ns since the first call (a process-wide clock).
pub fn now_ns() -> u64 {
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    EPOCH
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_nanos() as u64
}

/// The performance counter's ticks as ns (`clock_ns`'s clock).
pub fn ticks_ns(ticks: u64) -> u64 {
    #[cfg(windows)]
    {
        static HZ: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let hz = *HZ.get_or_init(|| {
            let mut hz = 0i64;
            // SAFETY: writes one integer; never fails since Windows XP.
            unsafe {
                windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut hz);
            }
            hz.max(1) as u64
        });
        (u128::from(ticks) * 1_000_000_000 / u128::from(hz)) as u64
    }
    #[cfg(not(windows))]
    ticks
}

/// ns on the host's performance counter, the clock the display's times are
/// given on too (`present_timing`).
pub fn clock_ns() -> u64 {
    #[cfg(windows)]
    {
        let mut t = 0i64;
        // SAFETY: writes one integer; never fails since Windows XP.
        unsafe {
            windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut t);
        }
        ticks_ns(t.max(0) as u64)
    }
    #[cfg(not(windows))]
    now_ns()
}

/// Waits until [`clock_ns`] reaches `due`: a sleep that ends a millisecond
/// early, then the clock itself. Returns the ns waited (0: it had passed).
pub fn wait_clock(due: u64) -> u64 {
    const SPIN: u64 = 1_000_000;
    let t0 = clock_ns();
    if let Some(sleep) = due.saturating_sub(t0).checked_sub(SPIN)
        && sleep > 0
    {
        std::thread::sleep(std::time::Duration::from_nanos(sleep));
    }
    let mut now = clock_ns();
    while now < due {
        std::hint::spin_loop();
        now = clock_ns();
    }
    if due > t0 { now - t0 } else { 0 }
}

/// A flip has passed on the card (its retire ran; at most a watcher turn
/// late).
pub fn flip_done() {
    let t = now_ns();
    let mut g = FLIPS_DONE.lock().unwrap_or_else(|e| e.into_inner());
    // Nobody taking them: keep the last few only.
    if g.len() >= 4096 {
        g.drain(..2048);
    }
    g.push(t);
}

/// The presents that left the driver not yet taken (ns on [`now_ns`]'s
/// clock): what the screen was handed, for the shown frames' cadence.
static SHOWN: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());

/// A present returned from `vkQueuePresentKHR` (with the flip times on).
pub fn shown() {
    if !flip_times() {
        return;
    }
    let t = now_ns();
    let mut g = SHOWN.lock().unwrap_or_else(|e| e.into_inner());
    if g.len() >= 4096 {
        g.drain(..2048);
    }
    g.push(t);
}

/// Moves the presents noted by [`shown`] since the last call into `out`.
pub fn take_shown(out: &mut Vec<u64>) {
    let mut g = SHOWN.lock().unwrap_or_else(|e| e.into_inner());
    out.append(&mut g);
}

/// Moves the flip completions noted since the last call into `out`.
pub fn take_flip_times(out: &mut Vec<u64>) {
    let mut g = FLIPS_DONE.lock().unwrap_or_else(|e| e.into_inner());
    out.append(&mut g);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_pace_waits_until_the_clock_says_so() {
        let due = clock_ns() + 6_000_000;
        let waited = wait_clock(due);
        assert!(clock_ns() >= due && waited >= 5_000_000, "{waited}");
        // Passed already: nothing.
        assert_eq!(wait_clock(due), 0);
    }

    #[test]
    fn vk_cpu_pace_totals_only_count_up() {
        let before = snapshot();
        add(P::PipeEvicted, 3);
        add(P::PipeEvicted, 2);
        add_since(P::FlipNs, std::time::Instant::now());
        let after = snapshot();
        assert!(after[P::PipeEvicted as usize] >= before[P::PipeEvicted as usize] + 5);
        assert!(after.iter().zip(&before).all(|(a, b)| a >= b));
        assert!(total(P::PipeEvicted) >= 5);
    }
}
