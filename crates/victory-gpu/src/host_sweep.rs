//! `VICTORY_SWEEP_THREAD` (toggled!, on by default; =0 off, run 969): the once-a-second sweep
//! ([`super::sweep`]) on a thread of its own, `victory-sweep`, instead of on
//! the submitting thread before a submission with nothing in the air (cpath,
//! main 12-01; cpath/card-ours-sizing-2026-12-01.md §5).
//!
//! Run 961's trace: the sweep is 1.2 ms a frame of the submitting thread, all
//! of it while the card has nothing of ours (it waits for a moment with
//! nothing in the air), about 23 ms in one go once a second.
//!
//! What it lets go of is held by nothing else: no list not yet reset (a
//! list holds what it names until it is reset, after its flight has
//! landed), no slot, no pass. That is what makes it safe beside the
//! recording threads today, and it holds beside the submitting thread and
//! the flights in the air as well. One sweep runs at a time ([`ONE`]),
//! whichever thread runs it. The line with the frame lines times the sweeps
//! either way.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

/// Whether the sweep runs on its own thread.
pub(super) fn on() -> bool {
    crate::toggled!("VICTORY_SWEEP_THREAD", on)
}

/// One sweep at a time.
pub(super) static ONE: Mutex<()> = Mutex::new(());

/// Since the last line: sweeps on the submitting thread, their µs, the
/// longest; the same on `victory-sweep`.
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

thread_local! {
    static OURS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A sweep that began at `began` is done.
pub(super) fn swept(began: std::time::Instant) {
    let us = began.elapsed().as_micros() as u64;
    let i = if OURS.with(|o| o.get()) { 3 } else { 0 };
    STATS[i].fetch_add(1, Relaxed);
    STATS[i + 1].fetch_add(us, Relaxed);
    STATS[i + 2].fetch_max(us, Relaxed);
}

/// Starts `victory-sweep` once; whether it runs (if it could not be
/// started the sweep stays on the submitting thread).
pub(super) fn start() -> bool {
    static STARTED: AtomicBool = AtomicBool::new(false);
    static FAILED: AtomicBool = AtomicBool::new(false);
    if STARTED.swap(true, Relaxed) {
        return !FAILED.load(Relaxed);
    }
    let spawned = std::thread::Builder::new()
        .name("victory-sweep".into())
        .spawn(|| {
            OURS.with(|o| o.set(true));
            loop {
                // The sweep keeps to once a second by itself.
                std::thread::sleep(std::time::Duration::from_millis(250));
                if on() {
                    super::sweep();
                }
            }
        });
    if let Err(e) = spawned {
        tracing::warn!(%e, "no thread for the sweep (VICTORY_SWEEP_THREAD=1): it stays on the submitting thread");
        FAILED.store(true, Relaxed);
        return false;
    }
    true
}

/// The sweep's line with the frame lines (both ways, so an A/B shows the
/// hitch it takes off the submitting thread).
pub(super) fn line(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let s = STATS.each_ref().map(|s| s.swap(0, Relaxed));
    if s[0] + s[3] == 0 {
        return;
    }
    tracing::info!(
        "the sweep (VICTORY_SWEEP_THREAD={}) since the last line: {} on the submitting thread, {:.2} ms a frame, the longest {:.1} ms; {} on its own thread, {:.2} ms a frame, the longest {:.1} ms",
        u8::from(on()),
        s[0],
        s[1] as f64 / 1000.0 / frames,
        s[2] as f64 / 1000.0,
        s[3],
        s[4] as f64 / 1000.0 / frames,
        s[5] as f64 / 1000.0
    );
}
