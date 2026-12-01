//! `VICTORY_EI_RUNS` (toggled!, off; counters only): how long the runs of
//! the title's ExecuteIndirect calls are that one host ExecuteIndirect
//! could take (main 12-01, after reaudit/ei-signatures-2026-12-01.md: every
//! one of the ~6.8k a frame is a single record, max 1, passed to the PC as
//! it is). A run is consecutive calls in one list, with no draw, dispatch,
//! copy, resolve, clear or barrier between, that share the pipeline, the
//! render targets and depth, the descriptor tables bound and the topology
//! (`State::run_key`). Root constants and vertex buffers set between are
//! left to the command signature.
//!
//! Counted on the thread that records a list, by the commands it records
//! there. Nothing changes what is recorded.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether runs are counted.
pub(crate) fn on() -> bool {
    crate::toggled!("VICTORY_EI_RUNS")
}

thread_local! {
    /// Commands recorded on this thread.
    static SEQ: Cell<u64> = const { Cell::new(0) };
    /// The open run: list, key, length, `SEQ` after its last call.
    static OPEN: Cell<(usize, u64, u64, u64)> = const { Cell::new((0, 0, 0, 0)) };
}

/// Since the last line: calls run, not run; runs by length (1, 2-3, 4-7,
/// 8-15, 16-63, 64+); the calls in them.
static STATS: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];

fn bucket(len: u64) -> usize {
    match len {
        0..=1 => 0,
        2..=3 => 1,
        4..=7 => 2,
        8..=15 => 3,
        16..=63 => 4,
        _ => 5,
    }
}

fn close(len: u64) {
    if len > 0 {
        let b = bucket(len);
        STATS[2 + b].fetch_add(1, Relaxed);
        STATS[8 + b].fetch_add(len, Relaxed);
    }
}

/// A command recorded on this thread (each ExecuteIndirect is one too).
pub(crate) fn other() {
    if !on() {
        return;
    }
    SEQ.set(SEQ.get() + 1);
}

/// An ExecuteIndirect in `list` just recorded: its run key, `None` when it
/// did not run.
pub(crate) fn indirect(list: usize, key: Option<u64>) {
    if !on() {
        return;
    }
    let seq = SEQ.get();
    let (l, k, len, at) = OPEN.get();
    STATS[usize::from(key.is_none())].fetch_add(1, Relaxed);
    match key {
        // Only its own command since the run's last call.
        Some(key) if len > 0 && l == list && k == key && at + 1 == seq => {
            OPEN.set((list, key, len + 1, seq));
        }
        Some(key) => {
            close(len);
            OPEN.set((list, key, 1, seq));
        }
        None => {
            close(len);
            OPEN.set((list, 0, 0, seq));
        }
    }
}

/// The counts with the frame lines, per frame over `frames`.
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let s = STATS.each_ref().map(|s| s.swap(0, Relaxed) as f64);
    let calls: f64 = s[8..14].iter().sum();
    let long: f64 = s[10..14].iter().sum();
    let f = |x: f64| x / frames;
    tracing::info!(
        "ExecuteIndirect runs per frame (VICTORY_EI_RUNS): {:.0} calls run, {:.0} not; runs of 1: {:.0}, 2-3: {:.0} ({:.0} calls), 4-7: {:.0} ({:.0}), 8-15: {:.0} ({:.0}), 16-63: {:.0} ({:.0}), 64+: {:.0} ({:.0}); calls in runs of 4 or more {:.1}% (of {:.0} in closed runs)",
        f(s[0]),
        f(s[1]),
        f(s[2]),
        f(s[3]),
        f(s[9]),
        f(s[4]),
        f(s[10]),
        f(s[5]),
        f(s[11]),
        f(s[6]),
        f(s[12]),
        f(s[7]),
        f(s[13]),
        if calls > 0.0 {
            100.0 * long / calls
        } else {
            0.0
        },
        f(calls)
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_join_only_with_nothing_between() {
        // SAFETY: the test owns the process's environment for this name.
        unsafe { std::env::set_var("VICTORY_EI_RUNS", "1") };
        if !on() {
            return;
        }
        STATS.iter().for_each(|s| s.store(0, Relaxed));
        OPEN.set((0, 0, 0, SEQ.get()));
        // A run of 3 in list 1, a draw, a run of 1, another key: 2.
        for key in [7, 7, 7] {
            other();
            indirect(1, Some(key));
        }
        other();
        other();
        indirect(1, Some(7));
        for key in [8, 8] {
            other();
            indirect(1, Some(key));
        }
        // The same key in another list starts a run.
        other();
        indirect(2, Some(8));
        other();
        indirect(2, None);
        let s = STATS.each_ref().map(|s| s.load(Relaxed));
        assert_eq!(s[0], 7);
        assert_eq!(s[1], 1);
        // Runs: 3 (2-3), 1, 2 (2-3), 1.
        assert_eq!(s[2], 2);
        assert_eq!(s[3], 2);
        assert_eq!(s[9], 5);
    }
}
