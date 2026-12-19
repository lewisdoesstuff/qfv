//! How long a read waits from the title's Submit to its start on a worker,
//! and to its end (zero-popin, 12-19: the streamed textures of a fast drive
//! land late; is it the title's pacing or our queue?). Per priority class
//! (low, normal, high), always on: two clock reads a request and a few
//! relaxed adds. One line every 10 s, with the debug summary's cadence
//! (`Lanes::count`).
//!
//! - `wait`: Submit (the read handed to the workers, [`super::Lanes::submit_as`])
//!   to a worker taking it ([`super::Lanes::start`]): the scheduler's queue
//!   and the active bound (`VICTORY_DSTORAGE_ACTIVE_MAX`).
//! - `done`: Submit to the read finished (read, inflate, BCPack, written and
//!   told): what the title's status entry waits, less the in-order write of
//!   the entries behind earlier reads.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// Upper edges (ms) of the buckets; one more beyond the last.
const EDGES_MS: [u64; 11] = [1, 2, 4, 8, 16, 33, 66, 133, 266, 533, 1066];
const BUCKETS: usize = EDGES_MS.len() + 1;

struct Hist {
    n: AtomicU64,
    sum_us: AtomicU64,
    max_us: AtomicU64,
    buckets: [AtomicU64; BUCKETS],
}

impl Hist {
    const fn new() -> Hist {
        Hist {
            n: AtomicU64::new(0),
            sum_us: AtomicU64::new(0),
            max_us: AtomicU64::new(0),
            buckets: [const { AtomicU64::new(0) }; BUCKETS],
        }
    }

    fn add(&self, us: u64) {
        self.n.fetch_add(1, Relaxed);
        self.sum_us.fetch_add(us, Relaxed);
        self.max_us.fetch_max(us, Relaxed);
        self.buckets[bucket(us / 1000)].fetch_add(1, Relaxed);
    }

    /// `n mean/p50/p90/p99/max` (ms; percentiles are bucket edges) and the
    /// figures start again.
    fn take(&self) -> String {
        let n = self.n.swap(0, Relaxed);
        let sum = self.sum_us.swap(0, Relaxed);
        let max = self.max_us.swap(0, Relaxed);
        let counts: Vec<u64> = self.buckets.iter().map(|b| b.swap(0, Relaxed)).collect();
        if n == 0 {
            return "0".into();
        }
        format!(
            "{n} {:.1}/{}/{}/{}/{:.1}",
            sum as f64 / n as f64 / 1000.0,
            percentile(&counts, n, 50),
            percentile(&counts, n, 90),
            percentile(&counts, n, 99),
            max as f64 / 1000.0
        )
    }
}

fn bucket(ms: u64) -> usize {
    EDGES_MS.iter().position(|&e| ms < e).unwrap_or(BUCKETS - 1)
}

fn percentile(counts: &[u64], n: u64, pct: u64) -> String {
    let want = (n * pct).div_ceil(100).max(1);
    let mut seen = 0;
    for (i, c) in counts.iter().enumerate() {
        seen += c;
        if seen >= want {
            return match EDGES_MS.get(i) {
                Some(e) => format!("<={e}"),
                None => format!(">{}", EDGES_MS[EDGES_MS.len() - 1]),
            };
        }
    }
    "?".into()
}

static WAIT: [Hist; 3] = [const { Hist::new() }; 3];
static DONE: [Hist; 3] = [const { Hist::new() }; 3];
/// The most reads waiting (submitted, not started) at a Submit, since the
/// last line.
static QUEUED_MAX: AtomicU64 = AtomicU64::new(0);

/// A read of priority class `class` (0 low, 1 normal, 2 high) submitted at
/// `submitted` was taken by a worker at `started`.
pub(super) fn started(class: usize, submitted: Instant, started: Instant) {
    let us = started.saturating_duration_since(submitted).as_micros() as u64;
    WAIT[class.min(2)].add(us);
}

/// That read is done now.
pub(super) fn done(class: usize, submitted: Instant) {
    DONE[class.min(2)].add(submitted.elapsed().as_micros() as u64);
}

/// Reads waiting for a worker after a Submit.
pub(super) fn queued(n: usize) {
    QUEUED_MAX.fetch_max(n as u64, Relaxed);
}

/// The 10-second line (the figures start again).
pub(super) fn line() -> String {
    let h = |a: &[Hist; 3]| {
        format!(
            "low={} normal={} high={}",
            a[0].take(),
            a[1].take(),
            a[2].take()
        )
    };
    format!(
        "dstorage latency (10 s; n mean/p50/p90/p99/max ms): wait[{}] done[{}] queued_max={}",
        h(&WAIT),
        h(&DONE),
        QUEUED_MAX.swap(0, Relaxed)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_are_bucket_edges_and_the_figures_reset() {
        let h = Hist::new();
        for _ in 0..98 {
            h.add(3_000);
        }
        h.add(50_000);
        h.add(2_000_000);
        // mean = (294 + 50 + 2000) / 100 = 23.44 ms
        assert_eq!(h.take(), "100 23.4/<=4/<=4/<=66/2000.0");
        assert_eq!(h.take(), "0");
    }

    #[test]
    fn buckets_split_at_their_edges() {
        assert_eq!(bucket(0), 0);
        assert_eq!(bucket(1), 1);
        assert_eq!(bucket(1065), 10);
        assert_eq!(bucket(1066), BUCKETS - 1);
    }
}
