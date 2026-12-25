//! How long a stream-in takes from the title's ask to the picture (12-16,
//! `city-drive` 4K: "high-resolution mips load in slowly").
//!
//! The 10-second line says where the time goes, per change that went through
//! the worker (a found image is shown at `hand_out`, with no latency):
//!
//! - `ask_to_complete`: [`super::hand_out`] / [`super::set_levels`] to the
//!   change complete (issued, every read landed): the title's own pacing and
//!   DirectStorage (reads, inflate, BCPack). Nothing of the worker's.
//! - `complete_to_shown`: complete to the image shown and its slots
//!   re-pointed: the worker's queue wait, its round (images, one card item,
//!   the card's epoch, the views' gate) and the finish.
//! - `ask_to_shown`: the two together (what the picture waits).
//!
//! - `ask_to_swapped`: the same ask to the title's own swap-in
//!   ([`super::front`]), which moves the view to the new levels: only then
//!   are they seen. It waits for every read the title issued up to then, and
//!   for the pass of its streaming thread and its render thread (12-25: 200
//!   to 900 ms where the others said 50).
//!
//! and the worker's rounds: how many, jobs a round (the round takes at most
//! 128; `capped` rounds hit that), and the most handles left waiting after a
//! round was taken. `VICTORY_VK_MIPS_LATENCY=0` turns the line off (two clock
//! reads and a few relaxed adds a change otherwise).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// `VICTORY_VK_MIPS_LATENCY` (on; `=0`: no figures kept, no line).
pub(super) fn on() -> bool {
    crate::toggled!("VICTORY_VK_MIPS_LATENCY", on)
}

/// Upper edges (ms) of the buckets; one more beyond the last.
const EDGES_MS: [u64; 9] = [4, 8, 16, 33, 66, 133, 266, 533, 1066];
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

    /// `n mean/p50/p90/max` (ms; the percentiles are bucket edges, "<=") and
    /// the figures start again.
    fn take(&self) -> String {
        let n = self.n.swap(0, Relaxed);
        let sum = self.sum_us.swap(0, Relaxed);
        let max = self.max_us.swap(0, Relaxed);
        let counts: Vec<u64> = self.buckets.iter().map(|b| b.swap(0, Relaxed)).collect();
        if n == 0 {
            return "0".into();
        }
        format!(
            "{n} {:.1}/{}/{}/{:.1}",
            sum as f64 / n as f64 / 1000.0,
            percentile(&counts, n, 50),
            percentile(&counts, n, 90),
            max as f64 / 1000.0
        )
    }
}

fn bucket(ms: u64) -> usize {
    EDGES_MS.iter().position(|&e| ms < e).unwrap_or(BUCKETS - 1)
}

/// The edge the `pct`th percentile falls under, as text (`<=33`, `>1066`).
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

static ASK_COMPLETE: Hist = Hist::new();
static COMPLETE_SHOWN: Hist = Hist::new();
static ASK_SHOWN: Hist = Hist::new();
static ASK_SWAPPED: Hist = Hist::new();

static ROUNDS: AtomicU64 = AtomicU64::new(0);
static JOBS: AtomicU64 = AtomicU64::new(0);
static JOBS_MAX: AtomicU64 = AtomicU64::new(0);
static CAPPED: AtomicU64 = AtomicU64::new(0);
static LEFT_MAX: AtomicU64 = AtomicU64::new(0);

/// A change shown: asked at `asked`, complete at `completed`, shown now.
pub(super) fn note(asked: Instant, completed: Instant) {
    if !on() {
        return;
    }
    let now = Instant::now();
    let us = |a: Instant, b: Instant| b.saturating_duration_since(a).as_micros() as u64;
    ASK_COMPLETE.add(us(asked, completed));
    COMPLETE_SHOWN.add(us(completed, now));
    ASK_SHOWN.add(us(asked, now));
}

/// The title swapped in levels it asked for at `asked`.
pub(super) fn swapped(asked: Instant) {
    ASK_SWAPPED.add(asked.elapsed().as_micros() as u64);
}

/// A round of `jobs` was taken (`cap`: the most a round takes) with `left`
/// handles still waiting for the next.
pub(super) fn round(jobs: usize, cap: usize, left: usize) {
    // A wake with nothing to take is not a round.
    if jobs == 0 || !on() {
        return;
    }
    ROUNDS.fetch_add(1, Relaxed);
    JOBS.fetch_add(jobs as u64, Relaxed);
    JOBS_MAX.fetch_max(jobs as u64, Relaxed);
    if jobs >= cap {
        CAPPED.fetch_add(1, Relaxed);
    }
    LEFT_MAX.fetch_max(left as u64, Relaxed);
}

/// The 10-second line (the figures start again).
pub(super) fn line() -> String {
    let rounds = ROUNDS.swap(0, Relaxed);
    let jobs = JOBS.swap(0, Relaxed);
    format!(
        "mips promotion latency (10 s; n mean/p50/p90/max ms): ask_to_complete={} complete_to_shown={} \
         ask_to_shown={} ask_to_swapped={} rounds={rounds} jobs_a_round={:.1} jobs_max={} capped={} left_max={} {} {}",
        ASK_COMPLETE.take(),
        COMPLETE_SHOWN.take(),
        ASK_SHOWN.take(),
        ASK_SWAPPED.take(),
        if rounds == 0 {
            0.0
        } else {
            jobs as f64 / rounds as f64
        },
        JOBS_MAX.swap(0, Relaxed),
        CAPPED.swap(0, Relaxed),
        LEFT_MAX.swap(0, Relaxed),
        super::fast::line(),
        super::prio::line()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_split_at_their_edges() {
        assert_eq!(bucket(0), 0);
        assert_eq!(bucket(3), 0);
        assert_eq!(bucket(4), 1);
        assert_eq!(bucket(32), 3);
        assert_eq!(bucket(33), 4);
        assert_eq!(bucket(1065), 8);
        assert_eq!(bucket(1066), BUCKETS - 1);
        assert_eq!(bucket(u64::MAX), BUCKETS - 1);
    }

    #[test]
    fn percentiles_are_the_edge_the_share_falls_under() {
        let h = Hist::new();
        // 90 changes at 10 ms, 9 at 40 ms, 1 at 2 s.
        for _ in 0..90 {
            h.add(10_000);
        }
        for _ in 0..9 {
            h.add(40_000);
        }
        h.add(2_000_000);
        let line = h.take();
        // mean = (900 + 360 + 2000) / 100 = 32.6 ms
        assert_eq!(line, "100 32.6/<=16/<=16/2000.0");
        // The figures start again.
        assert_eq!(h.take(), "0");
        let h2 = Hist::new();
        for _ in 0..10 {
            h2.add(5_000);
        }
        for _ in 0..10 {
            h2.add(2_000_000);
        }
        assert_eq!(h2.take(), "20 1002.5/<=8/>1066/2000.0");
    }

    /// `serial_`: H34's `take_round` tests count rounds into the same
    /// statics ([`super::super::figures`]).
    #[test]
    fn serial_a_round_at_the_cap_is_counted_and_the_line_resets() {
        let _figures = super::super::figures();
        round(10, 128, 0);
        round(128, 128, 40);
        round(30, 128, 5);
        let l = line();
        assert!(
            l.contains("rounds=3 jobs_a_round=56.0 jobs_max=128 capped=1 left_max=40"),
            "{l}"
        );
        let l = line();
        assert!(
            l.contains("rounds=0 jobs_a_round=0.0 jobs_max=0 capped=0 left_max=0"),
            "{l}"
        );
    }
}
