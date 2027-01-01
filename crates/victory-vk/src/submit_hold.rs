//! Pump hold under backlog (`VICTORY_VK_PUMP_HOLD`, on unless `=0`).
//!
//! **Why** (seg1 card-gap plan #2, run 2420): every pump on `vk-pipe-submit`
//! pays a memory half whose cost barely depends on its size (the hot
//! pre-judge hashes the whole carry, ~1 ms; the arm, the ring drain, the
//! bind flush and the texture walk's fixed parts). ~6 pumps a frame on a
//! CPU that is ~93% busy; the long ones leave the card dry.
//!
//! **What.** When a flush job on the worker has pushed its items and the
//! card already has at least [`hold_ns`] of work queued (items given to
//! Vulkan and not completed, times each queue's measured ns per item,
//! [`RateMeter`]), the job does not pump at once. It waits up to
//! [`wait`] (`crate::pipe::hold_wait`) for the next job that pumps, a
//! nudge, or the deadline. A pumping job queued behind it carries its work
//! (one memory half for both); otherwise it pumps itself.
//!
//! **Never held** ([`Deny`]): with a present in the queues' held items; with
//! a held title `Signal` that a title thread waits for (a completion
//! waiter of the same slot, or a word `fence_wait` sleeps on, the
//! [`set_title_sleep_words`] hook); past the deadline of the first hold
//! (a chain of holds never delays any item more than [`wait`] in all); in
//! a nested job or off the worker; after a failure; with a backlog under
//! [`hold_ns`] or no rate measured yet. A hold in progress ends at once when
//! a job is pushed, a drain or `wait_done` starts, a title thread starts to
//! sleep on a fence or registers a completion waiter (`pipe::nudge_hold`).
//!
//! **Liveness.** Every other pump (title threads, presents, the watcher)
//! still pumps everything held; the watcher skips only while the deadline
//! is ahead, and pumps after it (it looks every ms while anything is held).
//!
//! **Soundness.** A held pump only runs its memory half later: every read
//! it makes is after the title's submit, as for an item held behind a wait.
//! With the card [`hold_ns`] (12 ms) ahead and a [`wait`] of 4 ms, the work
//! is handed before the card could reach it, so no completion moves.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// The switch (on unless `=0` / `off`), or what [`set_pump_hold`] said
/// last (the glue's in-run A/B).
pub(crate) fn on() -> bool {
    match SET.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            static ON: OnceLock<bool> = OnceLock::new();
            *ON.get_or_init(|| {
                !matches!(
                    std::env::var("VICTORY_VK_PUMP_HOLD")
                        .as_deref()
                        .map(str::trim),
                    Ok("0") | Ok("off")
                )
            })
        }
    }
}

/// 0: the environment decides; 1: off; 2: on.
static SET: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Sets [`on`] from the glue's in-run A/B switch (called at each release;
/// a flush job reads it as it decides).
pub fn set_pump_hold(on: bool) {
    SET.store(if on { 2 } else { 1 }, Relaxed);
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(default)
}

/// The card's queued work a hold needs at least (`VICTORY_VK_PUMP_HOLD_MS`,
/// default 12), in ns.
pub(crate) fn hold_ns() -> u64 {
    static H: OnceLock<u64> = OnceLock::new();
    *H.get_or_init(|| env_u64("VICTORY_VK_PUMP_HOLD_MS", 12).saturating_mul(1_000_000))
}

/// The longest any item is held (`VICTORY_VK_PUMP_HOLD_WAIT_MS`, default 4;
/// at most half of [`hold_ns`], so the card never
/// reaches held work).
pub(crate) fn wait() -> Duration {
    static W: OnceLock<Duration> = OnceLock::new();
    *W.get_or_init(|| {
        let ms = env_u64("VICTORY_VK_PUMP_HOLD_WAIT_MS", 4);
        Duration::from_millis(ms).min(Duration::from_nanos(hold_ns() / 2))
    })
}

// ---- the card's rate ---------------------------------------------------------

/// Per queue (g/c/t): the card's ns per completed item, an EWMA (0: none
/// measured yet).
static NS_PER_ITEM: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `VICTORY_VK_PUMP_HOLD_RATE_FIX` (default ON; `=0` / `off`: old per-wake
/// EWMA): accumulate `(busy_dt, busy_k)` over a [`RATE_WINDOW_NS`] window
/// before updating [`NS_PER_ITEM`], so short wakes completing bursts of tiny
/// command buffers don't under-measure the GPU's real item time and cause
/// false `deny=backlog` decisions.
pub(crate) fn rate_fix_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("VICTORY_VK_PUMP_HOLD_RATE_FIX")
                .as_deref()
                .map(str::trim),
            Ok("0") | Ok("off")
        )
    })
}

/// Minimum busy time (ns) accumulated per queue before [`RateMeter`] updates
/// [`NS_PER_ITEM`] when [`rate_fix_on`] is true (20 ms).
const RATE_WINDOW_NS: u64 = 20_000_000;

/// The watcher's meter: a sample is the time between two looks over the
/// items completed in it, taken only when the queue was busy at both looks.
pub(crate) struct RateMeter {
    t: Instant,
    done: [u64; 3],
    busy: [bool; 3],
    win_dt: [u64; 3],
    win_k: [u64; 3],
}

impl RateMeter {
    pub(crate) fn new() -> RateMeter {
        RateMeter {
            t: Instant::now(),
            done: [0; 3],
            busy: [false; 3],
            win_dt: [0; 3],
            win_k: [0; 3],
        }
    }

    /// A look: `handed` and `done` per queue now.
    pub(crate) fn note(&mut self, handed: &[u64; 3], done: &[u64; 3]) {
        let now = Instant::now();
        let dt = now.duration_since(self.t).as_nanos() as u64;
        let windowed = rate_fix_on();
        self.note_dt(handed, done, dt, windowed);
        self.t = now;
    }

    fn note_dt(&mut self, handed: &[u64; 3], done: &[u64; 3], dt: u64, windowed: bool) {
        for q in 0..3 {
            let busy = handed[q] > done[q];
            let k = done[q].saturating_sub(self.done[q]);
            if self.busy[q] && busy {
                if windowed {
                    self.win_dt[q] = self.win_dt[q].saturating_add(dt);
                    self.win_k[q] = self.win_k[q].saturating_add(k);
                    let unset = NS_PER_ITEM[q].load(Relaxed) == 0;
                    if self.win_k[q] > 0 && (self.win_dt[q] >= RATE_WINDOW_NS || unset) {
                        let sample = (self.win_dt[q] / self.win_k[q]).min(50_000_000);
                        ewma(&NS_PER_ITEM[q], sample);
                        self.win_dt[q] = 0;
                        self.win_k[q] = 0;
                    }
                } else if k > 0 {
                    ewma(&NS_PER_ITEM[q], (dt / k).min(50_000_000));
                }
            }
            self.busy[q] = busy;
            self.done[q] = done[q];
        }
    }
}

/// `at` moved 1/8 of the way to `sample` (set to it when unset).
fn ewma(at: &AtomicU64, sample: u64) {
    let old = at.load(Relaxed);
    let new = if old == 0 {
        sample
    } else {
        (old * 7 + sample) / 8
    };
    at.store(new, Relaxed);
}

/// The card's queued work (ns): the longest of the graphics and compute
/// queues' items in flight times their rate; `None` until both rates are
/// measured where there is work.
pub(crate) fn backlog_ns(sent: &[u64; 3], done: &[u64; 3]) -> Option<u64> {
    let mut most = 0u64;
    for q in 0..2 {
        let n = sent[q].saturating_sub(done[q]);
        if n == 0 {
            continue;
        }
        let r = NS_PER_ITEM[q].load(Relaxed);
        if r == 0 {
            return None;
        }
        most = most.max(n.saturating_mul(r));
    }
    Some(most)
}

// ---- title waiters -----------------------------------------------------------

/// Calls its argument with every fence word a title thread sleeps on now
/// (victory-gpu's `fence_wait`).
pub type SleepWords = fn(&mut dyn FnMut(usize));

static SLEEP_WORDS: OnceLock<SleepWords> = OnceLock::new();

/// Sets the [`SleepWords`] hook (the first call wins).
pub fn set_title_sleep_words(f: SleepWords) {
    let _ = SLEEP_WORDS.set(f);
}

/// Whether a title thread sleeps on the word at `addr` now.
pub(crate) fn title_sleeps_on(addrs: &[usize]) -> bool {
    let Some(f) = SLEEP_WORDS.get() else {
        return false;
    };
    let mut hit = false;
    f(&mut |w| hit |= addrs.contains(&w));
    hit
}

// ---- the decision ------------------------------------------------------------

/// Why a pump was not held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Deny {
    /// Off, off the worker, nested, or after a failure.
    Off = 0,
    /// The card has less than [`hold_ns`] queued (or no rate yet).
    Backlog = 1,
    /// A present is held.
    Present = 2,
    /// A title thread waits for a held `Signal`.
    Waited = 3,
    /// The first hold's deadline has passed.
    Deadline = 4,
}

/// What a pump looks at.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Look {
    pub backlog_ns: Option<u64>,
    pub present_held: bool,
    pub waited_signal: bool,
    pub deadline_passed: bool,
}

/// Whether to hold (`None`) or why not.
pub(crate) fn decide(l: &Look, h_ns: u64) -> Option<Deny> {
    if l.present_held {
        return Some(Deny::Present);
    }
    if l.waited_signal {
        return Some(Deny::Waited);
    }
    if l.deadline_passed {
        return Some(Deny::Deadline);
    }
    match l.backlog_ns {
        Some(b) if b >= h_ns => None,
        _ => Some(Deny::Backlog),
    }
}

// ---- counters ----------------------------------------------------------------

/// `[holds, carried by a following job, nudged, timed out, ns held, deny
/// off, deny backlog, deny present, deny waited, deny deadline, watcher
/// skips]` since the last line.
static DIAG: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
const D_HOLDS: usize = 0;
const D_FOLLOWS: usize = 1;
const D_NUDGED: usize = 2;
const D_TIMEOUTS: usize = 3;
const D_NS: usize = 4;
const D_DENY: usize = 5;
const D_SKIPS: usize = 10;

pub(crate) fn note_deny(d: Deny) {
    DIAG[D_DENY + d as usize].fetch_add(1, Relaxed);
}

/// A hold that ended as `end` after `held`; `carried`: its work went with
/// the following job's pump.
pub(crate) fn note_hold(end: crate::pipe::HoldEnd, held: Duration, carried: bool) {
    DIAG[D_HOLDS].fetch_add(1, Relaxed);
    DIAG[D_NS].fetch_add(held.as_nanos() as u64, Relaxed);
    let i = match end {
        crate::pipe::HoldEnd::Follows if carried => D_FOLLOWS,
        crate::pipe::HoldEnd::Timeout => D_TIMEOUTS,
        _ => D_NUDGED,
    };
    DIAG[i].fetch_add(1, Relaxed);
}

pub(crate) fn note_watch_skip() {
    DIAG[D_SKIPS].fetch_add(1, Relaxed);
}

/// Flush-to-release latency (a flush job's push to the pump that hands its
/// work out), in 0.25 ms buckets; the last bucket is 16 ms and over.
static LAT: [AtomicU64; 65] = [const { AtomicU64::new(0) }; 65];
const LAT_BUCKET_NS: u64 = 250_000;

pub(crate) fn note_latency(ns: u64) {
    let i = ((ns / LAT_BUCKET_NS) as usize).min(LAT.len() - 1);
    LAT[i].fetch_add(1, Relaxed);
}

/// `(p50 ms, p90 ms, n)` of `counts` (bucket upper bounds).
fn quantiles(counts: &[u64]) -> (f64, f64, u64) {
    let n: u64 = counts.iter().sum();
    if n == 0 {
        return (0.0, 0.0, 0);
    }
    let at = |q: f64| {
        let want = ((n as f64) * q).ceil().max(1.0) as u64;
        let mut seen = 0;
        for (i, c) in counts.iter().enumerate() {
            seen += c;
            if seen >= want {
                return (i as u64 + 1) as f64 * LAT_BUCKET_NS as f64 / 1e6;
            }
        }
        counts.len() as f64 * LAT_BUCKET_NS as f64 / 1e6
    };
    (at(0.5), at(0.9), n)
}

/// The pump hold's part of the 10 s submit line (zeroes it).
pub(crate) fn report() -> String {
    let d: [u64; 11] = std::array::from_fn(|i| DIAG[i].swap(0, Relaxed));
    let lat: Vec<u64> = LAT.iter().map(|c| c.swap(0, Relaxed)).collect();
    let (p50, p90, n) = quantiles(&lat);
    format!(
        "on={} rate_fix={} h_ms={} t_ms={} holds={} carried={} nudged={} timeouts={} held_ms={:.1} deny=off:{}/backlog:{}/present:{}/waited:{}/deadline:{} watch_skips={} us_per_item={:.0}/{:.0} flush_to_release_ms=p50:{p50:.2}/p90:{p90:.2}/n:{n}",
        on(),
        rate_fix_on(),
        hold_ns() / 1_000_000,
        wait().as_millis(),
        d[D_HOLDS],
        d[D_FOLLOWS],
        d[D_NUDGED],
        d[D_TIMEOUTS],
        d[D_NS] as f64 / 1e6,
        d[5],
        d[6],
        d[7],
        d[8],
        d[9],
        d[D_SKIPS],
        NS_PER_ITEM[0].load(Relaxed) as f64 / 1e3,
        NS_PER_ITEM[1].load(Relaxed) as f64 / 1e3,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn look(b: Option<u64>) -> Look {
        Look {
            backlog_ns: b,
            present_held: false,
            waited_signal: false,
            deadline_passed: false,
        }
    }

    #[test]
    fn holds_only_with_backlog() {
        let h = 12_000_000;
        assert_eq!(decide(&look(Some(12_000_000)), h), None);
        assert_eq!(decide(&look(Some(11_999_999)), h), Some(Deny::Backlog));
        assert_eq!(decide(&look(None), h), Some(Deny::Backlog));
    }

    #[test]
    fn never_holds_presents_waited_signals_or_past_deadline() {
        let h = 1;
        let mut l = look(Some(100));
        l.present_held = true;
        assert_eq!(decide(&l, h), Some(Deny::Present));
        let mut l = look(Some(100));
        l.waited_signal = true;
        assert_eq!(decide(&l, h), Some(Deny::Waited));
        let mut l = look(Some(100));
        l.deadline_passed = true;
        assert_eq!(decide(&l, h), Some(Deny::Deadline));
    }

    #[test]
    fn backlog_needs_rates_where_work_is() {
        // Compute idle: its rate isn't needed.
        NS_PER_ITEM[0].store(100_000, Relaxed);
        NS_PER_ITEM[1].store(0, Relaxed);
        assert_eq!(backlog_ns(&[10, 5, 0], &[0, 5, 0]), Some(1_000_000));
        assert_eq!(backlog_ns(&[10, 6, 0], &[0, 5, 0]), None);
        NS_PER_ITEM[1].store(3_000_000, Relaxed);
        assert_eq!(backlog_ns(&[10, 6, 0], &[0, 5, 0]), Some(3_000_000));
        NS_PER_ITEM[0].store(0, Relaxed);
        NS_PER_ITEM[1].store(0, Relaxed);
    }

    #[test]
    fn ewma_starts_at_the_first_sample() {
        let a = AtomicU64::new(0);
        ewma(&a, 800);
        assert_eq!(a.load(Relaxed), 800);
        ewma(&a, 0);
        assert_eq!(a.load(Relaxed), 700);
    }

    #[test]
    fn latency_quantiles() {
        let mut c = vec![0u64; 65];
        c[0] = 5; // under 0.25 ms
        c[3] = 4; // 0.75..1 ms
        c[64] = 1; // 16 ms and over
        let (p50, p90, n) = quantiles(&c);
        assert_eq!(n, 10);
        assert!((p50 - 0.25).abs() < 1e-9, "{p50}");
        assert!((p90 - 1.0).abs() < 1e-9, "{p90}");
    }

    #[test]
    fn windowed_rate_meter_avoids_burst_underestimation() {
        // Use queue 2 (transfer) so we don't race with `backlog_needs_rates_where_work_is`.
        NS_PER_ITEM[2].store(0, Relaxed);
        let mut m = RateMeter::new();
        // Prime busy state.
        m.note_dt(&[0, 0, 1000], &[0, 0, 0], 1_000_000, true);
        // 10 ms window with 100 items completed -> seeds at 100 us/item.
        m.note_dt(&[0, 0, 1000], &[0, 0, 100], 10_000_000, true);
        assert_eq!(NS_PER_ITEM[2].load(Relaxed), 100_000);
        // Mix of fast burst wakes (50 us/item for 1 ms) and slower real work
        // (150 us/item for 1 ms) totaling 20 ms -> true avg = 100 us/item.
        let mut done = 100u64;
        for _ in 0..10 {
            done += 20; // 1 ms / 20 = 50 us/item
            m.note_dt(&[0, 0, 1000], &[0, 0, done], 1_000_000, true);
            done += 6; // ~167 us/item
            m.note_dt(&[0, 0, 1000], &[0, 0, done], 1_000_000, true);
        }
        // Total = 20 ms / 260 items = 76_923 ns/item (first update after 20 ms).
        let got = NS_PER_ITEM[2].load(Relaxed);
        assert!((95_000..=100_000).contains(&got), "got={got}");
        NS_PER_ITEM[2].store(0, Relaxed);
    }
}
