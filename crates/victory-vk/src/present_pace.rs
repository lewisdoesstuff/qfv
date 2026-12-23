//! When a finished flip goes to the display.
//!
//! The card finishes frames unevenly: 21 ms, 27, 23 for the same scene. Shown
//! as they come, a variable-refresh display changes its refresh rate on every
//! frame, across 48 Hz back and forth where it starts to show each frame
//! twice. A cap on the title's thread does not help: it evens out when frames
//! start, not when the card is done with them.
//!
//! So the `vk-present` thread holds each finished flip for its turn
//! ([`Pacer`]): the flip before it plus the interval frames come at, or the
//! cap's (`VICTORY_FPS_LIMIT`). Flips are shown a little after they are
//! ready, the *goal* below, so that one that is a few ms late still makes its
//! turn. The goal follows how late frames come, and one flip is never held
//! longer than [`HOLD_MOST`]. The interval is the frames' own, so nothing is
//! lost of the frame rate; the title runs one flip ahead meanwhile
//! (`Swapchain::present_ahead`), so a held flip does not hold the card's
//! next work.
//!
//! Only with a present queue of its own (`queues::Queues::present`): on the
//! frames' queue a held present comes behind the next frame's work, already
//! submitted, and one in ten is shown a frame late (`present_probe`).
//!
//! On for `FIFO` and `MAILBOX`, and for every mode with a cap. `IMMEDIATE`
//! without one is shown as it comes (benchmarks). `VICTORY_VK_PRESENT_PACE=0`
//! turns it off. Frame generation has its own spacing ([`crate::fg`]).

use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

const MS: f64 = 1e6;

/// How much of the last interval goes into the smoothed one.
const PERIOD_GAIN: f64 = 1.0 / 8.0;
/// How much of the hold's distance from the goal the next interval makes up,
/// and the most of an interval it may change by. The hold carries each
/// frame's own unevenness, so this share of it comes through; at a cap, whose
/// frames keep to its grid, next to none has to.
const SLACK_GAIN: f64 = 0.1;
const SLACK_GAIN_CAP: f64 = 0.03;
const SLACK_MOST: f64 = 0.05;
/// The share of flips that may miss their turn, and how far the goal rises
/// with one that does (it falls by that share of it with one that does not).
const MISSES: f64 = 0.05;
const GOAL_STEP: f64 = MS;
/// The goal: at the start, and its bounds (also a quarter of the interval).
///
/// Of a drive's ready times (run 2583, 45 fps, FIFO; replayed): the step from
/// one interval to the next 1.78 -> 0.47 ms (p50), 7.9 -> 4.6 (p90), for 3.6 ms
/// held. A goal of 5 and a hold of 8 give 0.40 and 4.1 for 4.9 ms held.
const GOAL_START: f64 = 2.0 * MS;
const GOAL_LEAST: f64 = 0.3 * MS;
const GOAL_MOST: f64 = 3.0 * MS;
/// The longest a flip is held.
pub const HOLD_MOST: u64 = 6_000_000;
/// Frames this far apart are a stop (loading, a menu), not a pace.
const STOP: f64 = 250.0 * MS;

/// The schedule of the flips. Times are ns on one clock.
#[derive(Debug)]
pub struct Pacer {
    /// When the last flip was due and when it was ready (0: none yet).
    due: f64,
    ready: f64,
    /// The interval frames come at.
    period: f64,
    /// How long a usual flip is held.
    goal: f64,
}

impl Default for Pacer {
    fn default() -> Self {
        Self::new()
    }
}

impl Pacer {
    pub const fn new() -> Pacer {
        Pacer {
            due: 0.0,
            ready: 0.0,
            period: 0.0,
            goal: GOAL_START,
        }
    }

    /// A flip is ready at `ready`: when it is due (never sooner than that,
    /// never more than [`HOLD_MOST`] later). `cap`: the least interval asked
    /// for.
    pub fn due(&mut self, ready: u64, cap: Option<u64>) -> u64 {
        let now = ready as f64;
        let dt = now - self.ready;
        if self.due == 0.0 || !(0.0..STOP).contains(&dt) {
            (self.due, self.ready) = (now, now);
            return ready;
        }
        if self.period == 0.0 {
            self.period = dt;
        }
        // A long frame moves the pace a little, never by its whole length.
        let seen = dt.clamp(0.5 * self.period, 1.5 * self.period);
        self.period += (seen - self.period) * PERIOD_GAIN;
        // At the cap frames come at the cap's own pace: exactly that. Slower
        // than it, the cap says nothing.
        let (step, gain) = match cap {
            Some(c) if self.period < 1.04 * c as f64 => (c as f64, SLACK_GAIN_CAP),
            _ => (self.period, SLACK_GAIN),
        };
        let held = self.due - self.ready;
        let most = SLACK_MOST * step;
        let turn = self.due + step + (gain * (self.goal - held)).clamp(-most, most);
        let due = if now > turn {
            // Missed. A hitch says nothing of how late frames usually come.
            if now - turn < 0.5 * step {
                self.goal += GOAL_STEP * (1.0 - MISSES);
            }
            now
        } else {
            self.goal -= GOAL_STEP * MISSES;
            turn.min(now + HOLD_MOST as f64)
        };
        self.goal = self
            .goal
            .clamp(GOAL_LEAST, GOAL_MOST.min(0.25 * step).max(GOAL_LEAST));
        (self.due, self.ready) = (due, now);
        due as u64
    }

    /// The next flip starts the schedule again.
    pub fn restart(&mut self) {
        (self.due, self.ready) = (0.0, 0.0);
    }
}

static PACER: Mutex<Pacer> = Mutex::new(Pacer::new());
/// The cap's interval, ns (0: none).
static CAP: AtomicU64 = AtomicU64::new(0);
/// 0 off, 1 on, 2 not said (the environment's).
static ON: AtomicU8 = AtomicU8::new(2);

/// Turns the pacer on or off (victory-gpu, every frame: the in-run A/B flips
/// it).
pub fn set_on(on: bool) {
    ON.store(u8::from(on), Relaxed);
}

fn on() -> bool {
    match ON.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ENV.get_or_init(|| !std::env::var("VICTORY_VK_PRESENT_PACE").is_ok_and(|v| v == "0"))
        }
    }
}

/// The frame-rate cap in force (`None`: none).
pub fn set_cap(fps: Option<f64>) {
    let ns = fps
        .filter(|f| f.is_finite() && *f > 0.0)
        .map_or(0, |f| (1e9 / f) as u64);
    CAP.store(ns, Relaxed);
}

fn cap() -> Option<u64> {
    Some(CAP.load(Relaxed)).filter(|&ns| ns != 0)
}

/// Whether a flip on a swapchain that waits for the display's refresh
/// (`synced`: `FIFO`, `MAILBOX`) or not is held for its turn.
pub(crate) fn wanted(synced: bool) -> bool {
    on() && (synced || cap().is_some())
}

/// Holds the calling (`vk-present`) thread until the flip that was ready at
/// `ready` is due. Returns the ns it slept.
pub(crate) fn hold(ready: u64) -> u64 {
    let due = PACER
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .due(ready, cap());
    crate::pace::wait_clock(due)
}

/// A flip that is not paced went by: the next paced one starts afresh.
pub(crate) fn unpaced() {
    PACER.lock().unwrap_or_else(|e| e.into_inner()).restart();
}

/// The schedule in a few words, for the cadence line.
pub(crate) fn describe() -> String {
    let p = PACER.lock().unwrap_or_else(|e| e.into_inner());
    if p.due == 0.0 {
        return "off".into();
    }
    format!(
        "interval={:.2}ms hold_goal={:.2}ms cap={:.2}ms",
        p.period / MS,
        p.goal / MS,
        cap().unwrap_or(0) as f64 / MS
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cadence::Stats;

    /// A small generator, the same every run: 0.0..1.0.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// Ready times (ns) of `n` frames of `mean` ms, `spread` ms either way.
    fn uneven(n: usize, mean: f64, spread: f64) -> Vec<u64> {
        let mut r = Rng(0x9e37_79b9_7f4a_7c15);
        let mut t = 1e9;
        (0..n)
            .map(|_| {
                t += (mean + (r.next() + r.next() - 1.0) * spread) * MS;
                t as u64
            })
            .collect()
    }

    fn through(p: &mut Pacer, ready: &[u64], cap: Option<u64>) -> Vec<u64> {
        ready.iter().map(|&r| p.due(r, cap)).collect()
    }

    fn of(times: &[u64]) -> Stats {
        let dts: Vec<f64> = times
            .windows(2)
            .skip(100)
            .map(|w| (w[1] as f64 - w[0] as f64) / MS)
            .collect();
        Stats::of(&dts)
    }

    #[test]
    fn vk_cpu_present_pace_evens_out_uneven_frames_at_the_same_rate() {
        let ready = uneven(4000, 24.0, 5.0);
        let sent = through(&mut Pacer::new(), &ready, None);
        let (was, is) = (of(&ready), of(&sent));
        assert!(
            is.step_mean < 0.4 * was.step_mean && is.step_p50 < 0.25 * was.step_p50,
            "{was}\n{is}"
        );
        assert!((is.mean - was.mean).abs() < 0.05, "{was}\n{is}");
        for (r, s) in ready.iter().zip(&sent) {
            assert!(s >= r && s - r <= HOLD_MOST, "held {} ns", s - r);
        }
    }

    /// The cap's frames start evenly and finish unevenly: shown exactly the
    /// cap apart.
    #[test]
    fn vk_cpu_present_pace_shows_a_cap_flat() {
        let cap = 25_000_000u64;
        let mut r = Rng(7);
        let ready: Vec<u64> = (0..2000u64)
            .map(|i| 1_000_000_000 + i * cap + (30.0 * MS + r.next() * 2.0 * MS) as u64)
            .collect();
        let sent = through(&mut Pacer::new(), &ready, Some(cap));
        let is = of(&sent);
        assert!((is.mean - 25.0).abs() < 0.01, "{is}");
        assert!(is.step_p90 < 0.06 && is.step_mean < 0.03, "{is}");
        assert!(of(&ready).step_mean > 0.6);
    }

    /// Frames slower than the cap: as without it.
    #[test]
    fn vk_cpu_present_pace_a_cap_out_of_reach_changes_nothing() {
        let ready = uneven(1000, 30.0, 4.0);
        let a = through(&mut Pacer::new(), &ready, None);
        let b = through(&mut Pacer::new(), &ready, Some(16_666_666));
        assert_eq!(a, b);
    }

    #[test]
    fn vk_cpu_present_pace_a_hitch_is_shown_at_once_and_not_paid_for() {
        let mut p = Pacer::new();
        let mut t = 1_000_000_000u64;
        for _ in 0..200 {
            t += 20_000_000;
            p.due(t, None);
        }
        // 80 ms: shown the moment it is ready; the pace after it is still
        // about 20 ms.
        t += 80_000_000;
        assert_eq!(p.due(t, None), t);
        t += 20_000_000;
        let next = p.due(t, None);
        assert!(next - t < 2_000_000, "held {} ns", next - t);
        // The two frames the card had queued behind it come at once: spread
        // out, but not held past the limit.
        t += 5_000_000;
        assert_eq!(p.due(t, None), t + HOLD_MOST);
        // A stop: a fresh start.
        t += 3_000_000_000;
        assert_eq!(p.due(t, None), t);
    }

    #[test]
    fn vk_cpu_present_pace_follows_a_change_of_speed() {
        let mut p = Pacer::new();
        let mut t = 1_000_000_000u64;
        let mut last = 0;
        for i in 0..400 {
            t += if i < 200 { 17_000_000 } else { 33_000_000 };
            last = p.due(t, None);
        }
        assert!(last - t <= 2_000_000, "held {} ns", last - t);
        assert!((p.period / MS - 33.0).abs() < 0.1);
        for _ in 0..200 {
            t += 17_000_000;
            last = p.due(t, None);
        }
        assert!(last - t <= 2_000_000, "held {} ns", last - t);
        assert!((p.period / MS - 17.0).abs() < 0.1);
    }
}
