//! When a finished flip goes to the display, with a frame-rate cap on.
//!
//! The cap (`VICTORY_FPS_LIMIT`) makes the title's frames start evenly. The
//! card takes a different time over each, so they are not finished evenly,
//! and a variable-refresh display follows every one of them. So with a cap
//! the `vk-present` thread holds a finished flip for its turn ([`Pacer`]):
//! the flip before it plus the cap's interval. Flips are shown a little after
//! they are ready, the *goal* below, so that one a few ms late still makes
//! its turn. The goal follows how late frames come, and no flip is held longer
//! than [`hold_most`]. The title runs one flip ahead
//! meanwhile (`Swapchain::present_ahead`), so a held flip does not hold the
//! card's next work.
//!
//! **Only with a cap, and only while frames come near it** ([`Rate`]). Without
//! one, holding each flip for the average interval made the presents twice as
//! even (the step from one interval to the next 3.2 -> 1.8 ms) and the picture
//! no more so: 3.1 and 3.3 ms by the kernel's own flips, for 6 ms more from
//! flip to screen (run 2589, House, FIFO).
//!
//! **Only with a present queue of its own** (`queues::Queues::present`): on
//! the frames' queue a held present comes behind the next frame's work, already
//! submitted, and one in ten is shown a frame late (`present_probe`).
//!
//! `VICTORY_VK_PRESENT_PACE=0` turns it off. Frame generation has its own
//! spacing ([`crate::fg`]).

use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

const MS: f64 = 1e6;

/// How much of the hold's distance from the goal the next interval makes up,
/// and the most of an interval it may change by. The hold carries each
/// frame's own unevenness, so this share of it comes through.
const SLACK_GAIN: f64 = 0.03;
const SLACK_MOST: f64 = 0.05;
/// The share of flips that may miss their turn, and how far the goal rises
/// with one that does (it falls by that share of it with one that does not).
const MISSES: f64 = 0.05;
const GOAL_STEP: f64 = MS;
/// The goal: at the start, and its bounds (also a quarter of the interval).
const GOAL_START: f64 = 2.0 * MS;
const GOAL_LEAST: f64 = 0.3 * MS;
const GOAL_MOST: f64 = 3.0 * MS;
/// Frames this far apart are a stop (loading, a menu), not a pace.
const STOP: f64 = 250.0 * MS;

/// The longest a flip is held, at a cap's `interval`: 6 ms, or half of it.
///
/// The title's flips come anywhere in their slots (a drive at 30 fps: two in
/// five over 5% early), so a longer hold sends them more evenly. The screen
/// gains little by it: on a busy processor a present takes 1 to 10 ms from the
/// call to the display, and more now and then. With half the interval the drive's
/// mean step was 7.7 ms for 9.0 unheld by the kernel's own flips, for 15 ms more
/// from flip to screen (run 2615); with 6 ms, 8.5 for 9.4 and 5 ms (2598).
pub fn hold_most(interval: u64) -> u64 {
    (interval / 2).min(6_000_000)
}

/// The schedule of the flips. Times are ns on one clock.
#[derive(Debug)]
pub struct Pacer {
    /// When the last flip was due and when it was ready (0: none yet).
    due: f64,
    ready: f64,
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
            goal: GOAL_START,
        }
    }

    /// A flip is ready at `ready`: when it is due (never sooner than that,
    /// never more than [`hold_most`] later), `interval` after the last.
    pub fn due(&mut self, ready: u64, interval: u64) -> u64 {
        let (now, step) = (ready as f64, interval as f64);
        if self.due == 0.0 || !(0.0..STOP).contains(&(now - self.ready)) {
            (self.due, self.ready) = (now, now);
            return ready;
        }
        let held = self.due - self.ready;
        let most = SLACK_MOST * step;
        let turn = self.due + step + (SLACK_GAIN * (self.goal - held)).clamp(-most, most);
        let due = if now > turn {
            // Missed: at once, and the next turn counts from here. A hitch
            // says nothing of how late frames usually come.
            if now - turn < 0.5 * step {
                self.goal += GOAL_STEP * (1.0 - MISSES);
            }
            now
        } else {
            self.goal -= GOAL_STEP * MISSES;
            turn.min(now + hold_most(interval) as f64)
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

/// Whether frames come near enough an interval for its rules: well behind it
/// none has a turn to wait for, and they go as they would without it.
///
/// A flip's hold has loose bounds on purpose ([`FAR`], [`NEAR`]). Each change from held to not and back breaks the
/// schedule: with a bound of 4% a drive at the edge of its cap (run 2609, 29.3
/// of 30 fps) changed 140 times in 41 s, and the step from one interval to the
/// next was 17 ms there against 3.5 between held flips. With these bounds the
/// flips of three such runs change 0, 2 and 11 times in five laps. A flip that
/// is late is not held anyway.
#[derive(Debug)]
pub struct Rate {
    last: u64,
    /// The time from one frame to the next, in intervals, smoothed.
    slow: f64,
    near: bool,
    /// Let go when `slow` is over the first, and take up again under the other.
    far_at: f64,
    near_at: f64,
}

/// Let go when flips come this many intervals apart, and take up again.
const FAR: f64 = 1.25;
const NEAR: f64 = 1.15;

impl Rate {
    pub const fn new(far_at: f64, near_at: f64) -> Rate {
        Rate {
            last: 0,
            slow: 1.0,
            near: true,
            far_at,
            near_at,
        }
    }

    /// A frame at `at` (ns): whether they come near `interval`.
    pub fn reaches(&mut self, at: u64, interval: u64) -> bool {
        let dt = at.saturating_sub(self.last) as f64;
        self.last = at;
        if dt >= STOP {
            // The first one, or a stop: as if at the cap.
            (self.slow, self.near) = (1.0, true);
        } else {
            // One long frame counts for two at most.
            let one = (dt / interval as f64).min(2.0);
            self.slow += (one - self.slow) / 32.0;
        }
        self.near = self.slow < if self.near { self.far_at } else { self.near_at };
        self.near
    }
}

static PACER: Mutex<Pacer> = Mutex::new(Pacer::new());
static RATE: Mutex<Rate> = Mutex::new(Rate::new(FAR, NEAR));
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

/// Whether the title's flip called at `flip` (ns) is held for its turn.
pub(crate) fn wanted(flip: u64) -> bool {
    let Some(interval) = cap().filter(|_| on()) else {
        return false;
    };
    RATE.lock()
        .unwrap_or_else(|e| e.into_inner())
        .reaches(flip, interval)
}

/// Whether flips are being held: the last one on the present thread was.
pub(crate) fn holding() -> bool {
    PACER.lock().unwrap_or_else(|e| e.into_inner()).due != 0.0
}

/// Holds the calling (`vk-present`) thread until the flip that was ready at
/// `ready` is due. Returns the ns it slept.
pub(crate) fn hold(ready: u64) -> u64 {
    // The cap may have gone since the flip was called.
    let Some(interval) = cap() else {
        unpaced();
        return 0;
    };
    let due = PACER
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .due(ready, interval);
    crate::pace::wait_clock(due)
}

/// A flip that is not paced went by: the next paced one starts afresh.
pub(crate) fn unpaced() {
    PACER.lock().unwrap_or_else(|e| e.into_inner()).restart();
}

/// The schedule in a few words, for the cadence line.
pub(crate) fn describe() -> String {
    let p = PACER.lock().unwrap_or_else(|e| e.into_inner());
    match cap() {
        Some(c) => format!(
            "cap={:.2}ms holding={} hold_goal={:.2}ms",
            c as f64 / MS,
            p.due != 0.0,
            p.goal / MS
        ),
        None => "no cap".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cadence::Stats;

    const CAP: u64 = 25_000_000;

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

    fn of(times: &[u64]) -> Stats {
        let dts: Vec<f64> = times
            .windows(2)
            .skip(100)
            .map(|w| (w[1] as f64 - w[0] as f64) / MS)
            .collect();
        Stats::of(&dts)
    }

    /// The cap's frames start evenly and finish unevenly: sent the cap apart.
    #[test]
    fn vk_cpu_present_pace_sends_a_cap_flat() {
        let mut r = Rng(7);
        let ready: Vec<u64> = (0..2000u64)
            .map(|i| 1_000_000_000 + i * CAP + (30.0 * MS + r.next() * 2.0 * MS) as u64)
            .collect();
        let mut p = Pacer::new();
        let sent: Vec<u64> = ready.iter().map(|&t| p.due(t, CAP)).collect();
        let is = of(&sent);
        assert!((is.mean - 25.0).abs() < 0.01, "{is}");
        assert!(is.step_p90 < 0.06 && is.step_mean < 0.03, "{is}");
        assert!(of(&ready).step_mean > 0.6);
        for (r, s) in ready.iter().zip(&sent) {
            assert!(s >= r && s - r <= hold_most(CAP), "held {} ns", s - r);
        }
    }

    /// Frames slower than the interval are never held.
    #[test]
    fn vk_cpu_present_pace_holds_no_frame_that_is_late_anyway() {
        let mut r = Rng(11);
        let (mut p, mut t) = (Pacer::new(), 1_000_000_000u64);
        for _ in 0..1000 {
            t += CAP + (1.0 * MS + r.next() * 8.0 * MS) as u64;
            assert_eq!(p.due(t, CAP), t);
        }
    }

    #[test]
    fn vk_cpu_present_pace_a_hitch_is_shown_at_once_and_not_paid_for() {
        let mut p = Pacer::new();
        let mut t = 1_000_000_000u64;
        for _ in 0..200 {
            t += CAP;
            p.due(t, CAP);
        }
        t += 80_000_000;
        assert_eq!(p.due(t, CAP), t);
        // One the card had queued behind it: spread out, but not held past
        // the limit.
        t += 5_000_000;
        assert_eq!(p.due(t, CAP), t + hold_most(CAP));
        // A stop: a fresh start.
        t += 3_000_000_000;
        assert_eq!(p.due(t, CAP), t);
    }

    fn run(rate: &mut Rate, at: &mut u64, dt: u64, n: usize) -> bool {
        (0..n).fold(false, |_, _| {
            *at += dt;
            rate.reaches(*at, CAP)
        })
    }

    /// The hold is for a cap the frames come near.
    #[test]
    fn vk_cpu_present_pace_only_while_the_cap_is_near() {
        let (mut rate, mut at) = (Rate::new(FAR, NEAR), 5_000_000_000u64);
        assert!(run(&mut rate, &mut at, CAP, 50));
        // The card falls well behind: let go within two seconds.
        assert!(!run(&mut rate, &mut at, 34_000_000, 50));
        assert!(!run(&mut rate, &mut at, 34_000_000, 200));
        // And back at the cap.
        assert!(run(&mut rate, &mut at, CAP, 50));
        // A stop: afresh.
        assert!(!run(&mut rate, &mut at, 40_000_000, 100));
        assert!(run(&mut rate, &mut at, 2_000_000_000, 1));
    }

    /// Frames at the edge of the cap, some of them long: held throughout.
    #[test]
    fn vk_cpu_present_pace_does_not_flicker_at_the_edge_of_the_cap() {
        let (mut rate, mut at) = (Rate::new(FAR, NEAR), 5_000_000_000u64);
        let mut r = Rng(3);
        for i in 0..5000 {
            // 21 to 33 ms for a cap of 25, and every 30th one 70.
            let ms = if i % 30 == 29 {
                70.0
            } else {
                21.0 + r.next() * 12.0
            };
            assert!(run(&mut rate, &mut at, (ms * MS) as u64, 1), "frame {i}");
        }
    }
}
