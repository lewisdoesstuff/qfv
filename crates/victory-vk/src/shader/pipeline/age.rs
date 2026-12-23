//! Times the pool keeps by ticket or by frame: how long a pipeline has not
//! been used ([`FrameClock`], [`EvictAge`]), and whether a recording has
//! waited for it already ([`WaitOnce`]).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::mem::VramPressure;

/// Seconds without use before a pipeline is evicted, beside its age in
/// frames, when `VICTORY_VK_PIPE_EVICT_S` is unset.
///
/// A frame is no measure of time: a 9950X3D with a 5080 ran the menus at
/// 650-1,000 fps, 3,600 frames passed in some 5 s, and 2,561 warmed
/// pipelines were evicted just before the world asked for 744 of them.
pub const EVICT_S_DEFAULT: u64 = 300;

/// The same for a pipeline no recording has asked for yet (never above the
/// general one): about the 3,600 frames meant at 20-30 fps.
pub const EVICT_UNUSED_S_DEFAULT: u64 = 180;

/// When a pipeline is old enough to be evicted: so many frames **and** so
/// much time without use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct EvictAge {
    pub frames: u64,
    pub time: Duration,
}

/// The time ages (asked for, never asked for) for `VICTORY_VK_PIPE_EVICT_S`
/// = `v`; `0`: frames alone count.
pub(super) fn evict_times(v: Option<&str>) -> (Duration, Duration) {
    let s = v
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(EVICT_S_DEFAULT);
    let unused = s.min(EVICT_UNUSED_S_DEFAULT);
    (Duration::from_secs(s), Duration::from_secs(unused))
}

/// Whether the card is so short of memory that the age in frames alone
/// decides: over its budget, or on a tight card (12 GB) close to it.
pub(super) fn frames_alone(tight: bool, pressure: VramPressure) -> bool {
    pressure == VramPressure::Over || (tight && pressure == VramPressure::High)
}

/// When frames were presented, about one a second: what turns a slot's last
/// frame into a time without a clock read at every use.
#[derive(Default)]
pub(super) struct FrameClock(VecDeque<(u64, Instant)>);

impl FrameClock {
    /// Frame `frame` is presented at `now`; marks older than `longest` are no
    /// longer needed (but the newest of them).
    pub fn mark(&mut self, frame: u64, now: Instant, longest: Duration) {
        let every = Duration::from_secs(1);
        if self
            .0
            .back()
            .is_some_and(|m| now.duration_since(m.1) < every)
        {
            return;
        }
        self.0.push_back((frame, now));
        while self
            .0
            .get(1)
            .is_some_and(|m| now.duration_since(m.1) >= longest)
        {
            self.0.pop_front();
        }
    }

    /// Whether a slot last used in frame `last` is `age` old at frame `frame`.
    pub fn old(&self, last: u64, frame: u64, now: Instant, age: EvictAge) -> bool {
        frame >= last.saturating_add(age.frames)
            && (age.time.is_zero() || self.before(now, age.time).is_some_and(|f| last < f))
    }

    /// A frame presented at least `time` ago, as new as the marks tell.
    fn before(&self, now: Instant, time: Duration) -> Option<u64> {
        let old = |m: &&(u64, Instant)| now.duration_since(m.1) >= time;
        self.0.iter().rev().find(old).map(|m| m.0)
    }
}

/// When recordings began to wait for a pipeline, so that they wait once
/// (ns of [`crate::pace::now_ns`] + 1; 0: none has).
#[derive(Default)]
pub struct WaitOnce(AtomicU64);

impl WaitOnce {
    /// What is left at `now` of the one wait of `limit`, which begins with
    /// the first call after a [`WaitOnce::clear`]; `None` once it is over.
    pub fn left(&self, now_ns: u64, limit: Duration) -> Option<Duration> {
        let began = match self.0.compare_exchange(0, now_ns + 1, Relaxed, Relaxed) {
            Ok(_) => return Some(limit),
            Err(began) => began - 1,
        };
        limit
            .checked_sub(Duration::from_nanos(now_ns.saturating_sub(began)))
            .filter(|left| !left.is_zero())
    }

    /// The pipeline is made, or let go again: the next wait is a first one.
    pub fn clear(&self) {
        if self.0.load(Relaxed) != 0 {
            self.0.store(0, Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: Duration = Duration::from_secs(1);

    /// How many of `slots` (their last frame, and whether they were asked
    /// for) the sweeps of `secs` seconds at `fps` evict, and when the first.
    fn evicted(slots: &[(u64, bool)], fps: u64, secs: u64, alone: bool) -> (usize, Option<u64>) {
        let start = Instant::now();
        let (used_time, unused_time) = evict_times(None);
        let age = |asked: bool| EvictAge {
            frames: if asked { 18_000 } else { 3_600 },
            time: match (alone, asked) {
                (true, _) => Duration::ZERO,
                (false, true) => used_time,
                (false, false) => unused_time,
            },
        };
        let mut clock = FrameClock::default();
        let (mut gone, mut first) = (vec![false; slots.len()], None);
        for frame in (60..=fps * secs).step_by(60) {
            let now = start + S * u32::try_from(frame).unwrap() / u32::try_from(fps).unwrap();
            clock.mark(frame, now, used_time);
            for (gone, &(last, asked)) in gone.iter_mut().zip(slots) {
                if !*gone && clock.old(last, frame, now, age(asked)) {
                    *gone = true;
                    first.get_or_insert(frame / fps);
                }
            }
        }
        (gone.iter().filter(|g| **g).count(), first)
    }

    #[test]
    fn vk_cpu_a_menu_at_high_fps_evicts_no_warmed_pipeline() {
        let warmed: Vec<_> = (0..2_561).map(|i| (0, i % 4 == 0)).collect();
        // 29 s: 29,000 frames at 1,000 fps. By frames alone all were gone.
        assert_eq!(evicted(&warmed, 1_000, 29, false), (0, None));
        assert_eq!(evicted(&warmed, 650, 29, false), (0, None));
        assert_eq!(evicted(&warmed, 1_000, 29, true), (2_561, Some(3)));
    }

    #[test]
    fn vk_cpu_an_idle_pipeline_is_still_evicted() {
        // Never asked for: after 3 minutes, whatever the frame rate.
        let (n, at) = evicted(&[(0, false)], 1_000, 200, false);
        assert_eq!((n, at), (1, Some(180)));
        assert_eq!(evicted(&[(0, false)], 30, 200, false).0, 1);
        // Slow frames: the age in frames still counts (3,600 at 10 fps).
        assert_eq!(evicted(&[(0, false)], 10, 359, false).0, 0);
        assert_eq!(evicted(&[(0, false)], 10, 361, false).0, 1);
        // Asked for once: after 5 minutes and 18,000 frames, by its last use.
        assert_eq!(evicted(&[(0, true)], 1_000, 299, false).0, 0);
        assert_eq!(evicted(&[(0, true)], 1_000, 302, false).0, 1);
        assert_eq!(evicted(&[(100_000, true)], 1_000, 399, false).0, 0);
        assert_eq!(evicted(&[(100_000, true)], 1_000, 403, false).0, 1);
    }

    #[test]
    fn vk_cpu_a_card_short_of_memory_evicts_by_frames() {
        use VramPressure::{High, Normal, Over};
        assert!(!frames_alone(true, Normal), "a 12 GB card with room");
        assert!(frames_alone(true, High) && frames_alone(true, Over));
        assert!(!frames_alone(false, High) && frames_alone(false, Over));
        assert_eq!(evict_times(None), (S * 300, S * 180));
        assert_eq!(evict_times(Some(" 60 ")), (S * 60, S * 60));
        assert_eq!(evict_times(Some("0")), (Duration::ZERO, Duration::ZERO));
        assert_eq!(evict_times(Some("junk")), (S * 300, S * 180));
    }

    #[test]
    fn vk_cpu_the_frame_clock_keeps_what_it_needs() {
        let (start, mut c) = (Instant::now(), FrameClock::default());
        for i in 0..10_000u32 {
            c.mark(u64::from(i), start + S * i / 10, S * 300);
        }
        assert!((300..=302).contains(&c.0.len()), "{}", c.0.len());
    }

    #[test]
    fn vk_cpu_a_wait_is_over_for_good_until_cleared() {
        let (w, ms) = (WaitOnce::default(), 1_000_000);
        let limit = Duration::from_millis(50);
        assert_eq!(w.left(0, limit), Some(limit));
        // Another thread shares what is left.
        assert_eq!(w.left(20 * ms, limit), Some(Duration::from_millis(30)));
        assert_eq!(w.left(50 * ms, limit), None);
        assert_eq!(w.left(5_000 * ms, limit), None);
        w.clear();
        assert_eq!(w.left(6_000 * ms, limit), Some(limit));
        // No wait at all is still a first one.
        let w = WaitOnce::default();
        assert_eq!(w.left(0, Duration::ZERO), Some(Duration::ZERO));
        assert_eq!(w.left(0, Duration::ZERO), None);
    }
}
