//! Times the pool keeps by ticket or by frame: how long a pipeline has not
//! been used in the world ([`FrameClock`], [`EvictAge`]), and whether a recording has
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

/// Different pipelines the recordings asked for since the last sweep (60
/// frames) that make those frames the world's. A menu or a loading screen
/// draws 3 to 13 times a frame, the world with several hundred pipelines.
pub(super) const WORLD_PIPES: u64 = 64;

/// The time and the frames spent in the world, which is what a pipeline's
/// age counts: a menu says nothing about which of the world's pipelines are
/// cold (after three minutes in one, all that the warm-up had made was
/// evicted, and the world's first frame waited for it).
///
/// A slot keeps the number of the frame it was last used in, which moves
/// with every frame, in menus too. So the ask that tells the world from a
/// menu never depends on what this clock says: a clock that counted only
/// what looked used by its own count never started once the warm-up had
/// stamped every slot (`13694a29b`), and nothing was evicted any more.
#[derive(Default)]
pub(super) struct FrameClock {
    /// The last sweep: its frame and when.
    last: Option<(u64, Instant)>,
    now: Mark,
    /// Oldest first, about one a second of play.
    marks: VecDeque<Mark>,
}

/// At `frame`, so much had been played.
#[derive(Clone, Copy, Default)]
struct Mark {
    frame: u64,
    played: Duration,
    frames: u64,
}

impl Mark {
    /// Whether `age` was played from here to `now`.
    fn past(&self, now: &Mark, age: EvictAge) -> bool {
        now.played - self.played >= age.time && now.frames - self.frames >= age.frames
    }
}

impl FrameClock {
    /// The sweep at `frame`, `now`: the frames since the last one asked for
    /// `used` different pipelines. Marks older than `longest` are no longer
    /// needed (but the newest of them). Whether the frames were the world's.
    pub fn sweep(&mut self, frame: u64, now: Instant, used: u64, longest: EvictAge) -> bool {
        let world = used >= WORLD_PIPES;
        let (last, at) = self.last.replace((frame, now)).unwrap_or((frame, now));
        self.now.frame = frame;
        if world {
            self.now.played += now.saturating_duration_since(at);
            self.now.frames += frame.saturating_sub(last);
        }
        match self.marks.back_mut() {
            // Nothing played since: what was used until now is as old.
            Some(m) if m.frames == self.now.frames => m.frame = frame,
            Some(m) if self.now.played - m.played < Duration::from_secs(1) => {}
            _ => self.marks.push_back(self.now),
        }
        while self
            .marks
            .get(1)
            .is_some_and(|m| m.past(&self.now, longest))
        {
            self.marks.pop_front();
        }
        world
    }

    /// Slots last used before this frame are `age` old at the last sweep
    /// (`None`: none is). An `age` with no time goes by the frames
    /// presented, wherever they were: the card is short of memory.
    pub fn cutoff(&self, age: EvictAge) -> Option<u64> {
        if age.time.is_zero() {
            return (self.now.frame + 1).checked_sub(age.frames);
        }
        let old = |m: &&Mark| m.past(&self.now, age);
        self.marks.iter().rev().find(old).map(|m| m.frame)
    }

    /// The frame of the last sweep (0: none yet).
    pub fn last_frame(&self) -> u64 {
        self.last.map_or(0, |l| l.0)
    }

    /// The time spent in the world so far.
    pub fn played(&self) -> Duration {
        self.now.played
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

    /// The pool's slots and its sweep every 60 frames, as `on_frame` does it.
    struct Pool {
        clock: FrameClock,
        now: Instant,
        frame: u64,
        /// Last frame used, asked for, live.
        slots: Vec<(u64, bool, bool)>,
        short: bool,
    }

    impl Pool {
        /// `n` pipelines made by the warm-up, stamped with frame 0.
        fn warmed(n: usize) -> Pool {
            Pool {
                clock: FrameClock::default(),
                now: Instant::now(),
                frame: 0,
                slots: vec![(0, false, true); n],
                short: false,
            }
        }

        fn ages(&self) -> (EvictAge, EvictAge) {
            let (used, unused) = evict_times(None);
            let age = |frames, time| EvictAge {
                frames,
                time: if self.short { Duration::ZERO } else { time },
            };
            (age(18_000, used), age(3_600, unused))
        }

        /// `secs` seconds at `fps`, each frame asking for the slots `asked`;
        /// an evicted one is made again. How many were evicted.
        fn run(&mut self, secs: u64, fps: u64, asked: std::ops::Range<usize>) -> usize {
            let (longest, mut gone) = (self.ages().0, 0);
            for _ in 0..secs * fps / 60 {
                let since = self.clock.last_frame();
                self.frame += 60;
                self.now += S * 60 / u32::try_from(fps).unwrap();
                for s in &mut self.slots[asked.clone()] {
                    *s = (self.frame, true, true);
                }
                let (used_age, unused_age) = self.ages();
                let cut = [self.clock.cutoff(unused_age), self.clock.cutoff(used_age)];
                let mut used = 0;
                for s in self.slots.iter_mut().filter(|s| s.2) {
                    used += u64::from(s.1 && s.0 > since);
                    if cut[usize::from(s.1)].is_some_and(|c| s.0 < c) {
                        s.2 = false;
                        gone += 1;
                    }
                }
                self.clock.sweep(self.frame, self.now, used, longest);
            }
            gone
        }

        fn live(&self) -> usize {
            self.slots.iter().filter(|s| s.2).count()
        }
    }

    #[test]
    fn vk_cpu_a_menu_evicts_no_warmed_pipeline_however_long() {
        // 12 and 30 minutes, at a menu's and at a paced frame rate, with up
        // to one pipeline less than a scene has.
        for (secs, fps, asked) in [(720, 1_000, 13), (1_800, 60, 13), (720, 650, 63)] {
            let mut p = Pool::warmed(2_561);
            assert_eq!(p.run(secs, fps, 0..asked), 0, "{secs} s at {fps} fps");
            // The world then asks for 744 of them, and finds them all.
            assert_eq!(p.run(30, 60, 0..744), 0);
            assert_eq!(p.live(), 2_561);
        }
    }

    /// `13694a29b`: every slot is stamped before the first frame, and the
    /// world stands still (the same pipelines in every frame).
    #[test]
    fn vk_cpu_play_evicts_what_the_warm_up_made_for_nothing() {
        for fps in [30, 60, 240] {
            let mut p = Pool::warmed(2_561);
            assert_eq!(p.run(178, fps, 0..400), 0, "{fps} fps");
            assert_eq!(p.run(10, fps, 0..400), 2_161, "{fps} fps");
            assert_eq!(p.live(), 400);
        }
        // Slow frames: the age in frames still counts (3,600 at 10 fps).
        let mut p = Pool::warmed(500);
        assert_eq!(p.run(354, 10, 0..400), 0);
        assert_eq!(p.run(24, 10, 0..400), 100);
    }

    #[test]
    fn vk_cpu_menus_between_scenes_stop_the_clock_and_no_more() {
        let mut p = Pool::warmed(1_000);
        // Two minutes of play in all, around an hour of menus.
        assert_eq!(p.run(60, 60, 0..400), 0);
        assert_eq!(p.run(1_800, 1_000, 0..13), 0);
        assert_eq!(p.run(60, 60, 0..400), 0);
        assert_eq!(p.run(1_800, 1_000, 0..13), 0);
        // The third minute: what was never asked for goes.
        assert_eq!(p.run(70, 60, 0..400), 600);
        // Asked for once, then no more: after five minutes and 18,000
        // frames of play since its last use.
        assert_eq!(p.run(290, 60, 0..300), 0);
        assert_eq!(p.run(1_800, 1_000, 0..13), 0);
        assert_eq!(p.run(20, 60, 0..300), 100);
        assert_eq!(p.live(), 300);
    }

    /// Used in a menu (its own pipelines, or one the warm-up makes there):
    /// the age begins with the play after it.
    #[test]
    fn vk_cpu_a_pipeline_last_used_in_a_menu_ages_from_its_end() {
        let mut p = Pool::warmed(1_000);
        assert_eq!(p.run(200, 60, 0..400), 600);
        assert_eq!(p.run(900, 1_000, 900..913), 0);
        assert_eq!(p.live(), 413);
        assert_eq!(p.run(296, 60, 0..400), 0);
        assert_eq!(p.run(10, 60, 0..400), 13);
    }

    #[test]
    fn vk_cpu_a_card_out_of_memory_evicts_in_a_menu_too() {
        let mut p = Pool::warmed(2_561);
        p.short = true;
        assert_eq!(p.run(3, 1_000, 0..13), 0);
        assert_eq!(p.run(1, 1_000, 0..13), 2_548);
        // And once it has room again, no more.
        p.short = false;
        assert_eq!(p.run(720, 1_000, 13..20), 0);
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
        let mut p = Pool::warmed(400);
        p.run(1_000, 240, 0..400);
        assert!(p.clock.marks.len() <= 302, "{}", p.clock.marks.len());
        assert!((998..=1_000).contains(&p.clock.played().as_secs()));
        let n = p.clock.marks.len();
        p.run(1_000, 1_000, 0..13);
        assert_eq!(p.clock.marks.len(), n);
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
