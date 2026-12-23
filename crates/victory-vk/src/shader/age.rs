//! The clock cold pipelines age by (`VICTORY_VK_PIPE_AGE_CLOCK`, on by
//! default; `=0`: every presented frame, as before).
//!
//! **Why.** The eviction ages (`pipeline::EVICT_FRAMES_DEFAULT`,
//! `EVICT_UNUSED_FRAMES_DEFAULT`) are frames, meant as about five minutes
//! and one minute of play at 60 fps. A tester's menu ran at 600 to 1,000
//! frames a second (12-22, a 9950X3D): 3,600 frames were over in five
//! seconds, so nearly every pipeline the warm-up had made was evicted
//! before the world was entered, and the world's first frame then waited
//! 9.8 s for 256 of them.
//!
//! **What.** Two counts, both advanced at most once a presented frame and
//! at most once in [`TICK`] (so no faster than about 66 a second, however
//! fast the frames come). The *paced* count stands in for the frame number
//! where a pipeline's age is only a time (`keep::cool`). The *scene* count
//! advances only with frames that draw a scene: at least [`SCENE_PIPES`]
//! different pipelines asked for since the last tick. Evictions go by it: a
//! menu (3 to 13 draws a frame) or a loading screen says nothing about which
//! of the world's pipelines are cold, and the card's memory is not tight
//! there, which is all that an eviction is for.
//!
//! A pipeline remembers both counts as they were when it was last asked for
//! ([`stamp`]): its age goes by the scene count, and whether this ask is the
//! first since the last tick ([`ask`]) by the paced one, which never stands
//! still. (By the scene count alone, pipelines made before the first scene
//! never looked asked for, and the count they were to move never moved.)

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// The shortest time between two ticks: a little under a 60 Hz frame, so the
/// jitter of a 60 fps game does not lose ticks.
pub const TICK: Duration = Duration::from_millis(15);

/// Different pipelines asked for since the last tick that make a frame one
/// of the world's.
pub const SCENE_PIPES: u64 = 64;

/// `VICTORY_VK_PIPE_AGE_CLOCK` (module docs).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_PIPE_AGE_CLOCK").map_or(true, |v| v.trim() != "0"))
}

/// The scene count (upper half) and the paced count (lower half) in one word.
/// At 66 ticks a second neither fills its half in two years.
pub fn stamp(scene: u64, paced: u64) -> u64 {
    scene << 32 | paced & 0xFFFF_FFFF
}

/// The scene count of a [`stamp`].
pub fn scene_of(stamp: u64) -> u64 {
    stamp >> 32
}

/// A recording asks for the pipeline last asked for at `last`: whether that is
/// the first ask since the tick that gave `now`, which `used` counts.
///
/// H23: `last` is stored only when it changes. Every recording thread asks
/// for the same hot pipelines all frame; a store each time moved the slot's
/// cache line between their cores for the same value.
#[inline]
pub fn ask(last: &AtomicU64, now: u64, used: &AtomicU64) -> bool {
    if last.load(Relaxed) == now {
        return false;
    }
    last.store(now, Relaxed);
    used.fetch_add(1, Relaxed);
    true
}

/// What a tick gives: the paced count, the scene count if the frame drew a
/// scene, and the [`stamp`] of the asks from now on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tick {
    pub paced: u64,
    pub scene: Option<u64>,
    pub stamp: u64,
}

/// The clock (module docs).
#[derive(Debug, Default)]
pub struct AgeClock {
    paced: u64,
    scene: u64,
    last: Option<Instant>,
}

impl AgeClock {
    /// Whether a frame presented at `now` ticks: [`TICK`] or more since the
    /// last that did.
    pub fn due(&self, now: Instant) -> bool {
        self.last
            .is_none_or(|l| now.saturating_duration_since(l) >= TICK)
    }

    /// A frame that is [`due`](Self::due) was presented at `now`, and `used`
    /// different pipelines were asked for since the last tick.
    pub fn tick(&mut self, now: Instant, used: u64) -> Tick {
        self.last = Some(now);
        self.paced += 1;
        let scene = used >= SCENE_PIPES;
        self.scene += u64::from(scene);
        Tick {
            paced: self.paced,
            scene: scene.then_some(self.scene),
            stamp: stamp(self.scene, self.paced),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs `frames` frames `step` apart, each asking for `used` pipelines:
    /// how far the paced and the scene counts moved.
    fn run(c: &mut AgeClock, t: &mut Instant, frames: u64, step: Duration, used: u64) -> [u64; 2] {
        let before = [c.paced, c.scene];
        for _ in 0..frames {
            *t += step;
            if c.due(*t) {
                c.tick(*t, used);
            }
        }
        [c.paced - before[0], c.scene - before[1]]
    }

    const US: fn(u64) -> Duration = Duration::from_micros;

    #[test]
    fn vk_cpu_age_clock_ticks_once_a_frame_up_to_60_fps() {
        let (mut c, mut t) = (AgeClock::default(), Instant::now());
        // 30 and 60 fps: every frame, as the frame number did.
        assert_eq!(run(&mut c, &mut t, 300, US(33_333), 400), [300, 300]);
        assert_eq!(run(&mut c, &mut t, 600, US(16_667), 400), [600, 600]);
        // 60 fps with a millisecond of jitter loses none.
        for i in 0..600u64 {
            t += US(if i % 2 == 0 { 15_700 } else { 17_600 });
            assert!(c.due(t));
            c.tick(t, 400);
        }
    }

    #[test]
    fn vk_cpu_age_clock_does_not_run_faster_with_the_frame_rate() {
        let (mut c, mut t) = (AgeClock::default(), Instant::now());
        // Ten seconds at 1,000, 240 and 120 fps: 59 to 67 ticks a second.
        for fps in [1_000, 240, 120] {
            let [paced, scene] = run(&mut c, &mut t, 10 * fps, US(1_000_000 / fps), 400);
            assert!((590..=670).contains(&paced), "{fps} fps: {paced} in 10 s");
            assert_eq!(paced, scene);
        }
    }

    #[test]
    fn vk_cpu_age_clock_ages_no_pipeline_in_a_menu() {
        let (mut c, mut t) = (AgeClock::default(), Instant::now());
        // The tester's menu: 225,000 frames at 700 fps with 13 draws.
        let [paced, scene] = run(&mut c, &mut t, 225_000, US(1_428), 13);
        assert_eq!(scene, 0);
        assert!((18_000..=21_500).contains(&paced), "{paced} in 321 s");
        // Then the world.
        assert_eq!(run(&mut c, &mut t, 60, US(16_667), 400), [60, 60]);
    }

    #[test]
    fn vk_cpu_age_clock_says_whether_the_frame_drew_a_scene() {
        let (mut c, t) = (AgeClock::default(), Instant::now());
        let tick = |paced, scene, count| Tick {
            paced,
            scene,
            stamp: stamp(count, paced),
        };
        assert_eq!(c.tick(t, SCENE_PIPES), tick(1, Some(1), 1));
        assert!(!c.due(t + TICK / 2), "too soon");
        assert_eq!(c.tick(t + TICK, SCENE_PIPES - 1), tick(2, None, 1));
        assert_eq!(c.tick(t + TICK * 2, 400), tick(3, Some(2), 2));
        assert_eq!(scene_of(stamp(2, 3)), 2);
    }

    /// The warm-up makes the world's pipelines before the world's first
    /// frame; the count of scenes moves all the same, and one that is asked
    /// for no more grows old by it.
    #[test]
    fn vk_cpu_age_clock_moves_with_pipelines_made_before_the_scene() {
        let (mut c, mut t) = (AgeClock::default(), Instant::now());
        let (mut now, used) = (stamp(0, 0), AtomicU64::new(0));
        let slots: Vec<AtomicU64> = (0..400).map(|_| AtomicU64::new(now)).collect();
        let mut frame = |asked: &[AtomicU64]| {
            // Twice each, as two recording threads.
            for s in asked.iter().chain(asked) {
                ask(s, now, &used);
            }
            t += TICK;
            now = c.tick(t, used.swap(0, Relaxed)).stamp;
            now
        };
        for _ in 0..100 {
            frame(&slots[..13]);
        }
        assert_eq!(scene_of(frame(&slots[..13])), 0, "a menu");
        for n in 1..=50 {
            assert_eq!(scene_of(frame(&slots)), n, "the world, standing still");
        }
        for _ in 0..50 {
            frame(&slots[100..]);
        }
        let age = |s: &AtomicU64| 100 - scene_of(s.load(Relaxed));
        assert_eq!((age(&slots[0]), age(&slots[200])), (51, 1));
        // Back in the menu nothing ages.
        assert_eq!(scene_of(frame(&slots[..13])), 100);
    }
}
