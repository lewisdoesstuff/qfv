//! Card progress for memory going back to the driver (vk-fix-early-world-lost,
//! 12-10).
//!
//! The image arena keeps an emptied block (or a dedicated image's memory)
//! for `VICTORY_VK_ARENA_QUARANTINE_MS` before it frees it: a header of a
//! retired view can still be read by the card for a while after the view's
//! last epoch (the texture-header pool keeps a destroyed view's header until
//! its index is reused; `desc/tic_flush.rs`). Runs 1319/1320 lost the device
//! with no quarantine and 1901 with 1 s; 5 s held in steady play.
//!
//! That window is card work, not wall time. Runs 1887, 1919 and 1947
//! (house-pan, `exit 86` 76-82 s after launch) each lost the device right
//! after world load, at the first card work after a 5.5-5.9 s load stall
//! with no frame: the retired image went (or its memory was freed) during
//! the stall, the 5 s ran out with the card idle, and the first lists after
//! it read the freed range:
//! - 1919 / 1947: a 5,504 KiB dedicated image destroyed at 60.6 / 68.2 s,
//!   its memory freed 7.0 / 5.2 s later, the fault ~1 s after that, no
//!   frame presented in between;
//! - 1887: a 32,640 KiB alias-pool target (sparse, its address is its own
//!   and goes with `vkDestroyImage`) destroyed at 69.0 s, the address taken
//!   by a 274 KiB buffer and freed at 74.3 s, the fault ~2 s later.
//!
//! So a release waits for the time **and** for [`quarantine_frames`] frames
//! the card has finished since ([`frame_done`], at each flip's epoch). In
//! steady play the time is the longer of the two (5 s is 50-150 frames), so
//! nothing changes there; through a stall the memory waits for the card.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Flips whose epoch the card has passed.
static FRAMES_DONE: AtomicU64 = AtomicU64::new(0);

/// A flip's epoch has passed (the retire queue, `Submitter::present`).
pub fn frame_done() {
    FRAMES_DONE.fetch_add(1, Ordering::Relaxed);
}

/// Frames the card has finished since the start.
pub fn frames_done() -> u64 {
    FRAMES_DONE.load(Ordering::Relaxed)
}

/// `VICTORY_VK_ARENA_QUARANTINE_FRAMES` (default 30; 0: wall time only, and
/// alias-pool images destroyed at their retire, as before): frames the card
/// must finish after a block, a dedicated image's memory or an alias-pool
/// image is let go, besides the quarantine's time. The three early-world
/// losses read the freed range at the first card work after the stall (no
/// frame presented), which any gate covers. 30 (run 1961) measured as the
/// base (p50 72 / p99 164 vs 1957's 73 / 163; the gate held 2 entries). 60
/// (what 5 s gives at house-pan's ~12.5 fps; 1962, 1965) held 60-97 entries
/// and measured p50 80-81, within this PC's spread (1958, same exe as 1957:
/// 89) but not shown equal, so it is not the default; =60 for more margin.
pub fn quarantine_frames() -> u64 {
    static F: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *F.get_or_init(|| {
        std::env::var("VICTORY_VK_ARENA_QUARANTINE_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(30)
    })
}

/// When something was let go: the time and the card's finished frames.
#[derive(Clone, Copy, Debug)]
pub struct Stamp {
    at: Instant,
    frame: u64,
}

impl Stamp {
    /// Now.
    pub fn now() -> Stamp {
        Stamp {
            at: Instant::now(),
            frame: frames_done(),
        }
    }

    /// At `at`, with `frame` frames finished (tests).
    pub fn at(at: Instant, frame: u64) -> Stamp {
        Stamp { at, frame }
    }

    /// Whether `wait` has gone by and `frames` frames were finished since,
    /// at `now` with `frames_now` finished.
    pub fn passed(&self, now: Instant, frames_now: u64, wait: Duration, frames: u64) -> bool {
        now.saturating_duration_since(self.at) >= wait
            && frames_now.saturating_sub(self.frame) >= frames
    }

    /// Whether the time is up but the frames are not (the gate is what holds it).
    pub fn held_by_frames(
        &self,
        now: Instant,
        frames_now: u64,
        wait: Duration,
        frames: u64,
    ) -> bool {
        now.saturating_duration_since(self.at) >= wait
            && frames_now.saturating_sub(self.frame) < frames
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_release_needs_the_time_and_the_frames() {
        let t0 = Instant::now();
        let s = Stamp::at(t0, 100);
        let wait = Duration::from_secs(5);
        // Steady play: 5 s and 150 frames later.
        assert!(s.passed(t0 + Duration::from_secs(5), 250, wait, 30));
        // A load stall: 6 s with no frame finished.
        assert!(!s.passed(t0 + Duration::from_secs(6), 100, wait, 30));
        assert!(s.held_by_frames(t0 + Duration::from_secs(6), 100, wait, 30));
        // The card is back: 29 frames are not enough, 30 are.
        assert!(!s.passed(t0 + Duration::from_secs(7), 129, wait, 30));
        assert!(s.passed(t0 + Duration::from_secs(7), 130, wait, 30));
        // Frames alone never let it go before the time.
        assert!(!s.passed(t0 + Duration::from_secs(1), 1000, wait, 30));
        assert!(!s.held_by_frames(t0 + Duration::from_secs(1), 100, wait, 30));
        // 0 frames: the time alone, as before.
        assert!(s.passed(t0 + Duration::from_secs(5), 100, wait, 0));
    }
}
