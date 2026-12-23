//! How long a draw waits for a pipeline that is still being made
//! (`VICTORY_VK_GFX_WAIT_ONCE`, on by default; `=0`: every draw waits anew,
//! as before).
//!
//! **Why.** A draw waits up to `VICTORY_VK_GFX_WAIT_MS` (50 ms) and is then
//! left out of its frame. Nothing remembered that it had: a pipeline that
//! takes the driver a second to make cost every frame of that second its
//! 50 ms, and a frame with many such pipelines 50 ms for each. A tester's
//! log (12-22, a 9950X3D) has both: frames of 50 to 110 ms with one draw
//! left out and the card idle for 30 to 50 ms of each, and a first frame of
//! the world that took 9.8 s and left out 256 draws after waiting for each.
//!
//! **What.** A pipeline is waited for in vain only once: the draw that gave
//! up says so on its ticket (`CompilePool::give_up`), and later draws go
//! without it until it is made. After [`VAIN`] such waits of a thread in one
//! frame its other missing pipelines are given up at once: the pool is far
//! behind, and that frame would last seconds.
//!
//! **A wait that gets its pipeline is never cut short**, however many a frame
//! has: a draw left out may be one the title makes only once. (Runs 2515,
//! 2518 and 2520 had a limit on a frame's waits of both kinds, and left out
//! 4,746 to 9,953 draws while the world loaded from a filled driver cache,
//! where no draw is left out without it.)

use std::cell::Cell;
use std::time::Duration;

/// Waits in vain of one thread in one frame after which the frame waits for
/// no other missing pipeline (half a second with the default limit).
const VAIN: u32 = 10;

/// `VICTORY_VK_GFX_WAIT_ONCE` (module docs).
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_GFX_WAIT_ONCE").map_or(true, |v| v.trim() != "0"))
}

/// A thread's waits in vain in one frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct FrameWaits {
    frame: u64,
    vain: u32,
}

impl FrameWaits {
    /// How long a draw of `frame` may wait, where a draw alone may wait
    /// `one`.
    fn allowed(&mut self, frame: u64, one: Duration) -> Duration {
        if self.frame != frame {
            *self = FrameWaits { frame, vain: 0 };
        }
        if self.vain < VAIN {
            one
        } else {
            Duration::ZERO
        }
    }

    /// A draw has waited, `full`: as long as a draw alone may; `came` says
    /// whether it got its pipeline. True: give the pipeline up. (A wait cut
    /// short by the thread's own budget tells nothing of the pipeline.)
    fn waited(&mut self, full: bool, came: bool) -> bool {
        if came {
            return false;
        }
        self.vain += u32::from(full);
        full || self.vain >= VAIN
    }
}

thread_local! {
    static WAITS: Cell<FrameWaits> = const { Cell::new(FrameWaits { frame: 0, vain: 0 }) };
}

/// How long a draw recorded on this thread for the frame after `frame` may
/// wait for its pipeline, where a draw alone may wait `one`.
pub(super) fn allowed(frame: u64, one: Duration) -> Duration {
    let mut w = WAITS.get();
    let d = w.allowed(frame, one);
    WAITS.set(w);
    d
}

/// The draw has waited (`full`: as long as a draw alone may) and got its
/// pipeline or not (`came`); whether the pipeline is to be given up: waiting
/// again would be as much in vain.
pub(super) fn waited(full: bool, came: bool) -> bool {
    let mut w = WAITS.get();
    let give_up = w.waited(full, came);
    WAITS.set(w);
    give_up
}

#[cfg(test)]
mod tests {
    use super::*;

    const ONE: Duration = Duration::from_millis(50);

    #[test]
    fn vk_cpu_gfx_wait_gives_a_slow_pipeline_one_wait() {
        let mut w = FrameWaits::default();
        assert_eq!(w.allowed(7, ONE), ONE);
        assert!(w.waited(true, false), "given up");
        // Another pipeline of the frame has its own wait.
        assert_eq!(w.allowed(7, ONE), ONE);
        assert!(!w.waited(true, true));
        // One whose wait the thread's budget cut short is waited for again.
        assert!(!w.waited(false, false));
    }

    /// A world loading from a filled driver cache: every pipeline comes after
    /// a moment, and no draw is left out, however many there are.
    #[test]
    fn vk_cpu_gfx_wait_goes_on_while_the_pipelines_come() {
        let mut w = FrameWaits::default();
        for _ in 0..5_000 {
            assert_eq!(w.allowed(3, ONE), ONE);
            assert!(!w.waited(true, true));
        }
        // Slow ones among them do not cut the others' waits short.
        for _ in 0..VAIN - 1 {
            assert!(w.waited(true, false));
        }
        assert_eq!(w.allowed(3, ONE), ONE);
    }

    /// The first world frame of an empty driver cache: half a second of
    /// waits, not one for each of 256 pipelines.
    #[test]
    fn vk_cpu_gfx_wait_of_a_far_behind_frame_is_bounded() {
        let mut w = FrameWaits::default();
        let mut total = Duration::ZERO;
        for _ in 0..256 {
            let wait = w.allowed(1, ONE);
            total += wait;
            assert!(w.waited(wait == ONE, false), "given up");
        }
        assert_eq!(total, ONE * VAIN);
        // The next frame waits again for a pipeline it is the first to want.
        assert_eq!(w.allowed(2, ONE), ONE);
    }
}
