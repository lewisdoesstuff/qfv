//! Frame pacing (12-10): the residency step's pressure shrinks pause while
//! they free nothing the budget sees. `VICTORY_VK_RES_CALM` (on by default;
//! `=0` off; the in-run A/B flips it).
//!
//! Runs 1854 (`ARENA_KEEP_EMPTY=0`), 1857 and 1866 (`=1`), house-still:
//! usage held ~12.5 GB of a 15.2 GB budget (above `RES_HIGH`), the step kept
//! starting ~4000 shrinks every 5 s, and usage did not move (the shrinks'
//! bytes go back to arena holes, not to the driver); presence grows put the
//! same textures back. Each step's swaps are begun on the title's
//! submission path (`flush_swaps`, up to 32 a step): 13-21 ms spikes on the
//! long frames, ~60 ms a second, and a stream of copies and image creations
//! on the card for nothing.
//!
//! The rule: over a [`WINDOW_MS`] window, when the shrinks started freed at
//! least [`MIN_FREED`] bytes and usage fell by less than a quarter of that,
//! the pressure shrinks pause for [`PAUSE_MS`]. Never at or above
//! [`HARD_PCT`] of the budget: there the step keeps freeing whatever it can.

use std::sync::Mutex;

/// The window over which shrinks are weighed against usage.
pub(crate) const WINDOW_MS: u64 = 2_000;
/// How long the pressure shrinks pause once found futile.
pub(crate) const PAUSE_MS: u64 = 4_000;
/// Shrinks of fewer bytes in a window are not judged.
pub(crate) const MIN_FREED: u64 = 256 << 20;
/// Usage at or above this share of the budget never pauses.
pub(crate) const HARD_PCT: u64 = 92;

#[derive(Debug, Default)]
pub(crate) struct Calm {
    /// The window's start and the usage then.
    win: Option<(u64, u64)>,
    /// Bytes the window's started shrinks said they free.
    freed: u64,
    /// No pressure shrinks before this time.
    pause_until: u64,
    /// Pauses so far.
    pub pauses: u64,
}

/// What [`Calm::may_shrink`] decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    Shrink,
    /// Paused (since an earlier window).
    Paused,
    /// This window was futile: a pause begins now.
    PauseNow {
        freed: u64,
        fell: u64,
    },
}

impl Calm {
    pub(crate) const fn new() -> Calm {
        Calm {
            win: None,
            freed: 0,
            pause_until: 0,
            pauses: 0,
        }
    }

    /// Whether the pressure shrinks may run at `now_ms` with `usage` of
    /// `budget` bytes.
    pub(crate) fn may_shrink(&mut self, now_ms: u64, usage: u64, budget: u64) -> Verdict {
        if budget > 0 && usage.saturating_mul(100) >= budget.saturating_mul(HARD_PCT) {
            self.pause_until = 0;
            self.restart(now_ms, usage);
            return Verdict::Shrink;
        }
        if now_ms < self.pause_until {
            return Verdict::Paused;
        }
        let Some((start, u0)) = self.win else {
            self.restart(now_ms, usage);
            return Verdict::Shrink;
        };
        if now_ms.saturating_sub(start) < WINDOW_MS {
            return Verdict::Shrink;
        }
        let freed = self.freed;
        let fell = u0.saturating_sub(usage);
        self.restart(now_ms, usage);
        if freed >= MIN_FREED && fell < freed / 4 {
            self.pause_until = now_ms + PAUSE_MS;
            self.pauses += 1;
            return Verdict::PauseNow { freed, fell };
        }
        Verdict::Shrink
    }

    /// A pressure shrink started that frees `bytes`.
    pub(crate) fn started(&mut self, bytes: u64) {
        self.freed = self.freed.saturating_add(bytes);
    }

    fn restart(&mut self, now_ms: u64, usage: u64) {
        self.win = Some((now_ms, usage));
        self.freed = 0;
    }
}

/// The step's calm (one residency per process).
pub(crate) static CALM: Mutex<Calm> = Mutex::new(Calm::new());

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1 << 30;
    const BUDGET: u64 = 15 * GB;

    #[test]
    fn vk_cpu_calm_pauses_shrinks_that_free_nothing_the_budget_sees() {
        let mut c = Calm::new();
        let u = 12 * GB;
        assert_eq!(c.may_shrink(0, u, BUDGET), Verdict::Shrink);
        c.started(600 << 20);
        assert_eq!(c.may_shrink(1_000, u, BUDGET), Verdict::Shrink);
        assert_eq!(
            c.may_shrink(2_000, u - (10 << 20), BUDGET),
            Verdict::PauseNow {
                freed: 600 << 20,
                fell: 10 << 20
            }
        );
        assert_eq!(c.may_shrink(3_000, u, BUDGET), Verdict::Paused);
        assert_eq!(c.may_shrink(5_999, u, BUDGET), Verdict::Paused);
        assert_eq!(c.may_shrink(6_000, u, BUDGET), Verdict::Shrink);
        assert_eq!(c.pauses, 1);
    }

    #[test]
    fn vk_cpu_calm_keeps_shrinks_that_bring_usage_down() {
        let mut c = Calm::new();
        assert_eq!(c.may_shrink(0, 12 * GB, BUDGET), Verdict::Shrink);
        c.started(600 << 20);
        // Usage fell by half of what the shrinks said: they work.
        assert_eq!(
            c.may_shrink(2_000, 12 * GB - (300 << 20), BUDGET),
            Verdict::Shrink
        );
        // Few bytes in a window are not judged.
        c.started(100 << 20);
        assert_eq!(c.may_shrink(4_000, 12 * GB, BUDGET), Verdict::Shrink);
        assert_eq!(c.pauses, 0);
    }

    #[test]
    fn vk_cpu_calm_never_pauses_near_the_budget() {
        let mut c = Calm::new();
        let hot = BUDGET / 100 * HARD_PCT + GB / 10;
        assert_eq!(c.may_shrink(0, 12 * GB, BUDGET), Verdict::Shrink);
        c.started(GB);
        assert!(matches!(
            c.may_shrink(2_000, 12 * GB, BUDGET),
            Verdict::PauseNow { .. }
        ));
        // A paused step resumes as soon as usage nears the budget.
        assert_eq!(c.may_shrink(2_500, hot, BUDGET), Verdict::Shrink);
        c.started(GB);
        assert_eq!(c.may_shrink(4_600, hot, BUDGET), Verdict::Shrink);
    }
}
