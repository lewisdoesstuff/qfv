//! Presents shown, skipped and captured, by reason.

use super::*;

// ---- counters ---------------------------------------------------------

/// A tally of reasons: how often each was given, and whether this was the
/// first time (so it is said once).
pub(super) struct Reasons(pub(super) Mutex<Vec<(&'static str, u64)>>);

impl Reasons {
    pub(super) const fn new() -> Reasons {
        Reasons(Mutex::new(Vec::new()))
    }

    pub(super) fn lock(&self) -> MutexGuard<'_, Vec<(&'static str, u64)>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Counts `why`; `true` the first time it is given.
    pub(super) fn add(&self, why: &'static str) -> bool {
        let mut v = self.lock();
        match v.iter_mut().find(|(w, _)| *w == why) {
            Some((_, n)) => {
                *n += 1;
                false
            }
            None => {
                v.push((why, 1));
                true
            }
        }
    }

    pub(super) fn list(&self) -> Vec<(&'static str, u64)> {
        self.lock().clone()
    }
}

/// Flips queued (`Presented::Queued`).
pub(super) static QUEUED: AtomicU64 = AtomicU64::new(0);
/// Presents on a queue that is not the direct one.
pub(super) static NOT_GRAPHICS: AtomicU64 = AtomicU64::new(0);
/// Window or attach failures.
pub(super) static WINDOW_ERRORS: AtomicU64 = AtomicU64::new(0);
/// `Backend::present` errors.
pub(super) static FLIP_ERRORS: AtomicU64 = AtomicU64::new(0);
/// Captures saved.
pub(super) static SAVED: AtomicU64 = AtomicU64::new(0);
/// Presents not shown, by reason.
static SKIPS: Reasons = Reasons::new();
/// Captures not saved, by reason.
static NOT_SAVED: Reasons = Reasons::new();

/// What the flip side did since the process began.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    /// Flips queued.
    pub queued: u64,
    /// Presents skipped (the frame not shown), by reason.
    pub skipped: Vec<(&'static str, u64)>,
    /// Presents on a queue that is not the direct one.
    pub not_graphics: u64,
    /// Failures to make or attach the window.
    pub window_errors: u64,
    /// `Backend::present` errors.
    pub flip_errors: u64,
    /// Captures saved.
    pub captures_saved: u64,
    /// Captures not saved, by reason.
    pub captures_skipped: Vec<(&'static str, u64)>,
}

pub(crate) fn counts() -> Counts {
    Counts {
        queued: QUEUED.load(Relaxed),
        skipped: SKIPS.list(),
        not_graphics: NOT_GRAPHICS.load(Relaxed),
        window_errors: WINDOW_ERRORS.load(Relaxed),
        flip_errors: FLIP_ERRORS.load(Relaxed),
        captures_saved: SAVED.load(Relaxed),
        captures_skipped: NOT_SAVED.list(),
    }
}

/// Counts a present that was not shown and says why the first time.
pub(super) fn skip(why: &'static str) {
    if SKIPS.add(why) {
        tracing::warn!(why, "vk: a present is not shown (said once per reason)");
    }
}

/// Counts a capture that was not saved and says why the first time.
pub(super) fn not_saved(why: &'static str) {
    if NOT_SAVED.add(why) {
        tracing::warn!(why, "vk: a frame is not saved (said once per reason)");
    }
}

/// Validation messages (VICTORY_VK_VVL=1) since the last call, logged: the
/// device's callback only keeps them (the first 40) for the tests to take,
/// so a game run never showed them (main 12-03, run 1168).
pub(crate) fn log_validation() {
    let (errors, warnings, first) = victory_vk::device::take_messages();
    if errors == 0 && warnings == 0 {
        return;
    }
    tracing::warn!(
        errors,
        warnings,
        "vk validation: messages since the last line (the first 40 follow)"
    );
    for m in first {
        tracing::warn!("vk validation: {m}");
    }
}

/// The counters as a line, with `vklist`'s once per 600 frames.
pub(crate) fn log_line() {
    log_validation();
    let n = counts();
    let (flips, flip_failures) = super::super::active().map_or((0, 0), |b| b.submit.flips());
    tracing::info!(
        queued = n.queued,
        presented = flips,
        failed = flip_failures,
        skipped = ?n.skipped,
        not_graphics = n.not_graphics,
        window_errors = n.window_errors,
        flip_errors = n.flip_errors,
        captures_saved = n.captures_saved,
        captures_skipped = ?n.captures_skipped,
        "vk flips (per 600 frames)"
    );
}

/// The draws and dispatches the title recorded so far (what the
/// power-of-two line calls `drawn` and `dispatched` under vk: nothing runs
/// on a host).
pub(crate) fn run_counts() -> (u64, u64) {
    let c = super::super::counts();
    (c.draws, c.dispatches)
}
