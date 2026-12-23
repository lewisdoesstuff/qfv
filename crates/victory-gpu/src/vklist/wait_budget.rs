//! How long a title thread may wait for pipelines of the compile pool, per
//! call and per window, and the switches that say so.

use super::*;

/// The longest a recording waits for a pipeline of the compile pool: past it
/// the recording fails (its list is skipped at Execute). The recording runs
/// on a title thread, and the title's heartbeat watchdog fires at 30 s; the
/// awaited ticket is hurried ahead of the queue, so a wait this long means a
/// compile that is itself slow.
const TICKET_LIMIT: Duration = Duration::from_secs(5);

/// A title thread's pipeline waits: at most [`WAIT_BUDGET`] in any
/// [`WAIT_WINDOW`], then a draw whose pipeline is not ready is skipped (run
/// 1119: a title thread waited 1-2.5 s per draw, back to back, until the
/// title's 30 s heartbeat watchdog took the process down).
pub(super) const WAIT_WINDOW: Duration = Duration::from_secs(10);
#[allow(dead_code)]
const WAIT_BUDGET: Duration = Duration::from_secs(3);

/// `VICTORY_VK_WAIT_BUDGET_S=n` (main 12-03, run 1176): a title thread may
/// wait n s per window instead of [`WAIT_BUDGET`] (and one ticket as long),
/// so a world load's new pipelines are waited for, not skipped (a skipped
/// dispatch leaves its output unwritten for the title to read).
pub(super) fn wait_budget() -> Duration {
    static B: std::sync::OnceLock<Option<Duration>> = std::sync::OnceLock::new();
    B.get_or_init(|| {
        std::env::var("VICTORY_VK_WAIT_BUDGET_S")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map(Duration::from_secs)
    })
    // Unset: 8 s, the production profile's value (runs 2072..2089).
    .unwrap_or(PROFILE_WAIT_BUDGET)
}

/// [`wait_budget()`] when `VICTORY_VK_WAIT_BUDGET_S` is unset.
const PROFILE_WAIT_BUDGET: Duration = Duration::from_secs(8);

pub(super) fn ticket_limit() -> Duration {
    TICKET_LIMIT.max(wait_budget())
}

/// What one title thread has waited in its current window.
#[derive(Clone, Copy, Debug)]
pub(super) struct WaitBudget {
    window_start: Instant,
    spent: Duration,
}

impl WaitBudget {
    pub(super) fn new(now: Instant) -> WaitBudget {
        WaitBudget {
            window_start: now,
            spent: Duration::ZERO,
        }
    }

    /// How long a wait starting `now` may last (a new window starts every
    /// [`WAIT_WINDOW`]): what the window has left, at most [`TICKET_LIMIT`].
    pub(super) fn allowed(&mut self, now: Instant) -> Duration {
        if now.duration_since(self.window_start) >= WAIT_WINDOW {
            *self = WaitBudget::new(now);
        }
        wait_budget().saturating_sub(self.spent).min(ticket_limit())
    }

    pub(super) fn spend(&mut self, d: Duration) {
        self.spent += d;
    }
}

thread_local! {
    pub(super) static BUDGET: std::cell::Cell<Option<WaitBudget>> = const { std::cell::Cell::new(None) };
}

/// The first title root slot that is the host's: slots from here up are
/// ours (`victory_shader::emit`: `ROOT_CBV0` 224, the strides table 255, the
/// memory directory 254, ...), no title root parameter.
pub(super) const HOST_SLOTS: u8 = 224;

// ---- pipelines --------------------------------------------------------

/// `VICTORY_VK_TIMEOUT_FAILS=1`: a pipeline that does not come within the
/// ticket limit fails the whole recording, as before 12-12 (its list is
/// skipped at Execute). Off by default: a failed list drops its fence
/// writes with it, and the title then waits for a value that never comes
/// (`pipeline::vk_warm`'s notes, runs 1236-1239: the cold-start hang). The
/// draw or dispatch is skipped instead (one missing draw, or a dispatch's
/// output unwritten for a frame) and the recording goes on. Only a wait
/// past the ticket limit (8 s) gets here: a warm run never does.
pub(super) fn timeout_fails() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_TIMEOUT_FAILS").is_ok_and(|v| v.trim() == "1"))
}

/// A pipeline past the ticket limit: its draw or dispatch is skipped and
/// the recording goes on (see [`timeout_fails`]); counted with the draws
/// whose pipeline is not made yet, said each time (rare: 8 s waits).
pub(super) fn timed_out(why: &str) {
    tracing::warn!(
        %why,
        "vk: a pipeline did not come in time: its draw or dispatch is skipped, the list (and its fence writes) kept"
    );
    skip(
        Skip::NotReady,
        "its pipeline did not come within the ticket limit",
    );
}

/// Whether draws and dispatches wait until their pipeline finishes compiling
/// instead of skipping (`Skip::NotReady`).
///
/// Default: **off** (`false`), so normal play uses async pipeline compilation
/// with `VICTORY_VK_GFX_WAIT_MS` (50 ms default, once a pipeline) /
/// `VICTORY_VK_WAIT_BUDGET_S` and loading screens do not freeze. Explicit wait switches
/// (`WAIT_PIPELINES`, `LARP_WAIT_PIPELINES`, `VICTORY_WAIT_PIPELINES`) take
/// precedence when set (`0` opts into skipping, any other non-empty value
/// waits); otherwise `VICTORY_ASYNC_PIPELINES=0` enables unbounded waits (what
/// the benchmark kit sets).
pub(super) fn wait_pipelines_from(get: impl Fn(&str) -> Option<String>) -> bool {
    const WAIT_NAMES: [&str; 3] = [
        "WAIT_PIPELINES",
        "LARP_WAIT_PIPELINES",
        "VICTORY_WAIT_PIPELINES",
    ];
    for name in WAIT_NAMES {
        if let Some(v) = get(name) {
            let t = v.trim();
            if !t.is_empty() {
                return t != "0";
            }
        }
    }
    if let Some(v) = get("VICTORY_ASYNC_PIPELINES") {
        let t = v.trim();
        if !t.is_empty() {
            return t == "0";
        }
    }
    false
}

pub(super) fn wait_pipelines_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| wait_pipelines_from(|k| std::env::var(k).ok()))
}
