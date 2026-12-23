//! The card-feeding threads above the title's job threads
//! (`VICTORY_VK_FEED_PRIO`, on; `=0` off; flips in-run by A/B lap).
//!
//! vk-record-idle (12-20, nsys CPU-sampling trace `ri-ns1-base` of 4K
//! `vice-city-drive`, `vk/record-idle/` in the notes): in the card's >3 ms
//! idle gaps, the chain that ends a gap (the coalescer's stall breaker or a
//! title `ExecuteCommandLists`, the flush on `vk-pipe-submit`, `vk-qsub`'s
//! submit) is often runnable and not running. The title keeps ~9 of the 12
//! logical processors busy with job threads at `THREAD_PRIORITY_HIGHEST`
//! (10); the gating chain runs level with them (`VICTORY_VK_SUBMIT_PRIO`,
//! default 2), the stall breaker `vk-ecl-stall` at normal (8), and the
//! background descriptor sync `vk-heap-sync-*` (which a flush waits for while
//! it holds a batch) at above normal (9). Over the trace's gaps, a thread of
//! the wake chain into the gap's end wanted a processor ~29% of the gap
//! time; the breaker alone was ready-but-not-running 617 ms a second (wake
//! to run p50 42 us, p90 1.6 ms, p99 9.9 ms) for 27 ms of its own CPU.
//!
//! On, those threads run at [`level`] (`VICTORY_VK_FEED_PRIO_LEVEL`, default
//! 15 = `THREAD_PRIORITY_TIME_CRITICAL`; also 1 or 2), never below their own
//! priority: `vk-pipe-submit`, `vk-qsub`, `vk-ring-ww` (the gating chain),
//! `vk-ecl-stall` and `vk-heap-sync-*`. Each calls [`apply`] with the
//! priority it has otherwise, at the top of its loop: the priority is set
//! when the switch (or the thread's state) changes, and looked at again
//! every [`RECHECK`] calls (another part may have set it). Off, each goes
//! back to that base. They are short bursts (tens of ms of CPU a second);
//! none spins without a bound.
//!
//! [`apply_shared`] is the same for the helpers that hold locks (ours or the
//! driver's) the frame's threads wait for, under `VICTORY_LOCK_CEILING`
//! (`victory_mem::ceiling`): `vk-arena-reset`, `vk-submit-watch`, `vk-arm`.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

/// `THREAD_PRIORITY_TIME_CRITICAL`.
pub const TIME_CRITICAL: i32 = 15;
/// `THREAD_PRIORITY_ABOVE_NORMAL`.
pub const ABOVE_NORMAL: i32 = 1;
/// `THREAD_PRIORITY_NORMAL`.
pub const NORMAL: i32 = 0;

/// Calls of [`apply`] between two sets of a priority that did not change.
const RECHECK: u32 = 256;

/// 0: the environment decides ([`on_at_start`]); 1: off; 2: on.
static SET: AtomicU8 = AtomicU8::new(0);

/// The switch at start: on unless `0` (as the glue's `toggled!` reads it).
fn on_at_start() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_FEED_PRIO").map_or(true, |v| v.trim() != "0"))
}

/// Whether the card-feeding threads are raised now.
pub fn on() -> bool {
    match SET.load(Relaxed) {
        1 => false,
        2 => true,
        _ => on_at_start(),
    }
}

/// Sets the switch, from the glue's in-run A/B (each release).
pub fn set(on: bool) {
    SET.store(if on { 2 } else { 1 }, Relaxed);
}

/// [`level`]'s reading of `VICTORY_VK_FEED_PRIO_LEVEL`.
pub fn parse_level(v: Option<&str>) -> i32 {
    match v.map(str::trim).and_then(|s| s.parse::<i32>().ok()) {
        Some(p @ (1 | 2 | 15)) => p,
        _ => TIME_CRITICAL,
    }
}

/// The raised priority (`VICTORY_VK_FEED_PRIO_LEVEL`: 1, 2 or 15; default 15).
pub fn level() -> i32 {
    static L: OnceLock<i32> = OnceLock::new();
    *L.get_or_init(|| parse_level(std::env::var("VICTORY_VK_FEED_PRIO_LEVEL").ok().as_deref()))
}

/// The priority a feeding thread wants: `base`, or [`level`] when on (never
/// below `base`).
pub fn wanted(on: bool, base: i32) -> i32 {
    if on { level().max(base) } else { base }
}

thread_local! {
    /// The priority this thread was last set to here (`None`: never).
    static NOW: Cell<Option<i32>> = const { Cell::new(None) };
    /// Calls since the last set.
    static CALLS: Cell<u32> = const { Cell::new(0) };
}

/// At the top of a card-feeding thread's loop: its priority for the switch
/// now. `base` is the priority it has with the switch off.
pub fn apply(base: i32) {
    apply_when(on(), base);
}

/// [`apply`] for a helper whose locks the frame's threads share: raised with
/// `VICTORY_LOCK_CEILING`. `vk-arena-reset` spent 3.1 ms of every 27.7 ms
/// frame of the CPU-bound house on the critical path at normal priority, 0.3
/// of them running: off the processor inside `vkResetCommandPool` and
/// `vkBeginCommandBuffer` with the driver's lock held.
pub fn apply_shared(base: i32) {
    apply_when(victory_mem::ceiling::on(), base);
}

fn apply_when(on: bool, base: i32) {
    let want = wanted(on, base);
    let calls = CALLS.with(|c| {
        let n = c.get().wrapping_add(1);
        c.set(n);
        n
    });
    let now = NOW.with(Cell::get);
    if now == Some(want) && calls % RECHECK != 0 {
        return;
    }
    crate::set_current_thread_priority(want);
    NOW.with(|c| c.set(Some(want)));
    if now != Some(want) {
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            tracing::info!(
                thread = std::thread::current().name().unwrap_or("?"),
                priority = want,
                base,
                "vk: a card-feeding thread's priority (VICTORY_VK_FEED_PRIO, VICTORY_LOCK_CEILING; level {})",
                level()
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feed_prio_level_values() {
        assert_eq!(parse_level(None), 15);
        assert_eq!(parse_level(Some("15")), 15);
        assert_eq!(parse_level(Some(" 2 ")), 2);
        assert_eq!(parse_level(Some("1")), 1);
        assert_eq!(parse_level(Some("0")), 15);
        assert_eq!(parse_level(Some("7")), 15);
        assert_eq!(parse_level(Some("x")), 15);
    }

    #[test]
    fn feed_prio_wanted_never_lowers() {
        // Off: the base. On: the level, never below the base.
        assert_eq!(wanted(false, 2), 2);
        assert_eq!(wanted(false, NORMAL), NORMAL);
        assert_eq!(wanted(true, NORMAL), level().max(NORMAL));
        assert_eq!(wanted(true, TIME_CRITICAL), TIME_CRITICAL);
        assert!(wanted(true, ABOVE_NORMAL) >= ABOVE_NORMAL);
    }

    /// The switch's set and read, and `apply` off and on again on a plain
    /// thread (one test: both touch the process-wide switch).
    #[test]
    fn feed_prio_switch_and_apply() {
        set(false);
        assert!(!on());
        set(true);
        assert!(on());
        std::thread::spawn(|| {
            set(false);
            apply(NORMAL);
            assert_eq!(NOW.with(Cell::get), Some(NORMAL));
            set(true);
            apply(NORMAL);
            assert_eq!(NOW.with(Cell::get), Some(level().max(NORMAL)));
            set(false);
            apply(NORMAL);
            assert_eq!(NOW.with(Cell::get), Some(NORMAL));
        })
        .join()
        .unwrap();
        // Back to the environment's.
        SET.store(0, Relaxed);
        assert_eq!(on(), on_at_start());
    }
}
