//! Wave D (`VICTORY_VK_TEX_GROW_PRIORITY`, off; `=1` / `on`): texture grows
//! get room ahead of the sparse pool, and the sparse pool's cold reclaim
//! backs off when what it frees comes straight back.
//!
//! Off by default since run 2422 (vice-city-drive, 12-19): no texture grow
//! was waiting there (`presence_backlog_max=0`, no active-grow candidates),
//! so the ceiling never dropped (`lowered=0`) and `swaps_grown=0` is not
//! the sparse pool starving textures; `grows_deferred_headroom` counts
//! steps with room 0 whether or not anything waits. And the first backoff
//! (the reclaim interval doubled up to 4 s even over the high mark) let the
//! sparse pool run 1 GB over the budget in the last lap (9 fps). The
//! interval now stretches only while the ceiling is lowered for textures.
//!
//! # Why (runs 2420/2421, 12-18, vice-city-drive; run 2420 mirror, 12-19)
//!
//! `swaps_grown=0` with `grows_deferred_headroom` ~215 a second: not one
//! texture grow ran. A grow needs usage under the **low** line (84 %), the
//! texture shrink starts over the **high** line (90 %), and the sparse pool
//! grows freely up to **high**: it backs every newly named page with a new
//! block until the card is over 90 % and only then recycles cold pages
//! ([`super::release`]'s `reclaim_cold`). So the pool always fills the band
//! between the lines and textures never see room; raising both lines
//! (94/90, run 2421) gave the sparse pool +0.4-0.6 GB and the textures
//! nothing. And the reclaim kept freeing 58-155 MB/s while dstorage
//! streamed the same scenes back in (`reback` on the release line).
//!
//! # How
//!
//! Three lines instead of two, as fractions of the budget:
//! - **grow line** `G = high - VICTORY_VK_TEX_GROW_MARGIN_PCT` (default 2):
//!   texture grows may take usage up to it ([`grow_room`], in place of
//!   `low - usage`). The shrink still starts over `high` and frees down to
//!   `low`, so `high - G` is the hysteresis against grow/shrink ping-pong.
//! - **sparse ceiling** `S = G - VICTORY_VK_TEX_GROW_RESERVE_PCT` (default
//!   3) while textures want room (a grow was deferred for room in the last
//!   [`WANT_MS`]): over `S` the sparse pool recycles cold pages instead of
//!   growing, and gives its emptied blocks back (cushion 4 MiB), so usage
//!   falls under `G` and the grows run. Otherwise its ceiling is `high`, as
//!   before.
//! - **backoff**: when at least [`THRASH_PCT`] % of what the reclaim took
//!   in the last window was named and backed again ([`note_reclaimed`],
//!   [`note_recalled`]), the reclaim is thrashing the pool's working set: its
//!   ceiling goes back to `high` for [`HOLD_MS`] (textures yield) and its
//!   interval doubles (up to 4 s), halving back once the window is calm.
//!
//! Everything here is atomics; the two callers (the texture step's grow
//! room, the release's reclaim) read it without a lock.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// A deferred grow keeps textures "wanting room" this long.
pub const WANT_MS: u64 = 2_000;
/// The thrash window.
pub const WINDOW_MS: u64 = 2_000;
/// Rebacks at least this share of the window's reclaimed pages: thrashing.
pub const THRASH_PCT: u64 = 50;
/// Under this share the backoff steps back down.
pub const CALM_PCT: u64 = 25;
/// The window must have reclaimed at least this many pages (16 MiB) to judge.
pub const MIN_PAGES: u64 = 256;
/// How long a thrash puts the sparse ceiling back at `high`.
pub const HOLD_MS: u64 = 10_000;
/// The most the reclaim interval doubles (250 ms << 4 = 4 s).
pub const MAX_LEVEL: u64 = 4;

/// The switch (read once): off unless `1` / `on`.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_TEX_GROW_PRIORITY").is_ok_and(|v| {
            let v = v.trim();
            v == "1" || v.eq_ignore_ascii_case("on")
        })
    })
}

/// (grow margin, sparse reserve) in fractions of the budget.
fn pcts() -> (f64, f64) {
    static P: OnceLock<(f64, f64)> = OnceLock::new();
    *P.get_or_init(|| {
        let pct = |k: &str, d: f64| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.trim().parse::<f64>().ok())
                .filter(|p| p.is_finite() && (0.0..=20.0).contains(p))
                .unwrap_or(d)
                / 100.0
        };
        (
            pct("VICTORY_VK_TEX_GROW_MARGIN_PCT", 2.0),
            pct("VICTORY_VK_TEX_GROW_RESERVE_PCT", 3.0),
        )
    })
}

/// The texture grow line under `marks` (fraction of the budget): `high`
/// minus the margin, never under `low`.
pub fn grow_line(marks: &victory_mem::Watermarks) -> f64 {
    grow_line_with(marks, pcts().0)
}

fn grow_line_with(marks: &victory_mem::Watermarks, margin: f64) -> f64 {
    (marks.high - margin).max(marks.low)
}

/// The sparse pool's ceiling under `marks` now (fraction of the budget):
/// `high`, or the grow line minus the reserve while textures want room and
/// the reclaim is not thrashing.
pub fn sparse_ceiling(marks: &victory_mem::Watermarks, now_ms: u64) -> f64 {
    if !on() || !wants_room(now_ms) || held(now_ms) {
        return marks.high;
    }
    let (margin, reserve) = pcts();
    (grow_line_with(marks, margin) - reserve).max(marks.low - reserve)
}

/// Bytes a texture grow may add now: the grow line minus usage (`on`), else
/// `room` as given (`low - usage`, `Budget::headroom`).
pub fn grow_room(b: &victory_mem::Budget, marks: &victory_mem::Watermarks, room: u64) -> u64 {
    if !on() || b.device_budget == 0 {
        return room;
    }
    let g = (grow_line(marks) * b.device_budget as f64).round() as u64;
    g.saturating_sub(b.device_usage).max(room)
}

/// Milliseconds since the first call (a monotonic clock).
pub fn now_ms() -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
        + 1
}

/// The last time a texture grow was deferred for room.
static WANT_AT: AtomicU64 = AtomicU64::new(0);
/// The thrash hold's end.
static HOLD_UNTIL: AtomicU64 = AtomicU64::new(0);
/// The reclaim interval's doubling.
static LEVEL: AtomicU64 = AtomicU64::new(0);
/// The window: its start, pages reclaimed in it, pages recalled in it.
static WIN: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Counters for the 10 s line: holds started, level ups, level downs, ticks
/// the ceiling was lowered for textures.
pub static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The texture step deferred a grow for room (victory-gpu `vk_tex`).
pub fn note_grow_deferred() {
    if !on() {
        return;
    }
    WANT_AT.store(now_ms(), Ordering::Relaxed);
}

/// Whether textures wanted room in the last [`WANT_MS`].
pub fn wants_room(now_ms: u64) -> bool {
    let at = WANT_AT.load(Ordering::Relaxed);
    at != 0 && now_ms.saturating_sub(at) <= WANT_MS
}

fn held(now_ms: u64) -> bool {
    now_ms < HOLD_UNTIL.load(Ordering::Relaxed)
}

/// Whether the reclaim's last look had the ceiling lowered for textures
/// (the sparse pool's cushion then drops to 4 MiB, so emptied blocks go
/// back to WDDM: `sparse::pressure_cushion_pages`).
static LOWERED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The reclaim's ceiling is lowered now (or not).
pub fn set_lowered(on: bool) {
    LOWERED.store(on, Ordering::Relaxed);
}

/// Whether the reclaim lowered the sparse ceiling at its last look.
pub fn lowered() -> bool {
    LOWERED.load(Ordering::Relaxed)
}

/// The reclaim took `pages` backings.
pub fn note_reclaimed(pages: u64) {
    if pages > 0 {
        WIN[1].fetch_add(pages, Ordering::Relaxed);
    }
}

/// `pages` reclaimed within the last 600 frames were named and backed again.
pub fn note_recalled(pages: u64) {
    if pages > 0 {
        WIN[2].fetch_add(pages, Ordering::Relaxed);
    }
}

/// What the window says (pure, for tests): the new level and whether a hold
/// starts.
pub fn judge(level: u64, reclaimed: u64, recalled: u64) -> (u64, bool) {
    if reclaimed < MIN_PAGES {
        return (level.saturating_sub(1), false);
    }
    let pct = recalled * 100 / reclaimed;
    if pct >= THRASH_PCT {
        ((level + 1).min(MAX_LEVEL), true)
    } else if pct < CALM_PCT {
        (level.saturating_sub(1), false)
    } else {
        (level, false)
    }
}

/// Closes the window when it is [`WINDOW_MS`] old (any thread; one wins).
pub fn tick(now_ms: u64) {
    if !on() {
        return;
    }
    let start = WIN[0].load(Ordering::Relaxed);
    if now_ms.saturating_sub(start) < WINDOW_MS
        || WIN[0]
            .compare_exchange(start, now_ms, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    let reclaimed = WIN[1].swap(0, Ordering::Relaxed);
    let recalled = WIN[2].swap(0, Ordering::Relaxed);
    let old = LEVEL.load(Ordering::Relaxed);
    let (level, hold) = judge(old, reclaimed, recalled);
    LEVEL.store(level, Ordering::Relaxed);
    if level > old {
        STATS[1].fetch_add(1, Ordering::Relaxed);
    } else if level < old {
        STATS[2].fetch_add(1, Ordering::Relaxed);
    }
    if hold {
        HOLD_UNTIL.store(now_ms + HOLD_MS, Ordering::Relaxed);
        STATS[0].fetch_add(1, Ordering::Relaxed);
    }
}

/// The reclaim's interval now: `base_ms` doubled per backoff level, only
/// while the ceiling is lowered for textures. Over the high mark the reclaim
/// keeps its pace whatever the backoff says (run 2422: a 4 s interval there
/// let the pool run 1 GB over the budget).
pub fn interval_ms(base_ms: u64) -> u64 {
    if !on() || !lowered() {
        return base_ms;
    }
    base_ms << LEVEL.load(Ordering::Relaxed).min(MAX_LEVEL)
}

/// `on want= hold= level= holds= ups= downs= lowered=` for the 10 s line.
pub fn report() -> String {
    let now = now_ms();
    format!(
        "{} want={} low_now={} hold={} level={} holds={} ups={} downs={} lowered={}",
        if on() { "on" } else { "off" },
        u8::from(wants_room(now)),
        u8::from(lowered()),
        u8::from(held(now)),
        LEVEL.load(Ordering::Relaxed),
        STATS[0].load(Ordering::Relaxed),
        STATS[1].load(Ordering::Relaxed),
        STATS[2].load(Ordering::Relaxed),
        STATS[3].load(Ordering::Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const M: victory_mem::Watermarks = victory_mem::Watermarks {
        high: 0.90,
        low: 0.84,
    };

    #[test]
    fn vk_cpu_wave_d_grow_line_sits_between_the_watermarks() {
        assert!((grow_line_with(&M, 0.02) - 0.88).abs() < 1e-9);
        // Never under `low` (a huge margin keeps the old rule).
        assert!((grow_line_with(&M, 0.5) - 0.84).abs() < 1e-9);
    }

    #[test]
    fn vk_cpu_wave_d_backoff_climbs_on_thrash_and_calms_down() {
        // Too little reclaimed to judge: step down, no hold.
        assert_eq!(judge(2, 100, 100), (1, false));
        // Thrash: up, and a hold.
        assert_eq!(judge(0, 1000, 600), (1, true));
        assert_eq!(judge(MAX_LEVEL, 1000, 900), (MAX_LEVEL, true), "capped");
        // In between: stays.
        assert_eq!(judge(2, 1000, 300), (2, false));
        // Calm: down.
        assert_eq!(judge(2, 1000, 100), (1, false));
        assert_eq!(judge(0, 1000, 0), (0, false));
    }

    #[test]
    fn vk_cpu_wave_d_grow_room_is_the_grow_line_minus_usage() {
        let b = victory_mem::Budget {
            device_budget: 1000,
            device_usage: 860,
            ..Default::default()
        };
        if on() {
            // 88 % of 1000 = 880: 20 bytes of room where `low` gave none.
            assert_eq!(grow_room(&b, &M, 0), 20);
            // Never less than the old room.
            assert_eq!(grow_room(&b, &M, 50), 50);
        } else {
            assert_eq!(grow_room(&b, &M, 7), 7);
        }
        let none = victory_mem::Budget::default();
        assert_eq!(grow_room(&none, &M, u64::MAX), u64::MAX, "no budget figure");
    }
}
