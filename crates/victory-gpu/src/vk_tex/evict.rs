//! What the budget's pressure may do and when: ages, bursts, the order of
//! evictions, and the step budgets under pressure.

use super::*;

/// Frames a use stays "fresh" for a grow: the step asks `to_grow_among` for
/// textures used within this many frames of the policy's clock.
pub(crate) const GROW_WINDOW: u32 = 8;
/// Frames a texture must have been unused before a shrink may take its
/// levels (`pick_evictions`' `min_age`).
pub(crate) const EVICT_MIN_AGE: u32 = 120;
/// The pressure shrink picks its evictions at most this often (main 12-04).
pub(crate) const EVICT_PICK_MS: u64 = 50;

/// VRAM reclaim #5 (`VICTORY_VK_EVICT_BURST`, default on; `=0` off;
/// lap-flippable): while the card is at or over its budget
/// ([`BURST_FILL_PM`]), the pressure shrink takes textures unused for
/// [`BURST_MIN_AGE`] frames (not [`EVICT_MIN_AGE`]), begins up to
/// [`BURST_BEGIN_CAP`] swaps a step (not 6), and the over-budget step
/// budget is [`BURST_STEP_ITEMS`] items in [`BURST_STEP_MS`]. The 12-18
/// playtest sat at 104.5 % of its budget in cutscenes: 6 swaps a step of
/// 120-frame-old textures could not bring it down.
fn evict_burst_on() -> bool {
    crate::toggled!("VICTORY_VK_EVICT_BURST", on)
}

/// The fill (per mille of the budget) from which #5's burst runs.
pub(crate) const BURST_FILL_PM: u64 = 1000;
/// #5: the frames a texture must be unused for during a burst.
pub(crate) const BURST_MIN_AGE: u32 = 30;
/// #5: swaps one step may begin during a burst.
pub(crate) const BURST_BEGIN_CAP: usize = 24;
/// #5: the over-budget step budget during a burst.
pub(crate) const BURST_STEP_ITEMS: usize = 64;
pub(crate) const BURST_STEP_MS: u64 = 3;

/// The card's fill in per mille of its budget (0 without a figure).
pub(super) fn fill_pm(b: &victory_mem::Budget) -> u64 {
    b.device_usage
        .saturating_mul(1000)
        .checked_div(b.device_budget)
        .unwrap_or(0)
}

/// #5: whether this step runs the burst, at fill `fill`.
pub(super) fn burst_now(fill: u64) -> bool {
    fill >= BURST_FILL_PM && evict_burst_on()
}

/// VRAM reclaim #1 (`VICTORY_VK_EVICT_PREFER_FREE`, default on; `=0` off;
/// lap-flippable): the pressure shrink asks the policy for twice the bytes
/// it needs and begins first the shrinks whose old image gives memory back
/// to the driver (a dedicated image, or the last place of its block), then
/// the rest in the policy's order: a shrink that only makes a hole in a
/// shared block lowers nothing WDDM counts.
pub(super) fn evict_prefer_free_on() -> bool {
    crate::toggled!("VICTORY_VK_EVICT_PREFER_FREE", on)
}

/// #1: `q` with the entries whose `frees[i]` is set first, each group in
/// its order.
pub(super) fn prefer_freeing<T>(q: Vec<T>, frees: &[bool]) -> Vec<T> {
    let (mut first, mut rest) = (Vec::with_capacity(q.len()), Vec::new());
    for (i, e) in q.into_iter().enumerate() {
        if frees.get(i).copied().unwrap_or(false) {
            first.push(e);
        } else {
            rest.push(e);
        }
    }
    first.extend(rest);
    first
}

/// #1: pressure picks reordered, and the entries put first (all time).
pub(crate) static EVICT_PREFERRED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// #5: steps that ran the burst (all time).
pub(crate) static EVICT_BURSTS: AtomicU64 = AtomicU64::new(0);

/// The step budget for a title entry while the card is over its budget: at
/// most once every [`PRESSURE_STEP_EVERY_MS`], `VICTORY_VK_PRESSURE_STEP_ITEMS`
/// (32; 0: never) items in up to 1 ms, else `None` (the default step).
///
/// main 12-09 (run 1754): the old [`bake_flush`] stalls were also where most
/// of the pressure shrinks ran (1749: 80,936 superseded shrinks, 107k shrinks
/// in all; with the flush skipped: 14,560 and 32k, and the card ended 1 GB
/// further over its budget). The default step (4 items, 0.2 ms) spends its
/// items on phase 2 and the presence grows first, so the shrinks starve. This
/// gives the shrinks the same throughput as a steady trickle (≤ 1 ms every
/// 4 ms of entries, never a multi-ms stall).
pub(super) fn pressure_budget(t: &Textures) -> Option<StepBudget> {
    static ITEMS: OnceLock<usize> = OnceLock::new();
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    let items = *ITEMS.get_or_init(|| {
        std::env::var("VICTORY_VK_PRESSURE_STEP_ITEMS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(32)
    });
    if items == 0 {
        return None;
    }
    // Milliseconds since the first call, +1 so 0 means "never".
    let now = START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
        + 1;
    let last = LAST_MS.load(Relaxed);
    if last != 0 && now.saturating_sub(last) < PRESSURE_STEP_EVERY_MS {
        return None;
    }
    let card = t.card.get().filter(|c| c.pressure() > 0)?;
    if LAST_MS
        .compare_exchange(last, now, Relaxed, Relaxed)
        .is_err()
    {
        return None;
    }
    // VRAM reclaim #5: over the budget, a bigger step.
    let burst = burst_now(fill_pm(&card.reading().budget));
    Some(pressure_step_budget(items, burst))
}

/// [`pressure_budget`]'s budget: `items` in 1 ms, or #5's burst budget
/// (at least [`BURST_STEP_ITEMS`] in [`BURST_STEP_MS`]).
pub(super) fn pressure_step_budget(items: usize, burst: bool) -> StepBudget {
    let (max_items, ms) = if burst {
        (items.max(BURST_STEP_ITEMS), BURST_STEP_MS)
    } else {
        (items, 1)
    };
    StepBudget {
        max_items,
        max_time: Duration::from_millis(ms),
        max_grow_bytes: StepBudget::DEFAULT.max_grow_bytes,
    }
}

/// Frame pacing (12-10, run 1879): the swaps one residency step may begin
/// in its pressure and superseded phases (always capped since the Stage 0
/// cleanup, runs 2072..2089; `VICTORY_VK_RES_BEGIN_MAX`, default 6). The swaps a step queues
/// are begun together at its end (`flush_swaps`, on the title's submission
/// path) and the step's time limit is read only before each item, so a
/// pressure step (32 items every 4 ms) that took 32 superseded shrinks spent
/// 13-35 ms beginning them: the long frames' `resid` spikes. Superseded
/// shrinks came in bursts of thousands (the audit's pick), ~97% of all
/// shrinks at house-still; they are not urgent, and title entries run many
/// steps a frame.
pub(super) fn begin_cap() -> usize {
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("VICTORY_VK_RES_BEGIN_MAX")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(6)
    })
}

/// Pressure steps that [`calm`] paused (all time).
pub(crate) static CALM_SKIPS: AtomicU64 = AtomicU64::new(0);

/// Whether the pressure shrinks may run now ([`calm`]); logs a pause as it
/// begins.
pub(super) fn calm_allows(card: &dyn TexCard) -> bool {
    if !crate::toggled!("VICTORY_VK_RES_CALM") {
        return true;
    }
    // Both card calls before the calm's lock (no lock of ours over a card call).
    let b = card.reading().budget;
    let now = card.now_ms();
    let v = lock(&calm::CALM).may_shrink(now, b.device_usage, b.device_budget);
    match v {
        calm::Verdict::Shrink => true,
        calm::Verdict::Paused => false,
        calm::Verdict::PauseNow {
            freed,
            fell,
            shrinks,
        } => {
            tracing::info!(
                shrinks,
                freed_mb = freed >> 20,
                usage_fell_mb = fell >> 20,
                usage_mb = b.device_usage >> 20,
                budget_mb = b.device_budget >> 20,
                pause_ms = calm::PAUSE_MS,
                skips = CALM_SKIPS.load(Relaxed),
                "vk texture residency calm: pressure shrinks paused (they freed nothing the budget sees)"
            );
            false
        }
    }
}

/// How often a title entry may run the wider pressure step ([`pressure_budget`]).
const PRESSURE_STEP_EVERY_MS: u64 = 4;

/// The longest [`bake_flush`] so far, ms (its log line carries it).
pub(super) static BAKE_FLUSH_MAX_MS: AtomicU64 = AtomicU64::new(0);
