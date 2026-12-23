//! How much the kept side may hold, and how it gives way under pressure.

use super::*;

// ---- the kept textures --------------------------------------------------------

/// The kept side's cap (`VICTORY_VK_KEPT_MIPS_MB`, default 1536; 256 on
/// tight-VRAM cards <= 13 GiB).
pub(super) fn kept_cap() -> u64 {
    static ENV: OnceLock<Option<u64>> = OnceLock::new();
    let env = *ENV.get_or_init(|| {
        std::env::var("VICTORY_VK_KEPT_MIPS_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
    });
    let default_mb = if victory_vk::mem::tight_vram() {
        256
    } else {
        1536
    };
    env.unwrap_or(default_mb) << 20
}

/// Auto-trim kept textures when VRAM residency pressure fires
/// (`VICTORY_VK_KEPT_MIPS_AUTO_TRIM`, default on; `=0` off).
fn auto_trim_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("VICTORY_VK_KEPT_MIPS_AUTO_TRIM").is_ok_and(|v| v.trim() == "0")
    })
}

/// Dynamic effective cap lowered under VRAM pressure (bounded by `kept_cap()`).
static KEPT_DYNAMIC_CAP: AtomicU64 = AtomicU64::new(u64::MAX);
static KEPT_TRIM_LAST_MS: AtomicU64 = AtomicU64::new(0);

pub(super) const KEPT_TRIM_FLOOR_BYTES: u64 = 512 << 20;
const KEPT_TRIM_STEP_DOWN: u64 = 256 << 20;
const KEPT_TRIM_STEP_UP: u64 = 64 << 20;
const KEPT_TRIM_INTERVAL_MS: u64 = 500;

/// Before allocating RR history, drop only unused handles. Their images
/// still pass through normal retirement and quarantine. The pressure policy
/// can regrow the cache after the switch.
pub(crate) fn reserve_rr() {
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| {
        if !auto_trim_on()
            || std::env::var("VICTORY_DLSS_RR_PRETRIM").is_ok_and(|v| v.trim() == "0")
        {
            return;
        }
        with_mips(|m| {
            let before = m.store.kept_bytes;
            let cap = effective_kept_cap().min(256 << 20);
            KEPT_DYNAMIC_CAP.fetch_min(cap, Relaxed);
            m.store.trim(cap);
            tracing::info!(
                before_mb = before >> 20,
                after_mb = m.store.kept_bytes >> 20,
                "DLSS RR: trimmed idle mip handles before initialization"
            );
        });
    });
}

pub(super) fn effective_kept_cap() -> u64 {
    let max_cap = kept_cap();
    if auto_trim_on() {
        max_cap.min(KEPT_DYNAMIC_CAP.load(Relaxed))
    } else {
        max_cap
    }
}

/// Wave 11B: `VICTORY_VK_KEPT_TRIM_GENTLE` (default on; `0`: the trim of
/// fd3c13797, [`next_kept_cap`]). Run 2034 (house pan): one tick under
/// pressure took `pressure.max(256 MiB)` off (~917 MiB at once, the whole gap
/// between the residency watermarks), kept fell 1536 -> 571 MB, the title
/// read its levels again (disk 1.9 -> 3.8 GB a segment) and `dstorage` took
/// 11-26 ms a frame more. Gentle: [`KEPT_TRIM_GENTLE_STEP`] a tick, not
/// under [`KEPT_TRIM_GENTLE_FLOOR`] unless the pressure has held for
/// [`KEPT_TRIM_PERSIST_TICKS`] ticks in a row (then [`KEPT_TRIM_FLOOR_BYTES`]).
/// Lap-flippable.
fn kept_trim_gentle_on() -> bool {
    crate::toggled!("VICTORY_VK_KEPT_TRIM_GENTLE", on)
}

/// The gentle trim's step down a tick under pressure.
const KEPT_TRIM_GENTLE_STEP: u64 = 128 << 20;
/// The gentle trim's floor while the pressure is a blip.
const KEPT_TRIM_GENTLE_FLOOR: u64 = 768 << 20;
/// Ticks under pressure in a row (500 ms each) before the gentle trim may go
/// under [`KEPT_TRIM_GENTLE_FLOOR`].
pub(super) const KEPT_TRIM_PERSIST_TICKS: u32 = 6;
/// Ticks under pressure in a row so far (0 after a tick without).
static KEPT_TRIM_PRESSURED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// [`next_kept_cap`] with the gentle trim: `pressured` is the number of
/// ticks in a row under pressure, this one included.
pub(super) fn next_kept_cap_gentle(
    cur_cap: u64,
    max_cap: u64,
    kept_bytes: u64,
    pressure_bytes: u64,
    pressured: u32,
) -> u64 {
    if pressure_bytes == 0 {
        return next_kept_cap(cur_cap, max_cap, kept_bytes, 0);
    }
    let floor = max_cap.min(if pressured >= KEPT_TRIM_PERSIST_TICKS {
        KEPT_TRIM_FLOOR_BYTES
    } else {
        KEPT_TRIM_GENTLE_FLOOR
    });
    let base = cur_cap.min(max_cap).min(kept_bytes);
    base.saturating_sub(KEPT_TRIM_GENTLE_STEP).max(floor)
}

/// Wave 27B (`VICTORY_VK_W27B_DS_OPT`, default on; `=0`: c516f87a4's trim):
/// the kept side under pressure that is not acute. Runs 2106/2110/2116
/// (house-pan, Series X): usage sat just over the high watermark (~13.55 of
/// a 15.0 GB budget) for minutes, so the residency step's eviction ran dry
/// again and again and each time trimmed the kept side; the gentle trim's
/// "pressure held for 6 ticks in a row" counted triggers since the last tick
/// with no pressure at all, which never came, so the cap reached 512 MiB and
/// stayed there. Usage did not fall (residency grows took the bytes), but
/// the title read its levels again: mip reads 0.2-0.45 -> 2.1-2.6 GB a 10 s,
/// `dstorage` +27 thread-ms a frame, house-fast p50 +3-4 ms. Here: a trim
/// while usage is under the acute line (94% of the budget) stops at
/// [`W27B_HELD_FLOOR`] (never under the cap it found), which fits in the
/// band between the high watermark and the acute line; acute pressure trims
/// as before; and "in a row" means triggers less than [`W27B_ROW_GAP_MS`]
/// apart. Read once at start, not by lap: the cap's state carries across
/// laps.
pub(super) fn w27b_trim_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_VK_W27B_DS_OPT").is_none_or(|v| v != "0");
        tracing::info!(
            on,
            "mips: W27B kept trim (non-acute pressure holds the kept cap at 1 GiB)"
        );
        on
    })
}

/// The kept cap a non-acute trim stops at (bounded by `kept_cap()`).
pub(super) const W27B_HELD_FLOOR: u64 = 1024 << 20;
/// Triggers further apart than this are not "in a row".
const W27B_ROW_GAP_MS: u64 = 2 * KEPT_TRIM_INTERVAL_MS;
/// The last trim trigger (ms, the card clock's), for [`W27B_ROW_GAP_MS`].
static KEPT_TRIM_LAST_TRIGGER_MS: AtomicU64 = AtomicU64::new(0);
/// Since start: trims the held floor stopped short, and acute trims.
pub(super) static W27B_HELD: AtomicU64 = AtomicU64::new(0);
pub(super) static W27B_ACUTE: AtomicU64 = AtomicU64::new(0);

/// [`next_kept_cap_gentle`] with Wave 27B's held floor: under pressure that
/// is not `acute`, the cap does not go under `min(W27B_HELD_FLOOR, cur_cap)`.
/// Returns the cap and whether the floor held it up.
pub(super) fn next_kept_cap_w27b(
    cur_cap: u64,
    max_cap: u64,
    kept_bytes: u64,
    pressure_bytes: u64,
    pressured: u32,
    acute: bool,
) -> (u64, bool) {
    let gentle = next_kept_cap_gentle(cur_cap, max_cap, kept_bytes, pressure_bytes, pressured);
    if pressure_bytes == 0 || acute {
        return (gentle, false);
    }
    let held = max_cap.min(W27B_HELD_FLOOR).min(cur_cap.min(max_cap));
    (gentle.max(held), gentle < held)
}

/// W4 (`VICTORY_VK_KEPT_GROW_HOLD`, on; `=0`: the cap grows back to
/// [`kept_cap()`] after every trim, as before): once VRAM pressure has
/// trimmed the kept side, the cap grows back only to
/// [`kept_ceiling_after_pressure`] (Wave 27B's held floor), never to the
/// full cap again.
///
/// **Why.** 4K `dock-walk` (runs 2420 / 2423, 33df421ed / 955908b8a): the
/// cap saw-toothed 1024 -> 1536 -> 1024 MiB all run. Each climb (64 MiB a
/// 500 ms tick with no pressure) filled the card to the residency high
/// watermark (13.85 of 15.1 GB); the title's own allocations then pushed
/// WDDM to page, the process committed +1.2 GB and took 21-23 k page
/// faults a second (4-6 k otherwise), the card idled 4.1 ms a frame behind
/// the starved CPU (1.8-1.9 otherwise), and that lap's seg1 ran 34.2-35.1
/// ms against 32.5-33.0 for a lap the cap stayed at 1 GiB; then the
/// pressure trimmed it back to 1 GiB, which is what the kept side holds
/// between climbs anyway. A card that never feels pressure keeps the
/// full cap.
fn kept_grow_hold_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_VK_KEPT_GROW_HOLD").is_none_or(|v| v != "0");
        tracing::info!(
            on,
            "mips: W4 kept grow hold (after VRAM pressure the kept cap regrows to 1 GiB at most)"
        );
        on
    })
}

/// The most the kept cap grows back to (bytes; `u64::MAX` until the first
/// pressure under [`kept_grow_hold_on`]).
static KEPT_CEILING: AtomicU64 = AtomicU64::new(u64::MAX);

/// [`KEPT_CEILING`] once the pressure has come: the held floor (never over
/// the cap).
pub(super) fn kept_ceiling_after_pressure(max_cap: u64) -> u64 {
    max_cap.min(W27B_HELD_FLOOR)
}

pub(super) fn next_kept_cap(
    cur_cap: u64,
    max_cap: u64,
    kept_bytes: u64,
    pressure_bytes: u64,
) -> u64 {
    let floor = max_cap.min(KEPT_TRIM_FLOOR_BYTES);
    if pressure_bytes > 0 {
        let base = cur_cap.min(max_cap).min(kept_bytes);
        base.saturating_sub(pressure_bytes.max(KEPT_TRIM_STEP_DOWN))
            .max(floor)
    } else {
        cur_cap
            .min(max_cap)
            .saturating_add(KEPT_TRIM_STEP_UP)
            .min(max_cap)
    }
}

/// VRAM reclaim #2 (`VICTORY_VK_KEPT_PEAK_TRIM`, default on; `=0` off;
/// lap-flippable): the 12-18 playtest peaked at 104.5 % of its budget in
/// cutscenes with the kept side held at its 512 MiB-1 GiB floor (W27B: a
/// lower floor in steady play made the title read its levels again). Only
/// at the peak, at or over [`PEAK_FILL_PM`] of the budget (or
/// [`PEAK_EXHAUSTED_FILL_PM`] with the pressure shrinks run dry), the trim
/// may take the kept cap down to [`PEAK_FLOOR`], and to 0 once it is there
/// and the card is still over. Below those lines nothing changes.
fn peak_trim_on() -> bool {
    crate::toggled!("VICTORY_VK_KEPT_PEAK_TRIM", on)
}

/// The fill (per mille of the budget) of #2's peak.
pub(crate) const PEAK_FILL_PM: u64 = 1000;
/// The fill of #2's peak when the pressure shrinks ran dry.
pub(crate) const PEAK_EXHAUSTED_FILL_PM: u64 = 980;
/// The kept cap a peak trim stops at first.
pub(crate) const PEAK_FLOOR: u64 = 64 << 20;
/// Peak trims since the start.
pub(super) static PEAK_TRIMS: AtomicU64 = AtomicU64::new(0);

/// #2: the kept cap after a tick at the peak (`None`: not at the peak; the
/// usual trim decides). `fill_pm` is the card's fill, `exhausted` whether
/// the pressure shrinks ran dry. Never above `cur_cap`.
pub(super) fn next_kept_cap_peak(
    cur_cap: u64,
    max_cap: u64,
    kept_bytes: u64,
    pressure_bytes: u64,
    fill_pm: u64,
    exhausted: bool,
) -> Option<u64> {
    if pressure_bytes == 0 {
        return None;
    }
    let over = fill_pm >= PEAK_FILL_PM;
    if !over && !(exhausted && fill_pm >= PEAK_EXHAUSTED_FILL_PM) {
        return None;
    }
    let cur = cur_cap.min(max_cap);
    let floor = if over && cur <= PEAK_FLOOR {
        0
    } else {
        PEAK_FLOOR.min(max_cap)
    };
    let base = cur.min(kept_bytes);
    Some(
        base.saturating_sub(pressure_bytes.max(KEPT_TRIM_STEP_DOWN))
            .max(floor)
            .min(cur),
    )
}

/// Called from `residency_step` with current VRAM pressure: sheds cold LRU kept
/// textures when VRAM crosses `RES_HIGH` so `canal-fast` teleports don't stall
/// in panic reclaim, then recovers back toward `kept_cap()` once pressure clears.
/// `fill_pm` is the card's fill (per mille of its budget) and `exhausted`
/// whether the pressure shrinks ran dry, for #2's peak trim.
pub(crate) fn note_vram_pressure_at(
    pressure_bytes: u64,
    now_ms: u64,
    acute: bool,
    fill_pm: u64,
    exhausted: bool,
) {
    if !auto_trim_on() {
        return;
    }
    let w27b = w27b_trim_on();
    let last = KEPT_TRIM_LAST_MS.load(Relaxed);
    if last != 0 && now_ms.saturating_sub(last) < KEPT_TRIM_INTERVAL_MS {
        return;
    }
    if KEPT_TRIM_LAST_MS
        .compare_exchange(last, now_ms.max(1), Relaxed, Relaxed)
        .is_err()
    {
        return;
    }
    let max_cap = kept_cap();
    let cur = KEPT_DYNAMIC_CAP.load(Relaxed).min(max_cap);
    if pressure_bytes == 0 {
        KEPT_TRIM_PRESSURED.store(0, Relaxed);
        let grow_to = max_cap.min(KEPT_CEILING.load(Relaxed));
        if cur < grow_to {
            let next = next_kept_cap(cur, grow_to, 0, 0);
            KEPT_DYNAMIC_CAP.store(next, Relaxed);
        }
        return;
    }
    if w27b && kept_grow_hold_on() {
        // W4: past the first pressure the cap grows back to the held floor
        // at most (see `kept_grow_hold_on`).
        KEPT_CEILING.fetch_min(kept_ceiling_after_pressure(max_cap), Relaxed);
    }
    // W27B: a trigger long after the last one starts a new row.
    let last_trigger = KEPT_TRIM_LAST_TRIGGER_MS.swap(now_ms.max(1), Relaxed);
    if w27b && last_trigger != 0 && now_ms.saturating_sub(last_trigger) > W27B_ROW_GAP_MS {
        KEPT_TRIM_PRESSURED.store(0, Relaxed);
    }
    let pressured = KEPT_TRIM_PRESSURED.fetch_add(1, Relaxed).saturating_add(1);
    let gentle = kept_trim_gentle_on();
    if w27b && acute {
        W27B_ACUTE.fetch_add(1, Relaxed);
    }
    with_mips(|m| {
        let peak = if peak_trim_on() {
            next_kept_cap_peak(
                cur,
                max_cap,
                m.store.kept_bytes,
                pressure_bytes,
                fill_pm,
                exhausted,
            )
        } else {
            None
        };
        let next = if let Some(next) = peak {
            PEAK_TRIMS.fetch_add(1, Relaxed);
            next
        } else if w27b {
            let (next, held) = next_kept_cap_w27b(
                cur,
                max_cap,
                m.store.kept_bytes,
                pressure_bytes,
                pressured,
                acute,
            );
            if held {
                W27B_HELD.fetch_add(1, Relaxed);
            }
            next
        } else if gentle {
            next_kept_cap_gentle(cur, max_cap, m.store.kept_bytes, pressure_bytes, pressured)
        } else {
            next_kept_cap(cur, max_cap, m.store.kept_bytes, pressure_bytes)
        };
        KEPT_DYNAMIC_CAP.store(next, Relaxed);
        m.store.trim(next);
    });
}
