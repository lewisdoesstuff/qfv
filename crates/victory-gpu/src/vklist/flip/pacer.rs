//! The flip's frame-rate cap (`VICTORY_FPS_LIMIT`, alias `VICTORY_MAX_FPS`)
//! and the `VICTORY_VSYNC` switch's parser.
//!
//! The cap is off unless asked for, and then costs one atomic load per
//! present ([`pace`]). It paces on the thread that presents, right after
//! `Backend::present` returned a queued flip: the title's recording threads
//! feel it only through the usual back-pressure (the present waits for the
//! flip two frames back), nothing else is stalled. A frame that overran its
//! slot by more than a whole interval restarts the schedule instead of
//! running a burst to catch up.
//!
//! The wait is a hybrid: a sleep until [`SPIN`] before the deadline (the
//! process already asks for 1 ms timers; [`begin_fine_timer`] asks once more
//! if the cap is on), then a spin on the clock for the rest, so the frame
//! ends within a few microseconds of its slot instead of a timer tick.
//!
//! `VICTORY_BENCH` always wins: a benchmark is never capped.

use std::sync::Mutex;
use std::time::{Duration, Instant};

/// The sleep stops this long before the deadline; the clock is spun on from
/// there.
const SPIN: Duration = Duration::from_micros(1500);
/// The caps taken: below one frame a second or above one a millisecond is
/// a typo.
const MIN_FPS: f64 = 1.0;
const MAX_FPS: f64 = 1000.0;

/// `VICTORY_VSYNC` (read once by the caller): `1`, `true`, `on` or `yes`
/// wait for the display's vertical blank; anything else, and unset, do not
/// (the default as it always was).
pub(super) fn vsync_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let v = v.trim();
        ["1", "true", "on", "yes"]
            .iter()
            .any(|on| v.eq_ignore_ascii_case(on))
    })
}

/// A cap in frames per second from an environment value: `None` for unset,
/// `0`, a number out of range, or text.
pub(super) fn fps_from(value: Option<&str>) -> Option<f64> {
    let fps: f64 = value?.trim().parse().ok()?;
    (fps.is_finite() && (MIN_FPS..=MAX_FPS).contains(&fps)).then_some(fps)
}

/// What the environment asks of the pacer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Choice {
    /// No cap.
    Off,
    /// A cap in frames per second, named by `variable`.
    Cap { fps: f64, variable: &'static str },
    /// A cap was asked for next to `VICTORY_BENCH`: ignored.
    BenchBypass { fps: f64, variable: &'static str },
}

/// The choice from the values of `VICTORY_FPS_LIMIT`, `VICTORY_MAX_FPS`
/// (used only if the first is unset or not a cap) and whether
/// `VICTORY_BENCH` is set.
pub(super) fn choose(limit: Option<&str>, alias: Option<&str>, bench: bool) -> Choice {
    let asked = fps_from(limit)
        .map(|fps| (fps, "VICTORY_FPS_LIMIT"))
        .or_else(|| fps_from(alias).map(|fps| (fps, "VICTORY_MAX_FPS")));
    match asked {
        None => Choice::Off,
        Some((fps, variable)) if bench => Choice::BenchBypass { fps, variable },
        Some((fps, variable)) => Choice::Cap { fps, variable },
    }
}

/// The schedule of a cap: when each frame should end.
#[derive(Debug)]
pub(super) struct FramePacer {
    interval: Duration,
    /// When the frame being paced should end; `None` before the first.
    next: Option<Instant>,
}

impl FramePacer {
    pub(super) fn new(fps: f64) -> Self {
        Self {
            interval: Duration::from_secs_f64(1.0 / fps.clamp(MIN_FPS, MAX_FPS)),
            next: None,
        }
    }

    pub(super) fn interval(&self) -> Duration {
        self.interval
    }

    /// A frame's present returned at `now`: the instant to wait for, if its
    /// slot has not ended yet, and the schedule moved on.
    ///
    /// The first frame is never held. A frame that ends late by under an
    /// interval keeps the grid (the next one is shorter, to catch up); one
    /// that is later than that restarts it from `now`, so a hitch is not
    /// followed by a burst.
    pub(super) fn deadline(&mut self, now: Instant) -> Option<Instant> {
        let Some(slot) = self.next else {
            self.next = Some(now + self.interval);
            return None;
        };
        if now < slot {
            self.next = Some(slot + self.interval);
            Some(slot)
        } else if now - slot > self.interval {
            self.next = Some(now + self.interval);
            None
        } else {
            self.next = Some(slot + self.interval);
            None
        }
    }
}

/// Waits until `deadline`: a sleep that ends [`SPIN`] early, then the clock.
pub(super) fn wait_until(deadline: Instant) {
    let now = Instant::now();
    if let Some(sleep) = deadline
        .checked_duration_since(now)
        .and_then(|d| d.checked_sub(SPIN))
    {
        std::thread::sleep(sleep);
    }
    while Instant::now() < deadline {
        std::hint::spin_loop();
    }
}

/// `timeBeginPeriod(1)`, loaded by name so the crate needs no multimedia
/// import; it counts, and the process holds it to its end.
#[cfg(windows)]
fn begin_fine_timer() {
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    let name: Vec<u16> = "winmm.dll\0".encode_utf16().collect();
    // SAFETY: a system library by name; the symbol has this signature.
    unsafe {
        let lib = LoadLibraryW(name.as_ptr());
        if lib.is_null() {
            return;
        }
        if let Some(f) = GetProcAddress(lib, c"timeBeginPeriod".as_ptr().cast()) {
            let f: unsafe extern "system" fn(u32) -> u32 = std::mem::transmute(f);
            f(1);
        }
    }
}

#[cfg(not(windows))]
fn begin_fine_timer() {}

/// The process's pacer: `None` inside when no cap is on, mutable live by the
/// in-game menu (`set_fps_limit`).
static PACER: Mutex<Option<FramePacer>> = Mutex::new(None);
static PACER_INIT: std::sync::Once = std::sync::Once::new();
static LIVE_FPS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

fn ensure_init() {
    PACER_INIT.call_once(|| {
        let var = |k: &str| std::env::var(k).ok();
        let bench = std::env::var_os("VICTORY_BENCH").is_some();
        match choose(
            var("VICTORY_FPS_LIMIT").as_deref(),
            var("VICTORY_MAX_FPS").as_deref(),
            bench,
        ) {
            Choice::Off => {}
            Choice::BenchBypass { fps, variable } => {
                tracing::info!(
                    fps,
                    "vk: frame rate cap ({variable}) ignored: VICTORY_BENCH is set, benchmarks are never capped"
                );
            }
            Choice::Cap { fps, variable } => {
                begin_fine_timer();
                tracing::info!(
                    interval_us = FramePacer::new(fps).interval().as_micros() as u64,
                    "vk: frame rate cap enabled ({variable}={fps})"
                );
                LIVE_FPS.store(
                    (fps.round() as u32).clamp(1, 1000),
                    std::sync::atomic::Ordering::Relaxed,
                );
                *PACER.lock().unwrap_or_else(|e| e.into_inner()) = Some(FramePacer::new(fps));
            }
        }
    });
}

/// Current live frame-rate cap in FPS (`0` = uncapped).
pub(crate) fn current_fps_limit() -> u32 {
    ensure_init();
    LIVE_FPS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Changes the frame-rate cap live (`0` = unlimited / uncapped).
pub(crate) fn set_fps_limit(fps: u32) {
    ensure_init();
    if fps == 0 {
        LIVE_FPS.store(0, std::sync::atomic::Ordering::Relaxed);
        *PACER.lock().unwrap_or_else(|e| e.into_inner()) = None;
        tracing::info!("vk: live frame rate cap disabled (unlimited)");
    } else {
        let clamped = fps.clamp(1, 1000);
        begin_fine_timer();
        LIVE_FPS.store(clamped, std::sync::atomic::Ordering::Relaxed);
        *PACER.lock().unwrap_or_else(|e| e.into_inner()) =
            Some(FramePacer::new(f64::from(clamped)));
        tracing::info!(fps = clamped, "vk: live frame rate cap set");
    }
}

/// Holds the calling thread to the cap after a flip was queued; returns at
/// once if no cap is on.
pub(super) fn pace() {
    ensure_init();
    if LIVE_FPS.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        return;
    }
    // The schedule moves under the lock; the wait is outside it.
    let deadline = {
        let mut g = PACER.lock().unwrap_or_else(|e| e.into_inner());
        g.as_mut().and_then(|p| p.deadline(Instant::now()))
    };
    if let Some(deadline) = deadline {
        wait_until(deadline);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vsync_is_off_unless_asked_for() {
        assert!(!vsync_from(None));
        for off in ["", "0", "false", "off", "no", "garbage", " 0 "] {
            assert!(!vsync_from(Some(off)), "{off:?}");
        }
        for on in ["1", "true", "TRUE", "on", "On", " 1 ", "yes"] {
            assert!(vsync_from(Some(on)), "{on:?}");
        }
    }

    #[test]
    fn caps_parse_and_bad_ones_are_off() {
        assert_eq!(fps_from(Some("60")), Some(60.0));
        assert_eq!(fps_from(Some(" 48 ")), Some(48.0));
        assert_eq!(fps_from(Some("59.94")), Some(59.94));
        for off in [
            None,
            Some(""),
            Some("0"),
            Some("-5"),
            Some("abc"),
            Some("NaN"),
            Some("inf"),
            Some("0.5"),
            Some("5000"),
        ] {
            assert_eq!(fps_from(off), None, "{off:?}");
        }
    }

    #[test]
    fn the_alias_is_a_fallback_and_the_bench_wins() {
        assert_eq!(choose(None, None, false), Choice::Off);
        assert_eq!(choose(Some("0"), None, false), Choice::Off);
        assert_eq!(
            choose(Some("40"), Some("60"), false),
            Choice::Cap {
                fps: 40.0,
                variable: "VICTORY_FPS_LIMIT"
            }
        );
        assert_eq!(
            choose(None, Some("30"), false),
            Choice::Cap {
                fps: 30.0,
                variable: "VICTORY_MAX_FPS"
            }
        );
        // An unusable first value falls through to the alias.
        assert_eq!(
            choose(Some("x"), Some("30"), false),
            Choice::Cap {
                fps: 30.0,
                variable: "VICTORY_MAX_FPS"
            }
        );
        assert_eq!(
            choose(Some("30"), None, true),
            Choice::BenchBypass {
                fps: 30.0,
                variable: "VICTORY_FPS_LIMIT"
            }
        );
        // Nothing asked: the bench changes nothing.
        assert_eq!(choose(None, None, true), Choice::Off);
    }

    #[test]
    fn intervals_follow_the_rate() {
        let us = |fps| FramePacer::new(fps).interval().as_micros();
        assert_eq!(us(30.0), 33_333);
        assert_eq!(us(40.0), 25_000);
        assert_eq!(us(60.0), 16_666);
        assert_eq!(us(120.0), 8_333);
    }

    #[test]
    fn the_first_frame_is_not_held_and_the_next_waits_out_its_slot() {
        let t0 = Instant::now();
        let mut p = FramePacer::new(40.0);
        assert_eq!(p.deadline(t0), None);
        // A quick frame waits for the slot that began at the first return.
        let quick = t0 + Duration::from_millis(5);
        assert_eq!(p.deadline(quick), Some(t0 + Duration::from_millis(25)));
        // And the one after, from the grid, not from when the wait ended.
        let after = t0 + Duration::from_millis(26);
        assert_eq!(p.deadline(after), Some(t0 + Duration::from_millis(50)));
    }

    #[test]
    fn a_small_overrun_keeps_the_grid_and_a_big_one_restarts_it() {
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        let mut p = FramePacer::new(40.0); // 25 ms
        assert_eq!(p.deadline(t0), None);
        // 10 ms late (under an interval): no wait; the grid stays, so the
        // next frame (slot 50 ms) is held to it.
        assert_eq!(p.deadline(t0 + ms(35)), None);
        assert_eq!(p.deadline(t0 + ms(40)), Some(t0 + ms(50)));
        // A 200 ms hitch (more than an interval late): no catch-up burst;
        // the schedule starts again from where it ended.
        assert_eq!(p.deadline(t0 + ms(250)), None);
        assert_eq!(p.deadline(t0 + ms(252)), Some(t0 + ms(275)));
    }

    #[test]
    fn the_wait_ends_at_the_deadline() {
        let start = Instant::now();
        let deadline = start + Duration::from_millis(8);
        wait_until(deadline);
        assert!(Instant::now() >= deadline);
        // A deadline that has passed returns at once.
        let t = Instant::now();
        wait_until(start);
        assert!(t.elapsed() < Duration::from_millis(5));
    }
}
