//! Frame pacing: the title sets a frame interval and waits for each frame
//! to begin. Ours is a clock started by the first interval set, ticking
//! once per interval; the token is the frame number. Each event kind
//! (origin, vblank, flip) happens once per tick, so two waits for the same
//! kind never end on the same tick: the title polls the origin
//! with "token on time-out" (starting its next frame at once) and is paced
//! by a blocking wait for the flip before each present.
//!
//! A frame that took longer than its tick ends its wait at once, and the
//! clock moves with it: the next tick is an interval away, not what the late
//! frame left of it (25 ms, then 8: on a variable-rate display a swing
//! from 40 to 120 Hz). What was lost is made up a twentieth of a tick at a
//! time ([`Clock::pay`]), so the title still averages its rate.
//! Only while its frames come near the rate ([`Clock::near`]): slower ones
//! that are uneven run into each other, a short one after a long one is the
//! title catching up, and holding it costs frame rate for nothing.
//! `VICTORY_EVEN_TICKS=0`: the clock stands, the next frame is short.
//!
//! shortcut: event offsets are ignored (every event is at the tick); tie
//! the clock to presentation if a title paces by them.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use victory_vk::present_pace::Rate;

use crate::object::{HRESULT, S_FALSE, S_OK, This};

/// What a wait returns when its time is up first.
const TIMEOUT: HRESULT = S_FALSE;
/// The frame-origin event: the one that starts frames and makes tokens.
const ORIGIN: u32 = 0;
/// Make the frame's token even if the wait times out (the title starts the
/// frame early).
const TOKEN_ON_TIMEOUT: u32 = 2;
const SIXTIETH: Duration = Duration::from_micros(16_667);

struct Clock {
    start: Instant,
    interval: Duration,
    /// The tick number at `start` (ticks go on across interval changes).
    first: u64,
    /// How far late frames moved the clock that is not made up yet, under
    /// one interval.
    debt: Duration,
    /// How the waits that ended come, by event kind (as [`LAST`]).
    rates: [Rate; KINDS],
}

/// Event kinds told apart: origin, vblank, flip and later ones.
const KINDS: usize = 3;

/// Frames this many ticks apart on average (smoothed) are too slow for even
/// ticks, and near enough again. Frames of 18 ms +- 5 on a 60 Hz clock: held
/// to it they take 0.7 ms more each, with these bounds 0.05.
pub(crate) const EVEN_FAR: f64 = 1.10;
pub(crate) const EVEN_NEAR: f64 = 1.05;

/// The most of a tick one frame is shorter by to make up for a late one: a
/// twentieth, 60 to 63 Hz.
const PAY_SHARE: u32 = 20;

impl Clock {
    fn new(interval: Duration, first: u64) -> Clock {
        Clock {
            start: Instant::now(),
            interval,
            first,
            debt: Duration::ZERO,
            rates: [const { Rate::new(EVEN_FAR, EVEN_NEAR) }; KINDS],
        }
    }

    /// A wait for `kind` that is to end began at `now` (ns): whether the
    /// frames come near the clock's rate, so that its ticks are to be even.
    fn near(&mut self, kind: u32, now: u64) -> bool {
        let interval = self.interval.as_nanos() as u64;
        let near = self.rates[(kind as usize).min(KINDS - 1)].reaches(now, interval);
        if !near {
            // Nothing to make up at a rate the title does not reach.
            self.debt = Duration::ZERO;
        }
        near
    }

    /// The next tick after `elapsed` (since `start`) and after `last`, and
    /// how long until it.
    fn next(&self, elapsed: Duration, last: u64) -> (u64, Duration) {
        let interval = self.interval.as_nanos().max(1);
        let elapsed = elapsed.as_nanos();
        let tick = (self.first + (elapsed / interval + 1) as u64).max(last + 1);
        let at = u128::from(tick - self.first) * interval;
        (
            tick,
            Duration::from_nanos(at.saturating_sub(elapsed) as u64),
        )
    }

    /// A frame ends at `elapsed` on `tick`, which has passed: the clock moves
    /// so that the next tick is a whole interval from here, less what
    /// [`pay`](Self::pay) takes.
    fn late(&mut self, elapsed: Duration, tick: u64) {
        let ticks = tick.saturating_sub(self.first);
        let at = self.interval.as_nanos().saturating_mul(ticks.into());
        let late = Duration::from_nanos(elapsed.as_nanos().saturating_sub(at) as u64);
        self.start += late;
        self.debt += late;
        if self.debt >= self.interval {
            // A whole tick behind: slower than the rate, nothing to make up.
            self.debt = Duration::ZERO;
        }
        self.pay();
    }

    /// The next tick comes a little sooner while there is something to make
    /// up.
    fn pay(&mut self) {
        let pay = self.debt.min(self.interval / PAY_SHARE);
        if let Some(start) = self.start.checked_sub(pay) {
            self.start = start;
            self.debt -= pay;
        }
    }
}

static CLOCK: Mutex<Option<Clock>> = Mutex::new(None);
static FRAME: AtomicU64 = AtomicU64::new(0);

fn clock() -> std::sync::MutexGuard<'static, Option<Clock>> {
    CLOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Optional frame-rate override (`VICTORY_FPS=<n>` or `VICTORY_FRAME_RATE=<n>`,
/// e.g. `60`, `120`, or `unlimited`; unset / `0` / `title` keeps the title's
/// requested interval).
fn fps_override() -> Option<Duration> {
    static OVERRIDE: std::sync::OnceLock<Option<Duration>> = std::sync::OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        let raw = std::env::var("VICTORY_FPS")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .or_else(|| std::env::var("VICTORY_FRAME_RATE").ok())?;
        let s = raw.trim();
        if s.is_empty() || s == "0" || s.eq_ignore_ascii_case("title") {
            return None;
        }
        if s.eq_ignore_ascii_case("unlimited") || s.eq_ignore_ascii_case("uncapped") {
            return Some(Duration::from_micros(1));
        }
        match s.parse::<u64>() {
            Ok(fps) if fps > 0 => Some(Duration::from_micros((1_000_000 / fps).max(1))),
            _ => {
                tracing::warn!(
                    spec = s,
                    "VICTORY_FPS: expected positive integer or 'unlimited'"
                );
                None
            }
        }
    })
}

/// Device method: a frame every `length` microseconds. The period is how
/// many intervals a frame may take to reach the display (pipeline depth),
/// not part of the rate.
pub(crate) extern "system" fn set_interval(
    _: This,
    _output: This,
    length: u32,
    _period: u32,
    _flags: u32,
) -> HRESULT {
    let asked = match length {
        0 => SIXTIETH,
        us => Duration::from_micros(u64::from(us)),
    };
    let interval = fps_override().unwrap_or(asked);
    tracing::info!(?asked, ?interval, "frame interval");
    // A new interval starts from now, after the last tick handed out.
    let first = LAST
        .iter()
        .map(|t| t.load(Ordering::Relaxed))
        .max()
        .unwrap_or(0);
    *clock() = Some(Clock::new(interval, first));
    S_OK
}

/// Device method: events are scheduled at every tick.
pub(crate) extern "system" fn schedule(
    _: This,
    _kind: u32,
    _offset: u32,
    _list: *const u8,
    _flags: u32,
) -> HRESULT {
    S_OK
}

/// Frames begun so far (frame waits that ended).
pub(crate) fn current() -> u64 {
    FRAME.load(Ordering::Relaxed)
}

/// `n` frames go by, for a test in a process of its own.
#[cfg(test)]
pub(crate) fn pass_for_test(n: u64) {
    FRAME.fetch_add(n, Ordering::Relaxed);
}

/// Per event kind (origin, vblank, flip and later kinds): the last tick a
/// wait for it ended on.
static LAST: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];

fn last(kind: u32) -> &'static AtomicU64 {
    &LAST[(kind as usize).min(LAST.len() - 1)]
}

/// The tick a wait for `kind` of at most `limit` ends on, and how long it
/// sleeps: the next one after now and after the last one a wait for `kind`
/// ended on (an event happens once per tick: a wait woken a little early
/// must not let the next one end on the same tick).
fn next_tick(kind: u32, limit: Duration) -> (u64, Duration) {
    let mut clock = clock();
    let c = clock.get_or_insert_with(|| Clock::new(SIXTIETH, 0));
    let elapsed = c.start.elapsed();
    let last = last(kind).load(Ordering::Relaxed);
    let (tick, wait) = c.next(elapsed, last);
    if limit < wait {
        return (tick, wait);
    }
    let near = c.near(kind, victory_vk::pace::clock_ns());
    let even = near && crate::toggled!("VICTORY_EVEN_TICKS", on);
    // A blocking wait for an event that has happened since the last wait
    // for it ended (a frame took longer than a tick) ends at once, on the
    // tick that passed: sleeping on to the next one cost 17 ms of every
    // 730 ms frame (run 58: "2.0 frame waits sleeping 16.8 ms"). Polls (a
    // time-out shorter than a tick) answer as before.
    // `VICTORY_LATE_WAITS=1` sleeps to the next tick, as before.
    static SLEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*SLEEP.get_or_init(|| std::env::var_os("VICTORY_LATE_WAITS").is_some_and(|v| v == "1"))
        && tick > last + 1
    {
        if even {
            c.late(elapsed, tick - 1);
        }
        return (tick - 1, Duration::ZERO);
    }
    if even {
        c.pay();
    }
    (tick, wait)
}

/// Device method: blocks until the next tick (or the time-out); an origin
/// wait then hands out the new frame's token. Other events keep the token
/// the title passes.
pub(crate) extern "system" fn wait(
    _: This,
    kind: u32,
    timeout_ms: u32,
    _list: *const u8,
    flags: u32,
    token: *mut u64,
) -> HRESULT {
    let origin = kind == ORIGIN;
    let limit = Duration::from_millis(u64::from(timeout_ms));
    let (tick, wait) = next_tick(kind, limit);
    let hr = if wait > limit {
        std::thread::sleep(limit);
        TIMEOUT
    } else {
        std::thread::sleep(wait);
        last(kind).fetch_max(tick, Ordering::Relaxed);
        S_OK
    };
    #[cfg(windows)]
    {
        let us = wait.min(limit).as_micros() as u64;
        crate::framelog::add(crate::framelog::T::PaceUs, us);
        crate::framelog::here(crate::framelog::H::PaceUs, us);
        crate::frame_trace::paced_here(us);
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    {
        use crate::copystat::{C, add};
        add(C::PaceWaits, 1);
        add(C::PaceUs, wait.min(limit).as_micros() as u64);
    }
    // A frame begun on a time-out takes no tick: its flip still does.
    if origin && (hr == S_OK || flags & TOKEN_ON_TIMEOUT != 0) {
        // Tokens count frames (consecutive), not ticks.
        let frame = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
        if !token.is_null() {
            // SAFETY: checked non-null; the title passes its token.
            unsafe { token.write(frame) };
        }
    }
    #[cfg(feature = "diagnostics")]
    tracing::debug!(
        kind,
        timeout_ms,
        flags,
        hr,
        tick,
        wait_us = wait.as_micros() as u64,
        frame = current(),
        "frame wait"
    );
    hr
}

/// Device method: no statistics are kept, so none are returned.
pub(crate) extern "system" fn statistics(
    _: This,
    _token: u64,
    _kinds: u32,
    count: *mut u32,
    _out: *mut u8,
) -> HRESULT {
    if !count.is_null() {
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
    }
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serial_waits_end_on_ticks_and_count_frames() {
        let null = std::ptr::null();
        assert_eq!(set_interval(null, null, 2_000, 1, 0), S_OK);
        let mut first = 0;
        assert_eq!(wait(null, 0, 1_000, std::ptr::null(), 0, &mut first), S_OK);
        let before = Instant::now();
        let mut second = 0;
        assert_eq!(wait(null, 0, 1_000, std::ptr::null(), 0, &mut second), S_OK);
        assert!(second > first);
        assert!(before.elapsed() <= Duration::from_millis(50));
        assert_eq!(wait(null, 0, 0, std::ptr::null(), 0, &mut second), TIMEOUT);
        // Tokens count frames, a frame started early on a time-out too.
        let mut early = 0;
        let flags = TOKEN_ON_TIMEOUT;
        assert_eq!(
            wait(null, 0, 0, std::ptr::null(), flags, &mut early),
            TIMEOUT
        );
        let mut next = 0;
        assert_eq!(wait(null, 0, 1_000, std::ptr::null(), 0, &mut next), S_OK);
        assert!(early == second + 1 && next == early + 1);
        assert!(LAST[0].load(Ordering::Relaxed) >= 2);

        // The title's loop (the clock is global, so in the same test): an
        // origin poll that times out (and starts the frame), then a
        // blocking flip wait. Each flip takes its own tick.
        const FLIP: u32 = 2;
        assert_eq!(set_interval(null, null, 5_000, 3, 0), S_OK);
        let mut token = 0;
        let flips: Vec<u64> = (0..4)
            .map(|_| {
                let _ = wait(null, 0, 0, std::ptr::null(), TOKEN_ON_TIMEOUT, &mut token);
                assert_eq!(
                    wait(null, FLIP, u32::MAX, std::ptr::null(), 0, &mut token),
                    S_OK
                );
                LAST[2].load(Ordering::Relaxed)
            })
            .collect();
        assert!(flips.windows(2).all(|w| w[1] == w[0] + 1), "{flips:?}");
        // Even when a flip wait begins on the tick another just ended on.
        let (tick, _) = next_tick(FLIP, Duration::ZERO);
        assert!(tick > flips[3]);
    }

    /// The frames' lengths (ms) for `work` ms of each: the clock's rules on
    /// made-up time (`even` false: those of `VICTORY_EVEN_TICKS=0`).
    fn lengths(interval_ms: f64, work: &[f64], even: bool) -> Vec<f64> {
        let ms = |x: f64| Duration::from_secs_f64(x / 1e3);
        let epoch = Instant::now() + Duration::from_secs(1000);
        let mut c = Clock::new(ms(interval_ms), 0);
        c.start = epoch;
        let (mut now, mut last, mut out) = (epoch, 0, Vec::new());
        for w in work {
            let begun = now;
            now += ms(*w);
            let elapsed = now.saturating_duration_since(c.start);
            let (tick, wait) = c.next(elapsed, last);
            let at = Duration::from_secs(1) + now.saturating_duration_since(epoch);
            let even = c.near(ORIGIN, at.as_nanos() as u64) && even;
            if tick > last + 1 {
                if even {
                    c.late(elapsed, tick - 1);
                }
                last = tick - 1;
            } else {
                if even {
                    c.pay();
                }
                now += wait;
                last = tick;
            }
            out.push((now - begun).as_secs_f64() * 1e3);
        }
        out
    }

    #[test]
    fn a_late_frame_is_not_followed_by_a_short_one() {
        // 10 ms of work in a 60 Hz tick, one frame of 25 ms.
        let mut work = vec![10.0; 40];
        work[10] = 25.0;
        let tick = 50.0 / 3.0;
        let got = lengths(tick, &work, true);
        assert!(
            got[1..10].iter().all(|l| (l - tick).abs() < 0.01),
            "{got:?}"
        );
        assert!((got[10] - 25.0).abs() < 0.01, "{got:?}");
        // Before: 8.3 ms. Now a twentieth short at most, until the 8.3 ms are
        // made up, and then on the tick.
        assert!(got[11..].iter().all(|&l| l > tick * 0.949), "{got:?}");
        assert!((got[39] - tick).abs() < 0.01, "{got:?}");
        let total: f64 = got[1..].iter().sum();
        assert!((total - 39.0 * tick).abs() < 0.1, "{total}: {got:?}");
    }

    #[test]
    fn frames_slower_than_the_tick_are_never_held() {
        let work: Vec<f64> = (0..50).map(|i| 21.0 + f64::from(i % 5)).collect();
        let got = lengths(50.0 / 3.0, &work, true);
        for (l, w) in got.iter().zip(&work) {
            assert!((l - w).abs() < 0.01, "{l} for {w}");
        }
    }

    /// Frames either side of the tick keep the title's rate.
    #[test]
    fn uneven_frames_around_the_tick_keep_its_rate() {
        let work: Vec<f64> = (0..600).map(|i| 11.0 + f64::from(i * 7 % 10)).collect();
        let tick = 50.0 / 3.0;
        let got = lengths(tick, &work, true);
        let mean = got.iter().sum::<f64>() / got.len() as f64;
        assert!(mean < tick * 1.02, "{mean}");
        assert!(got[1..].iter().all(|&l| l > tick * 0.949));
    }

    /// Frames slower than the tick and uneven, some shorter than it: they
    /// take no longer than on a clock that stands.
    #[test]
    fn uneven_frames_slower_than_the_tick_lose_nothing() {
        let work: Vec<f64> = (0..4000).map(|i| 13.0 + f64::from(i * 7 % 27)).collect();
        let tick = 50.0 / 3.0;
        assert!(work.iter().any(|w| *w < tick));
        let mean = |even| {
            let got = lengths(tick, &work, even);
            got[500..].iter().sum::<f64>() / 3500.0
        };
        let (stands, even) = (mean(false), mean(true));
        assert!((even - stands).abs() < 0.02, "{even} against {stands}");
    }
}
