//! The compile banner: `COMPILING SHADERS n/m` in a pill at the top of the
//! picture while the compile pool works, even with the stats overlay hidden
//! (`VICTORY_STATS=0`, the launcher's default with its overlay box off). A
//! cold start compiles for minutes, and the picture says nothing of it
//! otherwise (the title's first frames are black while their draws wait for
//! pipelines). After a wave, `SHADERS READY` stays 2.5 s (Luna's compile
//! card holds "READY" as long; larp's `progress_panel` is the look: a bar
//! across the top). Drawn on the CPU and copied onto the swapchain image as
//! the stats card is (`super`), only while there is something to say.
//!
//! A wave starts when the pool has been busy for [`SHOW_AFTER`] (a single
//! pipeline made in passing shows nothing), or when a draw or dispatch was
//! just skipped because its pipeline was not made yet; `n` counts the jobs
//! finished since it started, `m` that and the jobs still queued.
//!
//! Hidden when the user hides the overlay with F8 (`stats::hidden_by_key`)
//! and with `VICTORY_COMPILE_BANNER=0`. When the stats card is up it shows
//! the pool itself (`PIPES`), and the banner is not drawn.

use std::time::{Duration, Instant};

use super::{CELL_D, Canvas, Placed, Px, colour, corner_insets};

/// Busy this long before a wave is shown.
pub(crate) const SHOW_AFTER: Duration = Duration::from_millis(500);
/// `SHADERS READY` this long after a wave.
pub(crate) const HOLD: Duration = Duration::from_millis(2500);

/// Characters across the pill's text (a fixed width, so it does not jump
/// as the counts grow): `COMPILING SHADERS 99999/99999`.
const TEXT_CELLS: u32 = 29;
const PAD_X_D: u32 = 5;
const PAD_Y_D: u32 = 3;
/// Dots between the text and the bar, and the bar's.
const GAP_D: u32 = 2;
const BAR_D: u32 = 1;

static BANNER_LIVE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0xFF);

/// Whether the compile banner setting itself is enabled (`VICTORY_COMPILE_BANNER`,
/// default on, overridable live by [`set_enabled`]).
pub(crate) fn enabled_setting() -> bool {
    let v = BANNER_LIVE.load(std::sync::atomic::Ordering::Relaxed);
    if v != 0xFF {
        return v != 0;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("VICTORY_COMPILE_BANNER").is_ok_and(|v| {
            let v = v.trim();
            ["0", "false", "off", "no"]
                .iter()
                .any(|o| v.eq_ignore_ascii_case(o))
        })
    })
}

pub(crate) fn set_enabled(on: bool) {
    BANNER_LIVE.store(u8::from(on), std::sync::atomic::Ordering::Relaxed);
}

/// Whether the banner may be drawn now: on (`VICTORY_COMPILE_BANNER`, on
/// unless `=0`), the stats overlay hidden but not by the user's F8.
pub(crate) fn wanted() -> bool {
    enabled_setting() && crate::stats::level() == 0 && !crate::stats::hidden_by_key()
}

/// What the banner says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Say {
    Compiling { done: u64, total: u64 },
    Ready { made: u64 },
}

impl Say {
    pub(crate) fn text(&self) -> String {
        match *self {
            Say::Compiling { done, total } => {
                format!(
                    "COMPILING SHADERS {}/{}",
                    done.min(99_999),
                    total.min(99_999)
                )
            }
            Say::Ready { .. } => "SHADERS READY".into(),
        }
    }

    fn fraction(&self) -> f64 {
        match *self {
            Say::Compiling { done, total } if total > 0 => done as f64 / total as f64,
            Say::Compiling { .. } => 0.0,
            Say::Ready { .. } => 1.0,
        }
    }
}

/// A wave of compiles as the frames see it.
#[derive(Clone, Debug, Default)]
pub(crate) struct Wave {
    /// The pool has been busy since, and the jobs finished then.
    busy_since: Option<(Instant, u64)>,
    /// The wave shown: jobs finished when it began.
    base: Option<u64>,
    /// When the last one ended, and how many it made.
    ended: Option<(Instant, u64)>,
    skips: u64,
    skipped_at: Option<Instant>,
}

impl Wave {
    /// The pool's `busy` jobs and `built` so far, and the draws skipped for a
    /// pipeline not made yet (`skips`, a running total), at `now`: what to
    /// show, if anything.
    pub(crate) fn step(
        &mut self,
        busy: usize,
        built: u64,
        skips: u64,
        now: Instant,
    ) -> Option<Say> {
        if skips > self.skips {
            self.skipped_at = Some(now);
            self.skips = skips;
        }
        let skipping = self
            .skipped_at
            .is_some_and(|t| now.duration_since(t) < HOLD);
        if busy > 0 {
            let (since, at_start) = *self.busy_since.get_or_insert((now, built));
            if self.base.is_none() && (now.duration_since(since) >= SHOW_AFTER || skipping) {
                self.base = Some(at_start);
                self.ended = None;
            }
            return self.base.map(|base| {
                let done = built.saturating_sub(base);
                Say::Compiling {
                    done,
                    total: done + busy as u64,
                }
            });
        }
        self.busy_since = None;
        if let Some(base) = self.base.take() {
            self.ended = Some((now, built.saturating_sub(base)));
        }
        match self.ended {
            Some((at, made)) if now.duration_since(at) < HOLD => Some(Say::Ready { made }),
            _ => {
                self.ended = None;
                None
            }
        }
    }
}

/// The pill's size in pixels for dots of `t` pixels.
pub(crate) fn size(t: u32) -> (u32, u32) {
    let w = (PAD_X_D * 2 + TEXT_CELLS * CELL_D - 1) * t;
    let h = (PAD_Y_D * 2 + 7 + GAP_D + BAR_D) * t;
    (w, h)
}

/// Where the pill goes in a frame of `width` by `height` (top centre, a
/// little below the edge), with dots of `t`; None if it does not fit.
pub(crate) fn place(t: u32, width: u32, height: u32) -> Option<Placed> {
    let (w, h) = size(t);
    let margin = 6 * t;
    if w + 2 * margin > width || h + 2 * margin > height {
        return None;
    }
    let pitch = (w as usize * 4).next_multiple_of(256);
    Some(Placed {
        x: (width - w) / 2,
        y: margin,
        width: w,
        height: h,
        pitch,
        size: pitch * h as usize,
        inset: corner_insets(2 * t),
    })
}

/// Draws the pill `placed` describes into `out` (at least `placed.size`
/// bytes; nothing is drawn into a shorter one).
pub(crate) fn draw(out: &mut [u8], placed: &Placed, say: &Say, t: u32) {
    if out.len() < placed.size {
        return;
    }
    let mut c = Canvas {
        px: &mut out[..placed.size],
        pitch: placed.pitch,
        w: placed.width,
        h: placed.height,
    };
    let (w, h) = (placed.width, placed.height);
    c.rect(0, 0, w, h, colour::CARD);
    // The rim: one pixel, inside the rounded corners the copy leaves out.
    c.rect(0, 0, w, 1, colour::BORDER);
    c.rect(0, i64::from(h - 1), w, 1, colour::BORDER);
    c.rect(0, 0, 1, h, colour::BORDER);
    c.rect(i64::from(w - 1), 0, 1, h, colour::BORDER);
    let accent: Px = match say {
        Say::Compiling { .. } => colour::AMBER,
        Say::Ready { .. } => colour::GOOD,
    };
    let text = say.text();
    // Centred in the fixed width.
    let n = text.chars().count() as u32;
    let text_w = (n * CELL_D - 1) * t;
    let x = i64::from((w - text_w.min(w)) / 2);
    let y = i64::from(PAD_Y_D * t);
    match say {
        Say::Compiling { .. } => {
            let label = "COMPILING SHADERS ";
            c.text(x, y, label, t, colour::LABEL);
            let counts_x = x + i64::from(label.len() as u32 * CELL_D * t);
            c.text(counts_x, y, &text[label.len()..], t, colour::VALUE);
        }
        Say::Ready { .. } => {
            c.text(x, y, &text, t, accent);
        }
    }
    // The bar under the text: its track, then the part done.
    let bar_y = y + i64::from((7 + GAP_D) * t);
    let bar_x = i64::from(PAD_X_D * t);
    let bar_w = w - 2 * PAD_X_D * t;
    c.rect(bar_x, bar_y, bar_w, BAR_D * t, colour::RULE);
    let done = (f64::from(bar_w) * say.fraction().clamp(0.0, 1.0)).round() as u32;
    if done > 0 {
        c.rect(bar_x, bar_y, done, BAR_D * t, accent);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(ms: u64, t0: Instant) -> Instant {
        t0 + Duration::from_millis(ms)
    }

    #[test]
    fn a_short_compile_shows_nothing() {
        let t0 = Instant::now();
        let mut w = Wave::default();
        assert_eq!(w.step(2, 100, 0, at(0, t0)), None);
        assert_eq!(w.step(1, 101, 0, at(300, t0)), None);
        // Idle before SHOW_AFTER: no wave, no READY.
        assert_eq!(w.step(0, 102, 0, at(400, t0)), None);
        assert_eq!(w.step(0, 102, 0, at(5000, t0)), None);
    }

    #[test]
    fn a_wave_counts_then_holds_ready() {
        let t0 = Instant::now();
        let mut w = Wave::default();
        assert_eq!(w.step(40, 100, 0, at(0, t0)), None);
        // Counted from when the pool became busy.
        assert_eq!(
            w.step(30, 110, 0, at(600, t0)),
            Some(Say::Compiling {
                done: 10,
                total: 40
            })
        );
        assert_eq!(
            w.step(10, 140, 0, at(1600, t0)),
            Some(Say::Compiling {
                done: 40,
                total: 50
            })
        );
        assert_eq!(
            w.step(0, 150, 0, at(2000, t0)),
            Some(Say::Ready { made: 50 })
        );
        assert_eq!(
            w.step(0, 150, 0, at(4000, t0)),
            Some(Say::Ready { made: 50 })
        );
        assert_eq!(w.step(0, 150, 0, at(4600, t0)), None);
        // The next wave counts from where it begins.
        assert_eq!(w.step(5, 150, 0, at(5000, t0)), None);
        assert_eq!(
            w.step(5, 152, 0, at(5600, t0)),
            Some(Say::Compiling { done: 2, total: 7 })
        );
    }

    #[test]
    fn a_skipped_draw_shows_the_wave_at_once() {
        let t0 = Instant::now();
        let mut w = Wave::default();
        assert_eq!(
            w.step(3, 10, 1, at(0, t0)),
            Some(Say::Compiling { done: 0, total: 3 })
        );
        // Skips with the pool idle: nothing compiling, so READY then none.
        assert_eq!(w.step(0, 13, 2, at(100, t0)), Some(Say::Ready { made: 3 }));
    }

    #[test]
    fn the_text_and_its_fill() {
        assert_eq!(
            Say::Compiling {
                done: 12,
                total: 345
            }
            .text(),
            "COMPILING SHADERS 12/345"
        );
        assert_eq!(
            Say::Compiling {
                done: 1_000_000,
                total: 2_000_000
            }
            .text()
            .chars()
            .count(),
            TEXT_CELLS as usize
        );
        assert_eq!(Say::Ready { made: 3 }.text(), "SHADERS READY");
        assert_eq!(Say::Compiling { done: 1, total: 4 }.fraction(), 0.25);
        assert_eq!(Say::Compiling { done: 0, total: 0 }.fraction(), 0.0);
    }

    #[test]
    fn the_pill_is_placed_top_centre_and_drawn_inside() {
        let p = place(2, 1920, 1080).unwrap();
        let (w, h) = size(2);
        assert_eq!((p.width, p.height), (w, h));
        assert_eq!(p.x, (1920 - w) / 2);
        assert_eq!(p.pitch % 256, 0);
        assert!(p.pitch >= w as usize * 4);
        assert!(place(2, 100, 50).is_none());
        let mut out = vec![0u8; p.size];
        draw(&mut out, &p, &Say::Compiling { done: 5, total: 10 }, 2);
        // Every row's first pixel is the rim, opaque.
        for y in 0..p.height as usize {
            assert_eq!(out[y * p.pitch + 3], 255, "row {y}");
        }
        // Some text is drawn in the value colour.
        let value = colour::VALUE;
        assert!(out.chunks_exact(4).any(|px| px == value));
        // Too short a buffer: left alone.
        let mut short = vec![7u8; 16];
        draw(&mut short, &p, &Say::Ready { made: 1 }, 2);
        assert!(short.iter().all(|&b| b == 7));
    }
}
