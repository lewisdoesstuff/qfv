//! The cadence of what the screen shows: how even the intervals between
//! presents are.
//!
//! Frame times at the title's present say how fast it runs, not how even it
//! looks. A variable-refresh display follows every interval, and on an OLED
//! a jump of the refresh rate from one frame to the next shows as a change
//! of brightness. So beside each interval `dt` this keeps the **step**
//! `|dt[i] - dt[i-1]|`.
//!
//! Three series, each present once:
//! - **shown**: first pixel out, from `VK_EXT_present_timing`
//!   ([`crate::present_timing`]); empty without it. The driver (621.40)
//!   gives none for up to one present in ten (`unshown`), though every one is
//!   shown (the kernel's flips, run 2583), and may then give the next times to
//!   the wrong presents. So only intervals between two presents in a row with
//!   times count: within 0.5 ms of the kernel's steps (run 2589), a little on
//!   the even side, as the lost ones are the uneven ones.
//! - **sent**: `vkQueuePresentKHR` returned.
//! - **ready**: the card was done with the picture.
//!
//! A line every 10 s; `VICTORY_VK_CADENCE_CSV=<file>` also writes a row a
//! present (from a thread of its own: file writes on the present thread
//! would be in the numbers).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, mpsc};

use crate::present_timing::Times;

/// Seconds a line covers.
const WINDOW_NS: u64 = 10_000_000_000;
/// An interval over this is a stop (loading, a menu), not a frame.
const GAP_NS: u64 = 1_000_000_000;
/// Presents that wait for their shown time, at most.
const PENDING: usize = 128;

/// A present as the present thread saw it (ns on [`crate::pace::clock_ns`];
/// 0: not known).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Sent {
    /// [`crate::present_timing`]'s id (0: not timed).
    pub id: u64,
    /// The title's flip call began.
    pub flip: u64,
    /// The host saw the card done with the picture.
    pub ready: u64,
    /// `vkQueuePresentKHR` was called, and returned.
    pub call: u64,
    pub back: u64,
    /// The pacer held it this long.
    pub hold: u64,
    /// Whether the pacer was on.
    pub paced: bool,
}

/// A series' intervals: ms.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stats {
    pub n: usize,
    pub mean: f64,
    pub sd: f64,
    pub p50: f64,
    pub p90: f64,
    pub p99: f64,
    pub max: f64,
    /// `|dt[i] - dt[i-1]|`.
    pub step_mean: f64,
    pub step_p50: f64,
    pub step_p90: f64,
    pub step_p99: f64,
}

fn at(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

impl Stats {
    /// Of intervals in ms, in order.
    pub fn of(dts: &[f64]) -> Stats {
        if dts.is_empty() {
            return Stats::default();
        }
        let n = dts.len() as f64;
        let mean = dts.iter().sum::<f64>() / n;
        let sd = (dts.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / n).sqrt();
        let mut sorted = dts.to_vec();
        sorted.sort_by(f64::total_cmp);
        let mut steps: Vec<f64> = dts.windows(2).map(|w| (w[1] - w[0]).abs()).collect();
        let step_mean = steps.iter().sum::<f64>() / (steps.len().max(1) as f64);
        steps.sort_by(f64::total_cmp);
        Stats {
            n: dts.len(),
            mean,
            sd,
            p50: at(&sorted, 0.5),
            p90: at(&sorted, 0.9),
            p99: at(&sorted, 0.99),
            max: sorted[sorted.len() - 1],
            step_mean,
            step_p50: at(&steps, 0.5),
            step_p90: at(&steps, 0.9),
            step_p99: at(&steps, 0.99),
        }
    }
}

impl std::fmt::Display for Stats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "n={} mean={:.2} sd={:.2} p50={:.2} p90={:.2} p99={:.2} max={:.1} step={:.2}/{:.2}/{:.2}/{:.2}",
            self.n,
            self.mean,
            self.sd,
            self.p50,
            self.p90,
            self.p99,
            self.max,
            self.step_mean,
            self.step_p50,
            self.step_p90,
            self.step_p99
        )
    }
}

/// Intervals of one series.
#[derive(Default)]
struct Series {
    last: u64,
    dts: Vec<f64>,
}

impl Series {
    fn push(&mut self, t: u64) {
        if t == 0 {
            return;
        }
        if self.last != 0 && t > self.last && t - self.last < GAP_NS {
            self.dts.push((t - self.last) as f64 / 1e6);
        }
        self.last = t;
    }

    fn take(&mut self) -> Stats {
        let s = Stats::of(&self.dts);
        self.dts.clear();
        s
    }
}

#[derive(Default)]
struct Meter {
    since: u64,
    pending: VecDeque<Sent>,
    shown: Series,
    /// The id of the last present whose times came back.
    last_shown: u64,
    sent: Series,
    ready: Series,
    /// Flip call to first pixel out, ms.
    latency: Vec<f64>,
    hold_ns: u64,
    held: u64,
    paced: u64,
    /// Presents the driver gave no first-pixel time for.
    unshown: u64,
}

static METER: Mutex<Option<Meter>> = Mutex::new(None);

/// One row for the raw file.
type Row = (Sent, Times);

fn csv() -> Option<&'static mpsc::Sender<Row>> {
    static CSV: OnceLock<Option<mpsc::Sender<Row>>> = OnceLock::new();
    CSV.get_or_init(|| {
        let path = std::env::var("VICTORY_VK_CADENCE_CSV")
            .ok()
            .filter(|p| !p.trim().is_empty())?;
        let mut file = std::fs::File::create(&path)
            .map_err(|e| tracing::warn!(path, error = %e, "vk present cadence: no raw file"))
            .ok()?;
        // Wall time of the clock's zero: rows are matched to log lines.
        let unix_us = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_micros() as i64);
        let zero_us = unix_us - (crate::pace::clock_ns() / 1000) as i64;
        let (tx, rx) = mpsc::channel::<Row>();
        std::thread::Builder::new()
            .name("vk-cadence".into())
            .spawn(move || {
                use std::io::Write;
                let _ = writeln!(
                    file,
                    "# zero_unix_us={zero_us}\nid,flip,ready,call,back,hold,paced,gpu_ready,out"
                );
                let mut text = String::new();
                while let Ok(row) = rx.recv() {
                    text.clear();
                    for (s, t) in std::iter::once(row).chain(rx.try_iter()) {
                        use std::fmt::Write;
                        let _ = writeln!(
                            text,
                            "{},{},{},{},{},{},{},{},{}",
                            s.id,
                            s.flip,
                            s.ready,
                            s.call,
                            s.back,
                            s.hold,
                            u8::from(s.paced),
                            t.ready,
                            t.out
                        );
                    }
                    if file.write_all(text.as_bytes()).is_err() {
                        break;
                    }
                }
            })
            .ok()?;
        tracing::info!(
            path,
            "vk present cadence: a row a present goes to this file"
        );
        Some(tx)
    })
    .as_ref()
}

impl Meter {
    fn sent(&mut self, s: Sent) {
        self.sent.push(s.back);
        self.hold_ns += s.hold;
        self.held += u64::from(s.hold > 0);
        self.paced += u64::from(s.paced);
        if s.id == 0 {
            // Not timed: nothing more comes back for it.
            self.ready.push(s.ready);
            if let Some(tx) = csv() {
                let _ = tx.send((s, Times::default()));
            }
            return;
        }
        if self.pending.len() >= PENDING {
            self.pending.pop_front();
        }
        self.pending.push_back(s);
    }

    fn times(&mut self, t: Times) {
        let Some(i) = self.pending.iter().position(|s| s.id == t.id) else {
            return;
        };
        let Some(s) = self.pending.remove(i) else {
            return;
        };
        if t.out == 0 || t.id != self.last_shown + 1 {
            // One is missing: no interval across it.
            self.shown.last = 0;
        }
        self.shown.push(t.out);
        self.last_shown = t.id;
        self.unshown += u64::from(t.out == 0);
        // The driver's time for it is when the present's queue work ended:
        // after the hold, on a held flip. The host's is the card's own.
        self.ready
            .push(if s.ready != 0 { s.ready } else { t.ready });
        if t.out > s.flip && s.flip != 0 && t.out - s.flip < GAP_NS {
            self.latency.push((t.out - s.flip) as f64 / 1e6);
        }
        if let Some(tx) = csv() {
            let _ = tx.send((s, t));
        }
    }

    fn line(&mut self, now: u64) {
        let on_display = on_grid(&self.shown.dts, DISPLAY_HZ.load(Relaxed));
        let (shown, sent, ready) = (self.shown.take(), self.sent.take(), self.ready.take());
        self.latency.sort_by(f64::total_cmp);
        tracing::info!(
            display = %on_display,
            shown = %shown,
            sent = %sent,
            ready = %ready,
            flip_to_shown_ms = %format_args!(
                "p50={:.1}/p99={:.1}", at(&self.latency, 0.5), at(&self.latency, 0.99)
            ),
            unshown = self.unshown,
            paced = self.paced,
            held = self.held,
            hold_ms = %format_args!("{:.1}", self.hold_ns as f64 / 1e6),
            pacer = %crate::present_pace::describe(),
            "vk present cadence (10 s; ms; step = |dt - the dt before| mean/p50/p90/p99)"
        );
        self.latency.clear();
        (self.hold_ns, self.held, self.paced, self.unshown) = (0, 0, 0, 0);
        self.since = now;
    }
}

/// The refresh rate of the monitor the window is on (0: not known).
static DISPLAY_HZ: AtomicU32 = AtomicU32::new(0);

/// victory-gpu's, now and then: the monitor the window is on.
pub fn set_display_hz(hz: u32) {
    DISPLAY_HZ.store(hz, Relaxed);
}

/// Whether the display kept its rate or followed the frames, from the shown
/// intervals (ms): at a fixed rate every one is a whole number of refreshes;
/// at a variable one (G-SYNC and alike) they fall anywhere between.
fn on_grid(dts: &[f64], hz: u32) -> String {
    if hz == 0 || dts.len() < 30 {
        return "unknown".into();
    }
    let one = 1000.0 / f64::from(hz);
    // How far off a whole number, 0..0.5 of a refresh; 0.25 for any interval.
    let off = dts
        .iter()
        .map(|d| (d / one - (d / one).round()).abs())
        .sum::<f64>()
        / dts.len() as f64;
    let what = if off < 0.12 { "fixed" } else { "variable" };
    format!("{hz}Hz/{what} (off its refreshes {off:.2})")
}

fn with(f: impl FnOnce(&mut Meter)) {
    let mut g = METER.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Meter::default));
}

/// A present returned from the driver (the present thread; under the
/// `swapchain` lock, and before its times are asked for).
pub(crate) fn sent(s: Sent) {
    with(|m| {
        if m.since == 0 {
            m.since = s.back;
        }
        m.sent(s);
        if s.back.saturating_sub(m.since) >= WINDOW_NS {
            m.line(s.back);
        }
    });
}

/// The times of a present came back.
pub(crate) fn times(t: Times) {
    with(|m| m.times(t));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_cadence_steps_tell_even_from_alternating() {
        let even = Stats::of(&[25.0; 100]);
        assert_eq!((even.mean, even.sd, even.step_p99), (25.0, 0.0, 0.0));
        // The same mean, 20 ms and 30 ms in turn: every step is 10 ms.
        let turn: Vec<f64> = (0..100)
            .map(|i| if i % 2 == 0 { 20.0 } else { 30.0 })
            .collect();
        let s = Stats::of(&turn);
        assert_eq!((s.mean, s.sd), (25.0, 5.0));
        assert_eq!((s.step_mean, s.step_p50, s.step_p99), (10.0, 10.0, 10.0));
        assert_eq!(Stats::of(&[]), Stats::default());
        assert_eq!(Stats::of(&[7.0]).step_p99, 0.0);
    }

    #[test]
    fn vk_cpu_cadence_tells_a_fixed_display_from_one_that_follows() {
        // 360 Hz: whole refreshes, the clock's 0.08 ms of noise on them.
        let one = 1000.0 / 360.0;
        let fixed: Vec<f64> = (0..200)
            .map(|i| one * f64::from(7 + i % 4) + if i % 2 == 0 { 0.08 } else { -0.08 })
            .collect();
        assert!(on_grid(&fixed, 360).contains("fixed"));
        let follows: Vec<f64> = (0..200).map(|i| 20.0 + f64::from(i) * 0.037).collect();
        assert!(on_grid(&follows, 360).contains("variable"));
        // A 60 Hz monitor's intervals are whole ones of its own.
        let sixty: Vec<f64> = (0..200).map(|i| 16.667 * f64::from(1 + i % 3)).collect();
        assert!(on_grid(&sixty, 60).contains("fixed"));
        assert_eq!(on_grid(&fixed, 0), "unknown");
        assert_eq!(on_grid(&fixed[..5], 360), "unknown");
    }

    #[test]
    fn vk_cpu_cadence_leaves_stops_and_unknown_times_out() {
        let mut s = Series::default();
        for ms in [100u64, 116, 0, 132, 5000, 5016] {
            s.push(ms * 1_000_000);
        }
        // 0 is "not known" and 4.9 s a stop.
        assert_eq!(s.dts, vec![16.0, 16.0, 16.0]);
    }

    /// The shown time is matched to its present by id; no interval counts
    /// across one that never came back or has no time.
    #[test]
    fn vk_cpu_cadence_matches_times_by_id() {
        let mut m = Meter::default();
        for id in 1..=6u64 {
            m.sent(Sent {
                id,
                flip: id * 10_000_000,
                back: id * 10_000_000 + 1,
                ..Sent::default()
            });
        }
        for id in [1u64, 2, 4, 5, 6] {
            m.times(Times {
                id,
                ready: 0,
                out: if id == 5 {
                    0
                } else {
                    id * 10_000_000 + 5_000_000
                },
            });
        }
        assert_eq!(m.latency, vec![5.0; 4]);
        // 1 to 2 only: 3 never came back and 5 has no time.
        assert_eq!(m.shown.dts, vec![10.0]);
        assert_eq!((m.unshown, m.pending.len()), (1, 1));
        // One nobody sent: ignored.
        m.times(Times {
            id: 99,
            ready: 1,
            out: 1,
        });
        assert_eq!(m.shown.dts.len(), 1);
    }
}
