//! Input-to-present latency telemetry (`VICTORY_INPUT_LATENCY_LOG=1`, off by
//! default). One sample at a time goes through four stamps on one
//! monotonic clock (microseconds):
//!
//! 1. `poll`: victory-hle's gameinput poll saw new input (a new reading;
//!    under `VICTORY_BENCH` a route step counts);
//! 2. `read`: the title's `GetCurrentReading` first handed out that reading;
//! 3. `present`: the next flip was queued (`Backend::present` returned);
//! 4. `gpu`: that flip's graphics timeline value passed on the card.
//!
//! Every 10 s a line says the medians of the three gaps and of the total,
//! the total's p90, and the sample count:
//! `input_latency: poll_to_read=..ms read_to_present=..ms present_to_gpu=..ms total=..ms ...`.
//! Off, [`stamp`] returns 0 and nothing else is done.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::sync::{LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Whether the telemetry is on (`VICTORY_INPUT_LATENCY_LOG=1`).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INPUT_LATENCY_LOG").is_some_and(|v| v == "1"))
}

static BASE: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Microseconds on the telemetry's clock (never 0).
fn now_us() -> u64 {
    BASE.elapsed().as_micros() as u64 + 1
}

/// Stage 1: a stamp for a new reading (0 when off).
pub fn stamp() -> u64 {
    if on() { now_us() } else { 0 }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Idle,
    /// A reading was handed to the title.
    Read {
        poll: u64,
        read: u64,
    },
    /// Its next flip is queued; the watcher waits for the card.
    Presented,
}

static STAGE: Mutex<Stage> = Mutex::new(Stage::Idle);
/// The newest reading stamp already counted (each reading counts once).
static LAST_READ: AtomicU64 = AtomicU64::new(0);

fn stage() -> std::sync::MutexGuard<'static, Stage> {
    STAGE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Stage 2: the title took a reading stamped `poll` ([`stamp`]). Only the
/// first take of a reading newer than any counted starts a sample, and only
/// while none is in flight.
pub fn read(poll: u64) {
    if poll == 0 || LAST_READ.fetch_max(poll, Ordering::Relaxed) >= poll {
        return;
    }
    let read = now_us();
    let mut s = stage();
    if *s == Stage::Idle {
        *s = Stage::Read { poll, read };
    }
}

/// A sample waiting for the card: how to wait for its flip (timeout in ns;
/// `true` when it passed) and its first three stamps.
struct Job {
    wait: Box<dyn FnOnce(u64) -> bool + Send>,
    stamps: [u64; 3],
}

/// Stage 3: a flip was queued; `wait` waits (at most its timeout, in ns)
/// for its graphics timeline value. Only called when [`on`].
pub fn presented(wait: impl FnOnce(u64) -> bool + Send + 'static) {
    let present = now_us();
    let stamps = {
        let mut s = stage();
        let Stage::Read { poll, read } = *s else {
            return;
        };
        *s = Stage::Presented;
        [poll, read, present]
    };
    let job = Job {
        wait: Box::new(wait),
        stamps,
    };
    if watcher().try_send(job).is_err() {
        *stage() = Stage::Idle;
    }
}

/// The card-side waits run here, off the presenting thread.
fn watcher() -> &'static SyncSender<Job> {
    static TX: OnceLock<SyncSender<Job>> = OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = sync_channel::<Job>(1);
        let _ = std::thread::Builder::new()
            .name("victory-input-latency".into())
            .spawn(move || {
                let mut totals = Totals::default();
                for job in rx {
                    let passed = (job.wait)(2_000_000_000);
                    let gpu = now_us();
                    *stage() = Stage::Idle;
                    if passed {
                        let [poll, read, present] = job.stamps;
                        totals.add([
                            read.saturating_sub(poll),
                            present.saturating_sub(read),
                            gpu.saturating_sub(present),
                        ]);
                    }
                    if let Some(line) = totals.due(Instant::now()) {
                        tracing::info!("{line}");
                    }
                }
            });
        tx
    })
}

/// How often the summary is said.
const EVERY: Duration = Duration::from_secs(10);

/// The samples since the last summary: poll→read, read→present,
/// present→gpu, in microseconds.
#[derive(Default)]
struct Totals {
    samples: Vec<[u64; 3]>,
    since: Option<Instant>,
}

impl Totals {
    fn add(&mut self, sample: [u64; 3]) {
        self.samples.push(sample);
    }

    /// The summary line once [`EVERY`] has passed with samples (and starts
    /// the next window).
    fn due(&mut self, now: Instant) -> Option<String> {
        let since = *self.since.get_or_insert(now);
        if now.duration_since(since) < EVERY || self.samples.is_empty() {
            return None;
        }
        self.since = Some(now);
        let line = summary(&self.samples);
        self.samples.clear();
        Some(line)
    }
}

/// The value at fraction `q` of `v` (sorted here), in ms.
fn quantile_ms(v: &mut [u64], q: f64) -> f64 {
    v.sort_unstable();
    let i = ((v.len() - 1) as f64 * q).round() as usize;
    v[i] as f64 / 1000.0
}

/// The summary line of `samples` (not empty).
fn summary(samples: &[[u64; 3]]) -> String {
    let part = |k: usize| {
        let mut v: Vec<u64> = samples.iter().map(|s| s[k]).collect();
        quantile_ms(&mut v, 0.5)
    };
    let (a, b, c) = (part(0), part(1), part(2));
    let mut total: Vec<u64> = samples.iter().map(|s| s[0] + s[1] + s[2]).collect();
    let (t50, t90) = (quantile_ms(&mut total, 0.5), quantile_ms(&mut total, 0.9));
    format!(
        "input_latency: poll_to_read={a:.2}ms read_to_present={b:.2}ms present_to_gpu={c:.2}ms total={t50:.2}ms total_p90={t90:.2}ms samples={} (medians over {} s)",
        samples.len(),
        EVERY.as_secs()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_summary_gives_medians_and_the_totals_p90() {
        let samples: Vec<[u64; 3]> = (1..=10).map(|i| [i * 100, i * 1000, 500]).collect();
        let line = summary(&samples);
        assert!(
            line.starts_with("input_latency: poll_to_read=0.60ms read_to_present=6.00ms"),
            "{line}"
        );
        assert!(line.contains("present_to_gpu=0.50ms"), "{line}");
        // Totals 1.6 .. 11.5 ms: median (index 5 of 0..=9, rounded) 7.1.
        assert!(
            line.contains("total=7.10ms total_p90=10.40ms samples=10"),
            "{line}"
        );
    }

    #[test]
    fn a_summary_waits_for_its_window_and_samples() {
        let t0 = Instant::now();
        let mut t = Totals::default();
        assert!(t.due(t0).is_none());
        assert!(t.due(t0 + EVERY).is_none(), "no samples, no line");
        t.add([1, 2, 3]);
        assert!(t.due(t0 + EVERY / 2).is_none(), "the window started at t0");
        assert!(t.due(t0 + EVERY).is_some());
        assert!(t.samples.is_empty());
    }
}
