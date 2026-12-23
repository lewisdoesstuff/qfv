//! The magenta watch: a share of magenta pixels over a threshold is said,
//! and may arm a capture.

use super::*;

/// The magenta watch's totals between summaries.
#[derive(Default)]
struct MagentaTotals {
    frames: u64,
    hits: u64,
    max_magenta: u32,
    max_green: u32,
    luma_sum: u64,
    pub(super) sampled: u64,
    since: Option<std::time::Instant>,
}

static MAGENTA: Mutex<MagentaTotals> = Mutex::new(MagentaTotals {
    frames: 0,
    hits: 0,
    max_magenta: 0,
    max_green: 0,
    luma_sum: 0,
    sampled: 0,
    since: None,
});

/// `VICTORY_VK_MAGENTA_THRESHOLD`: magenta pixels (of those read) that make
/// a hit; 64 by default.
fn magenta_threshold() -> u32 {
    static T: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *T.get_or_init(|| {
        std::env::var("VICTORY_VK_MAGENTA_THRESHOLD")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(64)
    })
}

/// `VICTORY_VK_MAGENTA_CAPTURE=1`: a hit arms a capture of the next frame.
fn magenta_capture() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_MAGENTA_CAPTURE").is_ok_and(|v| v.trim() == "1"))
}

/// The magenta watch (`VICTORY_VK_MAGENTA_WATCH=1`): the counts of every
/// flip the card has finished (never waits), a warning per hit, and a
/// summary every 10 s.
pub(super) fn magenta_watch(b: &Backend, frame: u64) {
    let threshold = magenta_threshold();
    let mut m = MAGENTA.lock().unwrap_or_else(|e| e.into_inner());
    b.magenta_take(|s| {
        m.frames += 1;
        m.max_magenta = m.max_magenta.max(s.magenta_px);
        m.max_green = m.max_green.max(s.green_px);
        m.luma_sum += u64::from(s.luma_sum);
        m.sampled += u64::from(s.sampled_px);
        if s.magenta_px >= threshold {
            m.hits += 1;
            tracing::warn!(
                "MAGENTA_HIT frame={} magenta_px={} green_px={} mean_luma={:.1}",
                s.frame,
                s.magenta_px,
                s.green_px,
                s.mean_luma()
            );
            if magenta_capture() {
                crate::capture::trigger_burst(frame + 1, 1);
            }
        }
    });
    let now = std::time::Instant::now();
    let since = *m.since.get_or_insert(now);
    if now.duration_since(since) >= std::time::Duration::from_secs(10) {
        let mean = if m.sampled == 0 {
            0.0
        } else {
            m.luma_sum as f64 / m.sampled as f64
        };
        tracing::info!(
            "magenta_watch: frames={} hits={} max_magenta_px={} max_green_px={} mean_luma={:.1}",
            m.frames,
            m.hits,
            m.max_magenta,
            m.max_green,
            mean
        );
        *m = MagentaTotals {
            since: Some(now),
            ..MagentaTotals::default()
        };
    }
}
