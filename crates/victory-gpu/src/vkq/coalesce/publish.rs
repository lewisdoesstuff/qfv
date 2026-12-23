//! What is parked, for readers without the lock, and the 10 s line.

use super::*;

/// After any change under `CO`: the lock-free mirror and the 10 s line.
pub(super) fn publish(c: &mut Co) {
    PENDING.store(c.core.pending_lists(), Ordering::Release);
    SINCE_NS.store(c.core.since_ns().unwrap_or(0), Ordering::Release);
    let frame = crate::frame::current();
    let sig_polls = SIG_POLLS.load(Ordering::Relaxed);
    let Some((t0, f0, s0, p0, q0)) = c.line else {
        c.line = Some((Instant::now(), frame, c.core.stats, c.park_ns, sig_polls));
        return;
    };
    if t0.elapsed() < Duration::from_secs(10) {
        return;
    }
    let s = c.core.stats;
    let frames = frame.saturating_sub(f0).max(1) as f64;
    let calls = s.calls - s0.calls;
    let flushes = s.flushes - s0.flushes;
    let reasons: Vec<String> = FlushReason::ALL
        .iter()
        .map(|&r| {
            format!(
                "{}={}",
                r.name(),
                s.reasons[r as usize] - s0.reasons[r as usize]
            )
        })
        .collect();
    // M10: taken here (not in the macro), so they reset every line.
    let ecl_tids = c.ecl_tids.take_line();
    let flush_tids = c.flush_tids.take_line();
    tracing::info!(
        frames = frames as u64,
        queued = s.parked - s0.parked,
        calls,
        flushes,
        ratio = format!("{:.2}x", calls as f64 / flushes.max(1) as f64),
        calls_per_frame = format!("{:.1}", calls as f64 / frames),
        flushes_per_frame = format!("{:.1}", flushes as f64 / frames),
        lists_per_flush = format!(
            "{:.2}",
            (s.flushed_lists - s0.flushed_lists) as f64 / flushes.max(1) as f64
        ),
        park_ms = format!("{:.2}", (c.park_ns - p0) as f64 / 1e6 / frames),
        sig_parked = s.sig_parked - s0.sig_parked,
        sig_polls = sig_polls - q0,
        perq_parallel_parks = s.perq_parallel_parks - s0.perq_parallel_parks,
        reasons = format!("[{}]", reasons.join(" ")),
        // F3: fence polls that handed their age flush to the breaker,
        // and the flushes it ran for them (since the start).
        poll_kicks = KICKS.load(Ordering::Relaxed),
        kick_flushes = KICK_FLUSHES.load(Ordering::Relaxed),
        // F1: page calls that left flushes on the pipe (since the start).
        pages_behind_pipe = PAGES_BEHIND.load(Ordering::Relaxed),
        // Wave 18B: dry-card flushes at the park and by the breaker
        // (since the start; `w18b` = the switch now).
        w18b = crate::w18b_opt(),
        w18b_dry_park = W18B_DRY_PARK.load(Ordering::Relaxed),
        w18b_dry_tick = W18B_DRY_TICK.load(Ordering::Relaxed),
        // W39-3: wakes by a queue going dry, and breaker passes after
        // one that flushed (since the start; `w39_dry` = the switch).
        w39_dry = dry_flush_on(),
        w39_dry_wake = W39_DRY_WAKE.load(Ordering::Relaxed),
        w39_dry_wake_flush = W39_DRY_WAKE_FLUSH.load(Ordering::Relaxed),
        ecl_tids,
        flush_tids,
        "ecl_coalesce: ExecuteCommandLists calls parked and flushed (10 s; park_ms per frame)"
    );
    c.line = Some((Instant::now(), frame, s, c.park_ns, sig_polls));
}
