//! Spare staging buffers made ahead of a streaming burst
//! (`VICTORY_STAGING_PREFILL=1`; off by default).
//!
//! The pool of spare staging buffers (`crate::texture::staging_buffer`)
//! fills only as staging buffers are let go, so a streaming burst finds
//! none of the size it asks for and the recording thread that asks makes
//! one (a quarter of a millisecond or more each, mostly the graphics
//! kernel): run 274, with `VICTORY_LOD_STAGING`, still made 7,323 a run,
//! 92 per long frame of the opening cinematic, against 248 taken spare.
//!
//! With the switch, an ask that finds none of its size spare is noted by
//! its size, and a thread of ours ([`run`]) makes spare buffers of the
//! sizes asked for lately, so the next asks of the burst find one: as
//! many as were missed in about the last second (halved every half
//! second), up to 32 of a size, at most 64 MiB a round, and never past
//! what the pool keeps spare (`crate::texture::spare_room`). New buffers
//! are zeros, as a staging buffer must start.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

/// Size classes: powers of two from 64 KiB (2^16) to 32 MiB (2^25).
const LOW: u32 = 16;
const CLASSES: usize = 10;

/// Whether the switch is on.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_STAGING_PREFILL").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "spare staging buffers are made ahead, of the sizes a streaming burst asked for and found none of \
                 (VICTORY_STAGING_PREFILL=1)"
            );
        }
        on
    })
}

/// Misses lately, by size class (halved every half second).
static MISSED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
/// Woken at a miss.
static WAKE: (Mutex<bool>, Condvar) = (Mutex::new(false), Condvar::new());
static STARTED: AtomicBool = AtomicBool::new(false);
/// Since the last frame line: buffers made ahead, and their bytes.
static MADE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn class(size: u64) -> Option<usize> {
    let log = size.trailing_zeros();
    (size.is_power_of_two() && (LOW..LOW + CLASSES as u32).contains(&log))
        .then(|| (log - LOW) as usize)
}

/// An ask for a pooled buffer of `size` bytes (a power of two) found none
/// spare.
pub(crate) fn missed(size: u64) {
    if !on() {
        return;
    }
    let Some(c) = class(size) else {
        return;
    };
    MISSED[c].fetch_add(1, Relaxed);
    if !STARTED.swap(true, Relaxed)
        && std::thread::Builder::new()
            .name("victory-stage-prefill".into())
            .spawn(run)
            .is_err()
    {
        STARTED.store(false, Relaxed);
        return;
    }
    let (woken, wake) = &WAKE;
    *woken.lock().unwrap_or_else(|e| e.into_inner()) = true;
    wake.notify_one();
}

/// How many of a class to make now: what was missed lately less what is
/// spare, at most 32.
fn wanted(missed: u64, spare: usize) -> usize {
    (missed.min(32) as usize).saturating_sub(spare)
}

/// The thread: woken at a miss or every 50 ms, makes what is wanted.
fn run() {
    let mut halved = Instant::now();
    loop {
        {
            let (woken, wake) = &WAKE;
            let mut w = woken.lock().unwrap_or_else(|e| e.into_inner());
            if !*w {
                w = wake
                    .wait_timeout(w, Duration::from_millis(50))
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
            }
            *w = false;
        }
        if halved.elapsed() >= Duration::from_millis(500) {
            halved = Instant::now();
            for m in &MISSED {
                let _ = m.fetch_update(Relaxed, Relaxed, |v| Some(v / 2));
            }
        }
        let Some(host) = crate::host::host() else {
            continue;
        };
        let mut budget: u64 = 64 << 20;
        // Small sizes first: most asks are small, and they are cheap.
        for (c, m) in MISSED.iter().enumerate() {
            let size = 1u64 << (LOW + c as u32);
            let want = wanted(m.load(Relaxed), crate::texture::spare_count(size));
            for _ in 0..want {
                if size > budget || !crate::texture::spare_room(size) {
                    break;
                }
                let Some((buffer, data)) = host.upload_buffer(size) else {
                    break;
                };
                if !crate::texture::spare_put(size, buffer, data) {
                    break;
                }
                budget -= size;
                MADE[0].fetch_add(1, Relaxed);
                MADE[1].fetch_add(size, Relaxed);
            }
        }
    }
}

/// The line per frame, with the late-wait lines (when the switch is on).
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let made = MADE.each_ref().map(|m| m.swap(0, Relaxed) as f64 / frames);
    tracing::info!(
        "staging buffers made ahead per frame (VICTORY_STAGING_PREFILL=1): {:.1}, {:.1} MB",
        made[0],
        made[1] / 1e6
    );
}

#[cfg(test)]
mod tests {
    /// Sizes map to classes from 64 KiB to 32 MiB, powers of two only.
    #[test]
    fn classes_are_the_pooled_sizes() {
        assert_eq!(super::class(64 << 10), Some(0));
        assert_eq!(super::class(32 << 20), Some(9));
        assert_eq!(super::class(64 << 20), None);
        assert_eq!(super::class(32 << 10), None);
        assert_eq!(super::class((64 << 10) + 1), None);
    }

    /// What is made: the misses less what is spare, at most 32.
    #[test]
    fn wanted_is_the_misses_less_the_spare_ones() {
        assert_eq!(super::wanted(10, 3), 7);
        assert_eq!(super::wanted(2, 5), 0);
        assert_eq!(super::wanted(100, 0), 32);
    }
}
