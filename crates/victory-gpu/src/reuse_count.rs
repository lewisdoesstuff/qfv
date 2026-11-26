//! How much of a frame's descriptor work repeats the frame before's
//! (`VICTORY_REUSE_COUNT=1`, diagnostics): the hit rate a translation made
//! once and kept across frames would get, by kind of work.
//!
//! Run 363's profile put ~10 ms a busy recording thread in `bind`'s
//! descriptor work: tables made afresh into dynamic slots (`State::tables`)
//! and the host buffer views made into them (`buffer_srv`, `buffer_uav`).
//! Each is noted here by what decides its result (a table: its place, its
//! slot count and its records; a buffer view: its title address, bytes and
//! description). One seen in one of the two frames before is a hit (the
//! work a cross-frame cache would skip); one seen earlier this same frame
//! is a repeat (the per-list cache, `fresh_tables`, has some of those
//! already); anything else is new.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// Whether the work is counted.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REUSE_COUNT").is_some_and(|v| v == "1"))
}

/// The kinds of descriptor work counted.
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    /// A table made afresh for a draw (graphics root signature).
    GraphicsTable = 0,
    /// A table made afresh for a dispatch (compute root signature).
    ComputeTable = 1,
    /// A host view of a title buffer (shader resource or unordered access).
    BufferView = 2,
}

const KINDS: usize = 3;
const NAMES: [&str; KINDS] = ["graphics tables", "compute tables", "buffer views"];
const STRIPES: usize = 16;

/// Per kind, by stripe: key → the last frame it was seen in.
static SEEN: [[Mutex<Option<HashMap<u128, u64>>>; STRIPES]; KINDS] =
    [const { [const { Mutex::new(None) }; STRIPES] }; KINDS];

/// Since the last frame-rate line, per kind: seen, hits (seen in one of
/// the two frames before), repeats within the frame.
static COUNTS: [[AtomicU64; 3]; KINDS] = [const { [const { AtomicU64::new(0) }; 3] }; KINDS];

/// Notes work of `kind` decided by `key`.
pub(crate) fn note(kind: Kind, key: u128) {
    let frame = crate::frame::current();
    let k = kind as usize;
    let stripe = (key as usize ^ (key >> 64) as usize) % STRIPES;
    let last = {
        let mut seen = SEEN[k][stripe].lock().unwrap_or_else(|e| e.into_inner());
        let seen = seen.get_or_insert_with(HashMap::new);
        // Kept small: what has not been seen in 8 frames goes, every 64th
        // frame (an entry past that is no hit).
        if frame % 64 == 0 && seen.len() > 1024 {
            seen.retain(|_, at| *at + 8 >= frame);
        }
        seen.insert(key, frame)
    };
    let c = &COUNTS[k];
    c[0].fetch_add(1, Ordering::Relaxed);
    match last {
        Some(at) if at == frame => {
            c[2].fetch_add(1, Ordering::Relaxed);
        }
        Some(at) if at + 2 >= frame => {
            c[1].fetch_add(1, Ordering::Relaxed);
        }
        _ => {}
    }
}

/// A key from words.
pub(crate) fn key(words: &[u64]) -> u128 {
    // SAFETY: `u64` has no padding.
    let bytes = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) };
    crate::bytes::content_hash(bytes)
}

/// The frame-rate line's text: per kind, how many a frame, and of them the
/// share seen in the two frames before, and the share repeated in the
/// frame.
pub(crate) fn line(frames: f64) -> String {
    let mut text = String::new();
    for (k, name) in NAMES.iter().enumerate() {
        let [n, hits, repeats] = COUNTS[k].each_ref().map(|c| c.swap(0, Ordering::Relaxed));
        let pct = |x: u64| {
            if n == 0 {
                0.0
            } else {
                x as f64 * 100.0 / n as f64
            }
        };
        if !text.is_empty() {
            text.push_str("; ");
        }
        text.push_str(&format!(
            "{name} {:.0} a frame: {:.1} % as one of the two frames before, {:.1} % again in the frame, {:.1} % new",
            n as f64 / frames,
            pct(hits),
            pct(repeats),
            100.0 - pct(hits) - pct(repeats),
        ));
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A key seen again in the frame is a repeat; the three counts add up.
    #[test]
    fn a_key_seen_again_in_the_frame_is_a_repeat() {
        let key = super::key(&[1, 2, 3]);
        assert_ne!(key, super::key(&[1, 2, 4]));
        note(Kind::BufferView, key);
        note(Kind::BufferView, key);
        let c = &COUNTS[Kind::BufferView as usize];
        assert!(c[0].load(Ordering::Relaxed) >= 2);
        assert!(c[2].load(Ordering::Relaxed) >= 1);
    }
}
