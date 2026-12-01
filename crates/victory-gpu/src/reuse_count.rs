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
    /// A table read at its title slots (under the host's cap), keyed by its
    /// address, length and records: what homes made once would carry from
    /// frame to frame under route B (cpath/homes-routeB-plan-2026-12-01.md).
    TitleTable = 3,
}

const KINDS: usize = 4;
const NAMES: [&str; KINDS] = [
    "graphics tables",
    "compute tables",
    "buffer views",
    "tables at their title slots",
];
const STRIPES: usize = 16;

/// Per kind, by stripe: key → the last frame it was seen in.
static SEEN: [[Mutex<Option<HashMap<u128, u64>>>; STRIPES]; KINDS] =
    [const { [const { Mutex::new(None) }; STRIPES] }; KINDS];

/// Since the last frame-rate line, per kind: seen, hits (seen in one of
/// the two frames before), repeats within the frame.
static COUNTS: [[AtomicU64; 3]; KINDS] = [const { [const { AtomicU64::new(0) }; 3] }; KINDS];

/// How a piece of work was seen before.
#[derive(Clone, Copy)]
pub(crate) enum Seen {
    /// In one of the two frames before: a cross-frame cache would skip it.
    Hit = 0,
    /// Earlier in this frame.
    Repeat = 1,
    /// Not lately.
    New = 2,
}

/// What a table made afresh holds: buffer views only, constant buffers
/// (and buffer views), or textures. Buffer views are what a first stage of
/// the cache would keep.
#[derive(Clone, Copy)]
pub(crate) enum Class {
    BufferOnly = 0,
    WithCbv = 1,
    WithTexture = 2,
    /// Host buffer views ([`Kind::BufferView`]), timed by themselves.
    BufferView = 3,
}

const CLASSES: usize = 4;
const CLASS_NAMES: [&str; CLASSES] = [
    "tables of buffer views only",
    "tables with constant buffers",
    "tables with textures",
    "host buffer views (inside the tables' time)",
];

/// Since the last frame-rate line, per class and per [`Seen`]: how many,
/// and the nanoseconds the work took (on the recording threads).
static TIMES: [[[AtomicU64; 2]; 3]; CLASSES] =
    [const { [const { [const { AtomicU64::new(0) }; 2] }; 3] }; CLASSES];

/// Times a piece of work from now to its drop, for its class and how it
/// was seen.
pub(crate) struct Timed(Class, Seen, std::time::Instant);

impl Timed {
    pub(crate) fn new(class: Class, seen: Seen) -> Timed {
        Timed(class, seen, std::time::Instant::now())
    }
}

impl Drop for Timed {
    fn drop(&mut self) {
        let t = &TIMES[self.0 as usize][self.1 as usize];
        t[0].fetch_add(1, Ordering::Relaxed);
        t[1].fetch_add(self.2.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

/// Notes work of `kind` decided by `key`: how it was seen.
pub(crate) fn note(kind: Kind, key: u128) -> Seen {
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
            Seen::Repeat
        }
        Some(at) if at + 2 >= frame => {
            c[1].fetch_add(1, Ordering::Relaxed);
            Seen::Hit
        }
        _ => Seen::New,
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
    // The time: per class, ms a frame in all and of it on hits (what a
    // cross-frame cache would save, less its own lookups).
    for (c, name) in CLASS_NAMES.iter().enumerate() {
        let t = &TIMES[c];
        let take = |s: usize| {
            [
                t[s][0].swap(0, Ordering::Relaxed),
                t[s][1].swap(0, Ordering::Relaxed),
            ]
        };
        let (hit, repeat, new) = (take(0), take(1), take(2));
        let n = hit[0] + repeat[0] + new[0];
        let all = hit[1] + repeat[1] + new[1];
        let ms = |x: u64| x as f64 / 1e6 / frames;
        text.push_str(&format!(
            "; {name}: {:.0} a frame, {:.2} ms a frame in all, {:.2} ms of it on ones seen in the two frames before ({:.0} %), {:.2} ms on repeats in the frame",
            n as f64 / frames,
            ms(all),
            ms(hit[1]),
            if all == 0 { 0.0 } else { hit[1] as f64 * 100.0 / all as f64 },
            ms(repeat[1]),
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
        let _ = note(Kind::BufferView, key);
        assert!(matches!(note(Kind::BufferView, key), Seen::Repeat));
        let c = &COUNTS[Kind::BufferView as usize];
        assert!(c[0].load(Ordering::Relaxed) >= 2);
        assert!(c[2].load(Ordering::Relaxed) >= 1);
    }
}
