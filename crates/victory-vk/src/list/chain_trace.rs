//! `VICTORY_VK_CHAIN_TRACE=<hash prefix>,..` (diagnostic, main 12-12: the
//! DLSS brightness flash, an exposure-chain race that a full barrier on
//! either side of the histogram builder hides): what the recorder does
//! around the dispatches of named programs. Each recording thread keeps its
//! last [`RING`] recorder events (title barriers as decoded, barriers dropped
//! after a discard, barriers emitted with their final masks, clears, passes,
//! dispatches); a dispatch of a named program logs them, itself, and the
//! next [`AFTER`] events. At most [`MAX_LINES`] lines.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

const RING: usize = 40;
const AFTER: u32 = 24;
const MAX_LINES: u32 = 60_000;

static LINES: AtomicU32 = AtomicU32::new(0);

thread_local! {
    static STATE: RefCell<(VecDeque<String>, u32)> = const { RefCell::new((VecDeque::new(), 0)) };
}

fn programs() -> &'static [String] {
    static P: OnceLock<Vec<String>> = OnceLock::new();
    P.get_or_init(|| {
        let p: Vec<String> = std::env::var("VICTORY_VK_CHAIN_TRACE")
            .map(|v| {
                v.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .collect()
            })
            .unwrap_or_default();
        if !p.is_empty() {
            tracing::warn!(programs = ?p, "vk: recorder events around these programs' dispatches are logged (VICTORY_VK_CHAIN_TRACE, diagnostic)");
        }
        p
    })
}

/// Whether the trace is on.
#[inline]
pub fn on() -> bool {
    !programs().is_empty()
}

/// Whether `hash` is a traced program.
pub fn named(hash: &str) -> bool {
    programs().iter().any(|p| hash.starts_with(p.as_str()))
}

fn say(line: &str) {
    if LINES.fetch_add(1, Relaxed) < MAX_LINES {
        tracing::info!("vk chain: {line}");
    }
}

/// One recorder event (`what` is only called when the trace is on).
#[inline]
pub fn note(what: impl FnOnce() -> String) {
    if !on() {
        return;
    }
    let line = what();
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        if s.1 > 0 {
            s.1 -= 1;
            say(&format!("  after: {line}"));
        } else {
            if s.0.len() == RING {
                s.0.pop_front();
            }
            s.0.push_back(line);
        }
    });
}

/// A dispatch of a traced program: the events before it, it, and (through
/// [`note`]) the ones after.
pub fn hit(what: &str) {
    if !on() {
        return;
    }
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        let before: Vec<String> = s.0.drain(..).collect();
        if s.1 == 0 {
            say(&format!("---- {what}"));
        } else {
            say(&format!("  HIT: {what}"));
        }
        // Inside an after window too: whatever the ring holds.
        for b in &before {
            say(&format!("  before: {b}"));
        }
        s.1 = AFTER;
    });
}
