//! Diagnostics: why a submission waits for flights to land before it is
//! prepared because it reads title memory they may write
//! (`crate::host::late_blocked`, "title memory read"): the kind of read (a
//! title buffer copy, a fill of upload memory, a texture), the range read,
//! the flights' range it touches (as declared: whole copies, often), and
//! the host copies that hold each. One line per wait (the first
//! [`MOST_LINES`]).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static LINES: AtomicU64 = AtomicU64::new(0);
const MOST_LINES: u64 = 600;

fn copy_of(at: usize, len: usize) -> String {
    match crate::shadow::find(at as u64, len.max(1) as u64) {
        Some(s) => {
            let (start, bytes) = s.extent();
            format!(
                "copy {start:#x}+{bytes:#x} ({})",
                if s.carded() { "card" } else { "PC" }
            )
        }
        None => "no copy".into(),
    }
}

/// A read of `[at, at + len)` (`kind`) touches `written`, the flights'
/// ranges (in order, joined).
pub(crate) fn blocked(kind: &str, at: usize, len: usize, written: &[(usize, usize)]) {
    let n = LINES.fetch_add(1, Relaxed);
    if n >= MOST_LINES {
        return;
    }
    let end = at + len;
    let touched: Vec<(usize, usize)> = written
        .iter()
        .copied()
        .filter(|&(a, b)| a < end && at < b)
        .collect();
    let overlap: usize = touched.iter().map(|&(a, b)| b.min(end) - a.max(at)).sum();
    let ranges: Vec<String> = touched
        .iter()
        .take(4)
        .map(|&(a, b)| {
            format!(
                "{a:#x}..{b:#x} ({} KiB, {})",
                (b - a) >> 10,
                copy_of(a, b - a)
            )
        })
        .collect();
    tracing::info!(
        "read wait {}: {kind} reads {at:#x}+{len:#x} ({}); {overlap} byte(s) of it in the flights' ranges, {} of them: {}; flights' ranges in all: {} ({} MiB)",
        n + 1,
        copy_of(at, len),
        touched.len(),
        ranges.join(", "),
        written.len(),
        written.iter().map(|&(a, b)| b - a).sum::<usize>() >> 20,
    );
}
