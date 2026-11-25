//! Diagnostics: why a submission settles the flights for "title memory
//! changed under shader writes" (`crate::host::stale_under_flights` and
//! `Shadow::merge_under_writes`): which copy, which range shaders may be
//! writing, and for view memory what last opened the blocks the title wrote
//! there (`crate::watch::block_story`): a title write that faulted, a write
//! through the kernel, our own, the runtime's section writes, or the same
//! at another address that shows the pages (an alias).
//!
//! One line per settle (the first [`MOST_LINES`]), each with the running
//! totals by reason; and the pages merged without a settle, by what opened
//! them, so the two can be told apart.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The copy's memory is not write-watched and not a view.
pub(crate) const NOT_WATCHED: usize = 0;
/// Neither the journal, the kernel nor the guards could say what was
/// written in the range.
pub(crate) const NO_ANSWER: usize = 1;
/// More changed runs than may go up to a copy in the card's memory.
pub(crate) const RUNS_OUT: usize = 2;
/// A copy in PC memory with no snapshot to merge against.
pub(crate) const NO_SNAPSHOT: usize = 3;

const NAMES: [&str; 4] = [
    "copy not watched",
    "no answer for the range",
    "over 512 changed runs",
    "no snapshot",
];

static WHY: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static LINES: AtomicU64 = AtomicU64::new(0);
const MOST_LINES: u64 = 600;
/// Pages merged without a settle, by what last opened their block
/// (`crate::watch::opened`, low nibble; +16 with the alias bit).
static MERGED_BY: [AtomicU64; 32] = [const { AtomicU64::new(0) }; 32];

/// Of the pages merged under flights into copies in the card's memory, by
/// opener: pages, their changed runs, and pages sent masked
/// (`crate::merge_mask`).
static RUNS_BY: [[AtomicU64; 3]; 32] = [const { [const { AtomicU64::new(0) }; 3] }; 32];

/// What one page's block looks like now, for a line.
fn story(page: usize) -> String {
    // A page of the copies is a guard block (both 64 KiB).
    let (why, protected, clean, absent, busy, aliases) = crate::watch::block_story(page);
    let mut s = format!(
        "{:#x}:{}{}{}{}{}",
        page * crate::watch::PAGE,
        crate::watch::opened::name(why),
        if protected { "" } else { ",unguarded" },
        if clean { ",clean" } else { "" },
        if absent { ",absent" } else { "" },
        if busy { ",busy" } else { "" },
    );
    if let Some(first) = aliases.first() {
        s += &format!(
            ",{} alias(es) first {:#x}",
            aliases.len(),
            first * crate::watch::PAGE
        );
    }
    s
}

/// A copy's merge under flights gave up: the flights will be settled.
/// `pages`: the copy's pages the title wrote in the range (as far as known);
/// `runs`: changed runs found, where that is the reason.
#[allow(clippy::too_many_arguments)]
pub(crate) fn settle(
    why: usize,
    copy: (usize, usize),
    card: bool,
    watched: u8,
    busy: (usize, usize),
    pages: &[usize],
    runs: usize,
) {
    WHY[why].fetch_add(1, Relaxed);
    let n = LINES.fetch_add(1, Relaxed);
    if n >= MOST_LINES {
        return;
    }
    let mut by: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for &p in pages {
        let (w, ..) = crate::watch::block_story(p);
        *by.entry(crate::watch::opened::name(w)).or_default() += 1;
    }
    let listed: Vec<String> = pages.iter().take(6).map(|&p| story(p)).collect();
    let first = if pages.is_empty() {
        story(busy.0 / crate::watch::PAGE)
    } else {
        String::new()
    };
    let totals: Vec<String> = WHY
        .iter()
        .zip(NAMES)
        .map(|(c, name)| format!("{name} {}", c.load(Relaxed)))
        .collect();
    tracing::info!(
        "stale settle {}: {}; copy {:#x}+{:#x} ({}, watched {}), shaders' range {:#x}..{:#x} ({} KiB); \
         {} page(s) the title wrote there by opener {:?}, {} changed run(s); pages: {}{}; totals: {}",
        n + 1,
        NAMES[why],
        copy.0,
        copy.1,
        if card { "card" } else { "PC" },
        watched,
        busy.0,
        busy.1,
        (busy.1 - busy.0) >> 10,
        pages.len(),
        by,
        runs,
        listed.join(" "),
        first,
        totals.join(", "),
    );
}

/// A page merged under flights without a settle; its opener.
pub(crate) fn merged(page: usize) -> usize {
    let (w, ..) = crate::watch::block_story(page);
    let w = (w & 0x1f) as usize;
    MERGED_BY[w].fetch_add(1, Relaxed);
    w
}

/// A page of a copy in the card's memory merged under flights: its
/// opener ([`merged`]), its changed runs, and whether it went masked.
pub(crate) fn merged_runs(opener: usize, runs: usize, masked: bool) {
    let c = &RUNS_BY[opener];
    c[0].fetch_add(1, Relaxed);
    c[1].fetch_add(runs as u64, Relaxed);
    c[2].fetch_add(u64::from(masked), Relaxed);
}

/// The report's line: merged pages by opener since the last one.
pub(crate) fn line(frames: f64) {
    let parts: Vec<String> = MERGED_BY
        .iter()
        .enumerate()
        .filter_map(|(w, c)| {
            let n = c.swap(0, Relaxed);
            let [cards, runs, masked] = RUNS_BY[w].each_ref().map(|c| c.swap(0, Relaxed));
            (n > 0).then(|| {
                format!(
                    "{} {:.1}{}",
                    crate::watch::opened::name(w as u8),
                    n as f64 / frames,
                    if cards > 0 {
                        format!(
                            " (card {:.1}, {:.0} runs a page, masked {:.1})",
                            cards as f64 / frames,
                            runs as f64 / cards as f64,
                            masked as f64 / frames
                        )
                    } else {
                        String::new()
                    }
                )
            })
        })
        .collect();
    let totals: Vec<String> = WHY
        .iter()
        .zip(NAMES)
        .map(|(c, name)| format!("{name} {}", c.load(Relaxed)))
        .collect();
    tracing::info!(
        "stale under flights: pages merged without a settle per frame, by opener: {}; settles so far: {}",
        if parts.is_empty() {
            "none".to_string()
        } else {
            parts.join(", ")
        },
        totals.join(", "),
    );
}
