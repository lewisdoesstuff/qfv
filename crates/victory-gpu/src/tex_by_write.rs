//! `VICTORY_TEX_BY_WRITE`: texture uploads by write. A title texture's
//! staging buffer is detiled again when a known writer touched its memory
//! ([`crate::known_writes`]), instead of asking the watch, the guards and
//! the turn hashes at every submission that samples it
//! ([`crate::texture::Staging::refresh`]).
//!
//! - unset or `0`: off, nothing noted.
//! - `count`: textures are refreshed as today; the feed is kept beside it,
//!   and each refresh is tallied by what found the change: both, asking
//!   only (a writer we do not know of, as a title thread's own store),
//!   or the feed only (written with the same bytes, or asking missed it).
//! - `1`: by write. A texture detiled once is detiled again only when the
//!   feed says its memory was written; the asking is not done.
//!
//! Tallied in bytes of texture memory, logged every 30 s; the first
//! textures found by asking only are named (address, bytes), as the
//! writers still unknown.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_MODE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// 0: off; 1: count; 2: by write.
pub(crate) fn mode() -> u8 {
    #[cfg(test)]
    if let Some(m) = TEST_MODE.with(std::cell::Cell::get) {
        return m;
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("VICTORY_TEX_BY_WRITE")
            .as_deref()
            .map(str::trim)
        {
            Ok("count") => 1,
            Ok("1") => 2,
            _ => 0,
        }
    })
}

/// Refreshes since the last line, and their texture bytes: detiled with
/// the feed and the asking both saying written; by the asking only; the
/// feed said written and nothing changed; neither (kept); skipped by
/// write (`1`: not asked).
static TALLY: [[AtomicU64; 2]; 5] = [const { [const { AtomicU64::new(0) }; 2] }; 5];
const NAMES: [&str; 5] = [
    "both",
    "asking only",
    "write only, unchanged",
    "neither",
    "not asked",
];
static LINE_AT: AtomicU64 = AtomicU64::new(0);
static NAMED: AtomicU64 = AtomicU64::new(0);

/// Whether the feed is trusted now: `1`, or under `count` the switch
/// `VICTORY_TEX_BY_WRITE_SKIP` (`toggled!`, off: an in-run A/B bit). A flip
/// back is safe: the asking then answers from its own last stamp.
pub(crate) fn trusted() -> bool {
    match mode() {
        2 => true,
        1 => crate::toggled!("VICTORY_TEX_BY_WRITE_SKIP"),
        _ => false,
    }
}

/// Memory where a texture changed with no known writer (by address): a
/// texture made again there stays on the asking too.
static LEARNED: std::sync::Mutex<Option<std::collections::HashSet<usize>>> =
    std::sync::Mutex::new(None);

/// Whether a texture at `at` changed with no known writer before.
pub(crate) fn learned(at: usize) -> bool {
    LEARNED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|s| s.contains(&at))
}

/// Before a refresh of a texture at `[at, at + len)` that last took the
/// feed at `seen` (0: never detiled): whether the feed says written, and
/// whether the refresh is skipped (`trust`, detiled before, not written).
pub(crate) fn before(at: usize, len: usize, seen: u64, trust: bool) -> (bool, bool) {
    let written = seen == 0 || crate::known_writes::written_since(at, len, seen);
    let skip = trust && !written;
    if skip {
        tally(4, len);
    }
    (written, skip)
}

/// After a refresh that ran: `written` as [`before`] said, `detiled`
/// whether it detiled, `shape` the texture's width, height and format.
/// True if it changed with no known writer (it is then learned).
pub(crate) fn after(at: usize, len: usize, written: bool, detiled: bool, shape: [u32; 3]) -> bool {
    let slot = match (written, detiled) {
        (true, true) => 0,
        (false, true) => 1,
        (true, false) => 2,
        (false, false) => 3,
    };
    tally(slot, len);
    if slot != 1 {
        return false;
    }
    let new = LEARNED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default)
        .insert(at);
    if new && NAMED.fetch_add(1, Relaxed) < 100 {
        tracing::info!(
            at = format_args!("{at:#x}"),
            bytes = len,
            width = shape[0],
            height = shape[1],
            format = shape[2],
            "texture by write (VICTORY_TEX_BY_WRITE): changed with no known writer; kept on the asking"
        );
    }
    true
}

fn tally(slot: usize, len: usize) {
    TALLY[slot][0].fetch_add(1, Relaxed);
    TALLY[slot][1].fetch_add(len as u64, Relaxed);
    let now = crate::host::coarse_ms();
    let last = LINE_AT.load(Relaxed);
    if last == 0 {
        LINE_AT.store(now, Relaxed);
        return;
    }
    if now < last + 30_000
        || LINE_AT
            .compare_exchange(last, now, Relaxed, Relaxed)
            .is_err()
    {
        return;
    }
    let secs = (now - last) as f64 / 1000.0;
    let mut line = String::new();
    for (k, name) in NAMES.iter().enumerate() {
        let n = TALLY[k][0].swap(0, Relaxed);
        let b = TALLY[k][1].swap(0, Relaxed);
        line += &format!(
            "; {name} {:.0}/s {:.1} MB/s",
            n as f64 / secs,
            b as f64 / secs / 1e6
        );
    }
    let mut noted = String::new();
    for (k, name) in crate::known_writes::KINDS.iter().enumerate() {
        let n = crate::known_writes::NOTED[k][0].swap(0, Relaxed);
        let b = crate::known_writes::NOTED[k][1].swap(0, Relaxed);
        if n != 0 {
            noted += &format!(
                " {name} {:.0}/s {:.1} MB/s",
                n as f64 / secs,
                b as f64 / secs / 1e6
            );
        }
    }
    tracing::info!("texture by write (VICTORY_TEX_BY_WRITE) refreshes{line}; known writes:{noted}");
}
