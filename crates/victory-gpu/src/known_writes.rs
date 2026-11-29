//! Known writes: title memory that a writer we know of changed, with the
//! moment it did, for consumers that would otherwise ask the watch and the
//! guards (redesign-cpu-2026-11-30 stage 2b, stage 3's S3.2).
//!
//! A write is noted by the writer at its completion point:
//! - DirectStorage, at a plain address or into physical pages
//!   ([`crate::watch::title_memory_written`]);
//! - a kernel read into title memory (file reads; [`crate::watch::Writing`]'s drop);
//! - a remap: the range shows other pages now ([`crate::watch::title_memory_remapped`]);
//! - lazy copy-back's delivery ([`crate::watch::owner_written`]);
//! - the layout library's copy into a texture (`xg.rs`, [`layout_copy`]).
//!
//! Every 64 KiB page written gets the next sequence number, by title
//! address, and also by physical page (section, page) where the address is
//! in a view of a section ([`crate::inplace::physical_runs`]): a write
//! through one alias, or through a view of our own, reaches every address
//! that shows the page. A consumer keeps the number it last took
//! ([`now`]) and asks whether anything it reads was written since
//! ([`written_since`]); nobody clears anything.
//!
//! Noted only while a consumer is on (`VICTORY_TEX_BY_WRITE`); otherwise
//! every call returns at once.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const PAGE: usize = 64 << 10;

/// Who wrote.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Kind {
    /// DirectStorage at a plain address.
    Storage = 0,
    /// DirectStorage into physical pages, at an address that shows them.
    StoragePages = 1,
    /// A kernel read into title memory (files).
    Kernel = 2,
    /// The range shows other pages now.
    Remap = 3,
    /// Lazy copy-back delivered.
    CopyBack = 4,
    /// The layout library copied into a texture.
    Layout = 5,
}

pub(crate) const KINDS: [&str; 6] = [
    "storage",
    "storage pages",
    "kernel",
    "remap",
    "copy-back",
    "layout",
];

/// Calls and bytes noted, by [`Kind`].
pub(crate) static NOTED: [[AtomicU64; 2]; 6] = [const { [const { AtomicU64::new(0) }; 2] }; 6];

static SEQ: AtomicU64 = AtomicU64::new(1);

/// Pages by (space, page number), each with the number of its last write:
/// space 0 is title addresses, any other a section's handle.
static PAGES: Mutex<BTreeMap<(usize, usize), u64>> = Mutex::new(BTreeMap::new());

/// Whether writes are noted at all.
pub(crate) fn on() -> bool {
    crate::tex_by_write::mode() != 0
}

/// The current number: what was written after this has a larger one.
pub(crate) fn now() -> u64 {
    SEQ.load(Relaxed)
}

/// `[at, at + len)` was written by `kind`.
pub(crate) fn note(at: usize, len: usize, kind: Kind) {
    if len == 0 || !on() {
        return;
    }
    NOTED[kind as usize][0].fetch_add(1, Relaxed);
    NOTED[kind as usize][1].fetch_add(len as u64, Relaxed);
    let seq = SEQ.fetch_add(1, Relaxed) + 1;
    let end = at.saturating_add(len);
    let runs = crate::inplace::physical_runs(at, len);
    let mut pages = PAGES.lock().unwrap_or_else(|e| e.into_inner());
    for page in at / PAGE..end.div_ceil(PAGE) {
        pages.insert((0, page), seq);
    }
    // A remap changes what an address shows, not the pages' bytes.
    if matches!(kind, Kind::Remap) {
        return;
    }
    for (section, byte, n) in runs {
        for page in byte / PAGE..(byte + n).div_ceil(PAGE) {
            pages.insert((section, page), seq);
        }
    }
}

/// Whether `[at, at + len)` was written after `seen` ([`now`]), at its
/// addresses or in the physical pages they show.
pub(crate) fn written_since(at: usize, len: usize, seen: u64) -> bool {
    let end = at.saturating_add(len);
    let runs = crate::inplace::physical_runs(at, len);
    let pages = PAGES.lock().unwrap_or_else(|e| e.into_inner());
    if pages
        .range((0, at / PAGE)..(0, end.div_ceil(PAGE)))
        .any(|(_, &s)| s > seen)
    {
        return true;
    }
    runs.into_iter().any(|(section, byte, n)| {
        pages
            .range((section, byte / PAGE)..(section, (byte + n).div_ceil(PAGE)))
            .any(|(_, &s)| s > seen)
    })
}

/// The layout library (`xg_xs.dll`'s copy into a subresource) wrote
/// `[at, at + len)` of a texture.
pub fn layout_copy(at: usize, len: usize) {
    note(at, len, Kind::Layout);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_write_is_seen_after_and_not_before() {
        let _on = crate::tex_by_write::TEST_MODE.with(|m| m.set(Some(1)));
        let at = 0x7_0000_0000;
        let before = now();
        assert!(!written_since(at, 3 * PAGE, before));
        note(at + PAGE + 5, 10, Kind::Kernel);
        assert!(written_since(at, 3 * PAGE, before));
        assert!(!written_since(at + 2 * PAGE, PAGE, before));
        assert!(!written_since(at, 3 * PAGE, now()));
        crate::tex_by_write::TEST_MODE.with(|m| m.set(None));
    }
}
