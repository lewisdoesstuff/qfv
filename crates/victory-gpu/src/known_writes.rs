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
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, RwLock};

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
    /// Our descriptor record written into a title slot (`crate::descriptor`).
    Record = 6,
    /// The runtime wrote physical pages through a momentary view of its own
    /// (`crate::watch::title_pages_written`).
    View = 7,
    /// The title unmapped a page it had mapped for a moment, which other
    /// addresses still show ([`title_page_unmapped`]; the push only).
    Unmap = 8,
}

pub(crate) const KINDS: [&str; 9] = [
    "storage",
    "storage pages",
    "kernel",
    "remap",
    "copy-back",
    "layout",
    "descriptor records",
    "momentary views",
    "momentary unmaps",
];

/// Calls and bytes noted, by [`Kind`].
pub(crate) static NOTED: [[AtomicU64; 2]; KINDS.len()] =
    [const { [const { AtomicU64::new(0) }; 2] }; KINDS.len()];

/// The most pages one write notes by address (1 GiB; a saturated `fread`
/// length is not walked page by page): past it, the write notes its first
/// GiB and counts as long ([`LONG`]).
const MOST: usize = (1 << 30) / PAGE;
/// Writes cut at [`MOST`] pages, since the start.
pub(crate) static LONG: AtomicU64 = AtomicU64::new(0);

static SEQ: AtomicU64 = AtomicU64::new(1);

/// Pages by (space, page number), each with the number of its last write:
/// space 0 is title addresses, any other a section's handle.
///
/// A reader-writer lock: the textures' questions (~5,000 a second at the
/// house) do not wait for one another, only for a note (run 775: ~7 µs a
/// question in the game against ~0.1 µs alone). A note takes its number
/// under the lock, so a consumer that read [`now`] before asking sees
/// every note numbered up to it.
static PAGES: RwLock<BTreeMap<(usize, usize), u64>> = RwLock::new(BTreeMap::new());

fn pages_mut() -> std::sync::RwLockWriteGuard<'static, BTreeMap<(usize, usize), u64>> {
    PAGES.write().unwrap_or_else(|e| e.into_inner())
}

fn pages() -> std::sync::RwLockReadGuard<'static, BTreeMap<(usize, usize), u64>> {
    PAGES.read().unwrap_or_else(|e| e.into_inner())
}

/// The next number, taken under [`PAGES`]'s write lock.
fn next(_held: &std::sync::RwLockWriteGuard<'static, BTreeMap<(usize, usize), u64>>) -> u64 {
    SEQ.fetch_add(1, Relaxed) + 1
}

/// Whether writes are noted at all.
pub(crate) fn on() -> bool {
    crate::tex_by_write::mode() != 0 || crate::push::on()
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
    // Descriptor records are not texture bytes, and come ~290k a second
    // (run 772): noted for the push only.
    if matches!(kind, Kind::Record) && !crate::push::on() {
        return;
    }
    NOTED[kind as usize][0].fetch_add(1, Relaxed);
    NOTED[kind as usize][1].fetch_add(len as u64, Relaxed);
    // Records (12 bytes, ~22,700 a frame outside section views in run 792):
    // the push's pages through S3.1's lock-free map from title page to
    // section page, not the views map; nothing kept by address.
    if matches!(kind, Kind::Record) {
        let (first, last) = (at / PAGE, at.saturating_add(len - 1) / PAGE);
        for p in [first, last]
            .into_iter()
            .take(if first == last { 1 } else { 2 })
        {
            match crate::s31::key_of(p * PAGE) {
                Some((section, page)) => {
                    crate::push::queued(section, page as usize * PAGE, 1, kind)
                }
                None => crate::push::outside(kind),
            }
        }
        return;
    }
    let len = if len.div_ceil(PAGE) > MOST {
        LONG.fetch_add(1, Relaxed);
        MOST * PAGE
    } else {
        len
    };
    let end = at.saturating_add(len);
    let runs = crate::inplace::physical_runs(at, len);
    {
        let mut pages = pages_mut();
        let seq = next(&pages);
        for page in at / PAGE..end.div_ceil(PAGE) {
            pages.insert((0, page), seq);
        }
        // A remap changes what an address shows, not the pages' bytes.
        if matches!(kind, Kind::Remap) {
            return;
        }
        for &(section, byte, n) in &runs {
            for page in byte / PAGE..byte.saturating_add(n).div_ceil(PAGE) {
                pages.insert((section, page), seq);
            }
        }
    }
    // `VICTORY_S32`: the physical pages, for the submission's push.
    if crate::push::on() {
        if runs.is_empty() {
            crate::push::outside(kind);
        }
        for (section, byte, n) in runs {
            crate::push::queued(section, byte, n, kind);
        }
    }
}

/// Bytes `[byte, byte + len)` of section `section` were written by `kind`
/// through a view of our own or the runtime's (no title address is
/// involved): the physical pages only. Every address that shows them
/// answers through [`written_since`]'s physical runs.
pub(crate) fn note_pages(section: usize, byte: usize, len: usize, kind: Kind) {
    if len == 0 || !on() {
        return;
    }
    NOTED[kind as usize][0].fetch_add(1, Relaxed);
    NOTED[kind as usize][1].fetch_add(len as u64, Relaxed);
    if matches!(kind, Kind::Remap) {
        return;
    }
    {
        let mut pages = pages_mut();
        let seq = next(&pages);
        for page in byte / PAGE..byte.saturating_add(len).div_ceil(PAGE) {
            pages.insert((section, page), seq);
        }
    }
    {
        let mut r = RECENT.lock().unwrap_or_else(|e| e.into_inner());
        if r.len() == 512 {
            r.pop_front();
        }
        r.push_back((section, byte, len, kind as u8));
    }
    if crate::push::on() {
        crate::push::queued(section, byte, len, kind);
    }
}

/// The last 512 writes by physical page alone ([`note_pages`]): section,
/// offset, bytes, kind. For naming the writer of a texture that changed
/// with no known writer ([`explain`]).
static RECENT: Mutex<std::collections::VecDeque<(usize, usize, usize, u8)>> =
    Mutex::new(std::collections::VecDeque::new());

/// For a texture at `[at, at + len)` that changed with no known writer: the
/// physical runs it shows (as `physical_runs` finds them), and the recent
/// physical-page writes that land in its sections (and in its bytes), as
/// one line.
pub(crate) fn explain(at: usize, len: usize) -> String {
    let runs = crate::inplace::physical_runs(at, len);
    let recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
    let same_section = recent
        .iter()
        .filter(|w| runs.iter().any(|r| r.0 == w.0))
        .count();
    let overlapping = recent
        .iter()
        .filter(|w| {
            runs.iter()
                .any(|r| r.0 == w.0 && w.1 < r.1 + r.2 && r.1 < w.1 + w.2)
        })
        .count();
    let sections: std::collections::BTreeSet<usize> = recent.iter().map(|w| w.0).collect();
    format!(
        "physical runs {} ({} bytes, sections {:?}); of the last {} page writes: {} in its sections, {} on its bytes; their sections {:?}",
        runs.len(),
        runs.iter().map(|r| r.2).sum::<usize>(),
        runs.iter()
            .map(|r| r.0)
            .collect::<std::collections::BTreeSet<_>>(),
        recent.len(),
        same_section,
        overlapping,
        sections
    )
}

/// Whether `[at, at + len)` was written after `seen` ([`now`]), at its
/// addresses or in the physical pages they show. (For consumers without a
/// cache of their own, as S3.2's.)
#[allow(dead_code)]
pub(crate) fn written_since(at: usize, len: usize, seen: u64) -> bool {
    let runs = crate::inplace::physical_runs(at, len);
    written_in(at, len, &runs, seen)
}

/// [`written_since`] for a consumer that keeps the range's physical runs
/// (`cache`; `None`: not taken yet): taken once, and again after its
/// addresses were written or remapped (a remap notes the addresses, and
/// what they show is asked anew). No lock of the views map otherwise
/// (run 773: ~7.5 µs a texture refresh with it, ~5,000 a second).
pub(crate) fn written_since_cached(
    at: usize,
    len: usize,
    seen: u64,
    cache: &Mutex<Option<Vec<(usize, usize, usize)>>>,
) -> bool {
    let mut cache = cache.lock().unwrap_or_else(|e| e.into_inner());
    let runs = cache.get_or_insert_with(|| crate::inplace::physical_runs(at, len));
    let written = written_in(at, len, runs, seen);
    if written {
        *cache = None;
    }
    written
}

fn written_in(at: usize, len: usize, runs: &[(usize, usize, usize)], seen: u64) -> bool {
    let end = at.saturating_add(len);
    let pages = pages();
    if pages
        .range((0, at / PAGE)..(0, end.div_ceil(PAGE)))
        .any(|(_, &s)| s > seen)
    {
        return true;
    }
    runs.iter().any(|&(section, byte, n)| {
        pages
            .range((section, byte / PAGE)..(section, (byte + n).div_ceil(PAGE)))
            .any(|(_, &s)| s > seen)
    })
}

/// Whether the feed is taking notes (for the runtime's callers).
pub fn known_writes_on() -> bool {
    on()
}

/// The title unmapped a page from one address, and `[at, at + len)` is
/// another address that shows the same page (from the runtime's own page
/// table): what the title wrote through the address it unmapped is here
/// too (U4: the title maps existing pages for a moment, ~21 a frame, and
/// unmaps them; run 773's BC textures changed with no other writer).
/// Noted by address only.
pub fn title_alias_unmapped(at: usize, len: usize) {
    if len == 0 || !on() {
        return;
    }
    ALIAS_UNMAPS[0].fetch_add(1, Relaxed);
    ALIAS_UNMAPS[1].fetch_add(len as u64, Relaxed);
    let len = len.min(MOST * PAGE);
    let end = at.saturating_add(len);
    let mut pages = pages_mut();
    let seq = next(&pages);
    for page in at / PAGE..end.div_ceil(PAGE) {
        pages.insert((0, page), seq);
    }
}

/// [`title_alias_unmapped`]'s calls and bytes, since the last line.
pub(crate) static ALIAS_UNMAPS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// [`title_alias_unmapped`]'s physical side, for the push (`VICTORY_S32`):
/// the page at byte `byte` of section `section` (its handle), unmapped from
/// one address while others show it, may have been written through it. One
/// call per page, not per other address; nothing while the push is off (the
/// addresses answer for consumers by title address).
pub fn title_page_unmapped(section: usize, byte: usize) {
    if !crate::push::on() {
        return;
    }
    NOTED[Kind::Unmap as usize][0].fetch_add(1, Relaxed);
    NOTED[Kind::Unmap as usize][1].fetch_add(PAGE as u64, Relaxed);
    crate::push::queued(section, byte, PAGE, Kind::Unmap);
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
