//! Whether a title texture's memory is all there, remembered between
//! refreshes (`VICTORY_TEXTURE_PRESENT_CACHE=1`; off by default).
//!
//! Before a texture's memory is read in place, the refresh asks whether
//! every page of it is there (`crate::texture::committed`: one
//! working-set question per 256 kernel pages, and a read through the
//! kernel of each page not in the working set). The S6 survey measured that
//! check at 0.8-1.6 ms a frame once the world settles and 5-13 ms while it
//! streams in (runs 121 and 122), the largest part of the texture refresh
//! after the wait for the remap lock.
//!
//! For view memory the answer can only change when the runtime maps or
//! unmaps title memory, and it tells us so (`crate::watch::
//! title_memory_remapped`), with the remap lock taken alone around the whole
//! change (`crate::watch::title_memory_remapping`). Each such change bumps
//! a generation and stamps the 1 MiB chunks it touches with it. A texture
//! found all there at generation `g` stays all there while no chunk of its
//! memory has a stamp above `g`.
//!
//! Design source: upstream PR #2283 (Marvisak/VIctory, "a fast content
//! digest for untracked textures, and their commit check kept per remap
//! epoch"). That keeps one global epoch. Here it's per chunk, because the
//! title remaps all the time while streaming (~1,350 maps a second in run
//! 84), so a global epoch would move between any two refreshes then. The
//! unmap race #2283 fixes (a notification before the unmap, a refresh
//! between) can't happen here: both the notification and the change run
//! under the remap lock, and the refresh asks and reads under the read
//! side of it.
//!
//! Only the guarded view-memory path uses it (the caller says so). Private
//! memory can be decommitted by the title with no notification.

use std::collections::BTreeMap;
use std::sync::Mutex;

/// The unit stamped: 1 MiB, 16 console pages. A remap of one page makes
/// the textures in its MiB ask again.
const CHUNK: usize = 1 << 20;

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_PRESENT_CACHE").is_some_and(|v| v == "1"))
}

struct Stamps {
    /// Bumped at every remap; starts at 1 so that 0 never names one.
    generation: u64,
    /// Per chunk number, the generation of the last remap that touched it.
    chunks: BTreeMap<usize, u64>,
}

static STAMPS: Mutex<Stamps> = Mutex::new(Stamps {
    generation: 1,
    chunks: BTreeMap::new(),
});

fn stamps() -> std::sync::MutexGuard<'static, Stamps> {
    STAMPS.lock().unwrap_or_else(|e| e.into_inner())
}

fn chunks(at: usize, len: usize) -> std::ops::Range<usize> {
    at / CHUNK..at.saturating_add(len.max(1)).div_ceil(CHUNK)
}

/// The runtime mapped or unmapped `[at, at + len)`.
pub(crate) fn remapped(at: usize, len: usize) {
    let mut s = stamps();
    s.generation += 1;
    let generation = s.generation;
    for chunk in chunks(at, len) {
        s.chunks.insert(chunk, generation);
    }
}

/// The generation now: to take before asking whether memory is there.
pub(crate) fn stamp() -> u64 {
    stamps().generation
}

/// Whether no remap touched `[at, at + len)` after generation `since`.
pub(crate) fn unchanged_since(at: usize, len: usize, since: u64) -> bool {
    stamps()
        .chunks
        .range(chunks(at, len))
        .all(|(_, &stamp)| stamp <= since)
}

/// Asked and answered, for the S6 survey (diagnostics builds): presence
/// checks answered from what was remembered, and those that asked.
#[cfg(feature = "diagnostics")]
pub(crate) static COUNTS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether `[at, at + len)` is all there, as `ask` says or as remembered:
/// `known` holds the generation at which it was last found all there
/// (`None`: not known). `cache` says whether the answer may be remembered:
/// the switch is on and the memory is view memory.
pub(crate) fn present(
    at: usize,
    len: usize,
    known: &mut Option<u64>,
    cache: bool,
    ask: impl FnOnce() -> bool,
) -> bool {
    if cache && let Some(since) = *known {
        if unchanged_since(at, len, since) {
            #[cfg(feature = "diagnostics")]
            COUNTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return true;
        }
    }
    #[cfg(feature = "diagnostics")]
    COUNTS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let generation = stamp();
    let there = ask();
    *known = (cache && there).then_some(generation);
    there
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One test touches the shared stamps, so the steps run in order.
    #[test]
    fn remembered_presence_lasts_until_a_remap_touches_the_memory() {
        // Addresses far apart from anything else a test might stamp.
        const A: usize = 0x7f00_0000_0000;
        const B: usize = A + 64 * CHUNK;
        let len = 3 * CHUNK + 100;
        let mut known = None;
        let asked = std::cell::Cell::new(0);
        let ask = |answer: bool| {
            asked.set(asked.get() + 1);
            answer
        };
        // Not known: asked, and remembered.
        assert!(present(A, len, &mut known, true, || ask(true)));
        assert!(known.is_some());
        // Known: not asked again.
        assert!(present(A, len, &mut known, true, || ask(false)));
        assert_eq!(asked.get(), 1);
        // A remap elsewhere (texture B's memory, and just past A's last
        // byte's chunk) changes nothing.
        remapped(B, 0x1_0000);
        remapped(A + 4 * CHUNK, 0x1_0000);
        assert!(present(A, len, &mut known, true, || ask(false)));
        assert_eq!(asked.get(), 1);
        // A one-page remap in A's last chunk: asked again; the answer (not
        // there) is not remembered.
        remapped(A + 3 * CHUNK + 0x1_0000, 0x1_0000);
        assert!(!present(A, len, &mut known, true, || ask(false)));
        assert_eq!((asked.get(), known), (2, None));
        // Asked each time until it is there again.
        assert!(present(A, len, &mut known, true, || ask(true)));
        assert!(present(A, len, &mut known, true, || ask(false)));
        assert_eq!(asked.get(), 3);
        // Not cacheable (switch off, or not view memory): always asked,
        // never remembered.
        let mut other = None;
        assert!(present(B, len, &mut other, false, || ask(true)));
        assert!(present(B, len, &mut other, false, || ask(true)));
        assert_eq!((asked.get(), other), (5, None));
        // A remap that covers the start of A's memory.
        remapped(A - 0x1_0000, 0x2_0000);
        assert!(present(A, len, &mut known, true, || ask(true)));
        assert_eq!(asked.get(), 6);
    }

    /// A stamp taken before a remap is older than the remap's; one taken
    /// after it is not.
    #[test]
    fn a_presence_found_before_a_remap_is_stale_after_it() {
        const C: usize = 0x7e00_0000_0000;
        let before = stamp();
        remapped(C, CHUNK);
        assert!(!unchanged_since(C, CHUNK, before));
        let after = stamp();
        assert!(unchanged_since(C, CHUNK, after));
        // Neighbouring memory never remapped.
        assert!(unchanged_since(C + CHUNK, CHUNK, before));
    }
}
