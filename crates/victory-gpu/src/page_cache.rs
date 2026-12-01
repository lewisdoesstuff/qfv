//! `VICTORY_PAGE_CACHE` (reaudit 12-01, victory-notes/reaudit/
//! our-kernel-time-2026-12-01.md, C): title pages found there by the
//! texture probes (`crate::texture`'s `readable` and `pages_there`) are
//! remembered, so the next probe of them asks the kernel nothing
//! (`QueryWorkingSetEx` and the one-byte read: 3.6 ms a frame of kernel
//! time, run 961). Only "there" is remembered; what is not there is asked
//! again (or left to the absent notes, as before).
//!
//! A page stops being there only when the runtime unmaps it, which it
//! does under the remapping lock after telling `title_memory_remapped`
//! (and `title_memory_freeing`): [`forget`] drops the range and bumps a
//! generation. A probe notes its answers only if no remap began or ran
//! while it asked ([`note`]), so an answer from before an unmap is never
//! kept past it. Memory the title frees or protects itself, unseen, is
//! covered by the age bound ([`most_ms`], 500 ms): a stale "there" is a
//! read that fails as it did without the cache. `VICTORY_PAGE_CACHE_CHECK=N`
//! (diagnostics builds: 256 by default) checks one hit in N against
//! `VirtualQuery` and counts (and names) a page found not committed.
//!
//! By 64 KiB block: sixteen bits, one a 4 KiB page, and when noted.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const PAGE: usize = 4096;
const BLOCK_PAGES: usize = 16;
const SHARDS: usize = 16;
/// Blocks kept a shard; past it the shard starts again.
const SHARD_MOST: usize = 1 << 16;

type Blocks = crate::heap_spans::Map<usize, (u16, u64)>;
static MAP: [Mutex<Option<Blocks>>; SHARDS] = [const { Mutex::new(None) }; SHARDS];
/// Bumped by every [`forget`].
static GEN: AtomicU64 = AtomicU64::new(0);

/// Since the start: pages answered from the cache, pages noted, ranges
/// forgotten, hits checked, checked pages found not committed, notes
/// skipped for a remap.
pub(crate) static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Whether the cache is used (on by default since run 990, -0.4 ms wall;
/// `VICTORY_PAGE_CACHE=0` turns it off; an A/B bit).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST.with(std::cell::Cell::get) {
        return on;
    }
    crate::toggled!("VICTORY_PAGE_CACHE", on)
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// How long a noted page is believed (`VICTORY_PAGE_CACHE_MS`, 500).
fn most_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_PAGE_CACHE_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(500)
    })
}

/// One hit in this many is checked against `VirtualQuery` (0: none).
fn check_every() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_PAGE_CACHE_CHECK")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(if cfg!(feature = "diagnostics") && !cfg!(test) {
                256
            } else {
                0
            })
    })
}

fn shard(block: usize) -> &'static Mutex<Option<Blocks>> {
    &MAP[block % SHARDS]
}

/// The generation to hand [`note`] (taken before asking the kernel).
pub(crate) fn generation() -> u64 {
    GEN.load(std::sync::atomic::Ordering::Acquire)
}

/// Whether the 4 KiB page `page` (an index: address / 4096) was noted
/// there within the age bound.
pub(crate) fn known(page: usize, now: u64) -> bool {
    let (block, bit) = (page / BLOCK_PAGES, page % BLOCK_PAGES);
    let hit = {
        let map = shard(block).lock().unwrap_or_else(|e| e.into_inner());
        map.as_ref()
            .and_then(|m| m.get(&block))
            .is_some_and(|&(bits, at)| bits & (1 << bit) != 0 && now.saturating_sub(at) < most_ms())
    };
    if !hit {
        return false;
    }
    let n = COUNTS[0].fetch_add(1, Relaxed);
    let every = check_every();
    if every != 0 && n.is_multiple_of(every) && !committed(page * PAGE) {
        COUNTS[3].fetch_add(1, Relaxed);
        let wrong = COUNTS[4].fetch_add(1, Relaxed);
        if wrong < 8 {
            tracing::warn!(
                address = format_args!("{:#x}", page * PAGE),
                "page cache: a page noted there is not committed (VICTORY_PAGE_CACHE)"
            );
        }
        forget(page * PAGE, PAGE);
        return false;
    } else if every != 0 && n.is_multiple_of(every) {
        COUNTS[3].fetch_add(1, Relaxed);
    }
    true
}

fn committed(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT
}

/// Notes the pages `pages` (indices) there, as found by a probe that began
/// at generation `asked` ([`generation`]); nothing if a remap ran or is
/// running since.
pub(crate) fn note(pages: impl IntoIterator<Item = usize>, asked: u64, now: u64) {
    let Some(_reading) = crate::watch::title_memory_reading_now() else {
        COUNTS[5].fetch_add(1, Relaxed);
        return;
    };
    if generation() != asked {
        COUNTS[5].fetch_add(1, Relaxed);
        return;
    }
    let mut noted = 0;
    let mut last: Option<(usize, std::sync::MutexGuard<'static, Option<Blocks>>)> = None;
    for page in pages {
        let (block, bit) = (page / BLOCK_PAGES, page % BLOCK_PAGES);
        let s = block % SHARDS;
        if last.as_ref().is_none_or(|(at, _)| *at != s) {
            drop(last.take());
            last = Some((s, MAP[s].lock().unwrap_or_else(|e| e.into_inner())));
        }
        let Some((_, map)) = last.as_mut() else {
            continue;
        };
        let map = map.get_or_insert_with(Default::default);
        if map.len() >= SHARD_MOST && !map.contains_key(&block) {
            map.clear();
        }
        let entry = map.entry(block).or_insert((0, now));
        if now.saturating_sub(entry.1) >= most_ms() {
            *entry = (0, now);
        }
        entry.0 |= 1 << bit;
        noted += 1;
    }
    COUNTS[1].fetch_add(noted, Relaxed);
}

/// Title memory `[at, at + len)` is unmapped or freed (or about to be):
/// forgotten, and probes under way do not note what they found.
pub(crate) fn forget(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    GEN.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    COUNTS[2].fetch_add(1, Relaxed);
    let (first, last) = (at / PAGE, (at.saturating_add(len) - 1) / PAGE);
    let (b0, b1) = (first / BLOCK_PAGES, last / BLOCK_PAGES);
    if b1 - b0 >= SHARD_MOST {
        for s in &MAP {
            if let Some(m) = s.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                m.retain(|&b, _| b < b0 || b > b1);
            }
        }
        return;
    }
    for block in b0..=b1 {
        let mut map = shard(block).lock().unwrap_or_else(|e| e.into_inner());
        let Some(m) = map.as_mut() else {
            continue;
        };
        let Some(entry) = m.get_mut(&block) else {
            continue;
        };
        // The pages of the block in the range.
        let lo = if block == b0 { first % BLOCK_PAGES } else { 0 };
        let hi = if block == b1 {
            last % BLOCK_PAGES
        } else {
            BLOCK_PAGES - 1
        };
        let mask = ((1u32 << (hi + 1)) - (1u32 << lo)) as u16;
        entry.0 &= !mask;
        if entry.0 == 0 {
            m.remove(&block);
        }
    }
}

/// With the texture memory frame line: per frame, pages answered from the
/// cache, noted, ranges forgotten; since the start, hits checked and found
/// wrong, notes skipped for a remap.
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    static MARK: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    let now = COUNTS.each_ref().map(|c| c.load(Relaxed));
    let per = |i: usize| now[i].saturating_sub(MARK[i].swap(now[i], Relaxed)) as f64 / frames;
    tracing::info!(
        "page cache per frame (VICTORY_PAGE_CACHE): {:.0} pages answered from it, {:.0} noted, {:.1} ranges forgotten; \
         since the start {} hits checked, {} not committed, {} notes skipped for a remap",
        per(0),
        per(1),
        per(2),
        now[3],
        now[4],
        now[5]
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noted_pages_are_known_until_forgotten_or_old() {
        // Addresses no other test uses (no real memory is read: the
        // check is off in tests without VICTORY_PAGE_CACHE_CHECK).
        let base = 0x7a5_0000_0000usize / PAGE;
        let now = 1_000_000;
        note([base, base + 1, base + 17], generation(), now);
        assert!(known(base, now) && known(base + 1, now) && known(base + 17, now));
        assert!(!known(base + 2, now), "not noted");
        assert!(!known(base, now + most_ms()), "too old");
        forget((base + 1) * PAGE, PAGE);
        assert!(known(base, now) && !known(base + 1, now) && known(base + 17, now));
        forget(base * PAGE, 64 * PAGE);
        assert!(!known(base, now) && !known(base + 17, now));
    }

    /// A probe that began before a remap notes nothing.
    #[test]
    fn a_remap_during_a_probe_keeps_its_answers_out() {
        let base = 0x7a6_0000_0000usize / PAGE;
        let now = 1_000_000;
        let asked = generation();
        forget(0x7a7_0000_0000, PAGE);
        note([base], asked, now);
        assert!(!known(base, now));
        note([base], generation(), now);
        assert!(known(base, now));
    }
}
