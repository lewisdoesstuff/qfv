//! W43 (`VICTORY_VK_CLASS_A_FAST_COMMIT`, on; `=0` off): the title memory
//! the runtime saw committed and readable, so that a class A upload can ask
//! "are these bytes all committed?" of a table (O(log n), no system call)
//! instead of Windows (rule 3).
//!
//! `VirtualQuery` answers with the whole run of pages that share the
//! address's state, so it walks the page tables from the address to the end
//! of that run: inside the title's multi-GB committed pools one call took
//! 20-27 ms (run 2348, F0 `prep_split`: `A[d]` 5.5 s over 276 uploads of one
//! texture).
//!
//! **Only positives.** A span is in the table only after a commit the
//! runtime made or passed through succeeded with a readable protection:
//! `XMemVirtualAlloc` (xmem), the title's own `VirtualAlloc` (victory-hle's
//! `memory` module, the title's import) and the vk title heap's commits
//! (victory-gpu `vk_heap`). Memory committed any other way is simply not
//! known: the caller asks Windows then, as before.
//!
//! **Removed first.** Every way the runtime sees memory go is taken out of
//! the table *before* the host call that makes it go: the title's
//! `VirtualFree` / `VirtualFreeEx` (decommit or release; there is no
//! `XMemVirtualFree`), a `VirtualProtect` or re-commit to a protection that
//! cannot be read, xmem's own release of a 32-bit block and the vk title
//! heap's decommits. Removal rounds out to whole pages; a call that then
//! fails leaves the span out (unknown again: asked of Windows).
//!
//! What the table cannot see (a title that calls `NtFreeVirtualMemory`
//! itself, which this title does not import) is the switch's residual
//! risk; the check it replaces was a check-then-read too (`VirtualQuery`,
//! then the read, with no lock against the title in between).

use std::collections::BTreeMap;
use std::sync::RwLock;

/// The host's page: commits and decommits are in whole pages.
pub const OS_PAGE: u64 = 0x1000;

/// Disjoint, non-adjacent half-open spans `[start, end)` (start -> end).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Spans {
    map: BTreeMap<u64, u64>,
}

impl Spans {
    pub const fn new() -> Spans {
        Spans {
            map: BTreeMap::new(),
        }
    }

    /// Adds `[start, end)`, merged with every span it overlaps or touches.
    pub fn add(&mut self, start: u64, end: u64) {
        if start >= end {
            return;
        }
        let (mut lo, mut hi) = (start, end);
        // The span before (or at) `start`, if it reaches `start`.
        if let Some((&s, &e)) = self.map.range(..=start).next_back()
            && e >= start
        {
            lo = s;
            hi = hi.max(e);
        }
        // Every span starting inside `[lo, hi]` goes into this one.
        let inside: Vec<(u64, u64)> = self.map.range(lo..=hi).map(|(&s, &e)| (s, e)).collect();
        for (s, e) in inside {
            self.map.remove(&s);
            hi = hi.max(e);
        }
        self.map.insert(lo, hi);
    }

    /// Takes `[start, end)` out, cutting the spans it overlaps.
    pub fn remove(&mut self, start: u64, end: u64) {
        if start >= end {
            return;
        }
        let mut touched: Vec<(u64, u64)> = Vec::new();
        if let Some((&s, &e)) = self.map.range(..start).next_back()
            && e > start
        {
            touched.push((s, e));
        }
        touched.extend(self.map.range(start..end).map(|(&s, &e)| (s, e)));
        for (s, e) in touched {
            self.map.remove(&s);
            if s < start {
                self.map.insert(s, start);
            }
            if e > end {
                self.map.insert(end, e);
            }
        }
    }

    /// Whether one span holds all of `[start, end)` (empty: true).
    pub fn covers(&self, start: u64, end: u64) -> bool {
        if start >= end {
            return true;
        }
        self.map
            .range(..=start)
            .next_back()
            .is_some_and(|(_, &e)| e >= end)
    }

    /// How many spans there are.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

/// `[at, at + len)` rounded out to whole host pages (the pages a commit or
/// decommit of it touches); `None` when empty or past the address space.
pub fn pages_of(at: u64, len: u64) -> Option<(u64, u64)> {
    if len == 0 {
        return None;
    }
    let end = at.checked_add(len)?.checked_add(OS_PAGE - 1)? & !(OS_PAGE - 1);
    Some((at & !(OS_PAGE - 1), end))
}

/// Whether a Windows page protection (`PAGE_*`) lets the CPU read: not
/// `PAGE_NOACCESS`, not execute-only, not `PAGE_GUARD` (cache and
/// write-combine modifiers are fine).
pub fn readable_protect(protect: u32) -> bool {
    const PAGE_GUARD: u32 = 0x100;
    const READABLE: u32 = 0x02 | 0x04 | 0x08 | 0x20 | 0x40 | 0x80;
    protect & PAGE_GUARD == 0 && protect & 0xFF & READABLE != 0
}

/// `VICTORY_VK_CLASS_A_FAST_COMMIT` (on; `=0` off): the table is kept and
/// asked. Off, nothing is noted, the title's memory imports stay the host's
/// and every check asks Windows, as before W43.
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_CLASS_A_FAST_COMMIT").map_or(true, |v| v != "0"))
}

static KNOWN: RwLock<Spans> = RwLock::new(Spans::new());

/// `[at, at + len)` was committed with `protect` (after the commit
/// succeeded): known committed if `protect` reads, else forgotten (a commit
/// over committed pages sets their protection).
pub fn note_committed(at: u64, len: u64, protect: u32) {
    if !enabled() {
        return;
    }
    let Some((s, e)) = pages_of(at, len) else {
        return;
    };
    let mut k = KNOWN.write().unwrap_or_else(|e| e.into_inner());
    if readable_protect(protect) {
        k.add(s, e);
    } else {
        k.remove(s, e);
    }
}

/// `[at, at + len)` is about to be decommitted, released or made
/// unreadable (before the call that does it): no longer known.
pub fn note_going(at: u64, len: u64) {
    if !enabled() {
        return;
    }
    let Some((s, e)) = pages_of(at, len) else {
        return;
    };
    KNOWN
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .remove(s, e);
}

/// Whether all of `[at, at + len)` is known committed and readable (empty:
/// true). False means "not known", not "not committed".
pub fn known_committed(at: u64, len: u64) -> bool {
    let Some(end) = at.checked_add(len) else {
        return false;
    };
    KNOWN
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .covers(at, end)
}

/// Spans in the table (diagnostics).
pub fn known_spans() -> usize {
    KNOWN.read().unwrap_or_else(|e| e.into_inner()).len()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spans(s: &Spans) -> Vec<(u64, u64)> {
        s.map.iter().map(|(&a, &b)| (a, b)).collect()
    }

    #[test]
    fn add_merges_overlapping_and_touching_spans() {
        let mut s = Spans::new();
        s.add(0x1000, 0x3000);
        s.add(0x5000, 0x6000);
        assert_eq!(spans(&s), vec![(0x1000, 0x3000), (0x5000, 0x6000)]);
        // Touching on the right of the first.
        s.add(0x3000, 0x4000);
        assert_eq!(spans(&s), vec![(0x1000, 0x4000), (0x5000, 0x6000)]);
        // Bridging both, and past the second.
        s.add(0x3800, 0x7000);
        assert_eq!(spans(&s), vec![(0x1000, 0x7000)]);
        // Inside: nothing changes.
        s.add(0x2000, 0x2800);
        assert_eq!(spans(&s), vec![(0x1000, 0x7000)]);
        // Covering everything from below.
        s.add(0x0, 0x9000);
        assert_eq!(spans(&s), vec![(0x0, 0x9000)]);
        s.add(0x10, 0x10);
        assert_eq!(s.len(), 1);
    }

    #[test]
    fn remove_cuts_spans_and_covers_follows() {
        let mut s = Spans::new();
        s.add(0x10_000, 0x20_000);
        s.add(0x30_000, 0x40_000);
        assert!(s.covers(0x10_000, 0x20_000));
        assert!(s.covers(0x18_000, 0x19_000));
        assert!(!s.covers(0x18_000, 0x31_000), "across the gap");
        // A hole in the middle of the first.
        s.remove(0x14_000, 0x15_000);
        assert_eq!(
            spans(&s),
            vec![
                (0x10_000, 0x14_000),
                (0x15_000, 0x20_000),
                (0x30_000, 0x40_000)
            ]
        );
        assert!(!s.covers(0x10_000, 0x20_000));
        assert!(s.covers(0x15_000, 0x20_000));
        // Across the end of one and the start of the next.
        s.remove(0x1f_000, 0x31_000);
        assert_eq!(
            spans(&s),
            vec![
                (0x10_000, 0x14_000),
                (0x15_000, 0x1f_000),
                (0x31_000, 0x40_000)
            ]
        );
        // Whole spans and nothing.
        s.remove(0x0, 0x1f_000);
        s.remove(0x50_000, 0x60_000);
        assert_eq!(spans(&s), vec![(0x31_000, 0x40_000)]);
        s.remove(0x31_000, 0x40_000);
        assert!(s.is_empty());
        assert!(s.covers(5, 5), "empty asks are covered");
        assert!(!s.covers(5, 6));
    }

    /// Run 2182's case: a small committed block and a texture that runs
    /// past it into reserved space is not known (the caller asks Windows,
    /// which says no); a decommit inside a known pool makes it unknown.
    #[test]
    fn a_texture_past_a_small_block_is_not_known_and_decommits_are_seen() {
        let mut s = Spans::new();
        let block = 0x1_0000_0000u64;
        s.add(block, block + 0x2_0000);
        assert!(s.covers(block, block + 0x2_0000));
        assert!(!s.covers(block, block + 0x40_0000));
        let pool = 0x20_0000_0000u64;
        s.add(pool, pool + (24 << 30));
        let tex = pool + (3 << 30);
        assert!(s.covers(tex, tex + (16 << 20)));
        // The title decommits the middle of the texture.
        let (a, b) = pages_of(tex + (8 << 20) + 5, 100).unwrap();
        s.remove(a, b);
        assert!(!s.covers(tex, tex + (16 << 20)));
        assert!(s.covers(tex, tex + (8 << 20)));
        // Recommitted: known again.
        s.add(a, b);
        assert!(s.covers(tex, tex + (16 << 20)));
    }

    #[test]
    fn pages_round_out_and_protections_read() {
        assert_eq!(pages_of(0x1234, 0x10), Some((0x1000, 0x2000)));
        assert_eq!(pages_of(0x1000, 0x1000), Some((0x1000, 0x2000)));
        assert_eq!(pages_of(0x1fff, 2), Some((0x1000, 0x3000)));
        assert_eq!(pages_of(0x1000, 0), None);
        assert_eq!(pages_of(u64::MAX - 10, 100), None);
        // PAGE_READONLY, READWRITE, EXECUTE_READWRITE, READWRITE|WRITECOMBINE.
        for p in [0x02, 0x04, 0x40, 0x404, 0x204] {
            assert!(readable_protect(p), "{p:#x}");
        }
        // PAGE_NOACCESS, PAGE_EXECUTE, READWRITE|GUARD, 0.
        for p in [0x01, 0x10, 0x104, 0x0] {
            assert!(!readable_protect(p), "{p:#x}");
        }
    }

    /// The global table: readable commits are known, an unreadable one or
    /// a going span is not (one test: the table is process-wide; addresses
    /// no other test uses).
    #[test]
    fn global_notes_follow_commits_and_goings() {
        if !enabled() {
            return;
        }
        let at = 0x7e00_0000_0000u64;
        note_committed(at, 0x10_0000, 0x04);
        assert!(known_committed(at, 0x10_0000));
        assert!(known_committed(at + 0x10, 0x100));
        assert!(!known_committed(at, 0x10_0001));
        note_going(at + 0x8_0000, 1);
        assert!(!known_committed(at, 0x10_0000));
        assert!(known_committed(at, 0x8_0000));
        assert!(known_committed(at + 0x8_1000, 0x7_f000));
        // Re-committed no-access: still not known; then readable: known.
        note_committed(at + 0x8_0000, 0x1000, 0x01);
        assert!(!known_committed(at, 0x10_0000));
        note_committed(at + 0x8_0000, 0x1000, 0x04);
        assert!(known_committed(at, 0x10_0000));
        // Made no-access over a part.
        note_committed(at, 0x1000, 0x104);
        assert!(!known_committed(at, 0x1000));
        note_going(at, 0x10_0000);
        assert!(!known_committed(at + 0x2000, 0x10));
        assert!(!known_committed(u64::MAX, 2));
    }
}
