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
use std::ops::Bound;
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
        // The span before (or at) `start`, if it reaches `start`, grows where
        // it is; else a new one.
        let (lo, mut hi) = match self.map.range(..=start).next_back() {
            Some((_, &e)) if e >= end => return,
            Some((&s, &e)) if e >= start => (s, end),
            _ => (start, end),
        };
        // Every other span starting inside `[lo, hi]` goes into this one.
        while let Some((&s, &e)) = (self.map)
            .range((Bound::Excluded(lo), Bound::Included(hi)))
            .next()
        {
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
        // The end of a span that goes on past `end`: what is left of it.
        let mut rest = None;
        // One that begins before `start` stays, cut there.
        if let Some((_, e)) = self.map.range_mut(..start).next_back()
            && *e > start
        {
            rest = (*e > end).then_some(*e);
            *e = start;
        }
        while let Some((&s, &e)) = self.map.range(start..end).next() {
            self.map.remove(&s);
            rest = (e > end).then_some(e);
        }
        if let Some(e) = rest {
            self.map.insert(end, e);
        }
    }

    /// Whether one span holds all of `[start, end)` (empty: true).
    pub fn covers(&self, start: u64, end: u64) -> bool {
        start >= end || self.holding(start, end).is_some()
    }

    /// The span that holds all of `[start, end)` (not empty).
    fn holding(&self, start: u64, end: u64) -> Option<(u64, u64)> {
        let (&s, &e) = self.map.range(..=start).next_back()?;
        (e >= end).then_some((s, e))
    }

    /// Whether some span shares a byte with `[start, end)`.
    pub fn overlaps(&self, start: u64, end: u64) -> bool {
        if start >= end {
            return false;
        }
        if self
            .map
            .range(..=start)
            .next_back()
            .is_some_and(|(_, &e)| e > start)
        {
            return true;
        }
        self.map.range(start..end).next().is_some()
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

/// The table's three span sets, under one lock (`KNOWN`).
struct Known {
    /// Commits the runtime made or passed through (module docs).
    runtime: Spans,
    /// H32: the title's own reservations whose every way to go is bracketed
    /// by [`going`] ([`note_title_region`]): where the verified cache may
    /// hold anything.
    title: Spans,
    /// H32: spans the OS said were committed (the verified cache, module
    /// docs of [`verify_with`]).
    verified: Spans,
}

/// How often bytes were taken out of [`Known::runtime`]: changed under the
/// table's write lock, before they go ([`known_committed`]'s memo).
static SHRUNK: AtomicU64 = AtomicU64::new(0);

impl Known {
    /// Takes `[s, e)` out of the runtime's spans.
    fn runtime_remove(&mut self, s: u64, e: u64) {
        SHRUNK.fetch_add(1, SeqCst);
        self.runtime.remove(s, e);
    }
}

static KNOWN: RwLock<Known> = RwLock::new(Known {
    runtime: Spans::new(),
    title: Spans::new(),
    verified: Spans::new(),
});

fn known_read() -> std::sync::RwLockReadGuard<'static, Known> {
    KNOWN.read().unwrap_or_else(|e| e.into_inner())
}

fn known_write() -> std::sync::RwLockWriteGuard<'static, Known> {
    KNOWN.write().unwrap_or_else(|e| e.into_inner())
}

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
    let mut k = known_write();
    if readable_protect(protect) {
        k.runtime.add(s, e);
    } else {
        // Made unreadable at once by the call that just returned: the
        // verified cache forgets it too (it saw it before the call).
        GEN.fetch_add(1, SeqCst);
        k.runtime_remove(s, e);
        k.verified.remove(s, e);
    }
    drop(k);
    if let Some(f) = TITLE_PROTECTION.get() {
        f(at, len);
    }
}

/// [`on_title_protection`]'s.
static TITLE_PROTECTION: std::sync::OnceLock<fn(u64, u64)> = std::sync::OnceLock::new();

/// `f(at, len)` runs after the title committed or protected `[at, at + len)`
/// itself, with no lock of this module held (once per process: a second is
/// ignored). xmem looks there whether the protections it remembers still are
/// what it set.
pub fn on_title_protection(f: fn(u64, u64)) {
    let _ = TITLE_PROTECTION.set(f);
}

/// Whether all of `[at, at + len)` is known committed and readable (empty:
/// true). False means "not known", not "not committed".
///
/// The span that answered this thread's last question answers the next one
/// without the table's lock, for as long as nothing left the table since
/// ([`SHRUNK`]): spans only grow otherwise. A yes from it is the table's own at
/// the load of `SHRUNK`: whoever takes bytes out changes that first, and only
/// then makes the memory go.
pub fn known_committed(at: u64, len: u64) -> bool {
    let Some(end) = at.checked_add(len) else {
        return false;
    };
    if at == end {
        return true;
    }
    thread_local! {
        /// `(SHRUNK, the span)`; an empty span holds nothing.
        static LAST: std::cell::Cell<(u64, u64, u64)> = const { std::cell::Cell::new((0, 0, 0)) };
    }
    let (n, s, e) = LAST.get();
    if memo_on() && s <= at && end <= e && n == SHRUNK.load(SeqCst) {
        return true;
    }
    let k = known_read();
    let Some((s, e)) = k.runtime.holding(at, end) else {
        return false;
    };
    // (Under the read lock: nobody is taking anything out.)
    LAST.set((SHRUNK.load(SeqCst), s, e));
    true
}

/// `VICTORY_MEM_COMMIT_MEMO` (default on; `=0`: the table is asked every time).
fn memo_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_MEM_COMMIT_MEMO").map_or(true, |v| v.trim() != "0"))
}

/// Spans in the table (diagnostics).
pub fn known_spans() -> usize {
    known_read().runtime.len()
}

// ---- H32: the generation and the verified cache ------------------------------
//
// **Why.** Class A commit checks the table could not answer asked Windows
// every time (`VirtualQuery`, 26-46 µs each; ~10k a 10 s at 4K, run on
// `7265c4170`: `commit_cpu_ms` 269-470). An OS answer of "committed" is
// cached (`verified`) so the next check of the same bytes is a lookup.
//
// **The generation.** Every way the runtime sees memory go is bracketed:
// [`going`] (before the host call) bumps [`GEN`] and counts the call in
// [`INFLIGHT`], and takes the span out of `runtime` and `verified` under
// the table's write lock; dropping the [`Going`] it returns (after the host
// call, whatever it returned) bumps `GEN` again and ends the count.
//
// **Admission** ([`verify_with`]): `GEN` is read before the OS is asked; the
// answer is cached only if, under the write lock afterwards, no going is in
// flight and `GEN` is unchanged. A going that started before the read and
// ends after the check is in flight at the check; one that ends before the
// check bumped `GEN` after the read (or ended before the read, and then the
// OS answered after the memory went); one that starts after the read bumped
// `GEN` (or, after the check, takes the span out under the same lock). So a
// cached span never outlives a going the runtime sees.
//
// **Only tracked title memory.** What the runtime does not see go (its own
// heap's decommits, the title's `HeapFree` through ntdll, an
// `NtFreeVirtualMemory`) bumps nothing, so only spans inside one
// [`note_title_region`] reservation are admitted, and only private memory
// (no mapped view). Those regions are the title's `XMemVirtualAlloc` and
// `VirtualAlloc` reservations; every free of them (the title's
// `VirtualFree`/`VirtualFreeEx`, `XMemFreeDefault`'s release) goes through
// [`going`]. A legacy unbracketed [`note_going`] turns the cache off for
// good (`unbracketed`).
//
// `VICTORY_VK_COMMIT_CACHE` (on; `=0` off): off, nothing is admitted or
// looked up (the generation is still kept).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};

/// Bumped at the start and the end of every going (module notes above).
static GEN: AtomicU64 = AtomicU64::new(0);
/// Goings between their start and their end.
static INFLIGHT: AtomicU64 = AtomicU64::new(0);
/// A going the runtime announced without its end ([`note_going`]).
static UNBRACKETED: AtomicBool = AtomicBool::new(false);

/// The verified cache's counters ([`cache_totals`] order).
#[derive(Clone, Copy)]
#[repr(usize)]
enum CacheC {
    /// Checks the cache answered.
    Hits,
    /// OS answers cached.
    Admitted,
    /// Refused: the generation moved during the OS question.
    RefusedGen,
    /// Refused: a going was in flight.
    RefusedInflight,
    /// Refused: not inside one tracked title region, or not private.
    RefusedUntracked,
    /// Refused: the cache is off for good (an unbracketed going).
    RefusedUnbracketed,
    /// Goings that took verified bytes out.
    Invalidations,
}
const CACHE_N: usize = CacheC::Invalidations as usize + 1;
static CACHE: [AtomicU64; CACHE_N] = [const { AtomicU64::new(0) }; CACHE_N];

fn cache_add(c: CacheC) {
    CACHE[c as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The verified cache's counters, monotonic: `[hits, admitted, refused_gen,
/// refused_inflight, refused_untracked, refused_unbracketed, invalidations]`.
pub fn cache_totals() -> [u64; CACHE_N] {
    std::array::from_fn(|i| CACHE[i].load(std::sync::atomic::Ordering::Relaxed))
}

/// `VICTORY_VK_COMMIT_CACHE` (on; `=0`/`off` off), with the table on.
pub fn cache_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = CACHE_TEST.with(std::cell::Cell::get) {
        return on && enabled();
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    enabled()
        && *ON.get_or_init(|| {
            std::env::var("VICTORY_VK_COMMIT_CACHE")
                .map_or(true, |v| !matches!(v.trim(), "0" | "off"))
        })
}

#[cfg(test)]
thread_local! {
    static CACHE_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// A test's choice of the cache switch on this thread (`None`: the env's).
#[cfg(test)]
pub fn set_cache_for_test(on: Option<bool>) {
    CACHE_TEST.with(|c| c.set(on));
}

/// The current generation (tests and diagnostics).
pub fn generation() -> u64 {
    GEN.load(SeqCst)
}

/// A going under way ([`going`]); its drop ends it.
#[must_use = "the going ends when this is dropped: keep it across the host call"]
pub struct Going {
    counted: bool,
}

impl Drop for Going {
    fn drop(&mut self) {
        if self.counted {
            // `GEN` first: an admission that sees the count at 0 sees this.
            GEN.fetch_add(1, SeqCst);
            INFLIGHT.fetch_sub(1, SeqCst);
        }
    }
}

fn going_inner(at: u64, len: u64, release: bool) -> Going {
    if !enabled() {
        return Going { counted: false };
    }
    let mut k = known_write();
    INFLIGHT.fetch_add(1, SeqCst);
    GEN.fetch_add(1, SeqCst);
    if let Some((s, e)) = pages_of(at, len) {
        k.runtime_remove(s, e);
        if k.verified.overlaps(s, e) {
            k.verified.remove(s, e);
            cache_add(CacheC::Invalidations);
        }
        if release {
            k.title.remove(s, e);
        }
    }
    Going { counted: true }
}

/// `[at, at + len)` is about to be decommitted or made unreadable (call it
/// **before** the host call and keep the result until that call has
/// returned): no longer known, and the verified cache refuses what it asks
/// the OS meanwhile.
pub fn going(at: u64, len: u64) -> Going {
    going_inner(at, len, false)
}

/// As [`going`], for a release of the whole reservation: it also stops
/// being a tracked title region ([`note_title_region`]).
pub fn going_release(at: u64, len: u64) -> Going {
    going_inner(at, len, true)
}

/// `[at, at + len)` is about to go, with no end announced: as [`going`],
/// and the verified cache stays off from now on (nothing can say when the
/// memory is gone). Use [`going`].
pub fn note_going(at: u64, len: u64) {
    if !enabled() {
        return;
    }
    UNBRACKETED.store(true, SeqCst);
    drop(going_inner(at, len, true));
}

/// The title reserved `[at, at + len)` with `XMemVirtualAlloc` or
/// `VirtualAlloc` (not a placeholder, not memory the runtime maps there):
/// every way it can go is bracketed by [`going`] / [`going_release`], so the
/// verified cache may hold spans inside it.
pub fn note_title_region(at: u64, len: u64) {
    if !enabled() {
        return;
    }
    let Some((s, e)) = pages_of(at, len) else {
        return;
    };
    known_write().title.add(s, e);
}

/// Whether the verified cache holds all of `[at, at + len)` (counted as a
/// hit when it does).
pub fn verified_committed(at: u64, len: u64) -> bool {
    if !cache_enabled() {
        return false;
    }
    let Some(end) = at.checked_add(len) else {
        return false;
    };
    let hit = known_read().verified.covers(at, end);
    if hit {
        cache_add(CacheC::Hits);
    }
    hit
}

/// Why an OS answer was not cached.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    Off,
    Gen,
    Inflight,
    Untracked,
    Unbracketed,
}

/// Asks the OS (`os`: committed all through, and all private and readable) whether
/// `[at, at + len)` is committed, and caches a yes when it may (the
/// generation's rule, module notes): `(committed, None)` when cached or a
/// no, `(true, Some(why))` when a yes was not cached.
pub fn verify_with(
    at: u64,
    len: u64,
    os: impl FnOnce(u64, u64) -> (bool, bool),
) -> (bool, Option<Refused>) {
    let on = cache_enabled();
    let gen0 = GEN.load(SeqCst);
    let (ok, private) = os(at, len);
    if !ok {
        return (false, None);
    }
    if !on {
        return (true, Some(Refused::Off));
    }
    let why = admit(at, len, gen0, private);
    if let Some(w) = why {
        cache_add(match w {
            Refused::Off => return (true, Some(w)),
            Refused::Gen => CacheC::RefusedGen,
            Refused::Inflight => CacheC::RefusedInflight,
            Refused::Untracked => CacheC::RefusedUntracked,
            Refused::Unbracketed => CacheC::RefusedUnbracketed,
        });
    } else {
        cache_add(CacheC::Admitted);
    }
    (true, why)
}

/// The admission check (module notes): under the write lock, the in-flight
/// count first, then the generation.
fn admit(at: u64, len: u64, gen0: u64, private: bool) -> Option<Refused> {
    let Some((s, e)) = pages_of(at, len) else {
        return Some(Refused::Untracked);
    };
    let mut k = known_write();
    if UNBRACKETED.load(SeqCst) {
        return Some(Refused::Unbracketed);
    }
    if INFLIGHT.load(SeqCst) != 0 {
        return Some(Refused::Inflight);
    }
    if GEN.load(SeqCst) != gen0 {
        return Some(Refused::Gen);
    }
    if !private || !k.title.covers(s, e) {
        return Some(Refused::Untracked);
    }
    k.verified.add(s, e);
    None
}

/// Spans in the verified cache (diagnostics, tests).
pub fn verified_spans() -> usize {
    known_read().verified.len()
}

// ---- H33: live blocks of the runtime's general heap ---------------------------
//
// **Why.** H32's verified cache admitted nothing on `8bb075c4d` (`qc` hits 0,
// `refused_untracked` 1,916-8,148 a 10 s): every class A source the table
// could not answer lay at `0x30_0000_0000` and up, in allocations of their
// own. Below that the address space is the runtime's (the 32-bit area, the
// sparse pool window `[2^34, 2^37)`, the vk title heap's two 32 GiB regions
// from 2^37), so `0x30_0000_0000` is where Windows puts the process's
// general allocations: the Rust heap and the title's own `HeapAlloc`. Neither
// is a tracked title reservation, and both decommit freed pages on their own
// (unbracketed), so the verified cache rightly refuses them.
//
// **What is sound instead.** No allocator decommits, releases or protects
// the pages of a block that is still allocated. xmem's `XMemAllocDefault`
// hands the title Rust-heap blocks (memory types the vk title heap does not
// take, and its refusals), and sees each one's whole life: the block is
// noted known committed when it is handed out ([`note_live_block`]) and
// taken out under the table's write lock *before* `XMemFreeDefault` gives it
// back to the heap ([`forget_live_block`]). Rounding out to whole pages is
// sound: a page holding a byte of a live block is committed. Taking a block
// out may take a neighbour's shared page out with it: that only makes the
// table not know (the caller asks the OS, as before).
//
// The generation is not bumped: the verified cache holds only spans inside
// tracked title reservations, which a Rust-heap block never overlaps (a
// released reservation leaves the tracked set before its release,
// `going_release`). As for every runtime span, a check that read the table
// before the free and reads the bytes after it is the title freeing memory
// a texture still names (W43's residual risk, module notes).
//
// The title's own `HeapAlloc` blocks go through ntdll, not the runtime:
// they stay unknown (asked of the OS each time).
//
// `VICTORY_VK_COMMIT_LIVE_BLOCKS` (on; `=0` / `off` off), with the table on.

/// The smallest block noted: a page (smaller blocks share pages, and a class
/// A texture smaller than a page is rare; not worth the write lock).
pub const LIVE_BLOCK_MIN: u64 = OS_PAGE;

/// H33 counters: `[blocks noted, bytes noted, blocks forgotten]` (monotonic).
static LIVE: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// [`LIVE`]: `[blocks noted, bytes noted, blocks forgotten]` since start.
pub fn live_block_totals() -> [u64; 3] {
    std::array::from_fn(|i| LIVE[i].load(std::sync::atomic::Ordering::Relaxed))
}

/// `VICTORY_VK_COMMIT_LIVE_BLOCKS` (on; `=0` / `off` off), with the table on.
pub fn live_blocks_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = LIVE_TEST.with(std::cell::Cell::get) {
        return on && enabled();
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    enabled()
        && *ON.get_or_init(|| {
            std::env::var("VICTORY_VK_COMMIT_LIVE_BLOCKS")
                .map_or(true, |v| !matches!(v.trim(), "0" | "off"))
        })
}

#[cfg(test)]
thread_local! {
    static LIVE_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// A test's choice of the live-block switch on this thread (`None`: the env's).
#[cfg(test)]
pub fn set_live_blocks_for_test(on: Option<bool>) {
    LIVE_TEST.with(|c| c.set(on));
}

/// `[at, at + len)` is a block of the runtime's general heap just handed to
/// the title (xmem's `XMemAllocDefault`): committed and readable until
/// [`forget_live_block`] (module notes above). Blocks under
/// [`LIVE_BLOCK_MIN`] are not noted.
pub fn note_live_block(at: u64, len: u64) {
    if len < LIVE_BLOCK_MIN || !live_blocks_enabled() {
        return;
    }
    let Some((s, e)) = pages_of(at, len) else {
        return;
    };
    known_write().runtime.add(s, e);
    LIVE[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    LIVE[1].fetch_add(len, std::sync::atomic::Ordering::Relaxed);
}

/// The block [`note_live_block`] noted at `[at, at + len)` is about to go
/// back to its heap: out of the table now, **before** the heap's free (which
/// may decommit its pages). The same `len` as noted.
pub fn forget_live_block(at: u64, len: u64) {
    if len < LIVE_BLOCK_MIN || !live_blocks_enabled() {
        return;
    }
    let Some((s, e)) = pages_of(at, len) else {
        return;
    };
    known_write().runtime_remove(s, e);
    LIVE[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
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

    /// Against a set of pages, over many random commits and decommits.
    #[test]
    fn spans_hold_what_was_added_and_not_removed() {
        const PAGES: usize = 96;
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut below = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let (mut s, mut want) = (Spans::new(), [false; PAGES]);
        let rounds = if cfg!(debug_assertions) {
            2_000
        } else {
            40_000
        };
        for round in 0..rounds {
            let (a, b) = (below(PAGES as u64 + 1), below(PAGES as u64 + 1));
            // Long ones seldom, or there is nothing left to cut.
            let b = if round % 8 == 0 {
                b
            } else {
                (a + b % 6).min(PAGES as u64)
            };
            let on = below(2) == 0;
            if on {
                s.add(a, b);
            } else {
                s.remove(a, b);
            }
            for w in want.iter_mut().take(b as usize).skip(a as usize) {
                *w = on;
            }
            let mut runs = Vec::new();
            let mut k = 0;
            while k < PAGES {
                let n = want[k..].iter().take_while(|&&w| w == want[k]).count();
                if want[k] {
                    runs.push((k as u64, (k + n) as u64));
                }
                k += n;
            }
            assert_eq!(spans(&s), runs, "round {round}: {on} {a}..{b}");
        }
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
        let _s = serial();
        let at = 0x7e00_0000_0000u64;
        note_committed(at, 0x10_0000, 0x04);
        assert!(known_committed(at, 0x10_0000));
        assert!(known_committed(at + 0x10, 0x100));
        assert!(!known_committed(at, 0x10_0001));
        drop(going(at + 0x8_0000, 1));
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
        drop(going_release(at, 0x10_0000));
        assert!(!known_committed(at + 0x2000, 0x10));
        assert!(!known_committed(u64::MAX, 2));
    }

    /// The memo's yes ends with the bytes it was for, on every thread, however
    /// they go; a part that stays is known again.
    #[test]
    fn the_memo_never_outlives_its_span() {
        if !enabled() {
            return;
        }
        let _s = serial();
        let at = 0x7e10_0000_0000u64;
        let ways: [&dyn Fn(); 3] = [
            &|| drop(going(at + 0x3000, 0x1000)),
            &|| forget_live_block(at + 0x3000, 0x1000),
            &|| note_committed(at + 0x3000, 0x1000, 0x01),
        ];
        for (i, gone) in ways.iter().enumerate() {
            if i == 1 && !live_blocks_enabled() {
                continue;
            }
            note_committed(at, 0x1_0000, 0x04);
            assert!(known_committed(at + 0x3000, 0x1000));
            std::thread::scope(|s| {
                let (go, gate) = std::sync::mpsc::channel::<()>();
                let (ready, is_ready) = std::sync::mpsc::channel::<()>();
                s.spawn(move || {
                    assert!(known_committed(at, 0x1_0000));
                    ready.send(()).unwrap();
                    gate.recv().unwrap();
                    assert!(!known_committed(at + 0x3000, 1));
                    assert!(known_committed(at, 0x3000));
                    assert!(!known_committed(at, 0x1_0000));
                });
                is_ready.recv().unwrap();
                gone();
                go.send(()).unwrap();
            });
            assert!(!known_committed(at + 0x3000, 0x1000), "way {i}");
            assert!(known_committed(at + 0x4000, 0xc000));
        }
        drop(going_release(at, 0x1_0000));
        assert!(!known_committed(at, 1));
    }

    /// Six threads that ask of one big pool while a seventh commits: with the
    /// memo (the second question of a thread on) and by the table.
    #[test]
    #[ignore]
    fn bench_known_committed() {
        let at = 0x7e20_0000_0000u64;
        for i in 0..4000u64 {
            note_committed(at + i * 0x100_0000, 0x80_0000, 0x04);
        }
        for memo in [false, true, false, true] {
            let ns: Vec<f64> = std::thread::scope(|s| {
                let one = |k: u64| {
                    move || {
                        let t = std::time::Instant::now();
                        for i in 0..300_000u64 {
                            let a = at + (k * 600) * 0x100_0000 + i % 0x1000 * 0x100;
                            let yes = if memo {
                                known_committed(a, 0x100)
                            } else {
                                known_read().runtime.covers(a, a + 0x100)
                            };
                            assert!(yes);
                        }
                        t.elapsed().as_nanos() as f64 / 300_000.0
                    }
                };
                let threads: Vec<_> = (0..6).map(|k| s.spawn(one(k))).collect();
                threads.into_iter().map(|t| t.join().unwrap()).collect()
            });
            println!(
                "memo {memo}: {:.0} ns a question",
                ns.iter().sum::<f64>() / 6.0
            );
        }
        drop(going_release(at, 4000 * 0x100_0000));
    }

    // ---- H32: the verified cache ---------------------------------------------

    /// The tests of the process-wide generation, one at a time (a going in
    /// another test is in flight for this one's admissions).
    fn serial() -> std::sync::MutexGuard<'static, ()> {
        static S: std::sync::Mutex<()> = std::sync::Mutex::new(());
        S.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn yes(_: u64, _: u64) -> (bool, bool) {
        (true, true)
    }

    #[test]
    fn overlaps_finds_any_shared_byte() {
        let mut s = Spans::new();
        s.add(0x1000, 0x3000);
        assert!(s.overlaps(0x2fff, 0x4000));
        assert!(s.overlaps(0x0, 0x1001));
        assert!(s.overlaps(0x1800, 0x1900));
        assert!(!s.overlaps(0x3000, 0x4000), "touching is not sharing");
        assert!(!s.overlaps(0x0, 0x1000));
        assert!(!s.overlaps(0x1800, 0x1800), "empty");
    }

    /// An OS yes inside a tracked title region is cached and answers the
    /// next check; a going over part of it takes it out at once (before the
    /// host call), and the bytes around stay cached.
    #[test]
    fn a_verified_span_answers_until_a_going_takes_it_out() {
        if !cache_enabled() {
            return;
        }
        let _s = serial();
        let at = 0x7c10_0000_0000u64;
        let len = 0x4_0000u64;
        note_title_region(at, 0x10_0000);
        assert!(!verified_committed(at, len));
        let before = cache_totals();
        assert_eq!(verify_with(at, len, yes), (true, None), "admitted");
        assert!(verified_committed(at, len));
        assert!(verified_committed(at + 0x10, 0x100));
        assert!(!verified_committed(at, len + 1), "past what was asked");
        assert!(!known_committed(at, len), "the runtime table is apart");
        // A decommit of one page in the middle: gone before the host call.
        let g = going(at + 0x2_0000, 1);
        assert!(!verified_committed(at, len), "invalidated at the going");
        assert!(verified_committed(at, 0x2_0000));
        assert!(verified_committed(at + 0x2_1000, 0x1_f000));
        // While it is in flight nothing is admitted, the page or not.
        assert_eq!(verify_with(at, len, yes), (true, Some(Refused::Inflight)));
        drop(g);
        assert!(!verified_committed(at, len), "the refusal cached nothing");
        // After its end, an OS yes (recommitted) is cached again.
        assert_eq!(verify_with(at, len, yes), (true, None));
        assert!(verified_committed(at, len));
        // An OS no is never cached and is no refusal.
        drop(going(at, len));
        assert_eq!(verify_with(at, len, |_, _| (false, true)), (false, None));
        assert!(!verified_committed(at, len));
        let after = cache_totals();
        assert!(after[CacheC::Admitted as usize] - before[CacheC::Admitted as usize] >= 2);
        assert!(after[CacheC::Invalidations as usize] > before[CacheC::Invalidations as usize]);
        assert!(after[CacheC::RefusedInflight as usize] > before[CacheC::RefusedInflight as usize]);
        drop(going_release(at, 0x10_0000));
    }

    /// A going that starts, or ends, while the OS is being asked makes the
    /// answer uncacheable (the memory may be gone by the time it is
    /// cached): the generation moved.
    #[test]
    fn a_going_racing_the_os_question_refuses_the_cache() {
        if !cache_enabled() {
            return;
        }
        let _s = serial();
        let at = 0x7c20_0000_0000u64;
        let len = 0x1_0000u64;
        note_title_region(at, 0x10_0000);
        // Starts and ends during the question (a decommit elsewhere too:
        // the rule does not look at addresses).
        let r = verify_with(at, len, |a, l| {
            drop(going(0x7c2f_0000_0000, 0x1000));
            yes(a, l)
        });
        assert_eq!(r, (true, Some(Refused::Gen)));
        assert!(!verified_committed(at, len));
        // Started before the question, ended during it (the OS may have
        // answered before the host call took the memory).
        let g = going(at, len);
        let r = verify_with(at, len, |a, l| {
            let ok = yes(a, l);
            drop(g);
            ok
        });
        assert_eq!(r, (true, Some(Refused::Gen)));
        assert!(!verified_committed(at, len));
        // Started during the question and still under way at the check.
        let mut held = None;
        let r = verify_with(at, len, |a, l| {
            held = Some(going(at, len));
            yes(a, l)
        });
        assert_eq!(r, (true, Some(Refused::Inflight)));
        drop(held);
        assert!(!verified_committed(at, len));
        // Quiet: admitted.
        assert_eq!(verify_with(at, len, yes), (true, None));
        assert!(verified_committed(at, len));
        drop(going_release(at, 0x10_0000));
        assert!(!verified_committed(at, len));
    }

    /// Only private memory inside one tracked title region is cached; a
    /// released region is no longer tracked; off, nothing is cached or
    /// looked up.
    #[test]
    fn only_tracked_private_memory_is_cached() {
        if !cache_enabled() {
            return;
        }
        let _s = serial();
        let at = 0x7c30_0000_0000u64;
        // Not inside a region the title reserved (the runtime's own heap).
        assert_eq!(
            verify_with(at, 0x1000, yes),
            (true, Some(Refused::Untracked))
        );
        note_title_region(at, 0x2_0000);
        // Running past the region.
        assert_eq!(
            verify_with(at, 0x3_0000, yes),
            (true, Some(Refused::Untracked))
        );
        // A mapped view (not private).
        assert_eq!(
            verify_with(at, 0x1000, |_, _| (true, false)),
            (true, Some(Refused::Untracked))
        );
        // Released: the region goes with its spans.
        assert_eq!(verify_with(at, 0x1000, yes), (true, None));
        drop(going_release(at, 0x2_0000));
        assert!(!verified_committed(at, 0x1000));
        assert_eq!(
            verify_with(at, 0x1000, yes),
            (true, Some(Refused::Untracked))
        );
        // Off: the OS answers, nothing is cached.
        note_title_region(at, 0x2_0000);
        set_cache_for_test(Some(false));
        assert_eq!(verify_with(at, 0x1000, yes), (true, Some(Refused::Off)));
        assert!(!verified_committed(at, 0x1000));
        set_cache_for_test(None);
        assert!(!verified_committed(at, 0x1000));
        drop(going_release(at, 0x2_0000));
    }

    /// Stress: one thread decommits (bracketed), leaves the memory gone for
    /// a while, then commits it again; another asks and caches as fast as
    /// it can. A check that sees the span cached while the memory is gone,
    /// with no going starting or ending around the check, is a stale entry:
    /// never.
    #[test]
    fn a_cached_span_never_outlives_a_racing_decommit() {
        if !cache_enabled() {
            return;
        }
        let _s = serial();
        use std::sync::atomic::AtomicBool;
        let at = 0x7c40_0000_0000u64;
        let len = 0x8000u64;
        note_title_region(at, 0x10_0000);
        static COMMITTED: AtomicBool = AtomicBool::new(true);
        static STOP: AtomicBool = AtomicBool::new(false);
        COMMITTED.store(true, SeqCst);
        STOP.store(false, SeqCst);
        let freer = std::thread::spawn(move || {
            let iters: u32 = if cfg!(debug_assertions) {
                3_000
            } else {
                20_000
            };
            for i in 0..iters {
                {
                    let _g = going(at + u64::from(i % 4) * 0x1000, 0x1000);
                    COMMITTED.store(false, SeqCst);
                    std::hint::spin_loop();
                }
                for _ in 0..(i % 7) {
                    std::thread::yield_now();
                }
                COMMITTED.store(true, SeqCst);
                for _ in 0..3 {
                    std::thread::yield_now();
                }
            }
            STOP.store(true, SeqCst);
        });
        let (mut hits, mut admitted, mut stale) = (0u64, 0u64, 0u64);
        while !STOP.load(SeqCst) {
            let r = verify_with(at, len, |_, _| (COMMITTED.load(SeqCst), true));
            if r == (true, None) {
                admitted += 1;
            }
            let g1 = generation();
            let v = verified_committed(at, len);
            let gone = !COMMITTED.load(SeqCst);
            let g2 = generation();
            if v {
                hits += 1;
            }
            if v && gone && g1 == g2 && INFLIGHT.load(SeqCst) == 0 {
                stale += 1;
            }
        }
        freer.join().unwrap();
        assert_eq!(stale, 0, "a cached span outlived a decommit");
        // The race was exercised (admissions between the decommits).
        assert!(admitted > 0, "admitted {admitted} hits {hits}");
        drop(going_release(at, 0x10_0000));
    }

    // ---- H33: live blocks --------------------------------------------------

    /// A live block is known committed (whole pages) until it is forgotten;
    /// one smaller than a page is never noted; forgetting a block takes a
    /// page it shares with a neighbour out too (unknown, never wrong); off,
    /// nothing is noted. Never the verified cache's.
    #[test]
    fn a_live_block_is_known_until_it_is_forgotten() {
        if !live_blocks_enabled() {
            return;
        }
        let _s = serial();
        let at = 0x7c50_0000_0100u64;
        let before = live_block_totals();
        note_live_block(at, 0x3000);
        assert!(known_committed(at, 0x3000));
        assert!(known_committed(at & !0xfff, 0x4000), "its whole pages");
        assert!(!known_committed(at, 0x4000), "not past its last page");
        assert!(
            !verified_committed(at, 0x3000),
            "the runtime table, not the cache"
        );
        // A neighbour sharing the last page.
        let next = at + 0x3000;
        note_live_block(next, 0x2000);
        assert!(known_committed(at, 0x5000), "merged");
        forget_live_block(at, 0x3000);
        assert!(!known_committed(at, 1), "gone before the heap frees it");
        assert!(
            !known_committed(next, 0x10),
            "the shared page went with it: unknown"
        );
        assert!(
            known_committed(next + 0x1000, 0x1000),
            "the neighbour's own page stays"
        );
        forget_live_block(next, 0x2000);
        assert!(!known_committed(next, 0x2000));
        // Under a page: not noted, and forgetting it touches nothing.
        note_live_block(at, 0x1000);
        note_live_block(at + 0x10_0000, LIVE_BLOCK_MIN - 1);
        assert!(!known_committed(at + 0x10_0000, 1));
        forget_live_block(at + 0x2000, LIVE_BLOCK_MIN - 1);
        assert!(known_committed(at, 0x1000));
        forget_live_block(at, 0x1000);
        let after = live_block_totals();
        assert_eq!(after[0] - before[0], 3);
        assert_eq!(after[2] - before[2], 3);
        // Off: nothing noted.
        set_live_blocks_for_test(Some(false));
        note_live_block(at, 0x4000);
        set_live_blocks_for_test(None);
        assert!(!known_committed(at, 0x4000));
    }

    /// Stress: one thread hands a block out and takes it back (forgotten
    /// first, then "freed"); another asks as fast as it can. A check that
    /// sees the block known while it is freed, with no new hand-out between
    /// reading the freed flag and the answer, is stale: never.
    #[test]
    fn a_live_block_is_never_known_after_a_racing_free() {
        if !live_blocks_enabled() {
            return;
        }
        let _s = serial();
        use std::sync::atomic::{AtomicBool, AtomicU64};
        let at = 0x7c60_0000_0000u64;
        let len = 0x2_0000u64;
        static FREED: AtomicBool = AtomicBool::new(false);
        static SEQ: AtomicU64 = AtomicU64::new(0);
        static STOP: AtomicBool = AtomicBool::new(false);
        FREED.store(false, SeqCst);
        STOP.store(false, SeqCst);
        SEQ.fetch_add(1, SeqCst);
        note_live_block(at, len);
        let freer = std::thread::spawn(move || {
            let iters: u32 = if cfg!(debug_assertions) {
                3_000
            } else {
                20_000
            };
            for i in 0..iters {
                // `XMemFreeDefault`: out of the table, then the heap's free.
                forget_live_block(at, len);
                FREED.store(true, SeqCst);
                for _ in 0..(i % 5) {
                    std::thread::yield_now();
                }
                // `XMemAllocDefault` again: allocated, then noted.
                FREED.store(false, SeqCst);
                SEQ.fetch_add(1, SeqCst);
                note_live_block(at, len);
                for _ in 0..(i % 3) {
                    std::thread::yield_now();
                }
            }
            STOP.store(true, SeqCst);
        });
        let (mut known, mut freed_seen, mut stale) = (0u64, 0u64, 0u64);
        while !STOP.load(SeqCst) {
            let s1 = SEQ.load(SeqCst);
            let f = FREED.load(SeqCst);
            let k = known_committed(at + 0x100, 0x1_0000);
            let s2 = SEQ.load(SeqCst);
            known += u64::from(k);
            freed_seen += u64::from(f);
            if f && k && s1 == s2 {
                stale += 1;
            }
        }
        freer.join().unwrap();
        assert_eq!(stale, 0, "a freed block was still known");
        assert!(
            known > 0 && freed_seen > 0,
            "known {known} freed {freed_seen}"
        );
        forget_live_block(at, len);
        assert!(!known_committed(at, len));
    }
}
