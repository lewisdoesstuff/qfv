//! Stage 3, slice S3.1 (`stage3-section-views-2026-11-30.md` §5a): the C4
//! table as the home of the title's section views (`VICTORY_S31=1`, launch
//! time, off by default; needs `VICTORY_C4_TABLE=1` and `VICTORY_C4_READ=1`).
//!
//! - **Tiles by physical page.** A page of a section (key: section handle,
//!   64 KiB page in it) gets one tile of C4-3's pool, and every title
//!   address that shows the page is mapped to that tile in the table. xmem's
//!   maps and unmaps arrive per page ([`mapped`], [`unmapped`]); a
//!   lock-free map from title page to key ([`key_of`]) is kept beside them.
//! - **Only pages named to the card.** A page gets its tile the first time
//!   the card is handed an address in it ([`name`]: a bit per title page,
//!   no lock once set). Pages never named are CPU memory: no tile, guard or
//!   push.
//! - **Host copies over section views are placed on the table**
//!   (`crate::shadow::Shadow::tabled`): the GPU address of title address
//!   `a` is the table's address plus `a`, and nothing is copied or
//!   refreshed by the copy itself.
//! - **Pushes.** A named page is pushed whole when it gets its tile, and
//!   again whenever today's guards see the title write it ([`dirtied`]),
//!   through C4's upload chunks (`crate::c4push::stage`) into a buffer
//!   placed over the tile's 64 MiB pool heap (offsets under 64 MiB). Bytes
//!   shaders were declared to write in the last two flushes are left out
//!   (mixed pages: [`gpu_wrote`]). The guard is armed again before the
//!   bytes are read, so a write that races the read is seen next time.
//! - **For S3.2** (`push::Backend`): [`push_page`] and [`mark_current`].
//!
//! Everything that changes the table is queued and applied in
//! [`flush`], at victory-submit ahead of C4-3's flush, so the table and the
//! pushes are in queue order ahead of the lists that read them; nothing
//! here takes a lock of `crate::watch` while holding one of its own but in
//! [`flush`] (the registry), and the hooks from the watch take only the
//! event and dirty queues.
//!
//! - **Copy-back** (build 2): a submission's declared shader writes on
//!   table copies are claimed for lazy copy-back (`crate::owner`) by whole
//!   pages, as card copies' are; the first CPU touch fetches the page from
//!   its tile ([`tile_at`]). A page the card owns is not pushed.
//!
//! shortcut: declared writes lazy copy-back cannot take (part pages, pages
//! not of a lazy kind, pages the CPU wrote too) are counted, not copied
//! back ([`back`]): the title does not see them yet (S3.4's job).
//! shortcut: a name with no length (a root view, the raw-address
//! directory) names up to 4 MiB from the address, counted.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12Resource};

use crate::c4table::{SPAN, TILE};

/// A section's page: the section's handle and the 64 KiB page in it.
pub(crate) type Key = (usize, u64);

/// Title pages the table can stand for.
const PAGES: usize = (SPAN / TILE) as usize;
/// How far an ask with no length names: one page (what is bound is named
/// again with its length by the refresh, `Shadow::refresh`).
const UNSIZED: u64 = TILE;
/// Flushes a declared shader write keeps its bytes out of pushes.
const GPU_KEEP: u64 = 2;

/// `VICTORY_S31=1` with C4-3.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        // On by default (stage 3's landing, runs 824-830); `=0` turns it off.
        let asked = !std::env::var_os("VICTORY_S31").is_some_and(|v| v == "0");
        let on = asked && crate::c4read::on();
        if asked && !on {
            tracing::warn!("S3.1 (VICTORY_S31) needs VICTORY_C4_TABLE and VICTORY_C4_READ: off");
        } else if on {
            tracing::info!(
                "S3.1 on (VICTORY_S31, =0 off): section views at home in the C4 table, a tile per physical page named to the card"
            );
        }
        on
    })
}

/// Per title page: the key it shows, as `(section id + 1) << 40 | page`
/// (0: none).
fn keys() -> &'static [AtomicU64] {
    static KEYS: OnceLock<Box<[AtomicU64]>> = OnceLock::new();
    KEYS.get_or_init(|| (0..PAGES).map(|_| AtomicU64::new(0)).collect())
}

/// A bit per title page: named to the card since it was last mapped.
fn named_bits() -> &'static [AtomicU64] {
    static NAMED: OnceLock<Box<[AtomicU64]>> = OnceLock::new();
    NAMED.get_or_init(|| (0..PAGES.div_ceil(64)).map(|_| AtomicU64::new(0)).collect())
}

/// A bit per title page: shaders were declared to write it, so no copy of
/// it goes on the table (S3.1 is for copies shaders only read; written
/// pages are S3.4's).
fn written_bits() -> &'static [AtomicU64] {
    static WRITTEN: OnceLock<Box<[AtomicU64]>> = OnceLock::new();
    WRITTEN.get_or_init(|| (0..PAGES.div_ceil(64)).map(|_| AtomicU64::new(0)).collect())
}

/// Ranges whose table copies leave at the next flush.
static LET_GO: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// A copy on the table over `[at, at + len)` is written by shaders: its
/// pages are refused from now on and it leaves the table at the next flush.
pub(crate) fn written_off(at: u64, len: u64) {
    // The moved class stays on the table whatever writes it.
    if !on() || len == 0 || in_class(at) {
        return;
    }
    let bits = written_bits();
    let mut new = false;
    for p in (at / TILE) as usize..(at.saturating_add(len).min(SPAN)).div_ceil(TILE) as usize {
        let bit = 1u64 << (p % 64);
        new |= bits[p / 64].fetch_or(bit, Relaxed) & bit == 0;
    }
    if new {
        LET_GO
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((at, len));
    }
}

/// Whether `[at, at + len)` holds a page shaders were declared to write.
pub(crate) fn refused(at: u64, len: u64) -> bool {
    if !on() {
        return false;
    }
    let bits = written_bits();
    let refused = ((at / TILE) as usize
        ..(at.saturating_add(len).min(SPAN)).div_ceil(TILE) as usize)
        .any(|p| bits[p / 64].load(Relaxed) & (1 << (p % 64)) != 0);
    if refused {
        STATS[S_REFUSED].fetch_add(1, Relaxed);
    }
    refused
}

/// Section handles by small number, and back.
static SECTIONS: Mutex<(Vec<usize>, Option<HashMap<usize, u64>>)> = Mutex::new((Vec::new(), None));

fn encode(key: Key) -> u64 {
    let mut s = SECTIONS.lock().unwrap_or_else(|e| e.into_inner());
    let (list, ids) = &mut *s;
    let id = *ids
        .get_or_insert_with(HashMap::new)
        .entry(key.0)
        .or_insert_with(|| {
            list.push(key.0);
            list.len() as u64 - 1
        });
    (id + 1) << 40 | (key.1 & ((1 << 40) - 1))
}

fn decode(v: u64) -> Option<Key> {
    let id = (v >> 40).checked_sub(1)?;
    let s = SECTIONS.lock().unwrap_or_else(|e| e.into_inner());
    Some((*s.0.get(id as usize)?, v & ((1 << 40) - 1)))
}

/// The section page title address `at` shows, if it is a section view the
/// table can stand for. No lock but the section number's.
pub(crate) fn key_of(at: usize) -> Option<Key> {
    if !on() {
        return None;
    }
    let p = at / TILE as usize;
    decode(keys().get(p)?.load(Relaxed))
}

/// A copy's own buffer (`crate::c4read::reserved_buffer`).
struct Res(ID3D12Resource);
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Res {}

enum Event {
    Mapped(u32, Key),
    Unmapped(u32, Key),
    Named(u32),
    Gpu(Key, u32, u32),
    /// A copy on the table (id, first title tile, tiles, its own buffer).
    CopyMade(u64, u32, u32, Res),
    CopyGone(u64, u32),
}

/// A host copy on the table (`Shadow::tabled`), copy `id`, has its own
/// buffer of `tiles` tiles from title tile `first`: views and barriers go on
/// it (views on the table are refused past 2^32 elements, and one resource
/// for all copies would be one state, §2a). Its tiles follow the pages'.
pub(crate) fn copy_made(id: u64, first: u32, tiles: u32, buffer: &ID3D12Resource) {
    if on() {
        events([Event::CopyMade(id, first, tiles, Res(buffer.clone()))]);
    }
}

/// That copy goes.
pub(crate) fn copy_gone(id: u64, first: u32) {
    if on() {
        events([Event::CopyGone(id, first)]);
    }
}

/// What happened since the last flush, in order.
static EVENTS: Mutex<Vec<Event>> = Mutex::new(Vec::new());
/// Title pages the guards saw opened since the last flush.
static DIRTY: Mutex<Option<HashSet<u32>>> = Mutex::new(None);

fn events(e: impl IntoIterator<Item = Event>) {
    EVENTS.lock().unwrap_or_else(|x| x.into_inner()).extend(e);
}

/// xmem mapped `[at, at + len)` to `section` from `offset` (after the
/// remap notice of the range).
pub(crate) fn mapped(at: usize, len: usize, section: usize, offset: u64) {
    if !on() || len == 0 {
        return;
    }
    let tile = TILE as usize;
    let mut out = Vec::new();
    let mut p = at.div_ceil(tile);
    while p < PAGES && (p + 1) * tile <= at.saturating_add(len) {
        let byte = offset + (p * tile - at) as u64;
        if byte.is_multiple_of(TILE) {
            let key = (section, byte / TILE);
            keys()[p].store(encode(key), Relaxed);
            out.push(Event::Mapped(p as u32, key));
        }
        p += 1;
    }
    events(out);
}

/// What `[at, at + len)` showed is gone.
pub(crate) fn unmapped(at: usize, len: usize) {
    if !on() || len == 0 {
        return;
    }
    let tile = TILE as usize;
    let mut out = Vec::new();
    let named = named_bits();
    // (Ranges up to the address space's end: `watch`'s tests.)
    for p in at / tile..at.saturating_add(len).div_ceil(tile).min(PAGES) {
        named[p / 64].fetch_and(!(1 << (p % 64)), Relaxed);
        let v = keys()[p].swap(0, Relaxed);
        if let Some(key) = decode(v) {
            out.push(Event::Unmapped(p as u32, key));
        }
    }
    events(out);
}

/// The card is handed `[at, at + len)` (a length of 0 or 1: no length).
pub(crate) fn name(at: u64, len: u64) {
    if !on() {
        return;
    }
    let len = if len <= 1 {
        STATS[S_UNSIZED].fetch_add(1, Relaxed);
        UNSIZED
    } else {
        len
    };
    let end = at.saturating_add(len).min(SPAN);
    let named = named_bits();
    let stamps = stamps_of_pages();
    let now = FLUSH.load(Relaxed) as u32;
    let mut new = Vec::new();
    for p in (at / TILE) as usize..end.div_ceil(TILE) as usize {
        // The stamp before the bit: the sweep clears the bit, then looks at
        // the stamp again (`sweep`).
        if stamps[p].load(Relaxed) != now {
            stamps[p].store(now, Relaxed);
        }
        let bit = 1u64 << (p % 64);
        if named[p / 64].load(Relaxed) & bit != 0 {
            continue;
        }
        if named[p / 64].fetch_or(bit, Relaxed) & bit == 0 {
            new.push(Event::Named(p as u32));
        }
    }
    if !new.is_empty() {
        STATS[S_NAMED].fetch_add(new.len() as u64, Relaxed);
        events(new);
    }
}

/// Stage 3 §5b, the first class moved whole (`VICTORY_S3_VIEWS=1`, with
/// S3.1; off): the 0x2404 views. Every copy of that memory is on the table
/// (no cap, no refusal, refreshes named whole); a page is the CPU's or the
/// card's: shader writes claim whole pages for lazy copy-back from the tile
/// (after the CPU's writes are pushed, `crate::host`'s `claim_table`), any
/// CPU touch fetches the page back, and a CPU write is pushed whole.
pub(crate) fn class_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        // On by default with S3.1 (runs 824-830: -9.7 ms); `=0` turns it off.
        let on = on() && !std::env::var_os("VICTORY_S3_VIEWS").is_some_and(|v| v == "0");
        if on {
            tracing::info!("stage 3, class 0x2404 views moved whole (VICTORY_S3_VIEWS, =0 off)");
        }
        on
    })
}

/// The owner (`crate::owner`'s consumer) of every claimed page of the
/// class: the tiles, not a copy (no host copy id reaches it).
pub(crate) const CLASS_OWNER: u64 = u64::MAX - 0x2404;

/// The title's reservation bits of the class.
const CLASS_BITS: u32 = 0x2404;

/// Whether title memory at `at` is the moved class's: 0x2404 memory that
/// is not home memory. A home arena (class C's, and S1's ring arena, which
/// holds the 0x2404 and 0x2004 parts of the ring's reservation) is the
/// page's one home already: its copies are placed, never on the table
/// (`Shadow::placed` is asked first), and the card reads and writes it in
/// place, so no tile, owner or claim of the class has a part in it.
pub(crate) fn in_class(at: u64) -> bool {
    // Home first: `vram_home::inside` rejects the class's bulk (above the
    // arenas) on two atomics, before `protection_of`'s lock.
    class_on()
        && class_of(crate::vram_home::inside(at as usize, 1), || {
            crate::writeback::protection_of(at as usize)
        })
}

/// [`in_class`] without the switch: whether the address is home memory,
/// and the reservation's bits (asked only when it is not).
fn class_of(home: bool, protection: impl FnOnce() -> u32) -> bool {
    !home && protection() == CLASS_BITS
}

/// A copy over home 0x2404 memory at the table (made there, or claimed
/// from it): counted, to be 0 (R1: home first, `Shadow::placed` is asked
/// before `Shadow::tabled`).
pub(crate) fn home_class_seen(at: u64) {
    if class_on()
        && crate::vram_home::inside(at as usize, 1)
        && crate::writeback::protection_of(at as usize) == CLASS_BITS
    {
        STATS[S_CLASS_HOME].fetch_add(1, Relaxed);
    }
}

/// Counters for the class's old-path lines (they are to be zero): a copy of
/// it not on the table, a declared shader write on such a copy, bytes of a
/// declared write the claim could not take.
pub(crate) fn class_off(what: usize, n: u64) {
    STATS[S_CLASS_OFF + what.min(2)].fetch_add(n, Relaxed);
}

/// Per title page: the flush it was last named at (low 32 bits).
fn stamps_of_pages() -> &'static [std::sync::atomic::AtomicU32] {
    static STAMPS: OnceLock<Box<[std::sync::atomic::AtomicU32]>> = OnceLock::new();
    STAMPS.get_or_init(|| {
        (0..PAGES)
            .map(|_| std::sync::atomic::AtomicU32::new(0))
            .collect()
    })
}

/// Stage 2b's draw log (the gpu agent's pass, after a submission's fence):
/// the 64 KiB title pages (address >> 16) the card read through buffer
/// records in `submission`. They count as named now, for the eviction of
/// tiles (`sweep`), never to make a tile.
#[allow(dead_code)] // Called by 2b-1's pass once it lands.
pub(crate) fn card_used(pages: &[u32], submission: u64) {
    let _ = submission;
    if !on() {
        return;
    }
    let stamps = stamps_of_pages();
    let now = FLUSH.load(Relaxed) as u32;
    for &p in pages {
        if let Some(s) = stamps.get(p as usize) {
            s.store(now, Relaxed);
        }
    }
    STATS[S_CARD_USED].fetch_add(pages.len() as u64, Relaxed);
}

/// The flush number now (for the stamps).
static FLUSH: AtomicU64 = AtomicU64::new(0);

/// The most a refresh of a table copy may name at once; a wider one (a root
/// view bound to the copy's end, a heap refreshed whole) takes the copy off
/// the table instead: what the card reads there is not known.
const NAME_MOST: u64 = 4 << 20;

/// A refresh of `[at, at + len)` of the table copy over
/// `[start, start + all)`: named if it is bounded, else the copy leaves the
/// table (`Shadow::refresh`).
pub(crate) fn refreshed(start: u64, all: u64, at: u64, len: u64) {
    if !on() {
        return;
    }
    if len > NAME_MOST && !in_class(start) {
        STATS[S_WIDE].fetch_add(1, Relaxed);
        written_off(start, all);
        return;
    }
    name(at, len.max(2));
}

/// Tiles the table may hold (`VICTORY_S31_TILES_MB`, 256, the interim cap
/// the house runs were made with): over it, the longest unnamed go first.
fn most_tiles() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| {
        let mb = std::env::var("VICTORY_S31_TILES_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(256);
        ((mb << 20) / TILE) as usize
    })
}

/// `VICTORY_S31_AGE_FREE=1` (off): [`sweep`] by the stamps.
fn age_free() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_S31_AGE_FREE").is_some_and(|v| v == "1"))
}

/// Whether the table holds [`most_tiles`]: no new copy goes on it (it stays
/// on today's path); copies on it still get tiles for what they name.
pub(crate) fn full() -> bool {
    let full = STATS[S_LIVE].load(Relaxed) as usize >= most_tiles();
    if full {
        STATS[S_FULL].fetch_add(1, Relaxed);
    }
    full
}

/// Flushes a page may go unnamed before its tile goes.
const FREE_AFTER: u32 = 256;
/// Flushes between sweeps.
const SWEEP_EVERY: u64 = 64;

/// Frees the tiles of pages not named for [`FREE_AFTER`] flushes, and over
/// [`most_tiles`] the longest unnamed. A page's named bits are cleared
/// first and its stamps looked at again: one named meanwhile stays.
fn sweep(r: &mut Registry, now: u64) {
    let stamps = stamps_of_pages();
    let named = named_bits();
    let now32 = now as u32;
    let stamp_of = |r: &Registry, key: &Key| -> u32 {
        r.shown
            .get(key)
            .into_iter()
            .flatten()
            .map(|&t| stamps[t as usize].load(Relaxed))
            .max()
            .unwrap_or(0)
    };
    let mut by_age: Vec<(u32, Key)> = r
        .pages
        .keys()
        .map(|k| (now32.wrapping_sub(stamp_of(r, k)), *k))
        .collect();
    by_age.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let over = r.pages.len().saturating_sub(most_tiles());
    for (i, (age, key)) in by_age.into_iter().enumerate() {
        if age < FREE_AFTER && i >= over {
            break;
        }
        let aliases: Vec<u32> = r
            .shown
            .get(&key)
            .map(|s| s.iter().copied().collect())
            .unwrap_or_default();
        let before = stamp_of(r, &key);
        for &t in &aliases {
            named[t as usize / 64].fetch_and(!(1 << (t % 64)), Relaxed);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        if stamp_of(r, &key) != before {
            // Named meanwhile: it stays.
            for &t in &aliases {
                named[t as usize / 64].fetch_or(1 << (t % 64), Relaxed);
            }
            continue;
        }
        let Some(mut page) = r.pages.remove(&key) else {
            continue;
        };
        for t in std::mem::take(&mut page.mapped) {
            crate::c4read::disown_tile(t);
            crate::c4read::queue_map(t, None);
            r.copies_follow(t, None);
        }
        crate::c4read::give_tile_later(page.heap, page.tile);
        r.due.remove(&key);
        r.hot.remove(&key);
        STATS[if age >= FREE_AFTER {
            S_FREED_COLD
        } else {
            S_FREED_CAP
        }]
        .fetch_add(1, Relaxed);
    }
}

/// Shaders are declared to write `[at, at + len)`: left out of pushes of
/// those pages for a while (mixed pages).
pub(crate) fn gpu_wrote(at: u64, len: u64) {
    if !on() || len == 0 {
        return;
    }
    let mut out = Vec::new();
    let end = at.saturating_add(len);
    let mut a = at;
    while a < end {
        let page_end = (a / TILE + 1) * TILE;
        let to = end.min(page_end);
        if let Some(key) = key_of(a as usize) {
            out.push(Event::Gpu(key, (a % TILE) as u32, (to - a) as u32));
        }
        a = to;
    }
    events(out);
}

/// The guards opened the block at `at` (`crate::watch`'s `unclean`).
pub(crate) fn dirtied(at: usize, why: u8) {
    if !on() {
        return;
    }
    let p = at / TILE as usize;
    if p >= PAGES || keys()[p].load(Relaxed) == 0 {
        return;
    }
    // Why, for the line: `crate::watch::opened`'s reason (low 4 bits), and
    // whether through another address of the page.
    WHY[usize::from(why & 0xf)][usize::from(why & 0x10 != 0)].fetch_add(1, Relaxed);
    DIRTY
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashSet::new)
        .insert(p as u32);
}

struct Page {
    heap: u32,
    tile: u32,
    /// Title pages mapped to the tile in the table.
    mapped: BTreeSet<u32>,
    /// The guards' asking number when last pushed.
    pushed: u64,
    /// The flush S3.2 last said it current at.
    current: u64,
    /// Declared shader writes: offset, bytes, flush.
    gpu: Vec<(u32, u32, u64)>,
    /// S3.3: the flushes of its last three pushes, newest first.
    recent: [u64; 3],
    /// S3.3: the flush it became hot at (0: not hot).
    hot_since: u64,
    /// The moved class's (`in_class`).
    class: bool,
}

/// S3.3 (`VICTORY_S33=1`, with S3.1; off by default): the hot set. A page
/// pushed in at least 3 of the last 4 flushes loses its guard and is pushed
/// whole at every flush without asking; every 64 flushes it is guarded
/// again and leaves the set, to come back only if it is still written.
pub(crate) fn s33() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = on() && std::env::var_os("VICTORY_S33").is_some_and(|v| v == "1");
        if on {
            tracing::info!("S3.3 on (VICTORY_S33=1): pages pushed in 3 of the last 4 flushes are pushed every flush unguarded, guarded again every 64");
        }
        on
    })
}

/// Flushes a hot page stays hot before it is guarded again.
const HOT_FOR: u64 = 64;

#[derive(Default)]
struct Registry {
    /// Every title page showing each key.
    shown: HashMap<Key, BTreeSet<u32>>,
    pages: HashMap<Key, Page>,
    /// Keys to push at the next flush.
    due: HashSet<Key>,
    /// S3.3: the hot set.
    hot: HashSet<Key>,
    flushes: u64,
    /// Copies on the table: (first title tile, id) -> (tiles, own buffer).
    copies: std::collections::BTreeMap<(u32, u64), (u32, Res)>,
    /// The most tiles of any copy (how far back a lookup by tile looks).
    longest: u32,
}

impl Registry {
    /// Title tile `t` shows the pool's tile `to` (or nothing): every copy
    /// that holds `t` maps its own tile there too.
    fn copies_follow(&self, t: u32, to: Option<(u32, u32)>) {
        let low = t.saturating_sub(self.longest);
        for (&(first, _), (tiles, buffer)) in self.copies.range((low, 0)..=(t, u64::MAX)) {
            if first + tiles > t {
                crate::c4read::queue_map_on(&buffer.0, t - first, to);
                STATS[S_COPY_TILES].fetch_add(1, Relaxed);
            }
        }
    }
}

static REGISTRY: Mutex<Option<Registry>> = Mutex::new(None);

fn registry() -> std::sync::MutexGuard<'static, Option<Registry>> {
    REGISTRY.lock().unwrap_or_else(|e| e.into_inner())
}

/// S3.2: push `key`'s page at the next flush. False if it has no tile.
pub(crate) fn push_page(key: Key) -> bool {
    let mut g = registry();
    let Some(r) = g.as_mut() else {
        return false;
    };
    if !r.pages.contains_key(&key) {
        return false;
    }
    r.due.insert(key);
    true
}

/// S3.2: `key`'s tile holds what the title has (nothing to push).
pub(crate) fn mark_current(key: Key) {
    let mut g = registry();
    if let Some(r) = g.as_mut() {
        let f = r.flushes;
        if let Some(p) = r.pages.get_mut(&key) {
            p.current = f;
        }
    }
}

/// The flush number at which S3.2 last marked `key` current, and the
/// guards' asking at its last push.
#[allow(dead_code)] // For S3.2.
pub(crate) fn stamps(key: Key) -> Option<(u64, u64)> {
    registry()
        .as_ref()
        .and_then(|r| r.pages.get(&key).map(|p| (p.current, p.pushed)))
}

/// Copy-back (`crate::lazy_back`): the buffer placed over the pool heap of
/// the tile of the page title address `at` shows, and `at`'s offset in it.
pub(crate) fn tile_at(at: usize) -> Option<(ID3D12Resource, u64)> {
    let key = key_of(at)?;
    let (heap, tile) = {
        let g = registry();
        let p = g.as_ref()?.pages.get(&key)?;
        (p.heap, p.tile)
    };
    let host = crate::host::host()?;
    let buffer = crate::c4read::heap_buffer(&host.device, heap)?;
    Some((buffer, u64::from(tile) * TILE + (at as u64 % TILE)))
}

/// Copy-back of a submission's declared writes on table copies
/// (`crate::host`'s claims): `claimed` bytes left to lazy copy-back, `left`
/// bytes it could not take (not whole pages, not lazy kinds, or written by
/// the CPU too): those the title does not see in build 2.
pub(crate) fn back(claimed: u64, left: u64) {
    STATS[S_BACK_CLAIMED].fetch_add(claimed, Relaxed);
    STATS[S_BACK_LEFT].fetch_add(left, Relaxed);
}

/// Maps title page `t` to `page`'s tile, if no card copy holds it.
fn map_alias(page: &mut Page, t: u32) {
    if page.mapped.contains(&t) {
        return;
    }
    if crate::c4read::own_tile(t) {
        crate::c4read::queue_map(t, Some((page.heap, page.tile)));
        page.mapped.insert(t);
        STATS[S_ALIASES_MAPPED].fetch_add(1, Relaxed);
    } else {
        STATS[S_HELD].fetch_add(1, Relaxed);
    }
}

fn unmap_alias(page: &mut Page, t: u32) {
    if page.mapped.remove(&t) {
        crate::c4read::disown_tile(t);
        crate::c4read::queue_map(t, None);
    }
}

/// victory-submit, ahead of C4-3's flush: the events since the last one
/// change the table; new and changed pages are staged for the push.
/// Microseconds in [`flush`]'s parts since the last line: the hooks'
/// drain, events and the opened pages, the guards' asking, staging.
static FLUSH_PARTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The flushes so far (the class hooks' clock).
pub(crate) fn flushes() -> u64 {
    FLUSH.load(Relaxed)
}

pub(crate) fn flush(device: &ID3D12Device) {
    if !on() {
        return;
    }
    let started = std::time::Instant::now();
    // The class hooks' writes reach the guards' "opened" and so `DIRTY`
    // before it is taken (`crate::classhooks`).
    #[cfg(windows)]
    if crate::classhooks::active() {
        crate::classhooks::flushed(FLUSH.load(Relaxed) + 1);
        crate::watch::drain_hooked();
    }
    let mut mark = started;
    let mut part = |i: usize| {
        let now = std::time::Instant::now();
        FLUSH_PARTS[i].fetch_add((now - mark).as_micros() as u64, Relaxed);
        mark = now;
    };
    part(0);
    // Copies shaders write leave the table first (no lock of ours held).
    let let_go = std::mem::take(&mut *LET_GO.lock().unwrap_or_else(|e| e.into_inner()));
    for (at, len) in let_go {
        STATS[S_LET_GO].fetch_add(crate::shadow::table_let_go(at, len), Relaxed);
    }
    let events = std::mem::take(&mut *EVENTS.lock().unwrap_or_else(|e| e.into_inner()));
    let dirty = DIRTY.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut g = registry();
    let r = g.get_or_insert_with(Registry::default);
    r.flushes += 1;
    let flushes = r.flushes;
    FLUSH.store(flushes, Relaxed);
    for e in events {
        match e {
            Event::Mapped(t, key) => {
                r.shown.entry(key).or_default().insert(t);
                if let Some(page) = r.pages.get_mut(&key) {
                    map_alias(page, t);
                    let to = (page.heap, page.tile);
                    r.copies_follow(t, Some(to));
                }
            }
            Event::Unmapped(t, key) => {
                let empty = r.shown.get_mut(&key).is_some_and(|s| {
                    s.remove(&t);
                    s.is_empty()
                });
                if let Some(page) = r.pages.get_mut(&key) {
                    unmap_alias(page, t);
                    r.copies_follow(t, None);
                }
                if empty {
                    r.shown.remove(&key);
                    if let Some(mut page) = r.pages.remove(&key) {
                        for t in std::mem::take(&mut page.mapped) {
                            crate::c4read::disown_tile(t);
                            crate::c4read::queue_map(t, None);
                            r.copies_follow(t, None);
                        }
                        crate::c4read::give_tile_later(page.heap, page.tile);
                        r.due.remove(&key);
                        r.hot.remove(&key);
                        STATS[S_TILES_GONE].fetch_add(1, Relaxed);
                    }
                }
            }
            Event::Named(t) => {
                let Some(key) = decode(keys()[t as usize].load(Relaxed)) else {
                    STATS[S_NOT_VIEW].fetch_add(1, Relaxed);
                    continue;
                };
                if r.pages.contains_key(&key) {
                    continue;
                }
                // The cap covers names into copies already on the table too:
                // this page still gets its tile (a list recorded now reads
                // it), but the copies over it leave the table at the next
                // flush and its page stays off it.
                if r.pages.len() >= most_tiles() {
                    STATS[S_OVER_CAP_NAMED].fetch_add(1, Relaxed);
                    written_off(u64::from(t) * TILE, TILE);
                }
                let Some((heap, tile)) = crate::c4read::one_tile(device) else {
                    STATS[S_NO_TILE].fetch_add(1, Relaxed);
                    continue;
                };
                let mut page = Page {
                    heap,
                    tile,
                    mapped: BTreeSet::new(),
                    pushed: 0,
                    current: 0,
                    gpu: Vec::new(),
                    recent: [0; 3],
                    hot_since: 0,
                    class: in_class(u64::from(t) * TILE),
                };
                let shown: Vec<u32> = r
                    .shown
                    .get(&key)
                    .map(|s| s.iter().copied().collect())
                    .unwrap_or_default();
                for a in shown {
                    map_alias(&mut page, a);
                    r.copies_follow(a, Some((heap, tile)));
                }
                r.pages.insert(key, page);
                r.due.insert(key);
                STATS[S_TILES_MADE].fetch_add(1, Relaxed);
            }
            Event::Gpu(key, off, len) => {
                if let Some(page) = r.pages.get_mut(&key) {
                    page.gpu.push((off, len, flushes));
                    STATS[S_GPU_RANGES].fetch_add(1, Relaxed);
                }
            }
            Event::CopyMade(id, first, tiles, buffer) => {
                // The pages it holds that have tiles already.
                for t in first..first.saturating_add(tiles).min(PAGES as u32) {
                    if let Some(key) = decode(keys()[t as usize].load(Relaxed))
                        && let Some(page) = r.pages.get(&key)
                    {
                        crate::c4read::queue_map_on(
                            &buffer.0,
                            t - first,
                            Some((page.heap, page.tile)),
                        );
                        STATS[S_COPY_TILES].fetch_add(1, Relaxed);
                    }
                }
                r.longest = r.longest.max(tiles);
                r.copies.insert((first, id), (tiles, buffer));
            }
            Event::CopyGone(id, first) => {
                r.copies.remove(&(first, id));
            }
        }
    }
    for t in dirty.into_iter().flatten() {
        if let Some(key) = decode(keys()[t as usize].load(Relaxed))
            && r.pages.contains_key(&key)
        {
            // S3.2's line: pages due for the guards' asking alone, and
            // pages the asking found due already (a known writer's push, a
            // new tile).
            ASKED[usize::from(!r.due.insert(key))].fetch_add(1, Relaxed);
        }
    }
    // Tiles go on unmap only: freeing by age (`VICTORY_S31_AGE_FREE=1`,
    // off) took pages descriptor records named once and the card kept
    // reading (run 788: a body gone). The card's own marks of the pages it
    // used (stage 2b's draw log) are to feed the stamps before it is on.
    if age_free() && flushes.is_multiple_of(SWEEP_EVERY) {
        sweep(r, flushes);
    }
    // S3.3: the hot set goes every flush.
    if s33() {
        let hot: Vec<Key> = r.hot.iter().copied().collect();
        r.due.extend(hot);
    }
    let due: Vec<Key> = r.due.drain().collect();
    part(1);
    for key in due {
        let Some(page) = r.pages.get_mut(&key) else {
            continue;
        };
        page.gpu.retain(|g| g.2 + GPU_KEEP > flushes);
        // The title address to read: any that shows the page.
        let Some(&t) = page
            .mapped
            .iter()
            .next()
            .or_else(|| r.shown.get(&key).and_then(|s| s.iter().next()))
        else {
            continue;
        };
        let at = t as usize * TILE as usize;
        // Owned by the card (lazy copy-back): the tile is current, and the
        // title's bytes are not; a fault on the read would fetch them.
        if crate::owner::on() && crate::owner::owned(t as usize) {
            STATS[S_OWNED_SKIPPED].fetch_add(1, Relaxed);
            continue;
        }
        // S3.3: a hot page is pushed without asking, but for every 64th
        // flush, when it is guarded again and leaves the set.
        let hot = page.hot_since != 0;
        let leaves = hot && (flushes - page.hot_since).is_multiple_of(HOT_FOR);
        if leaves {
            page.hot_since = 0;
            page.recent = [0; 3];
            r.hot.remove(&key);
            STATS[S_HOT_LEFT].fetch_add(1, Relaxed);
        }
        let now = if hot && !leaves {
            STATS[S_HOT_PUSHED].fetch_add(1, Relaxed);
            page.pushed
        } else {
            // The guard first, then the read: a write after it is seen.
            let asking = std::time::Instant::now();
            let asked = crate::watch::writes(at, at + TILE as usize, true);
            FLUSH_PARTS[2].fetch_add(asking.elapsed().as_micros() as u64, Relaxed);
            let Some((now, _)) = asked else {
                STATS[S_UNGUARDED].fetch_add(1, Relaxed);
                continue;
            };
            now
        };
        let staging = std::time::Instant::now();
        let Some(dst) = crate::c4read::heap_buffer(device, page.heap) else {
            STATS[S_NO_TILE].fetch_add(1, Relaxed);
            continue;
        };
        // The moved class's pages are whole: a CPU write follows a fetch of
        // the card's bytes, so the CPU's page is complete.
        let pieces = if page.class {
            vec![(0, TILE as u32)]
        } else {
            around(&page.gpu)
        };
        if pieces.len() != 1 {
            STATS[S_MIXED].fetch_add(1, Relaxed);
        }
        let mut ok = true;
        for (off, len) in pieces {
            ok &= stage(device, &dst, page.tile, at, off, len);
        }
        FLUSH_PARTS[3].fetch_add(staging.elapsed().as_micros() as u64, Relaxed);
        if ok {
            page.pushed = now;
            STATS[S_PUSHED].fetch_add(1, Relaxed);
            if !hot || leaves {
                page.recent = [flushes, page.recent[0], page.recent[1]];
                if s33() && page.recent[2] != 0 && page.recent[2] + 3 >= flushes && !leaves {
                    page.hot_since = flushes;
                    r.hot.insert(key);
                    STATS[S_HOT_ENTERED].fetch_add(1, Relaxed);
                }
            }
        } else {
            STATS[S_PUSH_FAILED].fetch_add(1, Relaxed);
        }
    }
    STATS[S_LIVE].store(r.pages.len() as u64, Relaxed);
    STATS[S_HOT_LIVE].store(r.hot.len() as u64, Relaxed);
    STATS[S_FLUSH_US].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
}

fn stage(
    device: &ID3D12Device,
    dst: &ID3D12Resource,
    tile: u32,
    at: usize,
    off: u32,
    len: u32,
) -> bool {
    STATS[S_PUSHED_BYTES].fetch_add(u64::from(len), Relaxed);
    crate::c4push::stage(
        device,
        dst,
        u64::from(tile) * TILE + u64::from(off),
        at + off as usize,
        len as usize,
    )
}

/// The parts of a page outside the declared shader writes: (offset, bytes).
fn around(gpu: &[(u32, u32, u64)]) -> Vec<(u32, u32)> {
    let mut cut: Vec<(u32, u32)> = gpu.iter().map(|g| (g.0, g.0 + g.1)).collect();
    cut.sort_unstable();
    let mut out = Vec::new();
    let mut at = 0u32;
    for (from, to) in cut {
        if from > at {
            out.push((at, from - at));
        }
        at = at.max(to);
    }
    let page = TILE as u32;
    if at < page {
        out.push((at, page - at));
    }
    out
}

const S_NAMED: usize = 0;
const S_UNSIZED: usize = 1;
const S_NOT_VIEW: usize = 2;
const S_NO_TILE: usize = 3;
const S_TILES_MADE: usize = 4;
const S_TILES_GONE: usize = 5;
const S_ALIASES_MAPPED: usize = 6;
const S_HELD: usize = 7;
const S_GPU_RANGES: usize = 8;
const S_MIXED: usize = 9;
const S_PUSHED: usize = 10;
const S_PUSHED_BYTES: usize = 11;
const S_PUSH_FAILED: usize = 12;
const S_UNGUARDED: usize = 13;
const S_FLUSH_US: usize = 14;
const S_LIVE: usize = 15;
const S_PLACED: usize = 16;
const S_BACK_CLAIMED: usize = 17;
const S_BACK_LEFT: usize = 18;
const S_OWNED_SKIPPED: usize = 19;
const S_COPY_TILES: usize = 20;
const S_LET_GO: usize = 21;
const S_REFUSED: usize = 22;
const S_HOT_ENTERED: usize = 23;
const S_HOT_LEFT: usize = 24;
const S_HOT_PUSHED: usize = 25;
const S_HOT_LIVE: usize = 26;
const S_WIDE: usize = 27;
const S_FREED_COLD: usize = 28;
const S_FREED_CAP: usize = 29;
const S_FULL: usize = 30;
const S_CARD_USED: usize = 31;
const S_OVER_CAP_NAMED: usize = 32;
/// The moved class (`class_off`): copies not on the table, declared writes
/// on them, bytes a claim could not take.
const S_CLASS_OFF: usize = 33;
const S_CLASS_PLACED: usize = 36;
/// [`home_class_seen`].
const S_CLASS_HOME: usize = 37;
static STATS: [AtomicU64; 38] = [const { AtomicU64::new(0) }; 38];

/// Our call sites whose reads or writes released owned pages
/// (`crate::owner::before_our_read`): (site, in the class) -> pages,
/// microseconds waiting, microseconds fetching. Since the last line.
type Site = (&'static std::panic::Location<'static>, bool);
static READERS: Mutex<Option<HashMap<Site, [u64; 3]>>> = Mutex::new(None);

pub(crate) fn reader(
    site: &'static std::panic::Location<'static>,
    class: bool,
    pages: usize,
    wait_us: u64,
    fetch_us: u64,
) {
    let mut r = READERS.lock().unwrap_or_else(|e| e.into_inner());
    let e = r
        .get_or_insert_with(HashMap::new)
        .entry((site, class))
        .or_insert([0; 3]);
    e[0] += pages as u64;
    e[1] += wait_us;
    e[2] += fetch_us;
}

/// Microseconds in [`crate::host`]'s class claim (`claim_table`), and of
/// that in its [`flush`], since the last line.
pub(crate) static CLAIM_US: AtomicU64 = AtomicU64::new(0);
pub(crate) static CLAIM_FLUSH_US: AtomicU64 = AtomicU64::new(0);

/// The stall line (release builds too): the class claim's time, the
/// release times by why, and our sites that released owned pages.
pub(crate) fn stall_line(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    crate::owner::stall_line(frames);
    if !on() {
        return;
    }
    let ms = |a: &AtomicU64| a.swap(0, Relaxed) as f64 / frames / 1000.0;
    let (claim, flush) = (ms(&CLAIM_US), ms(&CLAIM_FLUSH_US));
    let mut sites: Vec<(Site, [u64; 3])> = READERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
        .map(|m| m.into_iter().collect())
        .unwrap_or_default();
    sites.sort_by_key(|(_, v)| std::cmp::Reverse(v[1] + v[2]));
    let named: Vec<String> = sites
        .iter()
        .take(10)
        .map(|((s, class), v)| {
            format!(
                "{}:{}{} {:.1} pages {:.2} + {:.2} ms",
                s.file().rsplit(['/', '\\']).next().unwrap_or(s.file()),
                s.line(),
                if *class { " (class)" } else { "" },
                v[0] as f64 / frames,
                v[1] as f64 / frames / 1000.0,
                v[2] as f64 / frames / 1000.0,
            )
        })
        .collect();
    let parts = FLUSH_PARTS
        .each_ref()
        .map(|a| a.swap(0, Relaxed) as f64 / frames / 1000.0);
    tracing::info!(
        "S3.1 flush parts per frame, ms (all flushes): hooks' drain {:.2}, events and the opened {:.2}, the guards' asking {:.2}, staging {:.2}",
        parts[0],
        parts[1],
        parts[2],
        parts[3]
    );
    tracing::info!(
        "stage 3 class stalls per frame: claim {claim:.2} ms (its flush {flush:.2}); our sites releasing owned pages (pages, ms waiting + fetching): {}",
        if named.is_empty() {
            "none".to_string()
        } else {
            named.join(", ")
        }
    );
}

/// S3.1's tiles now (C4-3's line splits its pool by holder).
pub(crate) fn tiles_live() -> u64 {
    STATS[S_LIVE].load(Relaxed)
}
/// Pages on tiles the guards saw opened, by reason and alias.
static WHY: [[AtomicU64; 2]; 16] = [const { [const { AtomicU64::new(0) }; 2] }; 16];
const WHY_NAMES: [&str; 16] = [
    "never-clean",
    "title-fault",
    "kernel-write",
    "ours",
    "section-write",
    "kernel-write-done",
    "write-back",
    "remap-absent",
    "remap",
    "unguarded",
    "?",
    "?",
    "?",
    "?",
    "?",
    "?",
];

/// Since the last [`asked`]: pages the guards' asking made due alone, and
/// pages it found due already.
static ASKED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// S3.2's line: [`ASKED`], taken.
pub(crate) fn asked() -> [u64; 2] {
    [0, 1].map(|i| ASKED[i].swap(0, Relaxed))
}

/// A host copy was placed on the table (`Shadow::tabled`).
pub(crate) fn placed(class: bool) {
    STATS[S_PLACED].fetch_add(1, Relaxed);
    if class {
        STATS[S_CLASS_PLACED].fetch_add(1, Relaxed);
    }
}

/// The frame line.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let s: Vec<f64> = STATS
        .iter()
        .enumerate()
        .map(|(i, v)| if i == S_LIVE { v.load(Relaxed) } else { v.swap(0, Relaxed) } as f64)
        .collect();
    let f = |i: usize| s[i] / frames;
    let why: Vec<String> = (0..16)
        .flat_map(|w| [0, 1].map(|a| (w, a)))
        .filter_map(|(w, a)| {
            let n = WHY[w][a].swap(0, Relaxed);
            (n > 0).then(|| {
                format!(
                    "{}{} {:.1}",
                    if a == 1 { "alias:" } else { "" },
                    WHY_NAMES[w],
                    n as f64 / frames
                )
            })
        })
        .collect();
    tracing::info!(
        "S3.1 pages on tiles opened by the guards per frame, by why: {}",
        why.join(", ")
    );
    if class_on() {
        tracing::info!(
            "stage 3 class 0x2404 per frame (old-path lines are to be 0): {:.2} copies placed on the table; old path: {:.2} copies not on the table, {:.2} declared shader writes on them, {:.3} MB of declared writes no claim took; home 0x2404 (S1's ring arena, class C) at the table or its claims {:.2} (to be 0)",
            f(S_CLASS_PLACED),
            f(S_CLASS_OFF),
            f(S_CLASS_OFF + 1),
            f(S_CLASS_OFF + 2) / 1e6,
            f(S_CLASS_HOME),
        );
    }
    tracing::info!(
        "S3.1 per frame: {:.1} copies placed on the table, {:.2} let go as shader-written, {:.1} refused (written pages), {:.1} pages named ({:.1} asks with no length), {:.1} not views; tiles {:.1} made, {:.1} gone, {} live ({:.0} MB), {:.1} with no tile; aliases {:.1} mapped, {:.1} held by card copies, {:.1} copies' own tiles mapped; pushes {:.1} ({:.2} MB, {:.1} mixed, {:.1} declared ranges kept out, {:.1} failed, {:.1} unguarded, {:.1} skipped as owned by the card); copy-back: {:.2} MB claimed for lazy, {:.2} MB of declared writes it could not take; hot set (S3.3): {} pages, {:.1} entered, {:.1} left, {:.1} pushed unasked; tiles freed {:.1} unnamed, {:.1} over the cap; {:.2} copies kept off a full table, {:.2} pages named over the cap (their copies leave);{:.2} copies off the table for a refresh too wide to name; {:.3} ms of flush",
        f(S_PLACED),
        f(S_LET_GO),
        f(S_REFUSED),
        f(S_NAMED),
        f(S_UNSIZED),
        f(S_NOT_VIEW),
        f(S_TILES_MADE),
        f(S_TILES_GONE),
        s[S_LIVE],
        s[S_LIVE] * TILE as f64 / 1e6,
        f(S_NO_TILE),
        f(S_ALIASES_MAPPED),
        f(S_HELD),
        f(S_COPY_TILES),
        f(S_PUSHED),
        f(S_PUSHED_BYTES) / 1e6,
        f(S_MIXED),
        f(S_GPU_RANGES),
        f(S_PUSH_FAILED),
        f(S_UNGUARDED),
        f(S_OWNED_SKIPPED),
        f(S_BACK_CLAIMED) / 1e6,
        f(S_BACK_LEFT) / 1e6,
        s[S_HOT_LIVE],
        f(S_HOT_ENTERED),
        f(S_HOT_LEFT),
        f(S_HOT_PUSHED),
        f(S_FREED_COLD),
        f(S_FREED_CAP),
        f(S_FULL),
        f(S_OVER_CAP_NAMED),
        f(S_WIDE),
        f(S_FLUSH_US) / 1e3,
    );
}

#[cfg(test)]
mod tests {
    use super::around;

    /// Home memory is not the moved class, whatever its bits: S1's ring
    /// arena holds 0x2404 pages, class C's arena is 0x2404 too.
    #[test]
    fn home_memory_is_not_the_moved_class() {
        assert!(super::class_of(false, || 0x2404));
        assert!(!super::class_of(true, || 0x2404));
        assert!(!super::class_of(false, || 0x2004));
        assert!(!super::class_of(true, || unreachable!(
            "home is asked first"
        )));
    }

    #[test]
    fn pushes_go_around_declared_writes() {
        assert_eq!(around(&[]), vec![(0, 65536)]);
        assert_eq!(around(&[(0, 100, 1)]), vec![(100, 65436)]);
        assert_eq!(
            around(&[(200, 100, 1), (250, 100, 1), (1000, 24, 2)]),
            vec![(0, 200), (350, 650), (1024, 64512)]
        );
        assert_eq!(around(&[(0, 65536, 1)]), vec![]);
    }
}
