//! The graphics-heap feed under Vulkan (`VICTORY_VK_HEAP_FEED=1`,
//! `VICTORY_VK_HEAP_CHECK=1`; both off): hooks in the title announce the
//! byte ranges they hand out of the 0x8404 ring (victory-mem `heap_feed`,
//! the stub from victory-loader `heap_feed_hook`), and the ring's dirty hub
//! (`vram_home::RingDirtyHub`) takes them as written pages beside the
//! kernel's write watch.
//!
//! **Modes.**
//! - Off (default): nothing here runs; the hooks are not put in.
//! - `VICTORY_VK_HEAP_CHECK=1`: the hooks feed; the kernel is still asked
//!   about the whole ring at every drain, and the fed pages are added (so
//!   nothing can be missed). A shadow of the checked region is compared with
//!   the ring at every drain on the pages the kernel or the feed says were
//!   written: a changed byte run that no fed (held) range covers is a miss,
//!   reported as `(va, len)` (10 s lines; the first misses in full). The
//!   checked region is `VICTORY_VK_HEAP_FEED_COVER`, or without it the hull
//!   of the fed ranges (64 KiB granules), which also says where to put the
//!   cover. Costs a shadow of the ring (up to ~174 MB of host memory) and
//!   the compares: diagnostic only.
//! - `VICTORY_VK_HEAP_FEED=1` (without the check): fed pages are marked
//!   written, and the kernel is **not** asked about the covered regions
//!   (`VICTORY_VK_HEAP_FEED_COVER`; at least 1 MiB stretches). Without a
//!   cover the feed only adds pages (safe, no gain). A drain that could not
//!   see every announcement (the ring lapped: no drain for ~65k
//!   allocations) asks the kernel about everything.
//!
//! `VICTORY_VK_HEAP_FEED_COVER=pool` covers the title's GPU page pool
//! wherever ASLR put it: `[base, base + total)` from the title's globals
//! (+0x75df1b8, +0x75df1d0), followed from the first drain after the title
//! made it. Every 10 s line also names what the kernel says was written
//! outside the cover (`rest_written_mb`, `rest_top` by 1 MiB).
//!
//! `VICTORY_VK_HEAP_FEED_COVER=ring` covers the whole ring (174 MiB: the
//! pool, then the title's 0x2404 and 0x2004 splits). Two more sources feed
//! it: the exit of the title's per-kind frame-ring allocator (victory-loader
//! `heap_feed_hook::KIND_EXIT`; kinds 1-3 in the 0x2004 split, 4-5 in the
//! 0x2404 split), and the title's write-backs of cached memory
//! (`crate::writeback`'s hook, [`wrote_back`]; the console needs one for
//! every line the title stores in the 0x2004 split before the card reads
//! it). The feed trusts the cover only with every pool hook, the frame-ring
//! hook and all six write-back sites in. The 10 s line splits what was fed,
//! written (by the kernel's word) and missed by part (`8404`, `2404`, `2004`,
//! `other`): `missed_by_part` (`runs/pages/KB`) and `missed_top` (the 64 KiB
//! granules with the most missed bytes, as part + offset, with the frame
//! ring's block there: kind `k` slot `s`, or one of init's blocks `x…`).
//!
//! `VICTORY_VK_HEAP_FEED_CARVE` (with `COVER=ring`; default `x380,x2f8,objs`,
//! `none` to turn it off) carves out of the ring cover the blocks the title
//! writes without any hooked allocator: init's `x380` and `x2f8` in the
//! 0x2404 split (run 1638: every 2404 miss after the world) and the pool
//! objects init puts after kind 3 in the 0x2004 split (`objs`). Their bases
//! and sizes are read from the title's init globals (victory-loader
//! `heap_feed_hook::RING_BLOCKS`, `RING_OBJS`) once init is done; until then
//! the feed skips nothing. The kernel is asked about the carve-outs (and the
//! held ranges) only; under the check, misses inside them are counted apart
//! (`carved_missed`), not in `missed_by_part`. The 10 s line gives
//! `carved_out_mb` and the carve-outs.
//!
//! Turn the feed on only after a check run over the same cover shows zero
//! `unfed` and `late` misses.
//!
//! **Reading the check.** Each miss printed in full gives its 4 KiB offset
//! (`off4k`), its offset in the title's pool page (`pool_off`; the page
//! take's header sits at `page_size - 0x18`), how many drains ago the feed
//! last named its 4 KiB page (`-1`: never), and its old and new bytes. The
//! 10 s line sorts late and unfed misses by that age (`never`: a page no hook
//! names, a writer of its own; old: an allocation written in place long
//! after it was handed out) and names the five most frequent unfed
//! `(va + len @ pool_off / off4k x count)`.

#![cfg_attr(not(all(windows, feature = "vk")), allow(dead_code))]

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};

use victory_mem::Range;
use victory_mem::heap_feed::{
    self as hf, AgeHist, HeapCheck, Hold, MissHist, MissSorter, PageAges, Splits, TopMisses,
};

/// Covered stretches shorter than this are asked about anyway.
const MIN_SKIP: u64 = 1 << 20;
/// The OS page (the write watch's granule).
const OS_PAGE: u64 = 4096;
/// The learned region's granule.
const GRANULE: u64 = 64 << 10;
/// Misses printed in full per run.
const SHOW_MISSES: u64 = 32;

/// The hook's address triple for victory-loader's stub: the feed ring's
/// head counter, its first slot and its index mask.
pub fn ring_addrs() -> (usize, usize, u32) {
    hf::global().producer_addrs()
}

/// Whether the hooks are wanted (either switch).
pub fn wanted() -> bool {
    hf::hooks_wanted()
}

/// Whether the fresh-page hooks announce pages whole
/// (`VICTORY_VK_HEAP_FEED_PAGE=whole`) or only their headers (the default).
pub fn page_whole() -> bool {
    hf::page_whole()
}

/// Sites the loader put in, and the ones it could not.
static HOOKED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The loader's word on the hook (`resolution::Patched` as text).
pub fn said(what: &str, done: &str) {
    let ok = done.ends_with("Done");
    HOOKED[usize::from(!ok)].fetch_add(1, Relaxed);
    if ok {
        tracing::info!(
            what,
            feed = hf::feed_on(),
            check = hf::check_on(),
            hold = hf::hold_drains(),
            page = if hf::page_whole() { "whole" } else { "header" },
            "heap feed: hooked"
        );
    } else {
        tracing::warn!(
            what,
            done,
            "heap feed: NOT hooked; the feed stays empty (the write watch covers everything)"
        );
    }
}

/// The descriptor sync's records under the feed (`VICTORY_VK_DESC_FEED`),
/// since the last report: records read in fed ranges, of them changed;
/// records read in the verifier's rest, of them changed; and the rest's
/// changed records sorted at the next drain into races and misses.
pub(crate) static DESC_SLOTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// The verifier's changed records in the rest (addresses), for the next
/// drain to sort; capped.
pub(crate) static DESC_REST_CHANGED: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());

/// Most changed rest records kept between two drains.
pub(crate) const DESC_REST_CAP: usize = 1 << 16;

/// The addresses of the title's pool globals (its base pointer, its page
/// size, a u32, and its pages' total bytes, a u64), for the misses'
/// pool-page offsets and `VICTORY_VK_HEAP_FEED_COVER=pool`; 0: not known.
static POOL_GLOBALS: [std::sync::atomic::AtomicUsize; 3] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; 3];

/// The loader's word on where the pool's globals are (absolute addresses).
pub fn set_pool_globals(pool_base_ptr: usize, page_size_ptr: usize, total_ptr: usize) {
    POOL_GLOBALS[0].store(pool_base_ptr, Relaxed);
    POOL_GLOBALS[1].store(page_size_ptr, Relaxed);
    POOL_GLOBALS[2].store(total_ptr, Relaxed);
}

/// The pool's base and page size now (`(0, 0)` if not known).
fn pool_now() -> (u64, u64) {
    let p = pool_full();
    (p.0, p.1)
}

/// The pool's base, page size and total bytes now (zeros if not known, or
/// before the title made the pool).
fn pool_full() -> (u64, u64, u64) {
    let [b, s, t] = [0, 1, 2].map(|i| POOL_GLOBALS[i].load(Relaxed));
    if b == 0 || s == 0 || t == 0 {
        return (0, 0, 0);
    }
    // SAFETY: three globals of the title's image, mapped for the process.
    unsafe {
        (
            (b as *const u64).read_volatile(),
            u64::from((s as *const u32).read_volatile()),
            (t as *const u64).read_volatile(),
        )
    }
}

// ---- VICTORY_VK_HEAP_FEED_COVER=ring --------------------------------------

/// Whether the ring hooks are wanted: a feed switch on and
/// `VICTORY_VK_HEAP_FEED_COVER=ring`.
pub fn ring_wanted() -> bool {
    hf::hooks_wanted() && hf::cover_ring_from_env()
}

/// The frame-ring allocator's hook went in.
static KIND_HOOKED: AtomicBool = AtomicBool::new(false);

/// The loader's word on the frame-ring allocator's hook (as [`said`]).
pub fn said_ring(what: &str, done: &str) {
    said(what, done);
    if done.ends_with("Done") {
        KIND_HOOKED.store(true, Relaxed);
    }
}

/// Whether all of the title's write-back sites are hooked (`crate::
/// writeback`, `VICTORY_CLWB_HOOK`, on by default).
fn write_backs_hooked() -> bool {
    #[cfg(windows)]
    return crate::writeback::all_hooked();
    #[cfg(not(windows))]
    return false;
}

/// The ring's span `[lo, hi)` for [`wrote_back`]; set (and the feed of
/// write-backs turned on) when the ring's hub takes the feed with the ring
/// cover.
static RING_SPAN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static WRITE_BACKS_FEED: AtomicBool = AtomicBool::new(false);

/// The cache line the title's write-backs work in.
const LINE: u64 = 64;

/// The title wrote back `[start, start + len)` (`crate::writeback::note`,
/// on the title's thread): with the ring cover, the lines of it inside the
/// ring are announced (one `lock xadd`; never blocks).
#[inline]
pub(crate) fn wrote_back(start: usize, len: usize) {
    if !WRITE_BACKS_FEED.load(Relaxed) || len == 0 {
        return;
    }
    let ring = Range {
        start: RING_SPAN[0].load(Relaxed),
        end: RING_SPAN[1].load(Relaxed),
    };
    if let Some(r) = hf::lines_within(start as u64, len as u64, LINE, ring) {
        hf::global().push(r.start, r.end);
    }
}

/// The ring's parts' globals (absolute addresses of u64s: three bases, then
/// three sizes); 0: not known.
static SPLIT_GLOBALS: [AtomicUsize; 6] = [const { AtomicUsize::new(0) }; 6];

/// The loader's word on where the title keeps its ring parts' bases and
/// sizes (absolute addresses; victory-loader `heap_feed_hook::SPLIT_BASES`
/// / `SPLIT_SIZES`).
pub fn set_split_globals(bases: [usize; 3], sizes: [usize; 3]) {
    for (i, a) in bases.into_iter().chain(sizes).enumerate() {
        SPLIT_GLOBALS[i].store(a, Relaxed);
    }
}

/// The ring's parts now (empty ones where not known yet).
fn splits_now() -> Splits {
    let g: [usize; 6] = std::array::from_fn(|i| SPLIT_GLOBALS[i].load(Relaxed));
    let mut s = Splits::default();
    if g.contains(&0) {
        return s;
    }
    for i in 0..3 {
        // SAFETY: globals of the title's image, mapped for the process.
        let (b, n) = unsafe {
            (
                (g[i] as *const u64).read_volatile(),
                (g[3 + i] as *const u64).read_volatile(),
            )
        };
        if b != 0 && n != 0 {
            s.parts[i] = Range {
                start: b,
                end: b.saturating_add(n),
            };
        }
    }
    s
}

/// The frame ring's tables (absolute addresses; victory-loader
/// `heap_feed_hook::KIND_*`, `RING_BLOCKS`, `RING_OBJS`), for naming where a
/// miss lies and for `VICTORY_VK_HEAP_FEED_CARVE`.
pub struct RingTables {
    pub slot_bases: usize,
    pub slots: usize,
    pub slot_size: usize,
    pub kinds: usize,
    pub blocks: Vec<RingBlockAt>,
    /// The byte init sets once it is done (the carve reads nothing before).
    pub ready: usize,
    /// The pool objects' table pointer (u64) and count (u16), and the
    /// objects' fields (offsets: block address, element count, element
    /// size; u64 each).
    pub objs: usize,
    pub obj_count: usize,
    pub obj_fields: [usize; 3],
}

/// One of init's blocks (victory-loader `heap_feed_hook::RingBlock`, at
/// absolute addresses): where its base (u64) and its size (0: not kept; u64
/// or u32) are.
#[derive(Clone, Copy, Debug)]
pub struct RingBlockAt {
    pub base: usize,
    pub size: usize,
    pub size_u64: bool,
    pub name: &'static str,
}

/// The names `VICTORY_VK_HEAP_FEED_CARVE` knows: init's blocks with a size
/// (from the tables) and `objs`.
fn carve_name_known(t: Option<&RingTables>, name: &str) -> bool {
    name == "objs" || t.is_some_and(|t| t.blocks.iter().any(|b| b.name == name && b.size != 0))
}

/// Most pool objects the carve reads (the title makes a handful).
const MAX_OBJS: u64 = 256;

/// The carve-outs now (victory-mem `heap_feed::carve_block` of each named
/// block), or `None` while any of them is not known (init not done, a block
/// not made, an unknown name, no tables): then the feed must not skip
/// anything.
fn carve_now(names: &[String], ring: Range) -> Option<Vec<Range>> {
    let t = RING_TABLES.get()?;
    // SAFETY: a global of the title's image, mapped for the process. Read
    // first: init sets it after all it stores below (x86 keeps stores in
    // order), so the pool objects' table is filled once it reads 1.
    if unsafe { (t.ready as *const u8).read_volatile() } == 0 {
        return None;
    }
    // SAFETY: globals of the title's image (the tables' addresses), mapped
    // for the process, and (`objs`) the title's own objects init made.
    let rd64 = |a: usize| unsafe { (a as *const u64).read_volatile() };
    // SAFETY: as above.
    let rd32 = |a: usize| unsafe { u64::from((a as *const u32).read_volatile()) };
    // SAFETY: as above.
    let rd16 = |a: usize| unsafe { u64::from((a as *const u16).read_volatile()) };
    let mut out = Vec::new();
    for name in names {
        if name == "objs" {
            let table = rd64(t.objs) as usize;
            let n = rd16(t.obj_count);
            if table == 0 || n == 0 || n > MAX_OBJS {
                return None;
            }
            let mut any = false;
            for i in 0..n as usize {
                // The title's table of `n` object pointers, filled by init.
                let obj = rd64(table + 8 * i) as usize;
                if obj == 0 {
                    continue; // the title could not make it (+0xcc874f)
                }
                let [b, c, s] = t.obj_fields.map(|f| rd64(obj + f));
                let size = c.checked_mul(s).filter(|&z| z <= ring.len())?;
                out.push(hf::carve_block(b, size, ring, OS_PAGE)?);
                any = true;
            }
            if !any {
                return None;
            }
            continue;
        }
        let b = t
            .blocks
            .iter()
            .find(|b| b.name == name.as_str() && b.size != 0)?;
        let base = rd64(b.base);
        let size = if b.size_u64 {
            rd64(b.size)
        } else {
            rd32(b.size)
        };
        out.push(hf::carve_block(base, size, ring, OS_PAGE)?);
    }
    hf::coalesce(&mut out, 0);
    Some(out)
}

static RING_TABLES: std::sync::OnceLock<RingTables> = std::sync::OnceLock::new();

/// The loader's word on the frame ring's tables.
pub fn set_ring_tables(t: RingTables) {
    let _ = RING_TABLES.set(t);
}

/// The frame ring's block `va` lies in: `k<kind>s<slot>+off`, or the nearest
/// of init's blocks below it in the same part, `<name>+off`; `-` if none.
fn ring_block(va: u64, splits: &Splits) -> String {
    let Some(t) = RING_TABLES.get() else {
        return "-".into();
    };
    // SAFETY: globals of the title's image (the tables' addresses), mapped
    // for the process; read as the title leaves them (a torn read only
    // names a block wrongly).
    let rd64 = |a: usize| unsafe { (a as *const u64).read_volatile() };
    // SAFETY: as above.
    let rd32 = |a: usize| unsafe { u64::from((a as *const u32).read_volatile()) };
    for k in 0..t.kinds {
        let n = rd32(t.slots + 4 * k).min(3);
        let size = rd32(t.slot_size + 4 * k);
        for i in 0..n as usize {
            let b = rd64(t.slot_bases + 0x18 * k + 8 * i);
            if b != 0 && b <= va && va < b.saturating_add(size) {
                return format!("k{k}s{i}+{:#x}", va - b);
            }
        }
    }
    let part = splits.of(va);
    t.blocks
        .iter()
        .map(|b| (rd64(b.base), b.name))
        .filter(|&(b, _)| b != 0 && b <= va && splits.of(b) == part)
        .max_by_key(|&(b, _)| b)
        .map_or("-".into(), |(b, name)| format!("{name}+{:#x}", va - b))
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Whether every hook site was put in (the feed is trusted for a cover only
/// then).
fn hooked() -> bool {
    HOOKED[0].load(Relaxed) > 0 && HOOKED[1].load(Relaxed) == 0
}

/// The feed's state in the ring's dirty hub (under the hub's lock).
pub(crate) struct FeedState {
    base: u64,
    len: u64,
    hold: Hold,
    cover: Vec<Range>,
    /// `VICTORY_VK_HEAP_FEED_COVER`'s ranges as given, whether it names
    /// `pool`, and the pool's range once the title made it (`cover` is their
    /// union).
    fixed_cover: Vec<Range>,
    cover_pool: bool,
    pool: Option<Range>,
    /// `VICTORY_VK_HEAP_FEED_COVER=ring` (the whole ring is in
    /// `fixed_cover`), the ring's parts as the title left them, and since
    /// the last report: bytes fed and pages the kernel said were written, by
    /// part, and the check's late and unfed misses by part.
    cover_ring: bool,
    /// `VICTORY_VK_HEAP_FEED_CARVE` (with the ring cover): the blocks left to
    /// the kernel, and once all are known their pages (the union of every
    /// reading: never shrinks); `None` before (the feed then skips nothing).
    /// `uncarved` is the cover before the carve (what the check compares).
    carve_names: Vec<String>,
    carve: Option<Vec<Range>>,
    uncarved: Vec<Range>,
    /// Drains since the carve was last read (read every drain until it is
    /// known, then every [`CARVE_REREAD`]).
    carve_age: u64,
    splits: Splits,
    fed_by_part: [u64; 4],
    written_by_part: [u64; 4],
    missed: MissHist,
    /// Pages the kernel says were written outside `cover` (or the learned
    /// region) since the last report, by 1 MiB: what else dirties the ring.
    rest_by_1m: std::collections::HashMap<u64, u64>,
    rest_pages: u64,
    /// The descriptor sync's use of the feed (victory-mem `desc_feed`): the
    /// last drain lost announcements; the cover's written pages at the drain
    /// before; bytes it handed the sync as ranges and what a page walk would
    /// have read, since the last report.
    lost_now: bool,
    desc_before: Vec<Range>,
    desc_fed_bytes: u64,
    desc_rest_bytes: u64,
    desc_page_walk_bytes: u64,
    desc_drains: u64,
    desc_inactive: u64,
    /// The checked region when no cover is given: fed ranges' hull.
    learned: Option<Range>,
    check: Option<HeapCheck>,
    sorter: MissSorter,
    scratch: Vec<Range>,
    held: Vec<Range>,
    /// The ranges announced at the last drain (coalesced).
    fresh: Vec<Range>,
    c: Counters,
    /// Unfed miss bytes by 16 MiB bucket since the last report.
    unfed_by_16m: std::collections::HashMap<u64, u64>,
    /// The check's diagnostics: when each ring page was last fed, the
    /// misses by that age, the most frequent unfed misses, and the old bytes
    /// of the misses printed in full (by start).
    ages: Option<PageAges>,
    late_age: AgeHist,
    unfed_age: AgeHist,
    top_unfed: TopMisses,
    old: std::collections::HashMap<u64, Vec<u8>>,
}

#[derive(Default, Clone, Copy)]
struct Counters {
    drains: u64,
    lost: u64,
    fed: u64,
    fed_bytes: u64,
    outside: u64,
    fed_pages: u64,
    skipped_bytes: u64,
    asked_bytes: u64,
    compared: u64,
    changed: u64,
    seeded: u64,
    raced: u64,
    late: u64,
    unfed: u64,
    raced_bytes: u64,
    late_bytes: u64,
    unfed_bytes: u64,
    /// The check's changed runs inside the carve-outs (the kernel's).
    carved_runs: u64,
    carved_bytes: u64,
    /// Kernel calls (`GetWriteWatch`) the plans made.
    asks: u64,
    check_ns: u64,
}

/// Drains between readings of a known carve (the title made its blocks at
/// init; a later move only widens the carve).
const CARVE_REREAD: u64 = 1024;

/// What the hub does at one drain: which parts of `[f, t)` to ask the
/// kernel about.
pub(crate) struct Plan {
    /// The drain's span.
    pub within: Range,
    pub ask: Vec<Range>,
    /// Whether the kernel's answer must be kept per page for the check.
    pub keep_os_pages: bool,
}

impl FeedState {
    /// The feed for the ring `[base, base + len)`, if a switch is on.
    pub(crate) fn new(base: u64, len: u64) -> Option<FeedState> {
        if !hf::hooks_wanted() {
            return None;
        }
        let ring = Range {
            start: base,
            end: base + len,
        };
        let mut cover: Vec<Range> = hf::cover_from_env()
            .into_iter()
            .filter_map(|c| c.intersect(&ring))
            .collect();
        let cover_ring = hf::cover_ring_from_env();
        if cover_ring {
            cover = vec![ring];
            RING_SPAN[0].store(ring.start, Relaxed);
            RING_SPAN[1].store(ring.end, Relaxed);
            WRITE_BACKS_FEED.store(true, Relaxed);
        }
        let check = hf::check_on().then(|| HeapCheck::new(base, len, OS_PAGE));
        // Also for the descriptor check: its misses say how long ago the
        // feed named their page (run 1632's `page_fed_drains_ago=-1` was
        // the missing table, not a page never fed).
        let ages = (hf::check_on() || victory_mem::desc_feed::desc_check_on())
            .then(|| PageAges::new(base, len, OS_PAGE));
        let carve_names = if cover_ring {
            hf::carve_from_env()
        } else {
            Vec::new()
        };
        tracing::info!(
            ring = format_args!("{base:#x}+{len:#x}"),
            feed = hf::feed_on(),
            check = hf::check_on(),
            hold = hf::hold_drains(),
            cover = %show(&cover),
            cover_pool = hf::cover_pool_from_env(),
            cover_ring,
            carve = %carve_names.join(","),
            "heap feed: ring dirty hub takes the feed"
        );
        Some(FeedState {
            base,
            len,
            hold: Hold::new(hf::hold_drains()),
            fixed_cover: cover.clone(),
            uncarved: cover.clone(),
            cover,
            cover_pool: hf::cover_pool_from_env(),
            pool: None,
            cover_ring,
            carve_names,
            carve: None,
            carve_age: 0,
            splits: Splits::default(),
            fed_by_part: [0; 4],
            written_by_part: [0; 4],
            missed: MissHist::default(),
            rest_by_1m: std::collections::HashMap::new(),
            rest_pages: 0,
            lost_now: false,
            desc_before: Vec::new(),
            desc_fed_bytes: 0,
            desc_rest_bytes: 0,
            desc_page_walk_bytes: 0,
            desc_drains: 0,
            desc_inactive: 0,
            learned: None,
            check,
            sorter: MissSorter::new(256),
            scratch: Vec::new(),
            held: Vec::new(),
            fresh: Vec::new(),
            c: Counters::default(),
            unfed_by_16m: std::collections::HashMap::new(),
            ages,
            late_age: AgeHist::default(),
            unfed_age: AgeHist::default(),
            top_unfed: TopMisses::new(4096),
            old: std::collections::HashMap::new(),
        })
    }

    /// Whether the check wants the whole ring at every drain.
    pub(crate) fn wants_full(&self) -> bool {
        self.check.is_some()
    }

    /// Whether the feed can be trusted for its cover: every hook in, and with
    /// the ring cover also the frame-ring allocator's and all of the title's
    /// write-back sites (the 0x2004 split's other writers report through
    /// them).
    fn trusted(&self) -> bool {
        hooked() && (!self.cover_ring || (KIND_HOOKED.load(Relaxed) && write_backs_hooked()))
    }

    /// Whether the carve is known (or none is wanted): before, the cover
    /// still holds the blocks no hook feeds, so nothing may be skipped.
    fn carve_ready(&self) -> bool {
        self.carve_names.is_empty() || self.carve.is_some()
    }

    /// Step 1 of a drain over `[f, t)`: which parts to ask the kernel about.
    pub(crate) fn plan(&mut self, f: u64, t: u64) -> Plan {
        self.follow_pool();
        self.follow_carve();
        if self.cover_ring || self.check.is_some() {
            self.splits = splits_now();
        }
        let within = Range { start: f, end: t };
        // The descriptor verifier needs the kernel's word on the cover too.
        let skip = hf::feed_on()
            && self.check.is_none()
            && !victory_mem::desc_feed::desc_check_on()
            && self.trusted()
            && self.carve_ready()
            && !self.cover.is_empty();
        let ask = if skip {
            // The held ranges' pages are asked about all the same: a late
            // write into a held allocation is the kernel's to report, so no
            // held page is marked again drain after drain (run 1631, hold 32:
            // 16.9M fed pages / 10 s, sync 9 -> 17-20 ms/f).
            let mut watched: Vec<Range> =
                victory_mem::desc_feed::intersect(&self.held, &self.cover)
                    .into_iter()
                    .map(|r| Range {
                        start: r.start / OS_PAGE * OS_PAGE,
                        end: r.end.next_multiple_of(OS_PAGE),
                    })
                    .collect();
            hf::coalesce(&mut watched, GRANULE);
            let skippable = hf::subtract(&self.cover, &watched);
            hf::uncovered(within, &skippable, MIN_SKIP, OS_PAGE)
        } else {
            vec![within]
        };
        Plan {
            within,
            ask,
            // Kept always: the pages outside the cover are counted
            // (`note_rest`), the check compares them all.
            keep_os_pages: true,
        }
    }

    /// `VICTORY_VK_HEAP_FEED_COVER=pool`: the cover follows the title's pool
    /// (its globals, read at every drain: two loads). Nothing is covered
    /// before the title made the pool.
    fn follow_pool(&mut self) {
        if !self.cover_pool {
            return;
        }
        let (base, _, total) = pool_full();
        let ring = Range {
            start: self.base,
            end: self.base + self.len,
        };
        let now = hf::pool_cover(base, total, ring, OS_PAGE);
        if now == self.pool {
            return;
        }
        if base != 0 && now.is_none() {
            tracing::warn!(
                pool = format_args!("{base:#x}+{total:#x}"),
                ring = %show(&[ring]),
                "heap feed: the title's pool is not in the ring; COVER=pool covers nothing"
            );
        } else {
            tracing::info!(
                pool = %now.map_or("none".into(), |p| show(&[p])),
                was = %self.pool.map_or("none".into(), |p| show(&[p])),
                "heap feed: cover follows the title's GPU page pool (VICTORY_VK_HEAP_FEED_COVER=pool)"
            );
        }
        self.pool = now;
        self.rebuild_cover();
    }

    /// The cover from its parts: the given ranges (or the ring), the pool,
    /// minus the carve once known.
    fn rebuild_cover(&mut self) {
        self.uncarved = self.fixed_cover.clone();
        self.uncarved.extend(self.pool);
        hf::coalesce(&mut self.uncarved, 0);
        self.cover = match &self.carve {
            Some(c) => hf::carve_cover(&self.uncarved, c).0,
            None => self.uncarved.clone(),
        };
    }

    /// The ring cover's carve (`VICTORY_VK_HEAP_FEED_CARVE`): read from the
    /// title's init globals at every drain until all named blocks are known,
    /// then now and then (init's globals only: the pool objects, read from
    /// the title's heap, are not followed after); a block seen elsewhere
    /// later widens the carve.
    fn follow_carve(&mut self) {
        if self.carve_names.is_empty() {
            return;
        }
        let known = self.carve.is_some();
        if known {
            self.carve_age += 1;
            if self.carve_age < CARVE_REREAD {
                return;
            }
        }
        self.carve_age = 0;
        let ring = Range {
            start: self.base,
            end: self.base + self.len,
        };
        let names: Vec<String> = self
            .carve_names
            .iter()
            .filter(|n| !known || n.as_str() != "objs")
            .cloned()
            .collect();
        let Some(now) = carve_now(&names, ring) else {
            static WARNED: AtomicBool = AtomicBool::new(false);
            let t = RING_TABLES.get();
            let unknown: Vec<&str> = self
                .carve_names
                .iter()
                .map(String::as_str)
                .filter(|n| !carve_name_known(t, n))
                .collect();
            if t.is_some() && !unknown.is_empty() && !WARNED.swap(true, Relaxed) {
                tracing::warn!(
                    unknown = %unknown.join(","),
                    known = "x2f8,x370,x380,x390,objs",
                    "heap feed: VICTORY_VK_HEAP_FEED_CARVE names a block it cannot read; the feed skips nothing"
                );
            }
            return;
        };
        let mut merged = self.carve.clone().unwrap_or_default();
        merged.extend(now);
        hf::coalesce(&mut merged, 0);
        if self.carve.as_ref() == Some(&merged) {
            return;
        }
        let was = self.carve.as_deref().map_or("none".into(), show);
        self.carve = Some(merged);
        self.rebuild_cover();
        let carved = hf::carve_cover(&self.uncarved, self.carve.as_deref().unwrap_or(&[])).1;
        let blocks = self.carve.as_deref().unwrap_or(&[]);
        tracing::info!(
            names = %self.carve_names.join(","),
            carve = %show(blocks),
            was = %was,
            blocks = %blocks
                .iter()
                .map(|r| ring_block(r.start, &splits_now()))
                .collect::<Vec<_>>()
                .join(","),
            carved_out_mb = %format!("{:.1}", carved as f64 / (1 << 20) as f64),
            cover = %show(&self.cover),
            "heap feed: ring cover carved (VICTORY_VK_HEAP_FEED_CARVE): the kernel is asked about these blocks"
        );
    }

    /// Whether the last drain lost announcements (the ring lapped).
    pub(crate) fn last_lost(&self) -> bool {
        self.lost_now
    }

    /// The cover now (pool and given ranges).
    pub(crate) fn cover(&self) -> &[Range] {
        &self.cover
    }

    /// The descriptor sync's split of the cover at this drain (victory-mem
    /// `desc_feed::split`), after [`take`](FeedState::take): `os` the pages
    /// the kernel said were written. `None` (the pages are walked whole) with
    /// the switches off, the hooks not all in, no cover yet, or a drain that
    /// lost announcements. Also sorts the verifier's changed records of the
    /// last rest into races and misses.
    pub(crate) fn desc_split(
        &mut self,
        plan: &Plan,
        os: &[usize],
        lost: bool,
    ) -> Option<victory_mem::desc_feed::Split> {
        use victory_mem::desc_feed as df;
        if !df::desc_wanted() {
            return None;
        }
        self.sort_desc_rest();
        if lost || !self.trusted() || !self.carve_ready() || self.cover.is_empty() {
            // The pages are walked whole; the next drain starts afresh.
            self.desc_before.clear();
            self.desc_inactive += 1;
            return None;
        }
        let now = df::page_ranges(os, self.base, OS_PAGE);
        let mut asks = plan.ask.clone();
        asks.sort_unstable_by_key(|r| r.start);
        hf::coalesce(&mut asks, 0);
        let split = df::split(
            &self.fresh,
            &self.held,
            &self.cover,
            plan.within,
            &asks,
            &now,
            &self.desc_before,
            df::desc_check_on(),
        );
        self.desc_before = split.before.clone();
        self.desc_drains += 1;
        self.desc_fed_bytes += split.fed.iter().map(Range::len).sum::<u64>();
        self.desc_rest_bytes += split.rest.iter().map(Range::len).sum::<u64>();
        self.desc_page_walk_bytes += split.page_walk;
        Some(split)
    }

    /// The verifier: records that changed in the rest since the last drain
    /// are races if a range held now covers them, misses otherwise.
    fn sort_desc_rest(&mut self) {
        let changed =
            std::mem::take(&mut *DESC_REST_CHANGED.lock().unwrap_or_else(|e| e.into_inner()));
        if changed.is_empty() {
            return;
        }
        let (raced, missed) = victory_mem::desc_feed::sort_rest_changes(&changed, &self.held);
        DESC_SLOTS[4].fetch_add(raced.len() as u64, Relaxed);
        DESC_SLOTS[5].fetch_add(missed.len() as u64, Relaxed);
        static SHOWN: AtomicU64 = AtomicU64::new(0);
        let (pool, page_size) = pool_now();
        for a in missed {
            if SHOWN.fetch_add(1, Relaxed) < SHOW_MISSES {
                let age = self.ages.as_ref().and_then(|g| g.age(a));
                tracing::warn!(
                    va = format_args!("{a:#x}"),
                    off4k = format_args!("{:#05x}", a & 0xfff),
                    pool_off = format_args!(
                        "{:#x}",
                        hf::pool_offset(a, pool, page_size).unwrap_or(u64::MAX)
                    ),
                    page_fed_drains_ago = age.map_or(-1, |x| x as i64),
                    "desc feed check: MISSED descriptor record (changed, no held fed range covers it; VICTORY_VK_DESC_FEED_CHECK)"
                );
            }
        }
    }

    /// The pages (indices) the kernel said were written at this drain: the
    /// ones outside the checked or covered region are counted by 1 MiB for
    /// the 10 s line (`rest_*`: what else of the ring is written).
    pub(crate) fn note_rest(&mut self, os_pages: &[usize]) {
        let region: Vec<Range> = if self.cover.is_empty() {
            self.learned.into_iter().collect()
        } else {
            self.cover.clone()
        };
        for &p in os_pages {
            let va = self.base + p as u64 * OS_PAGE;
            self.written_by_part[self.splits.of(va)] += OS_PAGE;
            if region.iter().any(|r| r.start <= va && va < r.end) {
                continue;
            }
            self.rest_pages += 1;
            *self.rest_by_1m.entry(va >> 20).or_insert(0) += 1;
        }
    }

    /// Step 2, after the kernel was asked: takes the ring's announcements,
    /// marks the held ones written in `bits` (both of the hub's bitmaps;
    /// `pages` pages of `OS_PAGE` from the ring's base). A lost drain while
    /// parts were skipped is answered by `ask_again`: the caller asks the
    /// kernel about those parts after all.
    pub(crate) fn take(
        &mut self,
        plan: &Plan,
        within: (u64, u64),
        pages: usize,
        desc: &mut [u64],
        vram: &mut [u64],
        mut ask_again: impl FnMut(Range),
    ) {
        self.c.drains += 1;
        self.scratch.clear();
        let rep = hf::global().drain(&mut self.scratch, 256);
        self.lost_now = rep.lost;
        if rep.lost {
            self.c.lost += 1;
        }
        let ring = Range {
            start: self.base,
            end: self.base + self.len,
        };
        let mut fresh = Vec::with_capacity(self.scratch.len());
        for r in self.scratch.drain(..) {
            self.c.fed += 1;
            match r.intersect(&ring) {
                Some(i) => {
                    self.c.fed_bytes += i.len();
                    for (a, b) in self.fed_by_part.iter_mut().zip(self.splits.bytes(i)) {
                        *a += b;
                    }
                    fresh.push(i);
                }
                None => self.c.outside += 1,
            }
        }
        if self.check.is_some() && self.cover.is_empty() {
            for r in &fresh {
                let g = Range {
                    start: r.start / GRANULE * GRANULE,
                    end: r.end.next_multiple_of(GRANULE).min(ring.end),
                };
                self.learned = Some(match self.learned {
                    Some(l) => Range {
                        start: l.start.min(g.start),
                        end: l.end.max(g.end),
                    },
                    None => g,
                });
            }
        }
        if let Some(a) = self.ages.as_mut() {
            a.step(&fresh);
        }
        // Only the newly announced ranges are marked: a held one written
        // again later is on a page the kernel reports (`plan` asks about
        // the held pages even where the feed skips the rest).
        hf::coalesce(&mut fresh, 0);
        self.fresh = fresh.clone();
        self.held = self.hold.step(fresh);
        let n = hf::mark_pages(&self.fresh, self.base, OS_PAGE, pages, desc);
        hf::mark_pages(&self.fresh, self.base, OS_PAGE, pages, vram);
        self.c.fed_pages += n;
        let within = Range {
            start: within.0,
            end: within.1,
        };
        let asked: u64 = plan.ask.iter().map(Range::len).sum();
        self.c.asked_bytes += asked;
        self.c.asks += plan.ask.len() as u64;
        let skipped = hf::subtract(&[within], &plan.ask);
        if rep.lost {
            // Not every announcement was seen: ask about the skipped parts.
            for s in skipped {
                ask_again(s);
            }
        } else {
            self.c.skipped_bytes += skipped.iter().map(Range::len).sum::<u64>();
        }
    }

    /// Step 3 (the check): `os_pages` the ring pages (indices) the kernel
    /// said were written at this drain.
    ///
    /// # Safety
    /// `[base, base + len)` is readable memory (the ring's own allocation).
    pub(crate) unsafe fn check(&mut self, os_pages: &[usize]) {
        let Some(chk) = self.check.as_mut() else {
            return;
        };
        let t0 = std::time::Instant::now();
        // The carve-outs are compared too (their misses are counted apart).
        let region: Vec<Range> = if self.uncarved.is_empty() {
            self.learned.into_iter().collect()
        } else {
            self.uncarved.clone()
        };
        let mut cands: Vec<Range> = os_pages
            .iter()
            .map(|&p| {
                let s = self.base + p as u64 * OS_PAGE;
                Range {
                    start: s,
                    end: s + OS_PAGE,
                }
            })
            .collect();
        cands.extend_from_slice(&self.held);
        hf::coalesce(&mut cands, 0);
        // SAFETY: the caller's promise; the title may be writing it (a torn
        // byte is compared again at the next drain, its page dirty again).
        let live = unsafe { std::slice::from_raw_parts(self.base as *const u8, self.len as usize) };
        static SHOWN: AtomicU64 = AtomicU64::new(0);
        chk.keep_old = SHOW_MISSES.saturating_sub(SHOWN.load(Relaxed)) as usize;
        let rep = chk.check(live, &cands, &region, &self.held);
        // Changed bytes in the carve-outs are the kernel's to report (it is
        // asked about them even with the feed on): not the feed's misses.
        let (missed, carved) = match &self.carve {
            Some(c) => hf::split_carved(rep.missed, c),
            None => (rep.missed, Vec::new()),
        };
        self.c.carved_runs += carved.len() as u64;
        self.c.carved_bytes += carved.iter().map(Range::len).sum::<u64>();
        self.old.extend(
            rep.old
                .iter()
                .filter(|(s, _)| missed.iter().any(|m| m.start == *s))
                .cloned(),
        );
        self.c.compared += rep.compared;
        self.c.changed += rep.changed;
        self.c.seeded += rep.seeded;
        let sorted = self.sorter.step(&self.held, missed);
        let (pool, page_size) = pool_now();
        for (kind, list) in [("late", &sorted.late), ("unfed", &sorted.unfed)] {
            for m in list.iter() {
                let age = self.ages.as_ref().and_then(|a| a.age(m.start));
                if kind == "late" {
                    self.late_age.add(age);
                } else {
                    self.unfed_age.add(age);
                    self.top_unfed.add(*m);
                }
                self.missed.add(&self.splits, *m, OS_PAGE);
                if SHOWN.fetch_add(1, Relaxed) < SHOW_MISSES {
                    let n = (m.len() as usize).min(hf::OLD_BYTES);
                    let at = (m.start - self.base) as usize;
                    let old = self.old.remove(&m.start).map_or("?".into(), |b| hex(&b));
                    tracing::warn!(
                        kind,
                        va = format_args!("{:#x}", m.start),
                        len = m.len(),
                        ring_off = format_args!("{:#x}", m.start - self.base),
                        part = Splits::NAMES[self.splits.of(m.start)],
                        part_off = format_args!(
                            "{:#x}",
                            m.start - self.splits.start_of(m.start)
                        ),
                        block = %ring_block(m.start, &self.splits),
                        off4k = format_args!("{:#05x}", m.start & 0xfff),
                        pool_off = format_args!(
                            "{:#x}",
                            hf::pool_offset(m.start, pool, page_size).unwrap_or(u64::MAX)
                        ),
                        page_size = format_args!("{page_size:#x}"),
                        page_fed_drains_ago = age.map_or(-1, |a| a as i64),
                        old = %old,
                        now = %hex(&live[at..at + n]),
                        "heap check: MISSED write (changed bytes no fed range covers)"
                    );
                }
            }
        }
        if SHOWN.load(Relaxed) >= SHOW_MISSES {
            self.old.clear();
        }
        let sum = |v: &Vec<Range>| v.iter().map(Range::len).sum::<u64>();
        self.c.raced += sorted.raced.len() as u64;
        self.c.late += sorted.late.len() as u64;
        self.c.unfed += sorted.unfed.len() as u64;
        self.c.raced_bytes += sum(&sorted.raced);
        self.c.late_bytes += sum(&sorted.late);
        self.c.unfed_bytes += sum(&sorted.unfed);
        for r in &sorted.unfed {
            *self.unfed_by_16m.entry(r.start >> 24).or_insert(0) += r.len();
        }
        self.c.check_ns += t0.elapsed().as_nanos() as u64;
    }

    /// The 10 s line.
    pub(crate) fn report(&mut self) {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        static LAST: AtomicU64 = AtomicU64::new(0);
        let now = START
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_millis() as u64
            + 1;
        let last = LAST.load(Relaxed);
        if now.saturating_sub(last) < 10_000 {
            return;
        }
        LAST.store(now, Relaxed);
        let c = std::mem::take(&mut self.c);
        let mb = |b: u64| format!("{:.1}", b as f64 / (1 << 20) as f64);
        let region = if self.cover.is_empty() {
            self.learned.map_or("none".into(), |l| show(&[l]))
        } else {
            show(&self.cover)
        };
        let unfed_top = {
            let mut v: Vec<(u64, u64)> = self.unfed_by_16m.drain().collect();
            v.sort_by_key(|b| std::cmp::Reverse(b.1));
            v.iter()
                .take(6)
                .map(|(k, b)| format!("{:#x}:{}KB", k << 24, b >> 10))
                .collect::<Vec<_>>()
                .join(" ")
        };
        let (pool, page_size) = pool_now();
        let top5 = self
            .top_unfed
            .take(5)
            .iter()
            .map(|&((va, len), n)| {
                format!(
                    "{va:#x}+{len}@{:#x}/{:#05x}x{n}",
                    hf::pool_offset(va, pool, page_size).unwrap_or(u64::MAX),
                    va & 0xfff
                )
            })
            .collect::<Vec<_>>()
            .join(" ");
        let rest_top = {
            let mut v: Vec<(u64, u64)> = self.rest_by_1m.drain().collect();
            v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            v.iter()
                .take(8)
                .map(|(mb, pages)| format!("{:#x}:{}MB", mb << 20, (pages * OS_PAGE) >> 20))
                .collect::<Vec<_>>()
                .join(" ")
        };
        let rest_mb = mb(std::mem::take(&mut self.rest_pages) * OS_PAGE);
        let late_age = std::mem::take(&mut self.late_age).show();
        let unfed_age = std::mem::take(&mut self.unfed_age).show();
        let by_part = |v: [u64; 4]| {
            Splits::NAMES
                .iter()
                .zip(v)
                .map(|(n, b)| format!("{n}:{}", mb(b)))
                .collect::<Vec<_>>()
                .join(" ")
        };
        let fed_by_part = by_part(std::mem::take(&mut self.fed_by_part));
        let written_by_part = by_part(std::mem::take(&mut self.written_by_part));
        let parts = Splits::NAMES
            .iter()
            .zip(self.splits.parts)
            .map(|(n, p)| format!("{n}:{:#x}+{:#x}", p.start, p.len()))
            .collect::<Vec<_>>()
            .join(" ");
        let missed = self.missed.take(4);
        let missed_by_part = Splits::NAMES
            .iter()
            .zip(&missed)
            .map(|(n, m)| format!("{n}:{}/{}/{}KB", m.runs, m.pages, m.bytes >> 10))
            .collect::<Vec<_>>()
            .join(" ");
        let missed_top = missed
            .iter()
            .flat_map(|m| m.top.iter())
            .map(|&(g, b)| {
                let part = self.splits.of(g);
                format!(
                    "{}+{:#x}[{}]:{}B",
                    Splits::NAMES[part],
                    g - self.splits.start_of(g),
                    ring_block(g, &self.splits),
                    b
                )
            })
            .collect::<Vec<_>>()
            .join(" ");
        let carve = self.carve.as_deref().unwrap_or(&[]);
        let carved_out_mb = mb(hf::carve_cover(&self.uncarved, carve).1);
        if self.cover_ring || self.check.is_some() {
            tracing::info!(
                cover_ring = self.cover_ring,
                trusted = self.trusted(),
                carve = %self.carve_names.join(","),
                carve_ready = self.carve_ready(),
                carved_out_mb = %carved_out_mb,
                carve_ranges = %show(carve),
                carved_missed = %format!("{}/{}KB", c.carved_runs, c.carved_bytes >> 10),
                kind_hooked = KIND_HOOKED.load(Relaxed),
                write_backs_hooked = write_backs_hooked(),
                write_backs_fed = WRITE_BACKS_FEED.load(Relaxed),
                parts = %parts,
                fed_mb_by_part = %fed_by_part,
                written_mb_by_part = %written_by_part,
                missed_by_part = %missed_by_part,
                missed_top = %missed_top,
                "heap feed by ring part (10 s; missed = late + unfed as runs/pages/KB outside the carve, carved_missed = the same inside it (the kernel's), top 64 KiB granules as part+offset[block]:bytes)"
            );
        }
        tracing::info!(
            hooked = hooked(),
            drains = c.drains,
            lost = c.lost,
            fed = c.fed,
            fed_mb = %mb(c.fed_bytes),
            outside_ring = c.outside,
            fed_pages = c.fed_pages,
            asked_mb = %mb(c.asked_bytes),
            ask_calls = c.asks,
            skipped_mb = %mb(c.skipped_bytes),
            region = %region,
            compared_mb = %mb(c.compared),
            changed_mb = %mb(c.changed),
            seeded_mb = %mb(c.seeded),
            raced = c.raced,
            late = c.late,
            late_kb = c.late_bytes >> 10,
            unfed = c.unfed,
            unfed_kb = c.unfed_bytes >> 10,
            unfed_top = %unfed_top,
            unfed_top5 = %top5,
            rest_written_mb = %rest_mb,
            rest_top = %rest_top,
            desc_feed = victory_mem::desc_feed::desc_feed_on(),
            desc_check = victory_mem::desc_feed::desc_check_on(),
            desc_drains = std::mem::take(&mut self.desc_drains),
            desc_inactive = std::mem::take(&mut self.desc_inactive),
            desc_fed_kb = std::mem::take(&mut self.desc_fed_bytes) >> 10,
            desc_page_walk_kb = std::mem::take(&mut self.desc_page_walk_bytes) >> 10,
            desc_rest_kb = std::mem::take(&mut self.desc_rest_bytes) >> 10,
            slots_fed = DESC_SLOTS[0].swap(0, Relaxed),
            slots_fed_changed = DESC_SLOTS[1].swap(0, Relaxed),
            slots_rest = DESC_SLOTS[2].swap(0, Relaxed),
            slots_rest_changed = DESC_SLOTS[3].swap(0, Relaxed),
            rest_raced_slots = DESC_SLOTS[4].swap(0, Relaxed),
            missed_slots = DESC_SLOTS[5].swap(0, Relaxed),
            late_by_fed_age = %late_age,
            unfed_by_fed_age = %unfed_age,
            pool = format_args!("{pool:#x}"),
            pool_page = format_args!("{page_size:#x}"),
            check_ms = c.check_ns / 1_000_000,
            "heap feed (10 s; with VICTORY_VK_HEAP_CHECK, late and unfed must be 0 before the feed is trusted)"
        );
    }
}

fn show(v: &[Range]) -> String {
    if v.is_empty() {
        return "none".into();
    }
    v.iter()
        .map(|r| format!("{:#x}-{:#x}", r.start, r.end))
        .collect::<Vec<_>>()
        .join(",")
}
