//! The graphics-heap feed: dirty ranges announced by hooks in the title's
//! code (`VICTORY_VK_HEAP_FEED`, `VICTORY_VK_HEAP_CHECK`; both off by
//! default), as a source of "written" next to the OS's write watch.
//!
//! **Why.** Under Vulkan the title's 0x8404 graphics heap (~174 MB, the
//! ring) is plain write-watched memory. Every submission asks the kernel
//! which 4 KiB pages were written (`GetWriteWatch` over the whole ring,
//! ~3.3 ms a frame in runs 1589/1597, linear in the length asked) and DMAs
//! them to the card's copy. A large share of the title's stores into that
//! heap goes through one per-context bump allocator (write-sites/REPORT.md:
//! descriptor tables, constant-buffer uploads, list nodes). A hook on the
//! allocator sees each allocation `[start, end)` before the title writes
//! it, so for the part of the heap the allocator owns the kernel need not
//! be asked at all.
//!
//! **Pieces (all pure, no OS calls; the backend glues them):**
//! - [`FeedRing`]: a fixed-size multi-producer ring of `(start, end)`
//!   slots. Producers are the title's threads, through a machine-code stub
//!   (victory-loader's `heap_feed_hook`) or [`FeedRing::push`]. One
//!   `lock xadd` per announcement; never blocks, never allocates. The
//!   consumer ([`FeedRing::drain`]) says when it could not see every
//!   announcement (the ring lapped, or a slot was still being written):
//!   then the caller must fall back to the write watch for everything.
//! - [`coalesce`], [`subtract`], [`uncovered`], [`mark_pages`]: range
//!   arithmetic for turning announcements into dirty pages and the parts of
//!   the heap still to ask the kernel about.
//! - [`Hold`]: announcements are kept for a few drains. An allocation is
//!   announced before it is filled, and a context may fill it after the
//!   drain that saw the announcement; holding the range re-reports it.
//! - [`HeapCheck`]: the verifier. It keeps a shadow of the checked part of
//!   the heap, compares it with the title's bytes at every drain on the
//!   pages the kernel or the feed says were written, and reports every byte
//!   run that changed outside the fed (held) ranges: a write the feed
//!   missed, `(va, len)`. With it on, the kernel is still asked about the
//!   whole heap, so a miss costs nothing but the report.
//!
//! - [`Splits`], [`MissHist`]: the ring's three parts (the 0x8404 pool,
//!   the 0x2404 and 0x2004 splits) and the check's misses counted by part,
//!   for `VICTORY_VK_HEAP_FEED_COVER=ring` ([`cover_ring_from_env`]).
//! - [`carve_from_env`], [`carve_block`], [`carve_cover`],
//!   [`split_carved`]: the blocks of the ring no hook feeds, carved out of
//!   the ring cover and left to the kernel (`VICTORY_VK_HEAP_FEED_CARVE`).
//!
//! The ring uses `std` atomics, not the crate's loom shim (`crate::sync`):
//! its layout is shared with machine code (`#[repr(C)]`), which loom's
//! types cannot have.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::Range;

/// Whether the feed is on (`VICTORY_VK_HEAP_FEED=1`): announced ranges are
/// marked written, and the covered regions are not asked of the kernel.
pub fn feed_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_flag("VICTORY_VK_HEAP_FEED"))
}

/// Whether the verifier is on (`VICTORY_VK_HEAP_CHECK=1`).
pub fn check_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_flag("VICTORY_VK_HEAP_CHECK"))
}

/// Whether the hooks are wanted at all (either switch, or the descriptor
/// sync's use of the feed, `desc_feed`).
pub fn hooks_wanted() -> bool {
    feed_on() || check_on() || crate::desc_feed::desc_wanted()
}

fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| {
        let v = v.trim();
        !v.is_empty() && v != "0"
    })
}

/// Drains an announcement is kept for (`VICTORY_VK_HEAP_FEED_HOLD`, default
/// 16, 1..=256; run 1626 saw late writes up to 16 drains after the feed named
/// their page, none past): it is reported at the drain that takes it and the next
/// `hold - 1`. Only the drain that takes a range marks its pages; the held
/// ones are asked of the kernel, so a longer hold costs little.
///
/// The hold counts drains, not time: a run that drains more often (1632:
/// ~8.7k drains / 10 s against 1626's ~5.2k) covers a shorter time with the
/// same hold.
pub fn hold_drains() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_VK_HEAP_FEED_HOLD")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|n| (1..=256).contains(n))
            .unwrap_or(16)
    })
}

/// Whether the fresh-page hooks announce each fresh page whole
/// (`VICTORY_VK_HEAP_FEED_PAGE=whole`) rather than only the 0x18-byte
/// header the pool writes at its top (`header`, the default: the rest of
/// the page the bumps announce as they hand it out).
pub fn page_whole() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_HEAP_FEED_PAGE")
            .is_ok_and(|v| v.trim().eq_ignore_ascii_case("whole"))
    })
}

/// `VICTORY_VK_HEAP_FEED_COVER`: the regions of the heap the feed is
/// trusted for, as `start-end` pairs of hex addresses separated by commas
/// (`0x3c290000-0x3e290000,...`), and/or `pool`: the title's GPU page pool,
/// wherever it was put ([`pool_cover`], read from the title's globals once
/// it made the pool). Unset or unparsable: none (the feed only adds to the
/// write watch, and the check learns a region from the fed ranges).
pub fn cover_from_env() -> Vec<Range> {
    std::env::var("VICTORY_VK_HEAP_FEED_COVER")
        .ok()
        .map(|s| parse_cover(&s))
        .unwrap_or_default()
}

/// Whether `VICTORY_VK_HEAP_FEED_COVER` names `pool` (or, unset, the
/// descriptor sync's use of the feed wants it: `pool` is its default).
pub fn cover_pool_from_env() -> bool {
    match std::env::var("VICTORY_VK_HEAP_FEED_COVER") {
        Ok(s) => cover_wants_pool(&s),
        Err(_) => crate::desc_feed::desc_wanted(),
    }
}

/// Whether a cover spec names `pool` (one of its comma-separated parts).
pub fn cover_wants_pool(spec: &str) -> bool {
    spec.split(',')
        .any(|p| p.trim().eq_ignore_ascii_case("pool"))
}

/// Whether `VICTORY_VK_HEAP_FEED_COVER` names `ring`: the whole graphics
/// ring (the pool and the title's 0x2404 and 0x2004 splits after it), fed
/// by the ring hooks as well (victory-loader `heap_feed_hook::KIND_EXIT`,
/// victory-gpu `writeback`'s write-backs).
pub fn cover_ring_from_env() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_HEAP_FEED_COVER").is_ok_and(|s| cover_wants_ring(&s))
    })
}

/// Whether a cover spec names `ring` (one of its comma-separated parts).
pub fn cover_wants_ring(spec: &str) -> bool {
    spec.split(',')
        .any(|p| p.trim().eq_ignore_ascii_case("ring"))
}

/// The pool's cover: `[base, base + total)` (the title's pool base and its
/// pages' total bytes), clipped to the ring and shrunk to whole `page`s.
/// `None` before the title made the pool (zeros) or if it lies outside.
pub fn pool_cover(base: u64, total: u64, ring: Range, page: u64) -> Option<Range> {
    if base == 0 || total == 0 {
        return None;
    }
    let r = Range {
        start: base,
        end: base.checked_add(total)?,
    }
    .intersect(&ring)?;
    let r = Range {
        start: r.start.next_multiple_of(page),
        end: r.end / page * page,
    };
    (r.start < r.end).then_some(r)
}

/// Parses `start-end[,start-end...]` (hex, `0x` optional). A part that does
/// not parse is left out.
pub fn parse_cover(spec: &str) -> Vec<Range> {
    let hex = |s: &str| {
        let s = s.trim();
        let s = s
            .strip_prefix("0x")
            .or_else(|| s.strip_prefix("0X"))
            .unwrap_or(s);
        u64::from_str_radix(s, 16).ok()
    };
    let mut out: Vec<Range> = spec
        .split(',')
        .filter_map(|part| {
            let (a, b) = part.split_once('-')?;
            let (a, b) = (hex(a)?, hex(b)?);
            (a < b).then_some(Range { start: a, end: b })
        })
        .collect();
    coalesce(&mut out, 0);
    out
}

// ---- the ring ------------------------------------------------------------

/// One announcement. `seq` is the producer's ticket plus one, stored last:
/// the consumer trusts `start`/`end` only while `seq` is the ticket it
/// expects (x86 keeps stores in order, so a producer's `seq` is seen after
/// its `start` and `end`).
#[repr(C)]
pub struct FeedSlot {
    pub start: AtomicU64,
    pub end: AtomicU64,
    pub seq: AtomicU64,
    _pad: u64,
}

/// Bytes per slot (the stub's `shl 5`).
pub const SLOT_BYTES: usize = 32;
const _: () = assert!(std::mem::size_of::<FeedSlot>() == SLOT_BYTES);

/// What one drain saw.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DrainReport {
    /// Announcements read.
    pub taken: u64,
    /// Some announcements were not seen (the ring lapped, or a slot was
    /// still being written when the drain gave up waiting): the caller must
    /// not trust the feed for this drain.
    pub lost: bool,
}

/// A multi-producer, single-consumer ring of announced ranges.
///
/// Producers: `i = head.fetch_add(1)`; slot `i & mask`: `start`, `end`,
/// then `seq = i + 1`. The consumer reads tickets `tail..head`.
#[repr(C, align(64))]
pub struct FeedRing {
    /// The next ticket (producers' `lock xadd`).
    head: AtomicU64,
    _pad0: [u64; 7],
    /// The next ticket the consumer reads (one consumer at a time: the
    /// caller's lock).
    tail: AtomicU64,
    _pad1: [u64; 7],
    slots: Box<[FeedSlot]>,
    mask: u64,
}

impl FeedRing {
    /// A ring of `capacity` slots (rounded up to a power of two, at least 2).
    pub fn new(capacity: usize) -> FeedRing {
        let cap = capacity.max(2).next_power_of_two();
        let slots = (0..cap)
            .map(|_| FeedSlot {
                start: AtomicU64::new(0),
                end: AtomicU64::new(0),
                seq: AtomicU64::new(0),
                _pad: 0,
            })
            .collect();
        FeedRing {
            head: AtomicU64::new(0),
            _pad0: [0; 7],
            tail: AtomicU64::new(0),
            _pad1: [0; 7],
            slots,
            mask: cap as u64 - 1,
        }
    }

    /// Slots in the ring.
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// The addresses a machine-code producer needs: the head counter, the
    /// first slot, and the index mask. Stable for the ring's life.
    pub fn producer_addrs(&self) -> (usize, usize, u32) {
        (
            &self.head as *const AtomicU64 as usize,
            self.slots.as_ptr() as usize,
            self.mask as u32,
        )
    }

    /// Announces `[start, end)` (an empty range is not announced).
    pub fn push(&self, start: u64, end: u64) {
        if end <= start {
            return;
        }
        let i = self.head.fetch_add(1, Ordering::AcqRel);
        let s = &self.slots[(i & self.mask) as usize];
        s.start.store(start, Ordering::Relaxed);
        s.end.store(end, Ordering::Relaxed);
        s.seq.store(i + 1, Ordering::Release);
    }

    /// Announcements made so far (diagnostics).
    pub fn announced(&self) -> u64 {
        self.head.load(Ordering::Relaxed)
    }

    /// Moves every announcement made so far into `out` (one consumer at a
    /// time). A slot still being written is waited for up to `spins`
    /// rounds; after that, or if the ring lapped, the report says `lost`
    /// and the ring is skipped to its head (what was read is still
    /// returned: it is true, only not complete).
    pub fn drain(&self, out: &mut Vec<Range>, spins: u32) -> DrainReport {
        let head = self.head.load(Ordering::Acquire);
        let mut tail = self.tail.load(Ordering::Relaxed);
        let mut rep = DrainReport::default();
        let cap = self.slots.len() as u64;
        if head.wrapping_sub(tail) > cap {
            rep.lost = true;
            tail = head - cap;
        }
        while tail < head {
            let s = &self.slots[(tail & self.mask) as usize];
            let want = tail + 1;
            let mut tries = 0u32;
            loop {
                let seq = s.seq.load(Ordering::Acquire);
                if seq == want {
                    let start = s.start.load(Ordering::Relaxed);
                    let end = s.end.load(Ordering::Relaxed);
                    // A producer of a later lap may have started over it.
                    if s.seq.load(Ordering::Acquire) == want {
                        if end > start {
                            out.push(Range { start, end });
                        }
                        rep.taken += 1;
                    } else {
                        rep.lost = true;
                    }
                    break;
                }
                if seq > want {
                    // Overwritten by a later lap.
                    rep.lost = true;
                    break;
                }
                tries += 1;
                if tries > spins {
                    rep.lost = true;
                    break;
                }
                std::hint::spin_loop();
            }
            tail += 1;
        }
        self.tail.store(tail, Ordering::Relaxed);
        rep
    }
}

/// The process's ring (2^16 slots, 2 MiB), made on first use. Hooks and
/// the backend meet here.
pub fn global() -> &'static FeedRing {
    static RING: std::sync::OnceLock<FeedRing> = std::sync::OnceLock::new();
    RING.get_or_init(|| FeedRing::new(1 << 16))
}

// ---- range arithmetic ----------------------------------------------------

/// Sorts `ranges` and merges the ones that overlap or lie within `gap`
/// bytes of each other. Empty ranges are dropped.
pub fn coalesce(ranges: &mut Vec<Range>, gap: u64) {
    ranges.retain(|r| !r.is_empty());
    if ranges.len() < 2 {
        return;
    }
    ranges.sort_unstable_by_key(|r| (r.start, r.end));
    let mut w = 0;
    for i in 1..ranges.len() {
        let r = ranges[i];
        if r.start <= ranges[w].end.saturating_add(gap) {
            ranges[w].end = ranges[w].end.max(r.end);
        } else {
            w += 1;
            ranges[w] = r;
        }
    }
    ranges.truncate(w + 1);
}

/// `ranges` (coalesced) minus `minus` (coalesced): the parts of `ranges`
/// no range of `minus` covers.
pub fn subtract(ranges: &[Range], minus: &[Range]) -> Vec<Range> {
    let mut out = Vec::new();
    let mut j = 0;
    for r in ranges {
        let mut cur = r.start;
        while j < minus.len() && minus[j].end <= cur {
            j += 1;
        }
        let mut k = j;
        while cur < r.end {
            match minus.get(k) {
                Some(m) if m.start < r.end => {
                    if m.start > cur {
                        out.push(Range {
                            start: cur,
                            end: m.start,
                        });
                    }
                    cur = cur.max(m.end);
                    k += 1;
                }
                _ => {
                    out.push(Range {
                        start: cur,
                        end: r.end,
                    });
                    cur = r.end;
                }
            }
        }
    }
    out
}

/// Whether `r` lies wholly inside the coalesced `set`.
pub fn covered(set: &[Range], r: Range) -> bool {
    let i = set.partition_point(|s| s.end <= r.start);
    set.get(i)
        .is_some_and(|s| s.start <= r.start && r.end <= s.end)
}

/// The parts of `within` still to ask the kernel about: `within` minus the
/// covered regions, where only covered stretches of at least `min_skip`
/// bytes are left out (asking about a short stretch costs less than
/// splitting the call). The edges of each skipped stretch are rounded
/// inward to `page`, so a page only partly covered is still asked about.
pub fn uncovered(within: Range, cover: &[Range], min_skip: u64, page: u64) -> Vec<Range> {
    let page = page.max(1);
    let skips: Vec<Range> = cover
        .iter()
        .filter_map(|c| within.intersect(c))
        .map(|c| Range {
            start: c.start.next_multiple_of(page),
            end: c.end / page * page,
        })
        .filter(|c| !c.is_empty() && c.len() >= min_skip)
        .collect();
    subtract(&[within], &skips)
}

/// Sets the bit of every `page`-sized page of `[base, base + bits.len() *
/// 64 * page)` that any of `ranges` touches. Returns the pages set (with
/// repeats). Parts outside are ignored.
pub fn mark_pages(ranges: &[Range], base: u64, page: u64, pages: usize, bits: &mut [u64]) -> u64 {
    let end = base + pages as u64 * page;
    let mut n = 0;
    for r in ranges {
        let s = r.start.max(base);
        let e = r.end.min(end);
        if s >= e {
            continue;
        }
        let p0 = ((s - base) / page) as usize;
        let p1 = ((e - base).div_ceil(page) as usize).min(pages);
        for p in p0..p1 {
            bits[p >> 6] |= 1u64 << (p & 63);
        }
        n += (p1 - p0) as u64;
    }
    n
}

// ---- holding -------------------------------------------------------------

/// The fed ranges of the last few drains: what each drain reports is the
/// union of its own and the `hold - 1` before it.
pub struct Hold {
    gens: VecDeque<Vec<Range>>,
    hold: usize,
}

impl Hold {
    pub fn new(hold: usize) -> Hold {
        Hold {
            gens: VecDeque::new(),
            hold: hold.max(1),
        }
    }

    /// Adds one drain's ranges and returns the held union (coalesced).
    pub fn step(&mut self, mut fresh: Vec<Range>) -> Vec<Range> {
        coalesce(&mut fresh, 0);
        self.gens.push_front(fresh);
        self.gens.truncate(self.hold);
        let mut all: Vec<Range> = self.gens.iter().flatten().copied().collect();
        coalesce(&mut all, 0);
        all
    }

    /// Forgets everything (after a lost drain the caller asks the kernel
    /// anyway; held ranges stay true, so this is only for tests and resets).
    pub fn clear(&mut self) {
        self.gens.clear();
    }
}

// ---- the verifier --------------------------------------------------------

/// What one check found.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CheckReport {
    /// Bytes compared (candidate pages already in the shadow).
    pub compared: u64,
    /// Bytes that differed from the shadow.
    pub changed: u64,
    /// Bytes taken into the shadow for the first time (no comparison).
    pub seeded: u64,
    /// Changed byte runs no fed range covers, coalesced (absolute
    /// addresses): the feed's misses.
    pub missed: Vec<Range>,
    /// The shadow's (old) bytes of the first [`HeapCheck::keep_old`] misses,
    /// up to [`OLD_BYTES`] each: `(start, bytes)`.
    pub old: Vec<(u64, Vec<u8>)>,
}

/// Old bytes kept per miss for the report.
pub const OLD_BYTES: usize = 16;

impl CheckReport {
    pub fn missed_bytes(&self) -> u64 {
        self.missed.iter().map(Range::len).sum()
    }
}

/// The verifier's shadow of `[base, base + len)`, kept per `page`: a page is
/// compared once it has been seeded.
pub struct HeapCheck {
    base: u64,
    page: u64,
    shadow: Vec<u8>,
    seeded: Vec<u64>,
    /// How many misses of the next check keep their old bytes
    /// ([`CheckReport::old`]).
    pub keep_old: usize,
}

impl HeapCheck {
    /// A shadow of `len` bytes at `base` (allocated now: the caller makes it
    /// only when the check is on).
    pub fn new(base: u64, len: u64, page: u64) -> HeapCheck {
        let pages = len.div_ceil(page) as usize;
        HeapCheck {
            base,
            page,
            shadow: vec![0u8; len as usize],
            seeded: vec![0u64; pages.div_ceil(64)],
            keep_old: 0,
        }
    }

    pub fn base(&self) -> u64 {
        self.base
    }

    pub fn len(&self) -> u64 {
        self.shadow.len() as u64
    }

    pub fn is_empty(&self) -> bool {
        self.shadow.is_empty()
    }

    fn is_seeded(&self, p: usize) -> bool {
        self.seeded[p >> 6] & (1u64 << (p & 63)) != 0
    }

    /// Compares the candidate pages (`candidates`: absolute ranges, page
    /// granular after rounding) of `live` (the title's bytes of the whole
    /// `[base, base + len)`) with the shadow. A page inside `region` that is
    /// not seeded yet is seeded without comparison. Changed bytes outside
    /// `fed` (coalesced) are misses. The shadow takes the live bytes of
    /// every candidate page afterwards. Pages outside `region` are ignored.
    pub fn check(
        &mut self,
        live: &[u8],
        candidates: &[Range],
        region: &[Range],
        fed: &[Range],
    ) -> CheckReport {
        let mut rep = CheckReport::default();
        let len = self.shadow.len().min(live.len()) as u64;
        let mut pages: Vec<usize> = Vec::new();
        for c in candidates {
            let s = c.start.max(self.base);
            let e = c.end.min(self.base + len);
            if s >= e {
                continue;
            }
            let p0 = ((s - self.base) / self.page) as usize;
            let p1 = (e - self.base).div_ceil(self.page) as usize;
            pages.extend(p0..p1);
        }
        pages.sort_unstable();
        pages.dedup();
        let mut changed_runs: Vec<Range> = Vec::new();
        // Pages to take into the shadow once the misses kept their old bytes.
        let mut stale: Vec<(usize, usize)> = Vec::new();
        for p in pages {
            let off = p as u64 * self.page;
            let end = (off + self.page).min(len);
            let page_range = Range {
                start: self.base + off,
                end: self.base + end,
            };
            if !region.iter().any(|r| r.intersect(&page_range).is_some()) {
                continue;
            }
            let (o, e) = (off as usize, end as usize);
            let seeded = self.is_seeded(p);
            let sh = &mut self.shadow[o..e];
            let lv = &live[o..e];
            if !seeded {
                sh.copy_from_slice(lv);
                self.seeded[p >> 6] |= 1u64 << (p & 63);
                rep.seeded += (e - o) as u64;
                continue;
            }
            rep.compared += (e - o) as u64;
            if sh == lv {
                continue;
            }
            diff_runs(sh, lv, self.base + off, &mut changed_runs, &mut rep.changed);
            stale.push((o, e));
        }
        coalesce(&mut changed_runs, 0);
        let mut missed = subtract(&changed_runs, fed);
        // Only what lies in the checked region counts.
        let mut region = region.to_vec();
        coalesce(&mut region, 0);
        missed = missed
            .into_iter()
            .flat_map(|m| {
                region
                    .iter()
                    .filter_map(move |r| r.intersect(&m))
                    .collect::<Vec<_>>()
            })
            .collect();
        for m in missed.iter().take(self.keep_old) {
            let o = (m.start - self.base) as usize;
            let n = (m.len() as usize).min(OLD_BYTES);
            rep.old.push((m.start, self.shadow[o..o + n].to_vec()));
        }
        for (o, e) in stale {
            self.shadow[o..e].copy_from_slice(&live[o..e]);
        }
        rep.missed = missed;
        rep
    }
}

/// Appends the runs of bytes where `a` and `b` differ (absolute, from `at`)
/// and adds their length to `changed`. Compares 8 bytes at a time.
fn diff_runs(a: &[u8], b: &[u8], at: u64, out: &mut Vec<Range>, changed: &mut u64) {
    let n = a.len().min(b.len());
    let mut i = 0;
    let mut run: Option<usize> = None;
    while i < n {
        if run.is_none() && i + 8 <= n && a[i..i + 8] == b[i..i + 8] {
            i += 8;
            continue;
        }
        let same = a[i] == b[i];
        match (same, run) {
            (false, None) => run = Some(i),
            (true, Some(s)) => {
                out.push(Range {
                    start: at + s as u64,
                    end: at + i as u64,
                });
                *changed += (i - s) as u64;
                run = None;
            }
            _ => {}
        }
        i += 1;
    }
    if let Some(s) = run {
        out.push(Range {
            start: at + s as u64,
            end: at + n as u64,
        });
        *changed += (n - s) as u64;
    }
}

/// The verifier's sorting of misses across drains: a miss seen at one
/// drain may be an allocation announced just after the drain read the ring
/// (the race between the drain and a title thread). It is held as
/// *provisional* for one drain; if the next drain's fed ranges cover it,
/// it was such a race (`raced`), otherwise it is confirmed. A confirmed
/// miss inside a range fed in the last [`Recent`] drains is `late` (the
/// title wrote into an allocation after its hold ran out) rather than
/// `unfed` (a store the hooks never see).
#[derive(Default)]
pub struct MissSorter {
    provisional: Vec<Range>,
    recent: VecDeque<Vec<Range>>,
    recent_drains: usize,
}

/// One drain's sorted misses.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sorted {
    pub raced: Vec<Range>,
    pub late: Vec<Range>,
    pub unfed: Vec<Range>,
}

impl MissSorter {
    /// `recent_drains`: how far back a range counts as recently fed.
    pub fn new(recent_drains: usize) -> MissSorter {
        MissSorter {
            provisional: Vec::new(),
            recent: VecDeque::new(),
            recent_drains: recent_drains.max(1),
        }
    }

    /// One drain: `fed` its fed ranges (held union, coalesced), `missed`
    /// this drain's check misses. Returns the misses of the *previous*
    /// drain, sorted; this drain's become provisional.
    pub fn step(&mut self, fed: &[Range], missed: Vec<Range>) -> Sorted {
        let mut out = Sorted::default();
        let prev = std::mem::replace(&mut self.provisional, missed);
        let mut recent: Vec<Range> = self.recent.iter().flatten().copied().collect();
        coalesce(&mut recent, 0);
        for m in prev {
            let still = subtract(&[m], fed);
            let raced_len: u64 = m.len() - still.iter().map(Range::len).sum::<u64>();
            if raced_len > 0 {
                let mut r = vec![m];
                r = subtract(&r, &still);
                out.raced.extend(r);
            }
            for s in still {
                let never = subtract(&[s], &recent);
                let in_recent = subtract(&[s], &never);
                out.late.extend(in_recent);
                out.unfed.extend(never);
            }
        }
        self.recent.push_front(fed.to_vec());
        self.recent.truncate(self.recent_drains);
        out
    }
}

// ---- the check's diagnostics ----------------------------------------------

/// The drain at which each ring page (`page` bytes) was last fed: how long
/// ago the feed spoke of a page a miss lands in (never: a page the hooks do
/// not see at all; long ago: a stale allocation written in place).
pub struct PageAges {
    base: u64,
    page: u64,
    /// Drain number + 1 of the last feed (0: never).
    last: Vec<u64>,
    drain: u64,
}

impl PageAges {
    pub fn new(base: u64, len: u64, page: u64) -> PageAges {
        PageAges {
            base,
            page,
            last: vec![0; len.div_ceil(page) as usize],
            drain: 0,
        }
    }

    /// One drain: `fresh` its newly fed ranges.
    pub fn step(&mut self, fresh: &[Range]) {
        self.drain += 1;
        let end = self.base + self.last.len() as u64 * self.page;
        for r in fresh {
            let s = r.start.max(self.base);
            let e = r.end.min(end);
            if s >= e {
                continue;
            }
            let p0 = ((s - self.base) / self.page) as usize;
            let p1 = (e - self.base).div_ceil(self.page) as usize;
            for v in &mut self.last[p0..p1] {
                *v = self.drain;
            }
        }
    }

    /// Drains since the page of `va` was last fed (`None`: never, or
    /// outside the ring).
    pub fn age(&self, va: u64) -> Option<u64> {
        let i = usize::try_from(va.checked_sub(self.base)? / self.page).ok()?;
        match *self.last.get(i)? {
            0 => None,
            d => Some(self.drain - d),
        }
    }
}

/// Late or unfed misses by the age of their page's last feed: `[0..=4]`,
/// `5..=8`, `9..=16`, `17..=64`, `65..=256`, older, never.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AgeHist(pub [u64; 7]);

impl AgeHist {
    pub const LABELS: [&'static str; 7] = ["0-4", "5-8", "9-16", "17-64", "65-256", "old", "never"];

    pub fn add(&mut self, age: Option<u64>) {
        let i = match age {
            None => 6,
            Some(0..=4) => 0,
            Some(5..=8) => 1,
            Some(9..=16) => 2,
            Some(17..=64) => 3,
            Some(65..=256) => 4,
            Some(_) => 5,
        };
        self.0[i] += 1;
    }

    pub fn show(&self) -> String {
        Self::LABELS
            .iter()
            .zip(self.0)
            .filter(|(_, n)| *n != 0)
            .map(|(l, n)| format!("{l}:{n}"))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// The most frequent exact `(va, len)` misses (a bounded count: once
/// `cap` distinct ones are kept, new ones are not counted).
pub struct TopMisses {
    counts: std::collections::HashMap<(u64, u64), u64>,
    cap: usize,
}

impl TopMisses {
    pub fn new(cap: usize) -> TopMisses {
        TopMisses {
            counts: std::collections::HashMap::new(),
            cap,
        }
    }

    pub fn add(&mut self, r: Range) {
        let k = (r.start, r.len());
        if let Some(n) = self.counts.get_mut(&k) {
            *n += 1;
        } else if self.counts.len() < self.cap {
            self.counts.insert(k, 1);
        }
    }

    /// The `n` most frequent (then lowest address first), emptied.
    pub fn take(&mut self, n: usize) -> Vec<((u64, u64), u64)> {
        let mut v: Vec<((u64, u64), u64)> = self.counts.drain().collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        v.truncate(n);
        v
    }
}

/// `va`'s offset in its pool page: the pool starts at `pool` and its pages
/// are `page_size` bytes (`None` if `va` is below the pool or the size is 0).
pub fn pool_offset(va: u64, pool: u64, page_size: u64) -> Option<u64> {
    (page_size != 0 && va >= pool).then(|| (va - pool) % page_size)
}

/// The whole `line`s of `[start, start + len)`, clipped to `within`
/// (`None` if nothing is left): what a write-back of that range makes
/// visible to the card on the console.
pub fn lines_within(start: u64, len: u64, line: u64, within: Range) -> Option<Range> {
    if len == 0 {
        return None;
    }
    let line = line.max(1);
    Range {
        start: start / line * line,
        end: start
            .saturating_add(len)
            .checked_next_multiple_of(line)
            .unwrap_or(u64::MAX),
    }
    .intersect(&within)
}

// ---- the ring's splits ------------------------------------------------------

/// The ring's three parts as the title cut its reservation: the 0x8404
/// pool, the 0x2404 split and the 0x2004 split (`[start, end)` each; empty
/// before the title made them), for the check's report by part.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Splits {
    pub parts: [Range; 3],
}

impl Default for Splits {
    fn default() -> Splits {
        Splits {
            parts: [Range { start: 0, end: 0 }; 3],
        }
    }
}

impl Splits {
    /// The names of the parts, then of an address in none of them.
    pub const NAMES: [&'static str; 4] = ["8404", "2404", "2004", "other"];

    /// The part `va` lies in (3: none).
    pub fn of(&self, va: u64) -> usize {
        self.parts
            .iter()
            .position(|p| p.start <= va && va < p.end)
            .unwrap_or(3)
    }

    /// Bytes of `r` in each part (the last: in none).
    pub fn bytes(&self, r: Range) -> [u64; 4] {
        let mut out = [0u64; 4];
        let mut inside = 0;
        for (i, p) in self.parts.iter().enumerate() {
            if let Some(x) = p.intersect(&r) {
                out[i] = x.len();
                inside += x.len();
            }
        }
        out[3] = r.len().saturating_sub(inside);
        out
    }

    /// The start of the part `va` lies in (0: none).
    pub fn start_of(&self, va: u64) -> u64 {
        self.parts.get(self.of(va)).map_or(0, |p| p.start)
    }
}

/// The check's misses by part ([`Splits`]): runs, bytes, distinct pages,
/// and bytes by 64 KiB granule (the top ones name where to look), since the
/// last [`MissHist::take`].
#[derive(Default)]
pub struct MissHist {
    runs: [u64; 4],
    bytes: [u64; 4],
    pages: [std::collections::HashSet<u64>; 4],
    granules: [std::collections::HashMap<u64, u64>; 4],
}

/// One part's misses, from [`MissHist::take`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PartMisses {
    pub runs: u64,
    pub bytes: u64,
    /// Distinct `page`-sized pages a miss touched.
    pub pages: u64,
    /// The granules (start, absolute) with the most missed bytes, most
    /// first (then lowest address).
    pub top: Vec<(u64, u64)>,
}

/// The granule of [`MissHist`].
pub const MISS_GRANULE: u64 = 64 << 10;

impl MissHist {
    /// One miss, `page` the pages' size it counts.
    pub fn add(&mut self, splits: &Splits, r: Range, page: u64) {
        if r.is_empty() {
            return;
        }
        let page = page.max(1);
        let part = splits.of(r.start);
        self.runs[part] += 1;
        let mut at = r.start;
        while at < r.end {
            let part = splits.of(at);
            let end = r.end.min((at / page + 1) * page);
            self.bytes[part] += end - at;
            self.pages[part].insert(at / page);
            *self.granules[part]
                .entry(at / MISS_GRANULE * MISS_GRANULE)
                .or_insert(0) += end - at;
            at = end;
        }
    }

    /// Whether nothing was added since the last take.
    pub fn is_empty(&self) -> bool {
        self.runs.iter().all(|&n| n == 0)
    }

    /// Each part's misses (the `top` most missed granules), emptied.
    pub fn take(&mut self, top: usize) -> [PartMisses; 4] {
        std::array::from_fn(|i| {
            let mut g: Vec<(u64, u64)> = self.granules[i].drain().collect();
            g.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            g.truncate(top);
            let out = PartMisses {
                runs: std::mem::take(&mut self.runs[i]),
                bytes: std::mem::take(&mut self.bytes[i]),
                pages: self.pages[i].len() as u64,
                top: g,
            };
            self.pages[i].clear();
            out
        })
    }
}

// ---- carving the ring cover -----------------------------------------------

/// [`carve_from_env`]'s default: the two init blocks of the 0x2404 split
/// that took all of its misses after the world in run 1638 (`x380`, a
/// streaming writer, and `x2f8`) and the pool objects init puts in the
/// 0x2004 split after kind 3 (`objs`, a few bytes a window there).
pub const CARVE_DEFAULT: &str = "x380,x2f8,objs";

/// `VICTORY_VK_HEAP_FEED_CARVE`: the ring blocks to leave to the kernel's
/// write watch under `VICTORY_VK_HEAP_FEED_COVER=ring` (names separated by
/// commas: init's blocks `x2f8`, `x370`, `x380`, `x390`, and `objs`).
/// Unset: [`CARVE_DEFAULT`]; `none`, `0` or empty: nothing carved.
pub fn carve_from_env() -> Vec<String> {
    parse_carve(std::env::var("VICTORY_VK_HEAP_FEED_CARVE").ok().as_deref())
}

/// Parses a carve spec ([`carve_from_env`]; `None`: the default) into
/// lower-case names, each once. A `none` or `0` part carves nothing.
pub fn parse_carve(spec: Option<&str>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for p in spec.unwrap_or(CARVE_DEFAULT).split(',') {
        let p = p.trim().to_ascii_lowercase();
        if p == "none" || p == "0" {
            return Vec::new();
        }
        if !p.is_empty() && !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

/// One block's carve: `[base, base + size)` clipped to `ring` and widened to
/// whole `page`s (the write watch's granule: every page the block touches is
/// asked about). `None` for a block not made yet (a zero) or outside the
/// ring.
pub fn carve_block(base: u64, size: u64, ring: Range, page: u64) -> Option<Range> {
    if base == 0 || size == 0 {
        return None;
    }
    let page = page.max(1);
    let r = Range {
        start: base,
        end: base.checked_add(size)?,
    }
    .intersect(&ring)?;
    Range {
        start: r.start / page * page,
        end: r.end.checked_next_multiple_of(page)?,
    }
    .intersect(&ring)
}

/// `cover` minus the carve-outs (both coalesced here), and the bytes of the
/// cover that were carved.
pub fn carve_cover(cover: &[Range], carve: &[Range]) -> (Vec<Range>, u64) {
    let mut cover = cover.to_vec();
    coalesce(&mut cover, 0);
    let mut carve = carve.to_vec();
    coalesce(&mut carve, 0);
    let left = subtract(&cover, &carve);
    let sum = |v: &[Range]| v.iter().map(Range::len).sum::<u64>();
    let carved = sum(&cover) - sum(&left);
    (left, carved)
}

/// The check's misses split by the carve: the ones outside it (still the
/// feed's misses) and the ones inside (the kernel's to find, not counted
/// against the feed). Both coalesced.
pub fn split_carved(mut missed: Vec<Range>, carve: &[Range]) -> (Vec<Range>, Vec<Range>) {
    coalesce(&mut missed, 0);
    let mut carve = carve.to_vec();
    coalesce(&mut carve, 0);
    let kept = subtract(&missed, &carve);
    let carved = subtract(&missed, &kept);
    (kept, carved)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(start: u64, end: u64) -> Range {
        Range { start, end }
    }

    #[test]
    fn the_check_keeps_the_old_bytes_of_its_first_misses() {
        const BASE: u64 = 0x6d64_0000;
        let mut chk = HeapCheck::new(BASE, 0x2000, 0x1000);
        let mut live = vec![0u8; 0x2000];
        let all = [r(BASE, BASE + 0x2000)];
        chk.check(&live, &all, &all, &[]);
        live[0xf1c..0xf20].copy_from_slice(&[1, 2, 3, 4]);
        live[0x1f2e] = 9;
        chk.keep_old = 1;
        let rep = chk.check(&live, &all, &all, &[]);
        assert_eq!(
            rep.missed,
            vec![
                r(BASE + 0xf1c, BASE + 0xf20),
                r(BASE + 0x1f2e, BASE + 0x1f2f)
            ]
        );
        assert_eq!(rep.old, vec![(BASE + 0xf1c, vec![0, 0, 0, 0])]);
        // The shadow took the new bytes all the same.
        live[0xf1c] = 5;
        chk.keep_old = 4;
        let rep = chk.check(&live, &all, &all, &[]);
        assert_eq!(rep.old, vec![(BASE + 0xf1c, vec![1])]);
    }

    #[test]
    fn page_ages_hist_and_top_misses() {
        let mut a = PageAges::new(0x1_0000, 0x4000, 0x1000);
        assert_eq!(a.age(0x1_0010), None, "never fed");
        a.step(&[r(0x1_0ff0, 0x1_1010)]);
        a.step(&[]);
        a.step(&[r(0x1_3000, 0x1_3001), r(0, 0x10)]);
        assert_eq!(a.age(0x1_0000), Some(2));
        assert_eq!(a.age(0x1_1fff), Some(2));
        assert_eq!(a.age(0x1_2000), None);
        assert_eq!(a.age(0x1_3800), Some(0));
        assert_eq!(a.age(0x1_4000), None, "outside");
        assert_eq!(a.age(0x10), None, "below");
        let mut h = AgeHist::default();
        for age in [
            Some(0),
            Some(4),
            Some(5),
            Some(16),
            Some(64),
            Some(256),
            Some(257),
            None,
        ] {
            h.add(age);
        }
        assert_eq!(h.0, [2, 1, 1, 1, 1, 1, 1]);
        assert_eq!(AgeHist::default().show(), "");
        let mut t = TopMisses::new(2);
        t.add(r(0x20, 0x24));
        t.add(r(0x10, 0x12));
        t.add(r(0x20, 0x24));
        t.add(r(0x30, 0x31)); // over the cap: not counted
        t.add(r(0x10, 0x12));
        t.add(r(0x10, 0x12));
        assert_eq!(t.take(5), vec![((0x10, 2), 3), ((0x20, 4), 2)]);
        assert!(t.take(5).is_empty());
        assert_eq!(
            pool_offset(0x6d65_df1c, 0x6d64_0000, 0x1_0000),
            Some(0xdf1c)
        );
        assert_eq!(pool_offset(1, 2, 0x1000), None);
        assert_eq!(pool_offset(5, 0, 0), None);
    }

    #[test]
    fn coalesce_merges_overlaps_and_gaps() {
        let mut v = vec![r(10, 20), r(0, 5), r(18, 30), r(40, 50), r(5, 5), r(31, 35)];
        coalesce(&mut v, 0);
        assert_eq!(v, vec![r(0, 5), r(10, 30), r(31, 35), r(40, 50)]);
        let mut w = v.clone();
        coalesce(&mut w, 1);
        assert_eq!(w, vec![r(0, 5), r(10, 35), r(40, 50)]);
        let mut a = vec![r(0, 5), r(5, 9)];
        coalesce(&mut a, 0);
        assert_eq!(a, vec![r(0, 9)], "adjacent ranges join");
    }

    #[test]
    fn subtract_and_covered() {
        let a = vec![r(0, 100), r(200, 300)];
        let m = vec![r(10, 20), r(90, 210), r(250, 260)];
        assert_eq!(
            subtract(&a, &m),
            vec![r(0, 10), r(20, 90), r(210, 250), r(260, 300)]
        );
        assert_eq!(subtract(&a, &[]), a);
        assert!(subtract(&a, &[r(0, 1000)]).is_empty());
        assert!(covered(&m, r(95, 205)));
        assert!(!covered(&m, r(85, 95)));
        assert!(!covered(&m, r(300, 301)));
    }

    #[test]
    fn uncovered_skips_long_whole_page_stretches_only() {
        let within = r(0, 0x10_0000);
        // A covered stretch with ragged edges: rounded inward to 4 KiB.
        let cover = vec![r(0x1800, 0x8_0800), r(0x9_0000, 0x9_1000)];
        let ask = uncovered(within, &cover, 0x2000, 0x1000);
        assert_eq!(ask, vec![r(0, 0x2000), r(0x8_0000, 0x10_0000)]);
        // The 4 KiB stretch is skipped once it is long enough.
        let ask = uncovered(within, &cover, 0x1000, 0x1000);
        assert_eq!(
            ask,
            vec![r(0, 0x2000), r(0x8_0000, 0x9_0000), r(0x9_1000, 0x10_0000)]
        );
        assert_eq!(uncovered(within, &[], 0, 0x1000), vec![within]);
    }

    #[test]
    fn mark_pages_sets_touched_pages_only() {
        let mut bits = vec![0u64; 2];
        let n = mark_pages(
            &[
                r(0x1000_0010, 0x1000_0020),
                r(0x1000_3fff, 0x1000_5001),
                r(0, 8),
            ],
            0x1000_0000,
            0x1000,
            100,
            &mut bits,
        );
        assert_eq!(n, 1 + 3);
        assert_eq!(bits[0], 0b11_1001);
        // Past the end: clipped.
        let mut bits = vec![0u64; 1];
        mark_pages(&[r(0x3f000, 0x50000)], 0, 0x1000, 64, &mut bits);
        assert_eq!(bits[0], 1u64 << 63);
    }

    #[test]
    fn ring_push_and_drain_in_order() {
        let ring = FeedRing::new(8);
        for i in 0..5u64 {
            ring.push(i * 100, i * 100 + 10);
        }
        ring.push(7, 7); // empty: not announced
        let mut out = Vec::new();
        let rep = ring.drain(&mut out, 0);
        assert_eq!(
            rep,
            DrainReport {
                taken: 5,
                lost: false
            }
        );
        assert_eq!(out[4], r(400, 410));
        out.clear();
        assert_eq!(ring.drain(&mut out, 0), DrainReport::default());
        assert!(out.is_empty());
    }

    #[test]
    fn ring_lapped_is_lost() {
        let ring = FeedRing::new(4);
        for i in 0..10u64 {
            ring.push(i, i + 1);
        }
        let mut out = Vec::new();
        let rep = ring.drain(&mut out, 0);
        assert!(rep.lost);
        // The newest `capacity` are still read.
        assert_eq!(out, vec![r(6, 7), r(7, 8), r(8, 9), r(9, 10)]);
        // And the ring goes on cleanly.
        ring.push(1, 2);
        out.clear();
        assert_eq!(
            ring.drain(&mut out, 0),
            DrainReport {
                taken: 1,
                lost: false
            }
        );
    }

    #[test]
    fn ring_unfinished_slot_is_lost_not_misread() {
        let ring = FeedRing::new(4);
        // A producer took a ticket but has not stored `seq` yet.
        let i = ring.head.fetch_add(1, Ordering::AcqRel);
        ring.slots[i as usize].start.store(5, Ordering::Relaxed);
        let mut out = Vec::new();
        let rep = ring.drain(&mut out, 10);
        assert!(rep.lost);
        assert!(out.is_empty());
    }

    #[test]
    fn ring_many_threads_see_every_announcement() {
        let ring = std::sync::Arc::new(FeedRing::new(1 << 14));
        let threads: Vec<_> = (0..4u64)
            .map(|t| {
                let ring = ring.clone();
                std::thread::spawn(move || {
                    for i in 0..2000u64 {
                        let s = (t << 32) | (i * 16);
                        ring.push(s, s + 16);
                    }
                })
            })
            .collect();
        let mut out = Vec::new();
        let mut lost = false;
        for t in threads {
            t.join().unwrap();
        }
        lost |= ring.drain(&mut out, 1 << 20).lost;
        assert!(!lost);
        assert_eq!(out.len(), 8000);
        coalesce(&mut out, 0);
        assert_eq!(out.len(), 4, "each thread's ranges are contiguous");
    }

    #[test]
    fn hold_reports_for_n_drains() {
        let mut h = Hold::new(2);
        assert_eq!(h.step(vec![r(0, 10)]), vec![r(0, 10)]);
        assert_eq!(h.step(vec![r(20, 30)]), vec![r(0, 10), r(20, 30)]);
        assert_eq!(h.step(vec![]), vec![r(20, 30)]);
        assert_eq!(h.step(vec![]), vec![]);
    }

    #[test]
    fn parse_cover_spec() {
        assert_eq!(
            parse_cover("0x2000-0x3000, 1000-1800,bad,0x5-0x4"),
            vec![r(0x1000, 0x1800), r(0x2000, 0x3000)]
        );
        assert!(parse_cover("").is_empty());
        assert_eq!(parse_cover("pool, 0x2000-0x3000"), vec![r(0x2000, 0x3000)]);
        assert!(cover_wants_pool("0x2000-0x3000, Pool"));
        assert!(!cover_wants_pool("0x2000-0x3000,pools"));
    }

    #[test]
    fn the_pool_cover_is_the_pool_in_the_ring() {
        // Run 1626: pool 0x6de20000, 0xd8 pages of 0x20000; ring 174 MiB.
        let ring = r(0x6de2_0000, 0x6de2_0000 + 0xae0_0000);
        assert_eq!(
            pool_cover(0x6de2_0000, 0xd8 * 0x2_0000, ring, 0x1000),
            Some(r(0x6de2_0000, 0x6f92_0000))
        );
        assert_eq!(pool_cover(0, 0x1000, ring, 0x1000), None, "not made yet");
        assert_eq!(pool_cover(0x1000, 0x1000, ring, 0x1000), None, "outside");
        assert_eq!(
            pool_cover(0x6de1_0800, 0x2_0000, ring, 0x1000),
            Some(r(0x6de2_0000, 0x6de3_0000)),
            "clipped, whole pages"
        );
        assert_eq!(pool_cover(u64::MAX, 2, ring, 0x1000), None);
    }

    /// The verifier: fed writes pass, an unfed write is reported exactly.
    #[test]
    fn check_finds_the_missed_write_only() {
        const BASE: u64 = 0x4000_0000;
        let mut live = vec![0u8; 0x4000];
        let mut chk = HeapCheck::new(BASE, 0x4000, 0x1000);
        let region = vec![r(BASE, BASE + 0x4000)];
        // First sight seeds, compares nothing.
        let rep = chk.check(&live, &region, &region, &[]);
        assert_eq!((rep.seeded, rep.compared), (0x4000, 0));
        // A fed allocation, written.
        live[0x100..0x140].fill(0xaa);
        // A write nobody announced, on another page.
        live[0x2010..0x2013].fill(0x55);
        let fed = vec![r(BASE + 0x100, BASE + 0x140)];
        let cands = vec![r(BASE, BASE + 0x1000), r(BASE + 0x2000, BASE + 0x3000)];
        let rep = chk.check(&live, &cands, &region, &fed);
        assert_eq!(rep.compared, 0x2000);
        assert_eq!(rep.changed, 0x40 + 3);
        assert_eq!(rep.missed, vec![r(BASE + 0x2010, BASE + 0x2013)]);
        assert_eq!(rep.missed_bytes(), 3);
        // The shadow took the bytes: the same pages again find nothing.
        let rep = chk.check(&live, &cands, &region, &[]);
        assert_eq!(rep.changed, 0);
        assert!(rep.missed.is_empty());
        // A write partly over a fed range: only the part outside is missed.
        live[0x130..0x150].fill(0x77);
        let rep = chk.check(&live, &cands, &region, &fed);
        assert_eq!(rep.missed, vec![r(BASE + 0x140, BASE + 0x150)]);
        // Outside the region: not reported.
        live[0x3000] = 1;
        let rep = chk.check(
            &live,
            &[r(BASE + 0x3000, BASE + 0x3001)],
            &[r(BASE, BASE + 0x3000)],
            &[],
        );
        assert!(rep.missed.is_empty());
    }

    #[test]
    fn diff_runs_finds_runs_across_words() {
        let a = vec![0u8; 40];
        let mut b = a.clone();
        b[3] = 1;
        b[7..18].fill(2);
        b[39] = 3;
        let mut out = Vec::new();
        let mut n = 0;
        diff_runs(&a, &b, 1000, &mut out, &mut n);
        assert_eq!(out, vec![r(1003, 1004), r(1007, 1018), r(1039, 1040)]);
        assert_eq!(n, 1 + 11 + 1);
    }

    #[test]
    fn sorter_tells_races_late_and_unfed() {
        let mut s = MissSorter::new(8);
        // Drain 1: range A fed.
        assert_eq!(s.step(&[r(0, 100)], vec![]), Sorted::default());
        // Drain 2: three misses: one inside A (late), one that drain 3 will
        // feed (race), one never fed.
        let got = s.step(&[], vec![r(10, 20), r(500, 510), r(900, 901)]);
        assert_eq!(got, Sorted::default(), "provisional for a drain");
        // Drain 3: feeds [500, 600).
        let got = s.step(&[r(500, 600)], vec![]);
        assert_eq!(got.raced, vec![r(500, 510)]);
        assert_eq!(got.late, vec![r(10, 20)]);
        assert_eq!(got.unfed, vec![r(900, 901)]);
    }

    #[test]
    fn the_ring_cover_is_named_beside_ranges_and_pool() {
        assert!(cover_wants_ring("ring"));
        assert!(cover_wants_ring(" RING ,pool"));
        assert!(cover_wants_ring("0x1000-0x2000,ring"));
        assert!(!cover_wants_ring("pool"));
        assert!(!cover_wants_ring("0x1000-0x2000"));
        // `ring` is not a range: the parser leaves it out.
        assert_eq!(parse_cover("ring,0x1000-0x2000"), vec![r(0x1000, 0x2000)]);
        assert!(!cover_wants_pool("ring"));
    }

    #[test]
    fn write_backs_announce_whole_lines_inside_the_ring() {
        let ring = r(0x1000, 0x3000);
        assert_eq!(lines_within(0x1010, 8, 64, ring), Some(r(0x1000, 0x1040)));
        assert_eq!(
            lines_within(0x1030, 0x20, 64, ring),
            Some(r(0x1000, 0x1080))
        );
        assert_eq!(
            lines_within(0x1040, 0x40, 64, ring),
            Some(r(0x1040, 0x1080))
        );
        // Clipped at the ring's edges; outside or empty: nothing.
        assert_eq!(lines_within(0xff0, 0x20, 64, ring), Some(r(0x1000, 0x1040)));
        assert_eq!(
            lines_within(0x2ff0, 0x100, 64, ring),
            Some(r(0x2fc0, 0x3000))
        );
        assert_eq!(lines_within(0x3000, 0x40, 64, ring), None);
        assert_eq!(lines_within(0x500, 0x40, 64, ring), None);
        assert_eq!(lines_within(0x1010, 0, 64, ring), None);
        assert_eq!(
            lines_within(u64::MAX - 4, 8, 64, r(0, u64::MAX)).map(|x| x.start),
            Some(u64::MAX / 64 * 64)
        );
    }

    /// The ring as runs 1633/1634 saw it: 27 MiB pool, 47 MiB 0x2404, 100
    /// MiB 0x2004, back to back.
    fn splits() -> Splits {
        const B: u64 = 0x6f72_0000;
        let (p, a, c) = (0x1b0_0000, 0x2f0_0000, 0x640_0000);
        Splits {
            parts: [
                r(B, B + p),
                r(B + p, B + p + a),
                r(B + p + a, B + p + a + c),
            ],
        }
    }

    #[test]
    fn splits_name_the_part_and_share_out_bytes() {
        let s = splits();
        assert_eq!(s.of(0x6f72_0000), 0);
        assert_eq!(s.of(0x7122_0000 - 1), 0);
        assert_eq!(s.of(0x7122_0000), 1);
        assert_eq!(s.of(0x7412_0000), 2);
        assert_eq!(s.of(0x7a52_0000), 3, "past the ring");
        assert_eq!(s.of(0x1000), 3);
        assert_eq!(s.start_of(0x7413_0000), 0x7412_0000);
        assert_eq!(s.start_of(0x10), 0);
        // A range across the 0x2404/0x2004 cut and past the ring's end.
        assert_eq!(
            s.bytes(r(0x7412_0000 - 0x100, 0x7412_0000 + 0x40)),
            [0, 0x100, 0x40, 0]
        );
        assert_eq!(s.bytes(r(0x7a52_0000 - 8, 0x7a52_0000 + 8)), [0, 0, 8, 8]);
        assert_eq!(Splits::default().bytes(r(0, 10)), [0, 0, 0, 10]);
    }

    #[test]
    fn miss_hist_counts_runs_bytes_pages_and_granules_by_part() {
        let s = splits();
        let mut h = MissHist::default();
        assert!(h.is_empty());
        let c = 0x7412_0000;
        // Two runs in one 0x2004 page, one across a page edge, one in the pool.
        h.add(&s, r(c + 0x10, c + 0x20), 0x1000);
        h.add(&s, r(c + 0x30, c + 0x38), 0x1000);
        h.add(&s, r(c + 0x1_0ff0, c + 0x1_1010), 0x1000);
        h.add(&s, r(0x6f72_0000, 0x6f72_0004), 0x1000);
        h.add(&s, r(5, 5), 0x1000);
        assert!(!h.is_empty());
        let got = h.take(4);
        assert_eq!(got[0].runs, 1);
        assert_eq!(got[0].bytes, 4);
        assert_eq!(got[1], PartMisses::default());
        assert_eq!(got[2].runs, 3);
        assert_eq!(got[2].bytes, 0x10 + 8 + 0x20);
        assert_eq!(got[2].pages, 3, "c, c+0x10000, c+0x11000");
        assert_eq!(got[2].top, vec![(c + 0x1_0000, 0x20), (c, 0x18)]);
        assert!(h.is_empty(), "taken");
        assert_eq!(h.take(4)[2], PartMisses::default());
    }

    #[test]
    fn the_carve_spec_names_blocks_once_and_none_carves_nothing() {
        assert_eq!(parse_carve(None), vec!["x380", "x2f8", "objs"]);
        assert_eq!(
            parse_carve(Some(" X380 ,x380,, x2f8")),
            vec!["x380", "x2f8"]
        );
        assert!(parse_carve(Some("none")).is_empty());
        assert!(parse_carve(Some("x380,0")).is_empty());
        assert!(parse_carve(Some("")).is_empty());
        assert_eq!(parse_carve(Some("x390")), vec!["x390"]);
    }

    #[test]
    fn a_block_is_carved_as_the_whole_pages_it_touches_inside_the_ring() {
        let ring = r(0x1000_0000, 0x1100_0000);
        assert_eq!(
            carve_block(0x1000_2010, 0x1ff0, ring, 0x1000),
            Some(r(0x1000_2000, 0x1000_4000))
        );
        assert_eq!(
            carve_block(0x1000_3000, 0x1000, ring, 0x1000),
            Some(r(0x1000_3000, 0x1000_4000)),
            "aligned: as is"
        );
        // Clipped at the ring's edges.
        assert_eq!(
            carve_block(0x0fff_f000, 0x2010, ring, 0x1000),
            Some(r(0x1000_0000, 0x1000_2000))
        );
        assert_eq!(
            carve_block(0x10ff_f800, 0x1000, ring, 0x1000),
            Some(r(0x10ff_f000, 0x1100_0000))
        );
        // Not made yet, empty, outside, or overflowing: nothing.
        assert_eq!(carve_block(0, 0x1000, ring, 0x1000), None);
        assert_eq!(carve_block(0x1000_0000, 0, ring, 0x1000), None);
        assert_eq!(carve_block(0x2000_0000, 0x1000, ring, 0x1000), None);
        assert_eq!(carve_block(u64::MAX - 8, 0x100, ring, 0x1000), None);
    }

    /// Run 1638's ring (8404 0x71fb0000+0x1b00000, 2404 +0x2f00000, 2004
    /// +0x6400000): with `x380` (2404+0x1200000), `x2f8` (2404+0x2400000)
    /// and two pool objects after kind 3 (2004+0x4980180) carved, the feed
    /// skips the rest and the kernel is asked about the carve-outs only, in
    /// two calls (`x380` ends on `x2f8`'s first page).
    #[test]
    fn the_carved_ring_asks_the_kernel_about_the_carve_outs_only() {
        const RING: u64 = 0x71fb_0000;
        let ring = r(RING, RING + 0xae0_0000);
        let (s2404, s2004) = (RING + 0x1b0_0000, RING + 0x1b0_0000 + 0x2f0_0000);
        let x380 = carve_block(s2404 + 0x120_0000, 0x120_0000 - 0x80, ring, 0x1000).unwrap();
        let x2f8 = carve_block(s2404 + 0x240_0000, 0x30 * 0x4000, ring, 0x1000).unwrap();
        let o1 = carve_block(s2004 + 0x498_0180, 0x30 * 0x1000, ring, 0x1000).unwrap();
        let o2 = carve_block(s2004 + 0x498_0180 + 0x3_0000, 0x30 * 0x1000, ring, 0x1000).unwrap();
        assert_eq!(x380, r(0x74cb_0000, 0x75eb_0000));
        assert_eq!(o1, r(0x7b33_0000, 0x7b36_1000));
        let carve = vec![o2, x2f8, o1, x380];
        let (cover, carved) = carve_cover(&[ring], &carve);
        assert_eq!(
            cover,
            vec![
                r(RING, 0x74cb_0000),
                r(0x75f7_0000, 0x7b33_0000),
                r(0x7b39_1000, RING + 0xae0_0000)
            ]
        );
        assert_eq!(carved, 0x120_0000 + 0xc_0000 + 0x6_1000);
        // What the feed asks the kernel about (`uncovered`, 1 MiB minimum
        // skip, as victory-gpu's plan): the carve-outs, nothing else.
        let ask = uncovered(ring, &cover, 1 << 20, 0x1000);
        assert_eq!(
            ask,
            vec![r(0x74cb_0000, 0x75f7_0000), r(0x7b33_0000, 0x7b39_1000)]
        );
        assert_eq!(ask.iter().map(Range::len).sum::<u64>(), carved);
        // ~19 MiB of the 174 MiB ring.
        assert!(carved < ring.len() / 8);
        // Nothing carved: the whole ring is skipped.
        let (all, none) = carve_cover(&[ring], &[]);
        assert_eq!((all, none), (vec![ring], 0));
        assert!(uncovered(ring, &[ring], 1 << 20, 0x1000).is_empty());
    }

    #[test]
    fn misses_inside_the_carve_are_split_off() {
        let carve = [r(0x2000, 0x3000), r(0x5000, 0x6000)];
        let missed = vec![
            r(0x1000, 0x1004),
            r(0x2010, 0x2020),
            r(0x2ff8, 0x3008),
            r(0x5800, 0x5801),
            r(0x7000, 0x7001),
        ];
        let (kept, carved) = split_carved(missed, &carve);
        assert_eq!(
            kept,
            vec![r(0x1000, 0x1004), r(0x3000, 0x3008), r(0x7000, 0x7001)]
        );
        assert_eq!(
            carved,
            vec![r(0x2010, 0x2020), r(0x2ff8, 0x3000), r(0x5800, 0x5801)]
        );
        let (kept, carved) = split_carved(vec![r(1, 2)], &[]);
        assert_eq!((kept, carved), (vec![r(1, 2)], vec![]));
    }
}
