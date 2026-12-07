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

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_mem::Range;
use victory_mem::heap_feed::{
    self as hf, AgeHist, HeapCheck, Hold, MissSorter, PageAges, TopMisses,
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
    check_ns: u64,
}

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
        let cover: Vec<Range> = hf::cover_from_env()
            .into_iter()
            .filter_map(|c| {
                c.intersect(&Range {
                    start: base,
                    end: base + len,
                })
            })
            .collect();
        let check = hf::check_on().then(|| HeapCheck::new(base, len, OS_PAGE));
        // Also for the descriptor check: its misses say how long ago the
        // feed named their page (run 1632's `page_fed_drains_ago=-1` was
        // the missing table, not a page never fed).
        let ages = (hf::check_on() || victory_mem::desc_feed::desc_check_on())
            .then(|| PageAges::new(base, len, OS_PAGE));
        tracing::info!(
            ring = format_args!("{base:#x}+{len:#x}"),
            feed = hf::feed_on(),
            check = hf::check_on(),
            hold = hf::hold_drains(),
            cover = %show(&cover),
            cover_pool = hf::cover_pool_from_env(),
            "heap feed: ring dirty hub takes the feed"
        );
        Some(FeedState {
            base,
            len,
            hold: Hold::new(hf::hold_drains()),
            fixed_cover: cover.clone(),
            cover,
            cover_pool: hf::cover_pool_from_env(),
            pool: None,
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

    /// Step 1 of a drain over `[f, t)`: which parts to ask the kernel about.
    pub(crate) fn plan(&mut self, f: u64, t: u64) -> Plan {
        self.follow_pool();
        let within = Range { start: f, end: t };
        // The descriptor verifier needs the kernel's word on the cover too.
        let skip = hf::feed_on()
            && self.check.is_none()
            && !victory_mem::desc_feed::desc_check_on()
            && hooked()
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
        self.cover = self.fixed_cover.clone();
        self.cover.extend(now);
        hf::coalesce(&mut self.cover, 0);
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
        if lost || !hooked() || self.cover.is_empty() {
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
        let region: Vec<Range> = if self.cover.is_empty() {
            self.learned.into_iter().collect()
        } else {
            self.cover.clone()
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
        self.old.extend(rep.old.iter().cloned());
        self.c.compared += rep.compared;
        self.c.changed += rep.changed;
        self.c.seeded += rep.seeded;
        let sorted = self.sorter.step(&self.held, rep.missed);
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
                if SHOWN.fetch_add(1, Relaxed) < SHOW_MISSES {
                    let n = (m.len() as usize).min(hf::OLD_BYTES);
                    let at = (m.start - self.base) as usize;
                    let old = self.old.remove(&m.start).map_or("?".into(), |b| hex(&b));
                    tracing::warn!(
                        kind,
                        va = format_args!("{:#x}", m.start),
                        len = m.len(),
                        ring_off = format_args!("{:#x}", m.start - self.base),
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
            v.sort_by(|a, b| b.1.cmp(&a.1));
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
        tracing::info!(
            hooked = hooked(),
            drains = c.drains,
            lost = c.lost,
            fed = c.fed,
            fed_mb = %mb(c.fed_bytes),
            outside_ring = c.outside,
            fed_pages = c.fed_pages,
            asked_mb = %mb(c.asked_bytes),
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
