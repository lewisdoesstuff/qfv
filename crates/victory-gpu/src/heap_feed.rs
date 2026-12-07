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
//! Turn the feed on only after a check run over the same cover shows zero
//! `unfed` and `late` misses.

#![cfg_attr(not(all(windows, feature = "vk")), allow(dead_code))]

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_mem::Range;
use victory_mem::heap_feed::{self as hf, HeapCheck, Hold, MissSorter};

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
    /// The checked region when no cover is given: fed ranges' hull.
    learned: Option<Range>,
    check: Option<HeapCheck>,
    sorter: MissSorter,
    scratch: Vec<Range>,
    held: Vec<Range>,
    c: Counters,
    /// Unfed miss bytes by 16 MiB bucket since the last report.
    unfed_by_16m: std::collections::HashMap<u64, u64>,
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
        tracing::info!(
            ring = format_args!("{base:#x}+{len:#x}"),
            feed = hf::feed_on(),
            check = hf::check_on(),
            hold = hf::hold_drains(),
            cover = %show(&cover),
            "heap feed: ring dirty hub takes the feed"
        );
        Some(FeedState {
            base,
            len,
            hold: Hold::new(hf::hold_drains()),
            cover,
            learned: None,
            check,
            sorter: MissSorter::new(256),
            scratch: Vec::new(),
            held: Vec::new(),
            c: Counters::default(),
            unfed_by_16m: std::collections::HashMap::new(),
        })
    }

    /// Whether the check wants the whole ring at every drain.
    pub(crate) fn wants_full(&self) -> bool {
        self.check.is_some()
    }

    /// Step 1 of a drain over `[f, t)`: which parts to ask the kernel about.
    pub(crate) fn plan(&self, f: u64, t: u64) -> Plan {
        let within = Range { start: f, end: t };
        let skip = hf::feed_on() && self.check.is_none() && hooked() && !self.cover.is_empty();
        let ask = if skip {
            hf::uncovered(within, &self.cover, MIN_SKIP, OS_PAGE)
        } else {
            vec![within]
        };
        Plan {
            ask,
            keep_os_pages: self.check.is_some(),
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
        self.held = self.hold.step(fresh);
        let n = hf::mark_pages(&self.held, self.base, OS_PAGE, pages, desc);
        hf::mark_pages(&self.held, self.base, OS_PAGE, pages, vram);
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
        let rep = chk.check(live, &cands, &region, &self.held);
        self.c.compared += rep.compared;
        self.c.changed += rep.changed;
        self.c.seeded += rep.seeded;
        let sorted = self.sorter.step(&self.held, rep.missed);
        static SHOWN: AtomicU64 = AtomicU64::new(0);
        for (kind, list) in [("late", &sorted.late), ("unfed", &sorted.unfed)] {
            for m in list.iter() {
                if SHOWN.fetch_add(1, Relaxed) < SHOW_MISSES {
                    tracing::warn!(
                        kind,
                        va = format_args!("{:#x}", m.start),
                        len = m.len(),
                        ring_off = format_args!("{:#x}", m.start - self.base),
                        "heap check: MISSED write (changed bytes no fed range covers)"
                    );
                }
            }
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
