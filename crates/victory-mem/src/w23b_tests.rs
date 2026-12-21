//! Wave 23B's tests ([`crate::w23b`]): the fast drain gives the old drain's
//! batch exactly (random worlds and write streams), and loses nothing under
//! concurrent recording; the flat page and texture look-ups answer as the
//! old ones; the sequential run-open opens what it should and nothing it
//! must not, and every unit it opens is pushed and re-armed.

use crate::engine::{Engine, Protector, Touch};
use crate::guard::{GuardOp, GuardTable, Hit, Protect, UNIT};
use crate::log::{Drained, Producer, WriteLog};
use crate::page::{Backing, PageTable};
use crate::table::RangeTable;
use crate::texidx::TextureIndex;
use crate::{ArenaId, Class, Home, Kind, PAGE, PhysPage, PhysRange, Range, SectionId, TextureId};
use std::sync::{Arc, Mutex};

/// A small deterministic generator (xorshift64*).
pub(crate) struct Rng(pub(crate) u64);
impl Rng {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    pub(crate) fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
    pub(crate) fn chance(&mut self, pct: u64) -> bool {
        self.below(100) < pct
    }
}

pub(crate) const POOL: Range = Range::new(1 << 34, 1 << 28);
const POOL_PAGES: u64 = (1 << 28) / PAGE;
const CLASS_A: Range = Range::new(0x1_0000_0000, 0x40_0000);
const CLASS_C: Range = Range::new(0x2_0000_0000, 0x40_0000);

pub(crate) fn ph(section: u32, page: u32) -> PhysPage {
    PhysPage {
        section: SectionId(section),
        page,
    }
}

pub(crate) struct World {
    pub(crate) ranges: RangeTable,
    pub(crate) pages: PageTable,
    pub(crate) tex: TextureIndex,
}

/// A random world from `seed`: classes A and C, the class B pool split in
/// several homes of different arenas (with gaps: homeless writes), physical
/// pages of a few sections mapped at one to three addresses, some backed,
/// and textures over all three classes (some spanning regions).
pub(crate) fn world(seed: u64, textures: bool) -> World {
    let mut rng = Rng(seed | 1);
    let mut ranges = RangeTable::new();
    let h = |class, kind, arena| Home {
        class,
        kind,
        arena: ArenaId(arena),
        offset: 0,
    };
    ranges
        .insert(CLASS_A, h(Class::InPlace, Kind::PcCached, 1))
        .unwrap();
    ranges
        .insert(CLASS_C, h(Class::CardArena, Kind::CardMapped, 2))
        .unwrap();
    // Class B homes: 8 slices of the pool, arenas 10.., each with a hole at
    // its end.
    let slice = POOL.len() / 8;
    for k in 0..8u64 {
        let start = POOL.start + k * slice;
        let len = slice - (k % 3) * PAGE;
        ranges
            .insert(
                Range::new(start, len),
                h(Class::Section, Kind::CardOnly, 10 + k as u32),
            )
            .unwrap();
    }
    let pages = PageTable::new(POOL);
    // ~300 physical pages over 3 sections, at 1-3 addresses each (some
    // contiguous runs of virtual pages, as views are).
    let mut va_page = 0u64;
    for s in 1..=3u32 {
        for p in 0..100u32 {
            let phys = ph(s, p);
            let n = 1 + rng.below(3);
            for i in 0..n {
                let va = if i == 0 {
                    va_page += 1 + rng.below(2);
                    va_page
                } else {
                    rng.below(POOL_PAGES)
                };
                pages.map(POOL.start + (va % POOL_PAGES) * PAGE, phys);
            }
            if rng.chance(70) {
                pages.set_backing(phys, Backing { block: s, page: p });
            }
        }
    }
    pages.take_binds();
    let tex = TextureIndex::new();
    if textures {
        for t in 0..200u32 {
            let base = match t % 3 {
                0 => CLASS_A,
                1 => CLASS_C,
                _ => Range::new(POOL.start, va_page * PAGE + PAGE),
            };
            let start = base.start + rng.below(base.len());
            let big = rng.chance(20);
            let len = 1 + rng.below(if big { 4 * PAGE } else { PAGE / 2 });
            let end = (start + len).min(base.end);
            tex.watch(TextureId(t), Range { start, end });
        }
    }
    World { ranges, pages, tex }
}

/// One random write: a title range (`record`) or physical runs
/// (`record_phys`), with a producer of either exactness.
#[derive(Clone)]
pub(crate) enum W {
    Virt(Range, Producer),
    Phys(Vec<PhysRange>, Producer),
}

fn producer(rng: &mut Rng) -> Producer {
    match rng.below(4) {
        0 => Producer::Guard,
        1 => Producer::Hle,
        2 => Producer::DirectStorage,
        _ => Producer::XmemUnmap,
    }
}

pub(crate) fn writes(seed: u64, n: usize, mapped_pages: u64) -> Vec<W> {
    let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let mut out = Vec::with_capacity(n);
    let mut last: Option<(u64, u64)> = None;
    for _ in 0..n {
        let p = producer(&mut rng);
        match rng.below(10) {
            // Class B title stores: often next to the last one (a stream).
            0..=4 => {
                let start = match last {
                    Some((s, l)) if rng.chance(50) => s + l + rng.below(2) * rng.below(64),
                    _ => POOL.start + rng.below(mapped_pages * PAGE + 4 * PAGE),
                };
                let big = rng.chance(10);
                let len = 1 + rng.below(if big { 3 * PAGE } else { 512 });
                last = Some((start, len));
                out.push(W::Virt(Range::new(start, len), p));
            }
            5 => {
                let start = CLASS_A.start + rng.below(CLASS_A.len() - 0x2000);
                out.push(W::Virt(Range::new(start, 1 + rng.below(0x2000)), p));
            }
            6 => {
                let start = CLASS_C.start + rng.below(CLASS_C.len() - 0x2000);
                out.push(W::Virt(Range::new(start, 1 + rng.below(0x2000)), p));
            }
            // Homeless.
            7 => out.push(W::Virt(
                Range::new(0x9_0000_0000 + rng.below(1 << 20), 64),
                p,
            )),
            _ => {
                let k = 1 + rng.below(3);
                let runs = (0..k)
                    .map(|_| {
                        let unit = rng.below(16) as u32;
                        let n = 1 + rng.below(16 - u64::from(unit)) as u32;
                        PhysRange {
                            page: ph(1 + rng.below(3) as u32, rng.below(110) as u32),
                            offset: unit * UNIT + rng.below(2) as u32 * 8,
                            len: n * UNIT - rng.below(2) as u32 * 8,
                        }
                    })
                    .collect();
                out.push(W::Phys(runs, p));
            }
        }
    }
    out
}

pub(crate) fn record(w: &World, log: &WriteLog, x: &W) -> u64 {
    match x {
        W::Virt(r, p) => log.record(&w.ranges, &w.pages, *r, *p),
        W::Phys(runs, p) => log.record_phys(runs, *p),
    }
}

pub(crate) fn same(a: &Drained, b: &Drained, ctx: &str) {
    assert_eq!(a.pushes, b.pushes, "pushes differ: {ctx}");
    assert_eq!(
        a.dirty_textures, b.dirty_textures,
        "dirty textures differ: {ctx}"
    );
    assert_eq!(a.homeless, b.homeless, "homeless differ: {ctx}");
    assert_eq!(a.upto, b.upto, "upto differs: {ctx}");
}

/// The fast drain's batch is the old drain's, exactly, over random worlds
/// and write streams drained at random points (with and without textures),
/// and so are the arenas' written-bytes counters.
#[test]
fn w23b_fast_drain_is_the_old_drain_exactly() {
    // Not vacuous: the batches have pushes of both exactnesses, pages with
    // several runs, dirty textures and homeless writes.
    let (mut pushes, mut inexact, mut multi, mut dirty, mut homeless) = (0, 0, 0, 0, 0);
    for seed in 1..=40u64 {
        let textures = seed % 4 != 0;
        let (wa, wb) = (world(seed, textures), world(seed, textures));
        let (la, lb) = (WriteLog::new(), WriteLog::new());
        let ws = writes(seed, 400 + (seed as usize % 7) * 150, 300);
        let mut rng = Rng(seed * 7 + 3);
        let mut drains = 0;
        for (i, x) in ws.iter().enumerate() {
            assert_eq!(record(&wa, &la, x), record(&wb, &lb, x));
            if rng.chance(3) || i + 1 == ws.len() {
                let a = la.drain_as(&wa.ranges, &wa.pages, &wa.tex, false);
                let b = lb.drain_as(&wb.ranges, &wb.pages, &wb.tex, true);
                same(&a, &b, &format!("seed {seed} at write {i}"));
                drains += 1;
                pushes += b.pushes.len();
                inexact += b.pushes.iter().filter(|(_, e)| !e).count();
                multi += b
                    .pushes
                    .windows(2)
                    .filter(|w| w[0].0.page == w[1].0.page)
                    .count();
                dirty += b.dirty_textures.len();
                homeless += b.homeless.len();
            }
        }
        assert!(drains > 1);
        assert_eq!(
            wa.ranges.all_counters(),
            wb.ranges.all_counters(),
            "arena counters, seed {seed}"
        );
        // Empty logs drain the same too.
        let a = la.drain_as(&wa.ranges, &wa.pages, &wa.tex, false);
        let b = lb.drain_as(&wb.ranges, &wb.pages, &wb.tex, true);
        same(&a, &b, "empty");
        assert!(b.pushes.is_empty() && b.dirty_textures.is_empty());
    }
    assert!(
        pushes > 1000 && inexact > 100 && multi > 100,
        "{pushes} {inexact} {multi}"
    );
    assert!(dirty > 1000 && homeless > 100, "{dirty} {homeless}");
}

/// The two paths alternating on one log (the A/B flips by lap) give the
/// same batches as the old path alone.
#[test]
fn w23b_alternating_drains_on_one_log_are_the_old_drains() {
    for seed in 100..=110u64 {
        let (wa, wb) = (world(seed, true), world(seed, true));
        let (la, lb) = (WriteLog::new(), WriteLog::new());
        for (i, x) in writes(seed, 900, 300).iter().enumerate() {
            record(&wa, &la, x);
            record(&wb, &lb, x);
            if i % 37 == 36 {
                let a = la.drain_as(&wa.ranges, &wa.pages, &wa.tex, false);
                let b = lb.drain_as(&wb.ranges, &wb.pages, &wb.tex, (i / 37) % 2 == 0);
                same(&a, &b, &format!("seed {seed} at {i}"));
            }
        }
    }
}

/// Threads record while another drains (fast path) all the time: every
/// write numbered up to a drain's `upto` is covered by the pushes of that
/// drain and the ones before it, and every byte written is pushed once the
/// last drain is done.
#[test]
fn w23b_fast_drain_loses_no_write_under_concurrent_records() {
    const THREADS: u32 = 4;
    const PER: u32 = 3000;
    let pages = Arc::new(PageTable::new(POOL));
    for s in 1..=THREADS {
        for p in 0..8u32 {
            pages.map(
                POOL.start + (u64::from(s) * 64 + u64::from(p)) * PAGE,
                ph(s, p),
            );
            pages.set_backing(ph(s, p), Backing { block: s, page: p });
        }
    }
    pages.take_binds();
    let ranges = Arc::new(RangeTable::new());
    let tex = Arc::new(TextureIndex::new());
    let log = Arc::new(WriteLog::new());
    let done = Arc::new(std::sync::atomic::AtomicU32::new(0));
    // (seq, run) of every write.
    let all: Arc<Mutex<Vec<(u64, PhysRange)>>> = Arc::new(Mutex::new(Vec::new()));
    let mut hs = Vec::new();
    for t in 1..=THREADS {
        let (log, done, all) = (log.clone(), done.clone(), all.clone());
        hs.push(std::thread::spawn(move || {
            let mut rng = Rng(u64::from(t) * 0x1234_5679);
            let mut mine = Vec::with_capacity(PER as usize);
            for _ in 0..PER {
                let off = rng.below(PAGE - 64) as u32;
                let run = PhysRange {
                    page: ph(t, rng.below(8) as u32),
                    offset: off,
                    len: 1 + rng.below(64) as u32,
                };
                let p = if rng.chance(50) {
                    Producer::Hle
                } else {
                    Producer::Guard
                };
                let seq = log.record_phys(&[run], p);
                mine.push((seq, run));
            }
            all.lock().unwrap().extend(mine);
            done.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }));
    }
    let mut batches: Vec<Drained> = Vec::new();
    while done.load(std::sync::atomic::Ordering::SeqCst) < THREADS {
        batches.push(log.drain_as(&ranges, &pages, &tex, true));
        std::thread::yield_now();
    }
    for h in hs {
        h.join().unwrap();
    }
    batches.push(log.drain_as(&ranges, &pages, &tex, true));
    let all = all.lock().unwrap().clone();
    assert_eq!(all.len(), (THREADS * PER) as usize);
    // Bytes pushed so far, per page (a byte map: 8 pages a thread).
    let mut pushed: std::collections::HashMap<PhysPage, Vec<bool>> = Default::default();
    let covered = |pushed: &std::collections::HashMap<PhysPage, Vec<bool>>, r: &PhysRange| {
        pushed
            .get(&r.page)
            .is_some_and(|m| (r.offset..r.offset + r.len).all(|b| m[b as usize]))
    };
    for b in &batches {
        for (r, _) in &b.pushes {
            let m = pushed
                .entry(r.page)
                .or_insert_with(|| vec![false; PAGE as usize]);
            for x in r.offset..r.offset + r.len {
                m[x as usize] = true;
            }
        }
        for (seq, r) in all.iter().filter(|(s, _)| *s <= b.upto) {
            assert!(
                covered(&pushed, r),
                "write {seq} ({r:?}) <= upto {} lost",
                b.upto
            );
        }
    }
    for (seq, r) in &all {
        assert!(covered(&pushed, r), "write {seq} never pushed");
    }
    // And nothing was pushed that no write named.
    let mut named: std::collections::HashMap<PhysPage, Vec<bool>> = Default::default();
    for (_, r) in &all {
        let m = named
            .entry(r.page)
            .or_insert_with(|| vec![false; PAGE as usize]);
        for x in r.offset..r.offset + r.len {
            m[x as usize] = true;
        }
    }
    for (p, m) in &pushed {
        for (i, &b) in m.iter().enumerate() {
            assert!(!b || named[p][i], "byte {i} of {p:?} pushed, never written");
        }
    }
}

/// The flat backing-and-aliases look-up answers as the per-page one.
#[test]
fn w23b_flat_backed_and_aliases_is_the_old_lookup() {
    for seed in 1..=10u64 {
        let w = world(seed, false);
        let mut rng = Rng(seed);
        let mut pages: Vec<PhysPage> = (0..500)
            .map(|_| ph(1 + rng.below(4) as u32, rng.below(120) as u32))
            .collect();
        pages.sort_unstable();
        pages.dedup();
        let need: Vec<bool> = pages.iter().map(|_| rng.chance(60)).collect();
        let old = w.pages.backed_and_aliases(&pages, &need);
        let (mut backed, mut aliases, mut ends) = (vec![true; 3], vec![7u64; 5], vec![1u32]);
        w.pages
            .backed_and_aliases_flat(&pages, &need, &mut backed, &mut aliases, &mut ends);
        assert_eq!(backed.len(), pages.len());
        assert_eq!(ends.len(), pages.len());
        let mut at = 0usize;
        for (i, (b, list)) in old.iter().enumerate() {
            assert_eq!(backed[i], *b);
            assert_eq!(&aliases[at..ends[i] as usize], &list[..], "page {i}");
            at = ends[i] as usize;
        }
        assert_eq!(at, aliases.len());
    }
}

/// The texture look-up with the bucket kept answers as the old one, for
/// sorted, unsorted, empty and region-spanning ranges.
#[test]
fn w23b_over_many_sorted_is_over_many() {
    for seed in 1..=10u64 {
        let w = world(seed, true);
        let mut rng = Rng(seed + 99);
        let mut ranges: Vec<Range> = (0..2000)
            .map(|_| {
                let base = match rng.below(3) {
                    0 => CLASS_A,
                    1 => CLASS_C,
                    _ => Range::new(POOL.start, 400 * PAGE),
                };
                let start = base.start + rng.below(base.len());
                let big = rng.chance(10);
                let len = rng.below(if big { 3 * PAGE } else { 0x800 });
                Range::new(start, len)
            })
            .collect();
        assert_eq!(w.tex.over_many(&ranges), w.tex.over_many_sorted(&ranges));
        crate::log::union_ranges(&mut ranges);
        assert_eq!(w.tex.over_many(&ranges), w.tex.over_many_sorted(&ranges));
        assert!(w.tex.over_many_sorted(&[]).is_empty());
    }
    assert!(
        TextureIndex::new()
            .over_many_sorted(&[Range::new(0, 1)])
            .is_empty()
    );
}

// ---- the sequential run-open ------------------------------------------------

fn pg(page: u32) -> PhysPage {
    ph(1, page)
}

/// A table with pages `0..n` backed and armed whole, frames on, Wave 23B
/// forced `on`.
fn table(n: u32, on: bool) -> GuardTable {
    let g = GuardTable::new();
    g.force_w23b(on);
    g.set_frame(1);
    let pages: Vec<PhysPage> = (0..n).map(pg).collect();
    g.after_push(&pages, &[]);
    g
}

fn opened(h: Hit) -> u16 {
    match h {
        Hit::Opened(op) => {
            assert_eq!(op.to, Protect::Open);
            // One contiguous run (the engine logs it as one).
            let m = op.units as u32;
            let run = m >> m.trailing_zeros();
            assert_eq!(run & (run + 1), 0, "{:#x} is not one run", op.units);
            op.units
        }
        other => panic!("not opened: {other:?}"),
    }
}

fn armed(g: &GuardTable, page: u32) -> u16 {
    g.tracked_units(pg(page)).expect("tracked").1
}

/// A store stream through a page: the first fault opens its unit, the
/// second (its unit's neighbour faulted this frame) opens the rest of the
/// page. Off: one unit a fault, as before.
#[test]
fn w23b_a_store_stream_opens_the_rest_of_the_page_at_its_second_fault() {
    let g = table(1, true);
    assert_eq!(opened(g.on_touch(pg(0), 0x0010, true)), 1);
    assert_eq!(opened(g.on_touch(pg(0), 0x1000, true)), 0xfffe);
    assert_eq!(armed(&g, 0), 0, "nothing of the page is armed");
    assert_eq!(g.counters().write_faults, 2);

    let g = table(1, false);
    for u in 0..16u32 {
        assert_eq!(opened(g.on_touch(pg(0), u * UNIT, true)), 1 << u);
    }
    assert_eq!(g.counters().write_faults, 16);
}

/// A stream that goes on into the next page opens all of it at its first
/// fault there; a stream that went by in an earlier frame does not count.
#[test]
fn w23b_a_stream_into_the_next_page_opens_it_whole_at_once() {
    let g = table(3, true);
    opened(g.on_touch(pg(0), 14 * UNIT, true));
    assert_eq!(opened(g.on_touch(pg(0), 15 * UNIT, true)), 1 << 15);
    assert_eq!(opened(g.on_touch(pg(1), 0, true)), 0xffff);
    // Run-opened (not faulted) units carry the stream on too.
    opened(g.on_touch(pg(1), 0, true));
    assert_eq!(opened(g.on_touch(pg(2), 0, true)), 0xffff);

    // A new frame: last frame's stream is history.
    let g = table(2, true);
    opened(g.on_touch(pg(0), 15 * UNIT, true));
    g.set_frame(2);
    g.after_push(&[], &[]);
    assert_eq!(opened(g.on_touch(pg(1), 0, true)), 1);
    // ... and inside a page too.
    let g = table(1, true);
    opened(g.on_touch(pg(0), 3 * UNIT, true));
    g.set_frame(2);
    g.after_push(
        &[],
        &[PhysRange {
            page: pg(0),
            offset: 3 * UNIT,
            len: UNIT,
        }],
    );
    assert_eq!(armed(&g, 0), 0xffff);
    assert_eq!(opened(g.on_touch(pg(0), 4 * UNIT, true)), 1 << 4);
}

/// A descending stream opens the units before the fault.
#[test]
fn w23b_a_descending_stream_opens_the_units_before() {
    let g = table(1, true);
    assert_eq!(opened(g.on_touch(pg(0), 9 * UNIT, true)), 1 << 9);
    assert_eq!(opened(g.on_touch(pg(0), 8 * UNIT, true)), 0x01ff);
}

/// Scattered stores (no neighbour faulted) open one unit each.
#[test]
fn w23b_scattered_stores_open_one_unit_each() {
    let g = table(1, true);
    for u in [0u32, 2, 4, 6, 8, 10, 12, 14] {
        assert_eq!(opened(g.on_touch(pg(0), u * UNIT + 8, true)), 1 << u);
    }
    assert_eq!(armed(&g, 0), 0xaaaa);
}

/// The run-open stops at an open unit and never opens a final, final-
/// pending, hot or probing unit.
#[test]
fn w23b_the_run_open_stops_at_units_other_rules_keep_armed() {
    // An open unit (unit 6) ends the run.
    let g = table(1, true);
    opened(g.on_touch(pg(0), 6 * UNIT, true));
    opened(g.on_touch(pg(0), 2 * UNIT, true));
    assert_eq!(opened(g.on_touch(pg(0), 3 * UNIT, true)), 0b0011_1000);

    // A final-pending unit (unit 9) ends it.
    let g = table(1, true);
    g.mark_final_pending(&[PhysRange {
        page: pg(0),
        offset: 9 * UNIT,
        len: UNIT,
    }]);
    opened(g.on_touch(pg(0), 4 * UNIT, true));
    assert_eq!(opened(g.on_touch(pg(0), 5 * UNIT, true)), 0b1_1110_0000);
    assert_ne!(
        armed(&g, 0) & (1 << 9),
        0,
        "the final-pending unit stays armed"
    );

    // A hot unit being probed (armed again for its re-check) ends it.
    let g = GuardTable::new();
    g.force_w23b(true);
    g.force_keep_open(false);
    g.after_push(&[pg(0)], &[]);
    let u12 = PhysRange {
        page: pg(0),
        offset: 12 * UNIT,
        len: UNIT,
    };
    // Twice in the window: hot at its push (open, not re-armed).
    g.after_push(&[], &[]);
    opened(g.on_touch(pg(0), 12 * UNIT, true));
    g.after_push(&[], &[u12]);
    opened(g.on_touch(pg(0), 12 * UNIT, true));
    g.after_push(&[], &[u12]);
    assert_eq!(armed(&g, 0) & (1 << 12), 0, "hot: open");
    // Age it to its probe (re-armed, probing).
    for _ in 0..crate::guard::HOT_RECHECK + 1 {
        g.after_push(&[], &[]);
        if armed(&g, 0) & (1 << 12) != 0 {
            break;
        }
    }
    assert_ne!(armed(&g, 0) & (1 << 12), 0, "probing: armed");
    opened(g.on_touch(pg(0), 10 * UNIT, true));
    assert_eq!(opened(g.on_touch(pg(0), 11 * UNIT, true)), 1 << 11);
    assert_ne!(armed(&g, 0) & (1 << 12), 0, "the probe stays armed");
}

/// A page in a CPU watch: a store into an unwatched unit of it (the card
/// path) never run-opens a watched unit.
#[test]
fn w23b_the_run_open_never_opens_a_watched_unit() {
    let pages = PageTable::new(POOL);
    pages.map(POOL.start, pg(0));
    let g = table(1, true);
    // Units 8.. of page 0 watched.
    let (_id, ops) = g.watch_add(
        Range::new(POOL.start + 8 * u64::from(UNIT), 8 * u64::from(UNIT)),
        &pages,
    );
    let _ = ops;
    opened(g.on_touch(pg(0), 5 * UNIT, true));
    assert_eq!(opened(g.on_touch(pg(0), 6 * UNIT, true)), 0b1100_0000);
    assert_eq!(armed(&g, 0) & 0xff00, 0xff00, "watched units stay armed");
}

/// A fake OS for the engine: every op applied, per unit.
#[derive(Default)]
struct Os(Mutex<std::collections::HashMap<(PhysPage, u32), Protect>>);
struct P(Arc<Os>);
impl Protector for P {
    fn protect(&self, ops: &[GuardOp]) {
        let mut m = self.0.0.lock().unwrap();
        for op in ops {
            for u in 0..16u32 {
                if op.units & (1 << u) != 0 {
                    m.insert((op.page, u), op.to);
                }
            }
        }
    }
}

/// Through the engine: a stream's run-opened units are logged with the
/// faulting one, so the next submission pushes all of them (nothing written
/// through them is missed) and arms them again; the OS ends where the table
/// says.
#[test]
fn w23b_run_opened_units_are_pushed_and_armed_again() {
    let e = Engine::new(POOL);
    e.edit_ranges(|t| {
        t.insert(
            POOL,
            Home {
                class: Class::Section,
                kind: Kind::CardOnly,
                arena: ArenaId(1),
                offset: 0,
            },
        )
        .unwrap()
    });
    e.guards.force_w23b(true);
    let os = Arc::new(Os::default());
    e.set_protector(Box::new(P(os.clone())));
    e.map(POOL.start, pg(0));
    e.map(POOL.start + PAGE, pg(1));
    let plan = e.begin_submission(1, &[Range::new(POOL.start, 2 * PAGE)]);
    e.backed(pg(0), Backing { block: 0, page: 0 });
    e.backed(pg(1), Backing { block: 0, page: 1 });
    e.arm(&plan);
    e.take_binds();
    let os_units = |p: PhysPage| -> u16 {
        let m = os.0.lock().unwrap();
        (0..16u32).fold(0u16, |acc, u| {
            acc | (u16::from(m.get(&(p, u)) == Some(&Protect::WriteGuard)) << u)
        })
    };
    assert_eq!(os_units(pg(0)), 0xffff);
    assert!(matches!(
        e.on_touch(pg(0), 2 * UNIT, true),
        Touch::Opened(_)
    ));
    assert!(matches!(
        e.on_touch(pg(0), 3 * UNIT, true),
        Touch::Opened(_)
    ));
    assert!(matches!(e.on_touch(pg(1), 0, true), Touch::Opened(_)));
    assert_eq!(os_units(pg(0)), 0b11, "units 2.. open in the OS");
    assert_eq!(os_units(pg(1)), 0, "the next page open whole");
    let plan = e.begin_submission(2, &[]);
    assert_eq!(
        plan.push.runs,
        vec![
            PhysRange {
                page: pg(0),
                offset: 2 * UNIT,
                len: 14 * UNIT,
            },
            PhysRange {
                page: pg(1),
                offset: 0,
                len: PAGE as u32,
            },
        ]
    );
    e.arm(&plan);
    assert_eq!(os_units(pg(0)), 0xffff, "armed again");
    assert_eq!(os_units(pg(1)), 0xffff);
    assert_eq!(e.guards.tracked_units(pg(0)).unwrap().1, 0xffff);
    assert_eq!(e.guards.counters().write_faults, 3);
}

/// Many threads fault on the same pages at once (some streaming, some
/// scattered) while the submitting thread pushes and arms: every unit a
/// fault opened (run-opened ones included) was pushed afterwards.
#[test]
fn w23b_concurrent_faults_and_arms_push_every_opened_unit() {
    let e = Arc::new(Engine::new(POOL));
    e.edit_ranges(|t| {
        t.insert(
            POOL,
            Home {
                class: Class::Section,
                kind: Kind::CardOnly,
                arena: ArenaId(1),
                offset: 0,
            },
        )
        .unwrap()
    });
    e.guards.force_w23b(true);
    let os = Arc::new(Os::default());
    e.set_protector(Box::new(P(os.clone())));
    const N: u32 = 16;
    for p in 0..N {
        e.map(POOL.start + u64::from(p) * PAGE, pg(p));
    }
    let plan = e.begin_submission(1, &[Range::new(POOL.start, u64::from(N) * PAGE)]);
    for p in 0..N {
        e.backed(pg(p), Backing { block: 0, page: p });
    }
    e.arm(&plan);
    e.take_binds();
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let ready = Arc::new(std::sync::Barrier::new(5));
    // Every unit any fault opened (page, unit), and every unit pushed.
    let faulted: Arc<Mutex<Vec<(PhysPage, u16)>>> = Arc::new(Mutex::new(Vec::new()));
    let mut hs = Vec::new();
    for t in 0..4u64 {
        let (e, os, stop, ready, faulted) = (
            e.clone(),
            os.clone(),
            stop.clone(),
            ready.clone(),
            faulted.clone(),
        );
        hs.push(std::thread::spawn(move || {
            ready.wait();
            let mut rng = Rng(t * 77 + 5);
            let mut n = 0;
            while !stop.load(std::sync::atomic::Ordering::Relaxed) && n < 4000 {
                n += 1;
                let p = pg(rng.below(u64::from(N)) as u32);
                let first = rng.below(16) as u32;
                let len = if t % 2 == 0 {
                    1 + rng.below(16 - u64::from(first)) as u32
                } else {
                    1
                };
                for u in first..first + len {
                    // A store: faults only if the OS has the unit guarded.
                    let guarded = os.0.lock().unwrap().get(&(p, u)) == Some(&Protect::WriteGuard);
                    if guarded && let Touch::Opened(op) = e.on_touch(p, u * UNIT, true) {
                        faulted.lock().unwrap().push((p, op.units));
                    }
                }
            }
        }));
    }
    ready.wait();
    let mut pushed: std::collections::HashMap<PhysPage, u16> = Default::default();
    for f in 2..200u32 {
        let plan = e.begin_submission(f, &[]);
        for r in &plan.push.runs {
            *pushed.entry(r.page).or_default() |= crate::guard::unit_mask(r.offset, r.len);
        }
        e.arm(&plan);
    }
    // Under heavy parallel test load the main loop can outrun the workers;
    // yield briefly so at least one worker fault is observed before stopping.
    for _ in 0..1000 {
        if !faulted.lock().unwrap().is_empty() {
            break;
        }
        std::thread::yield_now();
    }
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    for h in hs {
        h.join().unwrap();
    }
    // Drain what the last faults logged.
    for f in 200..203u32 {
        let plan = e.begin_submission(f, &[]);
        for r in &plan.push.runs {
            *pushed.entry(r.page).or_default() |= crate::guard::unit_mask(r.offset, r.len);
        }
        e.arm(&plan);
    }
    let faulted = faulted.lock().unwrap();
    assert!(!faulted.is_empty());
    for (p, units) in faulted.iter() {
        assert_eq!(
            pushed.get(p).copied().unwrap_or(0) & units,
            *units,
            "opened units of {p:?} never pushed"
        );
    }
    for p in 0..N {
        let (prot, _) = e.guards.tracked_units(pg(p)).unwrap();
        assert_eq!(prot, Protect::WriteGuard);
    }
}
