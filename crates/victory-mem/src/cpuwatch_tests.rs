//! Tests of the CPU watches (WP-M19): `Engine::watch_cpu`, `take_cpu_writes`,
//! `unwatch_cpu`, with a fake OS (one protection per unit) and fake title
//! memory, so they run on any host. The real views and real faults are
//! tested in xmem (victory-hle, Windows).
//!
//! The fake title thread ([`Env::write`]) does what the CPU does: a store to
//! a unit that is open lands in memory; a store to a guarded one faults into
//! `Engine::on_touch` first. The check and the store happen under the fake
//! OS's lock, and so do the protector's changes, so "a store lands before or
//! after a protection change" is atomic as it is on a real CPU.

use crate::engine::{CpuWatch, Engine, PageBytes, Protector, Touch};
use crate::guard::{GuardOp, Protect, UNIT};
use crate::sync::{Arc, Mutex};
use crate::{
    ArenaId, Backing, Class, GpuEpoch, Home, Kind, PAGE, PhysPage, Range, SectionId, TextureId,
};
use std::collections::HashMap;
use std::ptr::NonNull;

const A: u64 = 1 << 34;
const POOL_PAGES: u64 = 64;
/// Pages of fake title memory (section 1, pages 0..MEM_PAGES).
const MEM_PAGES: usize = 8;
const U: u64 = UNIT as u64;

fn pg(page: u32) -> PhysPage {
    PhysPage {
        section: SectionId(1),
        page,
    }
}

/// The fake OS: each unit's protection (absent = open).
#[derive(Default)]
struct Os {
    units: Mutex<HashMap<(PhysPage, u32), Protect>>,
    /// Runs before each op is applied: a store that lands just before the
    /// protection does.
    before: Mutex<Option<Box<dyn Fn(&GuardOp) + Send>>>,
    calls: Mutex<u64>,
    /// `Protector::protect` calls with at least one op.
    protects: Mutex<u64>,
    /// Apply `guard::fold_ops` of each call's ops in reverse order, as a
    /// protector that reorders them (xmem sorts by address) may.
    reorder: Mutex<bool>,
}

impl Os {
    fn unit(&self, page: PhysPage, u: u32) -> Protect {
        *self
            .units
            .lock()
            .unwrap()
            .get(&(page, u))
            .unwrap_or(&Protect::Open)
    }
    fn all(&self, page: PhysPage, to: Protect) -> bool {
        (0..16).all(|u| self.unit(page, u) == to)
    }
}

struct P(Arc<Os>);
impl Protector for P {
    fn protect(&self, ops: &[GuardOp]) {
        if !ops.is_empty() {
            *self.0.protects.lock().unwrap() += 1;
        }
        let folded: Vec<GuardOp>;
        let ops = if *self.0.reorder.lock().unwrap() {
            folded = crate::guard::fold_ops(ops).iter().rev().copied().collect();
            &folded[..]
        } else {
            ops
        };
        for op in ops {
            if let Some(f) = &*self.0.before.lock().unwrap() {
                f(op);
            }
            *self.0.calls.lock().unwrap() += 1;
            let mut units = self.0.units.lock().unwrap();
            for u in 0..16u32 {
                if op.units & (1 << u) != 0 {
                    units.insert((op.page, u), op.to);
                }
            }
        }
    }
}

/// Fake title memory: `MEM_PAGES` pages of section 1.
struct Mem {
    ptr: *mut u8,
}
// SAFETY: a plain heap block; the tests' threads write it as title threads do.
unsafe impl Send for Mem {}
unsafe impl Sync for Mem {}
impl Mem {
    fn new() -> Mem {
        let v = vec![0u8; MEM_PAGES * PAGE as usize].into_boxed_slice();
        Mem {
            ptr: Box::into_raw(v).cast::<u8>(),
        }
    }
    fn at(&self, page: PhysPage, offset: u32) -> *mut u8 {
        assert!(page.section == SectionId(1) && (page.page as usize) < MEM_PAGES);
        // SAFETY: inside the block.
        unsafe {
            self.ptr
                .add(page.page as usize * PAGE as usize + offset as usize)
        }
    }
    fn write(&self, page: PhysPage, offset: u32, bytes: &[u8]) {
        // SAFETY: inside the page (the tests keep a write inside its unit).
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.at(page, offset), bytes.len()) }
    }
    #[cfg_attr(not(loom), allow(dead_code))]
    fn read(&self, page: PhysPage, offset: u32, len: usize) -> Vec<u8> {
        let mut v = vec![0u8; len];
        // SAFETY: inside the page.
        unsafe { std::ptr::copy_nonoverlapping(self.at(page, offset), v.as_mut_ptr(), len) };
        v
    }
}
impl Drop for Mem {
    fn drop(&mut self) {
        // SAFETY: made by `Box::into_raw` of this length in `new`.
        drop(unsafe {
            Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                self.ptr,
                MEM_PAGES * PAGE as usize,
            ))
        });
    }
}

struct Bytes(Arc<Mem>);
impl PageBytes for Bytes {
    fn with(&self, pages: &[PhysPage], f: &mut dyn FnMut(&[Option<NonNull<u8>>])) {
        let v: Vec<_> = pages
            .iter()
            .map(|p| {
                (p.section == SectionId(1) && (p.page as usize) < MEM_PAGES)
                    .then(|| NonNull::new(self.0.at(*p, 0)).unwrap())
            })
            .collect();
        f(&v)
    }
    fn alias(&self, p: PhysPage) -> Option<NonNull<u8>> {
        (p.section == SectionId(1) && (p.page as usize) < MEM_PAGES)
            .then(|| NonNull::new(self.0.at(p, 0)).unwrap())
    }
}

struct Env {
    e: Arc<Engine>,
    os: Arc<Os>,
    mem: Arc<Mem>,
}

/// An engine with a protector and page bytes, and pages 0..MEM_PAGES of
/// section 1 mapped at `A + k * PAGE`.
fn env_with(bytes: bool) -> Env {
    let e = Arc::new(Engine::new(Range::new(A, POOL_PAGES * PAGE)));
    let os = Arc::new(Os::default());
    let mem = Arc::new(Mem::new());
    e.set_protector(Box::new(P(os.clone())));
    if bytes {
        e.set_page_bytes(Box::new(Bytes(mem.clone())));
    }
    for k in 0..MEM_PAGES as u64 {
        e.map(A + k * PAGE, pg(k as u32));
    }
    Env { e, os, mem }
}

fn env() -> Env {
    env_with(true)
}

/// A title store of `bytes` at `va` (inside one unit).
fn store(e: &Engine, os: &Os, mem: &Mem, va: u64, bytes: &[u8]) {
    let base = va & !(PAGE - 1);
    let page = e.pages.phys_at(base).expect("mapped");
    let off = (va - base) as u32;
    assert!(u64::from(off) % U + bytes.len() as u64 <= U);
    let unit = off / UNIT;
    for _ in 0..4 {
        {
            let units = os.units.lock().unwrap();
            if units.get(&(page, unit)).copied().unwrap_or(Protect::Open) == Protect::Open {
                mem.write(page, off, bytes);
                return;
            }
        }
        match e.on_touch(page, off, true) {
            Touch::NotOurs => panic!("a store at {va:#x} faulted and was not ours"),
            _ => {}
        }
    }
    panic!("a store at {va:#x} faulted four times");
}

impl Env {
    /// Title address of unit `u` of mapped page `k`.
    fn va(&self, k: u64, u: u64) -> u64 {
        A + k * PAGE + u * U
    }
    fn write(&self, va: u64, bytes: &[u8]) {
        store(&self.e, &self.os, &self.mem, va, bytes)
    }
    fn take(&self, w: CpuWatch) -> Vec<Range> {
        let mut out = Vec::new();
        self.e.take_cpu_writes(w, &mut out);
        out
    }
    fn faults(&self) -> u64 {
        self.e.cpu_watch_counters().faults
    }
}

fn is_watched(t: &Touch) -> bool {
    matches!(t, Touch::Watched(_))
}

/// The range of unit starting at `va`.
fn unit(va: u64) -> Range {
    Range::new(va, U)
}

/// What the push log and the card path hold: nothing may be pushed or backed
/// for a CPU watch.
fn assert_nothing_for_the_card(e: &Engine, frame: u32) {
    let plan = e.begin_submission(frame, &[]);
    assert!(plan.push.runs.is_empty(), "pushed: {:?}", plan.push);
    assert!(plan.back.is_empty(), "backed: {:?}", plan.back);
    assert!(plan.homeless.is_empty());
}

// ---- the basics -------------------------------------------------------------

/// A write to a watched unit is reported once by the next take, and not by
/// the one after; the unit is guarded again by the take; nothing reaches the
/// push log and the page is never backed.
#[test]
fn a_write_to_a_watched_unit_is_reported_once() {
    let t = env();
    let w = t.e.watch_cpu(Range::new(t.va(2, 0), PAGE));
    assert!(
        t.os.all(pg(2), Protect::WriteGuard),
        "the watched page is guarded"
    );
    assert!(t.os.all(pg(1), Protect::Open) && t.os.all(pg(3), Protect::Open));

    t.write(t.va(2, 3) + 0x10, &[1, 2, 3, 4]);
    assert_eq!(t.faults(), 1);
    assert_eq!(
        t.os.unit(pg(2), 3),
        Protect::Open,
        "the fault opened the unit"
    );
    assert_eq!(t.take(w), vec![unit(t.va(2, 3))]);
    assert_eq!(t.take(w), vec![]);
    assert_eq!(
        t.os.unit(pg(2), 3),
        Protect::WriteGuard,
        "the take re-armed it"
    );

    // The next write faults again and is reported again.
    t.write(t.va(2, 3) + 0x20, &[9]);
    assert_eq!(t.faults(), 2);
    assert_eq!(t.take(w), vec![unit(t.va(2, 3))]);
    assert_eq!(t.take(w), vec![]);

    assert_nothing_for_the_card(&t.e, 1);
    assert_eq!(t.e.pages.backing(pg(2)), None);
    let c = t.e.cpu_watch_counters();
    assert_eq!((c.watches, c.watched_units, c.reported_units), (1, 16, 2));
    assert_eq!(c.takes, 4);
}

/// A unit written in two consecutive takes stays open (no re-guard): the
/// third write takes no fault; each take hashes it and reports it only if
/// its bytes changed (a store of the same bytes is not reported).
#[test]
fn a_unit_written_in_two_takes_stays_open_and_is_reported_only_when_it_changes() {
    let t = env();
    let w = t.e.watch_cpu(Range::new(t.va(2, 0), PAGE));
    let at = t.va(2, 3);
    t.write(at, &[1; 16]);
    assert_eq!(t.take(w), vec![unit(at)]);
    assert_eq!(t.os.unit(pg(2), 3), Protect::WriteGuard);
    t.write(at, &[2; 16]);
    assert_eq!(t.take(w), vec![unit(at)]);
    assert_eq!(t.faults(), 2);
    assert_eq!(t.os.unit(pg(2), 3), Protect::Open, "hot: not re-guarded");
    assert_eq!(t.e.cpu_watch_counters().hot_units, 1);

    // A third write: no fault, reported because the bytes differ.
    t.write(at, &[3; 16]);
    assert_eq!(t.faults(), 2, "no fault on a hot unit");
    assert_eq!(t.take(w), vec![unit(at)]);
    // The same bytes again: not reported.
    t.write(at, &[3; 16]);
    assert_eq!(t.take(w), vec![]);
    // Bytes changing elsewhere in the unit are seen too.
    t.write(at + 0xFF0, &[7; 8]);
    assert_eq!(t.take(w), vec![unit(at)]);
    assert_eq!(t.faults(), 2);
    let c = t.e.cpu_watch_counters();
    assert!(c.hashed_bytes >= 3 * U && c.hashed_bytes % U == 0, "{c:?}");
    assert_eq!(c.hot_units, 1);
    assert_nothing_for_the_card(&t.e, 1);
}

/// vk-sync-page-fast: many hot units hashed on the parallel runner (three
/// threads share the cursor) report exactly the units whose bytes changed.
#[test]
fn hot_units_hashed_in_parallel_report_only_the_changed_ones() {
    fn three_threads(job: &(dyn Fn() + Sync)) {
        std::thread::scope(|s| {
            s.spawn(job);
            s.spawn(job);
            job();
        });
    }
    Engine::set_par_runner(three_threads);
    let t = env();
    let n = MEM_PAGES as u64 * (PAGE / U);
    let w =
        t.e.watch_cpu(Range::new(t.va(0, 0), MEM_PAGES as u64 * PAGE));
    let at = |i: u64| t.va(i / (PAGE / U), i % (PAGE / U));
    for round in 1..=2u8 {
        for i in 0..n {
            t.write(at(i), &[round; 8]);
        }
        assert_eq!(t.take(w), vec![Range::new(t.va(0, 0), n * U)]);
    }
    assert_eq!(t.e.cpu_watch_counters().hot_units, n);
    assert_eq!(t.take(w), vec![], "nothing changed");
    for &i in &[5u64, 77, 127] {
        t.write(at(i) + 0x10, &[9; 4]);
    }
    assert_eq!(
        t.take(w),
        vec![unit(at(5)), unit(at(77)), unit(at(127))],
        "exactly the changed units"
    );
    assert_eq!(t.take(w), vec![]);
}

/// A write in one take and a gap, then a write, is not hot: the unit is
/// armed again at each take.
#[test]
fn a_unit_written_every_other_take_is_never_hot() {
    let t = env();
    let w = t.e.watch_cpu(Range::new(t.va(2, 0), PAGE));
    let at = t.va(2, 3);
    for i in 0..4u8 {
        t.write(at, &[i + 1]);
        assert_eq!(t.take(w), vec![unit(at)]);
        assert_eq!(t.take(w), vec![]);
        assert_eq!(t.os.unit(pg(2), 3), Protect::WriteGuard);
    }
    assert_eq!(t.faults(), 4);
    assert_eq!(t.e.cpu_watch_counters().hot_units, 0);
}

/// An open unit that stays unchanged for 8 takes is re-guarded (the 8th),
/// and the next write faults and is reported.
#[test]
fn an_open_unit_unchanged_for_eight_takes_is_re_guarded() {
    let t = env();
    let w = t.e.watch_cpu(Range::new(t.va(2, 0), PAGE));
    let at = t.va(2, 3);
    t.write(at, &[1]);
    t.take(w);
    t.write(at, &[2]);
    t.take(w); // hot
    t.write(at, &[3]);
    assert_eq!(t.take(w), vec![unit(at)]); // changed: the count starts here
    for i in 1..=8 {
        assert_eq!(t.take(w), vec![], "take {i}");
        let want = if i < 8 {
            Protect::Open
        } else {
            Protect::WriteGuard
        };
        assert_eq!(t.os.unit(pg(2), 3), want, "after unchanged take {i}");
    }
    assert_eq!(t.e.cpu_watch_counters().hot_units, 0);
    let f = t.faults();
    t.write(at, &[4]);
    assert_eq!(t.faults(), f + 1);
    assert_eq!(t.take(w), vec![unit(at)]);
    assert_eq!(t.take(w), vec![]);
    assert_eq!(
        t.os.unit(pg(2), 3),
        Protect::WriteGuard,
        "one write: not hot again"
    );
}

/// A change that lands between a hot unit's hash and its re-guard (a store
/// that beats the protection) is still reported by that take: the re-guard
/// is followed by a second hash.
#[test]
fn a_write_between_the_hash_and_the_re_guard_is_still_reported() {
    let t = env();
    let w = t.e.watch_cpu(Range::new(t.va(2, 0), PAGE));
    let at = t.va(2, 3);
    t.write(at, &[1]);
    t.take(w);
    t.write(at, &[2]);
    t.take(w); // hot
    for _ in 0..7 {
        assert_eq!(t.take(w), vec![]);
    }
    let (mem, page) = (t.mem.clone(), pg(2));
    *t.os.before.lock().unwrap() = Some(Box::new(move |op: &GuardOp| {
        if op.to == Protect::WriteGuard && op.page == page {
            mem.write(page, 3 * UNIT + 5, &[0xEE]);
        }
    }));
    assert_eq!(
        t.take(w),
        vec![unit(at)],
        "the 8th take re-guards and sees the store"
    );
    *t.os.before.lock().unwrap() = None;
    assert_eq!(t.os.unit(pg(2), 3), Protect::WriteGuard);
    assert_eq!(t.take(w), vec![]);
}

/// Adjacent units merge into one range, across pages; gaps do not merge;
/// ranges are in address order and clipped to the watched range.
#[test]
fn adjacent_units_merge_and_ranges_are_clipped_to_the_watch() {
    let t = env();
    let w = t.e.watch_cpu(Range::new(t.va(2, 0), 2 * PAGE));
    for u in [1, 2, 3, 6, 15] {
        t.write(t.va(2, u), &[1]);
    }
    t.write(t.va(3, 0), &[1]);
    t.write(t.va(3, 5), &[1]);
    assert_eq!(
        t.take(w),
        vec![
            Range::new(t.va(2, 1), 3 * U),
            unit(t.va(2, 6)),
            Range::new(t.va(2, 15), 2 * U),
            unit(t.va(3, 5)),
        ]
    );
    // Appends to `out`, never clears it.
    let mut out = vec![Range::new(1, 2)];
    t.write(t.va(2, 0), &[1]);
    t.e.take_cpu_writes(w, &mut out);
    assert_eq!(out, vec![Range::new(1, 2), unit(t.va(2, 0))]);

    // A watch that starts and ends inside units reports the clipped parts.
    let r = Range {
        start: t.va(4, 0) + 0x800,
        end: t.va(4, 2) + 0x400,
    };
    let w2 = t.e.watch_cpu(r);
    assert_eq!(t.e.cpu_watch_counters().watched_units, 32 + 3);
    t.write(t.va(4, 0), &[1]);
    t.write(t.va(4, 2) + 0x300, &[1]);
    assert_eq!(
        t.take(w2),
        vec![Range::new(r.start, 0x800), Range::new(t.va(4, 2), 0x400)]
    );
    // The units outside the watch are not guarded at all.
    assert_eq!(t.os.unit(pg(4), 3), Protect::Open);
}

/// `unwatch_cpu` opens the pages, forgets everything, and later writes are
/// not reported (a second unwatch and a take on a dead watch do nothing).
#[test]
fn unwatch_opens_the_pages_and_later_writes_are_not_reported() {
    let t = env();
    let w = t.e.watch_cpu(Range::new(t.va(2, 0), 2 * PAGE));
    t.write(t.va(2, 1), &[1]);
    t.write(t.va(3, 1), &[1]);
    t.take(w);
    t.write(t.va(2, 1), &[2]);
    t.take(w); // unit (2,1) is hot and open
    assert_eq!(t.e.cpu_watch_counters().hot_units, 1);
    assert_eq!(t.os.unit(pg(2), 1), Protect::Open);

    t.e.unwatch_cpu(w);
    assert!(t.os.all(pg(2), Protect::Open) && t.os.all(pg(3), Protect::Open));
    assert_eq!(t.e.guards.tracked(pg(2)), None);
    assert_eq!(t.e.guards.counters().guarded_pages, 0);
    let c = t.e.cpu_watch_counters();
    assert_eq!((c.watches, c.watched_units, c.hot_units), (0, 0, 0));
    assert_eq!((c.faults, c.takes, c.reported_units), (3, 2, 3));
    let f = t.faults();
    t.write(t.va(2, 1), &[3]);
    t.write(t.va(3, 4), &[3]);
    assert_eq!(t.faults(), f);
    assert_eq!(t.take(w), vec![]);
    t.e.unwatch_cpu(w);
    assert_eq!(t.e.on_touch(pg(2), 0, true), Touch::NotOurs);
}

/// A remap under a watch: the watch follows the address. The units there
/// are reported dirty once, the new page is guarded, the old page is opened
/// and its writes are not reported.
#[test]
fn a_remap_under_a_watch_is_reported_once() {
    let t = env();
    let w = t.e.watch_cpu(Range::new(t.va(2, 0), 2 * PAGE));
    t.write(t.va(2, 1), &[1]);
    assert_eq!(t.take(w), vec![unit(t.va(2, 1))]);

    // The title shows page 5 where page 2 was.
    assert_eq!(t.e.map(t.va(2, 0), pg(5)), Some(pg(2)));
    assert!(
        t.os.all(pg(5), Protect::WriteGuard),
        "the new page is guarded"
    );
    assert!(t.os.all(pg(2), Protect::Open), "the old page is let go");
    assert_eq!(t.e.guards.tracked(pg(2)), None);
    assert_eq!(t.take(w), vec![Range::new(t.va(2, 0), PAGE)]);
    assert_eq!(t.take(w), vec![]);
    assert_eq!(t.e.cpu_watch_counters().remaps, 1);

    // A store through the address lands on the new page and is reported;
    // a store to the old page is nobody's.
    let f = t.faults();
    assert_eq!(t.e.on_touch(pg(2), 0x1000, true), Touch::NotOurs);
    assert!(is_watched(&t.e.on_touch(pg(5), 0x1000, true)));
    assert_eq!(t.faults(), f + 1);
    assert_eq!(t.take(w), vec![unit(t.va(2, 1))]);
    assert_nothing_for_the_card(&t.e, 1);

    // Unmapped: the old page is let go too; mapped again, reported once.
    assert_eq!(t.e.unmap(t.va(3, 0)), Some(pg(3)));
    assert!(t.os.all(pg(3), Protect::Open));
    assert_eq!(t.e.cpu_watch_counters().unmapped_units, 16);
    assert_eq!(t.e.map(t.va(3, 0), pg(3)), None);
    assert!(t.os.all(pg(3), Protect::WriteGuard));
    assert_eq!(t.take(w), vec![Range::new(t.va(3, 0), PAGE)]);
    assert_eq!(t.take(w), vec![]);

    // A watch over an address with nothing mapped yet picks the page up at
    // its map.
    let w2 = t.e.watch_cpu(Range::new(A + 20 * PAGE, PAGE));
    assert_eq!(t.e.cpu_watch_counters().unmapped_units, 16);
    t.e.map(A + 20 * PAGE, pg(6));
    assert!(t.os.all(pg(6), Protect::WriteGuard));
    assert_eq!(t.take(w2), vec![Range::new(A + 20 * PAGE, PAGE)]);
    t.e.unwatch_cpu(w2);
    assert!(t.os.all(pg(6), Protect::Open));
}

/// A hot unit whose address is remapped is a fresh unit at the new page.
#[test]
fn a_remap_resets_a_hot_unit() {
    let t = env();
    let w = t.e.watch_cpu(Range::new(t.va(2, 0), PAGE));
    t.write(t.va(2, 1), &[1]);
    t.take(w);
    t.write(t.va(2, 1), &[2]);
    t.take(w);
    assert_eq!(t.e.cpu_watch_counters().hot_units, 1);
    t.e.map(t.va(2, 0), pg(5));
    assert_eq!(t.e.cpu_watch_counters().hot_units, 0);
    assert!(t.os.all(pg(5), Protect::WriteGuard));
    assert_eq!(t.take(w), vec![Range::new(t.va(2, 0), PAGE)]);
    assert_eq!(t.take(w), vec![]);
}

/// The card touching a watched page (naming and backing it, claiming it) is
/// counted. The watch goes on working after the page is fetched back.
#[test]
fn a_card_claim_on_a_watched_page_is_counted() {
    let t = env();
    let w = t.e.watch_cpu(Range::new(t.va(2, 0), PAGE));
    t.write(t.va(2, 1), &[1]);
    t.take(w);
    assert_eq!(t.e.cpu_watch_counters().claimed, 0);

    // The card names the page: backed, guarded as a card page.
    let plan = t.e.begin_submission(1, &[Range::new(t.va(2, 0), 4)]);
    assert_eq!(plan.back, vec![pg(2)]);
    t.e.backed(pg(2), Backing { block: 0, page: 2 });
    t.e.arm(&plan);
    assert_eq!(t.e.cpu_watch_counters().claimed, 1);
    t.e.take_binds();
    // A write now is a card write too: it is pushed, and the watch hears of it.
    t.write(t.va(2, 4), &[7]);
    assert_eq!(t.take(w), vec![unit(t.va(2, 4))]);
    let plan = t.e.begin_submission(2, &[]);
    assert_eq!(plan.push.runs.len(), 1, "{:?}", plan.push);
    t.e.arm(&plan);

    // The card writes the page: no access; a touch fetches it back.
    t.e.end_submission(&[Range::new(t.va(2, 0), 0x40)], GpuEpoch([1, 0, 0]));
    assert_eq!(t.e.cpu_watch_counters().claimed, 2);
    assert!(t.os.all(pg(2), Protect::NoAccess));
    struct C;
    impl crate::engine::CopyBackExec for C {
        fn copy_back(&self, _: &crate::own::CopyBackPlan) -> bool {
            true
        }
    }
    t.e.set_copy_back(Box::new(C));
    assert!(matches!(t.e.on_touch(pg(2), 0x10, false), Touch::Fetch(_)));
    assert!(t.os.all(pg(2), Protect::WriteGuard));
    // B2 (Neon's review 12-03): the fetch brought the card's bytes in, so the
    // watch reports the page's watched units at the next take, with no CPU
    // store in between (the descriptor mirror must re-read them).
    assert_eq!(t.take(w), vec![Range::new(t.va(2, 0), PAGE)]);
    assert_eq!(t.e.cpu_watch_counters().card_refreshed, 16);
    assert!(t.take(w).is_empty(), "reported once");
    t.write(t.va(2, 7), &[1]);
    assert_eq!(t.take(w), vec![unit(t.va(2, 7))]);
    t.e.unwatch_cpu(w);
    // The page is still a card page: guarded as before, not open.
    assert!(t.os.all(pg(2), Protect::WriteGuard));
}

/// A page the card backed and then gave back (reclaim, a parked page given
/// back) is guarded for its watch alone again: the other units open, the
/// watched one stays guarded, and writes are no longer pushed.
#[test]
fn a_watched_page_that_loses_its_backing_stays_guarded_for_the_watch() {
    let t = env();
    let w = t.e.watch_cpu(Range::new(t.va(2, 3), U));
    let plan = t.e.begin_submission(1, &[Range::new(t.va(2, 0), 4)]);
    t.e.backed(pg(2), Backing { block: 0, page: 2 });
    t.e.arm(&plan);
    assert!(
        t.os.all(pg(2), Protect::WriteGuard),
        "backed: every unit guarded"
    );
    // The card path guards the other units: a store there is a card store.
    let touch = t.e.on_touch(pg(2), 0x5000, true);
    assert!(matches!(touch, Touch::Opened(_)), "{touch:?}");

    let ops = t.e.guards.unback(&[pg(2)]);
    P(t.os.clone()).protect(&ops);
    assert_eq!(t.e.guards.tracked(pg(2)), Some(Protect::WriteGuard));
    assert_eq!(t.os.unit(pg(2), 3), Protect::WriteGuard);
    for u in (0..16).filter(|&u| u != 3) {
        assert_eq!(t.os.unit(pg(2), u), Protect::Open, "unit {u}");
    }
    // Only the watch hears a store now.
    t.write(t.va(2, 3), &[1]);
    assert_eq!(t.take(w), vec![unit(t.va(2, 3))]);
    let plan = t.e.begin_submission(2, &[]);
    assert!(
        plan.push.runs.iter().all(|r| r.offset != 3 * UNIT),
        "{:?}",
        plan.push
    );
    t.e.unwatch_cpu(w);
    assert!(t.os.all(pg(2), Protect::Open));
    assert_eq!(t.e.guards.tracked(pg(2)), None);
}

/// A store to an unwatched unit of a watched (never backed) page opens that
/// unit and records nothing: no report, no push.
#[test]
fn a_store_to_another_unit_of_a_watched_page_opens_it_and_records_nothing() {
    let t = env();
    let w = t.e.watch_cpu(Range::new(t.va(2, 3), U));
    assert_eq!(t.os.unit(pg(2), 3), Protect::WriteGuard);
    let touch = t.e.on_touch(pg(2), 0x5000, true);
    assert!(is_watched(&touch), "{touch:?}");
    assert_eq!(t.take(w), vec![]);
    let c = t.e.cpu_watch_counters();
    assert_eq!((c.faults, c.collateral_faults), (0, 1));
    assert_nothing_for_the_card(&t.e, 1);
    // A read of the page is not a fault of ours.
    assert_eq!(t.e.on_touch(pg(2), 0x5000, false), Touch::NotOurs);
}

/// Without page bytes a hot unit cannot be hashed: it is reported at every
/// take (never lost).
#[test]
fn without_page_bytes_a_hot_unit_is_reported_every_take() {
    let t = env_with(false);
    let w = t.e.watch_cpu(Range::new(t.va(2, 0), PAGE));
    let at = t.va(2, 3);
    t.write(at, &[1]);
    t.take(w);
    t.write(at, &[2]);
    t.take(w);
    assert_eq!(t.e.cpu_watch_counters().hot_units, 1);
    assert_eq!(t.take(w), vec![unit(at)]);
    assert_eq!(t.take(w), vec![unit(at)]);
}

/// Without a protector (nothing can be guarded) a watch is inert.
#[test]
fn a_watch_without_a_protector_does_nothing() {
    let e = Engine::new(Range::new(A, POOL_PAGES * PAGE));
    e.map(A, pg(0));
    let w = e.watch_cpu(Range::new(A, PAGE));
    let mut out = Vec::new();
    e.take_cpu_writes(w, &mut out);
    assert!(out.is_empty());
    e.unwatch_cpu(w);
    assert_eq!(e.cpu_watch_counters(), Default::default());
}

/// Two watches over the same pages each hear a write; unwatching one leaves
/// the other guarded.
#[test]
fn two_watches_over_one_page_each_hear_the_write() {
    let t = env();
    let w1 = t.e.watch_cpu(Range::new(t.va(2, 0), PAGE));
    let w2 = t.e.watch_cpu(Range::new(t.va(2, 2), 2 * U));
    t.write(t.va(2, 2), &[1]);
    t.write(t.va(2, 9), &[1]);
    assert_eq!(t.take(w1), vec![unit(t.va(2, 2)), unit(t.va(2, 9))]);
    assert_eq!(t.take(w2), vec![unit(t.va(2, 2))]);
    t.e.unwatch_cpu(w2);
    assert!(
        t.os.all(pg(2), Protect::WriteGuard),
        "w1 still guards the page"
    );
    t.write(t.va(2, 2), &[2]);
    assert_eq!(t.take(w1), vec![unit(t.va(2, 2))]);
    t.e.unwatch_cpu(w1);
    assert!(t.os.all(pg(2), Protect::Open));
}

/// A section dropped under a watch: the page is forgotten; the watch lives.
#[test]
fn a_dropped_section_leaves_the_watch_without_a_page() {
    let t = env();
    let w = t.e.watch_cpu(Range::new(t.va(2, 0), PAGE));
    t.e.drop_section(SectionId(1));
    assert_eq!(t.e.guards.tracked(pg(2)), None);
    assert_eq!(t.e.cpu_watch_counters().unmapped_units, 16);
    assert_eq!(t.take(w), vec![]);
    t.e.unwatch_cpu(w);
    assert_eq!(t.e.cpu_watch_counters().watched_units, 0);
}

// ---- texture-source guards (WP-M20b) ------------------------------------------
//
// `Engine::guard_texture_source` / `rearm_texture_source` /
// `unguard_texture_source`: a write to a guarded class B texture source marks
// the texture (no take), and the consumer's re-arm, made before it reads the
// bytes, makes the next write mark it again. The model of the consumer
// (vk_tex's release hook) is `consume`: take the plan's marks, then, for each
// marked texture, re-arm, then read.

/// `env()` with the pool a class B home (a texture source is guarded only
/// there).
fn tenv() -> Env {
    let t = env();
    t.e.edit_ranges(|r| {
        r.insert(
            Range::new(A, POOL_PAGES * PAGE),
            Home {
                class: Class::Section,
                kind: Kind::CardOnly,
                arena: ArenaId(1),
                offset: 0,
            },
        )
        .unwrap()
    });
    t
}

/// The textures the next plan reports dirty (what the marks and the log made).
fn marks(e: &Engine) -> Vec<(TextureId, Range)> {
    static FRAME: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1000);
    let frame = FRAME.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    e.begin_submission(frame, &[]).dirty_textures
}

fn texsrc(t: &Env) -> crate::guard::TexSourceCounters {
    t.e.texture_source_counters()
}

/// A first write to a guarded page marks the texture over that page's units
/// and opens them (the rest of the page too: one fault a page). Nothing is
/// pushed, backed or logged; the next page faults on its own.
#[test]
fn the_first_write_to_a_guarded_texture_marks_it_and_opens_its_page() {
    let t = tenv();
    let id = TextureId(7);
    assert!(
        t.e.guard_texture_source(id, &[Range::new(t.va(2, 0), 3 * PAGE)]),
        "a class B source is guarded"
    );
    for k in 2..5 {
        assert!(t.os.all(pg(k), Protect::WriteGuard), "page {k}");
    }
    assert!(t.os.all(pg(1), Protect::Open) && t.os.all(pg(5), Protect::Open));
    assert!(marks(&t.e).is_empty(), "nothing is marked until a write");

    t.write(t.va(2, 5) + 0x10, &[1, 2, 3, 4]);
    assert!(
        t.os.all(pg(2), Protect::Open),
        "the fault opened the page's units"
    );
    assert!(t.os.all(pg(3), Protect::WriteGuard));
    assert_eq!(marks(&t.e), vec![(id, Range::new(t.va(2, 0), PAGE))]);
    let c = texsrc(&t);
    assert_eq!(
        (c.live, c.registered, c.pages_guarded, c.units),
        (1, 1, 3, 48)
    );
    assert_eq!(
        (c.faults, c.collateral_faults, c.marked, c.units_opened),
        (1, 0, 1, 16)
    );

    // The rest of the page takes no fault.
    t.write(t.va(2, 9), &[1]);
    t.write(t.va(2, 0), &[1]);
    assert_eq!(texsrc(&t).faults, 1);
    assert!(marks(&t.e).is_empty(), "a mark is made by a fault only");
    // The next page faults on its own and marks its own range.
    t.write(t.va(3, 0), &[1]);
    assert_eq!(marks(&t.e), vec![(id, Range::new(t.va(3, 0), PAGE))]);
    assert_eq!(texsrc(&t).faults, 2);

    // No CPU watch, no card: nothing pushed, nothing backed.
    assert_nothing_for_the_card(&t.e, 1);
    assert_eq!(t.e.pages.backing(pg(2)), None);
    assert_eq!(t.e.cpu_watch_counters(), Default::default());
}

/// Until the consumer re-arms, further writes make no marks; the re-arm
/// guards what the fault opened, and the next write marks again. A re-arm of
/// a texture nothing opened, or of an unknown one, does nothing.
#[test]
fn a_re_arm_guards_the_opened_units_again_and_the_next_write_marks_again() {
    let t = tenv();
    let id = TextureId(1);
    assert!(t.e.guard_texture_source(id, &[Range::new(t.va(2, 0), 2 * PAGE)]));
    t.write(t.va(2, 1), &[1]);
    assert_eq!(marks(&t.e), vec![(id, Range::new(t.va(2, 0), PAGE))]);

    t.write(t.va(2, 2), &[2]);
    assert!(marks(&t.e).is_empty(), "no re-arm, no new mark");

    t.e.rearm_texture_source(id);
    assert!(t.os.all(pg(2), Protect::WriteGuard));
    assert!(t.os.all(pg(3), Protect::WriteGuard));
    let c = texsrc(&t);
    assert_eq!((c.rearm_calls, c.rearms, c.rearmed_units), (1, 1, 16));
    // Nothing is open now: a second re-arm guards nothing. vk-tex-hook-round2:
    // both are let off without the lock (nothing counted open in their
    // slots), and counted as calls, the unknown id too.
    t.e.rearm_texture_source(id);
    t.e.rearm_texture_source(TextureId(99));
    let c = texsrc(&t);
    let fast = if crate::engine::rearm_fast_on() { 1 } else { 0 };
    assert_eq!(
        (c.rearm_calls, c.rearms, c.rearmed_units),
        (2 + fast, 1, 16)
    );

    t.write(t.va(2, 2), &[3]);
    assert_eq!(marks(&t.e), vec![(id, Range::new(t.va(2, 0), PAGE))]);
    assert_eq!(texsrc(&t).faults, 2);
}

/// T1.8: a texture guard's replace or re-arm under some protect shards only
/// is refused, changing nothing, when a page it would change is not held;
/// the engine then takes every shard, and the change is made.
#[test]
fn a_texture_guard_change_over_a_page_not_held_is_refused_and_changes_nothing() {
    let t = tenv();
    let id = TextureId(3);
    let r = [Range::new(t.va(2, 0), 2 * PAGE)];
    let g = &t.e.guards;
    let hint = g.tex_replace_pages(id, &r, &t.e.pages);
    assert_eq!(hint, vec![pg(2), pg(3)], "the pages the guard would change");
    assert!(g.tex_replace(id, &r, &t.e.pages, &|p| p != pg(3)).is_none());
    assert_eq!(texsrc(&t).live, 0, "nothing registered");
    assert!(t.os.all(pg(2), Protect::Open));
    assert!(t.e.guard_texture_source(id, &r));
    assert!(t.os.all(pg(2), Protect::WriteGuard) && t.os.all(pg(3), Protect::WriteGuard));

    t.write(t.va(3, 1), &[1]);
    assert_eq!(g.tex_rearm_pages(id), vec![pg(3)]);
    assert!(g.tex_rearm_held(id, &|p| p != pg(3)).is_none());
    assert_eq!(texsrc(&t).rearm_calls, 0, "a refused re-arm is not counted");
    assert!(t.os.all(pg(3), Protect::Open), "still open");
    t.e.rearm_texture_source(id);
    assert!(t.os.all(pg(3), Protect::WriteGuard));
    let c = texsrc(&t);
    assert_eq!((c.rearm_calls, c.rearms, c.rearmed_units), (1, 1, 16));
}

/// The consumer's order, re-arm and then read: a store that lands before the
/// re-arm is applied is in the read; one that lands after faults and marks
/// the texture again. The same stores with the order reversed (read, then
/// re-arm) lose one: that is why vk_tex re-arms first.
#[test]
fn a_store_around_the_re_arm_is_in_the_read_or_marked_again() {
    let t = tenv();
    let id = TextureId(1);
    assert!(t.e.guard_texture_source(id, &[Range::new(t.va(2, 0), PAGE)]));
    let first = |t: &Env| t.mem.read(pg(2), 0, 1)[0];

    // Re-arm, then read, with a store landing just before the re-arm.
    t.write(t.va(2, 0), &[1]);
    assert_eq!(marks(&t.e).len(), 1);
    let mem = t.mem.clone();
    *t.os.before.lock().unwrap() = Some(Box::new(move |op| {
        if op.to == Protect::WriteGuard {
            mem.write(op.page, 0, &[9]); // the unit is still open: it lands
        }
    }));
    t.e.rearm_texture_source(id);
    *t.os.before.lock().unwrap() = None;
    assert_eq!(first(&t), 9, "the read after the re-arm holds the store");

    // A store after the re-arm faults, marks, and is in the next read.
    t.write(t.va(2, 0), &[10]);
    assert_eq!(marks(&t.e), vec![(id, Range::new(t.va(2, 0), PAGE))]);
    t.e.rearm_texture_source(id);
    assert_eq!(first(&t), 10);

    // The forbidden order: read, a store lands in the open unit, re-arm. The
    // store is in no read and no mark: lost.
    t.write(t.va(2, 0), &[11]);
    assert_eq!(marks(&t.e).len(), 1);
    let read = first(&t);
    t.write(t.va(2, 0), &[12]); // the page is open: no fault
    t.e.rearm_texture_source(id);
    assert_eq!(read, 11);
    assert!(marks(&t.e).is_empty(), "nothing tells of the store of 12");
}

/// vk-tex-hook-round2: the guard table's lock-free look (`tex_maybe_open`)
/// follows the guards' `opened`: clear when guarded, set by the fault that
/// opens units, clear again after the re-arm, and gone with the guard. A
/// re-arm it lets off changes nothing, and a store after it faults, marks,
/// and is re-armed (and read) at the next visit.
#[test]
fn the_lock_free_re_arm_look_follows_the_opened_units() {
    let t = tenv();
    let g = &t.e.guards;
    let id = TextureId(11);
    assert!(t.e.guard_texture_source(id, &[Range::new(t.va(2, 0), 2 * PAGE)]));
    assert!(!g.tex_maybe_open(id), "guarded, nothing open");
    t.write(t.va(3, 1), &[1]);
    assert!(g.tex_maybe_open(id), "the fault opened units");
    assert_eq!(marks(&t.e).len(), 1);
    t.e.rearm_texture_source(id);
    assert!(!g.tex_maybe_open(id), "re-armed");
    assert!(t.os.all(pg(3), Protect::WriteGuard));
    // Let off: nothing changes, and the next store still faults and marks.
    let before = texsrc(&t);
    t.e.rearm_texture_source(id);
    let after = texsrc(&t);
    assert_eq!(
        (after.rearms, after.rearmed_units),
        (before.rearms, before.rearmed_units)
    );
    t.write(t.va(2, 0), &[2]);
    assert_eq!(marks(&t.e), vec![(id, Range::new(t.va(2, 0), PAGE))]);
    assert!(g.tex_maybe_open(id));
    t.e.rearm_texture_source(id);
    assert!(t.os.all(pg(2), Protect::WriteGuard));
    assert!(!g.tex_maybe_open(id));
    // A guard dropped while open takes its count with it.
    t.write(t.va(2, 0), &[3]);
    assert!(g.tex_maybe_open(id));
    t.e.unguard_texture_source(id);
    assert!(!g.tex_maybe_open(id), "the guard's count left with it");
    // Another table's opened units are not this one's.
    let other = tenv();
    assert!(
        other
            .e
            .guard_texture_source(id, &[Range::new(other.va(2, 0), PAGE)])
    );
    other.write(other.va(2, 0), &[1]);
    assert!(other.e.guards.tex_maybe_open(id));
    assert!(!g.tex_maybe_open(id));
}

/// A remap under a guard: the new page is guarded, the old one let go, the
/// guard is fresh (nothing open) and a store to the new page marks.
#[test]
fn a_remap_under_a_texture_source_is_followed() {
    let t = tenv();
    let id = TextureId(4);
    assert!(t.e.guard_texture_source(id, &[Range::new(t.va(2, 0), 2 * PAGE)]));
    t.write(t.va(2, 1), &[1]); // page 2 open, marked
    assert_eq!(marks(&t.e).len(), 1);

    // The title shows page 5 where page 2 was.
    assert_eq!(t.e.map(t.va(2, 0), pg(5)), Some(pg(2)));
    assert!(
        t.os.all(pg(5), Protect::WriteGuard),
        "the new page is guarded"
    );
    assert!(t.os.all(pg(2), Protect::Open), "the old page is let go");
    assert_eq!(t.e.guards.tracked(pg(2)), None);
    assert_eq!(texsrc(&t).remaps, 1);
    // A store to the old page is nobody's; to the new page it marks the
    // address the texture is at.
    assert_eq!(t.e.on_touch(pg(2), 0x1000, true), Touch::NotOurs);
    assert!(is_watched(&t.e.on_touch(pg(5), 0x1000, true)));
    assert_eq!(marks(&t.e), vec![(id, Range::new(t.va(2, 0), PAGE))]);

    // Unmapped: the page is let go; mapped again, guarded again.
    assert_eq!(t.e.unmap(t.va(3, 0)), Some(pg(3)));
    assert!(t.os.all(pg(3), Protect::Open));
    assert_eq!(texsrc(&t).unmapped_units, 16);
    assert_eq!(t.e.map(t.va(3, 0), pg(3)), None);
    assert!(t.os.all(pg(3), Protect::WriteGuard));
    assert_eq!(texsrc(&t).unmapped_units, 0);

    // A guard over addresses with nothing mapped yet picks the page up.
    let late = TextureId(5);
    assert!(t.e.guard_texture_source(late, &[Range::new(A + 20 * PAGE, PAGE)]));
    assert_eq!(texsrc(&t).unmapped_units, 16);
    t.e.map(A + 20 * PAGE, pg(6));
    assert!(t.os.all(pg(6), Protect::WriteGuard));
    t.e.on_touch(pg(6), 0x2000, true);
    assert_eq!(marks(&t.e), vec![(late, Range::new(A + 20 * PAGE, PAGE))]);
}

/// Releasing a texture opens its pages and forgets it; a store is then
/// nobody's. A page two textures share stays guarded for the other.
#[test]
fn unguarding_a_texture_opens_its_pages_and_forgets_it() {
    let t = tenv();
    let (a, b) = (TextureId(1), TextureId(2));
    assert!(t.e.guard_texture_source(a, &[Range::new(t.va(2, 0), 2 * PAGE)]));
    assert!(t.e.guard_texture_source(b, &[Range::new(t.va(3, 0), PAGE)])); // shares page 3
    t.write(t.va(2, 1), &[1]);
    marks(&t.e);

    t.e.unguard_texture_source(a);
    assert!(t.os.all(pg(2), Protect::Open));
    assert!(
        t.os.all(pg(3), Protect::WriteGuard),
        "b still guards page 3"
    );
    assert_eq!(t.e.guards.tracked(pg(2)), None);
    let c = texsrc(&t);
    assert_eq!((c.live, c.units, c.pages_guarded), (1, 16, 1));
    let f = c.faults;
    t.write(t.va(2, 4), &[1]);
    assert_eq!(texsrc(&t).faults, f);
    assert!(marks(&t.e).is_empty());
    t.e.rearm_texture_source(a); // a dead id: nothing
    t.e.unguard_texture_source(a);

    t.write(t.va(3, 4), &[1]);
    assert_eq!(marks(&t.e), vec![(b, Range::new(t.va(3, 0), PAGE))]);
    t.e.unguard_texture_source(b);
    assert!(t.os.all(pg(3), Protect::Open));
    assert_eq!(texsrc(&t).live, 0);
    assert_eq!(t.e.guards.counters().guarded_pages, 0);
}

/// Two textures on one page each hear only their own units; a texture at
/// another address of the same physical page hears every store to it.
#[test]
fn textures_sharing_a_page_or_aliasing_it_are_marked_each_by_its_own_range() {
    let t = tenv();
    let (a, b, c) = (TextureId(1), TextureId(2), TextureId(3));
    let half = 8 * U;
    assert!(t.e.guard_texture_source(a, &[Range::new(t.va(2, 0), half)]));
    assert!(t.e.guard_texture_source(b, &[Range::new(t.va(2, 8), half)]));
    t.write(t.va(2, 1), &[1]);
    assert_eq!(marks(&t.e), vec![(a, Range::new(t.va(2, 0), half))]);
    for u in 0..8 {
        assert_eq!(t.os.unit(pg(2), u), Protect::Open, "a's unit {u}");
        assert_eq!(t.os.unit(pg(2), u + 8), Protect::WriteGuard, "b's unit {u}");
    }
    t.write(t.va(2, 9), &[1]);
    assert_eq!(marks(&t.e), vec![(b, Range::new(t.va(2, 8), half))]);
    t.e.rearm_texture_source(a);
    t.e.rearm_texture_source(b);

    // Page 2 is also shown at the address of page 6; texture c lies there.
    t.e.map(t.va(6, 0), pg(2));
    assert!(t.e.guard_texture_source(c, &[Range::new(t.va(6, 0), PAGE)]));
    t.write(t.va(2, 3), &[1]);
    assert_eq!(
        marks(&t.e),
        vec![
            (a, Range::new(t.va(2, 0), half)),
            (b, Range::new(t.va(2, 8), half)),
            (c, Range::new(t.va(6, 0), PAGE)),
        ],
        "c's fault opens the whole physical page, so b hears of the units it lost"
    );
    t.e.rearm_texture_source(a);
    t.e.rearm_texture_source(b);
    t.e.rearm_texture_source(c);
    t.e.unguard_texture_source(a);
    assert_eq!(
        t.os.unit(pg(2), 3),
        Protect::WriteGuard,
        "c still guards it"
    );
}

/// A CPU watch (a descriptor heap) and a texture source on one page: a
/// texture fault opens only units no CPU watch has; each hears its own.
#[test]
fn a_texture_fault_does_not_open_the_units_of_a_cpu_watch() {
    let t = tenv();
    let id = TextureId(1);
    let w = t.e.watch_cpu(Range::new(t.va(2, 8), 4 * U));
    assert!(t.e.guard_texture_source(id, &[Range::new(t.va(2, 0), PAGE)]));
    t.write(t.va(2, 1), &[1]);
    assert_eq!(
        marks(&t.e),
        vec![
            (id, Range::new(t.va(2, 0), 8 * U)),
            (id, Range::new(t.va(2, 12), 4 * U)),
        ],
        "the units the fault opened, not the watch's"
    );
    for u in 0..16 {
        let want = if (8..12).contains(&u) {
            Protect::WriteGuard
        } else {
            Protect::Open
        };
        assert_eq!(t.os.unit(pg(2), u), want, "unit {u}");
    }
    // The watch's own unit hears its store, and the texture hears it too.
    t.write(t.va(2, 9), &[1]);
    assert_eq!(t.take(w), vec![unit(t.va(2, 9))]);
    assert_eq!(marks(&t.e), vec![(id, unit(t.va(2, 9)))]);
    assert_eq!(t.e.cpu_watch_counters().watches, 1);
    assert_eq!(t.e.cpu_watch_counters().faults, 1);
}

/// A texture over a page the card backed (CPU-owned, guarded by the card
/// path): the fault opens the one unit (the card path needs it pushed),
/// pushes it, and marks that unit's bytes only.
#[test]
fn a_texture_over_a_backed_page_is_marked_per_unit_and_the_unit_is_pushed() {
    let t = tenv();
    let plan = t.e.begin_submission(1, &[Range::new(t.va(2, 0), 4)]);
    t.e.backed(pg(2), Backing { block: 0, page: 2 });
    t.e.arm(&plan);
    t.e.take_binds();
    let id = TextureId(3);
    assert!(t.e.guard_texture_source(id, &[Range::new(t.va(2, 4), 4 * U)]));
    assert!(t.os.all(pg(2), Protect::WriteGuard));

    t.write(t.va(2, 5), &[7]);
    assert_eq!(t.os.unit(pg(2), 5), Protect::Open);
    assert_eq!(t.os.unit(pg(2), 6), Protect::WriteGuard, "only the unit");
    assert_eq!(t.os.unit(pg(2), 0), Protect::WriteGuard);
    let plan = t.e.begin_submission(2, &[]);
    assert_eq!(plan.dirty_textures, vec![(id, unit(t.va(2, 5)))]);
    assert_eq!(
        plan.push.runs.len(),
        1,
        "pushed for the card: {:?}",
        plan.push
    );
    t.e.arm(&plan);

    t.write(t.va(2, 6), &[7]);
    assert_eq!(marks(&t.e), vec![(id, unit(t.va(2, 6)))]);
    // The card path armed unit 5 again at the push; the re-arm has nothing
    // of ours left to do for it.
    t.e.rearm_texture_source(id);
    assert_eq!(t.os.unit(pg(2), 5), Protect::WriteGuard);
}

/// Wave H1a: with `tex_card_whole_page` enabled (production default), a write
/// fault on a texture-guarded backed page opens all armed units of the
/// texture guard on that 64 KiB page in one fault, marks the whole texture
/// span, and logs all opened runs to the card push log without opening
/// unrelated units.
#[test]
fn a_texture_over_a_backed_page_opens_all_guard_units_when_whole_page_on() {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            crate::guard::set_tex_card_whole_page(false);
        }
    }
    let _reset = Reset;
    crate::guard::set_tex_card_whole_page(true);

    let t = tenv();
    let plan = t.e.begin_submission(1, &[Range::new(t.va(2, 0), 4)]);
    t.e.backed(pg(2), Backing { block: 0, page: 2 });
    t.e.arm(&plan);
    t.e.take_binds();
    let id = TextureId(3);
    assert!(t.e.guard_texture_source(id, &[Range::new(t.va(2, 4), 4 * U)]));
    assert!(t.os.all(pg(2), Protect::WriteGuard));

    // One write to unit 5 opens all 4 units (4..8) of the texture guard,
    // leaving units outside the guard (e.g. unit 0 and unit 8) armed.
    t.write(t.va(2, 5), &[7]);
    for u in 4..8 {
        assert_eq!(t.os.unit(pg(2), u), Protect::Open, "unit {u} opened");
    }
    assert_eq!(
        t.os.unit(pg(2), 0),
        Protect::WriteGuard,
        "unit 0 stays armed"
    );
    assert_eq!(
        t.os.unit(pg(2), 8),
        Protect::WriteGuard,
        "unit 8 stays armed"
    );

    // Subsequent writes to unit 6 and unit 7 take ZERO additional faults.
    let faults_after_first = t.e.guards.counters().watched_write_faults;
    t.write(t.va(2, 6), &[8]);
    t.write(t.va(2, 7), &[9]);
    assert_eq!(
        t.e.guards.counters().watched_write_faults,
        faults_after_first
    );

    // Next submission receives both the whole texture mark and the whole
    // 4-unit push run (so writes to units 6 & 7 are guaranteed to reach the card).
    let plan = t.e.begin_submission(2, &[]);
    assert_eq!(
        plan.dirty_textures,
        vec![(id, Range::new(t.va(2, 4), 4 * U))]
    );
    assert_eq!(
        plan.push.runs,
        vec![crate::PhysRange {
            page: pg(2),
            offset: 4 * U as u32,
            len: 4 * U as u32,
        }]
    );
    t.e.arm(&plan);
    t.e.rearm_texture_source(id);
    assert!(t.os.all(pg(2), Protect::WriteGuard));
}

/// A texture range that starts or ends inside a unit guards the whole unit;
/// a store to the other object's bytes there marks the texture all the same
/// (the unit opens) and is counted as collateral.
#[test]
fn a_store_to_the_other_bytes_of_a_boundary_unit_is_collateral_but_marks() {
    let t = tenv();
    let id = TextureId(1);
    let r = Range {
        start: t.va(2, 4) + 0x800,
        end: t.va(2, 6) + 0x400,
    };
    assert!(t.e.guard_texture_source(id, &[r]));
    assert_eq!(texsrc(&t).units, 3);
    assert_eq!(t.os.unit(pg(2), 3), Protect::Open);
    assert_eq!(t.os.unit(pg(2), 4), Protect::WriteGuard);
    assert_eq!(t.os.unit(pg(2), 6), Protect::WriteGuard);
    assert_eq!(t.os.unit(pg(2), 7), Protect::Open);

    t.write(t.va(2, 4) + 0x100, &[1]); // before the texture's first byte
    assert_eq!(marks(&t.e), vec![(id, r)], "clipped to the texture's range");
    let c = texsrc(&t);
    assert_eq!((c.faults, c.collateral_faults), (1, 1));
    t.e.rearm_texture_source(id);
    t.write(t.va(2, 4) + 0x900, &[1]); // inside it
    assert_eq!(marks(&t.e), vec![(id, r)]);
    let c = texsrc(&t);
    assert_eq!((c.faults, c.collateral_faults), (2, 1));
}

/// Not class B, no protector, or an empty range: nothing is guarded (and the
/// refusal is counted when there is something to refuse).
#[test]
fn only_class_b_sources_are_guarded() {
    let t = tenv();
    // Another home, or none.
    assert!(!t.e.guard_texture_source(TextureId(1), &[Range::new(0x10_0000, PAGE)]));
    assert!(!t.e.guard_texture_source(TextureId(1), &[]));
    assert!(!t.e.guard_texture_source(TextureId(1), &[Range::new(t.va(2, 0), 0)]));
    let c = texsrc(&t);
    assert_eq!((c.live, c.registered, c.refused), (0, 0, 1));
    assert_eq!(t.e.guards.counters().guarded_pages, 0);

    let bare = Engine::new(Range::new(A, POOL_PAGES * PAGE));
    bare.map(A, pg(0));
    assert!(!bare.guard_texture_source(TextureId(1), &[Range::new(A, PAGE)]));
    bare.rearm_texture_source(TextureId(1));
    bare.unguard_texture_source(TextureId(1));
    assert_eq!(bare.texture_source_counters(), Default::default());
}

/// A texture registered again replaces its guard: the old pages open, the new
/// ones are guarded, and ranges that overlap or touch are one guard.
#[test]
fn registering_a_texture_again_replaces_its_guard() {
    let t = tenv();
    let id = TextureId(1);
    assert!(t.e.guard_texture_source(id, &[Range::new(t.va(2, 0), PAGE)]));
    assert!(t.e.guard_texture_source(
        id,
        &[
            Range::new(t.va(4, 0), PAGE),
            Range::new(t.va(5, 0), PAGE), // touches the first
            Range::new(t.va(4, 8), PAGE), // overlaps
        ]
    ));
    assert!(t.os.all(pg(2), Protect::Open));
    for k in [4, 5] {
        assert!(t.os.all(pg(k), Protect::WriteGuard), "page {k}");
    }
    assert!(t.os.all(pg(6), Protect::Open), "the union ends at page 6");
    let c = texsrc(&t);
    assert_eq!((c.live, c.registered, c.units), (1, 2, 2 * 16));
    t.write(t.va(5, 2), &[1]);
    assert_eq!(marks(&t.e), vec![(id, Range::new(t.va(5, 0), PAGE))]);
}

/// A section dropped under a guard: the pages are forgotten; the guard lives
/// without them and can still be released.
#[test]
fn a_dropped_section_leaves_the_texture_guard_without_pages() {
    let t = tenv();
    let id = TextureId(1);
    assert!(t.e.guard_texture_source(id, &[Range::new(t.va(2, 0), PAGE)]));
    t.e.drop_section(SectionId(1));
    assert_eq!(t.e.guards.tracked(pg(2)), None);
    let c = texsrc(&t);
    assert_eq!((c.live, c.unmapped_units, c.pages_guarded), (1, 16, 0));
    t.e.rearm_texture_source(id);
    t.e.unguard_texture_source(id);
    assert_eq!(texsrc(&t).live, 0);
}

/// Thousands of textures at once: one registration each, no scan of the
/// others at a map, a store marks the one texture over it, and releasing them
/// all leaves nothing guarded.
#[test]
fn a_thousand_textures_register_and_release_without_a_trace() {
    let t = tenv();
    // 640 one-unit textures over 40 pages of the pool, mapped to section
    // pages 10..50; texture k lies over unit k % 16 of page k / 16.
    for k in 0..40u64 {
        t.e.map(A + 20 * PAGE + k * PAGE, pg(10 + k as u32));
    }
    let at = |k: u64| A + 20 * PAGE + (k / 16) * PAGE + (k % 16) * U;
    for k in 0..640u64 {
        assert!(t.e.guard_texture_source(TextureId(k as u32 + 1), &[Range::new(at(k), U)]));
    }
    let c = texsrc(&t);
    assert_eq!((c.live, c.units, c.pages_guarded), (640, 640, 40));
    // A store marks exactly the texture over it, and opens its unit only
    // (the units of the other textures on the page are theirs).
    assert!(is_watched(&t.e.on_touch(pg(10 + 3), 5 * UNIT, true)));
    assert_eq!(
        marks(&t.e),
        vec![(TextureId(3 * 16 + 5 + 1), unit(at(3 * 16 + 5)))]
    );
    // A remap moves the 16 guards on the page; a map where no texture lies
    // moves none.
    t.e.map(at(0), pg(200));
    assert_eq!(texsrc(&t).remaps, 16);
    t.e.map(A + 62 * PAGE, pg(201));
    assert_eq!(texsrc(&t).remaps, 16);
    for k in 0..640u64 {
        t.e.unguard_texture_source(TextureId(k as u32 + 1));
    }
    let c = texsrc(&t);
    assert_eq!((c.live, c.units, c.pages_guarded), (0, 0, 0));
    assert_eq!(t.e.guards.counters().guarded_pages, 0);
    assert!(t.os.all(pg(200), Protect::Open) && t.os.all(pg(13), Protect::Open));
}

// ---- kernel writes into guarded pages (WP-M20e) ---------------------------------
//
// A kernel write (`ReadFile` into a title buffer) does not fault into our
// handler: where a unit is write-guarded it fails (ERROR_NOACCESS), and the
// title retries it forever (run 1127: the loader stopped at 591 textures).
// `Engine::kernel_will_write` opens the guarded units of the range before the
// syscall and holds them open (no re-arm of a texture guard or a CPU watch
// closes them); `kernel_wrote` after it says the bytes are there: the textures
// over the range are marked (the write log, at every alias), the CPU watches'
// units are dirty, a backed page's bytes are pushed.

/// What the kernel does with a write of `len` bytes at `va`: it lands in each
/// unit the OS lets it write, and **fails** where the unit is guarded.
fn kernel_store(t: &Env, va: u64, len: u64) {
    let mut at = va;
    while at < va + len {
        let base = at & !(PAGE - 1);
        let page = t.e.pages.phys_at(base).expect("mapped");
        let off = (at - base) as u32;
        let unit = off / UNIT;
        assert_eq!(
            t.os.unit(page, unit),
            Protect::Open,
            "the kernel's write failed (ERROR_NOACCESS) at {at:#x}: its unit is guarded"
        );
        let n = (U - u64::from(off) % U).min(va + len - at);
        t.mem.write(page, off, &vec![0xAB; n as usize]);
        at += n;
    }
}

/// The ReadFile of the run: open, the kernel writes, the bytes are there. The
/// texture is marked when the write ends, not before, and its units are held
/// open until then.
#[test]
fn a_kernel_write_into_a_guarded_texture_page_succeeds_and_marks_the_texture_at_its_end() {
    let t = tenv();
    let id = TextureId(7);
    let src = Range::new(t.va(2, 0), 2 * PAGE);
    t.e.textures.watch(id, src); // as `tex::create` does
    assert!(t.e.guard_texture_source(id, &[src]));
    let r = Range::new(t.va(2, 2) + 0x100, 3 * U); // units 2..=5
    let w = t.e.kernel_will_write(r);
    for u in 2..=5 {
        assert_eq!(t.os.unit(pg(2), u), Protect::Open, "unit {u}");
    }
    assert_eq!(
        t.os.unit(pg(2), 8),
        Protect::WriteGuard,
        "the rest is guarded"
    );
    assert!(
        marks(&t.e).is_empty(),
        "nothing is marked before the bytes are there"
    );
    kernel_store(&t, r.start, r.end - r.start);
    t.e.kernel_wrote(w);
    assert_eq!(marks(&t.e), vec![(id, r)]);
    // The upload's re-arm closes the units again.
    t.e.rearm_texture_source(id);
    for u in 2..=5 {
        assert_eq!(t.os.unit(pg(2), u), Protect::WriteGuard, "unit {u}");
    }
    assert_eq!(texsrc(&t).kernel_writes, 1);
}

/// A re-arm from another thread's release hook, while the syscall is under
/// way, must not guard the units again (the kernel's write would fail); it
/// leaves them open and counts it, and the re-arm after the write closes them.
#[test]
fn a_re_arm_while_a_kernel_write_is_under_way_leaves_its_units_open() {
    let t = tenv();
    let id = TextureId(7);
    let src = Range::new(t.va(2, 0), PAGE);
    t.e.textures.watch(id, src);
    assert!(t.e.guard_texture_source(id, &[src]));
    let r = Range::new(t.va(2, 0), 2 * U);
    let w = t.e.kernel_will_write(r);
    t.e.rearm_texture_source(id); // another thread's hook
    assert_eq!(t.os.unit(pg(2), 0), Protect::Open);
    assert_eq!(t.os.unit(pg(2), 1), Protect::Open);
    kernel_store(&t, r.start, 2 * U);
    t.e.kernel_wrote(w);
    assert!(texsrc(&t).kernel_rearms_deferred >= 1);
    assert_eq!(marks(&t.e).len(), 1);
    t.e.rearm_texture_source(id);
    assert_eq!(t.os.unit(pg(2), 0), Protect::WriteGuard);
    assert_eq!(t.os.unit(pg(2), 1), Protect::WriteGuard);
}

/// Two writes on one unit: it stays open until both have ended.
#[test]
fn overlapping_kernel_writes_hold_a_unit_until_the_last_one_ends() {
    let t = tenv();
    let id = TextureId(7);
    let src = Range::new(t.va(2, 0), PAGE);
    t.e.textures.watch(id, src);
    assert!(t.e.guard_texture_source(id, &[src]));
    let a = t.e.kernel_will_write(Range::new(t.va(2, 0), 2 * U));
    let b = t.e.kernel_will_write(Range::new(t.va(2, 1), 2 * U));
    t.e.kernel_wrote(a);
    t.e.rearm_texture_source(id);
    assert_eq!(t.os.unit(pg(2), 0), Protect::WriteGuard, "only a's");
    assert_eq!(t.os.unit(pg(2), 1), Protect::Open, "b still writes it");
    assert_eq!(t.os.unit(pg(2), 2), Protect::Open);
    t.e.kernel_wrote(b);
    t.e.rearm_texture_source(id);
    assert!(t.os.all(pg(2), Protect::WriteGuard));
}

/// A CPU watch (a descriptor heap): the kernel's write opens its unit, a take
/// during the write does not guard it again (a unit the watch already knew
/// stays open as a hot one), and the unit is reported once the write ends.
#[test]
fn a_kernel_write_into_a_cpu_watched_page_succeeds_and_is_reported_at_its_end() {
    let t = tenv();
    let w = t.e.watch_cpu(Range::new(t.va(2, 0), PAGE));
    let at = t.va(2, 3);
    t.write(at, &[1]); // an earlier store: dirty
    let k = t.e.kernel_will_write(Range::new(at, U));
    // A take during the write: the unit stays open.
    assert_eq!(t.take(w), vec![unit(at)]);
    assert_eq!(t.os.unit(pg(2), 3), Protect::Open, "not guarded again");
    kernel_store(&t, at, U);
    t.e.kernel_wrote(k);
    assert_eq!(t.take(w), vec![unit(at)], "reported once it is there");
    // And one the watch had not seen: open, then dirty at the end.
    let at = t.va(2, 7);
    let k = t.e.kernel_will_write(Range::new(at, U));
    assert_eq!(
        t.take(w),
        vec![],
        "nothing is dirty before the bytes are there"
    );
    kernel_store(&t, at, U);
    t.e.kernel_wrote(k);
    assert!(t.take(w).contains(&unit(at)));
}

/// A page the card backed (CPU-owned, guarded by the card path): opened for
/// the kernel, and its bytes are pushed once the write ends.
#[test]
fn a_kernel_write_into_a_backed_page_is_pushed_when_it_ends() {
    let t = tenv();
    let plan = t.e.begin_submission(1, &[Range::new(t.va(2, 0), 4)]);
    t.e.backed(pg(2), Backing { block: 0, page: 2 });
    t.e.arm(&plan);
    t.e.take_binds();
    let r = Range::new(t.va(2, 4), U);
    let k = t.e.kernel_will_write(r);
    assert_eq!(t.os.unit(pg(2), 4), Protect::Open);
    kernel_store(&t, r.start, U);
    t.e.kernel_wrote(k);
    let plan = t.e.begin_submission(2, &[]);
    assert_eq!(plan.push.runs.len(), 1, "{:?}", plan.push);
    assert_eq!(
        (
            plan.push.runs[0].page,
            plan.push.runs[0].offset,
            plan.push.runs[0].len
        ),
        (pg(2), 4 * UNIT, UNIT)
    );
}

/// A page the card owns (no access): fetched back first, as a touch would,
/// then opened for the kernel.
#[test]
fn a_kernel_write_into_a_card_owned_page_fetches_it_first() {
    struct C;
    impl crate::engine::CopyBackExec for C {
        fn copy_back(&self, _: &crate::own::CopyBackPlan) -> bool {
            true
        }
    }
    let t = tenv();
    t.e.set_copy_back(Box::new(C));
    let plan = t.e.begin_submission(1, &[Range::new(t.va(2, 0), 4)]);
    t.e.backed(pg(2), Backing { block: 0, page: 2 });
    t.e.arm(&plan);
    t.e.take_binds();
    // The whole page (a claim of `+0, 0x40` owns unit 0 only, W41-2).
    t.e.end_submission(&[Range::new(t.va(2, 0), 16 * U)], GpuEpoch([1, 0, 0]));
    assert!(t.os.all(pg(2), Protect::NoAccess));
    let r = Range::new(t.va(2, 8), U);
    let k = t.e.kernel_will_write(r);
    assert_eq!(t.os.unit(pg(2), 8), Protect::Open);
    assert_eq!(t.os.unit(pg(2), 9), Protect::WriteGuard, "fetched, guarded");
    kernel_store(&t, r.start, U);
    t.e.kernel_wrote(k);
}

/// Memory nothing guards (guards off, a class A texture, or just a heap
/// buffer): the write ends by marking the textures over it, so a texture
/// whose bytes the loader reads in is uploaded; memory with no home records
/// nothing.
#[test]
fn a_kernel_write_marks_the_textures_over_unguarded_memory_and_ignores_homeless_memory() {
    let t = tenv();
    let id = TextureId(3);
    t.e.textures.watch(id, Range::new(t.va(4, 0), PAGE)); // no guard
    let r = Range::new(t.va(4, 2), 2 * U);
    let k = t.e.kernel_will_write(r);
    assert_eq!(t.os.unit(pg(4), 2), Protect::Open);
    t.e.kernel_wrote(k);
    assert_eq!(marks(&t.e), vec![(id, r)]);
    // A buffer outside every home, and an empty write.
    let k = t.e.kernel_will_write(Range::new(0x10_0000, 4096));
    t.e.kernel_wrote(k);
    let k = t.e.kernel_will_write(Range::new(t.va(4, 0), 0));
    t.e.kernel_wrote(k);
    let plan = t.e.begin_submission(9, &[]);
    assert!(plan.homeless.is_empty() && plan.dirty_textures.is_empty());
}

/// Cost of the table work for 10,000 scattered units and a 460 KiB hot ring
/// on the fake OS (no syscalls, no faults): run by hand, see xmem's test for
/// the real numbers.
#[test]
#[ignore = "bench: prints numbers"]
fn bench_take_cost_on_the_fake_os() {
    use std::time::Instant;
    const PAGES: u64 = 160;
    let e = Arc::new(Engine::new(Range::new(A, 256 * PAGE)));
    let os = Arc::new(Os::default());
    e.set_protector(Box::new(P(os.clone())));
    // Backing memory for 160 pages is not in `Mem`: no page bytes, so hot
    // units are reported unhashed; this measures the table only.
    for k in 0..PAGES {
        e.map(A + k * PAGE, pg(k as u32));
    }
    let w = e.watch_cpu(Range::new(A, PAGES * PAGE));
    let mut out = Vec::new();
    let t0 = Instant::now();
    let n = 10_000u64;
    for i in 0..n {
        let u = (i * 7919) % (PAGES * 16);
        let (page, off) = (u / 16, (u % 16) * U);
        let _ = e.on_touch(pg(page as u32), off as u32, true);
    }
    let faults = t0.elapsed();
    let t1 = Instant::now();
    e.take_cpu_writes(w, &mut out);
    println!(
        "fake os: {} faults {:?} ({:?} each); take {:?} reported {} ranges",
        n,
        faults,
        faults / n as u32,
        t1.elapsed(),
        out.len()
    );
}

/// Model-checked tests (loom, t3 only; see `crate::sync`).
///
/// The consumer is modelled by a mirror of the unit's first byte, read after
/// a take that reported the unit (as vkdesc reads the bytes after the take).
/// A take that races a store may or may not report it; the safety property
/// is that after one more take the mirror is current: a store is reported by
/// the take it raced or by the next, never by neither.
// ---- batched remaps (`Engine::map_many` / `unmap_many`) ----------------------

fn protects(t: &Env) -> u64 {
    *t.os.protects.lock().unwrap()
}

/// A view's pages mapped in one call under a watch end as one map a page
/// leaves them (new pages guarded, old ones let go, each unit reported once),
/// with one protector call for the view instead of one a page; unmapped in one
/// call, likewise.
#[test]
fn map_many_under_a_watch_is_one_protector_call_with_the_same_result() {
    let t = env();
    let w = t.e.watch_cpu(Range::new(t.va(2, 0), 3 * PAGE));
    assert_eq!(t.take(w), vec![]);
    let before = protects(&t);
    let taken = t.e.map_many(&[
        (t.va(2, 0), pg(5)),
        (t.va(3, 0), pg(6)),
        (t.va(4, 0), pg(7)),
    ]);
    assert_eq!(taken, vec![true; 3]);
    assert_eq!(protects(&t) - before, 1, "one protector call for the view");
    for p in [5, 6, 7] {
        assert!(t.os.all(pg(p), Protect::WriteGuard), "page {p} guarded");
    }
    for p in [2, 3, 4] {
        assert!(t.os.all(pg(p), Protect::Open), "page {p} let go");
        assert_eq!(t.e.guards.tracked(pg(p)), None);
    }
    assert_eq!(t.e.cpu_watch_counters().remaps, 3);
    assert_eq!(t.take(w), vec![Range::new(t.va(2, 0), 3 * PAGE)]);
    assert_eq!(t.take(w), vec![]);
    // A store through the new pages is reported; one to an old page is
    // nobody's.
    t.write(t.va(3, 4), &[7]);
    assert_eq!(t.take(w), vec![unit(t.va(3, 4))]);
    assert_eq!(t.e.on_touch(pg(3), 0x4000, true), Touch::NotOurs);

    let before = protects(&t);
    t.e.unmap_many(&[t.va(2, 0), t.va(3, 0), t.va(4, 0)]);
    assert_eq!(protects(&t) - before, 1);
    for p in [5, 6, 7] {
        assert!(t.os.all(pg(p), Protect::Open), "page {p} let go");
    }
    assert_eq!(t.e.cpu_watch_counters().unmapped_units, 48);
    // An unmap of an address with nothing mapped is no call at all.
    let before = protects(&t);
    t.e.unmap_many(&[t.va(2, 0)]);
    assert_eq!(protects(&t), before);
}

/// Two pages of one watch swapped in one call: each is let go by one move and
/// taken by the other, so the call carries an open and a guard of the same
/// units. Applied in any order after `fold_ops` (the fake protector reverses
/// them), both pages end guarded, as two single maps leave them.
#[test]
fn map_many_that_lets_go_and_takes_a_page_in_one_call_leaves_it_guarded() {
    let t = env();
    *t.os.reorder.lock().unwrap() = true;
    let w = t.e.watch_cpu(Range::new(t.va(2, 0), 2 * PAGE));
    assert_eq!(t.take(w), vec![]);
    // Page 4 moves to va 2 and page 2 to va 3; page 3 is let go.
    t.e.map_many(&[(t.va(2, 0), pg(4)), (t.va(3, 0), pg(2))]);
    assert!(t.os.all(pg(4), Protect::WriteGuard));
    assert!(
        t.os.all(pg(2), Protect::WriteGuard),
        "let go by the first move, taken by the second: guarded"
    );
    assert!(t.os.all(pg(3), Protect::Open));
    assert_eq!(t.take(w), vec![Range::new(t.va(2, 0), 2 * PAGE)]);
    // Every unit of both pages still faults into the watch.
    for (va, p) in [(t.va(2, 5), pg(4)), (t.va(3, 9), pg(2))] {
        let f = t.faults();
        t.write(va, &[1]);
        assert_eq!(t.faults(), f + 1, "a store to {p:?} faulted");
    }
    assert_eq!(t.take(w), vec![unit(t.va(2, 5)), unit(t.va(3, 9))]);

    // And back, the other way round, in one call.
    t.e.map_many(&[(t.va(3, 0), pg(4)), (t.va(2, 0), pg(2))]);
    assert!(t.os.all(pg(2), Protect::WriteGuard));
    assert!(t.os.all(pg(4), Protect::WriteGuard));
}

/// A texture source's view mapped and unmapped in one call each: one
/// protector call, the new pages guarded (a store marks the texture), the
/// old ones let go.
#[test]
fn map_many_under_a_texture_source_is_one_protector_call() {
    let t = tenv();
    *t.os.reorder.lock().unwrap() = true;
    let id = TextureId(9);
    assert!(t.e.guard_texture_source(id, &[Range::new(A + 20 * PAGE, 4 * PAGE)]));
    assert_eq!(texsrc(&t).unmapped_units, 64);
    let before = protects(&t);
    let maps: Vec<(u64, PhysPage)> = (0..4u64)
        .map(|k| (A + (20 + k) * PAGE, pg(k as u32 + 2)))
        .collect();
    assert_eq!(t.e.map_many(&maps), vec![true; 4]);
    assert_eq!(protects(&t) - before, 1);
    assert_eq!(texsrc(&t).unmapped_units, 0);
    assert_eq!(texsrc(&t).remaps, 4);
    for p in 2..6 {
        assert!(t.os.all(pg(p), Protect::WriteGuard), "page {p} guarded");
    }
    t.e.on_touch(pg(4), 0x2000, true);
    assert_eq!(marks(&t.e), vec![(id, Range::new(A + 22 * PAGE, PAGE))]);

    let before = protects(&t);
    t.e.unmap_many(&maps.iter().map(|m| m.0).collect::<Vec<_>>());
    assert_eq!(protects(&t) - before, 1);
    for p in 2..6 {
        assert!(t.os.all(pg(p), Protect::Open), "page {p} let go");
    }
    assert_eq!(texsrc(&t).unmapped_units, 64);
}

/// A map outside the page table's window is not taken, and costs no
/// protector call.
#[test]
fn map_many_outside_the_window_is_not_taken() {
    let t = env();
    let _w = t.e.watch_cpu(Range::new(t.va(2, 0), PAGE));
    let before = protects(&t);
    let out = A + (POOL_PAGES + 4) * PAGE;
    assert_eq!(t.e.map_many(&[(out, pg(5))]), vec![false]);
    assert_eq!(protects(&t), before);
}

// ---- remaps without protection changes (guard::RemapModes) -------------------

/// `tenv` with the remap modes on (deferred arm, lazy release, exact).
fn renv() -> Env {
    let t = tenv();
    t.e.guards.set_remap_modes(crate::guard::RemapModes {
        defer: true,
        lazy: true,
        exact: true,
    });
    t
}

/// A remap under a texture guard changes no protection: the new page is
/// left open with the texture marked for it (as after a store), the old one
/// stays armed. A store to the new page is in the read after the re-arm; the
/// re-arm guards it, and the next store marks again. A store to the old page
/// opens it whole and it is forgotten.
#[test]
fn a_deferred_remap_marks_the_texture_and_its_re_arm_guards_the_new_page() {
    let t = renv();
    let id = TextureId(4);
    assert!(t.e.guard_texture_source(id, &[Range::new(t.va(2, 0), 2 * PAGE)]));
    assert!(t.os.all(pg(2), Protect::WriteGuard));
    assert!(marks(&t.e).is_empty());

    let before = protects(&t);
    assert_eq!(t.e.map(t.va(2, 0), pg(5)), Some(pg(2)));
    assert_eq!(protects(&t), before, "no protection change");
    assert!(t.os.all(pg(5), Protect::Open), "the new page is left open");
    assert_eq!(t.e.guards.tracked(pg(5)), Some(Protect::WriteGuard));
    assert!(
        t.os.all(pg(2), Protect::WriteGuard),
        "the old page stays armed"
    );
    let c = texsrc(&t);
    assert_eq!(
        (c.remaps, c.remap_deferred, c.remap_deferred_units),
        (1, 1, 16)
    );
    assert_eq!((c.lazy_kept, c.lazy_faults), (1, 0));

    // A store before the consumer's re-arm takes no fault and is in its read.
    let faults = texsrc(&t).faults;
    t.write(t.va(2, 3), &[0xab]);
    assert_eq!(texsrc(&t).faults, faults);
    assert_eq!(marks(&t.e), vec![(id, Range::new(t.va(2, 0), PAGE))]);
    t.e.rearm_texture_source(id);
    assert!(t.os.all(pg(5), Protect::WriteGuard), "the re-arm guards it");
    assert_eq!(t.mem.read(pg(5), 3 * UNIT, 1), vec![0xab]);
    // The next store faults and marks again.
    t.write(t.va(2, 7), &[1]);
    assert_eq!(texsrc(&t).faults, faults + 1);
    assert_eq!(marks(&t.e), vec![(id, Range::new(t.va(2, 0), PAGE))]);
    t.e.rearm_texture_source(id);

    // The old page is nobody's: its first store opens it whole, forgotten.
    assert!(is_watched(&t.e.on_touch(pg(2), 0x1000, true)));
    assert!(t.os.all(pg(2), Protect::Open));
    assert_eq!(t.e.guards.tracked(pg(2)), None);
    assert_eq!(texsrc(&t).lazy_faults, 1);
    assert!(marks(&t.e).is_empty(), "nobody's store marks nothing");
    assert_eq!(t.e.on_touch(pg(2), 0x1000, true), Touch::NotOurs);
    assert_nothing_for_the_card(&t.e, 1);
}

/// A page kept armed by a lazy release is taken again by a remap with no
/// protection change and no mark of its own: it is armed, so a store faults
/// and marks the texture there.
#[test]
fn a_lazily_released_page_is_taken_again_with_no_protection_change() {
    let t = renv();
    let id = TextureId(4);
    assert!(t.e.guard_texture_source(id, &[Range::new(t.va(2, 0), PAGE)]));
    t.e.map(t.va(2, 0), pg(5)); // pg 2 kept armed, pg 5 left open
    marks(&t.e);
    t.e.rearm_texture_source(id); // pg 5 armed
    let before = protects(&t);
    assert_eq!(t.e.map(t.va(2, 0), pg(2)), Some(pg(5)));
    assert_eq!(protects(&t), before, "both pages are armed already");
    assert!(t.os.all(pg(2), Protect::WriteGuard));
    assert!(t.os.all(pg(5), Protect::WriteGuard));
    assert!(marks(&t.e).is_empty(), "an armed page needs no mark");
    let f = texsrc(&t).faults;
    t.write(t.va(2, 1), &[1]);
    assert_eq!(texsrc(&t).faults, f + 1, "the store faults into the guard");
    assert_eq!(marks(&t.e), vec![(id, Range::new(t.va(2, 0), PAGE))]);
    assert_eq!(texsrc(&t).lazy_kept, 2);
}

/// A remap onto a page a CPU watch covers, or one the card has, is armed as
/// before (never deferred): the watch and the card path see every store.
#[test]
fn a_page_a_cpu_watch_or_the_card_has_is_never_deferred() {
    let t = renv();
    let id = TextureId(4);
    assert!(t.e.guard_texture_source(id, &[Range::new(t.va(2, 0), 2 * PAGE)]));
    // A CPU watch shows page 6 at an address of its own.
    t.e.map(A + 20 * PAGE, pg(6));
    let w = t.e.watch_cpu(Range::new(A + 20 * PAGE, PAGE));
    assert_eq!(t.take(w), vec![]);
    t.e.map(t.va(2, 0), pg(6));
    assert!(t.os.all(pg(6), Protect::WriteGuard));
    // The card backed page 7.
    let (ops, _) = t.e.guards.after_push(&[pg(7)], &[]);
    assert_eq!(ops.len(), 1);
    P(t.os.clone()).protect(&ops);
    t.e.map(t.va(3, 0), pg(7));
    assert_eq!(texsrc(&t).remap_deferred, 0);
    assert!(t.os.all(pg(7), Protect::WriteGuard));
    assert!(marks(&t.e).is_empty());
    // Each store faults: the texture is marked (the unit: a CPU watch's
    // units and a card page's open one at a time), the watch hears its own.
    t.write(A + 20 * PAGE + 5 * U, &[1]);
    assert_eq!(marks(&t.e), vec![(id, unit(t.va(2, 5)))]);
    assert_eq!(t.take(w), vec![unit(A + 20 * PAGE + 5 * U)]);
    assert!(is_watched(&t.e.on_touch(pg(7), 0x3000, true)));
    assert_eq!(marks(&t.e), vec![(id, unit(t.va(3, 3)))]);
}

/// Two textures at two addresses of one page: each remap defers and marks;
/// one texture's re-arm arms the page, which closes the other's open units
/// (its mark is in already), and the next store marks both again.
#[test]
fn a_page_deferred_under_two_textures_is_guarded_by_the_first_re_arm() {
    let t = renv();
    let (a, b) = (TextureId(1), TextureId(2));
    assert!(t.e.guard_texture_source(a, &[Range::new(t.va(2, 0), PAGE)]));
    assert!(t.e.guard_texture_source(b, &[Range::new(A + 20 * PAGE, PAGE)]));
    t.e.map(A + 20 * PAGE, pg(5));
    t.e.map(t.va(2, 0), pg(5));
    assert!(t.os.all(pg(5), Protect::Open));
    assert_eq!(texsrc(&t).remap_deferred, 2);
    assert_eq!(
        marks(&t.e),
        vec![
            (a, Range::new(t.va(2, 0), PAGE)),
            (b, Range::new(A + 20 * PAGE, PAGE))
        ]
    );
    t.e.rearm_texture_source(a);
    assert!(t.os.all(pg(5), Protect::WriteGuard));
    let before = protects(&t);
    t.e.rearm_texture_source(b);
    assert_eq!(protects(&t), before, "a's re-arm closed b's units");
    t.write(t.va(2, 4), &[1]);
    assert_eq!(
        marks(&t.e),
        vec![
            (a, Range::new(t.va(2, 0), PAGE)),
            (b, Range::new(A + 20 * PAGE, PAGE))
        ]
    );
}

/// With `exact`, a page let go with nothing armed (a deferred page whose
/// texture is unguarded before its re-arm) is forgotten with no protection
/// change; without `lazy`, an armed page a remap lets go opens as before.
#[test]
fn a_page_let_go_with_nothing_armed_is_forgotten_with_no_protection_change() {
    let t = tenv();
    t.e.guards.set_remap_modes(crate::guard::RemapModes {
        defer: true,
        lazy: false,
        exact: true,
    });
    let id = TextureId(4);
    assert!(t.e.guard_texture_source(id, &[Range::new(t.va(2, 0), PAGE)]));
    t.e.map(t.va(2, 0), pg(5));
    assert!(t.os.all(pg(2), Protect::Open), "not lazy: opened");
    assert_eq!(t.e.guards.tracked(pg(2)), None);
    let before = protects(&t);
    t.e.unguard_texture_source(id);
    assert_eq!(protects(&t), before);
    assert_eq!(t.e.guards.tracked(pg(5)), None);
    assert!(t.os.all(pg(5), Protect::Open));
    assert_eq!(texsrc(&t).lazy_empty, 1);
    assert_eq!(t.e.guards.counters().guarded_pages, 0);
}

/// A section's free forgets its lazily released pages.
#[test]
fn a_section_free_forgets_its_lazily_released_pages() {
    let t = renv();
    let id = TextureId(4);
    assert!(t.e.guard_texture_source(id, &[Range::new(t.va(2, 0), PAGE)]));
    t.e.unmap(t.va(2, 0));
    assert_eq!(t.e.guards.tracked(pg(2)), Some(Protect::WriteGuard));
    assert_eq!(texsrc(&t).lazy_kept, 1);
    t.e.drop_section(SectionId(1));
    assert_eq!(t.e.guards.tracked(pg(2)), None);
    assert_eq!(t.e.guards.counters().guarded_pages, 0);
}

/// A kernel write into a lazily released page opens it (it is write-guarded)
/// and succeeds; with nothing armed left, the page is nobody's to fault.
#[test]
fn a_kernel_write_into_a_lazily_released_page_succeeds() {
    let t = renv();
    let id = TextureId(4);
    assert!(t.e.guard_texture_source(id, &[Range::new(t.va(2, 0), PAGE)]));
    t.e.map(A + 20 * PAGE, pg(2)); // a second address of page 2
    t.e.unmap(t.va(2, 0)); // page 2 kept armed, nobody's
    assert!(t.os.all(pg(2), Protect::WriteGuard));
    let r = Range::new(A + 20 * PAGE + 2 * U, 2 * U);
    let w = t.e.kernel_will_write(r);
    kernel_store(&t, r.start, r.end - r.start);
    t.e.kernel_wrote(w);
    // The rest of it is still armed and nobody's: a store opens it whole.
    assert_eq!(t.os.unit(pg(2), 8), Protect::WriteGuard);
    t.write(A + 20 * PAGE + 8 * U, &[1]);
    assert!(t.os.all(pg(2), Protect::Open));
    assert_eq!(t.e.guards.tracked(pg(2)), None);
}

#[cfg(loom)]
mod loom_tests {
    use super::*;
    use crate::sync::thread;

    fn first_byte(t: &Env) -> u8 {
        t.mem.read(pg(0), 0, 1)[0]
    }

    /// A store (fault, open, store) racing a take of its unit.
    #[test]
    fn loom_a_write_fault_racing_a_take_is_reported_by_that_take_or_the_next() {
        loom::model(|| {
            let t = Arc::new(env());
            let at = t.va(0, 0);
            let w = t.e.watch_cpu(Range::new(at, U));
            let writer = {
                let t = t.clone();
                thread::spawn(move || t.write(at, &[0xAB]))
            };
            let mut mirror = 0;
            if !t.take(w).is_empty() {
                mirror = first_byte(&t);
            }
            writer.join().unwrap();
            if !t.take(w).is_empty() {
                mirror = first_byte(&t);
            }
            assert_eq!(mirror, 0xAB, "the store was lost");
            // Guarded again, or hot and open: a fault that a take re-armed
            // faults again, so both takes can find the unit dirty (hot).
            let hot = t.e.cpu_watch_counters().hot_units;
            assert!(
                matches!(
                    (t.os.unit(pg(0), 0), hot),
                    (Protect::WriteGuard, 0) | (Protect::Open, 1)
                ),
                "{:?} {hot}",
                t.os.unit(pg(0), 0)
            );
        });
    }

    /// A hot unit that is re-guarded by a take (its eighth unchanged one)
    /// while a store lands: the store is reported by that take (its second
    /// hash) or faults and is reported by the next.
    #[test]
    fn loom_the_re_guard_of_a_hot_unit_racing_a_store_never_loses_it() {
        loom::model(|| {
            let t = Arc::new(env());
            let at = t.va(0, 0);
            let w = t.e.watch_cpu(Range::new(at, U));
            t.write(at, &[1]);
            t.take(w);
            t.write(at, &[2]);
            t.take(w); // hot
            for _ in 0..7 {
                assert!(t.take(w).is_empty());
            }
            assert_eq!(t.os.unit(pg(0), 0), Protect::Open);
            let mut mirror = first_byte(&t);
            assert_eq!(mirror, 2);
            let writer = {
                let t = t.clone();
                thread::spawn(move || t.write(at, &[3]))
            };
            if !t.take(w).is_empty() {
                mirror = first_byte(&t);
            }
            writer.join().unwrap();
            if !t.take(w).is_empty() {
                mirror = first_byte(&t);
            }
            assert_eq!(mirror, 3, "the store was lost");
        });
    }

    /// A remap, a store fault and a take at once: no deadlock between the
    /// page table, the protect lock and the guard table, and the address is
    /// reported (the remap marks it) by that take or the next.
    #[test]
    fn loom_a_remap_racing_a_fault_and_a_take_reports_the_address() {
        loom::model(|| {
            let t = Arc::new(env());
            let at = t.va(0, 0);
            let w = t.e.watch_cpu(Range::new(at, U));
            let writer = {
                let t = t.clone();
                thread::spawn(move || {
                    let _ = t.e.on_touch(pg(0), 0, true);
                })
            };
            let mapper = {
                let t = t.clone();
                thread::spawn(move || {
                    t.e.map(t.va(0, 0), pg(1));
                })
            };
            let mut seen = !t.take(w).is_empty();
            writer.join().unwrap();
            mapper.join().unwrap();
            seen |= !t.take(w).is_empty();
            assert!(seen, "the remap was not reported");
            assert_eq!(t.e.pages.phys_at(at), Some(pg(1)));
            assert_eq!(t.os.unit(pg(1), 0), Protect::WriteGuard);
            assert_eq!(t.os.unit(pg(0), 0), Protect::Open);
        });
    }

    // ---- texture-source guards (WP-M20b) ----------------------------------

    /// The consumer's round, as vk_tex's release hook runs it: take the
    /// plan's marks; for a marked texture, re-arm, then read the bytes.
    fn round(t: &Env, id: TextureId, mirror: &mut u8) {
        // `take_marked` is the part of `begin_submission` that matters here
        // (the carry's take); the rest of the plan would only widen the model.
        if t.e.take_marked().iter().any(|m| m.0 == id) {
            t.e.rearm_texture_source(id);
            *mirror = first_byte(t);
        }
    }

    /// A store (fault, mark, open, store) racing the consumer's round: the
    /// store is in the round's read, or marks the texture for the next round.
    /// After one more round the mirror is current, whatever the interleaving.
    #[test]
    fn loom_a_store_racing_a_re_arm_is_in_the_read_or_marked_for_the_next_round() {
        loom::model(|| {
            let t = Arc::new(tenv());
            let id = TextureId(1);
            let at = t.va(0, 0);
            assert!(t.e.guard_texture_source(id, &[Range::new(at, PAGE)]));
            let writer = {
                let t = t.clone();
                thread::spawn(move || t.write(at, &[0xAB]))
            };
            let mut mirror = 0;
            round(&t, id, &mut mirror);
            writer.join().unwrap();
            round(&t, id, &mut mirror);
            assert_eq!(mirror, 0xAB, "the store was lost");
        });
    }

    /// Two stores to two pages of one texture and a round: nothing is lost.
    #[test]
    fn loom_stores_to_two_pages_and_a_round_lose_nothing() {
        loom::model(|| {
            let t = Arc::new(tenv());
            let id = TextureId(1);
            assert!(t.e.guard_texture_source(id, &[Range::new(t.va(0, 0), 2 * PAGE)]));
            let spawn = |k: u64, v: u8| {
                let t = t.clone();
                thread::spawn(move || t.write(t.va(k, 0), &[v]))
            };
            let (a, b) = (spawn(0, 0x11), spawn(1, 0x22));
            let both = |t: &Env| (t.mem.read(pg(0), 0, 1)[0], t.mem.read(pg(1), 0, 1)[0]);
            let mut mirror = (0, 0);
            if t.e.take_marked().iter().any(|m| m.0 == id) {
                t.e.rearm_texture_source(id);
                mirror = both(&t);
            }
            a.join().unwrap();
            b.join().unwrap();
            if t.e.take_marked().iter().any(|m| m.0 == id) {
                t.e.rearm_texture_source(id);
                mirror = both(&t);
            }
            assert_eq!(mirror, (0x11, 0x22), "a store was lost");
        });
    }

    /// A fault (protect → table → carry), a round (carry; protect → table)
    /// and a remap (page table; protect → table) at once: no deadlock, and the
    /// protections end as the table says.
    #[test]
    fn loom_a_fault_a_round_and_a_remap_do_not_deadlock() {
        loom::model(|| {
            let t = Arc::new(tenv());
            let id = TextureId(1);
            let at = t.va(0, 0);
            assert!(t.e.guard_texture_source(id, &[Range::new(at, PAGE)]));
            let writer = {
                let t = t.clone();
                thread::spawn(move || {
                    let _ = t.e.on_touch(pg(0), 0, true);
                })
            };
            let mapper = {
                let t = t.clone();
                thread::spawn(move || {
                    t.e.map(t.va(0, 0), pg(1));
                })
            };
            let mut mirror = 0;
            round(&t, id, &mut mirror);
            writer.join().unwrap();
            mapper.join().unwrap();
            assert_eq!(t.e.pages.phys_at(at), Some(pg(1)));
            assert_eq!(t.e.guards.tracked(pg(0)), None);
            assert!(t.os.all(pg(0), Protect::Open));
            // The new page is guarded unless a store to it was opened since.
            assert_eq!(t.e.guards.tracked(pg(1)), Some(Protect::WriteGuard));
            let c = t.e.texture_source_counters();
            assert_eq!((c.live, c.pages_guarded), (1, 1));
        });
    }

    /// A kernel write (will-write, the kernel's store, wrote) racing the
    /// consumer's rounds (the plan, the re-arm, the read): the kernel's store
    /// never meets a guarded unit (`kernel_store` fails the test if it does:
    /// a re-arm closed what the write needs), and the store is in a read
    /// after one more round.
    #[test]
    fn loom_a_kernel_write_racing_a_re_arm_never_fails_and_is_never_lost() {
        loom::model(|| {
            let t = Arc::new(tenv());
            let id = TextureId(1);
            let at = t.va(0, 0);
            t.e.textures.watch(id, Range::new(at, PAGE));
            assert!(t.e.guard_texture_source(id, &[Range::new(at, PAGE)]));
            let kernel = {
                let t = t.clone();
                thread::spawn(move || {
                    let k = t.e.kernel_will_write(Range::new(at, U));
                    kernel_store(&t, at, 1);
                    t.e.kernel_wrote(k);
                })
            };
            // Another thread's release hook re-arms the texture meanwhile (it
            // had an earlier mark): the kernel's store must still land.
            t.e.rearm_texture_source(id);
            kernel.join().unwrap();
            // The write is announced: the plan after it names the texture
            // (one drain, after the join: a second drain racing the record is
            // a shape loom's thread-exit bookkeeping of the log does not
            // model deterministically), the re-arm then closes the unit, and
            // the read after it holds the kernel's byte.
            assert!(
                t.e.drain_dirty_textures().iter().any(|m| m.0 == id),
                "the kernel's write was never announced"
            );
            t.e.rearm_texture_source(id);
            assert_eq!(t.os.unit(pg(0), 0), Protect::WriteGuard);
            assert_eq!(first_byte(&t), 0xAB, "the kernel's bytes were never read");
        });
    }
}

// ---- guard rest (Luna's `VICTORY_GUARD_REST`, `VICTORY_VK_GUARD_REST_US`) ----

/// A unit a fault opened a moment ago rests: the re-arm leaves it open (no
/// protection change) and marks its texture again for the next plan, so a
/// store into it while it rests faults nothing and is read by that plan's
/// consumer. Once the rest is over the next re-arm arms it, and the store
/// after that faults and marks as before.
#[test]
fn a_unit_just_written_rests_open_and_is_marked_at_every_asking() {
    let t = tenv();
    let id = TextureId(21);
    let r = Range::new(t.va(2, 0), PAGE);
    t.e.guards.set_guard_rest_us(10_000_000, false);
    assert!(t.e.guard_texture_source(id, &[r]));
    let first = |t: &Env| t.mem.read(pg(2), 0, 1)[0];

    t.write(t.va(2, 0), &[1]);
    assert_eq!(marks(&t.e), vec![(id, r)], "the fault's mark");
    t.e.rearm_texture_source(id);
    assert!(t.os.all(pg(2), Protect::Open), "resting: left open");
    let c = texsrc(&t);
    assert_eq!((c.rested_units, c.rest_marks, c.rearms), (16, 1, 0));
    // A store while it rests: no fault, but the texture is asked about again.
    let faults = c.faults;
    t.write(t.va(2, 0), &[2]);
    assert_eq!(texsrc(&t).faults, faults, "no fault while it rests");
    assert_eq!(marks(&t.e), vec![(id, r)], "marked again by the re-arm");
    // Still resting: marked again at the next asking too.
    t.e.rearm_texture_source(id);
    assert_eq!(first(&t), 2, "the read after the re-arm holds the store");
    assert_eq!(marks(&t.e), vec![(id, r)]);
    // The rest is over: the re-arm arms, nothing is marked for it.
    t.e.guards.set_guard_rest_us(0, false);
    t.e.rearm_texture_source(id);
    assert!(t.os.all(pg(2), Protect::WriteGuard), "armed after its rest");
    assert!(marks(&t.e).is_empty(), "nothing open, nothing marked");
    // And a store after it faults and marks as ever.
    t.write(t.va(2, 0), &[3]);
    assert_eq!(texsrc(&t).faults, faults + 1);
    assert_eq!(marks(&t.e), vec![(id, r)]);
}

/// The rest ends by time: a unit opened longer ago than the rest is armed
/// by the next re-arm.
#[test]
fn a_rest_ends_with_its_time() {
    let t = tenv();
    let id = TextureId(22);
    t.e.guards.set_guard_rest_us(2_000, false);
    assert!(t.e.guard_texture_source(id, &[Range::new(t.va(2, 0), PAGE)]));
    t.write(t.va(2, 0), &[1]);
    let _ = marks(&t.e);
    std::thread::sleep(std::time::Duration::from_millis(5));
    t.e.rearm_texture_source(id);
    assert!(t.os.all(pg(2), Protect::WriteGuard));
    assert_eq!(texsrc(&t).rested_units, 0);
    assert!(marks(&t.e).is_empty());
}

/// Only a unit a write fault opened rests: one a remap left open (deferred
/// arm) is armed by the first re-arm, unless `rest_remap` is on.
#[test]
fn a_unit_a_remap_opened_rests_only_when_asked() {
    for remap in [false, true] {
        let t = renv();
        let id = TextureId(23);
        t.e.guards.set_guard_rest_us(10_000_000, remap);
        let r = Range::new(t.va(2, 0), PAGE);
        assert!(t.e.guard_texture_source(id, &[r]));
        assert!(t.os.all(pg(2), Protect::WriteGuard));
        // The title shows another page there (deferred: left open, marked).
        assert_eq!(t.e.map(t.va(2, 0), pg(7)), Some(pg(2)));
        assert!(t.os.all(pg(7), Protect::Open));
        assert_eq!(texsrc(&t).remap_deferred_units, 16);
        assert_eq!(marks(&t.e), vec![(id, r)], "the remap marked it");
        t.e.rearm_texture_source(id);
        assert_eq!(t.os.all(pg(7), Protect::Open), remap, "remap {remap}");
        assert_eq!(!marks(&t.e).is_empty(), remap);
    }
}

/// The rest's evidence counter: a fault on a unit soon after the re-arm that
/// closed it is a quick re-fault (counted with the rest off, over 3 ms).
#[test]
fn a_fault_soon_after_the_re_arm_is_a_quick_re_fault() {
    let t = tenv();
    let id = TextureId(24);
    assert!(t.e.guard_texture_source(id, &[Range::new(t.va(2, 0), PAGE)]));
    t.write(t.va(2, 0), &[1]);
    assert_eq!(
        texsrc(&t).quick_refaults,
        0,
        "the first fault follows no re-arm"
    );
    t.e.rearm_texture_source(id);
    t.write(t.va(2, 0), &[2]);
    assert_eq!(texsrc(&t).quick_refaults, 1);
}

// ---- a lazy page's new view (`VICTORY_VK_NEW_VIEW_LAZY_OPEN`) ---------------

/// A page a remap took out of its last texture guard stays armed (lazy). A
/// new view of it at an address no watch covers gets nothing, and the table
/// holds the page open from then on (its old views stay stricter); at an
/// address a watch covers its armed units count as before. A store through
/// an old view opens it everywhere and forgets it.
#[test]
fn a_lazy_pages_new_view_is_left_open_and_the_page_opens_in_the_table() {
    let t = renv();
    let g = &t.e.guards;
    for (id, k) in [(TextureId(31), 2u64), (TextureId(32), 3)] {
        assert!(t.e.guard_texture_source(id, &[Range::new(t.va(k, 0), PAGE)]));
    }
    // The title shows other pages there: pages 2 and 3 leave their guards
    // and are kept armed.
    assert_eq!(t.e.map(t.va(2, 0), pg(5)), Some(pg(2)));
    assert_eq!(t.e.map(t.va(3, 0), pg(6)), Some(pg(3)));
    assert_eq!(texsrc(&t).lazy_kept, 2);
    assert!(t.os.all(pg(2), Protect::WriteGuard) && t.os.all(pg(3), Protect::WriteGuard));

    // Page 2 shown where no watch is: nothing to set, open in the table.
    let nowhere = A + (POOL_PAGES + 4) * PAGE;
    assert_eq!(
        g.new_view_units_many(&[pg(2)], &[nowhere]),
        vec![Some((Protect::WriteGuard, 0))]
    );
    assert_eq!(g.tracked_units(pg(2)), Some((Protect::WriteGuard, 0)));
    assert!(
        t.os.all(pg(2), Protect::WriteGuard),
        "old views keep theirs"
    );
    // Page 3 shown where texture 31's guard is: its armed units count.
    assert_eq!(
        g.new_view_units_many(&[pg(3)], &[t.va(2, 0)]),
        vec![Some((Protect::WriteGuard, 0xFFFF))]
    );
    assert_eq!(g.tracked_units(pg(3)), Some((Protect::WriteGuard, 0xFFFF)));
    // (Process-wide counters: other tests may add to them meanwhile.)
    let split = crate::guard::take_new_view_split();
    assert!(split[3] >= 1 && split[4] >= 1, "{split:?}");

    // A store through page 2's old view (read-only there): opened at every
    // view, forgotten.
    assert!(matches!(t.e.on_touch(pg(2), 0x10, true), Touch::Watched(_)));
    assert!(t.os.all(pg(2), Protect::Open));
    assert_eq!(g.tracked(pg(2)), None);
}

// ---- own stores (vk-eliminate-11mb-cpu-watch, `guard/own_write.rs`) --------

/// An own store into a watched page lands in the page through its alias: no
/// fault, the unit stays armed, no take reports it. A title store to the
/// same unit still faults and is reported.
#[test]
fn an_own_store_goes_past_the_watch() {
    let t = env();
    let w = t.e.watch_cpu(Range::new(t.va(2, 0), 2 * PAGE));
    let own = t.e.own_writes(w).expect("a CPU watch has a map");
    assert!(
        std::sync::Arc::ptr_eq(&own, &t.e.own_writes(w).unwrap()),
        "one map"
    );
    assert!(t.e.write_own(&own, t.va(2, 3) + 0x20, &[7, 8, 9]));
    assert_eq!(t.mem.read(pg(2), 3 * UNIT + 0x20, 3), vec![7, 8, 9]);
    assert_eq!(t.faults(), 0);
    assert!(t.os.all(pg(2), Protect::WriteGuard), "still armed");
    assert_eq!(t.take(w), vec![]);
    // Over a 64 KiB page's end: both pages, still no fault.
    let at = t.va(3, 0) - 4;
    assert!(t.e.write_own(&own, at, &[1, 2, 3, 4, 5, 6, 7, 8]));
    assert_eq!(
        t.mem.read(pg(2), 15 * UNIT + (UNIT - 4), 4),
        vec![1, 2, 3, 4]
    );
    assert_eq!(t.mem.read(pg(3), 0, 4), vec![5, 6, 7, 8]);
    assert_eq!(t.take(w), vec![]);
    assert_eq!(t.faults(), 0);
    // The title's own store is the watch's, as before.
    t.write(t.va(2, 3) + 0x40, &[1]);
    assert_eq!(t.faults(), 1);
    assert_eq!(t.take(w), vec![unit(t.va(2, 3))]);
    // Outside the watched range: not the map's.
    assert!(!t.e.write_own(&own, t.va(4, 0), &[1]));
    assert!(!t.e.write_own(&own, t.va(3, 15) + U - 2, &[1, 2, 3, 4]));
    assert_nothing_for_the_card(&t.e, 1);
}

/// Without a page-bytes source with aliases, own stores are the caller's.
#[test]
fn an_own_store_without_an_alias_is_the_callers() {
    let t = env_with(false);
    let w = t.e.watch_cpu(Range::new(t.va(2, 0), PAGE));
    let own = t.e.own_writes(w).unwrap();
    assert!(!t.e.write_own(&own, t.va(2, 0), &[1]));
    // (Known from then on: no second look.)
    assert!(!t.e.write_own(&own, t.va(2, 0), &[1]));
    assert_eq!(t.mem.read(pg(2), 0, 1), vec![0]);
}

/// A remap under the watch: the next own store goes to the new page, never
/// to the old one.
#[test]
fn an_own_store_follows_a_remap() {
    let t = env();
    let w = t.e.watch_cpu(Range::new(t.va(2, 0), PAGE));
    let own = t.e.own_writes(w).unwrap();
    assert!(t.e.write_own(&own, t.va(2, 1), &[1]));
    assert_eq!(t.mem.read(pg(2), UNIT, 1), vec![1]);
    assert_eq!(t.e.map(t.va(2, 0), pg(5)), Some(pg(2)));
    assert!(t.e.write_own(&own, t.va(2, 1), &[2]));
    assert_eq!(t.mem.read(pg(5), UNIT, 1), vec![2]);
    assert_eq!(
        t.mem.read(pg(2), UNIT, 1),
        vec![1],
        "the old page untouched"
    );
    // Unmapped: nothing to store into.
    assert_eq!(t.e.unmap(t.va(2, 0)), Some(pg(5)));
    assert!(!t.e.write_own(&own, t.va(2, 1), &[3]));
    assert_eq!(t.e.map(t.va(2, 0), pg(6)), None);
    assert!(t.e.write_own(&own, t.va(2, 1), &[4]));
    assert_eq!(t.mem.read(pg(6), UNIT, 1), vec![4]);
}

/// A page the card claims or backs: own stores are left to the title
/// address (they must fault: fetch first, or be pushed); an unwatched heap:
/// the same.
#[test]
fn an_own_store_on_a_card_page_or_a_gone_watch_is_the_callers() {
    let t = env();
    let w = t.e.watch_cpu(Range::new(t.va(2, 0), 2 * PAGE));
    let own = t.e.own_writes(w).unwrap();
    assert!(t.e.write_own(&own, t.va(2, 0), &[1]));
    assert!(t.e.write_own(&own, t.va(3, 0), &[1]));
    let _ = t.e.guards.claimed(&[pg(2)]);
    assert!(!t.e.write_own(&own, t.va(2, 0), &[2]));
    assert_eq!(t.mem.read(pg(2), 0, 1), vec![1]);
    assert!(
        t.e.write_own(&own, t.va(3, 0), &[2]),
        "the other page is as it was"
    );
    // Back to the watch alone: past the watch again.
    let _ = t.e.guards.unback(&[pg(2)]);
    assert!(t.e.write_own(&own, t.va(2, 0), &[3]));
    assert_eq!(t.mem.read(pg(2), 0, 1), vec![3]);
    t.e.unwatch_cpu(w);
    assert!(!t.e.write_own(&own, t.va(3, 0), &[4]));
    assert_eq!(t.mem.read(pg(3), 0, 1), vec![2]);
    assert_eq!(t.e.own_writes(w).map(|_| ()), None);
}

/// A texture guard on a watched page: own stores fault as before (the
/// texture must hear of them).
#[test]
fn an_own_store_on_a_texture_page_is_the_callers() {
    let t = tenv();
    let w = t.e.watch_cpu(Range::new(t.va(2, 8), 4 * U));
    let own = t.e.own_writes(w).unwrap();
    assert!(t.e.write_own(&own, t.va(2, 8), &[1]));
    assert!(t.e.guard_texture_source(TextureId(1), &[Range::new(t.va(2, 0), PAGE)]));
    assert!(!t.e.write_own(&own, t.va(2, 8), &[2]));
    assert_eq!(t.mem.read(pg(2), 8 * UNIT, 1), vec![1]);
}

/// Stores in flight on other threads while the page is remapped and
/// claimed: each lands in a page the address showed while it was in
/// flight (never after the change that let the page go), or is refused.
#[test]
fn own_stores_race_remaps_and_claims() {
    let t = env();
    let w = t.e.watch_cpu(Range::new(t.va(2, 0), PAGE));
    let own = t.e.own_writes(w).unwrap();
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let writers: Vec<_> = (0..4)
        .map(|k| {
            let (e, own, stop) = (t.e.clone(), own.clone(), stop.clone());
            std::thread::spawn(move || {
                let mut n = 0u64;
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    // A new value each store: a store landing late shows.
                    if e.write_own(&own, A + 2 * PAGE + k * U, &[n as u8 | 1; 64]) {
                        n += 1;
                    }
                }
                n
            })
        })
        .collect();
    for i in 0..200 {
        // Page 2 or 5 at the address, by turns; page 5 sometimes claimed.
        let (now, other) = if i % 2 == 0 {
            (pg(5), pg(2))
        } else {
            (pg(2), pg(5))
        };
        t.e.map(t.va(2, 0), now);
        // The page let go is no longer written from here on.
        let before = t.mem.read(other, 0, 4 * U as usize);
        std::thread::yield_now();
        assert_eq!(t.mem.read(other, 0, 4 * U as usize), before, "round {i}");
        if i % 7 == 0 {
            let _ = t.e.guards.claimed(&[now]);
            let before = t.mem.read(now, 0, 4 * U as usize);
            std::thread::yield_now();
            assert_eq!(
                t.mem.read(now, 0, 4 * U as usize),
                before,
                "claimed, round {i}"
            );
            let _ = t.e.guards.unback(&[now]);
        }
    }
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let stored: u64 = writers.into_iter().map(|h| h.join().unwrap()).sum();
    assert!(stored > 0);
}

// ---- H32: batched re-arms (`Engine::rearm_texture_sources`) ------------------

/// The batch re-arms every texture of it in one protector call, before the
/// read: a store landing just before the protection is in the read; one
/// after faults and marks its texture for the next plan. The old path
/// (`VICTORY_VK_TEX_REARM_OPT=0`) does the same, one call a texture.
#[test]
fn a_batched_re_arm_guards_every_texture_before_the_read() {
    for opt in [true, false] {
        let t = tenv();
        t.e.set_rearm_opt(opt, Some(3));
        let (a, b) = (TextureId(31), TextureId(32));
        let (ra, rb) = (Range::new(t.va(2, 0), PAGE), Range::new(t.va(4, 0), PAGE));
        assert!(t.e.guard_texture_source(a, &[ra]));
        assert!(t.e.guard_texture_source(b, &[rb]));
        t.write(t.va(2, 0), &[1]);
        t.write(t.va(4, 0), &[1]);
        assert_eq!(marks(&t.e).len(), 2);
        // Stores that land just before each protection.
        let mem = t.mem.clone();
        *t.os.before.lock().unwrap() = Some(Box::new(move |op| {
            if op.to == Protect::WriteGuard {
                mem.write(op.page, 0, &[9]);
            }
        }));
        let protects = *t.os.protects.lock().unwrap();
        if opt {
            t.e.rearm_texture_sources(&[a, b]);
        } else {
            t.e.rearm_texture_source(a);
            t.e.rearm_texture_source(b);
        }
        *t.os.before.lock().unwrap() = None;
        assert_eq!(
            *t.os.protects.lock().unwrap() - protects,
            if opt { 1 } else { 2 },
            "one protector call for the batch"
        );
        assert!(t.os.all(pg(2), Protect::WriteGuard) && t.os.all(pg(4), Protect::WriteGuard));
        assert_eq!(t.mem.read(pg(2), 0, 1)[0], 9, "the read holds the store");
        assert_eq!(t.mem.read(pg(4), 0, 1)[0], 9);
        assert!(marks(&t.e).is_empty(), "nothing left open");
        // After: each store faults and marks its own texture.
        t.write(t.va(2, 0), &[10]);
        t.write(t.va(4, 0), &[11]);
        let mut m = marks(&t.e);
        m.sort_by_key(|x| x.0.0);
        assert_eq!(m, vec![(a, ra), (b, rb)]);
        let c = texsrc(&t);
        assert_eq!((c.rearms, c.rearmed_units, c.busy_units), (2, 32, 0));
    }
}

/// With every open unit resting, the re-arm changes no protection, so it
/// takes no protect shard (a shard held elsewhere does not stop it, and it
/// leaves nothing to a busy deferral): it marks the units again as ever.
#[test]
fn a_re_arm_with_nothing_due_takes_no_protect_shard() {
    let t = tenv();
    t.e.set_rearm_opt(true, Some(3));
    t.e.guards.set_guard_rest_us(10_000_000, false);
    let id = TextureId(33);
    let r = Range::new(t.va(2, 0), PAGE);
    assert!(t.e.guard_texture_source(id, &[r]));
    t.write(t.va(2, 0), &[1]);
    let _ = marks(&t.e);
    let before = crate::engine::rearm_batch_totals();
    {
        // The shard of the page is busy (this thread holds it: a wait for
        // it would never end, and a try finds it busy).
        let _held = t.e.hold_protect_of(pg(2));
        t.e.rearm_texture_sources(&[id]);
    }
    let after = crate::engine::rearm_batch_totals();
    assert!(after[2] > before[2], "done under the table's lock only");
    let c = texsrc(&t);
    assert_eq!((c.rested_units, c.busy_units, c.rearms), (16, 0, 0));
    assert!(t.os.all(pg(2), Protect::Open), "resting: open");
    assert_eq!(marks(&t.e), vec![(id, r)], "marked again for the next plan");
}

/// A busy shard: the due units stay open and are marked, as a resting
/// unit's are, so a store into them while open is read by the next visit
/// (after the re-arm that arms them) and nothing is lost; past the busy
/// limit the table refuses to leave them again (the caller waits then).
#[test]
fn a_busy_shard_leaves_due_units_open_and_marked() {
    use crate::guard::DueArm;
    let t = tenv();
    t.e.set_rearm_opt(true, Some(2));
    let id = TextureId(34);
    let r = Range::new(t.va(2, 0), PAGE);
    assert!(t.e.guard_texture_source(id, &[r]));
    t.write(t.va(2, 0), &[1]);
    assert_eq!(marks(&t.e), vec![(id, r)]);
    for round in 1..=2u64 {
        {
            let _held = t.e.hold_protect_of(pg(2));
            t.e.rearm_texture_sources(&[id]);
        }
        assert!(t.os.all(pg(2), Protect::Open), "left open, round {round}");
        assert_eq!(texsrc(&t).busy_units, 16 * round);
        // A store while it is open: no fault, but the texture is marked
        // (by the busy re-arm), so the next visit reads it.
        let faults = texsrc(&t).faults;
        t.write(t.va(2, 0), &[1 + round as u8]);
        assert_eq!(texsrc(&t).faults, faults);
        assert_eq!(marks(&t.e), vec![(id, r)], "marked again, round {round}");
    }
    // Two busy deferrals in a row: a third is refused (nothing changes).
    assert!(
        t.e.guards
            .tex_rearm_many(&[id], DueArm::Busy { max: 2 })
            .is_none()
    );
    assert!(t.os.all(pg(2), Protect::Open));
    // The shard free: armed, and the read after it holds the last store.
    t.e.rearm_texture_sources(&[id]);
    assert!(t.os.all(pg(2), Protect::WriteGuard));
    assert_eq!(t.mem.read(pg(2), 0, 1)[0], 3);
    assert!(marks(&t.e).is_empty());
    // A store after it faults and marks as ever; the busy count started over.
    t.write(t.va(2, 0), &[4]);
    assert_eq!(marks(&t.e), vec![(id, r)]);
    {
        let _held = t.e.hold_protect_of(pg(2));
        t.e.rearm_texture_sources(&[id]);
    }
    assert!(
        t.os.all(pg(2), Protect::Open),
        "the streak was reset by the arm"
    );
    t.e.rearm_texture_sources(&[id]);
    assert!(t.os.all(pg(2), Protect::WriteGuard));
}

/// Stress: a title thread stores an increasing counter into a guarded
/// texture, a third thread holds the page's protect shard on and off (busy
/// deferrals), and the consumer does what the release hook does: for each
/// plan that marks the texture, a batched re-arm, then the read. When the
/// stores end, the consumer's last read holds the last store: no store is
/// lost, whatever the deferrals and rests.
#[test]
fn serial_batched_re_arms_lose_no_store_under_busy_shards() {
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
    for rest_us in [0u64, 300] {
        let t = tenv();
        t.e.set_rearm_opt(true, Some(2));
        t.e.guards.set_guard_rest_us(rest_us, false);
        let id = TextureId(35);
        let r = Range::new(t.va(2, 0), 2 * PAGE);
        assert!(t.e.guard_texture_source(id, &[r]));
        let stop = AtomicBool::new(false);
        let writing = AtomicBool::new(true);
        const LAST: u32 = 3000;
        let read = |t: &Env| u32::from_le_bytes(t.mem.read(pg(3), 8, 4).try_into().unwrap());
        let seen = std::thread::scope(|s| {
            // The title.
            s.spawn(|| {
                // As `store`, retrying as often as the consumer's re-arms
                // close the unit between a fault and the retry.
                let page = t.e.pages.phys_at(t.va(3, 0)).expect("mapped");
                for v in 1..=LAST {
                    loop {
                        {
                            let units = t.os.units.lock().unwrap();
                            if units.get(&(page, 0)).copied().unwrap_or(Protect::Open)
                                == Protect::Open
                            {
                                t.mem.write(page, 8, &v.to_le_bytes());
                                break;
                            }
                        }
                        let _ = t.e.on_touch(page, 8, true);
                    }
                    if v % 64 == 0 {
                        std::thread::yield_now();
                    }
                }
                writing.store(false, SeqCst);
            });
            // Something else holding the shard now and then.
            s.spawn(|| {
                while !stop.load(SeqCst) {
                    {
                        let _held = t.e.hold_protect_of(pg(3));
                        std::thread::sleep(std::time::Duration::from_micros(50));
                    }
                    std::thread::yield_now();
                }
            });
            // The consumer.
            let mut last = 0u32;
            let mut quiet = 0;
            let mut rounds = 0u32;
            loop {
                rounds += 1;
                assert!(rounds < 2_000_000, "the consumer never settled");
                let m = marks(&t.e);
                if m.iter().any(|x| x.0 == id) {
                    t.e.rearm_texture_sources(&[id]);
                    last = read(&t);
                    quiet = 0;
                } else if !writing.load(SeqCst) {
                    quiet += 1;
                    if quiet > 50 {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
            }
            stop.store(true, SeqCst);
            last
        });
        assert_eq!(seen, LAST, "rest {rest_us} us: the last store was read");
        assert_eq!(read(&t), LAST);
    }
}
