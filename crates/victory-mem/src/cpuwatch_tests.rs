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
use crate::{Backing, GpuEpoch, PAGE, PhysPage, Range, SectionId};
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
}
