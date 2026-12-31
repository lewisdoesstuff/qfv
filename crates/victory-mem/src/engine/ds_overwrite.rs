//! DirectStorage's writes through views of our own take their bytes for the
//! CPU first (`own.rs` invariant 3; vk-crash-7b619c).
//!
//! xmem writes a DirectStorage destination through a section view of ours
//! (`VICTORY_VK_DS_PLAIN_VIEW`'s plain destinations, `PAGE_DESTINATION`
//! pages): no guard sees the store, and until this the ownership table did
//! not hear of it before the bytes were there. Two copy-backs could then
//! land the card's older bytes on top of the freshly streamed ones (the
//! page's bytes in title memory and, after the push of the DirectStorage
//! run, on the card too):
//!
//! 1. a copy-back already in flight (the page `Fetching`: a title fault on
//!    another unit of the page, Wave 18B's `prefetch_ready`) writes the
//!    page's card units into title memory after the stream wrote them;
//! 2. a copy-back that starts while the stream writes, or after it but
//!    before its run is logged (DirectStorage tells its writes at the
//!    request's end, in batches with `VICTORY_VK_DS_BATCH_NOTIFY`): the
//!    page is still `Gpu`/`Mixed`, so the fetch takes it, and its
//!    `push_first` misses the unlogged run.
//!
//! [`Engine::acquire_for_overwrite`] runs before the write (xmem's
//! `engine::will_write*`). Pages where the card owns no unit the write
//! touches (nearly all) cost one hold of the ownership lock. Otherwise it
//! waits out a fetch in flight, makes the pages the write covers whole
//! CPU-owned at once (no copy-back: every byte is about to change), fetches
//! the pages it covers in part (their other card bytes must come back
//! first), and opens the title's views of them as a finished fetch does.
//! From then on a fetch finds the pages CPU-owned and copies nothing back
//! over the stream. (Left open: the card claiming the page again while the
//! stream writes it, which needs the title to have the card write memory it
//! is streaming into.)
//!
//! `VICTORY_VK_DS_ACQUIRE` (on; `=0` off, as before) is read by xmem.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{Engine, FETCH_WAIT, ProtectAs, Vp};
use crate::{PhysPage, PhysRange};

/// `VICTORY_VK_DS_ACQUIRE` (on; `=0` off): DirectStorage's writes through
/// views of ours take their pages for the CPU first
/// ([`Engine::acquire_for_overwrite`]).
pub fn ds_acquire_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_DS_ACQUIRE").map_or(true, |v| v.trim() != "0"))
}

/// Counter slots of [`ds_acquire_counters`].
pub const DS_FAST: usize = 0;
/// Writes that touched a unit the card owned or was handing back.
pub const DS_CARD: usize = 1;
/// Pages made CPU-owned with no copy-back (the write covers them whole).
pub const DS_CLEARED: usize = 2;
/// Pages copied back first (the write covers them in part).
pub const DS_FETCHED: usize = 3;
/// Waits for another thread's copy-back in flight.
pub const DS_WAITED: usize = 4;
/// Gave up: a copy-back failed, a wait timed out, or the rounds ran out
/// (the write goes ahead, as before).
pub const DS_FAILED: usize = 5;
/// Number of slots.
pub const DS_SLOTS: usize = 6;
/// Names of the slots, in order (the backend's summary line).
pub const DS_NAMES: [&str; DS_SLOTS] = ["fast", "card", "cleared", "fetched", "waited", "failed"];

static DS: [AtomicU64; DS_SLOTS] = [const { AtomicU64::new(0) }; DS_SLOTS];

/// The counters since the start ([`DS_NAMES`] order).
pub fn ds_acquire_counters() -> [u64; DS_SLOTS] {
    std::array::from_fn(|i| DS[i].load(Relaxed))
}

fn count(slot: usize, n: u64) {
    if n != 0 {
        DS[slot].fetch_add(n, Relaxed);
    }
}

/// Rounds of acquire / copy-back / wait before giving up (one is the rule:
/// a second only after a wait, or a claim of the page meanwhile).
const ROUNDS: usize = 4;

/// What [`Engine::acquire_for_overwrite`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DsAcquire {
    /// The card owned no unit the write touches: nothing else was done.
    pub fast: bool,
    /// Pages made CPU-owned with no copy-back.
    pub cleared: u32,
    /// Pages this call copied back.
    pub fetched: u32,
    /// Waits for another thread's copy-back.
    pub waited: u32,
    /// Gave up (see [`DS_FAILED`]).
    pub failed: bool,
}

impl Engine {
    /// A write of ours is about to overwrite every byte of `runs` without
    /// reading them, through a view no guard sees (DirectStorage, see the
    /// module doc). Returns when no copy-back can land on those bytes any
    /// more: a fetch in flight on their pages has landed, the pages they
    /// cover whole are CPU-owned, and those they cover in part were copied
    /// back. Call with no engine lock held (it may run a copy-back and wait
    /// for the card, as `kernel_will_write` does for the plain path).
    pub fn acquire_for_overwrite(&self, runs: &[PhysRange]) -> DsAcquire {
        let touched = self.owners.card_touched(runs);
        if touched.is_empty() {
            count(DS_FAST, 1);
            return DsAcquire {
                fast: true,
                ..DsAcquire::default()
            };
        }
        count(DS_CARD, 1);
        let protector = self.protector.get();
        let mut out = DsAcquire::default();
        let mut fetched: Vec<PhysPage> = Vec::new();
        let mut done = false;
        for _ in 0..ROUNDS {
            let plan = self.acquire(runs, true);
            if plan.is_empty() {
                done = true;
                break;
            }
            if !plan.fetch.is_empty() {
                out.fetched += plan.fetch.len() as u32;
                fetched.extend_from_slice(&plan.fetch);
                let ok = self.copy_back.get().is_some_and(|c| c.copy_back(&plan));
                // As `fetch`: the pages land under their protect lock, and
                // only those still CPU-owned are opened.
                let _p = self.lock_protect_pages(&plan.fetch);
                self.owners.finish_cpu_acquire(&plan.fetch);
                if let Some(protector) = protector {
                    let ready: Vec<PhysPage> = plan
                        .fetch
                        .iter()
                        .copied()
                        .filter(|p| !crate::copy::card_owned(self.owners.owner(*p)))
                        .collect();
                    protector.protect_as(Vp::Fetch, &self.guards.finish_fetch(&ready));
                }
                if !ok {
                    break;
                }
            }
            if !plan.wait.is_empty() {
                out.waited += 1;
                if !self.owners.wait_fetched(&plan.wait, FETCH_WAIT) {
                    break;
                }
            }
        }
        // The pages made CPU-owned here, and those another thread's fetch
        // handed back, are opened as after a fetch (their title views were
        // no-access): checked under their protect lock, so a claim of one
        // meanwhile keeps it closed.
        let _p = self.lock_protect_pages(&touched);
        let ready: Vec<PhysPage> = touched
            .iter()
            .copied()
            .filter(|p| !crate::copy::card_owned(self.owners.owner(*p)))
            .collect();
        out.cleared = ready.iter().filter(|p| !fetched.contains(p)).count() as u32;
        if let Some(protector) = protector
            && !ready.is_empty()
        {
            protector.protect_as(Vp::Fetch, &self.guards.finish_fetch(&ready));
        }
        drop(_p);
        out.failed = !done;
        count(DS_CLEARED, u64::from(out.cleared));
        count(DS_FETCHED, u64::from(out.fetched));
        count(DS_WAITED, u64::from(out.waited));
        count(DS_FAILED, u64::from(out.failed));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guard::{CopyBackExec, GuardOp, Protect};
    use crate::own::{CopyBackPlan, Owner};
    use crate::page::Backing;
    use crate::{ArenaId, Class, GpuEpoch, Home, Kind, PAGE, Range, SectionId};
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex, mpsc};
    use std::time::Duration;

    const POOL: Range = Range::new(1 << 34, 1 << 30);
    const A: u64 = 1 << 34;
    const P: usize = PAGE as usize;

    fn pg(page: u32) -> PhysPage {
        PhysPage {
            section: SectionId(1),
            page,
        }
    }

    fn run(page: u32, offset: u32, len: u32) -> PhysRange {
        PhysRange {
            page: pg(page),
            offset,
            len,
        }
    }

    /// Title memory of pages 0..4 and the card's backing of them: a
    /// copy-back writes the card's bytes of the plan's units into title
    /// memory (what victory-vk's copy-back does, step 3), after `gate`
    /// opens when one is set.
    struct Mem {
        title: Mutex<Vec<u8>>,
        card: Mutex<Vec<u8>>,
        copy_backs: Mutex<Vec<Vec<PhysPage>>>,
        gate: Mutex<Option<mpsc::Receiver<()>>>,
        in_flight: AtomicBool,
    }

    impl Mem {
        fn new() -> Arc<Mem> {
            Arc::new(Mem {
                title: Mutex::new(vec![0xaa; 4 * P]),
                card: Mutex::new(vec![0xcc; 4 * P]),
                copy_backs: Mutex::new(Vec::new()),
                gate: Mutex::new(None),
                in_flight: AtomicBool::new(false),
            })
        }

        /// The stream's write: `byte` over `[at, at + len)` of title memory.
        fn stream(&self, at: usize, len: usize, byte: u8) {
            self.title.lock().unwrap()[at..at + len].fill(byte);
        }

        fn title(&self, at: usize) -> u8 {
            self.title.lock().unwrap()[at]
        }

        fn copy_backs(&self) -> usize {
            self.copy_backs.lock().unwrap().len()
        }
    }

    struct Exec(Arc<Mem>);
    impl CopyBackExec for Exec {
        fn copy_back(&self, plan: &CopyBackPlan) -> bool {
            self.0.in_flight.store(true, Relaxed);
            let gate = self.0.gate.lock().unwrap().take();
            if let Some(gate) = gate {
                let _ = gate.recv();
            }
            let card = self.0.card.lock().unwrap().clone();
            let mut title = self.0.title.lock().unwrap();
            for (k, page) in plan.fetch.iter().enumerate() {
                let units = plan.units_of(k);
                for u in 0..16 {
                    if units & (1 << u) != 0 {
                        let at = page.page as usize * P + u * (P / 16);
                        title[at..at + P / 16].copy_from_slice(&card[at..at + P / 16]);
                    }
                }
            }
            self.0.copy_backs.lock().unwrap().push(plan.fetch.clone());
            true
        }
    }

    #[derive(Default)]
    struct Ops(Mutex<Vec<GuardOp>>);
    struct Prot(Arc<Ops>);
    impl super::super::Protector for Prot {
        fn protect(&self, ops: &[GuardOp]) {
            self.0.0.lock().unwrap().extend_from_slice(ops);
        }
    }

    /// An engine with a protector and `mem`'s copy-back, page `n` mapped at
    /// `A + n * PAGE` and backed for n in 0..4.
    fn rig(mem: &Arc<Mem>) -> (Arc<Engine>, Arc<Ops>) {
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
        let ops = Arc::new(Ops::default());
        e.set_protector(Box::new(Prot(ops.clone())));
        e.set_copy_back(Box::new(Exec(mem.clone())));
        for n in 0..4u32 {
            e.map(A + u64::from(n) * PAGE, pg(n));
        }
        let plan = e.begin_submission(1, &[Range::new(A, 4 * PAGE)]);
        for n in 0..4u32 {
            e.backed(pg(n), Backing { block: 0, page: n });
        }
        e.arm(&plan);
        e.take_binds();
        (Arc::new(e), ops)
    }

    /// The card writes all of page `n` (a claim of every unit).
    fn card_writes_page(e: &Engine, n: u32, epoch: u64) {
        e.end_submission(
            &[Range::new(A + u64::from(n) * PAGE, PAGE)],
            GpuEpoch([epoch, 0, 0]),
        );
        assert!(crate::copy::card_owned(e.owners.owner(pg(n))));
        assert_eq!(e.guards.protection(pg(n)), Protect::NoAccess);
    }

    /// The fast path: pages the card owns nothing of cost one look, no
    /// copy-back and no protection change.
    #[test]
    fn a_write_to_cpu_owned_pages_takes_the_fast_path() {
        let mem = Mem::new();
        let (e, ops) = rig(&mem);
        let before = ops.0.lock().unwrap().len();
        let r = e.acquire_for_overwrite(&[run(0, 0x100, 0x200), run(1, 0, PAGE as u32)]);
        assert_eq!(
            r,
            DsAcquire {
                fast: true,
                ..DsAcquire::default()
            }
        );
        assert_eq!(mem.copy_backs(), 0);
        assert_eq!(ops.0.lock().unwrap().len(), before, "no protection change");
        // A page the card owns elsewhere is not touched by a write that
        // stays out of its units (W41-2: those units hold the CPU's bytes).
        e.end_submission(&[Range::new(A + 2 * PAGE, 0x40)], GpuEpoch([3, 0, 0]));
        assert_eq!(e.owners.card_units(pg(2)), 1);
        let r = e.acquire_for_overwrite(&[run(2, 0x8000, 0x100)]);
        assert!(r.fast, "{r:?}");
        assert_eq!(mem.copy_backs(), 0);
        assert!(crate::copy::card_owned(e.owners.owner(pg(2))));
    }

    /// The race, without the acquire: the stream writes a card-owned page
    /// through a view of ours (no fault), and the next fetch of the page
    /// (the title reading what it streamed) lands the card's older bytes on
    /// top of the stream's.
    #[test]
    fn without_the_acquire_a_fetch_lands_the_cards_bytes_over_the_stream() {
        let mem = Mem::new();
        let (e, _) = rig(&mem);
        card_writes_page(&e, 0, 7);
        mem.stream(0x100, 0x200, 0xdd);
        assert!(matches!(
            e.on_touch(pg(0), 0x100, false),
            crate::guard::Touch::Fetch(_)
        ));
        assert_eq!(mem.title(0x100), 0xcc, "the stream's bytes are gone");
    }

    /// A write that covers a card-owned page whole makes it CPU-owned with
    /// no copy-back, opens its views, and no later fetch copies anything
    /// back over it.
    #[test]
    fn a_whole_page_overwrite_takes_the_page_with_no_copy_back() {
        let mem = Mem::new();
        let (e, ops) = rig(&mem);
        card_writes_page(&e, 1, 7);
        let r = e.acquire_for_overwrite(&[run(1, 0, 0x8000), run(1, 0x8000, 0x8000)]);
        assert_eq!(
            r,
            DsAcquire {
                cleared: 1,
                ..DsAcquire::default()
            }
        );
        assert_eq!(e.owners.owner(pg(1)), Owner::Cpu);
        assert_eq!(mem.copy_backs(), 0);
        assert_eq!(e.guards.protection(pg(1)), Protect::WriteGuard);
        assert_eq!(
            ops.0.lock().unwrap().last().map(|o| (o.page, o.to)),
            Some((pg(1), Protect::WriteGuard))
        );
        mem.stream(P, P, 0xdd);
        // The title reads it: no fetch, no copy-back.
        assert!(!matches!(
            e.on_touch(pg(1), 0x10, false),
            crate::guard::Touch::Fetch(_)
        ));
        assert_eq!(e.prefetch_ready(&[pg(1)]), 0);
        assert_eq!(mem.copy_backs(), 0);
        assert!((P..2 * P).all(|i| mem.title(i) == 0xdd));
    }

    /// A write that covers a card-owned page in part fetches it first: the
    /// untouched bytes are the card's, the written ones the stream's, and a
    /// later fetch finds nothing to copy back.
    #[test]
    fn a_partial_overwrite_fetches_first_and_keeps_the_untouched_bytes() {
        let mem = Mem::new();
        let (e, _) = rig(&mem);
        card_writes_page(&e, 0, 7);
        let r = e.acquire_for_overwrite(&[run(0, 0x100, 0x200)]);
        assert_eq!(
            r,
            DsAcquire {
                fetched: 1,
                ..DsAcquire::default()
            }
        );
        assert_eq!(mem.copy_backs(), 1);
        assert_eq!(e.owners.owner(pg(0)), Owner::Cpu);
        mem.stream(0x100, 0x200, 0xdd);
        assert!(!matches!(
            e.on_touch(pg(0), 0x8000, false),
            crate::guard::Touch::Fetch(_)
        ));
        assert_eq!(mem.copy_backs(), 1);
        assert_eq!(mem.title(0xff), 0xcc, "the card's byte before the write");
        assert_eq!(mem.title(0x100), 0xdd);
        assert_eq!(mem.title(0x2ff), 0xdd);
        assert_eq!(mem.title(0x300), 0xcc, "the card's byte after the write");
    }

    /// A copy-back in flight (the page Fetching): the stream's acquire waits
    /// until it has landed, so the stream's bytes go on top of it, never
    /// under it.
    #[test]
    fn an_overwrite_waits_for_a_fetch_in_flight() {
        let mem = Mem::new();
        let (e, _) = rig(&mem);
        card_writes_page(&e, 0, 7);
        let (open, gate) = mpsc::channel();
        *mem.gate.lock().unwrap() = Some(gate);
        // A title thread faults on the page: its copy-back blocks at the gate.
        let fetcher = {
            let e = e.clone();
            std::thread::spawn(move || e.on_touch(pg(0), 0x10, false))
        };
        while !mem.in_flight.load(Relaxed) {
            std::thread::yield_now();
        }
        assert!(matches!(e.owners.owner(pg(0)), Owner::Fetching(_)));
        // The stream's worker: acquire, then write.
        let started = Arc::new(AtomicBool::new(false));
        let returned = Arc::new(AtomicBool::new(false));
        let writer = {
            let (e, mem, started, returned) =
                (e.clone(), mem.clone(), started.clone(), returned.clone());
            std::thread::spawn(move || {
                started.store(true, std::sync::atomic::Ordering::Release);
                let r = e.acquire_for_overwrite(&[run(0, 0, PAGE as u32)]);
                returned.store(true, Relaxed);
                mem.stream(0, P, 0xdd);
                r
            })
        };
        while !started.load(std::sync::atomic::Ordering::Acquire) {
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(100));
        assert!(!returned.load(Relaxed), "the acquire waits for the fetch");
        open.send(()).unwrap();
        assert!(matches!(
            fetcher.join().unwrap(),
            crate::guard::Touch::Fetch(_)
        ));
        let r = writer.join().unwrap();
        assert_eq!(r.waited, 1, "{r:?}");
        assert!(!r.failed && !r.fast && r.fetched == 0, "{r:?}");
        assert_eq!(mem.copy_backs(), 1, "only the title's fetch");
        assert!(
            (0..P).all(|i| mem.title(i) == 0xdd),
            "the stream's bytes stay"
        );
        assert_eq!(e.owners.owner(pg(0)), Owner::Cpu);
    }

    /// Once the acquire took the page, a fetch that starts while the stream
    /// is still writing (before its run is logged) finds the page CPU-owned
    /// and copies nothing back (case 2 of the module doc).
    #[test]
    fn a_fetch_after_the_acquire_copies_nothing_back_over_an_unlogged_write() {
        let mem = Mem::new();
        let (e, _) = rig(&mem);
        card_writes_page(&e, 2, 9);
        e.acquire_for_overwrite(&[run(2, 0, PAGE as u32)]);
        mem.stream(2 * P, 0x100, 0xdd);
        // Wave 18B's proactive copy-back, and a title fault on another unit.
        assert_eq!(e.prefetch_ready(&[pg(2)]), 0);
        assert!(!matches!(
            e.on_touch(pg(2), 0x9000, false),
            crate::guard::Touch::Fetch(_)
        ));
        mem.stream(2 * P + 0x100, P - 0x100, 0xdd);
        assert_eq!(mem.copy_backs(), 0);
        assert!((2 * P..3 * P).all(|i| mem.title(i) == 0xdd));
    }
}
