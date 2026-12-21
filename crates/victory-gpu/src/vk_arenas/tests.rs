//! WP-M10 tests (phase 1 pinned the spec; phase 2 adds the "Body decisions"
//! tests at the end of the CPU set). They pin the spec
//! (victory-notes/vk/mem-arena-glue-2026-12-02.md), not an implementation:
//! they look at the engine's range table, the card's calls and the counters,
//! never at the glue's private state.
//!
//! CPU only: [`FakeCard`] stands in for the backend (it logs every call,
//! keeps its own address table and uses victory-vk's real `Resolver`, so the
//! unbound hook runs the way the backend runs it) over a real
//! `victory_mem::Engine` with no card. The one `gpu_` test uses the real
//! backend, `HostImport` and `BarArena`.
//!
//! Build: `rbuild.sh <wt> F:/victory-target/<x> tests --features victory-gpu/vk`
//! (the module is `cfg(feature = "vk")`). CPU set: the exe with
//! `--skip ::gpu_ --skip ::warp_ --skip ::serial_`, after wait-quiet.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Barrier, Mutex, RwLock};
use std::time::Duration;

use victory_mem::{ArenaId, Class, Engine, GpuEpoch, Home, Kind, Range};
use victory_vk::addr::{AddrTable, ArenaVk, Miss, Resolved, Resolver, UnboundHook};

use super::*;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

// The title's bits, as `title_memory_reserved` gets them (watch.rs tests,
// victory-hle xmem.rs).
/// A 64 KiB-page placeholder: PAGES_64K, MEM_RESERVE, no MEM_COMMIT.
const PLACEHOLDER: u32 = 0x2040_2000;
const PLACEHOLDER_PROTECT: u32 = 0x404;
const RING_PROTECT: u32 = 0x8404;
/// Class A: cached private memory (0x2004), reserved and committed at once.
const A_PROTECT: u32 = 0x2004;
const A_COMMIT: u32 = 0x3000;
/// Class A reserved only; the commits come later.
const A_RESERVE: u32 = 0x2000;
/// Class C: write-combined (0x400), 2 MiB pages, reserved and committed.
const C_PROTECT: u32 = 0x2404;
const C_KIND: u32 = 0x2000_3000;

/// Class A addresses (below the pool window).
const A: u64 = 0x2_0000_0000;
const A2: u64 = 0x3_0000_0000;
/// Placeholders (in the pool window).
const P: u64 = PLACEHOLDER_FLOOR + 0x4000_0000;
/// The pool arena's fake device address, and the epoch the fake reports.
const SPARSE_ADDR: u64 = 0x7000_0000_0000;
const EPOCH: GpuEpoch = GpuEpoch([7, 8, 9]);

#[derive(Clone, Debug, PartialEq, Eq)]
enum Op {
    Target { len: u64, lowest: u64, highest: u64 },
    Import { arena: ArenaId, at: u64, len: u64 },
    PlaceBar { arena: ArenaId, at: u64, len: u64 },
    AddArena(ArenaId),
    RemoveArena(ArenaId),
    Retire { handle: u64, last: GpuEpoch },
}

/// The card the glue talks to, without a card.
struct FakeCard {
    engine: Arc<Engine>,
    log: Mutex<Vec<Op>>,
    /// Like `Backend::addr`: the snapshot the resolver works on.
    addr: RwLock<Arc<AddrTable>>,
    resolver: Resolver,
    /// Arena ids that have a Vulkan object now (the pool arena excluded).
    registered: Mutex<HashMap<ArenaId, ArenaVk>>,
    import_delay: Mutex<Duration>,
    fail_import: AtomicBool,
    fail_bar: AtomicBool,
    no_target: AtomicBool,
    next_handle: AtomicU64,
    /// `remove_arena` calls for an arena with no object (the real one errs).
    remove_errors: AtomicU64,
    hooked: AtomicBool,
    /// The glue under test, for the lock probe.
    probe: Mutex<std::sync::Weak<Arenas>>,
    /// Calls that take the submitter's lock in the real card (`latest_epoch`,
    /// `retire`) made while the glue's state lock was held.
    lock_violations: AtomicU64,
    epoch_calls: AtomicU64,
    /// `target` finds nothing in a window that starts below this.
    target_floor: AtomicU64,
    /// `defer`red closures with their epochs, run by [`FakeCard::pass`].
    deferred: Mutex<Vec<(GpuEpoch, Box<dyn FnOnce() + Send>)>>,
}

impl FakeCard {
    fn new() -> Arc<FakeCard> {
        let engine = Arc::new(Engine::new(Range::new(
            POOL_BASE,
            victory_vk::mem::sparse::POOL_SIZE,
        )));
        // As `Backend::new`: the pool arena is registered from the start.
        let mut t = AddrTable::new(engine.ranges());
        t.add_arena(
            SPARSE_ARENA,
            ArenaVk {
                buffer: Default::default(),
                address: SPARSE_ADDR,
                size: victory_vk::mem::sparse::POOL_SIZE,
            },
        );
        Arc::new(FakeCard {
            engine,
            log: Mutex::new(Vec::new()),
            addr: RwLock::new(Arc::new(t)),
            resolver: Resolver::default(),
            registered: Mutex::new(HashMap::new()),
            import_delay: Mutex::new(Duration::ZERO),
            fail_import: AtomicBool::new(false),
            fail_bar: AtomicBool::new(false),
            no_target: AtomicBool::new(false),
            next_handle: AtomicU64::new(1),
            remove_errors: AtomicU64::new(0),
            hooked: AtomicBool::new(false),
            probe: Mutex::new(std::sync::Weak::new()),
            lock_violations: AtomicU64::new(0),
            epoch_calls: AtomicU64::new(0),
            target_floor: AtomicU64::new(0),
            deferred: Mutex::new(Vec::new()),
        })
    }

    /// The card passes every epoch: runs what was `defer`red; how many.
    fn pass(&self) -> usize {
        let q = std::mem::take(&mut *self.deferred.lock().unwrap());
        let n = q.len();
        for (_, f) in q {
            f();
        }
        n
    }

    /// Notes (and counts) a call that takes the submitter's lock in the
    /// real card, made while the glue's state lock is held on this thread.
    fn probe_state_lock(&self) {
        if let Some(a) = self.probe.lock().unwrap().upgrade()
            && matches!(a.state.try_lock(), Err(std::sync::TryLockError::WouldBlock))
        {
            self.lock_violations.fetch_add(1, Relaxed);
        }
    }

    fn push(&self, op: Op) {
        self.log.lock().unwrap().push(op);
    }

    fn ops(&self) -> Vec<Op> {
        self.log.lock().unwrap().clone()
    }

    fn imports(&self) -> Vec<(ArenaId, u64, u64)> {
        self.ops()
            .into_iter()
            .filter_map(|o| match o {
                Op::Import { arena, at, len } => Some((arena, at, len)),
                _ => None,
            })
            .collect()
    }

    fn bars(&self) -> Vec<(ArenaId, u64, u64)> {
        self.ops()
            .into_iter()
            .filter_map(|o| match o {
                Op::PlaceBar { arena, at, len } => Some((arena, at, len)),
                _ => None,
            })
            .collect()
    }

    fn count(&self, f: impl Fn(&Op) -> bool) -> usize {
        self.ops().iter().filter(|o| f(o)).count()
    }

    /// The handles `Retire` was called with, with their epochs.
    fn retired(&self) -> Vec<(u64, GpuEpoch)> {
        self.ops()
            .into_iter()
            .filter_map(|o| match o {
                Op::Retire { handle, last } => Some((handle, last)),
                _ => None,
            })
            .collect()
    }

    fn set_import_delay(&self, d: Duration) {
        *self.import_delay.lock().unwrap() = d;
    }

    /// `Backend::addr`: the table over the engine's current ranges.
    fn snap(&self) -> Arc<AddrTable> {
        let now = self.engine.ranges();
        let mut w = self.addr.write().unwrap();
        if !std::ptr::eq(w.ranges(), &*now) {
            let mut t = AddrTable::clone(&w);
            t.set_ranges(now);
            *w = Arc::new(t);
        }
        w.clone()
    }

    /// A card-handed address through the hook, as `Backend::resolve`.
    fn resolve(&self, addr: u64, len: u64) -> Result<Resolved, Miss> {
        let mut snap = self.snap();
        self.resolver.resolve(&mut snap, addr, Some(len))
    }

    /// The same, with no hook: what the table alone says.
    fn resolve_plain(&self, addr: u64, len: u64) -> Result<Resolved, Miss> {
        self.snap().resolve(addr, len)
    }

    fn lookup(&self, addr: u64) -> Option<(Range, Home)> {
        self.engine.ranges().lookup(addr)
    }

    fn registered_ids(&self) -> Vec<ArenaId> {
        let mut v: Vec<_> = self.registered.lock().unwrap().keys().copied().collect();
        v.sort();
        v
    }

    fn made(&self, len: u64) -> Made {
        let handle = self.next_handle.fetch_add(1, Relaxed);
        Made {
            vk: ArenaVk {
                buffer: Default::default(),
                // Distinct per object, 1 TiB apart.
                address: handle << 40,
                size: len,
            },
            handle,
        }
    }
}

impl Card for FakeCard {
    fn engine(&self) -> Arc<Engine> {
        self.engine.clone()
    }
    fn target(&self, len: u64, lowest: u64, highest: u64) -> Option<u64> {
        self.push(Op::Target {
            len,
            lowest,
            highest,
        });
        if self.no_target.load(Relaxed) || lowest < self.target_floor.load(Relaxed) {
            return None;
        }
        Some(lowest.next_multiple_of(64 << 10))
    }
    fn import(&self, arena: ArenaId, at: u64, len: u64) -> Result<Made, String> {
        self.push(Op::Import { arena, at, len });
        let d = *self.import_delay.lock().unwrap();
        if !d.is_zero() {
            std::thread::sleep(d);
        }
        if self.fail_import.load(Relaxed) {
            return Err("fake: import refused".into());
        }
        Ok(self.made(len))
    }
    fn place_bar(&self, arena: ArenaId, at: u64, len: u64) -> Result<Made, String> {
        self.push(Op::PlaceBar { arena, at, len });
        if self.fail_bar.load(Relaxed) {
            return Err("fake: no ReBAR".into());
        }
        Ok(self.made(len))
    }
    fn add_arena(&self, arena: ArenaId, vk: ArenaVk) {
        self.push(Op::AddArena(arena));
        let mut w = self.addr.write().unwrap();
        let mut t = AddrTable::clone(&w);
        t.add_arena(arena, vk);
        *w = Arc::new(t);
        self.registered.lock().unwrap().insert(arena, vk);
    }
    fn remove_arena(&self, arena: ArenaId) -> Result<(), String> {
        self.push(Op::RemoveArena(arena));
        let mut w = self.addr.write().unwrap();
        let mut t = AddrTable::clone(&w);
        match t.remove_arena(arena) {
            Ok(()) => {
                *w = Arc::new(t);
                self.registered.lock().unwrap().remove(&arena);
                Ok(())
            }
            Err(e) => {
                self.remove_errors.fetch_add(1, Relaxed);
                Err(e.to_string())
            }
        }
    }
    fn latest_epoch(&self) -> GpuEpoch {
        self.probe_state_lock();
        self.epoch_calls.fetch_add(1, Relaxed);
        EPOCH
    }
    fn retire(&self, handle: u64, last: GpuEpoch) {
        self.probe_state_lock();
        self.push(Op::Retire { handle, last });
    }
    fn defer(&self, last: GpuEpoch, f: Box<dyn FnOnce() + Send>) {
        self.probe_state_lock();
        self.deferred.lock().unwrap().push((last, f));
    }
    fn set_unbound_hook(&self, hook: UnboundHook) -> bool {
        self.hooked.store(true, Relaxed);
        self.resolver.set_hook(hook)
    }
}

/// Glue attached to a fresh fake card.
fn attached() -> (Arc<Arenas>, Arc<FakeCard>) {
    let card = FakeCard::new();
    let arenas = Arc::new(Arenas::new());
    *card.probe.lock().unwrap() = Arc::downgrade(&arenas);
    arenas.attach(card.clone());
    (arenas, card)
}

/// What xmem tells the glue for a class A reservation committed at once.
fn reserve_committed(a: &Arenas, at: u64, len: u64) {
    a.on_reserved(at as usize, len as usize, A_PROTECT, A_COMMIT);
    a.on_committed(at as usize, len as usize);
}

fn reserve_placeholder(a: &Arenas, at: u64, len: u64) {
    a.on_reserved(at as usize, len as usize, PLACEHOLDER_PROTECT, PLACEHOLDER);
}

fn section_home(at: u64) -> Home {
    Home {
        class: Class::Section,
        kind: Kind::CardOnly,
        arena: SPARSE_ARENA,
        offset: at - POOL_BASE,
    }
}

/// Every arena with a Vulkan object (the pool's excepted) is the arena of
/// the home at one of `probes`: reuse leaves no object behind.
fn assert_no_stale_arenas(card: &FakeCard, probes: &[u64]) {
    let mut live: Vec<ArenaId> = probes
        .iter()
        .filter_map(|&p| card.lookup(p))
        .map(|(_, h)| h.arena)
        .filter(|&id| id != SPARSE_ARENA)
        .collect();
    live.sort();
    live.dedup();
    for id in card.registered_ids() {
        assert!(
            live.contains(&id),
            "{id:?} has an object but no home (stale); homes: {live:?}"
        );
    }
}

// ---- 1. record from process start, replay on attach ----

#[test]
fn recording_keeps_the_reservation_and_its_merged_committed_runs() {
    // Spec 1: every reservation (at, len, protect, kind, committed runs)
    // from process start, with no engine.
    let a = Arenas::new();
    a.on_reserved(A as usize, (64 * MIB) as usize, A_PROTECT, A_RESERVE);
    a.on_committed(A as usize, MIB as usize);
    a.on_committed((A + MIB) as usize, MIB as usize);
    a.on_committed((A + 4 * MIB) as usize, MIB as usize);
    assert_eq!(
        a.reservation(A as usize),
        Some(Reservation {
            at: A,
            len: 64 * MIB,
            protect: A_PROTECT,
            kind: A_RESERVE,
            // The first two commits touch: one run.
            committed: vec![Range::new(A, 2 * MIB), Range::new(A + 4 * MIB, MIB)],
        })
    );
    assert_eq!(a.reservation((A + MIB) as usize), None, "keyed by start");
}

#[test]
fn a_new_reservation_replaces_the_records_it_overlaps() {
    // The title frees unseen; a new reservation "replaces what was noted at
    // its addresses" (watch.rs), whole records, even before any engine.
    let a = Arenas::new();
    a.on_reserved(A as usize, (16 * MIB) as usize, A_PROTECT, A_RESERVE);
    a.on_committed(A as usize, MIB as usize);
    a.on_reserved(A2 as usize, (16 * MIB) as usize, A_PROTECT, A_RESERVE);
    // The same address again: the old record and its commits are gone.
    a.on_reserved(A as usize, (8 * MIB) as usize, A_PROTECT, A_RESERVE);
    let r = a.reservation(A as usize).unwrap();
    assert_eq!((r.len, r.committed.len()), (8 * MIB, 0));
    // A different start that overlaps its tail: the old record goes whole.
    a.on_reserved(
        (A + 4 * MIB) as usize,
        (16 * MIB) as usize,
        A_PROTECT,
        A_RESERVE,
    );
    assert_eq!(a.reservation(A as usize), None);
    assert!(a.reservation((A + 4 * MIB) as usize).is_some());
    // The unrelated one is untouched.
    assert!(a.reservation(A2 as usize).is_some());
}

#[test]
fn replay_on_attach_homes_what_was_reserved_before_the_engine() {
    // "Hooks fire late": reservations made before the engine exist after
    // attach. Nothing is imported by a replay (class A is lazy).
    let card = FakeCard::new();
    let a = Arc::new(Arenas::new());
    a.on_reserved(
        P as usize,
        (64 * MIB) as usize,
        PLACEHOLDER_PROTECT,
        PLACEHOLDER,
    );
    reserve_committed(&a, A, 16 * MIB);
    assert!(
        card.engine.ranges().is_empty(),
        "no engine edits before attach"
    );
    assert!(!card.hooked.load(Relaxed));
    assert_eq!(
        a.counters(),
        Counters::default(),
        "nothing counted before attach"
    );

    a.attach(card.clone());
    assert!(card.hooked.load(Relaxed), "attach sets the unbound hook");
    let (r, h) = card.lookup(P).unwrap();
    assert_eq!((r, h), (Range::new(P, 64 * MIB), section_home(P)));
    let (r, h) = card.lookup(A).unwrap();
    assert_eq!(r, Range::new(A, 16 * MIB));
    assert_eq!(
        (h.class, h.kind, h.offset),
        (Class::InPlace, Kind::PcCached, 0)
    );
    assert_ne!(h.arena, SPARSE_ARENA);
    assert_eq!(
        card.resolve_plain(A, 4),
        Err(Miss::Unbound(h.arena, A)),
        "a home with no Vulkan object"
    );
    assert!(card.imports().is_empty() && card.bars().is_empty());
}

#[test]
fn class_c_bits_that_were_never_placed_replay_as_class_a() {
    // A class C reservation made before the engine could not be placed (the
    // memory exists already): the glue treats it as class A.
    let card = FakeCard::new();
    let a = Arc::new(Arenas::new());
    a.on_reserved(A as usize, (64 * MIB) as usize, C_PROTECT, C_KIND);
    a.on_committed(A as usize, (64 * MIB) as usize);
    a.attach(card.clone());
    let (r, h) = card.lookup(A).unwrap();
    assert_eq!(r, Range::new(A, 64 * MIB));
    // Class only: the memory is write-combined, so whether its `Kind` is
    // `PcCached` is vk-mem's call (copy::plan refuses unbounded copies from
    // uncached memory by kind).
    assert_eq!(h.class, Class::InPlace);
    assert!(card.bars().is_empty());
}

#[test]
fn place_class_c_before_attach_is_none() {
    // No card, no engine: nothing to place with. xmem reserves as usual.
    let a = Arenas::new();
    assert_eq!(
        a.place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1),
        None
    );
    // WP-M24: the exit is no longer silent; it is the only counter that moves.
    assert_eq!(
        a.counters(),
        Counters {
            class_c_no_card: 1,
            ..Counters::default()
        }
    );
}

// ---- 2. class B: placeholders and the ring ----

#[test]
fn a_placeholder_is_a_class_b_home_at_its_pool_offset() {
    let (a, card) = attached();
    reserve_placeholder(&a, P, 256 * MIB);
    let (r, h) = card.lookup(P).unwrap();
    assert_eq!(r, Range::new(P, 256 * MIB));
    assert_eq!(h, section_home(P));
    // Through the pool buffer by virtual offset, whatever the page maps.
    let got = card.resolve(P + 0x1_2340, 0x100).unwrap();
    assert_eq!(got.arena, SPARSE_ARENA);
    assert_eq!(got.offset, P + 0x1_2340 - POOL_BASE);
    assert_eq!(got.address, SPARSE_ADDR + P + 0x1_2340 - POOL_BASE);
    assert_eq!(got.room, 256 * MIB - 0x1_2340);
    // The pool arena is the backend's: nothing made, registered or hooked.
    assert!(card.ops().is_empty());
    assert_eq!(card.snap().resolve(P, 4).map(|r| r.arena), Ok(SPARSE_ARENA));
}

#[test]
fn adjacent_placeholders_get_one_home_each() {
    let (a, card) = attached();
    reserve_placeholder(&a, P, 64 * MIB);
    reserve_placeholder(&a, P + 64 * MIB, 64 * MIB);
    assert_eq!(card.lookup(P).unwrap().0, Range::new(P, 64 * MIB));
    assert_eq!(
        card.lookup(P + 64 * MIB).unwrap().0,
        Range::new(P + 64 * MIB, 64 * MIB)
    );
    assert_eq!(card.engine.ranges().len(), 2);
    assert_eq!(
        card.lookup(P + 64 * MIB).unwrap().1,
        section_home(P + 64 * MIB)
    );
}

#[test]
fn the_ring_is_class_b_and_a_split_needs_no_home_of_its_own() {
    // Q2: the 0x8404 ring stays class B under vk. xmem returns early for a
    // split of a placeholder (`MEM_REPLACE_PLACEHOLDER`), so the glue is
    // never told: the ring's addresses resolve through the placeholder's
    // single home.
    let (a, card) = attached();
    reserve_placeholder(&a, P, 256 * MIB);
    let ring = P + 64 * MIB;
    let got = card.resolve(ring, 27 * MIB).unwrap();
    assert_eq!((got.arena, got.offset), (SPARSE_ARENA, ring - POOL_BASE));
    assert_eq!(card.engine.ranges().len(), 1);
    // A reservation that itself carries the ring's bits is a placeholder
    // like any other.
    let r2 = P + 512 * MIB;
    a.on_reserved(r2 as usize, (27 * MIB) as usize, RING_PROTECT, PLACEHOLDER);
    assert_eq!(card.lookup(r2).unwrap().1, section_home(r2));
    assert!(card.ops().is_empty(), "no card calls for class B");
}

#[test]
fn the_placeholder_floor_is_two_to_the_34() {
    // Q3, for xmem to apply under vk (its range starts at 2^32, the pool at
    // 2^34): lowest raised, highest capped to the window's last byte.
    let top = (1usize << 37) - 1;
    assert_eq!(
        placeholder_window(1 << 32, (1 << 40) - 1),
        Some((1 << 34, top))
    );
    // Inside the window: unchanged.
    assert_eq!(
        placeholder_window(1 << 35, (1 << 36) - 1),
        Some((1 << 35, (1 << 36) - 1))
    );
    // C4's cap already at the window's top: unchanged.
    assert_eq!(placeholder_window(1 << 32, top), Some((1 << 34, top)));
    // 32-bit memory (0..4 GiB) is not moved: xmem leaves it where Windows
    // puts it (below 4 GiB, inside the pool window since WP-M15, so homed).
    assert_eq!(placeholder_window(0, u32::MAX as usize), None);
    assert_eq!(placeholder_window(1 << 37, (1 << 40) - 1), None);
}

#[test]
fn a_placeholder_outside_the_pool_window_gets_no_home_and_is_counted() {
    // Q3: loud when the window runs out. A placeholder xmem reports at or
    // above the top (2^37), or across it, has no class B home (its offset
    // would not be in the pool) and is a window-full event; none is homed.
    // (Since WP-M15 the window starts at 0: one below 2^34 is homed.)
    let (a, card) = attached();
    reserve_placeholder(&a, POOL_END, 64 * MIB);
    reserve_placeholder(&a, POOL_END - MIB, 2 * MIB);
    assert!(card.engine.ranges().is_empty());
    let c = a.counters();
    assert_eq!((c.window_full, c.placeholder_bytes), (2, 0));
    reserve_placeholder(&a, 1 << 33, 64 * MIB);
    assert_eq!(card.lookup(1 << 33).unwrap().1, section_home(1 << 33));
    assert_eq!(a.counters().window_full, 2);
    a.on_reserved(1 << 33, (64 * MIB) as usize, 0x4, A_RESERVE); // gone again
    // One in the window still works afterwards.
    reserve_placeholder(&a, P, 64 * MIB);
    assert_eq!(card.lookup(P).unwrap().1, section_home(P));
    assert_eq!(a.counters().placeholder_bytes, 64 * MIB);
}

#[test]
fn a_placeholder_the_os_refused_for_want_of_room_is_counted() {
    // xmem's `VirtualAlloc2` returned null for a placeholder in the window.
    // (Whether that also panics is up to the call site: the spec says
    // "assert and log loudly"; here only the count is pinned.)
    let (a, card) = attached();
    a.placeholder_refused((256 * MIB) as usize);
    a.placeholder_refused((64 * MIB) as usize);
    let c = a.counters();
    assert_eq!((c.window_full, c.placeholder_bytes), (2, 0));
    assert!(card.engine.ranges().is_empty());
}

// ---- 3. class C ----

#[test]
fn class_c_is_a_bar_arena_home_at_the_placed_address() {
    let (a, card) = attached();
    let (lowest, highest) = (4 * GIB as usize, (1usize << 37) - 1);
    let at = a
        .place_class_c((64 * MIB) as usize, lowest, highest)
        .expect("placed") as u64;
    // The search stayed in the title's window, and placed what it found.
    let Some(Op::Target {
        len,
        lowest: lo,
        highest: hi,
    }) = card.ops().into_iter().next()
    else {
        panic!("the first call is the target search: {:?}", card.ops());
    };
    assert_eq!(len, 64 * MIB);
    assert!(
        lo >= lowest as u64 && hi <= highest as u64 + 1,
        "{lo:#x}..{hi:#x}"
    );
    assert!(at >= lo && at + 64 * MIB <= hi);
    assert_eq!(at % (64 << 10), 0);
    let bars = card.bars();
    assert_eq!(bars.len(), 1);
    let (id, bar_at, bar_len) = bars[0];
    assert_eq!((bar_at, bar_len), (at, 64 * MIB));
    // Registered, and homed: one CardArena home covering the arena.
    assert_eq!(card.registered_ids(), vec![id]);
    assert_eq!(
        card.lookup(at).unwrap(),
        (
            Range::new(at, 64 * MIB),
            Home {
                class: Class::CardArena,
                kind: Kind::CardMapped,
                arena: id,
                offset: 0
            }
        )
    );
    let got = card.resolve(at + 0x2000, 16).unwrap();
    assert_eq!((got.arena, got.offset), (id, 0x2000));
    let c = a.counters();
    assert_eq!((c.bar_arenas, c.bar_bytes), (1, 64 * MIB));
}

#[test]
fn the_notices_xmem_sends_after_a_class_c_placement_confirm_it() {
    // The trap: xmem calls `vram_home_reserve`, then `title_memory_reserved`
    // at the same address with class C bits, then commits. Reuse removal
    // must not delete the arena just placed.
    let (a, card) = attached();
    let at = a
        .place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1)
        .unwrap() as u64;
    let before = card.lookup(at).unwrap();
    a.on_reserved(at as usize, (64 * MIB) as usize, C_PROTECT, C_KIND);
    a.on_committed(at as usize, (64 * MIB) as usize);
    assert_eq!(
        card.lookup(at).unwrap(),
        before,
        "one CardArena home, unchanged"
    );
    assert_eq!(card.engine.ranges().len(), 1);
    assert_eq!(card.count(|o| matches!(o, Op::RemoveArena(_))), 0);
    assert_eq!(card.count(|o| matches!(o, Op::AddArena(_))), 1);
    assert_eq!(card.bars().len(), 1);
    assert!(card.imports().is_empty(), "never also class A");
    assert!(card.retired().is_empty());
    assert_eq!(
        a.reservation(at as usize).map(|r| (r.protect, r.kind)),
        Some((C_PROTECT, C_KIND))
    );
}

#[test]
fn class_c_below_min_placed_is_none_and_the_reservation_is_class_a() {
    let (a, card) = attached();
    assert_eq!(
        a.place_class_c((16 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1),
        None
    );
    assert!(card.bars().is_empty());
    assert_eq!(a.counters().bar_arenas, 0);
    // xmem reserves as usual and tells us: class A, lazy.
    let at = 0x7_0000_0000u64;
    a.on_reserved(at as usize, (16 * MIB) as usize, C_PROTECT, C_KIND);
    a.on_committed(at as usize, (16 * MIB) as usize);
    let (r, h) = card.lookup(at).unwrap();
    assert_eq!(r, Range::new(at, 16 * MIB));
    // Class only (see the replay test): the kind of write-combined memory
    // served as class A is vk-mem's call.
    assert_eq!((h.class, h.offset), (Class::InPlace, 0));
    assert_eq!(card.resolve_plain(at, 4), Err(Miss::Unbound(h.arena, at)));
    // The boundary itself places.
    assert!(
        a.place_class_c(MIN_PLACED as usize, 4 * GIB as usize, (1usize << 37) - 1)
            .is_some()
    );
}

// ---- WP-M22c: class C placements and each way one gives up ----

const C_ASK: usize = (64 * MIB) as usize;
const C_FROM: usize = (4 * GIB) as usize;
const C_TO: usize = (1usize << 37) - 1;

/// A placement that is made counts; each way it gives up counts under its own
/// name, and the others stay at zero.
#[test]
fn m22c_class_c_placements_and_refusals_are_counted_each_under_its_own_name() {
    let (a, card) = attached();
    let c = |a: &Arenas| {
        let k = a.counters();
        [
            k.class_c_placed,
            k.class_c_no_target,
            k.class_c_bar_refused,
            k.class_c_home_refused,
            k.class_c_too_small,
        ]
    };
    assert_eq!(c(&a), [0; 5]);
    // Placed.
    assert!(a.place_class_c(C_ASK, C_FROM, C_TO).is_some());
    assert_eq!(c(&a), [1, 0, 0, 0, 0]);
    // No free range in the window.
    card.no_target.store(true, Relaxed);
    assert_eq!(a.place_class_c(C_ASK, C_FROM, C_TO), None);
    assert_eq!(c(&a), [1, 1, 0, 0, 0]);
    // A target, but the card's placement misses (the driver's cache case).
    card.no_target.store(false, Relaxed);
    card.fail_bar.store(true, Relaxed);
    assert_eq!(a.place_class_c(C_ASK, C_FROM, C_TO), None);
    assert_eq!(a.place_class_c(C_ASK, C_FROM, C_TO), None);
    assert_eq!(c(&a), [1, 1, 2, 0, 0]);
    // Under MIN_PLACED: the title's small reservation is class A by size.
    card.fail_bar.store(false, Relaxed);
    assert_eq!(a.place_class_c((16 * MIB) as usize, C_FROM, C_TO), None);
    assert_eq!(c(&a), [1, 1, 2, 0, 1]);
    // The range table refuses the home (something else already homes the
    // target): the arena just made is let go.
    let (a2, card2) = attached();
    card2
        .engine()
        .edit_ranges(|t| {
            t.insert(
                Range::new(4 * GIB, 64 * MIB),
                Home {
                    class: Class::InPlace,
                    kind: Kind::PcCached,
                    arena: ArenaId(777),
                    offset: 0,
                },
            )
        })
        .unwrap();
    assert_eq!(a2.place_class_c(C_ASK, C_FROM, C_TO), None);
    let k = a2.counters();
    assert_eq!(
        (k.class_c_placed, k.class_c_home_refused, k.bar_arenas),
        (0, 1, 0)
    );
    // A refusal is not a placement: the glue's live counts did not move.
    assert_eq!(a.counters().bar_arenas, 1);
}

// ---- WP-M24: class C is class A under vk unless VICTORY_VK_CLASS_C=1 ----

/// Only `1` opts in; unset, `0`, empty and anything else leave class C as
/// class A.
#[test]
fn m24_the_class_c_knob_is_off_unless_it_says_1() {
    for off in [
        None,
        Some(""),
        Some("0"),
        Some("2"),
        Some("true"),
        Some("on"),
    ] {
        assert!(!parse_class_c(off), "{off:?}");
    }
    assert!(parse_class_c(Some("1")));
    assert!(parse_class_c(Some(" 1 ")));
}

/// Knob off (the default): the reservation is declined and counted, the card
/// is never asked (no target search, no placement), nothing else moves, and
/// the one info line is taken at the first decline only.
#[test]
fn m24_knob_off_declines_counts_and_never_asks_the_card() {
    let (a, card) = attached();
    assert!(!a.class_c_declined_logged.load(Relaxed));
    assert_eq!(a.reserve_class_c(false, C_ASK, C_FROM, C_TO), None);
    assert!(
        a.class_c_declined_logged.load(Relaxed),
        "the first decline is logged"
    );
    assert_eq!(a.reserve_class_c(false, C_ASK, C_FROM, C_TO), None);
    assert_eq!(
        a.reserve_class_c(false, (16 * MIB) as usize, C_FROM, C_TO),
        None
    );
    assert_eq!(
        a.counters(),
        Counters {
            class_c_declined: 3,
            ..Counters::default()
        }
    );
    assert!(
        card.ops().is_empty(),
        "the card was asked: {:?}",
        card.ops()
    );
    assert!(card.bars().is_empty());
}

/// Declined with no card yet too: that is the knob's doing, not the missing
/// card's, so `no_card` stays 0.
#[test]
fn m24_knob_off_before_attach_is_declined_not_no_card() {
    let a = Arenas::new();
    assert_eq!(a.reserve_class_c(false, C_ASK, C_FROM, C_TO), None);
    let k = a.counters();
    assert_eq!((k.class_c_declined, k.class_c_no_card), (1, 0));
}

/// Knob on, no card attached yet: the reservation stays class A, and the exit
/// is counted (not silent).
#[test]
fn m24_knob_on_without_a_card_is_none_and_counted_as_no_card() {
    let a = Arenas::new();
    assert_eq!(a.reserve_class_c(true, C_ASK, C_FROM, C_TO), None);
    assert_eq!(a.reserve_class_c(true, C_ASK, C_FROM, C_TO), None);
    assert_eq!(
        a.counters(),
        Counters {
            class_c_no_card: 2,
            ..Counters::default()
        }
    );
}

/// Knob on with a card: today's path, placed, and neither M24 counter moves.
#[test]
fn m24_knob_on_with_a_card_places_as_before() {
    let (a, card) = attached();
    let at = a
        .reserve_class_c(true, C_ASK, C_FROM, C_TO)
        .expect("placed");
    assert_eq!(card.bars(), [(ArenaId(1), at as u64, C_ASK as u64)]);
    let k = a.counters();
    assert_eq!(
        (
            k.class_c_placed,
            k.class_c_declined,
            k.class_c_no_card,
            k.bar_arenas
        ),
        (1, 0, 0, 1)
    );
}

/// The first few refusals of a kind are logged in full, then one in a
/// thousand.
#[test]
fn m22c_refusals_are_logged_for_the_first_few_then_every_thousandth() {
    let logged: Vec<u64> = (1..=3000).filter(|&n| logged_in_full(n)).collect();
    assert_eq!(
        logged,
        [1, 2, 3, 4, 5, 6, 7, 8, 1000, 2000, 3000],
        "the first {REFUSAL_LOGGED}, then every {REFUSAL_EVERY}th"
    );
}

#[test]
fn class_c_that_cannot_be_placed_leaves_nothing_behind() {
    let (a, card) = attached();
    // No free target in the window.
    card.no_target.store(true, Relaxed);
    assert_eq!(
        a.place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1),
        None
    );
    assert!(card.bars().is_empty());
    // A target, but the placement misses (no ReBAR, or it landed elsewhere).
    card.no_target.store(false, Relaxed);
    card.fail_bar.store(true, Relaxed);
    assert_eq!(
        a.place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1),
        None
    );
    assert_eq!(card.bars().len(), 1, "one attempt");
    assert!(card.engine.ranges().is_empty(), "no home");
    assert!(card.registered_ids().is_empty(), "nothing registered");
    assert_eq!(
        card.count(|o| matches!(o, Op::AddArena(_) | Op::RemoveArena(_))),
        0
    );
    let c = a.counters();
    assert_eq!((c.bar_arenas, c.bar_bytes), (0, 0));
}

// ---- 4. class A, lazy ----

#[test]
fn class_a_has_a_home_and_no_arena_until_the_card_names_it() {
    let (a, card) = attached();
    reserve_committed(&a, A, 16 * MIB);
    let (r, h) = card.lookup(A).unwrap();
    assert_eq!(r, Range::new(A, 16 * MIB));
    assert_eq!(
        (h.class, h.kind, h.offset),
        (Class::InPlace, Kind::PcCached, 0)
    );
    // Nothing imported, registered or counted: memory the card never names
    // is never imported.
    assert_eq!(
        card.resolve_plain(A + 8, 4),
        Err(Miss::Unbound(h.arena, A + 8))
    );
    assert!(card.ops().is_empty());
    assert_eq!(a.counters(), Counters::default());

    // The card names it: the hook imports, once.
    let got = card.resolve(A + 0x1234, 0x40).unwrap();
    assert_eq!(
        (got.arena, got.offset, got.room),
        (h.arena, 0x1234, 16 * MIB - 0x1234)
    );
    assert_eq!(card.imports(), vec![(h.arena, A, 16 * MIB)]);
    assert_eq!(card.registered_ids(), vec![h.arena]);
    // Later names reuse it.
    let again = card.resolve(A + 0x80_0000, 0x40).unwrap();
    assert_eq!(again.address - got.address, 0x80_0000 - 0x1234);
    assert_eq!(card.imports().len(), 1);
    assert_eq!(
        card.resolver.stats().bound,
        1,
        "bound once through the hook"
    );
}

#[test]
fn two_threads_naming_one_arena_import_it_once() {
    let (a, card) = attached();
    card.set_import_delay(Duration::from_millis(60));
    reserve_committed(&a, A, 16 * MIB);
    let id = card.lookup(A).unwrap().1.arena;
    let start = Arc::new(Barrier::new(4));
    let threads: Vec<_> = (0..4)
        .map(|i| {
            let (a, card, start) = (a.clone(), card.clone(), start.clone());
            std::thread::spawn(move || {
                start.wait();
                if i % 2 == 0 {
                    // Through the backend's resolve path.
                    card.resolve(A + 0x100, 16).ok().map(|r| r.address)
                } else {
                    // And straight into the hook body.
                    a.on_unbound(id).map(|vk| vk.address + 0x100)
                }
            })
        })
        .collect();
    let got: Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();
    assert!(got.iter().all(|g| g.is_some()), "{got:?}");
    assert!(
        got.iter().all(|g| *g == got[0]),
        "one object for everyone: {got:?}"
    );
    assert_eq!(card.imports().len(), 1, "exactly one import");
    assert_eq!(card.count(|o| matches!(o, Op::AddArena(_))), 1);
    assert_eq!(a.counters().host_imports, 1);
}

#[test]
fn the_import_covers_the_committed_extent_not_the_reservation() {
    // 64 MiB reserved, 8 MiB committed in two commits from its start: one
    // import of exactly those 8 MiB.
    let (a, card) = attached();
    a.on_reserved(A as usize, (64 * MIB) as usize, A_PROTECT, A_RESERVE);
    a.on_committed(A as usize, (2 * MIB) as usize);
    a.on_committed((A + 2 * MIB) as usize, (6 * MIB) as usize);
    card.resolve(A + 7 * MIB, 16).unwrap();
    let id = card.lookup(A + 7 * MIB).unwrap().1.arena;
    assert_eq!(card.imports(), vec![(id, A, 8 * MIB)]);
    assert_eq!(a.counters().host_import_bytes, 8 * MIB);
    // 4 KiB aligned: what HostImport::new requires.
    let (_, at, len) = card.imports()[0];
    assert_eq!((at % IMPORT_ALIGN, len % IMPORT_ALIGN), (0, 0));
}

#[test]
fn growth_before_the_import_only_widens_the_extent() {
    let (a, card) = attached();
    a.on_reserved(A as usize, (64 * MIB) as usize, A_PROTECT, A_RESERVE);
    a.on_committed(A as usize, (2 * MIB) as usize);
    a.on_committed((A + 2 * MIB) as usize, (6 * MIB) as usize);
    assert!(card.ops().is_empty(), "nothing is imported by a commit");
    assert_eq!(a.counters(), Counters::default());
    card.resolve(A + 7 * MIB + 0x10, 16).unwrap();
    assert_eq!(card.imports().len(), 1, "one import, over the grown extent");
    assert_eq!(card.retired(), vec![], "nothing to retire");
}

#[test]
fn growth_after_the_import_replaces_it_and_retires_the_old_one() {
    let (a, card) = attached();
    a.on_reserved(A as usize, (64 * MIB) as usize, A_PROTECT, A_RESERVE);
    a.on_committed(A as usize, (4 * MIB) as usize);
    let first = card.resolve(A + 0x10, 16).unwrap();
    assert_eq!(card.imports().len(), 1);
    assert_eq!(card.imports()[0].2, 4 * MIB);
    // More is committed, past the imported extent.
    a.on_committed((A + 4 * MIB) as usize, (4 * MIB) as usize);
    // The card names the new part (whether the glue re-imports at the commit
    // or at this miss, the card sees one new import over all 8 MiB).
    let tail = card.resolve(A + 7 * MIB + 0x10, 16).unwrap();
    let imports = card.imports();
    assert_eq!(imports.len(), 2, "{imports:?}");
    assert_eq!((imports[1].1, imports[1].2), (A, 8 * MIB));
    // The old import went through Retire, at the latest submitted epoch,
    // once; the new one is live.
    assert_eq!(
        card.retired(),
        vec![(1, EPOCH)],
        "the first import's handle"
    );
    // Old and new addresses resolve to one contiguous arena.
    let head = card.resolve(A + 0x10, 16).unwrap();
    assert_eq!(tail.address - head.address, 7 * MIB);
    assert_ne!(
        head.address, first.address,
        "the replacement is a new object"
    );
    // Counters are live (body decision): the replaced import is not held.
    assert_eq!(a.counters().host_imports, 1);
    assert_no_stale_arenas(&card, &[A]);
}

#[test]
fn a_failed_import_is_a_miss_not_a_registration() {
    let (a, card) = attached();
    card.fail_import.store(true, Relaxed);
    reserve_committed(&a, A, 16 * MIB);
    let id = card.lookup(A).unwrap().1.arena;
    assert_eq!(card.resolve(A, 4), Err(Miss::Unbound(id, A)));
    assert_eq!(a.on_unbound(id), None);
    assert!(card.registered_ids().is_empty());
    assert_eq!(card.count(|o| matches!(o, Op::AddArena(_))), 0);
    let c = a.counters();
    assert_eq!((c.host_imports, c.host_import_bytes), (0, 0));
}

#[test]
fn the_unbound_hook_ignores_arenas_that_are_not_class_a_of_ours() {
    let (a, card) = attached();
    reserve_placeholder(&a, P, 64 * MIB);
    let c = a
        .place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1)
        .unwrap() as u64;
    let ops_before = card.ops();
    // Unknown ids and the pool's / probe's: nothing to import for them.
    // (An already bound class C arena is not asked about: the resolver only
    // calls the hook on `Miss::Unbound`.)
    assert_eq!(a.on_unbound(ArenaId(4242)), None);
    assert_eq!(a.on_unbound(SPARSE_ARENA), None);
    assert_eq!(a.on_unbound(ArenaId(u32::MAX)), None);
    assert_eq!(card.ops(), ops_before, "no card calls");
    let _ = c;
}

// ---- 5. reuse is free ----

#[test]
fn reuse_over_an_imported_class_a_arena_removes_it_and_retires_the_import() {
    let (a, card) = attached();
    reserve_committed(&a, A, 16 * MIB);
    card.resolve(A, 4).unwrap();
    let old = card.lookup(A).unwrap().1.arena;
    // The title freed it (unseen) and reserved there again.
    a.on_reserved(A as usize, (16 * MIB) as usize, 0x4, A_RESERVE);
    assert_eq!(card.lookup(A), None, "the old home is gone");
    assert_eq!(card.count(|o| *o == Op::RemoveArena(old)), 1);
    assert_eq!(card.remove_errors.load(Relaxed), 0);
    assert_eq!(card.retired(), vec![(1, EPOCH)]);
    assert_no_stale_arenas(&card, &[A]);
}

#[test]
fn reuse_over_a_class_a_home_that_was_never_imported_needs_no_remove_arena() {
    // `Backend::remove_arena` errs for an arena with no object.
    let (a, card) = attached();
    reserve_committed(&a, A, 16 * MIB);
    a.on_reserved(A as usize, (16 * MIB) as usize, 0x4, A_RESERVE);
    assert_eq!(card.lookup(A), None);
    assert_eq!(card.count(|o| matches!(o, Op::RemoveArena(_))), 0);
    assert_eq!(card.remove_errors.load(Relaxed), 0);
    assert!(card.retired().is_empty());
}

#[test]
fn reuse_over_a_placeholder_never_removes_the_pool_arena() {
    // The pool arena is the backend's and shared by every placeholder.
    let w = PLACEHOLDER_FLOOR + 0x1_0000_0000;
    let (a, card) = attached();
    reserve_placeholder(&a, w, 64 * MIB);
    reserve_placeholder(&a, w + 128 * MIB, 64 * MIB);
    // The first placeholder's address is reserved again, as class A.
    reserve_committed(&a, w, 64 * MIB);
    let (r, h) = card.lookup(w).unwrap();
    assert_eq!((r, h.class), (Range::new(w, 64 * MIB), Class::InPlace));
    assert_eq!(card.count(|o| matches!(o, Op::RemoveArena(_))), 0);
    assert_eq!(card.remove_errors.load(Relaxed), 0);
    assert!(card.retired().is_empty());
    // The other placeholder still resolves through the pool.
    assert_eq!(
        card.resolve(w + 128 * MIB, 4).map(|r| r.arena),
        Ok(SPARSE_ARENA)
    );
    // And the first one's placeholder home is gone, not just shadowed.
    assert_eq!(card.engine.ranges().len(), 2);
}

#[test]
fn reuse_over_a_class_c_arena_removes_it_and_retires_the_bar_arena() {
    let (a, card) = attached();
    let at = a
        .place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1)
        .unwrap() as u64;
    let id = card.lookup(at).unwrap().1.arena;
    // xmem's notices for the placement confirm it (see the test of that name);
    // only then does a later reservation there mean the title freed it.
    a.on_reserved(at as usize, (64 * MIB) as usize, C_PROTECT, C_KIND);
    a.on_committed(at as usize, (64 * MIB) as usize);
    assert_eq!(card.count(|o| matches!(o, Op::RemoveArena(_))), 0);
    a.on_reserved(at as usize, (64 * MIB) as usize, 0x4, A_RESERVE);
    assert_eq!(card.lookup(at), None);
    assert_eq!(card.count(|o| *o == Op::RemoveArena(id)), 1);
    assert_eq!(card.retired(), vec![(1, EPOCH)]);
    assert_eq!(card.remove_errors.load(Relaxed), 0);
    assert!(card.registered_ids().is_empty());
}

#[test]
fn a_reservation_that_overlaps_part_of_an_old_home_removes_the_whole_home() {
    // A new reservation can only land in released address space, so the
    // old reservation is gone entirely, not just the overlapped part.
    let w = PLACEHOLDER_FLOOR + 0x1_0000_0000;
    let (a, card) = attached();
    reserve_committed(&a, w, 16 * MIB);
    card.resolve(w, 4).unwrap();
    // The new one covers the old one's second half and beyond.
    reserve_placeholder(&a, w + 8 * MIB, 32 * MIB);
    assert_eq!(card.lookup(w), None, "the first half is not left behind");
    assert_eq!(card.lookup(w + 4 * MIB), None);
    assert_eq!(
        card.lookup(w + 8 * MIB).unwrap().1,
        section_home(w + 8 * MIB)
    );
    assert_eq!(card.count(|o| matches!(o, Op::RemoveArena(_))), 1);
    assert_eq!(card.retired().len(), 1);
    assert_no_stale_arenas(&card, &[w, w + 8 * MIB]);
}

#[test]
fn a_reservation_over_several_old_homes_removes_every_one() {
    let (a, card) = attached();
    reserve_committed(&a, A, 16 * MIB);
    reserve_committed(&a, A + 16 * MIB, 16 * MIB);
    reserve_committed(&a, A + 64 * MIB, 16 * MIB); // beyond the new range
    card.resolve(A, 4).unwrap();
    card.resolve(A + 16 * MIB, 4).unwrap();
    a.on_reserved((A + 8 * MIB) as usize, (16 * MIB) as usize, 0x4, A_RESERVE);
    assert_eq!(card.lookup(A), None);
    assert_eq!(card.lookup(A + 16 * MIB), None);
    assert!(card.lookup(A + 64 * MIB).is_some(), "untouched");
    assert_eq!(card.count(|o| matches!(o, Op::RemoveArena(_))), 2);
    assert_eq!(card.retired().len(), 2);
    assert_eq!(card.remove_errors.load(Relaxed), 0);
    assert_no_stale_arenas(&card, &[A, A + 16 * MIB, A + 64 * MIB]);
}

// ---- 6. arena ids ----

#[test]
fn arena_ids_count_up_from_one() {
    let mut ids = Ids::new();
    assert_eq!(
        [ids.next(), ids.next(), ids.next()],
        [ArenaId(1), ArenaId(2), ArenaId(3)]
    );
}

#[test]
fn arena_ids_stop_before_the_reserved_ones() {
    // SPARSE_ARENA is u32::MAX - 1 and the bar probe is u32::MAX: the last
    // id handed out is u32::MAX - 2.
    let mut ids = Ids::starting_at(u32::MAX - 3);
    assert_eq!(ids.next(), ArenaId(u32::MAX - 3));
    assert_eq!(ids.next(), ArenaId(u32::MAX - 2));
}

#[test]
fn arena_ids_assert_rather_than_reach_the_reserved_ones() {
    let mut ids = Ids::starting_at(u32::MAX - 2);
    assert_eq!(ids.next(), ArenaId(u32::MAX - 2));
    // The next would be u32::MAX - 1 = SPARSE_ARENA: a panic, not an id.
    // (Checked after a good id, so a `todo!()` can't pass for the assert.)
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| ids.next()));
    assert!(r.is_err(), "handed out {:?}", r.ok());
}

#[test]
fn homes_take_ids_from_one_and_ids_are_not_reused() {
    let (a, card) = attached();
    // A placeholder uses the pool arena: no id taken.
    reserve_placeholder(&a, P, 64 * MIB);
    let c = a
        .place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1)
        .unwrap() as u64;
    reserve_committed(&a, A, 16 * MIB);
    reserve_committed(&a, A2, 16 * MIB);
    let id = |at| card.lookup(at).unwrap().1.arena;
    assert_eq!([id(c), id(A), id(A2)], [ArenaId(1), ArenaId(2), ArenaId(3)]);
    // Free and reserve again at the same address: a fresh id, never 2.
    reserve_committed(&a, A, 16 * MIB);
    assert_eq!(id(A), ArenaId(4));
}

#[test]
fn the_glue_asserts_when_ids_run_out() {
    let card = FakeCard::new();
    let a = Arc::new(Arenas::with_ids(Ids::starting_at(u32::MAX - 3)));
    a.attach(card.clone());
    reserve_committed(&a, A, 16 * MIB);
    reserve_committed(&a, A2, 16 * MIB);
    let id = |at| card.lookup(at).unwrap().1.arena;
    assert_eq!(
        [id(A), id(A2)],
        [ArenaId(u32::MAX - 3), ArenaId(u32::MAX - 2)]
    );
    // The third would be SPARSE_ARENA: the glue asserts (a panic), and
    // hands no home out under a reserved id.
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        reserve_committed(&a, 0x4_0000_0000, 16 * MIB)
    }));
    assert!(r.is_err());
    assert!(
        card.lookup(0x4_0000_0000)
            .is_none_or(|(_, h)| h.arena.0 < u32::MAX - 1)
    );
}

// ---- 7. counters ----

#[test]
fn the_counters_count_imports_bars_placeholders_and_window_full_events() {
    let (a, card) = attached();
    assert_eq!(a.counters(), Counters::default());
    // Placeholders: bytes homed.
    reserve_placeholder(&a, P, 64 * MIB);
    reserve_placeholder(&a, P + 64 * MIB, 32 * MIB);
    // Window full: events, not bytes.
    reserve_placeholder(&a, POOL_END, 16 * MIB);
    a.placeholder_refused((16 * MIB) as usize);
    // Class C: one bar arena.
    a.place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1)
        .unwrap();
    // Class A: counted when imported, not when homed.
    reserve_committed(&a, A, 16 * MIB);
    reserve_committed(&a, A2, 8 * MIB);
    assert_eq!(a.counters().host_imports, 0);
    card.resolve(A, 4).unwrap();
    assert_eq!(
        a.counters(),
        Counters {
            host_imports: 1,
            host_import_bytes: 16 * MIB,
            bar_arenas: 1,
            bar_bytes: 64 * MIB,
            placeholder_bytes: 96 * MIB,
            window_full: 2,
            class_c_placed: 1,
            ..Counters::default()
        }
    );
    // The second arena is imported when named.
    card.resolve(A2 + 4096, 4).unwrap();
    let c = a.counters();
    assert_eq!((c.host_imports, c.host_import_bytes), (2, 24 * MIB));
}

// ---- body decisions (vk-mem, 12-02) ----

#[test]
fn an_import_stops_at_a_commit_gap() {
    // The import covers the contiguous committed run from the base: no
    // import past a gap (a HostImport needs committed memory).
    let (a, card) = attached();
    a.on_reserved(A as usize, (64 * MIB) as usize, A_PROTECT, A_RESERVE);
    a.on_committed(A as usize, (4 * MIB) as usize);
    a.on_committed((A + 8 * MIB) as usize, (4 * MIB) as usize);
    let got = card.resolve(A + 0x10, 16).unwrap();
    let id = card.lookup(A).unwrap().1.arena;
    assert_eq!(card.imports(), vec![(id, A, 4 * MIB)]);
    assert_eq!(card.registered.lock().unwrap()[&id].size, 4 * MIB);
    assert_eq!(a.counters().host_import_bytes, 4 * MIB);
    assert_ne!(got.address, 0);
    // The commit that closes the gap grows the run: imported afresh.
    a.on_committed((A + 4 * MIB) as usize, (4 * MIB) as usize);
    card.resolve(A + 11 * MIB, 16).unwrap();
    assert_eq!(card.imports().last().copied(), Some((id, A, 12 * MIB)));
}

#[test]
fn a_reservation_whose_base_is_not_committed_finds_no_import() {
    let (a, card) = attached();
    a.on_reserved(A as usize, (64 * MIB) as usize, A_PROTECT, A_RESERVE);
    a.on_committed((A + 4 * MIB) as usize, (4 * MIB) as usize);
    let id = card.lookup(A + 5 * MIB).unwrap().1.arena;
    assert_eq!(
        card.resolve(A + 5 * MIB, 16),
        Err(Miss::Unbound(id, A + 5 * MIB))
    );
    assert!(card.imports().is_empty());
    assert_eq!(a.counters(), Counters::default());
    // Asked again: still a miss, and no import is tried.
    assert!(card.resolve(A + 5 * MIB, 16).is_err());
    assert!(card.imports().is_empty());
    // Once the base is committed it imports (the run from the base).
    a.on_committed(A as usize, (4 * MIB) as usize);
    assert!(card.resolve(A + 5 * MIB, 16).is_ok());
    assert_eq!(card.imports(), vec![(id, A, 8 * MIB)]);
}

#[test]
fn growth_after_the_import_is_unbound_until_the_next_naming_and_keeps_the_id() {
    let (a, card) = attached();
    a.on_reserved(A as usize, (64 * MIB) as usize, A_PROTECT, A_RESERVE);
    a.on_committed(A as usize, (4 * MIB) as usize);
    card.resolve(A + 0x10, 16).unwrap();
    let id = card.lookup(A).unwrap().1.arena;
    assert_eq!(card.registered_ids(), vec![id]);
    a.on_committed((A + 4 * MIB) as usize, (4 * MIB) as usize);
    // At the commit: unbound at once (the old object retired), nothing
    // imported yet.
    assert_eq!(card.count(|o| *o == Op::RemoveArena(id)), 1);
    assert_eq!(card.retired(), vec![(1, EPOCH)]);
    assert_eq!(
        card.imports().len(),
        1,
        "nothing is imported at commit time"
    );
    assert!(card.registered_ids().is_empty());
    assert_eq!(
        card.resolve_plain(A + 0x10, 16),
        Err(Miss::Unbound(id, A + 0x10))
    );
    // The next naming imports the grown extent, under the same id.
    card.resolve(A + 0x10, 16).unwrap();
    let imports = card.imports();
    assert_eq!(imports.len(), 2);
    assert_eq!(imports[1], (id, A, 8 * MIB));
    assert_eq!(card.lookup(A).unwrap().1.arena, id);
    assert_eq!(card.registered_ids(), vec![id]);
    // Growth within the imported extent changes nothing.
    let before = card.ops().len();
    a.on_committed((A + 4 * MIB) as usize, MIB as usize);
    assert_eq!(card.ops().len(), before);
}

#[test]
fn counters_are_live_and_drop_on_reuse_and_growth() {
    let (a, card) = attached();
    let w = PLACEHOLDER_FLOOR + 0x1_0000_0000;
    reserve_placeholder(&a, w, 64 * MIB);
    let bar = a
        .place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1)
        .unwrap() as u64;
    a.on_reserved(A as usize, (64 * MIB) as usize, A_PROTECT, A_RESERVE);
    a.on_committed(A as usize, (4 * MIB) as usize);
    card.resolve(A, 4).unwrap();
    let held = |a: &Arenas| {
        let c = a.counters();
        (
            c.host_imports,
            c.host_import_bytes,
            c.bar_arenas,
            c.bar_bytes,
            c.placeholder_bytes,
        )
    };
    assert_eq!(held(&a), (1, 4 * MIB, 1, 64 * MIB, 64 * MIB));
    // Growth drops the import's count until it is imported again.
    a.on_committed((A + 4 * MIB) as usize, (4 * MIB) as usize);
    assert_eq!(held(&a), (0, 0, 1, 64 * MIB, 64 * MIB));
    card.resolve(A, 4).unwrap();
    assert_eq!(held(&a), (1, 8 * MIB, 1, 64 * MIB, 64 * MIB));
    // Reuse drops each kind.
    a.on_reserved(A as usize, (64 * MIB) as usize, 0x4, A_RESERVE);
    assert_eq!(held(&a), (0, 0, 1, 64 * MIB, 64 * MIB));
    // (Not the placed size: that would be xmem's own notice, a confirmation.)
    a.on_reserved(bar as usize, (16 * MIB) as usize, 0x4, A_RESERVE);
    assert_eq!(held(&a), (0, 0, 0, 0, 64 * MIB));
    a.on_reserved(w as usize, (64 * MIB) as usize, 0x4, A_RESERVE);
    assert_eq!(held(&a), (0, 0, 0, 0, 0));
}

#[test]
fn window_full_stays_counted_after_the_placeholders_are_gone() {
    // All-time, unlike the rest.
    let (a, _card) = attached();
    a.placeholder_refused((64 * MIB) as usize);
    reserve_placeholder(&a, POOL_END, 64 * MIB);
    reserve_placeholder(&a, P, 64 * MIB);
    a.on_reserved(P as usize, (64 * MIB) as usize, 0x4, A_RESERVE);
    let c = a.counters();
    assert_eq!((c.window_full, c.placeholder_bytes), (2, 0));
}

#[test]
fn a_placed_class_c_arena_is_confirmed_only_by_the_same_address_and_size() {
    // xmem's notice for the placement carries the size it asked for; a
    // reservation at the same address with another size is a reuse.
    let (a, card) = attached();
    let at = a
        .place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1)
        .unwrap() as u64;
    let id = card.lookup(at).unwrap().1.arena;
    a.on_reserved(at as usize, (32 * MIB) as usize, C_PROTECT, C_KIND);
    assert_eq!(card.count(|o| *o == Op::RemoveArena(id)), 1);
    assert_eq!(card.retired().len(), 1);
    assert_eq!(a.counters().bar_arenas, 0);
    // The new reservation is its own: class A over 32 MiB, lazy.
    a.on_committed(at as usize, (32 * MIB) as usize);
    let (r, h) = card.lookup(at).unwrap();
    assert_eq!((r, h.class), (Range::new(at, 32 * MIB), Class::InPlace));
    assert_ne!(h.arena, id);
    assert!(
        card.lookup(at + 32 * MIB).is_none(),
        "the old home is gone whole"
    );
}

#[test]
fn a_confirmed_class_c_arena_is_reused_by_the_same_reservation_again() {
    // Confirmation is once: the same (at, len) again means the title freed
    // and reserved there again.
    let (a, card) = attached();
    let at = a
        .place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1)
        .unwrap() as u64;
    let id = card.lookup(at).unwrap().1.arena;
    a.on_reserved(at as usize, (64 * MIB) as usize, C_PROTECT, C_KIND);
    assert_eq!(card.count(|o| matches!(o, Op::RemoveArena(_))), 0);
    a.on_reserved(at as usize, (64 * MIB) as usize, C_PROTECT, C_KIND);
    assert_eq!(card.count(|o| *o == Op::RemoveArena(id)), 1);
    assert_eq!(a.counters().bar_arenas, 0);
}

#[test]
fn a_slow_import_does_not_block_the_title_threads() {
    // The import runs outside the glue's lock: xmem's notices (title
    // threads) go on while a recording thread waits on the driver.
    let (a, card) = attached();
    card.set_import_delay(Duration::from_millis(600));
    reserve_committed(&a, A, 16 * MIB);
    let t = {
        let card = card.clone();
        std::thread::spawn(move || card.resolve(A + 0x10, 16).is_ok())
    };
    // Wait until the import has started.
    let started = std::time::Instant::now();
    while card.imports().is_empty() {
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "import never started"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    let t0 = std::time::Instant::now();
    reserve_placeholder(&a, P, 64 * MIB);
    reserve_committed(&a, A2, 16 * MIB);
    a.on_committed(A2 as usize, (16 * MIB) as usize);
    let _ = a.counters();
    let _ = a.reservation(A as usize);
    assert!(
        t0.elapsed() < Duration::from_millis(300),
        "blocked for {:?} behind a 600 ms import",
        t0.elapsed()
    );
    assert!(t.join().unwrap());
    assert_eq!(card.imports().len(), 1);
}

#[test]
fn a_reservation_reused_during_its_import_discards_the_import() {
    let (a, card) = attached();
    card.set_import_delay(Duration::from_millis(300));
    reserve_committed(&a, A, 16 * MIB);
    let id = card.lookup(A).unwrap().1.arena;
    let t = {
        let card = card.clone();
        std::thread::spawn(move || card.resolve(A + 0x10, 16))
    };
    while card.imports().is_empty() {
        std::thread::sleep(Duration::from_millis(1));
    }
    // The title frees it and reserves there again, mid-import.
    a.on_reserved(A as usize, (16 * MIB) as usize, 0x4, A_RESERVE);
    assert_eq!(t.join().unwrap(), Err(Miss::Unbound(id, A + 0x10)));
    // The object made for the gone arena was retired, never registered.
    assert_eq!(card.retired().len(), 1);
    assert_eq!(card.count(|o| matches!(o, Op::AddArena(_))), 0);
    assert!(card.registered_ids().is_empty());
    assert_eq!(a.counters(), Counters::default());
}

#[test]
fn a_commit_outside_every_reservation_is_ignored() {
    let (a, card) = attached();
    reserve_committed(&a, A, 16 * MIB);
    // Past the end, below any reservation, and in no reservation at all.
    a.on_committed((A + 16 * MIB) as usize, MIB as usize);
    a.on_committed(0x1000, 0x1000);
    a.on_committed((1usize << 41) + 0x1_0000, 0x1_0000);
    assert_eq!(card.engine.ranges().len(), 1);
    assert_eq!(
        a.reservation(A as usize).unwrap().committed,
        vec![Range::new(A, 16 * MIB)]
    );
    assert!(card.ops().is_empty());
}

#[test]
fn a_class_a_home_is_pc_cached_whatever_the_bits() {
    // Under vk the bytes are PC memory: write-combined bits too.
    let (a, card) = attached();
    a.on_reserved(A as usize, (16 * MIB) as usize, C_PROTECT, C_KIND);
    a.on_committed(A as usize, (16 * MIB) as usize);
    reserve_committed(&a, A2, 16 * MIB);
    for at in [A, A2] {
        let h = card.lookup(at).unwrap().1;
        assert_eq!(
            (h.class, h.kind, h.offset),
            (Class::InPlace, Kind::PcCached, 0)
        );
    }
}

#[test]
fn reuse_retires_everything_it_removed_at_one_epoch_after_the_lock_is_dropped() {
    // `latest_epoch` and `retire` take the submitter's lock in the real card:
    // never under the glue's state lock (a recorder holding the submitter's
    // lock enters the unbound hook, which takes the state lock).
    let (a, card) = attached();
    reserve_committed(&a, A, 16 * MIB);
    reserve_committed(&a, A + 16 * MIB, 16 * MIB);
    card.resolve(A, 4).unwrap();
    card.resolve(A + 16 * MIB, 4).unwrap();
    let bar = a
        .place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1)
        .unwrap() as u64;
    let epochs = card.epoch_calls.load(Relaxed);
    // One reservation over both imported homes.
    a.on_reserved(A as usize, (32 * MIB) as usize, 0x4, A_RESERVE);
    let mut retired = card.retired();
    retired.sort_by_key(|r| r.0);
    assert_eq!(retired, vec![(1, EPOCH), (2, EPOCH)]);
    assert_eq!(
        card.epoch_calls.load(Relaxed) - epochs,
        1,
        "one epoch for all"
    );
    // A class C arena (confirmed, then reused).
    a.on_reserved(bar as usize, (64 * MIB) as usize, C_PROTECT, C_KIND);
    a.on_reserved(bar as usize, (64 * MIB) as usize, 0x4, A_RESERVE);
    assert_eq!(card.retired().len(), 3);
    assert_eq!(card.lock_violations.load(Relaxed), 0);
}

#[test]
fn growth_retires_the_old_import_after_the_lock_is_dropped() {
    let (a, card) = attached();
    a.on_reserved(A as usize, (64 * MIB) as usize, A_PROTECT, A_RESERVE);
    a.on_committed(A as usize, (4 * MIB) as usize);
    card.resolve(A, 4).unwrap();
    let epochs = card.epoch_calls.load(Relaxed);
    a.on_committed((A + 4 * MIB) as usize, (4 * MIB) as usize);
    assert_eq!(card.retired(), vec![(1, EPOCH)]);
    assert_eq!(card.epoch_calls.load(Relaxed) - epochs, 1);
    assert_eq!(card.lock_violations.load(Relaxed), 0);
}

#[test]
fn a_stale_import_is_retired_after_the_lock_is_dropped() {
    // The reservation is reused while its import runs (the discarded path),
    // and grown while it runs (discarded, then imported again).
    let (a, card) = attached();
    card.set_import_delay(Duration::from_millis(200));
    a.on_reserved(A as usize, (64 * MIB) as usize, A_PROTECT, A_RESERVE);
    a.on_committed(A as usize, (4 * MIB) as usize);
    let t = {
        let card = card.clone();
        std::thread::spawn(move || card.resolve(A + 0x10, 16).is_ok())
    };
    while card.imports().is_empty() {
        std::thread::sleep(Duration::from_millis(1));
    }
    a.on_committed((A + 4 * MIB) as usize, (4 * MIB) as usize);
    assert!(t.join().unwrap(), "imported again at the grown extent");
    let imports = card.imports();
    assert_eq!(
        imports.iter().map(|i| i.2).collect::<Vec<_>>(),
        vec![4 * MIB, 8 * MIB]
    );
    // The first object was retired, never registered.
    assert_eq!(card.retired(), vec![(1, EPOCH)]);
    assert_eq!(card.count(|o| matches!(o, Op::AddArena(_))), 1);
    assert_eq!(card.lock_violations.load(Relaxed), 0);
    assert_eq!(a.counters().host_imports, 1);
}

#[test]
fn class_c_is_searched_below_the_placeholder_window_first() {
    let (a, card) = attached();
    let at = a
        .place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1)
        .unwrap() as u64;
    let asks: Vec<_> = card
        .ops()
        .into_iter()
        .filter_map(|o| match o {
            Op::Target {
                lowest, highest, ..
            } => Some((lowest, highest)),
            _ => None,
        })
        .collect();
    assert_eq!(asks.len(), 1, "found below the window: no second ask");
    assert!(asks[0].1 <= PLACEHOLDER_FLOOR, "{asks:?}");
    assert!(at + 64 * MIB <= PLACEHOLDER_FLOOR);
}

#[test]
fn class_c_falls_back_to_the_placeholder_window_only_when_nothing_is_free_below() {
    let (a, card) = attached();
    card.target_floor.store(PLACEHOLDER_FLOOR, Relaxed);
    let at = a
        .place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1)
        .unwrap() as u64;
    let asks: Vec<_> = card
        .ops()
        .into_iter()
        .filter_map(|o| match o {
            Op::Target {
                lowest, highest, ..
            } => Some((lowest, highest)),
            _ => None,
        })
        .collect();
    assert_eq!(asks.len(), 2, "{asks:?}");
    assert!(
        asks[0].1 <= PLACEHOLDER_FLOOR,
        "the first ask is below the floor"
    );
    assert!(
        asks[1].0 >= PLACEHOLDER_FLOOR && asks[1].1 <= POOL_END,
        "{asks:?}"
    );
    assert!(at >= PLACEHOLDER_FLOOR && at + 64 * MIB <= POOL_END);
    // Nothing free anywhere: still None.
    card.no_target.store(true, Relaxed);
    assert_eq!(
        a.place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1),
        None
    );
}

#[test]
fn class_c_asked_only_inside_the_window_when_the_title_allows_nothing_below() {
    // `lowest` already at the window: one ask, inside it, never above the
    // window's end or the title's own highest.
    let (a, card) = attached();
    let (lo, hi) = (PLACEHOLDER_FLOOR as usize, (1usize << 36) - 1);
    let at = a.place_class_c((64 * MIB) as usize, lo, hi).unwrap() as u64;
    let asks: Vec<_> = card
        .ops()
        .into_iter()
        .filter_map(|o| match o {
            Op::Target {
                lowest, highest, ..
            } => Some((lowest, highest)),
            _ => None,
        })
        .collect();
    assert_eq!(asks, vec![(PLACEHOLDER_FLOOR, 1 << 36)]);
    assert!(at >= PLACEHOLDER_FLOOR);
}

#[test]
fn the_global_counters_start_at_zero() {
    // The process-global instance (nothing in the CPU set feeds it).
    assert_eq!(super::counters(), Counters::default());
}

// ---- WP-M15: placeholders below 4 GiB (rung 0, run 1113) ----
//
// The title's 32-bit graphics heap (XMem flags 7, `address_range` gives it
// `[0, 4 GiB)`) is one 185 MiB host placeholder reserved with kind 0x42000
// (`MEM_RESERVE | MEM_RESERVE_PLACEHOLDER`, no 64 KiB-page bits) and protect
// 0x1; run 1113 had its 0x8404 ring split at 0x5bb30000, so (the ring sits
// 11 MiB into it, run 905's layout) the heap at 0x5b030000.
// Run 1113 logged it Homeless: the glue did not call it a placeholder (no
// `PAGES_64K`) and the pool started at 2^34. Design:
// victory-notes/vk/mem-M15-low-placeholders.md (option b: the pool window
// is `[0, 2^37)`, `POOL_BASE` 0, and a host placeholder is class B whatever
// its page bits).

/// The title's kind and protect for that reservation.
const HEAP32_KIND: u32 = 0x4_2000;
const HEAP32_PROTECT: u32 = 0x1;
/// Run 1113's reservation and the ring's split in it.
const HEAP32: u64 = 0x5b03_0000;
const HEAP32_LEN: u64 = 185 * MIB;
const HEAP32_RING: u64 = 0x5bb3_0000;

/// A pool offset (a function, so an address below `POOL_BASE` fails at run
/// time, not as a compile-time overflow).
fn pool_offset(va: u64) -> u64 {
    va - POOL_BASE
}

#[test]
fn wp_m15_the_32bit_graphics_heap_is_a_class_b_home_through_resolve() {
    let (a, card) = attached();
    a.on_reserved(
        HEAP32 as usize,
        HEAP32_LEN as usize,
        HEAP32_PROTECT,
        HEAP32_KIND,
    );
    // The addresses run 1113 logged as homeless: the ring's base, and card
    // addresses (descriptors, root views) inside the heap.
    let (r, h) = card
        .lookup(HEAP32_RING)
        .expect("the ring's base has no home (run 1113: Homeless(0x5bb30000))");
    assert_eq!(r, Range::new(HEAP32, HEAP32_LEN));
    assert_eq!(h, section_home(HEAP32));
    for addr in [HEAP32_RING, 0x5bb6_ff80, 0x5bb8_ff80, 0x5bc0_ff80] {
        let got = card
            .resolve(addr, 0x80)
            .unwrap_or_else(|m| panic!("{addr:#x}: {m:?}"));
        assert_eq!(got.arena, SPARSE_ARENA);
        assert_eq!(got.offset, pool_offset(addr));
        assert_eq!(got.address, SPARSE_ADDR + pool_offset(addr));
    }
    let c = a.counters();
    assert_eq!((c.window_full, c.placeholder_bytes), (0, HEAP32_LEN));
    assert!(card.ops().is_empty(), "class B: no card calls");
}

#[test]
fn wp_m15_a_64k_placeholder_below_4gib_is_homed_not_window_full() {
    // A fixed-base or 32-bit placeholder with the 64 KiB-page bits, anywhere
    // under 4 GiB: homed like one in the pool, nothing counted as full.
    let (a, card) = attached();
    let at = 0x2000_0000u64;
    reserve_placeholder(&a, at, 64 * MIB);
    assert_eq!(card.lookup(at).expect("no home").1, section_home(at));
    let c = a.counters();
    assert_eq!((c.window_full, c.placeholder_bytes), (0, 64 * MIB));
}

#[test]
fn wp_m15_a_host_placeholder_without_64k_bits_is_class_b_wherever_it_is() {
    // Kind 0x42000 above 4 GiB and inside the old pool window too: the
    // classification is `MEM_RESERVE_PLACEHOLDER`, not the page bits.
    let (a, card) = attached();
    a.on_reserved(P as usize, (64 * MIB) as usize, HEAP32_PROTECT, HEAP32_KIND);
    assert_eq!(card.lookup(P).expect("no home").1, section_home(P));
    assert_eq!(a.counters().placeholder_bytes, 64 * MIB);
}

#[test]
fn wp_m15_class_a_below_4gib_stays_class_a() {
    // Guard for the fix: committed private memory under 4 GiB is still the
    // title's own (class A, imported lazily), never a pool page.
    let (a, card) = attached();
    let at = 0x1000_0000u64;
    reserve_committed(&a, at, 4 * MIB);
    let h = card.lookup(at).expect("class A home").1;
    assert_eq!(h.class, Class::InPlace);
    assert_ne!(h.arena, SPARSE_ARENA);
    assert_eq!(a.counters().placeholder_bytes, 0);
}

#[test]
fn wp_m15_the_engine_maps_backs_binds_and_claims_a_page_below_4gib() {
    // Map, push and claim on a page of the heap (the engine half of rung 0's
    // finding): the page table must cover the low addresses, or the page is
    // "outside the window" and the card reads nothing there.
    use victory_mem::{Backing, Owner, PhysPage, SectionId};
    let (a, card) = attached();
    a.on_reserved(
        HEAP32 as usize,
        HEAP32_LEN as usize,
        HEAP32_PROTECT,
        HEAP32_KIND,
    );
    let e = &card.engine;
    assert!(
        e.pages.window().contains(HEAP32_RING),
        "page table window {:?} does not cover {HEAP32_RING:#x}",
        e.pages.window()
    );
    let page = PhysPage {
        section: SectionId(7),
        page: 3,
    };
    let va = HEAP32_RING;
    assert_eq!(e.map(va, page), None);
    assert_eq!(e.pages.phys_at(va), Some(page), "mapped");
    // The card names it: the page is to be backed, and bound at its address.
    let named = Range::new(va, 0x40);
    let plan = e.begin_submission(1, &[named]);
    assert_eq!(plan.back, vec![page], "named: to be backed");
    assert_eq!(plan.unmapped_named, 0);
    let backing = Backing { block: 0, page: 5 };
    e.backed(page, backing);
    let binds = e.take_binds();
    assert!(
        binds.iter().any(|b| b.va == va && b.to == Some(backing)),
        "a bind at {va:#x}: {binds:?}"
    );
    // A CPU write after the first release is pushed (the page is backed)...
    e.record(Range::new(va + 0x100, 0x20), victory_mem::Producer::Hle);
    let plan = e.begin_submission(2, &[named]);
    assert!(
        plan.push.runs.iter().any(|r| r.page == page),
        "pushed: {:?}",
        plan.push
    );
    // ...and the card's write is claimed.
    e.end_submission(&[named], EPOCH);
    assert_eq!(e.owners.owner(page), Owner::Gpu(EPOCH));
}

// ---- WP-M15: one home per address, in the widened window ----
//
// The pool window now covers the low 16 GiB, where class A homes and class C
// bar arenas (placed below 2^34 first) also live. A new reservation can only
// land in address space the title freed (unseen), so what it overlaps is
// removed whole (WP-M10's reuse rule); these pin that for class B against
// A and C, both ways round.

/// The class of the home at `addr`, if any.
fn class_at(card: &FakeCard, addr: u64) -> Option<Class> {
    card.lookup(addr).map(|(_, h)| h.class)
}

/// A placeholder like the title's 32-bit heap (kind 0x42000) or one with the
/// 64 KiB bits: both are class B.
fn reserve_heap32(a: &Arenas, at: u64, len: u64) {
    a.on_reserved(at as usize, len as usize, HEAP32_PROTECT, HEAP32_KIND);
}

#[test]
fn a_class_b_home_never_stays_under_a_class_a_or_c_reservation_over_it() {
    let low = 4 * GIB;
    for how in ["a64k", "heap32"] {
        let place = |a: &Arenas, at: u64, len: u64| match how {
            "a64k" => reserve_placeholder(a, at, len),
            _ => reserve_heap32(a, at, len),
        };
        // Class A over the middle of a placeholder.
        let (a, card) = attached();
        place(&a, low, 256 * MIB);
        assert_eq!(class_at(&card, low), Some(Class::Section));
        reserve_committed(&a, low + 64 * MIB, 16 * MIB);
        assert_eq!(
            class_at(&card, low + 64 * MIB),
            Some(Class::InPlace),
            "{how}"
        );
        for gone in [low, low + 32 * MIB, low + 200 * MIB] {
            assert_eq!(class_at(&card, gone), None, "{how}: {gone:#x}");
        }
        let got = card.resolve(low + 64 * MIB + 0x100, 16).unwrap();
        assert_ne!(got.arena, SPARSE_ARENA, "{how}");
        assert_eq!(a.counters().placeholder_bytes, 0, "{how}");
        assert_eq!(card.engine.ranges().len(), 1, "{how}");

        // Class C over the start of a placeholder.
        let (a, card) = attached();
        place(&a, low, 256 * MIB);
        let at = a
            .place_class_c((64 * MIB) as usize, low as usize, (1usize << 37) - 1)
            .unwrap() as u64;
        assert_eq!(at, low, "the fake places at the lowest address asked");
        assert_eq!(class_at(&card, low), Some(Class::CardArena), "{how}");
        assert_eq!(class_at(&card, low + 128 * MIB), None, "{how}: the rest");
        let id = card.lookup(low).unwrap().1.arena;
        assert_ne!(id, SPARSE_ARENA);
        let got = card.resolve(low + 0x2000, 16).unwrap();
        assert_eq!((got.arena, got.offset), (id, 0x2000), "{how}");
        assert_eq!(a.counters().placeholder_bytes, 0, "{how}");
        // The pool arena was never touched by the removal.
        assert_eq!(card.count(|o| matches!(o, Op::RemoveArena(_))), 0);
        assert!(matches!(
            card.snap().resolve(low + 128 * MIB, 4),
            Err(Miss::Homeless(_))
        ));

        // The other way round: class A (imported), then a placeholder over
        // its tail.
        let (a, card) = attached();
        reserve_committed(&a, low, 64 * MIB);
        let id = card.resolve(low, 4).unwrap().arena;
        assert_eq!(card.registered_ids(), vec![id]);
        place(&a, low + 32 * MIB, 128 * MIB);
        assert_eq!(
            class_at(&card, low + 32 * MIB),
            Some(Class::Section),
            "{how}"
        );
        assert_eq!(class_at(&card, low), None, "{how}: the A home went whole");
        assert_eq!(card.count(|o| *o == Op::RemoveArena(id)), 1, "{how}");
        assert!(card.registered_ids().is_empty(), "{how}");
        let got = card.resolve(low + 40 * MIB, 16).unwrap();
        assert_eq!(got.arena, SPARSE_ARENA, "{how}");
        assert_eq!(got.offset, pool_offset(low + 40 * MIB), "{how}");

        // Class C, then a placeholder over its tail.
        let (a, card) = attached();
        let at = a
            .place_class_c((64 * MIB) as usize, low as usize, (1usize << 37) - 1)
            .unwrap() as u64;
        let id = card.lookup(at).unwrap().1.arena;
        a.on_reserved(at as usize, (64 * MIB) as usize, C_PROTECT, C_KIND); // confirmed
        place(&a, at + 32 * MIB, 128 * MIB);
        assert_eq!(
            class_at(&card, at + 32 * MIB),
            Some(Class::Section),
            "{how}"
        );
        assert_eq!(class_at(&card, at), None, "{how}: the C home went whole");
        assert_eq!(card.count(|o| *o == Op::RemoveArena(id)), 1, "{how}");
        assert_eq!(card.retired().len(), 1, "{how}");
        assert!(card.registered_ids().is_empty(), "{how}");
    }
}

#[test]
fn class_c_over_class_b_homes_leaves_no_page_table_entries_and_no_reachable_bound_pages() {
    // The title unmaps a placeholder's views before it can free the range
    // (a host placeholder with views can't be released; xmem's unmap calls
    // `Engine::unmap`), so by the time a class C arena is placed over it the
    // engine has no entry there. What `unmap` leaves is the *binding*: the
    // backed page stays bound in the pool buffer at offset `va` (a ghost,
    // reclaimed when its backing goes). That is harmless: pool offsets are
    // reached only through a home of `SPARSE_ARENA` with `offset = va`,
    // and the class C home's arena is the bar arena, so nothing the card is
    // handed can name those pool bytes; the glue queues no bind of its own.
    use victory_mem::{Backing, PhysPage, SectionId};
    let (a, card) = attached();
    let e = &card.engine;
    let low = 4 * GIB;
    reserve_heap32(&a, low, 256 * MIB);
    let pages = [
        (
            low + 0x10000,
            PhysPage {
                section: SectionId(5),
                page: 0,
            },
        ),
        (
            low + 0x20000,
            PhysPage {
                section: SectionId(5),
                page: 1,
            },
        ),
    ];
    for &(va, p) in &pages {
        assert_eq!(e.map(va, p), None);
        assert_eq!(e.pages.phys_at(va), Some(p));
    }
    // Both pages named, backed and bound.
    let named: Vec<Range> = pages.iter().map(|&(va, _)| Range::new(va, 0x40)).collect();
    let plan = e.begin_submission(1, &named);
    assert_eq!(plan.back.len(), 2);
    for (i, p) in plan.back.iter().enumerate() {
        e.backed(
            *p,
            Backing {
                block: 0,
                page: i as u32,
            },
        );
    }
    assert_eq!(e.take_binds().len(), 2);
    // The title unmaps (seen by xmem), frees, and class C is placed there.
    for &(va, p) in &pages {
        assert_eq!(e.unmap(va), Some(p));
    }
    let at = a
        .place_class_c((64 * MIB) as usize, low as usize, (1usize << 37) - 1)
        .unwrap() as u64;
    assert_eq!(at, low);
    for &(va, _) in &pages {
        assert_eq!(e.pages.phys_at(va), None, "no entry under the new home");
        let r = card.resolve(va, 16).unwrap();
        assert_ne!(r.arena, SPARSE_ARENA, "not through the pool");
    }
    // The removal queued no bind (nothing to flush for a home that went).
    assert!(e.take_binds().is_empty());
    assert_eq!(a.counters().placeholder_bytes, 0);
}

// ---- the real card ----

#[test]
fn gpu_vk_arenas_import_and_bar_placement_on_the_real_backend() {
    // The real `HostImport` and `BarArena` paths the fake can't cover: class
    // A over real host memory through `Backend::resolve`, and class C placed
    // by `platform::target` + `BarArena::place` (needs ReBAR; without it
    // `place_class_c` is None and only class A is checked).
    crate::gate::card("vk_arenas");
    let dir = tempfile::tempdir().unwrap();
    let cfg = victory_vk::backend::Config {
        vvl: false,
        heap_slots: victory_vk::desc::TITLE_SLOTS,
        sampler_slots: 4096,
        compile_threads: 1,
        cache_dir: dir.path().to_path_buf(),
        staging_slab: 64 << 20,
        staging_slabs: 2,
        fence_slots: 64,
        device_extra: Default::default(),
        hdr: None,
    };
    let backend: &'static victory_vk::backend::Backend =
        Box::leak(Box::new(victory_vk::backend::Backend::new(&cfg).unwrap()));
    let arenas = Arc::new(Arenas::new());
    arenas.attach(Arc::new(BackendCard::new(backend)));

    // Class A: the title's memory, imported when the card names it.
    let mem = victory_vk::platform::host_alloc((8 * MIB) as usize, true).unwrap();
    let at = mem.ptr as usize;
    arenas.on_reserved(at, mem.len, A_PROTECT, A_COMMIT);
    arenas.on_committed(at, mem.len);
    assert_eq!(arenas.counters().host_imports, 0);
    let mut snap = backend.addr();
    let got = backend
        .resolve(&mut snap, at as u64 + 0x1000, Some(64))
        .unwrap();
    assert_eq!(got.room, mem.len as u64 - 0x1000);
    assert_ne!(got.address, 0);
    let c = arenas.counters();
    assert_eq!((c.host_imports, c.host_import_bytes), (1, mem.len as u64));
    assert_eq!(backend.resolver.stats().missed(), 0);

    // Class C: a BarArena at the address `platform::target` found.
    if let Some(bar) =
        arenas.place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1)
    {
        assert_eq!(bar % (64 << 10), 0);
        let mut snap = backend.addr();
        let got = backend.resolve(&mut snap, bar as u64, Some(4096)).unwrap();
        assert_eq!(got.room, 64 * MIB);
        assert_eq!(arenas.counters().bar_arenas, 1);
        // The title's own notices confirm it; the arena stays.
        arenas.on_reserved(bar, (64 * MIB) as usize, C_PROTECT, C_KIND);
        arenas.on_committed(bar, (64 * MIB) as usize);
        let mut snap = backend.addr();
        assert!(backend.resolve(&mut snap, bar as u64, Some(4096)).is_ok());
    }
    victory_vk::platform::host_free(mem);
}

// ---- WP-M18: title memory above 2^40 (phase 1) ----
//
// Spec: victory-notes/vk/mem-M18-high-band.md. Run 1117: buffers the title
// handed to the card lay in the Rust heap (band 0x201), where nothing homes
// them. Under vk the paths that allocate such memory take it from
// `vk_heap`'s region below 2^40 instead, in slabs the glue homes as class A.
// The tests run the real glue, engine and `Resolver` over [`FakeCard`], with
// a fake address space and a fake "after the card" queue; the heap never
// dereferences what it hands out.
//
// (Phase 1 ran them against a stub, `#[ignore]`d and failing; the body is in.)

use crate::vk_heap::{self, Heap, Later, Path, Purpose, Route, SourceClass, Space};

#[derive(Clone, Debug, PartialEq, Eq)]
enum SpaceOp {
    Reserve {
        len: u64,
        lowest: u64,
        highest: u64,
        watch: bool,
    },
    Commit {
        at: u64,
        len: u64,
    },
    Decommit {
        at: u64,
        len: u64,
    },
}

/// An address space that hands out synthetic addresses, 64 KiB aligned,
/// inside the window it is asked for.
struct FakeSpace {
    next: Mutex<u64>,
    ops: Mutex<Vec<SpaceOp>>,
    refuse: AtomicBool,
    commit_fails: AtomicBool,
    /// Pages the "CPU wrote": `take_dirty` hands out what lies in its range.
    dirty: Mutex<Vec<(u64, u64)>>,
    /// WP-M20a: every range `take_dirty` was asked about, and the
    /// reservations `(base, len)` that are not write-watched (a range inside
    /// one is refused).
    asked: Mutex<Vec<(u64, u64)>>,
    unwatched: Mutex<Vec<(u64, u64)>>,
    /// Reservations the probe calls watched but whose reads the OS then
    /// refuses (freed and reused, say).
    refuse_reads: Mutex<Vec<(u64, u64)>>,
    /// WP-M20d: while set, `take_dirty` waits (after setting `inside`): a
    /// sweep that is reading, for a test to run a pass beside.
    hold: AtomicBool,
    inside: AtomicBool,
}

impl FakeSpace {
    fn new() -> Arc<FakeSpace> {
        Arc::new(FakeSpace {
            next: Mutex::new(0),
            ops: Mutex::new(Vec::new()),
            refuse: AtomicBool::new(false),
            commit_fails: AtomicBool::new(false),
            dirty: Mutex::new(Vec::new()),
            asked: Mutex::new(Vec::new()),
            unwatched: Mutex::new(Vec::new()),
            refuse_reads: Mutex::new(Vec::new()),
            hold: AtomicBool::new(false),
            inside: AtomicBool::new(false),
        })
    }

    /// The ranges `take_dirty` was asked about since the last call.
    fn take_asked(&self) -> Vec<(u64, u64)> {
        std::mem::take(&mut *self.asked.lock().unwrap())
    }

    /// `(len, lowest, highest, watch)` of each reserve.
    fn reserves(&self) -> Vec<(u64, u64, u64, bool)> {
        self.ops
            .lock()
            .unwrap()
            .iter()
            .filter_map(|o| match o {
                SpaceOp::Reserve {
                    len,
                    lowest,
                    highest,
                    watch,
                } => Some((*len, *lowest, *highest, *watch)),
                _ => None,
            })
            .collect()
    }

    fn decommits(&self) -> Vec<(u64, u64)> {
        self.ops
            .lock()
            .unwrap()
            .iter()
            .filter_map(|o| match o {
                SpaceOp::Decommit { at, len } => Some((*at, *len)),
                _ => None,
            })
            .collect()
    }
}

impl Space for FakeSpace {
    fn is_watched(&self, at: u64) -> bool {
        !self
            .unwatched
            .lock()
            .unwrap()
            .iter()
            .any(|&(b, l)| at >= b && at < b + l)
    }
    fn take_dirty(&self, at: u64, len: u64, out: &mut Vec<(u64, u64)>) -> bool {
        self.asked.lock().unwrap().push((at, len));
        if self.hold.load(Relaxed) {
            self.inside.store(true, Relaxed);
            while self.hold.load(Relaxed) {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        let inside = |v: &Mutex<Vec<(u64, u64)>>| {
            v.lock()
                .unwrap()
                .iter()
                .any(|&(b, l)| at >= b && at < b + l)
        };
        if inside(&self.unwatched) || inside(&self.refuse_reads) {
            return false;
        }
        let mut d = self.dirty.lock().unwrap();
        let (mine, rest): (Vec<_>, Vec<_>) = d
            .drain(..)
            .partition(|&(s, l)| s >= at && s + l <= at + len);
        *d = rest;
        out.extend(mine);
        true
    }
    fn reserve(&self, len: u64, lowest: u64, highest: u64, watch: bool) -> Option<u64> {
        self.ops.lock().unwrap().push(SpaceOp::Reserve {
            len,
            lowest,
            highest,
            watch,
        });
        if self.refuse.load(Relaxed) {
            return None;
        }
        let mut next = self.next.lock().unwrap();
        let base = (*next).max(lowest).next_multiple_of(64 << 10);
        if base.checked_add(len)? > highest {
            return None;
        }
        *next = base + len;
        Some(base)
    }
    fn commit(&self, at: u64, len: u64) -> bool {
        self.ops.lock().unwrap().push(SpaceOp::Commit { at, len });
        !self.commit_fails.load(Relaxed)
    }
    fn decommit(&self, at: u64, len: u64) {
        self.ops.lock().unwrap().push(SpaceOp::Decommit { at, len });
    }
}

/// "After the card is past what was submitted": held until [`FakeLater::run`].
#[derive(Default)]
struct FakeLater {
    queue: Mutex<Vec<Box<dyn FnOnce() + Send>>>,
}

impl FakeLater {
    fn pending(&self) -> usize {
        self.queue.lock().unwrap().len()
    }

    /// The card passes everything: runs what was queued; how many.
    fn run(&self) -> usize {
        let q = std::mem::take(&mut *self.queue.lock().unwrap());
        let n = q.len();
        for f in q {
            f();
        }
        n
    }
}

impl Later for FakeLater {
    fn after_latest(&self, f: Box<dyn FnOnce() + Send>) {
        self.queue.lock().unwrap().push(f);
    }
}

/// A heap over the attached glue and fakes.
fn heap() -> (
    Heap,
    Arc<Arenas>,
    Arc<FakeCard>,
    Arc<FakeSpace>,
    Arc<FakeLater>,
) {
    let (arenas, card) = attached();
    let space = FakeSpace::new();
    let later = Arc::new(FakeLater::default());
    let heap = Heap::new(arenas.clone(), space.clone(), later.clone());
    (heap, arenas, card, space, later)
}

const BUF: u64 = 0x2_0000;
const ALIGN: u64 = 0x1_0000;

/// The finding, pinned: memory the glue was never told about (a Rust-heap
/// address in band 0x201, as in run 1117) resolves to nothing, and the
/// resolver counts it. Passes now and after: a block homed by the heap is
/// the other half.
#[test]
fn high_band_today_a_rust_heap_address_is_homeless() {
    let (_arenas, card) = attached();
    for at in [0x2010fd50000u64, 0x20108180000] {
        assert_eq!(card.resolve(at, 0x2_0000), Err(Miss::Homeless(at)));
    }
    assert_eq!(card.resolver.stats().homeless, 2);
    assert_eq!(card.count(|_| true), 0, "nothing was imported or placed");
}

#[test]
fn high_band_an_allocation_lands_in_the_window_below_2_40() {
    let (heap, _arenas, _card, space, _later) = heap();
    let b = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    assert!(b.at >= vk_heap::REGION_LOWEST && b.at + BUF <= vk_heap::REGION_HIGHEST);
    assert_eq!(b.at % ALIGN, 0);
    assert_eq!(b.len, BUF);
    heap.alloc(0x1000, 16, Purpose::Other).expect("room");
    heap.alloc(0x1000, 16, Purpose::Other).expect("room");
    let (lo, hi, r) = (
        vk_heap::REGION_LOWEST,
        vk_heap::REGION_HIGHEST,
        vk_heap::RESERVE,
    );
    assert_eq!(
        space.reserves(),
        vec![(r, lo, hi, false), (r, lo, hi, true)],
        "one region per purpose, once, in the window; only `Other` is write-watched"
    );
    assert!(heap.owns(b.at));
}

#[test]
fn high_band_the_glue_homes_an_allocation_as_class_a_and_it_resolves() {
    let (heap, arenas, card, _space, _later) = heap();
    let b = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    let (r, home) = card.lookup(b.at).expect("the block is homed");
    assert_eq!(home.class, Class::InPlace);
    assert!(r.start <= b.at && b.at + BUF <= r.end);
    assert_eq!(r.end - r.start, vk_heap::SLAB, "one home per slab");
    assert_eq!(
        card.imports().len(),
        0,
        "nothing is imported before it is named"
    );
    let got = card.resolve(b.at + 0x10, 0x100).expect("through the hook");
    assert!(got.room >= BUF - 0x10);
    let imports = card.imports();
    assert_eq!(
        imports
            .iter()
            .map(|&(_, at, len)| (at, len))
            .collect::<Vec<_>>(),
        vec![(r.start, vk_heap::SLAB)],
        "one import over the whole slab"
    );
    assert!(
        matches!(card.resolve(r.end - 0x10, 0x100), Err(Miss::Straddles(_))),
        "a range past the slab is refused"
    );
    let c = arenas.counters();
    assert_eq!((c.host_imports, c.host_import_bytes), (1, vk_heap::SLAB));
    assert_eq!(
        card.resolver.stats().missed(),
        1,
        "only the one past the slab"
    );
}

#[test]
fn high_band_one_slab_is_imported_once_for_many_allocations() {
    let (heap, arenas, card, _space, _later) = heap();
    let blocks: Vec<_> = (0..100)
        .map(|_| heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room"))
        .collect();
    for b in &blocks {
        card.resolve(b.at, BUF).expect("resolves");
    }
    assert_eq!(card.imports().len(), 1, "100 buffers, one slab, one import");
    let c = arenas.counters();
    assert_eq!((c.host_imports, c.host_import_bytes), (1, vk_heap::SLAB));
    assert_eq!(heap.counters().slabs, 1);
}

#[test]
fn high_band_a_slab_is_committed_whole_so_it_never_regrows() {
    let (heap, arenas, card, space, _later) = heap();
    let first = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    let slab = card.lookup(first.at).expect("homed").0;
    let rec = arenas.reservation(slab.start as usize).expect("recorded");
    assert_eq!(rec.committed, vec![Range::new(slab.start, vk_heap::SLAB)]);
    assert!(
        space.ops.lock().unwrap().contains(&SpaceOp::Commit {
            at: slab.start,
            len: vk_heap::SLAB
        }),
        "the OS commit is the whole slab"
    );
    card.resolve(first.at, BUF).expect("resolves");
    for _ in 0..50 {
        let b = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
        card.resolve(b.at, BUF).expect("resolves");
    }
    assert_eq!(card.imports().len(), 1);
    assert_eq!(
        card.count(|o| matches!(o, Op::RemoveArena(_))),
        0,
        "no growth, no unbind"
    );
}

#[test]
fn high_band_buffer_and_other_allocations_do_not_share_slabs() {
    let (heap, arenas, card, _space, _later) = heap();
    let buf = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    let other = heap.alloc(BUF, ALIGN, Purpose::Other).expect("room");
    let (rb, ro) = (
        card.lookup(buf.at).unwrap().0,
        card.lookup(other.at).unwrap().0,
    );
    assert!(rb.end <= ro.start || ro.end <= rb.start, "two slabs");
    card.resolve(buf.at, BUF).expect("resolves");
    assert_eq!(
        card.imports()
            .iter()
            .map(|&(_, at, _)| at)
            .collect::<Vec<_>>(),
        vec![rb.start],
        "naming a buffer imports its slab only"
    );
    assert_eq!(arenas.counters().host_import_bytes, vk_heap::SLAB);
    assert_eq!(
        card.registered_ids().len(),
        1,
        "the other slab has no object"
    );
}

#[test]
fn high_band_a_freed_block_is_not_reused_until_the_card_is_past_it() {
    let (heap, _arenas, _card, _space, later) = heap();
    let a = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    assert!(heap.free(a.at));
    assert_eq!(heap.counters().pending_frees, 1);
    let b = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    assert_ne!(b.at, a.at, "the card may still read the freed block");
    assert!(later.run() >= 1, "the free waited for the card");
    assert_eq!(heap.counters().pending_frees, 0);
    let c = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    assert_eq!(c.at, a.at, "a freed block is used before the slab grows");
}

#[test]
fn high_band_a_freed_block_leaves_the_slab_home_in_place() {
    let (heap, _arenas, card, _space, later) = heap();
    let a = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    card.resolve(a.at, BUF).expect("resolves");
    assert!(heap.free(a.at));
    later.run();
    assert_eq!(
        card.count(|o| matches!(o, Op::RemoveArena(_) | Op::Retire { .. })),
        0,
        "a slab block's free touches nothing of the card's"
    );
    assert!(card.resolve(a.at, 0x100).is_ok(), "the slab stays imported");
    assert_eq!(card.imports().len(), 1);
}

#[test]
fn high_band_a_big_block_has_its_own_home_and_it_goes_when_freed_and_reuse_is_not_stale() {
    let (heap, _arenas, card, space, later) = heap();
    let big = 16 * MIB;
    let b = heap.alloc(big, ALIGN, Purpose::Buffer).expect("room");
    assert_eq!(heap.counters().dedicated, 1);
    let (r, _) = card.lookup(b.at).expect("homed");
    assert_eq!(
        (r.start, r.end - r.start),
        (b.at, big),
        "its own reservation"
    );
    let first = card.resolve(b.at, 0x1000).expect("resolves");
    assert_eq!(
        card.imports()
            .iter()
            .map(|&(_, at, len)| (at, len))
            .collect::<Vec<_>>(),
        vec![(b.at, big)]
    );
    assert!(heap.free(b.at));
    assert!(card.lookup(b.at).is_none(), "the home goes with the free");
    let retired = card.retired();
    assert_eq!(retired.len(), 1, "its import is retired");
    assert_eq!(retired[0].1, EPOCH, "at the latest submitted epoch");
    assert!(
        space.decommits().is_empty(),
        "not before the card is past it"
    );
    assert!(later.pending() >= 1);
    later.run();
    assert_eq!(space.decommits(), vec![(b.at, big)]);
    assert_eq!(heap.counters().dedicated, 0);
    // The same address again: a new home and a new import, nothing stale.
    let c = heap.alloc(big, ALIGN, Purpose::Buffer).expect("room");
    assert_eq!(c.at, b.at, "the freed range is reused");
    let second = card.resolve(c.at, 0x1000).expect("resolves");
    assert_eq!(card.imports().len(), 2);
    assert_ne!(second.arena, first.arena, "arena ids are never reused");
    assert_ne!(second.address, first.address, "the new import, not the old");
}

#[test]
fn high_band_a_foreign_free_is_refused() {
    let (heap, _arenas, card, _space, _later) = heap();
    assert!(!heap.free(0x2010fd50000), "a Rust heap address");
    assert!(!heap.owns(0x2010fd50000));
    let a = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    assert!(heap.owns(a.at));
    assert!(heap.free(a.at));
    assert!(!heap.free(a.at), "a double free");
    assert!(!heap.free(a.at + 0x10), "inside a block is not a block");
    assert_eq!(
        heap.counters().foreign_frees,
        2,
        "inside the region, not a live block; a Rust address is not counted"
    );
    assert_eq!(heap.counters().frees, 1);
    assert_eq!(card.count(|_| true), 0, "the card was not touched");
}

#[test]
fn high_band_fresh_blocks_say_so_and_reused_ones_do_not() {
    let (heap, _arenas, _card, _space, later) = heap();
    let a = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    let b = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    assert!(
        a.fresh && b.fresh,
        "new pages are zero: no need to zero them"
    );
    assert!(heap.free(a.at));
    later.run();
    let c = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    assert_eq!(c.at, a.at);
    assert!(!c.fresh, "a reused block holds the old bytes");
    assert_eq!(heap.counters().fresh, 2);
}

#[test]
fn high_band_no_room_is_a_counted_refusal_not_a_panic() {
    let (heap, arenas, card, space, _later) = heap();
    space.refuse.store(true, Relaxed);
    assert!(heap.alloc(BUF, ALIGN, Purpose::Buffer).is_none());
    assert_eq!(heap.counters().refused, 1);
    space.refuse.store(false, Relaxed);
    space.commit_fails.store(true, Relaxed);
    assert!(heap.alloc(BUF, ALIGN, Purpose::Buffer).is_none());
    let c = heap.counters();
    assert_eq!((c.refused, c.allocs, c.slabs, c.live_bytes), (2, 0, 0, 0));
    assert_eq!(card.count(|_| true), 0);
    assert_eq!(
        arenas.counters(),
        Counters::default(),
        "no slab was reported"
    );
}

#[test]
fn high_band_the_counters_follow_alloc_and_free() {
    let (heap, _arenas, _card, _space, later) = heap();
    let big = 16 * MIB;
    let a = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    let _b = heap.alloc(BUF, ALIGN, Purpose::Other).expect("room");
    let c = heap.alloc(big, ALIGN, Purpose::Buffer).expect("room");
    let k = heap.counters();
    assert_eq!((k.allocs, k.frees, k.refused, k.fresh), (3, 0, 0, 3));
    assert_eq!(k.live_bytes, 2 * BUF + big);
    assert_eq!((k.slabs, k.slab_bytes), (2, 2 * vk_heap::SLAB));
    assert_eq!((k.dedicated, k.dedicated_bytes), (1, big));
    assert_eq!(k.pending_frees, 0);
    assert!(heap.free(a.at));
    assert!(heap.free(c.at));
    let k = heap.counters();
    assert_eq!((k.frees, k.pending_frees), (2, 2));
    assert_eq!(k.live_bytes, BUF, "a freed block is no longer live");
    later.run();
    let k = heap.counters();
    assert_eq!(k.pending_frees, 0);
    assert_eq!((k.dedicated, k.dedicated_bytes), (0, 0));
    assert_eq!(
        (k.slabs, k.slab_bytes),
        (2, 2 * vk_heap::SLAB),
        "slabs stay"
    );
}

#[test]
fn high_band_only_what_the_card_can_name_is_routed_to_the_region() {
    assert_eq!(
        vk_heap::route(xmem(attrs(1), None), true),
        Route::Region(Purpose::Other),
        "graphics memory"
    );
    assert_eq!(
        vk_heap::route(Path::CreateHeap, true),
        Route::Region(Purpose::Buffer)
    );
    assert_eq!(
        vk_heap::route(Path::AllocateUpload, true),
        Route::Region(Purpose::Buffer)
    );
    assert_eq!(vk_heap::route(Path::DescriptorHeap, true), Route::Rust);
    assert_eq!(
        vk_heap::route(Path::XMemAlloc32Bit, true),
        Route::Rust,
        "already an XMemVirtualAlloc, already homed"
    );
    for p in [
        xmem(attrs(1), None),
        xmem(attrs(0), Some(Purpose::Buffer)),
        Path::CreateHeap,
        Path::AllocateUpload,
    ] {
        assert_eq!(vk_heap::route(p, false), Route::Rust, "not vk: as before");
    }
}

/// XMem allocation attributes of the title's D3D allocator with this memory
/// type (xmem.h: object type 0-13, page size 14-15, allocator id 16-23,
/// alignment 24-28, memory type 29-32, 32-bit mapping 33).
fn attrs(memory_type: u64) -> u64 {
    128 << 16 | 1 << 14 | 16 << 24 | memory_type << 29
}

fn xmem(attributes: u64, purpose: Option<Purpose>) -> Path {
    Path::XMemAllocDefault {
        attributes,
        purpose,
    }
}

/// `XMemAllocDefault` is most of the title's CPU heap: it takes the region
/// only for a caller that says what it is for, or a graphics memory type
/// (xmem.h `XALLOC_MEMTYPE_*`: 0 is the cacheable CPU heap, 1-6 and 0xA-0xC
/// graphics, 7-9 physical).
#[test]
fn high_band_the_title_cpu_heap_stays_in_the_rust_heap() {
    // A cacheable CPU allocation, and the physical types: the Rust heap.
    for t in [0u64, 7, 8, 9, 0xd, 0xf] {
        assert_eq!(
            vk_heap::route(xmem(attrs(t), None), true),
            Route::Rust,
            "type {t:#x}"
        );
    }
    // Every graphics type: the region, as `Other` (watched) with no purpose.
    for t in [1u64, 2, 3, 4, 5, 6, 0xa, 0xb, 0xc] {
        assert_eq!(
            vk_heap::route(xmem(attrs(t), None), true),
            Route::Region(Purpose::Other),
            "type {t:#x}"
        );
    }
    // A caller that set a purpose (for_resource around the title's hook): its
    // region, whatever the type.
    for t in [0u64, 1, 7] {
        assert_eq!(
            vk_heap::route(xmem(attrs(t), Some(Purpose::Buffer)), true),
            Route::Region(Purpose::Buffer)
        );
        assert_eq!(
            vk_heap::route(xmem(attrs(t), Some(Purpose::Other)), true),
            Route::Region(Purpose::Other)
        );
    }
    // The 32-bit mapping is an XMemVirtualAlloc, already homed.
    assert_eq!(
        vk_heap::route(xmem(attrs(1) | 1 << 33, Some(Purpose::Buffer)), true),
        Route::Rust
    );
    assert_eq!(vk_heap::memory_type(attrs(0xa)), 0xa);
    assert_eq!(vk_heap::memory_type(attrs(0xf) | 1 << 33), 0xf);
}

#[test]
fn high_band_harvest_times_are_counted() {
    let t = vk_heap::HarvestTimes::new();
    assert_eq!(t.snapshot(), (0, 0, 0));
    t.record(5);
    t.record(40);
    t.record(7);
    assert_eq!(t.snapshot(), (3, 52, 40), "calls, total µs, longest µs");
}

/// WP-M18b: which region an address is in, lock-free; a texture over the
/// unwatched `Buffer` region is counted, one over `Other`, class B, a class A
/// reservation elsewhere or the Rust heap is not.
#[test]
fn high_band_a_texture_over_buffer_region_memory_is_counted_and_others_are_not() {
    let (heap, _arenas, _card, _space, _later) = heap();
    let counted = vk_heap::UnwatchedTextures::new();
    // Before any region exists nothing is ours, so nothing is counted.
    assert_eq!(heap.purpose_of(A), None);
    assert!(!counted.note(&heap, A + 0x1000, 0x4000, 28));
    let buf = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    let other = heap.alloc(BUF, ALIGN, Purpose::Other).expect("room");
    assert_eq!(heap.purpose_of(buf.at), Some(Purpose::Buffer));
    assert_eq!(heap.purpose_of(other.at), Some(Purpose::Other));
    for at in [A, P, 0x2010fd50000] {
        assert_eq!(heap.purpose_of(at), None, "{at:#x}");
    }
    assert!(counted.note(&heap, buf.at + 0x1000, 0x4000, 28));
    assert!(counted.note(&heap, buf.at, 0x2_0000, 71));
    assert!(!counted.note(&heap, other.at, 0x4000, 28), "watched");
    assert!(!counted.note(&heap, P, 0x4000, 28), "class B");
    assert!(!counted.note(&heap, A, 0x4000, 28), "a class A reservation");
    assert!(!counted.note(&heap, 0x2010fd50000, 0x4000, 28), "Rust heap");
    assert_eq!(counted.snapshot(), (2, 0x4000 + 0x2_0000));
}

#[test]
fn high_band_threads_allocating_and_freeing_agree_with_the_counters() {
    let (heap, _arenas, _card, _space, later) = heap();
    let heap = Arc::new(heap);
    let held: Vec<Vec<vk_heap::Block>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..4u64)
            .map(|t| {
                let h = &heap;
                s.spawn(move || {
                    (0..60u64)
                        .map(|i| {
                            let purpose = if i % 2 == 0 {
                                Purpose::Buffer
                            } else {
                                Purpose::Other
                            };
                            h.alloc(ALIGN * (1 + (i + t) % 4), ALIGN, purpose)
                                .expect("room")
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        hs.into_iter().map(|j| j.join().unwrap()).collect()
    });
    let mut all: Vec<_> = held.iter().flatten().copied().collect();
    all.sort_by_key(|b| b.at);
    for w in all.windows(2) {
        assert!(
            w[0].at + w[0].len <= w[1].at,
            "{:?} overlaps {:?}",
            w[0],
            w[1]
        );
    }
    std::thread::scope(|s| {
        for part in &held {
            let h = &heap;
            s.spawn(move || {
                for b in part {
                    assert!(h.free(b.at));
                }
            });
        }
    });
    later.run();
    let k = heap.counters();
    assert_eq!((k.allocs, k.frees), (240, 240));
    assert_eq!((k.live_bytes, k.pending_frees, k.foreign_frees), (0, 0, 0));
}

// ---- the CPU's writes (the engine's texture index) ----

/// Under vk nothing else tells the engine the CPU wrote class A memory: the
/// write watch over the `Other` region does, once per `ExecuteCommandLists`.
#[test]
fn high_band_the_cpus_writes_to_texture_memory_mark_the_textures_over_them() {
    let (heap, _arenas, card, space, _later) = heap();
    // Only `Other` is watched: with just a buffer there is nothing to read.
    let buf = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    space.dirty.lock().unwrap().push((buf.at, 0x1000));
    assert_eq!(heap.harvest_writes(), 0);
    space.dirty.lock().unwrap().clear();

    let tex = heap.alloc(MIB, ALIGN, Purpose::Other).expect("room");
    let id = victory_mem::TextureId(7);
    card.engine()
        .textures
        .watch(id, Range::new(tex.at + 0x2000, 0x4000));
    // WP-M20a: the watch is read over texture source ranges only.
    assert_eq!(
        heap.register_texture(7, tex.at + 0x2000, 0x4000),
        SourceClass::HeapOther
    );
    // The CPU wrote two pages inside the texture and one far away (outside
    // every texture: not read, so not found).
    space
        .dirty
        .lock()
        .unwrap()
        .extend([(tex.at + 0x3000, 0x2000), (tex.at + 0x8_0000, 0x1000)]);
    assert_eq!(heap.harvest_writes(), 2, "pages found");
    let plan = card.engine().begin_submission(1, &[]);
    assert_eq!(
        plan.dirty_textures,
        vec![(id, Range::new(tex.at + 0x3000, 0x2000))],
        "the texture, with the part of the write inside it"
    );
    // The watch was reset: nothing new, nothing reported.
    assert_eq!(heap.harvest_writes(), 0);
    assert!(
        card.engine()
            .begin_submission(2, &[])
            .dirty_textures
            .is_empty()
    );
    let k = heap.counters();
    assert_eq!(
        (k.harvest_calls, k.harvest_runs, k.harvest_pages),
        (1, 1, 2)
    );
}

#[test]
fn high_band_a_wait_for_the_card_goes_through_the_glue_and_runs_at_once_without_one() {
    let (arenas, card) = attached();
    let ran = Arc::new(AtomicBool::new(false));
    let r = ran.clone();
    arenas.after_latest(Box::new(move || r.store(true, Relaxed)));
    assert!(!ran.load(Relaxed), "held for the card");
    assert_eq!(card.lock_violations.load(Relaxed), 0);
    assert_eq!(card.pass(), 1);
    assert!(ran.load(Relaxed));
    // No card yet: nothing was submitted, so nothing to wait for.
    let alone = Arenas::new();
    let r = Arc::new(AtomicBool::new(false));
    let r2 = r.clone();
    alone.after_latest(Box::new(move || r2.store(true, Relaxed)));
    assert!(r.load(Relaxed));
}

/// The real OS side on Windows: a region reserved with `MEM_WRITE_WATCH`
/// below 2^40, a slab committed in it, and the watch reading the CPU's
/// writes. The glue and the engine are the fakes'.
#[test]
fn high_band_a_real_write_watched_slab_reports_what_the_cpu_wrote() {
    let (arenas, card) = attached();
    let later = Arc::new(FakeLater::default());
    let cfg = vk_heap::Config {
        reserve: 256 * MIB,
        slab: 4 * MIB,
        dedicated: MIB,
    };
    let heap = Heap::with_config(
        arenas.clone(),
        Arc::new(vk_heap::WinSpace),
        later.clone(),
        cfg,
    );
    let b = heap
        .alloc(0x10_0000 / 2, ALIGN, Purpose::Other)
        .expect("room");
    assert!(b.at >= vk_heap::REGION_LOWEST && b.at < vk_heap::REGION_HIGHEST);
    assert!(b.fresh);
    let p = b.at as *mut u8;
    // A texture over the whole block (WP-M20a: the watch is read over texture
    // source ranges only).
    assert_eq!(
        heap.register_texture(1, b.at, b.len),
        SourceClass::HeapOther
    );
    // Commit alone leaves nothing dirty.
    let after_commit = heap.harvest_writes();
    // SAFETY: the block is committed memory of ours, 512 KiB.
    unsafe {
        assert!(
            (0..b.len as usize)
                .step_by(4096)
                .all(|i| p.add(i).read() == 0)
        );
    }
    // Reading a fresh page the first time may count as a write (a demand-zero
    // page is mapped dirty): either way it is one report, and it resets.
    let after_reads = heap.harvest_writes();
    eprintln!("write watch: after commit {after_commit} pages, after first reads {after_reads}");
    let id = victory_mem::TextureId(1);
    card.engine().textures.watch(id, Range::new(b.at, b.len));
    // Drain what the first touches marked, then nothing is pending.
    card.engine().begin_submission(0, &[]);
    assert_eq!(heap.harvest_writes(), 0);
    // SAFETY: as above.
    unsafe {
        p.add(3 * 4096 + 5).write_volatile(1);
        p.add(9 * 4096).write_volatile(2);
        p.add(10 * 4096 + 4095).write_volatile(3);
    }
    assert_eq!(heap.harvest_writes(), 3, "three pages, two runs");
    let plan = card.engine().begin_submission(1, &[]);
    let got: Vec<_> = plan.dirty_textures.iter().map(|&(_, r)| r).collect();
    assert_eq!(
        got,
        vec![
            Range::new(b.at + 3 * 4096, 4096),
            Range::new(b.at + 9 * 4096, 2 * 4096)
        ]
    );
    assert_eq!(heap.harvest_writes(), 0, "the watch was reset");
    // The slab is homed for the card all the same.
    assert_eq!(card.lookup(b.at).expect("homed").1.class, Class::InPlace);
    let k = heap.counters();
    // The reads' report (when the OS counted them: one run of the block),
    // then the three written pages.
    assert_eq!(k.harvest_calls, 1 + u64::from(after_reads > 0));
    assert_eq!(k.harvest_pages, after_reads + 3);
}

/// What victory-hle's `XMemAllocDefault`/`XMemFreeDefault` call under vk: the
/// global heap over the real address space, the glue recording the block
/// (no card yet: it is replayed when the engine exists). In a child with
/// `VICTORY_BACKEND=vk` (the backend is chosen once per process).
#[test]
fn high_band_the_xmem_entry_points_take_the_title_heap_under_vk() {
    if crate::backend::selected() != crate::backend::Backend::Vk {
        crate::test_child::run_self_in_child(
            &[("VICTORY_BACKEND", "vk")],
            "the backend is chosen once per process",
        );
        return;
    }
    // The title's CPU heap (memory type 0) is not taken: the Rust heap answers,
    // and the probe counts it apart. Its frees take no lock.
    let rust0 = vk_heap::probe_counts(vk_heap::Probe::XMemRust);
    let refused0 = vk_heap::probe_counts(vk_heap::Probe::XMemRefused);
    let region0 = vk_heap::probe_counts(vk_heap::Probe::XMemRegion);
    let delta = |a: (u64, u64), b: (u64, u64)| (a.0 - b.0, a.1 - b.1);
    assert_eq!(crate::vk_heap_alloc(0x2000, 16, attrs(0)), None);
    crate::vk_heap_fell_back(0x2000, 0x2010fd50000, attrs(0));
    assert_eq!(
        delta(vk_heap::probe_counts(vk_heap::Probe::XMemRust), rust0),
        (1, 0x2000)
    );
    assert_eq!(
        delta(vk_heap::probe_counts(vk_heap::Probe::XMemRefused), refused0),
        (0, 0)
    );
    // A graphics allocation that fell back (the heap had no room) is a
    // refusal, counted apart.
    crate::vk_heap_fell_back(0x3000, 0x2010fd60000, attrs(1));
    assert_eq!(
        delta(vk_heap::probe_counts(vk_heap::Probe::XMemRefused), refused0),
        (1, 0x3000)
    );
    // Graphics memory is.
    let at = crate::vk_heap_alloc(0x2_0000, 0x1_0000, attrs(1)).expect("heap memory") as u64;
    assert_eq!(
        delta(vk_heap::probe_counts(vk_heap::Probe::XMemRegion), region0),
        (1, 0x2_0000)
    );
    assert!(at >= vk_heap::REGION_LOWEST && at + 0x2_0000 <= vk_heap::REGION_HIGHEST);
    assert_eq!(at % 0x1_0000, 0);
    assert!(vk_heap::owns(at));
    assert!(vk_heap::fresh_covers(at, 0x2_0000), "new pages: no zeroing");
    // The glue recorded the slab as a committed class A reservation.
    assert!(crate::vk_arenas::global().covers(at));
    // SAFETY: the block is committed memory of ours.
    unsafe { (at as *mut u32).write(7) };
    assert!(crate::vk_heap_free(at as usize));
    assert!(
        !crate::vk_heap_free(at as usize),
        "a second free is not ours"
    );
    assert!(!crate::vk_heap_free(0x2010fd50000), "a Rust heap address");
    // The purpose a caller names reaches the allocation (buffer slabs and
    // other slabs are different slabs).
    let other = crate::vk_heap_alloc(0x1_0000, 0x1_0000, attrs(1)).expect("heap memory") as u64;
    let buffer = vk_heap::with_purpose(Purpose::Buffer, || {
        // Even a CPU memory type: a call inside `with_purpose` is a resource's.
        crate::vk_heap_alloc(0x1_0000, 0x1_0000, attrs(0)).expect("heap memory") as u64
    });
    assert!(other.abs_diff(buffer) >= vk_heap::SLAB, "two regions");

    // "Fresh" counts only for a block allocated during this call: the title's
    // hook may hand out a piece of a block it got earlier (old bytes). Here
    // `buffer` was fresh (the last block this thread got), then the hook
    // returns a piece of it for a new resource with no new allocation.
    assert!(vk_heap::fresh_covers(buffer, 0x1_0000));
    vk_heap::with_purpose(Purpose::Buffer, || {});
    assert!(
        !vk_heap::fresh_covers(buffer, 0x1000),
        "no allocation in this call: not fresh"
    );
    // And an allocation inside the call does count.
    let again = vk_heap::with_purpose(Purpose::Buffer, || {
        crate::vk_heap_alloc(0x1_0000, 0x1_0000, attrs(0)).expect("heap memory") as u64
    });
    assert!(vk_heap::fresh_covers(again, 0x1_0000));
}

/// Waits through the glue, as the global heap does.
struct ViaGlue(Arc<Arenas>);

impl Later for ViaGlue {
    fn after_latest(&self, f: Box<dyn FnOnce() + Send>) {
        self.0.after_latest(f);
    }
}

#[test]
fn gpu_vk_heap_slabs_and_dedicated_blocks_import_on_the_real_backend() {
    // The real `HostImport` over the heap's own memory (real `VirtualAlloc2`
    // regions below 2^40): a buffer slab imports once however many buffers
    // name it, a dedicated block has its own import, a freed dedicated block
    // is homeless again. Prints the import times by size (the knob for the
    // slab size).
    crate::gate::card("vk_heap");
    let dir = tempfile::tempdir().unwrap();
    let cfg = victory_vk::backend::Config {
        vvl: false,
        heap_slots: victory_vk::desc::TITLE_SLOTS,
        sampler_slots: 4096,
        compile_threads: 1,
        cache_dir: dir.path().to_path_buf(),
        staging_slab: 64 << 20,
        staging_slabs: 2,
        fence_slots: 64,
        device_extra: Default::default(),
        hdr: None,
    };
    let backend: &'static victory_vk::backend::Backend =
        Box::leak(Box::new(victory_vk::backend::Backend::new(&cfg).unwrap()));
    let arenas = Arc::new(Arenas::new());
    arenas.attach(Arc::new(BackendCard::new(backend)));
    let heap = Heap::with_config(
        arenas.clone(),
        Arc::new(vk_heap::WinSpace),
        Arc::new(ViaGlue(arenas.clone())),
        vk_heap::Config {
            reserve: GIB,
            slab: 32 * MIB,
            dedicated: 8 * MIB,
        },
    );
    let timed = |at: u64, len: u64| {
        let start = std::time::Instant::now();
        let mut snap = backend.addr();
        let got = backend.resolve(&mut snap, at, Some(len)).expect("resolves");
        (got, start.elapsed())
    };
    let first = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    let (got, t) = timed(first.at, 0x1000);
    eprintln!("import of a 32 MiB slab: {t:?}");
    assert!(got.room >= BUF);
    for _ in 0..50 {
        let b = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
        timed(b.at, BUF);
    }
    let c = arenas.counters();
    assert_eq!((c.host_imports, c.host_import_bytes), (1, 32 * MIB));
    // A dedicated block: its own import; sizes for the knob.
    let mut dedicated = Vec::new();
    for mib in [16u64, 64, 256] {
        let b = heap.alloc(mib * MIB, ALIGN, Purpose::Buffer).expect("room");
        let (_, t) = timed(b.at, 0x1000);
        eprintln!("import of a {mib} MiB block: {t:?}");
        dedicated.push(b);
    }
    let c = arenas.counters();
    assert_eq!(
        (c.host_imports, c.host_import_bytes),
        (4, (32 + 16 + 64 + 256) * MIB)
    );
    // Freed, a dedicated block is homeless: nothing names it any more.
    let gone = dedicated.pop().unwrap();
    assert!(heap.free(gone.at));
    let before = backend.resolver.stats().homeless;
    let mut snap = backend.addr();
    assert!(backend.resolve(&mut snap, gone.at, Some(0x1000)).is_err());
    assert_eq!(backend.resolver.stats().homeless, before + 1);
    assert_eq!(arenas.counters().host_imports, 3);
}

// ---- WP-M20a: the CPU's writes to class A, read over texture ranges only ----
//
// Run 1120: the intro movie's planes are written by the CPU into the title's
// own reservations (class A, `MEM_WRITE_WATCH` from xmem), and nothing read
// those bits. The heap now keeps the source range of every live texture over
// a write-watched class A reservation (or the heap's `Other` region), and
// once per `ExecuteCommandLists` reads the watch over those ranges only.

/// A class A reservation the glue knows: `len` bytes at `at`, committed.
fn class_a(arenas: &Arenas, at: u64, len: u64) {
    reserve_committed(arenas, at, len);
}

fn tex_id(n: u32) -> victory_mem::TextureId {
    victory_mem::TextureId(n)
}

/// vk texback (the re-upload loop): a readback landing in a class A texture's
/// source runs inside `own_write`, which drops the write-watch bits of its own
/// range (the landing's, and a title store before it that the landing
/// overwrote), so the harvest never marks the texture and the release hook
/// never uploads the landed bytes back over the card's. A neighbour sharing
/// the edge page is still marked, and its other writes are left for the
/// harvest.
#[test]
fn texback_own_write_drops_its_own_watch_bits_and_marks_a_neighbour() {
    let (heap, arenas, card, space, _later) = heap();
    class_a(&arenas, A2, 4 * MIB);
    let t1 = A2 + 0x1_0000;
    // The landing's texture ends mid-page; the neighbour starts there.
    let (len1, t2, len2) = (0x3800, A2 + 0x1_3800, 0x2000);
    assert_eq!(
        heap.register_texture(1, t1, len1),
        SourceClass::TitleWatched
    );
    assert_eq!(
        heap.register_texture(2, t2, len2),
        SourceClass::TitleWatched
    );
    card.engine()
        .textures
        .watch(tex_id(1), Range::new(t1, len1));
    card.engine()
        .textures
        .watch(tex_id(2), Range::new(t2, len2));
    // A title store before the landing, inside the landing's range.
    space.dirty.lock().unwrap().push((t1 + 0x2000, 0x1000));
    let (out, ours) = heap.own_write(t1, len1, || {
        // The landing's own writes: two whole pages and the shared edge
        // page; and a write of the neighbour's own past the edge page.
        space.dirty.lock().unwrap().extend([
            (t1, 0x2000),
            (t1 + 0x3000, 0x1000),
            (t1 + 0x4000, 0x1000),
        ]);
        7
    });
    assert_eq!(out, 7, "the write's result");
    assert_eq!(
        ours, 4,
        "pages of ours dropped: 2 written, 1 before, the edge"
    );
    assert_eq!(
        space.take_asked(),
        vec![(t1, 0x4000)],
        "the pages that hold the range"
    );
    let plan = card.engine().begin_submission(1, &[]);
    assert!(
        plan.dirty_textures.iter().all(|(id, _)| *id != tex_id(1)),
        "the landing's texture is not marked: {:?}",
        plan.dirty_textures
    );
    assert!(
        plan.dirty_textures
            .iter()
            .any(|(id, r)| *id == tex_id(2) && r.start == t2 && r.end <= t1 + 0x4000),
        "the neighbour's part of the edge page is: {:?}",
        plan.dirty_textures
    );
    // The neighbour's own page is the harvest's.
    assert_eq!(heap.harvest_writes(), 1, "the neighbour's page");
    let plan = card.engine().begin_submission(2, &[]);
    assert!(plan.dirty_textures.iter().all(|(id, _)| *id == tex_id(2)));
    // Nothing of ours is left for a later pass.
    assert_eq!(heap.harvest_writes(), 0);
}

/// vk texback lands a list's textures under one hold (`own_writes`): two
/// landings sharing an edge page drop it between them (neither marks the
/// other), each page span is read and reset once, and a third texture on
/// the far edge page is still marked.
#[test]
fn texback_own_writes_share_an_edge_page_without_marking_each_other() {
    let (heap, arenas, card, space, _later) = heap();
    class_a(&arenas, A2, 4 * MIB);
    // t1 [0x1_0000, 0x1_1800), t2 [0x1_1800, 0x1_3800), t3 from 0x1_3800.
    let (t1, len1) = (A2 + 0x1_0000, 0x1800);
    let (t2, len2) = (A2 + 0x1_1800, 0x2000);
    let (t3, len3) = (A2 + 0x1_3800, 0x1000);
    for (id, at, len) in [(1, t1, len1), (2, t2, len2), (3, t3, len3)] {
        assert_eq!(
            heap.register_texture(id, at, len),
            SourceClass::TitleWatched
        );
        card.engine()
            .textures
            .watch(tex_id(id as u32), Range::new(at, len));
    }
    let (out, w) = heap.own_writes(&[(t2, len2), (t1, len1)], || {
        // Both landings' pages, including the shared one and t3's edge.
        space.dirty.lock().unwrap().push((t1, 0x4000));
        "ok"
    });
    assert_eq!(out, "ok");
    assert_eq!(w.pages, 4, "the four pages under the two ranges");
    assert_eq!(
        space.take_asked(),
        vec![(t1, 0x4000)],
        "one span over both ranges, read once"
    );
    let plan = card.engine().begin_submission(1, &[]);
    assert!(
        plan.dirty_textures
            .iter()
            .all(|(id, _)| *id != tex_id(1) && *id != tex_id(2)),
        "neither landing is marked: {:?}",
        plan.dirty_textures
    );
    assert!(
        plan.dirty_textures.iter().any(|(id, _)| *id == tex_id(3)),
        "the neighbour on the far edge page is: {:?}",
        plan.dirty_textures
    );
}

/// A texture over a write-watched class A reservation: the CPU writes a page
/// of it; the next harvest marks the texture, with the part written.
#[test]
fn m20a_a_cpu_write_to_a_class_a_texture_is_harvested_and_marks_it() {
    let (heap, arenas, card, space, _later) = heap();
    class_a(&arenas, A2, 4 * MIB);
    let at = A2 + 0x1_0000;
    assert_eq!(
        heap.register_texture(7, at, 0x4000),
        SourceClass::TitleWatched
    );
    card.engine()
        .textures
        .watch(tex_id(7), Range::new(at, 0x4000));
    space.dirty.lock().unwrap().push((at + 0x2000, 0x1000));
    assert_eq!(heap.harvest_writes(), 1, "pages found");
    assert_eq!(
        space.take_asked(),
        vec![(at, 0x4000)],
        "the texture's range"
    );
    let plan = card.engine().begin_submission(1, &[]);
    assert_eq!(
        plan.dirty_textures,
        vec![(tex_id(7), Range::new(at + 0x2000, 0x1000))]
    );
    // Reset: nothing more the next time.
    assert_eq!(heap.harvest_writes(), 0);
    assert!(
        card.engine()
            .begin_submission(2, &[])
            .dirty_textures
            .is_empty()
    );
}

/// A write outside every texture range marks nothing. The kernel is asked
/// once for the span from the first texture to the last (WP-M20d: one call per
/// reservation, not one per range), so a written page between the textures is
/// read and reset with it, and dropped; pages before the first texture and past
/// the last are never asked about.
#[test]
fn m20a_a_write_outside_every_texture_range_marks_nothing_and_is_not_scanned() {
    let (heap, arenas, card, space, _later) = heap();
    class_a(&arenas, A2, 4 * MIB);
    let (t1, t2) = (A2 + 0x1_0000, A2 + 0x4_0000);
    heap.register_texture(1, t1, 0x4000);
    heap.register_texture(2, t2, 0x2000);
    card.engine()
        .textures
        .watch(tex_id(1), Range::new(t1, 0x4000));
    card.engine()
        .textures
        .watch(tex_id(2), Range::new(t2, 0x2000));
    // Written: between the textures, before them, far past them.
    space.dirty.lock().unwrap().extend([
        (A2 + 0x2_0000, 0x1000),
        (A2 + 0x1000, 0x1000),
        (A2 + 0x20_0000, 0x1000),
    ]);
    assert_eq!(heap.harvest_writes(), 0);
    assert_eq!(
        space.take_asked(),
        vec![(t1, t2 + 0x2000 - t1)],
        "one call, first texture to last"
    );
    assert!(
        card.engine()
            .begin_submission(1, &[])
            .dirty_textures
            .is_empty()
    );
    assert_eq!(
        space.dirty.lock().unwrap().clone(),
        vec![(A2 + 0x1000, 0x1000), (A2 + 0x20_0000, 0x1000)],
        "the page between the textures was read and reset; the two outside the span were not asked"
    );
    let (k, _) = heap.class_harvest(SourceClass::TitleWatched);
    assert_eq!((k.pages, k.outside_pages), (0, 1));
}

#[test]
fn m20a_release_removes_the_range() {
    let (heap, arenas, card, space, _later) = heap();
    class_a(&arenas, A2, 4 * MIB);
    let at = A2 + 0x1_0000;
    heap.register_texture(7, at, 0x4000);
    heap.register_texture(8, at + 0x8000, 0x1000);
    card.engine()
        .textures
        .watch(tex_id(7), Range::new(at, 0x4000));
    heap.forget_texture(7);
    heap.forget_texture(7); // idempotent
    space.dirty.lock().unwrap().push((at + 0x1000, 0x1000));
    assert_eq!(heap.harvest_writes(), 0);
    assert_eq!(
        space.take_asked(),
        vec![(at + 0x8000, 0x1000)],
        "only the other texture's range"
    );
    assert_eq!(space.dirty.lock().unwrap().len(), 1, "unread");
    heap.forget_texture(8);
    heap.harvest_writes();
    assert!(space.take_asked().is_empty(), "no range left: no call");
}

/// Ranges merge at 4 KiB granularity when they touch or overlap, and never
/// across two reservations (a call must lie inside one).
#[test]
fn m20a_ranges_merge_at_4k_and_never_across_reservations() {
    let (heap, arenas, _card, space, _later) = heap();
    let (r1, r2) = (A2, A2 + MIB);
    class_a(&arenas, r1, MIB);
    class_a(&arenas, r2, MIB);
    heap.register_texture(1, r1 + 0x1000, 0x1000);
    // Touches the first at 4 KiB granularity (0x2000..0x4000).
    heap.register_texture(2, r1 + 0x2000, 0x1800);
    // Inside a page of its own, unaligned.
    heap.register_texture(3, r1 + 0x8010, 0x20);
    // Ends at the end of the first reservation; the next starts where it ends.
    heap.register_texture(4, r1 + MIB - 0x1000, 0x1000);
    heap.register_texture(5, r2, 0x1000);
    // Four runs (the first two ranges merge), two reservations.
    assert_eq!(heap.class_harvest(SourceClass::TitleWatched).1, 4);
    heap.harvest_writes();
    assert_eq!(
        space.take_asked(),
        vec![(r1 + 0x1000, MIB - 0x1000), (r2, 0x1000)],
        "one call per reservation, never across two"
    );
}

/// Textures that alias the same bytes (placed in one heap) share a range: it
/// stays until the last of them goes.
#[test]
fn m20a_aliased_textures_keep_the_range_until_the_last_is_released() {
    let (heap, arenas, _card, space, _later) = heap();
    class_a(&arenas, A2, MIB);
    heap.register_texture(1, A2, 0x4000);
    heap.register_texture(2, A2 + 0x1000, 0x2000);
    heap.forget_texture(1);
    heap.harvest_writes();
    assert_eq!(space.take_asked(), vec![(A2 + 0x1000, 0x2000)]);
    heap.forget_texture(2);
    heap.harvest_writes();
    assert!(space.take_asked().is_empty());
}

/// The restriction M18's harvest gets: textures in the heap's `Other` region
/// are read by their ranges, not by the region's whole used extent.
#[test]
fn m20a_the_heap_other_region_is_read_over_texture_ranges_only() {
    let (heap, _arenas, card, space, _later) = heap();
    let b = heap.alloc(4 * MIB, ALIGN, Purpose::Other).expect("room");
    let at = b.at + 0x2_0000;
    assert_eq!(heap.register_texture(3, at, 0x8000), SourceClass::HeapOther);
    card.engine()
        .textures
        .watch(tex_id(3), Range::new(at, 0x8000));
    space.dirty.lock().unwrap().extend([
        (at + 0x1000, 0x1000),
        (b.at + 0x20_0000, 0x1000), // elsewhere in the block
    ]);
    assert_eq!(heap.harvest_writes(), 1);
    assert_eq!(
        space.take_asked(),
        vec![(at, 0x8000)],
        "not the whole extent"
    );
    let plan = card.engine().begin_submission(1, &[]);
    assert_eq!(
        plan.dirty_textures,
        vec![(tex_id(3), Range::new(at + 0x1000, 0x1000))]
    );
    // No texture, no call: an `Other` region with only blocks costs nothing.
    heap.forget_texture(3);
    heap.harvest_writes();
    assert!(space.take_asked().is_empty());
}

/// xmem sets `MEM_WRITE_WATCH` only for a reservation it places at an address
/// of its own choosing; a title reservation at a fixed address is not watched.
/// One probe at the first texture over it tells them apart: the watched kind is
/// harvested, the other is counted apart and never read.
#[test]
fn m20a_a_class_a_reservation_the_kernel_does_not_watch_is_its_own_class() {
    let (heap, arenas, _card, space, _later) = heap();
    class_a(&arenas, A, 4 * MIB);
    class_a(&arenas, A2, 4 * MIB);
    space.unwatched.lock().unwrap().push((A, 4 * MIB));
    for n in 1..=3 {
        assert_eq!(
            heap.register_texture(n, A + n * 0x1_0000, 0x4000),
            SourceClass::TitleUnwatched
        );
    }
    assert_eq!(
        heap.register_texture(10, A2 + 0x1_0000, 0x4000),
        SourceClass::TitleWatched
    );
    heap.harvest_writes();
    assert_eq!(
        space.take_asked(),
        vec![(A2 + 0x1_0000, 0x4000)],
        "only the watched reservation is read"
    );
    assert_eq!(heap.class_harvest(SourceClass::TitleWatched).1, 1);
}

/// The reservation was watched when the first texture came, but the OS refuses
/// to read it now (freed and reused): the first refused read drops its
/// ranges, counts it, and nothing is kept over it again.
#[test]
fn m20a_a_reservation_the_os_stops_watching_is_dropped_and_counted_once() {
    let (heap, arenas, _card, space, _later) = heap();
    class_a(&arenas, A2, 4 * MIB);
    heap.register_texture(1, A2 + 0x1000, 0x1000);
    heap.register_texture(2, A2 + 0x8000, 0x1000);
    space.refuse_reads.lock().unwrap().push((A2, 4 * MIB));
    heap.harvest_writes();
    assert_eq!(
        space.take_asked().len(),
        1,
        "the first run was refused: the reservation's other run is not asked"
    );
    let (k, held) = heap.class_harvest(SourceClass::TitleWatched);
    assert_eq!((k.calls, k.refused, held), (1, 1, 0), "one reservation");
    heap.harvest_writes();
    assert!(space.take_asked().is_empty(), "not asked again");
    // A texture made later over the same reservation is not kept either.
    heap.register_texture(3, A2 + 0x2_0000, 0x1000);
    heap.harvest_writes();
    assert!(space.take_asked().is_empty());
    assert_eq!(heap.class_harvest(SourceClass::TitleWatched).1, 0);
}

/// Each kind of memory is told apart, and only the two write-watched kinds
/// are ever read.
#[test]
fn m20a_the_source_classes_are_told_apart_and_only_watched_ones_are_read() {
    let (heap, arenas, _card, space, _later) = heap();
    class_a(&arenas, A2, 4 * MIB);
    class_a(&arenas, A, 4 * MIB);
    space.unwatched.lock().unwrap().push((A, 4 * MIB));
    reserve_placeholder(&arenas, P, 4 * MIB);
    let class_c = arenas
        .place_class_c((64 * MIB) as usize, 4 * GIB as usize, (1usize << 37) - 1)
        .expect("placed") as u64;
    let buf = heap.alloc(BUF, ALIGN, Purpose::Buffer).expect("room");
    let other = heap.alloc(BUF, ALIGN, Purpose::Other).expect("room");
    let cases = [
        (A2 + 0x1000, SourceClass::TitleWatched),
        (A + 0x1000, SourceClass::TitleUnwatched),
        (other.at + 0x1000, SourceClass::HeapOther),
        (buf.at + 0x1000, SourceClass::HeapBuffer),
        (P + 0x1000, SourceClass::ClassB),
        (class_c + 0x1000, SourceClass::ClassC),
        (0x2010fd50000, SourceClass::Unhomed),
        (A2 + 8 * MIB, SourceClass::Unhomed), // past the reservation
    ];
    for (i, &(at, want)) in cases.iter().enumerate() {
        assert_eq!(
            heap.register_texture(i as u64 + 1, at, 0x1000),
            want,
            "{at:#x}"
        );
    }
    heap.harvest_writes();
    let mut asked = space.take_asked();
    asked.sort();
    assert_eq!(
        asked,
        vec![(A2 + 0x1000, 0x1000), (other.at + 0x1000, 0x1000)],
        "class A and the heap's Other region only"
    );
}

/// The harvest's own figures: calls, ranges asked, bytes scanned, runs and
/// pages, per class (the minute line's).
#[test]
fn m20a_the_class_harvests_are_counted() {
    let (heap, arenas, _card, space, _later) = heap();
    class_a(&arenas, A2, 4 * MIB);
    heap.register_texture(1, A2, 0x4000);
    heap.register_texture(2, A2 + 0x10_0000, 0x2000);
    assert_eq!(heap.class_harvest(SourceClass::TitleWatched).1, 2);
    heap.harvest_writes(); // nothing written
    space
        .dirty
        .lock()
        .unwrap()
        .extend([(A2 + 0x1000, 0x2000), (A2 + 0x10_1000, 0x1000)]);
    heap.harvest_writes();
    let (k, held) = heap.class_harvest(SourceClass::TitleWatched);
    assert_eq!(held, 2, "merged runs held");
    assert_eq!(k.calls, 2, "harvests that had a range");
    assert_eq!(k.asked, 2, "one call a time: the span of one reservation");
    assert_eq!(k.scanned_bytes, 2 * 0x10_2000);
    assert_eq!((k.runs, k.pages, k.outside_pages), (2, 3, 0));
    assert_eq!(k.refused, 0);
    assert!(k.total_us >= k.max_us);
    // The Other class did nothing.
    assert_eq!(
        heap.class_harvest(SourceClass::HeapOther).0,
        Default::default()
    );
}

// ---- WP-M20d: one call per reservation span ----
//
// Run 1123: 361 textures over a few reservations made 232 `GetWriteWatch`
// calls and ~1 ms per `ExecuteCommandLists`. The kernel is now asked once per
// reservation (over the span from its first texture range to its last, split
// where a gap is wider than the limit), and the answer is cut to the texture
// ranges.

/// Many small ranges in one reservation: one call.
#[test]
fn m20d_many_small_texture_ranges_in_one_reservation_make_one_call() {
    let (heap, arenas, _card, space, _later) = heap();
    class_a(&arenas, A2, 64 * MIB);
    for n in 0..200u64 {
        heap.register_texture(n + 1, A2 + n * 0x4_0000, 0x2000);
    }
    assert_eq!(heap.class_harvest(SourceClass::TitleWatched).1, 200, "runs");
    heap.harvest_writes();
    assert_eq!(
        space.take_asked(),
        vec![(A2, 199 * 0x4_0000 + 0x2000)],
        "one call, first range to last"
    );
    let (k, _) = heap.class_harvest(SourceClass::TitleWatched);
    assert_eq!(
        (k.calls, k.asked, k.scanned_bytes),
        (1, 1, 199 * 0x4_0000 + 0x2000)
    );
}

/// Written pages between two textures are read and reset with the call, and
/// dropped: not marked. A written run that covers the end of one texture,
/// the gap and the start of the next marks the two pieces inside the textures.
#[test]
fn m20d_written_pages_between_textures_are_dropped_and_a_straddling_run_is_cut() {
    let (heap, arenas, card, space, _later) = heap();
    class_a(&arenas, A2, 4 * MIB);
    let (t1, t2) = (A2 + 0x1_0000, A2 + 0x4_0000);
    heap.register_texture(1, t1, 0x4000);
    heap.register_texture(2, t2, 0x4000);
    card.engine()
        .textures
        .watch(tex_id(1), Range::new(t1, 0x4000));
    card.engine()
        .textures
        .watch(tex_id(2), Range::new(t2, 0x4000));
    // One run of written pages: t1's last page, the whole gap, t2's first.
    space
        .dirty
        .lock()
        .unwrap()
        .push((t1 + 0x3000, t2 + 0x1000 - (t1 + 0x3000)));
    // 1 page in t1 and 1 in t2 are inside; the gap's pages are outside.
    let inside = heap.harvest_writes();
    assert_eq!(inside, 2);
    let plan = card.engine().begin_submission(1, &[]);
    assert_eq!(
        plan.dirty_textures,
        vec![
            (tex_id(1), Range::new(t1 + 0x3000, 0x1000)),
            (tex_id(2), Range::new(t2, 0x1000)),
        ]
    );
    let (k, _) = heap.class_harvest(SourceClass::TitleWatched);
    assert_eq!(k.pages, 2);
    assert_eq!(
        k.outside_pages,
        (t2 - (t1 + 0x4000)) / 0x1000,
        "the run's gap pages"
    );
    assert!(space.dirty.lock().unwrap().is_empty(), "all read and reset");
    // Reset: nothing the next time.
    assert_eq!(heap.harvest_writes(), 0);
}

/// A gap wider than the limit (64 MB) splits the span: the pages in it are
/// never asked about. A narrower one does not.
#[test]
fn m20d_a_gap_over_the_limit_splits_the_span_a_narrower_one_does_not() {
    let (heap, arenas, _card, space, _later) = heap();
    class_a(&arenas, A2, 1024 * MIB);
    heap.register_texture(1, A2, 0x2000);
    heap.register_texture(2, A2 + 10 * MIB, 0x2000);
    heap.register_texture(3, A2 + 74 * MIB, 0x2000); // 64 MiB after 2's end (less 0x2000)
    heap.register_texture(4, A2 + 400 * MIB, 0x2000); // far
    heap.register_texture(5, A2 + 410 * MIB, 0x2000);
    heap.harvest_writes();
    assert_eq!(
        space.take_asked(),
        vec![(A2, 74 * MIB + 0x2000), (A2 + 400 * MIB, 10 * MIB + 0x2000)],
        "textures 1-3 in one call (gaps up to 64 MiB), 4-5 in another"
    );
    let (k, _) = heap.class_harvest(SourceClass::TitleWatched);
    assert_eq!(k.asked, 2);
}

/// More written pages than one answer holds (the real call returns up to 1024
/// at a time) are all read: that is `Space`'s job, and the heap passes the
/// whole span once.
#[test]
fn m20d_the_heap_asks_once_whatever_the_kernel_needs_to_answer_it() {
    let (heap, arenas, _card, space, _later) = heap();
    class_a(&arenas, A2, 64 * MIB);
    heap.register_texture(1, A2, 32 * MIB);
    {
        let mut d = space.dirty.lock().unwrap();
        for i in 0..3000u64 {
            d.push((A2 + i * 0x1000 * 2, 0x1000)); // every other page
        }
    }
    assert_eq!(heap.harvest_writes(), 3000);
    assert_eq!(space.take_asked(), vec![(A2, 32 * MIB)]);
}

// Heat: one call over 659 MiB costs ~0.5 ms whatever is written (the kernel
// walks the pages it covers), so the per-Execute pass reads only the textures
// the CPU is writing; a sweep reads them all now and then.

/// Two class A textures far apart in one reservation (two spans).
fn two_textures(heap: &Heap, arenas: &Arenas) -> (u64, u64) {
    class_a(arenas, A2, 1024 * MIB);
    let (t1, t2) = (A2 + 0x1_0000, A2 + 400 * MIB);
    heap.register_texture(1, t1, 0x4000);
    heap.register_texture(2, t2, 0x4000);
    (t1, t2)
}

/// A texture is hot from its creation for `hot` passes; a cold one is not read
/// by the per-Execute pass, only by the sweep, which finds a write there and
/// makes the texture hot again.
#[test]
fn m20d_a_new_texture_is_hot_a_cold_one_waits_for_the_sweep_and_a_find_reheats() {
    let (heap, arenas, card, space, _later) = heap();
    heap.set_tiers(3, 0);
    let (t1, t2) = two_textures(&heap, &arenas);
    card.engine()
        .textures
        .watch(tex_id(1), Range::new(t1, 0x4000));
    // Passes 1 and 2: hot, both read (two spans: a gap over 64 MiB).
    for _ in 0..2 {
        heap.harvest_writes();
        assert_eq!(space.take_asked(), vec![(t1, 0x4000), (t2, 0x4000)]);
    }
    // Pass 3: hot ran out at 3. Nothing asked.
    heap.harvest_writes();
    assert!(space.take_asked().is_empty(), "both cold");
    // The CPU writes texture 1. The per-Execute pass does not see it...
    space.dirty.lock().unwrap().push((t1 + 0x1000, 0x1000));
    assert_eq!(heap.harvest_writes(), 0);
    assert!(space.take_asked().is_empty());
    // ...the sweep does: it reads all, marks the texture, and heats it.
    assert_eq!(heap.sweep_cold(), 1);
    assert_eq!(space.take_asked(), vec![(t1, 0x4000), (t2, 0x4000)]);
    let plan = card.engine().begin_submission(1, &[]);
    assert_eq!(
        plan.dirty_textures,
        vec![(tex_id(1), Range::new(t1 + 0x1000, 0x1000))]
    );
    // Texture 1 is hot again (found at pass 4, hot until 4 + 3); 2 is cold.
    space.dirty.lock().unwrap().push((t1 + 0x2000, 0x1000));
    assert_eq!(heap.harvest_writes(), 1, "read by the per-Execute pass now");
    assert_eq!(space.take_asked(), vec![(t1, 0x4000)]);
    // Each find keeps it hot: write again at pass 6, still hot at pass 8.
    heap.harvest_writes();
    space.dirty.lock().unwrap().push((t1, 0x1000));
    assert_eq!(heap.harvest_writes(), 1);
    heap.harvest_writes();
    heap.harvest_writes();
    assert_eq!(space.take_asked().len(), 4, "passes 6-9 ask texture 1");
    let (k, _) = heap.class_harvest(SourceClass::TitleWatched);
    assert_eq!(k.sweeps, 1);
}

/// With no sweep thread, every `cold_every`-th pass reads all (1: every pass,
/// no tiers: what run 1123 had, one call per span).
#[test]
fn m20d_without_a_sweep_thread_every_nth_pass_reads_all() {
    let (heap, arenas, _card, space, _later) = heap();
    heap.set_tiers(1, 4);
    let (t1, t2) = two_textures(&heap, &arenas);
    let mut asked = Vec::new();
    for _ in 0..8 {
        heap.harvest_writes();
        asked.push(space.take_asked().len());
    }
    // Hot for one pass from creation (number 0): pass 1 is already cold, so
    // only the 4th and the 8th ask, with both spans.
    assert_eq!(asked, vec![0, 0, 0, 2, 0, 0, 0, 2]);
    assert_eq!(heap.skipped_passes(), 0);
    heap.set_tiers(1, 1);
    heap.harvest_writes();
    assert_eq!(space.take_asked(), vec![(t1, 0x4000), (t2, 0x4000)]);
    heap.harvest_writes();
    assert_eq!(space.take_asked().len(), 2, "every pass");
}

/// The sweep's time is its own: the title thread's figures do not include it.
/// A pass that comes while the sweep is reading is skipped, counted, and does
/// not wait.
#[test]
fn m20d_a_pass_beside_the_sweep_is_skipped_and_the_sweeps_time_is_its_own() {
    let (heap, arenas, _card, space, _later) = heap();
    let heap = Arc::new(heap);
    heap.set_tiers(1000, 0);
    let (t1, _) = two_textures(&heap, &arenas);
    space.hold.store(true, Relaxed);
    let sweeper = {
        let h = heap.clone();
        std::thread::spawn(move || h.sweep_cold())
    };
    while !space.inside.load(Relaxed) {
        std::thread::sleep(Duration::from_millis(1));
    }
    // The sweep is inside its first call: a title-thread pass does not wait.
    let t = std::time::Instant::now();
    assert_eq!(heap.harvest_writes(), 0);
    assert!(t.elapsed() < Duration::from_millis(500));
    assert_eq!(heap.skipped_passes(), 1);
    space.hold.store(false, Relaxed);
    sweeper.join().unwrap();
    let (k, _) = heap.class_harvest(SourceClass::TitleWatched);
    assert_eq!((k.sweeps, k.calls), (1, 1), "only the sweep read");
    assert_eq!(k.total_us, 0, "the title thread paid nothing");
    // Not skipped any more.
    space.dirty.lock().unwrap().push((t1, 0x1000));
    assert_eq!(heap.harvest_writes(), 1);
    assert_eq!(heap.skipped_passes(), 1);
}

/// The real OS, numbers in the report: one call over a ~500 MB span against
/// one call per range, in a real `MEM_WRITE_WATCH` reservation, with a few
/// written pages; and the heap's whole harvest at the shape of run 1123
/// (361 textures, 659 MB, a few reservations). `serial_` and ignored: it times
/// the machine (`cargo test -- --ignored serial_m20d --nocapture`).
#[test]
#[ignore = "bench: prints timings (WP-M20d)"]
fn serial_m20d_one_call_over_a_span_costs_next_to_nothing_on_the_real_os() {
    use std::time::Instant;
    let space = vk_heap::WinSpace;
    let len = 1024 * MIB;
    let at = space
        .reserve(len, vk_heap::REGION_LOWEST, vk_heap::REGION_HIGHEST, true)
        .expect("address space");
    assert!(space.commit(at, 700 * MIB));
    let avg = |n: u32, f: &mut dyn FnMut()| {
        let t = Instant::now();
        for _ in 0..n {
            f();
        }
        t.elapsed().as_secs_f64() * 1e6 / f64::from(n)
    };
    let mut out = Vec::new();
    for span in [64 * MIB, 659 * MIB] {
        let us = avg(200, &mut || {
            out.clear();
            assert!(space.take_dirty(at, span, &mut out));
        });
        eprintln!(
            "one call over {} MiB, nothing written: {us:.1} us",
            span >> 20
        );
    }
    // A few dirty pages a call (1123's ~60 pages an Execute).
    for pages in [60u64, 600, 6000] {
        let t = Instant::now();
        let rounds = 50;
        let mut total = 0.0;
        for _ in 0..rounds {
            for i in 0..pages {
                // SAFETY: committed memory of ours (700 MiB), a page apart.
                unsafe { ((at + (i * 7919 % 150_000) * 4096) as *mut u8).write_volatile(1) };
            }
            let t0 = Instant::now();
            out.clear();
            assert!(space.take_dirty(at, 659 * MIB, &mut out));
            total += t0.elapsed().as_secs_f64() * 1e6;
        }
        let _ = t;
        eprintln!(
            "one call over 659 MiB, {pages} pages written (scattered): {:.1} us per call ({} runs)",
            total / f64::from(rounds),
            out.len()
        );
    }
    // 361 separate calls over 659 MB in 1.8 MB pieces, nothing written.
    let piece = 659 * MIB / 361;
    let us = avg(50, &mut || {
        for i in 0..361u64 {
            out.clear();
            assert!(space.take_dirty(at + i * piece, piece, &mut out));
        }
    });
    eprintln!(
        "361 calls of {} KiB, nothing written: {us:.1} us per sweep",
        piece >> 10
    );
    // The heap's harvest at 1123's shape: 361 textures, 659 MB, 3 reservations,
    // ~60 written pages an Execute.
    let (arenas, _card) = attached();
    let heap = Heap::with_config(
        arenas.clone(),
        Arc::new(vk_heap::WinSpace),
        Arc::new(FakeLater::default()),
        vk_heap::Config::default(),
    );
    let mut bases = Vec::new();
    for _ in 0..3 {
        let base = space
            .reserve(
                256 * MIB,
                vk_heap::REGION_LOWEST,
                vk_heap::REGION_HIGHEST,
                true,
            )
            .expect("address space");
        assert!(space.commit(base, 256 * MIB));
        arenas.on_reserved(base as usize, (256 * MIB) as usize, A_PROTECT, A_COMMIT);
        arenas.on_committed(base as usize, (256 * MIB) as usize);
        bases.push(base);
    }
    for n in 0..361u64 {
        let base = bases[(n % 3) as usize];
        let at = base + (n / 3) * 2 * MIB; // 1.8 MB textures, 2 MiB apart
        heap.register_texture(n + 1, at, 1_900_000);
    }
    // The movie: four textures (n = 100..104, spread over the reservations)
    // the CPU rewrites 16 pages of at every Execute (64 pages).
    let planes: Vec<u64> = (100..104).collect();
    let write_planes = || {
        for &n in &planes {
            let base = bases[(n % 3) as usize];
            let at = base + (n / 3) * 2 * MIB;
            for p in 0..16u64 {
                // SAFETY: committed memory of ours, inside the texture.
                unsafe { ((at + p * 4096) as *mut u8).write_volatile(1) };
            }
        }
    };
    let stats = |label: &str, mut us: Vec<f64>| {
        us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        eprintln!(
            "{label}: median {:.1} us, p99 {:.1} us, max {:.1} us per Execute",
            us[us.len() / 2],
            us[us.len() * 99 / 100],
            us[us.len() - 1]
        );
        us[us.len() / 2]
    };
    // (a) One call per reservation span, every pass reads all: tiers off.
    heap.set_tiers(120, 1);
    let mut v = Vec::new();
    for _ in 0..200 {
        write_planes();
        let t0 = Instant::now();
        heap.harvest_writes();
        v.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    stats("spans only (every pass reads all 361 textures)", v);
    // (b) Tiers: the textures cool, the planes are found by a sweep and are
    // hot; the per-Execute pass reads them alone.
    heap.set_tiers(120, 0);
    for _ in 0..130 {
        heap.harvest_writes(); // cool every texture off
    }
    write_planes();
    let t0 = Instant::now();
    let found = heap.sweep_cold();
    eprintln!(
        "first sweep after the planes were written: {:.1} us, found {found} pages",
        t0.elapsed().as_secs_f64() * 1e6
    );
    let mut v = Vec::new();
    for _ in 0..300 {
        write_planes();
        let t0 = Instant::now();
        heap.harvest_writes();
        v.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let median = stats("tiers: hot planes only", v);
    let mut sw = Vec::new();
    for _ in 0..100 {
        write_planes();
        let t0 = Instant::now();
        heap.sweep_cold();
        sw.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    sw.sort_by(|a, b| a.partial_cmp(b).unwrap());
    eprintln!(
        "the sweep (all 361 textures, 659 MB), on its own thread in the game: median {:.1} us, max {:.1} us",
        sw[sw.len() / 2],
        sw[sw.len() - 1]
    );
    let (k, held) = heap.class_harvest(SourceClass::TitleWatched);
    eprintln!(
        "totals ({held} runs): {} passes, {} kernel calls, {} MB read, {} pages (+{} between textures), title thread {} us / {} us longest",
        k.calls,
        k.asked,
        k.scanned_bytes >> 20,
        k.pages,
        k.outside_pages,
        k.total_us,
        k.max_us
    );
    // The bound the fix is for: under 100 us an Execute at 1123's shape.
    assert!(median < 100.0, "median {median:.1} us");
}

/// The real OS: a texture range inside a `MEM_WRITE_WATCH` reservation, the
/// CPU writes inside and outside it; the harvest finds the first only and
/// leaves the other page's bit set. A reservation made without the watch is
/// refused by the real `GetWriteWatch`, dropped and counted, with no error.
#[test]
fn m20a_a_real_write_watched_class_a_reservation_reports_only_the_texture_range() {
    let (arenas, card) = attached();
    let space = vk_heap::WinSpace;
    let reserve = |len: u64, watch: bool| {
        let at = space
            .reserve(len, vk_heap::REGION_LOWEST, vk_heap::REGION_HIGHEST, watch)
            .expect("address space");
        assert!(space.commit(at, len));
        arenas.on_reserved(at as usize, len as usize, A_PROTECT, A_COMMIT);
        arenas.on_committed(at as usize, len as usize);
        at
    };
    let len = 2 * MIB;
    let at = reserve(len, true);
    let later = Arc::new(FakeLater::default());
    let heap = Heap::with_config(
        arenas.clone(),
        Arc::new(vk_heap::WinSpace),
        later,
        vk_heap::Config::default(),
    );
    // The texture: pages 4..7 of the reservation.
    let tex = at + 4 * 4096;
    assert_eq!(
        heap.register_texture(1, tex, 3 * 4096),
        SourceClass::TitleWatched
    );
    card.engine()
        .textures
        .watch(tex_id(1), Range::new(tex, 3 * 4096));
    let p = at as *mut u8;
    // SAFETY: committed memory of ours, 2 MiB.
    unsafe {
        p.add(5 * 4096 + 7).write_volatile(1); // inside
        p.add(6 * 4096).write_volatile(2); // inside, next page
        p.add(20 * 4096).write_volatile(3); // outside every texture
    }
    assert_eq!(heap.harvest_writes(), 2, "the two pages in the texture");
    let plan = card.engine().begin_submission(1, &[]);
    assert_eq!(
        plan.dirty_textures,
        vec![(tex_id(1), Range::new(at + 5 * 4096, 2 * 4096))]
    );
    assert_eq!(heap.harvest_writes(), 0, "reset over the texture's range");
    // The page outside was not read, so its bit is still set.
    let mut left = Vec::new();
    assert!(space.take_dirty(at, len, &mut left));
    assert_eq!(left, vec![(at + 20 * 4096, 4096)]);

    // The real probe, one `GetWriteWatch` call: a reservation made without
    // `MEM_WRITE_WATCH` (ERROR_INVALID_PARAMETER) is a class of its own, its
    // range is never read, and the probe reset nothing.
    assert!(space.is_watched(at));
    let plain = reserve(len, false);
    assert!(!space.is_watched(plain));
    assert_eq!(
        heap.register_texture(2, plain + 4096, 4096),
        SourceClass::TitleUnwatched
    );
    // SAFETY: committed memory of ours, 2 MiB.
    unsafe { (at as *mut u8).add(8 * 4096).write_volatile(9) };
    assert!(space.is_watched(at), "asking resets nothing");
    let mut left = Vec::new();
    assert!(space.take_dirty(at, len, &mut left));
    assert!(left.contains(&(at + 8 * 4096, 4096)), "{left:x?}");
    heap.harvest_writes();
    let (k, held) = heap.class_harvest(SourceClass::TitleWatched);
    assert_eq!((k.refused, held), (0, 1), "no refusal: never asked");
}
