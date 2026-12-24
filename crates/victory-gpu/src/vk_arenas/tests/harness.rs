//! The fake card, and what xmem tells the glue in these tests.

use super::*;

pub(super) const MIB: u64 = 1 << 20;
pub(super) const GIB: u64 = 1 << 30;

// The title's bits, as `title_memory_reserved` gets them (watch.rs tests,
// victory-hle xmem.rs).
/// A 64 KiB-page placeholder: PAGES_64K, MEM_RESERVE, no MEM_COMMIT.
pub(super) const PLACEHOLDER: u32 = 0x2040_2000;
pub(super) const PLACEHOLDER_PROTECT: u32 = 0x404;
pub(super) const RING_PROTECT: u32 = 0x8404;
/// Class A: cached private memory (0x2004), reserved and committed at once.
pub(super) const A_PROTECT: u32 = 0x2004;
pub(super) const A_COMMIT: u32 = 0x3000;
/// Class A reserved only; the commits come later.
pub(super) const A_RESERVE: u32 = 0x2000;
/// Class C: write-combined (0x400), 2 MiB pages, reserved and committed.
pub(super) const C_PROTECT: u32 = 0x2404;
pub(super) const C_KIND: u32 = 0x2000_3000;

/// Class A addresses (below the pool window).
pub(super) const A: u64 = 0x2_0000_0000;
pub(super) const A2: u64 = 0x3_0000_0000;
/// Placeholders (in the pool window).
pub(super) const P: u64 = PLACEHOLDER_FLOOR + 0x4000_0000;
/// The pool arena's fake device address, and the epoch the fake reports.
pub(super) const SPARSE_ADDR: u64 = 0x7000_0000_0000;
pub(super) const EPOCH: GpuEpoch = GpuEpoch([7, 8, 9]);

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Op {
    Target { len: u64, lowest: u64, highest: u64 },
    Import { arena: ArenaId, at: u64, len: u64 },
    PlaceBar { arena: ArenaId, at: u64, len: u64 },
    AddArena(ArenaId),
    RemoveArena(ArenaId),
    Retire { handle: u64, last: GpuEpoch },
}

/// The card the glue talks to, without a card.
pub(super) struct FakeCard {
    pub(super) engine: Arc<Engine>,
    log: Mutex<Vec<Op>>,
    /// Like `Backend::addr`: the snapshot the resolver works on.
    pub(super) addr: RwLock<Arc<AddrTable>>,
    pub(super) resolver: Resolver,
    /// Arena ids that have a Vulkan object now (the pool arena excluded).
    pub(super) registered: Mutex<HashMap<ArenaId, ArenaVk>>,
    import_delay: Mutex<Duration>,
    pub(super) fail_import: AtomicBool,
    pub(super) fail_bar: AtomicBool,
    pub(super) no_target: AtomicBool,
    /// `import_ring_vram` makes the ring's VRAM copy (else: refused).
    pub(super) ring_vram: AtomicBool,
    next_handle: AtomicU64,
    /// `remove_arena` calls for an arena with no object (the real one errs).
    pub(super) remove_errors: AtomicU64,
    pub(super) hooked: AtomicBool,
    /// The glue under test, for the lock probe.
    probe: Mutex<std::sync::Weak<Arenas>>,
    /// Calls that take the submitter's lock in the real card (`latest_epoch`,
    /// `retire`) made while the glue's state lock was held.
    pub(super) lock_violations: AtomicU64,
    pub(super) epoch_calls: AtomicU64,
    /// `target` finds nothing in a window that starts below this.
    pub(super) target_floor: AtomicU64,
    /// `defer`red closures with their epochs, run by [`FakeCard::pass`].
    deferred: Mutex<Vec<(GpuEpoch, Box<dyn FnOnce() + Send>)>>,
}

impl FakeCard {
    pub(super) fn new() -> Arc<FakeCard> {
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
            ring_vram: AtomicBool::new(false),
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
    pub(super) fn pass(&self) -> usize {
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

    pub(super) fn push(&self, op: Op) {
        self.log.lock().unwrap().push(op);
    }

    pub(super) fn ops(&self) -> Vec<Op> {
        self.log.lock().unwrap().clone()
    }

    pub(super) fn imports(&self) -> Vec<(ArenaId, u64, u64)> {
        self.ops()
            .into_iter()
            .filter_map(|o| match o {
                Op::Import { arena, at, len } => Some((arena, at, len)),
                _ => None,
            })
            .collect()
    }

    pub(super) fn bars(&self) -> Vec<(ArenaId, u64, u64)> {
        self.ops()
            .into_iter()
            .filter_map(|o| match o {
                Op::PlaceBar { arena, at, len } => Some((arena, at, len)),
                _ => None,
            })
            .collect()
    }

    pub(super) fn count(&self, f: impl Fn(&Op) -> bool) -> usize {
        self.ops().iter().filter(|o| f(o)).count()
    }

    /// The handles `Retire` was called with, with their epochs.
    pub(super) fn retired(&self) -> Vec<(u64, GpuEpoch)> {
        self.ops()
            .into_iter()
            .filter_map(|o| match o {
                Op::Retire { handle, last } => Some((handle, last)),
                _ => None,
            })
            .collect()
    }

    pub(super) fn set_import_delay(&self, d: Duration) {
        *self.import_delay.lock().unwrap() = d;
    }

    /// `Backend::addr`: the table over the engine's current ranges.
    pub(super) fn snap(&self) -> Arc<AddrTable> {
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
    pub(super) fn resolve(&self, addr: u64, len: u64) -> Result<Resolved, Miss> {
        let mut snap = self.snap();
        self.resolver.resolve(&mut snap, addr, Some(len))
    }

    /// The same, with no hook: what the table alone says.
    pub(super) fn resolve_plain(&self, addr: u64, len: u64) -> Result<Resolved, Miss> {
        self.snap().resolve(addr, len)
    }

    pub(super) fn lookup(&self, addr: u64) -> Option<(Range, Home)> {
        self.engine.ranges().lookup(addr)
    }

    pub(super) fn registered_ids(&self) -> Vec<ArenaId> {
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
    fn import_ring_vram(
        &self,
        _arena: ArenaId,
        _at: u64,
        len: u64,
    ) -> Result<(Made, ash::vk::Buffer, ash::vk::Buffer), String> {
        if !self.ring_vram.load(Relaxed) {
            return Err("fake: no VRAM copy of the ring".into());
        }
        Ok((self.made(len), Default::default(), Default::default()))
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
pub(super) fn attached() -> (Arc<Arenas>, Arc<FakeCard>) {
    let card = FakeCard::new();
    let arenas = Arc::new(Arenas::new());
    *card.probe.lock().unwrap() = Arc::downgrade(&arenas);
    arenas.attach(card.clone());
    (arenas, card)
}

/// What xmem tells the glue for a class A reservation committed at once.
pub(super) fn reserve_committed(a: &Arenas, at: u64, len: u64) {
    a.on_reserved(at as usize, len as usize, A_PROTECT, A_COMMIT);
    a.on_committed(at as usize, len as usize);
}

pub(super) fn reserve_placeholder(a: &Arenas, at: u64, len: u64) {
    a.on_reserved(at as usize, len as usize, PLACEHOLDER_PROTECT, PLACEHOLDER);
}

pub(super) fn section_home(at: u64) -> Home {
    Home {
        class: Class::Section,
        kind: Kind::CardOnly,
        arena: SPARSE_ARENA,
        offset: at - POOL_BASE,
    }
}

/// Every arena with a Vulkan object (the pool's excepted) is the arena of
/// the home at one of `probes`: reuse leaves no object behind.
pub(super) fn assert_no_stale_arenas(card: &FakeCard, probes: &[u64]) {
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
