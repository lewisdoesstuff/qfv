//! vk-mem's stand-in for xmem, for rung 0.5: the memory half's inputs played
//! against the **real** [`Backend`] (`Backend::new`, the engine inside it,
//! `MemRelease`, `CopyBack`, `HostImport` through `add_arena` or the resolver's
//! unbound hook), with test-owned memory.
//!
//! What xmem would register, and what this registers instead:
//! - **Page bytes** ([`PageBytes`]): one 64 KiB host buffer per physical page
//!   (the M11 `FakeBytes` pattern). The backend reads fills and pushes, and
//!   writes copy-backs, only through them.
//! - **A protector** ([`Protector`]) that records each unit's protection, so
//!   guards arm and the fixture's CPU accesses fault the way a title thread's
//!   would: a write to a write-guarded unit, or any touch of a no-access
//!   (card-owned) page, goes into the real `Engine::on_touch` and so the real
//!   fetch and `CopyBack` path ([`Fixture::cpu_touch`], [`Fixture::cpu_write`]).
//! - **Class B**: `pages` physical pages, each homed in the pool window
//!   (`Home { Section, CardOnly, SPARSE_ARENA, offset: va - POOL_BASE }`) and
//!   mapped at two title addresses (aliases 0 and 1), by `Engine::map`. Alias
//!   0 runs up in page order, alias 1 down, so page `i` is not at the same
//!   place in both.
//! - **Class A**: one host reservation (64 KiB aligned, so 4 KiB aligned too),
//!   homed `InPlace`/`PcCached`, imported eagerly (`HostImport::new` and
//!   `Backend::add_arena`) or when first resolved ([`ClassAMode::Lazy`]:
//!   `Resolver::set_hook`, the arena glue's path).
//!
//! **One backend per process.** The sparse pool's pre-touch costs ~56 s on
//! the Windows 5070 Ti (with VVL on; measured 12-02) and ~240 s on t3's 3070 Ti,
//! and the engine's registrations (page
//! bytes, protector, copy-back) are set once, so the first [`Fixture`] makes
//! the process's one `Backend` (leaked, as victory-gpu's tests do) and every
//! later fixture shares it. Fixtures run one at a time (a lock held for a
//! fixture's life); each gets its own section, its own 1 GiB-aligned window of
//! title addresses and its own arena, and removes them again on drop. The
//! counters ([`Fixture::homeless`], [`Fixture::mem_counters`],
//! [`Fixture::resolve_stats`]) count **since the fixture was made**.
//!
//! **The release hook is the fixture's.** `MemRelease` is moved into the
//! submitter and is not reachable from `Backend`, so [`Fixture::mem_counters`]
//! adds up each release's `Prepared::counters` in the backend's one release
//! hook (the same numbers `MemRelease::counters` adds up). A test that needs
//! the glue's release hook itself chains it with [`Fixture::set_release_hook`].
//!
//! Card use only through gpu-test.sh (`VICTORY_GPU_LOCK=1`); without it
//! [`Fixture::for_test`] returns `None`.

#![allow(dead_code)]

use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use ash::vk;
use victory_mem::engine::{PageBytes, Protector};
use victory_mem::guard::{GuardOp, Protect, Touch, UNIT, UNITS};
use victory_mem::{ArenaId, Class, GpuEpoch, Home, Kind, PAGE, PhysPage, Range, SectionId};

use crate::addr::{AddrTable, ArenaVk, Miss, ResolveStats, Resolved};
use crate::backend::{Backend, Config, SPARSE_ARENA};
use crate::list::Recorder;
use crate::mem::host_import::HostImport;
use crate::mem::release::{MemCounters, Prepared};
use crate::mem::sparse::{POOL_BASE, POOL_SIZE};
use crate::platform::{HostAlloc, host_alloc, host_free};
use crate::submit::QueueKind;

pub(crate) use crate::mem::release::tests::{pattern, same};

/// One second, for waits.
pub(crate) const SECOND: u64 = 1_000_000_000;
/// The backend's staging ring: bytes per slab, slabs per direction (the
/// release tests' `RING`: small, so a wrap is cheap to reach).
pub(crate) const RING_SLAB: u64 = 1 << 20;
pub(crate) const RING_SLABS: u32 = 4;
/// Class B pages one fixture can have (alias windows are 512 MiB).
pub(crate) const MAX_PAGES: u32 = 8192;
/// Fixtures one process can have (windows of title addresses in the pool).
const MAX_FIXTURES: u32 = 40;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

// ---- what xmem registers --------------------------------------------------

/// The host bytes of every class B page of every fixture. A page with no
/// buffer is a page whose section is gone.
#[derive(Default)]
struct Host {
    pages: Mutex<HashMap<PhysPage, Box<[u8]>>>,
}

impl Host {
    fn put(&self, page: PhysPage, bytes: Vec<u8>) {
        assert_eq!(bytes.len() as u64, PAGE);
        lock(&self.pages).insert(page, bytes.into_boxed_slice());
    }

    fn patch(&self, page: PhysPage, offset: usize, bytes: &[u8]) {
        let mut m = lock(&self.pages);
        m.get_mut(&page).expect("page has bytes")[offset..offset + bytes.len()]
            .copy_from_slice(bytes);
    }

    fn get(&self, page: PhysPage, offset: usize, len: usize) -> Vec<u8> {
        lock(&self.pages)[&page][offset..offset + len].to_vec()
    }

    fn gone(&self, section: SectionId) {
        lock(&self.pages).retain(|p, _| p.section != section);
    }
}

struct HostBytes(Arc<Host>);

impl PageBytes for HostBytes {
    fn with(&self, pages: &[PhysPage], f: &mut dyn FnMut(&[Option<NonNull<u8>>])) {
        // The pointers are taken under the lock and used after it, as xmem's
        // section views are (the buffers are never moved or freed meanwhile).
        let ptrs: Vec<Option<NonNull<u8>>> = {
            let mut m = lock(&self.0.pages);
            pages
                .iter()
                .map(|p| m.get_mut(p).and_then(|b| NonNull::new(b.as_mut_ptr())))
                .collect()
        };
        f(&ptrs);
    }

    fn read(&self, page: PhysPage, offset: usize, out: &mut [u8]) -> bool {
        match lock(&self.0.pages).get(&page) {
            Some(b) => {
                out.copy_from_slice(&b[offset..offset + out.len()]);
                true
            }
            None => false,
        }
    }
}

/// Each unit's protection as the engine last set it (no entry: never armed,
/// so open), and how many times the engine called the protector.
#[derive(Default)]
struct Prot {
    state: Mutex<HashMap<PhysPage, [Protect; UNITS as usize]>>,
    calls: AtomicU64,
}

impl Prot {
    fn unit(&self, page: PhysPage, unit: u32) -> Protect {
        lock(&self.state)
            .get(&page)
            .map_or(Protect::Open, |s| s[unit as usize])
    }
}

struct Protects(Arc<Prot>);

impl Protector for Protects {
    fn protect(&self, ops: &[GuardOp]) {
        // Called with the engine's protect lock held: only this table's lock
        // is taken here, never anything of the engine's.
        self.0.calls.fetch_add(1, Ordering::Relaxed);
        let mut m = lock(&self.0.state);
        for op in ops {
            let s = m.entry(op.page).or_insert([Protect::Open; UNITS as usize]);
            for u in 0..UNITS {
                if op.units >> u & 1 == 1 {
                    s[u as usize] = op.to;
                }
            }
        }
    }
}

// ---- the process's one backend ---------------------------------------------

/// A class A reservation waiting to be imported (lazy) or imported.
struct ClassAEntry {
    /// The reservation, as an address (a `HostAlloc` isn't `Send`).
    ptr: usize,
    len: u64,
    bound: Option<(HostImport, ArenaVk)>,
}

type ExtraHook = Arc<dyn Fn(&ash::Device, vk::CommandBuffer, &mut Prepared) + Send + Sync>;

struct Shared {
    backend: &'static Backend,
    cfg: Config,
    host: Arc<Host>,
    prot: Arc<Prot>,
    /// Every release's counters, added up by the release hook.
    totals: Mutex<MemCounters>,
    extra_hook: Mutex<Option<ExtraHook>>,
    class_a: Mutex<HashMap<ArenaId, ClassAEntry>>,
    next_slot: AtomicU32,
    frame: AtomicU32,
    /// Held for a fixture's life.
    serial: Mutex<()>,
}

static SHARED: OnceLock<Shared> = OnceLock::new();

fn shared() -> &'static Shared {
    SHARED.get_or_init(build)
}

fn gpu_lock() -> bool {
    match std::env::var_os("VICTORY_GPU_LOCK") {
        Some(v) => v == "1",
        None => !std::path::Path::new(r"D:\src\victory-notes\tools\runq").exists(),
    }
}

fn build() -> Shared {
    let dir = std::env::temp_dir().join(format!("vk-rung05-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("cache dir");
    let cfg = Config {
        vvl: std::env::var_os("VICTORY_VK_VVL").is_some_and(|v| v == "1"),
        heap_slots: crate::desc::TITLE_SLOTS,
        sampler_slots: 4096,
        compile_threads: 1,
        cache_dir: dir,
        staging_slab: RING_SLAB,
        staging_slabs: RING_SLABS,
        fence_slots: 64,
        device_extra: Default::default(),
        hdr: None,
    };
    let backend: &'static Backend = Box::leak(Box::new(
        Backend::new(&cfg).unwrap_or_else(|e| panic!("Backend::new: {e}")),
    ));
    let host = Arc::new(Host::default());
    let prot = Arc::new(Prot::default());
    // What xmem attaches (once, before the first release).
    backend
        .engine
        .set_page_bytes(Box::new(HostBytes(host.clone())));
    backend
        .engine
        .set_protector(Box::new(Protects(prot.clone())));
    // The arena glue's unbound hook (lazy class A).
    assert!(backend.resolver.set_hook(Box::new(bind_class_a)));
    // The release hook: the counters, then the test's own hook, if any.
    assert!(backend.set_release_hook(Box::new(|d, cb, p| {
        let s = shared();
        add(&mut lock(&s.totals), &p.counters);
        let extra = lock(&s.extra_hook).clone();
        if let Some(h) = extra {
            h(d, cb, p);
        }
    })));
    Shared {
        backend,
        cfg,
        host,
        prot,
        totals: Mutex::new(MemCounters::default()),
        extra_hook: Mutex::new(None),
        class_a: Mutex::new(HashMap::new()),
        next_slot: AtomicU32::new(0),
        frame: AtomicU32::new(0),
        serial: Mutex::new(()),
    }
}

/// Makes arena `id`'s Vulkan object (`HostImport::new`), publishes it
/// (`Backend::add_arena`) and returns it; idempotent. The resolver's hook, and
/// the eager path.
fn bind_class_a(id: ArenaId) -> Option<ArenaVk> {
    let s = shared();
    let mut map = lock(&s.class_a);
    let e = map.get_mut(&id)?;
    if let Some((_, vk)) = &e.bound {
        return Some(*vk);
    }
    match HostImport::new(&s.backend.dev, id, e.ptr as *mut u8, e.len) {
        Ok(imp) => {
            let vk = ArenaVk {
                buffer: imp.buffer,
                address: imp.address,
                size: e.len,
            };
            s.backend.add_arena(id, vk);
            e.bound = Some((imp, vk));
            Some(vk)
        }
        Err(err) => {
            eprintln!("rung05 fixture: host import of arena {}: {err}", id.0);
            None
        }
    }
}

fn add(a: &mut MemCounters, b: &MemCounters) {
    a.backed_pages += b.backed_pages;
    a.filled_bytes += b.filled_bytes;
    a.pushed_bytes += b.pushed_bytes;
    a.unchanged_bytes += b.unchanged_bytes;
    a.refused_runs += b.refused_runs;
    a.homeless_writes += b.homeless_writes;
    a.unmapped_named += b.unmapped_named;
    a.gone_pages += b.gone_pages;
    a.overflow_bytes += b.overflow_bytes;
    a.binds += b.binds;
}

fn sub(a: &MemCounters, b: &MemCounters) -> MemCounters {
    MemCounters {
        backed_pages: a.backed_pages - b.backed_pages,
        filled_bytes: a.filled_bytes - b.filled_bytes,
        pushed_bytes: a.pushed_bytes - b.pushed_bytes,
        unchanged_bytes: a.unchanged_bytes - b.unchanged_bytes,
        refused_runs: a.refused_runs - b.refused_runs,
        homeless_writes: a.homeless_writes - b.homeless_writes,
        unmapped_named: a.unmapped_named - b.unmapped_named,
        gone_pages: a.gone_pages - b.gone_pages,
        overflow_bytes: a.overflow_bytes - b.overflow_bytes,
        binds: a.binds - b.binds,
    }
}

fn sub_stats(a: ResolveStats, b: ResolveStats) -> ResolveStats {
    ResolveStats {
        homeless: a.homeless - b.homeless,
        straddles: a.straddles - b.straddles,
        unbound: a.unbound - b.unbound,
        bound: a.bound - b.bound,
    }
}

// ---- the fixture -------------------------------------------------------------

/// How class A reaches the card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ClassAMode {
    /// `HostImport::new` and `Backend::add_arena` when the fixture is made.
    Eager,
    /// Registered as a home only; the first `resolve` of it binds it through
    /// the resolver's unbound hook (`ResolveStats::bound` counts it).
    Lazy,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Options {
    /// Class B physical pages (each mapped at two addresses).
    pub pages: u32,
    /// Class A bytes (0: none); rounded up to 64 KiB.
    pub class_a_bytes: usize,
    pub class_a: ClassAMode,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            pages: 4,
            class_a_bytes: 64 << 10,
            class_a: ClassAMode::Eager,
        }
    }
}

/// A CPU touch's result: the touches the engine answered (empty: nothing
/// faulted, so the engine was never called) and the bytes the CPU then sees.
#[derive(Debug)]
pub(crate) struct Touched {
    pub touches: Vec<Touch>,
    pub bytes: Vec<u8>,
}

impl Touched {
    /// Whether some touch ran a copy-back (or waited for one).
    pub fn fetched(&self) -> bool {
        self.touches
            .iter()
            .any(|t| matches!(t, Touch::Fetch(_) | Touch::Wait(_)))
    }
}

struct ClassA {
    ptr: usize,
    len: usize,
    arena: ArenaId,
}

pub(crate) struct Fixture {
    s: &'static Shared,
    _serial: MutexGuard<'static, ()>,
    opts: Options,
    section: SectionId,
    /// Title address of page 0 in alias 0 (page `i` at `+ i * PAGE`) and of
    /// the last page in alias 1 (page `i` at `base[1] + (pages - 1 - i) * PAGE`).
    base: [u64; 2],
    class_a: Option<ClassA>,
    start_resolve: ResolveStats,
    start_mem: MemCounters,
}

impl Fixture {
    /// The fixture, or `None` without the GPU lock (the test prints that it
    /// skipped and returns). The first call in a process makes the backend.
    pub fn for_test(opts: Options) -> Option<Fixture> {
        if !gpu_lock() {
            eprintln!("SKIPPED (no GPU lock): a vk_gpu test opens the card");
            return None;
        }
        assert!(
            opts.pages >= 1 && opts.pages <= MAX_PAGES,
            "pages: 1..={MAX_PAGES}"
        );
        let s = shared();
        let serial = lock(&s.serial);
        let slot = s.next_slot.fetch_add(1, Ordering::Relaxed);
        assert!(slot < MAX_FIXTURES, "too many fixtures in one process");
        let section = SectionId(1000 + slot);
        let base0 = POOL_BASE + ((64 + u64::from(slot)) << 30);
        let base1 = base0 + (1 << 29);
        let engine = &s.backend.engine;

        // Class B: bytes, homes, then the maps (xmem's order: the homes are
        // the placeholders, the maps are the views).
        for i in 0..opts.pages {
            s.host
                .put(PhysPage { section, page: i }, vec![0; PAGE as usize]);
        }
        let mut f = Fixture {
            s,
            _serial: serial,
            opts,
            section,
            base: [base0, base1],
            class_a: None,
            start_resolve: s.backend.resolver.stats(),
            start_mem: *lock(&s.totals),
        };
        engine.edit_ranges(|t| {
            for i in 0..opts.pages {
                for a in 0..2 {
                    let va = f.alias(i, a);
                    t.insert(
                        Range::new(va, PAGE),
                        Home {
                            class: Class::Section,
                            kind: Kind::CardOnly,
                            arena: SPARSE_ARENA,
                            offset: va - POOL_BASE,
                        },
                    )
                    .expect("class B home");
                }
            }
        });
        for i in 0..opts.pages {
            for a in 0..2 {
                assert_eq!(engine.map(f.alias(i, a), f.phys(i)), None);
            }
        }

        // Class A.
        if opts.class_a_bytes > 0 {
            // A reservation that is not inside the pool window (a Windows
            // allocation can land there); keep the misses until one fits.
            let mut misses: Vec<HostAlloc> = Vec::new();
            let a = loop {
                let a = host_alloc(opts.class_a_bytes, false).expect("host_alloc");
                let at = a.ptr as u64;
                #[allow(clippy::absurd_extreme_comparisons)]
                if at + a.len as u64 <= POOL_BASE || at >= POOL_BASE + POOL_SIZE {
                    break a;
                }
                misses.push(a);
                assert!(misses.len() < 32, "no reservation outside the pool window");
            };
            for m in misses {
                host_free(m);
            }
            assert_eq!(a.ptr as u64 % 4096, 0);
            let arena = ArenaId(0x7000_0000 + slot);
            lock(&s.class_a).insert(
                arena,
                ClassAEntry {
                    ptr: a.ptr as usize,
                    len: a.len as u64,
                    bound: None,
                },
            );
            engine.edit_ranges(|t| {
                t.insert(
                    Range::new(a.ptr as u64, a.len as u64),
                    Home {
                        class: Class::InPlace,
                        kind: Kind::PcCached,
                        arena,
                        offset: 0,
                    },
                )
                .expect("class A home");
            });
            f.class_a = Some(ClassA {
                ptr: a.ptr as usize,
                len: a.len,
                arena,
            });
            if opts.class_a == ClassAMode::Eager {
                bind_class_a(arena).expect("eager host import");
            }
        }
        Some(f)
    }

    pub fn backend(&self) -> &'static Backend {
        self.s.backend
    }

    pub fn engine(&self) -> &Arc<victory_mem::Engine> {
        &self.s.backend.engine
    }

    pub fn pages(&self) -> u32 {
        self.opts.pages
    }

    // ---- class B ----------------------------------------------------------------

    /// Physical page `i`.
    pub fn phys(&self, i: u32) -> PhysPage {
        assert!(i < self.opts.pages, "page {i} of {}", self.opts.pages);
        PhysPage {
            section: self.section,
            page: i,
        }
    }

    /// The title address of physical page `i` in alias `a` (0 or 1).
    pub fn alias(&self, i: u32, a: usize) -> u64 {
        assert!(i < self.opts.pages && a < 2, "page {i} alias {a}");
        match a {
            0 => self.base[0] + u64::from(i) * PAGE,
            _ => self.base[1] + u64::from(self.opts.pages - 1 - i) * PAGE,
        }
    }

    /// Both aliases' addresses of page `i`.
    pub fn aliases(&self, i: u32) -> [u64; 2] {
        [self.alias(i, 0), self.alias(i, 1)]
    }

    /// `[alias(i, a) + offset, + len)`: what a list names or writes.
    pub fn alias_range(&self, i: u32, a: usize, offset: u64, len: u64) -> Range {
        assert!(offset + len <= PAGE);
        Range::new(self.alias(i, a) + offset, len)
    }

    /// Replaces page `i`'s host bytes **without telling the engine** and
    /// without any fault: the title's bytes before the card names the page
    /// (the fill reads them), or a write the engine never heard of (a test
    /// of a missed write). After the page is backed use [`Fixture::cpu_write`].
    pub fn put_host(&self, i: u32, offset: usize, bytes: &[u8]) {
        self.s.host.patch(self.phys(i), offset, bytes);
    }

    /// What the page's host buffer holds now (no fault, no fetch: what xmem's
    /// section view shows).
    pub fn host_bytes(&self, i: u32, offset: usize, len: usize) -> Vec<u8> {
        self.s.host.get(self.phys(i), offset, len)
    }

    /// Unit `unit` of page `i`'s protection as the engine last set it
    /// (`Open` before it was ever armed).
    pub fn protection(&self, i: u32, unit: u32) -> Protect {
        self.s.prot.unit(self.phys(i), unit)
    }

    /// Times the engine called the protector (all fixtures).
    pub fn protector_calls(&self) -> u64 {
        self.s.prot.calls.load(Ordering::Relaxed)
    }

    /// Faults the way a title thread's access to `[offset, offset + len)` of
    /// page `i` would, then returns the bytes it sees. Each unit that would
    /// fault (no access: any touch; write-guarded: a write) goes into
    /// `Engine::on_touch(page, offset, write)` and its [`Touch`] is honoured:
    /// `Fetch` and `Wait` mean the page now holds the card's bytes, `Opened`
    /// that the write was logged; `Failed` panics. Nothing faulting: the engine
    /// is not called.
    pub fn cpu_touch(&self, i: u32, offset: usize, len: usize, write: bool) -> Touched {
        assert!(offset + len <= PAGE as usize);
        let page = self.phys(i);
        let engine = &self.s.backend.engine;
        let mut touches = Vec::new();
        let first = offset as u32 / UNIT;
        let last = (offset + len.max(1) - 1) as u32 / UNIT;
        for u in first..=last {
            // A fetch changes every unit's protection (write guard) and a
            // write then faults once more: at most no access -> write guard
            // -> open.
            for _ in 0..3 {
                let faults = match self.s.prot.unit(page, u) {
                    Protect::NoAccess => true,
                    Protect::WriteGuard => write,
                    Protect::Open => false,
                };
                if !faults {
                    break;
                }
                let at = (u * UNIT).max(offset as u32);
                let t = engine.on_touch(page, at, write);
                match t {
                    Touch::Failed => panic!("on_touch of page {i} unit {u} failed"),
                    // The fixture's table is what the engine protects: not
                    // ours means the engine does not guard it.
                    Touch::NotOurs => {
                        touches.push(t);
                        break;
                    }
                    _ => touches.push(t),
                }
            }
        }
        let bytes = self.s.host.get(page, offset, len);
        Touched { touches, bytes }
    }

    /// A title thread's store: faults as [`Fixture::cpu_touch`] with `write`,
    /// then puts `bytes` into the page's host buffer. Returns the touches.
    pub fn cpu_write(&self, i: u32, offset: usize, bytes: &[u8]) -> Vec<Touch> {
        let t = self.cpu_touch(i, offset, bytes.len(), true);
        self.s.host.patch(self.phys(i), offset, bytes);
        t.touches
    }

    /// A value wait's read of `len` bytes at page `i`'s alias `a` at
    /// `offset`: `Engine::read_for_wait` (a card-owned page is fetched first).
    /// `None`: not readable (the wait counts as met).
    pub fn read_for_wait(&self, i: u32, a: usize, offset: u64, len: usize) -> Option<Vec<u8>> {
        let mut out = vec![0u8; len];
        self.s
            .backend
            .engine
            .read_for_wait(self.alias(i, a) + offset, &mut out)
            .then_some(out)
    }

    // ---- class A ----------------------------------------------------------------

    fn class_a_ref(&self) -> &ClassA {
        self.class_a.as_ref().expect("this fixture has no class A")
    }

    /// The title address of class A (also its host address).
    pub fn class_a_addr(&self) -> u64 {
        self.class_a_ref().ptr as u64
    }

    pub fn class_a_len(&self) -> usize {
        self.class_a_ref().len
    }

    pub fn class_a_arena(&self) -> ArenaId {
        self.class_a_ref().arena
    }

    /// `[addr + offset, + len)` of class A.
    pub fn class_a_range(&self, offset: u64, len: u64) -> Range {
        assert!(offset + len <= self.class_a_len() as u64);
        Range::new(self.class_a_addr() + offset, len)
    }

    /// Whether class A's Vulkan object exists yet (always, when eager).
    pub fn class_a_bound(&self) -> bool {
        lock(&self.s.class_a)
            .get(&self.class_a_ref().arena)
            .is_some_and(|e| e.bound.is_some())
    }

    /// The title's own store into class A (plain memory).
    pub fn class_a_write(&self, offset: usize, bytes: &[u8]) {
        let a = self.class_a_ref();
        assert!(offset + bytes.len() <= a.len);
        // SAFETY: inside the reservation, which lives as long as `self`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                (a.ptr as *mut u8).add(offset),
                bytes.len(),
            )
        };
    }

    /// The title's own load from class A.
    pub fn class_a_read(&self, offset: usize, len: usize) -> Vec<u8> {
        let a = self.class_a_ref();
        assert!(offset + len <= a.len);
        let mut v = vec![0u8; len];
        // SAFETY: inside the reservation, which lives as long as `self`.
        unsafe {
            std::ptr::copy_nonoverlapping((a.ptr as *const u8).add(offset), v.as_mut_ptr(), len)
        };
        v
    }

    // ---- names --------------------------------------------------------------------

    /// The backend's address snapshot, as a recorder takes it at `begin`.
    pub fn snapshot(&self) -> Arc<AddrTable> {
        self.s.backend.addr()
    }

    /// `Backend::resolve` of `[addr, addr + len)` in `snap`.
    pub fn resolve(
        &self,
        snap: &mut Arc<AddrTable>,
        addr: u64,
        len: u64,
    ) -> Result<Resolved, Miss> {
        self.s.backend.resolve(snap, addr, Some(len))
    }

    /// Every title address a list of this fixture can name, with the length
    /// that resolves whole: both aliases of each class B page (`PAGE` bytes),
    /// then class A (its length).
    pub fn names(&self) -> Vec<(u64, u64)> {
        let mut v = Vec::new();
        for i in 0..self.opts.pages {
            for a in 0..2 {
                v.push((self.alias(i, a), PAGE));
            }
        }
        if let Some(a) = &self.class_a {
            v.push((a.ptr as u64, a.len as u64));
        }
        v
    }

    /// `Backend::resolve` of every [`Fixture::names`] entry in one fresh
    /// snapshot (the path P3 and P5 take).
    pub fn resolve_all(&self) -> Vec<(u64, Result<Resolved, Miss>)> {
        let mut snap = self.snapshot();
        self.names()
            .into_iter()
            .map(|(addr, len)| (addr, self.resolve(&mut snap, addr, len)))
            .collect()
    }

    // ---- accessors for the pass conditions ---------------------------------------

    /// Card-handed addresses with no home, since this fixture was made
    /// (`backend.resolver.stats().homeless`).
    pub fn homeless(&self) -> u64 {
        self.resolve_stats().homeless
    }

    /// The resolver's counters since this fixture was made.
    pub fn resolve_stats(&self) -> ResolveStats {
        sub_stats(self.s.backend.resolver.stats(), self.start_resolve)
    }

    /// The memory counters of every release since this fixture was made
    /// (`refused_runs`, `homeless_writes`, `unmapped_named`, `gone_pages`,
    /// `overflow_bytes`, ...).
    pub fn mem_counters(&self) -> MemCounters {
        sub(&lock(&self.s.totals), &self.start_mem)
    }

    /// The bytes an upload has to push to wrap the staging ring: slabs times
    /// slab bytes, plus one page.
    pub fn ring_wrap_bytes(&self) -> u64 {
        u64::from(self.s.cfg.staging_slabs) * self.s.cfg.staging_slab + PAGE
    }

    /// The backend's config (the ring, the fence slots).
    pub fn config(&self) -> &Config {
        &self.s.cfg
    }

    /// `Err` with the first messages if the validation layer reported an
    /// error since the last check (the backend's device shares the process's
    /// message counters with the kit's).
    pub fn vvl_check(&self) -> Result<(), String> {
        let (errors, _warnings, first) = crate::device::take_messages();
        if errors == 0 {
            Ok(())
        } else {
            Err(format!(
                "{errors} validation error(s):\n{}",
                first
                    .iter()
                    .filter(|m| m.starts_with("ERROR"))
                    .take(5)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join("\n")
            ))
        }
    }

    // ---- lists ----------------------------------------------------------------------

    /// A recorder on the backend's device, arenas, value writer and heaps.
    pub fn recorder(&self) -> Box<Recorder> {
        self.recorder_on(QueueKind::Graphics)
    }

    /// [`Self::recorder`] for a list executed on `queue` (Wave 17B: its
    /// family's command buffers, `Recorder::begin_on`).
    pub fn recorder_on(&self, queue: QueueKind) -> Box<Recorder> {
        let b = self.s.backend;
        Recorder::begin_on(
            &b.dev,
            &b.arenas,
            &b.writer,
            b.heap.addrs(&b.samplers),
            queue,
        )
        .expect("Recorder::begin_on")
    }

    /// Finishes `rec` and submits it as one list on `queue`, in a new frame.
    pub fn submit(&self, queue: QueueKind, rec: Box<Recorder>) -> GpuEpoch {
        let list = rec.finish().expect("Recorder::finish");
        let frame = self.s.frame.fetch_add(1, Ordering::Relaxed) + 1;
        let b = self.s.backend;
        b.submit
            .submit(&b.dev, queue, vec![list], frame)
            .expect("Submitter::submit")
    }

    /// Finishes each recorder and submits them together on `queue`, in one
    /// new frame and in the order given (one `Submitter::submit` call, as a
    /// title's `ExecuteCommandLists` of several lists). For a graphics list and
    /// a compute list, call [`Fixture::submit`] once per queue, or
    /// `backend().submit.submit` directly with this fixture's frame counter
    /// ([`Fixture::next_frame`]).
    pub fn submit_lists(&self, queue: QueueKind, recs: Vec<Box<Recorder>>) -> GpuEpoch {
        let lists: Vec<_> = recs
            .into_iter()
            .map(|r| r.finish().expect("Recorder::finish"))
            .collect();
        let b = self.s.backend;
        b.submit
            .submit(&b.dev, queue, lists, self.next_frame())
            .expect("Submitter::submit")
    }

    /// The next frame number (1, 2, ...; one counter for the process).
    pub fn next_frame(&self) -> u32 {
        self.s.frame.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Waits (10 s) for `epoch` on every queue.
    pub fn wait(&self, epoch: GpuEpoch) {
        let b = self.s.backend;
        let h = b.submit.handle();
        if !h.wait_epoch(epoch, 10 * SECOND).expect("wait_epoch") {
            // What each timeline reached and what was handed (a card-side
            // wait on a value nobody signals shows as completed < handed).
            let done: Vec<_> = [QueueKind::Graphics, QueueKind::Compute, QueueKind::Transfer]
                .iter()
                .map(|&q| b.submit.timeline(q).completed(&b.dev))
                .collect();
            panic!(
                "epoch {epoch:?} not reached in 10 s: completed {done:?}, handed {:?}, stats {:?}",
                h.submitted(),
                b.submit.stats()
            );
        }
    }

    /// Chains a release hook after the fixture's own (replaces an earlier
    /// one). The backend's hook slot is the fixture's, which sets it once.
    pub fn set_release_hook(
        &self,
        f: impl Fn(&ash::Device, vk::CommandBuffer, &mut Prepared) + Send + Sync + 'static,
    ) {
        *lock(&self.s.extra_hook) = Some(Arc::new(f));
    }

    /// A host-visible, host-coherent buffer on the backend's device (test
    /// data in, read-back out). Free it with [`Fixture::free_buf`] once the
    /// card is done.
    pub fn host_buf(&self, len: u64, usage: vk::BufferUsageFlags) -> crate::device::Buf {
        self.s
            .backend
            .dev
            .buffer(
                len,
                usage,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .expect("host buffer")
    }

    pub fn free_buf(&self, b: &crate::device::Buf) {
        self.s.backend.dev.free(b);
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let s = self.s;
        // The card is done with this fixture's memory first (bounded, also
        // when a failed assertion is unwinding).
        let h = s.backend.submit.handle();
        let _ = h.wait_epoch(h.submitted(), 10 * SECOND);
        let engine = &s.backend.engine;
        let mut ranges = Vec::new();
        for i in 0..self.opts.pages {
            for a in 0..2 {
                let va = self.alias(i, a);
                engine.unmap(va);
                ranges.push(Range::new(va, PAGE));
            }
        }
        if let Some(a) = &self.class_a {
            ranges.push(Range::new(a.ptr as u64, a.len as u64));
        }
        engine.edit_ranges(|t| {
            for r in &ranges {
                t.remove(*r);
            }
        });
        // The backing returns to the pool through the next release's plan.
        engine.drop_section(self.section);
        s.host.gone(self.section);
        if let Some(a) = self.class_a.take() {
            if let Some(e) = lock(&s.class_a).remove(&a.arena)
                && let Some((imp, _)) = e.bound
            {
                let _ = s.backend.remove_arena(a.arena);
                imp.destroy(&s.backend.dev);
            }
            host_free(HostAlloc {
                ptr: a.ptr as *mut u8,
                len: a.len,
                write_watch: false,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_gpu_rung05_fixture_names_resolve() {
        // Item 4: every name a list of vk-lead's can carry (both aliases of
        // each class B page, and class A) goes through `Backend::resolve` on
        // the snapshot path, with no miss; lazy class A binds once through the
        // hook, eager class A is bound before.
        for mode in [ClassAMode::Eager, ClassAMode::Lazy] {
            let Some(f) = Fixture::for_test(Options {
                pages: 6,
                class_a_bytes: 256 << 10,
                class_a: mode,
            }) else {
                return;
            };
            assert_eq!(f.class_a_bound(), mode == ClassAMode::Eager);
            let pool = lock(&f.backend().sparse).address;
            let all = f.resolve_all();
            assert_eq!(all.len(), 6 * 2 + 1);
            for (addr, r) in &all {
                let r = r.unwrap_or_else(|m| panic!("{addr:#x} missed: {m:?}"));
                assert_ne!(r.address, 0);
                #[allow(clippy::absurd_extreme_comparisons)]
                if *addr >= POOL_BASE && *addr < POOL_BASE + POOL_SIZE {
                    assert_eq!(r.arena, SPARSE_ARENA);
                    assert_eq!(r.offset, addr - POOL_BASE);
                    assert_eq!(r.address, pool + r.offset);
                    assert_eq!(r.room, PAGE);
                } else {
                    assert_eq!(*addr, f.class_a_addr());
                    assert_eq!(r.arena, f.class_a_arena());
                    assert_eq!(r.offset, 0);
                    assert_eq!(r.room, f.class_a_len() as u64);
                }
            }
            // The two aliases of one page are two names, one page.
            for i in 0..6 {
                let [a0, a1] = f.aliases(i);
                assert_ne!(a0, a1);
                assert_eq!(f.engine().pages.phys_at(a0), Some(f.phys(i)));
                assert_eq!(f.engine().pages.phys_at(a1), Some(f.phys(i)));
            }
            // A range past the home is a straddle, never a silent success.
            let mut snap = f.snapshot();
            assert!(matches!(
                f.resolve(&mut snap, f.alias(0, 0), PAGE + 1),
                Err(Miss::Straddles(_))
            ));
            let st = f.resolve_stats();
            assert_eq!(st.bound, u64::from(mode == ClassAMode::Lazy));
            assert_eq!((st.homeless, st.unbound), (0, 0));
            assert_eq!(st.straddles, 1, "only the one probe above");
            assert_eq!(f.homeless(), 0);
            assert!(f.class_a_bound());
            f.vvl_check().unwrap();
        }
    }

    #[test]
    fn vk_gpu_rung05_fixture_smoke() {
        // The whole memory path once, with the simplest lists the recorder
        // offers (buffer copies, with the title ranges named, so the real
        // `Engine::begin_submission` / `MemRelease` / `end_submission` run):
        // fill, a card write, a CPU touch of a card-written page (copy-back),
        // the value-wait read, and class A in place.
        let Some(f) = Fixture::for_test(Options::default()) else {
            return;
        };
        let dev = &f.backend().dev;
        let src_usage = vk::BufferUsageFlags::TRANSFER_SRC;
        let dst_usage = vk::BufferUsageFlags::TRANSFER_DST;
        assert_eq!(
            f.ring_wrap_bytes(),
            u64::from(RING_SLABS) * RING_SLAB + PAGE
        );

        // 1. The title's bytes, in the host buffers (nothing is backed yet).
        for i in 0..4 {
            f.put_host(i, 0, &pattern(1 + i as u8, PAGE as usize));
        }

        // 2. A list names both aliases of page 0: the card's copy of the page
        //    (filled from the host buffer at the first release) matches, from
        //    either alias.
        let rb = f.host_buf(2 * PAGE, dst_usage);
        {
            let mut snap = f.snapshot();
            let a0 = f.resolve(&mut snap, f.alias(0, 0), PAGE).unwrap();
            let a1 = f.resolve(&mut snap, f.alias(0, 1), PAGE).unwrap();
            let mut rec = f.recorder();
            rec.note_named(f.alias_range(0, 0, 0, PAGE));
            rec.note_named(f.alias_range(0, 1, 0, PAGE));
            rec.copy_buffer((rb.buffer, 0), (a0.buffer, a0.offset), PAGE);
            rec.copy_buffer((rb.buffer, PAGE), (a1.buffer, a1.offset), PAGE);
            dev.host_read_barrier(rec.cb());
            f.wait(f.submit(QueueKind::Graphics, rec));
        }
        // SAFETY: mapped host-coherent memory of 2 pages, written and waited for.
        let got = unsafe { std::slice::from_raw_parts(rb.mapped, 2 * PAGE as usize) };
        let want0 = pattern(1, PAGE as usize);
        same(&got[..PAGE as usize], &want0, "page 0 through alias 0");
        same(&got[PAGE as usize..], &want0, "page 0 through alias 1");
        f.free_buf(&rb);
        let m = f.mem_counters();
        assert_eq!(m.backed_pages, 1, "page 0 only, named by two aliases");
        assert_eq!(m.filled_bytes, PAGE);
        assert!(m.binds >= 2, "both aliases bound: {m:?}");
        assert!(
            matches!(f.protection(0, 0), Protect::WriteGuard),
            "a backed CPU-owned page is write-guarded"
        );

        // 3. The card writes page 1 (through alias 1) and page 2 (through
        //    alias 0); the engine claims them at the release.
        let w1 = pattern(0x50, PAGE as usize);
        let w2 = pattern(0x60, PAGE as usize);
        let up = f.host_buf(2 * PAGE, src_usage);
        // SAFETY: mapped host-coherent memory of 2 pages, nothing reads it yet.
        unsafe {
            std::ptr::copy_nonoverlapping(w1.as_ptr(), up.mapped, PAGE as usize);
            std::ptr::copy_nonoverlapping(w2.as_ptr(), up.mapped.add(PAGE as usize), PAGE as usize);
        }
        {
            let mut snap = f.snapshot();
            let d1 = f.resolve(&mut snap, f.alias(1, 1), PAGE).unwrap();
            let d2 = f.resolve(&mut snap, f.alias(2, 0), PAGE).unwrap();
            let mut rec = f.recorder();
            rec.note_gpu_write(f.alias_range(1, 1, 0, PAGE));
            rec.note_gpu_write(f.alias_range(2, 0, 0, PAGE));
            rec.copy_buffer((d1.buffer, d1.offset), (up.buffer, 0), PAGE);
            rec.copy_buffer((d2.buffer, d2.offset), (up.buffer, PAGE), PAGE);
            f.wait(f.submit(QueueKind::Graphics, rec));
        }
        f.free_buf(&up);
        assert!(
            matches!(f.protection(1, 0), Protect::NoAccess),
            "card-owned"
        );
        assert!(
            matches!(f.protection(2, 0), Protect::NoAccess),
            "card-owned"
        );
        // The title's bytes are still the old ones until it touches the page.
        same(
            &f.host_bytes(1, 0, PAGE as usize),
            &pattern(2, PAGE as usize),
            "page 1 host bytes before the touch",
        );

        // 4. A CPU touch of page 1 after the card wrote it: the real
        //    on_touch -> fetch -> CopyBack path; the CPU sees the card's bytes.
        let t = f.cpu_touch(1, 0x40, 0x100, false);
        assert!(
            t.fetched(),
            "a touch of a card-owned page fetches: {:?}",
            t.touches
        );
        same(&t.bytes, &w1[0x40..0x140], "page 1 after the touch");
        same(
            &f.host_bytes(1, 0, PAGE as usize),
            &w1,
            "page 1 whole, copied back",
        );
        assert!(
            matches!(f.protection(1, 0), Protect::WriteGuard),
            "CPU-owned again"
        );
        // A page the card did not write does not fault.
        let t = f.cpu_touch(0, 0, 0x100, false);
        assert!(t.touches.is_empty());
        same(&t.bytes, &want0[..0x100], "page 0, untouched");

        // 5. A value wait's read of card-written page 2 (alias 1 of page 2 is
        //    another address of the same bytes): fetched, then read.
        let got = f
            .read_for_wait(2, 1, 0x20, 16)
            .expect("read_for_wait of a mapped page");
        same(&got, &w2[0x20..0x30], "read_for_wait of page 2");

        // 6. Class A: the card reads the title's bytes in place, and writes
        //    into them.
        f.class_a_write(0, &pattern(0x70, 4096));
        let rb = f.host_buf(4096, dst_usage);
        let up = f.host_buf(4096, src_usage);
        let w3 = pattern(0x71, 4096);
        // SAFETY: mapped host-coherent memory of 4096 bytes.
        unsafe { std::ptr::copy_nonoverlapping(w3.as_ptr(), up.mapped, 4096) };
        {
            let mut snap = f.snapshot();
            let r = f.resolve(&mut snap, f.class_a_addr(), 8192).unwrap();
            let mut rec = f.recorder();
            rec.note_named(f.class_a_range(0, 4096));
            rec.note_gpu_write(f.class_a_range(4096, 4096));
            rec.copy_buffer((rb.buffer, 0), (r.buffer, r.offset), 4096);
            rec.copy_buffer((r.buffer, r.offset + 4096), (up.buffer, 0), 4096);
            dev.host_read_barrier(rec.cb());
            f.wait(f.submit(QueueKind::Graphics, rec));
        }
        // SAFETY: mapped host-coherent memory of 4096 bytes, waited for.
        let got = unsafe { std::slice::from_raw_parts(rb.mapped, 4096) };
        same(got, &pattern(0x70, 4096), "class A as the card read it");
        same(
            &f.class_a_read(4096, 4096),
            &w3,
            "class A as the title sees the card's write",
        );
        f.free_buf(&rb);
        f.free_buf(&up);

        // 7. Nothing was refused, lost or unnamed; no miss; the layer is quiet.
        let m = f.mem_counters();
        assert_eq!(m.refused_runs, 0, "{m:?}");
        assert_eq!(m.homeless_writes, 0, "{m:?}");
        assert_eq!(m.unmapped_named, 0, "{m:?}");
        assert_eq!(m.gone_pages, 0, "{m:?}");
        assert_eq!(f.homeless(), 0);
        assert_eq!(f.resolve_stats().missed(), 0);
        f.vvl_check().unwrap();
    }

    /// A pool offset (a function, so a title address below `POOL_BASE`
    /// fails at run time, not as a compile-time overflow).
    fn pool_offset(va: u64) -> u64 {
        va - POOL_BASE
    }

    #[test]
    fn vk_gpu_rung05_wp_m15_the_card_reads_a_page_through_an_alias_below_4_gib() {
        // Rung 0's finding (run 1113): the title's 32-bit heap sits at
        // 0x5b030000, its ring split at 0x5bb30000. A page shown there, and
        // at the fixture's own two aliases, reads the same bytes on the card
        // through each: the low alias is one more name of the page (a class
        // B home at pool offset `va`, as the glue makes it).
        const LOW: u64 = 0x5bb3_0000;
        let Some(f) = Fixture::for_test(Options::default()) else {
            return;
        };
        let engine = f.engine().clone();
        assert!(
            engine.pages.window().contains(LOW),
            "page table window {:?} does not cover {LOW:#x}",
            engine.pages.window()
        );
        engine.edit_ranges(|t| {
            t.insert(
                Range::new(LOW, PAGE),
                Home {
                    class: Class::Section,
                    kind: Kind::CardOnly,
                    arena: SPARSE_ARENA,
                    offset: pool_offset(LOW),
                },
            )
            .expect("class B home below 4 GiB")
        });
        assert_eq!(engine.map(LOW, f.phys(0)), None);
        f.put_host(0, 0, &pattern(0x31, PAGE as usize));

        let dev = &f.backend().dev;
        let rb = f.host_buf(2 * PAGE, vk::BufferUsageFlags::TRANSFER_DST);
        {
            let mut snap = f.snapshot();
            let low = f
                .resolve(&mut snap, LOW, PAGE)
                .expect("resolve below 4 GiB");
            assert_eq!((low.arena, low.offset), (SPARSE_ARENA, pool_offset(LOW)));
            let high = f.resolve(&mut snap, f.alias(0, 0), PAGE).unwrap();
            let mut rec = f.recorder();
            rec.note_named(Range::new(LOW, PAGE));
            rec.note_named(f.alias_range(0, 0, 0, PAGE));
            rec.copy_buffer((rb.buffer, 0), (low.buffer, low.offset), PAGE);
            rec.copy_buffer((rb.buffer, PAGE), (high.buffer, high.offset), PAGE);
            dev.host_read_barrier(rec.cb());
            f.wait(f.submit(QueueKind::Graphics, rec));
        }
        // SAFETY: mapped host-coherent memory of 2 pages, written and waited for.
        let got = unsafe { std::slice::from_raw_parts(rb.mapped, 2 * PAGE as usize) };
        let want = pattern(0x31, PAGE as usize);
        same(&got[..PAGE as usize], &want, "page 0 through the low alias");
        same(&got[PAGE as usize..], &want, "page 0 through a high alias");
        f.free_buf(&rb);
        // One page, two names: backed once.
        assert_eq!(f.mem_counters().backed_pages, 1);
        engine.unmap(LOW);
        engine.edit_ranges(|t| t.remove(Range::new(LOW, PAGE)));
        assert_eq!(f.homeless(), 0);
        f.vvl_check().unwrap();
    }
}
