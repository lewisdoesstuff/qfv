//! Arena glue for the Vulkan backend (`VICTORY_BACKEND=vk`, bring-up rung 2):
//! gives every title arena a home in the memory engine's range table and,
//! for classes A and C, a Vulkan object in the backend's address table.
//! Package WP-M10 (vk-mem). Spec: victory-notes/vk/mem-arena-glue-2026-12-02.md
//! (with its "Body decisions"); the tests are in `vk_arenas/tests.rs`.
//!
//! # Design, briefly
//!
//! - **Record from process start.** The call sites that already tell the
//!   D3D12 side about the title's memory (`watch::title_memory_reserved`,
//!   `watch::title_memory_committed`, `vram_home::reserve`) also feed this
//!   module, under vk only. Every reservation (`at`, `len`, `protect`,
//!   `kind`, committed runs) goes into [`Arenas`]'s table whether or not the
//!   engine exists yet; [`Arenas::attach`] (from `on_vk_engine`, which fires
//!   late: at the first `host()` call) replays the table.
//! - **Class B, placeholders** (`kind` has `PAGES_64K` or the host's
//!   `MEM_RESERVE_PLACEHOLDER`, and no `MEM_COMMIT`; WP-M15: the title's
//!   32-bit graphics heap, kind 0x42000, is one), and the 0x8404 ring with
//!   them: one `Home { Section, CardOnly, SPARSE_ARENA, offset: at -
//!   POOL_BASE }` per placeholder. The pool arena is the backend's own
//!   (registered at start-up, never made or removed here). A split of a
//!   placeholder is never reported (xmem returns early), so it needs
//!   nothing: the part resolves through the placeholder's home. The pool
//!   window is `[0, 2^37)` (`POOL_BASE` 0, WP-M15). xmem raises the lowest
//!   address of a placeholder that may move to [`PLACEHOLDER_FLOOR`] (2^34)
//!   under vk ([`placeholder_window`]); the 32-bit heap stays where Windows
//!   puts it below 4 GiB. A placeholder outside `[POOL_BASE, POOL_END)`
//!   gets no home and is counted as a window-full event (logged loudly, the
//!   first 16; `debug_assert!` at the call site).
//! - **Class C** (write-combined, 2 MiB pages, committed): `place_class_c`
//!   (xmem, for `vram_home_reserve`) asks the card for a free target
//!   ([`Card::target`], victory-vk `platform::target`), places a `BarArena`
//!   there, registers it and inserts `Home { CardArena, CardMapped, id, 0 }`.
//!   The record is marked placed-unconfirmed; the first `on_reserved` with
//!   exactly that (at, len) confirms it, any other overlap is reuse. Below
//!   `MIN_PLACED`, or when placement fails, it returns `None`, xmem reserves
//!   as usual, and the reservation is class A. **WP-M24:** that is also the
//!   default: without `VICTORY_VK_CLASS_C=1` ([`Arenas::reserve_class_c`])
//!   the card is never asked and the decline is counted
//!   (`class_c_declined`); with it, a reservation that arrives before the card
//!   attaches is counted too (`class_c_no_card`).
//! - **Class A, lazy** (main 12-02): a committed, non-placeholder
//!   reservation not placed as class C gets one `Home { InPlace, PcCached,
//!   id, 0 }` over the whole reservation, a fresh arena id and no Vulkan
//!   object. When the card first names an address in it the resolver misses
//!   (`Miss::Unbound`) and calls the hook this module installs
//!   ([`Arenas::on_unbound`]): one `HostImport` over the contiguous committed
//!   run from the reservation's base (4 KiB aligned), then `add_arena`. The
//!   state lock is not held across the import; a second caller waits for the
//!   first's object. A commit that grows an imported reservation unbinds it
//!   (`remove_arena`, the object retired at the latest submitted epoch, the
//!   id kept); the next naming imports the grown extent. A reservation whose
//!   base isn't committed finds no import (a miss, logged once).
//! - **Reuse is free.** Frees are never seen: a new reservation overlapping
//!   existing homes first removes them whole (range table, then
//!   `remove_arena` for arenas that have one, the Vulkan object retired).
//!   The pool arena is never removed.
//! - **Arena ids** count up from 1 and assert below `u32::MAX - 1`
//!   (`SPARSE_ARENA` and the bar probe stay reserved), never reused.
//! - **Counters** are live for imports, bar arenas and placeholder bytes
//!   (held now), all-time for `window_full`.
//!
//! # The seam for tests
//!
//! Everything that needs a card goes through [`Card`], so the glue runs on
//! the CPU against a fake with a real `victory_mem::Engine` (no card) and
//! victory-vk's real `Resolver`/`AddrTable`. [`BackendCard`] is the real
//! one over `victory_vk::backend::Backend`. The call sites use one
//! process-global [`Arenas`] through the free functions below; tests build
//! their own.
//!
//! # Call sites
//!
//! Each is a minimal `if vk { vk_arenas::… }` in front of the D3D12 code
//! (watch.rs `title_memory_reserved` / `title_memory_committed`,
//! vram_home.rs `reserve`, xmem.rs's placeholder window and refusal through
//! `vk_placeholder_window` / `vk_placeholder_refused` in lib.rs).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Once, OnceLock};

use victory_mem::{ArenaId, Class, Engine, GpuEpoch, Home, Kind, Range};
use victory_vk::addr::{ArenaVk, UnboundHook};

/// First title address of the sparse pool window (class B placeholders).
pub(crate) const POOL_BASE: u64 = victory_vk::mem::sparse::POOL_BASE;
/// One past the pool window: `POOL_BASE + POOL_SIZE` (2^37).
pub(crate) const POOL_END: u64 = POOL_BASE + victory_vk::mem::sparse::POOL_SIZE;
/// Where xmem puts the title's placeholders that are free to move (WP-M15):
/// the pool window is `[0, 2^37)` since the title's 32-bit heap is a class B
/// placeholder wherever Windows puts it below 4 GiB, but a placeholder that
/// may be anywhere is raised to here, so the title's 32-bit requests keep
/// the low 4 GiB (and the 4..16 GiB below) clear, and class C is searched
/// below here first.
pub(crate) const PLACEHOLDER_FLOOR: u64 = 1 << 34;
/// The pool's arena (the backend registers its buffer at start-up).
pub(crate) const SPARSE_ARENA: ArenaId = victory_vk::backend::SPARSE_ARENA;
/// Smallest class C arena that places (below it: class A).
pub(crate) const MIN_PLACED: u64 = victory_vk::mem::bar::MIN_PLACED;
/// A host import's alignment (4 KiB on NVIDIA).
pub(crate) const IMPORT_ALIGN: u64 = 4096;

/// The title's bits (`XMemVirtualAlloc`'s `kind`): 64 KiB pages, and commit.
const PAGES_64K: u32 = 0x2040_0000;
const MEM_COMMIT: u32 = 0x1000;
/// The host's `MEM_RESERVE_PLACEHOLDER`.
const MEM_RESERVE_PLACEHOLDER: u32 = 0x4_0000;
/// What a placed class C record says it was reserved with until xmem's own
/// notice confirms it: write-combined, 2 MiB pages, reserved and committed.
const PLACED_PROTECT: u32 = 0x400;
const PLACED_KIND: u32 = 0x2000_3000;
/// A class C arena's size is a multiple of this (2 MiB pages).
const REGION: u64 = 2 << 20;
/// Logged in full: the first this many events of a kind.
const LOGGED: u32 = 16;

/// A host placeholder (`MEM_RESERVE_PLACEHOLDER`, the title's 32-bit
/// graphics heap, kind 0x42000) or a reservation with the 64 KiB-page bits,
/// and no commit: the title's placeholder, class B (WP-M15). xmem's own
/// `placeholder` stays the 64 KiB test: it decides where xmem reserves
/// (the floor) and what it adds to the host kind, and a kind that already
/// is a host placeholder needs neither.
fn is_placeholder(kind: u32) -> bool {
    (kind & PAGES_64K == PAGES_64K || kind & MEM_RESERVE_PLACEHOLDER != 0) && kind & MEM_COMMIT == 0
}

/// What the glue needs from the Vulkan side. [`BackendCard`] is the real one;
/// the tests implement a fake. The card owns the Vulkan objects it makes
/// (`HostImport`, `BarArena`) and hands back an opaque `handle` per object,
/// so the glue can retire exactly one.
pub(crate) trait Card: Send + Sync + 'static {
    /// The backend's memory engine (ranges are edited through it).
    fn engine(&self) -> Arc<Engine>;
    /// A 64 KiB aligned, free base for `len` bytes inside `[lowest, highest)`
    /// (`victory_vk::platform::target`), or `None`.
    fn target(&self, len: u64, lowest: u64, highest: u64) -> Option<u64>;
    /// `HostImport::new` over `[at, at + len)` (4 KiB aligned) for `arena`.
    /// Does not register it (see [`Card::add_arena`]).
    fn import(&self, arena: ArenaId, at: u64, len: u64) -> Result<Made, String>;
    /// `BarArena::place` at `at` for `len` bytes (at least `MIN_PLACED`) for
    /// `arena`. Does not register it.
    fn place_bar(&self, arena: ArenaId, at: u64, len: u64) -> Result<Made, String>;
    /// `RingVram::new` (`VICTORY_VK_RING_VRAM=1`): contiguous `DEVICE_LOCAL`
    /// shadow buffer + `HostImport` DMA source. Returns `(made_vram, host_buf, vram_buf)`.
    fn import_ring_vram(
        &self,
        _arena: ArenaId,
        _at: u64,
        _len: u64,
    ) -> Result<(Made, ash::vk::Buffer, ash::vk::Buffer), String> {
        Err("ring_vram unsupported".into())
    }
    /// `Backend::add_arena` (replaces an earlier object of the same id).
    fn add_arena(&self, arena: ArenaId, vk: ArenaVk);
    /// `Backend::remove_arena`; `Err` if the arena has no object.
    fn remove_arena(&self, arena: ArenaId) -> Result<(), String>;
    /// The latest submitted epoch (what may still use an object).
    fn latest_epoch(&self) -> GpuEpoch;
    /// Frees the object `handle` once `last` has passed (through `Retire`).
    fn retire(&self, handle: u64, last: GpuEpoch);
    /// Runs `f` once `last` has passed (`Retire::after`, on the watcher
    /// thread). WP-M18: the title heap's deferred frees.
    fn defer(&self, last: GpuEpoch, f: Box<dyn FnOnce() + Send>);
    /// `Backend.resolver.set_hook`; `false` if one was already installed.
    fn set_unbound_hook(&self, hook: UnboundHook) -> bool;
}

/// A Vulkan object the [`Card`] made for an arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Made {
    pub vk: ArenaVk,
    /// The card's name for the object, for [`Card::retire`].
    pub handle: u64,
}

/// The real [`Card`], over the process's backend.
pub(crate) struct BackendCard {
    backend: &'static victory_vk::backend::Backend,
    /// Live objects by handle (`HostImport` / `BarArena`), for `retire`.
    objects: Mutex<HashMap<u64, Object>>,
    next_handle: AtomicU64,
}

enum Object {
    Import(victory_vk::mem::host_import::HostImport),
    Bar(victory_vk::mem::bar::BarArena),
    RingVram(victory_vk::mem::host_import::RingVram),
}

impl BackendCard {
    pub(crate) fn new(backend: &'static victory_vk::backend::Backend) -> BackendCard {
        BackendCard {
            backend,
            objects: Mutex::new(HashMap::new()),
            next_handle: AtomicU64::new(1),
        }
    }

    /// Keeps `obj` under a new handle.
    fn keep(&self, vk: ArenaVk, obj: Object) -> Made {
        let handle = self.next_handle.fetch_add(1, Relaxed);
        self.objects
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(handle, obj);
        Made { vk, handle }
    }
}

impl Card for BackendCard {
    fn engine(&self) -> Arc<Engine> {
        self.backend.engine.clone()
    }
    fn target(&self, len: u64, lowest: u64, highest: u64) -> Option<u64> {
        victory_vk::platform::target(len, lowest, highest)
    }
    fn import(&self, arena: ArenaId, at: u64, len: u64) -> Result<Made, String> {
        let imp = victory_vk::mem::host_import::HostImport::new(
            &self.backend.dev,
            arena,
            at as usize as *mut u8,
            len,
        )
        .map_err(|e| e.to_string())?;
        let vk = ArenaVk {
            buffer: imp.buffer,
            address: imp.address,
            size: len,
        };
        Ok(self.keep(vk, Object::Import(imp)))
    }
    fn place_bar(&self, arena: ArenaId, at: u64, len: u64) -> Result<Made, String> {
        // Zero-filled through the submitter (core review L9: `place`'s
        // dev.once would race its queue use).
        let bar = victory_vk::mem::bar::BarArena::place_on(
            &self.backend.dev,
            &self.backend.submit.handle(),
            arena,
            at,
            len,
            3,
        )
        .map_err(|e| e.to_string())?;
        let vk = ArenaVk {
            buffer: bar.buffer,
            address: bar.address,
            size: len,
        };
        // T3.2: class C texture uploads read the arena on the card.
        victory_vk::vram::bar_home_add(bar.at, bar.len, bar.address, bar.buffer);
        Ok(self.keep(vk, Object::Bar(bar)))
    }
    fn import_ring_vram(
        &self,
        arena: ArenaId,
        at: u64,
        len: u64,
    ) -> Result<(Made, ash::vk::Buffer, ash::vk::Buffer), String> {
        let rv = victory_vk::mem::host_import::RingVram::new(
            &self.backend.dev,
            &self.backend.prelude,
            arena,
            at as usize as *mut u8,
            len,
        )
        .map_err(|e| e.to_string())?;
        let host_buf = rv.host.buffer;
        let vram_buf = rv.buffer;
        let vk = ArenaVk {
            buffer: rv.buffer,
            address: rv.address,
            size: len,
        };
        Ok((self.keep(vk, Object::RingVram(rv)), host_buf, vram_buf))
    }
    fn add_arena(&self, arena: ArenaId, vk: ArenaVk) {
        self.backend.add_arena(arena, vk);
    }
    fn remove_arena(&self, arena: ArenaId) -> Result<(), String> {
        self.backend.remove_arena(arena).map_err(|e| e.to_string())
    }
    fn latest_epoch(&self) -> GpuEpoch {
        self.backend.submit.handle().submitted()
    }
    fn retire(&self, handle: u64, last: GpuEpoch) {
        let obj = self
            .objects
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&handle);
        let retire = self.backend.submit.retire();
        match obj {
            Some(Object::Import(i)) => i.retire(&self.backend.dev, retire, last),
            Some(Object::Bar(b)) => {
                // Before the retire: no new upload reads it from now on.
                victory_vk::vram::bar_home_remove(b.at);
                b.retire(&self.backend.dev, retire, last)
            }
            Some(Object::RingVram(rv)) => rv.retire(&self.backend.dev, retire, last),
            None => {}
        }
    }
    fn defer(&self, last: GpuEpoch, f: Box<dyn FnOnce() + Send>) {
        self.backend.submit.retire().after(last, f);
    }
    fn set_unbound_hook(&self, hook: UnboundHook) -> bool {
        self.backend.resolver.set_hook(hook)
    }
}

/// One reservation the title made (`XMemVirtualAlloc`), as the call sites
/// told us. Recorded from process start, with or without an engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Reservation {
    pub at: u64,
    pub len: u64,
    /// The title's own bits (console bits included).
    pub protect: u32,
    pub kind: u32,
    /// Committed runs inside `[at, at + len)`: sorted, disjoint, adjacent
    /// runs merged.
    pub committed: Vec<Range>,
}

/// Counters (the house report logs them). Q1: host-import objects and
/// bytes; also bar arenas, the placeholders' total size, and window-full
/// events (Q3). Imports, bars and placeholder bytes are live (held now);
/// `window_full` is all-time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    /// `HostImport` objects held.
    pub host_imports: u64,
    /// Bytes of those imports.
    pub host_import_bytes: u64,
    /// `BarArena` objects held.
    pub bar_arenas: u64,
    /// Bytes of those arenas.
    pub bar_bytes: u64,
    /// Bytes of placeholders with a class B home.
    pub placeholder_bytes: u64,
    /// Placeholders that found no room in `[POOL_BASE, POOL_END)`: refused
    /// by the OS for want of room, or reported outside the window.
    pub window_full: u64,
    /// WP-M22c, all-time: class C placements made (`place_class_c` returned an
    /// address), and each way one gave up so the reservation is class A:
    /// no free range in the window (`no_target`), the card's placement missed
    /// (`bar_refused`: no ReBAR, or the driver's map landed elsewhere, e.g. at an
    /// address it freed earlier: WP-M22b), the range table refused the home
    /// (`home_refused`), or the request was under `MIN_PLACED` (`too_small`).
    pub class_c_placed: u64,
    pub class_c_no_target: u64,
    pub class_c_bar_refused: u64,
    pub class_c_home_refused: u64,
    pub class_c_too_small: u64,
    /// WP-M24, all-time: class C reservations left class A on purpose
    /// (`VICTORY_VK_CLASS_C` not `1`: [`Arenas::reserve_class_c`] never asked
    /// the card), and placements that found no card attached yet
    /// (`class_c_no_card`: the title reserved before the engine existed, so
    /// the reservation is class A by the replay at the attach).
    pub class_c_declined: u64,
    pub class_c_no_card: u64,
}

/// Whether the `n`-th event of a kind (1-based) is logged in full: the first
/// [`REFUSAL_LOGGED`], then every [`REFUSAL_EVERY`]-th (a burst of refusals
/// must not flood the log: the counters carry the rest).
pub(crate) fn logged_in_full(n: u64) -> bool {
    n <= REFUSAL_LOGGED || n % REFUSAL_EVERY == 0
}

/// Refusals logged in full per kind, then one in this many.
pub(crate) const REFUSAL_LOGGED: u64 = 8;
pub(crate) const REFUSAL_EVERY: u64 = 1000;

/// Arena ids: count up from 1; never `SPARSE_ARENA` (`u32::MAX - 1`) or the
/// bar probe's `u32::MAX`; never reused.
#[derive(Debug)]
pub(crate) struct Ids {
    next: u32,
}

impl Ids {
    pub(crate) fn new() -> Ids {
        Ids { next: 1 }
    }
    /// Tests: an allocator whose next id is `next`.
    pub(crate) fn starting_at(next: u32) -> Ids {
        Ids { next }
    }
    /// The next id. Asserts (panics) rather than hand out `u32::MAX - 1` or
    /// above.
    pub(crate) fn next(&mut self) -> ArenaId {
        assert!(
            self.next < u32::MAX - 1,
            "vk_arenas: out of arena ids (SPARSE_ARENA and the bar probe's are reserved)"
        );
        let id = ArenaId(self.next);
        self.next += 1;
        id
    }
}

/// The Vulkan object a class A arena holds now.
struct Bound {
    handle: u64,
    /// Bytes imported (4 KiB multiple), from the reservation's base.
    extent: u64,
    vk: ArenaVk,
}

/// What a recorded reservation has in the range table.
enum Bind {
    /// No home: an uncommitted reservation, or a placeholder the pool
    /// window can't hold, or no engine yet.
    None,
    /// A class B home in the pool.
    Placeholder,
    /// A class A home over the reservation; `bound` once imported.
    ClassA {
        arena: ArenaId,
        bound: Option<Bound>,
    },
    /// A class C arena placed by `place_class_c`; confirmed by xmem's notice.
    ClassC {
        arena: ArenaId,
        handle: u64,
        /// The arena's (and home's) size: `len` rounded up to 2 MiB.
        home_len: u64,
        confirmed: bool,
    },
}

struct Rec {
    r: Reservation,
    bind: Bind,
}

impl Rec {
    /// One past the last address this record's home covers.
    fn end(&self) -> u64 {
        match self.bind {
            Bind::ClassC { home_len, .. } => self.r.at + self.r.len.max(home_len),
            _ => self.r.at + self.r.len,
        }
    }

    /// Bytes of contiguous committed memory from the reservation's base.
    fn extent(&self) -> u64 {
        self.r
            .committed
            .iter()
            .find(|c| c.start == self.r.at)
            .map_or(0, |c| c.len())
    }
}

/// Adds `run` to sorted, disjoint `runs`, merging what touches it.
fn add_run(runs: &mut Vec<Range>, run: Range) {
    runs.push(run);
    runs.sort_by_key(|r| r.start);
    let mut out: Vec<Range> = Vec::with_capacity(runs.len());
    for r in runs.drain(..) {
        match out.last_mut() {
            Some(last) if r.start <= last.end => last.end = last.end.max(r.end),
            _ => out.push(r),
        }
    }
    *runs = out;
}

fn section_home(at: u64) -> Home {
    Home {
        class: Class::Section,
        kind: Kind::CardOnly,
        arena: SPARSE_ARENA,
        offset: at - POOL_BASE,
    }
}

/// Inserts a home; `false` (logged) if the table refuses it.
fn insert_home(card: &Arc<dyn Card>, range: Range, home: Home) -> bool {
    match card.engine().edit_ranges(|t| t.insert(range, home)) {
        Ok(()) => true,
        Err(e) => {
            // Rate-limited (WP-M22c): the first few in full, then one in a
            // thousand; `class_c_home_refused` counts class C's.
            static REFUSED: AtomicU64 = AtomicU64::new(0);
            let n = REFUSED.fetch_add(1, Relaxed) + 1;
            if logged_in_full(n) {
                tracing::error!(
                    at = format_args!("{:#x}", range.start),
                    refusals = n,
                    "vk arenas: no home: {e:?}"
                );
            }
            false
        }
    }
}

struct State {
    card: Option<Arc<dyn Card>>,
    ids: Ids,
    /// By start address.
    reservations: BTreeMap<u64, Rec>,
    /// Class A arena → its reservation's start.
    arena_at: HashMap<ArenaId, u64>,
    /// Arenas whose import is being made (outside the lock).
    in_flight: HashSet<ArenaId>,
    counters: Counters,
    /// Reservations whose missing import was logged.
    logged_imports: HashSet<u64>,
    logged_orphan_commit: bool,
    window_logged: u32,
    /// Objects to retire when the lock is dropped (see [`State::release`]).
    retiring: Vec<u64>,
}

/// WP-M20a: the kind of title memory a recorded reservation is (the texture
/// counters' key; which ones the CPU-write harvest reads).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Held {
    /// A class A reservation: ordinary host memory the title reserved.
    TitleA,
    /// A class B placeholder (the pool).
    ClassB,
    /// A class C arena (card memory mapped at the title's address).
    ClassC,
}

/// The state lock. Dropping it releases the lock first, then retires what
/// was released under it, at one `latest_epoch()` taken after: a later epoch
/// is only safer. No call that takes the submitter's lock (`latest_epoch`,
/// `retire`) runs under the state lock: a recorder holding the submitter's
/// lock can enter the unbound hook (which takes the state lock).
struct Locked<'a> {
    st: Option<MutexGuard<'a, State>>,
    owner: &'a Arenas,
}

impl std::ops::Deref for Locked<'_> {
    type Target = State;
    fn deref(&self) -> &State {
        self.st.as_deref().expect("locked")
    }
}

impl std::ops::DerefMut for Locked<'_> {
    fn deref_mut(&mut self) -> &mut State {
        self.st.as_deref_mut().expect("locked")
    }
}

impl Locked<'_> {
    /// Waits for an import to end (the lock is released while waiting).
    fn wait(&mut self) {
        if let Some(g) = self.st.take() {
            self.st = Some(self.owner.done.wait(g).unwrap_or_else(|e| e.into_inner()));
        }
    }
}

impl Drop for Locked<'_> {
    fn drop(&mut self) {
        let Some(mut st) = self.st.take() else {
            return;
        };
        let handles = std::mem::take(&mut st.retiring);
        let card = st.card.clone();
        drop(st);
        if let (false, Some(card)) = (handles.is_empty(), card) {
            let last = card.latest_epoch();
            for h in handles {
                card.retire(h, last);
            }
        }
    }
}

impl State {
    fn set_bind(&mut self, at: u64, bind: Bind) {
        if let Some(rec) = self.reservations.get_mut(&at) {
            rec.bind = bind;
        }
    }

    /// Gives the reservation at `at` its home if it has none and can have
    /// one. `true`: a placeholder outside the pool window (counted, logged).
    fn home(&mut self, at: u64) -> bool {
        let Some(card) = self.card.clone() else {
            return false;
        };
        let Some(rec) = self.reservations.get(&at) else {
            return false;
        };
        if !matches!(rec.bind, Bind::None) {
            return false;
        }
        let (len, kind, committed) = (rec.r.len, rec.r.kind, !rec.r.committed.is_empty());
        let range = Range::new(at, len);
        if is_placeholder(kind) {
            #[allow(clippy::absurd_extreme_comparisons)]
            if at < POOL_BASE || at.saturating_add(len) > POOL_END {
                self.window_full(at, len, "reported outside");
                return true;
            }
            if insert_home(&card, range, section_home(at)) {
                self.counters.placeholder_bytes += len;
                self.set_bind(at, Bind::Placeholder);
            }
        } else if committed {
            let arena = self.ids.next();
            let home = Home {
                class: Class::InPlace,
                kind: Kind::PcCached,
                arena,
                offset: 0,
            };
            if insert_home(&card, range, home) {
                self.arena_at.insert(arena, at);
                self.set_bind(at, Bind::ClassA { arena, bound: None });
            }
        }
        false
    }

    /// A window-full event: counted, and logged loudly (the first 16).
    fn window_full(&mut self, at: u64, len: u64, what: &str) {
        self.counters.window_full += 1;
        if self.window_logged < LOGGED {
            self.window_logged += 1;
            tracing::error!(
                at = format_args!("{at:#x}"),
                len = format_args!("{len:#x}"),
                placeholder_bytes = self.counters.placeholder_bytes,
                "vk arenas: a placeholder {what} the pool window [0, 2^37) (window full or floor not applied)"
            );
        }
    }

    /// The card's object for `arena` goes: unregistered now, retired once the
    /// lock is dropped (the card may still read it until then): the epoch
    /// and `Retire` take the submitter's lock, which is never taken under
    /// this one ([`Locked`]).
    fn release(&mut self, card: &Arc<dyn Card>, arena: ArenaId, handle: u64) {
        if let Err(e) = card.remove_arena(arena) {
            tracing::error!(arena = arena.0, "vk arenas: remove_arena: {e}");
        }
        self.retiring.push(handle);
    }

    /// Takes a class A arena's import away (growth: the next naming imports
    /// the larger extent); the arena keeps its id and its home.
    fn unbind(&mut self, card: &Arc<dyn Card>, arena: ArenaId, b: Bound) {
        self.release(card, arena, b.handle);
        self.counters.host_imports = self.counters.host_imports.saturating_sub(1);
        self.counters.host_import_bytes = self.counters.host_import_bytes.saturating_sub(b.extent);
    }

    /// Reuse: removes every record overlapping `[at, end)` whole, with its
    /// home, arena and Vulkan object. Range table first, so no recorder is
    /// handed an arena that is going.
    fn remove_overlapping(&mut self, at: u64, end: u64) {
        let starts: Vec<u64> = self
            .reservations
            .range(..end)
            .rev()
            .take_while(|(_, rec)| rec.end() > at)
            .map(|(&s, _)| s)
            .collect();
        let gone: Vec<Rec> = starts
            .iter()
            .filter_map(|s| self.reservations.remove(s))
            .collect();
        let Some(card) = self.card.clone() else {
            return;
        };
        let ranges: Vec<Range> = gone
            .iter()
            .filter(|rec| !matches!(rec.bind, Bind::None))
            .map(|rec| Range {
                start: rec.r.at,
                end: rec.end(),
            })
            .collect();
        if !ranges.is_empty() {
            card.engine().edit_ranges(|t| {
                for r in &ranges {
                    t.remove(*r);
                }
            });
        }
        for rec in gone {
            match rec.bind {
                Bind::None => {}
                Bind::Placeholder => {
                    self.counters.placeholder_bytes =
                        self.counters.placeholder_bytes.saturating_sub(rec.r.len);
                }
                Bind::ClassA { arena, bound } => {
                    self.arena_at.remove(&arena);
                    if let Some(b) = bound {
                        self.unbind(&card, arena, b);
                    }
                }
                Bind::ClassC {
                    arena,
                    handle,
                    home_len,
                    ..
                } => {
                    self.release(&card, arena, handle);
                    self.counters.bar_arenas = self.counters.bar_arenas.saturating_sub(1);
                    self.counters.bar_bytes = self.counters.bar_bytes.saturating_sub(home_len);
                }
            }
        }
    }
}

/// The glue's state: the reservation record, the id allocator, what is
/// bound to which arena, and the counters. One process-global instance
/// ([`global`]) serves the call sites; tests make their own.
pub(crate) struct Arenas {
    state: Mutex<State>,
    /// Signalled when an import ends (a waiting `on_unbound` looks again).
    done: Condvar,
    /// The class C search fell back to the placeholder window (logged once).
    window_fallback_logged: AtomicBool,
    /// The first declined class C reservation was logged (WP-M24).
    class_c_declined_logged: AtomicBool,
}

impl Arenas {
    pub(crate) fn new() -> Arenas {
        Arenas::with_ids(Ids::new())
    }

    /// Tests: with a given id allocator.
    pub(crate) fn with_ids(ids: Ids) -> Arenas {
        Arenas {
            state: Mutex::new(State {
                card: None,
                ids,
                reservations: BTreeMap::new(),
                arena_at: HashMap::new(),
                in_flight: HashSet::new(),
                counters: Counters::default(),
                logged_imports: HashSet::new(),
                logged_orphan_commit: false,
                window_logged: 0,
                retiring: Vec::new(),
            }),
            done: Condvar::new(),
            window_fallback_logged: AtomicBool::new(false),
            class_c_declined_logged: AtomicBool::new(false),
        }
    }

    fn lock(&self) -> Locked<'_> {
        // A panic under the lock (the id assert) leaves the record usable.
        Locked {
            st: Some(self.state.lock().unwrap_or_else(|e| e.into_inner())),
            owner: self,
        }
    }

    /// Wave 37 (`VICTORY_VK_RING_HOME`): `[at, at + len)` was carved out of a
    /// placeholder by `xmem::ring` and backed with plain host-cached RAM at `at`.
    /// Preserve any prefix/suffix of the parent placeholder as `Placeholder`,
    /// and register `[at, at + len)` as a committed `Class::InPlace` host-import
    /// arena so the entire 174 MB `0x8404` ring bypasses Class B write guards,
    /// `hash_unit`, staging copies, and copy-back.
    pub(crate) fn on_ring_placed(&self, at: usize, len: usize) {
        let (at, len) = (at as u64, len as u64);
        if len == 0 {
            return;
        }
        let end = at + len;
        // Always (Stage 0 cleanup, runs 2072..2089).
        {
            let card = self.lock().card.clone();
            if let Some(card) = card {
                let id = self.lock().ids.next();
                match card.import_ring_vram(id, at, len) {
                    Ok((made, host_buf, vram_buf)) => {
                        let mut st = self.lock();
                        let mut leftovers: Vec<(u64, u64, u32, u32)> = Vec::new();
                        for (&s, rec) in st.reservations.range(..end) {
                            let rec_end = rec.end();
                            if rec_end <= at {
                                continue;
                            }
                            if is_placeholder(rec.r.kind) {
                                if s < at {
                                    leftovers.push((s, at - s, rec.r.protect, rec.r.kind));
                                }
                                if rec_end > end {
                                    leftovers.push((end, rec_end - end, rec.r.protect, rec.r.kind));
                                }
                            }
                        }
                        st.remove_overlapping(at, end);
                        for (l_at, l_len, l_prot, l_kind) in leftovers {
                            st.reservations.insert(
                                l_at,
                                Rec {
                                    r: Reservation {
                                        at: l_at,
                                        len: l_len,
                                        protect: l_prot,
                                        kind: l_kind,
                                        committed: Vec::new(),
                                    },
                                    bind: Bind::None,
                                },
                            );
                            st.home(l_at);
                        }
                        card.add_arena(id, made.vk);
                        let home = Home {
                            class: Class::InPlace,
                            kind: Kind::PcCached,
                            arena: id,
                            offset: 0,
                        };
                        card.engine().edit_ranges(|t| {
                            t.insert(Range::new(at, len), home)
                                .expect("non-overlapping ring vram range");
                        });
                        st.reservations.insert(
                            at,
                            Rec {
                                r: Reservation {
                                    at,
                                    len,
                                    protect: 0x04, // PAGE_READWRITE
                                    kind: MEM_COMMIT,
                                    committed: vec![Range::new(at, len)],
                                },
                                bind: Bind::ClassC {
                                    arena: id,
                                    handle: made.handle,
                                    home_len: len,
                                    confirmed: true,
                                },
                            },
                        );
                        let _ = RING_VRAM_DMA.set((host_buf, vram_buf, len));
                        let _ = RING_VRAM_AT.set((at, len, made.vk.address));
                        tracing::info!(
                            at = format_args!("{at:#x}"),
                            mb = len >> 20,
                            "vk arenas: 0x8404 ring homed as contiguous DEVICE_LOCAL VRAM shadow (VICTORY_VK_RING_VRAM=1)"
                        );
                        return;
                    }
                    Err(e) => {
                        tracing::warn!(
                            at = format_args!("{at:#x}"),
                            mb = len >> 20,
                            error = %e,
                            "vk arenas: VICTORY_VK_RING_VRAM=1 failed, falling back to Class A HostImport"
                        );
                    }
                }
            }
        }
        let mut st = self.lock();
        // Capture any prefix/suffix of overlapping placeholder reservations
        // before removing them.
        let mut leftovers: Vec<(u64, u64, u32, u32)> = Vec::new();
        for (&s, rec) in st.reservations.range(..end) {
            let rec_end = rec.end();
            if rec_end <= at {
                continue;
            }
            if is_placeholder(rec.r.kind) {
                if s < at {
                    leftovers.push((s, at - s, rec.r.protect, rec.r.kind));
                }
                if rec_end > end {
                    leftovers.push((end, rec_end - end, rec.r.protect, rec.r.kind));
                }
            }
        }
        st.remove_overlapping(at, end);
        for (l_at, l_len, l_prot, l_kind) in leftovers {
            st.reservations.insert(
                l_at,
                Rec {
                    r: Reservation {
                        at: l_at,
                        len: l_len,
                        protect: l_prot,
                        kind: l_kind,
                        committed: Vec::new(),
                    },
                    bind: Bind::None,
                },
            );
            st.home(l_at);
        }
        st.reservations.insert(
            at,
            Rec {
                r: Reservation {
                    at,
                    len,
                    protect: 0x04, // PAGE_READWRITE
                    kind: MEM_COMMIT,
                    committed: vec![Range::new(at, len)],
                },
                bind: Bind::None,
            },
        );
        st.home(at);
        tracing::info!(
            at = format_args!("{at:#x}"),
            mb = len >> 20,
            "vk arenas: 0x8404 ring homed as Class A InPlace (VICTORY_VK_RING_HOME=1)"
        );
    }

    /// Wave 41: place the 147 MiB tail of the `0x8404` reservation (`[at, at + len)`)
    /// directly as a Class C `BarArena` (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`
    /// GDDR7 ReBAR VRAM), carving it out of its parent `Placeholder` reservation.
    /// Returns `true` on success; on refusal, nothing in `self` is modified and the
    /// caller puts the placeholder back.
    pub(crate) fn place_ring_bar(&self, at: u64, len: u64) -> bool {
        if len < MIN_PLACED {
            return false;
        }
        let card = {
            let st = self.lock();
            match st.card.clone() {
                Some(c) => c,
                None => {
                    tracing::warn!(
                        at = format_args!("{at:#x}"),
                        mb = len >> 20,
                        "vk arenas: ring tail BarArena skipped (card not attached yet)"
                    );
                    return false;
                }
            }
        };
        let id = self.lock().ids.next();
        let made = match card.place_bar(id, at, len) {
            Ok(m) => m,
            Err(e) => {
                tracing::warn!(
                    at = format_args!("{at:#x}"),
                    mb = len >> 20,
                    "vk arenas: ring tail BarArena refused: {e}"
                );
                return false;
            }
        };
        let end = at + len;
        let mut st = self.lock();
        let mut leftovers: Vec<(u64, u64, u32, u32)> = Vec::new();
        for (&s, rec) in st.reservations.range(..end) {
            let rec_end = rec.end();
            if rec_end <= at {
                continue;
            }
            if is_placeholder(rec.r.kind) {
                if s < at {
                    leftovers.push((s, at - s, rec.r.protect, rec.r.kind));
                }
                if rec_end > end {
                    leftovers.push((end, rec_end - end, rec.r.protect, rec.r.kind));
                }
            }
        }
        st.remove_overlapping(at, end);
        for (l_at, l_len, l_prot, l_kind) in leftovers {
            st.reservations.insert(
                l_at,
                Rec {
                    r: Reservation {
                        at: l_at,
                        len: l_len,
                        protect: l_prot,
                        kind: l_kind,
                        committed: Vec::new(),
                    },
                    bind: Bind::None,
                },
            );
            st.home(l_at);
        }
        card.add_arena(id, made.vk);
        let home = Home {
            class: Class::CardArena,
            kind: Kind::CardMapped,
            arena: id,
            offset: 0,
        };
        card.engine().edit_ranges(|t| {
            t.insert(Range::new(at, len), home)
                .expect("non-overlapping ring tail bar range");
        });
        st.reservations.insert(
            at,
            Rec {
                r: Reservation {
                    at,
                    len,
                    protect: PLACED_PROTECT,
                    kind: PLACED_KIND,
                    committed: vec![Range::new(at, len)],
                },
                bind: Bind::ClassC {
                    arena: id,
                    handle: made.handle,
                    home_len: len,
                    confirmed: true,
                },
            },
        );
        st.counters.bar_arenas += 1;
        st.counters.bar_bytes += len;
        st.counters.class_c_placed += 1;
        tracing::info!(
            at = format_args!("{at:#x}"),
            mb = len >> 20,
            "vk arenas: 0x8404 ring tail homed as Class C BarArena (GDDR7 ReBAR, VICTORY_VK_RING_BAR=1)"
        );
        true
    }

    /// A reservation `[at, at + len)` with the title's `protect` and `kind`.
    /// Recorded always (replacing what was recorded at its addresses). With
    /// a card: overlapping homes are removed first (reuse is free; a class C
    /// arena placed for exactly this range by [`Arenas::place_class_c`] is
    /// confirmed, not removed); then a placeholder gets its class B home, a
    /// committed reservation its class A home (a recorded class C arena
    /// keeps its home).
    pub(crate) fn on_reserved(&self, at: usize, len: usize, protect: u32, kind: u32) {
        self.reserved(at, len, protect, kind);
    }

    /// [`Arenas::on_reserved`]; `true` if it was a placeholder outside the
    /// pool window.
    fn reserved(&self, at: usize, len: usize, protect: u32, kind: u32) -> bool {
        let (at, len) = (at as u64, len as u64);
        if len == 0 {
            return false;
        }
        let mut st = self.lock();
        // xmem's notice for a class C arena just placed: the same address and
        // size confirms it. Anything else overlapping is a reuse.
        if let Some(rec) = st.reservations.get_mut(&at)
            && let Bind::ClassC { confirmed, .. } = &mut rec.bind
            && !*confirmed
            && rec.r.len == len
        {
            *confirmed = true;
            rec.r.protect = protect;
            rec.r.kind = kind;
            if kind & MEM_COMMIT != 0 {
                add_run(&mut rec.r.committed, Range::new(at, len));
            }
            return false;
        }
        st.remove_overlapping(at, at + len);
        let mut committed = Vec::new();
        if kind & MEM_COMMIT != 0 {
            committed.push(Range::new(at, len));
        }
        st.reservations.insert(
            at,
            Rec {
                r: Reservation {
                    at,
                    len,
                    protect,
                    kind,
                    committed,
                },
                bind: Bind::None,
            },
        );
        st.home(at)
    }

    /// `[at, at + len)` was committed (4 KiB aligned): recorded as a
    /// committed run; with a card, a class A home is made or, for an imported
    /// one the commit grows, the import is taken away (the next naming
    /// imports the larger extent). Nothing is imported here.
    pub(crate) fn on_committed(&self, at: usize, len: usize) {
        let (at, len) = (at as u64, len as u64);
        if len == 0 {
            return;
        }
        let mut st = self.lock();
        let key = st
            .reservations
            .range(..=at)
            .next_back()
            .filter(|(_, rec)| at < rec.r.at + rec.r.len)
            .map(|(&k, _)| k);
        let Some(key) = key else {
            if !st.logged_orphan_commit {
                st.logged_orphan_commit = true;
                tracing::warn!(
                    at = format_args!("{at:#x}"),
                    len = format_args!("{len:#x}"),
                    "vk arenas: a commit outside every recorded reservation is ignored (logged once)"
                );
            }
            return;
        };
        let Some(rec) = st.reservations.get_mut(&key) else {
            return;
        };
        let end = (at + len).min(rec.r.at + rec.r.len);
        add_run(&mut rec.r.committed, Range { start: at, end });
        let grown = rec.extent().next_multiple_of(IMPORT_ALIGN);
        let unbind = match &mut rec.bind {
            Bind::None if !is_placeholder(rec.r.kind) => {
                st.home(key);
                return;
            }
            Bind::ClassA {
                arena,
                bound: bound @ Some(_),
            } if bound.as_ref().is_some_and(|b| grown > b.extent) => {
                bound.take().map(|b| (*arena, b))
            }
            _ => None,
        };
        if let (Some((arena, b)), Some(card)) = (unbind, st.card.clone()) {
            st.unbind(&card, arena, b);
        }
    }

    /// WP-M24, for xmem's class C reservation (`vram_home::reserve`): under
    /// vk class C is class A unless `VICTORY_VK_CLASS_C=1` (`on`). With the
    /// knob off the card is never asked: the decline is counted
    /// (`class_c_declined`), the first one logged, and xmem reserves as for
    /// any class A memory. With it on, [`Arenas::place_class_c`].
    pub(crate) fn reserve_class_c(
        &self,
        on: bool,
        size: usize,
        lowest: usize,
        highest: usize,
    ) -> Option<usize> {
        if on {
            return self.place_class_c(size, lowest, highest);
        }
        self.lock().counters.class_c_declined += 1;
        if !self.class_c_declined_logged.swap(true, Relaxed) {
            tracing::info!(
                size,
                "vk: class C reservations stay class A (VICTORY_VK_CLASS_C=1 places them on the card)"
            );
        }
        None
    }

    /// xmem, for a class C reservation of `size` bytes the title lets us
    /// place in `[lowest, highest]` (inclusive, as xmem has them): the
    /// address of a placed `BarArena` (already registered and homed), or
    /// `None` (no card yet, under `MIN_PLACED`, no free target, placement
    /// failed): then xmem reserves as usual and the notices make it class A.
    pub(crate) fn place_class_c(
        &self,
        size: usize,
        lowest: usize,
        highest: usize,
    ) -> Option<usize> {
        let card = {
            let mut st = self.lock();
            match st.card.clone() {
                Some(card) => card,
                None => {
                    // WP-M24: not silent. The title reserved before the
                    // engine exists (the card attaches at the first host()
                    // call); the replay at the attach makes it class A.
                    st.counters.class_c_no_card += 1;
                    let n = st.counters.class_c_no_card;
                    drop(st);
                    if logged_in_full(n) {
                        tracing::warn!(
                            size,
                            refusals = n,
                            "vk arenas: class C reserved before the card attached; it stays class A"
                        );
                    }
                    return None;
                }
            }
        };
        let len = (size as u64).next_multiple_of(REGION);
        if len < MIN_PLACED {
            self.lock().counters.class_c_too_small += 1;
            return None;
        }
        let from = (lowest as u64).max(4 << 30);
        let to = (highest as u64).saturating_add(1).min(POOL_END);
        // Below the placeholder floor first: `[2^34, 2^37)` is what the
        // placeholders that may move need. Only if nothing is free there,
        // above it.
        let below = (from < PLACEHOLDER_FLOOR)
            .then(|| card.target(len, from, to.min(PLACEHOLDER_FLOOR)))
            .flatten();
        let inside = || {
            let lo = from.max(PLACEHOLDER_FLOOR);
            let found = (lo < to).then(|| card.target(len, lo, to)).flatten();
            if found.is_some() && !self.window_fallback_logged.swap(true, Relaxed) {
                tracing::warn!(
                    size,
                    "vk arenas: no free range for class C below 2^34; placed inside the placeholder window (logged once)"
                );
            }
            found
        };
        let Some(at) = below.or_else(inside) else {
            let n = {
                let mut st = self.lock();
                st.counters.class_c_no_target += 1;
                st.counters.class_c_no_target
            };
            if logged_in_full(n) {
                tracing::warn!(
                    size,
                    refusals = n,
                    "vk arenas: no free range for class C; reserved as before"
                );
            }
            return None;
        };
        let id = self.lock().ids.next();
        // The slow part (the driver's first squeeze stalls for seconds) runs
        // outside the lock.
        let made = match card.place_bar(id, at, len) {
            Ok(m) => m,
            Err(e) => {
                let n = {
                    let mut st = self.lock();
                    st.counters.class_c_bar_refused += 1;
                    st.counters.class_c_bar_refused
                };
                if logged_in_full(n) {
                    tracing::warn!(
                        at = format_args!("{at:#x}"),
                        refusals = n,
                        "vk arenas: class C not placed: {e}"
                    );
                }
                return None;
            }
        };
        let mut st = self.lock();
        // The address was free when the target was found; what is recorded
        // there now is stale (freed unseen).
        st.remove_overlapping(at, at + len);
        // Registered before it is homed, so no recorder is told of a home
        // whose arena is missing.
        card.add_arena(id, made.vk);
        let home = Home {
            class: Class::CardArena,
            kind: Kind::CardMapped,
            arena: id,
            offset: 0,
        };
        if !insert_home(&card, Range::new(at, len), home) {
            st.release(&card, id, made.handle);
            st.counters.class_c_home_refused += 1;
            return None;
        }
        st.reservations.insert(
            at,
            Rec {
                r: Reservation {
                    at,
                    len: size as u64,
                    protect: PLACED_PROTECT,
                    kind: PLACED_KIND,
                    committed: vec![Range::new(at, len)],
                },
                bind: Bind::ClassC {
                    arena: id,
                    handle: made.handle,
                    home_len: len,
                    confirmed: false,
                },
            },
        );
        st.counters.bar_arenas += 1;
        st.counters.bar_bytes += len;
        st.counters.class_c_placed += 1;
        Some(at as usize)
    }

    /// The engine exists: keeps the card, installs the unbound hook (one
    /// closure over `self`), and replays every recorded reservation as
    /// `on_reserved`/`on_committed` would have, in address order.
    pub(crate) fn attach(self: &Arc<Self>, card: Arc<dyn Card>) {
        // The hook can outlive the glue's owner; it holds no strong ref.
        let me = Arc::downgrade(self);
        card.set_unbound_hook(Box::new(move |id| me.upgrade()?.on_unbound(id)));
        let mut st = self.lock();
        st.card = Some(card);
        let starts: Vec<u64> = st.reservations.keys().copied().collect();
        for at in starts {
            st.home(at);
        }
    }

    /// The unbound hook's body: makes class A arena `id`'s Vulkan object (one
    /// `HostImport` over the committed extent, 4 KiB aligned), registers it
    /// (`add_arena`) and returns it. Idempotent: a second caller waits for
    /// the first's import and gets its object (the lock is not held across
    /// the import). `None` for an arena that isn't a class A arena of ours,
    /// or if the import fails.
    pub(crate) fn on_unbound(&self, id: ArenaId) -> Option<ArenaVk> {
        let mut st = self.lock();
        loop {
            let card = st.card.clone()?;
            let at = *st.arena_at.get(&id)?;
            let (bound, extent, runs) = {
                let rec = st.reservations.get(&at)?;
                let Bind::ClassA { bound, .. } = &rec.bind else {
                    return None;
                };
                (
                    bound.as_ref().map(|b| b.vk),
                    rec.extent(),
                    rec.r.committed.len(),
                )
            };
            if bound.is_some() {
                return bound;
            }
            if st.in_flight.contains(&id) {
                st.wait();
                continue;
            }
            if extent == 0 {
                if st.logged_imports.insert(at) {
                    tracing::warn!(
                        at = format_args!("{at:#x}"),
                        "vk arenas: the reservation's base is not committed: nothing to import (logged once)"
                    );
                }
                return None;
            }
            if runs > 1 && st.logged_imports.insert(at) {
                tracing::warn!(
                    at = format_args!("{at:#x}"),
                    "vk arenas: commits with a gap: only the run from the base is imported (logged once)"
                );
            }
            let len = extent.next_multiple_of(IMPORT_ALIGN);
            st.in_flight.insert(id);
            drop(st);
            // WP-M21: the PC's free RAM around the import (run 1133: does
            // importing a title range make it resident and unpageable?).
            let free_before = crate::framelog::free_mb();
            let made = card.import(id, at, len);
            let free_after = crate::framelog::free_mb();
            st = self.lock();
            st.in_flight.remove(&id);
            self.done.notify_all();
            let made = match made {
                Ok(m) => m,
                Err(e) => {
                    tracing::warn!(
                        at = format_args!("{at:#x}"),
                        "vk arenas: host import failed: {e}"
                    );
                    return None;
                }
            };
            // The reservation may have been reused, or grown, meanwhile.
            let still = st.arena_at.get(&id) == Some(&at)
                && st.reservations.get(&at).is_some_and(|rec| {
                    matches!(rec.bind, Bind::ClassA { bound: None, .. })
                        && rec.extent().next_multiple_of(IMPORT_ALIGN) == len
                });
            if !still {
                // Retired with the lock dropped (the epoch and `Retire`
                // take the submitter's lock); then looked at again.
                let gone = st.arena_at.get(&id) != Some(&at);
                drop(st);
                card.retire(made.handle, card.latest_epoch());
                if gone {
                    return None;
                }
                st = self.lock();
                continue;
            }
            card.add_arena(id, made.vk);
            if let Some(rec) = st.reservations.get_mut(&at)
                && let Bind::ClassA { bound, .. } = &mut rec.bind
            {
                *bound = Some(Bound {
                    handle: made.handle,
                    extent: len,
                    vk: made.vk,
                });
            }
            st.counters.host_imports += 1;
            st.counters.host_import_bytes += len;
            tracing::info!(
                at = format_args!("{at:#x}"),
                len_mb = len >> 20,
                free_before_mb = free_before,
                free_after_mb = free_after,
                held_mb = st.counters.host_import_bytes >> 20,
                "vk arenas: host import made (PC free RAM around it)"
            );
            return Some(made.vk);
        }
    }

    /// xmem got no address for a placeholder under vk (`[POOL_BASE,
    /// POOL_END)` is full): counted (`window_full`) and logged loudly.
    pub(crate) fn placeholder_refused(&self, len: usize) {
        self.lock()
            .window_full(0, len as u64, "was refused by the OS in");
    }

    pub(crate) fn counters(&self) -> Counters {
        self.lock().counters
    }

    /// WP-M18: the title heap gave `[at, at + len)` back (a dedicated block):
    /// the home goes now and the import is retired at the latest submitted
    /// epoch, as for reuse. Nothing happens for addresses with no record.
    pub(crate) fn on_released(&self, at: u64, len: u64) {
        if len == 0 {
            return;
        }
        self.lock().remove_overlapping(at, at.saturating_add(len));
    }

    /// WP-M18: runs `f` once the card has passed everything submitted so far
    /// (at once if there is no card yet: nothing was submitted). `f` runs on
    /// the watcher thread, or here; the glue's lock is not held.
    pub(crate) fn after_latest(&self, f: Box<dyn FnOnce() + Send>) {
        let card = self.lock().card.clone();
        match card {
            Some(card) => {
                let last = card.latest_epoch();
                card.defer(last, f);
            }
            None => f(),
        }
    }

    /// WP-M18: the bytes of every texture over `[at, at + len)` changed (the
    /// CPU wrote them; the write watch saw it): `Engine::mark_textures`.
    /// Without an engine yet, nothing: no texture exists to mark.
    pub(crate) fn mark_textures(&self, at: u64, len: u64) {
        let card = self.lock().card.clone();
        if let Some(card) = card {
            card.engine().mark_textures(Range::new(at, len));
        }
    }

    /// Whether a recorded reservation covers `at` (a diagnostic: is this
    /// address one the title reserved?).
    pub(crate) fn covers(&self, at: u64) -> bool {
        self.lock()
            .reservations
            .range(..=at)
            .next_back()
            .is_some_and(|(_, rec)| at < rec.end())
    }

    /// WP-M20a: which kind of title memory the recorded reservation covering
    /// `at` is, and its extent `(base, len)`; `None` when no recorded
    /// reservation covers `at`.
    pub(crate) fn locate(&self, at: u64) -> Option<(Held, u64, u64)> {
        let st = self.lock();
        let (&base, rec) = st.reservations.range(..=at).next_back()?;
        if at >= rec.end() {
            return None;
        }
        let kind = match rec.bind {
            Bind::ClassC { .. } => Held::ClassC,
            Bind::Placeholder => Held::ClassB,
            _ if is_placeholder(rec.r.kind) => Held::ClassB,
            _ => Held::TitleA,
        };
        Some((kind, base, rec.end() - base))
    }

    /// The recorded reservation that starts at `at`.
    pub(crate) fn reservation(&self, at: usize) -> Option<Reservation> {
        self.lock()
            .reservations
            .get(&(at as u64))
            .map(|rec| rec.r.clone())
    }
}

/// The process-global instance, made on first use.
/// Active `VICTORY_VK_RING_VRAM=1` DMA pair: `(host_import_buf, vram_shadow_buf, len)`.
static RING_VRAM_DMA: OnceLock<(ash::vk::Buffer, ash::vk::Buffer, u64)> = OnceLock::new();

/// T3.1: the ring's title address, bytes and the device address of its
/// `DEVICE_LOCAL` copy (`VICTORY_VK_RING_VRAM=1`).
static RING_VRAM_AT: OnceLock<(u64, u64, u64)> = OnceLock::new();

/// T3.1 (`VICTORY_VK_BINDLESS_VIEWS=1`, root SRV `t251`): the ring's title
/// address, bytes and the device address of its VRAM copy, if the ring is
/// homed there (`bindless::home_of` decides whether it holds the view
/// heap's records whole).
pub(crate) fn ring_vram_at() -> Option<(u64, u64, u64)> {
    RING_VRAM_AT.get().copied()
}

/// Records dirty-page `vkCmdCopyBuffer` syncs from the `MEM_WRITE_WATCH` host
/// ring into the contiguous `DEVICE_LOCAL` VRAM ring shadow (`VICTORY_VK_RING_VRAM=1`).
/// Called from `Textures::on_release` inside the submission's prelude command buffer.
/// Returns the ns it waited for the write-watch prefetch (H24 Cut 1,
/// `vram_home::ring_ww_async`).
pub(crate) fn sync_ring_vram(
    d: &ash::Device,
    cb: ash::vk::CommandBuffer,
    p: &mut victory_vk::mem::release::Prepared,
) -> u64 {
    use ring_dma_stats::*;
    let Some(&(host_buf, vram_buf, len)) = RING_VRAM_DMA.get() else {
        return 0;
    };

    let coalesce_on = {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var("VICTORY_VK_RING_COALESCE_BATCH").map_or(true, |v| v != "0")
        })
    };
    if coalesce_on && p.skip_ring_sync {
        SKIPPED.fetch_add(1, Relaxed);
        return 0;
    }
    if let Some(qc) = Q_CALLS.get(p.queue_idx as usize) {
        qc.fetch_add(1, Relaxed);
    }

    let t0 = std::time::Instant::now();
    // H24 Cut 1: the drain this release kicked on `vk-ring-ww`, if any
    // (`vram_home::ring_ww_async`); `wait_ns` of `ww_ns` waited for it.
    #[cfg(windows)]
    let (spans, wait_ns) = crate::vram_home::take_vk_ring_vram_dirty_spans_prefetched();
    #[cfg(not(windows))]
    let (spans, wait_ns): (Vec<(u64, u64)>, u64) = (Vec::new(), 0);
    let ww_ns = t0.elapsed().as_nanos() as u64;
    WW_NS.fetch_add(ww_ns, Relaxed);
    WW_WAIT_NS.fetch_add(wait_ns, Relaxed);
    if spans.is_empty() {
        EMPTY.fetch_add(1, Relaxed);
        return wait_ns;
    }
    let mut total_bytes = 0u64;
    let mut regions = Vec::with_capacity(spans.len());
    for (off, sz) in spans {
        if off >= len {
            continue;
        }
        let sz = sz.min(len - off);
        if sz == 0 {
            continue;
        }
        total_bytes += sz;
        MIN_OFF.fetch_min(off, Relaxed);
        MAX_END.fetch_max(off + sz, Relaxed);
        regions.push(ash::vk::BufferCopy {
            src_offset: off,
            dst_offset: off,
            size: sz,
        });
    }
    if regions.is_empty() {
        return wait_ns;
    }
    // H18a (`VICTORY_VK_RING_TRANSFER`, on; `=0` off): the copies go to the
    // copy lane (`victory_vk::submit::ring_transfer_on`, its order notes):
    // no barrier pair on this queue, and this batch and every other
    // queue's next one wait for them on the transfer timeline.
    if p.ring_transfer {
        let t_cmd = std::time::Instant::now();
        let n = regions.len() as u64;
        match &mut p.ring_copies {
            Some(c) if c.src == host_buf && c.dst == vram_buf => c.regions.extend(regions),
            slot => {
                *slot = Some(victory_vk::mem::release::RingCopies {
                    src: host_buf,
                    dst: vram_buf,
                    regions,
                })
            }
        }
        TX_SUBS.fetch_add(1, Relaxed);
        SUBS.fetch_add(1, Relaxed);
        COPIES.fetch_add(n, Relaxed);
        BYTES.fetch_add(total_bytes, Relaxed);
        CMD_NS.fetch_add(t_cmd.elapsed().as_nanos() as u64, Relaxed);
        ring_dma_line();
        return wait_ns;
    }
    use ash::vk;
    let before = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
    let after = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
    // SAFETY: `cb` is recording; both buffers live for the process lifetime.
    let t_cmd = std::time::Instant::now();
    unsafe {
        d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&before));
        d.cmd_copy_buffer(cb, host_buf, vram_buf, &regions);
        d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&after));
    }
    let cmd_ns = t_cmd.elapsed().as_nanos() as u64;
    p.wrote = true;

    SUBS.fetch_add(1, Relaxed);
    COPIES.fetch_add(regions.len() as u64, Relaxed);
    BYTES.fetch_add(total_bytes, Relaxed);
    CMD_NS.fetch_add(cmd_ns, Relaxed);
    ring_dma_line();
    wait_ns
}

/// [`sync_ring_vram`]'s counters since its last 10 s line.
mod ring_dma_stats {
    use std::sync::OnceLock;
    use std::sync::atomic::AtomicU64;
    pub(super) static SUBS: AtomicU64 = AtomicU64::new(0);
    /// H18a: of `SUBS`, the DMAs handed to the copy lane.
    pub(super) static TX_SUBS: AtomicU64 = AtomicU64::new(0);
    pub(super) static EMPTY: AtomicU64 = AtomicU64::new(0);
    pub(super) static SKIPPED: AtomicU64 = AtomicU64::new(0);
    pub(super) static Q_CALLS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    pub(super) static COPIES: AtomicU64 = AtomicU64::new(0);
    pub(super) static BYTES: AtomicU64 = AtomicU64::new(0);
    pub(super) static WW_NS: AtomicU64 = AtomicU64::new(0);
    /// H24 Cut 1: of `WW_NS`, the wait for the `vk-ring-ww` prefetch.
    pub(super) static WW_WAIT_NS: AtomicU64 = AtomicU64::new(0);
    pub(super) static CMD_NS: AtomicU64 = AtomicU64::new(0);
    pub(super) static MIN_OFF: AtomicU64 = AtomicU64::new(u64::MAX);
    pub(super) static MAX_END: AtomicU64 = AtomicU64::new(0);
    pub(super) static START: OnceLock<std::time::Instant> = OnceLock::new();
    pub(super) static LAST_MS: AtomicU64 = AtomicU64::new(0);
}

/// [`sync_ring_vram`]'s 10 s line (H18a: `transfer_q`, whether the DMA ran
/// on the copy lane, and the submitter's copy-lane counts: `tx=DMAs/zero
/// fills/cross-queue waits/regions`).
fn ring_dma_line() {
    use ring_dma_stats::*;
    let now_ms = START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
        + 1;
    let prev = LAST_MS.load(Relaxed);
    if now_ms.saturating_sub(prev) >= 10_000
        && LAST_MS
            .compare_exchange(prev, now_ms, Relaxed, Relaxed)
            .is_ok()
    {
        let subs = SUBS.swap(0, Relaxed);
        let empty = EMPTY.swap(0, Relaxed);
        let skipped = SKIPPED.swap(0, Relaxed);
        let q0 = Q_CALLS[0].swap(0, Relaxed);
        let q1 = Q_CALLS[1].swap(0, Relaxed);
        let q2 = Q_CALLS[2].swap(0, Relaxed);
        let copies = COPIES.swap(0, Relaxed);
        let bytes = BYTES.swap(0, Relaxed);
        let ww_ms = WW_NS.swap(0, Relaxed) / 1_000_000;
        let ww_wait_ms = WW_WAIT_NS.swap(0, Relaxed) / 1_000_000;
        let cmd_ms = CMD_NS.swap(0, Relaxed) / 1_000_000;
        let min_o = MIN_OFF.swap(u64::MAX, Relaxed);
        let max_e = MAX_END.swap(0, Relaxed);
        let tx_subs = TX_SUBS.swap(0, Relaxed);
        let tx = victory_vk::submit::ring_tx_counts();
        tracing::info!(
            subs,
            transfer_q = tx_subs > 0,
            tx_subs,
            tx = format_args!("{}/{}/{}/{}", tx[0], tx[1], tx[2], tx[3]),
            // H33: ring DMAs on the ring lane / card items that waited on it.
            ring_lane = format_args!("{}/{}", tx[4], tx[5]),
            empty,
            skipped,
            q = format_args!("{q0}/{q1}/{q2}"),
            copies,
            mb = format_args!("{:.1}", bytes as f64 / (1024.0 * 1024.0)),
            avg_kb = bytes.checked_div(subs).map_or(0, |v| v >> 10),
            ww_ms,
            ring_ww_wait_ms = ww_wait_ms,
            cmd_ms,
            span_mb = format_args!(
                "{}..{}",
                if min_o == u64::MAX { 0 } else { min_o >> 20 },
                max_e >> 20
            ),
            "vk ring_vram DMA sync (10 s)"
        );
    }
}

pub(crate) fn global() -> &'static Arc<Arenas> {
    static GLOBAL: OnceLock<Arc<Arenas>> = OnceLock::new();
    GLOBAL.get_or_init(|| Arc::new(Arenas::new()))
}

/// Whether this process runs the Vulkan backend (the call sites' `if vk`).
pub(crate) fn active() -> bool {
    crate::backend::selected() == crate::backend::Backend::Vk
}

/// For xmem under vk: the window a placeholder may be reserved in:
/// `[max(lowest, PLACEHOLDER_FLOOR), min(highest, POOL_END - 1)]` (inclusive,
/// as xmem has them), or `None` if the request lies outside it (32-bit
/// requests stay where Windows puts them, below 4 GiB: inside the pool
/// window, so homed all the same).
pub fn placeholder_window(lowest: usize, highest: usize) -> Option<(usize, usize)> {
    let lo = lowest.max(PLACEHOLDER_FLOOR as usize);
    let hi = highest.min(POOL_END as usize - 1);
    (lo <= hi).then_some((lo, hi))
}

/// Call site (watch.rs `title_memory_reserved`): [`Arenas::on_reserved`] on
/// the global instance. Under vk only.
pub fn on_reserved(at: usize, len: usize, protect: u32, kind: u32) {
    register();
    let outside = global().reserved(at, len, protect, kind);
    debug_assert!(
        !outside,
        "vk arenas: placeholder {at:#x} + {len:#x} is outside the pool window [0, 2^37)"
    );
}

/// Call site (watch.rs `title_memory_committed`).
pub fn on_committed(at: usize, len: usize) {
    register();
    global().on_committed(at, len);
}

/// WP-M24: `VICTORY_VK_CLASS_C` from its text: only `1` places class C on the
/// card; `0` and anything else leave it class A. (Unset is `1` in
/// [`class_c_on`], the production profile, runs 2072..2089.)
pub(crate) fn parse_class_c(text: Option<&str>) -> bool {
    text.is_some_and(|v| v.trim() == "1")
}

/// WP-M24: `VICTORY_VK_CLASS_C`, read once.
pub(crate) fn class_c_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let v = std::env::var("VICTORY_VK_CLASS_C").unwrap_or_else(|_| "1".into());
        parse_class_c(Some(&v))
    })
}

/// Call site (vram_home.rs `reserve`): [`Arenas::reserve_class_c`] on the
/// global instance under the knob.
pub fn place_class_c(size: usize, lowest: usize, highest: usize) -> Option<usize> {
    register();
    // Main 12-04 (runs 1290/1293): with class C on, the title's first
    // write-combined reservation came before the card (`no card yet`), so it
    // stayed a class A host import the card read over PCIe (3-30 GB/s, its
    // own memory idle). Make the backend now, as the D3D12 VRAM home makes
    // its host; the engine hooks attach the card before the placement.
    if class_c_on() {
        let _ = crate::backend::vk();
    }
    global().reserve_class_c(class_c_on(), size, lowest, highest)
}

/// Wave 41: place the `0x8404` ring tail `[at, at + len)` directly as a Class C
/// `BarArena` (GDDR7 ReBAR VRAM).
pub fn place_ring_bar(at: usize, len: usize) -> bool {
    register();
    if !class_c_on() {
        return false;
    }
    let _ = crate::backend::vk();
    global().place_ring_bar(at as u64, len as u64)
}

/// Call site (xmem: `VirtualAlloc2` returned null for a placeholder).
pub fn placeholder_refused(len: usize) {
    register();
    global().placeholder_refused(len);
    debug_assert!(
        false,
        "vk arenas: no room for a placeholder of {len:#x} bytes in the pool window [0, 2^37)"
    );
}

/// The backend exists: [`Arenas::attach`] on the global instance with the
/// real card. Replays and sets the hook.
pub fn attach(backend: &'static victory_vk::backend::Backend) {
    global().attach(Arc::new(BackendCard::new(backend)));
}

/// Registers [`attach`] with `on_vk_engine` once (the call-site functions
/// call it first, so a reservation before the engine exists is recorded).
pub fn register() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        global();
        crate::backend::on_vk_engine(|_| {
            if let Some(backend) = crate::backend::vk() {
                attach(backend);
            }
        });
    });
}

/// The counters of the global instance (the house report).
pub fn counters() -> Counters {
    global().counters()
}

#[cfg(test)]
mod tests;
