//! Arena glue for the Vulkan backend (`VICTORY_BACKEND=vk`, bring-up rung 2):
//! gives every title arena a home in the memory engine's range table and,
//! for classes A and C, a Vulkan object in the backend's address table.
//! Package WP-M10 (vk-mem). Spec: victory-notes/vk/mem-arena-glue-2026-12-02.md.
//!
//! **Skeleton and tests only (phase 1).** The signatures and the tests in
//! `vk_arenas/tests.rs` are the contract; every body is `todo!("WP-M10")`
//! until the body phase. The tests pin the spec, not an implementation.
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
//! - **Class B, placeholders** (`kind` has `PAGES_64K` and no `MEM_COMMIT`),
//!   and the 0x8404 ring with them: one `Home { Section, CardOnly,
//!   SPARSE_ARENA, offset: at - POOL_BASE }` per placeholder. The pool arena
//!   is the backend's own (registered at start-up, never made or removed
//!   here). A split of a placeholder is never reported (xmem returns early),
//!   so it needs nothing: the part resolves through the placeholder's home.
//!   xmem raises a placeholder's lowest address to [`POOL_BASE`] under vk
//!   ([`placeholder_window`]); a placeholder outside `[POOL_BASE, POOL_END)`
//!   gets no home and is counted as a window-full event.
//! - **Class C** (write-combined, 2 MiB pages, committed): `place_class_c`
//!   (xmem, for `vram_home_reserve`) asks the card for a free target
//!   ([`Card::target`], victory-vk `platform::target`), places a `BarArena`
//!   there, registers it and inserts `Home { CardArena, CardMapped, id, 0 }`.
//!   The notices xmem sends afterwards for the same address confirm it. Below
//!   `MIN_PLACED`, or when placement fails, it returns `None`, xmem reserves
//!   as usual, and the reservation is class A.
//! - **Class A, lazy** (main 12-02): a committed, non-placeholder
//!   reservation not placed as class C gets a `Home { InPlace, PcCached, id,
//!   0 }` with a fresh arena id and no Vulkan object. When the card first
//!   names an address in it the resolver misses (`Miss::Unbound`) and calls
//!   the hook this module installs ([`Arenas::on_unbound`]): one `HostImport`
//!   over the committed extent (4 KiB aligned), once, under a lock, then
//!   `add_arena`. A later commit that grows an imported reservation replaces
//!   the import; the old one is retired at the latest submitted epoch.
//! - **Reuse is free.** Frees are never seen: a new reservation overlapping
//!   existing homes first removes them whole (range table, `remove_arena`
//!   for arenas that have one, the Vulkan object retired). The pool arena is
//!   never removed.
//! - **Arena ids** count up from 1 and assert below `u32::MAX - 1`
//!   (`SPARSE_ARENA` and the bar probe stay reserved), never reused.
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
//! # Call sites (body phase)
//!
//! Each is a minimal `if vk { vk_arenas::… }` in front of the D3D12 code;
//! the points are marked `WP-M10` in watch.rs, vram_home.rs and xmem.rs.

// Skeleton: goes with the last `todo!()`.
#![allow(unused_variables, dead_code)]

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

use victory_mem::{ArenaId, Engine, GpuEpoch, Range};
use victory_vk::addr::{ArenaVk, UnboundHook};

/// First title address of the sparse pool window (class B placeholders).
pub(crate) const POOL_BASE: u64 = victory_vk::mem::sparse::POOL_BASE;
/// One past the pool window: `POOL_BASE + POOL_SIZE` (2^37).
pub(crate) const POOL_END: u64 = POOL_BASE + victory_vk::mem::sparse::POOL_SIZE;
/// The pool's arena (the backend registers its buffer at start-up).
pub(crate) const SPARSE_ARENA: ArenaId = victory_vk::backend::SPARSE_ARENA;
/// Smallest class C arena that places (below it: class A).
pub(crate) const MIN_PLACED: u64 = victory_vk::mem::bar::MIN_PLACED;
/// A host import's alignment (4 KiB on NVIDIA).
pub(crate) const IMPORT_ALIGN: u64 = 4096;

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
    /// `Backend::add_arena` (replaces an earlier object of the same id).
    fn add_arena(&self, arena: ArenaId, vk: ArenaVk);
    /// `Backend::remove_arena`; `Err` if the arena has no object.
    fn remove_arena(&self, arena: ArenaId) -> Result<(), String>;
    /// The latest submitted epoch (what may still use an object).
    fn latest_epoch(&self) -> GpuEpoch;
    /// Frees the object `handle` once `last` has passed (through `Retire`).
    fn retire(&self, handle: u64, last: GpuEpoch);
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
}

enum Object {
    Import(victory_vk::mem::host_import::HostImport),
    Bar(victory_vk::mem::bar::BarArena),
}

impl BackendCard {
    pub(crate) fn new(backend: &'static victory_vk::backend::Backend) -> BackendCard {
        todo!("WP-M10")
    }
}

impl Card for BackendCard {
    fn engine(&self) -> Arc<Engine> {
        todo!("WP-M10")
    }
    fn target(&self, len: u64, lowest: u64, highest: u64) -> Option<u64> {
        todo!("WP-M10")
    }
    fn import(&self, arena: ArenaId, at: u64, len: u64) -> Result<Made, String> {
        todo!("WP-M10")
    }
    fn place_bar(&self, arena: ArenaId, at: u64, len: u64) -> Result<Made, String> {
        todo!("WP-M10")
    }
    fn add_arena(&self, arena: ArenaId, vk: ArenaVk) {
        todo!("WP-M10")
    }
    fn remove_arena(&self, arena: ArenaId) -> Result<(), String> {
        todo!("WP-M10")
    }
    fn latest_epoch(&self) -> GpuEpoch {
        todo!("WP-M10")
    }
    fn retire(&self, handle: u64, last: GpuEpoch) {
        todo!("WP-M10")
    }
    fn set_unbound_hook(&self, hook: UnboundHook) -> bool {
        todo!("WP-M10")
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

/// Counters (all-time, since the arenas were made; the house report logs
/// them). Q1: host-import objects and bytes; also bar arenas, the
/// placeholders' total size, and window-full events (Q3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    /// `HostImport` objects made.
    pub host_imports: u64,
    /// Bytes of those imports.
    pub host_import_bytes: u64,
    /// `BarArena` objects made.
    pub bar_arenas: u64,
    /// Bytes of those arenas.
    pub bar_bytes: u64,
    /// Bytes of placeholders given a class B home.
    pub placeholder_bytes: u64,
    /// Placeholders that found no room in `[POOL_BASE, POOL_END)`: refused
    /// by the OS for want of room, or reported outside the window.
    pub window_full: u64,
}

/// Arena ids: count up from 1; never `SPARSE_ARENA` (`u32::MAX - 1`) or the
/// bar probe's `u32::MAX`; never reused.
#[derive(Debug)]
pub(crate) struct Ids {
    next: u32,
}

impl Ids {
    pub(crate) fn new() -> Ids {
        todo!("WP-M10")
    }
    /// Tests: an allocator whose next id is `next`.
    pub(crate) fn starting_at(next: u32) -> Ids {
        todo!("WP-M10")
    }
    /// The next id. Asserts (panics) rather than hand out `u32::MAX - 1` or
    /// above.
    pub(crate) fn next(&mut self) -> ArenaId {
        todo!("WP-M10")
    }
}

/// The glue's state: the reservation record, the id allocator, what is
/// bound to which arena, and the counters. One process-global instance
/// ([`global`]) serves the call sites; tests make their own.
pub(crate) struct Arenas {
    state: Mutex<State>,
}

struct State {
    card: Option<Arc<dyn Card>>,
    ids: Ids,
    /// By start address.
    reservations: BTreeMap<u64, Reservation>,
    counters: Counters,
    // The body phase adds: arena → (reservation, handle, imported extent).
}

impl Arenas {
    pub(crate) fn new() -> Arenas {
        todo!("WP-M10")
    }

    /// Tests: with a given id allocator.
    pub(crate) fn with_ids(ids: Ids) -> Arenas {
        todo!("WP-M10")
    }

    /// A reservation `[at, at + len)` with the title's `protect` and `kind`.
    /// Recorded always (replacing what was recorded at its addresses). With
    /// a card: overlapping homes are removed first (reuse is free; a class C
    /// arena placed for exactly this range by [`Arenas::place_class_c`] is
    /// confirmed, not removed); then a placeholder gets its class B home, a
    /// committed reservation its class A home (a recorded class C arena
    /// keeps its home).
    pub(crate) fn on_reserved(&self, at: usize, len: usize, protect: u32, kind: u32) {
        todo!("WP-M10")
    }

    /// `[at, at + len)` was committed (4 KiB aligned): recorded as a
    /// committed run; with a card, a class A home is made or its extent
    /// grown (an imported one is replaced). Nothing is imported here.
    pub(crate) fn on_committed(&self, at: usize, len: usize) {
        todo!("WP-M10")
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
        todo!("WP-M10")
    }

    /// The engine exists: keeps the card, installs the unbound hook (one
    /// closure over `self`), and replays every recorded reservation as
    /// `on_reserved`/`on_committed` would have, in address order.
    pub(crate) fn attach(self: &Arc<Self>, card: Arc<dyn Card>) {
        todo!("WP-M10")
    }

    /// The unbound hook's body: makes class A arena `id`'s Vulkan object (one
    /// `HostImport` over the committed extent, 4 KiB aligned), registers it
    /// (`add_arena`) and returns it. Idempotent under a lock: a second
    /// caller gets the first's object. `None` for an arena that isn't a
    /// class A arena of ours, or if the import fails.
    pub(crate) fn on_unbound(&self, id: ArenaId) -> Option<ArenaVk> {
        todo!("WP-M10")
    }

    /// xmem got no address for a placeholder under vk (`[POOL_BASE,
    /// POOL_END)` is full): counted (`window_full`) and logged loudly.
    pub(crate) fn placeholder_refused(&self, len: usize) {
        todo!("WP-M10")
    }

    /// Removes every home overlapping `[at, at + len)` whole (not just the
    /// overlap): range table, then `remove_arena` for each arena that has a
    /// Vulkan object, then its object retired at `latest_epoch()`. Never
    /// touches `SPARSE_ARENA`. Private: tests go through `on_reserved`.
    fn remove_overlapping(&self, at: u64, len: u64) {
        todo!("WP-M10")
    }

    pub(crate) fn counters(&self) -> Counters {
        todo!("WP-M10")
    }

    /// The recorded reservation that starts at `at`.
    pub(crate) fn reservation(&self, at: usize) -> Option<Reservation> {
        todo!("WP-M10")
    }
}

/// The process-global instance, made on first use.
pub(crate) fn global() -> &'static Arc<Arenas> {
    todo!("WP-M10")
}

/// For xmem under vk: the window a placeholder may be reserved in:
/// `[max(lowest, POOL_BASE), min(highest, POOL_END - 1)]` (inclusive, as
/// xmem has them), or `None` if the request lies outside the pool window.
pub fn placeholder_window(lowest: usize, highest: usize) -> Option<(usize, usize)> {
    todo!("WP-M10")
}

/// Call site (watch.rs `title_memory_reserved`): [`Arenas::on_reserved`] on
/// the global instance. Under vk only.
pub fn on_reserved(at: usize, len: usize, protect: u32, kind: u32) {
    todo!("WP-M10")
}

/// Call site (watch.rs `title_memory_committed`).
pub fn on_committed(at: usize, len: usize) {
    todo!("WP-M10")
}

/// Call site (vram_home.rs `reserve`).
pub fn place_class_c(size: usize, lowest: usize, highest: usize) -> Option<usize> {
    todo!("WP-M10")
}

/// Call site (xmem: `VirtualAlloc2` returned null for a placeholder).
pub fn placeholder_refused(len: usize) {
    todo!("WP-M10")
}

/// The backend exists: [`Arenas::attach`] on the global instance with the
/// real card. Replays and sets the hook.
pub fn attach(backend: &'static victory_vk::backend::Backend) {
    todo!("WP-M10")
}

/// Registers [`attach`] with `on_vk_engine` once (the call-site branches call
/// it first, so a reservation before the engine exists is recorded).
pub fn register() {
    todo!("WP-M10")
}

/// The counters of the global instance (the house report).
pub fn counters() -> Counters {
    todo!("WP-M10")
}

#[cfg(test)]
mod tests;
