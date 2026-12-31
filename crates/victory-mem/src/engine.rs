//! The memory engine as one object: the tables plus the order they must be
//! used in at a submission. **Proposed seam** (vk-mem → vk-lead, 12-02):
//! the backend holds one `Engine` instead of `Mutex<PageTable>`,
//! `Mutex<OwnershipTable>` and a `WriteLog` side by side (review re-2
//! C-new-1.2), and calls the few entry points below. The ordering rules
//! then live here, where CPU tests check them, not in `submit.rs`.
//! Owner: vk-mem (WP-M5).
//!
//! **A submission** (submitting thread, in submission order):
//! 1. [`begin_submission`](Engine::begin_submission)`(frame, named)`:
//!    names the lists' `Recorded::named` ranges (so a list executed twice,
//!    or recorded before an earlier submission's take, is covered; see
//!    `PageTable::take_newly_named`), drains the write log, filters the
//!    pushes through ownership (push before claim, run 942; inexact never
//!    over card bytes, run 498), then takes the newly named pages.
//! 2. The backend allocates backing for `plan.back` and reports each page
//!    with [`backed`](Engine::backed).
//! 3. [`arm`](Engine::arm): write guards go on the newly backed pages and
//!    back on the pushed units that aren't hot (WP-M6), through the
//!    registered [`Protector`]. **This comes before any byte is copied**:
//!    a store after the copy has read its bytes must fault, or it is lost.
//!    A store between the arm and the copy is in the copy and also logged:
//!    pushed twice, harmless.
//! 4. The backend copies: fills of `plan.back` from current title bytes (or
//!    zero), and the pushes. Each push of whole guard units asks
//!    `guards.changed(run, bytes)` first and drops same-value units.
//! 5. [`take_binds`](Engine::take_binds): the sparse binds, in order (new
//!    backing at every alias, alias binds from xmem maps, zero binds from
//!    reclaim, parking binds for a backing that lost its last address). The
//!    release uses [`take_binds_resolving`](Engine::take_binds_resolving),
//!    which also resolves the lists' card-written ranges to physical runs in
//!    the same hold of the page table's lock, for step 7.
//!    `begin_submission` has already taken back the backing of CPU-owned
//!    parked pages ([`SubmissionPlan::free`]; WP-M13).
//! 6. The backend records: pushes, fills, binds, prelude, then the lists.
//! 7. [`end_submission`](Engine::end_submission)`(gpu_writes, epoch)`: the
//!    lists' card-written ranges are claimed from `epoch` (resolved to
//!    physical pages now: the sparse binds follow the page table in
//!    submission order, so "now" is what the card will write through), and
//!    claimed pages become no-access.
//! 7b. [`claim_written`](Engine::claim_written)`(gpu_writes, seq0, epoch)`:
//!    step 7 after the fact (WP-M27), for writes only known once the list
//!    has run (the shader's own report). The recorder captures
//!    [`map_seq`](Engine::map_seq) with its address snapshot; the claim
//!    resolves the ranges through today's page table but skips the pages
//!    whose slot changed since (counted in `claim_written_remapped`), so a
//!    remap between the record and the claim can't land on the wrong page.
//!    Unbacked pages are skipped and counted (`claim_written_unbacked`);
//!    the rest is step 7.
//!
//! **CPU touches** (title threads, WP-M6): xmem's fault handler resolves the
//! faulting address to a physical page and calls
//! [`on_touch`](Engine::on_touch), which opens a write-guarded unit (and
//! logs it), or fetches a card-owned page through the registered
//! [`CopyBackExec`] and waits. Without a registered protector (tests,
//! Linux), nothing is guarded and `on_touch` answers `NotOurs`.
//!
//! **CPU watches** (title threads, WP-M19): [`watch_cpu`](Engine::watch_cpu),
//! [`take_cpu_writes`](Engine::take_cpu_writes) and
//! [`unwatch_cpu`](Engine::unwatch_cpu) tell the title's own writes to a
//! class B range (the shader-visible descriptor heaps: written with no API
//! call, where the kernel's write watch can't reach). The range's physical
//! pages are write-guarded as above but never backed or pushed; a fault is
//! recorded in the watch (`Touch::Watched`), and a take reports the dirty
//! 4 KiB units as title ranges. Hot units stay open and are hashed at each
//! take. The watch follows [`map`](Engine::map)/[`unmap`](Engine::unmap) of
//! the address. Design and the no-lost-write argument: `guard/watch.rs`.
//! Locks: only `protect` and the guard table (below), never a backend lock;
//! the page bytes are read with none held.
//!
//! **Writers** (any thread): [`record`](Engine::record) and
//! [`record_phys`](Engine::record_phys). **xmem** (any thread):
//! [`map`](Engine::map), [`unmap`](Engine::unmap),
//! [`drop_section`](Engine::drop_section), [`edit_ranges`](Engine::edit_ranges).
//! **Descriptors** (title threads): [`pin`](Engine::pin)/[`unpin`](Engine::unpin)
//! as heap records over class B are written and overwritten.
//! **CPU readers** (any thread): [`acquire_for_cpu`](Engine::acquire_for_cpu),
//! then the backend's copy-back, then `owners.finish_cpu_acquire`.
//! **Budget** (submitting thread, between submissions):
//! [`reclaim_sections`](Engine::reclaim_sections).
//!
//! **Snapshots.** [`ranges`](Engine::ranges) returns the current
//! `Arc<RangeTable>`. Each thread caches the last snapshot it saw with its
//! generation; a call reads one shared generation counter (a load, never a
//! store, so no cache line bounces between threads) and takes the publish
//! lock only when the generation moved (arena or placeholder made or gone).

//!
//! **Protections follow the guard table exactly** (vk-mem, WP-M5): every
//! change of the guard table and the protector call that applies it happen
//! together under one lock (`protect`), so the OS-side protection of a page
//! never ends in a different state than the table says (a fault's "open"
//! landing after a concurrent claim's "no access" would leave a card-owned
//! page readable). That lock is never held across a copy-back.

use std::cell::{Cell, RefCell};
use std::collections::HashSet;

mod arm_parts;
mod census;
#[cfg(test)]
mod claim_4k_tests;
#[cfg(test)]
mod claims_opt_tests;
mod ds_overwrite;
mod finals_hook;
mod gpu_read;
mod hot_prejudge;
mod own_write;
pub mod p99;
#[cfg(all(test, not(loom)))]
mod p99_tests;
pub mod prearm;
#[cfg(all(test, not(loom)))]
mod release_bench;
mod tex_bypass;
#[cfg(test)]
mod watch_bench;

pub use census::BackedCensus;
pub use ds_overwrite::{
    DS_CARD, DS_CLEARED, DS_FAILED, DS_FAST, DS_FETCHED, DS_NAMES, DS_SLOTS, DS_WAITED, DsAcquire,
    ds_acquire_counters, ds_acquire_on,
};
pub use gpu_read::ClassCCounters;
pub use hot_prejudge::{
    HotHashes, PAR_MIN, ParRun, hot_fx_memo_on, hot_prejudge_lean_on, hot_prejudge_on,
    hot_prejudge_par_on, set_hot_fx_memo, set_hot_prejudge, set_hot_prejudge_lean,
    set_hot_prejudge_par, take_hot_prejudge_report,
};
use std::sync::OnceLock;
use std::sync::atomic::AtomicU64 as StdAtomicU64;
use std::time::Duration;
pub use tex_bypass::TexBypassCounters;
pub(crate) use tex_bypass::covered;

use crate::ceiling::{AtCeiling, at_ceiling};
pub use crate::guard::{CopyBackExec, Touch};
use crate::guard::{GuardOp, GuardTable, Hit, UNIT};
use crate::log::{Producer, TEXTURE_GAP, WriteLog};
use crate::own::{CopyBackPlan, OwnershipTable, PushPlan};
use crate::page::{Backing, Bind, PageTable, Walk};
use crate::presence::PresenceFeed;
use crate::sync::atomic::{AtomicU64, Ordering};
use crate::sync::{Arc, Mutex, MutexGuard, PoisonError};
use crate::table::RangeTable;
use crate::texidx::TextureIndex;
use crate::{Class, GpuEpoch, PAGE, PhysPage, PhysRange, Range, SectionId, TextureId};

/// How long a toucher waits for another thread's fetch before giving up
/// (reported as `Touch::Failed`; a lost device releases waiters earlier).
const FETCH_WAIT: Duration = Duration::from_secs(10);

/// Engine ids, for the per-thread snapshot cache (one process may hold
/// several engines in tests).
static NEXT_ID: StdAtomicU64 = StdAtomicU64::new(1);

/// Per thread: `(engine id, generation, snapshot)`, a few entries.
type Cache = RefCell<Vec<(u64, u64, Arc<RangeTable>)>>;

crate::sync::thread_local! {
    static SNAPSHOTS: Cache = const { RefCell::new(Vec::new()) };
}

/// A home [`Engine::home_class`] found: engine, generation, start, end,
/// class. Engine 0 is none.
type FoundHome = (u64, u64, u64, u64, crate::Class);
/// Homes a thread remembers, by 2 MiB of address.
const FOUND_HOMES: usize = 64;

crate::sync::thread_local! {
    static HOMES: [Cell<FoundHome>; FOUND_HOMES] =
        const { [const { Cell::new((0, 0, 0, 0, crate::Class::InPlace)) }; FOUND_HOMES] };
}

/// Work carried from one step of the submission to the next.
#[derive(Default)]
struct Carry {
    /// Pages backed since the last `arm` (write-guarded by it).
    backed: Vec<PhysPage>,
    /// Hot units left open by the last `arm`: pushed by the next
    /// `begin_submission` as `Producer::Guard` runs.
    hot: Vec<PhysRange>,
    /// W40-3: kept hot runs the last arm found armed or no longer hot
    /// (`GuardTable::after_push_kept`), for [`Engine::take_unkept`].
    unkept: Vec<PhysRange>,
    /// Backing of dropped sections, handed to the backend by the next
    /// `begin_submission` (`SubmissionPlan::free`).
    free: Vec<(PhysPage, Backing)>,
    /// Texture bytes marked dirty by address (`Engine::mark_textures`),
    /// added to the next plan's `dirty_textures`.
    marked: Vec<(TextureId, Range)>,
    /// Sections xmem freed since the latest `begin_submission` began, and
    /// during the one before it. A section id is never used again, so a
    /// page of one that is reported backed after the drop (`backed`: the
    /// page was in the plan's `back` when the section went) is dead on
    /// arrival. Two generations, not one set for the life of the process:
    /// `begin_submission` N+1 moves `dropped_now` to `dropped_prev` as it
    /// starts, `backed` checks both, and the ids of the generation before go.
    /// The submitter runs `begin_submission` → `backed` → `arm` in turn, so
    /// a page can be in `back` of submission N only if its section's drop
    /// began after N's rotation (it is in `dropped_now` through N's `backed`)
    /// or while N+1's was running (`drop_section` records the id before it
    /// reaches the page table, so a page N+1 takes can still be dead: the id
    /// is in `dropped_now` during N+1 and in `dropped_prev` during N+2's
    /// `backed`, and goes at N+3). That is the window the sets must cover.
    dropped_now: HashSet<SectionId>,
    dropped_prev: HashSet<SectionId>,
    /// Per-page equivalent of `dropped_now` / `dropped_prev` for
    /// [`Engine::drop_pages`], mapping each dropped page to `u64::MAX` while
    /// the drop is in flight and then to `PageTable::map_seq` right after
    /// `PageTable::drop_pages`. Comparing against `take_map_seq` rejects any
    /// stale `backed_many` from a plan taken before the drop while letting a
    /// subsequent re-map + `begin_submission` back the recycled page cleanly.
    dropped_pages_now: crate::fxhash::FxHashMap<PhysPage, u64>,
    dropped_pages_prev: crate::fxhash::FxHashMap<PhysPage, u64>,
    /// `PageTable::map_seq` captured atomically during the latest
    /// `begin_submission`'s `take_newly_named`.
    take_map_seq: u64,
}

/// Orders `v` by texture and unites each texture's ranges that overlap or
/// lie within `TEXTURE_GAP` (as the write-log drain reports them).
fn merge_textures(v: &mut Vec<(TextureId, Range)>) {
    v.sort_unstable_by_key(|(id, r)| (*id, r.start, r.end));
    let mut out: Vec<(TextureId, Range)> = Vec::with_capacity(v.len());
    for &(id, r) in v.iter() {
        match out.last_mut() {
            Some((last_id, last)) if *last_id == id && r.start < last.end + TEXTURE_GAP => {
                last.end = last.end.max(r.end);
            }
            _ => out.push((id, r)),
        }
    }
    *v = out;
}

/// Bytes of one copy-back block (main 12-03).
pub const BLOCK: usize = 64;

/// Per-block copy-back (main 12-03, runs 1180-1184: a whole-page copy-back
/// put the card's older bytes over the title's newer CPU writes on the same
/// page). At a page's claim from CPU ownership each 64-byte block of its
/// bytes is hashed; a copy-back writes only the blocks whose card bytes hash
/// differently (the card wrote them). `VICTORY_VK_BLOCK_HASH=0` turns it off.
pub fn block_hash_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_BLOCK_HASH").map_or(true, |v| v != "0"))
}

/// [`Engine::map_many`] / [`Engine::unmap_many`] follow the CPU watches and
/// texture-source guards of a whole view in one protector call
/// (`VICTORY_VK_REMAP_BATCH`, default on; `0`: one call a page, as before).
pub fn remap_batch_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_REMAP_BATCH").map_or(true, |v| v.trim() != "0"))
}

/// 32-bit hash of one [`BLOCK`]-byte block (not cryptographic).
pub fn block_hash(b: &[u8]) -> u32 {
    let mut h: u64 = 0x9E37_79B9_7F4A_7C15;
    for w in b.chunks_exact(8) {
        let v = u64::from_le_bytes(w.try_into().unwrap_or([0; 8]));
        h = (h ^ v).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        h ^= h >> 29;
    }
    (h ^ (h >> 32)) as u32
}

/// The block hashes of one page's `PAGE` bytes.
pub fn page_block_hashes(bytes: &[u8]) -> Box<[u32]> {
    bytes.chunks_exact(BLOCK).map(block_hash).collect()
}

fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Sorts runs by page and offset and merges the ones that overlap or touch
/// on one page (never across a gap: run 498).
fn merge_runs(v: &mut Vec<PhysRange>) {
    v.sort_unstable_by_key(|r| (r.page, r.offset));
    let mut w = 0;
    for i in 0..v.len() {
        let r = v[i];
        if w > 0 && v[w - 1].page == r.page && r.offset <= v[w - 1].offset + v[w - 1].len {
            let l = &mut v[w - 1];
            l.len = (l.offset + l.len).max(r.offset + r.len) - l.offset;
        } else {
            v[w] = r;
            w += 1;
        }
    }
    v.truncate(w);
}

/// What the backend does at the start of a submission.
#[derive(Debug, Default)]
pub struct SubmissionPlan {
    /// CPU → card pushes (backed class B pages), and refused runs.
    pub push: PushPlan,
    /// Physical pages to back (then `Engine::backed`).
    pub back: Vec<PhysPage>,
    /// Texture bytes to re-upload (title virtual ranges).
    pub dirty_textures: Vec<(TextureId, Range)>,
    /// Writes with no home (reported).
    pub homeless: Vec<(Range, Producer)>,
    /// Named class B pages with nothing mapped (reported).
    pub unmapped_named: u32,
    /// The write log is drained up to this sequence number.
    pub upto: u64,
    /// Backing of sections xmem freed since the last plan
    /// (`Engine::drop_section`): the backend frees each after this
    /// submission's binds (`take_binds` holds their zero binds) and after
    /// the last submission that could read it. This is the only path by
    /// which a dropped section's backing reaches the backend.
    pub free: Vec<(PhysPage, Backing)>,
    /// W40-3 ([`hot_prejudge_on`]): the carry's hot runs found unchanged at
    /// the start (kept out of `push`); the arm sees them as pushed, and those
    /// it re-arms come back into `push` through [`Engine::take_unkept`].
    pub hot_kept: Vec<PhysRange>,
}

/// Wave 28B: the protections an [`Engine::arm_split`] left to
/// [`Engine::arm_protect`].
pub struct ArmOps {
    ops: Vec<GuardOp>,
    /// Pages newly backed, not in the guard table as such yet
    /// ([`Engine::arm_split_fresh`]).
    fresh: Vec<PhysPage>,
    /// [`p99::arm_coalesce_on`] when the arm was split.
    joined: bool,
    /// [`crate::w28b::on`] when the arm was split (its counters' side).
    on: bool,
}

impl ArmOps {
    /// Ops to protect as an arm's (tests of a caller's helper).
    pub fn for_tests(ops: Vec<GuardOp>) -> ArmOps {
        ArmOps {
            ops,
            fresh: Vec::new(),
            joined: p99::arm_coalesce_on(),
            on: crate::w28b::on(),
        }
    }

    /// As with `VICTORY_VK_ARM_COALESCE` so (tests and benchmarks of either way).
    #[doc(hidden)]
    pub fn joined(mut self, on: bool) -> ArmOps {
        self.joined = on;
        self
    }

    /// The page ops to protect.
    pub fn ops(&self) -> &[GuardOp] {
        &self.ops
    }

    /// The newly backed pages to arm, in the order they are armed.
    pub fn fresh(&self) -> &[PhysPage] {
        &self.fresh
    }

    /// Nothing to protect.
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty() && self.fresh.is_empty()
    }
}

/// Sets protections on every CPU view of physical pages (xmem in
/// victory-hle registers it; WP-M7). Called on the submitting thread
/// (`arm`, `end_submission`), on faulting threads (`on_touch`) and from
/// `reclaim_sections`, always under the engine's `protect` lock.
///
/// **Lock rule:** `protect` must not take any lock that a caller of an
/// `Engine` method may hold (in xmem: its `PHYSICAL` lock, since xmem calls
/// `map`/`unmap`/`drop_section` under it), or the two deadlock. Keep the
/// views to protect in state of the protector's own, and never call into
/// the engine while holding that state's lock.
pub trait Protector: Send + Sync {
    fn protect(&self, ops: &[GuardOp]);

    /// Wave H11a: applies `ops` only at virtual aliases overlapping `target`
    /// (used by `kernel_will_write`, which only writes through `target`).
    /// Implementations without per-view shadow tracking fall back to `protect`.
    fn protect_in_range(&self, ops: &[GuardOp], target: Range) {
        let _ = target;
        self.protect(ops);
    }

    /// Write-guards pages the guard table does not track, ahead of their arm
    /// ([`Engine::prearm`], `ops` one whole page each). The protector may
    /// leave some open.
    fn prearm(&self, ops: &[GuardOp]) -> prearm::Prearmed {
        self.protect(ops);
        prearm::Prearmed {
            pages: ops.len() as u64,
            ..Default::default()
        }
    }

    /// Appends the pages that title addresses `range` show, inside the page
    /// table's window or not (called with none of the engine's locks held).
    fn pages_shown(&self, range: Range, out: &mut Vec<PhysPage>) {
        let _ = (range, out);
    }
}

/// Who asked for a protection change (the per-source counters of
/// [`take_vp_counts`]: each op is one page's run of units, protected at
/// every CPU view of the page, one `VirtualProtect` per view and run).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vp {
    /// `arm`: newly backed pages, pushed units re-armed, hot units probed.
    Arm,
    /// A title store on a write-guarded unit opening it (`on_touch`).
    Fault,
    /// A claim: no access (`end_submission`).
    Claim,
    /// A copy-back finished: write-guarded again.
    Fetch,
    /// Parked or given-up pages opened.
    GiveBack,
    /// The final class's verifier.
    Final,
    /// CPU watches (WP-M19).
    Watch,
    /// Texture sources guarded, replaced or released.
    TexGuard,
    /// Texture sources re-armed after their upload.
    TexRearm,
    /// A kernel write opening units.
    Kernel,
    /// The budget's reclaim and the texture bypass.
    Reclaim,
    /// CPU watches and texture-source guards following the title's
    /// `map`/`unmap` of the pages under them (counted as `watch` before).
    Remap,
    /// Pages guarded ahead of their arm ([`prearm`]).
    Prearm,
}

/// Number of [`Vp`] sources.
pub const VP_SOURCES: usize = 13;
/// Names of the [`Vp`] sources, in order.
pub const VP_NAMES: [&str; VP_SOURCES] = [
    "arm",
    "fault",
    "claim",
    "fetch",
    "give_back",
    "final",
    "watch",
    "tex_guard",
    "tex_rearm",
    "kernel",
    "reclaim",
    "remap",
    "prearm",
];

/// OS protection calls the protector made (one per `VirtualProtect`),
/// counted by the protector itself ([`note_os_protects`]).
static OS_PROTECTS: StdAtomicU64 = StdAtomicU64::new(0);

/// The OS protection calls by the source that asked for them ([`Vp`] in
/// [`VP_NAMES`] order, then [`OS_NEW_VIEW`]).
static OS_BY_SOURCE: [StdAtomicU64; VP_SOURCES + 1] =
    [const { StdAtomicU64::new(0) }; VP_SOURCES + 1];

/// The [`OS_BY_SOURCE`] slot of calls made outside any protector call: xmem's
/// own (a new view's protection, a settled fault).
pub const OS_NEW_VIEW: usize = VP_SOURCES;

thread_local! {
    /// The [`Vp`] whose protector call is under way on this thread
    /// ([`OS_NEW_VIEW`] outside one).
    static OS_SOURCE: std::cell::Cell<u8> = const { std::cell::Cell::new(OS_NEW_VIEW as u8) };
}

/// The protector made `n` OS protection calls (xmem: one per
/// `VirtualProtect`), counted for the source whose call is under way.
#[inline]
pub fn note_os_protects(n: u64) {
    OS_ON_THREAD.with(|c| c.set(c.get() + n));
    OS_PROTECTS.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    let s = OS_SOURCE.with(|c| c.get()) as usize;
    OS_BY_SOURCE[s.min(VP_SOURCES)].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    /// OS protection calls made on this thread so far (Wave 28B's per-arm
    /// count, [`os_protects_now`]).
    static OS_ON_THREAD: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The OS protection calls this thread has made so far.
fn os_protects_now() -> u64 {
    OS_ON_THREAD.with(std::cell::Cell::get)
}

thread_local! {
    /// Set while `on_touch` has the protector open a page the guard table
    /// forgot in the same step ([`fault_forgot_page`]).
    static FAULT_FORGOT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the fault protection under way on this thread opens a page the
/// guard table no longer tracks: a protector that opens only the faulting
/// view (xmem's `VICTORY_VK_VP_SHADOW`) opens every view of it then, since
/// nothing re-arms or releases the page later.
pub fn fault_forgot_page() -> bool {
    FAULT_FORGOT.with(|c| c.get())
}

/// OS protection calls the protector left out because the address had that
/// protection already, or a fault opened its own view only (xmem's
/// `VICTORY_VK_VP_SHADOW`), counted by the protector ([`note_os_skips`]).
static OS_SKIPS: StdAtomicU64 = StdAtomicU64::new(0);

/// The protector left out `n` OS protection calls (see [`OS_SKIPS`]).
#[inline]
pub fn note_os_skips(n: u64) {
    if n != 0 {
        OS_SKIPS.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The OS protection calls left out since the last call, reset.
pub fn take_os_skips() -> u64 {
    OS_SKIPS.swap(0, std::sync::atomic::Ordering::Relaxed)
}

/// The OS protection calls since the last call, reset.
pub fn take_os_protects() -> u64 {
    OS_PROTECTS.swap(0, std::sync::atomic::Ordering::Relaxed)
}

/// The OS protection calls by source since the last call, reset
/// ([`VP_NAMES`] order, then [`OS_NEW_VIEW`]).
pub fn take_os_by_source() -> [u64; VP_SOURCES + 1] {
    std::array::from_fn(|i| OS_BY_SOURCE[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Per source: protect calls with ops, ops (page runs), units.
static VP_COUNTS: [[StdAtomicU64; 3]; VP_SOURCES] =
    [const { [const { StdAtomicU64::new(0) }; 3] }; VP_SOURCES];

/// The per-source protection counters since the last call, reset
/// (`[calls, ops, units]` per [`Vp`], in [`VP_NAMES`] order).
pub fn take_vp_counts() -> [[u64; 3]; VP_SOURCES] {
    std::array::from_fn(|s| {
        std::array::from_fn(|i| VP_COUNTS[s][i].swap(0, std::sync::atomic::Ordering::Relaxed))
    })
}

/// vk-tex-hook-round2: texture-source re-arms that found nothing opened
/// and took no lock ([`Engine::rearm_texture_source`]).
static REARM_FAST_SKIPS: StdAtomicU64 = StdAtomicU64::new(0);

/// [`REARM_FAST_SKIPS`] since the last call, reset.
pub fn take_rearm_fast_skips() -> u64 {
    REARM_FAST_SKIPS.swap(0, std::sync::atomic::Ordering::Relaxed)
}

/// `VICTORY_TEX_REARM_FAST` (on; `=0`: every re-arm walks the guard table
/// under its lock).
pub(crate) fn rearm_fast_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_TEX_REARM_FAST").map_or(true, |v| v.trim() != "0"))
}

/// H32 `VICTORY_VK_TEX_REARM_OPT` (on; `=0`/`off` off): texture-source
/// re-arms go through [`Engine::rearm_texture_sources`] (no protect lock
/// when nothing is due, no wait on busy shards, one OS call a batch).
fn rearm_opt_env() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_TEX_REARM_OPT").map_or(true, |v| !matches!(v.trim(), "0" | "off"))
    })
}

/// H32 `VICTORY_VK_TEX_REARM_BUSY_MAX` (3; `0`: always wait for the
/// shards): re-arms in a row a texture guard's due units may be left open
/// (and marked) because the protect shards were busy.
fn rearm_busy_max_env() -> u8 {
    static V: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("VICTORY_VK_TEX_REARM_BUSY_MAX")
            .ok()
            .and_then(|v| v.trim().parse::<u8>().ok())
            .map_or(3, |n| n.min(32))
    })
}

/// H32: the batched re-arms' counters ([`rearm_batch_totals`] order).
#[derive(Clone, Copy)]
#[repr(usize)]
enum Rb {
    /// `rearm_texture_sources` calls with a texture that had units open.
    Calls,
    /// Textures in them with units open (the rest were let off lock-free).
    Ids,
    /// Calls done under the guard table's lock only: nothing due.
    NoProtect,
    /// Calls that took their shards without waiting.
    TryOk,
    /// Calls that found a shard busy and left the due units open.
    BusyDeferred,
    /// Calls that waited for the shards (busy too often, or a unit moved).
    Waited,
    /// Their wait (ns).
    WaitNs,
    /// OS ops (page runs) protected.
    Ops,
}
const RB_N: usize = Rb::Ops as usize + 1;
static RB: [StdAtomicU64; RB_N] = [const { StdAtomicU64::new(0) }; RB_N];

fn rb_add(c: Rb, v: u64) {
    RB[c as usize].fetch_add(v, std::sync::atomic::Ordering::Relaxed);
}

/// H32: the batched re-arms' counters, monotonic: `[calls, ids, no_protect,
/// try_ok, busy_deferred, waited, wait_ns, ops]`.
pub fn rearm_batch_totals() -> [u64; RB_N] {
    std::array::from_fn(|i| RB[i].load(std::sync::atomic::Ordering::Relaxed))
}

/// [`Protector::protect`], counted by source.
pub(crate) trait ProtectAs {
    fn protect_as(&self, src: Vp, ops: &[GuardOp]);
    fn protect_in_range_as(&self, src: Vp, ops: &[GuardOp], target: Range);
    fn prearm_as(&self, ops: &[GuardOp]) -> prearm::Prearmed;
}

impl<P: Protector + ?Sized> ProtectAs for P {
    #[inline]
    fn protect_as(&self, src: Vp, ops: &[GuardOp]) {
        if !ops.is_empty() {
            use std::sync::atomic::Ordering::Relaxed;
            let c = &VP_COUNTS[src as usize];
            let units: u64 = ops.iter().map(|o| u64::from(o.units.count_ones())).sum();
            c[0].fetch_add(1, Relaxed);
            c[1].fetch_add(ops.len() as u64, Relaxed);
            c[2].fetch_add(units, Relaxed);
        }
        // The OS calls this makes are counted for `src` (`note_os_protects`).
        let was = OS_SOURCE.with(|c| c.replace(src as u8));
        self.protect(ops);
        OS_SOURCE.with(|c| c.set(was));
    }

    #[inline]
    fn protect_in_range_as(&self, src: Vp, ops: &[GuardOp], target: Range) {
        if !ops.is_empty() {
            use std::sync::atomic::Ordering::Relaxed;
            let c = &VP_COUNTS[src as usize];
            let units: u64 = ops.iter().map(|o| u64::from(o.units.count_ones())).sum();
            c[0].fetch_add(1, Relaxed);
            c[1].fetch_add(ops.len() as u64, Relaxed);
            c[2].fetch_add(units, Relaxed);
        }
        let was = OS_SOURCE.with(|c| c.replace(src as u8));
        self.protect_in_range(ops, target);
        OS_SOURCE.with(|c| c.set(was));
    }

    fn prearm_as(&self, ops: &[GuardOp]) -> prearm::Prearmed {
        use std::sync::atomic::Ordering::Relaxed;
        let was = OS_SOURCE.with(|c| c.replace(Vp::Prearm as u8));
        let did = self.prearm(ops);
        OS_SOURCE.with(|c| c.set(was));
        let c = &VP_COUNTS[Vp::Prearm as usize];
        c[0].fetch_add(1, Relaxed);
        c[1].fetch_add(did.pages, Relaxed);
        c[2].fetch_add(did.pages * 16, Relaxed);
        did
    }
}

/// The host bytes of class B physical pages (xmem in victory-hle registers
/// it; WP-M7b): each page through its section's own view, which is never
/// protected. The backend reads fills and pushes and writes copy-backs only
/// through this, never through title addresses: a mixed or card-owned page
/// is no-access there, and a read on the submitting thread would fault into
/// the engine's own handler.
pub trait PageBytes: Send + Sync {
    /// Runs `f` with each page's first byte, in `pages` order: `PAGE` bytes
    /// from it are the page's bytes now, readable and writable, while none
    /// of the pages' sections can go away (`None`: the page's section is
    /// gone). `f` must not call into the engine or xmem, and the caller
    /// must hold no engine lock: when `with` lets go of the last hold on a
    /// section xmem freed meanwhile, the section closes on the calling
    /// thread, and that calls `Engine::drop_section` (WP-M7b).
    fn with(&self, pages: &[PhysPage], f: &mut dyn FnMut(&[Option<std::ptr::NonNull<u8>>]));

    /// Copies `out.len()` bytes at `offset` of `page` (all inside the page)
    /// into `out`; false if the page's section is gone. The same rules as
    /// `with`. The default goes through `with`; xmem's allocates nothing
    /// (`Engine::read_bytes` is polled under the submitter's lock).
    /// vk-eliminate-11mb-cpu-watch (`Engine::write_own`): `page`'s first
    /// byte in a view of its section that no protection ever touches, which
    /// stays mapped, and committed over the page, until the section is freed
    /// (and its free reaches `Engine::drop_section` before that view goes).
    /// `None` (the default): no such view, or the section is gone. The same
    /// rules as `with` for the caller (no engine lock held).
    fn alias(&self, page: PhysPage) -> Option<std::ptr::NonNull<u8>> {
        let _ = page;
        None
    }

    fn read(&self, page: PhysPage, offset: usize, out: &mut [u8]) -> bool {
        debug_assert!(offset + out.len() <= PAGE as usize);
        let mut done = false;
        self.with(&[page], &mut |b| {
            if let Some(p) = b[0] {
                // SAFETY: `PAGE` bytes from `p` are the page's, live for the
                // call; the range is inside the page (checked by the caller).
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        p.as_ptr().add(offset),
                        out.as_mut_ptr(),
                        out.len(),
                    )
                };
                done = true;
            }
        });
        done
    }
}

/// Whether a record from `producer` ends the final generation of the units
/// it touches (`VICTORY_VK_FINAL_CHUNKS`): every producer that writes bytes.
/// A map or remap changes no page's bytes; a guard record is the class's
/// own (the verifier's push of a violation).
fn ends_final(producer: Producer) -> bool {
    !matches!(
        producer,
        Producer::Guard | Producer::XmemMap | Producer::XmemRemap
    ) && (crate::final_class::final_chunks_on_or_test() || crate::finals::hooked_on())
}

/// A kernel write into title memory under way (WP-M20e;
/// [`Engine::kernel_will_write`]). Pass it to [`Engine::kernel_wrote`] when
/// the write has ended, or its units stay open for good.
#[must_use = "end it with Engine::kernel_wrote"]
#[derive(Debug)]
pub struct KernelWrite {
    range: Range,
    /// The units this write pinned: `(page, units)`.
    pins: Vec<(PhysPage, u16)>,
    /// The pages it keeps from an early guard ([`prearm`]).
    held: Vec<PhysPage>,
    /// Who writes (`final_class::with_source` at the announce, or
    /// [`set_source`](KernelWrite::set_source) after).
    source: crate::final_class::Source,
}

impl KernelWrite {
    /// Who writes: an overlapped read kept until it completes says so here.
    pub fn set_source(&mut self, source: crate::final_class::Source) {
        self.source = source;
    }

    pub fn source(&self) -> crate::final_class::Source {
        self.source
    }
}

/// A CPU watch (WP-M19): handle of one watched title range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CpuWatch(u32);

/// Where [`Engine::locate`] found some bytes.
enum Spot {
    /// No home, not whole inside it, or a class B page not mapped.
    Gone,
    ClassB(PhysPage, usize),
    /// Class A or C: the title's own memory at its address.
    InPlace,
}

/// vk-sync-page-fast: `take_cpu_writes`'s parts ([`Engine::take_cpu_split`]).
static CPU_TAKE_SPLIT: [StdAtomicU64; 9] = [const { StdAtomicU64::new(0) }; 9];

/// A parallel runner for the CPU watch's hashing ([`Engine::set_par_runner`]).
pub type ParRunner = fn(&(dyn Fn() + Sync));
static PAR_RUNNER: OnceLock<ParRunner> = OnceLock::new();
/// Fewest units hashed in parallel, and units a thread takes at a time.
const PAR_HASH_MIN: usize = 64;
const PAR_HASH_STEP: usize = 16;

/// `VICTORY_VK_WATCH_REARM_SOME` (default on; `0`: a take's re-arm holds
/// all 64 protect shards, as before).
fn watch_rearm_some() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_WATCH_REARM_SOME").map_or(true, |v| v.trim() != "0")
    })
}

/// Wave 14: `[write_ns, fetch_ns, write_cnt, fetch_cnt]` in `on_touch`.
static ON_TOUCH_SPLIT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Wave 18B: pages proactively streamed back by `prefetch_ready`.
static PREFETCH_PAGES: AtomicU64 = AtomicU64::new(0);

struct OnTouchTimer {
    start: std::time::Instant,
    is_fetch: bool,
}

impl Drop for OnTouchTimer {
    fn drop(&mut self) {
        let dt = self.start.elapsed().as_nanos() as u64;
        if self.is_fetch {
            ON_TOUCH_SPLIT[1].fetch_add(dt, Ordering::Relaxed);
            ON_TOUCH_SPLIT[3].fetch_add(1, Ordering::Relaxed);
        } else {
            ON_TOUCH_SPLIT[0].fetch_add(dt, Ordering::Relaxed);
            ON_TOUCH_SPLIT[2].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// 12-17 (`VICTORY_VK_RECLAIM_SKIP_GPU_OWNED`, on; `=0` the old scan): the
/// budget's cold scan ([`Engine::cold_for_reclaim`]) leaves out the pages
/// the card owns, which the reclaim cannot free anyway.
pub fn reclaim_skip_gpu_owned() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_RECLAIM_SKIP_GPU_OWNED")
            .map_or(true, |v| !matches!(v.trim(), "0" | "off"))
    })
}

/// Wave 15: max contiguous same-or-older-epoch `CardOwned` pages fetched in
/// one `copy_back` round-trip (`VICTORY_VK_FETCH_BATCH`, default 16 = 1 MiB
/// in production; 1 in tests).
#[cfg(not(test))]
fn fetch_batch_max() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_VK_FETCH_BATCH")
            .ok()
            .and_then(|s| s.parse().ok())
            .filter(|&n: &usize| n >= 1)
            .unwrap_or(1)
    })
}
#[cfg(test)]
fn fetch_batch_max() -> usize {
    1
}

/// The ranges [`Engine::name_weak_lists`] has weakly named so far in one
/// call, as the maximal ones (none inside another), sorted by start: their
/// ends rise with their starts.
#[derive(Default)]
struct WeakCover {
    max: Vec<Range>,
}

impl WeakCover {
    /// The last kept range starting at or before `r.start` (the one with the
    /// furthest end among those) reaches `r.end`.
    fn holds(&self, r: Range) -> bool {
        let at = self.max.partition_point(|m| m.start <= r.start);
        at > 0 && self.max[at - 1].end >= r.end
    }

    /// `r` (not held): in, and the kept ranges inside it out. Those start at
    /// or after `r.start` (an earlier start with a later end would hold
    /// `r`) and, ends rising, are the ones right after it up to `r.end`.
    fn add(&mut self, r: Range) {
        let at = self.max.partition_point(|m| m.start < r.start);
        let mut end = at;
        while end < self.max.len() && self.max[end].end <= r.end {
            end += 1;
        }
        self.max.splice(at..end, std::iter::once(r));
    }
}

pub struct Engine {
    pub pages: PageTable,
    pub log: WriteLog,
    pub owners: OwnershipTable,
    pub textures: TextureIndex,
    pub guards: GuardTable,
    /// WP-M17: the textures xmem's maps and unmaps touched, for the backend's
    /// residency step (off until it turns it on).
    pub presence: PresenceFeed,
    /// [`block_hash_on`]: each claimed page's block hashes, taken at its
    /// claim from CPU ownership.
    block_hashes: Mutex<std::collections::HashMap<PhysPage, Box<[u32]>>>,
    id: u64,
    /// The published virtual map; its lock is the publish lock.
    master: Mutex<Arc<RangeTable>>,
    /// Bumped (Release) after every publish; readers load it (Acquire).
    generation: AtomicU64,
    protector: OnceLock<Box<dyn Protector>>,
    copy_back: OnceLock<Box<dyn CopyBackExec>>,
    page_bytes: OnceLock<Box<dyn PageBytes>>,
    /// Hybrid No-UMA Layer B3: returns `true` if a physical page currently has
    /// its host RAM `MEM_DECOMMIT`ed while residing in GPU sparse VRAM. Such
    /// pages must never be evicted by `reclaim_cold_pages`.
    host_decommitted: OnceLock<Box<dyn Fn(PhysPage) -> bool + Send + Sync>>,
    /// Wave 27: 64-way sharded protect lock (keyed by `page.0 & 63`) so
    /// concurrent `on_touch` write faults (`VirtualProtect` syscalls across
    /// title threads) run in parallel instead of serializing on one mutex.
    protect: [Mutex<()>; PROTECT_SHARDS],
    carry: Mutex<Carry>,
    /// Exact CPU runs pushed onto card-owned (mixed) pages since each page's
    /// last claim, merged per page. A copy-back of such a page pushes them
    /// again first (`push_first`, from the current title bytes, which are
    /// still the truth there). The drained log no longer holds them, and the
    /// card may not have run their push yet when the copy-back's card work
    /// runs, so this works whatever the card's queue order. The lock also
    /// makes drain → `plan_push` one step for CPU readers, so a reader finds
    /// every write either in the log (`pending_on`) or here, never between
    /// the two (M2 review). Lock order: `pushed` before `protect`.
    pushed: Mutex<Vec<PhysRange>>,
    /// `claim_written` pages skipped for a slot changed since the record.
    claim_remapped: AtomicU64,
    /// `claim_written` pages skipped for having no backing.
    claim_unbacked: AtomicU64,
    /// Wave 18B: pages that triggered a `NoAccess` copy-back (`fetch`), with
    /// hit counts. Pages hit >= 2 times are proactively streamed back by the
    /// watcher thread as soon as their GPU epoch completes.
    hot_fetch: Mutex<crate::fxhash::FxHashMap<PhysPage, u32>>,
    /// H20 (`VICTORY_VK_HOT_FX_MEMO`): the hot pre-judge's kept pages'
    /// aliases (`engine/hot_prejudge.rs`).
    hot_fx_memo: Mutex<crate::page::AliasMemo>,
    /// The hot runs' hashes made ahead of the next `begin_submission`.
    hot_early: hot_prejudge::HotEarly,
    /// The final class's verifier (`VICTORY_VK_FINAL_CHECK`;
    /// `final_class.rs`): each final unit's hash when it became final.
    final_check: Mutex<crate::final_class::FinalCheck>,
    /// Violations the verifier found, for the backend to report
    /// ([`Engine::take_final_violations`]).
    final_violations: Mutex<Vec<crate::final_class::Violation>>,
    /// Per `final_class::Source`: units its writes made final-pending, and
    /// units it filled whole that its source kept from the class.
    final_by_source: [StdAtomicU64; 7],
    final_skipped_source: [StdAtomicU64; 7],
    /// Title-stated final ranges (`finals.rs`: the streaming pager's
    /// chunks, the write-combined heap's buffers).
    pub finals: crate::finals::Registry,
    /// Roadmap B3's state and counters (`engine/tex_bypass.rs`).
    tex_bypass: tex_bypass::TexBypass,
    /// T3.2: the class A named meter and the class C texture refresh
    /// (`engine/gpu_read.rs`).
    gpu_read: gpu_read::GpuRead,
    /// W41-2's switch for this engine: 0 the environment decides
    /// ([`crate::own::claim_4k_env`]), 1 off, 2 on ([`Engine::force_claim_4k`]).
    claim_4k: std::sync::atomic::AtomicU8,
    /// H30 ([`Engine::set_unpin_log`]): whether [`Engine::unpin`] logs its
    /// ranges for [`Engine::take_unpinned`] (off until the backend asks).
    unpin_log_on: std::sync::atomic::AtomicBool,
    /// H30: the ranges unpinned since the last [`Engine::take_unpinned`].
    unpin_log: Mutex<Vec<Range>>,
    /// H32 ([`Engine::set_rearm_opt`]): `VICTORY_VK_TEX_REARM_OPT` (0: the
    /// env's, 1 off, 2 on).
    rearm_opt: std::sync::atomic::AtomicU8,
    /// What protecting a run of pages costs, for [`arm_parts`].
    run_cost: arm_parts::RunCost,
    /// Pages under kernel writes, and whether a page was ever guarded ahead of
    /// its arm ([`prearm`]).
    kernel_holds: prearm::KernelHolds,
    prearmed: std::sync::atomic::AtomicBool,
    /// H32: `VICTORY_VK_TEX_REARM_BUSY_MAX` (`u8::MAX`: the env's).
    rearm_busy_max: std::sync::atomic::AtomicU8,
}

/// The counters of [`Engine::claim_written`] (WP-M27), reported on the
/// periodic line as `claim_written_remapped=` and `claim_written_unbacked=`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClaimWrittenCounters {
    /// Pages skipped because their slot was mapped, remapped or unmapped
    /// after the record's `map_seq` (counted per claim and page).
    pub remapped: u64,
    /// Pages skipped because they had no backing. Above 0 means the
    /// record-time naming missed a page the shader wrote.
    pub unbacked: u64,
}

/// Sub-phase ns totals of `begin_submission`: [name, drain, plan, take, parked].
static BEGIN_SUB_NS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// The names of [`take_begin_sub_max`]'s parts: `begin.hot` is the pre-judge
/// of the hot units and their record in the log.
pub const BEGIN_SUB_NAMES: [&str; 6] = [
    "begin.name",
    "begin.hot",
    "begin.drain",
    "begin.plan",
    "begin.take",
    "begin.park",
];
/// Each part's longest single time since [`take_begin_sub_max`].
static BEGIN_SUB_MAX: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// The part of `begin_submission` with the longest single time since the
/// last call, and that time (ns).
pub fn take_begin_sub_max() -> (&'static str, u64) {
    let ns: [u64; 6] = std::array::from_fn(|i| BEGIN_SUB_MAX[i].swap(0, Ordering::Relaxed));
    let i = (0..ns.len()).max_by_key(|&i| ns[i]).unwrap_or(0);
    (BEGIN_SUB_NAMES[i], ns[i])
}

thread_local! {
    /// The parts of this thread's last `begin_submission`.
    static BEGIN_SUB_LAST: Cell<[u64; 6]> = const { Cell::new([0; 6]) };
}

/// The longest part of the calling thread's last `begin_submission`, and its
/// time (ns).
pub fn last_begin_part() -> (&'static str, u64) {
    let ns = BEGIN_SUB_LAST.get();
    let i = (0..ns.len()).max_by_key(|&i| ns[i]).unwrap_or(0);
    (BEGIN_SUB_NAMES[i], ns[i])
}

/// The release waited `ns` for the hot runs' hash before `begin_submission`:
/// counted as `begin.hot`.
pub fn note_begin_hot(ns: u64) {
    BEGIN_SUB_MAX[1].fetch_max(ns, Ordering::Relaxed);
}

/// Takes and zeroes the `begin_submission` sub-phase ns totals:
/// `[name, drain, plan, take, parked]`.
pub fn take_begin_sub_ns() -> [u64; 5] {
    std::array::from_fn(|i| BEGIN_SUB_NS[i].swap(0, Ordering::Relaxed))
}

/// Diagnostics (vk-guard-rest-and-finals): where `begin[drain]` and
/// `after[claims]` spend their wall time, ns totals since the last
/// [`take_mem_split`]:
/// `[drain: pushed-lock wait, log drain; claims: sort + backed look, hot
/// runs, block hashes, pushed-lock wait, protect-lock wait, claim + protect;
/// claims: calls, pages, pages block-hashed]`.
static MEM_SPLIT: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];

/// Takes and zeroes [`MEM_SPLIT`].
pub fn take_mem_split() -> [u64; 11] {
    std::array::from_fn(|i| MEM_SPLIT[i].swap(0, Ordering::Relaxed))
}

/// `VICTORY_VK_MEM_CLAIMS_OPT` (Wave 14A; on unless `0`). Run 2044: the
/// claim at each release (`after[claims]`, ~1,000 ms / 10 s on the submit
/// thread) re-claimed ~1,270 pages a call, nearly all card-owned and
/// no-access since an earlier claim, at ~450 ns a page: a sort of the runs, a
/// backing look, a CPU-owned look, four hash operations in `note_gpu_write`
/// and the guard look, all for a new epoch. On:
/// - the claim works on the distinct pages, not the sorted runs (a run's
///   only use was its page: `note_gpu_write` claims the whole page);
/// - a page the guard table has no-access and the ownership table has
///   exactly `Gpu` only gets its epoch moved
///   ([`OwnershipTable::renew_gpu_claims`]: one look in each table, no
///   protect lock); the rest takes the full claim, as before;
/// - the backend computes the distinct pages once per release for its card
///   base and hands them to the claim
///   ([`Engine::end_submission_claim`]).
///
/// `=0` is the claim of 7a5dcba0d. Flips at run time ([`set_claims_opt`]:
/// victory-gpu's A/B sets it at each lap or phase); each claim reads it once.
pub fn claims_opt_on() -> bool {
    match CLAIMS_OPT_SET.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => claims_opt_env(),
    }
}

fn claims_opt_env() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_MEM_CLAIMS_OPT").map_or(true, |v| v.trim() != "0"))
}

/// 0: the environment decides; 1: off; 2: on.
static CLAIMS_OPT_SET: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Wave 15B (`VICTORY_VK_MEM_DENSE_OPT`, on unless `0`): the ownership
/// table's dense page slots and the guard table's dense no-access mirror,
/// for the claim's steady re-claim and the card base's CPU-owned look
/// (`own/slots.rs`). Flips at run time like [`set_claims_opt`].
pub use crate::own::slots::{dense_opt_on, set_dense_opt};

/// Sets [`claims_opt_on`] (the in-run A/B).
pub fn set_claims_opt(on: bool) {
    CLAIMS_OPT_SET.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
}

/// Wave 14A counters since the last [`take_claims_opt_counts`]: `[claims on
/// the optimised path, pages renewed in place, pages that took the full
/// claim, claims with every page renewed]`.
static CLAIMS_OPT_COUNTS: [StdAtomicU64; 4] = [const { StdAtomicU64::new(0) }; 4];

/// Takes and zeroes [`CLAIMS_OPT_COUNTS`].
pub fn take_claims_opt_counts() -> [u64; 4] {
    std::array::from_fn(|i| CLAIMS_OPT_COUNTS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

fn claims_opt_count(i: usize, n: u64) {
    if n != 0 {
        CLAIMS_OPT_COUNTS[i].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The distinct pages `runs` write bytes on, ascending (Wave 14A): what a
/// claim of `runs` claims. Runs of no bytes name nothing (the resolvers
/// never make them). Runs a resolver made in address order are often in page
/// order already: then no sort.
pub fn claim_pages(runs: &[PhysRange]) -> Vec<PhysPage> {
    let mut pages: Vec<PhysPage> = runs.iter().filter(|r| r.len != 0).map(|r| r.page).collect();
    if !pages.is_sorted() {
        pages.sort_unstable();
    }
    pages.dedup();
    pages
}

/// Whether the carry's hot run `r` goes to the log at a claim of `units`
/// (sorted by page): it touches a unit the claim owns.
fn claims_hot_run(units: &[(PhysPage, u16)], r: &PhysRange) -> bool {
    units
        .binary_search_by_key(&r.page, |u| u.0)
        .is_ok_and(|i| units[i].1 & crate::guard::unit_mask(r.offset, r.len) != 0)
}

fn split_add(i: usize, since: std::time::Instant) -> std::time::Instant {
    let now = std::time::Instant::now();
    MEM_SPLIT[i].fetch_add((now - since).as_nanos() as u64, Ordering::Relaxed);
    now
}

const PROTECT_SHARDS: usize = 64;

/// Most protect shards a texture guard's change takes one by one
/// (`lock_protect_some`); more, and it takes them all.
const PROTECT_SOME_MAX: usize = 32;

impl Engine {
    #[inline]
    fn protect_shard(page: PhysPage) -> usize {
        ((page.page as usize) ^ (page.section.0 as usize).wrapping_mul(17)) & (PROTECT_SHARDS - 1)
    }

    #[inline]
    fn lock_protect_page(&self, page: PhysPage) -> AtCeiling<MutexGuard<'_, ()>> {
        at_ceiling(|| locked(&self.protect[Self::protect_shard(page)]))
    }

    fn lock_protect_pages(
        &self,
        pages: &[PhysPage],
    ) -> AtCeiling<[Option<MutexGuard<'_, ()>>; PROTECT_SHARDS]> {
        let mask = if pages.len() >= PROTECT_SHARDS {
            u64::MAX
        } else {
            let mut m = 0u64;
            for &p in pages {
                m |= 1u64 << Self::protect_shard(p);
            }
            m
        };
        at_ceiling(|| {
            std::array::from_fn(|i| {
                if (mask >> i) & 1 != 0 {
                    Some(locked(&self.protect[i]))
                } else {
                    None
                }
            })
        })
    }

    /// The protect shards of `pages`, and their mask, if they are at most
    /// [`PROTECT_SOME_MAX`] (a caller over more takes them all).
    #[allow(clippy::type_complexity)]
    fn lock_protect_some(
        &self,
        pages: &[PhysPage],
    ) -> Option<(AtCeiling<[Option<MutexGuard<'_, ()>>; PROTECT_SHARDS]>, u64)> {
        let mut mask = 0u64;
        for &p in pages {
            mask |= 1u64 << Self::protect_shard(p);
        }
        if mask.count_ones() as usize > PROTECT_SOME_MAX {
            return None;
        }
        let g = at_ceiling(|| {
            std::array::from_fn(|i| {
                if (mask >> i) & 1 != 0 {
                    Some(locked(&self.protect[i]))
                } else {
                    None
                }
            })
        });
        Some((g, mask))
    }

    fn lock_protect_all(&self) -> AtCeiling<[MutexGuard<'_, ()>; PROTECT_SHARDS]> {
        at_ceiling(|| std::array::from_fn(|i| locked(&self.protect[i])))
    }

    /// H32: the mask of `pages`' protect shards, every shard when they are
    /// more than [`PROTECT_SOME_MAX`] (as `lock_protect_some`'s caller then
    /// takes them all).
    fn protect_mask(pages: &[PhysPage]) -> u64 {
        let mut mask = 0u64;
        for &p in pages {
            mask |= 1u64 << Self::protect_shard(p);
        }
        if mask.count_ones() as usize > PROTECT_SOME_MAX {
            u64::MAX
        } else {
            mask
        }
    }

    /// H32: the protect shards of `mask` if every one of them is free now
    /// (never waits: try-locks in any order cannot deadlock); `None`, with
    /// none held, if one is busy.
    #[allow(clippy::type_complexity)]
    fn try_lock_protect_mask(
        &self,
        mask: u64,
    ) -> Option<AtCeiling<[Option<MutexGuard<'_, ()>>; PROTECT_SHARDS]>> {
        let _up = crate::ceiling::raise_for_mem();
        let mut out: [Option<MutexGuard<'_, ()>>; PROTECT_SHARDS] = std::array::from_fn(|_| None);
        for (i, slot) in out.iter_mut().enumerate() {
            if (mask >> i) & 1 == 0 {
                continue;
            }
            *slot = Some(match self.protect[i].try_lock() {
                Ok(g) => g,
                Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => return None,
            });
        }
        Some(at_ceiling(|| out))
    }

    /// A test holds protect shard of `page` (H32: a busy shard for the
    /// batched re-arm).
    #[cfg(test)]
    pub(crate) fn hold_protect_of(&self, page: PhysPage) -> AtCeiling<MutexGuard<'_, ()>> {
        self.lock_protect_page(page)
    }

    /// An engine whose class B page table covers `pool` (the sparse pool's
    /// title window).
    pub fn new(pool: Range) -> Engine {
        Engine {
            pages: PageTable::new(pool),
            log: WriteLog::new(),
            owners: OwnershipTable::new(),
            textures: TextureIndex::new(),
            guards: GuardTable::new(),
            presence: PresenceFeed::new(),
            block_hashes: Mutex::new(std::collections::HashMap::new()),
            id: NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            master: Mutex::new(Arc::new(RangeTable::new())),
            generation: AtomicU64::new(0),
            protector: OnceLock::new(),
            copy_back: OnceLock::new(),
            page_bytes: OnceLock::new(),
            host_decommitted: OnceLock::new(),
            protect: std::array::from_fn(|_| Mutex::new(())),
            carry: Mutex::new(Carry::default()),
            pushed: Mutex::new(Vec::new()),
            claim_remapped: AtomicU64::new(0),
            claim_unbacked: AtomicU64::new(0),
            hot_fetch: Mutex::new(Default::default()),
            hot_fx_memo: Mutex::new(Default::default()),
            hot_early: Mutex::new(None),
            final_check: Mutex::new(Default::default()),
            final_violations: Mutex::new(Vec::new()),
            final_by_source: Default::default(),
            final_skipped_source: Default::default(),
            finals: Default::default(),
            tex_bypass: Default::default(),
            gpu_read: Default::default(),
            claim_4k: std::sync::atomic::AtomicU8::new(0),
            unpin_log_on: std::sync::atomic::AtomicBool::new(false),
            unpin_log: Mutex::new(Vec::new()),
            rearm_opt: std::sync::atomic::AtomicU8::new(0),
            run_cost: Default::default(),
            kernel_holds: Default::default(),
            prearmed: Default::default(),
            rearm_busy_max: std::sync::atomic::AtomicU8::new(u8::MAX),
        }
    }

    /// W41-2 (`VICTORY_VK_CLAIM_4K`, on; `=0` off): whether a claim owns
    /// the 4 KiB units its runs write ([`crate::own::claim_page_units`]),
    /// not their whole pages. Read once a claim.
    pub fn claim_4k_on(&self) -> bool {
        match self.claim_4k.load(std::sync::atomic::Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => crate::own::claim_4k_env(),
        }
    }

    /// Sets [`claim_4k_on`](Engine::claim_4k_on) for this engine (tests, an
    /// in-run A/B).
    pub fn force_claim_4k(&self, on: bool) {
        self.claim_4k
            .store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    }

    // ---- the virtual map --------------------------------------------------

    /// The current snapshot (see the module doc for its cost).
    pub fn ranges(&self) -> Arc<RangeTable> {
        self.with_ranges(|t| t.clone())
    }

    /// Runs `f` on this thread's current snapshot, refreshing it first if
    /// the generation moved. The hot path (`record`) uses this: no shared
    /// write, no refcount traffic.
    fn with_ranges<R>(&self, f: impl FnOnce(&Arc<RangeTable>) -> R) -> R {
        let generation = self.generation.load(Ordering::Acquire);
        SNAPSHOTS.with(|cache| {
            let mut cache = cache.borrow_mut();
            let at = match cache.iter().position(|e| e.0 == self.id) {
                Some(i) if cache[i].1 == generation => i,
                found => {
                    // The table read here is at least as new as `generation`
                    // (published before the bump), so the entry is never stale
                    // for its generation.
                    let table = locked(&self.master).clone();
                    let entry = (self.id, generation, table);
                    match found {
                        Some(i) => {
                            cache[i] = entry;
                            i
                        }
                        None => {
                            if cache.len() >= 4 {
                                cache.remove(0);
                            }
                            cache.push(entry);
                            cache.len() - 1
                        }
                    }
                }
            };
            f(&cache[at].2)
        })
    }

    /// Edits the virtual map (clone, edit, publish): arena or placeholder
    /// made or gone. Serialised; readers keep their snapshot until their
    /// next `ranges()`.
    pub fn edit_ranges<R>(&self, f: impl FnOnce(&mut RangeTable) -> R) -> R {
        let mut master = locked(&self.master);
        let mut table = RangeTable::clone(&master);
        let r = f(&mut table);
        *master = Arc::new(table);
        self.generation.fetch_add(1, Ordering::Release);
        r
    }

    // ---- writers and xmem -------------------------------------------------

    /// A producer wrote title `range` (resolved now; see `WriteLog::record`).
    pub fn record(&self, range: Range, producer: Producer) -> u64 {
        if ends_final(producer) {
            let runs = self.class_b_runs(&[range]);
            if !runs.is_empty() {
                self.guards.end_final_runs(&runs);
            }
            // A title-stated final range our write touches ends whole
            // (`finals.rs`; either pager window).
            if self.finals.live() != 0 {
                self.finals_written(range.start, range.len());
            }
        }
        self.with_ranges(|t| self.log.record(t, &self.pages, range, producer))
    }

    pub fn record_phys(&self, runs: &[PhysRange], producer: Producer) -> u64 {
        if ends_final(producer) && !runs.is_empty() {
            self.guards.end_final_runs(runs);
        }
        self.log.record_phys(runs, producer)
    }

    /// A write through a view of our own over `runs` (xmem's DirectStorage
    /// windows) is about to start; it is recorded with
    /// [`record_phys`](Engine::record_phys) once its bytes are there. No
    /// guard sees such a write, so the final generation of its units ends
    /// here, before their bytes change (`VICTORY_VK_FINAL_CHUNKS`; run 1626:
    /// three violations from writes told ~50 ms after they landed, two
    /// verifier rounds). Returns the units that were final or pending.
    pub fn will_write_phys(&self, runs: &[PhysRange]) -> u64 {
        if runs.is_empty()
            || !(crate::final_class::final_chunks_on_or_test() || crate::finals::hooked_on())
        {
            return 0;
        }
        self.guards.view_will_write(runs)
    }

    /// Maps `phys` at the 64 KiB page `va` (xmem, under its `PHYSICAL`
    /// lock). A CPU watch over `va` follows it: the new page is guarded, the
    /// old one let go, the units there reported dirty once (WP-M19; a look at
    /// one lock when no watch exists).
    pub fn map(&self, va: u64, phys: PhysPage) -> Option<PhysPage> {
        let old = self.pages.map(va, phys);
        // Only a map the page table took (inside its window) is followed.
        if self.pages.phys_at(va) == Some(phys) {
            self.follow_cpu_watches(va, Some(phys));
        }
        old
    }

    /// Unmaps the 64 KiB page `va` (as [`map`](Engine::map)).
    pub fn unmap(&self, va: u64) -> Option<PhysPage> {
        let old = self.pages.unmap(va);
        if old.is_some() {
            self.follow_cpu_watches(va, None);
        }
        old
    }

    /// [`map`](Engine::map) of each `(va, phys)` in turn (xmem: a view's
    /// pages), with the CPU watches over them followed in one hold of the
    /// protect lock and **one** protector call instead of one a page: a
    /// streamed texture's view of N pages is then one `VirtualProtect` per
    /// title view of the run, not N (run 1884: ~6,000 single-page `watch`
    /// calls a second). The OS changes are those of the maps one by one
    /// (`follow_cpu_watches_many`). Returns, for each map, whether the page
    /// table took it (inside its window), in order.
    /// `VICTORY_VK_REMAP_BATCH=0`: one map at a time, as before.
    pub fn map_many(&self, maps: &[(u64, PhysPage)]) -> Vec<bool> {
        if !remap_batch_on() {
            return maps
                .iter()
                .map(|&(va, phys)| {
                    self.map(va, phys);
                    self.pages.phys_at(va) == Some(phys)
                })
                .collect();
        }
        let taken = self.pages.map_many(maps);
        let moves: Vec<_> = (maps.iter().zip(&taken))
            .filter(|&(_, &took)| took)
            .map(|(&(va, phys), _)| (va, Some(phys)))
            .collect();
        self.follow_cpu_watches_many(&moves);
        taken
    }

    /// [`unmap`](Engine::unmap) of each page in turn, followed as
    /// [`map_many`](Engine::map_many).
    pub fn unmap_many(&self, vas: &[u64]) {
        if !remap_batch_on() {
            for &va in vas {
                self.unmap(va);
            }
            return;
        }
        let gone = self.pages.unmap_many(vas);
        let moves: Vec<_> = gone.into_iter().map(|va| (va, None)).collect();
        self.follow_cpu_watches_many(&moves);
    }

    /// xmem freed a section: page table and ownership forget it; returns the
    /// backing for the backend to free (after the binds this queues and
    /// after the last submission that could read it).
    ///
    /// The result is for reporting only: the same backings reach the
    /// backend through the next `SubmissionPlan::free`, which is what it
    /// frees (xmem, the caller, has no way to free card memory).
    pub fn drop_section(&self, s: SectionId) -> Vec<(PhysPage, Backing)> {
        // First: a `backed` that lands from here on frees its backing (it is
        // checked under the same lock as its `set_backing`), and one that
        // landed before is found by the drop below.
        locked(&self.carry).dropped_now.insert(s);
        let gone = self.pages.drop_section(s);
        self.owners.drop_section(s);
        // The section's views are gone with it: forget the guards without
        // touching protections (there is nothing left to protect).
        let pages: Vec<PhysPage> = gone.iter().map(|(p, _)| *p).collect();
        {
            let _p = self.lock_protect_all();
            // Pages under a CPU watch that never had backing are not in
            // `gone`: the watches let go of every page of the section.
            self.guards.watch_drop_section(s);
            self.guards.forget(&pages);
        }
        let mut carry = locked(&self.carry);
        carry.backed.retain(|p| p.section != s);
        carry.hot.retain(|r| r.page.section != s);
        carry.free.extend_from_slice(&gone);
        drop(carry);
        locked(&self.hot_fetch).retain(|p, _| p.section != s);
        gone
    }

    /// Per-page equivalent of [`drop_section`](Engine::drop_section), used by
    /// reusable slab pools (`hybrid_geom`) that free individual 64 KiB pages
    /// within a long-lived synthetic section. Unmaps each page, forgets its
    /// sparse backing (queuing zero-binds and handing the backing to the next
    /// `SubmissionPlan::free`), forgets ownership and guards (including CPU
    /// and texture watches), and purges carry / hot-fetch / block-hash state.
    pub fn drop_pages(&self, pages: &[(u64, PhysPage)]) -> Vec<(PhysPage, Backing)> {
        if pages.is_empty() {
            return Vec::new();
        }
        let phys_pages: Vec<PhysPage> = pages.iter().map(|&(_, p)| p).collect();
        // First: mark every dropped page in-flight (`u64::MAX`) so any racing
        // `backed_many` from an earlier plan frees its backing immediately.
        {
            let mut carry = locked(&self.carry);
            for &p in &phys_pages {
                carry.dropped_pages_now.insert(p, u64::MAX);
            }
        }
        let (gone, drop_seq) = self.pages.drop_pages_with_seq(pages);
        self.owners.forget_pages(&phys_pages);
        {
            let _p = self.lock_protect_pages(&phys_pages);
            self.guards.forget(&phys_pages);
        }
        let dropped_set: crate::fxhash::FxHashSet<PhysPage> = phys_pages.iter().copied().collect();
        {
            let mut carry = locked(&self.carry);
            for &p in &phys_pages {
                if let Some(slot) = carry.dropped_pages_now.get_mut(&p) {
                    if *slot == u64::MAX || *slot < drop_seq {
                        *slot = drop_seq;
                    }
                } else if let Some(slot) = carry.dropped_pages_prev.get_mut(&p)
                    && (*slot == u64::MAX || *slot < drop_seq)
                {
                    *slot = drop_seq;
                }
            }
            carry.backed.retain(|p| !dropped_set.contains(p));
            carry.hot.retain(|r| !dropped_set.contains(&r.page));
            carry.unkept.retain(|r| !dropped_set.contains(&r.page));
            carry.free.extend_from_slice(&gone);
        }
        locked(&self.hot_fetch).retain(|p, _| !dropped_set.contains(p));
        {
            let mut bh = locked(&self.block_hashes);
            for &p in &phys_pages {
                bh.remove(&p);
            }
        }
        locked(&self.pushed).retain(|r| !dropped_set.contains(&r.page));
        if cfg!(test) || crate::final_class::final_check_on() {
            let mut fc = locked(&self.final_check);
            for &p in &phys_pages {
                fc.forget(p, u16::MAX);
            }
        }
        gone
    }

    /// Runs `apply` with `page`'s current protection, under the lock the
    /// guard table and its protector calls hold (module doc). xmem calls it
    /// when it maps a new view of a page, to protect that view as the
    /// page's other views are: reading the protection and applying it
    /// outside this lock could land after a concurrent claim and leave the
    /// new view readable. `apply` sets the OS protection of the new view
    /// only: no other lock but xmem's view list, no call into the engine.
    /// `None`: the guard table doesn't track the page (never backed or
    /// claimed), so any protection on a view of it is the title's own.
    /// Lock order: xmem's `PHYSICAL`, then this, then xmem's view list.
    ///
    /// W41-2: `apply`'s second argument is the units of a write-guarded page
    /// the card claimed ([`GuardTable::part_units`](crate::guard::GuardTable::part_units)):
    /// no access at the new view, whatever the page's protection says.
    pub fn with_protection(
        &self,
        page: PhysPage,
        apply: impl FnOnce(Option<crate::guard::Protect>, u16),
    ) {
        let _p = self.lock_protect_page(page);
        apply(self.guards.tracked(page), self.guards.part_units(page));
    }

    /// [`with_protection`](Engine::with_protection) with the units the page
    /// has protected (`armed` of a write-guarded page, the OS truth at every
    /// view; all of a no-access page): xmem's new view gets those units'
    /// protection only (`guard::new_view_exact_on`).
    /// The second argument as in [`with_protection`](Engine::with_protection).
    pub fn with_protection_units(
        &self,
        page: PhysPage,
        apply: impl FnOnce(Option<(crate::guard::Protect, u16)>, u16),
    ) {
        let _p = self.lock_protect_page(page);
        apply(
            self.guards.tracked_units(page),
            self.guards.part_units(page),
        );
    }

    /// [`with_protection_units`](Engine::with_protection_units) for several
    /// pages at once (a new view of many pages: xmem merges the runs that go
    /// on from one page into the next), under the protect locks of all of
    /// them. Same lock order.
    pub fn with_protection_units_many(
        &self,
        pages: &[PhysPage],
        apply: impl FnOnce(&[Option<(crate::guard::Protect, u16)>], &[u16]),
    ) {
        let _p = self.lock_protect_pages(pages);
        apply(
            &self.guards.tracked_units_many(pages),
            &self.guards.part_units_many(pages),
        );
    }

    /// [`with_protection_units_many`](Engine::with_protection_units_many)
    /// for new views of `pages` at the 64 KiB virtual pages `vas`, with the
    /// lazy-page rule (`GuardTable::new_view_units_many`): a lazily kept page
    /// no watch covers there gets nothing at the new view and is open in the
    /// table from now on. Same locks.
    pub fn with_new_view_units_many(
        &self,
        pages: &[PhysPage],
        vas: &[u64],
        apply: impl FnOnce(&[Option<(crate::guard::Protect, u16)>], &[u16]),
    ) {
        let _p = self.lock_protect_pages(pages);
        apply(
            &self.guards.new_view_units_many(pages, vas),
            &self.guards.part_units_many(pages),
        );
    }

    // ---- names --------------------------------------------------------------

    /// A per-use name (record time hint; the submission names again).
    pub fn name(&self, range: Range) {
        self.pages.name(range)
    }

    /// Weak names (vk-cut-sparse-dup): each class B range of `ranges` is
    /// named except the pages some live texture source covers whole
    /// ([`TextureIndex::full_bits`](crate::texidx::TextureIndex::full_bits)).
    /// Those hold texture bytes the textures keep their own image of; a
    /// weak name does not back them (a strong name of them still does).
    /// Call before the submission's `begin_submission`, as names are.
    pub fn name_weak(&self, ranges: &[Range]) {
        self.name_weak_lists([ranges]);
    }

    /// [`name_weak`](Engine::name_weak) of each of `lists` in turn (a
    /// submission's lists), with the same result, page for page: a range
    /// that lies inside one range an earlier list (or an earlier range of
    /// the same call) has already weakly named is passed over, since every
    /// page it would name is named, or skipped as done, already
    /// (vk-note-use-lockfree: root SRVs are named to their home's end, GiBs,
    /// by list after list of the same submission).
    ///
    /// Containment in a single earlier range only (a range covered by two
    /// overlapping ones is named again: its runs of pages can differ from
    /// either's). The earlier ranges are kept as their maximal ones, sorted
    /// by start; their ends then rise with their starts, so the one that
    /// starts last at or before a range's start is the only one that can
    /// hold it.
    pub fn name_weak_lists<'a>(&self, lists: impl IntoIterator<Item = &'a [Range]>) {
        let mut lists = lists.into_iter().filter(|l| !l.is_empty()).peekable();
        if lists.peek().is_none() {
            return;
        }
        self.with_ranges(|t| {
            let mut last: Option<(Range, crate::Class)> = None;
            let mut named = WeakCover::default();
            for r in lists.flatten().copied() {
                let home = if let Some((hr, cls)) = last
                    && r.start >= hr.start
                    && r.end <= hr.end
                {
                    Some((hr, cls))
                } else if let Some((hr, h)) = t.lookup(r.start) {
                    last = Some((hr, h.class));
                    Some((hr, h.class))
                } else {
                    None
                };
                if let Some((hr, cls)) = home
                    && cls != crate::Class::Section
                    && r.end <= hr.end
                {
                    continue;
                }
                if named.holds(r) {
                    // Named before in this call: only the window count.
                    self.pages.note_outside(r);
                    continue;
                }
                self.pages.name_masked(r, |p| self.textures.full_bits(p));
                named.add(r);
            }
        });
    }

    /// A heap record now names `range` (class B part pinned; others
    /// ignored).
    pub fn pin(&self, range: Range) {
        self.pages.pin(range)
    }

    /// The heap record that named `range` was overwritten or freed.
    ///
    /// H30 ([`Engine::set_unpin_log`]): with the log on, `range` is logged
    /// **before** the pin goes, under the log's lock, so a reader that sees
    /// the page unpinned and then takes the log ([`Engine::take_unpinned`])
    /// finds it there (its lock waits for this call to end).
    pub fn unpin(&self, range: Range) {
        if self.unpin_log_on.load(std::sync::atomic::Ordering::Acquire) {
            let mut g = locked(&self.unpin_log);
            g.push(range);
            self.pages.unpin(range);
            drop(g);
        } else {
            self.pages.unpin(range)
        }
    }

    /// H30 (`victory-vk`'s `VICTORY_VK_SPARSE_NARROW_WAIT`): log every
    /// [`Engine::unpin`]'s range from now on, for [`Engine::take_unpinned`].
    /// Turn it on before the first pin (the backend does at its start) and
    /// take the log regularly: nothing else drains it.
    pub fn set_unpin_log(&self, on: bool) {
        self.unpin_log_on
            .store(on, std::sync::atomic::Ordering::Release);
        if !on {
            locked(&self.unpin_log).clear();
        }
    }

    /// H30: the ranges [`Engine::unpin`] logged since the last call (empty
    /// with the log off). A page whose pin went is reachable through the
    /// descriptor that held it only by card work handed out before the
    /// unpin: the caller stamps these ranges with what is handed out now.
    pub fn take_unpinned(&self) -> Vec<Range> {
        let mut g = locked(&self.unpin_log);
        if g.is_empty() {
            return Vec::new();
        }
        std::mem::take(&mut *g)
    }

    /// Whether every page of `range` the page table covers is pinned now
    /// (the create-time pin verifier's check; a load a page).
    pub fn all_pinned(&self, range: Range) -> bool {
        self.pages.all_pinned(range)
    }

    /// The bytes of every texture over title address `range` changed
    /// without a write: xmem showed other pages there (a remap). The next
    /// `begin_submission` reports each texture with the part of `range`
    /// inside its extent in `dirty_textures`. No write-log entry, no push:
    /// the card's bytes are what they were, and textures over other
    /// addresses that show the same physical pages are left alone.
    pub fn mark_textures(&self, range: Range) {
        if range.is_empty() {
            return;
        }
        let found = self.textures.over(range);
        if !found.is_empty() {
            locked(&self.carry).marked.extend(found);
        }
    }

    /// The bytes of `range` of texture `id` (and no other texture) are to be
    /// uploaded at the next submission, though no write touched them
    /// (WP-M20b): the texture was made after the title wrote them, at its
    /// first use, and nothing else would ever mark them. Reported in the next
    /// `begin_submission`'s `dirty_textures` with the other marks (united per
    /// texture); no write-log entry, no push. The texture must be known to
    /// the consumer by then (vk_tex marks after the texture is findable).
    /// Empty ranges are ignored. Locks: `carry`, a leaf.
    pub fn mark_texture(&self, id: TextureId, range: Range) {
        if !range.is_empty() {
            locked(&self.carry).marked.push((id, range));
        }
    }

    /// WP-M17: xmem mapped or unmapped pages in `range`: the textures over it
    /// are queued for the residency step to recompute their presence (levels
    /// whose pages are all mapped). Deduped; a no-op while the feed is off
    /// ([`PresenceFeed::set_on`]). Leaf locks only (the texture index, the
    /// queue): xmem calls it under its `PHYSICAL` lock.
    pub fn presence_changed(&self, range: Range) {
        if range.is_empty() || !self.presence.is_on() {
            return;
        }
        let found = self.textures.over(range);
        if !found.is_empty() {
            self.presence.push(found.into_iter().map(|(id, _)| id));
        }
    }

    /// The textures [`Engine::presence_changed`] queued since the last take.
    pub fn take_presence_changed(&self) -> Vec<TextureId> {
        self.presence.take()
    }

    /// Which levels of a texture at title `address` are present: level `l` is
    /// present when every 64 KiB page of every subresource `i` with `i % mips
    /// == l` (`Source::subresources`, relative to `address`) is mapped in the
    /// page table. A texture whose home is not a class B section (class A and
    /// C bytes are the title's own and always there, or no home at all) has
    /// every level present. Lock-free reads of the page table.
    pub fn levels_present(
        &self,
        address: u64,
        subresources: &[(u64, u64)],
        mips: u32,
    ) -> Vec<bool> {
        let mut out = vec![true; mips as usize];
        if mips == 0 || self.with_ranges(|t| t.class_of(address)) != Some(Class::Section) {
            return out;
        }
        for (i, &(offset, len)) in subresources.iter().enumerate() {
            let level = i % mips as usize;
            if !out[level] || len == 0 {
                continue;
            }
            let start = address + offset;
            self.pages.for_each_run(Range::new(start, len), |_, run| {
                if run.is_none() {
                    out[level] = false;
                }
            });
        }
        out
    }

    // ---- the submission ---------------------------------------------------

    /// Step 1 (module doc). No hot pre-judge (W40-3): every hot unit is
    /// pushed, as before.
    pub fn begin_submission(&self, frame: u32, named: &[Range]) -> SubmissionPlan {
        self.begin_submission_ex(frame, named, false, false)
    }

    /// Wave 50: `skip_hot` skips re-injecting `carry.hot` on back-to-back
    /// batches released inside the same `pump_batches` call on a queue whose
    /// hot units were already hashed and pushed microseconds earlier.
    ///
    /// W40-3: with [`hot_prejudge_on`], the carry's unchanged open hot units
    /// are judged here and kept out of the pushes (`SubmissionPlan::hot_kept`).
    /// The caller then calls [`take_unkept`](Self::take_unkept) right after
    /// the arm, before any push run is read.
    ///
    /// W42-1: `par`, a runner the pre-judge may hash the hot runs on
    /// ([`ParRun`]; no engine lock is held while it runs).
    pub fn begin_submission_opts(
        &self,
        frame: u32,
        named: &[Range],
        skip_hot: bool,
        par: Option<ParRun<'_>>,
    ) -> SubmissionPlan {
        self.begin_submission_par(frame, named, skip_hot, hot_prejudge_on(), par)
    }

    /// [`begin_submission_opts`](Self::begin_submission_opts) with the
    /// pre-judge given (and no runner).
    pub fn begin_submission_ex(
        &self,
        frame: u32,
        named: &[Range],
        skip_hot: bool,
        prejudge: bool,
    ) -> SubmissionPlan {
        self.begin_submission_par(frame, named, skip_hot, prejudge, None)
    }

    /// [`begin_submission_ex`](Self::begin_submission_ex) with the
    /// pre-judge's runner given.
    pub fn begin_submission_par(
        &self,
        frame: u32,
        named: &[Range],
        skip_hot: bool,
        prejudge: bool,
        par: Option<ParRun<'_>>,
    ) -> SubmissionPlan {
        // Hot units judged per frame (guard.rs `Inner::frame`);
        // `VICTORY_VK_HOT_PER_FRAME=0` keeps the per-submission history.
        static PER_FRAME: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *PER_FRAME
            .get_or_init(|| std::env::var("VICTORY_VK_HOT_PER_FRAME").map_or(true, |v| v != "0"))
        {
            self.guards.set_frame(frame);
        }
        // Names first: a take only guarantees what was named before it.
        // Skip ranges wholly inside Class A (Host) or Class C (Bar): they have
        // no sparse pages in `PageTable`, so naming them only caused `take` to
        // scan them as unmapped on every submission.
        let t0 = std::time::Instant::now();
        self.pages.start_frame(frame);
        // T3.2 (`engine/gpu_read.rs`): the class A names for the meter and
        // the class C names for the texture refresh, each clamped to its
        // home, collected only while that part is on.
        let meter = self.gpu_read.meter.is_on();
        let class_c = self.gpu_read.class_c.any();
        let mut named_a: Vec<Range> = Vec::new();
        let mut named_c: Vec<Range> = Vec::new();
        self.with_ranges(|t| {
            let mut last: Option<(Range, crate::Class)> = None;
            let mut wide = p99::name_cover_on().then(WeakCover::default);
            for &r in named {
                let home = if let Some((hr, cls)) = last
                    && r.start >= hr.start
                    && r.end <= hr.end
                {
                    Some((hr, cls))
                } else if let Some((hr, h)) = t.lookup(r.start) {
                    last = Some((hr, h.class));
                    Some((hr, h.class))
                } else {
                    None
                };
                if let Some((hr, cls)) = home {
                    let clamped = || Range {
                        start: r.start,
                        end: r.end.min(hr.end),
                    };
                    match cls {
                        crate::Class::InPlace if meter => named_a.push(clamped()),
                        crate::Class::CardArena if class_c => named_c.push(clamped()),
                        _ => {}
                    }
                    if cls != crate::Class::Section && r.end <= hr.end {
                        continue;
                    }
                }
                if let Some(wide) = &mut wide {
                    if wide.holds(r) {
                        // Named by a wide one before it: only the window count.
                        self.pages.note_outside(r);
                        continue;
                    }
                    if r.len() >= p99::NAME_COVER_MIN {
                        wide.add(r);
                    }
                }
                self.pages.name(r);
            }
        });
        if meter {
            self.gpu_read.meter.note(frame, &named_a);
        }
        let class_c_marks = if named_c.is_empty() {
            Vec::new()
        } else {
            self.gpu_read.class_c.select(&named_c)
        };
        let t_name = t0.elapsed().as_nanos() as u64;
        let t_hot = std::time::Instant::now();
        // Hot units stay open, so their writes are pushed every submission
        // unless `skip_hot` (back-to-back batch in the same `pump_batches`).
        let hot = {
            let mut carry = locked(&self.carry);
            // The generations of dropped sections and pages (`Carry::dropped_now`).
            carry.dropped_prev = std::mem::take(&mut carry.dropped_now);
            carry.dropped_pages_prev = std::mem::take(&mut carry.dropped_pages_now);
            if skip_hot {
                Vec::new()
            } else {
                std::mem::take(&mut carry.hot)
            }
        };
        // W40-3: the unchanged open hot runs stay out of the log.
        let (hot, mut hot_kept, kept_textures) = if prejudge && !hot.is_empty() {
            self.prejudge_hot(hot, par)
        } else {
            (hot, Vec::new(), Vec::new())
        };
        if !hot.is_empty() {
            self.log.record_phys(&hot, Producer::Guard);
        }
        let t1 = std::time::Instant::now();
        let t_hot = (t1 - t_hot).as_nanos() as u64;
        let (drained, mut push, t_drain, t_plan) = {
            // One step for CPU readers (see `pushed`).
            let mut pushed = locked(&self.pushed);
            let tw = split_add(0, t1);
            // Drain before the take: writes on pages backed in this
            // submission are in the fill (it reads current bytes), so
            // dropping them is right.
            let drained = self.with_ranges(|t| self.log.drain(t, &self.pages, &self.textures));
            split_add(1, tw);
            let t_drain = t1.elapsed().as_nanos() as u64;
            let t2 = std::time::Instant::now();
            // Before any claim of this submission (end_submission): run 942.
            let push = self.owners.plan_push(&drained.pushes);
            // Runs on card-owned pages are exact (`plan_push` refuses the
            // rest there). Pages that became CPU-owned (fetched) drop out.
            // Wave 33: single batched `OwnershipTable` lock instead of N locks.
            pushed.extend_from_slice(&push.runs);
            self.owners.retain_card_owned(&mut pushed);
            merge_runs(&mut pushed);
            let t_plan = t2.elapsed().as_nanos() as u64;
            (drained, push, t_drain, t_plan)
        };
        let t3 = std::time::Instant::now();
        let (named, take_seq) = self.pages.take_newly_named_with_seq(frame);
        self.note_tex_bypass_backs(&named.back);
        let unmapped_named = self.class_b_pages_among(&named.unmapped_at);
        let t_take = t3.elapsed().as_nanos() as u64;
        // Parked CPU-owned pages lose their backing now; their pushes are
        // dropped (nothing to push to, and `arm` must not guard them again).
        let t4 = std::time::Instant::now();
        let gave = self.give_back_parked();
        if !gave.is_empty() {
            let gave: crate::fxhash::FxHashSet<PhysPage> = gave.into_iter().collect();
            push.runs.retain(|r| !gave.contains(&r.page));
            self.drop_kept(&mut hot_kept, |p| gave.contains(&p));
        }
        let t_parked = t4.elapsed().as_nanos() as u64;
        let parts = [t_name, t_hot, t_drain, t_plan, t_take, t_parked];
        BEGIN_SUB_LAST.set(parts);
        for (max, ns) in BEGIN_SUB_MAX.iter().zip(parts) {
            max.fetch_max(ns, Ordering::Relaxed);
        }
        BEGIN_SUB_NS[0].fetch_add(t_name, Ordering::Relaxed);
        BEGIN_SUB_NS[1].fetch_add(t_drain, Ordering::Relaxed);
        BEGIN_SUB_NS[2].fetch_add(t_plan, Ordering::Relaxed);
        BEGIN_SUB_NS[3].fetch_add(t_take, Ordering::Relaxed);
        BEGIN_SUB_NS[4].fetch_add(t_parked, Ordering::Relaxed);
        let (free, mut marked) = {
            let mut carry = locked(&self.carry);
            carry.take_map_seq = take_seq;
            (
                std::mem::take(&mut carry.free),
                std::mem::take(&mut carry.marked),
            )
        };
        marked.extend(class_c_marks);
        let mut dirty_textures = drained.dirty_textures;
        if !marked.is_empty() || !kept_textures.is_empty() {
            dirty_textures.extend(marked);
            dirty_textures.extend(kept_textures);
            merge_textures(&mut dirty_textures);
        }
        SubmissionPlan {
            free,
            push,
            back: named.back,
            dirty_textures,
            homeless: drained.homeless,
            unmapped_named,
            upto: drained.upto,
            hot_kept,
        }
    }

    /// How many of the virtual pages `vas` (ascending) lie in a class B home.
    /// The page table's window covers class A and C memory too (WP-M15: it
    /// starts at 0), and a name of those has no page to find, rightly: only
    /// a class B name with nothing mapped is an anomaly (`unmapped_named`,
    /// a rung-2 criterion). No home at all is the resolver's counter.
    fn class_b_pages_among(&self, vas: &[u64]) -> u32 {
        if vas.is_empty() {
            return 0;
        }
        self.with_ranges(|t| {
            let (mut n, mut last) = (0u32, None::<(Range, bool)>);
            for &va in vas {
                let (r, is_b) = match last {
                    Some((r, b)) if r.contains(va) => (r, b),
                    _ => match t.lookup(va) {
                        Some((r, h)) => (r, h.class == crate::Class::Section),
                        None => (Range::new(va, PAGE), false),
                    },
                };
                last = Some((r, is_b));
                n += u32::from(is_b);
            }
            n
        })
    }

    /// Step 2: `phys` got backing `b`.
    ///
    /// If the page's section was dropped since `begin_submission` put it in
    /// `plan.back`, the backing is not kept: it goes back to the backend in
    /// the next plan's `free`, and the page is not armed.
    pub fn backed(&self, phys: PhysPage, b: Backing) {
        self.backed_many(&[(phys, b)]);
    }

    /// Wave 30 + Wave 121: batched `backed()` under ONE `carry` lock AND ONE
    /// `PageTable` lock (`set_backings_many`), avoiding per-page lock churn
    /// during heavy streaming (`canal-fast` `backed_many`: 539 ms / 10 s).
    pub fn backed_many(&self, entries: &[(PhysPage, Backing)]) {
        if entries.is_empty() {
            return;
        }
        let mut carry = locked(&self.carry);
        let take_seq = carry.take_map_seq;
        let mut live: Vec<(PhysPage, Backing)> = Vec::with_capacity(entries.len());
        for &(phys, b) in entries {
            let page_dropped = carry
                .dropped_pages_now
                .get(&phys)
                .is_some_and(|&drop_seq| drop_seq >= take_seq)
                || carry
                    .dropped_pages_prev
                    .get(&phys)
                    .is_some_and(|&drop_seq| drop_seq >= take_seq);
            if carry.dropped_now.contains(&phys.section)
                || carry.dropped_prev.contains(&phys.section)
                || page_dropped
            {
                carry.free.push((phys, b));
                continue;
            }
            live.push((phys, b));
        }
        if !live.is_empty() {
            self.pages.set_backings_many(&live, |phys, b, ok| {
                if ok {
                    carry.backed.push(phys);
                } else {
                    carry.free.push((phys, b));
                }
            });
        }
    }

    /// The submission's pass over parked backings (WP-M13): a CPU-owned page
    /// that lost its last title address has no use for its backing (the title
    /// bytes are the truth; a later naming fills it whole), so it is taken
    /// back like a reclaimed one: backing to `carry.free`, ownership and
    /// guards forgotten **and the protector applied** (the page's views
    /// outside the window stay protected otherwise). Card-owned parked pages
    /// keep their backing: the card's bytes are in it, and its parking page
    /// is its address until a title address shows the page again, or the
    /// budget reclaims it. Only the submitting thread claims a page, and a
    /// reader fetches only from a card-owned one, so a `Cpu` page read here
    /// stays CPU-owned until `give_back` (which re-checks that no `map`
    /// re-aliased it). Returns the pages given back.
    fn give_back_parked(&self) -> Vec<PhysPage> {
        if !self.pages.parked_any() {
            return Vec::new();
        }
        let mut gave: Vec<(PhysPage, Backing)> = Vec::new();
        for p in self.pages.parked_pages() {
            if crate::copy::card_owned(self.owners.owner(p)) {
                continue;
            }
            if let Some(b) = self.pages.give_back(p) {
                gave.push((p, b));
            }
        }
        if gave.is_empty() {
            return Vec::new();
        }
        let pages: Vec<PhysPage> = gave.iter().map(|(p, _)| *p).collect();
        for p in &pages {
            self.owners.forget_page(*p);
        }
        {
            let _p = self.lock_protect_pages(&pages);
            // A page under a CPU watch stays guarded for it.
            let ops = self.guards.unback(&pages);
            if let Some(protector) = self.protector.get() {
                protector.protect_as(Vp::GiveBack, &ops);
            }
        }
        let gone: crate::fxhash::FxHashSet<PhysPage> = pages.iter().copied().collect();
        let mut carry = locked(&self.carry);
        carry.backed.retain(|p| !gone.contains(p));
        carry.hot.retain(|r| !gone.contains(&r.page));
        carry.free.extend(gave);
        pages
    }

    /// Step 3: arms the guards for this submission's backed pages and
    /// pushed units (through the protector; a no-op without one). The hot
    /// units it leaves open are added to the next `begin_submission`'s
    /// pushes as `Producer::Guard` runs.
    pub fn arm(&self, plan: &SubmissionPlan) {
        let backed = std::mem::take(&mut locked(&self.carry).backed);
        let Some(protector) = self.protector.get() else {
            return;
        };
        let t0 = std::time::Instant::now();
        let _p = self.lock_protect_pages(&backed);
        let t1 = std::time::Instant::now();
        let (ops, hot, unkept) =
            self.guards
                .after_push_kept(&backed, &plan.push.runs, &plan.hot_kept);
        let t2 = std::time::Instant::now();
        let os0 = os_protects_now();
        protector.protect_as(Vp::Arm, &ops);
        drop(_p);
        let t3 = std::time::Instant::now();
        {
            // Wave 28B's counters (`crate::w28b`): an inline arm, either side.
            use crate::w28b::{
                C_ARM_INLINE, C_ARM_OPS, C_ARM_OS, C_ARM_TABLE_NS, C_ARM_VP_NS, add,
            };
            let on = crate::w28b::on();
            add(on, C_ARM_INLINE, 1);
            add(on, C_ARM_OPS, ops.len() as u64);
            add(on, C_ARM_OS, os_protects_now().saturating_sub(os0));
            add(on, C_ARM_TABLE_NS, (t2 - t1).as_nanos() as u64);
            add(on, C_ARM_VP_NS, (t3 - t2).as_nanos() as u64);
        }
        // Wave 23B's counters (`crate::w23b`): the arm's parts.
        {
            use crate::w23b::{A_CALLS, A_LOCK_NS, A_OPS, A_TABLE_NS, A_VP_NS, ARM, add, side};
            let k = &ARM[side(crate::w23b::on())];
            add(k, A_CALLS, 1);
            add(k, A_OPS, ops.len() as u64);
            add(k, A_LOCK_NS, (t1 - t0).as_nanos() as u64);
            add(k, A_TABLE_NS, (t2 - t1).as_nanos() as u64);
            add(k, A_VP_NS, (t3 - t2).as_nanos() as u64);
        }
        let mut carry = locked(&self.carry);
        carry.hot = hot;
        carry.unkept = unkept;
    }

    /// Wave 28B ([`crate::w28b`]): [`arm`](Engine::arm)'s table step alone,
    /// when it may leave its protect to another thread: no page was newly
    /// backed (`arm` holds those pages' protect shards from before the table
    /// step to after the protect, so a racing fault never sees the one
    /// without the other) and a protector is set. Then the guard table is
    /// updated, the hot units are carried as `arm` carries them, and the
    /// returned ops are what `arm` would protect: pass them to
    /// [`arm_protect`](Engine::arm_protect) (any thread) **before any byte
    /// of this submission is read**. `None`: nothing was done; call `arm`.
    /// `on`: the side Wave 28B's counters go to (the caller's read of
    /// [`crate::w28b::on`]).
    pub fn arm_split(&self, plan: &SubmissionPlan, on: bool) -> Option<ArmOps> {
        {
            let carry = locked(&self.carry);
            if !carry.backed.is_empty() {
                return None;
            }
        }
        self.protector.get()?;
        let t1 = std::time::Instant::now();
        let (ops, hot, unkept) = self
            .guards
            .after_push_kept(&[], &plan.push.runs, &plan.hot_kept);
        let t2 = std::time::Instant::now();
        {
            use crate::w23b::{A_CALLS, A_OPS, A_TABLE_NS, ARM, add, side};
            let k = &ARM[side(crate::w23b::on())];
            add(k, A_CALLS, 1);
            add(k, A_OPS, ops.len() as u64);
            add(k, A_TABLE_NS, (t2 - t1).as_nanos() as u64);
        }
        crate::w28b::add(on, crate::w28b::C_ARM_TABLE_NS, (t2 - t1).as_nanos() as u64);
        crate::w28b::add(on, crate::w28b::C_ARM_OPS, ops.len() as u64);
        let mut carry = locked(&self.carry);
        carry.hot = hot;
        carry.unkept = unkept;
        drop(carry);
        Some(ArmOps {
            ops,
            fresh: Vec::new(),
            joined: p99::arm_coalesce_on(),
            on,
        })
    }

    /// [`arm_split`](Engine::arm_split) for a release that newly backed pages
    /// ([`p99::arm_split_backed_on`]; `None`, nothing done: the switch is off,
    /// no page is newly backed or there is no protector). The newly backed
    /// pages are protected here, with their protect shards held from before
    /// the table step, as [`arm`](Engine::arm) does. The shards are then let
    /// go, and the other pages' ops, which never needed them (`arm_split`
    /// leaves them to another thread without), are returned for
    /// [`arm_protect`](Engine::arm_protect) before any byte is read.
    ///
    /// `arm` held the shards (all of them from 64 pages on) over every
    /// protect of the release: a title fault, and the descriptor sync's CPU
    /// watch take, waited for all of it.
    pub fn arm_split_backed(&self, plan: &SubmissionPlan, on: bool) -> Option<ArmOps> {
        if !p99::arm_split_backed_on() {
            return None;
        }
        let protector = self.protector.get()?;
        let backed = {
            let mut carry = locked(&self.carry);
            if carry.backed.is_empty() {
                return None;
            }
            std::mem::take(&mut carry.backed)
        };
        let t0 = std::time::Instant::now();
        let held = self.lock_protect_pages(&backed);
        let t1 = std::time::Instant::now();
        let (ops, hot, unkept) =
            self.guards
                .after_push_kept(&backed, &plan.push.runs, &plan.hot_kept);
        let t2 = std::time::Instant::now();
        let fresh: crate::fxhash::FxHashSet<PhysPage> = backed.iter().copied().collect();
        let n_ops = ops.len() as u64;
        let (now, rest): (Vec<GuardOp>, Vec<GuardOp>) =
            ops.into_iter().partition(|o| fresh.contains(&o.page));
        let os0 = os_protects_now();
        protector.protect_as(Vp::Arm, &now);
        drop(held);
        let t3 = std::time::Instant::now();
        {
            use crate::w23b::{A_CALLS, A_LOCK_NS, A_OPS, A_TABLE_NS, A_VP_NS, ARM, add, side};
            let k = &ARM[side(crate::w23b::on())];
            add(k, A_CALLS, 1);
            add(k, A_OPS, n_ops);
            add(k, A_LOCK_NS, (t1 - t0).as_nanos() as u64);
            add(k, A_TABLE_NS, (t2 - t1).as_nanos() as u64);
            add(k, A_VP_NS, (t3 - t2).as_nanos() as u64);
        }
        {
            use crate::w28b::{C_ARM_OPS, C_ARM_OS, C_ARM_TABLE_NS, C_ARM_VP_NS, add};
            add(on, C_ARM_OPS, n_ops);
            add(on, C_ARM_OS, os_protects_now().saturating_sub(os0));
            add(on, C_ARM_TABLE_NS, (t2 - t1).as_nanos() as u64);
            add(on, C_ARM_VP_NS, (t3 - t2).as_nanos() as u64);
        }
        let mut carry = locked(&self.carry);
        carry.hot = hot;
        carry.unkept = unkept;
        drop(carry);
        Some(ArmOps {
            ops: rest,
            fresh: Vec::new(),
            joined: p99::arm_coalesce_on(),
            on,
        })
    }

    /// [`arm_split_backed`](Engine::arm_split_backed) with nothing of the
    /// newly backed pages done here ([`p99::arm_fresh_async_on`]; `None`,
    /// nothing done, as there): they are left in the returned ops, and
    /// [`arm_protect_steps`](Engine::arm_protect_steps) takes them a few at a
    /// time, each few's table step and protect under their protect shards, as
    /// `arm` does for all. Until then such a page is what it was before it
    /// was backed: a store to it is in the bytes the release reads after the
    /// page's step, and is recorded for a watch that covers it.
    pub fn arm_split_fresh(&self, plan: &SubmissionPlan, on: bool) -> Option<ArmOps> {
        if !p99::arm_fresh_async_on() {
            return None;
        }
        self.protector.get()?;
        let fresh = {
            let mut carry = locked(&self.carry);
            if carry.backed.is_empty() {
                return None;
            }
            std::mem::take(&mut carry.backed)
        };
        // `carry.backed` is empty now: this is the arm without them.
        let Some(mut ops) = self.arm_split(plan, on) else {
            locked(&self.carry).backed.extend(fresh);
            return None;
        };
        ops.fresh = fresh;
        if ops.joined {
            // Pages that follow one another, for one OS call ([`arm_parts`]).
            ops.fresh.sort_unstable();
        }
        Some(ops)
    }

    /// Wave 28B: the protect of an [`arm_split`](Engine::arm_split) (on
    /// any thread; the protector's own locks order it against faults and
    /// other protects, as when `arm` calls it on the submitting thread).
    pub fn arm_protect(&self, ops: &ArmOps) {
        self.arm_protect_steps(ops, &mut |_| {});
    }

    /// [`arm_protect`](Engine::arm_protect), telling `step` how far it is:
    /// `step(0)` once the re-arms are done, then `step(k)` once the first `k`
    /// of [`ArmOps::fresh`] are armed. The bytes of what a step covers may be
    /// read from then on.
    ///
    /// With [`p99::arm_fresh_async_on`] the protector is called for
    /// [`p99::ARM_CHUNK`] pages, or a run of them ([`arm_parts`]), at a time: it holds the title's view list over
    /// a call, and a title thread that maps pages or resolves a fault waits
    /// for it.
    pub fn arm_protect_steps(&self, ops: &ArmOps, step: &mut dyn FnMut(usize)) {
        let Some(protector) = self.protector.get() else {
            step(0);
            step(ops.fresh.len());
            return;
        };
        let t2 = std::time::Instant::now();
        let os0 = os_protects_now();
        let [rearms, fresh] = self.arm_parts(ops, false);
        if rearms.is_empty() {
            protector.protect_as(Vp::Arm, &[]);
        }
        for some in arm_parts::ranges(&rearms) {
            protector.protect_as(Vp::Arm, &ops.ops[some]);
        }
        step(0);
        let mut n_ops = 0;
        for some in arm_parts::ranges(&fresh) {
            let done = some.end;
            n_ops += self.arm_fresh_some(protector.as_ref(), &ops.fresh[some]);
            step(done);
        }
        crate::w28b::add(ops.on, crate::w28b::C_ARM_OPS, n_ops);
        let ns = t2.elapsed().as_nanos() as u64;
        {
            use crate::w23b::{A_OPS, A_VP_NS, ARM, add, side};
            let k = &ARM[side(crate::w23b::on())];
            add(k, A_VP_NS, ns);
            add(k, A_OPS, n_ops);
        }
        crate::w28b::add(ops.on, crate::w28b::C_ARM_VP_NS, ns);
        crate::w28b::add(
            ops.on,
            crate::w28b::C_ARM_OS,
            os_protects_now().saturating_sub(os0),
        );
    }

    /// The guards and protects of the newly backed pages `some`, under their
    /// own shards. How many ops that was.
    fn arm_fresh_some(&self, protector: &dyn Protector, some: &[PhysPage]) -> u64 {
        let held = self.lock_protect_pages(some);
        // A section dropped since has no backing any more, and its guards
        // are forgotten under these shards: either before now (its pages
        // are left out here) or after.
        let mut live: Vec<PhysPage> = some.to_vec();
        let mut backed = self.pages.backed_pages(some).into_iter();
        live.retain(|_| backed.next() == Some(true));
        let now = self.guards.arm_fresh(&live);
        let os0 = os_protects_now();
        protector.protect_as(Vp::Arm, &now);
        self.note_run_cost(&live, os_protects_now().saturating_sub(os0));
        drop(held);
        now.len() as u64
    }

    /// A part of [`arm_protect`](Engine::arm_protect): the re-arms `rearm` of
    /// [`ArmOps::ops`], then the pages `fresh` of [`ArmOps::fresh`]. Any
    /// thread, and several parts at once: every op of an arm write-guards, a
    /// page is in one of them, and each part holds only its own pages' shards.
    pub fn arm_protect_part(
        &self,
        ops: &ArmOps,
        rearm: std::ops::Range<usize>,
        fresh: std::ops::Range<usize>,
    ) {
        let Some(protector) = self.protector.get() else {
            return;
        };
        let t = std::time::Instant::now();
        let os0 = os_protects_now();
        if !rearm.is_empty() {
            protector.protect_as(Vp::Arm, &ops.ops[rearm]);
        }
        let n_ops = if fresh.is_empty() {
            0
        } else {
            self.arm_fresh_some(protector.as_ref(), &ops.fresh[fresh])
        };
        let ns = t.elapsed().as_nanos() as u64;
        {
            use crate::w23b::{A_OPS, A_VP_NS, ARM, add, side};
            let k = &ARM[side(crate::w23b::on())];
            add(k, A_VP_NS, ns);
            add(k, A_OPS, n_ops);
        }
        use crate::w28b::{C_ARM_OPS, C_ARM_OS, C_ARM_VP_NS, add};
        add(ops.on, C_ARM_OPS, n_ops);
        add(ops.on, C_ARM_VP_NS, ns);
        add(ops.on, C_ARM_OS, os_protects_now().saturating_sub(os0));
    }

    /// The final class's verifier (`VICTORY_VK_FINAL_CHECK=1`; the backend
    /// calls it after [`arm`](Engine::arm)): records the
    /// hash of every unit made final since the last call, and (one
    /// submission in `VICTORY_VK_FINAL_CHECK_EVERY`) compares every final
    /// unit with its recorded hash. A changed unit is a violation: logged
    /// with its page and first address, put back on the guarded path
    /// (armed) and its bytes pushed. No engine lock may be held.
    pub fn check_final(&self) {
        use crate::final_class::final_check_every;
        let made = self.guards.take_finalized();
        if !made.is_empty() {
            let mut units: Vec<(u32, PhysPage, u32)> = Vec::new();
            for &(page, mask) in &made {
                for u in 0..crate::guard::UNITS {
                    if mask & (1 << u) != 0 {
                        units.push((u, page, u * UNIT));
                    }
                }
            }
            let hashes = self.hash_units(&units);
            let mut fc = locked(&self.final_check);
            for ((u, page, _), (_, h)) in units.iter().zip(hashes) {
                if let Some(h) = h {
                    fc.record(*page, *u as u8, h);
                }
            }
        }
        let keys = {
            let mut fc = locked(&self.final_check);
            if fc.is_empty() || !fc.due(final_check_every()) {
                return;
            }
            fc.units()
        };
        // Units no longer final (their generation ended) are forgotten.
        let mut pages: Vec<PhysPage> = keys.iter().map(|k| k.0).collect();
        pages.dedup();
        let masks = self.guards.final_masks(&pages);
        let still: Vec<(PhysPage, u8)> = keys
            .into_iter()
            .filter(|(p, u)| {
                pages
                    .binary_search(p)
                    .is_ok_and(|i| masks[i] & (1 << u) != 0)
            })
            .collect();
        {
            let mut fc = locked(&self.final_check);
            for (i, &p) in pages.iter().enumerate() {
                fc.forget(p, !masks[i]);
            }
        }
        let units: Vec<(u32, PhysPage, u32)> = still
            .iter()
            .enumerate()
            .map(|(i, &(p, u))| (i as u32, p, u32::from(u) * UNIT))
            .collect();
        let hashes = self.hash_units(&units);
        let now: Vec<((PhysPage, u8), Option<u64>)> = still
            .iter()
            .zip(hashes)
            .map(|(&k, (_, h))| (k, h))
            .collect();
        // A known write that ended a unit's generation while it was hashed
        // (its bytes in, its record after): no longer final, not compared.
        let masks = self.guards.final_masks(&pages);
        let now: Vec<((PhysPage, u8), Option<u64>)> = now
            .into_iter()
            .filter(|((p, u), _)| {
                pages
                    .binary_search(p)
                    .is_ok_and(|i| masks[i] & (1 << u) != 0)
            })
            .collect();
        let verdict = locked(&self.final_check).compare(&now);
        if verdict.violations.is_empty() {
            return;
        }
        let mut runs = Vec::with_capacity(verdict.violations.len());
        let mut found = Vec::with_capacity(verdict.violations.len());
        for &(page, u) in &verdict.violations {
            let va = self.pages.aliases(page).first().copied();
            let origin = locked(&self.final_check).take_origin(page, u);
            let (page_faults, page_final) = self.guards.final_page_state(page);
            let page_armed = self.guards.armed_mask(page);
            found.push(crate::final_class::Violation {
                page,
                unit: u,
                va: va.map(|v| v + u64::from(u) * u64::from(UNIT)),
                len: UNIT,
                origin: origin.map(|o| o.0),
                age: origin.map_or(0, |o| o.1),
                page_faults,
                page_final,
                page_armed,
            });
            let ops = self.guards.unfinal(page, 1 << u);
            if let Some(protector) = self.protector.get() {
                let _p = self.lock_protect_pages(&[page]);
                protector.protect_as(Vp::Final, &ops);
            }
            runs.push(PhysRange {
                page,
                offset: u32::from(u) * UNIT,
                len: UNIT,
            });
        }
        self.log.record_phys(&runs, Producer::Guard);
        locked(&self.final_violations).extend(found);
    }

    /// The final-class violations found since the last call, and the
    /// verifier's totals `(units compared, violations)` (the backend logs
    /// them; victory-mem has no logger).
    pub fn take_final_violations(&self) -> (Vec<crate::final_class::Violation>, u64, u64) {
        let v = std::mem::take(&mut *locked(&self.final_violations));
        let fc = locked(&self.final_check);
        (v, fc.total_compared, fc.total_violations)
    }

    /// Step 5.
    pub fn take_binds(&self) -> Vec<Bind> {
        self.pages.take_binds()
    }

    /// Step 7: the submission's card-written title ranges, claimed from
    /// `epoch` (class B parts; class A and C need no claim). Claimed pages
    /// become no-access (through the protector).
    ///
    /// This resolves `gpu_writes` through the page table **now**. The release
    /// does not use it: it resolves at `take_binds` ([`take_binds_resolving`](
    /// Engine::take_binds_resolving), what the card writes through) and claims
    /// those runs with [`end_submission_runs`](Engine::end_submission_runs);
    /// a `map` between the two must not move the claim (WP-M13).
    pub fn end_submission(&self, gpu_writes: &[Range], epoch: GpuEpoch) {
        let runs = self.class_b_runs(gpu_writes);
        self.end_submission_runs(&runs, epoch);
    }

    /// Step 5 and the resolution for step 7 in one hold of the page table's
    /// lock: the sparse binds as [`take_binds`](Engine::take_binds), and the
    /// class B parts of `gpu_writes` as physical runs, resolved against the
    /// page table those binds describe. Pass the runs to
    /// [`end_submission_runs`](Engine::end_submission_runs).
    pub fn take_binds_resolving(&self, gpu_writes: &[Range]) -> (Vec<Bind>, Vec<PhysRange>) {
        self.pages.take_binds_resolving(gpu_writes)
    }

    /// Step 7 for runs from [`take_binds_resolving`](Engine::take_binds_resolving).
    pub fn end_submission_runs(&self, runs: &[PhysRange], epoch: GpuEpoch) {
        self.claim_runs(runs, epoch, &[]);
    }

    /// [`end_submission_runs`](Engine::end_submission_runs), with `based`
    /// (sorted) the CPU-owned pages whose card bytes the backend read before
    /// the lists ran: they get no hashes of the title's bytes here; the
    /// backend sets the card's with [`set_block_hashes`](Engine::set_block_hashes)
    /// (main 12-03, run 1248: the card's copy of a CPU-owned page was stale,
    /// so every block hashed different from the title's and a copy-back
    /// carried stale bytes over live title pointers).
    pub fn end_submission_runs_based(
        &self,
        runs: &[PhysRange],
        epoch: GpuEpoch,
        based: &[PhysPage],
    ) {
        self.claim_runs(runs, epoch, based);
    }

    /// The block hashes a copy-back compares the card's bytes with.
    pub fn set_block_hashes(&self, page: PhysPage, hashes: Box<[u32]>) {
        locked(&self.block_hashes).insert(page, hashes);
    }

    /// [`PageTable::map_seq`]: the recorder captures it with its address
    /// snapshot and hands it back to [`claim_written`](Engine::claim_written).
    /// Capture it **before** reading the addresses the shader will be given:
    /// a change after the capture is skipped by the claim, so the claim can
    /// miss a page (the CPU then reads stale bytes) but never lands on one
    /// the shader did not write. Captured after the read, a change between
    /// the two would be claimed on the new page. For both, read `map_seq`
    /// again after the snapshot and retry if it moved.
    pub fn map_seq(&self) -> u64 {
        self.pages.map_seq()
    }

    /// Step 7 after the fact (WP-M27): the title ranges a shader reported
    /// writing, claimed from `epoch` once the list has run. Pages whose
    /// virtual slot was mapped, remapped or unmapped since `seq0` (the
    /// [`map_seq`](Engine::map_seq) captured at the record) are skipped and
    /// counted in `claim_written_remapped`: today's page there is not the
    /// page the shader wrote, and the page it wrote is no longer visible at
    /// that address. A page with no backing is skipped as in step 7 and
    /// counted in `claim_written_unbacked` (the record-time naming missed it).
    /// The rest is [`end_submission_runs`](Engine::end_submission_runs).
    pub fn claim_written(&self, gpu_writes: &[Range], seq0: u64, epoch: GpuEpoch) {
        let (runs, remapped) = self.pages.resolve_unchanged(gpu_writes, seq0);
        if remapped != 0 {
            self.claim_remapped.fetch_add(remapped, Ordering::Relaxed);
        }
        let unbacked = self.claim_runs(&runs, epoch, &[]);
        if unbacked != 0 {
            self.claim_unbacked.fetch_add(unbacked, Ordering::Relaxed);
        }
    }

    /// The counters of [`claim_written`](Engine::claim_written), for the
    /// periodic line.
    pub fn claim_written_counters(&self) -> ClaimWrittenCounters {
        ClaimWrittenCounters {
            remapped: self.claim_remapped.load(Ordering::Relaxed),
            unbacked: self.claim_unbacked.load(Ordering::Relaxed),
        }
    }

    /// [`end_submission_runs_based`](Engine::end_submission_runs_based)
    /// (`based` empty: [`end_submission_runs`](Engine::end_submission_runs)),
    /// with `pages` the backend's [`claim_pages`] of `runs` if it made them
    /// (Wave 14A: the release makes them once for its card base). With
    /// [`claims_opt_on`] off, `pages` is not looked at.
    pub fn end_submission_claim(
        &self,
        runs: &[PhysRange],
        pages: Option<&[PhysPage]>,
        epoch: GpuEpoch,
        based: &[PhysPage],
    ) {
        if claims_opt_on() {
            self.claim_runs_opt(runs, pages, epoch, based);
        } else {
            self.claim_runs_old(runs, epoch, based);
        }
    }

    /// The claim of `runs` (steps 7 and `claim_written`). Returns how many
    /// distinct pages were left out for having no backing.
    fn claim_runs(&self, runs: &[PhysRange], epoch: GpuEpoch, based: &[PhysPage]) -> u64 {
        if claims_opt_on() {
            self.claim_runs_opt(runs, None, epoch, based)
        } else {
            self.claim_runs_old(runs, epoch, based)
        }
    }

    /// The claim of 7a5dcba0d (`VICTORY_VK_MEM_CLAIMS_OPT=0`).
    fn claim_runs_old(&self, runs: &[PhysRange], epoch: GpuEpoch, based: &[PhysPage]) -> u64 {
        // Sorted, exact copies dropped: the claim is per page (runs
        // 1150-1152 hung on a locked backing lookup for each of thousands of
        // repeated runs a release).
        let ts = std::time::Instant::now();
        MEM_SPLIT[8].fetch_add(1, Ordering::Relaxed);
        let mut runs = runs.to_vec();
        runs.sort_unstable_by_key(|r| (r.page, r.offset, r.len));
        runs.dedup();
        let mut pages: Vec<PhysPage> = runs.iter().map(|r| r.page).collect();
        pages.dedup();
        // A page with no backing has nothing on the card to claim: its
        // copy-back would read the pool's zero page over the CPU's bytes.
        // One look per distinct page, in one hold of the page table's lock.
        let backed = self.pages.backed_pages(&pages);
        let unbacked = backed.iter().filter(|b| !**b).count() as u64;
        let mut keep = backed.iter();
        pages.retain(|_| *keep.next().unwrap_or(&false));
        runs.retain(|r| pages.binary_search(&r.page).is_ok());
        let ts = split_add(2, ts);
        if runs.is_empty() {
            return unbacked;
        }
        // W41-2: the units each page's claim owns (whole pages with it off).
        let units = crate::own::claim_page_units(&runs, self.claim_4k_on());
        debug_assert!(units.iter().map(|u| u.0).eq(pages.iter().copied()));
        MEM_SPLIT[9].fetch_add(pages.len() as u64, Ordering::Relaxed);
        // Main 12-03 (runs 1180/1183, Neon review): hot units are open, so
        // the title's writes to them are logged only at the next
        // `begin_submission`; a fetch before that copied the card's older
        // bytes over them. Their claimed pages' hot units go to the log now,
        // as inexact runs a copy-back keeps (`CopyBackPlan::keep`).
        if crate::own::keep_cpu() {
            let hot: Vec<PhysRange> = {
                let mut carry = locked(&self.carry);
                let (on, off): (Vec<PhysRange>, Vec<PhysRange>) = std::mem::take(&mut carry.hot)
                    .into_iter()
                    .partition(|r| claims_hot_run(&units, r));
                carry.hot = off;
                on
            };
            if !hot.is_empty() {
                self.log.record_phys(&hot, Producer::Guard);
            }
        }
        let ts = split_add(3, ts);
        // Block hashes of the pages the CPU owns now (a page already the
        // card's keeps the hashes of its first claim: since then only the
        // card, and pushes of the title's own bytes, changed it).
        if block_hash_on() {
            // The CPU-owned ones, under one hold of the ownership lock (the
            // title's fault handlers take it too).
            let mut fresh: Vec<PhysPage> = pages.clone();
            self.owners.retain_cpu_owned(&mut fresh);
            let (fresh, from_card): (Vec<PhysPage>, Vec<PhysPage>) = fresh
                .into_iter()
                .partition(|p| based.binary_search(p).is_err());
            if !from_card.is_empty() {
                // The backend's card bytes come later; no stale entry meanwhile.
                let mut m = locked(&self.block_hashes);
                for p in &from_card {
                    m.remove(p);
                }
            }
            if !fresh.is_empty() {
                MEM_SPLIT[10].fetch_add(fresh.len() as u64, Ordering::Relaxed);
                let mut made: Vec<(PhysPage, Option<Box<[u32]>>)> = Vec::with_capacity(fresh.len());
                self.with_page_bytes(&fresh, &mut |ptrs| {
                    for (p, ptr) in fresh.iter().zip(ptrs) {
                        let h = ptr.map(|ptr| {
                            // SAFETY: `with_page_bytes` hands `PAGE` readable
                            // bytes of the page for this call.
                            let bytes = unsafe {
                                std::slice::from_raw_parts(ptr.as_ptr(), crate::PAGE as usize)
                            };
                            page_block_hashes(bytes)
                        });
                        made.push((*p, h));
                    }
                });
                let mut m = locked(&self.block_hashes);
                for (p, h) in made {
                    match h {
                        Some(h) => {
                            m.insert(p, h);
                        }
                        None => {
                            m.remove(&p);
                        }
                    }
                }
            }
        }
        // A claim supersedes the runs pushed onto its pages: the copy-back
        // waits for this epoch, after this submission's pushes ran. Under
        // the same lock as the claim, so a reader sees the old owner with
        // its runs or the new owner without them.
        let ts = split_add(4, ts);
        let mut pushed = locked(&self.pushed);
        let ts = split_add(5, ts);
        pushed.retain(|r| pages.binary_search(&r.page).is_err());
        let protector = self.protector.get();
        // Claim and protect together (module doc): a fault on another thread
        // sees either the old state with its protection or the new one.
        let _p = protector.map(|_| self.lock_protect_pages(&pages));
        let ts = split_add(6, ts);
        self.owners.note_gpu_write_units(&units, epoch);
        if let Some(protector) = protector {
            protector.protect_as(Vp::Claim, &self.guards.claimed_units(&units));
        }
        drop(_p);
        drop(pushed);
        split_add(7, ts);
        unbacked
    }

    /// [`claim_runs_old`](Engine::claim_runs_old) by page, with the steady
    /// re-claim (Wave 14A, [`claims_opt_on`]): the same end state and the
    /// same lock order (`pushed`, the protect shards, then the tables).
    /// `sorted`: [`claim_pages`] of `runs` if the caller has them.
    ///
    /// A page the guard table has no-access and the ownership table has
    /// exactly `Gpu` is renewed in place first ([`OwnershipTable::renew_gpu_claims`]):
    /// the full claim would change only its epoch there (`claimed` passes a
    /// no-access page over; a `Gpu` page has no pushed runs, no hot units and
    /// its backing). Without the protect lock: a fault on it either took it
    /// Fetching first (then it is not `Gpu` and goes the full way, which
    /// waits for the fault's protect lock) or comes after and fetches after
    /// the new epoch, the two orders the full claim allows. Every other page
    /// takes the full claim of 7a5dcba0d.
    fn claim_runs_opt(
        &self,
        runs: &[PhysRange],
        sorted: Option<&[PhysPage]>,
        epoch: GpuEpoch,
        based: &[PhysPage],
    ) -> u64 {
        let ts = std::time::Instant::now();
        MEM_SPLIT[8].fetch_add(1, Ordering::Relaxed);
        claims_opt_count(0, 1);
        let made;
        let all: &[PhysPage] = match sorted {
            Some(p) => {
                debug_assert_eq!(
                    p,
                    claim_pages(runs).as_slice(),
                    "pages are claim_pages(runs)"
                );
                p
            }
            None => {
                made = claim_pages(runs);
                &made
            }
        };
        if all.is_empty() {
            split_add(2, ts);
            return 0;
        }
        let protector = self.protector.get();
        // W41-2: the units each page's claim owns (whole pages with it off),
        // in the order of `all`.
        let on_4k = self.claim_4k_on();
        let units: Vec<(PhysPage, u16)> = if on_4k {
            crate::own::claim_page_units(runs, true)
        } else {
            all.iter().map(|&p| (p, crate::own::ALL_UNITS)).collect()
        };
        debug_assert!(units.iter().map(|u| u.0).eq(all.iter().copied()));
        let ts = split_add(2, ts);
        // The steady re-claim (guard look, then ownership look; never the
        // other way round, see `renew_gpu_claims`). Without a protector no
        // page is ever no-access.
        let mut rest: Vec<PhysPage> = match protector {
            Some(_) => {
                let steady = if on_4k {
                    self.guards.claimed_steady_many(&units)
                } else {
                    self.guards.no_access_many(all)
                };
                if steady.contains(&true) {
                    let masks: Vec<u16> = units.iter().map(|u| u.1).collect();
                    self.owners
                        .renew_gpu_claims_units(all, &masks, &steady, epoch)
                } else {
                    all.to_vec()
                }
            }
            None => all.to_vec(),
        };
        let renewed = all.len() - rest.len();
        claims_opt_count(1, renewed as u64);
        claims_opt_count(2, rest.len() as u64);
        if rest.is_empty() {
            claims_opt_count(3, 1);
        }
        let ts = split_add(7, ts);
        // A page with no backing has nothing on the card to claim (as in the
        // full claim). One look per page that is not renewed.
        let mut unbacked_pages: Vec<PhysPage> = Vec::new();
        if !rest.is_empty() {
            let backed = self.pages.backed_pages(&rest);
            let mut keep = backed.iter();
            rest.retain(|p| {
                let b = *keep.next().unwrap_or(&false);
                if !b {
                    unbacked_pages.push(*p);
                }
                b
            });
        }
        let unbacked = unbacked_pages.len() as u64;
        let ts = split_add(2, ts);
        if rest.is_empty() && renewed == 0 {
            return unbacked;
        }
        // Every page claimed now, renewed or not (sorted).
        let claimed_made;
        let claimed: &[PhysPage] = if unbacked_pages.is_empty() {
            all
        } else {
            claimed_made = all
                .iter()
                .copied()
                .filter(|p| unbacked_pages.binary_search(p).is_err())
                .collect::<Vec<_>>();
            &claimed_made
        };
        MEM_SPLIT[9].fetch_add(claimed.len() as u64, Ordering::Relaxed);
        // The claimed pages' hot units go to the log now (as in the full
        // claim, main 12-03, runs 1180/1183).
        if crate::own::keep_cpu() {
            let hot: Vec<PhysRange> = {
                let mut carry = locked(&self.carry);
                if carry.hot.is_empty() {
                    Vec::new()
                } else if p99::claim_merge_on() {
                    p99::take_claimed(&mut carry.hot, &units, &unbacked_pages)
                } else {
                    let (on, off): (Vec<PhysRange>, Vec<PhysRange>) =
                        std::mem::take(&mut carry.hot).into_iter().partition(|r| {
                            claims_hot_run(&units, r)
                                && unbacked_pages.binary_search(&r.page).is_err()
                        });
                    carry.hot = off;
                    on
                }
            };
            if !hot.is_empty() {
                self.log.record_phys(&hot, Producer::Guard);
            }
        }
        let ts = split_add(3, ts);
        // Block hashes of the pages the CPU owns now: only pages that were
        // not renewed can be CPU-owned.
        if block_hash_on() && !rest.is_empty() {
            let mut fresh: Vec<PhysPage> = rest.clone();
            self.owners.retain_cpu_owned(&mut fresh);
            let (fresh, from_card): (Vec<PhysPage>, Vec<PhysPage>) = fresh
                .into_iter()
                .partition(|p| based.binary_search(p).is_err());
            if !from_card.is_empty() {
                let mut m = locked(&self.block_hashes);
                for p in &from_card {
                    m.remove(p);
                }
            }
            if !fresh.is_empty() {
                MEM_SPLIT[10].fetch_add(fresh.len() as u64, Ordering::Relaxed);
                let mut made: Vec<(PhysPage, Option<Box<[u32]>>)> = Vec::with_capacity(fresh.len());
                self.with_page_bytes(&fresh, &mut |ptrs| {
                    for (p, ptr) in fresh.iter().zip(ptrs) {
                        let h = ptr.map(|ptr| {
                            // SAFETY: `with_page_bytes` hands `PAGE` readable
                            // bytes of the page for this call.
                            let bytes = unsafe {
                                std::slice::from_raw_parts(ptr.as_ptr(), crate::PAGE as usize)
                            };
                            page_block_hashes(bytes)
                        });
                        made.push((*p, h));
                    }
                });
                let mut m = locked(&self.block_hashes);
                for (p, h) in made {
                    match h {
                        Some(h) => {
                            m.insert(p, h);
                        }
                        None => {
                            m.remove(&p);
                        }
                    }
                }
            }
        }
        let ts = split_add(4, ts);
        // A claim supersedes the runs pushed onto its pages, under the same
        // lock as the claim (see the full claim).
        let mut pushed = locked(&self.pushed);
        let ts = split_add(5, ts);
        if !pushed.is_empty() {
            pushed.retain(|r| claimed.binary_search(&r.page).is_err());
        }
        let ts = if rest.is_empty() {
            ts
        } else {
            // The claims of `rest` (pages of `all`; a page not found there,
            // which cannot happen, is claimed whole).
            let rest_units: Vec<(PhysPage, u16)> = rest
                .iter()
                .map(|p| {
                    let m = units
                        .binary_search_by_key(p, |u| u.0)
                        .map_or(crate::own::ALL_UNITS, |i| units[i].1);
                    (*p, m)
                })
                .collect();
            // Claim and protect together (module doc).
            let _p = protector.map(|_| self.lock_protect_pages(&rest));
            let ts = split_add(6, ts);
            if on_4k {
                self.owners.note_gpu_write_units(&rest_units, epoch);
            } else {
                self.owners.note_gpu_write_pages(&rest, epoch);
            }
            if let Some(protector) = protector {
                protector.protect_as(Vp::Claim, &self.guards.claimed_units(&rest_units));
            }
            drop(_p);
            ts
        };
        drop(pushed);
        split_add(7, ts);
        unbacked
    }

    /// `owners.acquire_for_cpu`, plus the runs pushed onto the fetched pages
    /// since their claim (see `pushed`), in `push_first`.
    fn acquire(&self, runs: &[PhysRange], overwrite: bool) -> CopyBackPlan {
        let pushed = locked(&self.pushed);
        let mut plan = self.owners.acquire_for_cpu(runs, overwrite, &self.log);
        let before = plan.push_first.len();
        plan.push_first.extend(
            pushed
                .iter()
                .filter(|r| plan.fetch.contains(&r.page))
                .map(|r| (*r, true)),
        );
        if plan.push_first.len() > before {
            plan.push_first
                .sort_unstable_by_key(|(r, exact)| (r.page, !*exact, r.offset, r.len));
            plan.push_first.dedup();
        }
        plan
    }

    /// The class B parts of `ranges` as physical runs, resolved now
    /// (unmapped pieces and other classes are left out).
    fn class_b_runs(&self, ranges: &[Range]) -> Vec<PhysRange> {
        let mut runs = Vec::new();
        for r in ranges {
            self.pages.for_each_run(*r, |_, run| runs.extend(run));
        }
        runs
    }

    // ---- CPU touches (WP-M6) ------------------------------------------------

    /// Registers xmem's protector. Once; guards are off until then.
    pub fn set_protector(&self, p: Box<dyn Protector>) {
        let _ = self.protector.set(p);
    }

    /// Registers the backend's copy-back (S9). Once.
    pub fn set_copy_back(&self, c: Box<dyn CopyBackExec>) {
        let _ = self.copy_back.set(c);
    }

    /// Registers xmem's page bytes (WP-M7b). Once.
    pub fn set_page_bytes(&self, b: Box<dyn PageBytes>) {
        let _ = self.page_bytes.set(b);
    }

    /// Registers Hybrid B3's predicate for pages whose host RAM is currently
    /// `MEM_DECOMMIT`ed while resident in GPU sparse VRAM.
    pub fn set_host_decommitted_hook(&self, f: Box<dyn Fn(PhysPage) -> bool + Send + Sync>) {
        let _ = self.host_decommitted.set(f);
    }

    /// Whether `page` currently has its host RAM `MEM_DECOMMIT`ed.
    #[inline]
    pub fn is_host_decommitted(&self, page: PhysPage) -> bool {
        self.host_decommitted.get().is_some_and(|f| f(page))
    }

    /// Directly copies `page` back from GPU sparse VRAM into its host view
    /// (used when re-hydrating a `host_decommitted` Hybrid B3 geometry page).
    pub fn copy_back_page(&self, page: PhysPage, after: GpuEpoch) -> bool {
        let Some(exec) = self.copy_back.get() else {
            return false;
        };
        let plan = CopyBackPlan {
            fetch: vec![page],
            after,
            ..CopyBackPlan::default()
        };
        exec.copy_back(&plan)
    }

    /// Runs `f` with the host bytes of `pages` (see [`PageBytes`]). Without
    /// a registered source (tests, before xmem attaches) every page is
    /// `None`.
    /// The block hashes `page` was claimed with ([`block_hash_on`]), if any:
    /// a copy-back writes only the blocks whose card bytes differ.
    pub fn block_hashes(&self, page: PhysPage) -> Option<Box<[u32]>> {
        locked(&self.block_hashes).get(&page).cloned()
    }

    pub fn with_page_bytes(
        &self,
        pages: &[PhysPage],
        f: &mut dyn FnMut(&[Option<std::ptr::NonNull<u8>>]),
    ) {
        match self.page_bytes.get() {
            Some(b) => b.with(pages, f),
            None => f(&vec![None; pages.len()]),
        }
    }

    /// A few bytes at title address `at` into `out`: the submitter's reader
    /// for value waits (4 or 8 bytes, under its lock, polled every 1 ms for
    /// held waits). Class B goes through the page bytes (never the title's
    /// views, which may be no-access); class A and C are read where the
    /// title keeps them (mapped while their home is in the table). False
    /// when `at` has no home, the bytes leave their home or (class B) their
    /// page, the page isn't mapped or its section is gone. One snapshot
    /// lookup, no allocation, never a fault. Call it with no engine lock
    /// held (see [`PageBytes`]).
    pub fn read_bytes(&self, at: u64, out: &mut [u8]) -> bool {
        match self.locate(at, out.len()) {
            Spot::Gone => false,
            Spot::ClassB(page, offset) => match self.page_bytes.get() {
                Some(b) => b.read(page, offset, out),
                None => false,
            },
            Spot::InPlace => {
                // SAFETY: a class A or C home is the title's own mapped
                // memory (host import, or ReBAR at the title's address)
                // while it is in the range table; `out` doesn't overlap it.
                unsafe {
                    std::ptr::copy_nonoverlapping(at as *const u8, out.as_mut_ptr(), out.len())
                };
                true
            }
        }
    }

    /// [`read_bytes`](Engine::read_bytes) for a value wait that has to see
    /// the card's bytes (a title wait on a value a shader writes): when `at`
    /// is class B on a card-owned page, the page is fetched first, by the
    /// path of a touch of a no-access page (acquire; the registered
    /// copy-back; finish the acquire and write-guard the page under the
    /// protect lock; or wait for the thread that is fetching it), then read.
    /// False where `read_bytes` is, and when there is no copy-back
    /// registered or it fails (a failed one leaves the page as the touch
    /// path does). **It blocks and may run a copy-back**: call it off the
    /// submitter's lock, with no engine lock held. `read_bytes` is the
    /// non-blocking one.
    pub fn read_for_wait(&self, at: u64, out: &mut [u8]) -> bool {
        match self.locate(at, out.len()) {
            Spot::ClassB(page, offset) => {
                let Some(b) = self.page_bytes.get() else {
                    return false;
                };
                // W41-2: only when the card owns a unit the value lies in.
                let want = crate::guard::unit_mask(offset as u32, out.len() as u32);
                if self.owners.card_units(page) & want != 0 {
                    if self.copy_back.get().is_none() {
                        return false;
                    }
                    let protector = self.protector.get().map(|p| &**p);
                    if !matches!(
                        self.fetch(page, Some(offset as u32), protector),
                        Touch::Fetch(_) | Touch::Wait(_)
                    ) {
                        return false;
                    }
                }
                b.read(page, offset, out)
            }
            _ => self.read_bytes(at, out),
        }
    }

    /// Where `len` bytes at title address `at` live.
    fn locate(&self, at: u64, len: usize) -> Spot {
        let Some(end) = at.checked_add(len as u64) else {
            return Spot::Gone;
        };
        let class = self.with_ranges(|t| {
            t.lookup(at)
                .filter(|(r, _)| end <= r.end)
                .map(|(_, h)| h.class)
        });
        match class {
            None => Spot::Gone,
            Some(crate::Class::Section) => {
                let offset = at % PAGE;
                if offset + len as u64 > PAGE {
                    return Spot::Gone;
                }
                match self.pages.phys_at(at) {
                    Some(page) => Spot::ClassB(page, offset as usize),
                    None => Spot::Gone,
                }
            }
            Some(_) => Spot::InPlace,
        }
    }

    /// The class of the home title address `at` lies in, or `None` (no
    /// home). Only a `Section` (class B: pool pages shown through views) is
    /// read through the page table and [`PageBytes`]; class A and C memory is
    /// read at its own address. Not the page table's window: since WP-M15
    /// that covers class A and C as well (run 1123: class A textures at ~7 GB
    /// were taken for class B and never uploaded).
    ///
    /// Asked at every buffer view the title makes (tens of thousands a
    /// frame, near one another), so each thread remembers the homes it found
    /// last while the table stands.
    pub fn home_class(&self, at: u64) -> Option<crate::Class> {
        // Read first: a home found in a newer table is asked for again.
        let generation = self.generation.load(Ordering::Acquire);
        HOMES.with(|homes| {
            let place = &homes[(at >> 21) as usize % FOUND_HOMES];
            let (engine, then, start, end, class) = place.get();
            if engine == self.id && then == generation && (start..end).contains(&at) {
                return Some(class);
            }
            let (range, home) = self.with_ranges(|t| t.lookup(at))?;
            place.set((self.id, generation, range.start, range.end, home.class));
            Some(home.class)
        })
    }

    /// `page` can't be served any more: opens it for good, in the guard
    /// table and at every view (the handler's answer to `Touch::Failed`,
    /// where the thread is resumed on stale bytes and would fault again at
    /// once). The table forgets the page, so a later claim starts it afresh.
    /// Under the protect lock, like every other change.
    pub fn give_up(&self, page: PhysPage) {
        let Some(protector) = self.protector.get() else {
            return;
        };
        let _p = self.lock_protect_page(page);
        protector.protect_as(Vp::GiveBack, &self.guards.forget(&[page]));
    }

    /// A CPU touch of `page` at `offset` faulted (xmem's handler, title
    /// thread). Write to a guarded unit: logs the unit as `Producer::Guard`,
    /// opens it, returns `Opened`. Touch of a card-owned page: acquires it,
    /// runs the copy-back, finishes the acquire, write-guards the page and
    /// returns `Fetch` with the plan it ran (or `Wait`, after waiting for
    /// another thread's fetch). Either way the protections are already set
    /// when this returns: the handler only resumes the thread (or passes
    /// Wave 14: `[write_ns, fetch_ns, write_cnt, fetch_cnt]` spent inside
    /// `on_touch` since the last swap.
    pub fn take_fault_split() -> [u64; 4] {
        std::array::from_fn(|i| ON_TOUCH_SPLIT[i].swap(0, Ordering::Relaxed))
    }

    /// the fault on for `NotOurs`).
    pub fn on_touch(&self, page: PhysPage, offset: u32, write: bool) -> Touch {
        let Some(protector) = self.protector.get() else {
            return Touch::NotOurs;
        };
        let mut _t = OnTouchTimer {
            start: std::time::Instant::now(),
            is_fetch: false,
        };
        let p = self.lock_protect_page(page);
        // The marks a texture-source guard queues (WP-M20b): no allocation
        // unless the page is one.
        let mut marks = Vec::new();
        match self.guards.on_touch_marks(page, offset, write, &mut marks) {
            Hit::NotOurs => Touch::NotOurs,
            Hit::Opened(op) => {
                // Logged before the store is retried: all opened units (1 or a
                // contiguous run from `VICTORY_VK_RUN_OPEN`) are pushed at the
                // next submission with whatever the thread writes now.
                let first = op.units.trailing_zeros();
                let count = op.units.count_ones().max(1);
                let run = PhysRange {
                    page,
                    offset: first * UNIT,
                    len: count * UNIT,
                };
                self.log.record_phys(&[run], Producer::Guard);
                let t_vp = std::time::Instant::now();
                protector.protect_as(Vp::Fault, &[op]);
                // Wave 23B's counters (`crate::w23b`): the fault's time and
                // its protection's, by the side in force.
                let end = std::time::Instant::now();
                let k = &crate::w23b::FAULTS[crate::w23b::side(crate::w23b::on())];
                crate::w23b::add(k, crate::w23b::F_VP_NS, (end - t_vp).as_nanos() as u64);
                crate::w23b::add(k, crate::w23b::F_NS, (end - _t.start).as_nanos() as u64);
                Touch::Opened(op)
            }
            Hit::Watched { op, push } => {
                // A page the table forgot as it opened it (a lazy remap's
                // leftover, `guard.rs`): the protector opens every view of
                // it, not only the faulting one (`fault_forgot_page`).
                let forgot = op.units == u16::MAX && self.guards.tracked(page).is_none();
                FAULT_FORGOT.with(|c| c.set(forgot));
                if push {
                    // Wave H1a: log every contiguous run of opened units (1
                    // unit normally, or all armed texture-guarded units under
                    // `VICTORY_VK_TEX_CARD_WHOLE_PAGE`) so no write to an
                    // opened unit is ever missed by the card release pass.
                    let mut runs = [PhysRange {
                        page,
                        offset: 0,
                        len: 0,
                    }; 8];
                    let mut n = 0usize;
                    let mut mask = op.units;
                    while mask != 0 {
                        let first = mask.trailing_zeros();
                        let shifted = mask >> first;
                        let len_u = (!shifted).trailing_zeros().min(16 - first);
                        runs[n] = PhysRange {
                            page,
                            offset: first * UNIT,
                            len: len_u * UNIT,
                        };
                        n += 1;
                        if first + len_u >= 16 {
                            break;
                        }
                        mask &= !(((1u16 << len_u) - 1) << first);
                    }
                    self.log.record_phys(&runs[..n], Producer::Guard);
                }
                protector.protect_as(Vp::Fault, &[op]);
                FAULT_FORGOT.with(|c| c.set(false));
                if !marks.is_empty() {
                    // Still under `protect`, before the store retries: a
                    // re-arm (which takes `protect`) comes after the mark.
                    // `carry` is a leaf here (nothing that holds it takes
                    // `protect` or the guard table).
                    locked(&self.carry).marked.extend(marks);
                }
                Touch::Watched(op)
            }
            Hit::NoAccess => {
                _t.is_fetch = true;
                // Never hold the protect lock across a copy-back or a wait:
                // the submitting thread may need it meanwhile.
                drop(p);
                self.fetch(page, Some(offset), Some(protector.as_ref()))
            }
        }
    }

    /// The no-access path of `on_touch`: acquire, copy back (or wait for the
    /// thread that does), then write-guard the page(s).
    fn fetch(&self, page: PhysPage, at: Option<u32>, protector: Option<&dyn Protector>) -> Touch {
        let pages = self.owners.adjacent_gpu_owned(page, fetch_batch_max());
        let ranges: Vec<PhysRange> = pages
            .iter()
            .map(|&p| PhysRange {
                page: p,
                offset: 0,
                len: PAGE as u32,
            })
            .collect();
        let mut plan = self.acquire(&ranges, false);
        // W40-2: the access that asked (the copy-back check reads it).
        plan.fault = at.map(|o| (page, o));
        // Always finish any pages WE transitioned to Fetching before waiting
        // on pages another thread is fetching (prevents any wait/fetch race).
        if !plan.fetch.is_empty() {
            {
                let mut hf = locked(&self.hot_fetch);
                for &p in &plan.fetch {
                    let e = hf.entry(p).or_insert(0);
                    *e = e.saturating_add(1);
                }
            }
            let ok = self.copy_back.get().is_some_and(|c| c.copy_back(&plan));
            let _p = self.lock_protect_pages(&plan.fetch);
            self.owners.finish_cpu_acquire(&plan.fetch);
            let ready: Vec<PhysPage> = plan
                .fetch
                .iter()
                .copied()
                .filter(|p| !crate::copy::card_owned(self.owners.owner(*p)))
                .collect();
            if let Some(protector) = protector {
                protector.protect_as(Vp::Fetch, &self.guards.finish_fetch(&ready));
            }
            if !ok {
                return Touch::Failed;
            }
        }
        if !plan.wait.is_empty() {
            let landed = self.owners.wait_fetched(&plan.wait, FETCH_WAIT);
            if !landed {
                return Touch::Failed;
            }
            if plan.fetch.is_empty() {
                return Touch::Wait(plan.wait);
            }
        }
        if plan.fetch.is_empty() {
            let _p = self.lock_protect_page(page);
            let ready: Vec<PhysPage> = std::iter::once(page)
                .filter(|p| !crate::copy::card_owned(self.owners.owner(*p)))
                .collect();
            if let Some(protector) = protector {
                protector.protect_as(Vp::Fetch, &self.guards.finish_fetch(&ready));
            }
        }
        Touch::Fetch(plan)
    }

    /// Wave 18B: count of pages proactively streamed back by `prefetch_ready`
    /// since the last swap.
    pub fn take_prefetched_pages() -> u64 {
        PREFETCH_PAGES.swap(0, Ordering::Relaxed)
    }

    /// Wave 18B: returns hot frequently-fetched pages currently owned by the
    /// GPU whose claim epoch has ALREADY completed (`done >= e`).
    pub fn ready_hot_pages(&self, done: GpuEpoch) -> Vec<PhysPage> {
        let candidates: Vec<PhysPage> = {
            let hf = locked(&self.hot_fetch);
            if hf.is_empty() {
                return Vec::new();
            }
            hf.iter()
                .filter(|&(_, &cnt)| cnt >= 2)
                .map(|(&p, _)| p)
                .collect()
        };
        let mut ready = Vec::new();
        for p in candidates {
            match self.owners.owner(p) {
                crate::own::Owner::Gpu(e) | crate::own::Owner::Mixed(e)
                    if done.0[0] >= e.0[0] && done.0[1] >= e.0[1] && done.0[2] >= e.0[2] =>
                {
                    ready.push(p);
                }
                _ => {}
            }
        }
        ready
    }

    /// Wave 18B: proactively copies back `pages` (already finished on the GPU)
    /// in one batched Transfer DMA and transitions them back to `CpuOwned`
    /// (`WriteGuard`) before any title thread faults on them.
    pub fn prefetch_ready(&self, pages: &[PhysPage]) -> usize {
        if pages.is_empty() {
            return 0;
        }
        let Some(protector) = self.protector.get() else {
            return 0;
        };
        let ranges: Vec<PhysRange> = pages
            .iter()
            .map(|&p| PhysRange {
                page: p,
                offset: 0,
                len: PAGE as u32,
            })
            .collect();
        let plan = self.acquire(&ranges, false);
        if plan.fetch.is_empty() {
            return 0;
        }
        let n = plan.fetch.len();
        let ok = self.copy_back.get().is_some_and(|c| c.copy_back(&plan));
        let _p = self.lock_protect_pages(&plan.fetch);
        self.owners.finish_cpu_acquire(&plan.fetch);
        let ready: Vec<PhysPage> = plan
            .fetch
            .iter()
            .copied()
            .filter(|p| !crate::copy::card_owned(self.owners.owner(*p)))
            .collect();
        protector.protect_as(Vp::Fetch, &self.guards.finish_fetch(&ready));
        if ok {
            PREFETCH_PAGES.fetch_add(n as u64, Ordering::Relaxed);
            n
        } else {
            0
        }
    }

    // ---- CPU readers --------------------------------------------------------

    /// A CPU reader needs title `range` current (see
    /// `OwnershipTable::acquire_for_cpu`; class A and C parts need nothing
    /// here).
    pub fn acquire_for_cpu(&self, range: Range, overwrite: bool) -> CopyBackPlan {
        let runs = self.class_b_runs(&[range]);
        self.acquire(&runs, overwrite)
    }

    // ---- CPU watches (WP-M19) -------------------------------------------------

    /// Watches the title's own writes to `range` (rounded out to 4 KiB
    /// units; a title range the kernel's write watch can't cover: class B,
    /// section views). Its physical pages are write-guarded through the
    /// protector, never backed and never pushed; a write faults into
    /// [`on_touch`](Engine::on_touch), which records the unit for
    /// [`take_cpu_writes`](Engine::take_cpu_writes). The watch follows the
    /// title address when the title remaps pages ([`map`](Engine::map),
    /// [`unmap`](Engine::unmap)). Without a registered protector, or for an
    /// empty range, the handle is inert.
    ///
    /// **Locks.** Title threads, no backend lock. Takes only the engine's
    /// `protect` lock and the guard table's, in the usual order (xmem
    /// `PHYSICAL` → `protect` → table → xmem's views, inside the protector).
    pub fn watch_cpu(&self, range: Range) -> CpuWatch {
        let Some(protector) = self.protector.get() else {
            return CpuWatch(0);
        };
        if range.is_empty() {
            return CpuWatch(0);
        }
        let _p = self.lock_protect_all();
        let (id, ops) = self.guards.watch_add(range, &self.pages);
        protector.protect_as(Vp::Watch, &ops);
        CpuWatch(id)
    }

    /// Ends a watch: its pages are opened and its state dropped (a page the
    /// card backed or claimed stays guarded as the card path has it). A
    /// dead or inert handle is ignored. Locks as [`watch_cpu`](Engine::watch_cpu).
    pub fn unwatch_cpu(&self, w: CpuWatch) {
        let Some(protector) = self.protector.get() else {
            return;
        };
        if w.0 == 0 {
            return;
        }
        let _p = self.lock_protect_all();
        protector.protect_as(Vp::Watch, &self.guards.watch_remove(w.0));
    }

    /// Appends to `out` the title ranges written since the last take, in
    /// address order (adjacent 4 KiB units merged, clipped to the watched
    /// range), and re-arms them. The caller reads the bytes **after** this
    /// returns: a store before the re-arm is in what it reads, one after
    /// faults and is in the next take.
    ///
    /// **Hot units.** A unit written in two consecutive takes stays open
    /// (no re-guard, no fault on the next write); every take hashes every
    /// open unit and reports it only if the bytes changed; one unchanged for
    /// 8 takes is re-guarded (and looked at once more, so a store that beats
    /// the protection is still reported). See `guard/watch.rs`.
    ///
    /// **Locks.** Title threads, no backend lock: the engine's `protect`
    /// lock and the guard table's, per chunk of 128 units, never across the
    /// hashing (the page bytes are read with no engine lock held).
    pub fn take_cpu_writes(&self, w: CpuWatch, out: &mut Vec<Range>) {
        let Some(protector) = self.protector.get() else {
            return;
        };
        if w.0 == 0 {
            return;
        }
        // Lock-free empty fast-path: when no unit of this CPU watch is dirty
        // or hot (99.9%+ of descriptor syncs once `own_writes` and the ring
        // handle writes), skip acquiring `GuardTable`'s mutex completely.
        if crate::guard::cpu_watch_fast_empty_on() && !self.guards.cpu_watch_maybe_active(w.0) {
            self.guards.note_cpu_watch_fast_empty(w.0);
            return;
        }
        let t0 = std::time::Instant::now();
        // 1: hash the open units, with no lock held.
        let Some(hot) = self.guards.watch_hot(w.0) else {
            return;
        };
        let hashes = self.hash_units_par(&hot.units);
        let hashed = hashes.iter().filter(|h| h.1.is_some()).count() as u64;
        let t1 = std::time::Instant::now();
        // 2: decide and re-arm, a chunk at a time. One raise from here to the
        // end of the look below (nothing but locks and protects, no byte is
        // read), not two a chunk.
        let up = crate::ceiling::raise_for_mem();
        let Some(mut take) = self.guards.watch_take_begin(w.0, hot.epoch, hashes, hashed) else {
            return;
        };
        let t2 = std::time::Instant::now();
        let mut ops_n = 0u64;
        let (mut lock_ns, mut vp_ns, mut fallbacks) = (0u64, 0u64, 0u64);
        let some = watch_rearm_some();
        loop {
            let more = 'chunk: {
                // vk-sync-page-fast: only the protect shards of the chunk's
                // pages (a chunk's 128 units are a few 64 KiB pages), not
                // all 64: the title's fault handlers hold single shards, and
                // every take waited for all of them (`rearm` in run 1905:
                // ~200 µs a take for ~16 protect calls).
                if some {
                    let Some(pages) = self.guards.watch_take_chunk_pages(&take) else {
                        return;
                    };
                    let t_lock = std::time::Instant::now();
                    if let Some((_held, mask)) = self.lock_protect_some(&pages) {
                        lock_ns += t_lock.elapsed().as_nanos() as u64;
                        let held = |p: PhysPage| (mask >> Self::protect_shard(p)) & 1 != 0;
                        match self.guards.watch_take_chunk_held(&mut take, &held) {
                            None => return,
                            Some(Some((ops, more))) => {
                                ops_n += ops.len() as u64;
                                let t_vp = std::time::Instant::now();
                                protector.protect_as(Vp::Watch, &ops);
                                vp_ns += t_vp.elapsed().as_nanos() as u64;
                                break 'chunk more;
                            }
                            // A unit's page moved since: all the shards.
                            Some(None) => fallbacks += 1,
                        }
                    }
                }
                let t_lock = std::time::Instant::now();
                let _p = self.lock_protect_all();
                lock_ns += t_lock.elapsed().as_nanos() as u64;
                let Some((ops, more)) = self.guards.watch_take_chunk(&mut take) else {
                    return;
                };
                ops_n += ops.len() as u64;
                let t_vp = std::time::Instant::now();
                protector.protect_as(Vp::Watch, &ops);
                vp_ns += t_vp.elapsed().as_nanos() as u64;
                more
            };
            if !more {
                break;
            }
        }
        let t3 = std::time::Instant::now();
        // 3: look again at what was kept open or re-guarded, after the
        // re-arms, then report.
        let Some(late_units) = self.guards.watch_resolve(&mut take) else {
            return;
        };
        drop(up);
        let late = self.hash_units_par(&late_units);
        self.guards.watch_take_finish(take, &late, out);
        let t4 = std::time::Instant::now();
        for (i, ns) in [t1 - t0, t2 - t1, t3 - t2, t4 - t3].into_iter().enumerate() {
            CPU_TAKE_SPLIT[i].fetch_add(ns.as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        CPU_TAKE_SPLIT[4].fetch_add(ops_n, std::sync::atomic::Ordering::Relaxed);
        CPU_TAKE_SPLIT[5].fetch_add(hot.units.len() as u64, std::sync::atomic::Ordering::Relaxed);
        for (i, v) in [(6, lock_ns), (7, vp_ns), (8, fallbacks)] {
            CPU_TAKE_SPLIT[i].fetch_add(v, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// vk-sync-page-fast: [`Self::take_cpu_writes`]'s parts since the last
    /// call, `[hash ns, begin ns, re-arm ns (protect lock + calls), resolve
    /// and finish ns, protect ops, hot units hashed, re-arm's protect-lock
    /// wait ns, its protect calls' ns, chunks that fell back to all shards]`.
    pub fn take_cpu_split() -> [u64; 9] {
        std::array::from_fn(|i| CPU_TAKE_SPLIT[i].swap(0, std::sync::atomic::Ordering::Relaxed))
    }

    /// The exact counters of the CPU watches.
    pub fn cpu_watch_counters(&self) -> crate::guard::CpuWatchCounters {
        self.guards.cpu_watch_counters()
    }

    // ---- texture-source guards (WP-M20b) --------------------------------------

    /// The textures the write log reports dirty now (`begin_submission`'s
    /// drain alone, for the loom models).
    #[cfg(all(test, loom))]
    pub(crate) fn drain_dirty_textures(&self) -> Vec<(TextureId, Range)> {
        self.with_ranges(|t| self.log.drain(t, &self.pages, &self.textures))
            .dirty_textures
    }

    /// The marks queued so far, taken (the carry's part of `begin_submission`,
    /// for the loom models, which would only be widened by the rest).
    #[cfg(all(test, loom))]
    pub(crate) fn take_marked(&self) -> Vec<(TextureId, Range)> {
        std::mem::take(&mut locked(&self.carry).marked)
    }

    /// Guards the title-written source of texture `id` (WP-M20b): `ranges`
    /// are its title ranges (a texture's subresources; empty ones are
    /// skipped). Only class B memory (section views of physical pages) is
    /// guarded. The rest is refused (counted by class,
    /// [`class_c_counters`](Engine::class_c_counters)): the kernel's write
    /// watch covers write-watched class A (M20a's harvest), but **not class
    /// C** (a BAR arena: `VirtualProtect` is refused there and a CPU read is
    /// 3-11 MB/s, `vk/mem-M20c-class-c-design.md`), so a class C source
    /// never learns of the title's writes. With the class C refresh on
    /// ([`set_class_c_refresh`](Engine::set_class_c_refresh), T3.2) such a
    /// texture is registered instead and re-uploaded, on the card, whenever
    /// a submission names it. Returns whether it is guarded; a texture
    /// guarded again has its first guard replaced.
    ///
    /// The ranges' physical pages are write-guarded through the protector,
    /// never backed and never pushed, and the guard follows
    /// [`map`](Engine::map)/[`unmap`](Engine::unmap) of the addresses. The
    /// first store to a guarded 64 KiB page faults into
    /// [`on_touch`](Engine::on_touch), which marks the texture over the
    /// units it opens (the same queue as
    /// [`mark_textures`](Engine::mark_textures): the next `begin_submission`
    /// reports it in `dirty_textures`). The consumer calls
    /// [`rearm_texture_source`](Engine::rearm_texture_source) **before** it
    /// reads the texture's bytes, and
    /// [`unguard_texture_source`](Engine::unguard_texture_source) when the
    /// texture is released. Cost until the title writes: nothing. The
    /// design, the locks and the no-lost-write argument: `guard/watch.rs`.
    ///
    /// **Locks.** Title threads and the submitting thread (the release hook,
    /// under the backend's `st`), no other backend lock: the engine's
    /// `protect` shards of the pages it changes (all of them if it would
    /// take more than half), then the guard table's.
    pub fn guard_texture_source(&self, id: TextureId, ranges: &[Range]) -> bool {
        let Some(first) = ranges.iter().find(|r| !r.is_empty()) else {
            return false;
        };
        // Class B only (as `levels_present`): the home of its first byte.
        let class = self.with_ranges(|t| t.class_of(first.start));
        if self.gpu_read.class_c.is_on() {
            if class == Some(Class::CardArena) {
                // T3.2: refreshed when named instead (`engine/gpu_read.rs`).
                let live = || ranges.iter().filter(|r| !r.is_empty());
                let start = live().map(|r| r.start).min().unwrap_or(first.start);
                let end = live().map(|r| r.end).max().unwrap_or(first.end);
                self.gpu_read.class_c.register(id, Range { start, end });
            } else {
                self.gpu_read.class_c.forget(id);
            }
        }
        let Some(protector) = self.protector.get() else {
            return false;
        };
        if class != Some(Class::Section) {
            self.guards.tex_refused();
            self.gpu_read.class_c.refused(class);
            return false;
        }
        // One raise for the looks and the locks below, not one each.
        let _up = crate::ceiling::raise_for_mem();
        // Only the shards of the pages it changes (T1.8): those of the old
        // guard and of `ranges`, checked again under the table; a page that
        // moved in between, or more than half the shards, takes them all.
        let hint = self.guards.tex_replace_pages(id, ranges, &self.pages);
        if let Some((_p, mask)) = self.lock_protect_some(&hint) {
            let held = |p: PhysPage| (mask >> Self::protect_shard(p)) & 1 != 0;
            if let Some(ops) = self.guards.tex_replace(id, ranges, &self.pages, &held) {
                protector.protect_as(Vp::TexGuard, &ops);
                return true;
            }
        }
        let _p = self.lock_protect_all();
        // Registered again: the old guard goes first, in the same call.
        let mut ops = self.guards.tex_remove(id);
        ops.extend(self.guards.tex_add(id, ranges, &self.pages));
        protector.protect_as(Vp::TexGuard, &ops);
        true
    }

    /// Guards texture `id`'s source again (WP-M20b): the units a store
    /// opened since the last re-arm. The consumer calls it **before** it reads
    /// the bytes it uploads: a store before the re-arm is in the read, one
    /// after faults and marks the texture again (`guard/watch.rs`). A texture
    /// not guarded, or with nothing open, costs one look at the table.
    /// Locks as [`guard_texture_source`](Engine::guard_texture_source).
    pub fn rearm_texture_source(&self, id: TextureId) {
        if self.rearm_opt_on() {
            return self.rearm_texture_sources(&[id]);
        }
        let Some(protector) = self.protector.get() else {
            return;
        };
        // vk-tex-hook-round2 (run 1911: 270k re-arms a 10 s, ~98% with
        // nothing open, each two takes of the guard table's lock, contended
        // by the parallel walk): nothing opened since the last re-arm, no
        // lock (`GuardTable::tex_maybe_open`). `VICTORY_TEX_REARM_FAST=0`:
        // always the locked walk.
        if rearm_fast_on() && !self.guards.tex_maybe_open(id) {
            self.guards.note_rearm_fast();
            REARM_FAST_SKIPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        // The shards of the open units' pages only (T1.8); a unit opened on
        // another shard in between, or more than half the shards, takes them
        // all.
        let hint = self.guards.tex_rearm_pages(id);
        if let Some((_p, mask)) = self.lock_protect_some(&hint) {
            let held = |p: PhysPage| (mask >> Self::protect_shard(p)) & 1 != 0;
            if let Some((ops, rested)) = self.guards.tex_rearm_held(id, &held) {
                protector.protect_as(Vp::TexRearm, &ops);
                self.queue_rest_marks(rested);
                return;
            }
        }
        let _p = self.lock_protect_all();
        let (ops, rested) = self.guards.tex_rearm(id);
        protector.protect_as(Vp::TexRearm, &ops);
        self.queue_rest_marks(rested);
    }

    /// H32 (`VICTORY_VK_TEX_REARM_OPT`, on): whether texture-source re-arms
    /// take the batched path ([`rearm_texture_sources`](Engine::rearm_texture_sources)).
    pub fn rearm_opt_on(&self) -> bool {
        match self.rearm_opt.load(std::sync::atomic::Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => rearm_opt_env(),
        }
    }

    /// H32: sets the batched re-arm (`on`) and how many re-arms in a row a
    /// busy shard may leave a guard's due units open (`busy_max`, 0: never;
    /// `None`: the env's), for this engine (tests; the env otherwise).
    pub fn set_rearm_opt(&self, on: bool, busy_max: Option<u8>) {
        use std::sync::atomic::Ordering::Relaxed;
        self.rearm_opt.store(if on { 2 } else { 1 }, Relaxed);
        self.rearm_busy_max
            .store(busy_max.map_or(u8::MAX, |n| n.min(32)), Relaxed);
    }

    fn rearm_busy_max(&self) -> u8 {
        match self
            .rearm_busy_max
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            u8::MAX => rearm_busy_max_env(),
            n => n,
        }
    }

    /// H32: [`rearm_texture_source`](Engine::rearm_texture_source) for every
    /// texture of `ids`, **before** any byte of any of them is read (the
    /// same contract, `guard/watch.rs`). Run 7265c4170 at 4K: 4,100-4,600
    /// re-arms a 10 s, 780-857 ms of them (summed over the walk's threads),
    /// one of 31.9 ms; most of them armed nothing (their units were resting:
    /// ~3,600 rest marks a 10 s at the house, each one a re-arm the next
    /// frame) yet took protect shards, and the rest waited behind title
    /// faults, claims and remaps holding those shards over their
    /// `VirtualProtect`s. So, in order:
    /// 1. textures with nothing opened are let off lock-free, as before;
    /// 2. **nothing due** (every open unit resting or pinned): the guard
    ///    table's lock only, no protect shard (`DueArm::NoneHeld`: the
    ///    marks, the counters; no OS change);
    /// 3. the shards of the due units' pages are **tried**: free, the due
    ///    units are armed under them, one protector call for the batch;
    /// 4. one busy: the due units stay open and are marked, exactly as a
    ///    resting unit is (`DueArm::Busy`; guard rest's no-lost-write
    ///    argument: a store into one before the next arming re-arm is in
    ///    that re-arm's read), at most `VICTORY_VK_TEX_REARM_BUSY_MAX` (3)
    ///    times in a row for a guard;
    /// 5. else the shards are waited for, as before.
    ///
    /// **Locks** as `rearm_texture_source`'s (`protect` shards, then the
    /// guard table; `carry` a leaf for the marks).
    pub fn rearm_texture_sources(&self, ids: &[TextureId]) {
        use crate::guard::DueArm;
        let Some(protector) = self.protector.get() else {
            return;
        };
        let fast = rearm_fast_on();
        let open: Vec<TextureId> = ids
            .iter()
            .copied()
            .filter(|&id| {
                if fast && !self.guards.tex_maybe_open(id) {
                    self.guards.note_rearm_fast();
                    REARM_FAST_SKIPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return false;
                }
                true
            })
            .collect();
        if open.is_empty() {
            return;
        }
        // One raise for the looks and the locks below, not one each.
        let _up = crate::ceiling::raise_for_mem();
        rb_add(Rb::Calls, 1);
        rb_add(Rb::Ids, open.len() as u64);
        let mut pages = self.guards.tex_due_pages(&open);
        if pages.is_empty() {
            if let Some((ops, rested)) = self.guards.tex_rearm_many(&open, DueArm::NoneHeld) {
                debug_assert!(ops.is_empty());
                rb_add(Rb::NoProtect, 1);
                self.queue_rest_marks(rested);
                return;
            }
            // A rest ended in between: those units' pages now.
            pages = self.guards.tex_due_pages(&open);
        }
        let mask = Self::protect_mask(&pages);
        if let Some(_p) = self.try_lock_protect_mask(mask) {
            let held = |p: PhysPage| (mask >> Self::protect_shard(p)) & 1 != 0;
            if let Some((ops, rested)) = self.guards.tex_rearm_many(&open, DueArm::Held(&held)) {
                rb_add(Rb::TryOk, 1);
                rb_add(Rb::Ops, ops.len() as u64);
                protector.protect_as(Vp::TexRearm, &ops);
                self.queue_rest_marks(rested);
                return;
            }
            // A unit opened on another shard in between: all of them below.
        } else {
            let max = self.rearm_busy_max();
            if max > 0
                && let Some((ops, rested)) = self.guards.tex_rearm_many(&open, DueArm::Busy { max })
            {
                debug_assert!(ops.is_empty());
                rb_add(Rb::BusyDeferred, 1);
                self.queue_rest_marks(rested);
                return;
            }
        }
        // Waited for, as `rearm_texture_source` always did.
        rb_add(Rb::Waited, 1);
        let t0 = std::time::Instant::now();
        let pages = self.guards.tex_due_pages(&open);
        if let Some((_p, mask)) = self.lock_protect_some(&pages) {
            rb_add(Rb::WaitNs, t0.elapsed().as_nanos() as u64);
            let held = |p: PhysPage| (mask >> Self::protect_shard(p)) & 1 != 0;
            if let Some((ops, rested)) = self.guards.tex_rearm_many(&open, DueArm::Held(&held)) {
                rb_add(Rb::Ops, ops.len() as u64);
                protector.protect_as(Vp::TexRearm, &ops);
                self.queue_rest_marks(rested);
                return;
            }
        }
        let _p = self.lock_protect_all();
        rb_add(Rb::WaitNs, t0.elapsed().as_nanos() as u64);
        let (ops, rested) = self
            .guards
            .tex_rearm_many(&open, DueArm::Held(&|_| true))
            .unwrap_or_default();
        rb_add(Rb::Ops, ops.len() as u64);
        protector.protect_as(Vp::TexRearm, &ops);
        self.queue_rest_marks(rested);
    }

    /// Guard rest (`guard/watch.rs`, `VICTORY_VK_GUARD_REST_US`): the marks
    /// of the units a re-arm left open, queued for the next plan as a
    /// fault's are, under the same `protect` hold as the re-arm (`carry` is
    /// a leaf). The consumer reads those units again after the next re-arm,
    /// which arms them once their rest is over: a store into one while it
    /// rests is in that read.
    fn queue_rest_marks(&self, marks: Vec<(TextureId, Range)>) {
        if !marks.is_empty() {
            locked(&self.carry).marked.extend(marks);
        }
    }

    /// Ends texture `id`'s guard (WP-M20b): its pages are opened (a page
    /// another guard or watch has stays guarded for it). A texture not
    /// guarded is ignored. Locks as
    /// [`guard_texture_source`](Engine::guard_texture_source).
    pub fn unguard_texture_source(&self, id: TextureId) {
        self.gpu_read.class_c.forget(id);
        let Some(protector) = self.protector.get() else {
            return;
        };
        let _p = self.lock_protect_all();
        protector.protect_as(Vp::TexGuard, &self.guards.tex_remove(id));
    }

    // ---- T3.2: what the card reads outside class B (`engine/gpu_read.rs`) ----

    /// Turns the class A named meter on or off (the backend's
    /// `VICTORY_VK_NAMED_A=1`).
    pub fn set_named_meter(&self, on: bool) {
        self.gpu_read.meter.set_on(on);
    }

    /// The class A bytes named since the last call, by 16 MiB bucket
    /// `(bucket start, bytes)`, and the frames they cover.
    pub fn take_named_class_a(&self) -> (Vec<(u64, u64)>, u64) {
        self.gpu_read.meter.take()
    }

    /// The class C texture refresh: at most `cap_bytes` of class C texture
    /// sources marked dirty a submission (0 = off, the default). Textures
    /// guarded from now on are registered (`guard_texture_source`).
    pub fn set_class_c_refresh(&self, cap_bytes: u64) {
        self.gpu_read.class_c.set_cap(cap_bytes);
    }

    /// The class C refresh's counters and the texture-guard refusals by class.
    pub fn class_c_counters(&self) -> ClassCCounters {
        self.gpu_read.class_c.counters()
    }

    /// The kernel is about to write title memory `range` (WP-M20e: a
    /// `ReadFile` into a title buffer; the kernel does not fault into our
    /// handler, so a write-guarded unit would fail it with ERROR_NOACCESS, and
    /// the title retries a failed read forever). The guarded units of the
    /// range are opened and held open: a card-owned page is fetched back
    /// first, as a touch would, and a texture's re-arm or a CPU watch's take
    /// leaves a held unit open until [`kernel_wrote`](Engine::kernel_wrote).
    /// Call it **before** the syscall and hand the result to `kernel_wrote`
    /// **after** it, whatever it returned. Nothing is marked yet: the bytes
    /// are not there. `guard/watch.rs` has the order and what is not held.
    ///
    /// **Locks.** Title threads, no backend lock: `on_touch`'s for a page to
    /// fetch, then `protect` and the guard table.
    pub fn kernel_will_write(&self, range: Range) -> KernelWrite {
        // The title's streaming thread, below its job threads, takes locks
        // here that the submit path wants.
        let _up = crate::ceiling::raise_for_mem();
        let (mut pins, mut held) = (Vec::new(), Vec::new());
        if let Some(protector) = self.protector.get()
            && !range.is_empty()
        {
            held = self.hold_for_kernel(protector.as_ref(), range);
            let runs = self.class_b_runs(&[range]);
            if !runs.is_empty() {
                // One look for every page first: hardly ever is one the card's.
                let pages: Vec<PhysPage> = runs.iter().map(|r| r.page).collect();
                let units = self.guards.no_access_units_many(&pages);
                for (r, _) in runs
                    .iter()
                    .zip(units)
                    .filter(|(r, na)| na & crate::guard::unit_mask(r.offset, r.len) != 0)
                {
                    // (Asked again: the fetch of one page takes its neighbours
                    // along.) W41-2: the run's units the card owns (all of a no-access
                    // page's): a touch of the first one fetches them.
                    let na = self.guards.no_access_units(r.page)
                        & crate::guard::unit_mask(r.offset, r.len);
                    if na != 0 {
                        let _ = self.on_touch(r.page, na.trailing_zeros() * UNIT, true);
                    }
                }
                let (ops, held) = if let Some((_p, _mask)) = self.lock_protect_some(&pages) {
                    let (ops, held) = self.guards.kernel_open(&runs);
                    if !ops.is_empty() {
                        protector.protect_in_range_as(Vp::Kernel, &ops, range);
                    }
                    (ops, held)
                } else {
                    let _p = self.lock_protect_all();
                    let (ops, held) = self.guards.kernel_open(&runs);
                    if !ops.is_empty() {
                        protector.protect_in_range_as(Vp::Kernel, &ops, range);
                    }
                    (ops, held)
                };
                let _ = ops;
                pins = held;
            }
        }
        KernelWrite {
            range,
            pins,
            held,
            source: crate::final_class::current_source(),
        }
    }

    /// The kernel write [`kernel_will_write`](Engine::kernel_will_write)
    /// announced has ended and the bytes are there: its units are let go (a
    /// re-arm may close them now), the watches over them hear of it as of a
    /// store, and the range is recorded as written by our own code: every
    /// texture over it, at every alias, is marked for upload (guarded or not),
    /// a backed page's bytes are pushed. A range with no home (a heap buffer)
    /// records nothing.
    pub fn kernel_wrote(&self, w: KernelWrite) {
        let _up = crate::ceiling::raise_for_mem();
        self.end_kernel_hold(&w.held);
        if !w.pins.is_empty() {
            let pages: Vec<PhysPage> = w.pins.iter().map(|&(p, _)| p).collect();
            if let Some((_p, _mask)) = self.lock_protect_some(&pages) {
                self.guards.kernel_done(&w.pins);
            } else {
                let _p = self.lock_protect_all();
                self.guards.kernel_done(&w.pins);
            }
        }
        if !w.range.is_empty() && self.with_ranges(|t| t.lookup(w.range.start).is_some()) {
            self.record(w.range, Producer::Hle);
            // VICTORY_VK_FINAL_CHUNKS: the whole units this write filled
            // are final once the push just recorded has run, if its source
            // is one `VICTORY_VK_FINAL_SOURCES` takes.
            if crate::final_class::final_chunks_on() {
                self.mark_final_from(w.range, w.source);
            }
        }
    }

    /// The whole class B units of `range` become final at their next push
    /// (`final_class.rs`). For a streamed chunk or an upload the caller
    /// knows is complete; `kernel_wrote` calls it with
    /// `VICTORY_VK_FINAL_CHUNKS` on. Returns the units marked.
    pub fn mark_final(&self, range: Range) -> u64 {
        self.mark_final_from(range, crate::final_class::Source::Other)
    }

    /// [`mark_final`](Engine::mark_final) for a write from `source`: none of
    /// it becomes final unless `source` is eligible. With the verifier on,
    /// the units' origin is kept for its report.
    pub fn mark_final_from(&self, range: Range, source: crate::final_class::Source) -> u64 {
        use crate::final_class::{Origin, final_check_on, source_eligible, whole_units};
        let runs = self.class_b_runs(&[range]);
        if runs.is_empty() {
            return 0;
        }
        let i = source as usize;
        if !source_eligible(source) {
            let n: u32 = whole_units(&runs).iter().map(|(_, m)| m.count_ones()).sum();
            self.final_skipped_source[i]
                .fetch_add(u64::from(n), std::sync::atomic::Ordering::Relaxed);
            return 0;
        }
        let n = self.guards.mark_final_pending(&runs);
        self.final_by_source[i].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
        if n != 0 && (cfg!(test) || final_check_on()) {
            let origin = Origin {
                source,
                va: range.start,
                len: range.len(),
                round: 0,
            };
            let mut fc = locked(&self.final_check);
            for (page, mask) in whole_units(&runs) {
                fc.note(page, mask, origin);
            }
        }
        n
    }

    /// Per source, `name=made/skipped` units (the backend's 10 s line).
    pub fn final_sources(&self) -> String {
        use crate::final_class::Source;
        let mut out = String::new();
        for s in Source::EVERY {
            let made = self.final_by_source[s as usize].load(std::sync::atomic::Ordering::Relaxed);
            let skipped =
                self.final_skipped_source[s as usize].load(std::sync::atomic::Ordering::Relaxed);
            if made != 0 || skipped != 0 {
                if !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(&format!("{}={made}/{skipped}", s.name()));
            }
        }
        out
    }

    /// The exact counters of the texture-source guards.
    /// The texture guards' running counters only (no scan of the guards for
    /// the gauges, as [`texture_source_counters`](Engine::texture_source_counters)
    /// makes): for a frequent diagnostic line.
    pub fn texture_source_running(&self) -> crate::guard::TexSourceCounters {
        self.guards.tex_running()
    }

    pub fn texture_source_counters(&self) -> crate::guard::TexSourceCounters {
        self.guards.tex_counters()
    }

    /// Top 16 MiB VA buckets of currently hot units (diagnostic for Wave 2).
    pub fn hot_report(&self) -> String {
        self.guards.hot_report(&self.pages)
    }

    /// Hashes 4 KiB units of title memory through the page bytes
    /// (`(unit id, page, offset in page)`, a unit whose page has no bytes
    /// gets `None`). No engine lock may be held ([`PageBytes`]).
    /// vk-sync-page-fast: [`Self::hash_units`] over the threads of the
    /// runner registered with [`Engine::set_par_runner`] (the CPU watch's
    /// take on the submit thread: ~250 hot units, ~1 MB, a take in run
    /// 1905, 94 ms per 10 s). Few units, or no runner: one thread.
    fn hash_units_par(&self, units: &[(u32, PhysPage, u32)]) -> Vec<(u32, Option<u64>)> {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
        let Some(run) = PAR_RUNNER.get().copied() else {
            return self.hash_units(units);
        };
        if units.len() < PAR_HASH_MIN {
            return self.hash_units(units);
        }
        let mut pages: Vec<PhysPage> = units.iter().map(|u| u.1).collect();
        pages.sort_unstable();
        pages.dedup();
        let n = units.len();
        let hashes: Vec<StdAtomicU64> = (0..n).map(|_| StdAtomicU64::new(0)).collect();
        let has: Vec<AtomicBool> = (0..n).map(|_| AtomicBool::new(false)).collect();
        let mut called = false;
        /// The pages' pointers, shared with the runner's threads for the
        /// length of the `with_page_bytes` call that gave them.
        struct Ptrs<'a>(&'a [Option<std::ptr::NonNull<u8>>]);
        // SAFETY: the pointers are only read (as addresses of bytes that
        // stay mapped until `with_page_bytes` returns, which is after the
        // runner has returned and every thread it lent has left the job).
        unsafe impl Sync for Ptrs<'_> {}
        impl Ptrs<'_> {
            fn get(&self, k: usize) -> Option<std::ptr::NonNull<u8>> {
                self.0.get(k).copied().flatten()
            }
        }
        self.with_page_bytes(&pages, &mut |ptrs| {
            called = true;
            let ptrs = Ptrs(ptrs);
            let cursor = AtomicUsize::new(0);
            let job = || {
                loop {
                    let lo = cursor.fetch_add(PAR_HASH_STEP, Relaxed);
                    if lo >= n {
                        break;
                    }
                    for k in lo..(lo + PAR_HASH_STEP).min(n) {
                        let (_, page, off) = units[k];
                        let Some(p) = pages.binary_search(&page).ok().and_then(|x| ptrs.get(x))
                        else {
                            continue;
                        };
                        // SAFETY: as `hash_units`: `PAGE` bytes from `p` are the
                        // page's, live for the `with_page_bytes` call; the
                        // unit is inside the page.
                        let bytes = unsafe {
                            std::slice::from_raw_parts(p.as_ptr().add(off as usize), UNIT as usize)
                        };
                        hashes[k].store(crate::guard::hash_unit(bytes), Relaxed);
                        has[k].store(true, Relaxed);
                    }
                }
            };
            run(&job);
        });
        // A source that never called back leaves the units unhashed.
        units
            .iter()
            .enumerate()
            .map(|(k, u)| {
                let h = (called && has[k].load(Relaxed)).then(|| hashes[k].load(Relaxed));
                (u.0, h)
            })
            .collect()
    }

    /// vk-sync-page-fast: the CPU watch's take hashes its hot units through
    /// `run` (which runs the job it is given on the calling thread and on any
    /// threads it lends; the job shares the units through its own cursor).
    pub fn set_par_runner(run: ParRunner) {
        let _ = PAR_RUNNER.set(run);
    }

    fn hash_units(&self, units: &[(u32, PhysPage, u32)]) -> Vec<(u32, Option<u64>)> {
        if units.is_empty() {
            return Vec::new();
        }
        let mut pages: Vec<PhysPage> = units.iter().map(|u| u.1).collect();
        pages.sort_unstable();
        pages.dedup();
        let mut out = Vec::with_capacity(units.len());
        self.with_page_bytes(&pages, &mut |ptrs| {
            let at = |page: &PhysPage| {
                pages
                    .binary_search(page)
                    .ok()
                    .and_then(|k| ptrs.get(k).copied().flatten())
            };
            for (n, &(id, page, off)) in units.iter().enumerate() {
                // The next unit loads while this one hashes.
                if let Some(&(_, np, noff)) = units.get(n + 1)
                    && let Some(p) = at(&np)
                {
                    // SAFETY: as `bytes` below, for the next unit.
                    crate::guard::prefetch_unit(unsafe {
                        std::slice::from_raw_parts(p.as_ptr().add(noff as usize), UNIT as usize)
                    });
                }
                let hash = pages
                    .binary_search(&page)
                    .ok()
                    .and_then(|k| ptrs.get(k).copied().flatten())
                    .map(|p| {
                        // SAFETY: `PAGE` bytes from `p` are the page's, live
                        // for this call (`PageBytes::with`); the unit is
                        // inside the page. The title may be writing it: a
                        // torn read hashes to something else and the next
                        // take sees the final bytes.
                        let bytes = unsafe {
                            std::slice::from_raw_parts(p.as_ptr().add(off as usize), UNIT as usize)
                        };
                        crate::guard::hash_unit(bytes)
                    });
                out.push((id, hash));
            }
        });
        // A source that never called back leaves the units unhashed.
        if out.len() != units.len() {
            return units.iter().map(|u| (u.0, None)).collect();
        }
        out
    }

    /// Follows the watches over the 64 KiB page at `va` to what shows there
    /// now (`new`; `None`: unmapped). Under the protect lock (it applies OS
    /// changes), called by `map`/`unmap` after the page table changed; a
    /// look at the table's lock when there is no watch.
    fn follow_cpu_watches(&self, va: u64, new: Option<PhysPage>) {
        self.follow_cpu_watches_many(&[(va, new)]);
    }

    /// [`follow_cpu_watches`](Engine::follow_cpu_watches) of each move in
    /// turn, in one hold of the protect lock and one protector call: the
    /// table changes and the OS changes land together, as for one page, so
    /// no fault or take sees a page the table moved and the OS did not. A
    /// page let go by one move and taken by a later one (in the same call)
    /// ends as the later move left it: the protector applies a unit's ops
    /// in order (`guard::fold_ops`).
    fn follow_cpu_watches_many(&self, moves: &[(u64, Option<PhysPage>)]) {
        if moves.is_empty() || !self.guards.has_cpu_watches() {
            return;
        }
        let Some(protector) = self.protector.get() else {
            return;
        };
        let _p = self.lock_protect_all();
        // Texture marks of the pages a remap left open instead of arming
        // (`guard::RemapModes::defer`): queued in this hold of `protect`, as
        // the fault path queues its own, so a re-arm comes after them.
        let mut marks = Vec::new();
        let ops = self.guards.watch_remap_many(moves, &mut marks);
        protector.protect_as(Vp::Remap, &ops);
        if !marks.is_empty() {
            locked(&self.carry).marked.extend(marks);
        }
    }

    // ---- budget -------------------------------------------------------------

    /// Under pressure: up to `limit` cold pages (not named for `frames`
    /// frames, never pinned). CPU-owned ones lose their backing now
    /// (returned, to free after the zero binds this queues); card-owned ones
    /// are returned in the second list for a copy-back first.
    pub fn reclaim_sections(
        &self,
        now: u32,
        frames: u32,
        limit: usize,
    ) -> (Vec<(PhysPage, Backing)>, Vec<PhysPage>) {
        let cold = self.cold_for_reclaim(now, frames, limit);
        self.reclaim_cold_pages(&cold)
    }

    /// The budget's cold scan: [`PageTable::cold`] without the pages the
    /// card owns ([`reclaim_skip_gpu_owned`], on by default), so they take
    /// no place under `limit` and make no block look drainable
    /// ([`PageTable::cold_with_filter`] says why).
    ///
    /// **Lock order.** The owners' snapshot is taken under the ownership
    /// table's lock alone, and that lock is dropped before the page table's
    /// is taken: the two are never held together here, so no order between
    /// them is added. A page the card claims between the two holds is
    /// handed out as before and goes to `split_reclaim`'s copy-back list.
    ///
    /// [`PageTable::cold`]: crate::page::PageTable::cold
    /// [`PageTable::cold_with_filter`]: crate::page::PageTable::cold_with_filter
    pub fn cold_for_reclaim(&self, now: u32, frames: u32, limit: usize) -> Vec<PhysPage> {
        self.cold_for_reclaim_walk(now, frames, limit, Walk::Whole)
    }

    /// [`cold_for_reclaim`](Self::cold_for_reclaim), its walk by `walk`.
    pub fn cold_for_reclaim_walk(
        &self,
        now: u32,
        frames: u32,
        limit: usize,
        walk: Walk,
    ) -> Vec<PhysPage> {
        if limit == 0 {
            return Vec::new();
        }
        if !reclaim_skip_gpu_owned() {
            return self.pages.cold_walk(now, frames, limit, |_| false, walk);
        }
        let card = self.card_owned_pages(walk);
        self.pages
            .cold_walk(now, frames, limit, |p| card.contains(p), walk)
    }

    /// The card's pages now; a thread beside the submitter's is raised while
    /// it holds the ownership table's lock.
    fn card_owned_pages(&self, walk: Walk) -> crate::fxhash::FxHashSet<PhysPage> {
        let _up = (walk == Walk::Pieces).then(crate::ceiling::raise);
        self.owners.card_owned_pages()
    }

    /// [`PageTable::shrink_scan`] without the pages the card owns (their
    /// snapshot is taken first, as in [`cold_for_reclaim`]). Pass the pages to
    /// [`reclaim_pages`](Self::reclaim_pages) with `rule.frames`.
    ///
    /// [`cold_for_reclaim`]: Self::cold_for_reclaim
    /// [`PageTable::shrink_scan`]: crate::page::PageTable::shrink_scan
    pub fn shrink_scan(
        &self,
        now: u32,
        rule: crate::page::shrink::ShrinkRule,
        walk: Walk,
    ) -> (Vec<PhysPage>, crate::page::shrink::ShrinkBlocks) {
        let card = self.card_owned_pages(walk);
        self.pages
            .shrink_scan(now, rule, |p| card.contains(p), walk)
    }

    /// [`PageTable::compact_plan`] with the card's pages left where they are.
    ///
    /// [`PageTable::compact_plan`]: crate::page::PageTable::compact_plan
    pub fn compact_plan(
        &self,
        rule: crate::page::compact::CompactRule,
        walk: Walk,
    ) -> crate::page::compact::CompactPlan {
        let card = self.card_owned_pages(walk);
        self.pages.compact_plan(rule, |p| card.contains(p), walk)
    }

    /// Whether `phys` may get another backing now: it has one in `blocks` (what
    /// this returns) and is the CPU's. Only the submitting thread claims pages
    /// for the card, so what it reads here stays so until it submits.
    pub fn movable(&self, phys: PhysPage, blocks: impl Fn(u32) -> bool) -> Option<Backing> {
        let b = self.pages.backing(phys)?;
        (blocks(b.block) && !crate::copy::card_owned(self.owners.owner(phys))).then_some(b)
    }

    /// H29 (the budget's reclaim in chunks): of `candidates` (a list
    /// [`PageTable::cold`] gave a little earlier, in its order), the ones
    /// still cold by the same rule ([`PageTable::still_cold`]) are reclaimed
    /// as [`reclaim_sections`](Self::reclaim_sections) reclaims its own:
    /// CPU-owned ones lose their backing now, card-owned ones are returned for
    /// a copy-back first.
    ///
    /// [`PageTable::cold`]: crate::page::PageTable::cold
    /// [`PageTable::still_cold`]: crate::page::PageTable::still_cold
    pub fn reclaim_pages(
        &self,
        now: u32,
        frames: u32,
        candidates: &[PhysPage],
    ) -> (Vec<(PhysPage, Backing)>, Vec<PhysPage>) {
        if candidates.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let cold = self.pages.still_cold(candidates, now, frames);
        self.reclaim_cold_pages(&cold)
    }

    /// H29: whether a bind queued since the last take is a remap
    /// ([`PageTable::remap_queued`](crate::page::PageTable::remap_queued)).
    pub fn remap_queued(&self) -> bool {
        self.pages.remap_queued()
    }

    /// The reclaim of `cold` (cold, unpinned backed pages): see
    /// [`reclaim_sections`](Self::reclaim_sections).
    fn reclaim_cold_pages(&self, cold: &[PhysPage]) -> (Vec<(PhysPage, Backing)>, Vec<PhysPage>) {
        if cold.is_empty() {
            return (Vec::new(), Vec::new());
        }
        // Safety Net 2 (Hybrid No-UMA B3): NEVER evict a page whose host RAM
        // is `MEM_DECOMMIT`ed without first hydrating it back from sparse VRAM.
        // Skip such pages here (like card-owned pages) — zero risk of deadlock
        // under the submitter lock and 100% lossless.
        let mut evictable = Vec::with_capacity(cold.len());
        let mut skipped_decommitted = Vec::new();
        for &p in cold {
            if self.is_host_decommitted(p) {
                skipped_decommitted.push(p);
            } else {
                evictable.push(p);
            }
        }
        if evictable.is_empty() {
            return (Vec::new(), skipped_decommitted);
        }
        let split = self.owners.split_reclaim(&evictable);
        let freed = self.pages.clear_backing(&split.now);
        let pages: Vec<PhysPage> = freed.iter().map(|(p, _)| *p).collect();
        for p in &pages {
            self.owners.forget_page(*p);
        }
        // Unbacked pages are CPU memory again: no guard.
        let _p = self.lock_protect_pages(&pages);
        let ops = self.guards.unback(&pages);
        if let Some(protector) = self.protector.get() {
            protector.protect_as(Vp::Reclaim, &ops);
        }
        let mut left = split.copy_back_first;
        left.extend(skipped_decommitted);
        (freed, left)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ArenaId, Class, Home, Kind, PAGE};

    const POOL: Range = Range::new(1 << 34, 1 << 30);
    const A: u64 = 1 << 34;

    /// H30: with the log on, every unpin's range is logged (once, in order)
    /// and the pin goes; off, nothing is logged and turning it off clears it.
    #[test]
    fn h30_unpins_are_logged_while_the_log_is_on() {
        let e = engine();
        let r = Range::new(A + PAGE, 0x40);
        e.pin(r);
        e.unpin(r);
        assert!(e.take_unpinned().is_empty(), "off by default");
        e.set_unpin_log(true);
        let s = Range::new(A + 3 * PAGE, 2 * PAGE);
        e.pin(r);
        e.pin(s);
        assert!(e.pages.pinned(A + PAGE));
        e.unpin(r);
        assert!(!e.pages.pinned(A + PAGE), "the pin went");
        e.unpin(s);
        assert_eq!(e.take_unpinned(), vec![r, s]);
        assert!(e.take_unpinned().is_empty(), "taken");
        e.pin(r);
        e.unpin(r);
        e.set_unpin_log(false);
        assert!(e.take_unpinned().is_empty(), "cleared when turned off");
    }

    fn engine() -> Engine {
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
        e
    }
    fn pg(page: u32) -> PhysPage {
        PhysPage {
            section: SectionId(1),
            page,
        }
    }

    /// 12-17: the budget's scan (`cold_for_reclaim`) leaves out a page the
    /// card owns (it took the limit's one place in the old scan), and the
    /// ownership snapshot it takes leaves both locks free afterwards.
    #[test]
    fn cold_for_reclaim_skips_card_owned_pages() {
        let e = engine();
        e.map(A, pg(0));
        e.map(A + PAGE, pg(1));
        let plan = e.begin_submission(1, &[Range::new(A, 2 * PAGE)]);
        assert_eq!(plan.back.len(), 2);
        e.backed(pg(0), Backing { block: 0, page: 1 });
        e.backed(pg(1), Backing { block: 0, page: 2 });
        e.take_binds();
        e.owners
            .note_gpu_write_pages(&[pg(0)], crate::GpuEpoch([1, 0, 0]));
        assert!(crate::copy::card_owned(e.owners.owner(pg(0))));
        assert_eq!(e.pages.cold(100, 30, 1), vec![pg(0)], "the old scan");
        if !reclaim_skip_gpu_owned() {
            return; // `VICTORY_VK_RECLAIM_SKIP_GPU_OWNED=0` in the environment.
        }
        assert_eq!(e.cold_for_reclaim(100, 30, 1), vec![pg(1)]);
        assert_eq!(e.cold_for_reclaim(100, 30, 8), vec![pg(1)]);
        let (freed, card) = e.reclaim_sections(100, 30, 8);
        assert_eq!(freed.len(), 1);
        assert!(card.is_empty(), "no card-owned page reaches the split");
        // Neither lock is left held.
        assert!(e.owners.card_owned_pages().contains(&pg(0)));
        assert_eq!(e.pages.cold(100, 30, 8), vec![pg(0)]);
        assert_eq!(e.cold_for_reclaim(100, 30, 0), Vec::<PhysPage>::new());
    }

    /// H29: `reclaim_pages` reclaims only the candidates still cold (one
    /// named since the scan keeps its backing), zero-binds every address of
    /// each, and the queued remap shows in `remap_queued` until the take.
    #[test]
    fn h29_reclaim_pages_takes_only_candidates_still_cold() {
        let e = engine();
        e.map(A, pg(0));
        e.map(A + PAGE, pg(1));
        e.map(A + 2 * PAGE, pg(0)); // a second alias of page 0
        let plan = e.begin_submission(1, &[Range::new(A, 2 * PAGE)]);
        assert_eq!(plan.back.len(), 2);
        let b0 = Backing { block: 0, page: 1 };
        let b1 = Backing { block: 0, page: 2 };
        e.backed(pg(0), b0);
        e.backed(pg(1), b1);
        e.take_binds();
        assert!(!e.remap_queued(), "fresh binds are no remap");
        let cold = e.pages.cold(100, 30, 8);
        assert_eq!(cold, vec![pg(0), pg(1)]);
        // Page 1 is named again after the scan.
        let _ = e.begin_submission(90, &[Range::new(A + PAGE, 4)]);
        assert_eq!(e.pages.still_cold(&cold, 100, 30), vec![pg(0)]);
        let (freed, card) = e.reclaim_pages(100, 30, &cold);
        assert_eq!(freed, vec![(pg(0), b0)]);
        assert!(card.is_empty());
        assert!(e.pages.backing(pg(0)).is_none());
        assert_eq!(e.pages.backing(pg(1)), Some(b1));
        assert!(e.remap_queued(), "the zero binds move addresses off b0");
        let mut zeroed: Vec<u64> = e
            .take_binds()
            .into_iter()
            .filter(|b| b.to.is_none())
            .map(|b| b.va)
            .collect();
        zeroed.sort_unstable();
        assert_eq!(zeroed, vec![A, A + 2 * PAGE], "every alias of page 0");
        assert!(!e.remap_queued(), "the take clears it");
        assert_eq!(e.reclaim_pages(100, 30, &[]), (Vec::new(), Vec::new()));
    }

    #[test]
    fn a_submission_backs_named_pages_and_binds_every_alias() {
        let e = engine();
        e.map(A, pg(0));
        e.map(A + PAGE, pg(0));
        e.record(Range::new(A, 0x10), Producer::Hle); // unbacked: no push
        let plan = e.begin_submission(1, &[Range::new(A, 4)]);
        assert_eq!(plan.back, vec![pg(0)]);
        assert!(plan.push.runs.is_empty());
        e.backed(pg(0), Backing { block: 0, page: 9 });
        assert_eq!(e.take_binds().len(), 2);
        // Next submission: the write is pushed, the page is not backed again.
        e.record(Range::new(A + PAGE + 8, 8), Producer::Hle);
        let plan = e.begin_submission(2, &[Range::new(A, 4)]);
        assert!(plan.back.is_empty());
        assert_eq!(plan.push.runs.len(), 1);
    }

    /// WP-M15: the page table's window covers class A, C and no-home
    /// addresses too; naming those finds no page and is no anomaly. Only a
    /// class B name with nothing mapped counts in `unmapped_named`.
    #[test]
    fn only_a_class_b_name_with_nothing_mapped_is_counted_unmapped() {
        let e = Engine::new(Range::new(0, 1 << 37));
        let (a, c, b) = (0x1000_0000u64, 0x1800_0000u64, 0x2000_0000u64);
        e.edit_ranges(|t| {
            for (at, class, kind) in [
                (a, Class::InPlace, Kind::PcCached),
                (c, Class::CardArena, Kind::CardMapped),
                (b, Class::Section, Kind::CardOnly),
            ] {
                t.insert(
                    Range::new(at, 64 * PAGE),
                    Home {
                        class,
                        kind,
                        arena: ArenaId(2),
                        offset: 0,
                    },
                )
                .unwrap();
            }
        });
        e.map(b, pg(0)); // one class B page mapped; its neighbour is not
        let nothing = 0x3000_0000u64; // no home at all
        let named = [
            Range::new(a, 3 * PAGE),
            Range::new(c + PAGE, 2 * PAGE),
            Range::new(nothing, PAGE),
            Range::new(b, 2 * PAGE),
        ];
        let plan = e.begin_submission(1, &named);
        assert_eq!(plan.back, vec![pg(0)]);
        assert_eq!(plan.unmapped_named, 1, "only class B's second page");
        // Class A, C and no-home names alone count nothing.
        let plan = e.begin_submission(2, &named[..3]);
        assert_eq!(plan.unmapped_named, 0);
    }

    /// P2c: `mark_textures` reports the textures over an address range with
    /// the overlap, once, with no push and no write-log entry; a texture over
    /// another alias of the same physical page is not reported.
    #[test]
    fn mark_textures_reports_the_overlap_and_leaves_other_aliases_alone() {
        let e = engine();
        let (a, b) = (A, A + 4 * PAGE);
        e.map(a, pg(0));
        e.map(b, pg(0)); // the same physical page at a second address
        e.begin_submission(1, &[Range::new(a, 4)]);
        e.backed(pg(0), Backing { block: 0, page: 0 });
        e.take_binds();
        // T1 starts in the middle of the range, T2 is over the other alias,
        // T3 lies elsewhere.
        e.textures
            .watch(TextureId(1), Range::new(a + 0x8000, 2 * PAGE));
        e.textures.watch(TextureId(2), Range::new(b, PAGE));
        e.textures
            .watch(TextureId(3), Range::new(a + 2 * PAGE, PAGE));

        e.mark_textures(Range::new(a, PAGE));
        e.mark_textures(Range::new(a, 0)); // empty: nothing
        let plan = e.begin_submission(2, &[]);
        assert_eq!(
            plan.dirty_textures,
            vec![(TextureId(1), Range::new(a + 0x8000, 0x8000))],
            "the overlap only; T2 and T3 are not over the range"
        );
        assert!(plan.push.runs.is_empty() && plan.push.refused.is_empty());
        assert!(plan.homeless.is_empty());
        // Reported once.
        assert!(e.begin_submission(3, &[]).dirty_textures.is_empty());

        // Marks and writes in one plan: united per texture, in id order.
        e.mark_textures(Range::new(a, PAGE));
        e.mark_textures(Range::new(a + PAGE, PAGE));
        e.record(Range::new(a + 0x20, 8), Producer::Hle);
        let plan = e.begin_submission(4, &[]);
        assert_eq!(
            plan.dirty_textures,
            vec![
                (TextureId(1), Range::new(a + 0x8000, 2 * PAGE - 0x8000)),
                (TextureId(2), Range::new(b + 0x20, 8)),
            ],
            "a write is seen at every alias of the page, a mark only where it was made"
        );
    }

    /// WP-M20b: `mark_texture` names one texture and a range of its bytes for
    /// the next plan, whatever else lies over the range (a texture made after
    /// the title wrote its bytes: nothing else will ever mark them); empty
    /// ranges are ignored; marks of one texture unite as the others do.
    #[test]
    fn mark_texture_names_that_texture_alone_for_the_next_plan() {
        let e = engine();
        let (a, b) = (A, A + 4 * PAGE);
        e.map(a, pg(0));
        e.textures.watch(TextureId(1), Range::new(a, PAGE));
        e.textures.watch(TextureId(2), Range::new(a, PAGE)); // aliases t1
        e.textures.watch(TextureId(3), Range::new(b, PAGE));
        e.mark_texture(TextureId(1), Range::new(a, PAGE));
        e.mark_texture(TextureId(3), Range::new(b, 0)); // empty: nothing
        let plan = e.begin_submission(1, &[]);
        assert_eq!(
            plan.dirty_textures,
            vec![(TextureId(1), Range::new(a, PAGE))]
        );
        assert!(plan.push.runs.is_empty() && plan.homeless.is_empty());
        // Reported once; with a write in the same plan the texture's ranges unite.
        assert!(e.begin_submission(2, &[]).dirty_textures.is_empty());
        e.mark_texture(TextureId(3), Range::new(b, 0x1000));
        e.mark_texture(TextureId(3), Range::new(b + 0x1000, 0x1000));
        assert_eq!(
            e.begin_submission(3, &[]).dirty_textures,
            vec![(TextureId(3), Range::new(b, 0x2000))]
        );
    }

    /// Runs 1150-1152 hang: the claim checked each run's backing (a locked
    /// hash lookup) and claimed each, thousands of copies a release. Now one
    /// check per distinct page; the outcome is the same: a backed page is
    /// the card's from the epoch, an unbacked one stays the CPU's.
    #[test]
    fn a_claim_of_many_repeated_runs_claims_each_backed_page_once() {
        let e = engine();
        e.map(A, pg(0));
        e.map(A + PAGE, pg(1));
        e.begin_submission(1, &[Range::new(A, 4)]);
        e.backed(pg(0), Backing { block: 0, page: 0 });
        e.take_binds();
        let run = |page, offset| PhysRange {
            page: pg(page),
            offset,
            len: 0x100,
        };
        let mut runs = Vec::new();
        let count = if cfg!(debug_assertions) {
            500
        } else {
            5_000u32
        };
        for i in 0..count {
            runs.push(run(0, (i % 4) * 0x100));
            runs.push(run(1, 0));
        }
        e.end_submission_runs(&runs, GpuEpoch([9, 0, 0]));
        assert_eq!(
            e.owners.owner(pg(0)),
            crate::Owner::Gpu(GpuEpoch([9, 0, 0]))
        );
        assert_eq!(
            e.owners.owner(pg(1)),
            crate::Owner::Cpu,
            "no backing: nothing to claim"
        );
    }

    #[test]
    fn push_goes_before_the_claim_of_the_same_submission() {
        let e = engine();
        e.map(A, pg(0));
        e.begin_submission(1, &[Range::new(A, 4)]);
        e.backed(pg(0), Backing { block: 0, page: 0 });
        e.take_binds();
        // An inexact CPU write, then a submission whose list writes the page:
        // the push is planned while the page is still CPU-owned (run 942).
        e.record(Range::new(A, PAGE), Producer::Guard);
        let plan = e.begin_submission(2, &[]);
        assert_eq!(plan.push.runs.len(), 1);
        assert!(plan.push.refused.is_empty());
        e.end_submission(&[Range::new(A, 0x100)], GpuEpoch([2, 0, 0]));
        // Now the card owns it: the same inexact write is refused.
        e.record(Range::new(A, PAGE), Producer::Guard);
        let plan = e.begin_submission(3, &[]);
        assert_eq!(plan.push.refused.len(), 1);
        let c = e.acquire_for_cpu(Range::new(A + 0x10, 4), false);
        assert_eq!(
            (c.fetch.clone(), c.after),
            (vec![pg(0)], GpuEpoch([2, 0, 0]))
        );
    }

    #[test]
    fn a_list_executed_again_keeps_its_pages_backed() {
        let e = engine();
        e.map(A, pg(0));
        let named = [Range::new(A, 4)];
        e.begin_submission(1, &named);
        e.backed(pg(0), Backing { block: 0, page: 0 });
        e.take_binds();
        for f in 2..100 {
            e.begin_submission(f, &named); // the same list, executed again
        }
        let (now, later) = e.reclaim_sections(100, 30, 10);
        assert!(now.is_empty() && later.is_empty());
        let (now, _) = e.reclaim_sections(200, 30, 10);
        assert_eq!(now.len(), 1);
        assert_eq!(e.take_binds(), vec![Bind { va: A, to: None }]);
        // Named again: backed again.
        assert_eq!(e.begin_submission(201, &named).back, vec![pg(0)]);
    }

    #[test]
    fn ranges_snapshots_update_after_an_edit() {
        let e = engine();
        let before = e.ranges();
        e.edit_ranges(|t| {
            t.insert(
                Range::new(0x1000_0000, 0x10_0000),
                Home {
                    class: Class::InPlace,
                    kind: Kind::PcCached,
                    arena: ArenaId(2),
                    offset: 0,
                },
            )
            .unwrap()
        });
        assert!(before.lookup(0x1000_0000).is_none());
        let after = e.ranges();
        assert!(after.lookup(0x1000_0000).is_some());
        let t = {
            let e = Arc::new(e);
            let e2 = e.clone();
            std::thread::spawn(move || e2.ranges().lookup(0x1000_0000).is_some())
        };
        assert!(t.join().unwrap());
    }

    /// A thread remembers the homes it found, but not past an edit of the map
    /// and not for another engine; addresses that share a place in the memo
    /// do not mix.
    #[test]
    fn a_remembered_home_ends_with_its_range() {
        const AT: u64 = 0x1000_0000;
        // The same place in the memo as `AT`.
        const ALIAS: u64 = AT + ((FOUND_HOMES as u64) << 21);
        let home = |class| Home {
            class,
            kind: Kind::PcCached,
            arena: ArenaId(2),
            offset: 0,
        };
        let put = |e: &Engine, at, class| {
            e.edit_ranges(|t| t.insert(Range::new(at, 0x1_0000), home(class)))
                .unwrap()
        };
        let (e, other) = (engine(), engine());
        put(&e, AT, Class::InPlace);
        put(&e, ALIAS, Class::Section);
        for _ in 0..2 {
            assert_eq!(e.home_class(AT), Some(Class::InPlace));
            assert_eq!(e.home_class(AT + 0xffff), Some(Class::InPlace));
            assert_eq!(e.home_class(AT + 0x1_0000), None);
            assert_eq!(e.home_class(ALIAS), Some(Class::Section));
            assert_eq!(other.home_class(AT), None);
        }
        assert_eq!(e.home_class(AT), Some(Class::InPlace));
        e.edit_ranges(|t| t.remove(Range::new(AT, 0x1_0000)));
        assert_eq!(e.home_class(AT), None);
        put(&e, AT, Class::Section);
        assert_eq!(e.home_class(AT), Some(Class::Section));
    }

    /// Run 1123: the page table's window covers class A and C too (WP-M15:
    /// it starts at 0), so "inside the window" is not "class B". Only a
    /// Section home is; class A and C homes in the window, and addresses with
    /// no home, are not.
    #[test]
    fn class_b_is_a_section_home_not_the_page_table_window() {
        // The window as under vk: [0, 2^37).
        let e = Engine::new(Range::new(0, 1 << 37));
        let home = |class| Home {
            class,
            kind: Kind::PcCached,
            arena: ArenaId(2),
            offset: 0,
        };
        let a = 0x1_bd92_0000; // run 1123's Bink planes: class A, ~7 GB
        let c = 0x1_0000_0000;
        let b = 0x4_0000_0000; // the title's placeholders: 16 GB up
        let b_end = b + 0x40_0000;
        e.edit_ranges(|t| {
            t.insert(Range::new(a, 0x40_0000), home(Class::InPlace))
                .unwrap();
            t.insert(Range::new(b, 0x40_0000), home(Class::Section))
                .unwrap();
            t.insert(Range::new(c, 0x40_0000), home(Class::CardArena))
                .unwrap();
        });
        for at in [a, b, c, b_end] {
            assert!(e.pages.window().contains(at), "{at:#x} is in the window");
        }
        assert_eq!(
            e.home_class(a),
            Some(Class::InPlace),
            "class A in the window"
        );
        assert_eq!(e.home_class(b), Some(Class::Section), "class B");
        assert_eq!(
            e.home_class(b_end - 1),
            Some(Class::Section),
            "class B's end"
        );
        assert_eq!(e.home_class(b_end), None, "past the class B home");
        assert_eq!(
            e.home_class(c),
            Some(Class::CardArena),
            "class C in the window"
        );
        assert_eq!(e.home_class(0x2_0000_0000), None, "no home");
    }

    /// T3.2: the class A meter counts clamped class A names only, and the
    /// class C refresh marks a registered class C texture when it is named.
    #[test]
    fn t32_named_class_a_meter_and_class_c_texture_refresh() {
        let e = Engine::new(Range::new(0, 1 << 37));
        let home = |class| Home {
            class,
            kind: Kind::PcCached,
            arena: ArenaId(2),
            offset: 0,
        };
        let a = 0x1_0000_0000;
        let c = 0x2_0000_0000;
        e.edit_ranges(|t| {
            t.insert(Range::new(a, 0x40_0000), home(Class::InPlace))
                .unwrap();
            t.insert(Range::new(c, 0x40_0000), home(Class::CardArena))
                .unwrap();
        });
        // Off: nothing collected, nothing marked.
        let tex = TextureId(9);
        assert!(!e.guard_texture_source(tex, &[Range::new(c + 0x1000, 0x2000)]));
        let plan = e.begin_submission(1, &[Range::new(c, 0x10_0000)]);
        assert!(plan.dirty_textures.is_empty());
        assert_eq!(e.take_named_class_a(), (Vec::new(), 0));
        assert_eq!(e.class_c_counters().registered, 0);
        // On.
        e.set_named_meter(true);
        e.set_class_c_refresh(64 << 20);
        assert!(!e.guard_texture_source(tex, &[Range::new(c + 0x1000, 0x2000)]));
        assert_eq!(e.class_c_counters().registered, 1);
        let plan = e.begin_submission(
            2,
            &[
                // Past the class A home's end: clamped to it.
                Range::new(a + 0x3f_f000, 0x10_0000),
                Range::new(c + 0x2000, 0x10),
            ],
        );
        assert_eq!(
            plan.dirty_textures,
            vec![(tex, Range::new(c + 0x2000, 0x10))]
        );
        let (buckets, frames) = e.take_named_class_a();
        assert_eq!((buckets, frames), (vec![(a, 0x1000)], 1));
        // A submission that does not name it marks nothing.
        let plan = e.begin_submission(3, &[Range::new(c + 0x10_0000, 0x10)]);
        assert!(plan.dirty_textures.is_empty());
        // Released: forgotten.
        e.unguard_texture_source(tex);
        assert_eq!(e.class_c_counters().registered, 0);
        let plan = e.begin_submission(4, &[Range::new(c + 0x2000, 0x10)]);
        assert!(plan.dirty_textures.is_empty());
    }

    use crate::guard::{GuardOp, Protect};
    use std::sync::Mutex;

    /// Records every protection change, in order.
    #[derive(Default)]
    struct Log(Mutex<Vec<GuardOp>>);
    struct P(Arc<Log>);
    impl Protector for P {
        fn protect(&self, ops: &[GuardOp]) {
            self.0.0.lock().unwrap().extend_from_slice(ops);
        }
    }
    /// A copy-back that records the plans it ran.
    struct C(Arc<Mutex<Vec<CopyBackPlan>>>);
    impl CopyBackExec for C {
        fn copy_back(&self, plan: &CopyBackPlan) -> bool {
            self.0.lock().unwrap().push(CopyBackPlan {
                fetch: plan.fetch.clone(),
                after: plan.after,
                push_first: plan.push_first.clone(),
                wait: plan.wait.clone(),
                keep: plan.keep.clone(),
                fault: plan.fault,
                units: plan.units.clone(),
            });
            true
        }
    }

    fn guarded() -> (Engine, Arc<Log>, Arc<Mutex<Vec<CopyBackPlan>>>) {
        let e = engine();
        let log = Arc::new(Log::default());
        let runs = Arc::new(Mutex::new(Vec::new()));
        e.set_protector(Box::new(P(log.clone())));
        e.set_copy_back(Box::new(C(runs.clone())));
        (e, log, runs)
    }

    /// One submission that backs `pg(0)` at A.
    fn back_page_0(e: &Engine) {
        e.map(A, pg(0));
        let plan = e.begin_submission(1, &[Range::new(A, 4)]);
        e.backed(pg(0), Backing { block: 0, page: 0 });
        e.arm(&plan);
        e.take_binds();
    }

    #[test]
    fn a_store_to_a_backed_page_faults_once_and_is_pushed_next_submission() {
        let (e, ops, _) = guarded();
        back_page_0(&e);
        assert_eq!(
            ops.0.lock().unwrap().last(),
            Some(&GuardOp {
                page: pg(0),
                units: 0xFFFF,
                to: Protect::WriteGuard
            })
        );
        assert!(matches!(e.on_touch(pg(0), 0x3008, true), Touch::Opened(_)));
        let plan = e.begin_submission(2, &[]);
        assert_eq!(
            plan.push.runs,
            vec![PhysRange {
                page: pg(0),
                offset: 0x3000,
                len: 0x1000
            }]
        );
        e.arm(&plan); // re-armed before the push's bytes are read
        assert_eq!(
            ops.0.lock().unwrap().last(),
            Some(&GuardOp {
                page: pg(0),
                units: 1 << 3,
                to: Protect::WriteGuard
            })
        );
        assert_eq!(e.guards.counters().write_faults, 1);
    }

    /// Card rest (`VICTORY_VK_GUARD_REST_CARD_US`): a unit a fault opened a
    /// moment before its push stays open and is pushed again at the next
    /// submissions (also after one that skips the hot runs), and the first
    /// push after its rest arms it; a store after that faults again.
    #[test]
    fn a_card_unit_just_written_rests_and_is_pushed_until_a_push_arms_it() {
        let (e, ops, _) = guarded();
        e.guards.set_card_rest_us(10_000_000);
        back_page_0(&e);
        let unit3 = PhysRange {
            page: pg(0),
            offset: 0x3000,
            len: 0x1000,
        };
        let armed3 = GuardOp {
            page: pg(0),
            units: 1 << 3,
            to: Protect::WriteGuard,
        };
        assert!(matches!(e.on_touch(pg(0), 0x3008, true), Touch::Opened(_)));
        let n = ops.0.lock().unwrap().len();
        let plan = e.begin_submission(2, &[]);
        assert_eq!(plan.push.runs, vec![unit3]);
        e.arm(&plan);
        assert_eq!(ops.0.lock().unwrap().len(), n, "resting: not armed");
        // A submission that skips the hot runs pushes nothing, and keeps it.
        let plan = e.begin_submission_opts(2, &[], true, None);
        assert!(plan.push.runs.is_empty());
        e.arm(&plan);
        assert_eq!(ops.0.lock().unwrap().len(), n);
        // The next one pushes it again (a store meanwhile is in that push).
        let plan = e.begin_submission(3, &[]);
        assert_eq!(plan.push.runs, vec![unit3]);
        // Its rest is over: the push arms it, before its bytes are read.
        e.guards.set_card_rest_us(0);
        e.arm(&plan);
        assert_eq!(ops.0.lock().unwrap().last(), Some(&armed3));
        let plan = e.begin_submission(4, &[]);
        assert!(plan.push.runs.is_empty(), "armed: nothing more to push");
        e.arm(&plan);
        assert_eq!(e.guards.counters().write_faults, 1);
        assert!(matches!(e.on_touch(pg(0), 0x3010, true), Touch::Opened(_)));
        assert_eq!(e.guards.counters().write_faults, 2);
    }

    #[test]
    fn a_touch_of_a_claimed_page_fetches_through_the_backend_and_write_guards() {
        let (e, ops, runs) = guarded();
        back_page_0(&e);
        e.end_submission(&[Range::new(A, 0x40)], GpuEpoch([7, 0, 0]));
        assert_eq!(
            ops.0.lock().unwrap().last().map(|o| o.to),
            Some(Protect::NoAccess)
        );
        match e.on_touch(pg(0), 0x10, false) {
            Touch::Fetch(p) => {
                assert_eq!((p.fetch, p.after), (vec![pg(0)], GpuEpoch([7, 0, 0])))
            }
            t => panic!("{t:?}"),
        }
        assert_eq!(runs.lock().unwrap().len(), 1);
        assert_eq!(e.owners.owner(pg(0)), crate::own::Owner::Cpu);
        assert_eq!(e.guards.protection(pg(0)), Protect::WriteGuard);
        // Not guarded by us at all: passed on.
        assert_eq!(e.on_touch(pg(9), 0, true), Touch::NotOurs);
    }

    #[test]
    fn without_a_protector_nothing_is_guarded() {
        let e = engine();
        back_page_0(&e);
        assert_eq!(e.guards.counters().guarded_pages, 0);
        assert_eq!(e.on_touch(pg(0), 0, true), Touch::NotOurs);
    }

    #[test]
    fn a_dropped_section_is_forgotten_everywhere() {
        let e = engine();
        e.map(A, pg(3));
        e.begin_submission(1, &[Range::new(A, 4)]);
        e.backed(pg(3), Backing { block: 0, page: 3 });
        e.take_binds();
        e.end_submission(&[Range::new(A, 4)], GpuEpoch([1, 0, 0]));
        let gone = e.drop_section(SectionId(1));
        assert_eq!(gone, vec![(pg(3), Backing { block: 0, page: 3 })]);
        assert_eq!(e.owners.owner(pg(3)), crate::own::Owner::Cpu);
        assert_eq!(e.pages.phys_at(A), None);
    }

    #[test]
    fn a_dropped_sections_backing_reaches_the_backend_in_the_next_plan_once() {
        let e = engine();
        e.map(A, pg(3));
        e.begin_submission(1, &[Range::new(A, 4)]);
        e.backed(pg(3), Backing { block: 0, page: 3 });
        e.take_binds();
        e.drop_section(SectionId(1));
        let plan = e.begin_submission(2, &[]);
        assert_eq!(plan.free, vec![(pg(3), Backing { block: 0, page: 3 })]);
        assert_eq!(e.take_binds(), vec![Bind { va: A, to: None }]);
        assert!(e.begin_submission(3, &[]).free.is_empty());
    }

    /// An exact CPU write on a card-owned page, drained and pushed (the page
    /// is Mixed), then the copy-back of the page: the log no longer holds the
    /// write, and the copy-back still pushes it first (M2 review).
    fn mixed_page_0(e: &Engine) -> PhysRange {
        back_page_0(e);
        e.end_submission(&[Range::new(A, 0x40)], GpuEpoch([7, 0, 0]));
        e.record(Range::new(A + 0x100, 0x10), Producer::Hle);
        let plan = e.begin_submission(2, &[]);
        let run = PhysRange {
            page: pg(0),
            offset: 0x100,
            len: 0x10,
        };
        assert_eq!(plan.push.runs, vec![run]);
        assert!(matches!(e.owners.owner(pg(0)), crate::own::Owner::Mixed(_)));
        assert!(e.log.pending_on(&[pg(0)]).is_empty());
        run
    }

    #[test]
    fn a_copy_back_pushes_runs_already_drained_onto_a_mixed_page_first() {
        let (e, _, _) = guarded();
        let run = mixed_page_0(&e);
        match e.on_touch(pg(0), 0x10, false) {
            Touch::Fetch(p) => assert_eq!(p.push_first, vec![(run, true)]),
            t => panic!("{t:?}"),
        }
        // CPU-owned again: the next submission forgets the run.
        e.begin_submission(3, &[]);
        assert!(locked(&e.pushed).is_empty());
    }

    #[test]
    fn a_new_claim_drops_the_runs_pushed_before_it() {
        let (e, _, _) = guarded();
        mixed_page_0(&e);
        // The card writes the page again after the push: its bytes win.
        e.end_submission(&[Range::new(A, 0x40)], GpuEpoch([8, 0, 0]));
        match e.on_touch(pg(0), 0x10, false) {
            Touch::Fetch(p) => {
                assert!(p.push_first.is_empty(), "{p:?}");
                assert_eq!(p.after, GpuEpoch([8, 0, 0]));
            }
            t => panic!("{t:?}"),
        }
    }

    #[test]
    fn page_bytes_come_from_the_registered_source_in_order() {
        let e = engine();
        let mut seen = Vec::new();
        e.with_page_bytes(&[pg(1), pg(2)], &mut |b| seen = b.to_vec());
        assert_eq!(seen, vec![None, None]); // nothing registered yet
        /// Page `n` of section 1 at `base + n * PAGE`; other sections gone.
        struct Fake(usize);
        impl PageBytes for Fake {
            fn with(
                &self,
                pages: &[PhysPage],
                f: &mut dyn FnMut(&[Option<std::ptr::NonNull<u8>>]),
            ) {
                let v: Vec<_> = pages
                    .iter()
                    .map(|p| {
                        (p.section == SectionId(1)).then(|| {
                            std::ptr::NonNull::new(
                                (self.0 + p.page as usize * PAGE as usize) as *mut u8,
                            )
                            .unwrap()
                        })
                    })
                    .collect();
                f(&v)
            }
        }
        e.set_page_bytes(Box::new(Fake(0x10_0000)));
        let other = PhysPage {
            section: SectionId(2),
            page: 0,
        };
        e.with_page_bytes(&[pg(3), other, pg(0)], &mut |b| {
            seen = b.to_vec();
        });
        let at = |a: usize| std::ptr::NonNull::new(a as *mut u8);
        assert_eq!(seen, vec![at(0x13_0000), None, at(0x10_0000)]);
    }

    #[test]
    fn read_bytes_reads_class_a_in_place_and_class_b_through_page_bytes() {
        let e = engine();
        // Class A: a host buffer is its own title memory.
        let host: Vec<u64> = vec![0x1122_3344_5566_7788, 42];
        let at = host.as_ptr() as u64;
        e.edit_ranges(|t| {
            t.insert(
                Range::new(at, 16),
                Home {
                    class: Class::InPlace,
                    kind: Kind::PcCached,
                    arena: ArenaId(2),
                    offset: 0,
                },
            )
            .unwrap()
        });
        let mut out = [0u8; 8];
        assert!(e.read_bytes(at, &mut out));
        assert_eq!(u64::from_le_bytes(out), 0x1122_3344_5566_7788);
        assert!(!e.read_bytes(at + 12, &mut out), "leaves its home");
        assert!(!e.read_bytes(0x10, &mut out), "homeless");
        // Class B: page 1 of section 1 at A + PAGE, its bytes in `bytes`.
        struct Fake(usize);
        impl PageBytes for Fake {
            fn with(
                &self,
                pages: &[PhysPage],
                f: &mut dyn FnMut(&[Option<std::ptr::NonNull<u8>>]),
            ) {
                let v: Vec<_> = pages
                    .iter()
                    .map(|p| {
                        (p.section == SectionId(1) && p.page == 1)
                            .then(|| std::ptr::NonNull::new(self.0 as *mut u8).unwrap())
                    })
                    .collect();
                f(&v)
            }
        }
        let mut bytes = vec![0u8; PAGE as usize];
        bytes[0x18..0x20].copy_from_slice(&7u64.to_le_bytes());
        e.map(A + PAGE, pg(1));
        assert!(
            !e.read_bytes(A + PAGE + 0x18, &mut out),
            "no page bytes yet"
        );
        e.set_page_bytes(Box::new(Fake(bytes.as_mut_ptr() as usize)));
        assert!(e.read_bytes(A + PAGE + 0x18, &mut out));
        assert_eq!(u64::from_le_bytes(out), 7);
        assert!(!e.read_bytes(A + 2 * PAGE - 4, &mut out), "leaves its page");
        assert!(!e.read_bytes(A + 3 * PAGE, &mut out), "no page mapped");
        e.map(A + 4 * PAGE, pg(9));
        assert!(!e.read_bytes(A + 4 * PAGE, &mut out), "section gone");
        drop(bytes);
    }

    /// Neon 3.4: `drop_section` between `begin_submission` (the page is in
    /// `plan.back`) and `backed`. The backing of a page whose section is
    /// gone goes back to the backend; the page is not backed or guarded.
    #[test]
    fn a_backing_that_arrives_after_its_section_was_dropped_is_freed() {
        let (e, _, _) = guarded();
        e.map(A, pg(0));
        let plan = e.begin_submission(1, &[Range::new(A, 4)]);
        assert_eq!(plan.back, vec![pg(0)]);
        assert!(e.drop_section(SectionId(1)).is_empty()); // not backed yet
        let b = Backing { block: 0, page: 7 };
        e.backed(pg(0), b);
        e.arm(&plan);
        assert_eq!(e.pages.backing(pg(0)), None);
        assert_eq!(e.guards.counters().guarded_pages, 0);
        assert_eq!(e.begin_submission(2, &[]).free, vec![(pg(0), b)]);
        assert!(e.begin_submission(3, &[]).free.is_empty());
    }

    /// The dropped-section ids are kept for two submissions, no longer: a
    /// drop is caught by a `backed` in the submission it began in and in the
    /// next one, and the set is empty after two more `begin_submission`s.
    #[test]
    fn dropped_sections_are_remembered_for_two_submissions_only() {
        let (e, _, _) = guarded();
        e.map(A, pg(0));
        let plan = e.begin_submission(1, &[Range::new(A, 4)]);
        e.drop_section(SectionId(1));
        // A second submission starts before the page's backing is reported.
        e.begin_submission(2, &[]);
        let b = Backing { block: 0, page: 7 };
        e.backed(pg(0), b);
        e.arm(&plan);
        assert_eq!(e.pages.backing(pg(0)), None);
        assert_eq!(e.begin_submission(3, &[]).free, vec![(pg(0), b)]);
        // Not remembered after two more.
        e.begin_submission(4, &[]);
        let carry = locked(&e.carry);
        assert!(carry.dropped_now.is_empty() && carry.dropped_prev.is_empty());
    }

    /// Neon 3.4: a list's write to a page with no backing claims nothing
    /// (the copy-back would read the pool's zero page over CPU bytes).
    #[test]
    fn a_write_to_an_unbacked_page_is_not_claimed() {
        let (e, _, _) = guarded();
        e.map(A, pg(0));
        e.end_submission(&[Range::new(A, 0x40)], GpuEpoch([1, 0, 0]));
        assert_eq!(e.owners.owner(pg(0)), crate::own::Owner::Cpu);
        assert_eq!(e.guards.protection(pg(0)), crate::guard::Protect::Open);
        assert_eq!(e.guards.counters().guarded_pages, 0);
    }

    // ---- WP-M13: a backed page whose last bound address goes -----------------

    const B0: Backing = Backing { block: 0, page: 0 };

    /// A CPU-owned backed page whose only address is remapped to another page
    /// has no use for its backing (the title bytes are the truth): the
    /// backing comes back in the next plan's `free`, the page is unbacked and
    /// its guard is forgotten at every view, so a later naming re-backs it
    /// from the CPU's bytes.
    #[test]
    fn a_cpu_owned_orphans_backing_comes_back_in_a_later_plans_free() {
        let (e, ops, _) = guarded();
        back_page_0(&e);
        e.map(A, pg(1)); // the page's only address now shows another page
        let plan = e.begin_submission(2, &[]);
        assert_eq!(plan.free, vec![(pg(0), B0)]);
        assert_eq!(e.pages.backing(pg(0)), None);
        assert_eq!(e.guards.tracked(pg(0)), None);
        assert_eq!(
            ops.0.lock().unwrap().last(),
            Some(&GuardOp {
                page: pg(0),
                units: 0xFFFF,
                to: Protect::Open
            }),
            "the protector must apply the forgotten guard (views outside the window)"
        );
        assert!(e.pages.orphans().is_empty());
        // Mapped and named again later: backed again, nothing freed twice.
        e.map(A + PAGE, pg(0));
        let plan = e.begin_submission(3, &[Range::new(A + PAGE, 4)]);
        assert!(plan.free.is_empty());
        assert_eq!(plan.back, vec![pg(0)]);
    }

    /// `unmap` queues no bind: the address stays bound to the backing (its
    /// anchor). Mapping another page there takes the anchor away just as a
    /// remap does, though no alias of the page was shown there.
    #[test]
    fn an_unmapped_then_reused_address_orphans_too() {
        let (e, _, _) = guarded();
        back_page_0(&e);
        e.unmap(A);
        assert!(e.pages.orphans().is_empty(), "a ghost address is an anchor");
        e.map(A, pg(1));
        assert!(e.pages.orphans().is_empty());
        assert_eq!(e.begin_submission(2, &[]).free, vec![(pg(0), B0)]);
        assert_eq!(e.pages.backing(pg(0)), None);
    }

    /// A page that still has another address keeps its backing.
    #[test]
    fn a_remap_that_leaves_another_alias_gives_nothing_back() {
        let (e, _, _) = guarded();
        back_page_0(&e);
        e.map(A + PAGE, pg(0));
        e.take_binds();
        e.map(A, pg(1));
        let plan = e.begin_submission(2, &[]);
        assert!(plan.free.is_empty());
        assert_eq!(e.pages.backing(pg(0)), Some(B0));
        assert!(e.pages.orphans().is_empty());
    }

    /// The title unmaps the page's last address between `take_newly_named`
    /// and `backed`: the backing binds nowhere and would never be filled (no
    /// pool address), so it goes straight back and the page is not armed.
    #[test]
    fn a_page_backed_with_no_alias_is_given_back_at_once() {
        let (e, _, _) = guarded();
        e.map(A, pg(0));
        let plan = e.begin_submission(1, &[Range::new(A, 4)]);
        assert_eq!(plan.back, vec![pg(0)]);
        e.unmap(A);
        e.backed(pg(0), B0);
        e.arm(&plan);
        assert_eq!(e.pages.backing(pg(0)), None);
        assert_eq!(e.guards.counters().guarded_pages, 0);
        assert_eq!(e.begin_submission(2, &[]).free, vec![(pg(0), B0)]);
        assert!(e.begin_submission(3, &[]).free.is_empty());
    }

    /// The section goes before the next submission gave the orphan back:
    /// the backing is freed once, not by both paths.
    #[test]
    fn an_orphan_dropped_with_its_section_is_freed_once() {
        let (e, _, _) = guarded();
        back_page_0(&e);
        e.map(A, pg(1));
        assert_eq!(e.drop_section(SectionId(1)), vec![(pg(0), B0)]);
        assert_eq!(e.begin_submission(2, &[]).free, vec![(pg(0), B0)]);
        assert!(e.begin_submission(3, &[]).free.is_empty());
    }

    #[test]
    fn drop_pages_clears_tables_queues_zero_binds_and_leaves_siblings_untouched() {
        let (e, _, _) = guarded();
        let b1 = Backing { block: 0, page: 1 };
        let b2 = Backing { block: 0, page: 2 };
        e.map(A, pg(0));
        e.map(A + PAGE, pg(1));
        let plan = e.begin_submission(1, &[Range::new(A, 2 * PAGE)]);
        assert_eq!(plan.back, vec![pg(0), pg(1)]);
        e.backed_many(&[(pg(0), B0), (pg(1), b1)]);
        e.arm(&plan);
        e.take_binds();
        // Put both pages under GPU ownership (`NoAccess` guard + block hashes).
        e.end_submission(&[Range::new(A, 2 * PAGE)], GpuEpoch([5, 0, 0]));
        e.set_block_hashes(pg(0), vec![0xAAu32; 4].into());
        e.set_block_hashes(pg(1), vec![0xBBu32; 4].into());
        assert_eq!(
            e.owners.owner(pg(0)),
            crate::own::Owner::Gpu(GpuEpoch([5, 0, 0]))
        );
        assert_eq!(
            e.owners.owner(pg(1)),
            crate::own::Owner::Gpu(GpuEpoch([5, 0, 0]))
        );
        assert_eq!(
            e.guards.tracked(pg(0)),
            Some(crate::guard::Protect::NoAccess)
        );
        assert_eq!(
            e.guards.tracked(pg(1)),
            Some(crate::guard::Protect::NoAccess)
        );

        // Drop ONLY pg(0); sibling pg(1) in the same SectionId(1) must stay intact.
        let gone = e.drop_pages(&[(A, pg(0))]);
        assert_eq!(gone, vec![(pg(0), B0)]);
        assert_eq!(e.pages.phys_at(A), None);
        assert_eq!(e.pages.backing(pg(0)), None);
        assert_eq!(e.guards.tracked(pg(0)), None);
        assert_eq!(e.owners.owner(pg(0)), crate::own::Owner::Cpu);
        assert!(e.block_hashes(pg(0)).is_none());
        // Sibling pg(1) is completely untouched.
        assert_eq!(e.pages.phys_at(A + PAGE), Some(pg(1)));
        assert_eq!(e.pages.backing(pg(1)), Some(b1));
        assert_eq!(
            e.guards.tracked(pg(1)),
            Some(crate::guard::Protect::NoAccess)
        );
        assert_eq!(
            e.owners.owner(pg(1)),
            crate::own::Owner::Gpu(GpuEpoch([5, 0, 0]))
        );
        assert!(e.block_hashes(pg(1)).is_some());

        // Zero-bind is queued for A, and B0 is surfaced in the next plan's `free`.
        assert_eq!(e.take_binds(), vec![Bind { va: A, to: None }]);
        let plan2 = e.begin_submission(2, &[]);
        assert_eq!(plan2.free, vec![(pg(0), B0)]);
        assert!(e.begin_submission(3, &[]).free.is_empty());

        // Re-mapping the SAME (A, pg(0)) re-backs, binds, arms, and uploads cleanly.
        e.map(A, pg(0));
        let plan4 = e.begin_submission(4, &[Range::new(A, 64)]);
        assert_eq!(plan4.back, vec![pg(0)]);
        e.backed_many(&[(pg(0), b2)]);
        e.arm(&plan4);
        assert_eq!(e.pages.backing(pg(0)), Some(b2));
        assert_eq!(
            e.guards.tracked(pg(0)),
            Some(crate::guard::Protect::WriteGuard)
        );
        assert_eq!(
            e.take_binds(),
            vec![Bind {
                va: A,
                to: Some(b2)
            }]
        );
        // Write fault on the recycled page opens and schedules a push cleanly.
        assert!(matches!(e.on_touch(pg(0), 16, true), Touch::Opened(_)));
        let plan5 = e.begin_submission(5, &[Range::new(A, 64)]);
        assert!(
            plan5.push.runs.iter().any(|r| r.page == pg(0)),
            "recycled page must push dirty CPU writes cleanly"
        );
    }

    #[test]
    fn drop_pages_rejects_stale_backed_many_and_allows_fresh_remap() {
        let (e, _, _) = guarded();
        let b1 = Backing { block: 0, page: 1 };
        let b2 = Backing { block: 0, page: 2 };
        e.map(A, pg(0));
        e.map(A + PAGE, pg(1));
        let plan1 = e.begin_submission(1, &[Range::new(A, 2 * PAGE)]);
        assert_eq!(plan1.back, vec![pg(0), pg(1)]);

        // Drop pg(0) BEFORE plan1's `backed_many` lands; even if pg(0) is
        // immediately re-mapped before `backed_many`, plan1's stale backing
        // must still be rejected while sibling pg(1) succeeds.
        assert!(e.drop_pages(&[(A, pg(0))]).is_empty());
        e.map(A, pg(0));
        e.backed_many(&[(pg(0), B0), (pg(1), b1)]);
        e.arm(&plan1);
        assert_eq!(e.pages.backing(pg(0)), None);
        assert_eq!(e.pages.backing(pg(1)), Some(b1));

        // The next submission returns the rejected B0 in `free` AND backs the
        // freshly re-mapped pg(0) cleanly even though pg(0) is in
        // `dropped_pages_prev`.
        let plan2 = e.begin_submission(2, &[Range::new(A, 4)]);
        assert_eq!(plan2.free, vec![(pg(0), B0)]);
        assert_eq!(plan2.back, vec![pg(0)]);
        e.backed_many(&[(pg(0), b2)]);
        e.arm(&plan2);
        assert_eq!(e.pages.backing(pg(0)), Some(b2));
        assert_eq!(
            e.guards.tracked(pg(0)),
            Some(crate::guard::Protect::WriteGuard)
        );
    }

    #[test]
    fn drop_pages_clears_hot_final_and_watch_state() {
        let (e, _, _) = guarded();
        let b1 = Backing { block: 0, page: 1 };
        e.map(A, pg(0));
        e.map(A + PAGE, pg(1));
        let _w = e.watch_cpu(Range::new(A, 2 * PAGE));
        let plan = e.begin_submission(1, &[Range::new(A, 2 * PAGE)]);
        e.backed_many(&[(pg(0), B0), (pg(1), b1)]);
        e.arm(&plan);
        e.take_binds();
        // Repeatedly fault unit 0 of pg(0) across frames so it becomes hot,
        // and mark unit 1 final.
        for f in 2..=8 {
            let _ = e.on_touch(pg(0), 0, true);
            let p = e.begin_submission(f, &[Range::new(A, 2 * PAGE)]);
            e.arm(&p);
        }
        assert!(
            e.guards.counters().hot_units > 0,
            "pg(0) unit 0 should be hot before drop_pages"
        );
        // Drop pg(0): hot units, carry.hot, armed, watch link, and backing all clear.
        assert_eq!(e.drop_pages(&[(A, pg(0))]), vec![(pg(0), B0)]);
        assert_eq!(e.guards.counters().hot_units, 0);
        assert_eq!(e.guards.tracked(pg(0)), None);
        assert_eq!(e.guards.armed_mask(pg(0)), 0);
        assert_eq!(e.guards.final_masks(&[pg(0)]), vec![0]);
        assert!(locked(&e.carry).hot.iter().all(|r| r.page != pg(0)));
        // Sibling pg(1) remains backed and write-guarded.
        assert_eq!(e.pages.backing(pg(1)), Some(b1));
        assert_eq!(
            e.guards.tracked(pg(1)),
            Some(crate::guard::Protect::WriteGuard)
        );
    }

    /// A card-owned page's bytes live only in its backing: when its last
    /// address is remapped the backing stays, owned by the card, and stays
    /// reachable (an address bound to it), so a later copy-back, push or
    /// alias finds it. The submission must not hand it back.
    #[test]
    fn a_card_owned_orphan_stays_backed_and_reachable() {
        let (e, _, _) = guarded();
        back_page_0(&e);
        // The whole page (a claim of `+0, 0x40` owns unit 0 only, W41-2).
        e.end_submission(&[Range::new(A, PAGE)], GpuEpoch([7, 0, 0]));
        e.map(A, pg(1));
        assert!(e.pages.orphans().is_empty(), "{:?}", e.pages.orphans());
        let plan = e.begin_submission(2, &[]);
        assert!(plan.free.is_empty(), "the card's bytes must not be freed");
        assert_eq!(e.pages.backing(pg(0)), Some(B0));
        assert_eq!(
            e.owners.owner(pg(0)),
            crate::own::Owner::Gpu(GpuEpoch([7, 0, 0]))
        );
        // Still guarded no-access at every view: a touch fetches it.
        assert_eq!(e.guards.protection(pg(0)), Protect::NoAccess);
    }

    /// A card-owned orphan stays parked while the card owns it, is taken back
    /// once a reader fetched it (the CPU bytes are then the truth), and goes
    /// back to a real address, unparked, if the title maps it again first.
    #[test]
    fn a_parked_card_page_is_given_back_after_a_fetch_or_unparked_by_a_map() {
        let (e, _, _) = guarded();
        back_page_0(&e);
        e.end_submission(&[Range::new(A, 0x40)], GpuEpoch([7, 0, 0]));
        e.map(A, pg(1));
        assert_eq!(e.pages.counters().parked, 1);
        assert!(e.begin_submission(2, &[]).free.is_empty());
        // The title maps it again before anyone fetched it: unparked.
        e.map(A + PAGE, pg(0));
        let c = e.pages.counters();
        assert_eq!((c.parked, c.parked_peak), (0, 1));
        assert!(e.begin_submission(3, &[]).free.is_empty());
        // Lose the address again, then a reader fetches the page by its
        // physical page: CPU-owned, so the next submission takes it back.
        e.map(A + PAGE, pg(1));
        assert_eq!(e.pages.counters().parked, 1);
        let whole = PhysRange {
            page: pg(0),
            offset: 0,
            len: PAGE as u32,
        };
        let plan = e.owners.acquire_for_cpu(&[whole], false, &e.log);
        assert_eq!(plan.fetch, vec![pg(0)]);
        assert!(e.begin_submission(4, &[]).free.is_empty(), "mid-fetch");
        e.owners.finish_cpu_acquire(&plan.fetch);
        assert_eq!(e.begin_submission(5, &[]).free, vec![(pg(0), B0)]);
        assert_eq!(e.pages.counters().parked, 0);
        assert!(e.pages.orphans().is_empty());
    }

    /// CPU writes to a page that is being given back are not pushed (the
    /// backing is gone) and are not guarded again by `arm`.
    #[test]
    fn a_write_to_a_page_being_given_back_is_neither_pushed_nor_guarded() {
        let (e, _, _) = guarded();
        back_page_0(&e);
        e.map(A, pg(1));
        e.record_phys(
            &[PhysRange {
                page: pg(0),
                offset: 0x100,
                len: 0x10,
            }],
            Producer::Hle,
        );
        let plan = e.begin_submission(2, &[]);
        assert!(plan.push.runs.is_empty(), "{:?}", plan.push.runs);
        assert_eq!(plan.free, vec![(pg(0), B0)]);
        e.arm(&plan);
        assert_eq!(e.guards.counters().guarded_pages, 0);
        assert_eq!(e.guards.tracked(pg(0)), None);
    }

    /// The parking pages are outside the window: a map there is ignored and
    /// no write resolves to one.
    #[test]
    fn nothing_resolves_to_a_parking_page() {
        let e = engine();
        back_page_0(&e);
        e.map(A, pg(1));
        let park = e.pages.parking();
        assert_eq!(park.start, POOL.end);
        assert!(e.pages.phys_at(park.start).is_none());
        assert_eq!(e.map(park.start, pg(0)), None);
        assert_eq!(e.pages.resolve(park), vec![]);
        assert!(e.ranges().lookup(park.start).is_none());
    }

    #[test]
    fn a_new_view_is_protected_under_the_engines_lock() {
        let e = engine();
        let mut seen = None;
        e.with_protection(pg(5), |p, _| seen = Some(p));
        // Never tracked: any protection on a view of it is the title's own.
        assert_eq!(seen, Some(None));
        e.guards.claimed(&[pg(5)]);
        e.with_protection(pg(5), |p, _| seen = Some(p));
        assert_eq!(seen, Some(Some(crate::guard::Protect::NoAccess)));
    }

    /// Neon 3.6: the handler's `Touch::Failed` answer.
    #[test]
    fn giving_up_a_page_opens_it_in_the_table_and_at_the_protector() {
        let (e, ops, _) = guarded();
        back_page_0(&e);
        e.end_submission(&[Range::new(A, PAGE)], GpuEpoch([7, 0, 0]));
        assert_eq!(e.guards.protection(pg(0)), Protect::NoAccess);
        e.give_up(pg(0));
        assert_eq!(
            ops.0.lock().unwrap().last(),
            Some(&GuardOp {
                page: pg(0),
                units: 0xFFFF,
                to: Protect::Open
            })
        );
        assert_eq!(e.guards.tracked(pg(0)), None);
        assert_eq!(e.guards.counters().guarded_pages, 0);
        // Nothing of ours any more: a touch is passed on.
        assert_eq!(e.on_touch(pg(0), 0, true), Touch::NotOurs);
    }

    /// Page 0 of section 1: a host buffer, and a copy-back that lands 9 in it.
    struct Landing(Arc<Mutex<Vec<u8>>>, Arc<Mutex<u32>>);
    impl CopyBackExec for Landing {
        fn copy_back(&self, _: &CopyBackPlan) -> bool {
            self.0.lock().unwrap()[0x18..0x20].copy_from_slice(&9u64.to_le_bytes());
            *self.1.lock().unwrap() += 1;
            true
        }
    }
    struct Host(Arc<Mutex<Vec<u8>>>);
    impl PageBytes for Host {
        fn with(&self, pages: &[PhysPage], f: &mut dyn FnMut(&[Option<std::ptr::NonNull<u8>>])) {
            let bytes = self.0.lock().unwrap();
            let at = std::ptr::NonNull::new(bytes.as_ptr() as *mut u8);
            let v: Vec<_> = pages
                .iter()
                .map(|p| if *p == pg(0) { at } else { None })
                .collect();
            f(&v)
        }
    }

    /// The final class end to end (`final_class.rs`): a kernel write over
    /// whole units ends, its push makes them final (no re-arm), a store the
    /// guards cannot see changes one, and the verifier reports it, re-arms
    /// it and pushes it.
    #[test]
    fn final_units_skip_the_rearm_and_the_verifier_catches_a_store() {
        let e = engine();
        let log = Arc::new(Log::default());
        e.set_protector(Box::new(P(log.clone())));
        let bytes = Arc::new(Mutex::new(vec![0u8; PAGE as usize]));
        e.set_page_bytes(Box::new(Host(bytes.clone())));
        back_page_0(&e);
        // The kernel streams units 0 and 1.
        let w = e.kernel_will_write(Range::new(A, 2 * u64::from(UNIT)));
        bytes.lock().unwrap()[..0x2000].fill(0x5a);
        e.kernel_wrote(w);
        assert_eq!(e.mark_final(Range::new(A, 2 * u64::from(UNIT))), 2);
        let before = log.0.lock().unwrap().len();
        let plan = e.begin_submission(2, &[]);
        assert!(!plan.push.runs.is_empty(), "the streamed bytes are pushed");
        e.arm(&plan);
        assert_eq!(
            log.0.lock().unwrap().len(),
            before,
            "final units are not re-armed"
        );
        assert_eq!(e.guards.final_masks(&[pg(0)]), vec![0b11]);
        e.check_final();
        assert_eq!(e.take_final_violations().0, vec![]);
        // Unchanged bytes: still fine at the next comparison.
        e.check_final();
        let (v, compared, n) = e.take_final_violations();
        assert!(v.is_empty());
        assert_eq!(
            (compared, n),
            (4, 0),
            "totals: two comparisons of two units"
        );
        // A store into unit 1 that no guard sees: a suspect at the first
        // comparison, a violation at the second.
        bytes.lock().unwrap()[0x1010] = 1;
        e.check_final();
        assert_eq!(e.take_final_violations().2, 0);
        e.check_final();
        let (v, _, n) = e.take_final_violations();
        assert_eq!(n, 1);
        assert_eq!(v.len(), 1);
        assert_eq!(
            (v[0].page, v[0].unit, v[0].va),
            (pg(0), 1, Some(A + 0x1000))
        );
        let o = v[0].origin.expect("the write that made it final");
        assert_eq!(
            (o.source, o.va, o.len),
            (crate::final_class::Source::Other, A, 0x2000)
        );
        assert_eq!((v[0].age, v[0].page_final), (4, 0b11));
        // Back on the guarded path: armed, and its bytes pushed next time.
        assert_eq!(e.guards.final_masks(&[pg(0)]), vec![0b01]);
        assert_eq!(
            log.0.lock().unwrap().last(),
            Some(&GuardOp {
                page: pg(0),
                units: 0b10,
                to: Protect::WriteGuard
            })
        );
        let plan = e.begin_submission(3, &[]);
        assert!(
            plan.push
                .runs
                .iter()
                .any(|r| r.page == pg(0) && r.offset <= 0x1010 && 0x1010 < r.offset + r.len),
            "the changed unit is pushed: {:?}",
            plan.push.runs
        );
    }

    /// Run 1625's one violation, the false kind: a DirectStorage write
    /// through xmem's view (recorded, no kernel open) over a final unit ends
    /// its generation, so the verifier never takes it for a title store.
    #[test]
    fn a_recorded_write_over_a_final_unit_is_no_violation() {
        let e = engine();
        e.set_protector(Box::new(P(Arc::new(Log::default()))));
        let bytes = Arc::new(Mutex::new(vec![0u8; PAGE as usize]));
        e.set_page_bytes(Box::new(Host(bytes.clone())));
        back_page_0(&e);
        let w = crate::final_class::with_source(crate::final_class::Source::ReadFile, || {
            e.kernel_will_write(Range::new(A, 2 * u64::from(UNIT)))
        });
        assert_eq!(w.source(), crate::final_class::Source::ReadFile);
        bytes.lock().unwrap()[..0x2000].fill(0x5a);
        e.kernel_wrote(w);
        e.mark_final(Range::new(A, 2 * u64::from(UNIT)));
        e.arm(&e.begin_submission(2, &[]));
        e.check_final();
        assert_eq!(e.guards.final_masks(&[pg(0)]), vec![0b11]);
        // DirectStorage rewrites unit 0 through its own view.
        bytes.lock().unwrap()[0x100] = 7;
        e.record_phys(
            &[PhysRange {
                page: pg(0),
                offset: 0,
                len: 0x200,
            }],
            Producer::DirectStorage,
        );
        assert_eq!(e.guards.final_masks(&[pg(0)]), vec![0b10]);
        for _ in 0..3 {
            e.check_final();
        }
        let (v, compared, n) = e.take_final_violations();
        assert!(v.is_empty(), "{v:?}");
        assert_eq!(n, 0);
        assert!(compared >= 3);
        // A map or a guard record ends nothing.
        e.record_phys(
            &[PhysRange {
                page: pg(0),
                offset: 0x1000,
                len: 0x1000,
            }],
            Producer::XmemMap,
        );
        assert_eq!(e.guards.final_masks(&[pg(0)]), vec![0b10]);
        assert!(
            e.final_sources().contains("other="),
            "{}",
            e.final_sources()
        );
    }

    /// Run 1626's three violations: a DirectStorage write through xmem's
    /// view lands over final units, and its record comes only at the
    /// batched notify (`VICTORY_VK_DS_BATCH_NOTIFY`, up to ~50 ms later:
    /// two or more verifier rounds). Announced before its bytes land
    /// (`will_write_phys`), it is no violation; the same write unannounced
    /// is one (the bug).
    #[test]
    fn a_view_write_told_late_is_no_violation_when_announced() {
        let e = engine();
        e.set_protector(Box::new(P(Arc::new(Log::default()))));
        let bytes = Arc::new(Mutex::new(vec![0u8; PAGE as usize]));
        e.set_page_bytes(Box::new(Host(bytes.clone())));
        back_page_0(&e);
        let w = crate::final_class::with_source(crate::final_class::Source::DirectStorage, || {
            e.kernel_will_write(Range::new(A, 4 * u64::from(UNIT)))
        });
        bytes.lock().unwrap()[..0x4000].fill(0x5a);
        e.kernel_wrote(w);
        e.mark_final(Range::new(A, 4 * u64::from(UNIT)));
        e.arm(&e.begin_submission(2, &[]));
        e.check_final();
        assert_eq!(e.guards.final_masks(&[pg(0)]), vec![0b1111]);
        // Announced: units 0 and 1 (128 bytes into unit 0 on) leave the
        // class before the bytes change.
        let view = [PhysRange {
            page: pg(0),
            offset: 0x80,
            len: 0x2000 - 0x80,
        }];
        assert_eq!(e.will_write_phys(&view), 2);
        assert_eq!(e.guards.final_masks(&[pg(0)]), vec![0b1100]);
        bytes.lock().unwrap()[0x80..0x2000].fill(0x33);
        // Unannounced (the old path): unit 3 changes the same way.
        bytes.lock().unwrap()[0x3000..0x4000].fill(0x44);
        // Rounds pass before the batched notify.
        for _ in 0..3 {
            e.check_final();
        }
        let (v, _, n) = e.take_final_violations();
        assert_eq!(n, 1, "only the unannounced unit: {v:?}");
        assert_eq!((v[0].page, v[0].unit), (pg(0), 3));
        // The notify, late: nothing final left to end, and the bytes are
        // pushed.
        e.record_phys(&view, Producer::DirectStorage);
        let plan = e.begin_submission(3, &[]);
        assert!(
            plan.push
                .runs
                .iter()
                .any(|r| r.page == pg(0) && r.offset <= 0x1000 && 0x1000 < r.offset + r.len),
            "{:?}",
            plan.push.runs
        );
        assert_eq!(e.guards.counters().final_view_ended, 2);
    }

    #[test]
    fn read_for_wait_fetches_a_claimed_page_before_it_reads() {
        let e = engine();
        e.set_protector(Box::new(P(Arc::new(Log::default()))));
        let bytes = Arc::new(Mutex::new(vec![0u8; PAGE as usize]));
        bytes.lock().unwrap()[0x18..0x20].copy_from_slice(&1u64.to_le_bytes());
        e.set_page_bytes(Box::new(Host(bytes.clone())));
        back_page_0(&e);
        e.end_submission(&[Range::new(A, 0x40)], GpuEpoch([7, 0, 0]));
        let mut out = [0u8; 8];
        // No copy-back registered: false, and the page is still the card's.
        assert!(!e.read_for_wait(A + 0x18, &mut out));
        assert!(crate::copy::card_owned(e.owners.owner(pg(0))));
        let ran = Arc::new(Mutex::new(0));
        e.set_copy_back(Box::new(Landing(bytes, ran.clone())));
        // The non-blocking read sees what is there; the waiting one fetches.
        assert!(e.read_bytes(A + 0x18, &mut out));
        assert_eq!(u64::from_le_bytes(out), 1);
        assert!(e.read_for_wait(A + 0x18, &mut out));
        assert_eq!(u64::from_le_bytes(out), 9);
        assert_eq!(*ran.lock().unwrap(), 1);
        assert_eq!(e.owners.owner(pg(0)), crate::own::Owner::Cpu);
        assert_eq!(e.guards.protection(pg(0)), Protect::WriteGuard);
        // CPU-owned now: no second copy-back.
        assert!(e.read_for_wait(A + 0x18, &mut out));
        assert_eq!(*ran.lock().unwrap(), 1);
        // Where read_bytes says no, so does it.
        assert!(!e.read_for_wait(A + PAGE - 4, &mut out));
        assert!(!e.read_for_wait(0x10, &mut out));
    }
}

/// Model-checked tests (loom, t3 only; see `crate::sync`).
#[cfg(all(test, loom))]
mod loom_tests {
    use super::*;
    use crate::guard::Protect;
    use crate::sync::thread;
    use crate::{ArenaId, Class, Home, Kind};

    const A: u64 = 1 << 34;
    const PG: PhysPage = PhysPage {
        section: SectionId(1),
        page: 0,
    };

    /// The OS side, faked: each unit's protection after every op, in the
    /// order the protector was called.
    #[derive(Default)]
    struct Os(Mutex<[Option<Protect>; 16]>);
    struct P(Arc<Os>);
    impl Protector for P {
        fn protect(&self, ops: &[GuardOp]) {
            let mut units = locked(&self.0.0);
            for op in ops.iter().filter(|o| o.page == PG) {
                for (i, u) in units.iter_mut().enumerate() {
                    if op.units & (1 << i) != 0 {
                        *u = Some(op.to);
                    }
                }
            }
        }
    }
    struct C;
    impl CopyBackExec for C {
        fn copy_back(&self, _: &CopyBackPlan) -> bool {
            true
        }
    }

    /// One page at `A`, named, backed and armed (write-guarded).
    fn armed() -> (Arc<Engine>, Arc<Os>) {
        let e = Arc::new(Engine::new(Range::new(A, PAGE)));
        e.edit_ranges(|t| {
            t.insert(
                Range::new(A, PAGE),
                Home {
                    class: Class::Section,
                    kind: Kind::CardOnly,
                    arena: ArenaId(1),
                    offset: 0,
                },
            )
            .unwrap()
        });
        let os = Arc::new(Os::default());
        e.set_protector(Box::new(P(os.clone())));
        e.set_copy_back(Box::new(C));
        e.map(A, PG);
        let plan = e.begin_submission(1, &[Range::new(A, 4)]);
        e.backed(PG, Backing { block: 0, page: 0 });
        e.arm(&plan);
        (e, os)
    }

    /// The safety property: a card-owned page is no-access at every unit on
    /// the OS side, and a CPU-owned one has no no-access unit left.
    fn consistent(e: &Engine, os: &Os) {
        let units = *locked(&os.0);
        if crate::copy::card_owned(e.owners.owner(PG)) {
            assert!(
                units.iter().all(|u| *u == Some(Protect::NoAccess)),
                "card-owned page readable at the OS: {units:?}"
            );
        } else {
            assert!(
                units.iter().all(|u| *u != Some(Protect::NoAccess)),
                "CPU-owned page left no-access: {units:?}"
            );
        }
    }

    /// A store fault racing a claim: whichever lands last, the OS side
    /// matches the tables (without the engine's protect lock, the fault's
    /// "open" can land after the claim's "no access").
    #[test]
    fn loom_a_store_fault_racing_a_claim_leaves_the_os_consistent() {
        loom::model(|| {
            let (e, os) = armed();
            let toucher = {
                let e = e.clone();
                thread::spawn(move || {
                    e.on_touch(PG, 0x10, true);
                })
            };
            e.end_submission(&[Range::new(A, 4)], GpuEpoch([1, 0, 0]));
            toucher.join().unwrap();
            consistent(&e, &os);
        });
    }

    /// A fetch racing a second claim: the page ends either fetched (CPU-owned,
    /// write-guarded) or claimed again (no access), never a mix.
    #[test]
    fn loom_a_fetch_racing_a_second_claim_leaves_the_os_consistent() {
        loom::model(|| {
            let (e, os) = armed();
            e.end_submission(&[Range::new(A, 4)], GpuEpoch([1, 0, 0]));
            let toucher = {
                let e = e.clone();
                thread::spawn(move || {
                    e.on_touch(PG, 0x10, false);
                })
            };
            e.end_submission(&[Range::new(A, 4)], GpuEpoch([2, 0, 0]));
            toucher.join().unwrap();
            consistent(&e, &os);
        });
    }

    /// A drain racing a CPU reader on a card-owned page with an exact CPU
    /// write logged: the reader's copy-back pushes the write first whether
    /// the reader ran before the drain (the log has it) or after (the engine
    /// keeps it), never between the two (M2 review: `pending_on` can't see
    /// what a drain holds).
    #[test]
    fn loom_a_drain_racing_a_reader_keeps_the_write_in_push_first() {
        loom::model(|| {
            let (e, _os) = armed();
            e.end_submission(&[Range::new(A, 4)], GpuEpoch([1, 0, 0]));
            e.record(Range::new(A + 0x100, 0x10), Producer::Hle);
            let reader = {
                let e = e.clone();
                thread::spawn(move || e.acquire_for_cpu(Range::new(A, 4), false))
            };
            let plan = e.begin_submission(2, &[]);
            let c = reader.join().unwrap();
            let run = PhysRange {
                page: PG,
                offset: 0x100,
                len: 0x10,
            };
            assert_eq!(c.fetch, vec![PG]);
            assert!(c.push_first.contains(&(run, true)), "{c:?} {plan:?}");
        });
    }

    /// Neon 3.4: a section dropped while the submitting thread has the page
    /// in `plan.back` and is about to report its backing. Whichever order
    /// they land in, the page ends unbacked and the backing is handed back
    /// exactly once.
    #[test]
    fn loom_drop_section_racing_backed_hands_the_backing_back_once() {
        loom::model(|| {
            let e = Arc::new(Engine::new(Range::new(A, PAGE)));
            e.edit_ranges(|t| {
                t.insert(
                    Range::new(A, PAGE),
                    Home {
                        class: Class::Section,
                        kind: Kind::CardOnly,
                        arena: ArenaId(1),
                        offset: 0,
                    },
                )
                .unwrap()
            });
            e.map(A, PG);
            let plan = e.begin_submission(1, &[Range::new(A, 4)]);
            assert_eq!(plan.back, vec![PG]);
            let b = Backing { block: 0, page: 0 };
            let dropper = {
                let e = e.clone();
                thread::spawn(move || {
                    e.drop_section(SectionId(1));
                })
            };
            e.backed(PG, b);
            dropper.join().unwrap();
            assert_eq!(e.pages.backing(PG), None);
            let free = e.begin_submission(2, &[]).free;
            assert_eq!(free, vec![(PG, b)]);
            assert!(e.begin_submission(3, &[]).free.is_empty());
        });
    }

    /// WP-M13: the title remaps the page's only address while the submitting
    /// thread ends a submission that writes it and begins the next one.
    /// Whatever the order: no backed page is left without a bound address;
    /// and either the claim landed first (the page is card-owned, backed and
    /// not freed) or the remap did (the claim found another page there, the
    /// page is CPU-owned and its backing was handed back, exactly once).
    #[test]
    fn loom_a_remap_racing_a_claim_and_the_next_begin_never_loses_the_page() {
        loom::model(|| {
            let (e, _os) = armed();
            let other = PhysPage {
                section: SectionId(1),
                page: 1,
            };
            let remapper = {
                let e = e.clone();
                thread::spawn(move || {
                    e.map(A, other);
                })
            };
            e.end_submission(&[Range::new(A, 4)], GpuEpoch([1, 0, 0]));
            let mut freed = e.begin_submission(2, &[]).free;
            remapper.join().unwrap();
            freed.extend(e.begin_submission(3, &[]).free);
            let b = Backing { block: 0, page: 0 };
            assert!(
                e.pages.orphans().is_empty(),
                "a backed page with no address"
            );
            match e.pages.backing(PG) {
                Some(_) => {
                    assert!(freed.is_empty(), "freed but still backed: {freed:?}");
                    assert!(
                        crate::copy::card_owned(e.owners.owner(PG)),
                        "a CPU-owned orphan kept its backing"
                    );
                }
                None => {
                    assert_eq!(freed, vec![(PG, b)], "freed other than once");
                    assert_eq!(e.owners.owner(PG), crate::own::Owner::Cpu);
                }
            }
        });
    }

    /// WP-M13: a parked CPU-owned page is mapped again while the submission
    /// gives it back. Whichever lands first, the page ends either backed with
    /// its address (not freed) or unbacked with its backing handed back
    /// exactly once; never backed without an address.
    #[test]
    fn loom_a_map_racing_the_give_back_of_a_parked_page_keeps_it_consistent() {
        loom::model(|| {
            let (e, _os) = armed();
            let other = PhysPage {
                section: SectionId(1),
                page: 1,
            };
            e.map(A, other); // the page is parked, CPU-owned
            let mapper = {
                let e = e.clone();
                thread::spawn(move || {
                    e.map(A, PG);
                })
            };
            let mut freed = e.begin_submission(2, &[]).free;
            mapper.join().unwrap();
            freed.extend(e.begin_submission(3, &[]).free);
            let b = Backing { block: 0, page: 0 };
            assert!(e.pages.orphans().is_empty());
            match e.pages.backing(PG) {
                Some(_) => {
                    assert!(freed.is_empty(), "freed but backed: {freed:?}");
                    assert_eq!(e.pages.phys_at(A), Some(PG));
                    assert_eq!(e.pages.counters().parked, 0);
                }
                None => assert_eq!(freed, vec![(PG, b)], "freed other than once"),
            }
        });
    }

    /// Snapshots: an edit racing a reader on another thread; the reader sees
    /// the old or the new table, and its next call sees the new one.
    #[test]
    fn loom_a_reader_sees_the_new_table_after_an_edit() {
        loom::model(|| {
            let e = Arc::new(Engine::new(Range::new(A, PAGE)));
            let reader = {
                let e = e.clone();
                thread::spawn(move || {
                    let _ = e.ranges().lookup(0x1000);
                    e.clone()
                })
            };
            e.edit_ranges(|t| {
                t.insert(
                    Range::new(0, 0x10_000),
                    Home {
                        class: Class::InPlace,
                        kind: Kind::PcCached,
                        arena: ArenaId(2),
                        offset: 0,
                    },
                )
                .unwrap()
            });
            let e2 = reader.join().unwrap();
            assert!(e2.ranges().lookup(0x1000).is_some());
        });
    }
}
