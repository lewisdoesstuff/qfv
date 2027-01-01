//! The CPU's touches of backed class B pages: write guards and
//! fetch-before-touch (S6, owner vk-mem; package WP-M6). **Policy only:**
//! which pages to protect, how, and what a fault means. xmem (victory-hle)
//! protects every CPU view of a physical page (it alone knows them all,
//! the 0x4 aliases included) and routes faults here. The backend does the
//! copy-back work (S9) through [`CopyBackExec`].
//!
//! **Why guards, not hooks only** (evidence, `vk/mem-guards-2026-12-02.md`):
//! the pool's title stores through the 0x4 alias are ~193 blocks a frame
//! from 38–43 sites (run 910); known non-title writers tell 68.9% of the
//! pool's re-taken bytes and guards the rest (run 1023); the 0x2404 hook
//! spec (10 sites) is unbuilt. Hooks stay the preferred source: a hooked
//! extent is exempt once its coverage check reads ~100%.
//!
//! **What is guarded.** Only **backed** pages: a page the card never named
//! is CPU memory and costs nothing (the D3D12 path guarded every copy).
//! - CPU-owned backed page: **write guard** (read-only) per 4 KiB unit. A
//!   write faults once, is logged as `Producer::Guard` for that unit, and
//!   the unit opens until it is pushed (re-armed at the submission that
//!   pushes it).
//! - Card-owned page: **no access**. Any touch faults into a fetch
//!   (copy-back), after which the page is CPU-owned and write-guarded.
//!
//! **Faults must not be per frame** (run 661: ~330 faults a frame at ~32 µs
//! = ~11 ms on title threads). Two rules:
//! - **Hot units stay open:** a unit that faulted in at least
//!   [`HOT_HITS`] of the last [`HOT_WINDOW`] submissions is not re-armed;
//!   it is pushed every submission, and re-armed once in [`HOT_RECHECK`]
//!   submissions to see whether it is still hot.
//! - **Same-value stores push nothing:** a unit's pushed bytes are hashed;
//!   a push whose hash matches the last one is dropped (run 910: ~95% of
//!   the pool's title-store bytes are unchanged).
//!
//! The fault path takes only this table's lock (never the page table's or
//! the log's buffer locks of other threads), never allocates on the open
//! path, and never waits on the submitting thread except for a fetch.
//!
//! # How the table works (WP-M6)
//!
//! One `Mutex` over a map of `PageGuard`s by page (`guard/map.rs`). A page
//! entry exists once the page was backed, claimed, or had a push hashed; `Open` entries
//! (hashes only) are not guarded and answer `NotOurs`. Within a
//! `WriteGuard` page every unit is either *armed* (write-guarded) or open
//! (written since the last arm, waiting for its push), so one `armed` mask
//! is the whole state of the page; `hot` units are open and stay open.
//!
//! - **A submission** is one [`GuardTable::after_push`] call. Faults carry
//!   the number of the submission they happened in (`sub`, counted by
//!   `after_push`); each page keeps the fault bits of the last
//!   [`HOT_WINDOW`] submissions, rolled forward lazily when the page is
//!   next touched (no per-page work per submission).
//! - **Hot:** evaluated for an open unit when it is pushed (the log's
//!   `Guard` entry for it comes back as a pushed run). Hot units are
//!   aged by `after_push`: at [`HOT_RECHECK`] submissions after becoming
//!   hot the unit is re-armed and marked *probing*; at the next
//!   `after_push` it stays hot if it faulted in between (it is open
//!   again) and cools if not.
//! - **Same-value filter:** [`GuardTable::changed`] keeps one 64-bit hash
//!   per whole unit pushed through it. A page's hashes are dropped when
//!   the card claims it (the card may write it), when it is backed again,
//!   when it is forgotten, and for a unit a partial push touches (the
//!   card's bytes are then neither the old nor the new whole unit).
//!   Hashing runs outside the lock.
//!
//! Counters are exact: they change under the same lock as the state.

use crate::fxhash::{SwitchHashMap as HashMap, SwitchHashSet as HashSet};
use map::GuardMap;

use crate::ceiling::{AtCeiling, at_ceiling};
use crate::sync::{Mutex, MutexGuard, PoisonError};

use crate::final_class::FinalUnits;
use crate::own::CopyBackPlan;
use crate::{PhysPage, PhysRange, Range, TextureId};

pub(crate) mod arm_walk;
#[cfg(all(test, not(loom)))]
mod arm_walk_tests;
#[cfg(test)]
mod hot_pf_tests;
mod map;
pub(crate) mod own_write;
mod watch;
pub use own_write::{OwnWrites, take_own_counts};
#[cfg(test)]
pub(crate) use watch::set_tex_card_whole_page;
pub use watch::{CpuWatchCounters, TexSourceCounters, set_watch_whole_page_for_tests};
pub(crate) use watch::{DueArm, cpu_watch_fast_empty_on};

/// The guard unit (the OS page).
pub const UNIT: u32 = 0x1000;
/// Units per 64 KiB physical page.
pub const UNITS: u32 = (crate::PAGE as u32) / UNIT;
/// A unit faulting in this many of the last [`HOT_WINDOW`] submissions is hot.
/// 2 of 6 since main 12-04 (run 1298: 78% of ~2,900 faults a frame were
/// repeats under 3 of 4): a buffer the title writes every second or third
/// frame (double- and triple-buffered rings) was never hot and faulted
/// forever. A hot unit costs a hash per push; a fault costs ~15-30 us on a
/// title thread.
pub const HOT_HITS: u32 = 2;
pub const HOT_WINDOW: u32 = 6;
/// A hot unit is re-armed once in this many submissions.
pub const HOT_RECHECK: u32 = 64;

/// W40-3: what [`GuardTable::prejudge_hot`] made of a hot run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prejudged {
    /// Open hot units, unchanged: kept out of the pushes.
    Kept,
    /// Open hot units that changed: pushed (and judged at the release).
    Changed,
    /// Not hashed, or a unit not of the kind: pushed as before.
    Other,
}

/// One push run's precomputed 4 KiB unit hashes (from [`GuardTable::hash_run`]).
#[derive(Clone, Copy, Debug)]
pub struct PrehashedRun {
    pub run: PhysRange,
    first: u8,
    end: u8,
    partial: u16,
    hashes: [u64; N],
}

/// Protection for xmem to set on every CPU view of a physical page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Protect {
    /// Read-write: no guard.
    Open,
    /// Read-only: writes fault (CPU-owned, backed).
    WriteGuard,
    /// No access: any touch faults (card-owned).
    NoAccess,
}

/// One protection change: units of `page` (bit `i` = bytes
/// `[i * UNIT, (i + 1) * UNIT)`) to set to `to`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuardOp {
    pub page: PhysPage,
    pub units: u16,
    pub to: Protect,
}

/// `ops` as the protector must apply them when it reorders or merges them:
/// each unit ends with the protection of the **last** op that names it, as
/// if the ops were applied one by one in order. An op is trimmed of the
/// units a later op of the same page names (and dropped if none is left),
/// so no two ops left share a unit and they can be applied in any order.
/// No page named twice: `ops` itself, nothing allocated.
///
/// A protector that sorts its segments by address (xmem) needs this: one
/// call may carry an `Open` and a `WriteGuard` of the same unit (a texture
/// registered again: its old guard is removed and its new one added in the
/// same call; a page let go by one remap and taken by the next one of the
/// same view), and an unstable sort could apply them the wrong way round,
/// leaving a unit open that the table says is armed.
pub fn fold_ops(ops: &[GuardOp]) -> std::borrow::Cow<'_, [GuardOp]> {
    use std::borrow::Cow;
    if ops.len() < 2 {
        return Cow::Borrowed(ops);
    }
    let repeats = if ops.len() <= 16 {
        ops.iter()
            .enumerate()
            .any(|(i, a)| ops[i + 1..].iter().any(|b| b.page == a.page))
    } else {
        let mut seen: HashSet<PhysPage> = HashSet::default();
        seen.reserve(ops.len());
        !ops.iter().all(|o| seen.insert(o.page))
    };
    if !repeats {
        return Cow::Borrowed(ops);
    }
    // Backwards: the units a later op of the page already decides.
    let mut decided: HashMap<PhysPage, u16> = HashMap::default();
    let mut out: Vec<GuardOp> = Vec::with_capacity(ops.len());
    for op in ops.iter().rev() {
        let d = decided.entry(op.page).or_insert(0);
        let units = op.units & !*d;
        *d |= op.units;
        if units != 0 {
            out.push(GuardOp { units, ..*op });
        }
    }
    out.reverse();
    Cow::Owned(out)
}

/// What [`GuardTable::on_touch`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hit {
    /// A write to a write-guarded unit: open these units.
    Opened(GuardOp),
    /// A write to a unit of a page in a CPU watch (WP-M19; `watch.rs`):
    /// open the units; `push` says whether the caller also logs the unit
    /// for the card (a page the card backed or claimed).
    Watched { op: GuardOp, push: bool },
    /// A touch of a no-access (card-owned) page: fetch it.
    NoAccess,
    /// Not guarded by us.
    NotOurs,
}

/// What `Engine::on_touch` did (it composes [`Hit`] with ownership, the
/// write log, the protector and the copy-back). In every case but
/// `NotOurs` the protections are already set: the handler resumes the
/// faulting thread.
#[derive(Debug, PartialEq, Eq)]
pub enum Touch {
    /// A write to a write-guarded unit: logged and opened.
    Opened(GuardOp),
    /// A write to a page in a CPU watch (WP-M19): the unit is opened and
    /// recorded in the watch (and logged too if the card has the page).
    Watched(GuardOp),
    /// A touch of a card-owned page: this copy-back ran and landed; the
    /// page is CPU-owned and write-guarded.
    Fetch(CopyBackPlan),
    /// Another thread was fetching these pages; waited until it landed.
    Wait(Vec<PhysPage>),
    /// The copy-back or the wait failed (device loss, timeout): reported;
    /// the handler resumes the thread on stale bytes rather than hang it.
    Failed,
    /// Not ours (the page isn't guarded by us): pass the fault on.
    NotOurs,
}

/// The backend's copy-back (S9): push `plan.push_first`, copy `plan.fetch`
/// from card backing into title memory after `plan.after`, and return when
/// the bytes have landed. Called on the faulting thread. Returns false on
/// device loss.
pub trait CopyBackExec: Send + Sync {
    fn copy_back(&self, plan: &CopyBackPlan) -> bool;
}

/// Exact counters (for the frame log).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GuardCounters {
    pub write_faults: u64,
    pub fetch_faults: u64,
    pub not_ours: u64,
    /// Hot units now (open, pushed every submission).
    pub hot_units: u64,
    /// Units whose push was dropped because the bytes were unchanged.
    pub same_value_drops: u64,
    /// Pages guarded now (any protection other than Open).
    pub guarded_pages: u64,
    /// Moves into or out of no-access, all time (Wave 15B: the dense
    /// mirror's check, `GuardPages`).
    pub no_access_moves: u64,
    /// Of `write_faults`, the ones on a unit in a CPU watch or texture guard
    /// (main 12-03, run 1197: which guard the ~4,000 faults a frame are).
    pub watched_write_faults: u64,
    /// Of `write_faults`, the ones on a unit that faulted in the history
    /// window already (written again, yet not hot).
    pub repeat_write_faults: u64,
    /// Final units now (`VICTORY_VK_FINAL_CHUNKS`; `final_class.rs`): open,
    /// never re-armed or hashed until their generation ends.
    pub final_units: u64,
    /// Units made final since start, and final units whose generation ended.
    pub final_made: u64,
    pub final_ended: u64,
    /// Stores that faulted on a final unit still armed (each ends that
    /// unit's final generation).
    pub final_faults: u64,
    /// Final or pending units a known write (`Engine::record`, a producer
    /// that writes bytes) touched: their generation ended there, so the
    /// verifier never takes our own write for a title store.
    pub final_known_ended: u64,
    /// Units a kernel write filled whole that were not made final because
    /// the page faulted in the hot window (the title stores there).
    pub final_skipped_faulted: u64,
    /// Final or pending units a write through a view of our own (xmem's
    /// DirectStorage windows, no guard to fault) was announced over before
    /// its bytes landed (`Engine::will_write_phys`; run 1626's three
    /// violations were such writes, told only at their batched notify).
    pub final_view_ended: u64,
    /// Units a kernel write filled whole that were not made final because
    /// another kernel write was still under way on them.
    pub final_skipped_pinned: u64,
    /// Of `final_faults`, stores on a unit a title hook made final
    /// (`finals.rs`): the title wrote where it said it would not (seen: the
    /// unit was still armed).
    pub final_hooked_faults: u64,
    /// Units armed as they became final at a push
    /// (`finals::finals_armed`): their one arm of the generation.
    pub final_armed: u64,
}

/// What [`GuardTable::mark_final_hooked`] did, in units.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HookMark {
    /// Final at once (armed, nothing of theirs waiting to be pushed).
    pub now: u64,
    /// Final once their pending push has run (open: written since).
    pub pending: u64,
    /// Left out: in a CPU watch or texture-source guard.
    pub watched: u64,
    /// Left out: the page is not tracked, not backed or not write-guarded
    /// (nothing is re-armed or hashed there now).
    pub unguarded: u64,
    /// Left out: a kernel write is under way on them.
    pub pinned: u64,
}

const N: usize = UNITS as usize;
const W: usize = HOT_WINDOW as usize;
/// Every unit of a page.
/// The re-check countdown start (`VICTORY_VK_HOT_RECHECK`, default 12 frames
/// in production so stale hot units cool 5× faster; `HOT_RECHECK` in tests).
fn recheck_period() -> u16 {
    static R: std::sync::OnceLock<u16> = std::sync::OnceLock::new();
    *R.get_or_init(|| {
        std::env::var("VICTORY_VK_HOT_RECHECK")
            .ok()
            .and_then(|v| v.parse::<u16>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(if cfg!(test) { RECHECK } else { 12 })
    })
}

/// Wave 50: age decrement per frame for a hot unit that had zero byte changes
/// across the entire previous frame (`VICTORY_VK_HOT_COOL_STEP`, default 4 in
/// production -> cools in 3 unchanged frames instead of 12 while keeping
/// triple-buffered rings hot; 1 in tests).
fn unchanged_cool_step() -> u16 {
    static S: std::sync::OnceLock<u16> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("VICTORY_VK_HOT_COOL_STEP")
            .ok()
            .and_then(|v| v.parse::<u16>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(if cfg!(test) { 1 } else { 4 })
    })
}

/// The fault history kept per page: [`HOT_WINDOW_LONG`] submissions (frames,
/// per frame). Everything but the keep-open hot decision reads the first
/// [`HOT_WINDOW`] of them, as before.
pub const HOT_WINDOW_LONG: u32 = 16;
const WL: usize = HOT_WINDOW_LONG as usize;
const _: () = assert!(HOT_WINDOW_LONG >= HOT_WINDOW);

/// `VICTORY_VK_KEEP_OPEN` (default on; `=0` as before): fewer protection
/// changes on the steady path (main 12-08: every `VirtualProtect` is an IPI
/// TLB shootdown on all 12 threads). A write-guarded unit that faults twice
/// within [`HOT_WINDOW_LONG`] frames (not [`HOT_WINDOW`]) stays open and is
/// hashed at each push instead of re-armed; a hot unit with no byte change
/// cools one step a frame from [`keep_open_recheck`] frames (not 4 steps
/// from 12) before its probe re-arm; at most [`keep_open_max`] units are
/// hot at once (each is hashed at every release). Hashing a 4 KiB unit is
/// ~0.5 us; a fault, its open and its re-arm ~15-50 us with the shootdowns.
///
/// Flips at run time ([`set_keep_open`]; the backend sets it at each
/// release from its in-run A/B switch); a flip changes only later
/// decisions (hot units in flight cool by the rule in force).
pub fn keep_open_on() -> bool {
    match KEEP_OPEN_SET.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => keep_open_env(),
    }
}

fn keep_open_env() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !cfg!(test) && std::env::var("VICTORY_VK_KEEP_OPEN").map_or(true, |v| v != "0")
    })
}

/// 0: the environment decides; 1: off; 2: on.
static KEEP_OPEN_SET: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Sets [`keep_open_on`] (the backend's in-run A/B).
pub fn set_keep_open(on: bool) {
    KEEP_OPEN_SET.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
}

/// Keep-open's re-check countdown (`VICTORY_VK_KEEP_OPEN_RECHECK`, frames,
/// default 32).
pub fn keep_open_recheck() -> u16 {
    static R: std::sync::OnceLock<u16> = std::sync::OnceLock::new();
    *R.get_or_init(|| {
        std::env::var("VICTORY_VK_KEEP_OPEN_RECHECK")
            .ok()
            .and_then(|v| v.parse::<u16>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(32)
    })
}

/// Keep-open's cap on hot units (`VICTORY_VK_KEEP_OPEN_MAX`, default 4096 =
/// 16 MiB hashed per release at most; raised from 2048 in Wave H11c so peak
/// city driving does not saturate the cap and fall back to SEH write faults).
pub fn keep_open_max() -> u64 {
    static M: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        std::env::var("VICTORY_VK_KEEP_OPEN_MAX")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(4096)
    })
}

fn env_on(name: &str) -> bool {
    std::env::var(name).map_or(true, |v| v.trim() != "0")
}

/// A new title view of a guarded page is protected over the page's **armed**
/// units only, before the map's own watch changes (xmem `guard_new_view`;
/// `VICTORY_VK_NEW_VIEW_EXACT`, default on). Off: the whole page, after
/// them, as before (a store to an open unit at the new view then faults
/// and opens again, and a texture over it is marked for nothing). On, a
/// write-guarded page's `armed` is the OS truth at **every** view, so a
/// page with nothing armed needs no protection change to be let go
/// ([`Inner::watch_release`]). Read once per process (not in tests: each
/// table sets its own, [`GuardTable::set_remap_modes`]).
pub fn new_view_exact_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !cfg!(test) && env_on("VICTORY_VK_NEW_VIEW_EXACT"))
}

/// The remap modes of a table (`watch.rs`, "Remaps without protection
/// changes"): read from the environment once, in production.
fn remap_modes_env() -> RemapModes {
    static M: std::sync::OnceLock<RemapModes> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        if cfg!(test) {
            // `VICTORY_VK_TEST_REMAP_MODES=1`: every table of a test run in
            // the remap modes (the whole suite against them).
            let all = std::env::var("VICTORY_VK_TEST_REMAP_MODES").is_ok_and(|v| v == "1");
            return RemapModes {
                defer: all,
                lazy: all,
                exact: all,
            };
        }
        let exact = new_view_exact_on();
        RemapModes {
            // Both rest on `armed` being exact at every view.
            defer: exact && env_on("VICTORY_VK_REMAP_DEFER"),
            lazy: exact && env_on("VICTORY_VK_REMAP_LAZY"),
            exact,
        }
    })
}

/// How a texture guard follows the title's remaps (`watch.rs`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RemapModes {
    /// `VICTORY_VK_REMAP_DEFER`: a page newly shown under a texture guard is
    /// not armed; its units are left open as if a store had faulted on them
    /// (the texture marked, the units open in the guard) and the texture's
    /// re-arm before its upload arms them.
    pub defer: bool,
    /// `VICTORY_VK_REMAP_LAZY`: a page a remap takes out of its last
    /// texture guard stays as armed as it was, nobody's; a later guard over
    /// it finds it armed already, and a store to it opens it and forgets it.
    pub lazy: bool,
    /// [`new_view_exact_on`]: `armed` is the OS truth at every view, so a
    /// page let go with nothing armed needs no `Open`.
    pub exact: bool,
}

/// H18b-C (`VICTORY_VK_HOT_REARM`, default off; `=1`/`on` enables; off in unit
/// tests unless a table forces it, [`GuardTable::force_hot_rearm`]): a hot
/// unit the pre-judge found unchanged at [`hot_rearm_streak`] releases in a
/// row ([`GuardTable::prejudge_hot_into`] counts them, `PageGuard::streak`)
/// is re-armed for its re-check at the next aging pass, as a unit whose
/// countdown ran out is (`probe`: the same arm ops, the same verdict at the
/// following pass, the same `take_unkept` return of its kept run). A store
/// to it faults and keeps it hot; none, and it cools. At most
/// [`hot_rearm_max`] units an aging pass (no protection-change bursts).
///
/// Kept opt-in (default off): run 2412 (streak 64) re-armed 8,034 units/10 s
/// and added +16.6k write faults (+900 ms/10 s on title threads) and +3.5 ms/f
/// in `release_before_ms` because the title rewrites those pages with equal
/// bytes.
pub fn hot_rearm_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !cfg!(test)
            && std::env::var("VICTORY_VK_HOT_REARM")
                .is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true"))
    })
}

/// The unchanged pre-judge releases in a row that re-arm a hot unit
/// (`VICTORY_VK_HOT_REARM_STREAK`, default 64, 1..=255).
pub fn hot_rearm_streak() -> u8 {
    static S: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("VICTORY_VK_HOT_REARM_STREAK")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .map_or(64, |n| n.clamp(1, 255) as u8)
    })
}

/// The most units [`hot_rearm_on`] re-arms in one aging pass
/// (`VICTORY_VK_HOT_REARM_MAX`, default 512; 0 = none).
pub fn hot_rearm_max() -> u32 {
    static M: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        std::env::var("VICTORY_VK_HOT_REARM_MAX")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(512)
    })
}

/// H18b-C: `[units re-armed by their streak, passes that hit the cap]` since
/// the last [`take_hot_rearm_counts`].
static HOT_REARM_C: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Takes and zeroes `[rearmed, capped]` (the `hot_prejudge[...]` line).
pub fn take_hot_rearm_counts() -> [u64; 2] {
    std::array::from_fn(|i| HOT_REARM_C[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// H20 (`VICTORY_VK_HOT_PF`, default on; `=0` off): the pre-judge
/// ([`GuardTable::prejudge_hot_into`]) first finds the table entry of every
/// page it walks, asks the CPU for the entry's lines (a prefetch) and keeps
/// its address; then it judges the runs from those addresses, with no
/// second look-up. The table holds every guarded page (hundreds of
/// thousands of ~340-byte entries) and the pre-judge is the release's first
/// visit of the hot pages: each visit was a chain of misses (the control
/// group, the key, then the entry's lines) that the walk's own dependent
/// branches kept from overlapping (run 2418: ~270 us a call, ~370 ns a
/// run). The first pass has no dependent work, so its misses overlap, and
/// the judging finds its lines in the cache. Same answer: a prefetch reads
/// nothing architecturally, the verdicts are the old code's, and the lock is
/// held across both passes (the map is not changed between them). Not in
/// the arm's table step: it visits the same pages warm (microbench: a
/// prefetch there was 9-23% slower, cold and warm).
pub fn hot_pf_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    match HOT_PF_SET.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            *ON.get_or_init(|| std::env::var("VICTORY_VK_HOT_PF").map_or(true, |v| v.trim() != "0"))
        }
    }
}

/// [`hot_pf_on`]'s setting: 0 the environment decides, 1 off, 2 on.
static HOT_PF_SET: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Sets [`hot_pf_on`] (the backend's in-run A/B).
pub fn set_hot_pf(on: bool) {
    HOT_PF_SET.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
}

/// H20: `[pre-judge calls, ns waiting for the table's lock, ns holding it]`
/// in [`GuardTable::prejudge_hot_into`] since the last
/// [`take_hot_judge_counts`] (whether its time is the walk or the wait).
static HOT_JUDGE_C: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Takes and zeroes `[calls, lock wait ns, lock held ns]`.
pub fn take_hot_judge_counts() -> [u64; 3] {
    std::array::from_fn(|i| HOT_JUDGE_C[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// H20: asks for every cache line of `g` (a hint: never faults, changes
/// nothing).
#[inline(always)]
fn prefetch_guard(g: &PageGuard) {
    #[cfg(target_arch = "x86_64")]
    {
        let p = (g as *const PageGuard).cast::<i8>();
        let mut off = 0usize;
        while off < std::mem::size_of::<PageGuard>() {
            // SAFETY: a prefetch is a hint: it reads nothing architecturally
            // and never faults; the address is inside `*g`.
            #[allow(unused_unsafe)]
            unsafe {
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                    p.wrapping_add(off),
                );
            }
            off += 64;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = g;
}

/// Buffers of [`GuardTable::prejudge_hot_into`], kept for their capacity.
#[derive(Default)]
struct JudgeScratch {
    /// The runs' pages, each once where runs of it come together.
    pages_of: Vec<PhysPage>,
    /// Of each run, its page's place in `pages_of`, counted from 1 (0: a run
    /// that looks no page up).
    page_at: Vec<u32>,
    /// Of each page, the number of its entry ([`map::Slab::entries`]).
    entries: Vec<u32>,
}

/// Buffers of [`GuardTable::after_push_kept`], kept for their capacity.
#[derive(Default)]
struct ArmScratch {
    /// The pages of the pushed runs, then those of the kept ones: each once
    /// where runs of it come together, and those runs' places in their list.
    pages: Vec<PhysPage>,
    runs: Vec<(u32, u32)>,
    /// How many of them are the pushed runs'.
    pushed: usize,
    /// The kept runs' pages ascend, each once.
    kept_in_order: bool,
    /// Entries ([`map::Slab::entries`]).
    at: Vec<u32>,
    /// The kept pages with nothing to change.
    kept: Vec<arm_walk::KeptPage>,
}

impl ArmScratch {
    fn group(&mut self, pushed: &[PhysRange], kept: &[PhysRange]) {
        self.pages.clear();
        self.runs.clear();
        for runs in [pushed, kept] {
            self.pushed = self.pages.len();
            let mut at = 0;
            for of_page in runs.chunk_by(|a, b| a.page == b.page) {
                let end = at + of_page.len() as u32;
                self.pages.push(of_page[0].page);
                self.runs.push((at, end));
                at = end;
            }
        }
        self.kept_in_order = self.pages[self.pushed..].is_sorted_by(|a, b| a < b);
    }
}

thread_local! {
    static JUDGE_SCRATCH: std::cell::Cell<JudgeScratch> = std::cell::Cell::default();
    static ARM_SCRATCH: std::cell::Cell<ArmScratch> = std::cell::Cell::default();
}

/// The units whose hashes differ.
#[inline]
fn differing(a: &[u64; N], b: &[u64; N]) -> u16 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        use std::arch::x86_64::*;
        let mut same = 0u32;
        for i in 0..N / 4 {
            // SAFETY: four of the `N` words at `4 * i`, read unaligned; the
            // build has AVX2.
            #[allow(unused_unsafe)]
            unsafe {
                let x = _mm256_loadu_si256(a.as_ptr().add(4 * i).cast());
                let y = _mm256_loadu_si256(b.as_ptr().add(4 * i).cast());
                let eq = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(x, y)));
                same |= (eq as u32) << (4 * i);
            }
        }
        !(same as u16)
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    (0..N).fold(0, |m, u| m | u16::from(a[u] != b[u]) << u)
}

/// One more (at most `u8::MAX`) for each unit of `mask`.
#[inline]
fn add_streak(streak: &mut [u8; N], mask: u16) {
    for (u, s) in streak.iter_mut().enumerate() {
        *s = s.saturating_add((mask >> u & 1) as u8);
    }
}

/// The hot policy in force for one `after_push` (read once per call).
#[derive(Clone, Copy)]
struct HotRule {
    keep: bool,
    recheck: u16,
    cool: u16,
    max: u64,
}

/// Keep-open's unchanged cooling step (`VICTORY_VK_KEEP_OPEN_COOL`, default 2
/// in production -> 16 unchanged frames before probe re-arm, balancing
/// hot-prejudge hashing vs SEH faults on 10-15 frame periodic buffers; 1 in
/// tests).
fn keep_open_cool_step() -> u16 {
    static S: std::sync::OnceLock<u16> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("VICTORY_VK_KEEP_OPEN_COOL")
            .ok()
            .and_then(|v| v.parse::<u16>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(if cfg!(test) { 1 } else { 2 })
    })
}

impl HotRule {
    fn now(keep: bool) -> HotRule {
        if keep {
            HotRule {
                keep,
                recheck: keep_open_recheck(),
                cool: keep_open_cool_step(),
                max: keep_open_max(),
            }
        } else {
            HotRule {
                keep,
                recheck: recheck_period(),
                cool: unchanged_cool_step(),
                max: u64::MAX,
            }
        }
    }
}

const ALL: u16 = u16::MAX;
/// The re-check countdown start (fits the per-unit `u16` age).
const RECHECK: u16 = HOT_RECHECK as u16;

const _: () = assert!(UNITS == 16, "masks are u16");
const _: () = assert!(HOT_RECHECK >= 1);
const _: () = assert!(HOT_RECHECK <= u16::MAX as u32);
const _: () = assert!(HOT_WINDOW >= 1);
const _: () = assert!(HOT_HITS >= 1);
const _: () = assert!(HOT_HITS <= HOT_WINDOW);

/// Everything the table knows about one physical page. In this order: the
/// masks are its first cache line and the hashes the next two, all that the
/// pre-judge reads ([`JUDGED_LINES`]).
#[repr(C)]
struct PageGuard {
    protect: Protect,
    /// The card has backed or claimed the page: its units' writes are pushed
    /// too. A page with `watched != 0` and `!card` is guarded for the watch
    /// alone (never backed, never pushed).
    card: bool,
    /// Units that are write-guarded now (only meaningful for `WriteGuard`;
    /// the other units of such a page are open).
    armed: u16,
    /// Hot units: open, pushed every submission.
    hot: u16,
    /// Hot units re-armed for a re-check, waiting for the verdict.
    probe: u16,
    /// Units whose `hashes` entry is the card's current bytes.
    hashed: u16,
    /// Wave 50: units whose hash actually differed at least once during the
    /// current frame (cleared on each frame roll in `after_push`).
    changed_frame: u16,
    /// H18b-C ([`hot_rearm_on`]): per unit, the pre-judge releases in a row
    /// that found it unchanged (saturating; 0 after a change, a turn hot or
    /// a re-arm).
    streak: [u8; N],
    /// Units in a CPU watch (WP-M19, `watch.rs`): their faults are recorded
    /// there. `armed` stays the OS truth for every unit.
    watched: u16,
    /// Final (write-once) units, and units waiting for their push to
    /// become final (`final_class.rs`).
    fin: FinalUnits,
    /// Guard rest of the card path (`VICTORY_VK_GUARD_REST_CARD_US`): open
    /// units a fault opened less than the rest ago when their push came;
    /// they stay open and are pushed again at every submission until a push
    /// after their rest arms them ([`GuardTable::after_push`]).
    rest: u16,
    /// Wave 23B: units a sequential fault opened past the faulting one in
    /// submission (frame) `hist_sub` (cleared when the history moves): a
    /// stream of stores goes on across them ([`crate::w23b`]).
    seq: u16,
    /// W41-2 (`VICTORY_VK_CLAIM_4K`): units of a write-guarded page the
    /// card claimed: no access at every view (never armed, open, hot,
    /// resting or final), while the page's other units keep their
    /// write-guard state. 0 on a page that is not write-guarded (a page the
    /// card claims whole is `NoAccess`).
    part: u16,
    /// The submission of `hist[0]`.
    hist_sub: u64,
    hashes: [u64; N],
    /// Fault bits per submission: `hist[0]` is submission `hist_sub`,
    /// `hist[i]` the one `i` before it ([`HOT_WINDOW_LONG`] kept).
    hist: [u16; WL],
    /// Submissions until a hot unit is re-armed.
    age: [u16; N],
    /// Per unit: when ([`rest_now`]) a fault last opened it while it is open,
    /// or `after_push` last armed it while it is armed; 0: neither.
    stamp: [u32; N],
}

/// The cache lines at the start of a [`PageGuard`] that hold its masks and its
/// hashes.
const JUDGED_LINES: usize = 3;
const _: () = assert!(std::mem::offset_of!(PageGuard, hist) <= 64 * JUDGED_LINES);

impl PageGuard {
    fn new(sub: u64) -> PageGuard {
        PageGuard {
            protect: Protect::Open,
            armed: 0,
            hot: 0,
            probe: 0,
            hashed: 0,
            changed_frame: 0,
            streak: [0; N],
            hist: [0; WL],
            hist_sub: sub,
            age: [0; N],
            hashes: [0; N],
            watched: 0,
            card: false,
            fin: FinalUnits::default(),
            rest: 0,
            stamp: [0; N],
            seq: 0,
            part: 0,
        }
    }

    /// Moves the fault history forward to submission `now`.
    fn roll(&mut self, now: u64) {
        let d = now.saturating_sub(self.hist_sub);
        if d == 0 {
            return;
        }
        if d >= WL as u64 {
            self.hist = [0; WL];
        } else {
            let d = d as usize;
            self.hist.copy_within(..WL - d, d);
            for h in &mut self.hist[..d] {
                *h = 0;
            }
        }
        self.hist_sub = now;
        self.seq = 0;
    }

    /// In how many of the last [`HOT_WINDOW`] submissions unit `u` faulted.
    fn hits(&self, u: u32) -> u32 {
        self.hist[..W].iter().map(|h| ((*h >> u) & 1) as u32).sum()
    }

    /// In how many of the last [`HOT_WINDOW_LONG`] submissions unit `u`
    /// faulted (keep-open's hot decision).
    fn hits_long(&self, u: u32) -> u32 {
        self.hist.iter().map(|h| ((*h >> u) & 1) as u32).sum()
    }
}

/// Wave 15B (`VICTORY_VK_MEM_DENSE_OPT`): the page map, with a dense mirror
/// of which pages are no-access ([`GuardTable::no_access_many`], the claim's
/// look: a linear walk instead of a probe into ~330-byte entries a page).
///
/// The map is read and changed through `Deref`/`DerefMut` as before. The
/// mirror stays exact by construction plus a check:
/// - a page enters `NoAccess` only in [`GuardTable::claimed`], which sets
///   its bit ([`GuardPages::nox_entered`]);
/// - the card-path exits (`finish_fetch`, `after_push`'s backed pages) clear
///   it ([`GuardPages::nox_left`]); a removal clears it (`remove` here takes
///   over the map's);
/// - every move into or out of `NoAccess` goes through `set_protect`, which
///   counts it in [`GuardCounters::no_access_moves`]; the mirror counts the
///   moves it followed (`synced`). Any other exit (a watch giving up a
///   claimed page, or code added later) leaves the two apart, and the next
///   look rebuilds the mirror from the map before it answers.
#[derive(Default)]
struct GuardPages {
    map: GuardMap,
    nox: crate::own::slots::PageSlots<bool>,
    /// The `no_access_moves` the mirror has followed.
    synced: u64,
}

impl std::ops::Deref for GuardPages {
    type Target = GuardMap;
    fn deref(&self) -> &Self::Target {
        &self.map
    }
}

impl std::ops::DerefMut for GuardPages {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.map
    }
}

/// Mirror rebuilds since the last [`take_nox_rebuilds`] (Wave 15B).
static NOX_REBUILDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Takes and zeroes the no-access mirror's rebuild count (Wave 15B: a
/// rebuild is a move into or out of no-access the mirror did not follow).
pub fn take_nox_rebuilds() -> u64 {
    NOX_REBUILDS.swap(0, std::sync::atomic::Ordering::Relaxed)
}

impl GuardPages {
    /// The map's `remove`, with the page's mirror bit cleared.
    fn remove(&mut self, page: &PhysPage) -> Option<PageGuard> {
        let g = self.map.remove(page)?;
        self.nox.set(*page, false);
        Some(g)
    }

    /// The map's no-access pages, in no order.
    fn nox_pages(&self) -> Vec<PhysPage> {
        let mut out = Vec::new();
        self.map.for_each(|p, g| {
            if g.protect == Protect::NoAccess {
                out.push(p);
            }
        });
        out
    }

    /// `page` became no-access (`set_protect` counted the move).
    fn nox_entered(&mut self, page: PhysPage) {
        self.nox.set(page, true);
        self.synced += 1;
    }

    /// `page` stopped being no-access (`set_protect` counted the move).
    fn nox_left(&mut self, page: PhysPage) {
        self.nox.set(page, false);
        self.synced += 1;
    }

    /// Rebuilds the mirror if a move went by it (`moves`: the counters'
    /// `no_access_moves`).
    fn sync_nox(&mut self, moves: u64) {
        if self.synced == moves {
            return;
        }
        NOX_REBUILDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut keys = self.nox_pages();
        keys.sort_unstable();
        let mut nox = crate::own::slots::PageSlots::default();
        nox.update_many(&keys, |_, b| *b = true);
        self.nox = nox;
        self.synced = moves;
    }

    /// Tests: the mirror is the map's no-access pages exactly (after
    /// [`sync_nox`](GuardPages::sync_nox)).
    #[cfg(test)]
    fn check_nox(&self) {
        let mut want = self.nox_pages();
        want.sort_unstable();
        let mut got = Vec::new();
        self.nox.for_each(|p, b| {
            if b {
                got.push(p);
            }
        });
        got.sort_unstable();
        assert_eq!(got, want, "the no-access mirror is the map's");
    }
}

/// Wave H10b: a `HashSet<PhysPage>` paired with a lazily sorted cache so
/// `after_push_kept` iterates hot/resting pages in ascending order with zero
/// per-submission allocations or sorts when the set has not changed.
#[derive(Default)]
struct SortedPageSet {
    set: HashSet<PhysPage>,
    sorted: Vec<PhysPage>,
    dirty: bool,
    /// Mend `sorted` by what changed ([`arm_walk`]): the pages `added`, and
    /// whether any is `gone`; else every change has it made again.
    merge: bool,
    added: Vec<PhysPage>,
    gone: bool,
}

impl SortedPageSet {
    #[inline]
    fn is_empty(&self) -> bool {
        self.set.is_empty()
    }

    #[inline]
    fn insert(&mut self, p: PhysPage) -> bool {
        if self.set.insert(p) {
            if self.merge {
                self.added.push(p);
            } else {
                self.dirty = true;
            }
            true
        } else {
            false
        }
    }

    #[inline]
    fn remove(&mut self, p: &PhysPage) -> bool {
        if self.set.remove(p) {
            if self.merge {
                self.gone = true;
            } else {
                self.dirty = true;
            }
            true
        } else {
            false
        }
    }

    #[inline]
    fn iter(&self) -> impl Iterator<Item = &PhysPage> {
        self.set.iter()
    }

    /// The pages, ascending.
    fn in_order(&mut self) -> &[PhysPage] {
        if self.dirty {
            self.sorted.clear();
            self.sorted.extend(self.set.iter().copied());
            self.sorted.sort_unstable();
            self.dirty = false;
        }
        let gone = std::mem::take(&mut self.gone);
        if gone {
            self.sorted.retain(|p| self.set.contains(p));
            self.added.retain(|p| self.set.contains(p));
        }
        if !self.added.is_empty() {
            self.added.sort_unstable();
            self.sorted.append(&mut self.added);
            // (Two runs in order: the stable sort merges them.)
            self.sorted.sort();
            if gone {
                // One that went and came back.
                self.sorted.dedup();
            }
        }
        debug_assert_eq!(self.sorted.len(), self.set.len());
        &self.sorted
    }

    /// Visits every page in ascending order; removes pages where `f` returns
    /// `false` in place so `self.sorted` stays sorted without setting `dirty`.
    #[inline]
    fn retain_sorted(&mut self, mut f: impl FnMut(PhysPage) -> bool) {
        if self.set.is_empty() {
            return;
        }
        self.in_order();
        let set = &mut self.set;
        self.sorted.retain(|&p| {
            if f(p) {
                true
            } else {
                set.remove(&p);
                false
            }
        });
    }
}

struct Inner {
    pages: GuardPages,
    /// Pages with at least one hot unit (may hold stale ones; cleaned by
    /// `after_push`).
    hot_pages: SortedPageSet,
    /// Submissions seen: the number of `after_push` calls so far.
    sub: u64,
    /// Per-frame history (main 12-03, run 1196): the frame the backend says
    /// the next submission belongs to ([`GuardTable::set_frame`]), and the
    /// frame `sub` was last moved for. While `frame` is set, `sub` counts
    /// frames, not submissions: a unit the title writes once a frame was
    /// never hot over several submissions a frame (~4,500 faults a frame,
    /// ~1.3 s of the render thread).
    frame: Option<u32>,
    sub_frame: Option<u32>,
    c: GuardCounters,
    /// The CPU watches (WP-M19).
    watch: watch::WatchSet,
    /// Units made final since the last [`GuardTable::take_finalized`] (for
    /// the verifier; filled only while `VICTORY_VK_FINAL_CHECK` is on).
    finalized: Vec<(PhysPage, u16)>,
    /// This table's keep-open rule, over [`keep_open_on`] (tests).
    keep_force: Option<bool>,
    /// H18b-C: this table's `(on, streak, max)`, over [`hot_rearm_on`],
    /// [`hot_rearm_streak`] and [`hot_rearm_max`] (tests).
    hot_rearm_force: Option<(bool, u8, u32)>,
    /// H20: this table's [`hot_pf_on`] (tests and benches).
    hot_pf_force: Option<bool>,
    /// H20: the pre-judge's entry addresses, one per page it walks (kept
    /// for its capacity).
    pf_scratch: Vec<usize>,
    /// This table's [`crate::w23b::on`] rule for the sequential run-open
    /// (tests; `None`: the process-wide switch, off in unit tests).
    w23b_force: Option<bool>,
    /// This table's [`crate::w28b::on`] rule for `after_push` (tests;
    /// `None`: the process-wide switch).
    w28b_force: Option<bool>,
    /// This table's [`crate::finals::finals_armed`] rule (tests).
    armed_final_force: Option<bool>,
    /// How texture guards follow remaps ([`RemapModes`]).
    remap: RemapModes,
    /// Pages with resting units (`PageGuard::rest`; may hold stale ones,
    /// cleaned by `after_push`), and the card path's rest in
    /// [`rest_now`] ticks (0: off).
    rest_pages: SortedPageSet,
    rest_ticks: u32,
    /// How [`GuardTable::after_push_kept`] walks its pages.
    walks: arm_walk::Walks,
}

/// Changes a page's protection, keeping `guarded_pages` exact.
fn set_protect(c: &mut GuardCounters, g: &mut PageGuard, to: Protect) {
    match (g.protect == Protect::Open, to == Protect::Open) {
        (true, false) => c.guarded_pages += 1,
        (false, true) => c.guarded_pages -= 1,
        _ => {}
    }
    if (g.protect == Protect::NoAccess) != (to == Protect::NoAccess) {
        c.no_access_moves += 1;
    }
    g.protect = to;
}

/// Ends the final generation of `units` of a page, keeping the final
/// counters exact; `why` counts the ended units by reason
/// ([`take_final_ended_split`]).
fn end_final(c: &mut GuardCounters, g: &mut PageGuard, units: u16, why: EndWhy) {
    let was = g.fin.reset(units);
    if was != 0 {
        let n = u64::from(was.count_ones());
        c.final_units -= n;
        c.final_ended += n;
        FINAL_ENDED_BY[why as usize].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Why a final generation ended (`final_class.rs`; diagnostics: run 1957
/// ended 89% of the units it made final).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum EndWhy {
    /// A store faulted on it (the bet failed: `final_faults`).
    Store = 0,
    /// A lazily kept page was written and forgotten.
    Lazy = 1,
    /// The page was fetched back from the card.
    Fetch = 2,
    /// The page was backed again.
    Backed = 3,
    /// The card claimed the page (it may write it).
    Claimed = 4,
    /// The page was forgotten (freed, remapped away, unbacked).
    Forgot = 5,
    /// A recorded write of ours over it (`end_final_runs`).
    Runs = 6,
    /// One of our views writes it (`view_will_write`).
    View = 7,
    /// The verifier found it changed (`unfinal`).
    Check = 8,
    /// A kernel write opened it again (a new upload).
    Kernel = 9,
    /// Its page lost its backing under a watch (`unback`).
    Unback = 10,
    /// A title end event of its class (`finals.rs`: a chunk released, a
    /// write lock opened, a buffer released).
    Hook = 11,
}

/// Units whose final generation ended, by [`EndWhy`].
static FINAL_ENDED_BY: [std::sync::atomic::AtomicU64; 12] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 12];

/// The [`EndWhy`] counts since the start, as `name=count` pairs.
pub fn final_ended_split() -> String {
    const NAMES: [&str; 12] = [
        "store", "lazy", "fetch", "backed", "claimed", "forgot", "runs", "view", "check", "kernel",
        "unback", "hook",
    ];
    NAMES
        .iter()
        .zip(&FINAL_ENDED_BY)
        .map(|(n, c)| format!("{n}={}", c.load(std::sync::atomic::Ordering::Relaxed)))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Drops a page's hot units (and their probes), keeping `hot_units` exact.
fn clear_hot(c: &mut GuardCounters, g: &mut PageGuard) {
    c.hot_units -= g.hot.count_ones() as u64;
    g.hot = 0;
    g.probe = 0;
}

/// W41-2: a page the card claimed some units of (`PageGuard::part`) becomes
/// no-access whole, as a whole claim leaves it (a CPU watch or texture
/// guard is about to cover it: those know whole card pages only). Returns
/// the units that were not no-access yet; the caller marks the page in the
/// no-access mirror and sets them. The ownership table keeps the card's
/// units: the fetch the next touch makes writes those only, and the other
/// units' unpushed writes are still in the log.
fn part_to_whole(c: &mut GuardCounters, g: &mut PageGuard) -> u16 {
    let units = ALL & !g.part;
    g.part = 0;
    clear_hot(c, g);
    end_final(c, g, ALL, EndWhy::Claimed);
    g.armed = 0;
    g.rest = 0;
    g.seq = 0;
    g.hashed = 0;
    set_protect(c, g, Protect::NoAccess);
    units
}

/// The units a run of `len` bytes at `offset` touches (any overlap).
pub(crate) fn unit_mask(offset: u32, len: u32) -> u16 {
    if len == 0 || offset >= crate::PAGE as u32 {
        return 0;
    }
    let first = offset / UNIT;
    let last = ((offset.saturating_add(len) - 1) / UNIT).min(UNITS - 1);
    (((1u32 << (last - first + 1)) - 1) << first) as u16
}

/// Wave 23B: the units a sequential write fault on unit `u` opens past it
/// (`forward`: the units after it, else with `backward` the ones before it):
/// the armed units next to `u`, up to [`crate::w23b::seq_units`], stopping
/// at the first one that is open or that another rule keeps armed (a CPU
/// watch's unit records its own faults, a hot unit's probe and a final
/// unit's generation need theirs). Contiguous with `u`, so `u` and these are
/// one run (the caller logs them as one).
/// Wave H11c (`VICTORY_VK_W23B_PAGE_WIDEN`, default on in production, off in
/// unit tests): when a 64 KiB page has already taken a card-path write fault on
/// another unit in the current frame, widen in both directions around the second
/// fault to open the remaining contiguous armed card-path units in one
/// `VirtualProtect` instead of taking 2-15 additional SEH faults on that page.
fn page_widen_on() -> bool {
    #[cfg(test)]
    {
        false
    }
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var("VICTORY_VK_W23B_PAGE_WIDEN").map_or(true, |v| v.trim() != "0")
        })
    }
}

fn seq_extra(g: &PageGuard, u: u32, forward: bool, backward: bool) -> u16 {
    if !forward && !backward {
        return 0;
    }
    let cand =
        g.armed & !g.watched & !g.hot & !g.probe & !g.fin.fin & !g.fin.pending & !g.fin.hooked;
    let lim = crate::w23b::seq_units();
    let mut extra = 0u16;
    if forward {
        for k in 1..=lim {
            let v = u + k;
            if v >= UNITS || cand & (1 << v) == 0 {
                break;
            }
            extra |= 1 << v;
        }
    }
    if backward {
        for k in 1..=lim {
            if k > u {
                break;
            }
            let v = u - k;
            if cand & (1 << v) == 0 {
                break;
            }
            extra |= 1 << v;
        }
    }
    extra
}

/// Calls `f(first_unit, count)` for every maximal run of set bits.
fn for_each_unit_run(mask: u16, mut f: impl FnMut(u32, u32)) {
    let mut m = mask as u32;
    while m != 0 {
        let start = m.trailing_zeros();
        let n = (m >> start).trailing_ones();
        f(start, n);
        m &= !(((1u32 << n) - 1) << start);
    }
}

/// A newly backed page's fresh guard: every unit armed.
fn fresh_guard(
    pages: &mut GuardPages,
    c: &mut GuardCounters,
    watch: &mut watch::WatchSet,
    p: PhysPage,
    now: u64,
) {
    let g = pages.get_or_insert_with(p, || PageGuard::new(now));
    clear_hot(c, g);
    end_final(c, g, ALL, EndWhy::Backed);
    let (protect, watched) = (g.protect, g.watched);
    *g = PageGuard::new(now);
    g.protect = protect;
    // A CPU watch on the page goes on (the card path now also
    // pushes its writes); the card touching it is counted.
    g.watched = watched;
    g.card = true;
    if watched != 0 {
        watch.c.claimed += 1;
        // The card path pushes its stores now: own stores go to the
        // title address (`own_write.rs`).
        watch.own_invalidate_page(p);
    }
    set_protect(c, g, Protect::WriteGuard);
    g.armed = ALL;
    if protect == Protect::NoAccess {
        pages.nox_left(p);
    }
}

/// Sorts `(page, mask)` pairs by page and ORs the masks of one page into one
/// op each (never an empty mask).
fn merge_ops(mut raw: Vec<(PhysPage, u16)>, to: Protect) -> Vec<GuardOp> {
    raw.sort_unstable_by_key(|(p, _)| *p);
    let mut ops: Vec<GuardOp> = Vec::with_capacity(raw.len());
    for (page, units) in raw {
        if units == 0 {
            continue;
        }
        match ops.last_mut() {
            Some(last) if last.page == page => last.units |= units,
            _ => ops.push(GuardOp { page, units, to }),
        }
    }
    ops
}

// ---- the unit hash ------------------------------------------------------

/// Odd multiplier (golden ratio).
const K: u64 = 0x9E37_79B9_7F4A_7C15;
const SEEDS: [u64; 8] = [
    0x243F_6A88_85A3_08D3,
    0x1319_8A2E_0370_7344,
    0xA409_3822_299F_31D0,
    0x082E_FA98_EC4E_6C89,
    0x4528_21E6_38D0_1377,
    0xBE54_66CF_34E9_0C6C,
    0xC0AC_29B7_C97C_50DD,
    0x3F84_D5B5_B547_0917,
];

/// One word into one lane: xor, multiply by an odd constant, fold the high
/// half down. A bijection of the lane state for a fixed word, and of the
/// word for a fixed state, so two inputs that differ in one word (of one
/// lane) never end in the same lane state.
#[inline(always)]
fn step(lane: u64, w: u64) -> u64 {
    let x = (lane ^ w).wrapping_mul(K);
    x ^ (x >> 32)
}

/// Murmur3's 64-bit finaliser.
#[inline(always)]
fn fmix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x ^= x >> 33;
    x = x.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    x ^ (x >> 33)
}

#[inline(always)]
fn word(b: &[u8; 64], i: usize) -> u64 {
    u64::from_le_bytes([
        b[i],
        b[i + 1],
        b[i + 2],
        b[i + 3],
        b[i + 4],
        b[i + 5],
        b[i + 6],
        b[i + 7],
    ])
}

/// 64-bit hash of one 4 KiB unit: eight independent multiply-xorshift lanes
/// over the unit's 64-bit words (word `i` goes to lane `i % 8`, so the
/// multiplies overlap), then the lanes are chained through a finaliser (a
/// bijection in each lane for the others fixed). Not cryptographic; made to
/// make an accidental collision negligible (~2^-64 per comparison).
/// ~10 GB/s on a Threadripper 1920X (Zen 1) with the release profile.
/// Wave 49: 4× 256-bit VAES lanes (128 B/iter = 4 `vaesenc` instructions per
/// 128 bytes vs 22 in `hash_unit_avx2` — 5.5× fewer instructions and full AES
/// 128-bit nonlinear avalanche per lane). Eliminates past-end software
/// prefetches (Zen 3 hardware stride prefetcher covers sequential 4 KiB pages).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "vaes,avx2")]
unsafe fn hash_unit_vaes(unit: &[u8]) -> u64 {
    use std::arch::x86_64::*;
    unsafe {
        let k0 = _mm256_loadu_si256(SEEDS.as_ptr().cast());
        let k1 = _mm256_loadu_si256(SEEDS.as_ptr().add(4).cast());
        let k2 = _mm256_xor_si256(k0, _mm256_set1_epi64x(0x517c_c1b7_2722_0a95u64 as i64));
        let k3 = _mm256_xor_si256(k1, _mm256_set1_epi64x(0x94d0_49bb_1331_11ebu64 as i64));
        let (mut a, mut b, mut c, mut d) = (k0, k1, k2, k3);
        let mut p = unit.as_ptr();
        let end = p.add(unit.len());
        // Wave L7: cover `[512, 768)` on entry and `[768, end)` continuously
        // in the loop (2 cache lines per 128 B iter) so there is zero unprefetched
        // gap between the caller's `[0, 512)` head prefetch and this loop.
        if unit.len() > 768 {
            _mm_prefetch::<_MM_HINT_T0>(p.add(512).cast());
            _mm_prefetch::<_MM_HINT_T0>(p.add(576).cast());
            _mm_prefetch::<_MM_HINT_T0>(p.add(640).cast());
            _mm_prefetch::<_MM_HINT_T0>(p.add(704).cast());
        }
        let pf_end = if unit.len() > 768 { end.sub(768) } else { p };
        while p < pf_end {
            _mm_prefetch::<_MM_HINT_T0>(p.add(768).cast());
            _mm_prefetch::<_MM_HINT_T0>(p.add(832).cast());
            a = _mm256_aesenc_epi128(a, _mm256_loadu_si256(p.cast()));
            b = _mm256_aesenc_epi128(b, _mm256_loadu_si256(p.add(32).cast()));
            c = _mm256_aesenc_epi128(c, _mm256_loadu_si256(p.add(64).cast()));
            d = _mm256_aesenc_epi128(d, _mm256_loadu_si256(p.add(96).cast()));
            p = p.add(128);
        }
        while p < end {
            a = _mm256_aesenc_epi128(a, _mm256_loadu_si256(p.cast()));
            b = _mm256_aesenc_epi128(b, _mm256_loadu_si256(p.add(32).cast()));
            c = _mm256_aesenc_epi128(c, _mm256_loadu_si256(p.add(64).cast()));
            d = _mm256_aesenc_epi128(d, _mm256_loadu_si256(p.add(96).cast()));
            p = p.add(128);
        }
        // Wave 32: give each lane 2 keyed rounds before keyed folds + final round
        // so the last 128 bytes diffuse across all lanes (fixes 38/200k tail collisions).
        a = _mm256_aesenc_epi128(_mm256_aesenc_epi128(a, k1), k2);
        b = _mm256_aesenc_epi128(_mm256_aesenc_epi128(b, k2), k3);
        c = _mm256_aesenc_epi128(_mm256_aesenc_epi128(c, k3), k0);
        d = _mm256_aesenc_epi128(_mm256_aesenc_epi128(d, k0), k1);
        a = _mm256_aesenc_epi128(_mm256_xor_si256(a, c), k3);
        b = _mm256_aesenc_epi128(_mm256_xor_si256(b, d), k2);
        a = _mm256_aesenc_epi128(_mm256_xor_si256(a, b), k1);
        a = _mm256_aesenc_epi128(a, k0);
        let mut lanes = [0u64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), a);
        let mut h = 0u64;
        for (i, lane) in lanes.iter().enumerate() {
            h = fmix(h ^ lane.rotate_left(13 * i as u32));
        }
        h
    }
}

/// Wave 49: 4× 128-bit AES-NI fallback (64 B/iter = 4 `aesenc` instructions)
/// for x86-64 CPUs with AES-NI but without VAES.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
unsafe fn hash_unit_aes(unit: &[u8]) -> u64 {
    use std::arch::x86_64::*;
    unsafe {
        let k0 = _mm_loadu_si128(SEEDS.as_ptr().cast());
        let k1 = _mm_loadu_si128(SEEDS.as_ptr().add(2).cast());
        let k2 = _mm_loadu_si128(SEEDS.as_ptr().add(4).cast());
        let k3 = _mm_loadu_si128(SEEDS.as_ptr().add(6).cast());
        let (mut a, mut b, mut c, mut d) = (k0, k1, k2, k3);
        let mut p = unit.as_ptr();
        let end = p.add(unit.len());
        while p < end {
            a = _mm_aesenc_si128(a, _mm_loadu_si128(p.cast()));
            b = _mm_aesenc_si128(b, _mm_loadu_si128(p.add(16).cast()));
            c = _mm_aesenc_si128(c, _mm_loadu_si128(p.add(32).cast()));
            d = _mm_aesenc_si128(d, _mm_loadu_si128(p.add(48).cast()));
            p = p.add(64);
        }
        a = _mm_aesenc_si128(_mm_aesenc_si128(a, k1), k2);
        b = _mm_aesenc_si128(_mm_aesenc_si128(b, k2), k3);
        c = _mm_aesenc_si128(_mm_aesenc_si128(c, k3), k0);
        d = _mm_aesenc_si128(_mm_aesenc_si128(d, k0), k1);
        a = _mm_aesenc_si128(_mm_xor_si128(a, c), k3);
        b = _mm_aesenc_si128(_mm_xor_si128(b, d), k2);
        a = _mm_aesenc_si128(_mm_xor_si128(a, b), k1);
        a = _mm_aesenc_si128(a, k0);
        let mut lanes = [0u64; 2];
        _mm_storeu_si128(lanes.as_mut_ptr().cast(), a);
        fmix(lanes[0] ^ fmix(lanes[1]))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hash_unit_avx2(unit: &[u8]) -> u64 {
    use std::arch::x86_64::*;
    // Wave 30: 4× 256-bit (16× u64) lanes, 128 bytes/iter.
    unsafe {
        let mut a = _mm256_loadu_si256(SEEDS.as_ptr().cast());
        let mut b = _mm256_loadu_si256(SEEDS.as_ptr().add(4).cast());
        let mut c = _mm256_xor_si256(a, _mm256_set1_epi64x(0x517c_c1b7_2722_0a95u64 as i64));
        let mut d = _mm256_xor_si256(b, _mm256_set1_epi64x(0x94d0_49bb_1331_11ebu64 as i64));
        let m1 = _mm256_set1_epi64x(0x9e37_79b9_7f4a_7c15u64 as i64);
        let m2 = _mm256_set1_epi64x(0xbf58_476d_1ce4_e5b9u64 as i64);
        let mut p = unit.as_ptr();
        let end = p.add(unit.len());
        while p < end {
            let v0 = _mm256_loadu_si256(p.cast());
            let v1 = _mm256_loadu_si256(p.add(32).cast());
            let v2 = _mm256_loadu_si256(p.add(64).cast());
            let v3 = _mm256_loadu_si256(p.add(96).cast());
            a = _mm256_xor_si256(a, v0);
            b = _mm256_xor_si256(b, v1);
            c = _mm256_xor_si256(c, v2);
            d = _mm256_xor_si256(d, v3);
            let a_hi = _mm256_srli_epi64(a, 32);
            let b_hi = _mm256_srli_epi64(b, 32);
            let c_hi = _mm256_srli_epi64(c, 32);
            let d_hi = _mm256_srli_epi64(d, 32);
            a = _mm256_add_epi64(_mm256_mul_epu32(a, m1), a_hi);
            b = _mm256_add_epi64(_mm256_mul_epu32(b, m2), b_hi);
            c = _mm256_add_epi64(_mm256_mul_epu32(c, m1), c_hi);
            d = _mm256_add_epi64(_mm256_mul_epu32(d, m2), d_hi);
            p = p.add(128);
        }
        // Fold c/d into a/b with asymmetric rotation/shift so lane collisions can't cancel.
        a = _mm256_xor_si256(
            a,
            _mm256_add_epi64(_mm256_slli_epi64(c, 7), _mm256_srli_epi64(c, 57)),
        );
        b = _mm256_xor_si256(
            b,
            _mm256_add_epi64(_mm256_slli_epi64(d, 13), _mm256_srli_epi64(d, 51)),
        );
        let mut lanes = [0u64; 8];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), a);
        _mm256_storeu_si256(lanes.as_mut_ptr().add(4).cast(), b);
        let mut h = 0u64;
        for (i, lane) in lanes.iter().enumerate() {
            h = fmix(h ^ lane.rotate_left(11 * i as u32));
        }
        h
    }
}

/// Asks the CPU to start loading the cache lines of `bytes` (at most one
/// unit), so the next [`hash_unit`] does not wait for them line by line.
/// The units a release or a take hashes are scattered 4 KiB pieces of title
/// memory, often just written on another core: the hardware prefetcher
/// starts again at each 4 KiB boundary, and `hash_unit_vaes` measured IPC
/// 0.10 / 34% L1 misses (run 1884, uProf). Hashing unit `n` while unit
/// `n + 1` loads overlaps the two. A prefetch never faults and changes no
/// byte. `VICTORY_VK_HASH_PREFETCH=0`: off.
#[inline]
pub fn prefetch_unit(bytes: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if !hash_prefetch_on() {
            return;
        }
        let n = bytes.len().min(UNIT as usize);
        let p = bytes.as_ptr();
        let mut i = 0;
        while i < n {
            // SAFETY: a prefetch is a hint: it reads nothing architecturally
            // and never faults; the address is inside `bytes`.
            #[allow(unused_unsafe)]
            unsafe {
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                    p.add(i).cast(),
                );
            }
            i += 64;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = bytes;
}

/// Prefetches only the first 512 B (8 cache lines) of a 4 KiB unit using
/// `_MM_HINT_NTA` so the next unit's head overlaps with hashing the current
/// unit without evicting the current unit from L1D or polluting L3 (unlike
/// full-4 KiB `T0` [`prefetch_unit`]). Default on; `VICTORY_VK_HASH_NTA_PF=0` off.
#[inline]
pub fn prefetch_unit_head_nta(bytes: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if !hash_nta_pf_on() {
            return;
        }
        let n = bytes.len().min(512);
        let p = bytes.as_ptr();
        let mut i = 0;
        while i < n {
            // SAFETY: a prefetch is a hint: it reads nothing architecturally
            // and never faults; the address is inside `bytes`.
            #[allow(unused_unsafe)]
            unsafe {
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_NTA }>(
                    p.add(i).cast(),
                );
            }
            i += 64;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = bytes;
}

/// Prefetches the first 512 B (8 cache lines) of a 4 KiB unit using
/// `_MM_HINT_T0`, matching `hash_unit_vaes`'s `[512..end)` T0 prefetch stream.
/// Default on; `VICTORY_VK_HASH_NTA_PF=0` off.
#[inline]
pub fn prefetch_unit_head_t0(bytes: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if !hash_nta_pf_on() {
            return;
        }
        let n = bytes.len().min(512);
        let p = bytes.as_ptr();
        let mut i = 0;
        while i < n {
            // SAFETY: a prefetch is a hint: it reads nothing architecturally
            // and never faults; the address is inside `bytes`.
            #[allow(unused_unsafe)]
            unsafe {
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                    p.add(i).cast(),
                );
            }
            i += 64;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = bytes;
}

/// [`prefetch_unit_head_nta`]'s switch (`VICTORY_VK_HASH_NTA_PF`, default on; `=0` off).
pub fn hash_nta_pf_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_HASH_NTA_PF").map_or(true, |v| v.trim() != "0"))
}

/// [`prefetch_unit`]'s switch (`VICTORY_VK_HASH_PREFETCH=1`, default off:
/// unproven; run 1891 had a 1.0 GB/s hash window with it on).
pub fn hash_prefetch_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_HASH_PREFETCH").is_ok_and(|v| v.trim() == "1"))
}

pub(crate) fn hash_unit(unit: &[u8]) -> u64 {
    debug_assert_eq!(unit.len(), UNIT as usize);
    #[cfg(target_arch = "x86_64")]
    {
        static SIMD: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let kind = *SIMD.get_or_init(|| {
            if std::is_x86_feature_detected!("vaes") && std::is_x86_feature_detected!("avx2") {
                3
            } else if std::is_x86_feature_detected!("aes") {
                2
            } else if std::is_x86_feature_detected!("avx2") {
                1
            } else {
                0
            }
        });
        match kind {
            3 => return unsafe { hash_unit_vaes(unit) },
            2 => return unsafe { hash_unit_aes(unit) },
            1 => return unsafe { hash_unit_avx2(unit) },
            _ => {}
        }
    }
    let mut l = SEEDS;
    let (chunks, rest) = unit.as_chunks::<64>();
    for ch in chunks {
        for (i, lane) in l.iter_mut().enumerate() {
            *lane = step(*lane, word(ch, 8 * i));
        }
    }
    debug_assert!(rest.is_empty());
    let mut h = 0;
    for (i, lane) in l.iter().enumerate() {
        h = fmix(h ^ lane.rotate_left(11 * i as u32));
    }
    h
}

/// The card path's guard rest (Luna's `VICTORY_GUARD_REST` on the card's
/// pages): a unit a fault opened less than this many microseconds before
/// its push stays open, pushed again at each submission, and a push after
/// its rest arms it (`VICTORY_VK_GUARD_REST_CARD_US`, 3,000 unless given;
/// `0`: off, every push arms as before). The hot rules count frames, so a
/// unit the title writes in a burst across a frame's submissions faulted
/// once a submission and never turned hot. Nothing is missed: a resting
/// unit is open and pushed like a hot one, and it is armed only by
/// `after_push` of a submission that pushes it (the push's bytes are read
/// after that arm: a store after it faults).
#[cfg(not(test))]
fn card_rest_ticks_env() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let us = std::env::var("VICTORY_VK_GUARD_REST_CARD_US")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(3000)
            .min(1_000_000);
        // Ticks of 1,024 ns.
        (us * 1000 / 1024) as u32
    })
}
#[cfg(test)]
fn card_rest_ticks_env() -> u32 {
    0
}

/// Now in ticks of 1,024 ns, never 0 ([`PageGuard::stamp`]; wraps after
/// ~73 minutes: a unit that looks recent across a wrap only rests once more,
/// which is safe).
fn rest_now() -> u32 {
    ((watch::now_ns() >> 10) as u32).max(1)
}

/// Whether a unit stamped at `stamp` is still within `ticks` of `now`.
fn within(stamp: u32, now: u32, ticks: u32) -> bool {
    stamp != 0 && now.wrapping_sub(stamp) < ticks
}

/// The card path's rest counters (diagnostics, since the start): `[faults
/// on a unit within 3 ms (or the rest) of the push that armed it, unit-pushes
/// left open by the rest, resting units armed after their rest]`.
static CARD_REST: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// [`CARD_REST`] and the card rest in microseconds.
pub fn card_rest_counters() -> ([u64; 3], u64) {
    (
        std::array::from_fn(|k| CARD_REST[k].load(std::sync::atomic::Ordering::Relaxed)),
        u64::from(card_rest_ticks_env()) * 1024 / 1000,
    )
}

/// The guard rest of texture guards in this process, in microseconds (0:
/// off; `VICTORY_VK_GUARD_REST_US`, `guard/watch.rs`).
pub fn guard_rest_us() -> u64 {
    watch::guard_rest_ns_env() / 1000
}

/// What the pages xmem's new views were protected for
/// ([`GuardTable::tracked_units_many`], `VICTORY_VK_NEW_VIEW_EXACT`): pages
/// with units to protect, by [`new_view_kind`] (`[card, cpu watch, texture
/// guard, lazy, lazy left open]`), since the last [`take_new_view_split`].
static NEW_VIEW_SPLIT: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// [`NEW_VIEW_SPLIT`]'s slot for a page with protected units: the card
/// backs it (0), a CPU watch covers it (1), only texture guards do (2), or
/// nothing does and it stays armed from a lazy release (3:
/// `RemapModes::lazy`, its protection serves nobody).
fn new_view_kind(g: &PageGuard) -> usize {
    if g.card || g.protect == Protect::NoAccess {
        0
    } else if g.watched == 0 {
        3
    } else {
        // The table does not tell CPU watches from texture guards by page:
        // `watch.rs` does; texture guards are by far the most.
        2
    }
}

/// `VICTORY_VK_NEW_VIEW_LAZY_OPEN` (default on; `0`: a lazy page's new view
/// is protected as its other views are): [`GuardTable::new_view_units_many`].
pub fn new_view_lazy_open_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_NEW_VIEW_LAZY_OPEN").map_or(true, |v| v.trim() != "0")
    })
}

/// Takes the [`NEW_VIEW_SPLIT`] counts (pages; diagnostics).
pub fn take_new_view_split() -> [u64; 5] {
    std::array::from_fn(|k| NEW_VIEW_SPLIT[k].swap(0, std::sync::atomic::Ordering::Relaxed))
}

pub struct GuardTable {
    inner: Mutex<Inner>,
    /// vk-tex-hook-round2: the texture guards' `opened`, counted per
    /// texture slot for a re-arm's look without the lock (the watch set
    /// holds the same counts; `tex_maybe_open`).
    open: std::sync::Arc<watch::OpenSlots>,
    /// Lock-free tracker of CPU watches with dirty or hot units.
    cpu_work: std::sync::Arc<watch::CpuWork>,
    /// Re-arms let off by that look (`note_rearm_fast`).
    rearm_fast: std::sync::atomic::AtomicU64,
}

impl GuardTable {
    pub fn new() -> GuardTable {
        let open = std::sync::Arc::new(watch::OpenSlots::default());
        let cpu_work = std::sync::Arc::new(watch::CpuWork::default());
        let watch = watch::WatchSet::with_open(
            std::sync::Arc::clone(&open),
            std::sync::Arc::clone(&cpu_work),
        );
        let walks = arm_walk::Walks::from_env();
        GuardTable {
            inner: Mutex::new(Inner {
                pages: GuardPages::default(),
                hot_pages: SortedPageSet {
                    merge: walks.merge,
                    ..SortedPageSet::default()
                },
                sub: 0,
                frame: None,
                sub_frame: None,
                c: GuardCounters::default(),
                watch,
                finalized: Vec::new(),
                keep_force: None,
                hot_rearm_force: None,
                hot_pf_force: None,
                pf_scratch: Vec::new(),
                w23b_force: None,
                w28b_force: None,
                armed_final_force: None,
                remap: remap_modes_env(),
                rest_pages: SortedPageSet {
                    merge: walks.merge,
                    ..SortedPageSet::default()
                },
                walks,
                rest_ticks: card_rest_ticks_env(),
            }),
            open,
            cpu_work,
            rearm_fast: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// A table whose page map has the form asked for (tests, benches).
    #[cfg(test)]
    fn with_slab(slab: bool) -> GuardTable {
        let t = GuardTable::new();
        t.lock().pages.map = GuardMap::new(slab);
        t
    }

    /// This table's card rest in microseconds (tests; production reads
    /// `VICTORY_VK_GUARD_REST_CARD_US` once). 0: off.
    pub fn set_card_rest_us(&self, us: u64) {
        self.lock().rest_ticks = (us.min(1_000_000) * 1000 / 1024) as u32;
    }

    /// This table's Wave 23B sequential run-open ([`crate::w23b`]), whatever
    /// the process-wide switch is (tests).
    pub fn force_w23b(&self, on: bool) {
        self.lock().w23b_force = Some(on);
    }

    /// This table's Wave 28B `after_push` ([`crate::w28b`]), whatever the
    /// process-wide switch is (tests).
    pub fn force_w28b(&self, on: bool) {
        self.lock().w28b_force = Some(on);
    }

    /// This table's walks of the arm ([`arm_walk`]; tests and benches). Before
    /// any unit is hot.
    #[cfg(test)]
    pub(crate) fn force_walks(&self, walks: arm_walk::Walks) {
        let mut inner = self.lock();
        assert!(inner.hot_pages.is_empty() && inner.rest_pages.is_empty());
        inner.walks = walks;
        inner.hot_pages.merge = walks.merge;
        inner.rest_pages.merge = walks.merge;
    }

    /// This table's [`keep_open_on`] rule, whatever the process-wide one is.
    pub fn force_keep_open(&self, on: bool) {
        self.lock().keep_force = Some(on);
    }

    /// H18b-C: this table's streak re-arm (`on`, `streak` releases, at most
    /// `max` units an aging pass), whatever the process-wide one is (tests).
    pub fn force_hot_rearm(&self, on: bool, streak: u8, max: u32) {
        self.lock().hot_rearm_force = Some((on, streak.max(1), max));
    }

    /// H20: this table's [`hot_pf_on`], whatever the process-wide one is
    /// (tests and benches).
    pub fn force_hot_pf(&self, on: bool) {
        self.lock().hot_pf_force = Some(on);
    }

    /// This table's [`crate::finals::finals_armed`] rule, whatever the
    /// process-wide one is (tests).
    pub fn force_armed_finals(&self, on: bool) {
        self.lock().armed_final_force = Some(on);
    }

    /// This table's [`RemapModes`] (tests; production reads the
    /// environment once). `defer` and `lazy` need `exact` (the xmem side's
    /// [`new_view_exact_on`]).
    pub fn set_remap_modes(&self, modes: RemapModes) {
        self.lock().remap = modes;
    }

    /// This table's [`RemapModes`].
    pub fn remap_modes(&self) -> RemapModes {
        self.lock().remap
    }

    /// The frame of the submissions to come: from now on the hot history
    /// counts frames ([`Inner::frame`]).
    pub fn set_frame(&self, frame: u32) {
        self.lock().frame = Some(frame);
    }

    /// A panic elsewhere must not turn every later fault into a panic.
    /// The table's one lock, its holder at the ceiling: every fault, arm,
    /// claim and CPU watch take goes through it.
    fn lock(&self) -> AtCeiling<MutexGuard<'_, Inner>> {
        at_ceiling(|| self.inner.lock().unwrap_or_else(PoisonError::into_inner))
    }

    // ---- fault path (title threads) ---------------------------------------

    /// A CPU touch at `offset` in `page` faulted (`write`: a store). A
    /// write to a write-guarded unit opens it (`Opened`; the caller logs
    /// `Producer::Guard` for the unit); a read of a write-guarded page is
    /// `NotOurs`; any touch of a no-access page is `NoAccess`.
    pub fn on_touch(&self, page: PhysPage, offset: u32, write: bool) -> Hit {
        self.on_touch_marks(page, offset, write, &mut Vec::new())
    }

    /// [`on_touch`](GuardTable::on_touch), with the marks a texture-source
    /// guard queues (WP-M20b; `watch.rs`) appended to `marks`: the caller
    /// hands them on (`Engine::on_touch` to the carry) before it lets the
    /// thread resume. A `Hit::Watched`'s op also opens the other units of
    /// the page a texture guard opened with the faulting one.
    pub fn on_touch_marks(
        &self,
        page: PhysPage,
        offset: u32,
        write: bool,
        marks: &mut Vec<(TextureId, Range)>,
    ) -> Hit {
        let mut inner = self.lock();
        let Inner {
            pages,
            hot_pages,
            sub,
            c,
            watch,
            rest_ticks,
            w23b_force,
            ..
        } = &mut *inner;
        // Wave 23B: a store at the start of a page whose previous page's last
        // unit faulted (or was run-opened) in this submission (frame)
        // continues a stream (looked up only when on, before the page's own
        // entry is borrowed).
        let w23 = w23b_force.unwrap_or_else(|| !cfg!(test) && crate::w23b::on());
        let prev_tail = w23
            && write
            && offset < UNIT
            && page.page > 0
            && pages
                .get(&PhysPage {
                    section: page.section,
                    page: page.page - 1,
                })
                .is_some_and(|p| {
                    p.card
                        && p.protect == Protect::WriteGuard
                        && p.hist_sub == *sub
                        && (p.hist[0] | p.seq) & (1 << (UNITS - 1)) != 0
                });
        let Some(g) = pages.get_mut(&page) else {
            c.not_ours += 1;
            return Hit::NotOurs;
        };
        match g.protect {
            Protect::Open => {
                c.not_ours += 1;
                Hit::NotOurs
            }
            Protect::NoAccess => Hit::NoAccess,
            // W41-2: a unit the card claimed of a write-guarded page: fetch
            // (any touch). The page's other units go on as below.
            Protect::WriteGuard
                if offset < crate::PAGE as u32 && g.part & (1 << (offset / UNIT)) != 0 =>
            {
                Hit::NoAccess
            }
            Protect::WriteGuard => {
                if !write || offset >= crate::PAGE as u32 {
                    c.not_ours += 1;
                    return Hit::NotOurs;
                }
                let bit = 1u16 << (offset / UNIT);
                if g.watched == 0 && !g.card {
                    // Kept armed by a remap that took it out of its last
                    // texture guard (`RemapModes::lazy`, `watch.rs`): nobody
                    // records its stores. It opens whole at every view (one
                    // run a view, and nothing of it is left protected once
                    // the table forgets it) and is forgotten, as the eager
                    // release would have done.
                    let units = ALL;
                    clear_hot(c, g);
                    end_final(c, g, ALL, EndWhy::Lazy);
                    set_protect(c, g, Protect::Open);
                    pages.remove(&page);
                    hot_pages.remove(&page);
                    watch.lazy_faulted(page);
                    return Hit::Watched {
                        op: GuardOp {
                            page,
                            units,
                            to: Protect::Open,
                        },
                        push: false,
                    };
                }
                // A store into a final unit that is still armed (streamed
                // through another view): the write-once bet failed for it;
                // it goes back to the ordinary path (`final_class.rs`).
                if g.fin.fin & bit != 0 {
                    if g.fin.hooked & bit != 0 {
                        c.final_hooked_faults += 1;
                    }
                    end_final(c, g, bit, EndWhy::Store);
                    c.final_faults += 1;
                }
                // An already open unit (a second thread faulted on it before
                // the first one's protection landed) opens again: harmless.
                let was_armed = g.armed;
                g.armed &= !bit;
                // Card rest: when the fault opened it (and whether the push
                // that armed it was a moment ago).
                let now_t = rest_now();
                {
                    let u = (offset / UNIT) as usize;
                    if g.card && was_armed & bit != 0 {
                        let quick = if *rest_ticks != 0 { *rest_ticks } else { 2930 };
                        if within(g.stamp[u], now_t, quick) {
                            CARD_REST[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                    g.stamp[u] = now_t;
                }
                let mut op = GuardOp {
                    page,
                    units: bit,
                    to: Protect::Open,
                };
                if g.watched != 0 {
                    // A page in a CPU watch (WP-M19) or a texture guard
                    // (WP-M20b). A watched unit is recorded there (a texture
                    // guard marks its texture and opens the page's other
                    // units it has, `watch.rs`); any other unit of a
                    // watch-only page is just opened (nothing of it is ours
                    // to record).
                    let mut extra = 0u16;
                    if g.watched & bit != 0 {
                        extra = watch.fault(page, offset, g.card, was_armed, marks);
                        g.armed &= !extra;
                        op.units |= extra;
                    } else if !g.card {
                        watch.c.collateral_faults += 1;
                    }
                    if g.watched & bit != 0 || !g.card {
                        if g.card {
                            if extra != 0 {
                                let fin_hit = g.fin.fin & extra;
                                if fin_hit != 0 {
                                    let hooked_hit = g.fin.hooked & extra;
                                    if hooked_hit != 0 {
                                        c.final_hooked_faults += u64::from(hooked_hit.count_ones());
                                    }
                                    end_final(c, g, fin_hit, EndWhy::Store);
                                    c.final_faults += u64::from(fin_hit.count_ones());
                                }
                                let mut m = extra;
                                while m != 0 {
                                    let u = m.trailing_zeros() as usize;
                                    m &= m - 1;
                                    g.stamp[u] = now_t;
                                }
                            }
                            g.roll(*sub);
                            if g.hits(offset / UNIT) > 0 {
                                c.repeat_write_faults += 1;
                            }
                            g.hist[0] |= op.units;
                            c.write_faults += 1;
                            c.watched_write_faults += 1;
                        }
                        return Hit::Watched { op, push: g.card };
                    }
                }
                g.roll(*sub);
                if g.hits(offset / UNIT) > 0 {
                    c.repeat_write_faults += 1;
                }
                g.hist[0] |= bit;
                c.write_faults += 1;
                // Wave 23B (`crate::w23b`): sequential run-open, and its
                // counters on both sides.
                let max_run = Self::run_open_units();
                {
                    use crate::w23b::{
                        F_OPENED, F_SEQ_NEXT, F_SEQ_PAGE, F_SEQ_PREV, F_WIDE_UNITS, F_WIDENED,
                        FAULTS, add, side,
                    };
                    let k = &FAULTS[side(w23)];
                    let u = offset / UNIT;
                    let cur = g.hist[0] | g.seq;
                    let seq_prev = u > 0 && cur & (1 << (u - 1)) != 0;
                    let seq_next = u + 1 < UNITS && cur & (1 << (u + 1)) != 0;
                    add(k, F_OPENED, 1);
                    add(k, F_SEQ_PREV, u64::from(seq_prev));
                    add(k, F_SEQ_NEXT, u64::from(seq_next));
                    add(k, F_SEQ_PAGE, u64::from(prev_tail));
                    if w23 && max_run <= 1 {
                        let multi_page = page_widen_on() && (cur & !bit) != 0;
                        let extra = seq_extra(
                            g,
                            u,
                            seq_prev || prev_tail || multi_page,
                            seq_next || multi_page,
                        );
                        if extra != 0 {
                            g.armed &= !extra;
                            g.seq |= extra;
                            op.units |= extra;
                            add(k, F_WIDENED, 1);
                            add(k, F_WIDE_UNITS, u64::from(extra.count_ones()));
                        }
                    }
                }
                // Wave 44: contiguous write-fault run-open (`VICTORY_VK_RUN_OPEN`,
                // default 4 units = 16 KiB; 1 in unit tests). Opens up to N
                // contiguous currently-armed units in one `VirtualProtect`,
                // slashing sequential SEH write faults on Class B buffers.
                if max_run > 1 {
                    let u = offset / UNIT;
                    let mut extra = 0u16;
                    let mut k = 1u32;
                    while k < max_run && u + k < 16 {
                        let nb = 1u16 << (u + k);
                        if g.armed & nb == 0 {
                            break;
                        }
                        extra |= nb;
                        k += 1;
                    }
                    if extra != 0 {
                        g.armed &= !extra;
                        op.units |= extra;
                    }
                }
                Hit::Opened(op)
            }
        }
    }

    /// Wave 44: contiguous units to open on a Class B write fault (`VICTORY_VK_RUN_OPEN`,
    /// default 1 = off; run 1396 showed `0x2004` writes are scattered, so opening 4
    /// contiguous units increased `rel[arm]` without reducing `flt_w`).
    fn run_open_units() -> u32 {
        #[cfg(test)]
        {
            1
        }
        #[cfg(not(test))]
        {
            static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
            *N.get_or_init(|| {
                std::env::var("VICTORY_VK_RUN_OPEN")
                    .ok()
                    .and_then(|v| v.trim().parse::<u32>().ok())
                    .unwrap_or(1)
                    .clamp(1, 16)
            })
        }
    }

    /// The fetch of `pages` landed: they become CPU-owned and write-guarded
    /// (the caller then sets these ops).
    pub fn finish_fetch(&self, pages: &[PhysPage]) -> Vec<GuardOp> {
        let mut inner = self.lock();
        let Inner {
            pages: table,
            c,
            watch,
            ..
        } = &mut *inner;
        let mut ops = Vec::with_capacity(pages.len());
        for &page in pages {
            let Some(g) = table.get_mut(&page) else {
                continue;
            };
            // W41-2: the card's units of a write-guarded page came back:
            // write-guarded like the rest of it; its other units are left as
            // they are (open ones keep their pending push).
            if g.protect == Protect::WriteGuard && g.part != 0 {
                let units = std::mem::take(&mut g.part);
                end_final(c, g, units, EndWhy::Fetch);
                g.armed |= units;
                watch.fetched(page);
                c.fetch_faults += 1;
                ops.push(GuardOp {
                    page,
                    units,
                    to: Protect::WriteGuard,
                });
                continue;
            }
            if g.protect != Protect::NoAccess {
                continue;
            }
            end_final(c, g, ALL, EndWhy::Fetch);
            set_protect(c, g, Protect::WriteGuard);
            g.armed = ALL;
            table.nox_left(page);
            // The card's bytes are the page's now: a CPU watch over it hears
            // of them (B2).
            watch.fetched(page);
            c.fetch_faults += 1;
            ops.push(GuardOp {
                page,
                units: ALL,
                to: Protect::WriteGuard,
            });
        }
        ops
    }

    // ---- submission sequence ------------------------------------------------

    /// At a submission, after `plan_push`: `backed` are pages backed in this
    /// submission (write-guard them); `pushed` the runs pushed (re-arm their
    /// units unless hot; the hot ones stay open and are recorded as written
    /// for the next submission). Returns the protection changes, and the
    /// hot units to push next time as `Producer::Guard` runs.
    pub fn after_push(
        &self,
        backed: &[PhysPage],
        pushed: &[PhysRange],
    ) -> (Vec<GuardOp>, Vec<PhysRange>) {
        let (ops, hot, _) = self.after_push_kept(backed, pushed, &[]);
        (ops, hot)
    }

    /// W40-3 ([`crate::engine::hot_prejudge_on`]): [`after_push`](Self::after_push)
    /// with `kept`, the hot runs the pre-judge left out of this submission's
    /// pushes (unchanged): each goes through the push step as if pushed (after
    /// `pushed`), so the table ends as it would have. The third list is the
    /// kept runs that must be pushed after all: a unit of them is armed now
    /// (the hot aging's re-check, a page backed again) or no longer hot, so
    /// a store after the pre-judge's read would be lost; the release reads
    /// their bytes after the protect, as any push's.
    pub fn after_push_kept(
        &self,
        backed: &[PhysPage],
        pushed: &[PhysRange],
        kept: &[PhysRange],
    ) -> (Vec<GuardOp>, Vec<PhysRange>, Vec<PhysRange>) {
        let mut raw: Vec<(PhysPage, u16)> = Vec::with_capacity(backed.len() + pushed.len());
        let mut hot_runs: Vec<PhysRange> = Vec::new();
        // The pages the runs are on, before the lock is taken.
        let mut sc = ARM_SCRATCH.take();
        sc.group(pushed, kept);
        let mut inner = self.lock();
        let Inner {
            pages,
            hot_pages,
            sub,
            c,
            watch,
            frame,
            sub_frame,
            finalized,
            keep_force,
            hot_rearm_force,
            armed_final_force,
            rest_pages,
            rest_ticks,
            w28b_force,
            walks,
            ..
        } = &mut *inner;
        let walks = *walks;
        let w28 = w28b_force.unwrap_or_else(crate::w28b::on);
        let rule = HotRule::now(keep_force.unwrap_or_else(keep_open_on));
        // H18b-C: the streak re-arm in force, and its budget for this pass.
        let (rearm_on, rearm_streak, rearm_max) = hot_rearm_force
            .unwrap_or_else(|| (hot_rearm_on(), hot_rearm_streak(), hot_rearm_max()));
        let mut rearm_left = if rearm_on { rearm_max } else { 0 };
        let (mut streak_rearmed, mut streak_capped) = (0u64, false);
        let arm_finals = armed_final_force.unwrap_or_else(crate::finals::finals_armed);
        let rest_ticks = *rest_ticks;
        let now_t = rest_now();
        let (mut rested_n, mut rest_armed_n) = (0u64, 0u64);
        // Per frame: `sub` moves at the first submission of a new frame, and
        // the hot units age only then.
        let per_frame = frame.is_some();
        let age_now = if per_frame {
            let moved = *sub_frame != *frame;
            if moved {
                *sub += 1;
                *sub_frame = *frame;
            }
            moved
        } else {
            true
        };
        let now = *sub;

        // Newly backed pages: a fresh guard, every unit armed.
        for &p in backed {
            fresh_guard(pages, c, watch, p, now);
            raw.push((p, ALL));
        }

        // Age the hot units: re-arm the ones due, judge the ones that were
        // re-armed at the last submission. (Before the pushes below, so a
        // unit that turns hot now starts its countdown at the full value.)
        if age_now && !hot_pages.is_empty() {
            // (The streak's re-arm has a budget, spent unit by unit.)
            let wide = walks.wide && !rearm_on;
            sc.at.clear();
            if walks.once
                && let GuardMap::Slab(slab) = &pages.map
            {
                slab.entries(hot_pages.in_order(), &mut sc.at);
            }
            let mut k = 0;
            hot_pages.retain_sorted(|p| {
                let found = match (&mut pages.map, sc.at.get(k)) {
                    (GuardMap::Slab(slab), Some(&n)) => {
                        if let Some(&next) = sc.at.get(k + arm_walk::AHEAD) {
                            slab.prefetch_all(next);
                        }
                        slab.entry(n)
                    }
                    (map, _) => map.get_mut(&p),
                };
                k += 1;
                let Some(g) = found.filter(|g| g.hot != 0) else {
                    return false;
                };
                g.roll(now);
                // Per frame, the re-arm was a frame ago: its faults are in
                // the frame before this one.
                let since_rearm = if per_frame {
                    g.hist[0] | g.hist[1]
                } else {
                    g.hist[0]
                };
                if wide {
                    let aged = arm_walk::age_page(g, since_rearm, rule);
                    c.hot_units -= u64::from(aged.cooled.count_ones());
                    g.changed_frame = 0;
                    if aged.rearm != 0 {
                        raw.push((p, aged.rearm));
                    }
                    return g.hot != 0;
                }
                let mut rearm = 0u16;
                for u in 0..N {
                    let bit = 1u16 << u;
                    if g.hot & bit == 0 {
                        continue;
                    }
                    if g.probe & bit != 0 {
                        g.probe &= !bit;
                        g.streak[u] = 0;
                        if since_rearm & bit != 0 {
                            // Faulted since the re-arm: still hot (and open).
                            g.age[u] = rule.recheck;
                        } else {
                            g.hot &= !bit;
                            c.hot_units -= 1;
                        }
                    } else if g.changed_frame & bit != 0 {
                        // Wave 50: genuinely active this frame — refresh age
                        // and avoid unnecessary probe faults.
                        g.age[u] = rule.recheck;
                    } else {
                        // A countdown set under the other rule may be
                        // longer than this one's: never past it.
                        g.age[u] = g.age[u].min(rule.recheck).saturating_sub(rule.cool);
                        // H18b-C: unchanged at `rearm_streak` pre-judged
                        // releases in a row: its re-check now, the same
                        // probe as a countdown that ran out.
                        let mut by_streak = false;
                        if g.age[u] != 0 && rearm_on && g.streak[u] >= rearm_streak {
                            if rearm_left > 0 {
                                rearm_left -= 1;
                                by_streak = true;
                                streak_rearmed += 1;
                            } else {
                                streak_capped = true;
                            }
                        }
                        if g.age[u] == 0 || by_streak {
                            g.armed |= bit;
                            g.probe |= bit;
                            rearm |= bit;
                            g.streak[u] = 0;
                        }
                    }
                }
                g.changed_frame = 0;
                if rearm != 0 {
                    raw.push((p, rearm));
                }
                g.hot != 0
            });
        }

        if streak_rearmed != 0 {
            HOT_REARM_C[0].fetch_add(streak_rearmed, std::sync::atomic::Ordering::Relaxed);
        }
        if streak_capped {
            HOT_REARM_C[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }

        // Pushed runs: re-arm the open units (whole units, whatever part of
        // them the run covered) unless they just turned hot. Each run on its
        // own, in order (`push_run`); Wave 28B finds the page once for the
        // runs of it that come together.
        let mut push_run = |g: &mut PageGuard, r: &PhysRange| {
            // W41-2: the card's units stay no-access (a push into them is
            // an exact run of a mixed page, never a reason to re-arm).
            let mask = unit_mask(r.offset, r.len) & !g.part;
            if mask == 0 || g.protect != Protect::WriteGuard {
                return;
            }
            // Final-pending units this push carries are final now: they
            // stay open and are never hot (`final_class.rs`). A watched
            // unit never is (its guard needs the re-arm).
            if g.fin.pending != 0 {
                g.fin.pending &= !g.watched;
                let now_final = g.fin.on_push(mask);
                if now_final != 0 {
                    let was_hot = g.hot & now_final;
                    if was_hot != 0 {
                        g.hot &= !was_hot;
                        g.probe &= !was_hot;
                        c.hot_units -= u64::from(was_hot.count_ones());
                    }
                    let n = u64::from(now_final.count_ones());
                    c.final_units += n;
                    c.final_made += n;
                    if cfg!(test) || crate::final_class::final_check_on() {
                        finalized.push((r.page, now_final));
                    }
                    // Armed once, here (`finals::finals_armed`): a title
                    // store faults and ends the generation before its
                    // bytes land. Never re-armed after: final units are
                    // left out of the re-arm below.
                    let arm_now = if arm_finals { now_final & !g.armed } else { 0 };
                    if arm_now != 0 {
                        g.armed |= arm_now;
                        g.rest &= !arm_now;
                        for u in 0..N {
                            if arm_now & (1 << u) != 0 {
                                g.stamp[u] = now_t;
                            }
                        }
                        c.final_armed += u64::from(arm_now.count_ones());
                        raw.push((r.page, arm_now));
                    }
                }
            }
            let mut open = mask & !g.armed & !g.hot & !g.fin.fin;
            if open == 0 {
                return;
            }
            g.roll(now);
            let mut arm = 0u16;
            while open != 0 {
                let u = open.trailing_zeros();
                let bit = 1u16 << u;
                open &= open - 1;
                let hot = if rule.keep {
                    g.hits_long(u) >= HOT_HITS && c.hot_units < rule.max
                } else {
                    g.hits(u) >= HOT_HITS
                };
                if hot {
                    g.hot |= bit;
                    g.rest &= !bit;
                    g.age[u as usize] = rule.recheck;
                    g.streak[u as usize] = 0;
                    c.hot_units += 1;
                    hot_pages.insert(r.page);
                } else if rest_ticks != 0
                    && g.card
                    && within(g.stamp[u as usize], now_t, rest_ticks)
                {
                    // Card rest: written a moment ago, likely being written
                    // still. Open, pushed again next submission (below).
                    g.rest |= bit;
                    rest_pages.insert(r.page);
                    rested_n += 1;
                } else {
                    arm |= bit;
                    if g.rest & bit != 0 {
                        g.rest &= !bit;
                        rest_armed_n += 1;
                    }
                    g.stamp[u as usize] = now_t;
                }
            }
            if arm != 0 {
                g.armed |= arm;
                raw.push((r.page, arm));
            }
        };
        // Every entry the runs need, found at once; none is added or removed
        // from here on.
        let once = walks.once && w28 && matches!(pages.map, GuardMap::Slab(_));
        sc.at.clear();
        if let GuardMap::Slab(slab) = &mut pages.map
            && once
        {
            slab.entries(&sc.pages, &mut sc.at);
            for (k, &(lo, hi)) in sc.runs[..sc.pushed].iter().enumerate() {
                if let Some(&next) = sc.at[..sc.pushed].get(k + arm_walk::AHEAD) {
                    slab.prefetch_all(next);
                }
                if let Some(g) = slab.entry(sc.at[k]) {
                    for r in &pushed[lo as usize..hi as usize] {
                        push_run(g, r);
                    }
                }
            }
            let reused = pushed.len() - sc.pushed;
            crate::w28b::add(true, crate::w28b::C_TABLE_REUSED, reused as u64);
        } else if w28 {
            let mut reused = 0u64;
            let mut i = 0;
            while i < pushed.len() {
                let page = pushed[i].page;
                let mut j = i + 1;
                while j < pushed.len() && pushed[j].page == page {
                    j += 1;
                }
                if let Some(g) = pages.get_mut(&page) {
                    for r in &pushed[i..j] {
                        push_run(g, r);
                    }
                    reused += (j - i - 1) as u64;
                }
                i = j;
            }
            crate::w28b::add(true, crate::w28b::C_TABLE_REUSED, reused);
        } else {
            for r in pushed {
                let Some(g) = pages.get_mut(&r.page) else {
                    continue;
                };
                push_run(g, r);
            }
        }
        // W40-3 + Wave H10b: the kept runs, grouped by page so each distinct
        // page is looked up once (instead of twice per run across `push_run`
        // and the `unkept` scan), and unchanged open hot runs skip `push_run`.
        let mut unkept: Vec<PhysRange> = Vec::new();
        let mut any_fin_pending = false;
        sc.kept.clear();
        {
            let mut i = 0;
            let mut k = sc.pushed;
            while i < kept.len() {
                let page = kept[i].page;
                let (j, found) = match &mut pages.map {
                    GuardMap::Slab(slab) if once => (sc.runs[k].1 as usize, slab.entry(sc.at[k])),
                    map => {
                        let mut j = i + 1;
                        while j < kept.len() && kept[j].page == page {
                            j += 1;
                        }
                        (j, map.get_mut(&page))
                    }
                };
                k += 1;
                if let Some(g) = found {
                    // Nothing to do for any of the page's runs, nearly always.
                    if once && g.fin.pending == 0 && g.protect == Protect::WriteGuard {
                        // (Whole units, ascending: as the carry has them.)
                        let (mut mask, mut plain) = (0u16, true);
                        for r in &kept[i..j] {
                            let units = unit_mask(r.offset, r.len);
                            plain &= (r.offset | r.len) % UNIT == 0 && units > mask;
                            mask |= units;
                        }
                        if g.armed & mask == 0 && g.hot & mask == mask {
                            let open = g.hot & !g.armed;
                            sc.kept.push(arm_walk::KeptPage {
                                runs: (i as u32, j as u32),
                                hot: g.hot,
                                open,
                                same: plain
                                    && open == mask
                                    && arm_walk::runs_of(mask) as usize == j - i,
                            });
                            i = j;
                            continue;
                        }
                    }
                    if g.fin.pending == 0 && g.protect == Protect::WriteGuard {
                        for r in &kept[i..j] {
                            let mask = unit_mask(r.offset, r.len);
                            if g.armed & mask == 0 && g.hot & mask == mask {
                                continue;
                            }
                            push_run(g, r);
                            if g.protect != Protect::WriteGuard
                                || g.armed & mask != 0
                                || g.hot & mask != mask
                            {
                                unkept.push(*r);
                            }
                        }
                    } else {
                        if g.fin.pending != 0 {
                            any_fin_pending = true;
                        }
                        for r in &kept[i..j] {
                            push_run(g, r);
                        }
                        for r in &kept[i..j] {
                            let mask = unit_mask(r.offset, r.len);
                            if g.protect != Protect::WriteGuard
                                || g.armed & mask != 0
                                || g.hot & mask != mask
                            {
                                unkept.push(*r);
                            }
                        }
                    }
                } else {
                    unkept.extend_from_slice(&kept[i..j]);
                }
                i = j;
            }
        }
        // Safety net for unsorted test inputs where a later chunk for the same
        // page cleared `hot` / set `armed` via `fin.pending`.
        if any_fin_pending && !kept.windows(2).all(|w| w[0].page <= w[1].page) {
            unkept.clear();
            for r in kept {
                let mask = unit_mask(r.offset, r.len);
                if pages.get(&r.page).is_none_or(|g| {
                    g.protect != Protect::WriteGuard || g.armed & mask != 0 || g.hot & mask != mask
                }) {
                    unkept.push(*r);
                }
            }
        }

        // Resting units (card rest) go into the next submission, as the hot
        // ones do, until a push after their rest arms them. Every resting
        // unit is listed at every call (not only the ones pushed now: a
        // submission that skips the hot runs must not lose them).
        if !rest_pages.is_empty() {
            rest_pages.retain_sorted(|p| {
                let Some(g) = pages.get_mut(&p) else {
                    return false;
                };
                if g.protect != Protect::WriteGuard || !g.card {
                    // Not the card's to push any more (claimed, fetched,
                    // unbacked): open as the table says, nobody's to push.
                    g.rest = 0;
                }
                // Armed, hot, final or claimed by another path meanwhile: not
                // resting.
                g.rest &= !g.armed & !g.hot & !g.fin.fin & !g.part;
                if g.rest == 0 {
                    return false;
                }
                for_each_unit_run(g.rest, |first, n| {
                    hot_runs.push(PhysRange {
                        page: p,
                        offset: first * UNIT,
                        len: n * UNIT,
                    });
                });
                true
            });
        }
        if rested_n != 0 {
            CARD_REST[1].fetch_add(rested_n, std::sync::atomic::Ordering::Relaxed);
        }
        if rest_armed_n != 0 {
            CARD_REST[2].fetch_add(rest_armed_n, std::sync::atomic::Ordering::Relaxed);
        }

        // The hot units that are open now go into the next submission.
        if !hot_pages.is_empty() {
            // The kept pages, in the hot ones' order. (Neither the rest above
            // nor another page's runs change their masks.)
            let mut known = (sc.kept.iter())
                .map(|k| (kept[k.runs.0 as usize].page, *k))
                .peekable();
            if !sc.kept_in_order {
                known.by_ref().for_each(drop);
            }
            hot_runs.reserve(kept.len() + kept.len() / 8);
            // Kept runs that go into the list as they are.
            let mut copied = 0..0usize;
            hot_pages.retain_sorted(|p| {
                while known.next_if(|k| k.0 < p).is_some() {}
                let (hot, open) = match known.next_if(|k| k.0 == p) {
                    Some((_, k)) if k.same => {
                        let (lo, hi) = (k.runs.0 as usize, k.runs.1 as usize);
                        if copied.end != lo {
                            hot_runs.extend_from_slice(&kept[copied.clone()]);
                            copied.start = lo;
                        }
                        copied.end = hi;
                        return true;
                    }
                    Some((_, k)) => (k.hot, k.open),
                    None => pages.get(&p).map_or((0, 0), |g| (g.hot, g.hot & !g.armed)),
                };
                if hot == 0 {
                    return false;
                }
                hot_runs.extend_from_slice(&kept[std::mem::take(&mut copied)]);
                for_each_unit_run(open, |first, n| {
                    hot_runs.push(PhysRange {
                        page: p,
                        offset: first * UNIT,
                        len: n * UNIT,
                    });
                });
                true
            });
            hot_runs.extend_from_slice(&kept[copied]);
        }

        // Every arm above is the OS truth for a watched unit too.
        for &(p, m) in &raw {
            watch.rearmed(p, m);
        }
        if !per_frame {
            *sub += 1;
        }
        drop(inner);
        ARM_SCRATCH.set(sc);
        (merge_ops(raw, Protect::WriteGuard), hot_runs, unkept)
    }

    /// The part of [`after_push_kept`](Self::after_push_kept) for newly
    /// backed pages alone, run after that call was made without them: a fresh
    /// guard each, and the ops to protect them with. The caller holds their
    /// protect shards from before this call until the protect is done.
    pub fn arm_fresh(&self, backed: &[PhysPage]) -> Vec<GuardOp> {
        let mut inner = self.lock();
        let Inner {
            pages,
            sub,
            c,
            watch,
            frame,
            ..
        } = &mut *inner;
        // Counted per submission, `sub` has moved past this one already.
        let now = if frame.is_some() {
            *sub
        } else {
            sub.saturating_sub(1)
        };
        for &p in backed {
            fresh_guard(pages, c, watch, p, now);
        }
        for &p in backed {
            watch.rearmed(p, ALL);
        }
        drop(inner);
        let raw = backed.iter().map(|&p| (p, ALL)).collect();
        merge_ops(raw, Protect::WriteGuard)
    }

    /// The card claimed these pages (`end_submission`): no access.
    pub fn claimed(&self, pages: &[PhysPage]) -> Vec<GuardOp> {
        let whole: Vec<(PhysPage, u16)> = pages.iter().map(|&p| (p, ALL)).collect();
        self.claimed_units(&whole)
    }

    /// W41-2: the card claimed units `mask` of each page (`end_submission`;
    /// [`crate::own::claim_page_units`]). A write-guarded page the card
    /// backs, in no CPU watch or texture guard, has only those units made
    /// no-access: its other units keep their state (armed, open with a push
    /// pending, hot, resting, final), so the title reads them, and writes
    /// them through the usual write guard, while the card owns the rest.
    /// Any other page (or a claim that leaves no unit out) is claimed whole,
    /// as before.
    pub fn claimed_units(&self, claims: &[(PhysPage, u16)]) -> Vec<GuardOp> {
        let mut inner = self.lock();
        let Inner {
            pages: table,
            sub,
            c,
            watch,
            ..
        } = &mut *inner;
        let mut ops = Vec::with_capacity(claims.len());
        for &(page, mask) in claims {
            if mask == 0 {
                continue;
            }
            let g = table.get_or_insert_with(page, || PageGuard::new(*sub));
            if g.protect == Protect::NoAccess {
                continue;
            }
            if g.protect == Protect::WriteGuard
                && g.card
                && g.watched == 0
                && (g.part | mask) != ALL
            {
                let new = mask & !g.part;
                if new == 0 {
                    continue;
                }
                g.part |= new;
                let hot = g.hot & new;
                if hot != 0 {
                    g.hot &= !hot;
                    c.hot_units -= u64::from(hot.count_ones());
                }
                g.probe &= !new;
                end_final(c, g, new, EndWhy::Claimed);
                g.armed &= !new;
                g.rest &= !new;
                g.seq &= !new;
                // The card may write these units: what was pushed there is
                // no longer what the card holds.
                g.hashed &= !new;
                ops.push(GuardOp {
                    page,
                    units: new,
                    to: Protect::NoAccess,
                });
                continue;
            }
            g.part = 0;
            g.card = true;
            if g.watched != 0 {
                watch.c.claimed += 1;
                // Card-owned from here: own stores fault and fetch first
                // (`own_write.rs`).
                watch.own_invalidate_page(page);
            }
            clear_hot(c, g);
            end_final(c, g, ALL, EndWhy::Claimed);
            g.armed = 0;
            // The card may write the page now: what was pushed is no longer
            // what the card holds.
            g.hashed = 0;
            set_protect(c, g, Protect::NoAccess);
            table.nox_entered(page);
            ops.push(GuardOp {
                page,
                units: ALL,
                to: Protect::NoAccess,
            });
        }
        ops
    }

    /// The pages are gone (or are given up): open, forgotten. A CPU watch
    /// that showed one of them no longer has a page there.
    pub fn forget(&self, pages: &[PhysPage]) -> Vec<GuardOp> {
        let mut inner = self.lock();
        let Inner {
            pages: table,
            hot_pages,
            rest_pages,
            c,
            watch,
            ..
        } = &mut *inner;
        let mut ops = Vec::with_capacity(pages.len());
        for &page in pages {
            watch.forget_page(page);
            let Some(mut g) = table.remove(&page) else {
                continue;
            };
            clear_hot(c, &mut g);
            end_final(c, &mut g, ALL, EndWhy::Forgot);
            hot_pages.remove(&page);
            rest_pages.remove(&page);
            if g.protect != Protect::Open {
                c.guarded_pages -= 1;
                ops.push(GuardOp {
                    page,
                    units: ALL,
                    to: Protect::Open,
                });
            }
        }
        ops
    }

    /// Pre-hashes one push run's whole 4 KiB units directly from title bytes
    /// (lock-free, safe to run in parallel across threads inside
    /// `with_page_bytes`). Pass the result slice to [`GuardTable::judge_prehashed`].
    pub fn hash_run(run: PhysRange, bytes: &[u8]) -> PrehashedRun {
        let unit = UNIT as u64;
        let off = run.offset as u64;
        let len = run.len as u64;
        if len == 0 || bytes.len() as u64 != len || off + len > crate::PAGE {
            return PrehashedRun {
                run,
                first: 0,
                end: 0,
                partial: if len == 0 { 0 } else { u16::MAX },
                hashes: [0; N],
            };
        }
        let first = off.div_ceil(unit);
        let end = (off + len) / unit;
        let mut hashes = [0u64; N];
        for u in first..end {
            let s = (u * unit - off) as usize;
            if u + 1 < end {
                // The next unit's head loads (NTA) while this one hashes.
                prefetch_unit_head_nta(&bytes[s + UNIT as usize..s + 2 * UNIT as usize]);
            }
            hashes[u as usize] = hash_unit(&bytes[s..s + UNIT as usize]);
        }
        let mut partial = 0u16;
        if off % unit != 0 {
            partial |= 1 << (off / unit);
        }
        if (off + len) % unit != 0 {
            partial |= 1 << ((off + len) / unit);
        }
        PrehashedRun {
            run,
            first: first as u8,
            end: end as u8,
            partial,
            hashes,
        }
    }

    /// Same-value filter for a batch of [`PrehashedRun`]s under **one** lock
    /// of the guard table (instead of locking once per run). Returns a `bool`
    /// per input run: `true` if the run differs and must be pushed.
    pub fn judge_prehashed(&self, runs: &[PrehashedRun]) -> Vec<bool> {
        let mut out = Vec::with_capacity(runs.len());
        let mut inner = self.lock();
        let Inner { pages, sub, c, .. } = &mut *inner;
        for r in runs {
            if r.run.len == 0 {
                out.push(false);
                continue;
            }
            if r.partial == u16::MAX {
                out.push(true);
                continue;
            }
            let g = pages.get_or_insert_with(r.run.page, || PageGuard::new(*sub));
            g.hashed &= !r.partial;
            let mut differs = r.partial != 0;
            for u in (r.first as usize)..(r.end as usize) {
                let bit = 1u16 << u;
                if g.hashed & bit == 0 || g.hashes[u] != r.hashes[u] {
                    differs = true;
                    g.hashes[u] = r.hashes[u];
                    g.hashed |= bit;
                    g.changed_frame |= bit;
                    g.streak[u] = 0;
                }
            }
            if !differs {
                c.same_value_drops += (r.end - r.first) as u64;
            }
            out.push(differs);
        }
        out
    }

    /// W40-3 ([`crate::engine::hot_prejudge_on`]): for each of the carry's
    /// hot runs, hashed at the submission's start ([`hash_run`](Self::hash_run)),
    /// whether it is kept out of this submission's pushes: every unit of it
    /// is a whole, open hot unit (hot, not armed, not probing, not resting,
    /// neither final nor final-pending, on a write-guarded page) whose hash
    /// equals its last push's. A kept run's units count as same-value drops,
    /// as the release's judge counts an unchanged run, and nothing else is
    /// recorded (that judge records nothing else for one). Every other run
    /// (`None`, changed, or with a unit not of that kind) is pushed and
    /// judged at the release, as before: its hashes are not recorded here.
    pub fn prejudge_hot(&self, runs: &[Option<PrehashedRun>]) -> Vec<Prejudged> {
        let mut out = Vec::with_capacity(runs.len());
        self.prejudge_hot_into(runs, &mut out);
        out
    }

    /// Wave H10b: zero-alloc [`prejudge_hot`](Self::prejudge_hot) into caller's
    /// scratch vector, caching the last looked-up `(PhysPage, &PageGuard)`
    /// across adjacent runs on the same page and checking `g.hashed & mask == mask`
    /// once per run instead of per unit.
    pub fn prejudge_hot_into(&self, runs: &[Option<PrehashedRun>], out: &mut Vec<Prejudged>) {
        out.clear();
        out.reserve(runs.len());
        // The runs that look their page up (the others are `Other` at once).
        let walked = |r: &PrehashedRun| r.run.len != 0 && r.partial == 0 && r.first < r.end;
        // Before the lock: whose pages they are (this also brings the runs,
        // some 160 bytes each, into this processor's cache).
        let JudgeScratch {
            mut pages_of,
            mut page_at,
            mut entries,
        } = JUDGE_SCRATCH.take();
        pages_of.clear();
        page_at.clear();
        entries.clear();
        for r in runs {
            page_at.push(match r {
                Some(r) if walked(r) => {
                    if pages_of.last() != Some(&r.run.page) {
                        pages_of.push(r.run.page);
                    }
                    pages_of.len() as u32
                }
                _ => 0,
            });
        }
        let t_wait = std::time::Instant::now();
        let mut inner = self.lock();
        let t_held = std::time::Instant::now();
        let Inner {
            pages,
            c,
            hot_rearm_force,
            hot_pf_force,
            pf_scratch,
            ..
        } = &mut *inner;
        // H18b-C: kept units count their unchanged streak (only with the
        // streak re-arm on: nothing else reads it).
        let count_streak = hot_rearm_force.map_or_else(hot_rearm_on, |f| f.0);
        let mut drops = 0u64;
        // A walked run's verdict from its page's entry.
        let mut judge = |g: &mut PageGuard, r: &PrehashedRun| -> Prejudged {
            let mask = unit_mask(r.run.offset, r.run.len);
            let other = g.armed | g.probe | g.rest | g.fin.fin | g.fin.pending;
            if g.protect != Protect::WriteGuard || g.hot & mask != mask || other & mask != 0 {
                return Prejudged::Other;
            }
            // (Whole masks, not a loop over the run's units: runs are one to a
            // few units long, which no branch predictor guesses.)
            let same = !g.hashed & mask == 0 && differing(&g.hashes, &r.hashes) & mask == 0;
            if same {
                drops += u64::from(r.end - r.first);
                if count_streak {
                    add_streak(&mut g.streak, mask);
                }
                Prejudged::Kept
            } else {
                Prejudged::Changed
            }
        };
        let pf = hot_pf_force.unwrap_or_else(hot_pf_on);
        if let GuardMap::Slab(slab) = &mut pages.map {
            // Every page's entry first, by one walk of the dense index, and all
            // their lines asked for at once: the misses overlap. (Asked for a
            // few pages ahead of the walk instead, a cold call took 1.3 times
            // as long.)
            slab.entries(&pages_of, &mut entries);
            if pf {
                for &n in &entries {
                    slab.prefetch(n);
                }
            }
            for (r, &at) in runs.iter().zip(&page_at) {
                let g = (at.checked_sub(1)).and_then(|at| slab.entry(entries[at as usize]));
                out.push(match (g, r) {
                    (Some(g), Some(r)) => judge(g, r),
                    _ => Prejudged::Other,
                });
            }
        } else if pf {
            // H20: first every entry found (once per page, as the walk
            // finds it: a page equal to the walked run's before it is not
            // looked up again) and its lines asked for; then the walk, from
            // the entries found, with no second look-up.
            pf_scratch.clear();
            let mut last_page: Option<PhysPage> = None;
            for r in runs.iter().flatten().filter(|r| walked(r)) {
                if last_page != Some(r.run.page) {
                    last_page = Some(r.run.page);
                    pf_scratch.push(match pages.get_mut(&r.run.page) {
                        Some(g) => {
                            prefetch_guard(g);
                            std::ptr::from_mut(g) as usize
                        }
                        None => 0,
                    });
                }
            }
            let (mut next, mut cur) = (0usize, 0usize);
            let mut last_page: Option<PhysPage> = None;
            for r in runs {
                let Some(r) = r.as_ref().filter(|r| walked(r)) else {
                    out.push(Prejudged::Other);
                    continue;
                };
                if last_page != Some(r.run.page) {
                    last_page = Some(r.run.page);
                    cur = pf_scratch[next];
                    next += 1;
                }
                if cur == 0 {
                    out.push(Prejudged::Other);
                    continue;
                }
                // SAFETY: `cur` is the address of this page's entry in
                // `pages.map`, found above under this hold of the lock
                // (the same walked runs in the same order, so `next` meets
                // the same pages). Nothing inserts into or removes from the
                // map between the two passes (only this loop touches it,
                // in place), so no entry has moved, and this is the only
                // reference to it now.
                let g = unsafe { &mut *(cur as *mut PageGuard) };
                out.push(judge(g, r));
            }
        } else {
            let mut last_page: Option<PhysPage> = None;
            let mut last: Option<&mut PageGuard> = None;
            for r in runs {
                let Some(r) = r.as_ref().filter(|r| walked(r)) else {
                    out.push(Prejudged::Other);
                    continue;
                };
                if last_page != Some(r.run.page) {
                    last = pages.get_mut(&r.run.page);
                    last_page = Some(r.run.page);
                }
                let Some(g) = last.as_deref_mut() else {
                    out.push(Prejudged::Other);
                    continue;
                };
                out.push(judge(g, r));
            }
        }
        c.same_value_drops += drops;
        drop(inner);
        use std::sync::atomic::Ordering::Relaxed;
        JUDGE_SCRATCH.set(JudgeScratch {
            pages_of,
            page_at,
            entries,
        });
        HOT_JUDGE_C[0].fetch_add(1, Relaxed);
        HOT_JUDGE_C[1].fetch_add((t_held - t_wait).as_nanos() as u64, Relaxed);
        HOT_JUDGE_C[2].fetch_add(t_held.elapsed().as_nanos() as u64, Relaxed);
    }

    /// W40-3 tests: a page's hot, probing and armed units, and its recorded
    /// push hashes (which units have one, and the hashes).
    #[cfg(test)]
    pub(crate) fn hot_state(&self, page: PhysPage) -> Option<(u16, u16, u16, u16, [u64; N])> {
        self.lock()
            .pages
            .get(&page)
            .map(|g| (g.hot, g.probe, g.armed, g.hashed, g.hashes))
    }

    /// W40-3: `units` counted by [`prejudge_hot`](Self::prejudge_hot) as
    /// same-value drops are not (their runs are pushed and judged after
    /// all, or left the plan).
    pub fn uncount_drops(&self, units: u64) {
        let mut inner = self.lock();
        inner.c.same_value_drops = inner.c.same_value_drops.saturating_sub(units);
    }

    /// Wave 33: zero-copy `judge_prehashed` over `Option<PrehashedRun>` slots
    /// (skips `None` entries directly without allocating/copying `valid_runs`).
    pub fn judge_prehashed_opt(&self, runs: &[Option<PrehashedRun>], out: &mut Vec<bool>) {
        out.clear();
        out.reserve(runs.len());
        let mut inner = self.lock();
        let Inner {
            pages,
            sub,
            c,
            w28b_force,
            ..
        } = &mut *inner;
        // Wave 28B: the page entry found once for the judged runs of it that
        // come together (each run is still judged on its own, in order).
        let w28 = w28b_force.unwrap_or_else(crate::w28b::on);
        let judged = |r: &PrehashedRun| r.run.len != 0 && r.partial != u16::MAX;
        let judge = |g: &mut PageGuard, r: &PrehashedRun, c: &mut GuardCounters| -> bool {
            g.hashed &= !r.partial;
            let mut differs = r.partial != 0;
            for u in (r.first as usize)..(r.end as usize) {
                let bit = 1u16 << u;
                if g.hashed & bit == 0 || g.hashes[u] != r.hashes[u] {
                    differs = true;
                    g.hashes[u] = r.hashes[u];
                    g.hashed |= bit;
                    g.changed_frame |= bit;
                    g.streak[u] = 0;
                }
            }
            if !differs {
                c.same_value_drops += (r.end - r.first) as u64;
            }
            differs
        };
        let mut i = 0;
        while i < runs.len() {
            let Some(r) = &runs[i] else {
                out.push(false);
                i += 1;
                continue;
            };
            i += 1;
            if r.run.len == 0 {
                out.push(false);
                continue;
            }
            if r.partial == u16::MAX {
                out.push(true);
                continue;
            }
            let g = pages.get_or_insert_with(r.run.page, || PageGuard::new(*sub));
            out.push(judge(g, r, c));
            if w28 {
                while let Some(Some(r2)) = runs.get(i)
                    && r2.run.page == r.run.page
                    && judged(r2)
                {
                    out.push(judge(g, r2, c));
                    i += 1;
                }
            }
        }
    }

    /// Same-value filter for one push of `run`, whose bytes are `bytes`:
    /// whether they differ from the last push of the same units (whole
    /// units only; partial units always count as changed). Records the new
    /// hash.
    ///
    /// A run with several whole units is dropped only if every one of them
    /// is unchanged; if any differs (or the run has a partial unit) the whole
    /// run is pushed and every whole unit's hash is recorded. A partial unit
    /// also forgets that unit's stored hash: the card's bytes there are then
    /// neither the old nor the new whole unit, so a later whole push must
    /// not be compared against it.
    pub fn changed(&self, run: PhysRange, bytes: &[u8]) -> bool {
        let unit = UNIT as u64;
        let off = run.offset as u64;
        let len = run.len as u64;
        if len == 0 {
            return false;
        }
        if bytes.len() as u64 != len || off + len > crate::PAGE {
            // Not a push we can compare: let it through, record nothing.
            return true;
        }
        let first = off.div_ceil(unit);
        let end = (off + len) / unit;
        let mut hashes = [0u64; N];
        for u in first..end {
            let s = (u * unit - off) as usize;
            if u + 1 < end {
                // The next unit's head loads (NTA) while this one hashes.
                prefetch_unit_head_nta(&bytes[s + UNIT as usize..s + 2 * UNIT as usize]);
            }
            hashes[u as usize] = hash_unit(&bytes[s..s + UNIT as usize]);
        }
        let mut partial = 0u16;
        if off % unit != 0 {
            partial |= 1 << (off / unit);
        }
        if (off + len) % unit != 0 {
            partial |= 1 << ((off + len) / unit);
        }

        let mut inner = self.lock();
        let Inner { pages, sub, c, .. } = &mut *inner;
        let g = pages.get_or_insert_with(run.page, || PageGuard::new(*sub));
        g.hashed &= !partial;
        let mut differs = partial != 0;
        for u in first..end {
            let (u, bit) = (u as usize, 1u16 << u);
            if g.hashed & bit == 0 || g.hashes[u] != hashes[u] {
                differs = true;
                g.hashes[u] = hashes[u];
                g.hashed |= bit;
                g.streak[u] = 0;
            }
        }
        if !differs {
            c.same_value_drops += end - first;
        }
        differs
    }

    /// `page`'s protection if the table tracks it (an entry exists once the
    /// page was backed, claimed or had a push hashed), `None` if it never
    /// did: a protection on a view of such a page is not ours.
    pub fn tracked(&self, page: PhysPage) -> Option<Protect> {
        self.lock().pages.get(&page).map(|g| g.protect)
    }

    /// [`tracked`](GuardTable::tracked) with the page's armed units (the OS
    /// truth of a write-guarded page's units; all of a no-access page's).
    pub fn tracked_units(&self, page: PhysPage) -> Option<(Protect, u16)> {
        self.lock().pages.get(&page).map(|g| {
            let units = match g.protect {
                Protect::Open => 0,
                Protect::WriteGuard => g.armed,
                Protect::NoAccess => ALL,
            };
            (g.protect, units)
        })
    }

    /// W41-2: the units the card claimed of a write-guarded page (no access
    /// at every view while the page's other units are as
    /// [`tracked_units`](GuardTable::tracked_units) says); 0 for any other
    /// page (a no-access page is no-access whole).
    pub fn part_units(&self, page: PhysPage) -> u16 {
        self.lock().pages.get(&page).map_or(0, |g| g.part)
    }

    /// [`part_units`](GuardTable::part_units) of each of `pages`, in one
    /// hold of the table's lock.
    pub fn part_units_many(&self, pages: &[PhysPage]) -> Vec<u16> {
        let inner = self.lock();
        pages
            .iter()
            .map(|p| inner.pages.get(p).map_or(0, |g| g.part))
            .collect()
    }

    /// Whether each of `pages` is nobody's here: not tracked, or tracked open
    /// with no watch over it and not the card's ([`crate::engine::prearm`]).
    pub fn unguarded_many(&self, pages: &[PhysPage]) -> Vec<bool> {
        let inner = self.lock();
        pages
            .iter()
            .map(|p| {
                (inner.pages.get(p))
                    .is_none_or(|g| g.protect == Protect::Open && g.watched == 0 && !g.card)
            })
            .collect()
    }

    /// The units of each of `pages` that are open as far as the table goes (of
    /// a page it does not track, all): closed at a view, they only wait for a
    /// fault to open them there.
    pub fn open_units_many(&self, pages: &[PhysPage]) -> Vec<u16> {
        let inner = self.lock();
        pages
            .iter()
            .map(|p| {
                inner.pages.get(p).map_or(ALL, |g| match g.protect {
                    Protect::Open => ALL,
                    Protect::WriteGuard => !(g.armed | g.part),
                    Protect::NoAccess => 0,
                })
            })
            .collect()
    }

    /// W41-2: the units of `page` a touch of fetches: every unit of a
    /// no-access page, the card's units of a write-guarded one, else none.
    pub fn no_access_units(&self, page: PhysPage) -> u16 {
        self.lock().pages.get(&page).map_or(0, |g| match g.protect {
            Protect::NoAccess => ALL,
            Protect::WriteGuard => g.part,
            Protect::Open => 0,
        })
    }

    /// [`no_access_units`](GuardTable::no_access_units) of each of `pages`, in
    /// one hold of the table's lock.
    pub fn no_access_units_many(&self, pages: &[PhysPage]) -> Vec<u16> {
        let inner = self.lock();
        pages
            .iter()
            .map(|p| {
                inner.pages.get(p).map_or(0, |g| match g.protect {
                    Protect::NoAccess => ALL,
                    Protect::WriteGuard => g.part,
                    Protect::Open => 0,
                })
            })
            .collect()
    }

    /// W41-2: [`no_access_many`](GuardTable::no_access_many) for claims of
    /// units: whether every unit of each claim is no-access now (so the
    /// claim again changes nothing here). A whole claim asks the no-access
    /// mirror only; a claim of some units looks at the page itself when the
    /// mirror does not have it whole.
    pub fn claimed_steady_many(&self, claims: &[(PhysPage, u16)]) -> Vec<bool> {
        let pages: Vec<PhysPage> = claims.iter().map(|c| c.0).collect();
        let mut out = self.no_access_many(&pages);
        if claims.iter().zip(&out).any(|(c, &b)| !b && c.1 != ALL) {
            let inner = self.lock();
            for ((page, mask), b) in claims.iter().zip(out.iter_mut()) {
                if !*b && *mask != ALL {
                    *b = inner.pages.get(page).is_some_and(|g| {
                        g.protect == Protect::WriteGuard && g.part & mask == *mask
                    });
                }
            }
        }
        out
    }

    /// Wave 15B: bytes the no-access mirror holds, and its pages.
    pub fn nox_state(&self) -> (usize, usize) {
        let inner = self.lock();
        (inner.pages.nox.bytes(), inner.pages.nox.len())
    }

    /// Tests: whether the mirror followed every move so far (no rebuild
    /// due).
    #[cfg(test)]
    pub(crate) fn nox_in_sync(&self) -> bool {
        let inner = self.lock();
        inner.pages.synced == inner.c.no_access_moves
    }

    /// Tests: the no-access mirror (brought up to date) is the map's.
    #[cfg(test)]
    pub(crate) fn check_no_access_mirror(&self) {
        let mut inner = self.lock();
        let Inner {
            pages: table, c, ..
        } = &mut *inner;
        table.sync_nox(c.no_access_moves);
        table.check_nox();
    }

    /// Wave 14A (`VICTORY_VK_MEM_CLAIMS_OPT`): whether each of `pages` is
    /// no-access now (claimed, so a claim again changes nothing here:
    /// [`claimed`](GuardTable::claimed) passes such a page over), in one hold
    /// of the table's lock.
    ///
    /// Wave 15B ([`dense_opt_on`](crate::own::slots::dense_opt_on)): from
    /// the dense mirror (`GuardPages`), one walk in page order.
    pub fn no_access_many(&self, pages: &[PhysPage]) -> Vec<bool> {
        if crate::own::slots::dense_opt_on() {
            let mut inner = self.lock();
            let Inner {
                pages: table, c, ..
            } = &mut *inner;
            table.sync_nox(c.no_access_moves);
            // Tests check the mirror at every look (not the benches' big
            // tables).
            #[cfg(test)]
            if table.map.len() <= 4096 {
                table.check_nox();
            }
            let mut out = vec![false; pages.len()];
            table.nox.get_many(pages, |i, b| out[i] = b);
            return out;
        }
        let inner = self.lock();
        pages
            .iter()
            .map(|p| {
                inner
                    .pages
                    .get(p)
                    .is_some_and(|g| g.protect == Protect::NoAccess)
            })
            .collect()
    }

    /// [`tracked_units`](GuardTable::tracked_units) of each of `pages`, in
    /// one hold of the table's lock.
    pub fn tracked_units_many(&self, pages: &[PhysPage]) -> Vec<Option<(Protect, u16)>> {
        let inner = self.lock();
        let mut split = [0u64; 4];
        let out = pages
            .iter()
            .map(|p| {
                inner.pages.get(p).map(|g| {
                    let units = match g.protect {
                        Protect::Open => 0,
                        Protect::WriteGuard => g.armed,
                        Protect::NoAccess => ALL,
                    };
                    if units != 0 {
                        split[new_view_kind(g)] += 1;
                    }
                    (g.protect, units)
                })
            })
            .collect();
        for (k, n) in split.into_iter().enumerate() {
            if n != 0 {
                NEW_VIEW_SPLIT[k].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
            }
        }
        out
    }

    /// [`tracked_units_many`](GuardTable::tracked_units_many) for new views
    /// of `pages` at the 64 KiB virtual pages `vas` (xmem's batched new
    /// view), with the lazy-page rule (`VICTORY_VK_NEW_VIEW_LAZY_OPEN`,
    /// default on): a page a remap took out of its last texture guard and
    /// kept armed (`RemapModes::lazy`: no guard, no CPU watch, not the
    /// card's) protects nobody's bytes, so its new view is not protected,
    /// and the table drops its armed units (they are open in the table; its
    /// old views keep their read-only units, stricter than the table, as a
    /// fault's view-only open leaves them under xmem's shadow). Only when no
    /// watch covers `va`: a guard there links the page right after (the
    /// map's own watch changes), and its armed units count for it.
    ///
    /// Safe as the shadow's stricter views are: a store through an old view
    /// faults and opens the page everywhere (the lazy path of
    /// [`on_touch_marks`](GuardTable::on_touch_marks)), a guard or the card
    /// that takes the page later arms it at every view, and a kernel write
    /// opens every unit it writes at every view (`kernel_open`). Run 1967:
    /// all of xmem's ~37k new-view `VirtualProtect`s a 10 s were for lazy
    /// pages.
    pub fn new_view_units_many(
        &self,
        pages: &[PhysPage],
        vas: &[u64],
    ) -> Vec<Option<(Protect, u16)>> {
        let lazy_open = new_view_lazy_open_on();
        let mut inner = self.lock();
        let Inner {
            pages: table,
            watch,
            ..
        } = &mut *inner;
        let mut split = [0u64; 5];
        let out = pages
            .iter()
            .enumerate()
            .map(|(k, p)| {
                let g = table.get_mut(p)?;
                let mut units = match g.protect {
                    Protect::Open => 0,
                    Protect::WriteGuard => g.armed,
                    Protect::NoAccess => ALL,
                };
                if units != 0 {
                    let kind = new_view_kind(g);
                    if lazy_open
                        && kind == 3
                        && g.protect == Protect::WriteGuard
                        && vas.get(k).is_some_and(|va| !watch.covers_va(*va))
                    {
                        // Lazy: open in the table, nothing set at this view.
                        g.armed = 0;
                        units = 0;
                        split[4] += 1;
                    } else {
                        split[kind] += 1;
                    }
                }
                Some((g.protect, units))
            })
            .collect();
        for (k, n) in split.into_iter().enumerate() {
            if n != 0 {
                NEW_VIEW_SPLIT[k].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
            }
        }
        out
    }

    pub fn protection(&self, page: PhysPage) -> Protect {
        self.lock()
            .pages
            .get(&page)
            .map_or(Protect::Open, |g| g.protect)
    }

    pub fn counters(&self) -> GuardCounters {
        self.lock().c
    }

    // ---- the final class (`final_class.rs`) --------------------------------

    /// A kernel write over `runs` ended: their whole units on backed,
    /// write-guarded pages (not watched) become final at their next push.
    /// Returns the units marked.
    pub fn mark_final_pending(&self, runs: &[PhysRange]) -> u64 {
        let mut inner = self.lock();
        let Inner {
            pages, c, watch, ..
        } = &mut *inner;
        let mut n = 0;
        for (page, mask) in crate::final_class::whole_units(runs) {
            let Some(g) = pages.get_mut(&page) else {
                continue;
            };
            if g.protect != Protect::WriteGuard || !g.card {
                continue;
            }
            // A page the title stored into lately (any unit faulted in the
            // hot window) is not write-once: none of it becomes final.
            let faulted = g.hist[..W].iter().fold(0u16, |a, h| a | h);
            // W41-2: never the card's units of the page.
            let mut m = mask & !g.watched & !g.fin.fin & !g.part;
            if faulted != 0 {
                c.final_skipped_faulted += u64::from(m.count_ones());
                continue;
            }
            // Units another kernel write is still under way on: their bytes
            // are not this write's last (that write ends the generation
            // again when it ends; it marks them itself).
            let pinned = m & watch.pinned_units(page);
            if pinned != 0 {
                c.final_skipped_pinned += u64::from(pinned.count_ones());
                m &= !pinned;
            }
            g.fin.mark_pending(m);
            n += u64::from(m.count_ones());
        }
        n
    }

    /// A known write (ours or the kernel's, recorded) touched `runs`: the
    /// final generation of every unit it touches, even in part, ends there
    /// (pending ones too). Returns the units that were final or pending.
    pub fn end_final_runs(&self, runs: &[PhysRange]) -> u64 {
        let mut inner = self.lock();
        let Inner { pages, c, .. } = &mut *inner;
        let mut n = 0;
        for r in runs {
            let Some(g) = pages.get_mut(&r.page) else {
                continue;
            };
            let m = unit_mask(r.offset, r.len) & (g.fin.fin | g.fin.pending);
            if m == 0 {
                continue;
            }
            end_final(c, g, m, EndWhy::Runs);
            n += u64::from(m.count_ones());
        }
        c.final_known_ended += n;
        n
    }

    /// A write through a view of our own over `runs` is about to start (no
    /// guard sees it, and it is recorded only once its bytes are there,
    /// maybe much later: `VICTORY_VK_DS_BATCH_NOTIFY`). The final
    /// generation of every unit it touches ends now, before any of its
    /// bytes change, as a kernel write's does at its open. Returns the units
    /// that were final or pending.
    pub fn view_will_write(&self, runs: &[PhysRange]) -> u64 {
        let mut inner = self.lock();
        let Inner { pages, c, .. } = &mut *inner;
        let mut n = 0;
        for r in runs {
            let Some(g) = pages.get_mut(&r.page) else {
                continue;
            };
            let m = unit_mask(r.offset, r.len) & (g.fin.fin | g.fin.pending);
            if m == 0 {
                continue;
            }
            end_final(c, g, m, EndWhy::View);
            n += u64::from(m.count_ones());
        }
        c.final_view_ended += n;
        n
    }

    /// A title hook (`finals.rs`) says the whole units `units` are final:
    /// on a backed, write-guarded page, a unit not watched by a texture or
    /// CPU guard and not under a kernel write becomes final at once if it is
    /// armed and nothing of it waits to be pushed (not hot, resting or
    /// probed), else final-pending (final at its next push, which a hot,
    /// resting or written unit gets). Unlike
    /// [`mark_final_pending`](GuardTable::mark_final_pending) a page the
    /// title stored into lately is no reason to refuse: the title's own
    /// call says it is done.
    pub fn mark_final_hooked(&self, units: &[(PhysPage, u16)]) -> HookMark {
        let mut inner = self.lock();
        let Inner {
            pages,
            c,
            watch,
            finalized,
            ..
        } = &mut *inner;
        let check = cfg!(test) || crate::final_class::final_check_on();
        let mut m_out = HookMark::default();
        for &(page, mask) in units {
            if mask == 0 {
                continue;
            }
            let Some(g) = pages.get_mut(&page) else {
                m_out.unguarded += u64::from(mask.count_ones());
                continue;
            };
            if g.protect != Protect::WriteGuard || !g.card {
                m_out.unguarded += u64::from(mask.count_ones());
                continue;
            }
            // W41-2: the card's units of the page are not guarded by us now.
            let claimed = mask & g.part;
            m_out.unguarded += u64::from(claimed.count_ones());
            let mask = mask & !g.part;
            let watched = mask & g.watched;
            m_out.watched += u64::from(watched.count_ones());
            let mut m = mask & !g.watched;
            let pinned = m & watch.pinned_units(page);
            if pinned != 0 {
                m_out.pinned += u64::from(pinned.count_ones());
                m &= !pinned;
            }
            // Final already (an earlier statement or a kernel write): the
            // hook's now.
            let already = m & g.fin.fin;
            g.fin.hooked |= already;
            m &= !g.fin.fin;
            if m == 0 {
                continue;
            }
            let busy = m & (!g.armed | g.hot | g.probe | g.rest);
            let now = m & !busy;
            if now != 0 {
                g.fin.mark_hooked_now(now);
                let n = u64::from(now.count_ones());
                c.final_units += n;
                c.final_made += n;
                m_out.now += n;
                if check {
                    finalized.push((page, now));
                }
            }
            if busy != 0 {
                g.fin.mark_hooked_pending(busy);
                m_out.pending += u64::from(busy.count_ones());
            }
        }
        m_out
    }

    /// A title end event (`finals.rs`) over `units`: every final or pending
    /// unit there (any class, `hooked_only` false; else only the units a
    /// hook marked) leaves the final class, and the final ones that are open
    /// (no guard while final) are armed again, so the title's next store
    /// there faults as on any guarded unit. Returns those OS changes (to
    /// apply under the protect lock before the title's call goes on), the
    /// units ended and the units re-armed.
    pub fn end_final_hooked(
        &self,
        units: &[(PhysPage, u16)],
        hooked_only: bool,
    ) -> (Vec<GuardOp>, u64, u64) {
        let mut inner = self.lock();
        let Inner {
            pages, c, watch, ..
        } = &mut *inner;
        let mut raw: Vec<(PhysPage, u16)> = Vec::new();
        let (mut ended, mut rearmed) = (0u64, 0u64);
        for &(page, mask) in units {
            let Some(g) = pages.get_mut(&page) else {
                continue;
            };
            let mut m = mask & (g.fin.fin | g.fin.pending);
            if hooked_only {
                m &= g.fin.hooked;
            }
            if m == 0 {
                continue;
            }
            let was_fin = g.fin.fin & m;
            ended += u64::from(m.count_ones());
            end_final(c, g, m, EndWhy::Hook);
            let arm = was_fin & !g.armed;
            if arm != 0 && g.protect == Protect::WriteGuard {
                g.armed |= arm;
                g.rest &= !arm;
                let now_t = rest_now();
                for u in 0..N {
                    if arm & (1 << u) != 0 {
                        g.stamp[u] = now_t;
                    }
                }
                rearmed += u64::from(arm.count_ones());
                raw.push((page, arm));
            }
        }
        for &(p, m) in &raw {
            watch.rearmed(p, m);
        }
        (merge_ops(raw, Protect::WriteGuard), ended, rearmed)
    }

    /// The final, pending and hooked units of each page (tests, reports).
    pub fn final_state(&self, page: PhysPage) -> crate::final_class::FinalUnits {
        self.lock()
            .pages
            .get(&page)
            .map_or_else(Default::default, |g| g.fin)
    }

    /// Whether each unit of `page` is armed now (tests).
    pub fn armed_mask(&self, page: PhysPage) -> u16 {
        self.lock().pages.get(&page).map_or(0, |g| g.armed)
    }

    /// A page's units that faulted in the hot window, and its final units
    /// (the verifier's report).
    pub fn final_page_state(&self, page: PhysPage) -> (u16, u16) {
        let inner = self.lock();
        inner.pages.get(&page).map_or((0, 0), |g| {
            (g.hist[..W].iter().fold(0u16, |a, h| a | h), g.fin.fin)
        })
    }

    /// The units made final since the last call (filled only while the
    /// verifier is on).
    pub fn take_finalized(&self) -> Vec<(PhysPage, u16)> {
        std::mem::take(&mut self.lock().finalized)
    }

    /// The units of each page in a CPU watch or texture-source guard (0:
    /// none, or not tracked): a title store there faults into the watch,
    /// with or without card backing.
    pub fn watched_masks(&self, pages: &[PhysPage]) -> Vec<u16> {
        let inner = self.lock();
        pages
            .iter()
            .map(|p| inner.pages.get(p).map_or(0, |g| g.watched))
            .collect()
    }

    /// The final units of each page (0: none, or not tracked).
    pub fn final_masks(&self, pages: &[PhysPage]) -> Vec<u16> {
        let inner = self.lock();
        pages
            .iter()
            .map(|p| inner.pages.get(p).map_or(0, |g| g.fin.fin))
            .collect()
    }

    /// The verifier found `units` of `page` changed: they leave the final
    /// class and are armed again (returned as ops) so the next store faults
    /// as on any guarded unit. The caller pushes their current bytes.
    pub fn unfinal(&self, page: PhysPage, units: u16) -> Vec<GuardOp> {
        let mut inner = self.lock();
        let Inner { pages, c, .. } = &mut *inner;
        let Some(g) = pages.get_mut(&page) else {
            return Vec::new();
        };
        let was = g.fin.fin & units;
        end_final(c, g, units, EndWhy::Check);
        if was == 0 || g.protect != Protect::WriteGuard {
            return Vec::new();
        }
        g.armed |= was;
        vec![GuardOp {
            page,
            units: was,
            to: Protect::WriteGuard,
        }]
    }

    /// Top 6 16 MiB VA buckets of currently hot units (periodic diagnostic).
    pub fn hot_report(&self, pages: &crate::page::PageTable) -> String {
        let hot_list: Vec<(PhysPage, u32)> = {
            let inner = self.lock();
            inner
                .hot_pages
                .iter()
                .filter_map(|&p| {
                    let n = inner.pages.get(&p).map_or(0, |pg| pg.hot.count_ones());
                    (n > 0).then_some((p, n))
                })
                .collect()
        };
        if hot_list.is_empty() {
            return String::from("none");
        }
        let mut buckets: HashMap<u64, u32> = HashMap::default();
        for (p, n) in hot_list {
            let va = pages.aliases(p).first().copied().unwrap_or(0);
            let bucket = va & !((16 << 20) - 1);
            *buckets.entry(bucket).or_insert(0) += n;
        }
        let mut sorted: Vec<(u64, u32)> = buckets.into_iter().collect();
        sorted.sort_by_key(|b| std::cmp::Reverse(b.1));
        sorted
            .into_iter()
            .take(6)
            .map(|(va, u)| format!("{va:#x}:{u}u({:.1}MB)", (u as f64 * 4.0) / 1024.0))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

impl Default for GuardTable {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GpuEpoch, SectionId};

    fn pg(page: u32) -> PhysPage {
        PhysPage {
            section: SectionId(1),
            page,
        }
    }
    fn unit_run(page: u32, unit: u32) -> PhysRange {
        PhysRange {
            page: pg(page),
            offset: unit * UNIT,
            len: UNIT,
        }
    }

    fn op(page: u32, units: u16, to: Protect) -> GuardOp {
        GuardOp {
            page: pg(page),
            units,
            to,
        }
    }

    /// Each unit's protection after `ops` applied one by one, in order.
    fn apply(ops: &[GuardOp]) -> std::collections::BTreeMap<(PhysPage, u32), Protect> {
        let mut m = std::collections::BTreeMap::new();
        for o in ops {
            for u in 0..16 {
                if o.units & (1 << u) != 0 {
                    m.insert((o.page, u), o.to);
                }
            }
        }
        m
    }

    #[test]
    fn fold_ops_without_a_repeated_page_is_the_ops_themselves() {
        let ops = [
            op(1, 0x00ff, Protect::WriteGuard),
            op(2, 0xffff, Protect::Open),
            op(3, 0x0001, Protect::NoAccess),
        ];
        let f = fold_ops(&ops);
        assert!(matches!(f, std::borrow::Cow::Borrowed(_)));
        assert_eq!(&*f, &ops);
        assert!(matches!(fold_ops(&[]), std::borrow::Cow::Borrowed(_)));
    }

    /// An open then a guard of the same units (a texture registered again,
    /// a page let go and taken back by remaps in one call): the guard is
    /// all that is left, so no order of applying them can leave a unit open.
    #[test]
    fn fold_ops_keeps_the_last_op_of_each_unit() {
        let ops = [
            op(1, 0xffff, Protect::Open),
            op(2, 0x000f, Protect::WriteGuard),
            op(1, 0x0ff0, Protect::WriteGuard),
        ];
        let f = fold_ops(&ops);
        assert_eq!(
            &*f,
            &[
                op(1, 0xf00f, Protect::Open),
                op(2, 0x000f, Protect::WriteGuard),
                op(1, 0x0ff0, Protect::WriteGuard),
            ]
        );
        // A later op that covers an earlier one whole drops it.
        let covered = [
            op(4, 0x0003, Protect::WriteGuard),
            op(4, 0x0007, Protect::Open),
        ];
        let f = fold_ops(&covered);
        assert_eq!(&*f, &[op(4, 0x0007, Protect::Open)]);
    }

    /// Folded ops name each unit once, so every order of applying them ends
    /// where applying the ops one by one does (many pages: the hashed path).
    #[test]
    fn folded_ops_applied_in_any_order_end_as_the_ops_in_order() {
        let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let tos = [Protect::Open, Protect::WriteGuard, Protect::NoAccess];
        for len in [2usize, 5, 16, 17, 40] {
            for _ in 0..200 {
                let ops: Vec<GuardOp> = (0..len)
                    .map(|_| {
                        let r = next();
                        op(
                            (r % 6) as u32,
                            (r >> 8) as u16 | 1,
                            tos[(r >> 40) as usize % 3],
                        )
                    })
                    .collect();
                let want = apply(&ops);
                let f = fold_ops(&ops);
                let mut seen = std::collections::BTreeSet::new();
                for o in f.iter() {
                    for u in 0..16 {
                        if o.units & (1 << u) != 0 {
                            assert!(seen.insert((o.page, u)), "a unit named twice: {ops:?}");
                        }
                    }
                }
                let mut rev: Vec<GuardOp> = f.iter().rev().copied().collect();
                assert_eq!(apply(&rev), want);
                rev.sort_unstable_by_key(|o| (o.units, o.page));
                assert_eq!(apply(&rev), want);
            }
        }
    }

    /// The prefetch changes nothing: a run hashes the same with it on, and
    /// as each unit hashed alone.
    #[test]
    fn hash_run_with_the_prefetch_hashes_each_unit_as_alone() {
        let bytes: Vec<u8> = (0..crate::PAGE as usize)
            .map(|i| (i * 31 % 251) as u8)
            .collect();
        let run = PhysRange {
            page: pg(1),
            offset: 0x1000,
            len: 0x5000,
        };
        let r = GuardTable::hash_run(run, &bytes[0x1000..0x6000]);
        for u in 1..6usize {
            assert_eq!(r.hashes[u], hash_unit(&bytes[u * 0x1000..(u + 1) * 0x1000]));
        }
        prefetch_unit(&bytes[..10]);
        prefetch_unit(&[]);
    }

    #[test]
    fn unbacked_pages_are_never_guarded() {
        let g = GuardTable::new();
        assert_eq!(g.protection(pg(1)), Protect::Open);
        assert_eq!(g.on_touch(pg(1), 0, true), Hit::NotOurs);
    }

    #[test]
    fn a_backed_page_faults_once_per_unit_until_pushed() {
        let g = GuardTable::new();
        let (ops, _) = g.after_push(&[pg(1)], &[]);
        assert_eq!(
            ops,
            vec![GuardOp {
                page: pg(1),
                units: 0xFFFF,
                to: Protect::WriteGuard
            }]
        );
        assert_eq!(
            g.on_touch(pg(1), 0x2010, true),
            Hit::Opened(GuardOp {
                page: pg(1),
                units: 1 << 2,
                to: Protect::Open
            })
        );
        // A read of a write-guarded page is not a fault of ours.
        assert_eq!(g.on_touch(pg(1), 0x5000, false), Hit::NotOurs);
        // Pushed: the unit is armed again.
        let (ops, hot) = g.after_push(&[], &[unit_run(1, 2)]);
        assert!(hot.is_empty());
        assert_eq!(
            ops,
            vec![GuardOp {
                page: pg(1),
                units: 1 << 2,
                to: Protect::WriteGuard
            }]
        );
        assert_eq!(g.counters().write_faults, 1);
    }

    #[test]
    fn a_hot_unit_stays_open_and_is_rechecked_once_in_64() {
        let g = GuardTable::new();
        g.after_push(&[pg(1)], &[]);
        // Faults in HOT_HITS consecutive submissions: hot.
        for _ in 0..HOT_HITS {
            assert!(matches!(g.on_touch(pg(1), 0, true), Hit::Opened(_)));
            g.after_push(&[], &[unit_run(1, 0)]);
        }
        assert_eq!(g.counters().hot_units, 1);
        // Hot: no re-arm, and pushed every submission without a fault.
        let mut rearmed_at = None;
        for i in 0..HOT_RECHECK + 1 {
            let (ops, hot) = g.after_push(&[], &[unit_run(1, 0)]);
            if ops.iter().any(|o| o.to == Protect::WriteGuard) {
                rearmed_at = Some(i);
                break;
            }
            assert_eq!(hot, vec![unit_run(1, 0)]);
        }
        assert!(
            rearmed_at.is_some(),
            "a hot unit is re-armed within HOT_RECHECK"
        );
    }

    #[test]
    fn a_unit_that_cools_is_not_hot_any_more() {
        let g = GuardTable::new();
        g.after_push(&[pg(1)], &[]);
        for _ in 0..HOT_HITS {
            g.on_touch(pg(1), 0, true);
            g.after_push(&[], &[unit_run(1, 0)]);
        }
        // Re-armed at the recheck and never written again: not hot.
        for _ in 0..HOT_RECHECK + HOT_WINDOW + 1 {
            g.after_push(&[], &[]);
        }
        assert_eq!(g.counters().hot_units, 0);
        assert_eq!(g.protection(pg(1)), Protect::WriteGuard);
    }

    /// Wave 15B: a move out of no-access the mirror did not follow (as a
    /// watch giving up a claimed page, `watch.rs`) is caught by the move
    /// count, and the next look rebuilds the mirror before it answers.
    #[test]
    fn w15b_an_unfollowed_move_rebuilds_the_mirror() {
        crate::own::slots::force_dense_here(Some(true));
        let g = GuardTable::new();
        g.after_push(&[pg(1), pg(2), pg(3)], &[]);
        g.claimed(&[pg(1), pg(2)]);
        assert!(g.nox_in_sync());
        assert_eq!(
            g.no_access_many(&[pg(1), pg(2), pg(3)]),
            vec![true, true, false]
        );
        {
            let mut inner = g.lock();
            let Inner { pages, c, .. } = &mut *inner;
            let pgd = pages.get_mut(&pg(2)).unwrap();
            set_protect(c, pgd, Protect::WriteGuard);
        }
        assert!(!g.nox_in_sync());
        assert_eq!(
            g.no_access_many(&[pg(1), pg(2), pg(3)]),
            vec![true, false, false]
        );
        assert!(g.nox_in_sync());
        g.check_no_access_mirror();
        // A page forgotten while no-access leaves no bit behind.
        g.forget(&[pg(1)]);
        assert!(g.nox_in_sync());
        assert_eq!(g.no_access_many(&[pg(1)]), vec![false]);
        g.check_no_access_mirror();
        // The map form answers the same.
        crate::own::slots::force_dense_here(Some(false));
        assert_eq!(
            g.no_access_many(&[pg(1), pg(2), pg(3)]),
            vec![false, false, false]
        );
        crate::own::slots::force_dense_here(None);
    }

    #[test]
    fn no_access_many_is_true_only_for_claimed_pages() {
        let g = GuardTable::new();
        g.after_push(&[pg(1), pg(2), pg(3)], &[]);
        g.claimed(&[pg(2), pg(3)]);
        g.finish_fetch(&[pg(3)]); // fetched back: write-guarded again
        // pg(4) was never seen; a claim again is still no-access.
        assert_eq!(
            g.no_access_many(&[pg(1), pg(2), pg(3), pg(4)]),
            vec![false, true, false, false]
        );
        assert!(
            g.claimed(&[pg(2)]).is_empty(),
            "a claim again changes nothing"
        );
        g.forget(&[pg(2)]);
        assert_eq!(g.no_access_many(&[pg(2)]), vec![false]);
    }

    #[test]
    fn claimed_pages_are_no_access_and_a_touch_fetches_then_write_guards() {
        let g = GuardTable::new();
        g.after_push(&[pg(4)], &[]);
        assert_eq!(
            g.claimed(&[pg(4)]),
            vec![GuardOp {
                page: pg(4),
                units: 0xFFFF,
                to: Protect::NoAccess
            }]
        );
        // The touch's plan comes from ownership (Engine::on_touch composes
        // them); here the table only says "fetch" for a no-access page.
        assert!(g.on_touch(pg(4), 8, false) == Hit::NoAccess);
        assert_eq!(
            g.finish_fetch(&[pg(4)]),
            vec![GuardOp {
                page: pg(4),
                units: 0xFFFF,
                to: Protect::WriteGuard
            }]
        );
        assert_eq!(g.protection(pg(4)), Protect::WriteGuard);
        assert_eq!(g.counters().fetch_faults, 1);
        let _ = GpuEpoch::default();
    }

    #[test]
    fn same_value_pushes_are_dropped() {
        let g = GuardTable::new();
        let a = vec![7u8; UNIT as usize];
        let mut b = a.clone();
        b[100] = 8;
        assert!(g.changed(unit_run(1, 3), &a)); // first push: changed
        assert!(!g.changed(unit_run(1, 3), &a)); // the same bytes again
        assert!(g.changed(unit_run(1, 3), &b));
        let part = PhysRange {
            page: pg(1),
            offset: 3 * UNIT,
            len: 16,
        };
        assert!(g.changed(part, &b[..16])); // partial units always count
        assert!(g.changed(part, &b[..16]));
        assert_eq!(g.counters().same_value_drops, 1);
    }

    #[test]
    fn forgotten_pages_open_and_stop_faulting() {
        let g = GuardTable::new();
        g.after_push(&[pg(2)], &[]);
        assert_eq!(
            g.forget(&[pg(2)]),
            vec![GuardOp {
                page: pg(2),
                units: 0xFFFF,
                to: Protect::Open
            }]
        );
        assert_eq!(g.on_touch(pg(2), 0, true), Hit::NotOurs);
        assert_eq!(g.counters().guarded_pages, 0);
    }

    // ---- WP-M6 additions ----------------------------------------------------

    /// Deterministic bytes (xorshift64*), different for each `seed`.
    fn pattern(seed: u64, len: usize) -> Vec<u8> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut v = Vec::with_capacity(len);
        while v.len() < len {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            v.extend_from_slice(&x.wrapping_mul(0x2545_F491_4F6C_DD1D).to_le_bytes());
        }
        v.truncate(len);
        v
    }

    /// Makes unit 0 of page 1 hot: backed, then HOT_HITS faults in
    /// consecutive submissions, each pushed.
    fn hot_unit_0(g: &GuardTable) {
        g.after_push(&[pg(1)], &[]);
        for _ in 0..HOT_HITS {
            assert!(matches!(g.on_touch(pg(1), 0, true), Hit::Opened(_)));
            g.after_push(&[], &[unit_run(1, 0)]);
        }
        assert_eq!(g.counters().hot_units, 1);
    }

    #[test]
    fn a_single_bit_flip_at_every_byte_position_is_seen() {
        let g = GuardTable::new();
        let run = unit_run(1, 5);
        let base = pattern(1, UNIT as usize);
        assert!(g.changed(run, &base));
        assert!(!g.changed(run, &base));
        let mut flipped = base.clone();
        // Two sweeps with a different bit at each byte (every bit of every
        // byte is covered by `the_hash_sees_every_bit_of_the_first_words`).
        for sweep in 0..2 {
            for pos in 0..UNIT as usize {
                let bit = (pos + 5 * sweep) % 8;
                flipped[pos] ^= 1 << bit;
                assert!(g.changed(run, &flipped), "flip of bit {bit} at byte {pos}");
                // Back to the base, which differs from the flipped hash.
                flipped[pos] ^= 1 << bit;
                assert!(g.changed(run, &flipped), "restore at byte {pos}");
            }
        }
        assert_eq!(g.counters().same_value_drops, 1);
        // And the state is still the base's hash.
        assert!(!g.changed(run, &base));
    }

    #[test]
    fn the_hash_sees_every_bit_of_the_first_and_last_words() {
        let base = pattern(10, UNIT as usize);
        let h0 = hash_unit(&base);
        let mut b = base.clone();
        for pos in (0..192).chain(UNIT as usize - 192..UNIT as usize) {
            for bit in 0..8 {
                b[pos] ^= 1 << bit;
                assert_ne!(hash_unit(&b), h0, "bit {bit} of byte {pos}");
                b[pos] ^= 1 << bit;
            }
        }
        assert_eq!(hash_unit(&b), h0);
    }

    #[test]
    fn the_hash_tells_zeros_ones_shifts_and_swaps_apart() {
        let zero = vec![0u8; UNIT as usize];
        let ones = vec![0xFFu8; UNIT as usize];
        let base = pattern(2, UNIT as usize);
        let mut shifted = base.clone();
        shifted.rotate_left(1);
        let mut swapped = base.clone();
        swapped.swap(0, 8);
        let mut swapped32 = base.clone();
        for i in 0..32 {
            swapped32.swap(i, 32 + i);
        }
        let hs: Vec<u64> = [&zero, &ones, &base, &shifted, &swapped, &swapped32]
            .iter()
            .map(|b| hash_unit(b))
            .collect();
        for i in 0..hs.len() {
            for j in i + 1..hs.len() {
                assert_ne!(hs[i], hs[j], "{i} vs {j}");
            }
        }
        assert_eq!(hash_unit(&base), hash_unit(&base.clone()));
    }

    #[test]
    fn changed_judges_a_multi_unit_run_as_a_whole() {
        let g = GuardTable::new();
        let run = PhysRange {
            page: pg(1),
            offset: UNIT,
            len: 3 * UNIT,
        };
        let a = pattern(3, 3 * UNIT as usize);
        assert!(g.changed(run, &a));
        assert!(!g.changed(run, &a));
        assert_eq!(g.counters().same_value_drops, 3);
        // One unit differs: the whole run goes, and all three hashes follow.
        let mut b = a.clone();
        b[2 * UNIT as usize + 7] ^= 0x10;
        assert!(g.changed(run, &b));
        assert!(!g.changed(run, &b));
        // Each unit is judged against its own last push.
        assert!(!g.changed(unit_run(1, 1), &b[..UNIT as usize]));
        assert!(!g.changed(unit_run(1, 3), &b[2 * UNIT as usize..]));
        assert!(g.changed(unit_run(1, 3), &a[2 * UNIT as usize..]));
        // Same bytes on another page or another unit are not compared.
        assert!(g.changed(unit_run(2, 1), &b[..UNIT as usize]));
        assert!(g.changed(unit_run(1, 4), &b[..UNIT as usize]));
    }

    #[test]
    fn changed_never_drops_what_it_cannot_compare() {
        let g = GuardTable::new();
        let a = pattern(4, UNIT as usize);
        // A short slice, an empty run and a run past the page.
        assert!(g.changed(unit_run(1, 0), &a[..16]));
        let empty = PhysRange {
            len: 0,
            ..unit_run(1, 0)
        };
        assert!(!g.changed(empty, &[]));
        let past = PhysRange {
            page: pg(1),
            offset: crate::PAGE as u32 - UNIT / 2,
            len: UNIT,
        };
        assert!(g.changed(past, &a));
        assert!(g.changed(past, &a));
        assert_eq!(g.counters().same_value_drops, 0);
    }

    #[test]
    fn a_partial_push_and_a_claim_forget_the_stored_hash() {
        let g = GuardTable::new();
        let a = pattern(5, UNIT as usize);
        assert!(g.changed(unit_run(1, 2), &a));
        assert!(!g.changed(unit_run(1, 2), &a));
        // A partial push of unit 2 changes the card's bytes: the next whole
        // push of the old bytes must go.
        let part = PhysRange {
            page: pg(1),
            offset: 2 * UNIT + 8,
            len: 16,
        };
        assert!(g.changed(part, &a[8..24]));
        assert!(g.changed(unit_run(1, 2), &a));
        assert!(!g.changed(unit_run(1, 2), &a));
        // The card claims the page, then the CPU gets it back and writes the
        // old bytes again: pushed.
        g.after_push(&[pg(1)], &[]);
        g.claimed(&[pg(1)]);
        g.finish_fetch(&[pg(1)]);
        assert!(g.changed(unit_run(1, 2), &a));
        // A run that straddles whole units and a partial tail pushes, and
        // keeps the whole units' hashes.
        let straddle = PhysRange {
            page: pg(1),
            offset: 0,
            len: 3 * UNIT + 100,
        };
        let big = pattern(6, 3 * UNIT as usize + 100);
        assert!(g.changed(straddle, &big));
        assert!(g.changed(straddle, &big));
        assert!(!g.changed(unit_run(1, 1), &big[UNIT as usize..2 * UNIT as usize]));
    }

    #[test]
    fn a_backed_again_page_forgets_its_hashes() {
        let g = GuardTable::new();
        let a = pattern(7, UNIT as usize);
        assert!(g.changed(unit_run(1, 0), &a));
        assert!(!g.changed(unit_run(1, 0), &a));
        g.after_push(&[pg(1)], &[]);
        assert!(g.changed(unit_run(1, 0), &a));
    }

    #[test]
    fn two_pages_and_several_units_interleave() {
        let g = GuardTable::new();
        let (ops, hot) = g.after_push(&[pg(2), pg(1)], &[]);
        assert!(hot.is_empty());
        // One op per page, in page order.
        assert_eq!(
            ops,
            vec![
                GuardOp {
                    page: pg(1),
                    units: 0xFFFF,
                    to: Protect::WriteGuard
                },
                GuardOp {
                    page: pg(2),
                    units: 0xFFFF,
                    to: Protect::WriteGuard
                },
            ]
        );
        let open = |page, unit: u32| {
            Hit::Opened(GuardOp {
                page: pg(page),
                units: 1 << unit,
                to: Protect::Open,
            })
        };
        assert_eq!(g.on_touch(pg(1), 0x0000, true), open(1, 0));
        assert_eq!(g.on_touch(pg(2), 0x0FFF, true), open(2, 0));
        assert_eq!(g.on_touch(pg(1), 0x5000, true), open(1, 5));
        assert_eq!(g.on_touch(pg(2), 0xF000, true), open(2, 15));
        assert_eq!(g.on_touch(pg(1), 0x5FFF, true), open(1, 5)); // same unit again
        assert_eq!(g.on_touch(pg(2), 0x1000, true), open(2, 1));
        assert_eq!(g.counters().write_faults, 6);
        // Push some of them, in another order, in pieces, with a run of a
        // page nobody guards in between.
        let (ops, hot) = g.after_push(
            &[],
            &[
                unit_run(2, 15),
                unit_run(1, 5),
                unit_run(9, 3),
                unit_run(2, 0),
                unit_run(1, 0),
            ],
        );
        assert!(hot.is_empty());
        assert_eq!(
            ops,
            vec![
                GuardOp {
                    page: pg(1),
                    units: 1 | (1 << 5),
                    to: Protect::WriteGuard
                },
                GuardOp {
                    page: pg(2),
                    units: 1 | (1 << 15),
                    to: Protect::WriteGuard
                },
            ]
        );
        // Page 2's unit 1 is still open: no op for it until it is pushed, and
        // it is not touched twice by a second push of an armed unit.
        let (ops, _) = g.after_push(&[], &[unit_run(1, 0), unit_run(2, 1)]);
        assert_eq!(
            ops,
            vec![GuardOp {
                page: pg(2),
                units: 1 << 1,
                to: Protect::WriteGuard
            }]
        );
        // Armed again: a store faults again.
        assert_eq!(g.on_touch(pg(1), 0x0010, true), open(1, 0));
        assert_eq!(g.counters().write_faults, 7);
        assert_eq!(g.counters().guarded_pages, 2);
        assert_eq!(g.counters().hot_units, 0);
    }

    #[test]
    fn units_on_two_pages_go_hot_and_cool_on_their_own() {
        let g = GuardTable::new();
        g.after_push(&[pg(1), pg(2)], &[]);
        for _ in 0..HOT_HITS {
            g.on_touch(pg(1), 0x3000, true);
            g.on_touch(pg(2), 0x4000, true);
            g.on_touch(pg(2), 0x4800, true); // twice in one submission: one hit
            g.after_push(&[], &[unit_run(1, 3), unit_run(2, 4)]);
        }
        assert_eq!(g.counters().hot_units, 2);
        // Page 2 stops being touched alone: page 1 keeps faulting at the
        // recheck, page 2 doesn't. Page 1 is re-armed and pushed as normal
        // until it faults; both are pushed every submission while hot.
        let (ops, hot) = g.after_push(&[], &[unit_run(1, 3), unit_run(2, 4)]);
        assert!(ops.is_empty());
        assert_eq!(hot, vec![unit_run(1, 3), unit_run(2, 4)]);
        // Both come due together; page 1's unit faults after its re-arm.
        let mut rearm = None;
        for _ in 0..HOT_RECHECK + 1 {
            let (ops, _) = g.after_push(&[], &[unit_run(1, 3), unit_run(2, 4)]);
            if !ops.is_empty() {
                rearm = Some(ops);
                break;
            }
        }
        let want = |page| GuardOp {
            page: pg(page),
            units: 1 << (if page == 1 { 3 } else { 4 }),
            to: Protect::WriteGuard,
        };
        assert_eq!(rearm, Some(vec![want(1), want(2)]));
        assert!(matches!(g.on_touch(pg(1), 0x3000, true), Hit::Opened(_)));
        let (ops, hot) = g.after_push(&[], &[unit_run(1, 3)]);
        assert!(ops.is_empty());
        // Page 1 stays hot (open, pushed again); page 2 cooled.
        assert_eq!(hot, vec![unit_run(1, 3)]);
        assert_eq!(g.counters().hot_units, 1);
    }

    #[test]
    fn a_recheck_with_a_fault_keeps_the_unit_hot_for_another_period() {
        let g = GuardTable::new();
        hot_unit_0(&g);
        let mut period = 0;
        loop {
            period += 1;
            assert!(period <= HOT_RECHECK + 2, "no recheck");
            let (ops, _) = g.after_push(&[], &[unit_run(1, 0)]);
            if !ops.is_empty() {
                assert_eq!(ops.len(), 1);
                assert_eq!(ops[0].units, 1);
                assert_eq!(ops[0].to, Protect::WriteGuard);
                break;
            }
        }
        // The title writes it again before the next submission.
        assert!(matches!(g.on_touch(pg(1), 0, true), Hit::Opened(_)));
        let (ops, hot) = g.after_push(&[], &[unit_run(1, 0)]);
        assert!(ops.is_empty());
        assert_eq!(hot, vec![unit_run(1, 0)]);
        assert_eq!(g.counters().hot_units, 1);
        // The next recheck is a full period away again.
        for _ in 0..HOT_RECHECK - 1 {
            let (ops, hot) = g.after_push(&[], &[unit_run(1, 0)]);
            assert!(ops.is_empty());
            assert_eq!(hot, vec![unit_run(1, 0)]);
        }
        let (ops, hot) = g.after_push(&[], &[unit_run(1, 0)]);
        assert_eq!(ops.len(), 1);
        assert!(hot.is_empty());
    }

    #[test]
    fn hot_units_next_to_each_other_come_back_as_one_run() {
        let g = GuardTable::new();
        g.after_push(&[pg(1)], &[]);
        for _ in 0..HOT_HITS {
            for u in [2u32, 3, 4, 8] {
                g.on_touch(pg(1), u * UNIT, true);
            }
            let runs: Vec<PhysRange> = [2u32, 3, 4, 8].iter().map(|u| unit_run(1, *u)).collect();
            g.after_push(&[], &runs);
        }
        assert_eq!(g.counters().hot_units, 4);
        let (_, hot) = g.after_push(&[], &[]);
        assert_eq!(
            hot,
            vec![
                PhysRange {
                    page: pg(1),
                    offset: 2 * UNIT,
                    len: 3 * UNIT
                },
                unit_run(1, 8)
            ]
        );
    }

    #[test]
    fn claiming_a_page_with_open_and_hot_units_closes_all_of_it() {
        let g = GuardTable::new();
        hot_unit_0(&g);
        // Unit 7 is open (written, not pushed yet), unit 0 is hot, the rest
        // are armed.
        g.on_touch(pg(1), 7 * UNIT, true);
        let all_no_access = vec![GuardOp {
            page: pg(1),
            units: 0xFFFF,
            to: Protect::NoAccess,
        }];
        assert_eq!(g.claimed(&[pg(1)]), all_no_access);
        assert_eq!(g.protection(pg(1)), Protect::NoAccess);
        assert_eq!(g.counters().hot_units, 0);
        assert_eq!(g.counters().guarded_pages, 1);
        // Any touch of any unit, read or write, is a fetch.
        for u in 0..UNITS {
            assert_eq!(g.on_touch(pg(1), u * UNIT, false), Hit::NoAccess);
            assert_eq!(g.on_touch(pg(1), u * UNIT + 5, true), Hit::NoAccess);
        }
        // Pushes of the page's old units don't arm anything, and nothing of
        // it is hot any more.
        let (ops, hot) = g.after_push(&[], &[unit_run(1, 0), unit_run(1, 7)]);
        assert!(ops.is_empty());
        assert!(hot.is_empty());
        // A second claim changes nothing.
        assert!(g.claimed(&[pg(1)]).is_empty());
        // The fetch puts the whole page under a write guard again.
        assert_eq!(
            g.finish_fetch(&[pg(1), pg(1)]),
            vec![GuardOp {
                page: pg(1),
                units: 0xFFFF,
                to: Protect::WriteGuard
            }]
        );
        assert_eq!(g.counters().fetch_faults, 1);
        assert_eq!(g.counters().guarded_pages, 1);
    }

    #[test]
    fn a_page_backed_and_claimed_in_one_submission_is_no_access() {
        let g = GuardTable::new();
        // The order at a submission: arm (after_push), then end (claimed).
        g.after_push(&[pg(3)], &[]);
        assert_eq!(g.claimed(&[pg(3)]).len(), 1);
        assert_eq!(g.protection(pg(3)), Protect::NoAccess);
        // A page the table never saw at all (the protector came late).
        let ops = g.claimed(&[pg(8)]);
        assert_eq!(
            ops,
            vec![GuardOp {
                page: pg(8),
                units: 0xFFFF,
                to: Protect::NoAccess
            }]
        );
        assert_eq!(g.on_touch(pg(8), 0x100, false), Hit::NoAccess);
        // A fetch of a page that isn't card-owned says nothing.
        assert!(g.finish_fetch(&[pg(40)]).is_empty());
        g.after_push(&[pg(5)], &[]);
        assert!(g.finish_fetch(&[pg(5)]).is_empty());
        assert_eq!(g.counters().fetch_faults, 0);
        assert_eq!(g.counters().guarded_pages, 3);
    }

    #[test]
    fn forgetting_pages_clears_hot_units_and_counts() {
        let g = GuardTable::new();
        hot_unit_0(&g);
        g.claimed(&[pg(2)]);
        assert_eq!(g.counters().guarded_pages, 2);
        let ops = g.forget(&[pg(1), pg(2), pg(77)]);
        assert_eq!(ops.len(), 2);
        assert!(
            ops.iter()
                .all(|o| o.to == Protect::Open && o.units == 0xFFFF)
        );
        let c = g.counters();
        assert_eq!((c.hot_units, c.guarded_pages), (0, 0));
        let (ops, hot) = g.after_push(&[], &[unit_run(1, 0)]);
        assert!(ops.is_empty() && hot.is_empty());
        // A page that only had hashes is dropped without an op.
        assert!(g.changed(unit_run(6, 0), &pattern(8, UNIT as usize)));
        assert!(g.forget(&[pg(6)]).is_empty());
        assert!(g.changed(unit_run(6, 0), &pattern(8, UNIT as usize)));
    }

    #[test]
    fn pushes_that_cover_part_of_a_unit_arm_the_whole_unit() {
        let g = GuardTable::new();
        g.after_push(&[pg(1)], &[]);
        for off in [0x0010, 0x2FFF, 0x3FF0, 0x4800, 0x9000] {
            assert!(matches!(g.on_touch(pg(1), off, true), Hit::Opened(_)));
        }
        // Units 0, 2, 3, 4 and 9 are open. 16 bytes inside unit 0, a run
        // that ends one byte into unit 3, one that straddles units 3 and 4,
        // and a run that starts on the last byte of unit 9.
        let runs = [
            PhysRange {
                page: pg(1),
                offset: 0x0100,
                len: 16,
            },
            PhysRange {
                page: pg(1),
                offset: 0x2800,
                len: 0x801,
            },
            PhysRange {
                page: pg(1),
                offset: 0x3FF0,
                len: 0x20,
            },
            PhysRange {
                page: pg(1),
                offset: 0x9FFF,
                len: 1,
            },
        ];
        let (ops, hot) = g.after_push(&[], &runs);
        assert!(hot.is_empty());
        assert_eq!(
            ops,
            vec![GuardOp {
                page: pg(1),
                units: 1 | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 9),
                to: Protect::WriteGuard
            }]
        );
        // A run that lies in an armed unit changes nothing, and a run with
        // no length arms nothing.
        let (ops, _) = g.after_push(
            &[],
            &[
                PhysRange {
                    page: pg(1),
                    offset: 0x6000,
                    len: 8,
                },
                PhysRange {
                    page: pg(1),
                    offset: 0x7000,
                    len: 0,
                },
            ],
        );
        assert!(ops.is_empty());
    }

    #[test]
    fn a_run_past_the_page_end_arms_only_units_of_the_page() {
        let g = GuardTable::new();
        g.after_push(&[pg(1)], &[]);
        g.on_touch(pg(1), 15 * UNIT, true);
        let (ops, _) = g.after_push(
            &[],
            &[PhysRange {
                page: pg(1),
                offset: crate::PAGE as u32 - 8,
                len: 64,
            }],
        );
        assert_eq!(ops.len(), 1);
        assert_eq!(ops[0].units, 1 << 15);
        // A touch past the page is not ours.
        assert_eq!(g.on_touch(pg(1), crate::PAGE as u32, true), Hit::NotOurs);
    }

    #[test]
    fn backing_a_page_again_starts_it_fresh() {
        let g = GuardTable::new();
        hot_unit_0(&g);
        g.on_touch(pg(1), 5 * UNIT, true);
        let (ops, hot) = g.after_push(&[pg(1)], &[]);
        assert!(hot.is_empty());
        assert_eq!(
            ops,
            vec![GuardOp {
                page: pg(1),
                units: 0xFFFF,
                to: Protect::WriteGuard
            }]
        );
        let c = g.counters();
        assert_eq!((c.hot_units, c.guarded_pages), (0, 1));
        // Its history started over: one fault is not hot.
        g.on_touch(pg(1), 0, true);
        let (ops, hot) = g.after_push(&[], &[unit_run(1, 0)]);
        assert_eq!(ops.len(), 1);
        assert!(hot.is_empty());
    }

    #[test]
    fn faults_spread_over_many_submissions_are_not_hot() {
        let g = GuardTable::new();
        g.after_push(&[pg(1)], &[]);
        // One fault every HOT_WINDOW submissions: never two in the window.
        for _ in 0..40 {
            g.on_touch(pg(1), 0, true);
            let (ops, hot) = g.after_push(&[], &[unit_run(1, 0)]);
            assert_eq!(ops.len(), 1);
            assert!(hot.is_empty());
            for _ in 1..HOT_WINDOW {
                let (ops, hot) = g.after_push(&[], &[]);
                assert!(ops.is_empty() && hot.is_empty());
            }
        }
        assert_eq!(g.counters().hot_units, 0);
        assert_eq!(g.counters().write_faults, 40);
    }

    /// One fault on unit 0 of page 1, pushed, then `gap - 1` quiet
    /// submissions; the hot runs of the push.
    fn fault_then_quiet(g: &GuardTable, gap: u32) -> Vec<PhysRange> {
        g.on_touch(pg(1), 0, true);
        let (_, hot) = g.after_push(&[], &[unit_run(1, 0)]);
        for _ in 1..gap {
            g.after_push(&[], &[]);
        }
        hot
    }

    #[test]
    fn keep_open_makes_a_unit_written_every_tenth_submission_hot() {
        // Off: one fault every 10 submissions is never two in HOT_WINDOW.
        let g = GuardTable::new();
        g.force_keep_open(false);
        g.after_push(&[pg(1)], &[]);
        for _ in 0..4 {
            assert!(fault_then_quiet(&g, 10).is_empty());
        }
        assert_eq!(g.counters().hot_units, 0);
        assert_eq!(g.counters().write_faults, 4);
        // On: the second fault within HOT_WINDOW_LONG makes it hot, and it
        // faults no more while it stays open.
        let g = GuardTable::new();
        g.force_keep_open(true);
        g.after_push(&[pg(1)], &[]);
        assert!(fault_then_quiet(&g, 10).is_empty());
        assert_eq!(fault_then_quiet(&g, 1), vec![unit_run(1, 0)]);
        assert_eq!(g.counters().hot_units, 1);
        assert_eq!(g.counters().write_faults, 2);
        // Open: its next push re-arms nothing and keeps it in the hot runs.
        let (ops, hot) = g.after_push(&[], &[unit_run(1, 0)]);
        assert!(ops.is_empty());
        assert_eq!(hot, vec![unit_run(1, 0)]);
    }

    #[test]
    fn keep_open_re_arms_an_unchanged_hot_unit_after_its_recheck() {
        let g = GuardTable::new();
        g.force_keep_open(true);
        g.after_push(&[pg(1)], &[]);
        fault_then_quiet(&g, 1);
        fault_then_quiet(&g, 1);
        assert_eq!(g.counters().hot_units, 1);
        let mut rearmed_at = None;
        for i in 1..=u32::from(keep_open_recheck()) + 1 {
            let (ops, _) = g.after_push(&[], &[]);
            if ops.iter().any(|o| o.to == Protect::WriteGuard) {
                rearmed_at = Some(i);
                break;
            }
        }
        assert_eq!(rearmed_at, Some(u32::from(keep_open_recheck())));
        // The probe: no fault since the re-arm, so it cools.
        g.after_push(&[], &[]);
        assert_eq!(g.counters().hot_units, 0);
    }

    #[test]
    fn keep_open_caps_the_hot_units() {
        let g = GuardTable::new();
        g.force_keep_open(true);
        let max = keep_open_max();
        let pages = (max / u64::from(UNITS)) as u32 + 2;
        let all: Vec<PhysPage> = (0..pages).map(pg).collect();
        g.after_push(&all, &[]);
        let runs: Vec<PhysRange> = (0..pages)
            .map(|p| PhysRange {
                page: pg(p),
                offset: 0,
                len: crate::PAGE as u32,
            })
            .collect();
        for _ in 0..HOT_HITS {
            for p in 0..pages {
                for u in 0..UNITS {
                    g.on_touch(pg(p), u * UNIT, true);
                }
            }
            g.after_push(&[], &runs);
        }
        assert_eq!(g.counters().hot_units, max);
    }

    #[test]
    fn a_unit_written_every_second_submission_turns_hot() {
        // main 12-04 (run 1298): a double-buffered ring's unit.
        let g = GuardTable::new();
        g.after_push(&[pg(1)], &[]);
        g.on_touch(pg(1), 0, true);
        g.after_push(&[], &[unit_run(1, 0)]);
        g.after_push(&[], &[]);
        g.on_touch(pg(1), 0, true);
        let (_, hot) = g.after_push(&[], &[unit_run(1, 0)]);
        assert!(!hot.is_empty());
        assert_eq!(g.counters().hot_units, 1);
    }

    #[test]
    fn faults_and_counters_are_exact_across_threads() {
        use std::sync::Arc;
        let g = Arc::new(GuardTable::new());
        let pages: Vec<PhysPage> = (0..8).map(pg).collect();
        g.after_push(&pages, &[]);
        let threads: Vec<_> = (0..8u32)
            .map(|t| {
                let g = Arc::clone(&g);
                std::thread::spawn(move || {
                    for round in 0..50 {
                        for u in 0..UNITS {
                            // Its own page: always Opened (a unit already
                            // open opens again); others: a page nobody
                            // guards.
                            let own = g.on_touch(pg(t), u * UNIT + round, true);
                            assert!(matches!(own, Hit::Opened(_)));
                            assert_eq!(g.on_touch(pg(100 + t), 0, true), Hit::NotOurs);
                        }
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        let c = g.counters();
        // Each touch faults once per call: 8 threads x 50 rounds x 16 units.
        assert_eq!(c.write_faults, 8 * 50 * 16);
        assert_eq!(c.not_ours, 8 * 50 * 16);
        assert_eq!(c.guarded_pages, 8);
    }

    /// Neon 3.3: a page the table never tracked is not the same as one it
    /// tracks as open.
    #[test]
    fn tracked_tells_an_untracked_page_from_a_forgotten_one() {
        let g = GuardTable::new();
        assert_eq!(g.tracked(pg(1)), None);
        assert_eq!(g.protection(pg(1)), Protect::Open);
        g.claimed(&[pg(1)]);
        assert_eq!(g.tracked(pg(1)), Some(Protect::NoAccess));
        g.forget(&[pg(1)]);
        assert_eq!(g.tracked(pg(1)), None);
    }
}
