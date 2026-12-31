//! CPU watches (WP-M19; owner vk-mem): which bytes of a title range the
//! title's own threads wrote, for a range the kernel's write watch can't
//! cover (class B: section views of physical pages).
//!
//! **Why.** The title writes D3D12 descriptor records straight into its
//! shader-visible heaps (1,300–14,400 32-byte slots a frame, no API call).
//! The heaps sit in class B memory, which can't be kernel write-watched, so
//! under vk nothing saw those writes and the descriptor mirror never learned
//! of them (rung 1: black scene, device loss). The consumer
//! (`descriptor::sync_heaps_vk`) asks `Engine::take_cpu_writes` at each
//! `ExecuteCommandLists` which 4 KiB units changed.
//!
//! **How.** A watch is a title range cut into 4 KiB units. Its physical
//! pages (resolved through the page table) are write-guarded through the
//! protector as the guard table guards CPU-owned backed pages, but they are
//! never backed and never pushed. A write faults into `Engine::on_touch`;
//! the table finds the page in a watch ([`Hit::Watched`](super::Hit)), opens
//! the unit and puts it in the watch's dirty set (not the write log).
//!
//! **A take** (`Engine::take_cpu_writes`) reports the dirty units as title
//! ranges (adjacent units merged, clipped to the watched range) and re-arms
//! them, with the hot-unit rules:
//! - A unit dirty in [`WATCH_HOT_STREAK`] consecutive takes is **hot**: it
//!   stays open, so a ring that is written every frame costs no faults.
//! - Every take hashes every open (hot) unit (4 KiB, the guard table's hash)
//!   and reports it only if the hash changed. A write of the same bytes is
//!   not a change.
//! - A hot unit unchanged for [`WATCH_IDLE_TAKES`] takes is re-guarded. The
//!   re-guard is followed by a second hash: a store that lands between the
//!   first hash and the new protection is reported by that take, not lost.
//!
//! **No lost write.** The consumer reads the bytes after the take returns.
//! Every store, for its unit, is either (1) before the unit's re-arm (or the
//! second hash of a re-guard) in this take, so the consumer's read sees it,
//! or (2) after it: the unit faults (it is armed) and is dirty for the next
//! take, or the unit is still open (hot) and its hash changes at the next
//! take. A fault racing a take is recorded under the engine's protect lock,
//! so it is in this take's drain or in the next one's.
//!
//! **Remaps.** The watch follows the title address, not the physical page:
//! `Engine::map`/`unmap` of a 64 KiB page under a watch re-resolve it
//! ([`GuardTable::watch_remap_many`]): the new page is guarded, the old one is let
//! go, and the units there are dirty once (their bytes are new).
//!
//! **The card.** A watched page is not expected to be backed or claimed. If
//! it is, the table counts it (`claimed`) and keeps both jobs: the card
//! path guards and pushes as for any backed page, and a write to a watched
//! unit is also recorded in the watch.
//!
//! **State.** Each unit has flags (dirty, open, hot, hashed), its last hash,
//! the take it was last dirty in and two small counters. `armed` of the
//! page's `PageGuard` is the OS truth of every unit; a watched unit is open
//! (`OPEN`) exactly when its `armed` bit is clear on a write-guarded page
//! (`rearmed` keeps the two together when another path arms a unit).
//!
//! **Locks.** `watch`, `unwatch` and a take run on title threads with no
//! backend lock. They take only the engine's `protect` lock and the guard
//! table's lock, in the existing order (xmem `PHYSICAL` → engine `protect`
//! → this table; xmem's view list is taken inside the protector, last). A
//! take holds them per chunk of [`CHUNK`] units, never across hashing: the
//! page bytes (`PageBytes`) are read with no engine lock held.
//!
//! # Texture sources (WP-M20b)
//!
//! **Why.** A texture over class B memory is re-uploaded when its source is
//! marked: by the write log (backed pages the guards watch) or by
//! `Engine::mark_textures`. A page that only holds texture bytes is never
//! backed, so the title's stores to it were invisible (run 1120: the intro
//! movie's YUV planes stayed zero). This is the same machinery as the CPU
//! watches, in a second mode: a **texture-source guard**.
//!
//! **What.** `Engine::guard_texture_source(id, ranges)` makes one watch per
//! disjoint range of the texture's source (subresources that touch or overlap
//! are one watch), tagged with the [`TextureId`]. It is write-guarded exactly
//! as a CPU watch is (its pages are resolved through the page table,
//! guarded through the protector, never backed, never pushed, followed
//! through remaps, forgotten with their section). It has no dirty set, hot
//! units, hashes or takes: nothing consumes it by polling.
//!
//! **The fault** (`WatchSet::fault`, under the engine's `protect` lock and
//! this table's lock, on the faulting title thread) marks directly: for each
//! texture guard that has units among the units the fault opens, it queues
//! `(texture, title range of those units)` and sets those units `OPEN`.
//! `Engine::on_touch` appends the marks to the engine's `carry.marked` (the
//! queue `mark_textures` feeds) before the thread resumes, still under
//! `protect`; the next `begin_submission` reports them in `dirty_textures`.
//! The marks are made from the watch itself, with no texture-index lookup:
//! a texture at another alias of the same physical page has a guard of its
//! own at its own address (each registered texture is marked by its own
//! range), so a store through any alias marks every guarded texture over the
//! page, as the write log does.
//!
//! **What a fault opens.** One fault a page: on a page that is not backed
//! by the card, every unit of that page that a texture guard has (and that
//! no CPU watch has: those hear their own stores) opens with the faulting
//! unit, and every guard that lost units to it is marked for them. A
//! streamed or rewritten texture then costs one fault for each 64 KiB it
//! writes, not for each 4 KiB. A page the card backed (CPU-owned, guarded by
//! the card path) opens the faulting unit only: the card path logs and pushes
//! open units, so a unit opened without its log entry would never reach the
//! card.
//!
//! **The re-arm** (`Engine::rearm_texture_source(id)`, from vk_tex's release
//! hook) guards the texture's `OPEN` units again, as one protector call per
//! batch of pages, and costs a walk of the texture's units only if a fault
//! opened some since the last re-arm.
//!
//! **No lost write.** The consumer (vk_tex) does, for each marked texture,
//! (1) the re-arm, then (2) reads the bytes for the upload. A store to a
//! unit of the texture is in exactly one of these cases:
//! - *before the re-arm is applied* (the unit is open, or armed and faulting
//!   with its fault finished): the store is in the bytes (2) reads, because
//!   (2) comes after the re-arm's `VirtualProtect`, which every core sees
//!   (its TLB shootdown orders the stores before it);
//! - *after the re-arm is applied*: the unit is armed, so the store faults.
//!   The fault queues a mark under `protect` before the store retries, so
//!   the mark is in the next plan (the next `begin_submission` takes
//!   everything queued before it; a mark queued after the take is in the one
//!   after, and the consumer's re-arm of that later plan comes before its
//!   read in the same way).
//! A fault that is still in its handler when the re-arm runs is ordered by
//! `protect`: the handler (open, queue the mark) is one hold of it, the
//! re-arm another. The re-arm of the earlier one's mark may guard the unit
//! the later handler opened; the store the handler let through then either
//! landed before that (in the read) or faults again (marked again). The
//! opposite order (read, then re-arm) would lose a store that lands in an
//! open unit between them: the unit is armed again with no mark made for
//! that store (`a_store_around_the_re_arm_is_in_the_read_or_marked_again`
//! shows it; the loom models check the right order).
//!
//! **Locks.** `guard_texture_source`, `unguard_texture_source` and
//! `rearm_texture_source` run on title threads and on the submitting thread
//! (the release hook runs under the backend's `st`: the order `st` →
//! `protect` → this table is the one `arm` already has). A fault takes
//! `protect`, this table, then the engine's `carry` lock (a leaf: nothing
//! holding it takes `protect` or this table; `Engine::backed` holds it over
//! the page table's lock only). No backend lock, no texture-index lock: the
//! mark is `carry.marked.push`, which is what `mark_textures` does after its
//! index lookup. (If it ever must not take `carry` there, queue the mark in
//! a lock-free list and drain it at `vk_tex::title_entry`; today it need not.)
//!
//! **Kernel writes (WP-M20e).** A kernel write into a guarded page (`ReadFile`
//! into a title buffer) does not fault into our handler: it fails with
//! ERROR_NOACCESS, and the title retries a failed synchronous read forever
//! (run 1127: the loader stopped at 591 textures). So the runtime says so
//! first (`Engine::kernel_will_write`): the write-guarded pages of the range
//! have their units **pinned** and the armed ones opened, before the syscall.
//! A pinned unit is left open by every re-arm of ours: a texture's
//! (`tex_rearm`, which counts it in `kernel_rearms_deferred`) and a CPU
//! watch's take (the unit stays open as a hot one, re-guarded by a take after
//! the write). When the syscall has returned (`Engine::kernel_wrote`) the
//! pins go and the watches hear of the write as of a store: a CPU watch's
//! unit is dirty, a texture guard's is open for the next re-arm; and the
//! range is recorded in the write log, which marks every texture over it at
//! every alias (the guard needs no mark of its own), pushes a backed page,
//! and does the same for memory no guard covers. The order: open, kernel
//! writes, mark at the end, re-arm before the read. A mark made before the
//! bytes are there would let an upload read stale bytes that no later fault
//! announces; a re-arm during the write would fail it. What a pin does not
//! hold: the card path's own re-arms (`after_push`, a claim) and a new
//! registration over the unit; a write they close fails once and the title's
//! retry opens it again, as it did before.
//!
//! **Cost.** Registration: one hash-map step and one guard per 64 KiB page,
//! the protector call batched for the whole texture. Zero until the title
//! writes. A remap looks the page up in `by_page` (the virtual pages the
//! guards cover), not through every guard: thousands of guards cost a map no
//! more than one.
//!
//! # Remaps without protection changes (`RemapModes`)
//!
//! **Why.** A protection change is one `VirtualProtect` (and one TLB
//! shootdown on every core) at **every** title view of the page: ~5 views a
//! page for the tiled heaps' pages (run 1891: 28k–62k remaps per 10 s,
//! 142k–346k `VirtualProtect`s, 881k shootdown IPIs). The title moves its
//! pages through its tiled heaps all the time; each move armed the new page
//! (all its views), opened the old one (all its views), and a store into the
//! freshly shown page faulted it open again before the upload re-armed it.
//!
//! **Deferred arm** (`defer`). A page a remap newly shows under a texture
//! guard, on a page the card has not touched and no CPU watch covers, is
//! **not** armed: its units the page has not armed already are left open,
//! marked `OPEN` in the guard, and the texture is marked for them, exactly
//! as if the title had stored to each of them right after an arm (the fault
//! path's state: `fault` opens the page's guard units and marks). Every rule
//! for a fault-opened unit then holds as it is: the consumer re-arms before
//! it reads (the next plan has the mark); a texture that goes stale or is
//! skipped keeps the unit open, as after a fault; another guard or a CPU
//! watch that arms the unit later clears `OPEN` (`rearmed`) with the mark
//! already queued. The table keeps the page `WriteGuard` with those units
//! clear in `armed`, which is the OS truth (they were never protected).
//!
//! **Lazy release** (`lazy`). A page a remap takes out of its last guard,
//! that the card has not touched, stays as armed as it is, in the table
//! with `watched == 0` and `card == false` (no other page is ever left
//! so). Nobody records its stores: the first one faults, and the fault path
//! opens its armed units at every view and forgets it (`Hit::Watched`, no
//! push), which is what the eager release did, later. A guard that shows the
//! page again finds its units armed and changes nothing. With nothing armed
//! it is forgotten at once, with no protection change (`exact`: `armed` is
//! the OS truth at every view, xmem's new views included). Its section's
//! free forgets it (`lazy`, scanned only at a free). Only remaps release
//! lazily: an unguard (Release, retire, stale) opens as before.
//!
//! **No lost write.** Deferred: a store to an open unit before the consumer's
//! re-arm is in its read (the mark is queued under `protect` in the remap's
//! hold, before the units are visible as anything but open); one after the
//! re-arm faults. Lazy: the page has no texture guard or watch, so no store
//! to it is anyone's to record; its protection only costs a fault. A guard
//! that takes it again arms what is not armed, as for any page.

use crate::fxhash::{SwitchHashMap as HashMap, SwitchHashSet as HashSet};

use super::own_write::{OwnWrites, TITLE, UNKNOWN};
use super::{
    ALL, GuardOp, GuardTable, Inner, PageGuard, Protect, UNIT, clear_hot, merge_ops, part_to_whole,
    set_protect, unit_mask,
};
use crate::page::PageTable;
use crate::{PAGE, PhysPage, PhysRange, Range, SectionId, TextureId};

#[cfg(not(test))]
static WATCH_WHOLE_PAGE_TEST_OFF: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Disables whole-page CPU-watch fault opening for downstream unit tests
/// (matches `#[cfg(test)]` behavior inside `victory-mem`).
#[doc(hidden)]
pub fn set_watch_whole_page_for_tests(on: bool) {
    #[cfg(not(test))]
    WATCH_WHOLE_PAGE_TEST_OFF.store(!on, std::sync::atomic::Ordering::Relaxed);
    #[cfg(test)]
    let _ = on;
}

/// Wave 14: on a non-backed CPU watch (descriptor heap) fault, open all armed
/// units of the covering 64 KiB physical page in one `VirtualProtect(64 KiB)`
/// instead of faulting 16 separate times on 4 KiB units (`VICTORY_VK_WATCH_WHOLE_PAGE`,
/// default on in production; false in unit tests).
#[cfg(not(test))]
fn watch_whole_page() -> bool {
    if WATCH_WHOLE_PAGE_TEST_OFF.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("VICTORY_VK_WATCH_WHOLE_PAGE").map_or(true, |s| s != "0"))
}
#[cfg(test)]
fn watch_whole_page() -> bool {
    false
}

/// Wave H1a: on a `card == true` (sparse-backed) page that also has a texture
/// guard, open all armed units covered by the faulting texture guard (just
/// like non-backed texture pages) and log all opened runs to the card write
/// log (`VICTORY_VK_TEX_CARD_WHOLE_PAGE`, default on in production; false in
/// unit tests unless toggled by [`set_tex_card_whole_page`]).
#[cfg(not(test))]
fn tex_card_whole_page() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("VICTORY_VK_TEX_CARD_WHOLE_PAGE").map_or(true, |s| s.trim() != "0")
    })
}
#[cfg(test)]
std::thread_local! {
    static TEX_CARD_WHOLE_PAGE_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
#[cfg(test)]
fn tex_card_whole_page() -> bool {
    TEX_CARD_WHOLE_PAGE_TEST.with(|c| c.get())
}
#[cfg(test)]
pub(crate) fn set_tex_card_whole_page(on: bool) {
    TEX_CARD_WHOLE_PAGE_TEST.with(|c| c.set(on));
}

/// A unit dirty in this many consecutive takes stays open (hot).
pub const WATCH_HOT_STREAK: u8 = 2;
/// An open unit unchanged for this many takes is re-guarded.
pub const WATCH_IDLE_TAKES: u8 = 8;

/// Wave 12: max gap (in takes) between dirty takes that still counts toward
/// `WATCH_HOT_STREAK`. At 27 takes/frame, a per-frame descriptor heap ring is
/// written every ~27 takes — with gap=1 (`u.last + 1 == take`), `hot` stayed 0
/// and every frame paid ~1,150 Windows VEH faults + TLB shootdowns!
/// `VICTORY_VK_WATCH_HOT_GAP` (default 48 in production; 1 in tests).
#[cfg(not(test))]
fn watch_hot_gap() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("VICTORY_VK_WATCH_HOT_GAP")
            .ok()
            .and_then(|s| s.parse().ok())
            .filter(|&n: &u32| n >= 1)
            .unwrap_or(1)
    })
}
#[cfg(test)]
fn watch_hot_gap() -> u32 {
    1
}

/// Wave 12: quiet takes before a hot watch unit is re-guarded.
/// `VICTORY_VK_WATCH_IDLE_TAKES` (default 8; tunable via env).
#[cfg(not(test))]
fn watch_idle_takes() -> u8 {
    static V: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("VICTORY_VK_WATCH_IDLE_TAKES")
            .ok()
            .and_then(|s| s.parse().ok())
            .filter(|&n: &u8| n >= 2)
            .unwrap_or(WATCH_IDLE_TAKES)
    })
}
#[cfg(test)]
fn watch_idle_takes() -> u8 {
    WATCH_IDLE_TAKES
}
/// Units a take handles per hold of the engine's protect lock.
const CHUNK: usize = 128;

/// Guard rest (Project Luna's `VICTORY_GUARD_REST`, ported to the texture
/// guards): a texture guard's unit a write fault opened less than this many
/// nanoseconds ago is left open by the consumer's re-arm, and the texture is
/// marked again for the next plan instead (`VICTORY_VK_GUARD_REST_US`,
/// microseconds, 3,000 unless given; `0`: off, every re-arm arms).
///
/// Luna measured 220 of a frame's 586 faults within 3 ms of the re-arm that
/// closed the block, while the title was still writing it: armed, written,
/// opened, a fault and two `VirtualProtect`s each time. A resting unit
/// counts as written at every asking (its texture is marked at each re-arm
/// that leaves it open), so no store is missed: the first re-arm after its
/// rest arms it, and the read after that re-arm has every store before it.
/// 50 ms regressed in Luna; 3 ms is its measured setting.
#[cfg(not(test))]
pub(super) fn guard_rest_ns_env() -> u64 {
    static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("VICTORY_VK_GUARD_REST_US")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(3000)
            .min(1_000_000)
            * 1000
    })
}
#[cfg(test)]
pub(super) fn guard_rest_ns_env() -> u64 {
    0
}

/// `VICTORY_VK_GUARD_REST_REMAP=1`: a unit a remap left open
/// (`RemapModes::defer`) rests too, as if a fault had opened it at the remap
/// (off unless given: a remapped page is not known to be written).
#[cfg(not(test))]
pub(super) fn guard_rest_remap_env() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("VICTORY_VK_GUARD_REST_REMAP").is_ok_and(|s| s.trim() == "1"))
}
#[cfg(test)]
pub(super) fn guard_rest_remap_env() -> bool {
    false
}

/// `VICTORY_VK_KERNEL_OPEN_ALL` (default on; `0`: the armed units only, as
/// before): a kernel write opens every unit it writes at every view
/// ([`GuardTable::kernel_open`]).
fn kernel_open_all_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("VICTORY_VK_KERNEL_OPEN_ALL").map_or(true, |s| s.trim() != "0"))
}

/// Wave H11b: adaptive hot-rest duration for live per-frame watched textures
/// (`VICTORY_VK_TEX_HOT_REST_US`, default 200,000 us = 200 ms; 0: off).
/// A texture guard unit that re-faults within [`TEX_HOT_WINDOW_NS`] (250 ms)
/// twice in a row (streak >= 2) stays open for `hot_rest_ns` instead of 3 ms;
/// `vk_tex` already coalesces same-frame uploads and SIMD stripe-hashes to skip
/// unchanged stripes, eliminating ~90% of `tex_rearm` TLB-shootdown IPIs and
/// watched SEH write faults on live video/UI textures without delaying one-shot
/// streamed textures.
const TEX_HOT_WINDOW_NS: u64 = 250_000_000;

#[cfg(not(test))]
pub(super) fn guard_hot_rest_ns_env() -> u64 {
    static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("VICTORY_VK_TEX_HOT_REST_US")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(200_000)
            .min(1_000_000)
            * 1000
    })
}
#[cfg(test)]
pub(super) fn guard_hot_rest_ns_env() -> u64 {
    0
}

/// The window [`TexSourceCounters::quick_refaults`] is counted over when the
/// rest is off (Luna's 3 ms).
const QUICK_NS: u64 = 3_000_000;

/// Nanoseconds since the first call, never 0 (0 is "no time" in
/// [`Unit::hash`] of a texture guard's unit).
pub(super) fn now_ns() -> u64 {
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    EPOCH
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_nanos() as u64
        + 1
}

const U64: u64 = UNIT as u64;
const PAGE64: u64 = PAGE;

/// Written (faulted) since the last take.
const DIRTY: u8 = 1;
/// Not write-guarded at the OS.
const OPEN: u8 = 2;
/// Open across takes (hashed at each).
const HOT: u8 = 4;
/// `Unit::hash` is the hash of the bytes as of the last look.
const HASHED: u8 = 8;

/// Exact counters of the CPU watches (for the frame log).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuWatchCounters {
    /// Watches now.
    pub watches: u64,
    /// Units in watches now.
    pub watched_units: u64,
    /// Of those, units with no page mapped now.
    pub unmapped_units: u64,
    /// Write faults on watched units.
    pub faults: u64,
    /// Write faults on the other units of a watched page (opened, nothing
    /// recorded).
    pub collateral_faults: u64,
    /// Hot units now (open across takes).
    pub hot_units: u64,
    /// Bytes hashed by takes.
    pub hashed_bytes: u64,
    /// Takes.
    pub takes: u64,
    /// Units reported by takes (a unit reported twice counts twice).
    pub reported_units: u64,
    /// Times the card touched a watched page (backed it or claimed it).
    pub claimed: u64,
    /// Maps and unmaps that changed a page under a watch.
    pub remaps: u64,
    /// CPU-watch units made dirty because their page was fetched back from
    /// the card (its bytes are the card's: B2).
    pub card_refreshed: u64,
}

/// Exact counters of the texture-source guards (WP-M20b; the frame log).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TexSourceCounters {
    /// Textures guarded now.
    pub live: u64,
    /// Registrations made (a texture registered again counts again).
    pub registered: u64,
    /// Registrations refused: the range is not class B memory (the kernel's
    /// write watch covers it, or nothing does).
    pub refused: u64,
    /// Guarded units now, and of those the units with no page mapped now.
    pub units: u64,
    pub unmapped_units: u64,
    /// Physical pages under a texture guard now.
    pub pages_guarded: u64,
    /// Write faults on guarded units.
    pub faults: u64,
    /// Of those, faults at bytes outside the texture's exact range (the other
    /// object's share of a boundary unit). The texture is marked all the
    /// same: the unit opens, so a later store of the texture's own in it
    /// would not fault.
    pub collateral_faults: u64,
    /// Marks the faults queued: one `(texture, range)` for each guard that
    /// heard a fault.
    pub marked: u64,
    /// Units the faults opened (the faulting unit and the rest of its page's
    /// units in the same guard; see the module doc).
    pub units_opened: u64,
    /// `rearm_texture_source` calls on a registered texture, and of those the
    /// calls that guarded at least one unit again; the units guarded again.
    pub rearm_calls: u64,
    pub rearms: u64,
    pub rearmed_units: u64,
    /// Maps and unmaps that changed a page under a texture guard.
    pub remaps: u64,
    /// Kernel writes into title memory (WP-M20e: `Engine::kernel_will_write`)
    /// that found a guarded page, the units they opened, and the re-arms
    /// (a texture's or a CPU watch's) that left a unit open because a write
    /// was under way on it.
    pub kernel_writes: u64,
    pub kernel_units_opened: u64,
    pub kernel_rearms_deferred: u64,
    /// Remaps without protection changes ("Remaps without protection
    /// changes" in the module doc): pages newly shown under a texture guard
    /// left open instead of armed (`RemapModes::defer`), and their units.
    pub remap_deferred: u64,
    pub remap_deferred_units: u64,
    /// Pages a remap took out of their last texture guard: kept as armed as
    /// they were (`RemapModes::lazy`), let go with nothing armed (no
    /// protection change), and, of the kept ones, opened later by a store.
    pub lazy_kept: u64,
    pub lazy_empty: u64,
    pub lazy_faults: u64,
    /// Guard rest ([`guard_rest_ns_env`]): units a re-arm left open because
    /// a fault opened them less than the rest ago, and the marks queued for
    /// them (the texture is asked about again at the next plan).
    pub rested_units: u64,
    pub rest_marks: u64,
    /// Faults on a texture guard's unit within the rest (3 ms when the rest
    /// is off) of the re-arm that closed it: what the rest is for.
    pub quick_refaults: u64,
    /// H32: due units a re-arm left open (and marked) because the protect
    /// shards were busy ([`DueArm::Busy`]).
    pub busy_units: u64,
}

#[derive(Clone, Copy, Default)]
struct Unit {
    /// A CPU watch's unit: the hash of its bytes (`HASHED`). A texture
    /// guard's unit (no hashes): the time ([`now_ns`]) a write fault last
    /// opened it while it is `OPEN`, or it was last re-armed while it is not;
    /// 0 when neither (opened by a remap or a kernel write: never rests).
    hash: u64,
    /// The take (`Watch::takes`) this unit was last dirty in.
    last: u32,
    flags: u8,
    /// Consecutive takes dirty, ending at `last`.
    streak: u8,
    /// Takes unchanged while hot.
    idle: u8,
}

/// The unit forgets what it knew of its bytes and of its state at the OS
/// (its page changed or went); a pending `DIRTY` stays.
fn reset(u: &mut Unit) {
    u.flags &= DIRTY;
    u.idle = 0;
    u.streak = 0;
}

/// Calls `f` with the 64 KiB virtual page of each page `r`'s units touch
/// (as [`Inner::add_watch`] walks them).
fn for_each_page64(r: Range, mut f: impl FnMut(u64)) {
    let start = r.start & !(U64 - 1);
    let end = r.end.next_multiple_of(U64).max(start);
    let first_page = start & !(PAGE64 - 1);
    let npages = (end - first_page).div_ceil(PAGE64);
    for j in 0..npages {
        f(first_page + j * PAGE64);
    }
}

/// Most watches one texture source is cut into; a source with more pieces is
/// one watch over its extent.
const TEX_PIECES: usize = 8;

/// The ranges of a texture source as its watches cover them: empty ranges
/// dropped, the rest in address order, ranges whose units touch or overlap
/// united (each keeps its exact ends, which clip the marks), and one range
/// over the extent when more than [`TEX_PIECES`] are left.
fn tex_pieces(ranges: &[Range]) -> Vec<Range> {
    let mut v: Vec<Range> = ranges.iter().filter(|r| !r.is_empty()).copied().collect();
    v.sort_unstable_by_key(|r| (r.start, r.end));
    let mut out: Vec<Range> = Vec::with_capacity(v.len());
    for r in v {
        match out.last_mut() {
            Some(last) if last.end.next_multiple_of(U64) >= r.start & !(U64 - 1) => {
                last.end = last.end.max(r.end);
            }
            _ => out.push(r),
        }
    }
    if out.len() > TEX_PIECES {
        let (start, end) = (out[0].start, out.iter().map(|r| r.end).max().unwrap_or(0));
        out = vec![Range { start, end }];
    }
    out
}

/// The mark of `n` units of texture guard `w` from unit `first` on, clipped
/// to the texture's own range (as a fault's marks are), pushed to `marks`.
fn push_unit_mark(w: &Watch, first: usize, n: usize, marks: &mut Vec<(TextureId, Range)>) {
    let Some(tex) = w.tex else {
        return;
    };
    let lo = (w.start + first as u64 * U64).max(w.range.start);
    let hi = (w.start + (first + n) as u64 * U64).min(w.range.end);
    if lo < hi {
        marks.push((tex, Range { start: lo, end: hi }));
    }
}

/// Where a 64 KiB virtual page falls in a watch.
#[derive(Clone, Copy)]
struct Span {
    /// Index of the first watched unit of the page.
    first: usize,
    /// Its bit in the page's unit masks.
    bit: u32,
    /// Units of the page in the watch.
    n: u32,
}

impl Span {
    fn mask(&self) -> u16 {
        (((1u32 << self.n) - 1) << self.bit) as u16
    }
}

struct Watch {
    /// As asked (reports are clipped to it).
    range: Range,
    /// First byte of unit 0, and one past the last unit.
    start: u64,
    end: u64,
    /// Start of the 64 KiB virtual page `pages[0]` is.
    first_page: u64,
    units: Vec<Unit>,
    /// The physical page at each 64 KiB virtual page of the watch.
    pages: Vec<Option<PhysPage>>,
    /// Dirty units, each once (capacity for all, so a fault never allocates).
    dirty: Vec<u32>,
    /// Hot units (may hold stale ones; cleaned by `GuardTable::watch_hot`).
    hot: Vec<u32>,
    takes: u32,
    /// Bumped when a page under the watch changes (hashes in flight are
    /// stale).
    epoch: u32,
    /// A texture-source guard (WP-M20b), not a CPU watch: no dirty set, no
    /// hot units; a fault marks the texture.
    tex: Option<TextureId>,
    /// A fault opened units since the last re-arm (a hint: a re-arm that
    /// finds it clear skips the walk of the units).
    opened: bool,
    /// A texture guard's table's [`OpenSlots`] (`opened` counted there).
    open: Option<std::sync::Arc<OpenSlots>>,
    /// A CPU watch has dirty or hot units (`CpuWork` counted there).
    cpu_active: bool,
    /// A CPU watch's `(id, CpuWork)` for lock-free empty-take checks.
    cpu_work: Option<(u32, std::sync::Arc<CpuWork>)>,
    /// A CPU watch's own-store map, once asked for (`own_write.rs`): reset
    /// at every change of a page under the watch.
    own: Option<std::sync::Arc<OwnWrites>>,
    /// H32: a texture guard's re-arms in a row that left its due units open
    /// because the protect shards were busy ([`DueArm::Busy`]); 0 after one
    /// that armed.
    busy: u8,
}

/// H32: what a batched re-arm ([`GuardTable::tex_rearm_many`]) does with a
/// **due** unit: open, not pinned by a kernel write, not resting.
pub(crate) enum DueArm<'a> {
    /// The caller holds no protect shard: `None` (nothing changed) if any
    /// unit is due; resting and pinned units are handled as ever.
    NoneHeld,
    /// The caller could not take the shards without waiting: due units stay
    /// open and their texture is marked for them, as a resting unit's is
    /// (the same no-lost-write argument: module docs, guard rest), unless a
    /// guard of the batch was left so `max` times in a row (`None` then,
    /// nothing changed: the caller waits for the shards).
    Busy { max: u8 },
    /// The caller holds the shards `held` says: due units are armed
    /// (`None`, nothing changed, if one's page is not held).
    Held(&'a dyn Fn(PhysPage) -> bool),
}

/// H32: one unit of a texture guard, as a re-arm at `now` sees it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum UnitNow {
    /// Not open: nothing to do.
    Closed,
    /// Open with no page mapped: its `OPEN` goes.
    Unmapped,
    /// A kernel write is under way on it: stays open.
    Pinned,
    /// Opened by a write fault less than its rest ago: stays open, marked.
    Resting,
    /// To arm.
    Due(PhysPage, u16),
}

/// The rest a re-arm gives units (`rest`, `hot_rest`: the table's, 0 off).
#[derive(Clone, Copy)]
struct RestAt {
    now: u64,
    rest: u64,
    hot_rest: u64,
}

fn unit_now(pins: &Pins, w: &Watch, i: usize, r: RestAt) -> UnitNow {
    let u = &w.units[i];
    if u.flags & OPEN == 0 {
        return UnitNow::Closed;
    }
    let Some((page, _, bit)) = w.locate(i) else {
        return UnitNow::Unmapped;
    };
    if pins.has(page, bit) {
        return UnitNow::Pinned;
    }
    // As `tex_rearm_held`: `hash` is the time a fault opened it.
    let unit_rest = if r.hot_rest != 0 && u.flags & HOT != 0 {
        r.hot_rest
    } else {
        r.rest
    };
    if unit_rest != 0 && u.hash != 0 && r.now.saturating_sub(u.hash) < unit_rest {
        return UnitNow::Resting;
    }
    UnitNow::Due(page, bit)
}

/// vk-tex-hook-round2: one guard table's count, per texture slot
/// (`TextureId` modulo the length), of its texture guards with `opened`
/// set. Every change of a texture guard's `opened` is made under the
/// table's lock and goes through [`Watch::set_opened`] /
/// [`Watch::take_opened`] / [`Watch::drop_opened`], so a slot at 0 means
/// no guard of any texture in it has a unit a fault (remap, kernel write)
/// opened since its last re-arm: `tex_rearm_held` would change nothing,
/// and `GuardTable::tex_maybe_open` says so without the lock. Textures
/// sharing a slot only cost a locked look.
pub(super) struct OpenSlots(Box<[std::sync::atomic::AtomicU32]>);

const OPEN_SLOTS: usize = 1 << 16;

impl Default for OpenSlots {
    fn default() -> OpenSlots {
        OpenSlots(
            (0..OPEN_SLOTS)
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
        )
    }
}

impl OpenSlots {
    fn slot(&self, id: TextureId) -> &std::sync::atomic::AtomicU32 {
        &self.0[id.0 as usize % OPEN_SLOTS]
    }

    /// Whether some texture guard in `id`'s slot has `opened` set.
    pub(super) fn maybe_open(&self, id: TextureId) -> bool {
        self.slot(id).load(std::sync::atomic::Ordering::SeqCst) != 0
    }
}

/// `VICTORY_VK_CPU_WATCH_FAST_EMPTY` (on by default; `=0` off): a CPU watch
/// take checks [`CpuWork`] lock-free and returns immediately when no unit in
/// the watch's bucket is dirty or hot, avoiding `GuardTable` lock contention
/// on the 99.9%+ of descriptor syncs where `own_writes` and the ring handled
/// every write.
pub(crate) fn cpu_watch_fast_empty_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_CPU_WATCH_FAST_EMPTY").map_or(true, |v| {
            v.trim() != "0" && !v.trim().eq_ignore_ascii_case("off")
        })
    })
}

const CPU_WORK_SLOTS: usize = 64;

/// Lock-free tracker of CPU watches that currently have dirty or hot units.
/// Mirrors [`OpenSlots`]: every mutation that adds a dirty or hot unit sets
/// `cpu_active` under the guard table's lock before the faulting thread
/// resumes, and a take clears it only when both `dirty` and `hot` are empty.
pub(super) struct CpuWork {
    active: [std::sync::atomic::AtomicU32; CPU_WORK_SLOTS],
    skipped: [std::sync::atomic::AtomicU32; CPU_WORK_SLOTS],
    fast_empty: std::sync::atomic::AtomicU64,
}

impl Default for CpuWork {
    fn default() -> CpuWork {
        CpuWork {
            active: [const { std::sync::atomic::AtomicU32::new(0) }; CPU_WORK_SLOTS],
            skipped: [const { std::sync::atomic::AtomicU32::new(0) }; CPU_WORK_SLOTS],
            fast_empty: std::sync::atomic::AtomicU64::new(0),
        }
    }
}

impl CpuWork {
    #[inline]
    fn idx(id: u32) -> usize {
        id as usize % CPU_WORK_SLOTS
    }

    #[inline]
    pub(super) fn maybe_active(&self, id: u32) -> bool {
        self.active[Self::idx(id)].load(std::sync::atomic::Ordering::SeqCst) != 0
    }

    #[inline]
    pub(super) fn note_fast_empty(&self, id: u32) {
        self.skipped[Self::idx(id)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.fast_empty
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    #[inline]
    fn take_skipped(&self, id: u32) -> u32 {
        self.skipped[Self::idx(id)].swap(0, std::sync::atomic::Ordering::Relaxed)
    }

    #[inline]
    pub(super) fn fast_empty_total(&self) -> u64 {
        self.fast_empty.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl Watch {
    /// Marks this CPU watch active in [`CpuWork`] (it has dirty or hot units).
    fn set_cpu_active(&mut self) {
        if !self.cpu_active
            && let Some((id, cw)) = &self.cpu_work
        {
            cw.active[CpuWork::idx(*id)].fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.cpu_active = true;
        }
    }

    /// Clears this CPU watch's active mark in [`CpuWork`] (no dirty or hot
    /// units left).
    fn clear_cpu_active(&mut self) {
        if self.cpu_active
            && let Some((id, cw)) = &self.cpu_work
        {
            cw.active[CpuWork::idx(*id)].fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
            self.cpu_active = false;
        }
    }

    /// `opened` set (a fault, remap or kernel write opened units of this
    /// texture guard), counted in its table's [`OpenSlots`] **before** the
    /// caller lets the store through (the OS change comes after, under the
    /// protect lock), so a re-arm's lock-free look that finds 0 comes
    /// before it.
    fn set_opened(&mut self) {
        if !self.opened
            && let (Some(tex), Some(open)) = (self.tex, &self.open)
        {
            open.slot(tex)
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
        self.opened = true;
    }

    /// `opened` cleared (a re-arm walked the units), returning what it was.
    fn take_opened(&mut self) -> bool {
        let was = std::mem::take(&mut self.opened);
        if was && let (Some(tex), Some(open)) = (self.tex, &self.open) {
            open.slot(tex)
                .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        }
        was
    }

    /// The guard is going: its count leaves its table's [`OpenSlots`] /
    /// [`CpuWork`].
    fn drop_opened(mut self) {
        self.take_opened();
        self.clear_cpu_active();
    }

    fn span(&self, va: u64) -> Option<Span> {
        let lo = va.max(self.start);
        let hi = (va + PAGE64).min(self.end);
        (lo < hi).then(|| Span {
            first: ((lo - self.start) / U64) as usize,
            bit: ((lo - va) / U64) as u32,
            n: ((hi - lo) / U64) as u32,
        })
    }

    /// The page of unit `i`, its byte offset in it, and its bit.
    fn locate(&self, i: usize) -> Option<(PhysPage, u32, u16)> {
        let va = self.start + i as u64 * U64;
        let j = ((va - self.first_page) / PAGE64) as usize;
        let page = (*self.pages.get(j)?)?;
        let off = (va & (PAGE64 - 1)) as u32;
        Some((page, off, 1u16 << (off / UNIT)))
    }

    fn mark_dirty(&mut self, i: usize) {
        let u = &mut self.units[i];
        if u.flags & DIRTY == 0 {
            u.flags |= DIRTY;
            self.dirty.push(i as u32);
        }
        self.set_cpu_active();
    }
}

#[derive(Clone, Copy)]
struct Link {
    watch: u32,
    /// The virtual page the physical page shows at.
    va: u64,
}

/// The key of the 64 KiB virtual page at `va` in this module's tables: its
/// number. (Its address has 16 low bits of zero, which `FxHasher` keeps: every
/// page would be in one slot.)
fn vpage(va: u64) -> u64 {
    va / PAGE64
}

/// The kernel writes under way on one page: how many on each unit, and the
/// units that have any.
#[derive(Clone, Copy, Default)]
struct PagePins {
    held: u16,
    n: [u32; super::UNITS as usize],
}

/// The units a kernel write is under way on, by page: a write of whole pages
/// is one look-up a page under the table's lock, not one a unit.
#[derive(Default)]
struct Pins(HashMap<PhysPage, PagePins>);

impl Pins {
    /// The pinned units of `page`.
    #[inline]
    fn units(&self, page: PhysPage) -> u16 {
        if self.0.is_empty() {
            return 0;
        }
        self.0.get(&page).map_or(0, |p| p.held)
    }

    /// Whether any unit of `bits` is pinned.
    #[inline]
    fn has(&self, page: PhysPage, bits: u16) -> bool {
        self.units(page) & bits != 0
    }

    fn add(&mut self, page: PhysPage, units: u16) {
        if units == 0 {
            return;
        }
        let p = self.0.entry(page).or_default();
        p.held |= units;
        for (u, n) in p.n.iter_mut().enumerate() {
            *n += u32::from(units >> u & 1);
        }
    }

    /// Takes one write off each of `units` (one that has none is passed over).
    fn sub(&mut self, page: PhysPage, units: u16) {
        let Some(p) = self.0.get_mut(&page) else {
            return;
        };
        for (u, n) in p.n.iter_mut().enumerate() {
            if units & p.held & 1 << u != 0 {
                *n -= 1;
                if *n == 0 {
                    p.held &= !(1 << u);
                }
            }
        }
        if p.held == 0 {
            self.0.remove(&page);
        }
    }
}

#[derive(Default)]
pub(super) struct WatchSet {
    next: u32,
    watches: HashMap<u32, Watch>,
    /// The watches each physical page shows in.
    links: HashMap<PhysPage, Vec<Link>>,
    /// The watches over each 64 KiB virtual page (by [`vpage`]): what a
    /// map or unmap of the page looks up, instead of walking every watch.
    by_page: HashMap<u64, Vec<u32>>,
    /// The watches of each guarded texture (WP-M20b).
    tex: HashMap<TextureId, Vec<u32>>,
    /// The running counters (the gauges are filled in on read).
    pub(super) c: CpuWatchCounters,
    /// The texture guards' running counters (gauges filled in on read).
    tc: TexSourceCounters,
    /// Units a kernel write is under way on (WP-M20e), each with the number
    /// of writes: the consumers' re-arms leave them open.
    pins: Pins,
    /// Pages released lazily (`RemapModes::lazy`), for their section's free
    /// to forget (may hold pages that are no longer lazy: checked there).
    lazy: HashSet<PhysPage>,
    /// vk-tex-hook-round2: the texture guards' `opened`, counted for a
    /// look without the lock (shared with `GuardTable::open`).
    pub(super) open: std::sync::Arc<OpenSlots>,
    /// Lock-free tracker of CPU watches with dirty or hot units (shared with
    /// `GuardTable::cpu_work`).
    pub(super) cpu_work: std::sync::Arc<CpuWork>,
    /// Guard rest in nanoseconds (0: off) and whether remap-opened units
    /// rest too ([`guard_rest_ns_env`], [`guard_rest_remap_env`]).
    pub(super) rest_ns: u64,
    /// Wave H11b: extended rest for confirmed live per-frame texture-guard
    /// units (`u.flags & HOT != 0`).
    pub(super) hot_rest_ns: u64,
    pub(super) rest_remap: bool,
}

impl WatchSet {
    /// An empty set counting its texture guards' `opened` in `open` and CPU
    /// watches' activity in `cpu_work` (both the guard table's).
    pub(super) fn with_open(
        open: std::sync::Arc<OpenSlots>,
        cpu_work: std::sync::Arc<CpuWork>,
    ) -> WatchSet {
        WatchSet {
            open,
            cpu_work,
            rest_ns: guard_rest_ns_env(),
            hot_rest_ns: guard_hot_rest_ns_env(),
            rest_remap: guard_rest_remap_env(),
            ..WatchSet::default()
        }
    }

    /// Whether a watch (a CPU watch or a texture guard) covers the 64 KiB
    /// virtual page at `va`.
    pub(super) fn covers_va(&self, va: u64) -> bool {
        (self.by_page.get(&vpage(va))).is_some_and(|ids| !ids.is_empty())
    }

    /// A store opened lazily released `page` (the fault path forgot it).
    pub(super) fn lazy_faulted(&mut self, page: PhysPage) {
        self.lazy.remove(&page);
        self.tc.lazy_faults += 1;
    }

    /// Whether a CPU watch (not a texture guard) shows in `page`.
    fn cpu_linked(&self, page: PhysPage) -> bool {
        self.links.get(&page).is_some_and(|ls| {
            ls.iter()
                .any(|l| self.watches.get(&l.watch).is_some_and(|w| w.tex.is_none()))
        })
    }
    /// The units of `page` a kernel write is under way on now (their bytes
    /// may still change: never final, `final_class.rs`).
    pub(super) fn pinned_units(&self, page: PhysPage) -> u16 {
        self.pins.units(page)
    }

    /// A write fault at `offset` of `page` (`armed`: the page's armed units
    /// before the fault opened its own; `card`: the card backs the page).
    /// A CPU watch's unit opens and is dirty. A texture guard marks: the
    /// units that open are the faulting unit and, on a page the card does not
    /// back, the rest of each covering guard's units on the page that are
    /// armed and no CPU watch's (see the module doc); each guard with units
    /// among them queues `(texture, range)` in `marks`. Returns the units
    /// opened besides the faulting one. Allocates only for `marks`.
    pub(super) fn fault(
        &mut self,
        page: PhysPage,
        offset: u32,
        card: bool,
        armed: u16,
        marks: &mut Vec<(TextureId, Range)>,
    ) -> u16 {
        let Some(links) = self.links.get(&page) else {
            return 0;
        };
        let at = 1u16 << (offset / UNIT);
        // Guard rest: a texture guard's unit opened here rests from now on
        // (`Unit::hash`), and a fault soon after its re-arm is counted.
        let now = now_ns();
        let quick = if self.rest_ns != 0 {
            self.rest_ns
        } else {
            QUICK_NS
        };
        // Which units open: the faulting one, and each covering texture
        // guard's units on the page that are still armed, but not the units
        // of a CPU watch (it hears its own stores).
        let whole_cpu = !card && watch_whole_page();
        let (mut open, mut cpu) = (at, 0u16);
        for l in links {
            let Some(w) = self.watches.get(&l.watch) else {
                continue;
            };
            let Some(s) = w.span(l.va) else {
                continue;
            };
            if w.tex.is_none() {
                cpu |= s.mask();
                if whole_cpu && s.mask() & at != 0 {
                    open |= s.mask();
                }
            } else if (!card || tex_card_whole_page()) && s.mask() & at != 0 {
                open |= s.mask();
            }
        }
        if !whole_cpu {
            open &= !(cpu & !at);
        }
        open &= armed | at;
        // Whether a texture guard covers the faulting unit, and whether the
        // faulting byte is inside one's exact range (a fault is counted once,
        // however many guards hear it).
        let (mut tex_marked, mut covered, mut inside) = (false, false, false);
        for l in links {
            let Some(w) = self.watches.get_mut(&l.watch) else {
                continue;
            };
            let Some(s) = w.span(l.va) else {
                continue;
            };
            let covers = s.mask() & at != 0;
            let Some(tex) = w.tex else {
                // A CPU watch: its opened unit(s) open and are dirty.
                let hit = if whole_cpu {
                    s.mask() & open
                } else if covers {
                    at
                } else {
                    0
                };
                if hit != 0 {
                    let mut m = hit;
                    while m != 0 {
                        let u = m.trailing_zeros();
                        m &= m - 1;
                        let va = l.va + u64::from(u) * U64;
                        let i = ((va - w.start) / U64) as usize;
                        w.units[i].flags |= OPEN;
                        w.mark_dirty(i);
                    }
                    if covers {
                        self.c.faults += 1;
                    }
                }
                continue;
            };
            let hit = s.mask() & open;
            if hit == 0 {
                continue;
            }
            w.set_opened();
            tex_marked = true;
            if covers {
                covered = true;
                let byte = l.va + u64::from(offset);
                inside |= byte >= w.range.start && byte < w.range.end;
            }
            // One mark for each run of the opened units, clipped to the
            // texture's own range.
            let mut run: Option<(u32, u32)> = None; // (first unit of the guard, count)
            for k in 0..=s.n {
                let on = k < s.n && hit & (1 << (s.bit + k)) != 0;
                if on {
                    let u = &mut w.units[s.first + k as usize];
                    if u.flags & OPEN == 0 {
                        let since_rearm = if u.hash != 0 {
                            now.saturating_sub(u.hash)
                        } else {
                            u64::MAX
                        };
                        if 1u16 << (s.bit + k) == at && since_rearm < quick {
                            self.tc.quick_refaults += 1;
                        }
                        if since_rearm < TEX_HOT_WINDOW_NS {
                            u.streak = u.streak.saturating_add(1);
                            if u.streak >= 2 {
                                u.flags |= HOT;
                            }
                        } else {
                            u.streak = 0;
                            u.flags &= !HOT;
                        }
                    }
                    u.flags |= OPEN;
                    u.hash = now;
                    match &mut run {
                        Some((_, n)) => *n += 1,
                        None => run = Some((s.first as u32 + k, 1)),
                    }
                } else if let Some((first, n)) = run.take() {
                    let lo = (w.start + u64::from(first) * U64).max(w.range.start);
                    let hi = (w.start + u64::from(first + n) * U64).min(w.range.end);
                    if lo < hi {
                        marks.push((tex, Range { start: lo, end: hi }));
                        self.tc.marked += 1;
                    }
                }
            }
        }
        if covered {
            self.tc.faults += 1;
            self.tc.collateral_faults += u64::from(!inside);
        }
        if tex_marked {
            self.tc.units_opened += u64::from(open.count_ones());
        }
        open & !at
    }

    /// `page` was fetched back from the card (`GuardTable::finish_fetch`):
    /// every unit of it is armed again, as [`rearmed`](Self::rearmed), and
    /// its bytes are the card's now, so each CPU-watch unit on it is dirty
    /// for the next take (B2, Neon's review 12-03: a card write into a
    /// watched descriptor heap page was fetched back but never reported, so
    /// the mirror kept the old records). Counted in `card_refreshed`.
    pub(super) fn fetched(&mut self, page: PhysPage) {
        if self.links.is_empty() {
            return;
        }
        let Some(links) = self.links.get(&page) else {
            return;
        };
        let mut refreshed = 0u64;
        for l in links {
            let Some(w) = self.watches.get_mut(&l.watch) else {
                continue;
            };
            let Some(s) = w.span(l.va) else {
                continue;
            };
            let cpu = w.tex.is_none();
            for k in 0..s.n {
                let i = s.first + k as usize;
                w.units[i].flags &= !OPEN;
                if cpu {
                    w.mark_dirty(i);
                    refreshed += 1;
                }
            }
        }
        self.c.card_refreshed += refreshed;
    }

    /// Units `mask` of `page` were armed by someone else (a push's re-arm,
    /// a fetch, a new backing): they are not open any more.
    pub(super) fn rearmed(&mut self, page: PhysPage, mask: u16) {
        if self.links.is_empty() {
            return;
        }
        let Some(links) = self.links.get(&page) else {
            return;
        };
        for l in links {
            let Some(w) = self.watches.get_mut(&l.watch) else {
                continue;
            };
            let Some(s) = w.span(l.va) else {
                continue;
            };
            let m = mask & s.mask();
            for k in 0..s.n {
                if m & (1 << (s.bit + k)) != 0 {
                    w.units[s.first + k as usize].flags &= !OPEN;
                }
            }
        }
    }

    /// The units of `page` any watch covers.
    fn watched_mask(&self, page: PhysPage) -> u16 {
        self.links.get(&page).map_or(0, |ls| {
            ls.iter()
                .filter_map(|l| self.watches.get(&l.watch)?.span(l.va))
                .fold(0, |m, s| m | s.mask())
        })
    }

    /// What `page` is changed (the card backs or claims it, a texture guard
    /// takes it): every CPU watch that shows it forgets whether its own
    /// stores may go through its alias there (`own_write.rs`), and none is
    /// in flight when this returns. Under the table's lock.
    pub(super) fn own_invalidate_page(&self, page: PhysPage) {
        let Some(links) = self.links.get(&page) else {
            return;
        };
        for l in links {
            if let Some(w) = self.watches.get(&l.watch)
                && let Some(own) = &w.own
            {
                own.invalidate(((l.va - w.first_page) / PAGE64) as usize);
            }
        }
    }

    /// `page` is gone from every watch: they have no page there now.
    pub(super) fn unlink_page(&mut self, page: PhysPage) {
        self.own_invalidate_page(page);
        let Some(links) = self.links.remove(&page) else {
            return;
        };
        for l in links {
            let Some(w) = self.watches.get_mut(&l.watch) else {
                continue;
            };
            let Some(s) = w.span(l.va) else {
                continue;
            };
            let j = ((l.va - w.first_page) / PAGE64) as usize;
            if w.pages[j] == Some(page) {
                w.pages[j] = None;
                w.epoch = w.epoch.wrapping_add(1);
                for k in 0..s.n as usize {
                    reset(&mut w.units[s.first + k]);
                }
            }
        }
    }

    /// Removes `page` from lazy-release tracking and unlinks it from any watch.
    pub(super) fn forget_page(&mut self, page: PhysPage) {
        if !self.lazy.is_empty() {
            self.lazy.remove(&page);
        }
        if !self.links.is_empty() {
            self.unlink_page(page);
        }
    }
}

impl Inner {
    /// One move of [`GuardTable::watch_remap_many`], under the table's lock.
    fn watch_remap(
        &mut self,
        va: u64,
        new: Option<PhysPage>,
        marks: &mut Vec<(TextureId, Range)>,
        ops: &mut Vec<GuardOp>,
    ) {
        let va = va & !(PAGE64 - 1);
        // The watches over this page: a lookup, not a walk of every watch
        // (thousands of texture guards).
        let Some(ids) = self.watch.by_page.get(&vpage(va)).cloned() else {
            return;
        };
        for id in ids {
            let (prev, s, tex) = {
                let Some(w) = self.watch.watches.get(&id) else {
                    continue;
                };
                let j = ((va - w.first_page) / PAGE64) as usize;
                (
                    w.pages[j],
                    w.span(va).expect("indexed by its pages"),
                    w.tex.is_some(),
                )
            };
            if prev.is_none() && new.is_none() {
                continue;
            }
            if tex {
                self.watch.tc.remaps += 1;
            } else {
                self.watch.c.remaps += 1;
            }
            let mut released = 0;
            if let Some(p) = prev {
                released = self.watch_unlink(id, va, p);
            }
            if let Some(n) = new {
                self.watch_link_remap(id, va, n, ops, marks);
                // A CPU watch reports the units once (their bytes are new). A
                // texture guard has nothing to report: xmem's map marks the
                // textures over the address (`Engine::mark_textures`).
                if !tex && let Some(w) = self.watch.watches.get_mut(&id) {
                    for k in 0..s.n as usize {
                        w.mark_dirty(s.first + k);
                    }
                }
            }
            if let Some(p) = prev
                && Some(p) != new
            {
                // Lazily only out of a texture guard (the remap storm's);
                // a CPU watch's page opens as before.
                self.watch_release_as(p, released, ops, tex);
            }
        }
    }

    /// A page `mask` of whose units a watch now covers: guards them (a
    /// watch-only page is made write-guarded; a card page is armed). Pushes
    /// the OS change to `ops`.
    fn watch_guard(&mut self, page: PhysPage, mask: u16, ops: &mut Vec<GuardOp>) {
        let sub = self.sub;
        let g = self.pages.get_or_insert_with(page, || PageGuard::new(sub));
        // W41-2: a watch knows whole card pages only: one the card claimed
        // some units of is made no-access whole first (the fetch arms it).
        if g.part != 0 {
            let units = part_to_whole(&mut self.c, g);
            self.pages.nox_entered(page);
            ops.push(GuardOp {
                page,
                units,
                to: Protect::NoAccess,
            });
        }
        let Some(g) = self.pages.get_mut(&page) else {
            return;
        };
        g.watched |= mask;
        let mut armed_now = 0;
        match g.protect {
            Protect::Open => {
                set_protect(&mut self.c, g, Protect::WriteGuard);
                g.armed = mask;
                armed_now = mask;
                ops.push(GuardOp {
                    page,
                    units: mask,
                    to: Protect::WriteGuard,
                });
            }
            Protect::WriteGuard => {
                if g.card {
                    self.watch.c.claimed += 1;
                }
                let arm = mask & !g.armed;
                g.armed |= arm;
                armed_now = arm;
                if arm != 0 {
                    ops.push(GuardOp {
                        page,
                        units: arm,
                        to: Protect::WriteGuard,
                    });
                }
            }
            // Card-owned: the fetch arms the page whole.
            Protect::NoAccess => self.watch.c.claimed += 1,
        }
        // Units this armed were open for another watch of the page (a
        // texture guard over the same bytes, say): not open any more.
        if armed_now != 0 {
            self.watch.rearmed(page, armed_now);
        }
    }

    /// A watch let go of units `released` of `page` (its link is already
    /// removed): the page is guarded for the watches that remain, or, if
    /// none is left, as the card path has it (armed), or not at all.
    fn watch_release(&mut self, page: PhysPage, released: u16, ops: &mut Vec<GuardOp>) {
        self.watch_release_as(page, released, ops, false);
    }

    /// [`watch_release`](Inner::watch_release); `remap`: a remap let go of
    /// the page (`RemapModes::lazy` keeps it armed if no watch is left).
    fn watch_release_as(
        &mut self,
        page: PhysPage,
        released: u16,
        ops: &mut Vec<GuardOp>,
        remap: bool,
    ) {
        let watched = self.watch.watched_mask(page);
        let modes = self.remap;
        let Some(g) = self.pages.get_mut(&page) else {
            return;
        };
        g.watched = watched;
        if watched == 0 && !g.card && g.protect == Protect::WriteGuard && modes.exact {
            if g.armed == 0 {
                // Nothing of it is protected at any view (`exact`): forget
                // it, no protection change.
                self.c.guarded_pages -= 1;
                self.pages.remove(&page);
                self.watch.tc.lazy_empty += 1;
                return;
            }
            if remap && modes.lazy {
                // Kept as armed as it is, nobody's (module doc): the fault
                // path opens and forgets it at its first store.
                self.watch.lazy.insert(page);
                self.watch.tc.lazy_kept += 1;
                return;
            }
        }
        if watched != 0 {
            // Units only the released watch had: nothing guards them for
            // another watch, and nothing else guards a page the card does not
            // back, so they open (or each store to one would fault, as
            // collateral, once).
            let free = released & !watched & g.armed;
            if !g.card && g.protect == Protect::WriteGuard && free != 0 {
                g.armed &= !free;
                ops.push(GuardOp {
                    page,
                    units: free,
                    to: Protect::Open,
                });
            }
            return;
        }
        if !g.card {
            // Guarded for the watch alone: open it, forget it.
            if g.protect != Protect::Open {
                self.c.guarded_pages -= 1;
                ops.push(GuardOp {
                    page,
                    units: ALL,
                    to: Protect::Open,
                });
            }
            self.pages.remove(&page);
        } else if g.protect == Protect::WriteGuard {
            // The card path guards the page: its units go back to it armed
            // (an open unit of ours would never be re-armed by a push).
            let arm = released & !g.armed;
            g.armed |= arm;
            if arm != 0 {
                ops.push(GuardOp {
                    page,
                    units: arm,
                    to: Protect::WriteGuard,
                });
            }
        }
    }

    /// Watch `id` shows `phys` at the virtual page `va` (its units there
    /// reset to armed; the caller marks them dirty if their bytes are new).
    fn watch_link(&mut self, id: u32, va: u64, phys: PhysPage, ops: &mut Vec<GuardOp>) {
        let ws = &mut self.watch;
        // The CPU watches already on `phys` (a texture guard taking it, say)
        // and this watch at `va` look again before an own store goes there.
        ws.own_invalidate_page(phys);
        let Some(w) = ws.watches.get_mut(&id) else {
            return;
        };
        let Some(s) = w.span(va) else {
            return;
        };
        let j = ((va - w.first_page) / PAGE64) as usize;
        if let Some(own) = &w.own {
            own.invalidate(j);
        }
        w.pages[j] = Some(phys);
        w.epoch = w.epoch.wrapping_add(1);
        for k in 0..s.n as usize {
            reset(&mut w.units[s.first + k]);
        }
        let ls = ws.links.entry(phys).or_default();
        if !ls.iter().any(|l| l.watch == id && l.va == va) {
            ls.push(Link { watch: id, va });
        }
        self.watch_guard(phys, s.mask(), ops);
    }

    /// [`watch_link`](Inner::watch_link) for a remap: a texture guard's new
    /// page is left open instead of armed (`RemapModes::defer`, module doc)
    /// when the card has not touched it and no CPU watch covers it: the
    /// units it has not armed already are `OPEN` in the guard and the
    /// texture is marked for them in `marks`, as the fault path would after
    /// a store to each. Anything else is linked as by `watch_link`.
    fn watch_link_remap(
        &mut self,
        id: u32,
        va: u64,
        phys: PhysPage,
        ops: &mut Vec<GuardOp>,
        marks: &mut Vec<(TextureId, Range)>,
    ) {
        let deferrable = self.remap.defer
            && self.watch.watches.get(&id).is_some_and(|w| w.tex.is_some())
            && self
                .pages
                .get(&phys)
                .is_none_or(|g| !g.card && g.protect != Protect::NoAccess)
            && !self.watch.cpu_linked(phys);
        if !deferrable {
            self.watch_link(id, va, phys, ops);
            return;
        }
        let ws = &mut self.watch;
        let Some(w) = ws.watches.get_mut(&id) else {
            return;
        };
        let Some(s) = w.span(va) else {
            return;
        };
        let j = ((va - w.first_page) / PAGE64) as usize;
        w.pages[j] = Some(phys);
        w.epoch = w.epoch.wrapping_add(1);
        for k in 0..s.n as usize {
            reset(&mut w.units[s.first + k]);
        }
        let ls = ws.links.entry(phys).or_default();
        if !ls.iter().any(|l| l.watch == id && l.va == va) {
            ls.push(Link { watch: id, va });
        }
        let sub = self.sub;
        let g = self.pages.get_or_insert_with(phys, || PageGuard::new(sub));
        let mask = s.mask();
        g.watched |= mask;
        if g.protect == Protect::Open {
            // Tracked from now on, with nothing armed: the OS truth.
            set_protect(&mut self.c, g, Protect::WriteGuard);
            g.armed = 0;
        }
        // Units the page has armed already (another guard's) stay armed and
        // are not open in this guard (reset above); the rest open, marked.
        let open = mask & !g.armed;
        if open == 0 {
            return;
        }
        let ws = &mut self.watch;
        let (rest_remap, now) = (ws.rest_ns != 0 && ws.rest_remap, now_ns());
        let Some(w) = ws.watches.get_mut(&id) else {
            return;
        };
        let Some(tex) = w.tex else {
            return;
        };
        w.set_opened();
        ws.tc.remap_deferred += 1;
        ws.tc.remap_deferred_units += u64::from(open.count_ones());
        // One mark for each run of the opened units, clipped to the
        // texture's own range (as `WatchSet::fault`).
        let mut run: Option<(u32, u32)> = None; // (first unit of the guard, count)
        for k in 0..=s.n {
            let on = k < s.n && open & (1 << (s.bit + k)) != 0;
            if on {
                let u = &mut w.units[s.first + k as usize];
                u.flags |= OPEN;
                // Rests only with `VICTORY_VK_GUARD_REST_REMAP=1`.
                u.hash = if rest_remap { now } else { 0 };
                match &mut run {
                    Some((_, n)) => *n += 1,
                    None => run = Some((s.first as u32 + k, 1)),
                }
            } else if let Some((first, n)) = run.take() {
                let lo = (w.start + u64::from(first) * U64).max(w.range.start);
                let hi = (w.start + u64::from(first + n) * U64).min(w.range.end);
                if lo < hi {
                    marks.push((tex, Range { start: lo, end: hi }));
                }
            }
        }
    }

    /// Watch `id` no longer shows `phys` at `va`: the link goes. The mask of
    /// the units it covered is returned for `watch_release`.
    fn watch_unlink(&mut self, id: u32, va: u64, phys: PhysPage) -> u16 {
        let ws = &mut self.watch;
        let mut released = 0;
        if let Some(w) = ws.watches.get_mut(&id)
            && let Some(s) = w.span(va)
        {
            released = s.mask();
            let j = ((va - w.first_page) / PAGE64) as usize;
            if let Some(own) = &w.own {
                own.invalidate(j);
            }
            if w.pages[j] == Some(phys) {
                w.pages[j] = None;
            }
            w.epoch = w.epoch.wrapping_add(1);
            for k in 0..s.n as usize {
                reset(&mut w.units[s.first + k]);
            }
        }
        if let Some(ls) = ws.links.get_mut(&phys) {
            ls.retain(|l| !(l.watch == id && l.va == va));
            if ls.is_empty() {
                ws.links.remove(&phys);
            }
        }
        released
    }

    /// A new watch of `range` (a CPU watch, or texture `tex`'s guard):
    /// resolves its pages through `pages` and guards them. Returns the watch
    /// id (never 0) and the OS changes.
    fn add_watch(
        &mut self,
        range: Range,
        tex: Option<TextureId>,
        pages: &PageTable,
    ) -> (u32, Vec<GuardOp>) {
        self.add_watch_with(range, tex, &|va| pages.phys_at(va))
    }

    /// [`add_watch`](Inner::add_watch) with the pages resolved by `phys`
    /// (a snapshot the caller checked its locks against).
    fn add_watch_with(
        &mut self,
        range: Range,
        tex: Option<TextureId>,
        phys: &dyn Fn(u64) -> Option<PhysPage>,
    ) -> (u32, Vec<GuardOp>) {
        let start = range.start & !(U64 - 1);
        let end = range.end.next_multiple_of(U64).max(start);
        let n = ((end - start) / U64) as usize;
        let first_page = start & !(PAGE64 - 1);
        let npages = (end - first_page).div_ceil(PAGE64) as usize;
        self.watch.next += 1;
        let id = self.watch.next;
        self.watch.watches.insert(
            id,
            Watch {
                range,
                start,
                end,
                first_page,
                units: vec![Unit::default(); n],
                pages: vec![None; npages],
                // A fault never allocates for a CPU watch; a texture guard
                // has no dirty set.
                dirty: if tex.is_some() {
                    Vec::new()
                } else {
                    Vec::with_capacity(n)
                },
                hot: Vec::new(),
                takes: 0,
                epoch: 0,
                tex,
                opened: false,
                open: tex.map(|_| std::sync::Arc::clone(&self.watch.open)),
                cpu_active: false,
                cpu_work: tex
                    .is_none()
                    .then(|| (id, std::sync::Arc::clone(&self.watch.cpu_work))),
                own: None,
                busy: 0,
            },
        );
        let mut ops = Vec::new();
        for j in 0..npages {
            let va = first_page + j as u64 * PAGE64;
            self.watch.by_page.entry(vpage(va)).or_default().push(id);
            if let Some(phys) = phys(va) {
                self.watch_link(id, va, phys, &mut ops);
            }
        }
        (id, ops)
    }

    /// Drops watch `id`: its pages are let go (see `watch_release`).
    fn remove_watch(&mut self, id: u32) -> Vec<GuardOp> {
        let Some(w) = self.watch.watches.get(&id) else {
            return Vec::new();
        };
        // Own stores into its range go to the title address from here on,
        // none through an alias in flight once this returns.
        if let Some(own) = &w.own {
            own.invalidate_all(TITLE);
        }
        let vas: Vec<u64> = (0..w.pages.len())
            .map(|j| w.first_page + j as u64 * PAGE64)
            .collect();
        let links: Vec<(u64, PhysPage)> = w
            .pages
            .iter()
            .enumerate()
            .filter_map(|(j, p)| Some((w.first_page + j as u64 * PAGE64, (*p)?)))
            .collect();
        let mut ops = Vec::new();
        for (va, phys) in links {
            let released = self.watch_unlink(id, va, phys);
            self.watch_release(phys, released, &mut ops);
        }
        for va in vas {
            if let Some(ids) = self.watch.by_page.get_mut(&vpage(va)) {
                ids.retain(|&x| x != id);
                if ids.is_empty() {
                    self.watch.by_page.remove(&vpage(va));
                }
            }
        }
        if let Some(w) = self.watch.watches.remove(&id) {
            // (The unlinks above set its pages `UNKNOWN`: a look finds no
            // watch, but `TITLE` spares it the look.)
            if let Some(own) = &w.own {
                own.invalidate_all(TITLE);
            }
            w.drop_opened();
        }
        ops
    }

    /// One chunk of a take (see [`Take`]): decides each unit, re-arms what
    /// goes back to guarded in the table, and returns the OS changes (to be
    /// applied under the same hold of the protect lock) and whether more
    /// chunks follow. `None`: the watch is gone.
    fn watch_chunk(&mut self, t: &mut Take) -> Option<(Vec<GuardOp>, bool)> {
        let Inner { pages, watch, .. } = self;
        let ws = &mut *watch;
        // Units a kernel write is under way on (WP-M20e): not guarded again
        // until it ends, or the kernel's write would fail.
        let pins = &ws.pins;
        let w = ws.watches.get_mut(&t.id)?;
        let take = w.takes;
        let end = (t.next + CHUNK).min(t.items.len());
        let mut arms: Vec<(PhysPage, u16)> = Vec::new();
        for k in t.next..end {
            let i = t.items[k] as usize;
            let loc = w.locate(i);
            let hash = t
                .hashes
                .binary_search_by_key(&(i as u32), |h| h.0)
                .ok()
                .and_then(|x| t.hashes[x].1);
            let u = &mut w.units[i];
            let dirty = u.flags & DIRTY != 0;
            u.flags &= !DIRTY;
            let Some((page, _, bit)) = loc else {
                // Nothing mapped: nothing to read or guard (a unit that
                // faulted before its page went is still reported).
                if dirty {
                    t.report.push(i as u32);
                }
                reset(u);
                continue;
            };
            let guarded = pages
                .get(&page)
                .is_some_and(|g| g.protect == Protect::WriteGuard);
            let pinned = pins.has(page, bit);
            let mut arm = false;
            match (dirty, u.flags & HOT != 0) {
                (true, false) => {
                    t.report.push(i as u32);
                    u.streak = if u.streak > 0 && take.wrapping_sub(u.last) <= watch_hot_gap() {
                        u.streak.saturating_add(1)
                    } else {
                        1
                    };
                    u.last = take;
                    if (u.streak >= WATCH_HOT_STREAK || pinned) && guarded {
                        // Written in consecutive takes (or under a kernel
                        // write, which it is not guarded again for): stays
                        // open. Its baseline hash is taken at the end of the
                        // take.
                        u.flags |= HOT | OPEN;
                        u.flags &= !HASHED;
                        u.idle = 0;
                        w.hot.push(i as u32);
                        w.set_cpu_active();
                        t.baseline.push(i as u32);
                    } else {
                        u.flags &= !OPEN;
                        arm = true;
                    }
                }
                (true, true) => {
                    // Faulted while hot (armed by another path): still hot.
                    t.report.push(i as u32);
                    u.idle = 0;
                    u.last = take;
                    u.flags = (u.flags | OPEN) & !HASHED;
                    t.baseline.push(i as u32);
                }
                (false, true) => {
                    let changed = match hash {
                        Some(h) if u.flags & HASHED != 0 => h != u.hash,
                        _ => true,
                    };
                    if changed {
                        t.report.push(i as u32);
                        u.idle = 0;
                        match hash {
                            Some(h) => {
                                u.hash = h;
                                u.flags |= HASHED;
                            }
                            None => u.flags &= !HASHED,
                        }
                    } else {
                        u.idle += 1;
                        let idle_limit = watch_idle_takes();
                        if u.idle >= idle_limit && pinned {
                            // A kernel write is under way: guarded again at
                            // a later take.
                            u.idle = idle_limit - 1;
                        } else if u.idle >= idle_limit {
                            // Quiet: guard it again, then look once more
                            // (a store may have beaten the protection). The
                            // hash it had stays to compare with.
                            u.flags &= !(HOT | OPEN);
                            u.idle = 0;
                            u.streak = 0;
                            arm = true;
                            t.verify.push(i as u32);
                        }
                    }
                }
                (false, false) => {}
            }
            if arm && guarded {
                if let Some(g) = pages.get_mut(&page) {
                    g.armed |= bit;
                }
                arms.push((page, bit));
            }
        }
        t.next = end;
        for &(p, m) in &arms {
            ws.rearmed(p, m);
        }
        Some((merge_ops(arms, Protect::WriteGuard), end < t.items.len()))
    }
}

/// A take in progress (the phases are in `Engine::take_cpu_writes`).
pub(crate) struct Take {
    id: u32,
    epoch: u32,
    /// Hashes of the hot units made before the chunks, by unit.
    hashes: Vec<(u32, Option<u64>)>,
    /// The units to decide: dirty ones and hot ones, ascending.
    items: Vec<u32>,
    next: usize,
    report: Vec<u32>,
    /// Units that turned hot (or were written while hot): hash them last.
    baseline: Vec<u32>,
    /// Units re-guarded: hash them last and report a change.
    verify: Vec<u32>,
    /// Hashes made so far (4 KiB each).
    hashed: u64,
}

/// The hot units of a watch, to hash before a take.
pub(crate) struct Hot {
    pub epoch: u32,
    /// `(unit, page, offset in page)`, ascending by unit.
    pub units: Vec<(u32, PhysPage, u32)>,
}

impl GuardTable {
    /// The exact counters of the CPU watches.
    pub fn cpu_watch_counters(&self) -> CpuWatchCounters {
        let inner = self.lock();
        let mut c = inner.watch.c;
        c.takes += self.cpu_work.fast_empty_total();
        for w in inner.watch.watches.values().filter(|w| w.tex.is_none()) {
            c.watches += 1;
            c.watched_units += w.units.len() as u64;
            c.hot_units += w.units.iter().filter(|u| u.flags & HOT != 0).count() as u64;
            for (j, p) in w.pages.iter().enumerate() {
                if p.is_none()
                    && let Some(s) = w.span(w.first_page + j as u64 * PAGE64)
                {
                    c.unmapped_units += u64::from(s.n);
                }
            }
        }
        c
    }

    // ---- own stores (`own_write.rs`) -----------------------------------------

    /// CPU watch `id`'s own-store map (made at the first ask). `None`: no
    /// such CPU watch.
    pub(crate) fn own_writes(&self, id: u32) -> Option<std::sync::Arc<OwnWrites>> {
        let mut inner = self.lock();
        let w = inner.watch.watches.get_mut(&id)?;
        if w.tex.is_some() {
            return None;
        }
        let npages = w.pages.len();
        let (range, first_page) = (w.range, w.first_page);
        Some(std::sync::Arc::clone(w.own.get_or_insert_with(|| {
            std::sync::Arc::new(OwnWrites::new(id, range, first_page, npages))
        })))
    }

    /// The page at slot `j` of `own`'s watch, if own stores may go through
    /// its alias as the table stands (module doc of `own_write.rs`): the
    /// watch is there and is `own`'s, the page is mapped there, write-guarded,
    /// not the card's and under no texture guard.
    fn own_page(inner: &Inner, own: &std::sync::Arc<OwnWrites>, j: usize) -> Option<PhysPage> {
        let ws = &inner.watch;
        let w = ws.watches.get(&own.watch)?;
        if !w
            .own
            .as_ref()
            .is_some_and(|o| std::sync::Arc::ptr_eq(o, own))
        {
            return None;
        }
        let page = (*w.pages.get(j)?)?;
        let g = inner.pages.get(&page)?;
        let tex_on_page = ws.links.get(&page).is_some_and(|ls| {
            ls.iter()
                .any(|l| ws.watches.get(&l.watch).is_none_or(|x| x.tex.is_some()))
        });
        (g.protect == Protect::WriteGuard && !g.card && !tex_on_page).then_some(page)
    }

    /// A look at slot `j` of `own` (its first half): the page whose alias the
    /// engine is to find, or `None` (the slot is known already, or own stores
    /// go to the title address there: set so).
    pub(crate) fn own_probe(&self, own: &std::sync::Arc<OwnWrites>, j: usize) -> Option<PhysPage> {
        let inner = self.lock();
        if own.get(j) != UNKNOWN {
            return None;
        }
        let page = Self::own_page(&inner, own, j);
        if page.is_none() {
            own.set(j, TITLE);
        }
        page
    }

    /// The look's second half: `alias` is `page`'s (from `PageBytes::alias`,
    /// found with no lock held). Stored if the slot is still unknown and the
    /// page is still `j`'s and may take own stores; a page that changed
    /// meanwhile is left unknown (the next store looks again).
    pub(crate) fn own_commit(
        &self,
        own: &std::sync::Arc<OwnWrites>,
        j: usize,
        page: PhysPage,
        alias: Option<usize>,
    ) -> bool {
        let inner = self.lock();
        if own.get(j) != UNKNOWN {
            return false;
        }
        match (Self::own_page(&inner, own, j), alias) {
            (Some(p), Some(a)) if p == page && a > TITLE => {
                own.set(j, a);
                true
            }
            (Some(p), _) if p != page => false,
            _ => {
                own.set(j, TITLE);
                false
            }
        }
    }

    /// Whether any watch exists, CPU or texture (the map/unmap hook's first
    /// look).
    pub(crate) fn has_cpu_watches(&self) -> bool {
        !self.lock().watch.watches.is_empty()
    }

    // ---- texture sources (WP-M20b) -----------------------------------------------

    /// The texture guards' running counters (the gauges left 0).
    pub fn tex_running(&self) -> TexSourceCounters {
        self.lock().watch.tc
    }

    /// The exact counters of the texture-source guards.
    pub fn tex_counters(&self) -> TexSourceCounters {
        let inner = self.lock();
        let ws = &inner.watch;
        let mut c = ws.tc;
        // vk-tex-hook-round2: the re-arms the lock-free look let off are
        // re-arm calls that changed nothing.
        c.rearm_calls += self.rearm_fast.load(std::sync::atomic::Ordering::Relaxed);
        c.live = ws.tex.len() as u64;
        for w in ws.watches.values().filter(|w| w.tex.is_some()) {
            c.units += w.units.len() as u64;
            for (j, p) in w.pages.iter().enumerate() {
                if p.is_none()
                    && let Some(s) = w.span(w.first_page + j as u64 * PAGE64)
                {
                    c.unmapped_units += u64::from(s.n);
                }
            }
        }
        // Scans the linked pages (a few tens of thousands at most): the
        // counters are read for the log, not per frame.
        c.pages_guarded = ws
            .links
            .values()
            .filter(|ls| {
                ls.iter()
                    .any(|l| ws.watches.get(&l.watch).is_some_and(|w| w.tex.is_some()))
            })
            .count() as u64;
        c
    }

    /// A registration was refused (not class B).
    pub(crate) fn tex_refused(&self) {
        self.lock().watch.tc.refused += 1;
    }

    /// Guards the source `ranges` of texture `id` (empty ranges are skipped;
    /// the caller dropped any guard `id` had). Returns the OS changes.
    pub(crate) fn tex_add(
        &self,
        id: TextureId,
        ranges: &[Range],
        pages: &PageTable,
    ) -> Vec<GuardOp> {
        let pieces = tex_pieces(ranges);
        if pieces.is_empty() {
            return Vec::new();
        }
        let mut inner = self.lock();
        let mut ops = Vec::new();
        let mut ids = Vec::with_capacity(pieces.len());
        for r in pieces {
            let (wid, o) = inner.add_watch(r, Some(id), pages);
            ids.push(wid);
            ops.extend(o);
        }
        inner.watch.tex.insert(id, ids);
        inner.watch.tc.registered += 1;
        ops
    }

    /// The physical pages a [`tex_replace`](GuardTable::tex_replace) of
    /// texture `id` by `ranges` would change now: the pages of `id`'s guard
    /// and those `ranges` map to. A hint for the caller's protect shards
    /// (the table can change before the replace, which checks again).
    pub(crate) fn tex_replace_pages(
        &self,
        id: TextureId,
        ranges: &[Range],
        pages: &PageTable,
    ) -> Vec<PhysPage> {
        let mut out = Vec::new();
        for r in tex_pieces(ranges) {
            for_each_page64(r, |va| out.extend(pages.phys_at(va)));
        }
        let inner = self.lock();
        if let Some(ids) = inner.watch.tex.get(&id) {
            for wid in ids {
                if let Some(w) = inner.watch.watches.get(wid) {
                    out.extend(w.pages.iter().flatten().copied());
                }
            }
        }
        out
    }

    /// Replaces texture `id`'s guard (if any) by one over `ranges`, as
    /// [`tex_remove`](GuardTable::tex_remove) then
    /// [`tex_add`](GuardTable::tex_add) in one hold of the table, if every
    /// page it changes is `held` (its protect shard is the caller's).
    /// `None`, with nothing changed, if one is not. The OS changes are
    /// returned.
    pub(crate) fn tex_replace(
        &self,
        id: TextureId,
        ranges: &[Range],
        pages: &PageTable,
        held: &dyn Fn(PhysPage) -> bool,
    ) -> Option<Vec<GuardOp>> {
        let pieces = tex_pieces(ranges);
        // The new guard's pages, resolved once: the same snapshot is checked
        // and linked (the page table is not under the table's lock; a remap
        // after it is the watch-follow's, under every shard).
        let mut snap: HashMap<u64, Option<PhysPage>> = HashMap::default();
        for r in &pieces {
            for_each_page64(*r, |va| {
                snap.entry(vpage(va)).or_insert_with(|| pages.phys_at(va));
            });
        }
        if snap.values().flatten().any(|p| !held(*p)) {
            return None;
        }
        let mut inner = self.lock();
        if let Some(ids) = inner.watch.tex.get(&id) {
            for wid in ids {
                if let Some(w) = inner.watch.watches.get(wid)
                    && w.pages.iter().flatten().any(|p| !held(*p))
                {
                    return None;
                }
            }
        }
        let mut ops = Vec::new();
        if let Some(ids) = inner.watch.tex.remove(&id) {
            for wid in ids {
                ops.extend(inner.remove_watch(wid));
            }
        }
        if pieces.is_empty() {
            return Some(ops);
        }
        let phys = |va: u64| snap.get(&vpage(va)).copied().flatten();
        let mut ids = Vec::with_capacity(pieces.len());
        for r in pieces {
            let (wid, o) = inner.add_watch_with(r, Some(id), &phys);
            ids.push(wid);
            ops.extend(o);
        }
        inner.watch.tex.insert(id, ids);
        inner.watch.tc.registered += 1;
        Some(ops)
    }

    /// Drops texture `id`'s guard: its pages are let go (`watch_release`).
    /// The OS changes are returned. A texture not guarded: nothing.
    pub(crate) fn tex_remove(&self, id: TextureId) -> Vec<GuardOp> {
        let mut inner = self.lock();
        let Some(ids) = inner.watch.tex.remove(&id) else {
            return Vec::new();
        };
        let mut ops = Vec::new();
        for wid in ids {
            ops.extend(inner.remove_watch(wid));
        }
        ops
    }

    /// Guards again the units of texture `id` a fault opened (the consumer
    /// calls it before it reads the texture's bytes: module doc). A unit on a
    /// page the card owns (no access) is the fetch's to arm. The OS changes
    /// are returned.
    /// vk-tex-hook-round2: false when no texture guard of `id` (nor of any
    /// texture sharing its slot) has units opened since its last re-arm, so
    /// a re-arm would change nothing ([`OpenSlots`]); read with no lock.
    /// A fault that opens units after this answered false comes after it
    /// (its count is taken before the store goes through), and marks the
    /// texture for a later visit, which re-arms it then.
    pub(crate) fn tex_maybe_open(&self, id: TextureId) -> bool {
        self.open.maybe_open(id)
    }

    /// A re-arm that [`tex_maybe_open`](Self::tex_maybe_open) let off
    /// without the lock: counted in `TexSourceCounters::rearm_calls`
    /// (as the locked call that would have changed nothing).
    pub(crate) fn note_rearm_fast(&self) {
        self.rearm_fast
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn tex_rearm(&self, id: TextureId) -> (Vec<GuardOp>, Vec<(TextureId, Range)>) {
        self.tex_rearm_held(id, &|_| true).unwrap_or_default()
    }

    /// This table's guard rest ([`guard_rest_ns_env`]; tests), in
    /// microseconds (0: off), and whether remap-opened units rest too.
    pub fn set_guard_rest_us(&self, us: u64, remap: bool) {
        let mut inner = self.lock();
        inner.watch.rest_ns = us * 1000;
        inner.watch.rest_remap = remap;
    }

    /// The pages of texture `id`'s open units, which a re-arm would change
    /// now: a hint for the caller's protect shards (a fault can open more
    /// before the re-arm, which checks again).
    pub(crate) fn tex_rearm_pages(&self, id: TextureId) -> Vec<PhysPage> {
        let inner = self.lock();
        let ws = &inner.watch;
        let mut out = Vec::new();
        let Some(wids) = ws.tex.get(&id) else {
            return out;
        };
        for wid in wids {
            let Some(w) = ws.watches.get(wid).filter(|w| w.opened) else {
                continue;
            };
            for i in 0..w.units.len() {
                if w.units[i].flags & OPEN != 0
                    && let Some((page, _, _)) = w.locate(i)
                    && out.last() != Some(&page)
                {
                    out.push(page);
                }
            }
        }
        out
    }

    /// [`tex_rearm`](GuardTable::tex_rearm) if every page of an open unit
    /// is `held` (its protect shard is the caller's); `None`, with nothing
    /// changed, if one is not.
    ///
    /// Guard rest ([`guard_rest_ns_env`]): a unit a fault opened less than
    /// the rest ago stays open, and its texture is marked for it again: the
    /// marks are returned with the OS changes, for the caller to queue for
    /// the next plan (as a fault's), so the open unit is read again then.
    pub(crate) fn tex_rearm_held(
        &self,
        id: TextureId,
        held: &dyn Fn(PhysPage) -> bool,
    ) -> Option<(Vec<GuardOp>, Vec<(TextureId, Range)>)> {
        let mut inner = self.lock();
        let Inner {
            pages, watch: ws, ..
        } = &mut *inner;
        let Some(wids) = ws.tex.get(&id) else {
            return Some((Vec::new(), Vec::new()));
        };
        for wid in wids {
            let Some(w) = ws.watches.get(wid).filter(|w| w.opened) else {
                continue;
            };
            for i in 0..w.units.len() {
                if w.units[i].flags & OPEN != 0
                    && let Some((page, _, _)) = w.locate(i)
                    && !held(page)
                {
                    return None;
                }
            }
        }
        ws.tc.rearm_calls += 1;
        let mut arms: Vec<(PhysPage, u16)> = Vec::new();
        let mut marks: Vec<(TextureId, Range)> = Vec::new();
        let mut deferred = 0u64;
        let mut rested = 0u64;
        let rest = ws.rest_ns;
        let hot_rest = if rest != 0 { ws.hot_rest_ns } else { 0 };
        let now = now_ns();
        for wid in wids {
            let Some(w) = ws.watches.get_mut(wid) else {
                continue;
            };
            if !w.take_opened() {
                continue;
            }
            let mut left = false;
            // The run of resting units being marked: (first unit, count).
            let mut run: Option<(usize, usize)> = None;
            for i in 0..w.units.len() {
                if w.units[i].flags & OPEN == 0 {
                    continue;
                }
                let Some((page, _, bit)) = w.locate(i) else {
                    w.units[i].flags &= !OPEN;
                    continue;
                };
                // A kernel write is under way on it (WP-M20e): it stays
                // open (the write would fail guarded); the re-arm after the
                // write closes it.
                if ws.pins.has(page, bit) {
                    left = true;
                    deferred += 1;
                    continue;
                }
                // Guard rest: the title wrote it a moment ago and is likely
                // still writing it. It stays open, counted as written: the
                // texture is marked for it again (below), and a re-arm after
                // its rest arms it. Wave H11b: confirmed per-frame hot texture
                // units rest longer (`hot_rest`) to cut VirtualProtect IPIs.
                let opened_at = w.units[i].hash;
                let unit_rest = if hot_rest != 0 && w.units[i].flags & HOT != 0 {
                    hot_rest
                } else {
                    rest
                };
                if unit_rest != 0 && opened_at != 0 && now.saturating_sub(opened_at) < unit_rest {
                    left = true;
                    rested += 1;
                    run = match run {
                        Some((first, n)) if first + n == i => Some((first, n + 1)),
                        Some((first, n)) => {
                            push_unit_mark(w, first, n, &mut marks);
                            Some((i, 1))
                        }
                        None => Some((i, 1)),
                    };
                    continue;
                }
                w.units[i].flags &= !OPEN;
                // Re-armed now (a fault soon after is a quick re-fault).
                w.units[i].hash = now;
                if let Some(g) = pages.get_mut(&page)
                    && g.protect == Protect::WriteGuard
                {
                    g.armed |= bit;
                    arms.push((page, bit));
                }
            }
            if let Some((first, n)) = run {
                push_unit_mark(w, first, n, &mut marks);
            }
            // Units left open are the next re-arm's to walk for.
            if left {
                w.set_opened();
            }
        }
        ws.tc.kernel_rearms_deferred += deferred;
        ws.tc.rested_units += rested;
        ws.tc.rest_marks += marks.len() as u64;
        if arms.is_empty() {
            return Some((Vec::new(), marks));
        }
        ws.tc.rearms += 1;
        ws.tc.rearmed_units += arms.len() as u64;
        for &(p, m) in &arms {
            ws.rearmed(p, m);
        }
        Some((merge_ops(arms, Protect::WriteGuard), marks))
    }

    // ---- H32: batched re-arms (`Engine::rearm_texture_sources`) ------------------

    /// The pages of the **due** units ([`UnitNow::Due`]) of textures `ids`:
    /// those a re-arm would protect now, not the resting or pinned ones it
    /// leaves open (a hint for the caller's protect shards: empty, it takes
    /// none, [`DueArm::NoneHeld`]). Sorted, each once.
    pub(crate) fn tex_due_pages(&self, ids: &[TextureId]) -> Vec<PhysPage> {
        let inner = self.lock();
        let ws = &inner.watch;
        let r = RestAt {
            now: now_ns(),
            rest: ws.rest_ns,
            hot_rest: if ws.rest_ns != 0 { ws.hot_rest_ns } else { 0 },
        };
        let mut out = Vec::new();
        for id in ids {
            let Some(wids) = ws.tex.get(id) else {
                continue;
            };
            for wid in wids {
                let Some(w) = ws.watches.get(wid).filter(|w| w.opened) else {
                    continue;
                };
                for i in 0..w.units.len() {
                    if let UnitNow::Due(page, _) = unit_now(&ws.pins, w, i, r)
                        && out.last() != Some(&page)
                    {
                        out.push(page);
                    }
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// [`tex_rearm_held`](GuardTable::tex_rearm_held) for every texture of
    /// `ids` under one hold of the table, with `due` saying what becomes of
    /// the due units (a [`DueArm::Held`] call does exactly what
    /// `tex_rearm_held` does for each texture). One look at the time for
    /// the whole call, so the decision (first pass) and the change (second)
    /// agree. `None`: nothing changed. The OS changes (merged by page over
    /// all the textures) and the marks of the units left open are returned.
    pub(crate) fn tex_rearm_many(
        &self,
        ids: &[TextureId],
        due: DueArm<'_>,
    ) -> Option<(Vec<GuardOp>, Vec<(TextureId, Range)>)> {
        let mut inner = self.lock();
        let Inner {
            pages, watch: ws, ..
        } = &mut *inner;
        let r = RestAt {
            now: now_ns(),
            rest: ws.rest_ns,
            hot_rest: if ws.rest_ns != 0 { ws.hot_rest_ns } else { 0 },
        };
        // The decision: may every due unit be handled as `due` asks?
        for id in ids {
            let Some(wids) = ws.tex.get(id) else {
                continue;
            };
            for wid in wids {
                let Some(w) = ws.watches.get(wid).filter(|w| w.opened) else {
                    continue;
                };
                let mut any_due = false;
                for i in 0..w.units.len() {
                    if let UnitNow::Due(page, _) = unit_now(&ws.pins, w, i, r) {
                        any_due = true;
                        match &due {
                            DueArm::NoneHeld => return None,
                            DueArm::Held(held) if !held(page) => return None,
                            _ => {}
                        }
                    }
                }
                if any_due
                    && let DueArm::Busy { max } = due
                    && w.busy >= max
                {
                    return None;
                }
            }
        }
        let mut arms: Vec<(PhysPage, u16)> = Vec::new();
        let mut marks: Vec<(TextureId, Range)> = Vec::new();
        let (mut deferred, mut rested, mut busy, mut armed_calls) = (0u64, 0u64, 0u64, 0u64);
        let leave_due = matches!(due, DueArm::Busy { .. });
        for id in ids {
            let Some(wids) = ws.tex.get(id) else {
                continue;
            };
            ws.tc.rearm_calls += 1;
            let arms_before = arms.len();
            for wid in wids {
                let Some(w) = ws.watches.get_mut(wid) else {
                    continue;
                };
                // Changing nothing for a guard with nothing opened, the
                // slot's count never dips (`take_opened` then `set_opened`
                // only for a guard that had it).
                if !w.opened {
                    continue;
                }
                w.take_opened();
                let (mut left, mut w_busy, mut w_armed) = (false, false, false);
                // The run of units left open being marked: (first, count).
                let mut run: Option<(usize, usize)> = None;
                for i in 0..w.units.len() {
                    let state = unit_now(&ws.pins, w, i, r);
                    let mark = match state {
                        UnitNow::Closed => continue,
                        UnitNow::Unmapped => {
                            w.units[i].flags &= !OPEN;
                            continue;
                        }
                        UnitNow::Pinned => {
                            left = true;
                            deferred += 1;
                            false
                        }
                        UnitNow::Resting => {
                            left = true;
                            rested += 1;
                            true
                        }
                        UnitNow::Due(_, _) if leave_due => {
                            left = true;
                            w_busy = true;
                            busy += 1;
                            true
                        }
                        UnitNow::Due(page, bit) => {
                            w.units[i].flags &= !OPEN;
                            w.units[i].hash = r.now;
                            w_armed = true;
                            if let Some(g) = pages.get_mut(&page)
                                && g.protect == Protect::WriteGuard
                            {
                                g.armed |= bit;
                                arms.push((page, bit));
                            }
                            false
                        }
                    };
                    if mark {
                        run = match run {
                            Some((first, n)) if first + n == i => Some((first, n + 1)),
                            Some((first, n)) => {
                                push_unit_mark(w, first, n, &mut marks);
                                Some((i, 1))
                            }
                            None => Some((i, 1)),
                        };
                    }
                }
                if let Some((first, n)) = run {
                    push_unit_mark(w, first, n, &mut marks);
                }
                if left {
                    w.set_opened();
                }
                if w_busy {
                    w.busy = w.busy.saturating_add(1);
                } else if w_armed {
                    w.busy = 0;
                }
            }
            if arms.len() > arms_before {
                armed_calls += 1;
            }
        }
        ws.tc.kernel_rearms_deferred += deferred;
        ws.tc.rested_units += rested;
        ws.tc.busy_units += busy;
        ws.tc.rest_marks += marks.len() as u64;
        if arms.is_empty() {
            return Some((Vec::new(), marks));
        }
        ws.tc.rearms += armed_calls;
        ws.tc.rearmed_units += arms.len() as u64;
        for &(p, m) in &arms {
            ws.rearmed(p, m);
        }
        Some((merge_ops(arms, Protect::WriteGuard), marks))
    }

    // ---- kernel writes (WP-M20e) -------------------------------------------------

    /// A kernel write is about to land in `runs` (the physical runs of the
    /// title range): every write-guarded page of them has its units pinned
    /// (no re-arm of a texture guard or a CPU watch closes them until
    /// [`kernel_done`](GuardTable::kernel_done)) and the armed ones opened;
    /// the watches over the opened units know them open. Returns the OS
    /// changes (to apply under the engine's `protect` lock, before the
    /// syscall) and the pins to hand back. A page not tracked, or not
    /// write-guarded, is nobody's here (a card-owned one was fetched first by
    /// the caller).
    pub(crate) fn kernel_open(&self, runs: &[PhysRange]) -> (Vec<GuardOp>, Vec<(PhysPage, u16)>) {
        let mut inner = self.lock();
        let Inner {
            pages,
            watch: ws,
            c,
            ..
        } = &mut *inner;
        let (mut ops, mut pins) = (Vec::new(), Vec::new());
        for r in runs {
            let Some(g) = pages.get_mut(&r.page) else {
                continue;
            };
            // W41-2: the card's units stay no-access (`kernel_will_write`
            // fetched the ones the write covers; a claim since then keeps
            // them, as it keeps a whole claimed page).
            let mask = unit_mask(r.offset, r.len) & !g.part;
            if mask == 0 || g.protect != Protect::WriteGuard {
                continue;
            }
            // A new upload into a final unit: its generation ends (it
            // becomes final again when this write ends and is pushed).
            super::end_final(c, g, mask, super::EndWhy::Kernel);
            ws.pins.add(r.page, mask);
            let open = mask & g.armed;
            g.armed &= !open;
            // Every unit of the write opens at every view, not only the armed
            // ones: under xmem's `VICTORY_VK_VP_SHADOW` a fault opens its unit
            // at the faulting view only, so a unit the table holds open (a
            // fault's, a hot one, a resting one) may still be read-only at
            // another view, where the kernel's write would fail (and the
            // title retry it forever). The shadow skips the views that are
            // open already.
            let units = if kernel_open_all_on() { mask } else { open };
            if units != 0 {
                ops.push(GuardOp {
                    page: r.page,
                    units,
                    to: Protect::Open,
                });
            }
            if open != 0 {
                ws.tc.kernel_units_opened += u64::from(open.count_ones());
                if let Some(links) = ws.links.get(&r.page) {
                    for l in links {
                        let Some(w) = ws.watches.get_mut(&l.watch) else {
                            continue;
                        };
                        let Some(s) = w.span(l.va) else {
                            continue;
                        };
                        let m = s.mask() & open;
                        for k in 0..s.n {
                            if m & (1 << (s.bit + k)) != 0 {
                                let u = &mut w.units[s.first + k as usize];
                                u.flags |= OPEN;
                                if w.tex.is_some() {
                                    // Held by the pin, not by a rest.
                                    u.hash = 0;
                                }
                            }
                        }
                        if m != 0 && w.tex.is_some() {
                            w.set_opened();
                        }
                    }
                }
            }
            pins.push((r.page, mask));
        }
        if !pins.is_empty() {
            ws.tc.kernel_writes += 1;
        }
        (ops, pins)
    }

    /// The kernel write over `pins` has ended and the bytes are there: the
    /// units are let go of (a re-arm may close them now), and the watches
    /// over them hear of the write as of a store: a CPU watch's unit is dirty
    /// (the next take reports it), a texture guard's unit is open for its
    /// next re-arm (the marks are the engine's: `Engine::kernel_wrote`).
    pub(crate) fn kernel_done(&self, pins: &[(PhysPage, u16)]) {
        let mut inner = self.lock();
        let ws = &mut inner.watch;
        for &(page, mask) in pins {
            ws.pins.sub(page, mask);
            let Some(links) = ws.links.get(&page) else {
                continue;
            };
            for l in links {
                let Some(w) = ws.watches.get_mut(&l.watch) else {
                    continue;
                };
                let Some(s) = w.span(l.va) else {
                    continue;
                };
                let m = s.mask() & mask;
                for k in 0..s.n {
                    if m & (1 << (s.bit + k)) == 0 {
                        continue;
                    }
                    let i = s.first + k as usize;
                    w.units[i].flags |= OPEN;
                    if w.tex.is_none() {
                        w.mark_dirty(i);
                    } else {
                        w.units[i].hash = 0;
                        w.set_opened();
                    }
                }
            }
        }
    }

    /// A new watch of `range`: resolves its pages through `pages`, guards
    /// them. Returns the watch id (never 0) and the OS changes, to apply under
    /// the engine's protect lock.
    pub(crate) fn watch_add(&self, range: Range, pages: &PageTable) -> (u32, Vec<GuardOp>) {
        let mut inner = self.lock();
        inner.add_watch(range, None, pages)
    }

    /// Drops watch `id`: its pages are opened (a page the card has stays
    /// guarded as the card path has it). The OS changes are returned.
    pub(crate) fn watch_remove(&self, id: u32) -> Vec<GuardOp> {
        let mut inner = self.lock();
        inner.remove_watch(id)
    }

    /// xmem mapped these pages (or unmapped, `None`) at the 64 KiB pages of
    /// `moves`: every watch over them follows, in turn. The new page is guarded
    /// and the old one let go; the units are dirty once (the bytes there are
    /// new). The OS changes are returned, in the moves' order. With
    /// [`RemapModes`] a texture guard's new page may be left open, its texture
    /// marked in `marks` (for the caller to queue under `protect`), and its old
    /// page kept armed (module doc). A view has hundreds of pages: some of them
    /// a hold of the table's lock.
    pub(crate) fn watch_remap_many(
        &self,
        moves: &[(u64, Option<PhysPage>)],
        marks: &mut Vec<(TextureId, Range)>,
    ) -> Vec<GuardOp> {
        let mut ops = Vec::new();
        for piece in moves.chunks(crate::page::MAP_PIECE) {
            let mut inner = self.lock();
            for &(va, new) in piece {
                inner.watch_remap(va, new, marks, &mut ops);
            }
        }
        ops
    }

    /// Section `s` was freed: its pages are gone from the watches and from
    /// the table. No OS changes (nothing is left to protect).
    pub(crate) fn watch_drop_section(&self, s: SectionId) {
        let mut inner = self.lock();
        let Inner {
            pages,
            hot_pages,
            c,
            watch,
            ..
        } = &mut *inner;
        // Pages released lazily (`RemapModes::lazy`): nobody's, so no link
        // finds them below.
        if !watch.lazy.is_empty() {
            let lazy: Vec<PhysPage> = watch
                .lazy
                .iter()
                .filter(|p| p.section == s)
                .copied()
                .collect();
            for p in lazy {
                watch.lazy.remove(&p);
                if pages.get(&p).is_some_and(|g| g.watched == 0 && !g.card)
                    && let Some(mut g) = pages.remove(&p)
                {
                    clear_hot(c, &mut g);
                    hot_pages.remove(&p);
                    if g.protect != Protect::Open {
                        c.guarded_pages -= 1;
                    }
                }
            }
        }
        if watch.links.is_empty() {
            return;
        }
        let gone: Vec<PhysPage> = watch
            .links
            .keys()
            .filter(|p| p.section == s)
            .copied()
            .collect();
        for p in gone {
            watch.unlink_page(p);
            if let Some(mut g) = pages.remove(&p) {
                clear_hot(c, &mut g);
                hot_pages.remove(&p);
                if g.protect != Protect::Open {
                    c.guarded_pages -= 1;
                }
            }
        }
    }

    /// The pages lost their card backing but are still mapped (reclaim, a
    /// parked page given back): as [`GuardTable::forget`] for a page no
    /// watch covers; a watched page goes back to being guarded for its
    /// watches alone.
    pub fn unback(&self, pages: &[PhysPage]) -> Vec<GuardOp> {
        let mut ops = Vec::new();
        let mut plain = Vec::new();
        {
            let mut inner = self.lock();
            let Inner {
                pages: table,
                hot_pages,
                c,
                watch,
                ..
            } = &mut *inner;
            for &page in pages {
                match table.get_mut(&page) {
                    Some(g) if g.watched != 0 => {
                        clear_hot(c, g);
                        super::end_final(c, g, ALL, super::EndWhy::Unback);
                        hot_pages.remove(&page);
                        g.hashed = 0;
                        g.card = false;
                        // Guarded for its watches alone again: own stores
                        // may go through its alias after a look.
                        watch.own_invalidate_page(page);
                        let keep = g.watched;
                        if g.protect == Protect::NoAccess {
                            set_protect(c, g, Protect::WriteGuard);
                            g.armed = keep;
                            watch.rearmed(page, ALL);
                            ops.push(GuardOp {
                                page,
                                units: keep,
                                to: Protect::WriteGuard,
                            });
                        } else {
                            g.armed &= keep;
                        }
                        if keep != ALL {
                            ops.push(GuardOp {
                                page,
                                units: !keep,
                                to: Protect::Open,
                            });
                        }
                    }
                    _ => plain.push(page),
                }
            }
        }
        ops.extend(self.forget(&plain));
        ops
    }

    // ---- a take, in phases (Engine::take_cpu_writes) ---------------------------

    /// Lock-free check: whether CPU watch `id` may have dirty or hot units.
    #[inline]
    pub(crate) fn cpu_watch_maybe_active(&self, id: u32) -> bool {
        self.cpu_work.maybe_active(id)
    }

    /// Notes a take of CPU watch `id` skipped lock-free because no unit was
    /// dirty or hot.
    #[inline]
    pub(crate) fn note_cpu_watch_fast_empty(&self, id: u32) {
        self.cpu_work.note_fast_empty(id);
    }

    /// Phase 1: the hot units of watch `id` and where their bytes are, for
    /// the engine to hash with no lock held. `None`: no such watch.
    pub(crate) fn watch_hot(&self, id: u32) -> Option<Hot> {
        let mut inner = self.lock();
        let w = inner.watch.watches.get_mut(&id)?;
        let Watch { units, hot, .. } = &mut *w;
        hot.retain(|&i| units[i as usize].flags & HOT != 0);
        hot.sort_unstable();
        hot.dedup();
        let v = w
            .hot
            .iter()
            .filter_map(|&i| {
                let (p, off, _) = w.locate(i as usize)?;
                Some((i, p, off))
            })
            .collect();
        Some(Hot {
            epoch: w.epoch,
            units: v,
        })
    }

    /// Phase 2a: starts the take: drains the dirty set and lists the units
    /// to decide. `hashes` are phase 1's (dropped if a page changed since
    /// `epoch`); `hashed` counts them.
    pub(crate) fn watch_take_begin(
        &self,
        id: u32,
        epoch: u32,
        hashes: Vec<(u32, Option<u64>)>,
        hashed: u64,
    ) -> Option<Take> {
        let mut inner = self.lock();
        let ws = &mut inner.watch;
        let skipped = ws.cpu_work.take_skipped(id);
        let w = ws.watches.get_mut(&id)?;
        w.takes = w.takes.wrapping_add(skipped).wrapping_add(1);
        ws.c.takes += 1;
        let mut items: Vec<u32> = std::mem::take(&mut w.dirty);
        let units = &w.units;
        items.extend(
            w.hot
                .iter()
                .copied()
                .filter(|&i| units[i as usize].flags & HOT != 0),
        );
        items.sort_unstable();
        items.dedup();
        if items.is_empty() {
            w.clear_cpu_active();
        }
        let fresh = w.epoch == epoch;
        Some(Take {
            id,
            epoch: w.epoch,
            hashes: if fresh { hashes } else { Vec::new() },
            items,
            next: 0,
            report: Vec::new(),
            baseline: Vec::new(),
            verify: Vec::new(),
            hashed: if fresh { hashed } else { 0 },
        })
    }

    /// Phase 2b: one chunk, under the engine's protect lock (the caller
    /// applies the returned OS changes before letting go of it). The bool:
    /// more chunks follow. `None`: the watch is gone.
    pub(crate) fn watch_take_chunk(&self, t: &mut Take) -> Option<(Vec<GuardOp>, bool)> {
        self.lock().watch_chunk(t)
    }

    /// vk-sync-page-fast: the pages of the next chunk's units (sorted,
    /// distinct), for the caller to take only their protect shards. `None`:
    /// the watch is gone.
    pub(crate) fn watch_take_chunk_pages(&self, t: &Take) -> Option<Vec<PhysPage>> {
        let inner = self.lock();
        let w = inner.watch.watches.get(&t.id)?;
        let end = (t.next + CHUNK).min(t.items.len());
        let mut v: Vec<PhysPage> = t.items[t.next..end]
            .iter()
            .filter_map(|&i| w.locate(i as usize).map(|l| l.0))
            .collect();
        v.sort_unstable();
        v.dedup();
        Some(v)
    }

    /// [`Self::watch_take_chunk`] for a caller that holds the protect
    /// shards of some pages only (`held`): `Some(None)` (nothing decided,
    /// nothing changed) if a unit of the chunk is on a page outside them now
    /// (it moved since [`Self::watch_take_chunk_pages`]); the caller then
    /// takes them all. `None`: the watch is gone.
    pub(crate) fn watch_take_chunk_held(
        &self,
        t: &mut Take,
        held: &dyn Fn(PhysPage) -> bool,
    ) -> Option<Option<(Vec<GuardOp>, bool)>> {
        let mut inner = self.lock();
        {
            let w = inner.watch.watches.get(&t.id)?;
            let end = (t.next + CHUNK).min(t.items.len());
            if t.items[t.next..end]
                .iter()
                .any(|&i| w.locate(i as usize).is_some_and(|l| !held(l.0)))
            {
                return Some(None);
            }
        }
        inner.watch_chunk(t).map(Some)
    }

    /// Phase 3a: the units to hash after the re-arms (new hot units, units
    /// re-guarded). `None`: the watch is gone.
    pub(crate) fn watch_resolve(&self, t: &mut Take) -> Option<Vec<(u32, PhysPage, u32)>> {
        let inner = self.lock();
        let w = inner.watch.watches.get(&t.id)?;
        t.epoch = w.epoch;
        let mut ids: Vec<u32> = t.baseline.iter().chain(&t.verify).copied().collect();
        ids.sort_unstable();
        ids.dedup();
        Some(
            ids.iter()
                .filter_map(|&i| {
                    let (p, off, _) = w.locate(i as usize)?;
                    Some((i, p, off))
                })
                .collect(),
        )
    }

    /// Phase 3b: applies the late hashes (`late`, by unit; a unit with no
    /// hash counts as changed) and appends the report to `out`.
    pub(crate) fn watch_take_finish(
        &self,
        mut t: Take,
        late: &[(u32, Option<u64>)],
        out: &mut Vec<Range>,
    ) {
        let mut inner = self.lock();
        let ws = &mut inner.watch;
        let Some(w) = ws.watches.get_mut(&t.id) else {
            return;
        };
        let hashed = t.hashed + late.iter().filter(|h| h.1.is_some()).count() as u64;
        ws.c.hashed_bytes += hashed * U64;
        let hash_of = |i: u32| {
            late.binary_search_by_key(&i, |h| h.0)
                .ok()
                .and_then(|x| late[x].1)
        };
        let fresh = w.epoch == t.epoch;
        for &i in &t.baseline {
            let u = &mut w.units[i as usize];
            if fresh && u.flags & HOT != 0 {
                match hash_of(i) {
                    Some(h) => {
                        u.hash = h;
                        u.flags |= HASHED;
                    }
                    None => u.flags &= !HASHED,
                }
            }
        }
        for &i in &t.verify {
            let u = &w.units[i as usize];
            let changed = !fresh
                || match hash_of(i) {
                    Some(h) => u.flags & HASHED == 0 || h != u.hash,
                    None => true,
                };
            if changed {
                t.report.push(i);
            }
        }
        t.report.sort_unstable();
        t.report.dedup();
        ws.c.reported_units += t.report.len() as u64;
        let mut cur: Option<Range> = None;
        for &i in &t.report {
            let va = w.start + u64::from(i) * U64;
            let r = Range {
                start: va.max(w.range.start),
                end: (va + U64).min(w.range.end),
            };
            if r.is_empty() {
                continue;
            }
            match &mut cur {
                Some(c) if c.end == r.start => c.end = r.end,
                _ => out.extend(cur.replace(r)),
            }
        }
        out.extend(cur);
        if w.dirty.is_empty() && !w.hot.iter().any(|&i| w.units[i as usize].flags & HOT != 0) {
            w.clear_cpu_active();
        }
    }
}

#[cfg(test)]
mod pins_tests {
    use super::*;

    /// The pins by page say what a count for each unit says, writes of many
    /// kinds over one another.
    #[test]
    fn pins_by_page_are_the_counts_by_unit() {
        let mut model = std::collections::BTreeMap::<(PhysPage, u8), u32>::new();
        let (mut pins, mut under_way) = (Pins::default(), Vec::new());
        let mut r = 0x9e37_79b9_7f4a_7c15u64;
        let steps = if cfg!(debug_assertions) { 600 } else { 4000 };
        for _ in 0..steps {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            if r % 5 < 3 && under_way.len() < 40 {
                let page = PhysPage {
                    section: SectionId(1 + (r >> 8) as u32 % 2),
                    page: (r >> 16) as u32 % 6,
                };
                let units = (r >> 32) as u16;
                under_way.push((page, units));
                pins.add(page, units);
                for u in (0..16u8).filter(|u| units >> u & 1 != 0) {
                    *model.entry((page, u)).or_insert(0) += 1;
                }
            } else if !under_way.is_empty() {
                let (page, units) = under_way.swap_remove(r as usize % under_way.len());
                pins.sub(page, units);
                for u in (0..16u8).filter(|u| units >> u & 1 != 0) {
                    let n = model.get_mut(&(page, u)).unwrap();
                    *n -= 1;
                    if *n == 0 {
                        model.remove(&(page, u));
                    }
                }
            }
            for s in 1..3 {
                for p in 0..6 {
                    let page = PhysPage {
                        section: SectionId(s),
                        page: p,
                    };
                    let want = (0..16u8)
                        .filter(|&u| model.contains_key(&(page, u)))
                        .fold(0u16, |m, u| m | 1 << u);
                    assert_eq!(pins.units(page), want);
                    assert!((0..16).all(|u| pins.has(page, 1 << u) == (want >> u & 1 != 0)));
                }
            }
            assert_eq!(pins.0.is_empty(), model.is_empty(), "a page let go is gone");
        }
    }
}
