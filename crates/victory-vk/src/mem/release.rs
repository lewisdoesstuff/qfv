//! The memory half of a release. Package: WP-M9 (owner vk-mem since the
//! 12-02 rebalance; vk-lead reviews). It runs when work is **released** to
//! Vulkan, not at the title's submit: held work has neither pushed nor
//! begun a submission. [`crate::submit::Submitter::submit`] does, per
//! release, in this order, under the submitter's lock:
//!
//! 1. [`MemRelease::before`] with the lists whose first segment is in this
//!    release: steps 1-5 of the `submit.rs` module doc
//!    - `engine.begin_submission(frame, named)`, `named` being every list's
//!      `Recorded::named`;
//!    - `plan.back` backed from the sparse pool, `engine.backed` for each
//!      page;
//!    - `engine.arm(&plan)` **before any byte is copied**;
//!    - `engine.take_binds()` into the sparse pool (queued, not yet sent);
//!    - the copy targets, from the **pool's** record of what is bound where
//!      (`SparsePool::target`), never the engine's alias list: an alias a
//!      title thread maps or remaps meanwhile is queued for the next release
//!      and changes nothing here (WP-M11, Neon top 4);
//!    - the fills (each newly backed page: its current bytes, or zero if
//!      its section is gone) and the pushes (`plan.push.runs`; a run of
//!      whole guard units is dropped when `engine.guards.changed` says
//!      every unit is unchanged) copied into the up staging ring. Title
//!      bytes are read **only** through `engine.with_page_bytes` (xmem's own
//!      section views), never at title addresses: a mixed or card-owned
//!      page is no-access there. The push runs are copied, inside that call
//!      and nothing else, into a buffer kept between releases (the up ring
//!      is write-combined: reading it back for the hash is ~100x slower than
//!      reading ordinary memory); only the runs that changed are then copied
//!      into the ring. An `Exhausted` ring never defers a copy (the card would
//!      read stale bytes): the rest goes into a one-off host-visible buffer,
//!      freed through `Retire` at the release epoch and counted;
//!    - if the pool has binds pending, `reserve` once and
//!      `SparsePool::flush` on that slot (the transfer queue is touched
//!      only here: the submitter's lock makes it externally synchronised).
//! 2. The submitter records [`MemRelease::record`] (the copies and one
//!    dependency making them visible to everything after) first in the
//!    release's prelude command buffer, then the creation prelude, the
//!    clamps and the lists' segments. Graphics and compute wait on
//!    [`Prepared::binds_at`] when it is set (fills and pushes go through
//!    pool addresses the binds just made).
//! 3. It submits, then [`MemRelease::after`] with two epochs. `claim_at` is
//!    the queue's reserved value for the **last** segment of those lists (it
//!    may still be held) and the other queues' last values handed to Vulkan;
//!    `commit_at` is the same with the value actually handed to Vulkan in this
//!    step. Step 7: `engine.end_submission_runs` with the lists' `gpu_writes`
//!    as `before` resolved them (`Engine::take_binds_resolving`, in the same
//!    hold of the page table's lock as the binds: a title `map` after that
//!    must not move the claim) at `claim_at`; at `commit_at`, `staging.commit` of this release's tickets
//!    (its own and [`Prepared::uploads`]), and `plan.free` backings and
//!    overflow buffers through `Retire` (the free closure calls
//!    `SparsePool::reclaim`). [`MemRelease::counters`] adds up every
//!    release's [`MemCounters`].

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use ash::vk;
use victory_mem::{Backing, GpuEpoch, PAGE, PhysPage, PhysRange, Range, TextureId};

use crate::device::{Buf, Device};
use crate::error::{Error, Result};
use crate::list::Recorded;
use crate::mem::sparse::hold::Names;
use crate::mem::sparse::{BindWhat, FullWhy, SparsePool, fill_lane};
use crate::mem::staging::{StagingRing, Ticket};
use crate::submit::Retire;

mod carve;
mod fill;
pub(crate) mod hot_early;
mod scan;
mod shrink;
mod slice;
pub(crate) mod stamps;

/// A switch that is on unless `0` / `off`.
fn unless_off(name: &str) -> bool {
    std::env::var(name).map_or(true, |v| {
        let v = v.trim();
        v != "0" && !v.eq_ignore_ascii_case("off")
    })
}

/// What a cold scan was asked and found: the scan's frame, the free list and
/// the card's figures then (for the log), how many pages were wanted, and the
/// pages.
struct ColdScan {
    frame: u32,
    pool_free: u64,
    budget: victory_mem::Budget,
    want: usize,
    /// The card was over the pool's ceiling (else over the early line only).
    over: bool,
    cold: Vec<PhysPage>,
    /// The scan's cold age, and the frames since the most recently named of
    /// its pages was.
    frames: u32,
    youngest: u32,
}

static COLD_SCAN: scan::Slot<ColdScan> = scan::Slot::new();

/// Pages the budget's reclaim has freed since the start.
static PAGES: AtomicU64 = AtomicU64::new(0);

/// Ring and overflow pieces start on this boundary.
const ALIGN: u64 = 16;

/// H35a: what the bind flush that is calling its `reserve` judged its batch:
/// `Some(true)` a remap (it waits for the card's readers of the pages it
/// moves), `Some(false)` fresh binds only (they wait for the transfer
/// timeline's previous value alone), `None` outside a bind flush's
/// `reserve` (taken as a remap: the caller drains everything, as before).
pub fn reserving_bind_remap() -> Option<bool> {
    RESERVING_BIND.with(std::cell::Cell::get)
}

std::thread_local! {
    static RESERVING_BIND: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Sets [`reserving_bind_remap`] for the scope (on this thread).
struct ReservingBind(Option<bool>);

impl ReservingBind {
    fn set(remap: bool) -> ReservingBind {
        ReservingBind(RESERVING_BIND.with(|c| c.replace(Some(remap))))
    }
}

impl Drop for ReservingBind {
    fn drop(&mut self) {
        RESERVING_BIND.with(|c| c.set(self.0));
    }
}

/// A transfer-queue timeline value for sparse binds. Submit hands one out
/// only when asked (`SparsePool::pending`), and makes the release's
/// graphics/compute work wait on it. (Agreed vk-mem ↔ vk-lead 12-02.)
#[derive(Clone, Copy, Debug)]
pub struct TransferSlot {
    pub queue: vk::Queue,
    /// The transfer timeline.
    pub semaphore: vk::Semaphore,
    /// The value the binds signal (reserved by submit: always signalled).
    pub value: u64,
    /// The previous value handed to the transfer queue (0: none yet, which a
    /// timeline has already reached). The bind waits for it whether or not it
    /// is a remap, so everything on the transfer queue runs in order.
    pub prev: u64,
    /// Graphics and compute: each timeline's semaphore and the last value
    /// already handed to Vulkan when `reserve` was called (never a held or
    /// reserved-only one). A batch holding a remap waits on both (H30: on
    /// what [`SparsePool::remap_waits`] narrows them to).
    pub readers: [(vk::Semaphore, u64); 2],
    /// H30: graphics and compute values the card is known to have reached
    /// (0: unknown). A narrowed remap wait at or below one is dropped.
    pub done: [u64; 2],
    /// The transfer timeline, when the binds have a queue and a timeline of
    /// their own (`device::queues::bind_lane_on`): a remap waits there for
    /// the copy-backs of its pages. `None`: the binds are on the transfer
    /// timeline and `prev` covers them.
    pub items: Option<vk::Semaphore>,
}

/// One release's memory numbers, for the frame log.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemCounters {
    /// Pages backed (`plan.back`) and bytes filled into them.
    pub backed_pages: u64,
    pub filled_bytes: u64,
    /// Bytes pushed, and bytes of whole guard units dropped as unchanged.
    pub pushed_bytes: u64,
    pub unchanged_bytes: u64,
    /// Inexact runs refused on card-owned pages (`plan.push.refused`).
    pub refused_runs: u64,
    /// Writes with no home, and named pages with nothing mapped.
    pub homeless_writes: u64,
    pub unmapped_named: u64,
    /// Pages whose section was gone when their bytes were read (filled with
    /// zero, or their push skipped).
    pub gone_pages: u64,
    /// Bytes copied through a one-off buffer because the ring was full.
    pub overflow_bytes: u64,
    /// Sparse binds sent.
    pub binds: u64,
}

/// Logs the final-class violations the verifier found
/// (`VICTORY_VK_FINAL_CHECK=1`): each one (the first 64 of the run in full,
/// then one line per 10 s with the totals).
fn report_final_violations(engine: &victory_mem::Engine) {
    static SHOWN: AtomicU64 = AtomicU64::new(0);
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let (found, compared, total) = engine.take_final_violations();
    for v in &found {
        if SHOWN.fetch_add(1, Ordering::Relaxed) < 64 {
            tracing::warn!(
                va = format_args!("{:#x}", v.va.unwrap_or(0)),
                len = v.len,
                section = v.page.section.0,
                page = v.page.page,
                unit = v.unit,
                source = v.origin.map_or("unknown", |o| o.source.name()),
                write_va = format_args!("{:#x}", v.origin.map_or(0, |o| o.va)),
                write_len = v.origin.map_or(0, |o| o.len),
                rounds_final = v.age,
                page_faulted = format_args!("{:#06x}", v.page_faults),
                page_final = format_args!("{:#06x}", v.page_final),
                page_armed = format_args!("{:#06x}", v.page_armed),
                "final class VIOLATION: a final unit changed after its upload; back on the guarded path (VICTORY_VK_FINAL_CHECK)"
            );
        }
    }
    let now = START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
        + 1;
    let last = LAST_MS.load(Ordering::Relaxed);
    if now.saturating_sub(last) >= 10_000
        && LAST_MS
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        let g = engine.guards.counters();
        tracing::info!(
            final_units = g.final_units,
            final_made = g.final_made,
            final_ended = g.final_ended,
            final_faults = g.final_faults,
            final_known_ended = g.final_known_ended,
            final_skipped_faulted = g.final_skipped_faulted,
            final_view_ended = g.final_view_ended,
            final_skipped_pinned = g.final_skipped_pinned,
            by_source = %engine.final_sources(),
            hooked_faults = g.final_hooked_faults,
            finals = %engine.finals.report(),
            units_compared = compared,
            violations = total,
            "final class check (10 s; violations must stay 0)"
        );
    }
}

/// `VICTORY_VK_TEX_SPARSE_BYPASS=1` (default off; roadmap B3,
/// `victory_mem` `engine/tex_bypass.rs`): a backed class B page with pushes
/// that lies wholly under live textures and their source guards, that no
/// heap descriptor pins and no list has named for
/// [`tex_sparse_bypass_frames`] frames, and that the card does not own,
/// loses its backing instead of being hashed, pushed and re-armed. A list or descriptor that names it again backs and fills it
/// before it runs.
fn tex_sparse_bypass_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_VK_TEX_SPARSE_BYPASS").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::info!(
                frames = tex_sparse_bypass_frames(),
                "vk memory path: texture-only class B pages leave the sparse pool (VICTORY_VK_TEX_SPARSE_BYPASS)"
            );
        }
        on
    })
}

/// `VICTORY_VK_TEX_SPARSE_BYPASS_FRAMES=<n>` (default 20): frames since a
/// page was last named before the bypass may take it out of the pool. The
/// page table never uses less than its name-done stride (16 by default: a
/// page named by the current submission can be stamped that long ago).
fn tex_sparse_bypass_frames() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_VK_TEX_SPARSE_BYPASS_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(20)
    })
}

/// The bypass's counters, once per 10 s.
fn report_tex_sparse_bypass(engine: &victory_mem::Engine) {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    let now = START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
        + 1;
    let last = LAST_MS.load(Ordering::Relaxed);
    if now.saturating_sub(last) < 10_000
        || LAST_MS
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    let c = engine.tex_bypass_counters();
    tracing::info!(
        candidates = c.candidates,
        skipped_pages = c.skipped_pages,
        skipped_mb = c.skipped_bytes >> 20,
        promoted_pages = c.promoted_pages,
        kept_named = c.kept_named,
        kept_not_tex = c.kept_not_tex,
        kept_card = c.kept_card,
        kept_unwatched = c.kept_unwatched,
        "tex_sparse_bypass: totals since start (VICTORY_VK_TEX_SPARSE_BYPASS)"
    );
}

/// H18a: one batch of buffer copies for the copy lane (`Prepared::
/// ring_copies`): `regions` from `src` to `dst`. Both buffers are shared
/// with the copy lane's family (`Device::share_copy_lane`) and live as long
/// as any submission may use them.
#[derive(Clone, Debug)]
pub struct RingCopies {
    pub src: vk::Buffer,
    pub dst: vk::Buffer,
    pub regions: Vec<vk::BufferCopy>,
}

/// What `before` prepared for `record` and `after`.
pub struct Prepared {
    /// The transfer timeline value the release's sparse binds signal
    /// (`None`: no binds this release).
    pub binds_at: Option<u64>,
    /// The value of the bind that this release sent, whether or not its
    /// batch waits for it (held binds sent alone: `mem::sparse::hold`).
    pub binds_sent: Option<(u64, BindWhat)>,
    /// The last bind value that this release took: `binds_sent`'s, or that of
    /// the held binds sent behind it.
    pub binds_last: Option<u64>,
    /// H29: `before` left this release's remap binds queued in the pool;
    /// [`MemRelease::flush_deferred`] sends them and sets `binds_at`.
    bind_deferred: bool,
    /// Textures whose title bytes a write touched (the plan's): the glue
    /// re-uploads them (`tex::dirty_subresources`, `tex::record_upload`).
    pub dirty_textures: Vec<(TextureId, Range)>,
    pub counters: MemCounters,
    /// Ring tickets of the texture re-uploads the glue's `ReleaseHook`
    /// records into this release (`tex::record_upload`); `after` commits
    /// them at the release epoch with the rest.
    pub uploads: Vec<crate::mem::staging::Ticket>,
    /// Set by `ReleaseHook` when it records non-upload GPU writes (e.g.
    /// `VICTORY_VK_RING_VRAM=1` dirty-page DMA copies) into the prelude CB.
    pub wrote: bool,
    /// Set by `Submitter::release` when an earlier batch on the **exact same
    /// queue** in the **exact same `pump_batches()` call** already flushed the
    /// `0x8404` VRAM ring shadow (submission-ordered on the same queue, so no
    /// second `GetWriteWatch` is needed for this batch).
    pub skip_ring_sync: bool,
    /// Queue index (`0` = graphics, `1` = compute, `2` = transfer) for
    /// diagnostic counters inside `ReleaseHook`.
    pub queue_idx: u8,
    /// H18a (`VICTORY_VK_RING_TRANSFER`): set by `Submitter::release` before
    /// the hook when the copy lane is a queue of its own. The hook may then
    /// put the VRAM ring's DMA in [`Prepared::ring_copies`] instead of
    /// recording it (with its two full barriers) into the prelude.
    pub ring_transfer: bool,
    /// H18a: buffer copies the submitter runs on the copy lane, ahead of
    /// this release's batch, which waits for them on the transfer timeline
    /// (and so does every other queue's next batch).
    pub ring_copies: Option<RingCopies>,
    /// The fills of many newly backed pages (`sparse::fill_lane`), not in
    /// `copies`: the submitter sends them on the ring's lane, and the batch
    /// waits for them as for a ring DMA.
    pub(crate) fill_dma: Vec<RingCopies>,
    /// A handle copy of the device, for the retire closures `after` makes.
    device: ash::Device,
    /// The sparse pool's buffer (the copies' destination).
    pool: vk::Buffer,
    /// Live pages that change their backing (`shrink::compact`): pool to
    /// pool, ahead of `copies` and `zeros`; and the backings they leave.
    moves: Vec<vk::BufferCopy>,
    moved_from: Vec<Backing>,
    /// The copies `record` makes, in order (grouped by source buffer there).
    copies: Vec<CopyOp>,
    /// Pool offsets of the 64 KiB pages `record` fills with zero.
    zeros: Vec<u64>,
    /// This release's up-ring tickets (committed by `after`).
    tickets: Vec<Ticket>,
    /// One-off host-visible buffers holding what the ring could not take.
    overflow: Vec<Buf>,
    /// The plan's freed backings (`Retire` → `SparsePool::reclaim`).
    free: Vec<Backing>,
    /// The lists' `gpu_writes` as physical runs, resolved in the same hold of
    /// the page table's lock as this release's binds (`Engine::
    /// take_binds_resolving`): what the card writes through. `after` claims
    /// these, not a later resolution of the addresses (WP-M13).
    claims: Vec<PhysRange>,
    /// Wave 14A (`VICTORY_VK_MEM_CLAIMS_OPT`): `claims`' distinct pages
    /// (`victory_mem::engine::claim_pages`), made once by `before` for the
    /// card base and handed to the claim in `after`; `None` with the switch
    /// off when `before` ran.
    claim_pages: Option<Vec<PhysPage>>,
    /// `VICTORY_VK_CLAIM_AUDIT=1`: see [`ClaimAudit`].
    audit: Option<ClaimAudit>,
    /// The card's bytes of the CPU-owned pages the lists claim
    /// (`cardbase`): the copy-back's hashes come from them.
    base: Option<std::sync::Arc<super::cardbase::CardBase>>,
}

/// Claim audit (main 12-03, run 1205: copy-backs put zeros, -1 and float
/// data over the title's pointers on pages the card claims). For a few
/// CPU-owned pages this release's lists will claim: the title's bytes as
/// `before` pushed them, and the card's bytes of the same page read after
/// the pushes and before the lists. They should match; a page that differs
/// means the card's copy of a CPU-owned page is stale, so a later copy-back
/// carries old card bytes over the title's.
struct ClaimAudit {
    buf: crate::device::Buf,
    /// (page, its pool offset) per `PAGE` slot of `buf` and `cpu`.
    pages: Vec<(PhysPage, u64)>,
    cpu: Vec<u8>,
}

/// Pages audited per release, and whether the audit is on.
fn claim_audit_pages() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        // The value is the pages per release (`1` means 8).
        match std::env::var("VICTORY_VK_CLAIM_AUDIT")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
        {
            Some(1) => 8,
            Some(n) => n,
            None => 0,
        }
    })
}

/// The audit's all-time counts: pages compared, pages that differed, 64 B
/// blocks that differed.
pub static CLAIM_AUDIT: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

fn claim_audit_compare(a: &ClaimAudit) {
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    static RAN: AtomicU64 = AtomicU64::new(0);
    if RAN.fetch_add(1, Ordering::Relaxed) < 40 {
        tracing::info!("vk: claim audit ran pages={}", a.pages.len());
    }
    for (i, &(page, _)) in a.pages.iter().enumerate() {
        let at = i * PAGE as usize;
        // SAFETY: `buf` is host-visible, coherent and mapped for `pages.len()
        // * PAGE` bytes; the epoch passed, so the card finished writing it.
        let card = unsafe { std::slice::from_raw_parts(a.buf.mapped.add(at), PAGE as usize) };
        let cpu = &a.cpu[at..at + PAGE as usize];
        CLAIM_AUDIT[0].fetch_add(1, Ordering::Relaxed);
        let diff: Vec<usize> = (0..PAGE as usize / 64)
            .filter(|b| card[b * 64..b * 64 + 64] != cpu[b * 64..b * 64 + 64])
            .collect();
        if diff.is_empty() {
            continue;
        }
        CLAIM_AUDIT[1].fetch_add(1, Ordering::Relaxed);
        CLAIM_AUDIT[2].fetch_add(diff.len() as u64, Ordering::Relaxed);
        if LOGGED.fetch_add(1, Ordering::Relaxed) < 48 {
            let b = diff[0] * 64;
            let w = |s: &[u8], o: usize| u64::from_le_bytes(s[o..o + 8].try_into().unwrap());
            let o = (0..8)
                .map(|k| b + k * 8)
                .find(|&o| w(card, o) != w(cpu, o))
                .unwrap_or(b);
            tracing::warn!(
                "vk: claim audit: the card's copy differs page={page:?} blocks={} first={:#x} cpu={:#018x} card={:#018x} card_all_zero={}",
                diff.len(),
                o,
                w(cpu, o),
                w(card, o),
                card.iter().all(|&x| x == 0)
            );
        }
    }
}

/// One buffer-to-buffer copy into the pool.
#[derive(Clone, Copy, Debug)]
struct CopyOp {
    src: vk::Buffer,
    src_offset: u64,
    /// Offset in the pool buffer (title address − `POOL_BASE`).
    dst_offset: u64,
    len: u64,
}

/// T3.2 Phase 0: `[0x…:MB/f …]`, the class A buckets the released lists
/// named most a frame since the last line (`off` without `VICTORY_VK_NAMED_A=1`).
fn t32_named_a(engine: &victory_mem::Engine) -> String {
    if !crate::vram::named_a_on() {
        return "off".into();
    }
    let (buckets, frames) = engine.take_named_class_a();
    crate::vram::named_a_format(&buckets, frames)
}

/// The class C texture refresh (`VICTORY_VK_CLASS_C_TEX=copy`) and the
/// texture-guard refusals by class: `n/MB` marked, all time.
fn t32_class_c(engine: &victory_mem::Engine) -> String {
    let c = engine.class_c_counters();
    format!(
        "{}/{}MB tex={} capped={} card_subs={} cpu_mb={} refused_a={} refused_c={} refused_none={}",
        c.marks,
        c.bytes >> 20,
        c.registered,
        c.capped,
        crate::vram::CLASS_C_CARD_SUBS.load(Ordering::Relaxed),
        crate::vram::CLASS_C_CPU_BYTES.load(Ordering::Relaxed) >> 20,
        c.refused[0],
        c.refused[1],
        c.refused[2],
    )
}

/// The budget's watermarks (`VICTORY_VK_RES_HIGH`, `VICTORY_VK_RES_LOW`).
fn watermarks() -> victory_mem::Watermarks {
    static MARKS: std::sync::OnceLock<victory_mem::Watermarks> = std::sync::OnceLock::new();
    *MARKS.get_or_init(|| {
        let get = |k: &str| std::env::var(k).ok();
        victory_mem::Watermarks::from_percent(
            get("VICTORY_VK_RES_HIGH").as_deref(),
            get("VICTORY_VK_RES_LOW").as_deref(),
        )
    })
}

/// `VICTORY_VK_SPARSE_IDLE_PCT` (percent of the budget, default 80; `0` / `off`:
/// none; else `VICTORY_VK_RECLAIM_EARLY`, its name before) and `VICTORY_VK_RECLAIM_EARLY_FRAMES` (default 600): from this line on,
/// under the high mark, a pool that has no free backing left takes back pages
/// idle for that many frames before it grows.
///
/// **Why.** Nothing left the pool under the high mark (90 %), so it kept every
/// page ever named until the card was that full: whatever the images and the
/// buffers gave up, it took. In run 2868 those held 0.9 GB less than in run 2857
/// and the pool 1.0 GB more, 3.2 GB of it before the first reclaim; the peak was
/// the same.
///
/// **Why not 89.** That was tried, since 31 % of the pages rebound in run 2885
/// (at 80) were ones that the reclaim had taken. In run 2888 the pool then grew
/// from 3.3 to 5.1 GB before the reclaim began, the card peaked at 14.9 GB for
/// 13.8 and spilled twice, and the reclaim took 27 % more pages all the same.
fn early_line() -> Option<(f64, u32)> {
    static LINE: std::sync::OnceLock<Option<(f64, u32)>> = std::sync::OnceLock::new();
    *LINE.get_or_init(|| {
        let get = |k: &str| std::env::var(k).ok();
        parse_early(
            get("VICTORY_VK_SPARSE_IDLE_PCT")
                .or_else(|| get("VICTORY_VK_RECLAIM_EARLY"))
                .as_deref(),
            get("VICTORY_VK_RECLAIM_EARLY_FRAMES").as_deref(),
        )
    })
}

fn parse_early(line: Option<&str>, frames: Option<&str>) -> Option<(f64, u32)> {
    let percent = match line.map(str::trim) {
        Some("off") => 0.0,
        v => v.and_then(|v| v.parse::<f64>().ok()).unwrap_or(80.0),
    };
    let frames = frames.and_then(|v| v.trim().parse().ok()).unwrap_or(600);
    (percent > 0.0 && percent < 100.0).then_some((percent / 100.0, frames))
}

/// Tight-VRAM sparse reclaim hysteresis parameters, computed from the pool's
/// reserve, free-list size, and pressure state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReclaimPlan {
    /// Free-list threshold below which reclaim triggers.
    trigger: u64,
    /// Target free-list bytes to refill up to once triggered (always leaves a
    /// healthy headroom band above `trigger`).
    cap: u64,
    /// Cold-page age (frames) required for this reclaim pass.
    frames: u32,
    /// Max pages reclaimed per release chunk (`0`: one-shot reclaim).
    chunk: usize,
    /// Minimum bytes requested once pressure triggers (avoids tiny dribbles on
    /// `tight_vram()` cards).
    min_bytes: u64,
    /// Base interval (ms) between reclaim scans.
    interval_ms: u64,
}

/// Computes the reclaim trigger, refill target, chunk size, minimum step, and
/// base interval. On `tight_vram()` (<= 13 GiB GPUs), adds a 256 MiB headroom
/// step and calmer scan intervals while keeping chunk size bounded so budget
/// reclaims do not thrash every 250 ms or spike `mem_before`.
fn reclaim_plan(
    reserve: u64,
    max_pages: usize,
    base_frames: u32,
    base_chunk: usize,
    pool_free: u64,
    tight_vram: bool,
    pressure_drain: bool,
) -> ReclaimPlan {
    let base_trigger = if reserve > 0 {
        reserve
    } else {
        (max_pages as u64 * PAGE) * 2
    };
    let trigger = if pressure_drain {
        base_trigger.max(512 << 20)
    } else {
        base_trigger
    };
    let cap = if pressure_drain {
        let headroom = if tight_vram { 256 << 20 } else { 128 << 20 };
        trigger.saturating_add(headroom)
    } else if reserve > 0 {
        if tight_vram {
            reserve.saturating_add(256 << 20)
        } else {
            2 * reserve
        }
    } else {
        u64::MAX
    };
    let frames = if pressure_drain && pool_free >= base_trigger {
        base_frames.max(120)
    } else {
        base_frames
    };
    let chunk = if base_chunk == 0 {
        0
    } else if pressure_drain && pool_free < base_trigger / 2 {
        base_chunk.max(256)
    } else {
        base_chunk
    };
    let min_bytes = if tight_vram { 128 << 20 } else { 0 };
    let interval_ms = if tight_vram {
        if pool_free >= base_trigger {
            1000
        } else if pool_free >= base_trigger / 4 {
            500
        } else {
            250
        }
    } else {
        250
    };
    ReclaimPlan {
        trigger,
        cap,
        frames,
        chunk,
        min_bytes,
        interval_ms,
    }
}

/// Cooldown (ms) after a finished cold-page scan. Under `tight_vram()`, rests
/// longer once the pool holds a healthy free list or just queued >= 128 MiB so
/// 8-12 GB cards do not re-scan every 250 ms.
fn reclaim_scan_rest_ms(
    found: usize,
    want: usize,
    over: bool,
    tight_vram: bool,
    pool_free: u64,
    base_trigger: u64,
) -> u64 {
    let base = scan::rest_ms(found, want, over);
    if !tight_vram {
        return base;
    }
    if pool_free >= base_trigger {
        if found < want / 4 { 2000 } else { 1000 }
    } else if pool_free >= base_trigger / 4 {
        let healthy_batch = ((128 << 20) / PAGE) as usize;
        if found >= healthy_batch || found < want / 4 {
            1000
        } else {
            base.max(500)
        }
    } else {
        base
    }
}

/// What a reclaim with the card at `fill` (of its budget) may do: the cold age
/// of its pages and the fill it goes down to. `None`: the pool may grow.
/// `frames` and `target` are those over `ceiling`.
fn reclaim_rule(
    fill: f64,
    ceiling: f64,
    early: Option<(f64, u32)>,
    frames: u32,
    target: f64,
) -> Option<(u32, f64)> {
    if fill > ceiling {
        return Some((frames, target));
    }
    early
        .filter(|&(line, _)| fill > line)
        .map(|(line, idle)| (frames.max(idle), (line - 0.01).max(0.0)))
}

/// The budget's reclaim of cold class B pages (main 12-03, run 1190: nothing
/// called `Engine::reclaim_sections`, so the pool kept every page the card
/// ever named: 0.2 to 6.9 GB in 420 frames, device use 18.9 GB of a 16 GB
/// budget, frames of 0.5-1.2 s and a lost surface).
///
/// At most every 250 ms: above the high watermark (`VICTORY_VK_RES_HIGH`,
/// default 92 % of the budget), pages not named for `VICTORY_VK_COLD_FRAMES`
/// frames (default 30) and owned by the CPU lose their backing, down to the
/// low watermark (default 85 %), at most `VICTORY_VK_RECLAIM_MB` (default
/// 512) a time. Card-owned cold pages are left (they need a copy-back first;
/// counted). `VICTORY_VK_RECLAIM=0` turns it off.
///
/// Freed backings go to the pool's free list, not back to the driver, so
/// device use does not fall: nothing is taken while the free list (`pool_free`
/// bytes) still holds a reclaim's worth, else every cold page would go.
///
/// vk-vram-fast-retire-and-reback (run 1957: `reback=15719/22341`, 70% of
/// the reclaimed pages named and backed again within 600 frames; ~97k sparse
/// binds and ~45k zero binds every 10 s for no memory saved). The old rule
/// reclaimed whenever the free list was under 2 x `VICTORY_VK_RECLAIM_MB`
/// (1 GB), and asked for up to 512 MB a time, so every 250 ms it took *every*
/// page idle for more than `VICTORY_VK_COLD_FRAMES` (~2.3 s at 13 fps):
/// the oldest-first order never mattered and the camera's next turn named
/// them all again. Now (`VICTORY_VK_RECLAIM_RESERVE_MB`, default 128; `=0`
/// the old rule) the reclaim runs only when the free list is under the
/// reserve and takes only what refills it to twice the reserve, oldest
/// first: the free list follows the pool's real demand (the backs), and the
/// pages idle longest go. And pages that came back soon after a reclaim
/// (`VICTORY_VK_RECLAIM_RECALL_FRAMES`, default 600; `=0` off) go after
/// every other cold page for that long ([`PageTable::note_recalled`]).
///
/// [`PageTable::note_recalled`]: victory_mem::page::PageTable::note_recalled
fn reclaim_cold(
    engine: &Arc<victory_mem::Engine>,
    dev: &Device,
    frame: u32,
    pool_free: u64,
) -> Vec<(PhysPage, Backing)> {
    use std::sync::OnceLock;
    use std::time::Instant;
    struct Cfg {
        on: bool,
        marks: victory_mem::Watermarks,
        frames: u32,
        max_pages: usize,
        /// Free-list bytes under which the reclaim runs (0: the old rule).
        reserve: u64,
        recall_frames: u32,
    }
    static CFG: OnceLock<Cfg> = OnceLock::new();
    static START: OnceLock<Instant> = OnceLock::new();
    static NEXT_MS: AtomicU64 = AtomicU64::new(0);
    static CARD_LEFT: AtomicU64 = AtomicU64::new(0);
    let cfg = CFG.get_or_init(|| {
        let get = |k: &str| std::env::var(k).ok();
        let num = |k: &str, d: u64| get(k).and_then(|v| v.trim().parse().ok()).unwrap_or(d);
        Cfg {
            on: get("VICTORY_VK_RECLAIM").is_none_or(|v| v != "0"),
            marks: watermarks(),
            frames: num("VICTORY_VK_COLD_FRAMES", 30) as u32,
            max_pages: ((num("VICTORY_VK_RECLAIM_MB", 512) << 20) / PAGE).max(1) as usize,
            reserve: num("VICTORY_VK_RECLAIM_RESERVE_MB", 128) << 20,
            recall_frames: num("VICTORY_VK_RECLAIM_RECALL_FRAMES", 600).min(1 << 30) as u32,
        }
    });
    static RECALL: std::sync::Once = std::sync::Once::new();
    RECALL.call_once(|| engine.pages.set_recall_frames(cfg.recall_frames));
    let now_ms = START.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1;
    // T3.2 Phase 0 and the class C texture refresh: the engine's switches,
    // set at the first release (both off by default).
    static T32: std::sync::Once = std::sync::Once::new();
    T32.call_once(|| {
        engine.set_named_meter(crate::vram::named_a_on());
        if crate::vram::class_c_tex_copy() {
            engine.set_class_c_refresh(crate::vram::class_c_tex_cap());
        }
    });
    // Every 10 s: our live card memory by allocator, beside the driver's use.
    static REPORT_MS: AtomicU64 = AtomicU64::new(0);
    let rep = REPORT_MS.load(Ordering::Relaxed);
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if (now_ms.saturating_sub(rep) >= 10_000 || crate::stats_due(&SEEN))
        && REPORT_MS
            .compare_exchange(rep, now_ms, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        // The report runs in a release: without the DXGI factory a full
        // budget makes.
        let b = if scan::on() {
            victory_mem::Budget {
                host_usage: super::usage(dev).host_usage,
                ..super::budget_fast(dev)
            }
        } else {
            super::budget(dev)
        };
        let g = engine.guards.counters();
        tracing::info!(
            frame,
            write_faults = g.write_faults,
            watched_write_faults = g.watched_write_faults,
            repeat_write_faults = g.repeat_write_faults,
            hot_units = g.hot_units,
            cb_blocks_copied = super::copyback::BLOCKS_COPIED.load(Ordering::Relaxed),
            cb_blocks_left = super::copyback::BLOCKS_LEFT.load(Ordering::Relaxed),
            cb_whole_pages = super::copyback::WHOLE_PAGES.load(Ordering::Relaxed),
            cb_kept_runs = super::copyback::KEPT_RUNS.load(Ordering::Relaxed),
            cb_verify_changed = super::copyback::VERIFY_WORDS[0].load(Ordering::Relaxed),
            cb_verify_ptr_lost = super::copyback::VERIFY_WORDS[1].load(Ordering::Relaxed),
            claim_audit_pages = CLAIM_AUDIT[0].load(Ordering::Relaxed),
            claim_audit_stale = CLAIM_AUDIT[1].load(Ordering::Relaxed),
            claim_audit_blocks = CLAIM_AUDIT[2].load(Ordering::Relaxed),
            misaligned_ssbo_ro = crate::desc::heap::MISALIGNED_SSBO[0].load(Ordering::Relaxed),
            misaligned_ssbo_rw = crate::desc::heap::MISALIGNED_SSBO[1].load(Ordering::Relaxed),
            same_value_drops = g.same_value_drops,
            guarded_pages = g.guarded_pages,
            final_units = g.final_units,
            final_made = g.final_made,
            final_ended = g.final_ended,
            final_faults = g.final_faults,
            usage_mb = b.device_usage >> 20,
            budget_mb = b.device_budget >> 20,
            pool_free_mb = pool_free >> 20,
            ours = %crate::vram::report(),
            arena = %super::image_arena::report(),
            buf_sites = %crate::vram::buf_sites_report(),
            host_heap_usage_mb = b.host_usage >> 20,
            sysmem = %crate::vram::sys_report(),
            named_sites = %crate::vram::named_sites_report(),
            hot_top = %engine.hot_report(),
            named_a = %t32_named_a(engine),
            rv_ring = %crate::list::rv_ring::report(frame),
            clamp_pool = %crate::list::clamp_pool::report(),
            grow_priority = %super::grow_reserve::report(),
            spill = %format_args!("[{}]", super::wddm::report()),
            class_c_tex = %t32_class_c(engine),
            sub_phases = %take_rel_sub_report(),
            h29 = %format_args!(
                "reclaim_chunk[{}] shrink[{}] bind_after_dma={}/{}",
                take_chunk_report(),
                shrink::take_report(),
                BIND_AFTER_DMA[0].swap(0, Ordering::Relaxed),
                BIND_AFTER_DMA[1].swap(0, Ordering::Relaxed),
            ),
            h30_sparse = %crate::mem::sparse::take_h30_report(),
            bind_land = %crate::list::card_gap::waits::take_land_report(),
            sparse_hold = %crate::mem::sparse::hold::take_hold_report(),
            w35 = %format_args!(
                "{} held_mb={} idle_ticks={} idle_busy={}",
                crate::desc::tic_hold::w35_report(),
                crate::desc::tic_hold::HELD_MB_NOW.load(Ordering::Relaxed),
                super::image_arena::IDLE_TICKS.load(Ordering::Relaxed),
                super::image_arena::IDLE_BUSY.load(Ordering::Relaxed),
            ),
            "vk card memory by allocator"
        );
        tracing::info!(
            "vk w28b rel (10 s): {} {} {} {}",
            victory_mem::w28b::report(),
            take_w28b_pool_report(),
            victory_mem::engine::take_hot_prejudge_report(),
            take_par_join_report()
        );
    }
    let trigger = if cfg.reserve > 0 {
        cfg.reserve
    } else {
        (cfg.max_pages as u64 * PAGE) * 2
    };
    if !cfg.on {
        return Vec::new();
    }
    // Wave D (`super::grow_reserve`): the thrash window, and the pool's
    // ceiling (the high mark, or under the texture grow line while textures
    // want room).
    let now_g = super::grow_reserve::now_ms();
    super::grow_reserve::tick(now_g);
    let ceiling = super::grow_reserve::sparse_ceiling(&cfg.marks, now_g);
    let lowered = ceiling < cfg.marks.high;
    super::grow_reserve::set_lowered(lowered);
    // On tight-VRAM / mid-VRAM cards under High/Over pressure (>= 95% budget),
    // don't stop reclaiming once `pool_free` reaches 128 MiB: scattered cold
    // pages pin partially-empty sparse blocks from returning to WDDM. Drain
    // genuinely cold pages (age >= 120 frames) with hysteresis headroom so we
    // free a healthy chunk instead of thrashing every 250 ms.
    let tight = super::tight_vram();
    static PRESSURE_DRAIN_ON: OnceLock<bool> = OnceLock::new();
    let pressure_drain = *PRESSURE_DRAIN_ON.get_or_init(|| {
        std::env::var("VICTORY_VK_RECLAIM_PRESSURE_DRAIN").map_or(true, |v| {
            v.trim() != "0" && !v.trim().eq_ignore_ascii_case("off")
        })
    }) && (tight || super::mid_vram())
        && super::vram_pressure() >= super::VramPressure::High;
    let plan = reclaim_plan(
        cfg.reserve,
        cfg.max_pages,
        cfg.frames,
        reclaim_chunk_pages(),
        pool_free,
        tight,
        pressure_drain,
    );
    let eff_trigger = plan.trigger;
    let eff_frames = plan.frames;
    let eff_chunk = plan.chunk;
    let stop_free = if pressure_drain || cfg.reserve > 0 {
        plan.cap
    } else {
        2 * eff_trigger
    };
    if eff_chunk > 0
        && let Some(freed) = reclaim_chunk(
            engine, frame, eff_frames, pool_free, trigger, stop_free, eff_chunk,
        )
    {
        let n = freed.len() as u64;
        PAGES.fetch_add(n, Ordering::Relaxed);
        return freed;
    }
    if pool_free >= eff_trigger {
        // Free backings enough: the reclaim has nothing to do, but the pool
        // may still be larger than the card has room for.
        let freed = shrink::step(engine, dev, frame, pool_free, &cfg.marks, cfg.frames);
        PAGES.fetch_add(freed.len() as u64, Ordering::Relaxed);
        return freed;
    }
    let background = scan::on();
    // A scan made in the background since: its pages go from here.
    match COLD_SCAN.take() {
        scan::Taken::Idle => {}
        scan::Taken::Running => return Vec::new(),
        scan::Taken::Done(s) => {
            let rest =
                reclaim_scan_rest_ms(s.cold.len(), s.want, s.over, tight, pool_free, trigger);
            if rest > 250 {
                NEXT_MS.store(now_ms + rest, Ordering::Relaxed);
            }
            let freed = keep_scan(
                engine, s, frame, eff_frames, pool_free, trigger, stop_free, eff_chunk,
            );
            // (None: nothing is cold, not again at once by `rest_ms`.)
            if let Some(f) = &freed {
                PAGES.fetch_add(f.len() as u64, Ordering::Relaxed);
            }
            return freed.unwrap_or_default();
        }
    }
    let next = NEXT_MS.load(Ordering::Relaxed);
    if now_ms < next {
        return Vec::new();
    }
    // Wave D: the interval doubles per backoff level (base .. 16x).
    let every = super::grow_reserve::interval_ms(plan.interval_ms);
    if NEXT_MS
        .compare_exchange(next, now_ms + every, Ordering::Relaxed, Ordering::Relaxed)
        .is_err()
    {
        return Vec::new();
    }
    // The cheap fill first (T1.8): the full budget (a DXGI factory per
    // call) only above the ceiling (the high mark, or Wave D's lower one),
    // or every 2 s to refresh the WDDM figure the cheap one uses.
    //
    // `VICTORY_VK_RECLAIM_ASYNC`: the WDDM figure is read again on the scan's
    // thread, and the cheap fill is all that is asked here (a full one the
    // first time, when there is no WDDM figure yet).
    static FULL_MS: AtomicU64 = AtomicU64::new(0);
    let full_ms = FULL_MS.load(Ordering::Relaxed);
    let stale = full_ms == 0 || now_ms.saturating_sub(full_ms) >= 2_000;
    let b = if background && full_ms != 0 {
        if stale && let Some(luid) = super::device_luid(dev) {
            FULL_MS.store(now_ms, Ordering::Relaxed);
            scan::refresh_budget(luid);
        }
        super::budget_fast(dev)
    } else {
        let line = early_line().map_or(ceiling, |(line, _)| line.min(ceiling));
        if !stale && super::device_fill_fast(dev) <= line {
            return Vec::new();
        }
        FULL_MS.store(now_ms, Ordering::Relaxed);
        super::budget(dev)
    };
    if b.device_budget == 0 {
        return Vec::new();
    }
    // Wave D: under the lowered ceiling, down to 1 % under it (the textures'
    // room is the grow line above it); else to the low mark as before.
    let target = if lowered {
        (ceiling - 0.01).max(0.0)
    } else {
        cfg.marks.low
    };
    let fill = b.device_fill();
    let rule = reclaim_rule(fill, ceiling, early_line(), eff_frames, target);
    let Some((eff_frames, target)) = rule else {
        return Vec::new();
    };
    crate::pace::add(crate::pace::P::MemReclaims, 1);
    if lowered && fill > ceiling {
        super::grow_reserve::STATS[3].fetch_add(1, Ordering::Relaxed);
    }
    let r = b.reclaim(target, u64::MAX, 0);
    let ask_bytes = if r.section_bytes > 0 {
        r.section_bytes.max(plan.min_bytes)
    } else {
        0
    };
    let mut want = (ask_bytes / PAGE).clamp(1, cfg.max_pages as u64) as usize;
    if cfg.reserve > 0 {
        let refill = (plan.cap.saturating_sub(pool_free) / PAGE).max(1) as usize;
        want = want.min(refill);
    }
    if eff_chunk > 0 {
        // H29: the scan once; its pages go a chunk a release from here.
        // 12-17: without the card-owned pages (the reclaim cannot free
        // them; `victory_mem::Engine::cold_for_reclaim`).
        let on = engine.clone();
        COLD_SCAN.start(background, move |walk| {
            let cold = on.cold_for_reclaim_walk(frame, eff_frames, want, walk);
            ColdScan {
                frame,
                pool_free,
                budget: b,
                want,
                over: fill > ceiling,
                cold,
                frames: eff_frames,
                youngest: on.pages.cold_youngest(),
            }
        });
        let scan::Taken::Done(s) = COLD_SCAN.take() else {
            return Vec::new();
        };
        let rest = reclaim_scan_rest_ms(s.cold.len(), s.want, s.over, tight, pool_free, trigger);
        if rest > 250 {
            NEXT_MS.store(now_ms + rest, Ordering::Relaxed);
        }
        let Some(freed) = keep_scan(
            engine, s, frame, eff_frames, pool_free, trigger, stop_free, eff_chunk,
        ) else {
            NEXT_MS.store(now_ms + rest.max(1000), Ordering::Relaxed);
            return Vec::new();
        };
        PAGES.fetch_add(freed.len() as u64, Ordering::Relaxed);
        return freed;
    }
    let (freed, card) = engine.reclaim_sections(frame, eff_frames, want);
    if freed.is_empty() {
        // Back off empty scans (250 -> 1000 ms) so hot streaming windows don't
        // re-scan the whole page table 4x/sec for 0 freed pages.
        NEXT_MS.store(now_ms + 1000, Ordering::Relaxed);
    }
    let total = PAGES.fetch_add(freed.len() as u64, Ordering::Relaxed) + freed.len() as u64;
    let card_total = CARD_LEFT.fetch_add(card.len() as u64, Ordering::Relaxed) + card.len() as u64;
    tracing::info!(
        frame,
        usage_mb = b.device_usage >> 20,
        budget_mb = b.device_budget >> 20,
        want,
        freed = freed.len(),
        card_owned_left = card.len(),
        total_freed_mb = (total * PAGE) >> 20,
        card_total,
        "vk memory path: budget reclaim of cold pages"
    );
    freed
}

/// A finished cold scan's pages, kept for the releases' chunks, and this
/// release's own chunk of them (`None`: the scan found nothing).
#[allow(clippy::too_many_arguments)]
fn keep_scan(
    engine: &victory_mem::Engine,
    s: ColdScan,
    frame: u32,
    frames: u32,
    pool_free: u64,
    urgent_trigger: u64,
    stop_free: u64,
    chunk: usize,
) -> Option<Vec<(PhysPage, Backing)>> {
    tracing::info!(
        frame,
        scan_frame = s.frame,
        usage_mb = s.budget.device_usage >> 20,
        budget_mb = s.budget.device_budget >> 20,
        pool_free_mb = s.pool_free >> 20,
        want = s.want,
        found = s.cold.len(),
        cold_frames = s.frames,
        youngest = s.youngest,
        chunk,
        total_freed_mb = (PAGES.load(Ordering::Relaxed) * PAGE) >> 20,
        "vk memory path: budget reclaim of cold pages (chunked scan)"
    );
    if s.cold.is_empty() {
        return None;
    }
    {
        let mut c = lock_chunk_cache();
        c.pages = s.cold.into();
        c.frame = s.frame;
        c.frames = s.frames;
    }
    Some(
        reclaim_chunk(
            engine,
            frame,
            frames,
            pool_free,
            urgent_trigger,
            stop_free,
            chunk,
        )
        .unwrap_or_default(),
    )
}

/// H29 (`VICTORY_VK_BIND_AFTER_DMA`, on by default; `=0` / `off` off): a
/// release whose sparse binds hold a remap, while the card still has work
/// in flight, sends them after its ring DMA instead of before it.
///
/// Why (run 2420's `[tx:ring_dma]` gaps, `waited` up to 12 ms; run 2418:
/// 423 of 447 bind flushes were remaps): every operation on the transfer
/// timeline waits for the one before it (L2), and a remap waits for every
/// graphics and compute value handed to Vulkan (its readers). Flushed
/// first, the remap held the ring DMA behind the card's whole backlog, and
/// the batch waits for both: DMA after drain. Flushed after the DMA, the DMA
/// runs while the card drains, and the batch waits for the bind only.
///
/// Why it is sound: only the order of two operations on the transfer
/// timeline changes, and the batch still waits for both (`binds_at` and
/// `ring_tx`). The ring DMA writes the VRAM ring, never the sparse pool, and
/// reads nothing a bind changes. The release's copies into the pool pick
/// their targets from the pool's binds as queued (`SparsePool::target`,
/// already updated by `bind`) and run in the prelude, after `binds_at`. The
/// bind keeps its waits: its readers are taken when it is flushed (a
/// superset: more work may be in Vulkan's hands by then), and the previous
/// transfer value. Nothing between `before` and the flush uses the transfer
/// queue but the ring DMA (the submitter's lock is held throughout), and
/// the flush comes before the batch's waits are built.
pub fn bind_after_dma_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("VICTORY_VK_BIND_AFTER_DMA")
                .as_deref()
                .map(str::trim),
            Ok("0") | Ok("off")
        )
    })
}

/// H29: `[remap flushes deferred, deferred flushes sent]` (the 10 s line's
/// `bind_after_dma=`).
pub(crate) static BIND_AFTER_DMA: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// H29 (`VICTORY_VK_RECLAIM_CHUNK_PAGES`, default 128 = 8 MiB; `0` the old
/// one-shot reclaim): the budget's reclaim in chunks (run 2420: 72 reclaims
/// in one lap, each ~4,090 pages / 256 MiB in one release: its scan, unback,
/// `VirtualProtect`s and zero binds stalled `vk-pipe-submit` 5-27 ms, and the
/// zero binds, being remaps, made the card wait for every reader first).
///
/// The scan ([`PageTable::cold`]) runs as before (at most every 250 ms, the
/// same trigger and the same `want`), but its pages are kept and reclaimed
/// at most `chunk` a release, each chunk checked cold again
/// ([`victory_mem::Engine::reclaim_pages`]). A chunk goes only with a release
/// whose binds already hold a remap ([`victory_mem::Engine::remap_queued`]):
/// that batch waits for the card's readers anyway, so the chunk's zero binds
/// add no wait of their own (run 2418: 423 of 447 flushes held a remap).
/// When the free list is under a quarter of the reserve, a chunk goes with
/// any release, and so it does under the whole reserve while zero binds are held
/// (`mem::sparse::hold`): no batch waits for those. (Run 2888: 1,546 releases
/// waited for a remap to ride with the free list low.) With enough in the list
/// a frame's chunks together are at most [`slice::frame_pages`],
/// and they take at most [`slice`]'s time. The
/// kept pages are dropped once the free list holds twice the trigger, or after [`CHUNK_MAX_FRAMES`].
///
/// Sound as the one-shot reclaim is: the same pages by the same rule, the
/// same zero binds and frees through the release that takes them, each page
/// checked cold, unpinned and unnamed in the same hold of the page table's
/// lock that clears it (`PageTable::clear_backing`). Only the time of each
/// page's reclaim moves.
///
/// [`PageTable::cold`]: victory_mem::page::PageTable::cold
fn reclaim_chunk_pages() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_VK_RECLAIM_CHUNK_PAGES")
            .ok()
            .and_then(|v| match v.trim() {
                "off" => Some(0),
                s => s.parse::<usize>().ok(),
            })
            .unwrap_or(128)
            .min(1 << 20)
    })
}

/// H29: frames a scan's pages are kept for its chunks.
const CHUNK_MAX_FRAMES: u32 = 120;

/// H29: a scan's pages not reclaimed yet, oldest-first as the scan gave
/// them, the frame of the scan and its cold age.
struct ChunkCache {
    pages: std::collections::VecDeque<PhysPage>,
    frame: u32,
    frames: u32,
}

/// The one kept scan (the release path is one thread at a time; the lock
/// is a leaf).
fn lock_chunk_cache() -> MutexGuard<'static, ChunkCache> {
    static CACHE: Mutex<ChunkCache> = Mutex::new(ChunkCache {
        pages: std::collections::VecDeque::new(),
        frame: 0,
        frames: 0,
    });
    CACHE.lock().unwrap_or_else(|e| e.into_inner())
}

/// H29 counters, since the last [`take_chunk_report`]: `[chunks, pages
/// asked, pages freed, card-owned left, chunks that rode a remap, urgent
/// chunks, releases that waited for a remap, scans dropped unfinished]`.
static CHUNK_STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

fn take_chunk_report() -> String {
    let s: [u64; 8] = std::array::from_fn(|i| CHUNK_STATS[i].swap(0, Ordering::Relaxed));
    format!(
        "chunks={} asked={} freed={} card_left={} rode={} urgent={} waited={} dropped={}",
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]
    )
}

/// H29: the next chunk of the kept scan, if one is kept (`None`: nothing
/// kept, the caller goes on to its trigger). `Some(empty)` when this release
/// is not the one to take it (no remap in its binds and the free list is not
/// low).
fn reclaim_chunk(
    engine: &victory_mem::Engine,
    frame: u32,
    frames: u32,
    pool_free: u64,
    urgent_trigger: u64,
    stop_free: u64,
    chunk: usize,
) -> Option<Vec<(PhysPage, Backing)>> {
    let mut c = lock_chunk_cache();
    if c.pages.is_empty() {
        return None;
    }
    let age = frame.wrapping_sub(c.frame);
    // (A scan made beside the releases may be a frame ahead of a late one.)
    if age as i32 > CHUNK_MAX_FRAMES as i32 || pool_free >= stop_free {
        CHUNK_STATS[7].fetch_add(1, Ordering::Relaxed);
        c.pages.clear();
        return None;
    }
    let held = crate::mem::sparse::hold::sparse_hold_on();
    let urgent = pool_free
        < if held {
            urgent_trigger
        } else {
            urgent_trigger / 4
        };
    let tight = slice::tight(
        pool_free,
        urgent_trigger,
        super::last_device_fill_permille(),
    );
    let rode = engine.remap_queued();
    if !rode && !urgent {
        CHUNK_STATS[6].fetch_add(1, Ordering::Relaxed);
        return Some(Vec::new());
    }
    let n = slice::frame_pages(frame, chunk, tight, c.pages.len());
    if n == 0 {
        // This frame's releases took their pages.
        return Some(Vec::new());
    }
    // As cold as the scan asked: a page of an early scan that was named since
    // stays, though it may be cold by the high mark's age.
    let frames = frames.max(c.frames);
    let (mut freed, mut card) = (Vec::new(), 0);
    let n = slice::SPENT.run(frame, slice::limit(), urgent, n, |k| {
        let take: Vec<PhysPage> = c.pages.drain(..k).collect();
        let (f, left) = engine.reclaim_pages(frame, frames, &take);
        freed.extend(f);
        card += left.len();
    });
    drop(c);
    if n == 0 {
        // This frame's time is up.
        return Some(freed);
    }
    CHUNK_STATS[0].fetch_add(1, Ordering::Relaxed);
    CHUNK_STATS[1].fetch_add(n as u64, Ordering::Relaxed);
    CHUNK_STATS[2].fetch_add(freed.len() as u64, Ordering::Relaxed);
    CHUNK_STATS[3].fetch_add(card as u64, Ordering::Relaxed);
    CHUNK_STATS[if rode { 4 } else { 5 }].fetch_add(1, Ordering::Relaxed);
    Some(freed)
}

/// Reclaim churn (`sub_phases ... reback=<pages>/<reclaimed>`): pages the
/// budget's reclaim took the backing of, and how many of them were named and
/// backed again within [`REBACK_FRAMES`] (each such page costs its zero binds,
/// a full refill, new binds at every alias and a fresh arm).
const REBACK_FRAMES: u32 = 600;
static REBACK: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Pages that came back later than that, within the last one or two
/// [`RECLAIMED_FRAMES`] (`late=`). A page costs the same whenever it comes back:
/// both together are the churn. (Run 2857 had 379 rebacks and run 2868 107,000,
/// but both backed and freed as many pages a frame: the first took pages after
/// 30 idle frames, which came back a lap later, past the 600 frames; the second
/// had kept them for most of the lap.)
static REBACK_LATE: AtomicU64 = AtomicU64::new(0);
/// Frames a generation of reclaimed pages is filled for.
const RECLAIMED_FRAMES: u32 = 8192;
/// The rebacks by frames from their reclaim (`reback_age=[..]`): up to 60,
/// 150, 300 and 600 frames.
static REBACK_AGE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const REBACK_AGE_EDGES: [u32; 4] = [60, 150, 300, REBACK_FRAMES];

/// The reback bookkeeping; the pages that came back are also told to the
/// page table, which then hands them to the reclaim last ([`reclaim_cold`]).
fn note_rebacks(
    engine: &victory_mem::Engine,
    frame: u32,
    reclaimed: &[(PhysPage, Backing)],
    back: &[PhysPage],
) {
    use std::collections::HashMap;
    /// Reclaimed pages and their frames: those of this generation (from
    /// `since`) and of the one before. No walk drops the old ones.
    #[derive(Default)]
    struct Recent {
        now: HashMap<PhysPage, u32>,
        before: HashMap<PhysPage, u32>,
        since: u32,
    }
    static RECENT: Mutex<Option<Recent>> = Mutex::new(None);
    if reclaimed.is_empty() && back.is_empty() {
        return;
    }
    let mut recalled: Vec<PhysPage> = Vec::new();
    {
        let mut g = RECENT.lock().unwrap_or_else(|e| e.into_inner());
        let m = g.get_or_insert_with(Recent::default);
        if m.now.is_empty() && m.before.is_empty() && reclaimed.is_empty() {
            return;
        }
        for p in back {
            // (Both: a page reclaimed twice has its last frame in `now`.)
            let old = m.before.remove(p);
            if let Some(at) = m.now.remove(p).or(old) {
                let age = frame.wrapping_sub(at);
                if age <= REBACK_FRAMES {
                    recalled.push(*p);
                    let k = REBACK_AGE_EDGES
                        .iter()
                        .position(|&e| age <= e)
                        .unwrap_or(REBACK_AGE_EDGES.len() - 1);
                    REBACK_AGE[k].fetch_add(1, Ordering::Relaxed);
                } else {
                    REBACK_LATE.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        if !reclaimed.is_empty() {
            if frame.wrapping_sub(m.since) >= RECLAIMED_FRAMES {
                m.since = frame;
                m.before = std::mem::take(&mut m.now);
            }
            for (p, _) in reclaimed {
                m.now.insert(*p, frame);
            }
            REBACK[1].fetch_add(reclaimed.len() as u64, Ordering::Relaxed);
        }
    }
    REBACK[0].fetch_add(recalled.len() as u64, Ordering::Relaxed);
    // Wave D: the reclaim's thrash window.
    super::grow_reserve::note_reclaimed(reclaimed.len() as u64);
    super::grow_reserve::note_recalled(recalled.len() as u64);
    engine.pages.note_recalled(&recalled, frame);
}

/// Coalesces page-aligned pool offsets `(start, end)` in `buf` in place so
/// duplicate and overlapping named/unpinned ranges are stamped once per batch.
fn coalesce_pool_ranges(buf: &mut Vec<(u64, u64)>) {
    if buf.len() <= 1 {
        return;
    }
    buf.sort_unstable();
    let mut w = 0;
    for i in 1..buf.len() {
        let (s, e) = buf[i];
        if s <= buf[w].1 {
            buf[w].1 = buf[w].1.max(e);
        } else {
            w += 1;
            buf[w] = (s, e);
        }
    }
    buf.truncate(w + 1);
}

/// H30: ranges whose pin went (`Engine::take_unpinned`) may still be read
/// through their old descriptor by card work handed out before the unpin:
/// stamped with `sent` (graphics and compute values handed out by now, a
/// superset of those).
fn stamp_unpinned(pool: &mut SparsePool, ranges: &[Range], sent: [u64; 2]) {
    if ranges.is_empty() || (sent[0] == 0 && sent[1] == 0) {
        return;
    }
    crate::mem::sparse::h30_stat(crate::mem::sparse::H30_UNPINNED, ranges.len() as u64);
    std::thread_local! {
        static SCRATCH: std::cell::RefCell<Vec<(u64, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        buf.clear();
        let hi_limit = crate::mem::sparse::POOL_BASE + crate::mem::sparse::POOL_SIZE;
        for &r in ranges {
            #[allow(clippy::unnecessary_min_or_max)]
            let s = r.start.max(crate::mem::sparse::POOL_BASE);
            let e = r.end.min(hi_limit);
            if s < e {
                let p0 = ((s - crate::mem::sparse::POOL_BASE) / PAGE) * PAGE;
                let p1 = (e - crate::mem::sparse::POOL_BASE).div_ceil(PAGE) * PAGE;
                buf.push((p0, p1));
            }
        }
        coalesce_pool_ranges(&mut buf);
        for &(s, e) in buf.iter() {
            if sent[0] > 0 {
                pool.stamp_weak(0, sent[0], s, e - s);
            }
            if sent[1] > 0 {
                pool.stamp_weak(1, sent[1], s, e - s);
            }
        }
    });
}

/// The engine, staging ring and sparse pool, as the release uses them.
pub struct MemRelease {
    engine: Arc<victory_mem::Engine>,
    staging: Arc<StagingRing>,
    sparse: Arc<Mutex<SparsePool>>,
    totals: Totals,
    /// H30: where this release's freed backings went (the remap sources on
    /// the 10 s line), set by `before` for its flush (or the deferred one).
    remap_src: Mutex<RemapSrc>,
    /// The old backings of moved pages (`shrink::compact`) whose copies the
    /// card has done: the next release takes their parking pages back.
    moved: Arc<Mutex<Vec<Backing>>>,
    /// The queued binds move live pages: their flush waits for all the card
    /// has to do.
    moving: std::sync::atomic::AtomicBool,
}

/// H30: the backings one release let go of, by why (the `src=` counts of
/// `sparse::take_h30_report`). Counters only: no wait depends on it.
#[derive(Default)]
struct RemapSrc {
    freed: victory_mem::fxhash::FxHashSet<Backing>,
    reclaim: victory_mem::fxhash::FxHashSet<Backing>,
    bypass: victory_mem::fxhash::FxHashSet<Backing>,
}

impl RemapSrc {
    fn of(&self, was: Backing) -> usize {
        use crate::mem::sparse::{SRC_BYPASS, SRC_FREED, SRC_RECLAIM, SRC_TITLE};
        if self.reclaim.contains(&was) {
            SRC_RECLAIM
        } else if self.bypass.contains(&was) {
            SRC_BYPASS
        } else if self.freed.contains(&was) {
            SRC_FREED
        } else {
            SRC_TITLE
        }
    }
}

/// Sub-phase ns totals of `MemRelease::before` (outside `begin_submission`):
/// `[arm, binds, with_bytes_overhead, par_hash, judge, copy, prep, post, reclaim, back, backed]`.
static REL_SUB_NS: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];
/// The phases' names in the slow-frame line, and `begin_submission`'s after
/// them.
const REL_SUB_NAMES: [&str; 15] = [
    "arm", "binds", "bytes", "hash", "judge", "copy", "prep", "post", "reclaim", "back", "backed",
    "flush", "cbase", "begin", "fill",
];
/// Each phase's longest single time since [`take_frame_phase_max`].
static REL_SUB_MAX: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];
/// The fills of newly backed pages (ns), and in [`REL_SUB_MAX`] their longest:
/// with the hash after them, they were `hash`.
static REL_FILL_NS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// The phases of the release under way, while the card timeline's window is
    /// open ([`crate::list::card_gap::sub`]).
    static REL_SUB_NOW: std::cell::Cell<[u64; 15]> = const { std::cell::Cell::new([0; 15]) };
}

/// Phase `i` took `ns`.
fn rel_sub(i: usize, ns: u64) {
    REL_SUB_NS[i].fetch_add(ns, Ordering::Relaxed);
    rel_sub_max(i, ns);
}

fn rel_sub_max(i: usize, ns: u64) {
    REL_SUB_MAX[i].fetch_max(ns, Ordering::Relaxed);
    if crate::list::card_gap::stamping() {
        REL_SUB_NOW.with(|c| {
            let mut now = c.get();
            now[i] += ns;
            c.set(now);
        });
    }
}

/// Phase `i` of the release under way ran from `from` until now: on the card
/// timeline, inside its `sub:mem_before`.
fn rel_span(i: usize, from: std::time::Instant) {
    use crate::list::card_gap::sub;
    if crate::list::card_gap::stamping() {
        let now = std::time::Instant::now();
        sub::note(sub::Sub::MemBefore, REL_SUB_NAMES[i], from, now);
    }
}

/// Tells the card timeline this release's longest phase (`begin` by its part).
fn note_longest_phase() {
    if !crate::list::card_gap::stamping() {
        return;
    }
    let (mut what, mut ns) = longest_phase(REL_SUB_NOW.with(|c| c.replace([0; 15])));
    if what == "begin" {
        let part = victory_mem::engine::last_begin_part();
        if part.1 * 2 > ns {
            (what, ns) = part;
        }
    }
    crate::list::card_gap::sub::mem_part(what, ns);
}

/// The phase of the memory half with the longest single time since the last
/// call, and that time (ns): what a slow frame's `mem_before` was. `post`
/// holds `flush` and `cbase`: it is named only if neither is most of it.
pub fn take_frame_phase_max() -> (&'static str, u64) {
    let longest = longest_phase(std::array::from_fn(|i| {
        REL_SUB_MAX[i].swap(0, Ordering::Relaxed)
    }));
    let begin = victory_mem::engine::take_begin_sub_max();
    // `begin` by its longest part, when that is most of it.
    if longest.0 == "begin" && begin.1 * 2 > longest.1 {
        return (begin.0, longest.1);
    }
    longest
}

fn longest_phase(mut ns: [u64; 15]) -> (&'static str, u64) {
    let inside = ns[11].max(ns[12]);
    if inside * 2 > ns[7] {
        ns[7] = 0;
    }
    let i = (0..ns.len()).max_by_key(|&i| ns[i]).unwrap_or(0);
    (REL_SUB_NAMES[i], ns[i])
}

/// Wave 49 + 50: 10 s counters for `rel[hash]` — `[subs, runs, hashed_bytes, changed_bytes, skip_hot]`.
static REL_HASH_STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// M2: sub-phase ns totals of `MemRelease::after`:
/// `[claims, cardbase, staging commit, closures]`.
static AFTER_SUB_NS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Wave 14A (`VICTORY_VK_MEM_CLAIMS_OPT`), by the switch's state at each
/// call (a 10 s window may hold both sides of an A/B): ns of
/// `[after's claim on, off, before's card base on, off]`, and `after`
/// claims on and off.
static W14A_NS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static W14A_CALLS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The card base's pages: the distinct pages of `claims` the CPU owns now,
/// ascending. `pages`: `claims`' [`victory_mem::engine::claim_pages`] when
/// `before` made them (Wave 14A), else they are made here as before.
fn cbase_cpu_pages(
    engine: &victory_mem::Engine,
    claims: &[PhysRange],
    pages: Option<&[PhysPage]>,
) -> Vec<PhysPage> {
    let mut ps: Vec<PhysPage> = match pages {
        Some(p) => p.to_vec(),
        None => {
            let mut ps: Vec<PhysPage> = claims.iter().map(|r| r.page).collect();
            ps.sort_unstable();
            ps.dedup();
            ps
        }
    };
    engine.owners.retain_cpu_owned(&mut ps);
    ps
}

fn ns_between(a: std::time::Instant, b: std::time::Instant) -> u64 {
    b.saturating_duration_since(a).as_nanos() as u64
}

/// `w14a[on=<switch now> claims=<on ms>/<off ms> calls=<on>/<off>
/// cbase=<on ms>/<off ms> renew=<claims>/<pages renewed>/<pages claimed in
/// full>/<claims all renewed>]`.
fn take_w14a_report() -> String {
    let n: [u64; 4] = std::array::from_fn(|i| W14A_NS[i].swap(0, Ordering::Relaxed));
    let c: [u64; 2] = std::array::from_fn(|i| W14A_CALLS[i].swap(0, Ordering::Relaxed));
    let r = victory_mem::engine::take_claims_opt_counts();
    format!(
        "w14a[on={} claims={:.0}/{:.0}ms calls={}/{} cbase={:.0}/{:.0}ms renew={}/{}/{}/{}]",
        u8::from(victory_mem::engine::claims_opt_on()),
        n[0] as f64 / 1e6,
        n[1] as f64 / 1e6,
        c[0],
        c[1],
        n[2] as f64 / 1e6,
        n[3] as f64 / 1e6,
        r[0],
        r[1],
        r[2],
        r[3]
    )
}

/// The engine's protection changes by source since the last report:
/// `vp[<source>=<calls>/<page ops>/<units> ...]` (sources with none left
/// out), and `keep_open` (the guard table's rule now).
fn take_vp_report() -> String {
    use std::fmt::Write as _;
    let v = victory_mem::engine::take_vp_counts();
    let mut s = format!("vp(keep_open={})[", victory_mem::guard::keep_open_on());
    let mut tot = [0u64; 3];
    for (i, c) in v.iter().enumerate() {
        if c[0] == 0 {
            continue;
        }
        for k in 0..3 {
            tot[k] += c[k];
        }
        let _ = write!(
            s,
            "{}={}/{}/{} ",
            victory_mem::engine::VP_NAMES[i],
            c[0],
            c[1],
            c[2]
        );
    }
    // `os`: the `VirtualProtect` calls those made (one per title view and
    // contiguous run, after the protector merged them).
    let _ = write!(
        s,
        "all={}/{}/{} os={}(",
        tot[0],
        tot[1],
        tot[2],
        victory_mem::engine::take_os_protects()
    );
    // The `VirtualProtect`s by the source that asked (`new_view`: xmem's
    // own, a new view's protection and a settled fault).
    let by = victory_mem::engine::take_os_by_source();
    let mut first = true;
    for (i, &n) in by.iter().enumerate() {
        if n == 0 {
            continue;
        }
        let name = victory_mem::engine::VP_NAMES
            .get(i)
            .copied()
            .unwrap_or("new_view");
        let _ = write!(s, "{}{name}={n}", if first { "" } else { " " });
        first = false;
    }
    // `skip`: the calls xmem's shadow left out (`VICTORY_VK_VP_SHADOW`).
    let _ = write!(s, ") skip={}]", victory_mem::engine::take_os_skips());
    s
}

fn take_rel_sub_report() -> String {
    let vp = take_vp_report();
    let a: [u64; 4] = std::array::from_fn(|i| AFTER_SUB_NS[i].swap(0, Ordering::Relaxed));
    let b = victory_mem::engine::take_begin_sub_ns();
    let r: [u64; 13] = std::array::from_fn(|i| REL_SUB_NS[i].swap(0, Ordering::Relaxed));
    let hs: [u64; 5] = std::array::from_fn(|i| REL_HASH_STATS[i].swap(0, Ordering::Relaxed));
    let hash_gb_s = if r[3] > 0 {
        hs[2] as f64 / r[3] as f64
    } else {
        0.0
    };
    format!(
        "begin[name={:.0} drain={:.0} plan={:.0} take={:.0} park={:.0}]ms rel[reclaim={:.0} back={:.0} backed={:.0} arm={:.0} binds={:.0} wpb={:.0} hash={:.0}({}s/{}sk/{}r/{:.0}MB/{:.0}MBchg/{:.1}GBs) judge={:.0} copy={:.0} prep={:.0} post={:.0}(flush={:.0} cbase={:.0})]ms after[claims={:.0} base={:.0} commit={:.0} closures={:.0}]ms",
        b[0] as f64 / 1e6,
        b[1] as f64 / 1e6,
        b[2] as f64 / 1e6,
        b[3] as f64 / 1e6,
        b[4] as f64 / 1e6,
        r[8] as f64 / 1e6,
        r[9] as f64 / 1e6,
        r[10] as f64 / 1e6,
        r[0] as f64 / 1e6,
        r[1] as f64 / 1e6,
        r[2] as f64 / 1e6,
        r[3] as f64 / 1e6,
        hs[0],
        hs[4],
        hs[1],
        hs[2] as f64 / (1024.0 * 1024.0),
        hs[3] as f64 / (1024.0 * 1024.0),
        hash_gb_s,
        r[4] as f64 / 1e6,
        r[5] as f64 / 1e6,
        r[6] as f64 / 1e6,
        r[7] as f64 / 1e6,
        r[11] as f64 / 1e6,
        r[12] as f64 / 1e6,
        a[0] as f64 / 1e6,
        a[1] as f64 / 1e6,
        a[2] as f64 / 1e6,
        a[3] as f64 / 1e6,
    ) + &format!(
        " fill={:.0}ms fill_guards={:.1}ms reback={}/{} reback_age=[{}/{}/{}/{}] late={}",
        REL_FILL_NS.swap(0, Ordering::Relaxed) as f64 / 1e6,
        FILL_GUARD_NS.swap(0, Ordering::Relaxed) as f64 / 1e6,
        REBACK[0].swap(0, Ordering::Relaxed),
        REBACK[1].swap(0, Ordering::Relaxed),
        REBACK_AGE[0].swap(0, Ordering::Relaxed),
        REBACK_AGE[1].swap(0, Ordering::Relaxed),
        REBACK_AGE[2].swap(0, Ordering::Relaxed),
        REBACK_AGE[3].swap(0, Ordering::Relaxed),
        REBACK_LATE.swap(0, Ordering::Relaxed)
    ) + " "
        + &vp
        + " sparse_flush["
        + &super::sparse::take_flush_report()
        + "] "
        + &super::staging::take_trim_report()
        + " "
        + &take_w14a_report()
        + " "
        + &take_w15b_report()
}

/// Wave 15B (`VICTORY_VK_MEM_DENSE_OPT`), by the switch's state at each call
/// (a 10 s window may hold both sides of an A/B): ns of `[after's claim on,
/// off, before's card base on, off]`, and `after` claims on and off.
static W15B_NS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static W15B_CALLS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// The dense tables' heap, sampled every [`W15B_MEM_EVERY`] claims:
/// `[ownership slots bytes (0: map form), no-access mirror bytes, its pages]`.
static W15B_MEM: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
const W15B_MEM_EVERY: u64 = 512;

fn w15b_sample_mem(engine: &victory_mem::Engine, calls: u64) {
    if calls % W15B_MEM_EVERY != 0 {
        return;
    }
    let (_, own_b) = engine.owners.dense_state();
    let (nox_b, nox_n) = engine.guards.nox_state();
    W15B_MEM[0].store(own_b as u64, Ordering::Relaxed);
    W15B_MEM[1].store(nox_b as u64, Ordering::Relaxed);
    W15B_MEM[2].store(nox_n as u64, Ordering::Relaxed);
}

/// `w15b[on=<switch now> claims=<on ms>/<off ms> calls=<on>/<off>
/// cbase=<on ms>/<off ms> mem=<ownership KB>/<mirror KB>/<mirror pages>
/// rebuilds=<mirror rebuilds>]`.
fn take_w15b_report() -> String {
    let n: [u64; 4] = std::array::from_fn(|i| W15B_NS[i].swap(0, Ordering::Relaxed));
    let c: [u64; 2] = std::array::from_fn(|i| W15B_CALLS[i].swap(0, Ordering::Relaxed));
    let m: [u64; 3] = std::array::from_fn(|i| W15B_MEM[i].load(Ordering::Relaxed));
    format!(
        "w15b[on={} claims={:.0}/{:.0}ms calls={}/{} cbase={:.0}/{:.0}ms mem={}/{}KB/{} rebuilds={}]",
        u8::from(victory_mem::engine::dense_opt_on()),
        n[0] as f64 / 1e6,
        n[1] as f64 / 1e6,
        c[0],
        c[1],
        n[2] as f64 / 1e6,
        n[3] as f64 / 1e6,
        m[0] / 1024,
        m[1] / 1024,
        m[2],
        victory_mem::guard::take_nox_rebuilds()
    )
}

/// Wave 28B (`victory_mem::w28b`): the release's fork-joins. On, the
/// shares are claimed ([`super::claim_pool`]): `threads` x
/// `VICTORY_VK_W28B_SHARES` (default 4) shares, at most `items`, run by the
/// caller and whichever helpers are running, and the caller waits only for
/// shares under way. Off: [`run_parallel`] as before.
fn par_run<F: Fn(usize, usize) + Sync>(w28: bool, threads: usize, items: usize, f: F) {
    if !w28 {
        run_parallel(threads, f);
        return;
    }
    let shares = par_shares(threads, items);
    note_ran(shares, super::claim_pool::run(shares, f));
}

/// The shares a claimed job of `items` is cut in for `threads`.
fn par_shares(threads: usize, items: usize) -> usize {
    static PER: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let per = *PER.get_or_init(|| {
        std::env::var("VICTORY_VK_W28B_SHARES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(4)
            .clamp(1, 64)
    });
    (threads * per).min(items).max(1)
}

fn note_ran(shares: usize, ran: super::claim_pool::Ran) {
    W28B_POOL[0].fetch_add(1, Ordering::Relaxed);
    W28B_POOL[1].fetch_add(shares as u64, Ordering::Relaxed);
    W28B_POOL[2].fetch_add(ran.by_helpers, Ordering::Relaxed);
    W28B_POOL[3].fetch_add(u64::from(ran.inline), Ordering::Relaxed);
}

/// What the copying threads were at their pages' guards, all added up, while
/// the card timeline's window is open: beside `fill`, which holds it.
static FILL_GUARD_NS: AtomicU64 = AtomicU64::new(0);

/// [`par_run`]'s claimed calls since the last report: calls, shares, shares
/// the helpers ran, calls run inline (busy pool).
static W28B_POOL: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// `pool[calls=.. shares=.. by_helpers=.. inline=..]` since the last call.
fn take_w28b_pool_report() -> String {
    let c: [u64; 4] = std::array::from_fn(|i| W28B_POOL[i].swap(0, Ordering::Relaxed));
    format!(
        "pool[calls={} shares={} by_helpers={} inline={}]",
        c[0], c[1], c[2], c[3]
    )
}

/// `VICTORY_VK_HASH_SPLIT_BYTES` (default on): the release's parallel hash
/// splits its runs among the threads by bytes, not by count.
fn hash_split_bytes_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_HASH_SPLIT_BYTES").map_or(true, |v| v.trim() != "0")
    })
}

/// Bytes the release's hash gives one more thread past 6 (`cpu::par_threads`).
const HASH_GRAIN: usize = 512 << 10;
/// Bytes the release's fills and copies give one more thread past 6.
const COPY_GRAIN: usize = 256 << 10;

/// Threads of the release's push (`VICTORY_VK_PUSH_THREADS`; default from
/// the host's topology, 6 on a 12-thread CPU: [`victory_mem::cpu`]).
fn push_threads() -> usize {
    victory_mem::cpu::threads(victory_mem::cpu::Pool::Push)
}

/// T2.3 v2 fix (run 1670): what [`run_parallel`] callers met at the pool
/// (cumulative): calls that found it busy and waited for it, calls that ran
/// inline because it stayed busy past [`pool_wait`], and nested calls (from a
/// pool job, or from a caller that holds the pool) that ran inline at once.
static POOL_WAITED: AtomicU64 = AtomicU64::new(0);
static POOL_INLINE: AtomicU64 = AtomicU64::new(0);
static POOL_NESTED: AtomicU64 = AtomicU64::new(0);
/// The OS thread id of the caller that holds the pool now (0: none), for the
/// pipe's hang dump.
static POOL_OWNER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

thread_local! {
    /// This thread is a pool worker, or a caller that holds the pool: a
    /// `run_parallel` from here runs inline (the pool is this call's).
    static IN_POOL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `VICTORY_VK_PAR_JOIN` ([`run_parallel`]): 0 the environment's (on unless
/// `0`), 1 off, 2 on.
static PAR_JOIN_SET: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether [`run_parallel`] joins its workers while the job is open.
pub fn par_join_on() -> bool {
    match PAR_JOIN_SET.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ON.get_or_init(|| {
                std::env::var("VICTORY_VK_PAR_JOIN").map_or(true, |v| v.trim() != "0")
            })
        }
    }
}

/// Sets `VICTORY_VK_PAR_JOIN` from the glue's in-run A/B (each release).
pub fn set_par_join(on: bool) {
    PAR_JOIN_SET.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

/// Joined [`run_parallel`] calls: `[calls, workers joined, shares the
/// workers ran, ns the callers waited for joined workers]` since the last
/// report.
static PAR_JOIN: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// `par_join[on=.. calls=.. joined=.. by_workers=.. wait_ms=..]` since the
/// last call (the `vk w28b rel` line).
fn take_par_join_report() -> String {
    let c: [u64; 4] = std::array::from_fn(|i| PAR_JOIN[i].swap(0, Ordering::Relaxed));
    format!(
        "par_join[on={} calls={} joined={} by_workers={} wait_ms={:.1}]",
        par_join_on(),
        c[0],
        c[1],
        c[2],
        c[3] as f64 / 1e6
    )
}

/// [`run_parallel`]'s counters: `(waited, inline, nested)` since the start.
pub fn pool_stats() -> (u64, u64, u64) {
    (
        POOL_WAITED.load(Ordering::Relaxed),
        POOL_INLINE.load(Ordering::Relaxed),
        POOL_NESTED.load(Ordering::Relaxed),
    )
}

/// Wave 40-5: whether a [`run_parallel`] from this thread would run inline
/// at once (a pool worker, or the caller that holds the pool).
pub fn in_pool() -> bool {
    IN_POOL.with(std::cell::Cell::get)
}

/// The OS thread id of the [`run_parallel`] caller that holds the pool now
/// (0: none).
pub fn pool_owner() -> u32 {
    POOL_OWNER.load(Ordering::Relaxed)
}

/// How long a [`run_parallel`] call waits for a pool another caller holds
/// before it runs its job inline (`VICTORY_VK_POOL_WAIT_US`, default 1000).
/// Never forever: run 1670 hung on the pool's lock. `vk-pipe-submit` held
/// the submitter's `st` in a release and waited for the pool. The title side
/// of the next flush held the pool in `sync_heaps` (`sync_pages` jobs), and
/// one of its jobs met a texture's first use (`vk_tex::get_or_create` ->
/// `drain_dead` -> `submitted()`) and waited for `st`.
fn pool_wait() -> std::time::Duration {
    static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    std::time::Duration::from_micros(*US.get_or_init(|| {
        std::env::var("VICTORY_VK_POOL_WAIT_US")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1000)
    }))
}

/// The pool's lock: at once, or once the caller that holds it lets go within
/// `wait`; `None` past that.
fn take_pool(m: &Mutex<()>, wait: std::time::Duration) -> Option<MutexGuard<'_, ()>> {
    let mut t0 = None;
    loop {
        match m.try_lock() {
            Ok(g) => {
                if t0.is_some() {
                    POOL_WAITED.fetch_add(1, Ordering::Relaxed);
                }
                return Some(g);
            }
            Err(std::sync::TryLockError::Poisoned(p)) => return Some(p.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => {}
        }
        let since = *t0.get_or_insert_with(std::time::Instant::now);
        if since.elapsed() >= wait {
            return None;
        }
        std::thread::yield_now();
    }
}

/// The job without the pool, on the calling thread: every share in turn,
/// cut as the pool would cut them (`f(tid, active)` for each `tid`), so a
/// result that depends on the cut (a hash of `active` parts) is the same. A
/// `run_parallel` inside the job runs inline too.
fn run_inline(f: &(dyn Fn(usize, usize) + Sync), active: usize) {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            IN_POOL.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(IN_POOL.with(|c| c.replace(true)));
    for tid in 0..active {
        f(tid, active);
    }
}

/// Marks the calling thread as holding the pool (and names it the owner)
/// until dropped.
struct PoolHeld;

impl PoolHeld {
    fn take() -> PoolHeld {
        IN_POOL.with(|c| c.set(true));
        POOL_OWNER.store(crate::lockrank::os_tid(), Ordering::Relaxed);
        PoolHeld
    }
}

impl Drop for PoolHeld {
    fn drop(&mut self) {
        POOL_OWNER.store(0, Ordering::Relaxed);
        IN_POOL.with(|c| c.set(false));
    }
}

/// Wave 30: hybrid spin-before-park fork-join worker pool.
/// Workers spin briefly (~50 us) on an atomic generation before parking on a
/// Condvar, eliminating ~300k+ Windows wake/sleep context switches/50 s across
/// `sync_pages` and `hash_slice` while staying 0% CPU when idle.
///
/// One caller uses the pool at a time. A caller that finds it busy waits at
/// most [`pool_wait`], then runs its job inline; a nested call runs inline at
/// once. So the pool's lock is never a wait that can close a cycle with the
/// locks callers hold around it (run 1670: the submitter's `st`).
///
/// vk-record-idle (`VICTORY_VK_PAR_JOIN`, on; `=0` off; [`set_par_join`]
/// flips it in-run): the shares are joined while the job is open, as
/// `crate::mem::claim_pool` and victory-gpu's `sync_join` do, on these same
/// `vk-par` threads (no new ones: H32's texture pool lost by adding five).
/// The caller runs share 0 itself (callers record on their own thread
/// there), then takes the next unclaimed share until none is left; the
/// workers that wake while the job is open (at most `active - 1`) take
/// shares too. The caller then closes the job and waits only for the workers
/// that joined. Off, every worker must wake and check in, even one with no
/// share: in the 12-20 nsys trace (4K drive) a parked `vk-par` worker waited
/// p90 391 us, p99 1.5 ms for a core after its wake, so each call waited for
/// the slowest of seven, on `vk-pipe-submit` (the texture walk's batches,
/// ~6 a frame). Same answer either way: `f(share, active)` once for every
/// share of `0..active`, share 0 on the caller.
pub fn run_parallel<F: Fn(usize, usize) + Sync>(threads: usize, f: F) {
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize};
    if threads <= 1 {
        f(0, 1);
        return;
    }
    struct Pool {
        run_lock: Mutex<()>,
        /// `seq << 1 | join`: bumped by the caller for each job; the low bit
        /// says how the workers take part (1: join while open).
        epoch: AtomicU64,
        fn_data: AtomicUsize,
        fn_vtable: AtomicUsize,
        active: AtomicUsize,
        done: AtomicUsize,
        /// A joined job: `seq << 32 | CLOSED | joined`.
        jstate: AtomicU64,
        /// The next unclaimed share (from 1: share 0 is the caller's).
        jnext: AtomicUsize,
        /// Workers that joined and left.
        jleft: AtomicU32,
        /// At most this many workers join.
        jlimit: AtomicU32,
        /// Shares the workers ran.
        jby: AtomicU64,
        /// A worker's share panicked (the caller panics too).
        jpanicked: AtomicBool,
        workers_parked: AtomicUsize,
        caller_parked: AtomicBool,
        park_lock: Mutex<()>,
        wake: std::sync::Condvar,
        finished: std::sync::Condvar,
        workers: usize,
    }
    const J_CLOSED: u64 = 1 << 31;
    const J_JOINED: u64 = J_CLOSED - 1;
    static POOL: std::sync::OnceLock<Pool> = std::sync::OnceLock::new();
    let pool = POOL.get_or_init(|| {
        // `VICTORY_VK_PAR_THREADS` / the host's topology: 7 workers (8 with
        // the caller) on a 12-thread CPU, as `available_parallelism`
        // clamped to 8 gave.
        let workers = victory_mem::cpu::threads(victory_mem::cpu::Pool::VkPar);
        Pool {
            run_lock: Mutex::new(()),
            epoch: AtomicU64::new(0),
            fn_data: AtomicUsize::new(0),
            fn_vtable: AtomicUsize::new(0),
            active: AtomicUsize::new(1),
            done: AtomicUsize::new(0),
            jstate: AtomicU64::new(J_CLOSED),
            jnext: AtomicUsize::new(0),
            jleft: AtomicU32::new(0),
            jlimit: AtomicU32::new(0),
            jby: AtomicU64::new(0),
            jpanicked: AtomicBool::new(false),
            workers_parked: AtomicUsize::new(0),
            caller_parked: AtomicBool::new(false),
            park_lock: Mutex::new(()),
            wake: std::sync::Condvar::new(),
            finished: std::sync::Condvar::new(),
            workers,
        }
    });
    static SPAWNED: std::sync::Once = std::sync::Once::new();
    SPAWNED.call_once(|| {
        for idx in 1..=pool.workers {
            let _ = std::thread::Builder::new()
                .name(format!("vk-par-{idx}"))
                .spawn(move || {
                    // Wave 35: match the title's own priority (THREAD_PRIORITY_HIGHEST = 2 -> prio 10)
                    // so fork-join sync/hash workers aren't preempted by title threads on 6c/12t CPUs.
                    crate::set_current_thread_priority(2);
                    // A job's own `run_parallel` runs inline (the pool is
                    // busy with this one).
                    IN_POOL.with(|c| c.set(true));
                    let mut seen_gen = 0u64;
                    loop {
                        // Brief spin (~3 us) before parking on Condvar so
                        // back-to-back calls wake immediately without stealing
                        // CPU from title worker threads between submissions.
                        let mut spins = 0u32;
                        let mut my_gen = pool.epoch.load(Ordering::Acquire);
                        while my_gen == seen_gen {
                            if spins < 256 {
                                std::hint::spin_loop();
                                spins += 1;
                                my_gen = pool.epoch.load(Ordering::Acquire);
                            } else {
                                let mut g = pool
                                    .park_lock
                                    .lock()
                                    .unwrap_or_else(PoisonError::into_inner);
                                pool.workers_parked.fetch_add(1, Ordering::SeqCst);
                                loop {
                                    my_gen = pool.epoch.load(Ordering::SeqCst);
                                    if my_gen != seen_gen {
                                        break;
                                    }
                                    g = pool.wake.wait(g).unwrap_or_else(PoisonError::into_inner);
                                }
                                pool.workers_parked.fetch_sub(1, Ordering::SeqCst);
                                break;
                            }
                        }
                        seen_gen = my_gen;
                        if my_gen & 1 == 1 {
                            // A joined job: enter while it is open (and
                            // still this job), take shares, leave.
                            let seq = (my_gen >> 1) & 0xFFFF_FFFF;
                            let mut s = pool.jstate.load(Ordering::Acquire);
                            let entered = loop {
                                if s >> 32 != seq
                                    || s & J_CLOSED != 0
                                    || s & J_JOINED
                                        >= u64::from(pool.jlimit.load(Ordering::Relaxed))
                                {
                                    break false;
                                }
                                match pool.jstate.compare_exchange_weak(
                                    s,
                                    s + 1,
                                    Ordering::AcqRel,
                                    Ordering::Acquire,
                                ) {
                                    Ok(_) => break true,
                                    Err(now) => s = now,
                                }
                            };
                            if !entered {
                                continue;
                            }
                            let active = pool.active.load(Ordering::Relaxed);
                            let fn_data = pool.fn_data.load(Ordering::Relaxed);
                            let fn_vtable = pool.fn_vtable.load(Ordering::Relaxed);
                            // SAFETY: entered while the job was open: its caller
                            // waits for this worker's leave before it returns,
                            // so the closure behind the words is alive.
                            let trait_obj: &(dyn Fn(usize, usize) + Sync) =
                                unsafe { std::mem::transmute([fn_data, fn_vtable]) };
                            let up = crate::feed_prio::share(2);
                            let ran =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    let mut n = 0u64;
                                    loop {
                                        let k = pool.jnext.fetch_add(1, Ordering::Relaxed);
                                        if k >= active {
                                            return n;
                                        }
                                        trait_obj(k, active);
                                        n += 1;
                                    }
                                }));
                            match ran {
                                Ok(n) => {
                                    pool.jby.fetch_add(n, Ordering::Relaxed);
                                }
                                Err(_) => pool.jpanicked.store(true, Ordering::Relaxed),
                            }
                            pool.jleft.fetch_add(1, Ordering::SeqCst);
                            if pool.caller_parked.load(Ordering::SeqCst) {
                                let _g = pool
                                    .park_lock
                                    .lock()
                                    .unwrap_or_else(PoisonError::into_inner);
                                pool.finished.notify_one();
                            }
                            // Once the caller knows.
                            drop(up);
                            continue;
                        }
                        let active = pool.active.load(Ordering::Relaxed);
                        if idx < active {
                            let fn_data = pool.fn_data.load(Ordering::Relaxed);
                            let fn_vtable = pool.fn_vtable.load(Ordering::Relaxed);
                            // SAFETY: `fn_data`/`fn_vtable` point to a live `&(dyn Fn(usize, usize) + Sync)`
                            // on the caller's stack until every worker increments `done`.
                            let trait_obj: &(dyn Fn(usize, usize) + Sync) =
                                unsafe { std::mem::transmute([fn_data, fn_vtable]) };
                            trait_obj(idx, active);
                        }
                        if pool.done.fetch_add(1, Ordering::SeqCst) + 1 == pool.workers
                            && pool.caller_parked.load(Ordering::SeqCst)
                        {
                            let _g = pool
                                .park_lock
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner);
                            pool.finished.notify_one();
                        }
                    }
                });
        }
    });

    let active = threads.min(pool.workers + 1);
    if IN_POOL.with(std::cell::Cell::get) {
        POOL_NESTED.fetch_add(1, Ordering::Relaxed);
        run_inline(&f, active);
        return;
    }
    let Some(_guard) = take_pool(&pool.run_lock, pool_wait()) else {
        POOL_INLINE.fetch_add(1, Ordering::Relaxed);
        run_inline(&f, active);
        return;
    };
    let _held = PoolHeld::take();
    let trait_ref: &(dyn Fn(usize, usize) + Sync) = &f;
    // SAFETY: fat pointer to `&(dyn Fn(usize, usize) + Sync)` has two `usize` words.
    let [fn_data, fn_vtable]: [usize; 2] = unsafe { std::mem::transmute(trait_ref) };
    pool.fn_data.store(fn_data, Ordering::Relaxed);
    pool.fn_vtable.store(fn_vtable, Ordering::Relaxed);
    pool.active.store(active, Ordering::Relaxed);
    pool.done.store(0, Ordering::Relaxed);
    // Only the caller that holds `run_lock` bumps the epoch.
    let seq = (pool.epoch.load(Ordering::Relaxed) >> 1).wrapping_add(1) & 0xFFFF_FFFF;
    if par_join_on() {
        pool.jnext.store(1, Ordering::Relaxed);
        pool.jleft.store(0, Ordering::Relaxed);
        pool.jlimit.store((active - 1) as u32, Ordering::Relaxed);
        pool.jby.store(0, Ordering::Relaxed);
        pool.jpanicked.store(false, Ordering::Relaxed);
        pool.jstate.store(seq << 32, Ordering::SeqCst);
        pool.epoch.store(seq << 1 | 1, Ordering::SeqCst);
        if pool.workers_parked.load(Ordering::SeqCst) != 0 {
            let _g = pool
                .park_lock
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            pool.wake.notify_all();
        }
        // Closes the job and waits for the workers that joined, also when a
        // share of the caller's panics: none is left with the closure.
        struct Close<'a>(&'a Pool);
        impl Drop for Close<'_> {
            fn drop(&mut self) {
                let p = self.0;
                let joined = (p.jstate.fetch_or(J_CLOSED, Ordering::AcqRel) & J_JOINED) as u32;
                let t = std::time::Instant::now();
                let mut spins = 0u32;
                while p.jleft.load(Ordering::Acquire) < joined {
                    if spins < 1024 {
                        std::hint::spin_loop();
                        spins += 1;
                        continue;
                    }
                    let mut g = p.park_lock.lock().unwrap_or_else(PoisonError::into_inner);
                    p.caller_parked.store(true, Ordering::SeqCst);
                    while p.jleft.load(Ordering::SeqCst) < joined {
                        g = p.finished.wait(g).unwrap_or_else(PoisonError::into_inner);
                    }
                    p.caller_parked.store(false, Ordering::SeqCst);
                    break;
                }
                PAR_JOIN[1].fetch_add(u64::from(joined), Ordering::Relaxed);
                PAR_JOIN[3].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
        {
            let _close = Close(pool);
            f(0, active);
            loop {
                let k = pool.jnext.fetch_add(1, Ordering::Relaxed);
                if k >= active {
                    break;
                }
                f(k, active);
            }
        }
        PAR_JOIN[0].fetch_add(1, Ordering::Relaxed);
        PAR_JOIN[2].fetch_add(pool.jby.load(Ordering::Relaxed), Ordering::Relaxed);
        assert!(
            !pool.jpanicked.load(Ordering::Relaxed),
            "vk-par: a run_parallel share panicked on a worker"
        );
        return;
    }
    pool.epoch.store(seq << 1, Ordering::SeqCst);
    if pool.workers_parked.load(Ordering::SeqCst) != 0 {
        let _g = pool
            .park_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        pool.wake.notify_all();
    }
    f(0, active);
    let mut spins = 0u32;
    while pool.done.load(Ordering::Acquire) < pool.workers {
        if spins < 512 {
            std::hint::spin_loop();
            spins += 1;
        } else {
            let mut g = pool
                .park_lock
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            pool.caller_parked.store(true, Ordering::SeqCst);
            while pool.done.load(Ordering::SeqCst) < pool.workers {
                g = pool
                    .finished
                    .wait(g)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            pool.caller_parked.store(false, Ordering::SeqCst);
            break;
        }
    }
}

#[cfg(test)]
mod pool_tests {
    use std::sync::atomic::AtomicUsize;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    use super::*;

    /// Every index of `0..n` covered once by `f`'s shares (as the release's
    /// fills cut them: `n.div_ceil(nthreads)` each), and the cut `f` saw.
    fn covering(n: usize) -> (Vec<AtomicUsize>, AtomicUsize) {
        (
            (0..n).map(|_| AtomicUsize::new(0)).collect(),
            AtomicUsize::new(0),
        )
    }

    fn share(hits: &[AtomicUsize], cut: &AtomicUsize, tid: usize, nthreads: usize) {
        cut.store(nthreads, Ordering::SeqCst);
        let n = hits.len();
        let step = n.div_ceil(nthreads);
        let lo = (tid * step).min(n);
        let hi = (lo + step).min(n);
        for h in &hits[lo..hi] {
            h.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn all_once(hits: &[AtomicUsize]) -> bool {
        hits.iter().all(|h| h.load(Ordering::SeqCst) == 1)
    }

    /// Run 1670's hang, on the pool alone. "W" (`vk-pipe-submit` in a
    /// release) holds a lock (the submitter's `st`) and calls `run_parallel`.
    /// The "title side" (`sync_heaps`) holds the pool, and its job waits for
    /// that lock (a `sync_pages` job reaching `submitted()`). Before the fix
    /// W waited for the pool forever: here the job's wait is bounded (5 s) so
    /// a failure cannot wedge the pool for the other tests, and the test
    /// fails because W took that long. With the fix W runs its job inline
    /// after `pool_wait()`, every share cut as the pool would cut it.
    #[test]
    fn vk_cpu_pool_a_busy_pool_never_holds_a_caller_that_holds_a_lock() {
        // "W lets go of st": the title side's job may go on.
        let (st_free_tx, st_free_rx) = mpsc::channel::<()>();
        let (in_job_tx, in_job_rx) = mpsc::channel::<()>();
        let title = std::thread::spawn(move || {
            let gave_up = AtomicUsize::new(0);
            // A pool job is `Sync`; the receiver is not.
            let st_free_rx = Mutex::new(st_free_rx);
            run_parallel(2, |tid, _| {
                if tid == 0 {
                    in_job_tx.send(()).unwrap();
                    let rx = st_free_rx.lock().unwrap();
                    if rx.recv_timeout(Duration::from_secs(5)).is_err() {
                        gave_up.fetch_add(1, Ordering::SeqCst);
                    }
                }
            });
            gave_up.load(Ordering::SeqCst)
        });
        // The title side holds the pool, its job waiting for `st`.
        in_job_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("the title side's job started");
        let (before_waited, before_inline, _) = pool_stats();
        let w = std::thread::spawn(move || {
            let st = Mutex::new(());
            let _st = st.lock().unwrap();
            let (hits, cut) = covering(40);
            let t = Instant::now();
            run_parallel(4, |tid, nthreads| share(&hits, &cut, tid, nthreads));
            let took = t.elapsed();
            drop(_st);
            let _ = st_free_tx.send(());
            (took, all_once(&hits), cut.load(Ordering::SeqCst))
        });
        let (took, covered, cut) = w.join().unwrap();
        let gave_up = title.join().unwrap();
        assert_eq!(
            gave_up, 0,
            "the title side's job waited 5 s for st: W sat behind the pool \
             holding it (run 1670's deadlock)"
        );
        assert!(
            took < Duration::from_secs(2),
            "W waited {took:?} for a pool held by a caller waiting on W"
        );
        assert!(covered, "every share of W's job ran exactly once inline");
        // The pool's own cut (W asked for 4; at most workers + 1).
        assert!((2..=4).contains(&cut), "cut {cut}");
        let (waited, inline, _) = pool_stats();
        assert!(
            inline > before_inline || waited > before_waited,
            "W met a busy pool: counted"
        );
    }

    /// A `run_parallel` inside a pool job (on a worker, and on the caller
    /// that holds the pool) runs inline at once; before the fix it waited for
    /// the pool its own caller holds.
    #[test]
    fn vk_cpu_pool_a_nested_call_runs_inline() {
        let outer = AtomicUsize::new(0);
        let inner_ok = AtomicUsize::new(0);
        let (_, inline0, nested0) = pool_stats();
        let t = Instant::now();
        run_parallel(2, |_tid, _| {
            outer.fetch_add(1, Ordering::SeqCst);
            let (hits, cut) = covering(33);
            run_parallel(3, |tid, nthreads| share(&hits, &cut, tid, nthreads));
            if all_once(&hits) {
                inner_ok.fetch_add(1, Ordering::SeqCst);
            }
        });
        assert!(t.elapsed() < Duration::from_secs(5));
        assert_eq!(outer.load(Ordering::SeqCst), 2);
        assert_eq!(inner_ok.load(Ordering::SeqCst), 2);
        // Both nested calls ran inline: at once (nested) when the outer call
        // held the pool, or past the wait if another test's call held it
        // and the outer one ran inline itself.
        let (_, inline, nested) = pool_stats();
        assert!(
            (nested - nested0) + (inline - inline0) >= 2,
            "nested {} inline {}",
            nested - nested0,
            inline - inline0
        );
        // The pool is free again for a plain call.
        let (hits, cut) = covering(17);
        run_parallel(3, |tid, nthreads| share(&hits, &cut, tid, nthreads));
        assert!(all_once(&hits));
    }

    /// vk-record-idle (`VICTORY_VK_PAR_JOIN`): with the switch flipping
    /// between calls (the in-run A/B), from several callers at once (a busy
    /// pool runs inline), every share runs exactly once with the cut the
    /// caller asked, share 0 always on the caller's thread, and slow shares
    /// are waited for (the closure outlives them).
    #[test]
    fn vk_cpu_pool_par_join_every_share_once_share_zero_on_the_caller() {
        let stop = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|sc| {
            sc.spawn(|| {
                let mut on = false;
                while !stop.load(Ordering::Relaxed) {
                    set_par_join(on);
                    on = !on;
                    std::thread::sleep(Duration::from_micros(300));
                }
            });
            let callers: Vec<_> = (0..3)
                .map(|c| {
                    sc.spawn(move || {
                        let me = std::thread::current().id();
                        for i in 0..300usize {
                            let threads = 2 + (i + c) % 7;
                            let (hits, cut) = covering(5 + i % 97);
                            let zero_here = AtomicUsize::new(0);
                            let done = AtomicUsize::new(0);
                            run_parallel(threads, |tid, nthreads| {
                                if tid == 0 && std::thread::current().id() == me {
                                    zero_here.fetch_add(1, Ordering::SeqCst);
                                }
                                if i % 50 == 0 {
                                    std::thread::sleep(Duration::from_micros(200));
                                }
                                share(&hits, &cut, tid, nthreads);
                                done.fetch_add(1, Ordering::SeqCst);
                            });
                            let nt = cut.load(Ordering::SeqCst);
                            assert!(all_once(&hits), "call {i} of caller {c}: every index once");
                            assert_eq!(
                                done.load(Ordering::SeqCst),
                                nt,
                                "every share ran before return"
                            );
                            assert_eq!(
                                zero_here.load(Ordering::SeqCst),
                                1,
                                "share 0 on the caller"
                            );
                        }
                    })
                })
                .collect();
            for h in callers {
                h.join().unwrap();
            }
            stop.store(true, Ordering::Relaxed);
        });
        PAR_JOIN_SET.store(0, Ordering::Relaxed);
        // Both ways once more, alone.
        for on in [true, false, true] {
            set_par_join(on);
            let (hits, cut) = covering(64);
            run_parallel(8, |tid, nthreads| share(&hits, &cut, tid, nthreads));
            assert!(all_once(&hits));
        }
        PAR_JOIN_SET.store(0, Ordering::Relaxed);
    }
}

fn lock_pool(m: &Mutex<SparsePool>) -> MutexGuard<'_, SparsePool> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Whether overflow event `n` (1-based) gets its info line: the first 32, then
/// every 100th. A safety cap: a run makes about 8.
fn log_overflow_event(n: u64) -> bool {
    (1..=32).contains(&n) || n % 100 == 0
}

/// `ring_oldest_epoch` as text: `none` (the ring holds no piece),
/// `uncommitted`, or `[a,b,c]`.
fn epoch_text(e: Option<Option<GpuEpoch>>) -> String {
    match e {
        None => "none".into(),
        Some(None) => "uncommitted".into(),
        Some(Some(GpuEpoch([a, b, c]))) => format!("[{a},{b},{c}]"),
    }
}

/// Where the copies of one release go: the up ring first, a one-off buffer
/// when the ring refuses (a copy is never deferred, the card would read stale
/// bytes).
struct Sink<'a> {
    dev: &'a Device,
    ring: &'a StagingRing,
    carve: carve::Carve,
    copies: Vec<CopyOp>,
    tickets: Vec<Ticket>,
    overflow: Vec<Buf>,
    /// The overflow buffer being filled: its index and bytes used.
    spill: Option<(usize, u64)>,
    spilled: u64,
    err: Option<Error>,
}

impl Sink<'_> {
    /// Reserves `len` bytes of staging (up ring first, overflow buffer on
    /// refusal) for a copy to pool offset `dst`, returning the writable host
    /// pointer. `budget` is the padded size of this piece and every later one
    /// of the same step: what a new overflow buffer must hold.
    fn reserve(&mut self, dst: u64, len: u64, budget: u64) -> Option<*mut u8> {
        if self.err.is_some() || len == 0 {
            return None;
        }
        let took = self.carve.take(self.ring, len, budget, &mut self.tickets);
        if let Some((ptr, src, src_offset)) = took {
            let op = CopyOp {
                src,
                src_offset,
                dst_offset: dst,
                len,
            };
            self.carve.push(&mut self.copies, op);
            return Some(ptr);
        }
        let padded = len.next_multiple_of(ALIGN);
        let fits = matches!(self.spill, Some((i, used)) if used + padded <= self.overflow[i].size);
        if !fits {
            let made = self.dev.buffer(
                budget.max(padded),
                vk::BufferUsageFlags::TRANSFER_SRC,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            );
            match made {
                Ok(b) => {
                    let n = super::hostmem::overflow(b.size);
                    if log_overflow_event(n) {
                        // Process-wide figures (hostmem's), as of the ring's last call.
                        let s = super::hostmem::snapshot();
                        tracing::info!(
                            "release overflow event n={n} buffer_mb={} piece_kb={} budget_mb={} ring_up_in_use_mb={} ring_up_slab_mb={} ring_oldest_epoch={}",
                            b.size >> 20,
                            len >> 10,
                            budget >> 20,
                            s.in_use[0] >> 20,
                            s.slab_bytes[0] >> 20,
                            epoch_text(self.ring.oldest_piece_epoch()),
                        );
                    }
                    self.overflow.push(b);
                    self.spill = Some((self.overflow.len() - 1, 0));
                }
                Err(e) => {
                    self.err = Some(Error::Other(format!(
                        "release: overflow buffer of {} bytes: {e}",
                        budget.max(padded)
                    )));
                    return None;
                }
            }
        }
        let (i, used) = self.spill?;
        let buf = &self.overflow[i];
        // SAFETY: `used + padded <= buf.size`.
        let ptr = unsafe { buf.mapped.add(used as usize) };
        self.copies.push(CopyOp {
            src: buf.buffer,
            src_offset: used,
            dst_offset: dst,
            len,
        });
        self.spill = Some((i, used + padded));
        self.spilled += len;
        Some(ptr)
    }

    /// Copies `src` (staged now) to pool offset `dst`. `budget` is the padded
    /// size of this piece and every later one of the same step: what a new
    /// overflow buffer must hold.
    fn put(&mut self, dst: u64, src: &[u8], budget: u64) {
        let Some(ptr) = self.reserve(dst, src.len() as u64, budget) else {
            return;
        };
        // SAFETY: `ptr` has `src.len()` writable bytes (ring piece or overflow
        // slice we alone hold); `src` is a separate allocation or title page.
        unsafe { victory_mem::fast_copy::copy_fast_wc_nt(ptr, src.as_ptr(), src.len()) };
    }

    /// Gives back what a failed `before` took (nothing was recorded yet).
    fn abort(self) {
        self.ring.cancel(&self.tickets);
        for b in &self.overflow {
            self.dev.free(b);
        }
    }
}

macro_rules! totals {
    ($($f:ident),* $(,)?) => {
        /// [`MemCounters`] summed over every release, for the frame log.
        #[derive(Default)]
        struct Totals { $($f: AtomicU64),* }

        impl Totals {
            fn add(&self, c: &MemCounters) {
                $(self.$f.fetch_add(c.$f, Ordering::Relaxed);)*
            }

            fn get(&self) -> MemCounters {
                MemCounters { $($f: self.$f.load(Ordering::Relaxed)),* }
            }
        }
    };
}

totals!(
    backed_pages,
    filled_bytes,
    pushed_bytes,
    unchanged_bytes,
    refused_runs,
    homeless_writes,
    unmapped_named,
    gone_pages,
    overflow_bytes,
    binds,
);

/// What a flush of the pool's binds sent ([`MemRelease::flush_binds`]).
#[derive(Clone, Copy, Debug, Default)]
struct Flushed {
    /// The value that this release's batch waits for.
    at: Option<u64>,
    /// [`Prepared::binds_sent`] and [`Prepared::binds_last`].
    sent: Option<(u64, BindWhat)>,
    last: Option<u64>,
}

/// Hands a bind to the thread that makes the call, or makes it.
pub type SendBind<'a> = &'a dyn Fn(crate::mem::sparse::BindCall) -> Result<()>;

/// How [`MemRelease::before_opts`] goes about a release.
#[derive(Default)]
pub struct BeforeOpts<'a> {
    /// Wave 50: skips re-hashing `carry.hot` on back-to-back batches in the
    /// same `pump_batches` call whose queue already flushed hot units.
    pub skip_hot: bool,
    /// H29 ([`bind_after_dma_on`]): when the batch's binds hold a remap, they
    /// are not flushed here: the caller sends them with
    /// [`flush_deferred`](MemRelease::flush_deferred) once the release's ring
    /// DMA is on the transfer timeline (see there), before the batch.
    pub defer_remap_flush: bool,
    /// [`bind_early_on`]: the binds go here as soon as they are known.
    pub early: Option<SendBind<'a>>,
    /// The hot runs' hash, begun already ([`hot_early::start`]).
    pub(crate) hot: Option<hot_early::HotTicket>,
    /// The ring DMA has a queue and a timeline of its own, for
    /// [`Prepared::fill_dma`] (`sparse::fill_lane`).
    pub fill_lane: bool,
    /// Called between two steps, with no lock held
    /// (`crate::submit::ring_overlap_on`).
    pub between: Option<&'a mut dyn FnMut()>,
}

/// `VICTORY_VK_BIND_EARLY` (on; `=0` / `off`): with a queue of their own
/// (`device::queues::bind_lane_on`), a release's binds go out as soon as its
/// pages have their backings, ahead of the hashes and copies of its bytes, the
/// release hook and the ring DMA.
///
/// **Why.** A bind takes WDDM over 2 ms with nothing to wait for, and the batch
/// waits for it. Sent last (a remap even after the hook, [`bind_after_dma_on`]),
/// all of that came after the release's work on the CPU instead of beside it.
/// The ring DMA is on another timeline there and never behind the bind.
///
/// **Why it is sound.** Nothing between here and the old place queues a bind:
/// the copies ask the pool only where bytes go, and those answers are the ones
/// that the batch sent now makes true. The copies are recorded into the batch,
/// which waits for the bind as before. The bind's own waits are values that
/// Vulkan or the `vk-qsub` FIFO ahead of it has already, and the submitter's
/// lock is held from there to here.
pub fn bind_early_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| unless_off("VICTORY_VK_BIND_EARLY"))
}

impl MemRelease {
    pub fn new(
        engine: Arc<victory_mem::Engine>,
        staging: Arc<StagingRing>,
        sparse: Arc<Mutex<SparsePool>>,
    ) -> MemRelease {
        if crate::mem::sparse::hold::unmap_stamp_on() {
            engine.pages.set_map_log(true);
        }
        // H30: unpinned ranges are logged from the start (before the title's
        // first descriptor), so a narrowed remap wait never misses one.
        if crate::mem::sparse::sparse_narrow_wait_on() {
            engine.set_unpin_log(true);
        }
        MemRelease {
            engine,
            staging,
            sparse,
            totals: Totals::default(),
            remap_src: Mutex::new(RemapSrc::default()),
            moved: Arc::default(),
            moving: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Every release's [`MemCounters`] added up since this was made: what the
    /// frame log prints (homeless writes, unmapped names, refused runs and
    /// overflow bytes tell a frontend address bug from a core one).
    pub fn counters(&self) -> MemCounters {
        self.totals.get()
    }

    /// The memory engine (used by the watcher thread for proactive streaming
    /// readback of hot card-owned pages once their GPU epoch completes).
    pub fn engine(&self) -> &Arc<victory_mem::Engine> {
        &self.engine
    }

    /// What the card has reached, before a release (the submitter, under its
    /// lock): which held binds may go, and which freed backings are free.
    pub fn note_lanes(&self, l: crate::mem::sparse::hold::Lanes) {
        lock_pool(&self.sparse).note_lanes(l);
    }

    /// Sends the queued binds, if any, in one flush on a slot from `reserve`,
    /// then the held binds that are due in one of their own, for which no batch
    /// waits (`mem::sparse::hold`). `names`: what the release's lists name.
    /// `early`: where the calls go ([`BeforeOpts::early`]).
    ///
    /// The queued ones may go in two: those that wait for no one, then the
    /// others (`mem::sparse::later`).
    fn flush_binds(
        &self,
        dev: &Device,
        names: Names,
        reserve: &mut dyn FnMut() -> TransferSlot,
        early: Option<SendBind>,
    ) -> Result<Flushed> {
        let mut pool = lock_pool(&self.sparse);
        // Binds that leave their page as the batch found it go first
        // (`VICTORY_VK_SPARSE_PRUNE`): a batch left empty is not sent.
        pool.prune();
        // Held binds sent alone and not landed, at a page named now.
        let mut out = Flushed {
            at: Some(pool.flight_wait(names)).filter(|&v| v > 0),
            ..Flushed::default()
        };
        if pool.pending() {
            let alone = pool.alone();
            if pool.splits() && !self.moving.load(Ordering::Relaxed) {
                // (In `send_batch`'s order: the pins, then the unpin log.)
                let pinned: crate::mem::sparse::PageSet = pool
                    .remapped_vas()
                    .filter(|&va| self.engine.pages.pinned(va))
                    .collect();
                let handed = pool.handed();
                stamp_unpinned(&mut pool, &self.engine.take_unpinned(), handed);
                pool.split_waiting(&|va| pinned.contains(&va));
            }
            let mut sent = self.send_batch(dev, &mut pool, reserve, early)?;
            if pool.take_second() {
                sent = self.send_batch(dev, &mut pool, reserve, early)?;
            }
            if !alone {
                pool.rode(sent.0);
                out.at = Some(sent.0);
            }
            (out.sent, out.last) = (Some(sent), Some(sent.0));
        }
        if pool.queue_held(out.sent.is_some()) {
            pool.prune();
            let sent = self.send_batch(dev, &mut pool, reserve, early)?;
            out.sent.get_or_insert(sent);
            out.last = Some(sent.0);
        }
        Ok(out)
    }

    /// Sends the pool's pruned batch: its value and what it was.
    fn send_batch(
        &self,
        dev: &Device,
        pool: &mut SparsePool,
        reserve: &mut dyn FnMut() -> TransferSlot,
        early: Option<SendBind>,
    ) -> Result<(u64, BindWhat)> {
        // H35a: `reserve` is told whether this batch remaps (it waits for
        // the card's readers then); see [`reserving_bind_remap`].
        let slot = {
            let _told = ReservingBind::set(pool.remap_judged());
            reserve()
        };
        // H30 (`sparse::sparse_narrow_wait_on`): the remap waits only for
        // the values that may touch the pages it moves. In this order: the
        // pins first, then the unpin log (an unpin logs its range before its
        // pin goes, under the log's lock: a page seen unpinned here is in
        // the log taken next), then the stamps.
        let narrow = crate::mem::sparse::sparse_narrow_wait_on();
        let moving = self.moving.swap(false, Ordering::Relaxed);
        let pinned = if !narrow {
            None
        } else if moving {
            Some(FullWhy::Moved)
        } else {
            pool.remap_pinned(&|va| self.engine.pages.pinned(va))
                .then_some(FullWhy::Pinned)
        };
        let readers = [slot.readers[0].1, slot.readers[1].1];
        if narrow {
            stamp_unpinned(pool, &self.engine.take_unpinned(), readers);
        }
        // (Not taken: a split batch asks twice.)
        let src = self
            .remap_src
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let w = pool.remap_waits(readers, slot.done, pinned, &|_, was| src.of(was));
        drop(src);
        let call = pool.prepare_flush(&slot, w.full.is_none().then_some(w.wait));
        let what = call.what();
        if let Some(send) = early {
            send(call)?;
        } else if crate::mem::sparse::bind_outbox_on() {
            // `VICTORY_VK_QSUB_BINDS`: the submitter moves it into the
            // `vk-qsub` FIFO, behind every submission `reserve` counted.
            crate::mem::sparse::post_bind(call);
        } else {
            call.call(dev)?;
        }
        Ok((slot.value, what))
    }

    /// H29: the remap binds `before_opts` left queued (`p`'s), sent now in
    /// one flush on the transfer timeline, after whatever the caller put
    /// there since (the release's ring DMA); sets `p.binds_at`. A no-op when
    /// nothing was left. `reserve` as for `before`.
    pub fn flush_deferred(
        &self,
        dev: &Device,
        p: &mut Prepared,
        reserve: &mut dyn FnMut() -> TransferSlot,
    ) -> Result<()> {
        if !p.bind_deferred {
            return Ok(());
        }
        let t_flush = std::time::Instant::now();
        p.bind_deferred = false;
        // Not named by `p`'s lists: a deferred batch is a remap of its own,
        // and `before` asked about the pages in flight.
        let f = self.flush_binds(dev, Names::default(), reserve, None)?;
        p.binds_at = p.binds_at.max(f.at);
        (p.binds_sent, p.binds_last) = (f.sent, f.last);
        BIND_AFTER_DMA[1].fetch_add(1, Ordering::Relaxed);
        rel_sub(11, t_flush.elapsed().as_nanos() as u64);
        Ok(())
    }

    /// Step 1 of the module doc for `lists` (in release order). `reserve`
    /// gives a transfer timeline value; it is called only for binds that are
    /// sent then: the release's own, and held ones behind them.
    pub fn before(
        &self,
        dev: &Device,
        lists: &[&Recorded],
        frame: u32,
        reserve: &mut dyn FnMut() -> TransferSlot,
    ) -> Result<Prepared> {
        self.before_opts(dev, lists, frame, BeforeOpts::default(), reserve)
    }

    /// [`before`](Self::before), the way `opts` says.
    pub fn before_opts(
        &self,
        dev: &Device,
        lists: &[&Recorded],
        frame: u32,
        opts: BeforeOpts,
        reserve: &mut dyn FnMut() -> TransferSlot,
    ) -> Result<Prepared> {
        let BeforeOpts {
            skip_hot,
            defer_remap_flush,
            early,
            hot,
            fill_lane,
            between,
        } = opts;
        let nothing: &mut dyn FnMut() = &mut || {};
        let between = between.unwrap_or(nothing);
        let _t = Meter(&BEFORE_NS, std::time::Instant::now());
        // Wave 28B (`victory_mem::w28b`), read once for this release.
        let w28 = victory_mem::w28b::on();
        let t_w28 = std::time::Instant::now();
        if skip_hot {
            REL_HASH_STATS[4].fetch_add(1, Ordering::Relaxed);
        }
        let engine = &self.engine;
        let named: Vec<Range> = lists.iter().flat_map(|l| l.named.iter().copied()).collect();
        // The same for the pool's binds, which tell broad names apart (if a list
        // has any).
        let exact: Option<Vec<Range>> = lists.iter().any(|l| l.named_exact.is_some()).then(|| {
            (lists.iter())
                .flat_map(|l| l.named_exact.as_ref().unwrap_or(&l.named).iter().copied())
                .collect()
        });
        let weak: Vec<Range> = (lists.iter())
            .flat_map(|l| l.named_weak.iter().copied())
            .collect();
        let names = Names {
            all: &named,
            exact: exact.as_deref().unwrap_or(&named),
            weak: &weak,
        };
        // Weak names first, as names: the take below guarantees only what
        // was named before it. One call for every list, so a range an
        // earlier list already named whole is passed over.
        engine.name_weak_lists(lists.iter().map(|l| l.named_weak.as_slice()));
        let mut plan = {
            let _t = Meter(&BEGIN_NS, std::time::Instant::now());
            // W42-1 (`VICTORY_VK_HOT_PREJUDGE_PAR`): the hot pre-judge hashes
            // on the release's own pool, as the release's hash does below.
            let threads = push_threads();
            let par = |items: usize, f: &(dyn Fn(usize, usize) + Sync)| {
                par_run(w28, threads.min(items).max(1), items, f)
            };
            between();
            let t = std::time::Instant::now();
            // The wait for a hash made ahead is `begin.hot`'s too.
            engine.set_hot_early(hot.and_then(hot_early::HotTicket::finish));
            victory_mem::engine::note_begin_hot(t.elapsed().as_nanos() as u64);
            let plan = engine.begin_submission_opts(frame, &named, skip_hot, Some(&par));
            rel_sub_max(13, t.elapsed().as_nanos() as u64);
            rel_span(13, t);
            plan
        };
        between();
        // The budget's reclaim, before the binds are taken so its zero binds
        // go out in this release and its backings are freed at its epoch.
        let t_reclaim = std::time::Instant::now();
        let pool_free = {
            let pool = lock_pool(&self.sparse);
            pool.bytes().1 + pool.owed_soon_bytes()
        };
        let reclaimed = reclaim_cold(engine, dev, frame, pool_free);
        crate::pace::add_since(crate::pace::P::MemReclaimNs, t_reclaim);
        // Roadmap B3: pushed pages only textures read leave the pool instead
        // (same epoch and binds as the reclaim's), before anything is hashed,
        // armed or copied.
        let bypassed = if tex_sparse_bypass_on() {
            let freed = engine.bypass_texture_pages(&mut plan, frame, tex_sparse_bypass_frames());
            report_tex_sparse_bypass(engine);
            freed
        } else {
            Vec::new()
        };
        note_rebacks(engine, frame, &reclaimed, &plan.back);
        // Live pages out of the pool's thin blocks (`shrink`), and the
        // backings that earlier moves left, their copies done.
        let ended = std::mem::take(&mut *self.moved.lock().unwrap_or_else(PoisonError::into_inner));
        if !ended.is_empty() {
            engine.pages.end_move(&ended);
        }
        let moved = shrink::compact(engine, &self.sparse, dev, frame, &watermarks());
        // H30: this release's freed backings by why, for its flush's
        // remap-source counts (counters only).
        *self
            .remap_src
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = RemapSrc {
            freed: plan.free.iter().map(|&(_, b)| b).collect(),
            reclaim: reclaimed.iter().map(|&(_, b)| b).collect(),
            bypass: bypassed.iter().map(|&(_, b)| b).collect(),
        };
        rel_sub(8, t_reclaim.elapsed().as_nanos() as u64);
        rel_span(8, t_reclaim);
        let mut counters = MemCounters {
            refused_runs: plan.push.refused.len() as u64,
            homeless_writes: plan.homeless.len() as u64,
            unmapped_named: u64::from(plan.unmapped_named),
            ..MemCounters::default()
        };

        // Back the newly named pages (the pool lock is not held below).
        let t_back = std::time::Instant::now();
        // (Looked up before the pool is locked: the table has a lock of its own.)
        let rows = (!plan.back.is_empty() && crate::mem::sparse::rows::on())
            .then(|| crate::mem::sparse::rows::of(&engine.pages, &plan.back));
        let (pool_buffer, backed) = {
            let mut pool = lock_pool(&self.sparse);
            let backed = if plan.back.is_empty() {
                Vec::new()
            } else {
                pool.back_rows(dev, &plan.back, rows.as_deref())?
            };
            (pool.buffer, backed)
        };
        rel_sub(9, t_back.elapsed().as_nanos() as u64);
        rel_span(9, t_back);
        let t_backed = std::time::Instant::now();
        engine.backed_many(&backed);
        rel_sub(10, t_backed.elapsed().as_nanos() as u64);
        counters.backed_pages = backed.len() as u64;
        between();
        // Guards before any byte is read: a CPU write after this point is
        // logged for the next release (module doc).
        let t_arm = std::time::Instant::now();
        // Wave 28B (`victory_mem::w28b`): with no page newly backed, the
        // protect runs on the `vk-arm` helper while the binds and the copy
        // plan are made below; `armed.wait()` comes before any byte is read.
        let mut armed = super::arm_async::arm(&self.engine, &plan, w28);
        // W40-3 (`victory_mem::engine::hot_prejudge_on`): kept hot runs the
        // arm re-armed are pushed after all (their bytes are read below,
        // after the protect); the rest count as unchanged, as the judge
        // would have counted them.
        engine.take_unkept(&mut plan);
        counters.unchanged_bytes += plan.hot_kept.iter().map(|r| u64::from(r.len)).sum::<u64>();
        rel_sub(0, t_arm.elapsed().as_nanos() as u64);
        rel_span(0, t_arm);
        // VICTORY_VK_FINAL_CHECK: the final class's verifier (victory-mem
        // `final_class.rs`), outside the arm's time.
        if (victory_mem::final_class::final_chunks_on() || victory_mem::finals::hooked_on())
            && victory_mem::final_class::final_check_on()
        {
            // It reads the final units' bytes: after the protect.
            armed.wait();
            engine.check_final();
            report_final_violations(engine);
        }

        between();
        // The binds, queued into the pool before any copy target is chosen: a
        // title thread's `map`/`unmap` after `take_binds` waits for the next
        // release, and the pool's own record of what is bound (not the
        // engine's alias list) says where each page's bytes show (Neon top 4).
        // The lists' card-written ranges resolve in the same hold of the page
        // table's lock: a `map` after this is for the next release's binds,
        // and the claim in `after` must not follow it (WP-M13).
        let t_binds = std::time::Instant::now();
        let writes: Vec<Range> = lists
            .iter()
            .flat_map(|l| l.gpu_writes.iter().copied())
            .collect();
        let (binds, claims) = engine.take_binds_resolving(&writes);
        // The slot changes behind those binds (`mem::sparse::hold`), and the
        // pins of the pages they zero. The pins are read before the unpin log
        // is taken, as in `flush_binds`: a page that is not pinned here had
        // its unpin logged, and is stamped below before it may be held.
        let changes: Vec<crate::mem::sparse::hold::Change> = engine
            .pages
            .take_map_log()
            .into_iter()
            .map(|(va, mapped)| crate::mem::sparse::hold::Change {
                va,
                mapped,
                pinned: engine.pages.pinned(va),
            })
            .collect();
        let zero_pinned: crate::mem::sparse::PageSet = binds
            .iter()
            .filter(|b| b.to.is_none() && engine.pages.pinned(b.va))
            .map(|b| b.va)
            .collect();
        let asks = lock_pool(&self.sparse).reach_asks();
        let reach: Vec<u64> = if let Some(asks) = asks {
            (asks.into_iter())
                .chain(binds.iter().filter(|b| b.to.is_some()).map(|b| b.va))
                .filter(|&va| engine.pages.pinned(va))
                .collect()
        } else {
            Vec::new()
        };
        let unpinned = engine.take_unpinned();
        rel_sub(1, t_binds.elapsed().as_nanos() as u64);
        rel_span(1, t_binds);
        if super::copyback::verify_on() {
            armed.wait();
            super::copyback::note_claim_sources(engine, &writes, frame);
        }
        counters.binds = binds.len() as u64;
        let t_prep = std::time::Instant::now();
        // Wave 30: batch all unique pushed-page backing lookups under ONE PageTable lock.
        let mut unique_push_pages: Vec<PhysPage> = Vec::new();
        for run in &plan.push.runs {
            if unique_push_pages.last().copied() != Some(run.page) {
                unique_push_pages.push(run.page);
            }
        }
        let push_backings = engine.pages.backings(&unique_push_pages);
        let push_pages: Vec<(PhysPage, Option<Backing>)> =
            unique_push_pages.into_iter().zip(push_backings).collect();
        // What to copy: each backed page whole, then the push runs. A page
        // with no pool address bound to its backing cannot be copied to: it
        // is left out.
        let mut fill_at = crate::mem::sparse::PageMap::<Backing>::default();
        let (fills, pushes, moves) = {
            let mut pool = lock_pool(&self.sparse);
            let handed = pool.handed();
            stamp_unpinned(&mut pool, &unpinned, handed);
            pool.note_taken(
                (reclaimed.iter().chain(&bypassed).map(|&(_, b)| b))
                    .chain(moved.iter().map(|m| m.from)),
            );
            // (The copies of moved pages are planned for the binds as they are.)
            if moved.is_empty() {
                pool.note_reach(reach.into_iter(), &unpinned);
            }
            pool.bind_release(
                &binds,
                &changes,
                names,
                &|va| zero_pinned.contains(&va),
                frame,
            );
            if pool.held_any() {
                let src = self.remap_src.lock();
                let src = src.unwrap_or_else(PoisonError::into_inner);
                pool.hold_sources(&|was| src.of(was));
            }
            // From the old backing's parking page to the page's address. (One
            // that the title unmapped just now is parked itself.)
            let moves: Vec<vk::BufferCopy> = moved
                .iter()
                .filter_map(|m| {
                    Some(vk::BufferCopy {
                        src_offset: pool.target(m.from)?,
                        dst_offset: pool.target(m.to)?,
                        size: PAGE,
                    })
                })
                .collect();
            self.moving.fetch_or(!moves.is_empty(), Ordering::Relaxed);
            let fills: Vec<(PhysPage, u64)> = backed
                .iter()
                .filter_map(|&(p, b)| pool.target(b).map(|o| (p, o)))
                .collect();
            if fill_lane && fills.len() >= fill_lane::MIN && fill_lane::on() {
                let at = |&(_, b): &(PhysPage, Backing)| pool.target(b).map(|o| (o, b));
                fill_at = backed.iter().filter_map(at).collect();
            }
            let mut pushes: Vec<(PhysRange, u64)> = Vec::with_capacity(plan.push.runs.len());
            let mut k = 0;
            let mut off = None;
            for (i, &run) in plan.push.runs.iter().enumerate() {
                if i == 0 || run.page != plan.push.runs[i - 1].page {
                    if i != 0 {
                        k += 1;
                    }
                    off = push_pages[k].1.and_then(|b| pool.target(b));
                }
                if let Some(off) = off
                    && u64::from(run.offset) + u64::from(run.len) <= PAGE
                {
                    pushes.push((run, off + u64::from(run.offset)));
                }
            }
            (fills, pushes, moves)
        };
        let prep_ns = t_prep.elapsed().as_nanos() as u64;
        // The binds, on their way while the bytes are hashed and copied.
        let (mut flushed, mut early_ns) = (None, 0);
        if early.is_some() {
            let t_flush = std::time::Instant::now();
            flushed = Some(self.flush_binds(dev, names, reserve, early)?);
            early_ns = t_flush.elapsed().as_nanos() as u64;
        }
        between();
        let t_prep2 = std::time::Instant::now();
        // Wave 33: `pushes` is already sorted by `run.page`. When `fills` is
        // empty (99% of submissions), build `pages` and `push_page_idx` in one
        // O(n) pass — zero sort, zero dedup, zero binary_search!
        let (pages, push_page_idx): (Vec<PhysPage>, Vec<usize>) = if fills.is_empty() {
            let mut pages = Vec::with_capacity(push_pages.len());
            let mut idx = Vec::with_capacity(pushes.len());
            for &(run, _) in &pushes {
                if pages.last().copied() != Some(run.page) {
                    pages.push(run.page);
                }
                idx.push(pages.len() - 1);
            }
            (pages, idx)
        } else {
            let mut pages: Vec<PhysPage> = fills
                .iter()
                .map(|f| f.0)
                .chain(pushes.iter().map(|p| p.0.page))
                .collect();
            pages.sort_unstable();
            pages.dedup();
            let idx = pushes
                .iter()
                .map(|&(run, _)| pages.binary_search(&run.page).expect("listed page"))
                .collect();
            (pages, idx)
        };
        let prep_ns = prep_ns + t_prep2.elapsed().as_nanos() as u64;
        rel_sub(6, prep_ns);
        victory_mem::w28b::add(w28, victory_mem::w28b::C_PREP_NS, prep_ns);

        let mut sink = Sink {
            dev,
            ring: &self.staging,
            carve: carve::Carve::new(carve::on()),
            copies: Vec::new(),
            tickets: Vec::new(),
            overflow: Vec::new(),
            spill: None,
            spilled: 0,
            err: None,
        };
        let mut zeros: Vec<u64> = Vec::new();
        // The fills' copies, if they do not go into the prelude.
        let mut fill_ops: Vec<CopyOp> = Vec::new();
        let mut gone = vec![false; pages.len()];
        // Guards before bytes (module doc): the protect of the pushed pages is
        // done before their first byte is read, that of a filled page before
        // that page's (`wait_fresh`, below).
        let t_armed = std::time::Instant::now();
        armed.wait_pushes(pushes.iter().map(|p| p.0.page));
        rel_sub(0, t_armed.elapsed().as_nanos() as u64);
        rel_span(0, t_armed);
        // Wave 33: fused single `with_page_bytes` pass — parallel hash into a
        // reusable TLS scratch buffer (zero 800 KB alloc/zero per sub), batch
        // `judge_prehashed_opt` inside the same closure (`XPageBytes::with`
        // holds no lock during `f`), and copy ONLY the ~5% changed runs
        // directly from `raw_ptrs` with zero second `with_page_bytes` pass!
        let threads = push_threads();
        let n = pushes.len();
        std::thread_local! {
            static PREHASH_SCRATCH: std::cell::RefCell<Vec<Option<victory_mem::guard::PrehashedRun>>> =
                const { std::cell::RefCell::new(Vec::new()) };
            static JUDGED_SCRATCH: std::cell::RefCell<Vec<bool>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        let t_wpb = std::time::Instant::now();
        let (mut fill_ns, mut par_hash_ns) = (0u64, 0u64);
        let mut judge_ns = 0u64;
        let mut copy_ns = 0u64;
        engine.with_page_bytes(&pages, &mut |ptrs| {
            let t_ph = std::time::Instant::now();
            let mut jobs: Vec<(PhysPage, usize, usize)> = Vec::new();
            if threads > 1 && fills.len() >= fill::MIN {
                jobs.reserve(fills.len());
                for (i, &(page, dst)) in fills.iter().enumerate() {
                    let k = pages.binary_search(&page).expect("listed page");
                    match ptrs[k] {
                        Some(p) => {
                            if let Some(dst_ptr) =
                                sink.reserve(dst, PAGE, (fills.len() - i) as u64 * PAGE)
                            {
                                jobs.push((page, p.as_ptr() as usize, dst_ptr as usize));
                            }
                        }
                        None => {
                            gone[k] = true;
                            zeros.push(dst);
                        }
                    }
                }
                // (Its staging, apart from the copies.)
                if crate::list::card_gap::stamping() {
                    use crate::list::card_gap::sub;
                    let now = std::time::Instant::now();
                    sub::note(sub::Sub::MemBefore, "fill.stage", t_ph, now);
                }
            } else {
                for (i, &(page, dst)) in fills.iter().enumerate() {
                    let k = pages.binary_search(&page).expect("listed page");
                    match ptrs[k] {
                        Some(p) => {
                            armed.wait_fresh(page);
                            // SAFETY: `PageBytes::with` gives `PAGE` readable
                            // bytes at `p` for the length of this call.
                            let bytes =
                                unsafe { std::slice::from_raw_parts(p.as_ptr(), PAGE as usize) };
                            sink.put(dst, bytes, (fills.len() - i) as u64 * PAGE);
                        }
                        None => {
                            gone[k] = true;
                            zeros.push(dst);
                        }
                    }
                }
            }
            if !fill_at.is_empty() {
                // (Before the pushes: none of those is joined to a fill.)
                fill_ops = std::mem::take(&mut sink.copies);
            }
            let nf = jobs.len();
            let armed = &armed;
            let guard_ns = AtomicU64::new(0);
            let fill = |share: usize, shares: usize| {
                let step = nf.div_ceil(shares);
                let lo = (share * step).min(nf);
                for &(page, src, dst) in &jobs[lo..(lo + step).min(nf)] {
                    let t = crate::list::card_gap::stamping().then(std::time::Instant::now);
                    armed.wait_fresh(page);
                    if let Some(t) = t {
                        guard_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                    // SAFETY: each `src` is a pinned `PAGE` title page,
                    // each `dst` is a disjoint reserved staging slice.
                    unsafe {
                        victory_mem::fast_copy::copy_fast_wc_nt(
                            dst as *mut u8,
                            src as *const u8,
                            PAGE as usize,
                        );
                    }
                }
            };
            // One more thread past 6 for every 256 KiB copied
            // (`cpu::par_threads`; up to 6: `threads.min(nf)`).
            let fill_threads =
                victory_mem::cpu::par_threads((nf as u64 * PAGE) as usize, COPY_GRAIN, threads)
                    .min(nf);
            let hash_bytes: u64 = pushes.iter().map(|(r, _)| u64::from(r.len)).sum();
            let beside = w28 && nf > 0 && fill::beside(hash_bytes);
            if nf > 0 && !beside {
                par_run(w28, fill_threads, nf, fill);
            }
            fill_ns = t_ph.elapsed().as_nanos() as u64;
            rel_span(14, t_ph);
            let mut runs = || {
                let t_ph = std::time::Instant::now();
                for (k, ptr) in ptrs.iter().enumerate() {
                    if ptr.is_none() {
                        gone[k] = true;
                    }
                }
                // Convert to `usize` so scoped worker threads can read the pinned
                // title page bytes concurrently; every thread joins before this
                // closure returns.
                let raw_ptrs: Vec<usize> = ptrs
                    .iter()
                    .map(|p| p.map_or(0, |nn| nn.as_ptr() as usize))
                    .collect();
                PREHASH_SCRATCH.with(|pre_cell| {
                    JUDGED_SCRATCH.with(|judged_cell| {
                        let mut prehashed = pre_cell.borrow_mut();
                        // Wave 49: grow lazily and never zero `0..n` on the main
                        // thread — `hash_slice` writes every slot in `0..n`
                        // (`None` when `base == 0`, `Some(...)` otherwise).
                        if prehashed.len() < n {
                            prehashed.resize(n, None);
                        }
                        let hash_slice = |lo: usize,
                                          dst_slice: &mut [Option<
                            victory_mem::guard::PrehashedRun,
                        >]| {
                            for (j, slot) in dst_slice.iter_mut().enumerate() {
                                let i = lo + j;
                                let run = pushes[i].0;
                                let base = raw_ptrs[push_page_idx[i]];
                                // Prefetch `i + 2` page index + pointer slot to
                                // hide the indirect lookup miss (48.1% L1M in
                                // #3332 uProf `before_opts`).
                                #[cfg(target_arch = "x86_64")]
                                if let Some(&pi2) = push_page_idx.get(i + 2) {
                                    // SAFETY: hint only; `pi2` is an in-bounds index.
                                    unsafe {
                                        std::arch::x86_64::_mm_prefetch::<
                                            { std::arch::x86_64::_MM_HINT_T0 },
                                        >(
                                            raw_ptrs.as_ptr().add(pi2).cast()
                                        );
                                    }
                                }
                                // The next run's first 512 B loads with T0 so it
                                // hands off seamlessly to `hash_unit_vaes`'s
                                // `[512..4096)` T0 prefetch stream.
                                if let Some(&(next, _)) = pushes.get(i + 1) {
                                    let nb = raw_ptrs[push_page_idx[i + 1]];
                                    if nb != 0 {
                                        // SAFETY: as `bytes` below, for the
                                        // next run (its page is pinned for this
                                        // call and its range was checked).
                                        let nbytes = unsafe {
                                            std::slice::from_raw_parts(
                                                (nb as *const u8).add(next.offset as usize),
                                                (next.len as usize)
                                                    .min(victory_mem::guard::UNIT as usize),
                                            )
                                        };
                                        victory_mem::guard::prefetch_unit_head_t0(nbytes);
                                    }
                                }
                                if base == 0 {
                                    *slot = None;
                                    continue;
                                }
                                // SAFETY: `base` is valid for `PAGE` bytes for the
                                // duration of `with_page_bytes`, and `offset + len <= PAGE`
                                // was checked above.
                                let bytes = unsafe {
                                    std::slice::from_raw_parts(
                                        (base as *const u8).add(run.offset as usize),
                                        run.len as usize,
                                    )
                                };
                                *slot = Some(victory_mem::guard::GuardTable::hash_run(run, bytes));
                            }
                        };
                        if threads > 1
                            && n >= 32
                            && hash_bytes >= victory_mem::engine::p99::par_min_bytes()
                        {
                            let pre_ptr = prehashed.as_mut_ptr() as usize;
                            // `VICTORY_VK_HASH_SPLIT_BYTES` (default on): each
                            // thread takes an equal share of the bytes, not of the
                            // runs (a run is 4 KiB to 64 KiB: by count, one thread
                            // could get most of the bytes and the rest wait).
                            let ends: Vec<u64> = if hash_split_bytes_on() {
                                let mut acc = 0u64;
                                pushes
                                    .iter()
                                    .map(|(r, _)| {
                                        acc += u64::from(r.len);
                                        acc
                                    })
                                    .collect()
                            } else {
                                Vec::new()
                            };
                            // One more thread past 6 for every 512 KiB hashed
                            // (`cpu::par_threads`; up to 6: `threads`).
                            let hash_threads = victory_mem::cpu::par_threads(
                                hash_bytes as usize,
                                HASH_GRAIN,
                                threads,
                            );
                            par_run(w28, hash_threads, n, |tid, nthreads| {
                                let (lo, hi) = if ends.is_empty() {
                                    let step = n.div_ceil(nthreads);
                                    ((tid * step).min(n), ((tid + 1) * step).min(n))
                                } else {
                                    let total = ends[n - 1];
                                    // Every slot of `0..n` is written by exactly
                                    // one share: the first starts at 0, the last
                                    // ends at `n`, and the cuts only go up.
                                    let cut = |t: usize| -> usize {
                                        if t == 0 {
                                            return 0;
                                        }
                                        if t >= nthreads {
                                            return n;
                                        }
                                        let want = total * t as u64 / nthreads as u64;
                                        // The first run that ends past `want`.
                                        ends.partition_point(|&e| e <= want)
                                    };
                                    (cut(tid), cut(tid + 1))
                                };
                                if lo >= hi {
                                    return;
                                }
                                let len = hi - lo;
                                // SAFETY: each `tid` owns the disjoint slice `[lo..lo+len)` of `prehashed`.
                                let dst_slice = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (pre_ptr as *mut Option<victory_mem::guard::PrehashedRun>)
                                            .add(lo),
                                        len,
                                    )
                                };
                                hash_slice(lo, dst_slice);
                            });
                        } else {
                            hash_slice(0, &mut prehashed[..n]);
                        }
                        par_hash_ns = t_ph.elapsed().as_nanos() as u64;
                        rel_span(3, t_ph);

                        let t_judge = std::time::Instant::now();
                        let mut judged = judged_cell.borrow_mut();
                        engine
                            .guards
                            .judge_prehashed_opt(&prehashed[..n], &mut judged);
                        judge_ns = t_judge.elapsed().as_nanos() as u64;
                        rel_span(4, t_judge);

                        let t_copy = std::time::Instant::now();
                        let mut budget: u64 = 0;
                        for (i, &changed) in judged.iter().enumerate() {
                            if prehashed[i].is_none() {
                                continue;
                            }
                            let (run, _) = pushes[i];
                            if changed {
                                counters.pushed_bytes += u64::from(run.len);
                                budget += u64::from(run.len).next_multiple_of(ALIGN);
                            } else {
                                counters.unchanged_bytes += u64::from(run.len);
                            }
                        }
                        REL_HASH_STATS[0].fetch_add(1, Ordering::Relaxed);
                        REL_HASH_STATS[1].fetch_add(n as u64, Ordering::Relaxed);
                        REL_HASH_STATS[2].fetch_add(
                            counters.pushed_bytes + counters.unchanged_bytes,
                            Ordering::Relaxed,
                        );
                        REL_HASH_STATS[3].fetch_add(counters.pushed_bytes, Ordering::Relaxed);
                        if budget > 0 {
                            if threads > 1 && budget >= 256 * 1024 {
                                let mut jobs: Vec<(usize, usize, usize)> = Vec::new();
                                for (i, &changed) in judged.iter().enumerate() {
                                    if !changed {
                                        continue;
                                    }
                                    let (run, dst) = pushes[i];
                                    let base = raw_ptrs[push_page_idx[i]];
                                    if base != 0 {
                                        if let Some(dst_ptr) =
                                            sink.reserve(dst, u64::from(run.len), budget)
                                        {
                                            jobs.push((
                                                base + run.offset as usize,
                                                dst_ptr as usize,
                                                run.len as usize,
                                            ));
                                        }
                                    }
                                    budget -= u64::from(run.len).next_multiple_of(ALIGN);
                                }
                                let nc = jobs.len();
                                if nc > 0 {
                                    // One more thread past 6 for every 256 KiB
                                    // copied (`cpu::par_threads`; up to 6:
                                    // `threads.min(nc)`).
                                    let copy_bytes: usize = jobs.iter().map(|j| j.2).sum();
                                    let copy_threads = victory_mem::cpu::par_threads(
                                        copy_bytes, COPY_GRAIN, threads,
                                    )
                                    .min(nc);
                                    par_run(w28, copy_threads, nc, |tid, nthreads| {
                                        let step = nc.div_ceil(nthreads);
                                        let lo = tid * step;
                                        if lo >= nc {
                                            return;
                                        }
                                        let hi = (lo + step).min(nc);
                                        for &(src, dst, len) in &jobs[lo..hi] {
                                            // SAFETY: `src` is a pinned title page slice,
                                            // `dst` is a disjoint reserved staging slice.
                                            unsafe {
                                                victory_mem::fast_copy::copy_fast_wc_nt(
                                                    dst as *mut u8,
                                                    src as *const u8,
                                                    len,
                                                );
                                            }
                                        }
                                    });
                                }
                            } else {
                                for (i, &changed) in judged.iter().enumerate() {
                                    if !changed {
                                        continue;
                                    }
                                    let (run, dst) = pushes[i];
                                    let base = raw_ptrs[push_page_idx[i]];
                                    if base != 0 {
                                        // SAFETY: `base` is valid for `PAGE` bytes for
                                        // this call and `offset + len <= PAGE` was checked.
                                        let bytes = unsafe {
                                            std::slice::from_raw_parts(
                                                (base as *const u8).add(run.offset as usize),
                                                run.len as usize,
                                            )
                                        };
                                        sink.put(dst, bytes, budget);
                                    }
                                    budget -= u64::from(run.len).next_multiple_of(ALIGN);
                                }
                            }
                        }
                        copy_ns = t_copy.elapsed().as_nanos() as u64;
                        rel_span(5, t_copy);
                    });
                });
            };
            if beside {
                let shares = par_shares(fill_threads, nf);
                let (ran, left) = super::claim_pool::beside(shares, fill, || {
                    runs();
                    std::time::Instant::now()
                });
                note_ran(shares, ran);
                fill_ns += left.elapsed().as_nanos() as u64;
                rel_span(14, left);
            } else {
                runs();
            }
            FILL_GUARD_NS.fetch_add(guard_ns.into_inner(), Ordering::Relaxed);
        });
        armed.wait();
        let wpb_total = t_wpb.elapsed().as_nanos() as u64;
        rel_sub(
            2,
            wpb_total.saturating_sub(fill_ns + par_hash_ns + judge_ns + copy_ns),
        );
        rel_sub(3, par_hash_ns);
        REL_FILL_NS.fetch_add(fill_ns, Ordering::Relaxed);
        rel_sub_max(14, fill_ns);
        rel_sub(4, judge_ns);
        rel_sub(5, copy_ns);
        victory_mem::w28b::add(w28, victory_mem::w28b::C_HASH_NS, par_hash_ns);
        victory_mem::w28b::add(
            w28,
            victory_mem::w28b::C_WPB_NS,
            wpb_total.saturating_sub(fill_ns + par_hash_ns + judge_ns + copy_ns),
        );
        counters.filled_bytes = (fills.len() as u64) * PAGE;
        counters.gone_pages = gone.iter().filter(|g| **g).count() as u64;
        let t_post = std::time::Instant::now();
        counters.overflow_bytes = sink.spilled;
        if let Some(e) = sink.err.take() {
            // The binds are queued in the pool: send them (the next release
            // would, but a copy-back before it must not pick an address the
            // card has not been told about).
            if flushed.is_none() {
                let _ = self.flush_binds(dev, names, reserve, None);
            }
            sink.abort();
            return Err(e);
        }

        let mut fill_dma = Vec::new();
        if !fill_ops.is_empty() {
            let ops: Vec<fill_lane::Fill> = (fill_ops.iter())
                .map(|c| fill_lane::Fill {
                    src: c.src,
                    src_offset: c.src_offset,
                    dst: c.dst_offset,
                    len: c.len,
                })
                .collect();
            match lock_pool(&self.sparse).fill_copies(dev, &ops, &fill_at) {
                Some(c) => fill_dma = c,
                // Into the prelude after all, ahead of the pushes.
                None => {
                    fill_ops.append(&mut sink.copies);
                    sink.copies = fill_ops;
                }
            }
        }

        between();
        // The binds in one flush (the transfer queue is touched only here).
        // H29: a remap batch, when the caller asks, is left queued for its
        // `flush_deferred` (nothing below reads `binds_at`).
        let t_flush = std::time::Instant::now();
        let bind_deferred = flushed.is_none() && defer_remap_flush && {
            let pool = lock_pool(&self.sparse);
            pool.pending() && pool.remap_judged()
        };
        let flushed = if let Some(f) = flushed {
            f
        } else if bind_deferred {
            BIND_AFTER_DMA[0].fetch_add(1, Ordering::Relaxed);
            let v = lock_pool(&self.sparse).flight_wait(names);
            Flushed {
                at: Some(v).filter(|&v| v > 0),
                ..Flushed::default()
            }
        } else {
            match self.flush_binds(dev, names, reserve, None) {
                Ok(f) => f,
                Err(e) => {
                    sink.abort();
                    return Err(e);
                }
            }
        };
        // (In `post` wherever it was: `take_frame_phase_max` takes it out.)
        rel_sub(11, early_ns + t_flush.elapsed().as_nanos() as u64);
        self.totals.add(&counters);

        // The claim audit: CPU-owned, backed pages the lists will claim.
        let audit = (claim_audit_pages() > 0 && !claims.is_empty())
            .then(|| {
                let mut ps: Vec<PhysPage> = claims.iter().map(|r| r.page).collect();
                ps.dedup();
                ps.retain(|p| matches!(engine.owners.owner(*p), victory_mem::Owner::Cpu));
                let pool = lock_pool(&self.sparse);
                let pages: Vec<(PhysPage, u64)> = ps
                    .into_iter()
                    .filter_map(|p| {
                        engine
                            .pages
                            .backing(p)
                            .and_then(|b| pool.target(b))
                            .map(|o| (p, o))
                    })
                    .take(claim_audit_pages())
                    .collect();
                drop(pool);
                if pages.is_empty() {
                    return None;
                }
                let buf = dev
                    .buffer(
                        pages.len() as u64 * PAGE,
                        vk::BufferUsageFlags::TRANSFER_DST,
                        vk::MemoryPropertyFlags::HOST_VISIBLE
                            | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )
                    .ok()?;
                let list: Vec<PhysPage> = pages.iter().map(|p| p.0).collect();
                let mut cpu = vec![0u8; pages.len() * PAGE as usize];
                let mut ok = true;
                engine.with_page_bytes(&list, &mut |ptrs| {
                    for (i, p) in ptrs.iter().enumerate() {
                        match p {
                            // SAFETY: `PAGE` readable bytes for this call.
                            Some(p) => victory_mem::fast_copy::copy_slice_avx2(
                                &mut cpu[i * PAGE as usize..(i + 1) * PAGE as usize],
                                unsafe { std::slice::from_raw_parts(p.as_ptr(), PAGE as usize) },
                            ),
                            None => ok = false,
                        }
                    }
                });
                if !ok {
                    dev.free(&buf);
                    return None;
                }
                Some(ClaimAudit { buf, pages, cpu })
            })
            .flatten();

        // The card's bytes of every CPU-owned, backed page the lists claim
        // (cardbase, main 12-03, run 1248).
        // Not with `VICTORY_VK_NO_CLAIMS=1` (Neon 12-04: run 1302 made a
        // card base every submission for pages that never became card-owned).
        let t_cbase = std::time::Instant::now();
        let dense_opt = victory_mem::engine::dense_opt_on();
        // Wave 14A: the claim's pages once, for the card base here and the
        // claim in `after`.
        let claims_opt = victory_mem::engine::claims_opt_on();
        let claim_pages = (claims_opt && !claims.is_empty() && !no_claims())
            .then(|| victory_mem::engine::claim_pages(&claims));
        let base = (super::cardbase::on() && !claims.is_empty() && !no_claims())
            .then(|| {
                let ps = cbase_cpu_pages(engine, &claims, claim_pages.as_deref());
                // Every page card-owned already (the steady state): no
                // backing look, no pool lock.
                if claims_opt && ps.is_empty() {
                    return None;
                }
                let backings = engine.pages.backings(&ps);
                let pool = lock_pool(&self.sparse);
                let pages: Vec<(PhysPage, u64)> = ps
                    .into_iter()
                    .zip(backings)
                    .filter_map(|(p, b)| b.and_then(|b| pool.target(b)).map(|o| (p, o)))
                    .collect();
                drop(pool);
                super::cardbase::make(dev, pages)
            })
            .flatten();
        let cbase_ns = t_cbase.elapsed().as_nanos() as u64;
        rel_sub(12, cbase_ns);
        W14A_NS[2 + usize::from(!claims_opt)].fetch_add(cbase_ns, Ordering::Relaxed);
        W15B_NS[2 + usize::from(!dense_opt)].fetch_add(cbase_ns, Ordering::Relaxed);
        rel_sub(7, early_ns + t_post.elapsed().as_nanos() as u64);
        victory_mem::w28b::add(w28, victory_mem::w28b::C_RELEASES, 1);
        victory_mem::w28b::add_since(w28, victory_mem::w28b::C_BEFORE_NS, t_w28);
        note_longest_phase();

        Ok(Prepared {
            base,
            binds_at: flushed.at,
            binds_sent: flushed.sent,
            binds_last: flushed.last,
            bind_deferred,
            dirty_textures: plan.dirty_textures,
            counters,
            uploads: Vec::new(),
            wrote: false,
            skip_ring_sync: false,
            queue_idx: 0,
            ring_transfer: false,
            ring_copies: None,
            fill_dma,
            device: dev.device.clone(),
            pool: pool_buffer,
            moves,
            moved_from: moved.iter().map(|m| m.from).collect(),
            copies: sink.copies,
            zeros,
            tickets: sink.tickets,
            overflow: sink.overflow,
            free: plan
                .free
                .into_iter()
                .chain(reclaimed)
                .chain(bypassed)
                .map(|(_, b)| b)
                .chain(ended)
                .collect(),
            claims,
            claim_pages,
            audit,
        })
    }

    /// Records the fills and pushes into `cb` (the release's first command
    /// buffer, before anything else), then one dependency that makes them
    /// visible to every later command.
    /// Whether `record` puts any writes into the command buffer (pushes,
    /// zero fills) or the hook added uploads: then lists on the other
    /// queues read what this release wrote (Neon 12-03, bug B).
    pub fn writes_anything(&self, p: &Prepared) -> bool {
        !p.copies.is_empty()
            || !p.fill_dma.is_empty()
            || !p.zeros.is_empty()
            || !p.moves.is_empty()
            || !p.uploads.is_empty()
            || p.wrote
    }
}

impl Prepared {
    /// Whether `record` reads the card's bytes of pages the lists will write
    /// (the card base, the claim audit): those lists must run after it.
    pub fn reads_card(&self) -> bool {
        self.base.is_some() || self.audit.is_some()
    }

    /// What `record` writes: copies, their KiB, pages zeroed.
    pub(crate) fn pushed(&self) -> [usize; 3] {
        let lane = self
            .fill_dma
            .iter()
            .flat_map(|c| &c.regions)
            .map(|r| r.size);
        let bytes: u64 = self.copies.iter().map(|c| c.len).chain(lane).sum();
        [self.copies.len(), (bytes >> 10) as usize, self.zeros.len()]
    }
}

impl MemRelease {
    pub fn record(&self, dev: &ash::Device, cb: vk::CommandBuffer, p: &Prepared) {
        self.record_copies(dev, cb, p);
        if let Some(b) = &p.base {
            b.record(dev, cb, p.pool);
        }
        // The claim audit's read of the card's bytes: after the pushes, before
        // the lists (they come after this command buffer).
        if let Some(a) = &p.audit {
            let mb = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
            let regions: Vec<vk::BufferCopy> = a
                .pages
                .iter()
                .enumerate()
                .map(|(i, &(_, o))| vk::BufferCopy {
                    src_offset: o,
                    dst_offset: i as u64 * PAGE,
                    size: PAGE,
                })
                .collect();
            let host = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            // SAFETY: recording; the pool and `a.buf` outlive the release
            // (`after` frees `a.buf` at its epoch).
            unsafe {
                dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb));
                dev.cmd_copy_buffer(cb, p.pool, a.buf.buffer, &regions);
                dev.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().memory_barriers(&host),
                );
            }
        }
    }

    fn record_copies(&self, dev: &ash::Device, cb: vk::CommandBuffer, p: &Prepared) {
        if p.copies.is_empty() && p.zeros.is_empty() && p.moves.is_empty() {
            return;
        }
        // Earlier work on the pool's bytes finishes before the first write.
        let before = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE)];
        // SAFETY: `cb` is recording; every buffer named below lives until the
        // release's epoch passes (the pool for good, the sources through the
        // ring's tickets or `Retire`).
        unsafe {
            dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&before));
            if !p.moves.is_empty() {
                // Moved pages first: a push to one of them is newer.
                dev.cmd_copy_buffer(cb, p.pool, p.pool, &p.moves);
                if !p.copies.is_empty() || !p.zeros.is_empty() {
                    let moved = [vk::MemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                        .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
                    let dep = vk::DependencyInfo::default().memory_barriers(&moved);
                    dev.cmd_pipeline_barrier2(cb, &dep);
                }
            }
            for &dst in &p.zeros {
                dev.cmd_fill_buffer(cb, p.pool, dst, PAGE, 0);
            }
            let mut i = 0;
            let mut regions = Vec::new();
            while i < p.copies.len() {
                let src = p.copies[i].src;
                regions.clear();
                while i < p.copies.len() && p.copies[i].src == src {
                    let c = &p.copies[i];
                    regions.push(vk::BufferCopy {
                        src_offset: c.src_offset,
                        dst_offset: c.dst_offset,
                        size: c.len,
                    });
                    i += 1;
                }
                dev.cmd_copy_buffer(cb, src, p.pool, &regions);
            }
        }
        // Everything after sees the new bytes.
        let after = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        // SAFETY: recording command buffer.
        unsafe {
            dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&after))
        };
    }

    /// Step 3 of the module doc, once the release is submitted.
    ///
    /// - `claim_at`: the epoch of the lists' last reserved value (it may still
    ///   be held): `engine.end_submission_runs` claims `before`'s resolved
    ///   `gpu_writes` ([`Prepared::claims`]) from it. A
    ///   claim takes the later epoch, so a list released in several steps may
    ///   call this once per step.
    /// - `commit_at`: the epoch of what was handed to Vulkan in this step
    ///   (never a held value): the ring tickets (`Prepared`'s and its
    ///   `uploads`), the freed backings and the overflow buffers are held until
    ///   it passes.
    pub fn after(
        &self,
        p: Prepared,
        lists: &[&Recorded],
        claim_at: GpuEpoch,
        commit_at: GpuEpoch,
        retire: &Retire,
    ) {
        // The claim follows the binds `before` took (its `claims`), not the
        // page table as it is now.
        let _ = lists;
        // M2: [claims, cardbase, staging commit, closures] ns.
        let t0 = std::time::Instant::now();
        let claims_opt = victory_mem::engine::claims_opt_on();
        let dense_opt = victory_mem::engine::dense_opt_on();
        let mut base_ns = 0u64;
        // `VICTORY_VK_NO_CLAIMS=1` (diagnostic, main 12-03, run 1180): no
        // GPU write is claimed, so nothing is ever copied back over the
        // title's CPU bytes (the card's writes to class B stay on the card).
        if !no_claims() {
            // Only a base whose read was recorded (`MemRelease::record`): an
            // unrecorded one's buffer never gets the card's bytes, and its
            // hashes would be a fresh or a stocked buffer's (`cardbase::Life`).
            debug_assert!(
                p.base.as_ref().is_none_or(|b| b.recorded()),
                "a card base reached `after` without its read recorded"
            );
            match p.base.as_ref().filter(|b| b.recorded()) {
                Some(b) => {
                    let based: Vec<PhysPage> = b.pages.iter().map(|x| x.0).collect();
                    // Pending before the claim: a copy-back after the claim
                    // finds the page waiting, never the title's hashes.
                    let tb = std::time::Instant::now();
                    super::cardbase::register(b);
                    base_ns += tb.elapsed().as_nanos() as u64;
                    self.engine.end_submission_claim(
                        &p.claims,
                        p.claim_pages.as_deref(),
                        claim_at,
                        &based,
                    );
                }
                None => self.engine.end_submission_claim(
                    &p.claims,
                    p.claim_pages.as_deref(),
                    claim_at,
                    &[],
                ),
            }
        }
        let t1 = std::time::Instant::now();
        {
            let k = usize::from(!claims_opt);
            let claim_ns = ns_between(t0, t1).saturating_sub(base_ns);
            W14A_NS[k].fetch_add(claim_ns, Ordering::Relaxed);
            W14A_CALLS[k].fetch_add(1, Ordering::Relaxed);
            let d = usize::from(!dense_opt);
            W15B_NS[d].fetch_add(claim_ns, Ordering::Relaxed);
            let calls = W15B_CALLS[d].fetch_add(1, Ordering::Relaxed) + 1;
            w15b_sample_mem(&self.engine, calls);
        }
        if let Some(b) = p.base.clone().filter(|b| b.recorded()) {
            let engine = self.engine.clone();
            retire.after(
                commit_at,
                Box::new(move || {
                    // The epoch passed: the read landed, and the buffer may
                    // go back to the stock once the last holder drops it
                    // (`cardbase::Life`).
                    b.mark_retired();
                    super::cardbase::settle(&engine, &b);
                    drop(b);
                }),
            );
        }
        if let Some(a) = p.audit {
            let device = p.device.clone();
            retire.after(
                commit_at,
                Box::new(move || {
                    claim_audit_compare(&a);
                    crate::vram::sys_freed(a.buf.memory);
                    // SAFETY: the epoch passed; nothing else holds the buffer.
                    unsafe {
                        device.destroy_buffer(a.buf.buffer, None);
                        device.free_memory(a.buf.memory, None);
                    }
                }),
            );
        }
        let t2 = std::time::Instant::now();
        let mut tickets = p.tickets;
        tickets.extend_from_slice(&p.uploads);
        if !tickets.is_empty() {
            self.staging.commit(&tickets, commit_at);
        }
        let t3 = std::time::Instant::now();
        if !p.moved_from.is_empty() {
            let (moved, from) = (self.moved.clone(), p.moved_from);
            retire.after(
                commit_at,
                Box::new(move || {
                    let mut m = moved.lock().unwrap_or_else(PoisonError::into_inner);
                    m.extend(from);
                }),
            );
        }
        // Not the backings that a held bind leaves on the card for now; some
        // of an earlier release may be free with this one.
        let backings = lock_pool(&self.sparse).settle_free(p.free);
        if !backings.is_empty() {
            let sparse = self.sparse.clone();
            let device = p.device.clone();
            retire.after(
                commit_at,
                Box::new(move || {
                    let mut pool = lock_pool(&sparse);
                    let empty = pool.reclaim_and_take(&backings);
                    // `VICTORY_VK_SPARSE_FREE_UNLOCKED` (on; `=0` off): a
                    // release waits for the pool's lock, and `vkFreeMemory`
                    // takes WDDM milliseconds on a card near its budget.
                    static UNLOCKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    let held = if *UNLOCKED
                        .get_or_init(|| unless_off("VICTORY_VK_SPARSE_FREE_UNLOCKED"))
                    {
                        drop(pool);
                        None
                    } else {
                        Some(pool)
                    };
                    empty.free(&device);
                    drop(held);
                }),
            );
        }
        if !p.overflow.is_empty() {
            let device = p.device;
            let bufs = p.overflow;
            retire.after(
                commit_at,
                Box::new(move || {
                    for b in &bufs {
                        if !b.mapped.is_null() {
                            super::hostmem::host_buf(b.size, false);
                        }
                        crate::vram::sys_freed(b.memory);
                        // SAFETY: the epoch passed, so the card is done with
                        // the buffer; nothing else holds it.
                        unsafe {
                            device.destroy_buffer(b.buffer, None);
                            device.free_memory(b.memory, None);
                        }
                    }
                }),
            );
        }
        let ns = |a: std::time::Instant, b: std::time::Instant| (b - a).as_nanos() as u64;
        let t4 = std::time::Instant::now();
        // The audit's closure is rare and diagnostic: it counts in `base`
        // with the cardbase settle's.
        AFTER_SUB_NS[0].fetch_add(ns(t0, t1).saturating_sub(base_ns), Ordering::Relaxed);
        AFTER_SUB_NS[1].fetch_add(base_ns + ns(t1, t2), Ordering::Relaxed);
        AFTER_SUB_NS[2].fetch_add(ns(t2, t3), Ordering::Relaxed);
        AFTER_SUB_NS[3].fetch_add(ns(t3, t4), Ordering::Relaxed);
    }
}

/// Nanoseconds in `MemRelease::before` and in its `begin_submission` (main
/// 12-04: victory-gpu's ECL meter reads them).
pub static BEFORE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static BEGIN_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Adds the time since its start to its counter when dropped.
struct Meter(&'static std::sync::atomic::AtomicU64, std::time::Instant);

impl Drop for Meter {
    fn drop(&mut self) {
        self.0.fetch_add(
            self.1.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}

/// `VICTORY_VK_NO_CLAIMS=1` (diagnostic, main 12-03, run 1180).
fn no_claims() -> bool {
    static NO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *NO.get_or_init(|| std::env::var("VICTORY_VK_NO_CLAIMS").is_ok_and(|v| v == "1"))
}

/// Tests for [`MemRelease`]. The rig in here (an engine over the pool window,
/// fake title bytes, a recording protector, a staging ring, the one shared
/// sparse pool, test timelines) is `pub(crate)`: `copyback`'s tests use it too.
///
/// Everything here drives the release the way the submitter does (module
/// doc): `before`, then `record` into one command buffer, then `after`. Two
/// stand-ins for what the submitter does, both ordinary in the test:
/// - the release's work "waits on `binds_at`" by a host wait on the transfer
///   timeline before the command buffer is submitted (`Device::once` has no
///   semaphore waits; the data dependency is the same);
/// - epochs are `GpuEpoch([n, 0, 0])` with `n` counting up from 1, handed to
///   `after` after the card has finished the release (the tests wait).
#[cfg(test)]
pub(crate) mod tests {
    mod split_remaps;

    use std::cell::Cell;
    use std::collections::HashMap;
    use std::ptr::NonNull;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{MutexGuard, OnceLock, PoisonError};

    use victory_mem::engine::{PageBytes, Protector};
    use victory_mem::guard::{GuardOp, Protect};
    use victory_mem::{
        ArenaId, Class, Engine, Home, Kind, Owner, PAGE, PhysPage, Producer, SectionId,
    };

    use super::*;
    use crate::list::CmdArena;
    use crate::mem::sparse::{POOL_BASE, POOL_SIZE};
    use crate::mem::staging::Direction;
    use crate::submit::Timeline;
    use crate::testkit::Kit;

    pub(crate) const SECOND: u64 = 1_000_000_000;
    /// The sparse pool's arena (the engine's home for the pool window).
    const ARENA: ArenaId = ArenaId(9);
    /// A ring that never runs out in a test: 1 MiB slabs, four of them.
    pub(crate) const RING: (u64, u32) = (1 << 20, 4);

    // ---- fakes ---------------------------------------------------------------

    /// A step in the order things happened: what the fakes saw, numbered by one
    /// counter they share.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(crate) enum Ev {
        /// The protector was called (`arm`, `end_submission`), with these ops
        /// (possibly none).
        Protect(Vec<GuardOp>),
        /// `PageBytes::with` was asked for these pages.
        Read(Vec<PhysPage>),
    }

    #[derive(Default)]
    pub(crate) struct Events {
        seq: AtomicU64,
        log: Mutex<Vec<(u64, Ev)>>,
    }

    impl Events {
        fn push(&self, e: Ev) {
            let mut log = self.log.lock().unwrap_or_else(PoisonError::into_inner);
            // The number is taken under the lock: log order is number order.
            log.push((self.seq.fetch_add(1, Ordering::SeqCst), e));
        }

        /// Everything since the last call, in order.
        pub(crate) fn take(&self) -> Vec<(u64, Ev)> {
            std::mem::take(&mut *self.log.lock().unwrap_or_else(PoisonError::into_inner))
        }
    }

    /// Title bytes of physical pages, in host buffers (nothing is mapped at a
    /// title address). A page with no buffer is a page whose section is gone.
    /// `with` is the only call that counts as a read; the test's own `put`,
    /// `patch` and `get` don't.
    pub(crate) struct FakeBytes {
        pages: Mutex<HashMap<PhysPage, Box<[u8]>>>,
        events: Arc<Events>,
        /// Runs once, on the next read of any page, before its bytes are
        /// handed out: a title thread's `map`/`unmap` landing in the middle
        /// of a release (the release reads title bytes only through here).
        hook: Mutex<Option<Box<dyn FnOnce() + Send>>>,
        /// Non-zero: a title store of this byte at the start of each page
        /// lands just before the page's write guard does.
        late_store: std::sync::atomic::AtomicU8,
    }

    impl FakeBytes {
        /// Arms the one-shot `hook` (see the field).
        pub(crate) fn on_next_read(&self, f: impl FnOnce() + Send + 'static) {
            *self.hook.lock().unwrap_or_else(PoisonError::into_inner) = Some(Box::new(f));
        }

        pub(crate) fn put(&self, page: PhysPage, bytes: Vec<u8>) {
            assert_eq!(bytes.len() as u64, PAGE);
            self.pages
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(page, bytes.into_boxed_slice());
        }

        /// A CPU write into the page's bytes (the test says to the engine
        /// separately, with `engine.record`, that it happened).
        pub(crate) fn patch(&self, page: PhysPage, offset: usize, bytes: &[u8]) {
            let mut m = self.pages.lock().unwrap_or_else(PoisonError::into_inner);
            m.get_mut(&page).expect("page has bytes")[offset..offset + bytes.len()]
                .copy_from_slice(bytes);
        }

        pub(crate) fn get(&self, page: PhysPage, offset: usize, len: usize) -> Vec<u8> {
            let m = self.pages.lock().unwrap_or_else(PoisonError::into_inner);
            m[&page][offset..offset + len].to_vec()
        }

        /// The section is gone: its pages have no bytes any more.
        pub(crate) fn gone(&self, section: SectionId) {
            self.pages
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .retain(|p, _| p.section != section);
        }
    }

    struct Bytes(Arc<FakeBytes>);

    impl PageBytes for Bytes {
        fn with(&self, pages: &[PhysPage], f: &mut dyn FnMut(&[Option<NonNull<u8>>])) {
            if !pages.is_empty() {
                self.0.events.push(Ev::Read(pages.to_vec()));
                let hook = self
                    .0
                    .hook
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .take();
                if let Some(h) = hook {
                    h();
                }
            }
            let ptrs: Vec<Option<NonNull<u8>>> = {
                let mut m = self.0.pages.lock().unwrap_or_else(PoisonError::into_inner);
                pages
                    .iter()
                    .map(|p| m.get_mut(p).and_then(|b| NonNull::new(b.as_mut_ptr())))
                    .collect()
            };
            f(&ptrs);
        }
    }

    /// A protector that records its calls (and makes the late stores).
    struct Prot(Arc<Events>, Arc<FakeBytes>);

    impl Protector for Prot {
        fn protect(&self, ops: &[GuardOp]) {
            let late = self.1.late_store.load(Ordering::SeqCst);
            if late != 0 && !ops.is_empty() {
                // Slow, so that a reader that does not wait is early.
                std::thread::sleep(std::time::Duration::from_millis(3));
                for o in ops.iter().filter(|o| o.to == Protect::WriteGuard) {
                    self.1.patch(o.page, 0, &[late; 16]);
                }
            }
            self.0.push(Ev::Protect(ops.to_vec()));
        }
    }

    // ---- data ----------------------------------------------------------------

    /// `n` bytes that are never zero, different for different seeds.
    pub(crate) fn pattern(seed: u8, n: usize) -> Vec<u8> {
        (0..n)
            .map(|i| ((i * 7 + usize::from(seed) * 13) % 251 + 1) as u8)
            .collect()
    }

    pub(crate) fn same(got: &[u8], want: &[u8], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        if let Some(i) = got.iter().zip(want).position(|(a, b)| a != b) {
            panic!(
                "{what}: first difference at {i:#x}: got {:#04x}, want {:#04x}",
                got[i], want[i]
            );
        }
    }

    /// A list that names `named` and writes `gpu_writes` (the frontend names
    /// every written range too), with no segments: `before` and `after` read
    /// only `named` and `gpu_writes`.
    pub(crate) fn recorded(named: &[Range], gpu_writes: &[Range]) -> Recorded {
        Recorded {
            segments: vec![],
            clamps: vec![],
            hoisted: None,
            gpu_writes: gpu_writes.to_vec(),
            named: named.iter().chain(gpu_writes).copied().collect(),
            named_exact: None,
            named_weak: vec![],
            staged: vec![],
            counters: Default::default(),
            arena: CmdArena::detached(),
            seq: 0,
            has_rt_build: false,
            reads_rt: false,
        }
    }

    // ---- the rig ---------------------------------------------------------------

    /// One pool for the test binary (its pre-touch takes ~1.5 s).
    fn shared_pool(k: &Kit) -> Arc<Mutex<SparsePool>> {
        static POOL: OnceLock<Arc<Mutex<SparsePool>>> = OnceLock::new();
        POOL.get_or_init(|| {
            Arc::new(Mutex::new(
                SparsePool::new(&k.dev, ARENA).expect("sparse pool"),
            ))
        })
        .clone()
    }

    /// The release tests and the copy-back tests share one pool and one set of
    /// addresses: one test at a time (the lock is held for a `Rig`'s life).
    static SERIAL: Mutex<()> = Mutex::new(());

    /// What one whole release gave back.
    pub(crate) struct Released {
        pub counters: MemCounters,
        pub epoch: GpuEpoch,
    }

    pub(crate) struct Rig {
        pub k: &'static Kit,
        _serial: MutexGuard<'static, ()>,
        pub engine: Arc<Engine>,
        pub bytes: Arc<FakeBytes>,
        pub events: Arc<Events>,
        pub staging: Arc<StagingRing>,
        pub pool: Arc<Mutex<SparsePool>>,
        pub rel: MemRelease,
        pub retire: Retire,
        pub t: Timeline,
        g: Timeline,
        c: Timeline,
        section: SectionId,
        base: u64,
        reserves: Cell<u32>,
        last_bind: Cell<u64>,
        frame: Cell<u32>,
        epoch: Cell<u64>,
    }

    impl Rig {
        /// A fresh engine over the pool window (class B everywhere), its own
        /// 64 KiB-page addresses `va(0..)` (a 1 GiB slot per `slot`, so tests
        /// never share an address in the shared pool) and physical section
        /// `SectionId(100 + slot)`; a ring of `ring` (slab bytes, slabs);
        /// with `guards`, a recording protector.
        pub(crate) fn new(k: &'static Kit, slot: u64, ring: (u64, u32), guards: bool) -> Rig {
            let serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
            let engine = Arc::new(Engine::new(Range::new(POOL_BASE, POOL_SIZE)));
            // The rig's tests are of whole-page claims (their small write
            // ranges stand for a page); W41-2's own turn 4 KiB claims on.
            engine.force_claim_4k(false);
            engine.edit_ranges(|t| {
                t.insert(
                    Range::new(POOL_BASE, POOL_SIZE),
                    Home {
                        class: Class::Section,
                        kind: Kind::CardOnly,
                        arena: ARENA,
                        offset: 0,
                    },
                )
                .unwrap()
            });
            let events = Arc::new(Events::default());
            let bytes = Arc::new(FakeBytes {
                pages: Mutex::new(HashMap::new()),
                events: events.clone(),
                hook: Mutex::new(None),
                late_store: Default::default(),
            });
            engine.set_page_bytes(Box::new(Bytes(bytes.clone())));
            if guards {
                engine.set_protector(Box::new(Prot(events.clone(), bytes.clone())));
            }
            let staging = Arc::new(StagingRing::new(&k.dev, ring.0, ring.1).expect("ring"));
            let pool = shared_pool(k);
            // The hold's own tests turn it on.
            lock_pool(&pool).set_hold(false);
            let rel = MemRelease::new(engine.clone(), staging.clone(), pool.clone());
            Rig {
                k,
                _serial: serial,
                engine,
                bytes,
                events,
                staging,
                pool,
                rel,
                retire: Retire::new(),
                t: Timeline::new(&k.dev).unwrap(),
                g: Timeline::new(&k.dev).unwrap(),
                c: Timeline::new(&k.dev).unwrap(),
                section: SectionId(100 + slot as u32),
                base: POOL_BASE + ((20 + slot) << 30),
                reserves: Cell::new(0),
                last_bind: Cell::new(0),
                frame: Cell::new(0),
                epoch: Cell::new(0),
            }
        }

        /// The title address of this test's virtual page `i`.
        pub(crate) fn va(&self, i: u64) -> u64 {
            self.base + i * PAGE
        }

        /// This test's physical page `n`.
        pub(crate) fn phys(&self, n: u32) -> PhysPage {
            PhysPage {
                section: self.section,
                page: n,
            }
        }

        pub(crate) fn section(&self) -> SectionId {
            self.section
        }

        /// Maps physical page `n` (with `seed`'s bytes as its title bytes) at
        /// virtual page `i`; returns it.
        pub(crate) fn page_at(&self, i: u64, n: u32, seed: u8) -> PhysPage {
            let p = self.phys(n);
            self.bytes.put(p, pattern(seed, PAGE as usize));
            self.engine.map(self.va(i), p);
            p
        }

        /// How many times `reserve` was called.
        pub(crate) fn reserves(&self) -> u32 {
            self.reserves.get()
        }

        /// The value the last `reserve` handed out.
        pub(crate) fn last_bind_value(&self) -> u64 {
            self.last_bind.get()
        }

        /// The host brings the rig's graphics timeline to `v`.
        pub(crate) fn signal_graphics(&self, v: u64) {
            let si = vk::SemaphoreSignalInfo::default()
                .semaphore(self.g.semaphore)
                .value(v);
            // SAFETY: a timeline of ours, signalled upward from the host.
            unsafe { self.k.dev.device.signal_semaphore(&si) }.expect("signal");
        }

        /// What the submitter's reserve gives: the next value on the transfer
        /// timeline, readers at 0 (so a remap never waits in a test).
        pub(crate) fn reserve(&self) -> impl FnMut() -> TransferSlot + '_ {
            move || {
                self.reserves.set(self.reserves.get() + 1);
                let prev = self.last_bind.get();
                let value = prev + 1;
                self.last_bind.set(value);
                TransferSlot {
                    queue: self.k.dev.queues.transfer,
                    semaphore: self.t.semaphore,
                    value,
                    prev,
                    readers: [(self.g.semaphore, 0), (self.c.semaphore, 0)],
                    done: [0, 0],
                    items: None,
                }
            }
        }

        /// Step 1 for `lists`, in a new frame.
        pub(crate) fn before(&self, lists: &[&Recorded]) -> Prepared {
            self.frame.set(self.frame.get() + 1);
            let mut reserve = self.reserve();
            self.rel
                .before(&self.k.dev, lists, self.frame.get(), &mut reserve)
                .expect("before")
        }

        /// Step 2: waits for the binds, records the release's command buffer,
        /// runs it and waits for the card.
        pub(crate) fn submit(&self, p: &Prepared) {
            if let Some(v) = p.binds_at {
                assert!(
                    self.t.wait(&self.k.dev, v, SECOND).unwrap(),
                    "the binds never landed"
                );
            }
            self.k
                .dev
                .once(|cb| self.rel.record(&self.k.dev.device, cb, p))
                .expect("record");
        }

        /// Step 3 at the next epoch.
        pub(crate) fn after(&self, p: Prepared, lists: &[&Recorded]) -> GpuEpoch {
            self.epoch.set(self.epoch.get() + 1);
            let e = GpuEpoch([self.epoch.get(), 0, 0]);
            self.rel.after(p, lists, e, e, &self.retire);
            e
        }

        /// Step 3 with its own epochs: claims at `claim_at`, commits at
        /// `commit_at`.
        pub(crate) fn after_at(
            &self,
            p: Prepared,
            lists: &[&Recorded],
            claim_at: GpuEpoch,
            commit_at: GpuEpoch,
        ) {
            self.rel.after(p, lists, claim_at, commit_at, &self.retire);
        }

        /// All three steps.
        pub(crate) fn release(&self, lists: &[&Recorded]) -> Released {
            let p = self.before(lists);
            self.submit(&p);
            let counters = p.counters;
            let epoch = self.after(p, lists);
            Released { counters, epoch }
        }

        pub(crate) fn pool_buffer(&self) -> vk::Buffer {
            self.pool
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .buffer
        }

        /// The `len` bytes at title address `va`, as the card reads them.
        pub(crate) fn pool_read(&self, va: u64, len: u64) -> Vec<u8> {
            let k = self.k;
            let src = self.pool_buffer();
            let out = k
                .dev
                .buffer(
                    len,
                    vk::BufferUsageFlags::TRANSFER_DST,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )
                .expect("readback buffer");
            k.dev
                .once(|cb| {
                    let region = vk::BufferCopy {
                        src_offset: va - POOL_BASE,
                        dst_offset: 0,
                        size: len,
                    };
                    // SAFETY: both buffers live until `once` has waited.
                    unsafe { k.dev.device.cmd_copy_buffer(cb, src, out.buffer, &[region]) };
                    k.dev.host_read_barrier(cb);
                })
                .expect("read");
            // SAFETY: mapped host-coherent memory of `len` bytes, written above.
            let v = unsafe { std::slice::from_raw_parts(out.mapped, len as usize) }.to_vec();
            k.dev.free(&out);
            v
        }

        /// The card writes `data` at title address `va` (a stand-in for a
        /// shader store; `va` and the length are multiples of 4).
        pub(crate) fn pool_put(&self, va: u64, data: &[u8]) {
            let k = self.k;
            let dst = self.pool_buffer();
            for (i, chunk) in data.chunks(0x1_0000).enumerate() {
                let at = va - POOL_BASE + (i as u64) * 0x1_0000;
                k.dev
                    .once(|cb| {
                        // SAFETY: recording into the kit's one-shot buffer; the
                        // range is backed (the card never writes the zero page).
                        unsafe { k.dev.device.cmd_update_buffer(cb, dst, at, chunk) };
                        k.dev.barrier(cb);
                    })
                    .expect("pool_put");
            }
        }

        /// Runs the retire closures `epoch` has reached.
        pub(crate) fn retire_through(&self, epoch: GpuEpoch) -> usize {
            self.retire.reached(epoch)
        }

        /// Frees what the test made, checks the validation layer.
        pub(crate) fn finish(self) {
            let Rig {
                k,
                engine,
                rel,
                staging,
                retire,
                t,
                g,
                c,
                ..
            } = self;
            // SAFETY: the card is idle before anything below is destroyed.
            unsafe { k.dev.device.device_wait_idle() }.unwrap();
            retire.run_all();
            drop(rel);
            drop(engine);
            for tl in [t, g, c] {
                tl.destroy(&k.dev);
            }
            if let Ok(s) = Arc::try_unwrap(staging) {
                s.destroy(&k.dev);
            }
            k.vvl_check().unwrap();
        }
    }

    // ---- 1: a newly named page ----------------------------------------------

    /// H35a: the bind flush's remap judgement is seen by its `reserve` only
    /// inside the scope, nested scopes restore the outer one, and outside
    /// any it is `None` (the submitter then drains everything).
    #[test]
    fn vk_cpu_h35a_reserving_bind_remap_is_scoped() {
        assert_eq!(super::reserving_bind_remap(), None);
        {
            let _a = super::ReservingBind::set(false);
            assert_eq!(super::reserving_bind_remap(), Some(false));
            {
                let _b = super::ReservingBind::set(true);
                assert_eq!(super::reserving_bind_remap(), Some(true));
            }
            assert_eq!(super::reserving_bind_remap(), Some(false));
        }
        assert_eq!(super::reserving_bind_remap(), None);
    }

    #[test]
    fn vk_gpu_a_newly_named_page_is_backed_bound_and_filled_with_its_bytes() {
        let Some(k) = Kit::for_test() else { return };
        let rig = Rig::new(k, 0, RING, false);
        let want = pattern(1, PAGE as usize);
        let p0 = rig.page_at(0, 0, 1);
        rig.engine.map(rig.va(8), p0); // a second alias of the same page
        let list = recorded(&[Range::new(rig.va(0), 0x40)], &[]);

        let prep = rig.before(&[&list]);
        assert_eq!(rig.reserves(), 1, "one transfer value for the binds");
        assert_eq!(prep.binds_at, Some(rig.last_bind_value()));
        assert_eq!(prep.counters.backed_pages, 1);
        assert_eq!(prep.counters.filled_bytes, PAGE);
        assert_eq!(prep.counters.binds, 2, "one bind per alias");
        assert!(rig.engine.pages.backing(p0).is_some(), "engine.backed");
        assert!(
            rig.staging.counts()[0].0 >= PAGE,
            "the fill is copied into the up ring"
        );

        rig.submit(&prep);
        for i in [0, 8] {
            same(
                &rig.pool_read(rig.va(i), PAGE),
                &want,
                &format!("alias {i} of the backed page"),
            );
        }
        let epoch = rig.after(prep, &[&list]);
        // The ring's tickets were committed at that epoch: recycled by it.
        rig.staging.recycle(epoch);
        assert_eq!(rig.staging.counts()[0].0, 0);
        rig.finish();
    }

    // ---- 2: a later CPU write ----------------------------------------------

    #[test]
    fn vk_gpu_a_later_cpu_write_is_pushed_next_release_without_a_reserve() {
        let Some(k) = Kit::for_test() else { return };
        let rig = Rig::new(k, 1, RING, false);
        let mut want = pattern(2, PAGE as usize);
        let p0 = rig.page_at(0, 0, 2);
        let list = recorded(&[Range::new(rig.va(0), 0x40)], &[]);
        rig.release(&[&list]);
        let reserves = rig.reserves();

        let new = pattern(9, 0x100);
        rig.bytes.patch(p0, 0x2000, &new);
        want[0x2000..0x2100].copy_from_slice(&new);
        rig.engine
            .record(Range::new(rig.va(0) + 0x2000, 0x100), Producer::Hle);
        let prep = rig.before(&[&list]);
        assert_eq!(prep.binds_at, None, "nothing was bound");
        assert_eq!(rig.reserves(), reserves, "no reserve without binds");
        assert_eq!(prep.counters.backed_pages, 0);
        assert_eq!(prep.counters.filled_bytes, 0);
        assert_eq!(prep.counters.binds, 0);
        assert_eq!(prep.counters.pushed_bytes, 0x100);
        rig.submit(&prep);
        same(
            &rig.pool_read(rig.va(0), PAGE),
            &want,
            "page after the push",
        );
        rig.after(prep, &[&list]);
        rig.finish();
    }

    // ---- 3: unchanged whole units are not pushed again -----------------------

    #[test]
    fn vk_gpu_a_run_of_whole_units_that_did_not_change_is_not_pushed_again() {
        let Some(k) = Kit::for_test() else { return };
        let rig = Rig::new(k, 2, RING, false);
        let p0 = rig.page_at(0, 0, 3);
        let list = recorded(&[Range::new(rig.va(0), 0x40)], &[]);
        rig.release(&[&list]);
        // Two whole 4 KiB guard units.
        let run = Range::new(rig.va(0) + 0x3000, 0x2000);

        // First push: new bytes, so the filter lets them through.
        let x = pattern(4, 0x2000);
        rig.bytes.patch(p0, 0x3000, &x);
        rig.engine.record(run, Producer::Hle);
        let r = rig.release(&[&list]);
        assert_eq!(r.counters.pushed_bytes, 0x2000);
        assert_eq!(r.counters.unchanged_bytes, 0);
        same(
            &rig.pool_read(rig.va(0) + 0x3000, 0x2000),
            &x,
            "first push landed",
        );

        // The card's copy changes behind the engine's back; the same bytes
        // written again must not be pushed, so the card keeps its own.
        rig.pool_put(rig.va(0) + 0x3000, &vec![0xAA; 0x2000]);
        rig.engine.record(run, Producer::Hle);
        let r = rig.release(&[&list]);
        assert_eq!(r.counters.pushed_bytes, 0, "unchanged units were pushed");
        assert_eq!(r.counters.unchanged_bytes, 0x2000);
        same(
            &rig.pool_read(rig.va(0) + 0x3000, 0x2000),
            &vec![0xAA; 0x2000],
            "the card's bytes after a dropped push",
        );

        // One byte of the run differs: the whole run goes (and counts as pushed).
        let mut y = x.clone();
        y[0x1010] ^= 0xFF;
        rig.bytes.patch(p0, 0x3000, &y);
        rig.engine.record(run, Producer::Hle);
        let r = rig.release(&[&list]);
        assert_eq!(r.counters.pushed_bytes, 0x2000);
        assert_eq!(r.counters.unchanged_bytes, 0);
        same(
            &rig.pool_read(rig.va(0) + 0x3000, 0x2000),
            &y,
            "a run with one changed unit is pushed whole",
        );
        rig.finish();
    }

    // ---- 4: arm before any byte is read --------------------------------------

    #[test]
    fn vk_gpu_arm_comes_before_any_byte_is_read() {
        let Some(k) = Kit::for_test() else { return };
        let rig = Rig::new(k, 3, RING, true);
        let p0 = rig.page_at(0, 0, 5);
        let list = recorded(&[Range::new(rig.va(0), 0x40)], &[]);

        // A release that fills a newly backed page.
        rig.events.take();
        let prep = rig.before(&[&list]);
        let evs = rig.events.take();
        // (That its bytes are read after its protect:
        // `vk_gpu_p99_a_filled_page_is_read_after_its_own_protect`; the pages
        // may be asked for before.)
        assert!(
            evs.iter().any(|(_, e)| matches!(e, Ev::Protect(ops)
                if ops.iter().any(|o| o.page == p0 && o.to == Protect::WriteGuard))),
            "arm write-guards the newly backed page: {evs:?}"
        );
        assert!(
            evs.iter().any(|(_, e)| matches!(e, Ev::Read(_))),
            "the page's bytes are read: {evs:?}"
        );
        rig.submit(&prep);
        rig.after(prep, &[&list]);
        rig.events.take();

        // A release that pushes a CPU write.
        rig.bytes.patch(p0, 0x40, &pattern(6, 0x80));
        rig.engine
            .record(Range::new(rig.va(0) + 0x40, 0x80), Producer::Hle);
        let prep = rig.before(&[&list]);
        let evs = rig.events.take();
        assert!(
            evs.iter().any(|(_, e)| matches!(e, Ev::Read(_))),
            "the push reads the page's bytes: {evs:?}"
        );
        assert!(
            matches!(evs.first(), Some((_, Ev::Protect(_)))),
            "arm is the first thing: {evs:?}"
        );
        rig.submit(&prep);
        rig.after(prep, &[&list]);
        rig.finish();
    }

    /// Newly backed pages armed on the helper while the release goes on
    /// (`VICTORY_VK_ARM_FRESH_ASYNC`): a store that lands just before a page's
    /// guard is in the bytes the card gets, whether one page is filled or a
    /// burst on the pool's threads. No later release would push it.
    #[test]
    fn vk_gpu_p99_a_filled_page_is_read_after_its_own_protect() {
        let Some(k) = Kit::for_test() else { return };
        let rig = Rig::new(k, 3, RING, true);
        let mut next = 0u32;
        for (round, n) in [(1u8, 1u32), (2, 150), (3, 5), (4, 40)] {
            let first = next;
            next += n;
            for p in first..next {
                rig.page_at(u64::from(p), p, round);
            }
            rig.bytes.late_store.store(0x80 + round, Ordering::SeqCst);
            let named = Range::new(rig.va(u64::from(first)), u64::from(n) * PAGE);
            let list = recorded(&[named], &[]);
            let prep = rig.before(&[&list]);
            assert_eq!(prep.counters.filled_bytes, u64::from(n) * PAGE);
            rig.bytes.late_store.store(0, Ordering::SeqCst);
            rig.submit(&prep);
            rig.after(prep, &[&list]);
            let mut want = pattern(round, 0x100);
            want[..16].fill(0x80 + round);
            for p in first..next {
                let got = rig.pool_read(rig.va(u64::from(p)), 0x100);
                same(&got, &want, &format!("round {round}: page {p}"));
            }
        }
        rig.finish();
        k.vvl_check().unwrap();
    }

    /// Wave 28B: a store fault opens a unit of a backed page; the next
    /// release re-arms it with its protect on the `vk-arm` helper (no page
    /// newly backed), and that protect still comes before the release reads
    /// the page's bytes, both sides of the switch.
    #[test]
    fn vk_gpu_w28b_a_split_arm_protects_before_the_bytes_are_read() {
        let Some(k) = Kit::for_test() else { return };
        let rig = Rig::new(k, 3, RING, true);
        let p0 = rig.page_at(0, 0, 5);
        let list = recorded(&[Range::new(rig.va(0), 0x40)], &[]);
        let prep = rig.before(&[&list]);
        rig.submit(&prep);
        rig.after(prep, &[&list]);
        for (round, on) in [(0u8, true), (1, false), (2, true)] {
            victory_mem::w28b::set_on(on);
            rig.events.take();
            // A title store faults on a unit (a new one each round: never
            // hot) and opens it; its bytes change. Past the card rest, the
            // next push arms it.
            let unit = 1 + u32::from(round);
            let at = (unit * 0x1000 + 8) as usize;
            let hit = rig.engine.on_touch(p0, at as u32, true);
            assert!(
                matches!(hit, victory_mem::guard::Touch::Opened(_)),
                "round {round}: {hit:?}"
            );
            rig.bytes.patch(p0, at, &pattern(7 + round, 0x40));
            std::thread::sleep(std::time::Duration::from_millis(20));
            rig.events.take();
            let prep = rig.before(&[&list]);
            let evs = rig.events.take();
            let protect_at = evs
                .iter()
                .find(|(_, e)| {
                    matches!(e, Ev::Protect(ops) if ops.iter().any(|o| o.page == p0
                        && o.to == Protect::WriteGuard
                        && o.units & (1 << unit) != 0))
                })
                .map(|(at, _)| *at)
                .unwrap_or_else(|| panic!("round {round}: unit {unit} re-armed: {evs:?}"));
            let read_at = evs
                .iter()
                .find(|(_, e)| matches!(e, Ev::Read(_)))
                .map(|(at, _)| *at)
                .unwrap_or_else(|| panic!("round {round}: the push read: {evs:?}"));
            assert!(
                protect_at < read_at,
                "round {round}: read before the re-arm: {evs:?}"
            );
            rig.submit(&prep);
            rig.after(prep, &[&list]);
            assert_eq!(
                rig.pool_read(rig.va(0) + at as u64, 0x40),
                pattern(7 + round, 0x40),
                "round {round}: the store reached the card"
            );
        }
        victory_mem::w28b::set_on(true);
        rig.finish();
    }

    // ---- WP-M15: a page below 4 GiB ------------------------------------------

    /// Rung 0's finding (run 1113): the title's 32-bit heap, a placeholder at
    /// 0x5b030000 (its ring split at 0x5bb30000), is class B like the rest, so a page there is backed,
    /// filled, pushed to and claimed through the pool at offset `va`.
    #[test]
    fn vk_gpu_wp_m15_a_page_below_4_gib_is_backed_filled_pushed_and_claimed() {
        let Some(k) = Kit::for_test() else { return };
        // The rig's addresses are its `base` upward; one of the 32-bit heap's.
        const LOW: u64 = 0x5bb3_0000;
        let mut rig = Rig::new(k, 60, RING, true);
        assert!(
            rig.engine.pages.window().contains(LOW),
            "page table window {:?} does not cover {LOW:#x}",
            rig.engine.pages.window()
        );
        rig.base = LOW;
        let mut want = pattern(5, PAGE as usize);
        let p0 = rig.page_at(0, 0, 5);
        let named = recorded(&[Range::new(rig.va(0), 0x40)], &[]);

        // Named: backed, bound at its own address, filled from the title.
        let prep = rig.before(&[&named]);
        assert_eq!(prep.counters.backed_pages, 1);
        assert_eq!(prep.counters.binds, 1);
        assert_eq!(prep.counters.filled_bytes, PAGE);
        rig.submit(&prep);
        same(&rig.pool_read(rig.va(0), PAGE), &want, "filled");
        rig.after(prep, &[&named]);

        // A CPU write is pushed to it.
        let new = pattern(9, 0x100);
        rig.bytes.patch(p0, 0x2000, &new);
        want[0x2000..0x2100].copy_from_slice(&new);
        rig.engine
            .record(Range::new(rig.va(0) + 0x2000, 0x100), Producer::Hle);
        let prep = rig.before(&[&named]);
        assert_eq!(prep.counters.pushed_bytes, 0x100);
        rig.submit(&prep);
        same(&rig.pool_read(rig.va(0), PAGE), &want, "after the push");
        rig.after(prep, &[&named]);

        // The card writes it: claimed at the epoch.
        let writes = recorded(
            &[Range::new(rig.va(0), 0x40)],
            &[Range::new(rig.va(0) + 0x10, 0x20)],
        );
        let prep = rig.before(&[&writes]);
        rig.submit(&prep);
        let e = rig.after(prep, &[&writes]);
        assert_eq!(rig.engine.owners.owner(p0), Owner::Gpu(e));
        rig.finish();
    }

    // ---- 5: after: claims and the retire queue --------------------------------

    #[test]
    fn vk_gpu_after_claims_the_lists_gpu_writes_at_the_epoch() {
        let Some(k) = Kit::for_test() else { return };
        let rig = Rig::new(k, 4, RING, true);
        let (p0, p1, p2) = (
            rig.page_at(0, 0, 1),
            rig.page_at(1, 1, 2),
            rig.page_at(2, 2, 3),
        );
        // Two lists that write (one page each); a third only names a page.
        let a = recorded(
            &[Range::new(rig.va(0), 0x40)],
            &[Range::new(rig.va(0) + 0x10, 0x20)],
        );
        let b = recorded(&[], &[Range::new(rig.va(1), 0x40)]);
        let c = recorded(&[Range::new(rig.va(2), 0x40)], &[]);
        let lists = [&a, &b, &c];

        let prep = rig.before(&lists);
        for p in [p0, p1, p2] {
            assert_eq!(rig.engine.owners.owner(p), Owner::Cpu, "claimed in before");
        }
        rig.submit(&prep);
        let e = rig.after(prep, &lists);
        assert_eq!(rig.engine.owners.owner(p0), Owner::Gpu(e));
        assert_eq!(rig.engine.owners.owner(p1), Owner::Gpu(e));
        assert_eq!(
            rig.engine.owners.owner(p2),
            Owner::Cpu,
            "only written pages"
        );
        // Claimed pages are no-access through the protector.
        let evs = rig.events.take();
        for p in [p0, p1] {
            let last = evs
                .iter()
                .filter_map(|(_, e)| match e {
                    Ev::Protect(ops) => ops.iter().rev().find(|o| o.page == p),
                    Ev::Read(_) => None,
                })
                .next_back();
            assert_eq!(last.map(|o| o.to), Some(Protect::NoAccess), "{p:?}");
        }
        rig.finish();
    }

    #[test]
    fn vk_gpu_a_dropped_sections_backing_returns_to_the_pool_once_retire_reaches_the_epoch() {
        let Some(k) = Kit::for_test() else { return };
        let rig = Rig::new(k, 5, RING, false);
        let p0 = rig.page_at(0, 0, 7);
        let list = recorded(&[Range::new(rig.va(0), 0x40)], &[]);
        rig.release(&[&list]);
        let b = rig.engine.pages.backing(p0).expect("backed");

        // xmem frees the section; the next release carries its zero bind.
        rig.engine.drop_section(rig.section());
        let none = recorded(&[], &[]);
        let prep = rig.before(&[&none]);
        assert!(prep.binds_at.is_some(), "the zero bind needs a value");
        assert_eq!(prep.counters.binds, 1);
        rig.submit(&prep);
        assert_eq!(
            rig.pool_read(rig.va(0), 64),
            vec![0; 64],
            "the page's address is on the zero page again"
        );
        let e = rig.after(prep, &[&none]);
        assert!(rig.retire.pending() >= 1, "the backing waits in Retire");

        // The pool still holds the backing until every queue passes `e`.
        let probe = PhysPage {
            section: SectionId(900),
            page: 0,
        };
        let take = |rig: &Rig| {
            let mut pool = rig.pool.lock().unwrap_or_else(PoisonError::into_inner);
            let got = pool.back(&rig.k.dev, &[probe]).unwrap()[0].1;
            pool.reclaim(&[got]);
            got
        };
        let before_e = GpuEpoch([e.0[0] - 1, 0, 0]);
        rig.retire_through(before_e);
        assert_ne!(take(&rig), b, "reclaimed before its epoch passed");
        assert!(rig.retire_through(e) >= 1);
        assert_eq!(take(&rig), b, "reclaimed backings go out first");
        rig.finish();
    }

    // ---- 6: sections that are gone ----------------------------------------------

    #[test]
    fn vk_gpu_a_page_whose_section_is_gone_is_filled_with_zero_and_counted() {
        let Some(k) = Kit::for_test() else { return };
        let rig = Rig::new(k, 6, RING, false);

        // Make a dirty backing: a page of another section filled with bytes,
        // then its section dropped and its backing freed through Retire.
        let dirty = PhysPage {
            section: SectionId(500),
            page: 0,
        };
        rig.bytes.put(dirty, pattern(0xAB, PAGE as usize));
        rig.engine.map(rig.va(0), dirty);
        let list = recorded(&[Range::new(rig.va(0), 0x40)], &[]);
        rig.release(&[&list]);
        let dirty_backing = rig.engine.pages.backing(dirty).expect("backed");
        rig.engine.drop_section(SectionId(500));
        let none = recorded(&[], &[]);
        let r = rig.release(&[&none]);
        rig.retire_through(r.epoch);

        // A page whose section has no bytes: it gets that backing and a zero fill.
        let gone = rig.phys(0); // never given bytes
        rig.engine.map(rig.va(4), gone);
        let list = recorded(&[Range::new(rig.va(4), 0x40)], &[]);
        let r = rig.release(&[&list]);
        assert_eq!(
            rig.engine.pages.backing(gone),
            Some(dirty_backing),
            "the pool should hand out the freed (dirty) backing first"
        );
        assert_eq!(r.counters.backed_pages, 1);
        assert_eq!(r.counters.gone_pages, 1);
        same(
            &rig.pool_read(rig.va(4), PAGE),
            &vec![0; PAGE as usize],
            "a gone page's fill",
        );

        // A push whose page's section went away since the write is skipped.
        let live = PhysPage {
            section: SectionId(501),
            page: 0,
        };
        let old = pattern(0xCD, PAGE as usize);
        rig.bytes.put(live, old.clone());
        rig.engine.map(rig.va(8), live);
        let list = recorded(&[Range::new(rig.va(8), 0x40)], &[]);
        rig.release(&[&list]);
        rig.bytes.gone(SectionId(501));
        rig.engine
            .record(Range::new(rig.va(8) + 0x500, 0x100), Producer::Hle);
        let r = rig.release(&[&list]);
        assert_eq!(r.counters.gone_pages, 1);
        assert_eq!(r.counters.pushed_bytes, 0);
        same(
            &rig.pool_read(rig.va(8), PAGE),
            &old,
            "the card's bytes after a skipped push",
        );
        rig.finish();
    }

    /// Wave 14A (`VICTORY_VK_MEM_CLAIMS_OPT`): the card base's pages made
    /// from the claim's pages (`claim_pages`, made once in `before`) are the
    /// ones the old selection made from the runs: distinct, ascending,
    /// CPU-owned. A run of no bytes (never made by the resolvers) is the one
    /// difference: it names no page in `claim_pages`.
    #[test]
    fn vk_cpu_w14a_card_base_pages_match_the_old_selection() {
        let engine = Engine::new(victory_mem::Range::new(POOL_BASE, POOL_SIZE));
        let pg = |page| PhysPage {
            section: SectionId(3),
            page,
        };
        let r = |n, offset, len| PhysRange {
            page: pg(n),
            offset,
            len,
        };
        engine
            .owners
            .note_gpu_write(&[r(2, 0, 4), r(5, 0, 4)], GpuEpoch([1, 0, 0]));
        let claims = vec![
            r(7, 0, 16),
            r(2, 0, 4),
            r(1, 0x100, 4),
            r(5, 0, 4),
            r(1, 0, 4),
            r(9, 0, 0x1_0000),
            r(7, 0x20, 4),
        ];
        let pages = victory_mem::engine::claim_pages(&claims);
        assert_eq!(pages, vec![pg(1), pg(2), pg(5), pg(7), pg(9)]);
        let old = cbase_cpu_pages(&engine, &claims, None);
        let new = cbase_cpu_pages(&engine, &claims, Some(&pages));
        assert_eq!(old, new);
        assert_eq!(new, vec![pg(1), pg(7), pg(9)]);
        // Every page card-owned (the steady state): nothing to read.
        engine.owners.note_gpu_write(&claims, GpuEpoch([2, 0, 0]));
        assert!(cbase_cpu_pages(&engine, &claims, Some(&pages)).is_empty());
        assert!(cbase_cpu_pages(&engine, &claims, None).is_empty());
    }

    /// The 10 s line's `w14a[..]` keeps both sides of the switch apart.
    #[test]
    fn vk_cpu_w14a_report_names_both_sides() {
        let s = take_w14a_report();
        assert!(s.starts_with("w14a[on="), "{s}");
        assert!(s.contains(" claims=") && s.contains(" cbase=") && s.contains(" renew="));
    }

    #[test]
    fn log_overflow_event_logs_the_first_32_then_every_100th() {
        for n in 1..=32 {
            assert!(log_overflow_event(n), "event {n}");
        }
        assert!(!log_overflow_event(33));
        assert!(log_overflow_event(100));
        assert!(!log_overflow_event(101));
        assert!(log_overflow_event(200));
    }

    // ---- 7: a ring too small ------------------------------------------------------

    #[test]
    fn vk_gpu_a_ring_too_small_overflows_into_a_one_off_buffer() {
        let Some(k) = Kit::for_test() else { return };
        // WP-M21: the host-memory counters see the one-off buffer and the
        // ring's slab, and both are off again once the rig is finished.
        let live0 = crate::mem::hostmem::snapshot().host_buf_live;
        let over0 = crate::mem::hostmem::snapshot().overflow_made;
        // One 1 MiB slab, all but 32 KiB of it held (uncommitted): the release's
        // three pages (192 KiB) cannot all go through the ring, however it
        // splits its takes, and each take is within a slab (so `Exhausted`).
        let rig = Rig::new(k, 7, (1 << 20, 1), false);
        let hog = rig
            .staging
            .take(Direction::Up, (1 << 20) - 0x8000, 1)
            .unwrap();
        let wants: Vec<Vec<u8>> = (0..3u8).map(|i| pattern(10 + i, PAGE as usize)).collect();
        for i in 0..3u32 {
            rig.page_at(u64::from(i), i, 10 + i as u8);
        }
        let list = recorded(&[Range::new(rig.va(0), 3 * PAGE)], &[]);

        let prep = rig.before(&[&list]);
        assert_eq!(prep.counters.backed_pages, 3);
        assert!(prep.counters.overflow_bytes > 0, "{:?}", prep.counters);
        let mid = crate::mem::hostmem::snapshot();
        assert_eq!(mid.overflow_made, over0 + 1, "one overflow buffer");
        assert!(mid.host_buf_live >= live0 + (1 << 20) + 3 * PAGE);
        assert!(mid.overflow_largest >= 3 * PAGE);
        rig.submit(&prep);
        for (i, want) in wants.iter().enumerate() {
            same(
                &rig.pool_read(rig.va(i as u64), PAGE),
                want,
                &format!("page {i}"),
            );
        }
        let e = rig.after(prep, &[&list]);
        // The one-off buffer is freed through Retire at the release epoch.
        assert!(rig.retire.pending() >= 1);
        assert_eq!(rig.retire_through(GpuEpoch([e.0[0] - 1, 0, 0])), 0);
        assert!(rig.retire_through(e) >= 1);
        assert_eq!(rig.retire.pending(), 0);
        rig.staging.cancel(&[hog.ticket]);
        rig.finish();
        assert_eq!(
            crate::mem::hostmem::snapshot().host_buf_live,
            live0,
            "every mapped buffer the rig made is off the live count"
        );
    }

    // ---- 10: counters, epochs, unchanged runs ---------------------------------------

    fn plus(a: MemCounters, b: MemCounters) -> MemCounters {
        MemCounters {
            backed_pages: a.backed_pages + b.backed_pages,
            filled_bytes: a.filled_bytes + b.filled_bytes,
            pushed_bytes: a.pushed_bytes + b.pushed_bytes,
            unchanged_bytes: a.unchanged_bytes + b.unchanged_bytes,
            refused_runs: a.refused_runs + b.refused_runs,
            homeless_writes: a.homeless_writes + b.homeless_writes,
            unmapped_named: a.unmapped_named + b.unmapped_named,
            gone_pages: a.gone_pages + b.gone_pages,
            overflow_bytes: a.overflow_bytes + b.overflow_bytes,
            binds: a.binds + b.binds,
        }
    }

    /// WP-M11 (Neon 5.1): `after` used to drop `Prepared::counters`.
    #[test]
    fn vk_gpu_counters_add_up_over_releases() {
        let Some(k) = Kit::for_test() else { return };
        let rig = Rig::new(k, 15, RING, false);
        assert_eq!(rig.rel.counters(), MemCounters::default());
        let p0 = rig.page_at(0, 0, 30);
        let list = recorded(&[Range::new(rig.va(0), 0x40)], &[]);
        let a = rig.release(&[&list]);
        rig.bytes.patch(p0, 0x40, &pattern(31, 0x100));
        rig.engine
            .record(Range::new(rig.va(0) + 0x40, 0x100), Producer::Hle);
        // A write nobody can place: the engine reports it as homeless.
        rig.engine.record(
            Range::new(POOL_BASE + POOL_SIZE + 0x10_0000, 0x10),
            Producer::Hle,
        );
        let b = rig.release(&[&list]);
        assert_eq!(a.counters.backed_pages, 1);
        assert_eq!(a.counters.filled_bytes, PAGE);
        assert_eq!(b.counters.pushed_bytes, 0x100);
        assert_eq!(rig.rel.counters(), plus(a.counters, b.counters));
        rig.finish();
    }

    /// WP-M11 (L4): a list released in steps claims its writes at the epoch of
    /// its last (possibly held) value, and its staging pieces and backings go
    /// at the epoch actually handed over.
    #[test]
    fn vk_gpu_after_claims_at_claim_at_and_commits_at_commit_at() {
        let Some(k) = Kit::for_test() else { return };
        let rig = Rig::new(k, 16, RING, false);
        let p0 = rig.page_at(0, 0, 32);
        let list = recorded(
            &[Range::new(rig.va(0), 0x40)],
            &[Range::new(rig.va(0) + 0x10, 0x20)],
        );
        let prep = rig.before(&[&list]);
        rig.submit(&prep);
        let (claim, commit) = (GpuEpoch([5, 0, 0]), GpuEpoch([2, 0, 0]));
        rig.after_at(prep, &[&list], claim, commit);
        assert_eq!(rig.engine.owners.owner(p0), Owner::Gpu(claim));
        // The ring's pieces wait for `commit`, not for `claim`.
        let held = rig.staging.counts()[0].0;
        assert!(held >= PAGE, "the fill's piece is in flight: {held}");
        rig.staging.recycle(GpuEpoch([1, 0, 0]));
        assert_eq!(rig.staging.counts()[0].0, held, "recycled before commit_at");
        rig.staging.recycle(commit);
        assert_eq!(rig.staging.counts()[0].0, 0, "not recycled at commit_at");
        rig.finish();
    }

    /// WP-M11 (Neon 6.1): an unchanged run takes no ring space at all.
    #[test]
    fn vk_gpu_an_unchanged_run_takes_no_ring_space() {
        let Some(k) = Kit::for_test() else { return };
        let rig = Rig::new(k, 17, RING, false);
        let p0 = rig.page_at(0, 0, 33);
        let list = recorded(&[Range::new(rig.va(0), 0x40)], &[]);
        rig.release(&[&list]);
        rig.staging.recycle(GpuEpoch([u64::MAX; 3]));
        let run = Range::new(rig.va(0) + 0x3000, 0x2000);
        rig.bytes.patch(p0, 0x3000, &pattern(34, 0x2000));
        rig.engine.record(run, Producer::Hle);
        rig.release(&[&list]);
        rig.staging.recycle(GpuEpoch([u64::MAX; 3]));
        // The same bytes again: whole units, unchanged.
        rig.engine.record(run, Producer::Hle);
        let prep = rig.before(&[&list]);
        assert_eq!(prep.counters.unchanged_bytes, 0x2000);
        assert_eq!(prep.counters.pushed_bytes, 0);
        assert_eq!(
            rig.staging.counts()[0].0,
            0,
            "the unchanged run took ring space"
        );
        rig.submit(&prep);
        rig.after(prep, &[&list]);
        rig.finish();
    }

    // ---- 9: a title thread remaps an alias while the release reads ----------------

    /// WP-M11 (Neon top 4): the release read `engine.pages.aliases` before it
    /// took the binds, so an alias remapped in between (here by the page-bytes
    /// hook, which runs while the release reads title bytes) was bound to the
    /// zero page by that release's own binds, and the copy through it wrote
    /// into the zero page that every unbound address shows.
    #[test]
    fn vk_gpu_an_alias_remapped_while_the_release_reads_never_reaches_the_zero_page() {
        let Some(k) = Kit::for_test() else { return };
        let rig = Rig::new(k, 13, RING, false);
        let want = pattern(21, PAGE as usize);
        // Two aliases; the lower one is what a first-alias lookup picks.
        let p0 = rig.page_at(0, 0, 21);
        rig.engine.map(rig.va(8), p0);
        let list = recorded(&[Range::new(rig.va(0), 0x40)], &[]);
        // Another physical page, never named: it has no backing, so mapping
        // it at the lower alias queues a bind of that address to the zero page.
        let other = rig.phys(1);
        let (engine, lower) = (rig.engine.clone(), rig.va(0));
        rig.bytes.on_next_read(move || {
            engine.map(lower, other);
        });
        rig.release(&[&list]);
        // The remap's own bind goes out with the next release.
        let none = recorded(&[], &[]);
        rig.release(&[&none]);

        assert_eq!(rig.engine.pages.phys_at(rig.va(0)), Some(other));
        same(
            &rig.pool_read(rig.va(0), PAGE),
            &vec![0; PAGE as usize],
            "the remapped address shows the zero page",
        );
        // A pre-touched address nothing ever bound: the zero page again.
        same(
            &rig.pool_read(rig.va(64), PAGE),
            &vec![0; PAGE as usize],
            "an unbound address (the zero page itself)",
        );
        same(
            &rig.pool_read(rig.va(8), PAGE),
            &want,
            "the page's bytes at the alias that stayed",
        );
        rig.finish();
    }

    // ---- 8: textures ---------------------------------------------------------------

    #[test]
    fn vk_gpu_dirty_textures_come_through_from_the_plan() {
        let Some(k) = Kit::for_test() else { return };
        let rig = Rig::new(k, 8, RING, false);
        let p0 = rig.page_at(0, 0, 8);
        let list = recorded(&[Range::new(rig.va(0), 0x40)], &[]);
        rig.release(&[&list]);

        // One texture over the bytes about to be written, one elsewhere.
        rig.engine
            .textures
            .watch(TextureId(7), Range::new(rig.va(0) + 0x1000, 0x4000));
        rig.engine
            .textures
            .watch(TextureId(8), Range::new(rig.va(0) + 0x8000, 0x1000));
        rig.bytes.patch(p0, 0x2000, &pattern(9, 0x100));
        let written = Range::new(rig.va(0) + 0x2000, 0x100);
        rig.engine.record(written, Producer::Hle);

        let prep = rig.before(&[&list]);
        let hit: Vec<_> = prep
            .dirty_textures
            .iter()
            .filter(|(t, _)| *t == TextureId(7))
            .collect();
        assert_eq!(hit.len(), 1, "{:?}", prep.dirty_textures);
        assert!(
            hit[0].1.start <= written.start && hit[0].1.end >= written.end,
            "{:?} does not cover {written:?}",
            hit[0].1
        );
        assert!(
            prep.dirty_textures.iter().all(|(t, _)| *t != TextureId(8)),
            "a texture the write did not touch: {:?}",
            prep.dirty_textures
        );
        rig.submit(&prep);
        rig.after(prep, &[&list]);
        rig.finish();
    }

    // ---- H29 ---------------------------------------------------------------

    impl Rig {
        /// [`Rig::before`] with `before_opts`' `defer_remap_flush`.
        fn before_deferring(&self, lists: &[&Recorded]) -> Prepared {
            self.frame.set(self.frame.get() + 1);
            let mut reserve = self.reserve();
            self.rel
                .before_opts(
                    &self.k.dev,
                    lists,
                    self.frame.get(),
                    BeforeOpts {
                        defer_remap_flush: true,
                        ..BeforeOpts::default()
                    },
                    &mut reserve,
                )
                .expect("before")
        }
    }

    /// H29 (`bind_after_dma_on`): a batch with no remap is flushed inside
    /// `before` even when deferring is asked; a remap batch is left queued
    /// (no transfer value taken) until `flush_deferred`, which sends it, sets
    /// `binds_at`, and the page then shows its new bytes at the remapped
    /// address.
    #[test]
    fn vk_gpu_h29_a_remap_bind_waits_for_flush_deferred_and_lands() {
        let Some(k) = Kit::for_test() else { return };
        let rig = Rig::new(k, 52, RING, false);
        // The pool is the test binary's: a release of nothing first sends
        // whatever an earlier test left queued in it.
        let warm = rig.before(&[]);
        rig.submit(&warm);
        rig.after(warm, &[]);
        rig.page_at(0, 0, 1);
        let list = recorded(&[Range::new(rig.va(0), 0x40)], &[]);

        // A fresh backing: not a remap, flushed at once.
        let prep = rig.before_deferring(&[&list]);
        assert!(!prep.bind_deferred, "no remap: nothing deferred");
        assert_eq!(prep.binds_at, Some(rig.last_bind_value()));
        rig.submit(&prep);
        rig.after(prep, &[&list]);
        same(
            &rig.pool_read(rig.va(0), PAGE),
            &pattern(1, PAGE as usize),
            "p0",
        );

        // The title maps another page at the same address: its bind moves
        // the address off p0's backing (a remap).
        let p1 = rig.phys(1);
        rig.bytes.put(p1, pattern(2, PAGE as usize));
        rig.engine.map(rig.va(0), p1);
        let reserves = rig.reserves();
        let mut prep = rig.before_deferring(&[&list]);
        assert!(prep.bind_deferred, "a remap batch is left for the flush");
        assert_eq!(prep.binds_at, None);
        assert_eq!(rig.reserves(), reserves, "no transfer value taken yet");
        {
            let pool = rig.pool.lock().unwrap_or_else(PoisonError::into_inner);
            assert!(pool.pending() && pool.remap_judged(), "still queued");
        }
        let mut reserve = rig.reserve();
        rig.rel
            .flush_deferred(&k.dev, &mut prep, &mut reserve)
            .expect("flush");
        drop(reserve);
        assert!(!prep.bind_deferred);
        assert_eq!(prep.binds_at, Some(rig.last_bind_value()));
        assert_eq!(rig.reserves(), reserves + 1, "one value for the binds");
        // A second call is a no-op.
        let mut reserve = rig.reserve();
        rig.rel
            .flush_deferred(&k.dev, &mut prep, &mut reserve)
            .expect("flush");
        drop(reserve);
        assert_eq!(rig.reserves(), reserves + 1);
        rig.submit(&prep);
        rig.after(prep, &[&list]);
        same(
            &rig.pool_read(rig.va(0), PAGE),
            &pattern(2, PAGE as usize),
            "p1 at va 0",
        );
        rig.finish();
    }

    #[test]
    fn vk_cpu_the_longest_phase_of_a_release_is_named() {
        let mut ns = [1u64; 15];
        ns[3] = 20;
        assert_eq!(longest_phase(ns), ("hash", 20));
        // `post` holds the bind flush.
        (ns[7], ns[11]) = (31, 30);
        assert_eq!(longest_phase(ns), ("flush", 30));
        ns[11] = 2;
        assert_eq!(longest_phase(ns), ("post", 31));
        ns[13] = 40;
        assert_eq!(longest_phase(ns), ("begin", 40));
    }

    #[test]
    fn vk_cpu_the_pool_takes_idle_pages_back_before_it_grows_into_free_room() {
        let early = parse_early(None, None);
        assert_eq!(early, Some((0.8, 600)));
        let rule = |fill, early| reclaim_rule(fill, 0.9, early, 30, 0.84);
        assert_eq!(rule(0.7, early), None, "room for all");
        assert_eq!(rule(0.8, early), None);
        // Between the lines only what nothing has named for long.
        let (frames, target) = rule(0.85, early).unwrap();
        assert_eq!(frames, 600);
        assert!((target - 0.79).abs() < 1e-9);
        assert_eq!(rule(0.91, early), Some((30, 0.84)), "as before");
        assert_eq!(rule(0.85, None), None, "off");
        assert_eq!(rule(0.91, None), Some((30, 0.84)));
        assert_eq!(parse_early(Some("off"), None), None);
        assert_eq!(parse_early(Some("0"), None), None);
        assert_eq!(parse_early(Some("75"), Some("300")), Some((0.75, 300)));
        // A cold age over the early one stays.
        let (frames, _) = reclaim_rule(0.85, 0.9, early, 900, 0.84).unwrap();
        assert_eq!(frames, 900);
    }

    /// H29 (`reclaim_chunk`): a kept scan goes a chunk at a time, only with a
    /// release whose binds hold a remap or when the free list is low; each
    /// chunk is checked cold again; a scan too old is dropped.
    #[test]
    fn vk_cpu_h29_reclaim_chunk_rides_remaps_and_drops_stale_scans() {
        const A: u64 = 1 << 34;
        let e = Engine::new(Range::new(A, 1 << 30));
        e.edit_ranges(|t| {
            t.insert(
                Range::new(A, 1 << 30),
                Home {
                    class: Class::Section,
                    kind: Kind::CardOnly,
                    arena: ARENA,
                    offset: 0,
                },
            )
            .unwrap()
        });
        let pg = |n: u32| PhysPage {
            section: SectionId(900),
            page: n,
        };
        for n in 0..8u32 {
            e.map(A + u64::from(n) * PAGE, pg(n));
        }
        let plan = e.begin_submission(1, &[Range::new(A, 8 * PAGE)]);
        assert_eq!(plan.back.len(), 8);
        for n in 0..8u32 {
            e.backed(pg(n), Backing { block: 0, page: n });
        }
        e.take_binds();
        assert!(!e.remap_queued());
        // Page 7 is named again at frame 95: not cold at 100 any more.
        let _ = e.begin_submission(95, &[Range::new(A + 7 * PAGE, 4)]);
        e.take_binds();

        let trigger = 128u64 << 20;
        let stop = 2 * trigger;
        let cold = e.pages.cold(100, 30, 8);
        assert_eq!(cold.len(), 7, "pages 0-6 are cold");
        {
            let mut c = lock_chunk_cache();
            c.pages = cold.into();
            c.frame = 100;
            c.frames = 30;
        }
        // No remap queued, free list not low: the release is not the one.
        assert_eq!(
            reclaim_chunk(&e, 100, 30, trigger, trigger, stop, 3),
            Some(vec![])
        );
        assert_eq!(lock_chunk_cache().pages.len(), 7);
        // Low free list: a chunk goes anyway, under the whole reserve when no
        // batch waits for its zero binds.
        let held = crate::mem::sparse::hold::sparse_hold_on();
        let low = if held { trigger - PAGE } else { trigger / 8 };
        let got = reclaim_chunk(&e, 100, 30, low, trigger, stop, 3).expect("kept");
        assert_eq!(got.len(), 3);
        // Its zero binds are remaps: the next chunk rides them.
        assert!(e.remap_queued());
        let got = reclaim_chunk(&e, 101, 30, trigger, trigger, stop, 3).expect("kept");
        assert_eq!(got.len(), 3);
        let binds = e.take_binds();
        assert_eq!(
            binds.iter().filter(|b| b.to.is_none()).count(),
            6,
            "a zero bind per reclaimed page"
        );
        assert!(!e.remap_queued(), "the take clears it");
        // Page 6, named meanwhile, is not reclaimed from the kept list.
        let _ = e.begin_submission(102, &[Range::new(A + 6 * PAGE, 4)]);
        let got = reclaim_chunk(&e, 102, 30, trigger / 8, trigger, stop, 3).expect("kept");
        assert!(got.is_empty(), "page 6 is not cold now: {got:?}");
        assert!(lock_chunk_cache().pages.is_empty());
        assert_eq!(
            reclaim_chunk(&e, 103, 30, 0, trigger, stop, 3),
            None,
            "nothing kept"
        );
        // A scan too old (or a full free list) is dropped.
        {
            let mut c = lock_chunk_cache();
            c.pages = vec![pg(0)].into();
            c.frame = 103;
        }
        assert_eq!(
            reclaim_chunk(&e, 103 + CHUNK_MAX_FRAMES + 1, 30, 0, trigger, stop, 3),
            None
        );
        assert!(lock_chunk_cache().pages.is_empty());
        {
            let mut c = lock_chunk_cache();
            c.pages = vec![pg(0)].into();
            c.frame = 103;
        }
        assert_eq!(reclaim_chunk(&e, 104, 30, stop, trigger, stop, 3), None);
        assert!(lock_chunk_cache().pages.is_empty());
    }

    #[test]
    fn vk_cpu_tight_vram_reclaim_hysteresis_and_headroom() {
        const MB: u64 = 1 << 20;
        let reserve = 128 * MB;
        let max_pages = ((512 * MB) / PAGE) as usize;

        // 16 GB+ (!tight, !pressure_drain): unchanged baseline behavior.
        let p = reclaim_plan(reserve, max_pages, 30, 128, 64 * MB, false, false);
        assert_eq!(p.trigger, 128 * MB);
        assert_eq!(p.cap, 256 * MB);
        assert_eq!(p.chunk, 128);
        assert_eq!(p.min_bytes, 0);
        assert_eq!(p.interval_ms, 250);

        // Tight VRAM normal reclaim: 256 MiB headroom above reserve, 128 MiB min
        // ask, calmer 500 ms interval when free list is 32..128 MiB.
        let p = reclaim_plan(reserve, max_pages, 30, 128, 64 * MB, true, false);
        assert_eq!(p.trigger, 128 * MB);
        assert_eq!(p.cap, 384 * MB);
        assert_eq!(p.min_bytes, 128 * MB);
        assert_eq!(p.interval_ms, 500);
        assert_eq!(p.chunk, 128);

        // Tight VRAM pressure drain with healthy free list (>= 128 MiB):
        // cap > trigger (256 MiB hysteresis band), 1000 ms interval, 128p chunk
        // (no 512p mem_before spikes!).
        let p = reclaim_plan(reserve, max_pages, 30, 128, 200 * MB, true, true);
        assert_eq!(p.trigger, 512 * MB);
        assert_eq!(p.cap, 768 * MB);
        assert_eq!(p.frames, 120);
        assert_eq!(p.chunk, 128);
        assert_eq!(p.interval_ms, 1000);

        // Tight VRAM emergency (< 32 MiB free) under pressure drain: stays fast
        // at 250 ms and caps chunk at 256p (still half of old 512p spike).
        let p = reclaim_plan(reserve, max_pages, 30, 128, 16 * MB, true, true);
        assert_eq!(p.interval_ms, 250);
        assert_eq!(p.chunk, 256);
        assert_eq!(p.frames, 30);

        // Scan cooldowns under tight VRAM: healthy free list rests 1000 ms
        // (or 2000 ms if scan found little), emergency <32 MiB stays 250 ms.
        let batch_128m = ((128 * MB) / PAGE) as usize;
        assert_eq!(
            reclaim_scan_rest_ms(batch_128m, 4096, true, true, 200 * MB, reserve),
            1000
        );
        assert_eq!(
            reclaim_scan_rest_ms(64, 4096, true, true, 200 * MB, reserve),
            2000
        );
        assert_eq!(
            reclaim_scan_rest_ms(batch_128m, 4096, true, true, 64 * MB, reserve),
            1000
        );
        assert_eq!(
            reclaim_scan_rest_ms(1200, 4096, true, true, 64 * MB, reserve),
            500
        );
        assert_eq!(
            reclaim_scan_rest_ms(batch_128m, 4096, true, true, 16 * MB, reserve),
            250
        );
        assert_eq!(
            reclaim_scan_rest_ms(batch_128m, 4096, true, false, 200 * MB, reserve),
            250
        );
    }

    /// `mem::sparse::hold` through the release: a dropped section's zero bind
    /// is held (its release sends no bind and waits for none), the backing is
    /// not handed out while an address shows it, the bind goes alone once its
    /// readers are done and it is old enough, and only its landing frees the
    /// backing.
    #[test]
    fn vk_gpu_a_dropped_sections_zero_bind_is_held_and_its_backing_owed() {
        use crate::mem::sparse::hold::{Lanes, sparse_hold_on};
        let Some(k) = Kit::for_test() else { return };
        if !sparse_hold_on() {
            return;
        }
        let rig = Rig::new(k, 31, RING, false);
        lock_pool(&rig.pool).set_hold(true);
        let p0 = rig.page_at(0, 0, 9);
        let list = recorded(&[Range::new(rig.va(0), 0x40)], &[]);
        rig.release(&[&list]);
        let b = rig.engine.pages.backing(p0).expect("backed");
        // Named by graphics value 3, and read through a descriptor by work up
        // to 5: known only from the log of its unpin.
        rig.rel.stamp_given(0, 3, None, &[&list], [3, 0]);
        let view = Range::new(rig.va(0), 0x40);
        rig.engine.pin(view);
        rig.rel.stamp_given(0, 5, None, &[], [5, 0]);
        rig.engine.unpin(view);
        rig.engine.drop_section(rig.section());
        let none = recorded(&[], &[]);
        let sent = rig.reserves();
        let prep = rig.before(&[&none]);
        assert_eq!((prep.binds_at, prep.binds_sent), (None, None));
        assert_eq!(rig.reserves(), sent, "no transfer value taken");
        rig.submit(&prep);
        let e = rig.after(prep, &[&none]);
        rig.retire_through(e);
        let free = |b: Backing| {
            let mut pool = lock_pool(&rig.pool);
            let n = (pool.bytes().1 / PAGE) as u32;
            let probe: Vec<PhysPage> = (0..n).map(|i| rig.phys(1000 + i)).collect();
            let got: Vec<Backing> = pool
                .back(&k.dev, &probe)
                .unwrap()
                .into_iter()
                .map(|(_, b)| b)
                .collect();
            pool.reclaim(&got);
            got.contains(&b)
        };
        assert!(!free(b), "an address shows it still");
        same(
            &rig.pool_read(rig.va(0), 64),
            &pattern(9, 64),
            "the old bytes until the bind lands",
        );
        // Its reader is not done: held, however old.
        let lanes = |done: u64, binds_done: u64| {
            rig.rel.note_lanes(Lanes {
                done: [done, 0],
                binds_done,
                ..Lanes::default()
            })
        };
        let landed = rig.last_bind_value();
        lanes(4, landed);
        for _ in 0..12 {
            rig.release(&[&none]);
        }
        assert_eq!(rig.reserves(), sent);
        // Done: it goes, and the batch does not wait for it.
        lanes(5, landed);
        let prep = rig.before(&[&none]);
        assert_eq!(rig.reserves(), sent + 1);
        assert_eq!(prep.binds_at, None, "nobody waits");
        let (v, what) = prep.binds_sent.expect("sent alone");
        assert_eq!(what, crate::mem::sparse::BindWhat::Held);
        rig.submit(&prep);
        let e = rig.after(prep, &[&none]);
        rig.retire_through(e);
        assert!(!free(b), "not known to have landed");
        assert!(rig.t.wait(&k.dev, v, SECOND).unwrap());
        same(&rig.pool_read(rig.va(0), 64), &[0; 64], "the zero page");
        lanes(5, v);
        let e = rig.release(&[&none]).epoch;
        rig.retire_through(e);
        assert!(free(b), "landed: free");
        lock_pool(&rig.pool).set_hold(false);
        rig.finish();
    }

    /// `VICTORY_VK_SPARSE_HOLD_SPLIT` and `VICTORY_VK_BIND_EARLY` on the card:
    /// a needed bind takes no held page with it and never waits for one, not
    /// even while a held page's reader runs; the held ones follow in short
    /// flushes, one a frame, for which no batch waits.
    #[test]
    fn vk_gpu_a_needed_bind_never_carries_or_waits_for_held_ones() {
        use crate::mem::sparse::BindWhat;
        use crate::mem::sparse::hold::{Lanes, sparse_hold_on};
        let Some(k) = Kit::for_test() else { return };
        if !sparse_hold_on() {
            return;
        }
        let rig = Rig::new(k, 53, RING, false);
        lock_pool(&rig.pool).set_hold(true);
        lock_pool(&rig.pool).set_hold_split(true);
        // 300 pages that will go, each a run of its own, and those that stay
        // or come later between them.
        const GONE: u64 = 300;
        let gone = SectionId(9153);
        for i in 0..GONE {
            let p = PhysPage {
                section: gone,
                page: i as u32,
            };
            rig.bytes.put(p, pattern(7, PAGE as usize));
            rig.engine.map(rig.va(2 * i), p);
        }
        let all = recorded(&[Range::new(rig.va(0), 2 * GONE * PAGE)], &[]);
        let e = rig.release(&[&all]).epoch;
        rig.retire_through(e);
        // Graphics value 5 reads the even half of them, and still runs.
        let half = Range::new(rig.va(0), GONE * PAGE);
        let reads = recorded(&[half], &[]);
        rig.rel.stamp_given(0, 5, None, &[&reads], [5, 0]);
        let sent = Cell::new((0usize, 0usize));
        // A release that needs page `i` (odd: nothing is there yet), sent as
        // the submitter sends it; the bind values it waits for and took.
        let need = |i: Option<u64>, done: u64| {
            rig.rel.note_lanes(Lanes {
                done: [done, 0],
                binds_done: rig.t.completed(&k.dev).unwrap(),
                ..Lanes::default()
            });
            let list = match i {
                Some(i) => {
                    rig.page_at(i, 1000 + i as u32, i as u8);
                    recorded(&[Range::new(rig.va(i), 0x40)], &[])
                }
                None => recorded(&[], &[]),
            };
            rig.frame.set(rig.frame.get() + 1);
            sent.set((0, 0));
            let mut inner = rig.reserve();
            let mut reserve = || TransferSlot {
                readers: [(rig.g.semaphore, 5), (rig.c.semaphore, 0)],
                done: [done, 0],
                ..inner()
            };
            let send = |call: crate::mem::sparse::BindCall| {
                let (needed, held) = sent.get();
                if call.what() == BindWhat::Held {
                    assert!(call.runs() <= 128, "{} runs", call.runs());
                    sent.set((needed, held + call.runs()));
                } else {
                    assert_eq!(held, 0, "the needed bind goes first");
                    assert_eq!(call.runs(), 1, "with nothing but its page");
                    sent.set((needed + 1, held));
                }
                call.call(&k.dev)
            };
            let opts = BeforeOpts {
                early: Some(&send),
                ..BeforeOpts::default()
            };
            let p = rig
                .rel
                .before_opts(&k.dev, &[&list], rig.frame.get(), opts, &mut reserve)
                .expect("before");
            let at = (p.binds_at, p.binds_last);
            // (Waits a second at most for `binds_at`: the reader still runs.)
            rig.submit(&p);
            let e = rig.after(p, &[&list]);
            rig.retire_through(e);
            if let Some(i) = i {
                same(
                    &rig.pool_read(rig.va(i), 64),
                    &pattern(i as u8, 64),
                    "the needed page",
                );
            }
            at
        };
        rig.engine.drop_section(gone);
        // Too young to go: the needed binds are alone on the queue.
        for i in [1, 3, 5] {
            let (at, last) = need(Some(i), 4);
            assert_eq!(sent.get(), (1, 0));
            assert!(at.is_some() && at == last);
        }
        let old = pattern(7, 64);
        same(&rig.pool_read(rig.va(0), 64), &old, "held");
        same(&rig.pool_read(rig.va(2 * GONE - 2), 64), &old, "held");
        // Old: the half that nothing reads goes behind the needed ones.
        let mut held = 0;
        for i in 0..20 {
            let (at, last) = need(Some(7 + 2 * i), 4);
            assert_eq!(sent.get().0, 1);
            if sent.get().1 > 0 {
                held += sent.get().1;
                assert_eq!(last, at.map(|v| v + 1), "behind it, unwaited");
            }
            // (As if the next release came once the drain had landed.)
            assert!(rig.t.wait(&k.dev, last.unwrap(), SECOND).unwrap());
        }
        assert_eq!(held as u64, GONE / 2, "all that has no reader left");
        same(&rig.pool_read(rig.va(0), 64), &old, "read still");
        let zero = [0; 64];
        same(&rig.pool_read(rig.va(2 * GONE - 2), 64), &zero, "gone");
        // The reader ends: the rest goes, with releases that need no bind.
        rig.signal_graphics(5);
        for _ in 0..24 {
            let (at, last) = need(None, 5);
            assert_eq!((sent.get().0, at), (0, None), "nobody waits");
            held += sent.get().1;
            if let Some(v) = last {
                assert!(rig.t.wait(&k.dev, v, SECOND).unwrap());
            }
        }
        assert_eq!(held as u64, GONE);
        same(&rig.pool_read(rig.va(0), 64), &zero, "gone too");
        assert_eq!(lock_pool(&rig.pool).owed_bytes(), 0, "all free again");
        lock_pool(&rig.pool).set_hold(false);
        rig.finish();
    }

    /// `VICTORY_VK_SPARSE_REMAP_EXACT_WAIT` on the card: the title unmaps a page
    /// and maps another there at once. With graphics still running a list that
    /// names the address only weakly, and a descriptor on it, the bind lands; with
    /// one that names it, it waits. The old backing is not handed out before
    /// that work is done, whether or not the bind waited for it.
    #[test]
    fn vk_gpu_a_page_that_the_title_replaced_waits_for_exact_readers_only() {
        use crate::mem::sparse::hold::remap_exact_on;
        const SHORT: u64 = 100_000_000;
        let Some(k) = Kit::for_test() else { return };
        // (Weakly named: exact waits, and as if switched off. Then strongly.)
        for (slot, weak, exact) in [(54, true, true), (55, true, false), (56, false, true)] {
            if !remap_exact_on() {
                return;
            }
            let rig = Rig::new(k, slot, RING, false);
            lock_pool(&rig.pool).set_hold(true);
            lock_pool(&rig.pool).set_exact_wait(exact);
            let gone = PhysPage {
                section: SectionId(9200 + slot as u32),
                page: 0,
            };
            rig.bytes.put(gone, pattern(7, PAGE as usize));
            rig.engine.map(rig.va(0), gone);
            let view = Range::new(rig.va(0), 0x40);
            let names = recorded(&[view], &[]);
            let e = rig.release(&[&names]).epoch;
            rig.retire_through(e);
            let old = rig.engine.pages.backing(gone).expect("backed");
            // Graphics 5 runs: a view of 64 MiB, or one of the page.
            let mut reads = recorded(&[], &[]);
            if weak {
                reads.named_weak = vec![Range::new(rig.va(0), 1024 * PAGE)];
                rig.engine.pin(view);
            } else {
                reads.named = vec![view];
            }
            rig.rel.stamp_given(0, 5, None, &[&reads], [5, 0]);
            // The title replaces the page.
            rig.engine.unmap(rig.va(0));
            rig.engine.drop_section(gone.section);
            rig.page_at(0, 1, 8);
            rig.frame.set(rig.frame.get() + 1);
            let mut inner = rig.reserve();
            let mut reserve = || TransferSlot {
                readers: [(rig.g.semaphore, 5), (rig.c.semaphore, 0)],
                ..inner()
            };
            let p = rig
                .rel
                .before(&k.dev, &[&names], rig.frame.get(), &mut reserve)
                .expect("before");
            drop(inner);
            let at = p.binds_at.expect("the new page is bound");
            let landed = rig.t.wait(&k.dev, at, SHORT).unwrap();
            assert_eq!(landed, weak && exact, "weak {weak} exact {exact}");
            let what = p.binds_sent.unwrap().1;
            assert_eq!(what == BindWhat::Remap, landed, "{what:?}");
            // In the free list?
            let free = || {
                let mut pool = lock_pool(&rig.pool);
                let n = (pool.bytes().1 / PAGE) as u32;
                let probe: Vec<PhysPage> = (0..n).map(|i| rig.phys(1000 + i)).collect();
                let got = pool.back(&k.dev, &probe).unwrap();
                let got: Vec<Backing> = got.into_iter().map(|(_, b)| b).collect();
                pool.reclaim(&got);
                got.contains(&old)
            };
            if !landed {
                rig.signal_graphics(5);
            }
            rig.submit(&p);
            let new = rig.engine.pages.backing(rig.phys(1)).expect("backed");
            assert_ne!(new, old);
            same(
                &rig.pool_read(rig.va(0), 64),
                &pattern(8, 64),
                "the new page",
            );
            // The batch is graphics 6; both are done in order.
            let done = GpuEpoch([6, 0, 0]);
            rig.after_at(p, &[&names], done, done);
            for v in 1..6 {
                rig.retire_through(GpuEpoch([v, 0, 0]));
                assert!(!free(), "graphics is at {v}");
            }
            rig.retire_through(done);
            assert!(free(), "nothing can read it");
            if landed {
                rig.signal_graphics(5);
            }
            if weak {
                rig.engine.unpin(view);
            }
            lock_pool(&rig.pool).set_hold(false);
            rig.finish();
        }
    }

    /// `VICTORY_VK_SPARSE_HOLD_BATCH_MB` on the card: pages dropped a few at a
    /// time go in a few drains, all come back, and the pool stays as large as it
    /// was.
    #[test]
    fn vk_gpu_batched_drains_give_every_backing_back() {
        use crate::mem::sparse::hold::{Lanes, sparse_hold_on};
        let Some(k) = Kit::for_test() else { return };
        if !sparse_hold_on() {
            return;
        }
        let rig = Rig::new(k, 57, RING, false);
        lock_pool(&rig.pool).set_hold(true);
        lock_pool(&rig.pool).set_hold_split(true);
        // 48 frames of 16 pages in, 16 out: what is out at once is worth a
        // drain at 128 (the card may be near its budget: that is its least).
        lock_pool(&rig.pool).set_hold_batch(128);
        let (mut drains, mut most, mut blocks) = (0, 0, 0);
        for f in 0..300u64 {
            rig.rel.note_lanes(Lanes {
                binds_done: rig.t.completed(&k.dev).unwrap(),
                ..Lanes::default()
            });
            let list = if f < 48 {
                let s = SectionId(9300 + f as u32);
                for i in 0..16u64 {
                    let p = PhysPage {
                        section: s,
                        page: i as u32,
                    };
                    rig.bytes.put(p, pattern(f as u8, PAGE as usize));
                    rig.engine.map(rig.va(f * 16 + i), p);
                }
                if f > 0 {
                    rig.engine.drop_section(SectionId(9300 + f as u32 - 1));
                }
                recorded(&[Range::new(rig.va(f * 16), 16 * PAGE)], &[])
            } else {
                if f == 48 {
                    rig.engine.drop_section(SectionId(9347));
                }
                recorded(&[], &[])
            };
            let p = rig.before(&[&list]);
            if let (Some((_, _)), Some(last)) = (p.binds_sent, p.binds_last) {
                drains += usize::from(p.binds_at != Some(last));
                assert!(rig.t.wait(&k.dev, last, SECOND).unwrap());
            }
            rig.submit(&p);
            let e = rig.after(p, &[&list]);
            rig.retire_through(e);
            let pool = lock_pool(&rig.pool);
            most = most.max(pool.owed_bytes() / PAGE);
            if f == 47 {
                blocks = pool.bytes().0;
            }
            assert!(blocks == 0 || pool.bytes().0 <= blocks, "it grew");
        }
        assert!((1..=8).contains(&drains), "{drains} drains");
        // Due at 128. Behind a release with binds of its own, as each is here, a
        // drain waits 4 frames more unless the free list is nearly dry (which
        // depends on the card and the tests before), and that frame frees 16 too.
        assert!(most <= 128 + 4 * 16 + 16, "{most} pages owed");
        assert_eq!(lock_pool(&rig.pool).owed_bytes(), 0, "all free again");
        same(&rig.pool_read(rig.va(0), 64), &[0; 64], "the zero page");
        lock_pool(&rig.pool).set_hold(false);
        rig.finish();
    }

    /// H30: `stamp_given` stamps a push to a page no list of the batch names
    /// (the hot-carry case H29 found), the pages the lists name, and a range
    /// unpinned since with every value handed out; nothing else.
    #[test]
    fn vk_gpu_h30_stamp_given_covers_unnamed_pushes_names_and_unpins() {
        let Some(k) = Kit::for_test() else { return };
        if !crate::mem::sparse::sparse_narrow_wait_on() {
            return;
        }
        let rig = Rig::new(k, 30, RING, false);
        let _p0 = rig.page_at(0, 0, 2);
        let p1 = rig.page_at(1, 1, 3);
        let both = recorded(
            &[Range::new(rig.va(0), 0x40), Range::new(rig.va(1), 0x40)],
            &[],
        );
        rig.release(&[&both]);
        // A CPU write to page 1, pushed by a release whose list names page 0.
        rig.bytes.patch(p1, 0x100, &pattern(5, 0x80));
        rig.engine
            .record(Range::new(rig.va(1) + 0x100, 0x80), Producer::Hle);
        let only0 = recorded(&[Range::new(rig.va(0), 0x40)], &[]);
        let prep = rig.before(&[&only0]);
        assert_eq!(prep.counters.pushed_bytes, 0x80, "page 1 is pushed");
        // A descriptor's range, pinned then let go (logged by the engine).
        let gone = Range::new(rig.va(5) + 0x20, 0x10);
        rig.engine.pin(gone);
        rig.engine.unpin(gone);
        rig.rel.stamp_given(0, 41, Some(&prep), &[&only0], [41, 17]);
        {
            let pool = lock_pool(&rig.pool);
            let at = |i: u64| pool.stamp_at(rig.va(i) - POOL_BASE);
            assert_eq!(at(1), [41, 0], "the push, though no list names page 1");
            assert_eq!(at(0), [41, 0], "named");
            assert_eq!(at(5), [41, 17], "unpinned: every value handed out");
            assert_eq!(at(3), [0, 0], "untouched");
        }
        assert!(rig.engine.take_unpinned().is_empty(), "the log was taken");
        // Compute: the lists' names only (nothing pushed this time).
        rig.rel.stamp_given(1, 9, None, &[&both], [41, 17]);
        {
            let pool = lock_pool(&rig.pool);
            let at = |i: u64| pool.stamp_at(rig.va(i) - POOL_BASE);
            assert_eq!(at(0), [41, 9]);
            assert_eq!(at(1), [41, 9]);
        }
        rig.submit(&prep);
        rig.after(prep, &[&only0]);
        rig.finish();
    }
}
