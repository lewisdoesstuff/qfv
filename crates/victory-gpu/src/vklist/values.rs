//! The vk side of value writes and waits, ExecuteIndirect and queries
//! (`VICTORY_BACKEND=vk`, work package P7; `victory-notes/vk/WORK-PACKAGES.md`,
//! `frontend-surface-2026-12-02.md` §3.2 L17, L31-L33, §3.6 X06, X07, §3.3 Q07).
//!
//! `list.rs` calls in here at the start of the list methods, before `defer!`
//! (and so before `defer_write`, which under vk stores at record time), when
//! the list holds a [`Side`]. Card addresses go through `Backend::resolve` with
//! the recording's address snapshot.
//!
//! - **Value writes** (L33): `write32`/`write64` flag 0 are `Recorder::write_value`;
//!   flag 1 (the GPU timestamp) is `write_timestamp` of raw ticks, and
//!   [`timestamp_frequency`] (Q07) is the card's, so the two agree; flag 2 (the
//!   system timestamp) is skipped, counted and said once.
//! - **Value waits** (L32): `Recorder::wait_value`, which ends the segment; the
//!   submitter holds it.
//! - **ExecuteIndirect** (L31, X06): a signature of one draw, indexed draw,
//!   dispatch, mesh dispatch or console single dispatch (105) becomes an
//!   [`Indirect`] call with the arguments and the count resolved; the draw state
//!   is P5's (`Side::draw`, `Side::dispatch_as`). A signature that changes root
//!   arguments is skipped and counted (`indirect_args`).
//! - **Queries** (L17, X07): a query heap holds its vk pool, made at its first
//!   use by the query type (the heap description's type numbers are D3D12's heap
//!   types, the calls' are query types; the call is the one that is certain).
//!   Occlusion and binary occlusion share an occlusion pool, timestamps their
//!   own; pipeline statistics write zeros, as on D3D12, and are counted. Each
//!   query is reset in the list right before its begin (or timestamp), outside a
//!   pass, so nothing depends on a first-use rule. A query is resolved only if
//!   a recording has ended it (else a wait for its availability could never end):
//!   the rest of the range resolves to zero.
//!
//!   **All visible** ([`all_queries_visible`], on): as on the D3D12 path, every
//!   occlusion and binary occlusion query resolves visible (`1 << 20`, `1`:
//!   `victory_decode::misc::resolved`) and none runs on the card (no reset,
//!   begin or end, no pool). The card query was opened inside a render pass,
//!   and a pass break while it was open (a barrier, copy or inline clamp) ended
//!   the pass with the query active, which Vulkan leaves undefined: results of
//!   0 culled whole groups of objects for a frame. Timestamps and pipeline
//!   statistics are as before.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use ash::vk;
use victory_mem::Range;
use victory_vk::addr::AddrTable;
use victory_vk::backend::Backend;
use victory_vk::list::{Indirect, Recorder, ValueWait, ValueWrite};
use victory_vk::query::{QueryHeap, QueryKind};
use victory_vk::submit::{GpuEpoch, QueueKind};
use victory_vk::sync::ConsoleBarrier;

use super::{Draw, Phase, Side, active};
use crate::object::This;

/// `write64`'s flags: the GPU timestamp and the system timestamp.
const GPU_TIMESTAMP: u32 = 1;
const SYSTEM_TIMESTAMP: u32 = 2;

/// The query types of `BeginQuery`/`EndQuery`/`ResolveQueryData`
/// (`victory_decode::misc`).
const OCCLUSION: u32 = victory_decode::misc::OCCLUSION;
const TIMESTAMP: u32 = victory_decode::misc::TIMESTAMP;
/// Pipeline statistics (`victory_decode::misc` keeps the number private).
const STATISTICS: u32 = 3;

// ---- counters ---------------------------------------------------------

/// The counters of [`Counts`], by place in [`COUNTS`].
#[derive(Clone, Copy)]
enum C {
    Writes,
    Timestamps,
    SystemTimestamps,
    Unaligned,
    Unresolved,
    NotRecording,
    Waits,
    Indirects,
    IndirectArgs,
    IndirectMisses,
    IndirectEmpty,
    HeapRefused,
    NoHeap,
    BadQuery,
    OutOfRange,
    Nested,
    Unmatched,
    Begins,
    Ends,
    StampEnds,
    Resets,
    Resolves,
    StatsZeros,
    AllVisible,
    VisibleResolved,
    Unwritten,
}
const COUNTERS: usize = C::Unwritten as usize + 1;

static COUNTS: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

fn name(which: C) -> &'static str {
    match which {
        C::Writes => "value writes",
        C::Timestamps => "GPU timestamp writes",
        C::SystemTimestamps => "system timestamp writes (not supported)",
        C::Unaligned => "an address not aligned for its access",
        C::Unresolved => "an address the card does not know",
        C::NotRecording => "a call on a list that is not recording",
        C::Waits => "value waits",
        C::Indirects => "indirect executions",
        C::IndirectArgs => "a signature that changes root arguments or is not one command",
        C::IndirectMisses => "indirect arguments or count not in a buffer the card knows",
        C::IndirectEmpty => "an indirect execution of no commands",
        C::HeapRefused => "a query pool the card refused",
        C::NoHeap => "a query heap with no vk side",
        C::BadQuery => "a query type that does not fit the call or its heap",
        C::OutOfRange => "a query index outside its heap",
        C::Nested => "a query begun inside another",
        C::Unmatched => "an EndQuery that matches no BeginQuery",
        C::Begins => "queries begun",
        C::Ends => "queries ended",
        C::StampEnds => "timestamp queries written",
        C::Resets => "query resets",
        C::Resolves => "query ranges resolved",
        C::StatsZeros => "results written as zeros",
        C::AllVisible => "occlusion queries begun with no card query (all resolve visible)",
        C::VisibleResolved => "occlusion queries resolved visible (all resolve visible)",
        C::Unwritten => "queries resolved as zero (never ended)",
    }
}

/// Wave H2c: batch `values::count` per-thread (flush every 256 calls) so
/// `ExecuteIndirect` (~4,500/frame across render workers) does not bounce one
/// shared cache line with `LOCK XADD` on every call.
fn count(which: C, n: u64) {
    #[cfg(test)]
    {
        COUNTS[which as usize].fetch_add(n, Relaxed);
    }
    #[cfg(not(test))]
    {
        std::thread_local! {
            static LOCAL: std::cell::RefCell<([u64; COUNTERS], u32)> =
                const { std::cell::RefCell::new(([0; COUNTERS], 0)) };
        }
        let flushed = LOCAL
            .try_with(|c| {
                let mut g = c.borrow_mut();
                g.0[which as usize] += n;
                g.1 += 1;
                if g.1 >= 256 {
                    for (slot, v) in COUNTS.iter().zip(g.0.iter_mut()) {
                        if *v != 0 {
                            slot.fetch_add(std::mem::take(v), Relaxed);
                        }
                    }
                    g.1 = 0;
                }
            })
            .is_ok();
        if !flushed {
            COUNTS[which as usize].fetch_add(n, Relaxed);
        }
    }
}

/// Wave H2c: 4-entry TLS resolve cache for `ExecuteIndirect` (`args` + `count`
/// buffers, ~9,000 resolves/frame) keyed by `AddrTable::seq()`, avoiding two
/// binary searches per indirect draw/dispatch.
#[derive(Clone, Copy)]
struct IndirectAddrEntry {
    seq: u64,
    lo: u64,
    hi: u64,
    base_card: u64,
    buffer: vk::Buffer,
    base_offset: u64,
}

impl IndirectAddrEntry {
    const EMPTY: Self = Self {
        seq: 0,
        lo: 0,
        hi: 0,
        base_card: 0,
        buffer: vk::Buffer::null(),
        base_offset: 0,
    };
}

std::thread_local! {
    static INDIRECT_ADDR_CACHE: std::cell::Cell<([IndirectAddrEntry; 4], usize)> =
        const { std::cell::Cell::new(([IndirectAddrEntry::EMPTY; 4], 0)) };
}

#[inline]
fn resolve_indirect(
    b: &Backend,
    snap: &mut std::sync::Arc<AddrTable>,
    address: u64,
    len: u64,
) -> Result<(vk::DeviceAddress, vk::Buffer, u64), ()> {
    let end = address.saturating_add(len);
    let seq = snap.seq();
    if let Ok(Some(hit)) = INDIRECT_ADDR_CACHE.try_with(|c| {
        let (entries, _) = c.get();
        entries
            .iter()
            .find(|e| e.seq == seq && address >= e.lo && end <= e.hi)
            .map(|e| {
                let delta = address - e.lo;
                (e.base_card + delta, e.buffer, e.base_offset + delta)
            })
    }) {
        return Ok(hit);
    }
    if let Ok((r, lo, hi, base_card)) = snap.resolve_with_bounds(address, len) {
        let base_offset = r.offset.saturating_sub(address - lo);
        let _ = INDIRECT_ADDR_CACHE.try_with(|c| {
            let (mut entries, next) = c.get();
            entries[next & 3] = IndirectAddrEntry {
                seq,
                lo,
                hi,
                base_card,
                buffer: r.buffer,
                base_offset,
            };
            c.set((entries, next.wrapping_add(1)));
        });
        return Ok((r.address, r.buffer, r.offset));
    }
    let r = b.resolve(snap, address, Some(len)).map_err(|_| ())?;
    Ok((r.address, r.buffer, r.offset))
}

/// Counts a skip and says it the first time, per reason.
fn bad(which: C, detail: &str) {
    count(which, 1);
    static SAID: [AtomicBool; COUNTERS] = [const { AtomicBool::new(false) }; COUNTERS];
    if !SAID[which as usize].swap(true, Relaxed) {
        tracing::warn!(
            reason = name(which),
            detail,
            "vk: a value, indirect or query call is skipped (said once per reason)"
        );
    }
}

/// What the P7 calls did since the process began.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    /// Value writes recorded (32 and 64 bits).
    pub writes: u64,
    /// GPU timestamp writes recorded.
    pub timestamps: u64,
    /// System timestamp writes skipped.
    pub system_timestamps: u64,
    /// Writes and timestamps skipped for an unaligned address.
    pub unaligned: u64,
    /// Writes, waits' ranges and results whose address the card does not know.
    pub unresolved: u64,
    /// Calls on a list that was not recording.
    pub not_recording: u64,
    /// Value waits recorded.
    pub waits: u64,
    /// Indirect executions recorded.
    pub indirects: u64,
    /// Indirect executions skipped: root arguments or more than one command.
    pub indirect_args: u64,
    /// Indirect executions skipped: arguments or count the card does not know.
    pub indirect_misses: u64,
    /// Indirect executions of no commands.
    pub indirect_empty: u64,
    /// Query pools the card refused.
    pub heap_refused: u64,
    /// Queries of a heap with no vk side.
    pub no_heap: u64,
    /// A query type that does not fit its call or heap.
    pub bad_query: u64,
    /// A query index outside its heap.
    pub out_of_range: u64,
    /// Queries begun while another was open (skipped).
    pub nested: u64,
    /// EndQueries that matched no BeginQuery (skipped).
    pub unmatched: u64,
    /// Queries begun.
    pub begins: u64,
    /// Queries ended.
    pub ends: u64,
    /// Timestamp queries written.
    pub stamp_ends: u64,
    /// Queries reset (one before each begin and timestamp).
    pub resets: u64,
    /// Ranges of query results copied (a resolve may be several).
    pub resolves: u64,
    /// Resolves of pipeline statistics (and unknown types) that wrote zeros.
    pub stats_zeros: u64,
    /// Occlusion queries begun with no card query under
    /// [`all_queries_visible`] (they resolve visible).
    pub all_visible: u64,
    /// Occlusion queries resolved visible under [`all_queries_visible`].
    pub visible_resolved: u64,
    /// Queries a resolve asked for that no recording had ended (zero).
    pub unwritten: u64,
}

/// The counters.
pub(crate) fn counts() -> Counts {
    let c = |w: C| COUNTS[w as usize].load(Relaxed);
    Counts {
        writes: c(C::Writes),
        timestamps: c(C::Timestamps),
        system_timestamps: c(C::SystemTimestamps),
        unaligned: c(C::Unaligned),
        unresolved: c(C::Unresolved),
        not_recording: c(C::NotRecording),
        waits: c(C::Waits),
        indirects: c(C::Indirects),
        indirect_args: c(C::IndirectArgs),
        indirect_misses: c(C::IndirectMisses),
        indirect_empty: c(C::IndirectEmpty),
        heap_refused: c(C::HeapRefused),
        no_heap: c(C::NoHeap),
        bad_query: c(C::BadQuery),
        out_of_range: c(C::OutOfRange),
        nested: c(C::Nested),
        unmatched: c(C::Unmatched),
        begins: c(C::Begins),
        ends: c(C::Ends),
        stamp_ends: c(C::StampEnds),
        resets: c(C::Resets),
        resolves: c(C::Resolves),
        stats_zeros: c(C::StatsZeros),
        all_visible: c(C::AllVisible),
        visible_resolved: c(C::VisibleResolved),
        unwritten: c(C::Unwritten),
    }
}

/// r1m (run 1127: the title sat at the logo for minutes): the last value the
/// card was told to write at each title address (the latest recording's), with
/// the frame it was recorded in. At most [`RECENT_KEPT`] addresses.
type Recent = std::collections::HashMap<u64, (u64, bool, u64)>;
static RECENT: std::sync::Mutex<Option<Recent>> = std::sync::Mutex::new(None);
const RECENT_KEPT: usize = 256;

fn note_recent(address: u64, value: u64, wide: bool) {
    let frame = crate::frame::current();
    let mut g = RECENT.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(Default::default);
    if m.len() < RECENT_KEPT || m.contains_key(&address) {
        m.insert(address, (value, wide, frame));
    }
}

/// What the CPU sees where the card wrote values recorded at least 3 frames
/// ago: a title that polls such a word and never sees the card's value waits
/// forever (vk-mem 12-03: a class B write that reaches only the backing page).
/// Each address is read only if it has a home (`Engine::home_class`), as the
/// title reads it.
fn say_value_landings(b: &Backend) {
    let now = crate::frame::current();
    let snapshot: Vec<(u64, (u64, bool, u64))> = RECENT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|m| m.iter().map(|(&a, &v)| (a, v)).collect())
        .unwrap_or_default();
    let (mut same, mut differ, mut homeless) = (0u32, 0u32, 0u32);
    let mut said = Vec::new();
    for (address, (value, wide, frame)) in snapshot {
        if frame + 3 > now {
            continue;
        }
        let Some(class) = b.engine.home_class(address) else {
            homeless += 1;
            continue;
        };
        // SAFETY: title memory with a home, aligned (the write was checked),
        // read as the title reads it (a class B page the card claimed faults
        // into a copy-back here, as for the title).
        let seen = unsafe {
            if wide {
                std::ptr::read_volatile(address as usize as *const u64)
            } else {
                u64::from(std::ptr::read_volatile(address as usize as *const u32))
            }
        };
        if seen == value {
            same += 1;
        } else {
            differ += 1;
            if said.len() < 8 {
                said.push(format!(
                    "{address:#x} ({class:?}): card {value:#x} (frame {frame}), CPU sees {seen:#x}"
                ));
            }
        }
    }
    tracing::info!(
        same,
        differ,
        homeless,
        examples = ?said,
        "vk: card value writes as the CPU sees them (r1m; a later CPU or card write may explain a difference)"
    );
}

/// The counters as a line, once per 600 frames (at an Execute, after P5's).
pub(crate) fn log_now() {
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    let bucket = crate::frame::current() / 600;
    if bucket == 0 || LOGGED.fetch_max(bucket, Relaxed) >= bucket {
        return;
    }
    if let Some(b) = crate::backend::vk() {
        say_value_landings(b);
    }
    let n = counts();
    tracing::info!(
        writes = n.writes,
        timestamps = n.timestamps,
        system_timestamps = n.system_timestamps,
        unaligned = n.unaligned,
        unresolved = n.unresolved,
        not_recording = n.not_recording,
        waits = n.waits,
        indirects = n.indirects,
        indirect_args = n.indirect_args,
        indirect_misses = n.indirect_misses,
        indirect_empty = n.indirect_empty,
        heap_refused = n.heap_refused,
        no_heap = n.no_heap,
        bad_query = n.bad_query,
        out_of_range = n.out_of_range,
        nested = n.nested,
        unmatched = n.unmatched,
        begins = n.begins,
        ends = n.ends,
        stamp_ends = n.stamp_ends,
        resets = n.resets,
        resolves = n.resolves,
        stats_zeros = n.stats_zeros,
        unwritten = n.unwritten,
        all_visible = n.all_visible,
        visible_resolved = n.visible_resolved,
        "vk values, indirect and queries (per 600 frames)"
    );
    if super::mesh_audit::on() {
        let (audited, hits, pipelines, st_ds) = super::mesh_audit::totals();
        tracing::info!(
            audited,
            hits,
            pipelines,
            st_ds,
            not_st_ds = pipelines - st_ds,
            "vk mesh_yz_audit totals: indirect mesh calls audited, calls with X>0 and Y or Z = 0, \
             their pipelines (VICTORY_VK_MESH_YZ_AUDIT)"
        );
    }
}

// ---- pure helpers ---------------------------------------------------------

/// The [`Indirect`] kind a command signature runs as: exactly one argument, of
/// type draw (0), indexed draw (1), dispatch (2), mesh dispatch (10) or the
/// console's single dispatch (105), at a stride that holds it. `None` for a
/// signature that changes root arguments (constants, views) or has more than
/// one argument.
pub(crate) fn indirect_kind(stride: u32, args: &[[u32; 4]]) -> Option<Indirect> {
    let [one] = args else {
        return None;
    };
    let kind = match one[0] {
        0 => Indirect::Draw,
        1 => Indirect::DrawIndexed,
        2 => Indirect::Dispatch,
        10 => Indirect::DispatchMesh,
        105 => Indirect::DispatchSingle,
        _ => return None,
    };
    (stride >= kind.arg_bytes()).then_some(kind)
}

/// The bytes of the arguments buffer `max` commands at `stride` name, from the
/// first command's start to the end of the last one's arguments (the last
/// command needs no more than its arguments).
pub(crate) fn args_len(kind: Indirect, stride: u32, max: u32) -> u64 {
    u64::from(max.saturating_sub(1)) * u64::from(stride) + u64::from(kind.arg_bytes())
}

/// Timestamp ticks per second of a card whose timestamps are `period_ns`
/// nanoseconds apart; `None` for a period that is not a positive number.
pub(crate) fn ticks_per_second(period_ns: f64) -> Option<u64> {
    (period_ns.is_finite() && period_ns > 0.0).then(|| (1e9 / period_ns).round() as u64)
}

/// The kind of pool a query type uses: occlusion and binary occlusion share
/// one, timestamps have their own; pipeline statistics and other types have
/// none (zeros).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Family {
    Occlusion,
    Timestamp,
}

pub(crate) fn family(query_type: u32) -> Option<Family> {
    match query_type {
        0 | 1 => Some(Family::Occlusion),
        TIMESTAMP => Some(Family::Timestamp),
        _ => None,
    }
}

/// `[first, first + count)` as maximal runs `(first, count, ended)` of queries
/// that are all ended or all not.
pub(crate) fn runs(ended: impl Fn(u32) -> bool, first: u32, count: u32) -> Vec<(u32, u32, bool)> {
    let mut out: Vec<(u32, u32, bool)> = Vec::new();
    for i in first..first.saturating_add(count) {
        let e = ended(i);
        match out.last_mut() {
            Some((_, n, was)) if *was == e => *n += 1,
            _ => out.push((i, 1, e)),
        }
    }
    out
}

// ---- the card's timestamp frequency (Q07) ----------------------------------

/// Ticks per second of the timestamps `write64` flag 1 and timestamp queries
/// store, when the vk backend runs: the card's period (`QueryHeap::period_ns`).
pub(crate) fn timestamp_frequency() -> Option<u64> {
    let b = active()?;
    ticks_per_second(QueryHeap::period_ns(&b.dev))
}

// ---- query heaps ---------------------------------------------------------

/// The vk side of a title's query heap.
pub(crate) struct Heap {
    b: &'static Backend,
    count: u32,
    /// The pool, made at the first use by query type (`None` inside: the card
    /// refused it).
    pool: OnceLock<Option<(Family, QueryHeap)>>,
    /// Queries a recording has ended, a bit each: only these have a result to
    /// copy (a copy waits for availability, and an unwritten query never gets
    /// one).
    ended: Mutex<Vec<u64>>,
}

/// The vk side of a query heap of `count` queries, when the title's calls go
/// to the vk backend.
pub(crate) fn new_heap(count: u32) -> Option<Heap> {
    let b = active()?;
    Some(Heap {
        b,
        count,
        pool: OnceLock::new(),
        ended: Mutex::new(vec![0; (count as usize).div_ceil(64)]),
    })
}

impl Heap {
    /// The pool of query type `query_type`; `None` for a type without one, for
    /// a heap already used as another family, or for a pool the card refused.
    fn pool(&self, query_type: u32) -> Option<&QueryHeap> {
        let fam = family(query_type)?;
        let built = self.pool.get_or_init(|| {
            let kind = match fam {
                Family::Occlusion => QueryKind::Occlusion,
                Family::Timestamp => QueryKind::Timestamp,
            };
            match QueryHeap::new(&self.b.dev, kind, self.count) {
                Ok(h) => {
                    // Every query available before any list uses the pool
                    // (`QueryHeap::record_prime`: a resolve of a query the
                    // card never ran reads 0 instead of hanging the card).
                    let primed = self.b.submit.handle().run_item(
                        QueueKind::Graphics,
                        GpuEpoch::default(),
                        &mut |_, cb| h.record_prime(&self.b.dev, cb),
                    );
                    if let Err(e) = primed {
                        bad(C::HeapRefused, &e.to_string());
                    }
                    Some((fam, h))
                }
                Err(e) => {
                    bad(C::HeapRefused, &e.to_string());
                    None
                }
            }
        });
        built
            .as_ref()
            .filter(|(f, _)| *f == fam)
            .map(|(_, heap)| heap)
    }

    fn mark_ended(&self, index: u32) {
        let mut bits = self.ended.lock().unwrap_or_else(|e| e.into_inner());
        set_bit(&mut bits, index, true);
    }

    /// A query a recording skipped (begun inside another): an end of an
    /// earlier frame no longer counts, or its stale pool result would resolve.
    fn clear_ended(&self, index: u32) {
        let mut bits = self.ended.lock().unwrap_or_else(|e| e.into_inner());
        set_bit(&mut bits, index, false);
    }

    fn is_ended(&self, index: u32) -> bool {
        let bits = self.ended.lock().unwrap_or_else(|e| e.into_inner());
        get_bit(&bits, index)
    }

    /// Whether the heap's pool was made for a family other than `fam` (a
    /// heap of another kind); no pool is made here.
    fn other_family(&self, fam: Family) -> bool {
        matches!(self.pool.get(), Some(Some((f, _))) if *f != fam)
    }
}

fn set_bit(bits: &mut [u64], index: u32, on: bool) {
    if let Some(word) = bits.get_mut(index as usize / 64) {
        let mask = 1 << (index % 64);
        if on {
            *word |= mask;
        } else {
            *word &= !mask;
        }
    }
}

fn get_bit(bits: &[u64], index: u32) -> bool {
    bits.get(index as usize / 64)
        .is_some_and(|w| w & 1 << (index % 64) != 0)
}

impl Drop for Heap {
    /// The title's last reference: the pool goes once every queue has passed
    /// what was submitted so far.
    fn drop(&mut self) {
        if let Some(Some((_, heap))) = self.pool.take() {
            let dev = self.b.dev.clone();
            let after = self.b.submit.handle().submitted();
            self.b
                .submit
                .retire()
                .after(after, Box::new(move || heap.destroy(&dev)));
        }
    }
}

// ---- the list's side -----------------------------------------------------

/// What a list keeps for the P7 calls (reset with the list).
#[derive(Default)]
pub(crate) struct State {
    /// The query a BeginQuery opened and no EndQuery has closed: the title's
    /// heap object and the index. Vulkan ends a query in the render pass that
    /// began it, so while one is open nothing may end the pass: another
    /// begin or a timestamp is skipped (counted `nested`).
    open: Option<(usize, u32)>,
}

/// Whether an occlusion query no recording ended (skipped as nested, or never
/// begun) resolves as visible, as on D3D12 (`VICTORY_VK_SKIPPED_QUERY_VISIBLE`,
/// on unless `0`). Zero samples read as occluded: the title culls what it
/// believes hidden.
#[inline]
fn skipped_query_visible() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_SKIPPED_QUERY_VISIBLE").as_deref() != Ok("0"))
}

/// `VICTORY_VK_ALL_QUERIES_VISIBLE` (on unless `0`; `VICTORY_AB` can flip it):
/// every occlusion and binary occlusion query resolves visible, as on D3D12,
/// and none runs on the card (module notes). Off: one card query at a time,
/// nested ones visible ([`skipped_query_visible`]).
#[inline]
fn all_queries_visible() -> bool {
    crate::toggled!("VICTORY_VK_ALL_QUERIES_VISIBLE", on)
}

/// Whether a BeginQuery of `kind` opens a card query: not an occlusion or
/// binary occlusion one under `all_visible`.
fn query_runs(kind: u32, all_visible: bool) -> bool {
    !(all_visible && family(kind) == Some(Family::Occlusion))
}

/// What a resolve writes for a run of queries of one kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fill {
    /// The pool's results.
    Copy,
    /// This value in every query's first 8 bytes.
    Value(u64),
    Zero,
}

/// [`Fill`] of a run of queries of `kind` that a recording has `ended` or
/// not: occlusion ones the visible value under `all_visible`; else ended ones
/// the pool's results; never-ended occlusion ones visible under
/// `skipped_visible` ([`skipped_query_visible`]); the rest zero.
fn resolve_fill(kind: u32, ended: bool, all_visible: bool, skipped_visible: bool) -> Fill {
    let visible = match victory_decode::misc::resolved(kind).0 {
        victory_decode::misc::Resolved::Value(v) if family(kind) == Some(Family::Occlusion) => {
            Some(v)
        }
        _ => None,
    };
    match visible {
        Some(v) if all_visible => Fill::Value(v),
        _ if ended => Fill::Copy,
        Some(v) if skipped_visible => Fill::Value(v),
        _ => Fill::Zero,
    }
}

#[inline]
fn direct_indirect_draws() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_DIRECT_INDIRECT_DRAWS").as_deref() != Ok("0"))
}

/// Wave 38 (`VICTORY_VK_MESH_DIRECT`, on unless `0`; lap-flippable with
/// `VICTORY_BENCH_AB=VICTORY_VK_MESH_DIRECT`): indirect mesh calls of
/// pipelines with no `ST_DS_…` stage read the title's records in place, as
/// before 69818f2a3. Off: every `DispatchMesh` goes through the clamp, as in
/// 295ac0f99.
#[inline]
fn mesh_direct_on() -> bool {
    crate::toggled!("VICTORY_VK_MESH_DIRECT", on)
}

/// The draw kinds that may skip the clamp and read the title's records in
/// place. `DispatchMesh` only when `mesh_direct` ([`mesh_direct_on`]), not
/// `yz_fix` (the pipeline has an `ST_DS_…` stage,
/// [`crate::pipeline::mesh_yz_fix`]) and not `audit`
/// ([`super::mesh_audit`]: every mesh call is clamped and audited): the
/// console's mesh arguments are X only (Y and Z are ignored there; terrain's
/// `CS_CalcChunkOffsets` writes `(X, 0, 0, 0)` for `ST_DS_TerrainTransform`),
/// and Vulkan runs X·Y·Z groups, so a direct call of those runs none. The
/// clamp writes Y = Z = 1.
#[inline]
fn direct_draw_kind(kind: Indirect, yz_fix: bool, mesh_direct: bool, audit: bool) -> bool {
    match kind {
        Indirect::Draw | Indirect::DrawIndexed => true,
        Indirect::DispatchMesh => mesh_direct && !yz_fix && !audit,
        Indirect::Dispatch | Indirect::DispatchSingle => false,
    }
}

#[inline]
fn direct_indirect_dispatch() -> bool {
    // Always on (runs 1800..2094 all ran it with zero TDRs; bare run 2097
    // proved it off adds +341k clamp barriers/10s and +17.0 ms/f GPU overhead).
    true
}

/// One indirect call, resolved (a draw or dispatch the recorder makes once the
/// draw state is bound).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Call {
    kind: Indirect,
    args: vk::DeviceAddress,
    args_buf: (vk::Buffer, u64),
    stride: u32,
    max: u32,
    count_at: Option<vk::DeviceAddress>,
    count_buf: Option<(vk::Buffer, u64)>,
    /// The title ranges the clamp reads (`VICTORY_VK_HOIST_RANGES`): the
    /// records, and the count.
    title_args: Range,
    title_count: Option<Range>,
    /// Always route through the clamp shader (never direct): used by
    /// `DispatchMeshX(..., indirect != 0, ...)` whose GPU argument is a single
    /// 4-byte `X` count that the clamp expands to `(X, 1, 1)`.
    force_clamp: bool,
}

impl Call {
    /// Whether it is an indirect mesh dispatch.
    pub(super) fn is_mesh(&self) -> bool {
        self.kind == Indirect::DispatchMesh
    }

    /// Whether the call must always be clamped (1D `DispatchMeshX` indirect).
    pub(super) fn forces_clamp(&self) -> bool {
        self.force_clamp
    }

    /// The recorder's call. `yz_fix`: an indirect mesh call whose records
    /// are X only (an `ST_DS_…` pipeline, [`crate::pipeline::mesh_yz_fix`]):
    /// clamped (Y = Z = 1), never direct. `audit`: a mesh call's tag under
    /// `VICTORY_VK_MESH_YZ_AUDIT` ([`super::mesh_audit`]): clamped and
    /// audited, never direct.
    pub(super) fn record(self, rec: &mut Recorder, yz_fix: bool, audit: Option<u64>) {
        let direct_draw = direct_indirect_draws()
            && direct_draw_kind(
                self.kind,
                yz_fix || self.force_clamp,
                self.kind == Indirect::DispatchMesh && mesh_direct_on(),
                audit.is_some(),
            );
        let direct_disp = direct_indirect_dispatch()
            && matches!(self.kind, Indirect::Dispatch | Indirect::DispatchSingle)
            && self.count_buf.is_none();
        if (direct_draw || direct_disp)
            && self.args_buf.1 % 4 == 0
            && self.count_buf.is_none_or(|(_, o)| o % 4 == 0)
        {
            rec.indirect_direct(
                self.kind,
                self.args_buf,
                self.stride,
                self.max,
                self.count_buf,
            );
        } else {
            // Hoisted unless a declared GPU write earlier in the list may
            // touch what the clamp reads (an inline clamp costs a barrier).
            let clear = rec.title_range_clear(self.title_args)
                && self.title_count.is_none_or(|c| rec.title_range_clear(c));
            rec.indirect_audited(
                self.kind,
                self.args,
                self.stride,
                self.max,
                self.count_at,
                clear,
                audit,
            );
        }
    }
}

impl Draw {
    /// A mesh dispatch (direct or indirect): the pipeline is a mesh one.
    pub(super) fn is_mesh(&self) -> bool {
        matches!(
            self,
            Draw::Mesh { .. }
                | Draw::Indirect(Call {
                    kind: Indirect::DispatchMesh,
                    ..
                })
        )
    }

    /// An indexed draw (direct or indirect): the index buffer is read.
    pub(super) fn is_indexed(&self) -> bool {
        matches!(
            self,
            Draw::Indexed { .. }
                | Draw::Indirect(Call {
                    kind: Indirect::DrawIndexed,
                    ..
                })
        )
    }
}

/// What a call works on while the recording is open and has not failed.
struct Parts<'a> {
    b: &'static Backend,
    snap: &'a mut std::sync::Arc<AddrTable>,
    rec: &'a mut Recorder,
    st: &'a mut State,
}

/// Ends the open render pass, if any, and orders what comes after (a query
/// reset or resolve, a fill) behind earlier transfers. A global barrier ends the
/// pass; the recorder begins another when the next draw needs one.
fn outside_pass(b: &Backend, rec: &mut Recorder) {
    rec.barrier(&[ConsoleBarrier::Uav {
        image: None,
        buffer: None,
    }]);
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let transfers = [vk::MemoryBarrier2::default()
        .src_stage_mask(S::ALL_TRANSFER)
        .src_access_mask(A::TRANSFER_READ | A::TRANSFER_WRITE)
        .dst_stage_mask(S::ALL_TRANSFER)
        .dst_access_mask(A::TRANSFER_READ | A::TRANSFER_WRITE)];
    // SAFETY: the recorder's command buffer is recording, and no render pass is
    // open (the barrier above ended it).
    unsafe {
        b.dev.device.cmd_pipeline_barrier2(
            rec.cb(),
            &vk::DependencyInfo::default().memory_barriers(&transfers),
        )
    };
}

impl Side {
    fn parts(&mut self) -> Option<Parts<'_>> {
        let Side {
            b,
            snap,
            phase,
            failed,
            values,
            ..
        } = self;
        let Phase::Open(rec) = phase else {
            bad(C::NotRecording, "a call on a list that is not open");
            return None;
        };
        if failed.is_some() {
            bad(C::NotRecording, "a call after a failure");
            return None;
        }
        Some(Parts {
            b,
            snap,
            rec,
            st: values,
        })
    }

    // ---- value writes and waits ------------------------------------------

    /// `WriteValue32`.
    pub(crate) fn write32(&mut self, address: u64, value: u32) {
        self.store(address, u64::from(value), false);
    }

    /// `WriteValue64`: flag 1 is the GPU timestamp, flag 2 the system timestamp
    /// (not supported), any other a value.
    pub(crate) fn write64(&mut self, address: u64, value: u64, flags: u32) {
        match flags {
            GPU_TIMESTAMP => self.stamp(address),
            SYSTEM_TIMESTAMP => bad(
                C::SystemTimestamps,
                "WriteValue64 with the system timestamp flag",
            ),
            _ => self.store(address, value, true),
        }
    }

    /// A value the card stores after the work before it.
    fn store(&mut self, address: u64, value: u64, wide: bool) {
        if address == 0 {
            return;
        }
        // Wave 17A: a value written after the work before it (another queue
        // or the CPU may wait on it) comes after what the list deferred.
        self.flush_deferred();
        let Some(Parts { b, snap, rec, .. }) = self.parts() else {
            return;
        };
        let len = if wide { 8 } else { 4 };
        if address % len != 0 {
            bad(C::Unaligned, "a value write");
            return;
        }
        let Ok(r) = b.resolve(snap, address, Some(len)) else {
            bad(C::Unresolved, "a value write");
            return;
        };
        rec.write_value_buf(
            ValueWrite {
                address,
                gpu: r.address,
                value,
                wide,
            },
            r.buffer,
            r.offset,
        );
        count(C::Writes, 1);
        note_recent(address, value, wide);
    }

    /// The card's timestamp, in ticks, into the 8 bytes at `address`.
    fn stamp(&mut self, address: u64) {
        if address == 0 {
            return;
        }
        self.flush_deferred();
        let Some(Parts { b, snap, rec, .. }) = self.parts() else {
            return;
        };
        if address % 8 != 0 {
            bad(C::Unaligned, "a timestamp write");
            return;
        }
        let Ok(r) = b.resolve(snap, address, Some(8)) else {
            bad(C::Unresolved, "a timestamp write");
            return;
        };
        rec.write_timestamp((r.buffer, r.offset));
        rec.note_gpu_write_as(Range::new(address, 8), "value-8");
        count(C::Timestamps, 1);
    }

    /// `WaitValue` / `WaitValue64`: the segment ends here and the submitter holds
    /// the next until the memory value meets the comparison.
    pub(crate) fn wait_value(&mut self, address: u64, comparison: u32, reference: u64, wide: bool) {
        // Wave 17A: the segment ends here; nothing deferred crosses it.
        self.flush_deferred();
        let Some(Parts { b, snap, rec, .. }) = self.parts() else {
            return;
        };
        let len = if wide { 8 } else { 4 };
        // The value is read where the title keeps it; naming it tells the engine
        // the list depends on it (a wait on memory the card does not know is
        // still recorded: the submitter reads title memory itself).
        if b.resolve(snap, address, Some(len)).is_ok() {
            rec.note_named_as(Range::new(address, len), "value");
        } else {
            count(C::Unresolved, 1);
        }
        rec.wait_value(ValueWait {
            address,
            comparison,
            reference,
            wide,
        });
        count(C::Waits, 1);
    }

    // ---- ExecuteIndirect ---------------------------------------------------

    /// `ExecuteIndirect(signature, max, arguments, offset, count, count offset)`.
    pub(crate) fn execute_indirect(
        &mut self,
        signature: This,
        max: u32,
        arguments: This,
        offset: u64,
        count_buffer: This,
        count_offset: u64,
    ) {
        let Some((stride, args)) = crate::signature::layout(signature) else {
            bad(C::IndirectArgs, "no command signature");
            return;
        };
        let Some(kind) = indirect_kind(stride, args) else {
            bad(C::IndirectArgs, &format!("{args:?} at stride {stride}"));
            return;
        };
        if max == 0 {
            count(C::IndirectEmpty, 1);
            return;
        }
        let call = {
            let Some(Parts { b, snap, rec, .. }) = self.parts() else {
                return;
            };
            let len = args_len(kind, stride, max);
            let Some((base, size)) = crate::resource::buffer_bytes(arguments) else {
                bad(C::IndirectMisses, "the arguments are not in a buffer");
                return;
            };
            if offset.checked_add(len).is_none_or(|end| end > size) {
                bad(C::IndirectMisses, "the arguments run past their buffer");
                return;
            }
            let args_at = base as u64 + offset;
            let Ok((args_va, args_buf, args_off)) = resolve_indirect(b, snap, args_at, len) else {
                bad(C::IndirectMisses, "the arguments are not known to the card");
                return;
            };
            let mut count_at = None;
            let mut count_buf = None;
            let mut counted = None;
            if !count_buffer.is_null() {
                let ok = crate::resource::buffer_bytes(count_buffer).filter(|&(_, size)| {
                    count_offset.checked_add(4).is_some_and(|end| end <= size)
                });
                let Some((cbase, _)) = ok else {
                    bad(C::IndirectMisses, "the count is not in a buffer");
                    return;
                };
                let at = cbase as u64 + count_offset;
                // The clamp reads the count with an aligned load.
                if at % 4 != 0 {
                    bad(C::Unaligned, "the count of an indirect execution");
                    return;
                }
                let Ok((c_va, c_buf, c_off)) = resolve_indirect(b, snap, at, 4) else {
                    bad(C::IndirectMisses, "the count is not known to the card");
                    return;
                };
                count_at = Some(c_va);
                count_buf = Some((c_buf, c_off));
                counted = Some(Range::new(at, 4));
            }
            // The ranges the clamp reads are named: the engine homes them.
            rec.note_named_as(Range::new(args_at, len), "indirect-args");
            if let Some(range) = counted {
                rec.note_named_as(range, "indirect-count");
            }
            Call {
                kind,
                args: args_va,
                args_buf: (args_buf, args_off),
                stride,
                max,
                count_at,
                count_buf,
                title_args: Range::new(args_at, len),
                title_count: counted,
                force_clamp: false,
            }
        };
        count(C::Indirects, 1);
        match kind {
            Indirect::Dispatch | Indirect::DispatchSingle => {
                super::count(super::C::Dispatches, 1);
                self.dispatch_as(|rec| call.record(rec, false, None));
            }
            _ => self.draw(Draw::Indirect(call)),
        }
    }

    /// `DispatchMeshX(x, flags, indirect, payload)` with `indirect != 0`:
    /// `indirect` is the GPU address of the 1D mesh group count (`X`, 4 bytes).
    /// Always routed through the clamp shader (`force_clamp = true`), which
    /// reads only `src.w[0]` (4 bytes) and writes `(min(x, MOST), 1, 1)` into
    /// a 12-byte `VkDrawMeshTasksIndirectCommandEXT` slot.
    pub(crate) fn dispatch_mesh_indirect(&mut self, indirect: u64) {
        if indirect % 4 != 0 {
            bad(C::Unaligned, "DispatchMeshX indirect arguments");
            return;
        }
        let call = {
            let Some(Parts { b, snap, rec, .. }) = self.parts() else {
                return;
            };
            let Ok(r) = b.resolve(snap, indirect, Some(4)) else {
                bad(
                    C::IndirectMisses,
                    "DispatchMeshX indirect arguments are not known to the card",
                );
                return;
            };
            rec.note_named_as(Range::new(indirect, 4), "indirect-args");
            Call {
                kind: Indirect::DispatchMesh,
                args: r.address,
                args_buf: (r.buffer, r.offset),
                stride: Indirect::DispatchMesh.arg_bytes(),
                max: 1,
                count_at: None,
                count_buf: None,
                title_args: Range::new(indirect, 4),
                title_count: None,
                force_clamp: true,
            }
        };
        count(C::Indirects, 1);
        self.draw(Draw::Indirect(call));
    }

    // ---- queries --------------------------------------------------------------

    /// `BeginQuery(heap, type, index)`: the query is reset (outside a pass) and
    /// begun. Pipeline statistics have nothing to run (zeros at the resolve).
    pub(crate) fn query_begin(&mut self, heap: This, kind: u32, index: u32) {
        if kind == STATISTICS {
            // Pipeline statistics: zeros at the resolve.
            return;
        }
        let Some(h) = crate::query::vk_heap(heap) else {
            bad(C::NoHeap, "BeginQuery");
            return;
        };
        let Some(Parts { b, rec, st, .. }) = self.parts() else {
            return;
        };
        if family(kind) != Some(Family::Occlusion) {
            bad(C::BadQuery, "BeginQuery of a type that is not an occlusion");
            return;
        }
        if !query_runs(kind, all_queries_visible()) {
            // All visible: no card query (no pool, no reset, no pass end).
            // An end of an earlier frame no longer counts.
            if h.other_family(Family::Occlusion) {
                bad(C::BadQuery, "BeginQuery on a heap of another kind");
                return;
            }
            if index >= h.count {
                bad(C::OutOfRange, "BeginQuery");
                return;
            }
            h.clear_ended(index);
            count(C::AllVisible, 1);
            return;
        }
        let Some(pool) = h.pool(kind) else {
            bad(C::BadQuery, "BeginQuery on a heap of another kind");
            return;
        };
        if index >= pool.count {
            bad(C::OutOfRange, "BeginQuery");
            return;
        }
        if st.open.is_some() {
            bad(C::Nested, "BeginQuery inside an open query");
            if skipped_query_visible() {
                h.clear_ended(index);
            }
            return;
        }
        outside_pass(b, rec);
        pool.record_reset(&b.dev, rec.cb(), index, 1);
        count(C::Resets, 1);
        rec.query_begin(pool, index, kind == OCCLUSION);
        st.open = Some((heap as usize, index));
        count(C::Begins, 1);
    }

    /// `EndQuery(heap, type, index)`: ends an occlusion query; for a timestamp
    /// query it writes the card's timestamp into the heap.
    pub(crate) fn query_end(&mut self, heap: This, kind: u32, index: u32) {
        let Some(h) = crate::query::vk_heap(heap) else {
            bad(C::NoHeap, "EndQuery");
            return;
        };
        let Some(Parts { b, rec, st, .. }) = self.parts() else {
            return;
        };
        match family(kind) {
            Some(Family::Occlusion) => {
                let open = st.open == Some((heap as usize, index));
                if !open && !query_runs(kind, all_queries_visible()) {
                    // All visible: its begin opened no card query. (One
                    // opened before a `VICTORY_AB` flip is still ended.)
                    return;
                }
                let Some(pool) = h.pool(kind) else {
                    bad(C::BadQuery, "EndQuery on a heap of another kind");
                    return;
                };
                if !open {
                    bad(C::Unmatched, "EndQuery of a query not begun");
                    return;
                }
                rec.query_end(pool, index);
                st.open = None;
                h.mark_ended(index);
                count(C::Ends, 1);
            }
            Some(Family::Timestamp) => {
                let Some(pool) = h.pool(kind) else {
                    bad(C::BadQuery, "EndQuery on a heap of another kind");
                    return;
                };
                if index >= pool.count {
                    bad(C::OutOfRange, "EndQuery");
                    return;
                }
                if st.open.is_some() {
                    bad(C::Nested, "a timestamp inside an open query");
                    return;
                }
                outside_pass(b, rec);
                pool.record_reset(&b.dev, rec.cb(), index, 1);
                count(C::Resets, 1);
                // SAFETY: recording outside a pass; the pool is the heap's, the
                // query was reset just above.
                unsafe {
                    b.dev.device.cmd_write_timestamp2(
                        rec.cb(),
                        vk::PipelineStageFlags2::ALL_COMMANDS,
                        pool.pool,
                        index,
                    )
                };
                h.mark_ended(index);
                count(C::StampEnds, 1);
            }
            None => {
                // Pipeline statistics and other types: nothing to run.
            }
        }
    }

    /// `ResolveQueryData(heap, type, first, count, buffer, offset)`: the results
    /// go into the title's buffer, as a GPU write. Pipeline statistics (and an
    /// unknown type) write zeros, as on D3D12; so does a query no recording has
    /// ended.
    pub(crate) fn resolve_queries(
        &mut self,
        heap: This,
        kind: u32,
        first: u32,
        queries: u32,
        buffer: This,
        offset: u64,
    ) {
        let Some((base, size)) = crate::resource::buffer_bytes(buffer) else {
            return;
        };
        let (_, bytes) = victory_decode::misc::resolved(kind);
        let len = u64::from(queries) * bytes;
        if queries == 0 || offset.checked_add(len).is_none_or(|end| end > size) {
            return;
        }
        let at = base as u64 + offset;
        let fam = family(kind);
        let h = if fam.is_some() {
            let Some(h) = crate::query::vk_heap(heap) else {
                bad(C::NoHeap, "ResolveQueryData");
                return;
            };
            Some(h)
        } else {
            None
        };
        let Some(Parts { b, snap, rec, .. }) = self.parts() else {
            return;
        };
        // Copies and fills are in dwords (the results in qwords).
        if at % 8 != 0 {
            bad(C::Unaligned, "ResolveQueryData into an unaligned buffer");
            return;
        }
        let Ok(r) = b.resolve(snap, at, Some(len)) else {
            bad(
                C::Unresolved,
                "ResolveQueryData into memory the card does not know",
            );
            return;
        };
        outside_pass(b, rec);
        // Recorded on the recorder's command buffer behind its back.
        rec.note_cb_write();
        let cb = rec.cb();
        match h {
            Some(h) if !query_runs(kind, all_queries_visible()) => {
                // All visible: the D3D12 path's value for every query, with
                // no pool (none ran on the card).
                if h.other_family(Family::Occlusion) {
                    bad(C::BadQuery, "ResolveQueryData on a heap of another kind");
                    return;
                }
                if first.checked_add(queries).is_none_or(|end| end > h.count) {
                    bad(C::OutOfRange, "ResolveQueryData");
                    return;
                }
                match resolve_fill(kind, false, true, false) {
                    Fill::Value(v) => visible(b, cb, r.buffer, r.offset, len, v),
                    Fill::Copy | Fill::Zero => zero(b, cb, r.buffer, r.offset, len),
                }
                count(C::VisibleResolved, u64::from(queries));
            }
            Some(h) => {
                let Some(pool) = h.pool(kind) else {
                    bad(C::BadQuery, "ResolveQueryData on a heap of another kind");
                    return;
                };
                if first
                    .checked_add(queries)
                    .is_none_or(|end| end > pool.count)
                {
                    bad(C::OutOfRange, "ResolveQueryData");
                    return;
                }
                for (from, n, ended) in runs(|i| h.is_ended(i), first, queries) {
                    let to = r.offset + u64::from(from - first) * bytes;
                    let span = u64::from(n) * bytes;
                    match resolve_fill(kind, ended, false, skipped_query_visible()) {
                        Fill::Copy => {
                            pool.record_resolve(&b.dev, cb, from, n, (r.buffer, to));
                            count(C::Resolves, 1);
                        }
                        Fill::Value(v) => {
                            visible(b, cb, r.buffer, to, span, v);
                            count(C::Unwritten, u64::from(n));
                        }
                        Fill::Zero => {
                            zero(b, cb, r.buffer, to, span);
                            count(C::Unwritten, u64::from(n));
                        }
                    }
                }
            }
            None => {
                zero(b, cb, r.buffer, r.offset, len);
                count(C::StatsZeros, 1);
            }
        }
        rec.note_gpu_write_as(Range::new(at, len), "value-run");
    }
}

/// Writes `len` zero bytes at `offset` of `buffer` (dwords).
fn zero(b: &Backend, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, len: u64) {
    // SAFETY: recording outside a pass; the buffer is the title's resolved
    // memory (transfer destination), the range is inside it (`resolve` named
    // all of it) and in dwords.
    unsafe { b.dev.device.cmd_fill_buffer(cb, buffer, offset, len, 0) };
}

/// The bytes of `len / 8` qwords of `value`, little endian (`len` a multiple of 8).
fn qwords(value: u64, len: u64) -> Vec<u8> {
    std::iter::repeat_n(value.to_le_bytes(), (len / 8) as usize)
        .flatten()
        .collect()
}

/// Writes `len` bytes of qwords `value` at `offset` of `buffer`, in updates of
/// at most 64 KiB (qwords: the offset and `len` are multiples of 8).
fn visible(
    b: &Backend,
    cb: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: u64,
    len: u64,
    value: u64,
) {
    let data = qwords(value, len);
    for (i, chunk) in data.chunks(65536).enumerate() {
        // SAFETY: recording outside a pass; the buffer is the title's resolved
        // memory (transfer destination), the range is inside it (`resolve`
        // named all of it), and each update is in dwords of at most 64 KiB.
        unsafe {
            b.dev
                .device
                .cmd_update_buffer(cb, buffer, offset + (i * 65536) as u64, chunk)
        };
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use victory_shader::emit::{HostShader, USER_VIEW_BIAS, UserData};
    use victory_shader::{HwStage, RootType};

    use super::*;
    use crate::fence::FENCE_IIDS;
    use crate::list::{ALLOCATOR_IIDS, LIST_IIDS};
    use crate::object::{HRESULT, Iid, S_OK, slot};
    use crate::pipeline::{
        Bytecode, ComputeHead, PIPELINE_IIDS, StreamDesc, Translated, create_compute,
        create_stream, prime_translation,
    };
    use crate::queue::for_tests::{execute_lists, queue};

    const MIB: usize = 1 << 20;

    // --- fixtures (the shaders and helpers are P5's, vklist.rs's tests, copied: those are private) ---

    // DXIL of a tiny compute shader (SM 6.6), compiled once with the Windows SDK's dxc 1.9
    // (`-T cs_6_6 -E main`) from this source (ours, not a title's):
    //
    //   bias:  cbuffer UserData : register(b0, space0) { uint4 ud; };
    //          ByteAddressBuffer src : register(t3, space1);
    //          RWByteAddressBuffer dst : register(u2, space1);
    //          [numthreads(8,1,1)] void main(uint3 t : SV_DispatchThreadID)
    //          { dst.Store(t.x * 4, src.Load(ud.x + t.x * 4)); }
    //
    // The user data is the b0 of space 0, the root views the registers of space 1 by the title's
    // root slot (an SRV in slot 3 whose address bias is user data 0, a UAV in slot 2). A group
    // copies 8 dwords: `n` groups copy `8 * n`.
    /// 3620 bytes.
    const CS_BIAS: &str = "\
        445842438fc53c7b7e5796b3205eeb0bbf6af43f01000000240e0000070000003c0000004c0000005c0000006c000000\
        0c010000700700008c07000053464930080000000000000000000000495347310800000000000000080000004f534731\
        0800000000000000080000005053563098000000340000000000000000000000000000000000000000000000ffffffff\
        050000000000000000000000080000000100000001000000010000000300000018000000020000000000000000000000\
        000000000d00000000000000040000000100000003000000030000000b00000000000000070000000100000002000000\
        020000000b0000000000000008000000006d61696e00000000000000535441545c06000066000500970100004458494c\
        0601000010000000440600004243c0de210c00008e0100000b82200002000000130000000781239141c8044906103239\
        9201840c250508191e048b628018450242920b42c41032143808184b0a32628848901420434688a500193242e4480e90\
        1123c4504151818ce183e58a0431460651180000080000001b8ce0ffffffff074002a80d84f0ffffffff03206d3086ff\
        ffffff1f0009a800491800000300000013826042204c080600000000892000004000000032228809206485041323a484\
        041323e384a19014124c8c8c0b84c44c1084c1084009000ae608c0a00cc330103147809071cf70f913f610921f02cdb0\
        102838ca020cc8300cc330180325370d973f610f21f92b21adc4e423b78d8a611886a11ccb800c83311073d470f913f6\
        1092cf6d54b112938fdc36228661180ae10cc840cf6dc3e54fd84348fe4a480e1509441a390f114d08212161180a810c\
        4844d241c3e54fd84348fe4a481bd20c881886c19823084a810cd450913510709834459430f91b3611da304484246d54\
        5110110a06ca4e93a68812267f85376c22b461880849daa8a22022140cb40d2310c321ae44441d300128e8c89b230005\
        00000000131472c08774608736688779680372c0870daf500e6dd00e7a500e6d000f7a300772a0077320076d900e71a0\
        077320076d900e78a0077320076d900e7160077a300772d006e9300772a0077320076d900e7640077a600774d006e610\
        0776a0077320076d600e7320077a300772d006e6600774a0077640076de00e78a0077160077a300772a007764007439e\
        0008000000000000000000863c04100001000000000000000c79122000040000000000000018f23040000c0000000000\
        000030e4798000180000000000000060c82301011000000000000000c090c702022000000000000000802c100e000000\
        321e981419114c908c092647c604431a4aa0184600caa02c8aa040caa1144aa3100aa23ca81a0120b040889b01206f06\
        80be1900d2660000791800006b0000001a034c90460213448f0c6feced4d0c24c625c745c60646c625e606044526864c\
        06c7ec46e6266543104c1086638230201b848198200cc906c130288ccd6d181082982068198739b9b109c2a04c108665\
        436228cbc00c8d016c089c09026771209ba39b200ccc04a1a2362c06140dd2d04cd3046c08a809c28711a99a2b93230a\
        a30b9b200ccd06c4b02ec318306043906d209e4a032608de45a18e6c8230381384e199200cd0046188362044c718de07\
        0661b041c0c460c3607063304110800dc086c1300333d8109cc1866128033420d11696e6364100836a8230481b063618\
        860d84b10661d0061b8a32500360730316696e7374731384612291e646374784ae0cef8bed2d8c8c095d19ded71cdd9b\
        5c198bba3437bab90d0a1cc4811c0c7330d0c1500743153636bb369734b23237ba294150850ccfc5ae4c6e2eedcd6d4a\
        403421c373b10b63b32b939b121875c8f05ce6d0c2c8cae49adec8cad8a6044819323c17b9b2b9b73ab9b1b2b9298156\
        890ccf852e0fae2cc8cded8d2e8c2eedcd6d6e8a30066850870ccfa5cc8d4e2e0fea2dcd8d6e6e4ae0065dc8f05cc6de\
        eadce8cae4e6a60475000000791800004c0000003308801cc4e11c6614013d88433884c38c4280077978077398710ce6\
        000fed100ef4800e330c421ec2c11dcea11c6630053d88433884831bcc033dc8433d8c033dcc788c7470077b08077948\
        877070077a700376788770208719cc110eec900ee1300f6e300fe3f00ef0500e3310c41dde211cd8211dc2611e663089\
        3bbc833bd04339b4033cbc833c84033bccf0147660077b680737688772680737808770908770600776280776f8057678\
        877780875f08877118877298877998812ceef00eeee00ef5c00eec300362c8a11ce4a11ccca11ce4a11cdc611cca211c\
        c4811dca6106d6904339c84339984339c84339b8c33894433888033b94c32fbc833cfc823bd4033bb0c30cc421077c70\
        037a288776808719d1430ef8e006e4200ee7e006f6100ef2c00ee1900fef500ff4000000712000002000000056400d97\
        ef3c3ed034ce044c440834c34218c1365cbef3f84240150511950e3094840108988fdcb61974c3e53b8f2f4404301121\
        d00c0bf1450eb321cd8034860d5cc3e53b8f1f01d646150511950e30f8c86d9b00365cbef3f811606d545110113b3911\
        e123b76d01d270f9cee34f4744008338f8c86d1b00c1004803000000000000004841534814000000000000001b9bab85\
        a55e5821854a7b2d55a835ac4458494c9006000066000500a40100004458494c0601000010000000780600004243c0de\
        210c00009b0100000b82200002000000130000000781239141c80449061032399201840c250508191e048b6280184502\
        42920b42c41032143808184b0a32628848901420434688a500193242e4480e901123c4504151818ce183e58a04314606\
        51180000080000001b8ce0ffffffff074002a80d84f0ffffffff03206d3086ffffffff1f0009a8004918000003000000\
        13826042204c080600000000892000004000000032228809206485041323a484041323e384a19014124c8c8c0b84c44c\
        1084c1084009000ae608c0a00cc330103147809071cf70f913f610921f02cdb0102838ca020cc8300cc330180325370d\
        973f610f21f92b21adc4e423b78d8a611886a11ccb800c83311073d470f913f61092cf6d54b112938fdc36228661180a\
        e10cc840cf6dc3e54fd84348fe4a480e1509441a390f114d08212161180a810c4844d241c3e54fd84348fe4a481bd20c\
        881886c19823084a810cd450913510709834459430f91b3611da304484246d545110110a06ca4e93a68812267f85376c\
        22b461880849daa8a22022140cb40d2310c321ae44441d300128e8c89b23000500000000131472c08774608736688779\
        680372c0870daf500e6dd00e7a500e6d000f7a300772a0077320076d900e71a0077320076d900e78a0077320076d900e\
        7160077a300772d006e9300772a0077320076d900e7640077a600774d006e6100776a0077320076d600e7320077a3007\
        72d006e6600774a0077640076de00e78a0077160077a300772a007764007439e0000000000000000000000863c041000\
        01000000000000000c79122000040000000000000018f23040000c0000000000000030e4798000180000000000000060\
        c82301011000000000000000c090c702022000000000000000802c100c000000321e981419114c908c092647c604431a\
        4aa0184a6204a00ccaa2080aa4100a82aa1100020b84b81900fa6600489b010079180000430000001a034c9046021344\
        8f0c6feced4d0c24c625c745c60646c625e606044526864c06c7ec46e6266543104c1086638230201b848198200cc906\
        6130288ccd6d18108298200cca0441ab084c1086658230301b126561866670146043f04c10b86982303413842adab028\
        11334883334d13b021a026081f3541189c0d8862318a325cc08600db404055064c100480445b589adb04010ca409c2f0\
        4c100668c3f00dc30642e93c30d8506c1ca08541153636bb369734b23237ba294150850ccfc5ae4c6e2eedcd6d4a4034\
        21c373b10b63b32b939b121875c8f05ce6d0c2c8cae49adec8cad8a6044819323c17b9b2b9b73ab9b1b2b9294156870c\
        cfa5cc8d4e2e0fea2dcd8d6e6e4a100600000000791800004c0000003308801cc4e11c6614013d88433884c38c428007\
        7978077398710ce6000fed100ef4800e330c421ec2c11dcea11c6630053d88433884831bcc033dc8433d8c033dcc788c\
        7470077b08077948877070077a700376788770208719cc110eec900ee1300f6e300fe3f00ef0500e3310c41dde211cd8\
        211dc2611e6630893bbc833bd04339b4033cbc833c84033bccf0147660077b6807376887726807378087709087706007\
        76280776f8057678877780875f08877118877298877998812ceef00eeee00ef5c00eec300362c8a11ce4a11ccca11ce4\
        a11cdc611cca211cc4811dca6106d6904339c84339984339c84339b8c33894433888033b94c32fbc833cfc823bd4033b\
        b0c30cc421077c70037a288776808719d1430ef8e006e4200ee7e006f6100ef2c00ee1900fef500ff400000071200000\
        2000000056400d97ef3c3ed034ce044c440834c34218c1365cbef3f84240150511950e3094840108988fdcb61974c3e5\
        3b8f2f4404301121d00c0bf1450eb321cd8034860d5cc3e53b8f1f01d646150511950e30f8c86d9b00365cbef3f81160\
        6d545110113b3911e123b76d01d270f9cee34f4744008338f8c86d1b00c100480300000061200000350000001304412c\
        100000000f00000034cc0094ec40c10e9446e906945d590a942550610a90510223004540d11c42e6cc2130ca1c42a710\
        3507d134c73707b12c0718cc41288a1206000000230608008260608941346cd78801028020185863200d1e3662800020\
        080616194c0318642306070082602099c1142423060600826040ac812406230607008260f0a481248cc1684200d42006\
        57420023060700826020b141863823060a008260c0bc811508dc3406a3090130627000200806d21b700c3462e0002008\
        06c91c5c81f109dff75966800000000000000000\
    ";

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex"))
            .collect()
    }

    fn user(index: u32, slot: u8, root: RootType, dword: u32) -> UserData {
        UserData {
            index,
            slot,
            root,
            dword,
        }
    }

    /// A translated compute shader of `dxil` with this user data and these root views.
    fn translated(
        dxil: Vec<u8>,
        user_data: Vec<UserData>,
        srvs: Vec<u8>,
        uavs: Vec<u8>,
    ) -> Translated {
        Translated {
            host: host_shader(dxil, user_data, srvs, uavs),
            used: Vec::new(),
            stores: true,
        }
    }

    fn host_shader(
        dxil: Vec<u8>,
        user_data: Vec<UserData>,
        srvs: Vec<u8>,
        uavs: Vec<u8>,
    ) -> HostShader {
        HostShader {
            stage: HwStage::Cs,
            dxil,
            user_data,
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: srvs,
            root_uavs: uavs,
            root_indexed_views: Vec::new(),
            record_srvs: Vec::new(),
            half_views: Vec::new(),
        }
    }

    fn put(buf: &mut [u8], at: usize, v: u32) {
        buf[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn words(w: &[u32]) -> Vec<u8> {
        w.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// A stream of subobjects, each `(type, offset of its data, data)` in a slot of the size
    /// the title's streams give it.
    fn stream_of(subs: &[(u32, usize, Vec<u8>)]) -> Vec<u8> {
        let mut out = Vec::new();
        for (kind, at, data) in subs {
            let (len, _) = crate::pipeline::subobject(*kind).expect("a sized subobject");
            let mut s = vec![0u8; len];
            s[..4].copy_from_slice(&kind.to_le_bytes());
            s[*at..*at + data.len()].copy_from_slice(data);
            out.extend(s);
        }
        out
    }

    /// A shader subobject's data: the bytecode's pointer and size.
    fn bytecode(code: &[u8]) -> Vec<u8> {
        let mut d = (code.as_ptr() as u64).to_le_bytes().to_vec();
        d.extend((code.len() as u64).to_le_bytes());
        d
    }

    /// D3D12_BLEND_DESC with the defaults in all eight targets (blending off, all channels).
    fn blend_default() -> Vec<u8> {
        let mut b = vec![0u8; 328];
        for i in 0..8 {
            let at = 8 + i * 40;
            for (field, v) in [(8, 2), (12, 1), (16, 1), (20, 2), (24, 1), (28, 1), (32, 4)] {
                put(&mut b, at + field, v);
            }
            b[at + 36] = 0xf;
        }
        b
    }

    /// D3D12_DEPTH_STENCIL_DESC1 with the depth and stencil tests off.
    fn depth_off() -> Vec<u8> {
        let mut b = vec![0u8; 56];
        put(&mut b, 8, 4);
        b[16] = 0xff;
        b[17] = 0xff;
        for face in 0..2 {
            for (k, v) in [1u32, 1, 1, 8].into_iter().enumerate() {
                put(&mut b, 20 + face * 16 + k * 4, v);
            }
        }
        b
    }

    /// The translation of a stage of `dxil` whose user data are root constants: `user_data`
    /// is `(root slot, dword)` per user-data word, in order.
    fn translated_stage(stage: HwStage, dxil: Vec<u8>, user_data: &[(u8, u32)]) -> Translated {
        Translated {
            host: HostShader {
                stage,
                dxil,
                user_data: user_data
                    .iter()
                    .enumerate()
                    .map(|(i, &(slot, dword))| user(i as u32, slot, RootType::Constants, dword))
                    .collect(),
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_uavs: Vec::new(),
                root_indexed_views: Vec::new(),
                record_srvs: Vec::new(),
                half_views: Vec::new(),
            },
            used: Vec::new(),
            stores: true,
        }
    }

    /// The graphics pipeline the title makes of the triangle shaders: no culling, no depth,
    /// no blending, a triangle list declared into one RGBA8 target. Root constants: slot 0
    /// is the vertex shader's `ud.x` (0: covers all, 1: the top half), slot 1 the pixel
    /// shader's colour (four floats as bits).
    fn triangle_pso(tag: &str) -> This {
        let vs = format!("p5 test container: triangle vertex {tag}").into_bytes();
        let ps = format!("p5 test container: triangle pixel {tag}").into_bytes();
        prime_translation(
            "vertex",
            &vs,
            translated_stage(HwStage::Vs, hex(VS_TRI), &[(0, 0)]),
        );
        prime_translation(
            "pixel",
            &ps,
            translated_stage(
                HwStage::Ps,
                hex(PS_COLOR),
                &[(1, 0), (1, 1), (1, 2), (1, 3)],
            ),
        );
        let raster = words(&[3, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0]);
        let mut targets = words(&[28, 0, 0, 0, 0, 0, 0, 0]);
        targets.extend(1u32.to_le_bytes());
        let stream = stream_of(&[
            (1, 8, bytecode(&vs)),
            (2, 8, bytecode(&ps)),
            (8, 4, blend_default()),
            (9, 4, u32::MAX.to_le_bytes().to_vec()),
            (10, 4, raster),
            (21, 4, depth_off()),
            (14, 4, 3u32.to_le_bytes().to_vec()),
            (15, 4, targets),
            (16, 4, 0u32.to_le_bytes().to_vec()),
            (17, 4, words(&[1, 0])),
        ]);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p: This = std::ptr::null();
        assert_eq!(
            create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        p
    }

    /// A committed 64 x 64 render target texture of DXGI `format` (the title's
    /// `CreateCommittedResource`, the description's words).
    fn render_target(format: u32) -> This {
        let heap: [u32; 5] = [1, 0, 0, 0, 0];
        let mut desc = [0u32; 14];
        desc[0] = 3; // 2-D
        desc[4] = 64; // width (low word of 64 bits)
        desc[6] = 64; // height
        desc[7] = 1 | 1 << 16; // one slice, one mip
        desc[8] = format;
        desc[9] = 1; // samples
        desc[12] = 1; // allow render target
        let mut out: This = std::ptr::null();
        let create = slot::<
            extern "system" fn(
                This,
                *const [u32; 5],
                u32,
                *const [u32; 14],
                u32,
                *const u8,
                *const Iid,
                *mut This,
            ) -> HRESULT,
        >(dev(), 0xd8);
        assert_eq!(
            create(
                dev(),
                &heap,
                0,
                &desc,
                0,
                std::ptr::null(),
                &crate::resource::PAGEABLE_IIDS[0],
                &mut out
            ),
            S_OK
        );
        out
    }

    /// `CreateRenderTargetView` of `resource` at a descriptor slot of ours (`words`: the
    /// description, none: the whole texture in its own format); returns the slot's handle.
    fn make_rtv(resource: This, words: Option<[u32; 6]>, slot_memory: &mut Vec<u8>) -> u64 {
        slot_memory.resize(256, 0);
        let handle = slot_memory.as_mut_ptr() as u64;
        slot::<extern "system" fn(This, This, *const [u32; 6], u64)>(dev(), 0xa0)(
            dev(),
            resource,
            words.as_ref().map_or(std::ptr::null(), std::ptr::from_ref),
            handle,
        );
        handle
    }

    fn set_targets(l: This, handle: &u64) {
        slot::<extern "system" fn(This, u32, *const u64, i32, *const u64)>(l, 0x190)(
            l,
            1,
            handle,
            0,
            std::ptr::null(),
        );
    }
    fn set_topology(l: This, topology: u32) {
        slot::<extern "system" fn(This, u32)>(l, 0xa0)(l, topology);
    }
    fn set_viewport(l: This, v: [f32; 6]) {
        slot::<extern "system" fn(This, u32, *const [f32; 6])>(l, 0xa8)(l, 1, &v);
    }
    fn set_scissor(l: This, r: [i32; 4]) {
        slot::<extern "system" fn(This, u32, *const [i32; 4])>(l, 0xb0)(l, 1, &r);
    }
    fn graphics_constants(l: This, root: u32, values: &[u32]) {
        slot::<extern "system" fn(This, u32, u32, *const u32, u32)>(l, 0x140)(
            l,
            root,
            values.len() as u32,
            values.as_ptr(),
            0,
        );
    }
    fn draw(l: This, vertices: u32) {
        slot::<extern "system" fn(This, u32, u32, u32, u32)>(l, 0x60)(l, vertices, 1, 0, 0);
    }

    /// The colour as the pixel shader's user data.
    fn color(r: f32, g: f32, b: f32, a: f32) -> [u32; 4] {
        [r.to_bits(), g.to_bits(), b.to_bits(), a.to_bits()]
    }

    // DXIL of a vertex and a pixel shader (SM 6.0), compiled once with the Windows SDK's dxc 1.9
    // (`-T vs_6_0` and `-T ps_6_0`, entry `main`) from this source (ours, not a title's):
    //
    //   vs: cbuffer UserData : register(b0, space0) { uint4 ud; };
    //       float4 main(uint id : SV_VertexID) : SV_Position
    //       { float x = (id == 1) ? 3.0 : -1.0;
    //         float y = (ud.x == 0) ? ((id == 2) ? 3.0 : -1.0) : ((id == 2) ? 2.0 : 0.0);
    //         return float4(x, y, 0.0, 1.0); }
    //   ps: cbuffer UserData : register(b0, space0) { uint4 ud; };
    //       float4 main(float4 p : SV_Position) : SV_Target0
    //       { return float4(asfloat(ud.x), asfloat(ud.y), asfloat(ud.z), asfloat(ud.w)); }
    //
    // The vertex shader's triangle covers all of clip space (`ud.x == 0`) or its top half (y from
    // 0 to 1); no vertex buffer. The pixel shader writes the colour its user data holds.
    /// 3460 bytes.
    const VS_TRI: &str = "\
        44584243fe0bf73da5f98f9b27fa8901b867c5e901000000840d0000070000003c0000004c00000088000000c4000000\
        6c010000400700005c070000534649300800000001000000000000004953473134000000010000000800000000000000\
        2800000000000000060000000100000000000000010100000000000053565f5665727465784944004f53473134000000\
        01000000080000000000000028000000000000000100000003000000000000000f0000000000000053565f506f736974\
        696f6e0050535630a0000000340000000100000000000000000000000000000000000000ffffffff0100000001010001\
        01000000000000000000000000000000010000000100000018000000020000000000000000000000000000000d000000\
        0000000008000000006d61696e0000000100000000000000100000000000000000000000010041010100000000000000\
        0000000001004403030400000300000000000000000000000000000053544154cc05000060000100730100004458494c\
        0001000010000000b40500004243c0de210c00006a0100000b82200002000000130000000781239141c8044906103239\
        9201840c250508191e048b628014450242920b42a41032143808184b0a32528848901420434688a500193242e4480e90\
        9122c4504151818ce183e58a0429460651180000080000001b8ce0ffffffff074002a80d84f0ffffffff03206d3086ff\
        ffffff1f0009a800491800000300000013826042204c080600000000892000002000000032224809206485049322a484\
        049322e384a19014124c8a8c0b84a44c10602300250014e608c0608e0029c6186390416506a018608c410ea1a386cb9f\
        b087907c6ea38a95987ce4b61131c61844ee192e7fc21e42f243a019160205ab106ab0416d8e2028061b648c47702060\
        1881180e712522ea800940c1249a03638e001400131472c08774608736688779680372c0870daf500e6dd00e7a500e6d\
        000f7a300772a0077320076d900e71a0077320076d900e78a0077320076d900e7160077a300772d006e9300772a00773\
        20076d900e7640077a600774d006e6100776a0077320076d600e7320077a300772d006e6600774a0077640076de00e78\
        a0077160077a300772a007764007439e0008000000000000000000863c05100001000000000000000c79102000040000\
        000000000018f23440000c0000000000000030e48180001800000000000000200b0400000f000000321e981419114c90\
        8c092647c604431a253002500c055206e5500aa55108e55122444aa10446004aa20c0a816e21509d01203bd6101003d1\
        1900000079180000780000001a034c90460213448f0c6feced4d0c24c625c745c60646c625e606044526864c06c7ec46\
        e6266543104c1086628230181b8481d820100405bbb909c2706c180e849820541791aab93239a230bab009c2806c4008\
        65218881013604cd0602001c6082406514eac82608433241189409c2b04c1006668230341b1024928889aaac0d02736d\
        1808089b2008c00660c3406cdb8680db300c5a3741b0b00dc147a22d2ccd8dcb94d59755991c5d195e12d10481802608\
        44b42120260884b44190860d0b21066340066560060319106670061b0234e03265f505f536974697f6e6364120a60902\
        414d10886a8230381b04c90d362c841aac011b94411b0c6d4098c11b6c08e060c3900671004c102e6b8340ccc186420b\
        033978e8808619db5b18dd1c8b34b739bab909c2f0904873a39ba3319776f6c54646632eedec6b8e6e836207c31de041\
        1e487a30ec8155858dcdaecd258daccc8d6e4a105421c373b12b939b4b7b739b12104dc8f05cecc2d8eccae4a604451d\
        323c9739b430b232b9a637b232b6290152860ccf45ae6ceead4e6eac6c6e4ae05422c373a1cb832b0b72737ba30ba34b\
        7b739b9b22605d1d323c17bbb4b2bb24b229ba30bab229c157870ccfa5cc8d4e2e0fea2dcd8d6e6e4a40075dc8f05cc6\
        deeadce8cae4e6a6047b0000791800004c0000003308801cc4e11c6614013d88433884c38c4280077978077398710ce6\
        000fed100ef4800e330c421ec2c11dcea11c6630053d88433884831bcc033dc8433d8c033dcc788c7470077b08077948\
        877070077a700376788770208719cc110eec900ee1300f6e300fe3f00ef0500e3310c41dde211cd8211dc2611e663089\
        3bbc833bd04339b4033cbc833c84033bccf0147660077b680737688772680737808770908770600776280776f8057678\
        877780875f08877118877298877998812ceef00eeee00ef5c00eec300362c8a11ce4a11ccca11ce4a11cdc611cca211c\
        c4811dca6106d6904339c84339984339c84339b8c33894433888033b94c32fbc833cfc823bd4033bb0c30cc421077c70\
        037a288776808719d1430ef8e006e4200ee7e006f6100ef2c00ee1900fef500ff4000000712000001400000036b00d97\
        ef3cbe1050454144a5030c25610002e623b76d04d270f9cee30b11014c440834c34258c0345cbef3f88b030c62f35093\
        8fdcb60954c3e53b8f2f4d4e44a0d4f450935fdcb601100c8034000000000000484153481400000000000000c5dd6ed0\
        5b5fbc692d1b1ebfddc3bd2c4458494c2006000060000100880100004458494c0001000010000000080600004243c0de\
        210c00007f0100000b82200002000000130000000781239141c80449061032399201840c250508191e048b6280144502\
        42920b42a41032143808184b0a32528848901420434688a500193242e4480e909122c4504151818ce183e58a04294606\
        51180000080000001b8ce0ffffffff074002a80d84f0ffffffff03206d3086ffffffff1f0009a8004918000003000000\
        13826042204c080600000000892000002100000032224809206485049322a484049322e384a19014124c8a8c0b84a44c\
        10642300250014e608c0608e0029c6186390416506a018608c410ea1a386cb9fb087907c6ea38a95987ce4b61131c618\
        44ee192e7fc21e42f243a019160205ab106ab0416d8e2028061b648c477020601881180e712522ea800940c1249a0363\
        8e00148600000000131472c08774608736688779680372c0870daf500e6dd00e7a500e6d000f7a300772a0077320076d\
        900e71a0077320076d900e78a0077320076d900e7160077a300772d006e9300772a0077320076d900e7640077a600774\
        d006e6100776a0077320076d600e7320077a300772d006e6600774a0077640076de00e78a0077160077a300772a00776\
        4007439e0000000000000000000000863c05100001000000000000000c79102000040000000000000018f23440000c00\
        00000000000030e48180001800000000000000200b0400000d000000321e981419114c908c092647c604431a25300250\
        12c5502065501e444aa10446004aa20c0a816e21901d6b088881ea0c0000000079180000520000001a034c9046021344\
        8f0c6feced4d0c24c625c745c60646c625e606044526864c06c7ec46e6266543104c1086628230181b848198200cc706\
        613028d8cd4d100664c38024c404a1a2084c10866403422c0c410c0db02170361000f00013046bda104413040120d116\
        96e6c665caeacbaa4c8eae0c2f89688240301304a2d910101304c299200cca06411b362c44655d58365c44b66d08382e\
        53565f506f736974696f6e1304e2992010d00481882608c3b241d0c460c342781f186061308401918dc186800c360c5d\
        190013844bda201067b0a198283380d0a00a1b9b5d9b4b1a59991bdd9420a84286e76257263797f6e63625209a90e1b9\
        d885b1d995c94d098c3a64782e7368616465724d6f64656c5382a40c199e8b5cd9dc5b9ddc58d9dc94e0a94386e76297\
        567697443645174657362588ea90e1b994b9d1c9e541bda5b9d1cd4d09d00000791800004c0000003308801cc4e11c66\
        14013d88433884c38c4280077978077398710ce6000fed100ef4800e330c421ec2c11dcea11c6630053d88433884831b\
        cc033dc8433d8c033dcc788c7470077b08077948877070077a700376788770208719cc110eec900ee1300f6e300fe3f0\
        0ef0500e3310c41dde211cd8211dc2611e6630893bbc833bd04339b4033cbc833c84033bccf0147660077b6807376887\
        72680737808770908770600776280776f8057678877780875f08877118877298877998812ceef00eeee00ef5c00eec30\
        0362c8a11ce4a11ccca11ce4a11cdc611cca211cc4811dca6106d6904339c84339984339c84339b8c33894433888033b\
        94c32fbc833cfc823bd4033bb0c30cc421077c70037a288776808719d1430ef8e006e4200ee7e006f6100ef2c00ee190\
        0fef500ff4000000712000001400000036b00d97ef3cbe1050454144a5030c25610002e623b76d04d270f9cee30b1101\
        4c440834c34258c0345cbef3f88b030c62f350938fdcb60954c3e53b8f2f4d4e44a0d4f450935fdcb601100c80340000\
        612000003a0000001304412c1000000014000000344aa1e40a6106a0ec8a804811d01b01a0334600822088ffc208c018\
        01088220fe8d11802008926040788c0004411004411004459018230041100441100441fe5fc608401004411004411004\
        891100002306090082600085c1a37c5f3262900020080645193c6000069833dc108801184c37204b306270002008068d\
        1940c4188c2604c0704350066030dc60486030ddc02cc174c3a208d30d42405c706ec4200140100c9037e0d6600dc620\
        19314800100403e40db83558033208460c120004c10079036e0dd6c09a460c120004c10079036e0dd6200c2404000000\
        00000000\
    ";

    /// 3180 bytes.
    const PS_COLOR: &str = "\
        44584243a5899884f318d440fc43056c5b4728be010000006c0c0000070000003c0000004c00000088000000c4000000\
        6c010000dc060000f8060000534649300800000000000000000000004953473134000000010000000800000000000000\
        28000000000000000100000003000000000000000f0000000000000053565f506f736974696f6e004f53473134000000\
        01000000080000000000000028000000000000004000000003000000000000000f0000000000000053565f5461726765\
        7400000050535630a0000000340000000000000000000000000000000000000000000000ffffffff0000000001010001\
        01000000000000000000000000000000010000000100000018000000020000000000000000000000000000000d000000\
        0000000008000000006d61696e0000000100000000000000100000000000000000000000010044030304000000000000\
        000000000100441003000000000000000000000000000000000000005354415468050000600000005a0100004458494c\
        0001000010000000500500004243c0de210c0000510100000b82200002000000130000000781239141c8044906103239\
        9201840c250508191e048b628014450242920b42a41032143808184b0a32528848901420434688a500193242e4480e90\
        9122c4504151818ce183e58a0429460651180000060000001b88e0ffffffff0740da6008ffffffff3f00125001000000\
        49180000020000001382604220000000892000001e00000032224809206485049322a484049322e384a19014124c8a8c\
        0b84a44c10542300250014e608c0608e009901280618639042e6a8e1f227ec21249fdba86225261fb96d448c3106917b\
        86cb9fb08790fc1068868540412a041a6ad09a23088aa10619a3911b0818462086435c89883a6002501049a6c1000000\
        131472c08774608736688779680372c0870daf500e6dd00e7a500e6d000f7a300772a0077320076d900e71a007732007\
        6d900e78a0077320076d900e7160077a300772d006e9300772a0077320076d900e7640077a600774d006e6100776a007\
        7320076d600e7320077a300772d006e6600774a0077640076de00e78a0077160077a300772a007764007439e00080000\
        00000000000000863c06100001000000000000000c79162000040000000000000018f238400008000000000000009005\
        020000000e000000321e981419114c908c092647c604431a253002500c055206e5500aa55108e541a424caa01046000a\
        84e40c00cd1900a26319040100000000791800006c0000001a034c90460213448f0c6feced4d0c24c625c745c60646c6\
        25e606044526864c06c7ec46e6266543104c1006628230141b8481d820100405b8b909c2606c180e8498204c1491aab9\
        3239a230bab009c2706c400865218881013604cd0602001c6082204d14eac82608033241189209c2a04c108665823030\
        1b1024928889aaac0d02736d1808089b2008c00660c3406cdb8680db300c5a3741a0aa0dc147a22d2ccd8dcb94d517d4\
        db5c1a5dda9bdb0481702608c4b32120260804344120a20d0b210663400665600683191067006c08d080c994d5175598\
        dc5919dd048190260843b34190d860c342a8c118ac41199cc16006c419b4c186c00d360c69f006c086420b0338780016\
        696e73747334e6d2cebee6e8361072c0067360556163b36b7349232b73a39b120455c8f05ceccae4e6d2dedca6044413\
        323c17bb3036bb32b9294151870ccf650e2d8cac4caee98dac8c6d4a809421c373912b9b7bab931b2b9b9b123895c8f0\
        5ce8f2e0ca82dcdcdee8c2e8d2dedce6a6085857870ccfc52eadec2e896c8a2e8cae6c4af0d521c3732973a393cb837a\
        4b73a39b9b12c04117323c97b1b73a37ba32b9b929c11c00791800004c0000003308801cc4e11c6614013d88433884c3\
        8c4280077978077398710ce6000fed100ef4800e330c421ec2c11dcea11c6630053d88433884831bcc033dc8433d8c03\
        3dcc788c7470077b08077948877070077a700376788770208719cc110eec900ee1300f6e300fe3f00ef0500e3310c41d\
        de211cd8211dc2611e6630893bbc833bd04339b4033cbc833c84033bccf0147660077b68073768877268073780877090\
        8770600776280776f8057678877780875f08877118877298877998812ceef00eeee00ef5c00eec300362c8a11ce4a11c\
        cca11ce4a11cdc611cca211cc4811dca6106d6904339c84339984339c84339b8c33894433888033b94c32fbc833cfc82\
        3bd4033bb0c30cc421077c70037a288776808719d1430ef8e006e4200ee7e006f6100ef2c00ee1900fef500ff4000000\
        712000001000000026b00d97ef3cbe1050454144a5030c25610002e623b76d03d270f9cee30b11014c440834c3425840\
        355cbef3f8d2e444044a4d0f35f9c56d1b00c10048030000000000004841534814000000000000005c8971a5eb7e373c\
        5a754ac3e4b23cd24458494c6c050000600000005b0100004458494c0001000010000000540500004243c0de210c0000\
        520100000b82200002000000130000000781239141c80449061032399201840c250508191e048b628014450242920b42\
        a41032143808184b0a32528848901420434688a500193242e4480e909122c4504151818ce183e58a0429460651180000\
        060000001b88e0ffffffff0740da6008ffffffff3f001250010000004918000002000000138260422000000089200000\
        1e00000032224809206485049322a484049322e384a19014124c8a8c0b84a44c10542300250014e608c0608e00990128\
        0618639042e6a8e1f227ec21249fdba86225261fb96d448c3106917b86cb9fb08790fc1068868540412a041a6ad09a23\
        088aa10619a3911b0818462086435c89883a6002501049a6c1000000131472c08774608736688779680372c0870daf50\
        0e6dd00e7a500e6d000f7a300772a0077320076d900e71a0077320076d900e78a0077320076d900e7160077a300772d0\
        06e9300772a0077320076d900e7640077a600774d006e6100776a0077320076d600e7320077a300772d006e6600774a0\
        077640076de00e78a0077160077a300772a007764007439e0000000000000000000000863c0610000100000000000000\
        0c79162000040000000000000018f238400008000000000000009005020000000c000000321e981419114c908c092647\
        c604431a2530025012c5502065501e444aa20c0a6104a04068ce00101dcb200800000000791800004d0000001a034c90\
        460213448f0c6feced4d0c24c625c745c60646c625e606044526864c06c7ec46e6266543104c1006628230141b848198\
        200cc606613028c0cd4d108663c38024c4046182084c10066403422c0c410c0db02170361000f00013042ada10441304\
        0120d11696e6c665caea0bea6d2e8d2eedcd6d82402c130482d910101304a2992010ce8685a8ac0bcb868cd0800dc1c6\
        64caea8b2a4ceeac8c6e82403c13842199200cca06e103830d0bd1591ea60d19a185c186400c360cdc18001b8a892203\
        08a8c2c666d7e6924656e646372508aa90e1b9d895c9cda5bdb94d09882664782e76616c7665725302a30e199ecb1c5a\
        1859995cd31b5919db9420294386e7225736f75627375636372578ea90e1b9d8a595dd25914dd185d1954d09a23a6478\
        2e656e747279506f696e747353023200791800004c0000003308801cc4e11c6614013d88433884c38c42800779780773\
        98710ce6000fed100ef4800e330c421ec2c11dcea11c6630053d88433884831bcc033dc8433d8c033dcc788c7470077b\
        08077948877070077a700376788770208719cc110eec900ee1300f6e300fe3f00ef0500e3310c41dde211cd8211dc261\
        1e6630893bbc833bd04339b4033cbc833c84033bccf0147660077b680737688772680737808770908770600776280776\
        f8057678877780875f08877118877298877998812ceef00eeee00ef5c00eec300362c8a11ce4a11ccca11ce4a11cdc61\
        1cca211cc4811dca6106d6904339c84339984339c84339b8c33894433888033b94c32fbc833cfc823bd4033bb0c30cc4\
        21077c70037a288776808719d1430ef8e006e4200ee7e006f6100ef2c00ee1900fef500ff40000007120000010000000\
        26b00d97ef3cbe1050454144a5030c25610002e623b76d03d270f9cee30b11014c440834c3425840355cbef3f8d2e444\
        044a4d0f35f9c56d1b00c1004803000061200000200000001304412c1000000004000000344aa1e4ca8e48119400b511\
        00000000230609008260e054c5304dc188c1018020182c571150a309017041d9d18421b8a0ec6842215c507634e1182e\
        283b6290002008064618405d471d230609008260608401d4754c316290002008064618405dd70c230609008260608401\
        d47556800000000000000000\
    ";

    /// The compute pipeline the title makes of `container`.
    fn compute_pso(container: &[u8]) -> This {
        let head = ComputeHead {
            root: std::ptr::null(),
            stage: Bytecode {
                code: container.as_ptr(),
                size: container.len(),
            },
        };
        let mut p: This = std::ptr::null();
        assert_eq!(
            create_compute(std::ptr::null(), &head, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        p
    }

    /// `PSO` of the `bias` shader (its translation primed under `name`).
    fn bias_pso(name: &[u8]) -> This {
        prime_translation(
            "compute",
            name,
            translated(
                hex(CS_BIAS),
                vec![user(0, 3, RootType::Other(USER_VIEW_BIAS), 0)],
                vec![3],
                vec![2],
            ),
        );
        compute_pso(name)
    }

    // --- pure helpers (CPU) ------------------------------------------------------------------

    // P7, vk-lead 12-02: a command signature runs as one `Indirect` kind when it has exactly one
    // argument of type draw (0), indexed draw (1), dispatch (2), mesh dispatch (10) or the
    // console's single dispatch (105) at a stride that holds it; a signature that changes root
    // arguments (constants 5, views 3, 4, 6-8), has no or two arguments, or is too tight, is
    // refused.
    // Objective 2 (12-13): the console's mesh arguments are X only (terrain writes (X, 0, 0, 0)),
    // so an `ST_DS_…` pipeline's `DispatchMesh` always goes through the clamp (Y = Z = 1).
    // Wave 38: other mesh calls go direct under `VICTORY_VK_MESH_DIRECT` (on); with it off every
    // mesh call is clamped, as in 295ac0f99. Draws are direct and dispatches never (here) either way.
    #[test]
    fn vk_cpu_mesh_indirect_takes_the_direct_path_only_without_st_ds() {
        // `VICTORY_VK_MESH_YZ_AUDIT` (audit): every mesh call is clamped; draws and
        // dispatches are as without it.
        for audit in [false, true] {
            for mesh_direct in [false, true] {
                for yz_fix in [false, true] {
                    assert_eq!(
                        direct_draw_kind(Indirect::DispatchMesh, yz_fix, mesh_direct, audit),
                        mesh_direct && !yz_fix && !audit,
                        "mesh, yz_fix {yz_fix}, MESH_DIRECT {mesh_direct}, audit {audit}"
                    );
                    let k = |kind| direct_draw_kind(kind, yz_fix, mesh_direct, audit);
                    assert!(k(Indirect::Draw));
                    assert!(k(Indirect::DrawIndexed));
                    assert!(!k(Indirect::Dispatch));
                    assert!(!k(Indirect::DispatchSingle));
                }
            }
        }
        // Default on (nothing in the test's environment names it).
        if std::env::var_os("VICTORY_VK_MESH_DIRECT").is_none()
            && std::env::var_os("VICTORY_AB").is_none()
            && std::env::var_os("VICTORY_BENCH").is_none()
        {
            assert!(mesh_direct_on());
        }
    }

    #[test]
    fn vk_cpu_indirect_signatures_map_to_kinds_and_root_arguments_are_refused() {
        let one = |kind: u32| [[kind, 0, 0, 0]];
        assert_eq!(indirect_kind(16, &one(0)), Some(Indirect::Draw));
        assert_eq!(indirect_kind(20, &one(1)), Some(Indirect::DrawIndexed));
        assert_eq!(indirect_kind(12, &one(2)), Some(Indirect::Dispatch));
        assert_eq!(indirect_kind(12, &one(10)), Some(Indirect::DispatchMesh));
        assert_eq!(indirect_kind(12, &one(105)), Some(Indirect::DispatchSingle));
        assert_eq!(
            indirect_kind(32, &one(2)),
            Some(Indirect::Dispatch),
            "a wider stride is fine"
        );
        assert_eq!(
            indirect_kind(16, &one(1)),
            None,
            "an indexed draw is 20 bytes"
        );
        assert_eq!(indirect_kind(8, &one(2)), None, "a dispatch is 12 bytes");
        for kind in [3, 4, 5, 6, 7, 8, 9, 11, 104] {
            assert_eq!(indirect_kind(64, &one(kind)), None, "argument type {kind}");
        }
        assert_eq!(indirect_kind(16, &[]), None, "no argument");
        assert_eq!(
            indirect_kind(32, &[[5, 1, 2, 0], [0, 0, 0, 0]]),
            None,
            "root constants then a draw"
        );
        assert_eq!(
            indirect_kind(24, &[[0, 0, 0, 0], [2, 0, 0, 0]]),
            None,
            "two commands in a record"
        );
    }

    // P7, vk-lead 12-02: the arguments' range an indirect call names runs from the first
    // command to the end of the last one's arguments (`(max - 1) * stride + arguments`).
    #[test]
    fn vk_cpu_the_arguments_range_ends_with_the_last_commands_arguments() {
        assert_eq!(args_len(Indirect::Draw, 16, 4), 3 * 16 + 16);
        assert_eq!(args_len(Indirect::DrawIndexed, 20, 1), 20);
        assert_eq!(args_len(Indirect::Dispatch, 32, 3), 2 * 32 + 12);
        assert_eq!(args_len(Indirect::DispatchSingle, 12, 0), 12, "no negative");
        assert_eq!(
            args_len(Indirect::Draw, u32::MAX, u32::MAX),
            u64::from(u32::MAX - 1) * u64::from(u32::MAX) + 16,
            "no overflow"
        );
    }

    // P7, vk-lead 12-02: GetTimestampFrequency is the card's ticks per second, from its period
    // in nanoseconds; no period (zero, negative, not a number) gives none (the queue keeps its
    // old answer).
    #[test]
    fn vk_cpu_the_timestamp_frequency_follows_the_cards_period() {
        assert_eq!(ticks_per_second(1.0), Some(1_000_000_000));
        assert_eq!(ticks_per_second(10.0), Some(100_000_000));
        assert_eq!(ticks_per_second(31.25), Some(32_000_000));
        assert_eq!(ticks_per_second(0.0), None);
        assert_eq!(ticks_per_second(-1.0), None);
        assert_eq!(ticks_per_second(f64::NAN), None);
        assert_eq!(ticks_per_second(f64::INFINITY), None);
    }

    // P7, vk-lead 12-02: query types use a pool by family (occlusion and binary occlusion share
    // one, timestamps their own; pipeline statistics and unknown types none), and a resolve
    // splits its range into runs of ended and never-ended queries.
    #[test]
    fn vk_cpu_query_families_and_the_runs_of_a_resolve() {
        assert_eq!(family(0), Some(Family::Occlusion));
        assert_eq!(family(1), Some(Family::Occlusion));
        assert_eq!(family(2), Some(Family::Timestamp));
        assert_eq!(family(3), None, "pipeline statistics write zeros");
        assert_eq!(family(9), None);
        let ended = |i: u32| matches!(i, 1 | 2 | 5);
        assert_eq!(
            runs(ended, 0, 7),
            [
                (0, 1, false),
                (1, 2, true),
                (3, 2, false),
                (5, 1, true),
                (6, 1, false)
            ]
        );
        assert_eq!(runs(ended, 1, 2), [(1, 2, true)]);
        assert_eq!(runs(ended, 3, 0), Vec::<(u32, u32, bool)>::new());
    }

    // Obj 2: a begin skipped as nested clears the query's ended bit, so a query ended in an
    // earlier frame resolves as unwritten (visible) instead of its stale pool count.
    #[test]
    fn a_nested_begin_clears_the_ended_bit_of_its_query() {
        let mut bits = vec![0u64; 2];
        set_bit(&mut bits, 3, true);
        set_bit(&mut bits, 70, true);
        assert!(get_bit(&bits, 3) && get_bit(&bits, 70));
        set_bit(&mut bits, 3, false);
        assert!(!get_bit(&bits, 3), "cleared");
        assert!(get_bit(&bits, 70), "others stay");
        assert_eq!(
            runs(|i| get_bit(&bits, i), 2, 3),
            [(2, 3, false)],
            "a resolve of the cleared query is unwritten"
        );
        // Out of range is ignored.
        set_bit(&mut bits, 500, true);
        assert!(!get_bit(&bits, 500));
    }

    // `VICTORY_VK_ALL_QUERIES_VISIBLE` on: occlusion (0) and binary occlusion (1) queries open no
    // card query and resolve to the D3D12 path's values (1 << 20 and 1), ended or not;
    // timestamps (2) and pipeline statistics (3) are as with it off.
    #[test]
    fn vk_cpu_all_queries_visible_resolves_occlusion_as_d3d12() {
        const BINARY: u32 = victory_decode::misc::BINARY;
        for skipped in [false, true] {
            for ended in [false, true] {
                assert_eq!(
                    resolve_fill(OCCLUSION, ended, true, skipped),
                    Fill::Value(1 << 20)
                );
                assert_eq!(resolve_fill(BINARY, ended, true, skipped), Fill::Value(1));
                assert_eq!(
                    resolve_fill(TIMESTAMP, ended, true, skipped),
                    resolve_fill(TIMESTAMP, ended, false, skipped),
                    "timestamps unchanged"
                );
            }
            assert_eq!(resolve_fill(TIMESTAMP, true, true, skipped), Fill::Copy);
            assert_eq!(resolve_fill(TIMESTAMP, false, true, skipped), Fill::Zero);
            assert_eq!(resolve_fill(STATISTICS, false, true, skipped), Fill::Zero);
        }
        assert!(!query_runs(OCCLUSION, true));
        assert!(!query_runs(BINARY, true));
        assert!(query_runs(TIMESTAMP, true), "a timestamp still runs");
        // Default on (nothing in the test's environment names it).
        if std::env::var_os("VICTORY_VK_ALL_QUERIES_VISIBLE").is_none()
            && std::env::var_os("VICTORY_AB").is_none()
        {
            assert!(all_queries_visible());
        }
    }

    // `VICTORY_VK_ALL_QUERIES_VISIBLE=0`: as before, ended queries copy the pool's results and
    // never-ended occlusion ones are visible only under `VICTORY_VK_SKIPPED_QUERY_VISIBLE`.
    #[test]
    fn vk_cpu_all_queries_visible_off_keeps_the_card_queries() {
        const BINARY: u32 = victory_decode::misc::BINARY;
        for kind in [OCCLUSION, BINARY, TIMESTAMP] {
            assert!(query_runs(kind, false), "kind {kind} runs on the card");
            for skipped in [false, true] {
                assert_eq!(resolve_fill(kind, true, false, skipped), Fill::Copy);
            }
        }
        assert_eq!(
            resolve_fill(OCCLUSION, false, false, true),
            Fill::Value(1 << 20)
        );
        assert_eq!(resolve_fill(BINARY, false, false, true), Fill::Value(1));
        assert_eq!(resolve_fill(OCCLUSION, false, false, false), Fill::Zero);
        assert_eq!(resolve_fill(BINARY, false, false, false), Fill::Zero);
        assert_eq!(resolve_fill(TIMESTAMP, false, false, true), Fill::Zero);
        assert_eq!(resolve_fill(STATISTICS, false, false, true), Fill::Zero);
    }

    #[test]
    fn visible_qwords_are_little_endian_and_chunked_by_the_caller() {
        let d = qwords(1 << 20, 24);
        assert_eq!(d.len(), 24);
        for q in d.chunks(8) {
            assert_eq!(u64::from_le_bytes(q.try_into().unwrap()), 1 << 20);
        }
        assert!(qwords(1, 0).is_empty());
        assert_eq!(runs(|_| true, 4, 3), [(4, 3, true)]);
        assert_eq!(runs(|_| true, u32::MAX - 1, 5), [(u32::MAX - 1, 1, true)]);
    }

    // --- under vk, on the card ---------------------------------------------------------------

    /// Runs the test in a child with the vk backend (latched once per process). `true` in the
    /// child, where the test does its work. Run through `gpu-test.sh` (it sets
    /// `VICTORY_GPU_LOCK`, which the child inherits). The `gpu_vk_` tests run the card's
    /// occlusion queries (`VICTORY_VK_ALL_QUERIES_VISIBLE=0`); the `gpu_vkvis_` ones, in a
    /// child of their own, the default (all visible).
    fn in_vk(test: &str) -> bool {
        if crate::backend::selected() == crate::backend::Backend::Vk {
            return true;
        }
        let (group, filter, visible) = if test.starts_with("gpu_vkvis_") {
            ("vkvalues-visible", "vklist::values::tests::gpu_vkvis_", "1")
        } else {
            ("vkvalues", "vklist::values::tests::gpu_vk_", "0")
        };
        crate::test_child::run_in_child(
            group,
            &[filter],
            &[
                ("VICTORY_BACKEND", "vk"),
                ("VICTORY_VK_VVL", "1"),
                ("VICTORY_VK_ALL_QUERIES_VISIBLE", visible),
            ],
            &format!("{test}: the backend is chosen once per process"),
        );
        false
    }

    /// In the child: the vk backend exists, and the arena glue is attached.
    fn backend() -> &'static Backend {
        crate::vk_arenas::register();
        crate::backend::vk().expect("the vk backend is made in the child")
    }

    fn vvl_clean() {
        let (errors, _warnings, first) = victory_vk::device::take_messages();
        assert_eq!(errors, 0, "validation errors: {first:?}");
    }

    /// 32 MiB of write-watched title memory, a class A reservation the card imports when it
    /// first names an address in it. Never freed.
    fn title() -> usize {
        static AT: OnceLock<usize> = OnceLock::new();
        *AT.get_or_init(|| {
            backend();
            let mem = victory_vk::platform::host_alloc(32 * MIB, true).expect("title memory");
            assert!(mem.write_watch, "the title's memory is write-watched");
            let (at, len) = (mem.ptr as usize, mem.len);
            // Class A: cached private memory, reserved and committed at once.
            crate::vk_arenas::on_reserved(at, len, 0x2004, 0x3000);
            crate::vk_arenas::on_committed(at, len);
            at
        })
    }

    /// The title writes `words` at `at`.
    fn put_words(at: usize, words: &[u32]) {
        for (i, w) in words.iter().enumerate() {
            // SAFETY: inside the title memory of `title`, 4-aligned, nothing else uses it.
            unsafe { ((at + i * 4) as *mut u32).write_volatile(*w) };
        }
    }

    /// `n` words at `at`.
    fn get_words(at: usize, n: usize) -> Vec<u32> {
        (0..n)
            // SAFETY: as `put_words`.
            .map(|i| unsafe { ((at + i * 4) as *const u32).read_volatile() })
            .collect()
    }

    /// The 64-bit value at `at`.
    fn get_u64(at: usize) -> u64 {
        let w = get_words(at, 2);
        u64::from(w[0]) | u64::from(w[1]) << 32
    }

    fn release(o: This) -> u32 {
        slot::<extern "system" fn(This) -> u32>(o, 0x10)(o)
    }

    fn dev() -> This {
        crate::device::device()
    }

    /// Whether `done` became true within `limit` (polled).
    fn within(limit: Duration, mut done: impl FnMut() -> bool) -> bool {
        let start = Instant::now();
        loop {
            if done() {
                return true;
            }
            if start.elapsed() >= limit {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// A buffer resource of `bytes` over title memory at `at` (the title's device method 0x428).
    fn buffer_at(at: usize, bytes: u32) -> This {
        let mut desc = [0u32; 14];
        desc[0] = 1; // a buffer
        desc[4] = bytes; // width (low word of 64 bits)
        desc[6] = 1; // height
        desc[7] = 1 | 1 << 16; // one slice, one mip
        desc[9] = 1; // samples
        desc[11] = 1; // row major
        let mut out: This = std::ptr::null();
        let create = slot::<
            extern "system" fn(
                This,
                u64,
                *const [u32; 14],
                u32,
                *const u8,
                *const Iid,
                *mut This,
            ) -> HRESULT,
        >(dev(), 0x428);
        assert_eq!(
            create(
                dev(),
                at as u64,
                &desc,
                u32::MAX,
                std::ptr::null(),
                &crate::resource::PAGEABLE_IIDS[0],
                &mut out
            ),
            S_OK
        );
        out
    }

    /// `CreateQueryHeap` of the title's heap type `kind` (0 occlusion, 1 timestamp, 2 pipeline
    /// statistics) with `count` queries.
    fn query_heap(kind: u32, count: u32) -> This {
        let desc = [kind, count, 0u32];
        let mut out: This = std::ptr::null();
        let create = slot::<
            extern "system" fn(This, *const [u32; 3], *const Iid, *mut This) -> HRESULT,
        >(dev(), 0x138);
        assert_eq!(
            create(dev(), &desc, &crate::resource::PAGEABLE_IIDS[0], &mut out),
            S_OK
        );
        out
    }

    /// `CreateCommandSignature` of one record `stride` bytes with these arguments.
    fn signature(stride: u32, arguments: &[[u32; 4]]) -> This {
        #[repr(C)]
        struct Desc {
            stride: u32,
            count: u32,
            arguments: *const [u32; 4],
            nodes: u32,
        }
        let desc = Desc {
            stride,
            count: arguments.len() as u32,
            arguments: arguments.as_ptr(),
            nodes: 0,
        };
        let mut out: This = std::ptr::null();
        let create = slot::<
            extern "system" fn(This, *const Desc, This, *const Iid, *mut This) -> HRESULT,
        >(dev(), 0x148);
        assert_eq!(
            create(
                dev(),
                &desc,
                std::ptr::null(),
                &crate::signature::SIGNATURE_IIDS[0],
                &mut out
            ),
            S_OK
        );
        out
    }

    // The list's methods, by their slot in the title's (older) list layout.
    fn allocator() -> This {
        let mut a: This = std::ptr::null();
        let create =
            slot::<extern "system" fn(This, u32, *const Iid, *mut This) -> HRESULT>(dev(), 0x48);
        assert_eq!(create(dev(), 0, &ALLOCATOR_IIDS[0], &mut a), S_OK);
        a
    }
    fn new_list(allocator: This, pipeline: This) -> This {
        let mut l: This = std::ptr::null();
        let create = slot::<
            extern "system" fn(This, u32, u32, This, This, *const Iid, *mut This) -> HRESULT,
        >(dev(), 0x60);
        assert_eq!(
            create(dev(), 0, 0, allocator, pipeline, &LIST_IIDS[0], &mut l),
            S_OK
        );
        l
    }
    fn close(l: This) -> HRESULT {
        slot::<extern "system" fn(This) -> HRESULT>(l, 0x48)(l)
    }
    fn dispatch(l: This, x: u32, y: u32, z: u32) {
        slot::<extern "system" fn(This, u32, u32, u32)>(l, 0x70)(l, x, y, z);
    }
    fn set_pipeline(l: This, p: This) {
        slot::<extern "system" fn(This, This)>(l, 0xc8)(l, p);
    }
    fn compute_srv(l: This, root: u32, address: u64) {
        slot::<extern "system" fn(This, u32, u64)>(l, 0x158)(l, root, address);
    }
    fn compute_uav(l: This, root: u32, address: u64) {
        slot::<extern "system" fn(This, u32, u64)>(l, 0x168)(l, root, address);
    }
    fn write32(l: This, address: u64, value: u32) {
        slot::<extern "system" fn(This, u64, u32, u32, u32)>(l, 0x228)(l, address, value, 0, 0);
    }
    fn write64(l: This, address: u64, value: u64, flags: u32) {
        slot::<extern "system" fn(This, u64, u64, u32, u32)>(l, 0x230)(l, address, value, 0, flags);
    }
    #[allow(dead_code)]
    fn wait_value(l: This, address: u64, comparison: u32, reference: u64) {
        slot::<extern "system" fn(This, u64, u32, u64)>(l, 0x238)(
            l, address, comparison, reference,
        );
    }
    fn wait_value64(l: This, address: u64, comparison: u32, reference: u64) {
        slot::<extern "system" fn(This, u64, u32, u64)>(l, 0x240)(
            l, address, comparison, reference,
        );
    }
    fn begin_query(l: This, heap: This, kind: u32, index: u32) {
        slot::<extern "system" fn(This, This, u32, u32)>(l, 0xe0)(l, heap, kind, index);
    }
    fn end_query(l: This, heap: This, kind: u32, index: u32) {
        slot::<extern "system" fn(This, This, u32, u32)>(l, 0xe8)(l, heap, kind, index);
    }
    fn resolve_query_data(
        l: This,
        heap: This,
        kind: u32,
        first: u32,
        queries: u32,
        buffer: This,
        offset: u64,
    ) {
        slot::<extern "system" fn(This, This, u32, u32, u32, This, u64)>(l, 0xf0)(
            l, heap, kind, first, queries, buffer, offset,
        );
    }
    fn execute_indirect(
        l: This,
        signature: This,
        max: u32,
        arguments: This,
        offset: u64,
        count: This,
        count_offset: u64,
    ) {
        slot::<extern "system" fn(This, This, u32, This, u64, This, u64)>(l, 0x1d8)(
            l,
            signature,
            max,
            arguments,
            offset,
            count,
            count_offset,
        );
    }

    /// A fence at 0.
    fn fence() -> This {
        let mut f: This = std::ptr::null();
        assert_eq!(
            crate::fence::create(std::ptr::null(), 0, 0, &FENCE_IIDS[0], &mut f),
            S_OK
        );
        assert!(crate::fence::vk_of(f).is_some(), "a vk fence");
        f
    }
    fn completed(f: This) -> u64 {
        slot::<extern "system" fn(This) -> u64>(f, 0x40)(f)
    }
    fn queue_signal(q: This, f: This, value: u64) -> HRESULT {
        slot::<extern "system" fn(This, This, u64) -> HRESULT>(q, 0x70)(q, f, value)
    }
    /// The queue's `GetTimestampFrequency`.
    fn frequency(q: This) -> u64 {
        let mut hz = 0u64;
        assert_eq!(
            slot::<extern "system" fn(This, *mut u64) -> HRESULT>(q, 0x80)(q, &mut hz),
            S_OK
        );
        hz
    }

    /// Executes `lists` on a new queue of `kind` (0 direct, 2 compute) and waits (10 s) for a
    /// title fence the queue signals behind them.
    fn run_on(kind: u32, lists: &[This]) {
        let (q, f) = (queue(kind), fence());
        execute_lists(q, lists);
        assert_eq!(queue_signal(q, f, 1), S_OK);
        assert!(
            within(Duration::from_secs(10), || completed(f) == 1),
            "the lists ran and the fence reached 1"
        );
        for o in [f, q] {
            assert_eq!(release(o), 0);
        }
    }

    // P7, vk-lead 12-02: a list writes values (32 and 64 bits) and a second queue's list waits
    // for the 64-bit one, then copies words by a dispatch. Nothing is stored when the title
    // records the writes (the D3D12 fallback's record-time store is not taken); the waiter,
    // executed first on the compute queue, is held (its fence stays at 0, its copy not run,
    // for 300 ms); once the writer's list has run on the graphics queue the waiter's copy sees
    // the values, and both stores are in memory. VVL clean.
    #[test]
    fn gpu_vk_a_value_written_by_one_queue_releases_a_wait_on_another() {
        if !in_vk("gpu_vk_a_value_written_by_one_queue_releases_a_wait_on_another") {
            return;
        }
        backend();
        let base = title();
        let (flag32, flag64, src, dst) =
            (base + 0x1000, base + 0x1100, base + 0x2000, base + 0x3000);
        let want: Vec<u32> = (0..8).map(|i| 0x700 + i).collect();
        put_words(flag32, &[0, 0]);
        put_words(flag64, &[0, 0]);
        put_words(src, &want);
        put_words(dst, &[0; 8]);
        let pso = bias_pso(b"p7 test container: bias (waits)");
        let a = allocator();
        let before = counts();

        let waiter = new_list(a, pso);
        wait_value64(waiter, flag64 as u64, 3, 0x1_0000_0077);
        compute_srv(waiter, 3, src as u64);
        compute_uav(waiter, 2, dst as u64);
        dispatch(waiter, 1, 1, 1);
        assert_eq!(close(waiter), S_OK);
        let writer = new_list(a, std::ptr::null());
        write32(writer, flag32 as u64, 0x55);
        write64(writer, flag64 as u64, 0x1_0000_0077, 0);
        assert_eq!(close(writer), S_OK);
        assert_eq!(
            (get_words(flag32, 1), get_u64(flag64)),
            (vec![0], 0),
            "nothing is stored at record time"
        );

        let (compute, graphics) = (queue(2), queue(0));
        let (done_waiting, done_writing) = (fence(), fence());
        execute_lists(compute, &[waiter]);
        assert_eq!(queue_signal(compute, done_waiting, 1), S_OK);
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!(completed(done_waiting), 0, "the waiter is held");
        assert_eq!(get_words(dst, 8), [0; 8], "its copy has not run");
        execute_lists(graphics, &[writer]);
        assert_eq!(queue_signal(graphics, done_writing, 1), S_OK);
        assert!(
            within(Duration::from_secs(10), || completed(done_waiting) == 1
                && completed(done_writing) == 1),
            "the writer ran and released the waiter"
        );
        assert_eq!(get_words(dst, 8), want, "the waiter's copy ran");
        assert_eq!(get_words(flag32, 1), [0x55], "the 32-bit write");
        assert_eq!(get_u64(flag64), 0x1_0000_0077, "the 64-bit write");
        let after = counts();
        assert_eq!(after.writes - before.writes, 2);
        assert_eq!(after.waits - before.waits, 1);
        assert_eq!(after.unresolved, before.unresolved);
        assert_eq!(after.unaligned, before.unaligned);
        for o in [
            done_waiting,
            done_writing,
            compute,
            graphics,
            waiter,
            writer,
            a,
            pso,
        ] {
            assert_eq!(release(o), 0);
        }
        vvl_clean();
    }

    // P7, vk-lead 12-02: WriteValue64 with flag 1 stores the card's timestamp in ticks, and the
    // queue's GetTimestampFrequency is the card's (1e9 / period): two writes one known sleep
    // (200 ms) apart differ by about frequency x sleep (+-50%). A write with flag 2 (the
    // system timestamp) is skipped and counted, its memory left alone. VVL clean.
    #[test]
    fn gpu_vk_gpu_timestamps_agree_with_the_queues_frequency() {
        if !in_vk("gpu_vk_gpu_timestamps_agree_with_the_queues_frequency") {
            return;
        }
        let b = backend();
        let base = title();
        let (first, second, system) = (base + 0x4000, base + 0x4010, base + 0x4020);
        put_words(first, &[0, 0]);
        put_words(second, &[0, 0]);
        put_words(system, &[0xaaaa_aaaa, 0xaaaa_aaaa]);
        let a = allocator();
        let q = queue(0);
        let hz = frequency(q);
        let period_ns = QueryHeap::period_ns(&b.dev);
        assert!(
            (hz as f64 * period_ns / 1e9 - 1.0).abs() < 1e-6,
            "{hz} ticks a second at {period_ns} ns a tick"
        );
        let before = counts();

        let l = new_list(a, std::ptr::null());
        write64(l, first as u64, 0, 1);
        write64(l, system as u64, 0, 2);
        assert_eq!(close(l), S_OK);
        run_on(0, &[l]);
        std::thread::sleep(Duration::from_millis(200));
        let l2 = new_list(a, std::ptr::null());
        write64(l2, second as u64, 0, 1);
        assert_eq!(close(l2), S_OK);
        run_on(0, &[l2]);

        let (t0, t1) = (get_u64(first), get_u64(second));
        assert!(t0 > 0 && t1 > t0, "ticks {t0} then {t1}");
        let seconds = (t1 - t0) as f64 / hz as f64;
        assert!(
            (0.1..=0.3).contains(&seconds),
            "{seconds} s between the writes, for a 0.2 s sleep"
        );
        assert_eq!(
            get_words(system, 2),
            [0xaaaa_aaaa; 2],
            "the system timestamp is not stored"
        );
        let after = counts();
        assert_eq!(after.timestamps - before.timestamps, 2);
        assert_eq!(after.system_timestamps - before.system_timestamps, 1);
        for o in [l, l2, q, a] {
            assert_eq!(release(o), 0);
        }
        vvl_clean();
    }

    /// Words `0x500 + i` and 64 words of 0xdead_beef.
    fn indirect_memory(src: usize, dst: usize) {
        put_words(src, &(0..64).map(|i| 0x500 + i).collect::<Vec<u32>>());
        put_words(dst, &[0xdead_beef; 64]);
    }

    /// What `groups` groups of the bias shader write into `dst`: the first `8 * groups` words
    /// are the source's, the rest as they were.
    fn copied(groups: usize) -> Vec<u32> {
        (0..64)
            .map(|i| {
                if i < 8 * groups {
                    0x500 + i as u32
                } else {
                    0xdead_beef
                }
            })
            .collect()
    }

    // P7, vk-lead 12-02: ExecuteIndirect of a dispatch signature (stride 12) with a count buffer,
    // through the vtables: two commands of 3 and 5 groups of the bias shader (8 dwords a group)
    // run as many as the count says (0: nothing is written; 1: 24 words; 2: 40), and without a
    // count buffer all of `max` run. A dispatch recorded before it (which may write the
    // arguments) makes the clamp run inline: the same words. A signature that changes root
    // arguments is skipped and counted (`indirect_args`). VVL clean.
    #[test]
    fn gpu_vk_execute_indirect_of_a_dispatch_runs_the_counted_commands() {
        if !in_vk("gpu_vk_execute_indirect_of_a_dispatch_runs_the_counted_commands") {
            return;
        }
        backend();
        let base = title();
        let (args, count, src, dst) = (base + 0x4000, base + 0x5000, base + 0x6000, base + 0x7000);
        put_words(args, &[3, 1, 1, 5, 1, 1]);
        let (args_buffer, count_buffer) = (buffer_at(args, 256), buffer_at(count, 16));
        let sig = signature(12, &[[2, 0, 0, 0]]);
        let rooted = signature(16, &[[5, 0, 1, 2], [2, 0, 0, 0]]);
        let pso = bias_pso(b"p7 test container: bias (indirect)");
        let a = allocator();
        let before = counts();

        let run_case = |n: Option<u32>, first_dispatch: bool| {
            indirect_memory(src, dst);
            if let Some(n) = n {
                put_words(count, &[n]);
            }
            let l = new_list(a, pso);
            compute_srv(l, 3, src as u64);
            compute_uav(l, 2, dst as u64);
            if first_dispatch {
                dispatch(l, 1, 1, 1);
            }
            let counted = if n.is_some() {
                count_buffer
            } else {
                std::ptr::null()
            };
            execute_indirect(l, sig, 2, args_buffer, 0, counted, 0);
            assert_eq!(close(l), S_OK);
            run_on(0, &[l]);
            assert_eq!(release(l), 0);
            get_words(dst, 64)
        };
        assert_eq!(
            run_case(Some(0), false),
            copied(0),
            "a count of 0 writes nothing"
        );
        assert_eq!(
            run_case(Some(1), false),
            copied(3),
            "one command of 3 groups"
        );
        assert_eq!(
            run_case(Some(2), false),
            copied(5),
            "two commands, the larger 5 groups"
        );
        assert_eq!(
            run_case(None, false),
            copied(5),
            "no count buffer: all of max"
        );
        assert_eq!(
            run_case(Some(1), true),
            copied(3),
            "after a dispatch (an inline clamp): one command of 3 groups"
        );
        assert_eq!(
            run_case(Some(0), true),
            copied(1),
            "after a dispatch, a count of 0: only that dispatch's 8 words"
        );

        // A signature that changes root arguments: skipped, counted, nothing runs.
        indirect_memory(src, dst);
        let l = new_list(a, pso);
        compute_srv(l, 3, src as u64);
        compute_uav(l, 2, dst as u64);
        execute_indirect(l, rooted, 2, args_buffer, 0, std::ptr::null(), 0);
        assert_eq!(close(l), S_OK);
        run_on(0, &[l]);
        assert_eq!(
            get_words(dst, 64),
            copied(0),
            "a rooted signature runs nothing"
        );
        let after = counts();
        assert_eq!(after.indirects - before.indirects, 6);
        assert_eq!(after.indirect_args - before.indirect_args, 1);
        assert_eq!(after.indirect_misses, before.indirect_misses);
        for o in [l, sig, rooted, args_buffer, count_buffer, a, pso] {
            assert_eq!(release(o), 0);
        }
        vvl_clean();
    }

    // P7, vk-lead 12-02: an occlusion query around a draw (P5b's triangle over all of a 64 x 64
    // target, then a binary one around its top half, then an empty one), resolved by
    // ResolveQueryData into a title buffer: the count is the covered pixels (4096), the binary
    // result is not zero, the empty one is 0, a query no recording ended resolves as 0 and a
    // pipeline-statistics resolve writes 88 zero bytes and no more (counted). VVL clean.
    #[test]
    fn gpu_vk_an_occlusion_query_around_a_draw_resolves_to_the_covered_pixels() {
        if !in_vk("gpu_vk_an_occlusion_query_around_a_draw_resolves_to_the_covered_pixels") {
            return;
        }
        backend();
        let base = title();
        let at = base + 0x8000;
        put_words(at, &[0xdead_beef; 64]);
        let results = buffer_at(at, 256);
        let heap = query_heap(0, 4);
        let (rt, mut rtv_memory) = (render_target(28), Vec::new());
        let handle = make_rtv(rt, Some([28, 4, 0, 0, 0, 0]), &mut rtv_memory);
        let pso = triangle_pso("p7 occlusion");
        let a = allocator();
        let l = new_list(a, pso);
        let before = counts();
        set_targets(l, &handle);
        set_viewport(l, [0.0, 0.0, 64.0, 64.0, 0.0, 1.0]);
        set_scissor(l, [0, 0, 64, 64]);
        set_topology(l, 4);
        set_pipeline(l, pso);
        graphics_constants(l, 1, &color(1.0, 0.0, 0.0, 1.0));
        // The whole target, an occlusion query.
        graphics_constants(l, 0, &[0]);
        begin_query(l, heap, 0, 0);
        draw(l, 3);
        end_query(l, heap, 0, 0);
        // Its top half, a binary one.
        graphics_constants(l, 0, &[1]);
        begin_query(l, heap, 1, 1);
        draw(l, 3);
        end_query(l, heap, 1, 1);
        // No draw at all.
        begin_query(l, heap, 0, 2);
        end_query(l, heap, 0, 2);
        resolve_query_data(l, heap, 0, 0, 1, results, 0);
        resolve_query_data(l, heap, 1, 1, 1, results, 8);
        resolve_query_data(l, heap, 0, 2, 1, results, 16);
        // Query 3 was never ended.
        resolve_query_data(l, heap, 0, 3, 1, results, 24);
        // Pipeline statistics: 88 bytes of zeros.
        resolve_query_data(l, heap, 3, 0, 1, results, 32);
        assert_eq!(close(l), S_OK);
        run_on(0, &[l]);

        assert_eq!(
            get_u64(at),
            64 * 64,
            "an occlusion query counts the covered pixels"
        );
        let binary = get_u64(at + 8);
        assert!(
            (1..=64 * 32).contains(&binary),
            "a binary query sees the top half: {binary}"
        );
        assert_eq!(get_u64(at + 16), 0, "a query around no draw");
        assert_eq!(
            get_u64(at + 24),
            1 << 20,
            "a query no recording ended is visible, as on D3D12"
        );
        assert_eq!(get_words(at + 32, 22), [0; 22], "88 bytes of statistics");
        assert_eq!(get_words(at + 120, 8), [0xdead_beef; 8], "and no more");
        let after = counts();
        assert_eq!(after.begins - before.begins, 3);
        assert_eq!(after.ends - before.ends, 3);
        assert_eq!(
            after.resets - before.resets,
            3,
            "each query is reset before its begin"
        );
        assert_eq!(after.resolves - before.resolves, 3);
        assert_eq!(after.unwritten - before.unwritten, 1);
        assert_eq!(after.stats_zeros - before.stats_zeros, 1);
        assert_eq!(after.nested, before.nested);
        assert_eq!(after.unmatched, before.unmatched);
        assert_eq!(after.heap_refused, before.heap_refused);
        for o in [l, a, pso, rt, heap, results] {
            assert_eq!(release(o), 0);
        }
        vvl_clean();
    }

    // `VICTORY_VK_ALL_QUERIES_VISIBLE` (default on): the same occlusion and binary queries around
    // draws, an empty one and one never ended all resolve to the D3D12 path's values (1 << 20,
    // 1) with no card query: no begin, end or reset, no pool. VVL clean.
    #[test]
    fn gpu_vkvis_occlusion_queries_resolve_visible_with_no_card_query() {
        if !in_vk("gpu_vkvis_occlusion_queries_resolve_visible_with_no_card_query") {
            return;
        }
        backend();
        let base = title();
        let at = base + 0xa000;
        put_words(at, &[0xdead_beef; 16]);
        let results = buffer_at(at, 64);
        let heap = query_heap(0, 4);
        let (rt, mut rtv_memory) = (render_target(28), Vec::new());
        let handle = make_rtv(rt, Some([28, 4, 0, 0, 0, 0]), &mut rtv_memory);
        let pso = triangle_pso("p7 all visible");
        let a = allocator();
        let l = new_list(a, pso);
        let before = counts();
        set_targets(l, &handle);
        set_viewport(l, [0.0, 0.0, 64.0, 64.0, 0.0, 1.0]);
        set_scissor(l, [0, 0, 64, 64]);
        set_topology(l, 4);
        set_pipeline(l, pso);
        graphics_constants(l, 1, &color(1.0, 0.0, 0.0, 1.0));
        graphics_constants(l, 0, &[0]);
        begin_query(l, heap, 0, 0);
        draw(l, 3);
        end_query(l, heap, 0, 0);
        begin_query(l, heap, 1, 1);
        draw(l, 3);
        end_query(l, heap, 1, 1);
        begin_query(l, heap, 0, 2);
        end_query(l, heap, 0, 2);
        resolve_query_data(l, heap, 0, 0, 1, results, 0);
        resolve_query_data(l, heap, 1, 1, 1, results, 8);
        resolve_query_data(l, heap, 0, 2, 2, results, 16);
        assert_eq!(close(l), S_OK);
        run_on(0, &[l]);
        assert_eq!(get_u64(at), 1 << 20, "occlusion: visible, as on D3D12");
        assert_eq!(get_u64(at + 8), 1, "binary occlusion: visible");
        assert_eq!(get_u64(at + 16), 1 << 20, "around no draw: visible");
        assert_eq!(get_u64(at + 24), 1 << 20, "never ended: visible");
        assert_eq!(get_words(at + 32, 8), [0xdead_beef; 8], "and no more");
        let after = counts();
        assert_eq!(after.all_visible - before.all_visible, 3);
        assert_eq!(after.visible_resolved - before.visible_resolved, 4);
        assert_eq!(after.begins, before.begins, "no card query begun");
        assert_eq!(after.ends, before.ends);
        assert_eq!(after.resets, before.resets);
        assert_eq!(after.resolves, before.resolves);
        assert_eq!(after.unmatched, before.unmatched, "no end is unmatched");
        assert_eq!(after.nested, before.nested);
        for o in [l, a, pso, rt, heap, results] {
            assert_eq!(release(o), 0);
        }
        vvl_clean();
    }

    // P7, vk-lead 12-02: timestamp queries of a heap (EndQuery of type 2) resolve to the card's
    // ticks in order, a query nobody wrote resolves to 0, and a second recording that writes
    // the same queries again (each reset first, outside any pass) gives later ticks. VVL clean.
    // (A timestamp nobody wrote stays zero: only occlusion queries resolve as visible.)
    #[test]
    fn gpu_vk_timestamp_queries_resolve_what_was_written_and_zero_the_rest() {
        if !in_vk("gpu_vk_timestamp_queries_resolve_what_was_written_and_zero_the_rest") {
            return;
        }
        backend();
        let base = title();
        let at = base + 0xa000;
        put_words(at, &[0xdead_beef; 16]);
        let results = buffer_at(at, 64);
        let heap = query_heap(1, 4);
        let a = allocator();
        let before = counts();
        let record = || {
            let l = new_list(a, std::ptr::null());
            end_query(l, heap, 2, 0);
            end_query(l, heap, 2, 1);
            resolve_query_data(l, heap, 2, 0, 3, results, 0);
            assert_eq!(close(l), S_OK);
            run_on(0, &[l]);
            assert_eq!(release(l), 0);
            (get_u64(at), get_u64(at + 8), get_u64(at + 16))
        };
        let (first, second, never) = record();
        assert!(first > 0 && second >= first, "ticks {first} then {second}");
        assert_eq!(never, 0, "a query nobody wrote");
        assert_eq!(
            get_words(at + 24, 2),
            [0xdead_beef; 2],
            "no more than asked"
        );
        let (again, _, _) = record();
        assert!(
            again > second,
            "the second recording's ticks {again} come later"
        );
        let after = counts();
        assert_eq!(after.stamp_ends - before.stamp_ends, 4);
        assert_eq!(after.resets - before.resets, 4);
        assert_eq!(after.unwritten - before.unwritten, 2);
        for o in [a, heap, results] {
            assert_eq!(release(o), 0);
        }
        vvl_clean();
    }
    // vk-lead 12-02 (P7 follow-up): a resolve copies with WAIT, so a query that a recorded list
    // ended but the card never ran (the list was never executed) must still be available: the
    // pool is primed at creation (`QueryHeap::record_prime`). The resolve finishes and reads the
    // primed result (occlusion 0; a timestamp, any value but the old bytes). Not run on the
    // code before: there the copy could wait for ever and hang the card.
    #[test]
    fn gpu_vk_a_resolve_of_a_query_no_executed_list_ended_finishes() {
        if !in_vk("gpu_vk_a_resolve_of_a_query_no_executed_list_ended_finishes") {
            return;
        }
        backend();
        let base = title();
        let at = base + 0x9000;
        put_words(at, &[0xdead_beef; 8]);
        let results = buffer_at(at, 64);
        let (occlusion, stamps) = (query_heap(0, 4), query_heap(1, 4));
        let pso = bias_pso(b"p7 prime container");
        let a = allocator();
        // Ended by a recording that never runs.
        let never = new_list(a, pso);
        begin_query(never, occlusion, 0, 2);
        end_query(never, occlusion, 0, 2);
        end_query(never, stamps, 2, 1);
        assert_eq!(close(never), S_OK);
        let l = new_list(a, pso);
        resolve_query_data(l, occlusion, 0, 2, 1, results, 0);
        resolve_query_data(l, stamps, 2, 1, 1, results, 8);
        assert_eq!(close(l), S_OK);
        run_on(0, &[l]);
        assert_eq!(get_u64(at), 0, "the primed occlusion result");
        assert_ne!(
            get_u64(at + 8),
            0xdead_beef_dead_beef,
            "the primed timestamp was copied"
        );
        for o in [never, l, a, pso, occlusion, stamps] {
            assert_eq!(release(o), 0);
        }
        vvl_clean();
    }
}
