//! What the value, indirect and query calls did, and the periodic line.

use super::*;

// ---- counters ---------------------------------------------------------

/// The counters of [`Counts`], by place in [`COUNTS`].
#[derive(Clone, Copy)]
pub(super) enum C {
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

pub(super) fn name(which: C) -> &'static str {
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
pub(super) fn count(which: C, n: u64) {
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

/// Counts a skip and says it the first time, per reason.
pub(super) fn bad(which: C, detail: &str) {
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
    /// [`all_queries_visible`](super::queries::all_queries_visible) (they resolve visible).
    pub all_visible: u64,
    /// Occlusion queries resolved visible under [`all_queries_visible`](super::queries::all_queries_visible).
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

pub(super) fn note_recent(address: u64, value: u64, wide: bool) {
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
    if super::super::mesh_audit::on() {
        let (audited, hits, pipelines, st_ds) = super::super::mesh_audit::totals();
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
