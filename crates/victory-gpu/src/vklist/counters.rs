//! What the list side did since the process began, why calls were skipped,
//! and the periodic line.

use super::*;

// ---- counters ---------------------------------------------------------

/// Why a draw, a dispatch or a list was skipped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Skip {
    /// No pipeline is set, or it is not a vk one.
    NoPipeline,
    /// The pipeline has no vk pipeline (refused at create, or the compile
    /// pool failed it).
    Refused,
    /// A dispatch with a graphics pipeline, or the reverse.
    WrongKind,
    /// The shader finds title memory by address (`SLOT_MEMORY`,
    /// `USER_MEMORY_BASE`): not supported under vk yet.
    MemoryPath,
    /// The shader reads a host-owned root view this build lacks.
    HostView,
    /// The recording failed earlier.
    Failed,
    /// A draw with no render target and no depth target bound.
    NoTargets,
    /// A topology vk has no pipeline class for yet (quads, fans, loops, quad
    /// strips, patches) or none set.
    Topology,
    /// A vertex or index buffer the draw reads is not set or did not resolve.
    NoBuffers,
    /// A bound target's format is one the card cannot render to
    /// (`unrenderable_target`).
    UnrenderableTarget,
    /// The pipeline is not made yet and the title thread has used its wait
    /// budget ([`WaitBudget`]).
    NotReady,
    /// A stage of the title's ray-tracing structure builder, which is off.
    Builder,
}

pub(super) const SKIPS: usize = 12;
const SKIP_NAMES: [&str; SKIPS] = [
    "no vk pipeline set",
    "pipeline refused",
    "wrong kind of pipeline",
    "memory directory path",
    "host-owned root view",
    "recording failed",
    "no targets",
    "topology not supported",
    "vertex or index buffer missing",
    "unrenderable_target",
    "pipeline not ready (wait budget)",
    "ray-tracing structure builder off",
];

/// What the list side did since the process began.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    /// Lists closed with a recording.
    pub recorded: u64,
    /// Lists handed to the submitter.
    pub executed: u64,
    /// Dispatches the title recorded (skipped ones too).
    pub dispatches: u64,
    /// Draws and mesh dispatches the title recorded (skipped ones too).
    pub draws: u64,
    /// Dispatches, draws and mesh dispatches skipped, by [`Skip`].
    pub skipped: [u64; SKIPS],
    /// Waits for a pipeline that was not ready.
    pub waits: u64,
    /// The longest of them, in microseconds.
    pub wait_longest_us: u64,
    /// Executions of a list whose recording already ran or is running
    /// (D3D12 runs a closed list again until it is reset; rung 0, run 1113).
    pub twice: u64,
    /// Lists named by an Execute that were still open.
    pub not_closed: u64,
    /// Lists named by an Execute whose recording had failed.
    pub failed_lists: u64,
    /// Lists named by an Execute that were made before the backend.
    pub not_vk: u64,
    /// Submissions the submitter refused.
    pub submit_errors: u64,
    /// Recordings that could not begin.
    pub begin_errors: u64,
    /// Shader arguments the title did not set (read as 0).
    pub unset_args: u64,
    /// Tables outside the bound heaps (read as 0).
    pub outside_heaps: u64,
    /// Buffer-view addresses a shader asked for that were not there.
    pub no_address: u64,
    /// Host values this build does not know (read as 0).
    pub unknown_host: u64,
    /// Root views the title did not set, bound as nulls.
    pub unset_views: u64,
    /// Root views whose address resolved to nothing, bound as nulls.
    pub view_misses: u64,
    /// Render target handles with no recorded view (left out of the set).
    pub null_targets: u64,
    /// Targets whose texture or view could not be made (left out).
    pub target_failures: u64,
    /// Targets whose format has no Vulkan mapping (left out).
    pub unmapped_formats: u64,
}

/// The counters of [`Counts`], by place in [`COUNTS`].
#[derive(Clone, Copy)]
pub(super) enum C {
    NullTargets,
    TargetFailures,
    UnmappedFormats,
    Recorded,
    Executed,
    Dispatches,
    Draws,
    Waits,
    WaitLongest,
    Twice,
    NotClosed,
    FailedLists,
    NotVk,
    SubmitErrors,
    BeginErrors,
    UnsetArgs,
    OutsideHeaps,
    NoAddress,
    UnknownHost,
    UnsetViews,
    ViewMisses,
    /// r1q: bound tables our mirror never wrote (`note_unwritten_tables`).
    LateTables,
    /// r1z3: draws with no target whose pipeline wants none (UAV-only),
    /// recorded in a pass with no attachments.
    NoAttachmentDraws,
    /// r1z4: rectangle-list draws recorded (the pipeline's type or the draw's
    /// topology is the console's rectangle list), with their geometry stage.
    RectDraws,
    /// r1z4: rectangle-list draws that got no pipeline, by reason: the title's
    /// own geometry shader needs the stage ...
    RectLostTitleGs,
    /// ... the stage could not be made ...
    RectLostNoStage,
    /// ... or the pipeline was refused or did not come for another reason.
    RectLostOther,
    /// T2.7: stages given to the recorder at a draw's or dispatch's bind ...
    StageBinds,
    /// ... and stages a bind kept as they were ([`BindMemo`]).
    StageKept,
    /// The title's quad masks (its level-of-detail fades): those set that
    /// leave samples out ...
    QuadMasks,
    /// ... draws not made, for no pixel was left ...
    QuadEmpty,
    /// ... draws made without the pixels left out ...
    QuadPart,
    /// ... and draws made whole all the same: the pipeline's other form was
    /// not there (yet).
    QuadWhole,
}
pub(super) const COUNTERS: usize = C::QuadWhole as usize + 1;

/// The quad mask's counters, as [`Pending::quads`] has them.
pub(super) const QUAD_C: [C; QUAD_COUNTS] = [C::QuadMasks, C::QuadEmpty, C::QuadPart, C::QuadWhole];
pub(super) const QUAD_COUNTS: usize = 4;
pub(super) const QUAD_MASKS: usize = 0;
pub(super) const QUAD_EMPTY: usize = 1;
pub(super) const QUAD_PART: usize = 2;
pub(super) const QUAD_WHOLE: usize = 3;

pub(super) static COUNTS: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];
pub(super) static SKIPPED: [AtomicU64; SKIPS] = [const { AtomicU64::new(0) }; SKIPS];

pub(super) fn count(which: C, n: u64) {
    COUNTS[which as usize].fetch_add(n, Relaxed);
}

/// Counts one in this thread's `here`, added to `sum` once it reaches
/// `every`: then the shared count before and after the add. A counter of
/// every draw or bind shared by the render workers bounced its line
/// between them (vk-render-words-opt).
pub(super) fn add_batched(
    sum: &AtomicU64,
    here: &'static std::thread::LocalKey<std::cell::Cell<u64>>,
    every: u64,
) -> Option<(u64, u64)> {
    let n = here.try_with(|h| {
        let n = h.get() + 1;
        if n >= every {
            h.set(0);
            Some(n)
        } else {
            h.set(n);
            None
        }
    });
    // A thread being torn down counts at once.
    let n = n.unwrap_or(Some(1))?;
    let before = sum.fetch_add(n, Relaxed);
    Some((before, before + n))
}

/// The longest wait so far, as a maximum.
pub(super) fn count_longest(us: u64) {
    COUNTS[C::WaitLongest as usize].fetch_max(us, Relaxed);
}

/// Draws and dispatches skipped so far because their pipeline was not made
/// yet (the compile banner's sign of a wave, `stats_draw::banner`).
pub(crate) fn not_ready_skips() -> u64 {
    SKIPPED[Skip::NotReady as usize].load(Relaxed)
}

/// Counts a skip and says it the first time, per reason.
pub(super) fn skip(why: Skip, detail: &str) -> Skip {
    SKIPPED[why as usize].fetch_add(1, Relaxed);
    static SAID: [std::sync::atomic::AtomicBool; SKIPS] =
        [const { std::sync::atomic::AtomicBool::new(false) }; SKIPS];
    if !SAID[why as usize].swap(true, Relaxed) {
        tracing::warn!(
            reason = SKIP_NAMES[why as usize],
            detail,
            "vk: a draw or dispatch is skipped (said once per reason)"
        );
    }
    why
}

/// r1z4: a rectangle-list draw that has no pipeline, counted by `why`
/// (vkpipe's reasons).
pub(super) fn rect_lost(why: &str) {
    count(
        if why.starts_with(crate::vkpipe::WHY_RECT_TITLE_GS) {
            C::RectLostTitleGs
        } else if why.starts_with(crate::vkpipe::WHY_RECT_NO_STAGE) {
            C::RectLostNoStage
        } else {
            C::RectLostOther
        },
        1,
    );
}

/// r1z2 (run 1154: a dispatch skipped for the memory path and a draw with no
/// targets at the scene load, 3 s before the title read empty bounds): a
/// skip with the shaders it dropped, said for the first 64 distinct
/// (reason, hashes) and then every 1000th of each.
pub(super) fn skip_shaders(why: Skip, detail: &str, hashes: &[&str]) {
    skip(why, detail);
    static SEEN: std::sync::Mutex<Vec<(Skip, String, u64)>> = std::sync::Mutex::new(Vec::new());
    let key = hashes.join(",");
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let n = match seen.iter().position(|(w, k, _)| *w == why && *k == key) {
        Some(i) => {
            seen[i].2 += 1;
            seen[i].2
        }
        None if seen.len() < 64 => {
            seen.push((why, key.clone(), 1));
            1
        }
        None => return,
    };
    if n == 1 || n % 1000 == 0 {
        tracing::warn!(
            reason = SKIP_NAMES[why as usize],
            detail,
            shaders = %key,
            times = n,
            frame = crate::frame::current(),
            "vk: a skipped call's shaders (r1z2)"
        );
    }
}

/// The counters.
pub(crate) fn counts() -> Counts {
    let c = |w: C| COUNTS[w as usize].load(Relaxed);
    Counts {
        recorded: c(C::Recorded),
        executed: c(C::Executed),
        dispatches: c(C::Dispatches),
        draws: c(C::Draws),
        skipped: std::array::from_fn(|i| SKIPPED[i].load(Relaxed)),
        waits: c(C::Waits),
        wait_longest_us: c(C::WaitLongest),
        twice: c(C::Twice),
        not_closed: c(C::NotClosed),
        failed_lists: c(C::FailedLists),
        not_vk: c(C::NotVk),
        submit_errors: c(C::SubmitErrors),
        begin_errors: c(C::BeginErrors),
        unset_args: c(C::UnsetArgs),
        outside_heaps: c(C::OutsideHeaps),
        no_address: c(C::NoAddress),
        unknown_host: c(C::UnknownHost),
        unset_views: c(C::UnsetViews),
        view_misses: c(C::ViewMisses),
        null_targets: c(C::NullTargets),
        target_failures: c(C::TargetFailures),
        unmapped_formats: c(C::UnmappedFormats),
    }
}

/// Dispatches the title recorded so far ([`Counts::dispatches`]) with one
/// load, not the whole table: what the stats overlay's `DISP` reads.
pub(crate) fn dispatches() -> u64 {
    COUNTS[C::Dispatches as usize].load(Relaxed)
}

/// The counters as a line, once per 600 frames (at an Execute).
pub(super) fn log_now() {
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    let bucket = crate::frame::current() / 600;
    if bucket == 0 || LOGGED.fetch_max(bucket, Relaxed) >= bucket {
        return;
    }
    let n = counts();
    tracing::info!(
        recorded = n.recorded,
        executed = n.executed,
        dispatches = n.dispatches,
        draws = n.draws,
        skipped = ?n.skipped,
        waits = n.waits,
        wait_longest_us = n.wait_longest_us,
        twice = n.twice,
        not_closed = n.not_closed,
        failed_lists = n.failed_lists,
        not_vk = n.not_vk,
        submit_errors = n.submit_errors,
        begin_errors = n.begin_errors,
        unset_args = n.unset_args,
        outside_heaps = n.outside_heaps,
        no_address = n.no_address,
        unset_views = n.unset_views,
        view_misses = n.view_misses,
        late_tables = COUNTS[C::LateTables as usize].load(Relaxed),
        no_attachment_draws = COUNTS[C::NoAttachmentDraws as usize].load(Relaxed),
        memory_path_bound_fills_pages_windows_faults_named_namedbytes = ?crate::vk_mempath::counts(),
        rect_draws = COUNTS[C::RectDraws as usize].load(Relaxed),
        rect_lost_title_gs = COUNTS[C::RectLostTitleGs as usize].load(Relaxed),
        rect_lost_no_stage = COUNTS[C::RectLostNoStage as usize].load(Relaxed),
        rect_lost_other = COUNTS[C::RectLostOther as usize].load(Relaxed),
        stage_binds = COUNTS[C::StageBinds as usize].load(Relaxed),
        stage_binds_kept = COUNTS[C::StageKept as usize].load(Relaxed),
        // Wave 12B: heap binds that set offsets only, and those that bound
        // the descriptor buffers (with the header flush).
        heap_binds_offsets = victory_vk::list::HEAP_BIND_COUNTERS[0].load(Relaxed),
        heap_binds_full = victory_vk::list::HEAP_BIND_COUNTERS[1].load(Relaxed),
        null_targets = n.null_targets,
        target_failures = n.target_failures,
        unmapped_formats = n.unmapped_formats,
        draw_fp = %super::draw_fastpath::log_line(),
        "vk lists (per 600 frames)"
    );
    let quads = QUAD_C.map(|c| COUNTS[c as usize].load(Relaxed));
    if quads[QUAD_MASKS] != 0 {
        let forms = &crate::vkpipe::FORMS;
        tracing::info!(
            masks = quads[QUAD_MASKS],
            draws_left_out = quads[QUAD_EMPTY],
            draws_in_part = quads[QUAD_PART],
            draws_whole = quads[QUAD_WHOLE],
            pipelines = forms[0].load(Relaxed),
            pipelines_without = forms[1].load(Relaxed),
            "vk level-of-detail fades (totals; VICTORY_VK_LOD_FADE=0 off)"
        );
    }
    // H08 (WP-M19): the engine's CPU watches of the title's descriptor heaps,
    // totals so far.
    if let Some(b) = crate::backend::vk() {
        let c = b.engine.cpu_watch_counters();
        tracing::info!(
            watches = c.watches,
            units = c.watched_units,
            unmapped = c.unmapped_units,
            faults = c.faults,
            collateral = c.collateral_faults,
            hot = c.hot_units,
            hashed_bytes = c.hashed_bytes,
            takes = c.takes,
            reported = c.reported_units,
            claimed = c.claimed,
            card_refreshed = c.card_refreshed,
            heap_reads_failed_engine_kept_dropped = ?crate::descriptor::heap_read_counts(),
            late_tables = COUNTS[C::LateTables as usize].load(Relaxed),
            vkdesc = ?crate::vkdesc::counts(),
            "vk: descriptor heap CPU watches (totals)"
        );
    }
    flip::log_line();
}
