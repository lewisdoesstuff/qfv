//! The vk side of the title's command lists (`VICTORY_BACKEND=vk`, work
//! package P5; `victory-notes/vk/WORK-PACKAGES.md`, `frontend-surface-2026-12-02.md`
//! §3.2 L01-L05, L15, L16, L18-L30).
//!
//! `list.rs` calls in here at the start of each list method, before
//! `defer!`, when the list was made while the vk backend existed: it then
//! holds a [`Side`], a `victory_vk::list::Recorder` per recording. The
//! recording is begun at `CreateCommandList[X]` and at `Reset[X]`, finished
//! at `Close` into a `Recorded` kept on the list, and handed to the
//! submitter by `ExecuteCommandLists` ([`execute`]).
//!
//! What the title sets is kept as it is on D3D12 (`draw::State`): a root
//! array per bind point (tables hold the handle, constants the values, views
//! the address), the bound pipeline and heaps. At each dispatch or draw the
//! stage's user-data words are computed as `draw::State::bind` computes them
//! (`victory_decode::root`; a table's word is its byte offset in its heap,
//! which is the vk heap slot times 32: the vk heap's slots are the title
//! heap's indices, P3), then given to the recorder once per stage together
//! with the stage's root views.
//!
//! Card addresses always go through `Backend::resolve` with the recording's
//! address snapshot (`Backend::addr`, taken at `begin`).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use ash::vk;
use victory_decode::input::{IndexView, RECTANGLES, VertexView};
use victory_decode::root::{HostWord, Root, UserValue, Wants, host_word, user_value, view_bias};
use victory_mem::Range;
use victory_shader::RootType;
use victory_shader::emit::{
    HostShader, SLOT_STRIDES, USER_MEMORY_BASE, USER_VIEW_ADDRESS, USER_VIEW_BIAS, UserData,
};
use victory_vk::addr::AddrTable;
use victory_vk::backend::Backend;
use victory_vk::desc::ViewDesc;
use victory_vk::list::{Bind, ColorTarget, DepthTarget, Recorder};
use victory_vk::shader::layout::{RootLayout, RootViewKind, Stage};
use victory_vk::shader::pipeline::{Pipeline, Ticket};
use victory_vk::submit::Executable;
use victory_vk::submit::QueueKind;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

use crate::object::This;
use crate::pipeline::Shader;
use crate::vk_tex::{TexImage, TexKey, VkTexture};

/// A texture a recording names, with the image it recorded against (WP-20b).
/// A swap (grow or shrink) can replace the texture's image while the list is
/// still to run; the snapshot keeps the image the recording used alive until
/// the list's epoch has passed, whatever was re-pointed meanwhile. The
/// list's `Arc<VkTexture>` stays (the P2b contract: the texture outlives
/// its lists).
pub(crate) struct Held {
    /// Only held: the texture outlives the list.
    _tex: Arc<VkTexture>,
    snap: Arc<TexImage>,
}

impl Held {
    /// Holds `tex` and the image it has now.
    pub(crate) fn new(tex: &Arc<VkTexture>) -> Held {
        // WP-M17: a list that holds a texture uses it (the pressure
        // eviction's last-use stamp; lock-free, nothing with residency off).
        crate::vk_tex::note_use(tex.texture_id(), crate::frame::current() as u32);
        Held {
            snap: tex.texture(),
            _tex: tex.clone(),
        }
    }

    /// The recording was handed to the submitter and signals `epoch`: the
    /// image is retired at the later of that and the stored `last` when the
    /// last holder lets go (after the epoch has passed).
    pub(crate) fn used_until(&self, epoch: victory_vk::submit::GpuEpoch) {
        self.snap.used_until(epoch);
    }
}

/// Copies, clears, resolves and barriers (P6).
pub(crate) mod copies;
/// DLSS Super Resolution in place of the title's FidelityFX upscale.
pub(crate) mod dlss;
/// Draws into R9G9B9E5 targets through an RGBA16F stand-in (`VICTORY_VK_E5_TARGETS`).
pub(crate) mod e5_targets;
/// DLSS Frame Generation's inputs (`VICTORY_DLSS_G`): the HUD-less and UI
/// copies at the interface composite, the depth and motion vectors at the
/// upscale.
pub(crate) mod fg;
/// PresentX: the flip into the title's window and the capture (P8).
pub(crate) mod flip;
/// How long a draw waits for a pipeline that is still being made.
mod gfx_wait;
/// Depth clears held for a following `RESUMMARIZE_HTILE` (the mirror, 12-19).
pub(crate) mod held_clear;
/// `VICTORY_VK_MESH_YZ_AUDIT`: which mesh programs run X-only indirect records.
pub(crate) mod mesh_audit;
/// Black mirrors: the mirror TAA's root table 1 entry 6 CBV checked for a zero address.
pub(crate) mod mirror_cbv;
/// DLSS Ray Reconstruction (Wave C): the G-buffer and hit-distance captures
/// and the evaluation.
pub(crate) mod rr;
/// Value writes and waits, ExecuteIndirect and queries (P7).
pub(crate) mod values;

/// The longest a recording waits for a pipeline of the compile pool: past it
/// the recording fails (its list is skipped at Execute). The recording runs
/// on a title thread, and the title's heartbeat watchdog fires at 30 s; the
/// awaited ticket is hurried ahead of the queue, so a wait this long means a
/// compile that is itself slow.
const TICKET_LIMIT: Duration = Duration::from_secs(5);

/// A title thread's pipeline waits: at most [`WAIT_BUDGET`] in any
/// [`WAIT_WINDOW`], then a draw whose pipeline is not ready is skipped (run
/// 1119: a title thread waited 1-2.5 s per draw, back to back, until the
/// title's 30 s heartbeat watchdog took the process down).
const WAIT_WINDOW: Duration = Duration::from_secs(10);
#[allow(dead_code)]
const WAIT_BUDGET: Duration = Duration::from_secs(3);

/// `VICTORY_VK_WAIT_BUDGET_S=n` (main 12-03, run 1176): a title thread may
/// wait n s per window instead of [`WAIT_BUDGET`] (and one ticket as long),
/// so a world load's new pipelines are waited for, not skipped (a skipped
/// dispatch leaves its output unwritten for the title to read).
fn wait_budget() -> Duration {
    static B: std::sync::OnceLock<Option<Duration>> = std::sync::OnceLock::new();
    B.get_or_init(|| {
        std::env::var("VICTORY_VK_WAIT_BUDGET_S")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map(Duration::from_secs)
    })
    // Unset: 8 s, the production profile's value (runs 2072..2089).
    .unwrap_or(PROFILE_WAIT_BUDGET)
}

/// [`wait_budget`] when `VICTORY_VK_WAIT_BUDGET_S` is unset.
const PROFILE_WAIT_BUDGET: Duration = Duration::from_secs(8);

fn ticket_limit() -> Duration {
    TICKET_LIMIT.max(wait_budget())
}

/// What one title thread has waited in its current window.
#[derive(Clone, Copy, Debug)]
struct WaitBudget {
    window_start: Instant,
    spent: Duration,
}

impl WaitBudget {
    fn new(now: Instant) -> WaitBudget {
        WaitBudget {
            window_start: now,
            spent: Duration::ZERO,
        }
    }

    /// How long a wait starting `now` may last (a new window starts every
    /// [`WAIT_WINDOW`]): what the window has left, at most [`TICKET_LIMIT`].
    fn allowed(&mut self, now: Instant) -> Duration {
        if now.duration_since(self.window_start) >= WAIT_WINDOW {
            *self = WaitBudget::new(now);
        }
        wait_budget().saturating_sub(self.spent).min(ticket_limit())
    }

    fn spend(&mut self, d: Duration) {
        self.spent += d;
    }
}

thread_local! {
    static BUDGET: std::cell::Cell<Option<WaitBudget>> = const { std::cell::Cell::new(None) };
}

/// The first title root slot that is the host's: slots from here up are
/// ours (`victory_shader::emit`: `ROOT_CBV0` 224, the strides table 255, the
/// memory directory 254, ...), no title root parameter.
const HOST_SLOTS: u8 = 224;

/// The vk backend, when this process runs on it and it was made.
fn active() -> Option<&'static Backend> {
    if crate::backend::selected() != crate::backend::Backend::Vk {
        return None;
    }
    if cfg!(test) {
        crate::backend::vk_if_made()
    } else {
        crate::backend::vk()
    }
}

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

const SKIPS: usize = 12;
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
enum C {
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
    /// r1q: bound tables our mirror never wrote ([`Args::tables_written`]).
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
}
const COUNTERS: usize = C::StageKept as usize + 1;

static COUNTS: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];
static SKIPPED: [AtomicU64; SKIPS] = [const { AtomicU64::new(0) }; SKIPS];

fn count(which: C, n: u64) {
    COUNTS[which as usize].fetch_add(n, Relaxed);
}

/// Counts one in this thread's `here`, added to `sum` once it reaches
/// `every`: then the shared count before and after the add. A counter of
/// every draw or bind shared by the render workers bounced its line
/// between them (vk-render-words-opt).
fn add_batched(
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
fn count_longest(us: u64) {
    COUNTS[C::WaitLongest as usize].fetch_max(us, Relaxed);
}

/// Draws and dispatches skipped so far because their pipeline was not made
/// yet (the compile banner's sign of a wave, `stats_draw::banner`).
pub(crate) fn not_ready_skips() -> u64 {
    SKIPPED[Skip::NotReady as usize].load(Relaxed)
}

/// Counts a skip and says it the first time, per reason.
fn skip(why: Skip, detail: &str) -> Skip {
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
fn rect_lost(why: &str) {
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
fn skip_shaders(why: Skip, detail: &str, hashes: &[&str]) {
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
fn log_now() {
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
        "vk lists (per 600 frames)"
    );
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

// ---- user data (pure) -------------------------------------------------

/// The user-data words of a stage and what was not as the title should have
/// set it.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Words {
    pub words: UserWords,
    /// Arguments the shader reads that the title did not set (as 0).
    pub unset: u32,
    /// Tables outside every bound heap (as 0).
    pub outside: u32,
    /// Buffer-view addresses asked for and not there (as 0).
    pub no_address: u32,
    /// Host values this build does not know (as 0).
    pub unknown: u32,
}

/// The most user-data words [`UserWords`] holds without the heap: the
/// recorder's push block takes at most 64 a stage (`victory_vk` `MAX_WORDS`).
const INLINE_USER_WORDS: usize = 64;

/// A stage's user-data words: on the stack up to [`INLINE_USER_WORDS`], in
/// a `Vec` past that (WPR 1736 / uProf 1737: the `vec![0; len]` per stage
/// per bind was most of the render workers' `mi_zalloc_aligned`).
#[derive(Clone)]
pub(crate) struct UserWords {
    len: usize,
    inline: [u32; INLINE_USER_WORDS],
    heap: Vec<u32>,
}

impl UserWords {
    /// `len` words of 0.
    pub(crate) fn zeroed(len: usize) -> Self {
        UserWords {
            len,
            inline: [0; INLINE_USER_WORDS],
            heap: if len > INLINE_USER_WORDS {
                vec![0; len]
            } else {
                Vec::new()
            },
        }
    }
}

impl Default for UserWords {
    fn default() -> Self {
        Self::zeroed(0)
    }
}

impl std::ops::Deref for UserWords {
    type Target = [u32];
    fn deref(&self) -> &[u32] {
        if self.len > INLINE_USER_WORDS {
            &self.heap
        } else {
            &self.inline[..self.len]
        }
    }
}

impl std::ops::DerefMut for UserWords {
    fn deref_mut(&mut self) -> &mut [u32] {
        if self.len > INLINE_USER_WORDS {
            &mut self.heap
        } else {
            &mut self.inline[..self.len]
        }
    }
}

impl std::fmt::Debug for UserWords {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl PartialEq for UserWords {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl Eq for UserWords {}

impl<const N: usize> PartialEq<[u32; N]> for UserWords {
    fn eq(&self, other: &[u32; N]) -> bool {
        **self == other[..]
    }
}

/// The words of `len` dwords of user data a translated stage reads
/// (`draw::State::user_value` and `host_word`, without the D3D12 host):
/// `roots` is the title's root array of the stage's bind point,
/// `heap_start` gives the start of the bound heap that holds a table's
/// handle, `buffer_address` the title address of the buffer view at a table
/// entry's handle. `memory_base`: the memory path's base slot
/// (`USER_MEMORY_BASE`, `vk_mempath::Ready::base`); `Err` for a shader that
/// asks for it when there is none.
pub(crate) fn user_words(
    user_data: &[UserData],
    len: usize,
    roots: &[Root],
    heap_start: impl Fn(u64) -> Option<u64>,
    buffer_address: impl Fn(u64) -> Option<u64>,
    memory_base: Option<u32>,
) -> Result<Words, Skip> {
    let mut out = Words {
        words: UserWords::zeroed(len),
        unset: 0,
        outside: 0,
        no_address: 0,
        unknown: 0,
    };
    for u in user_data {
        let root = roots.get(usize::from(u.slot));
        let value = match u.root {
            RootType::Other(kind) => {
                let which = match kind {
                    USER_MEMORY_BASE => {
                        let base = memory_base.ok_or(Skip::MemoryPath)?;
                        if let Some(word) = out.words.get_mut(u.index as usize) {
                            *word = base;
                        }
                        continue;
                    }
                    USER_VIEW_BIAS => HostWord::ViewBias,
                    USER_VIEW_ADDRESS => HostWord::ViewAddressLow,
                    k if k == USER_VIEW_ADDRESS + 1 => HostWord::ViewAddressHigh,
                    _ => {
                        out.unknown += 1;
                        continue;
                    }
                };
                let found = host_word(which, root, u.dword, || 0, view_bias, &buffer_address);
                out.no_address += u32::from(found.no_address);
                found.word
            }
            other => {
                let wants = match other {
                    RootType::Table => Wants::Table,
                    RootType::Constants => Wants::Constants,
                    _ => Wants::Neither,
                };
                match user_value(root, wants, u.dword, &heap_start) {
                    UserValue::Word(w) => w,
                    UserValue::OutsideHeaps(_) => {
                        out.outside += 1;
                        0
                    }
                    UserValue::NotSet => {
                        out.unset += 1;
                        0
                    }
                }
            }
        };
        if let Some(word) = out.words.get_mut(u.index as usize) {
            *word = value;
        }
    }
    Ok(out)
}

/// The index of the title's root slot `slot` of `kind` among the stage's
/// root views (`RootLayout::root_views` order), which is what the recorder
/// names a root view by.
pub(crate) fn view_index(root: &RootLayout, slot: u8, kind: RootViewKind) -> Option<u32> {
    root.root_views
        .iter()
        .position(|&(r, k)| r == u32::from(slot) && k == kind)
        .map(|i| i as u32)
}

/// What a stage binds besides user data: its root views, by kind.
fn view_slots(host: &HostShader) -> [(RootViewKind, &[u8]); 3] {
    [
        (RootViewKind::Cbv, &host.root_cbvs),
        (RootViewKind::Srv, &host.root_srvs),
        (RootViewKind::Uav, &host.root_uavs),
    ]
}

/// Whether the stage reads a host-owned root view this build cannot give:
/// the memory directory is the unsupported path, the others (records, rows,
/// verification) are options of the D3D12 host that are off. The strides
/// table (`SLOT_STRIDES`) is ours to give, and with the bindless view table
/// (`VICTORY_VK_BINDLESS_VIEWS=1`, T3.1) the records (`t251`) and the verify
/// counters (`u249`).
pub(crate) fn host_views(host: &HostShader, memory: bool) -> Result<(), Skip> {
    for (_, slots) in view_slots(host) {
        for &slot in slots {
            if slot < HOST_SLOTS || slot == SLOT_STRIDES {
                continue;
            }
            if crate::vkdesc::bindless::binds(slot) {
                continue;
            }
            // `VICTORY_VK_HW_RT=1`: a lifted traversal loop's top-level
            // structure (`bind_stage` gives it).
            if crate::vkrt::is_tlas_slot(slot) && crate::vkrt::requested() {
                continue;
            }
            // vk-lead 12-03: the memory path's directory and faults, when
            // `vk_mempath` gives them.
            if memory
                && (slot == victory_shader::emit::SLOT_MEMORY
                    || slot == victory_shader::emit::SLOT_FAULTS)
            {
                continue;
            }
            return Err(
                if slot == victory_shader::emit::SLOT_MEMORY
                    || slot == victory_shader::emit::SLOT_FAULTS
                {
                    Skip::MemoryPath
                } else {
                    Skip::HostView
                },
            );
        }
    }
    Ok(())
}

/// Whether the stage reads or writes title memory by address (the memory
/// path: its directory, its faults or its base word).
pub(crate) fn uses_memory(host: &HostShader) -> bool {
    host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY)
        || host.root_uavs.contains(&victory_shader::emit::SLOT_FAULTS)
        || host
            .user_data
            .iter()
            .any(|u| u.root == RootType::Other(USER_MEMORY_BASE))
}

/// Wave 12B (`VICTORY_VK_RECORD_OPT`, on unless `0`; read through
/// `toggled!` at each recording's begin, so an in-run A/B flips it between
/// recordings): the recording hot path with what it asked at every bind
/// found once per shader ([`StageFacts`]), per-list caches of the resolved
/// pipelines (graphics and compute, [`PipeCache`]), heaps generations that
/// move only when the heaps change, scratch lists kept across calls, and in
/// the recorder a layout change that sets the heap offsets without binding
/// the descriptor buffers again (`Recorder::set_record_opt`). Off: the
/// recording as at `8e78a4ab7`.
pub(crate) fn record_opt_on() -> bool {
    crate::toggled!("VICTORY_VK_RECORD_OPT", on)
}

/// Wave 28A (`VICTORY_VK_W28A_REC_OPT`, on unless `0`; read through
/// `toggled!` at each recording's begin, so `VICTORY_BENCH_AB` /
/// `VICTORY_AB` flip it between recordings): the recorder's set-2 records
/// (`Recorder::set_w28a`: root-view descriptors packed directly, no
/// `vkGetDescriptorEXT`; only the written span copied into the ring; counts
/// added once a recording) and `bind_stage`'s root views from the shader's
/// [`StageFacts::views`] plan. Off: as at `bd5960526`.
pub(crate) fn w28a_rec_opt() -> bool {
    crate::toggled!("VICTORY_VK_W28A_REC_OPT", on)
}

/// Wave 28A: stage binds that took the [`StageFacts::views`] plan (the
/// `vk w28a rec (10 s)` line; added from each thread's count every 64).
pub(crate) static W28A_PLAN_BINDS: AtomicU64 = AtomicU64::new(0);

/// Wave 28A: one root view of a stage's plan ([`StageFacts::views`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ViewPlan {
    kind: RootViewKind,
    slot: u8,
    /// [`StageFacts::biased`] of the slot, found once.
    biased: bool,
    /// The slot may be one `bind_stage` gives itself (the memory path's,
    /// a lifted ray query's TLAS, a host slot): the full per-slot tests run.
    /// Clear: a title root view ([`Args::bind_view`]) whatever the switches.
    special: bool,
}

/// Wave 12B: what a stage's binding reads of its translation at every
/// bind, found once per translation (`Shader::vk_facts`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct StageFacts {
    /// [`uses_memory`].
    pub(crate) uses_memory: bool,
    /// [`stage_roots`].
    pub(crate) roots: Option<u64>,
    /// The root slots below 64 whose view the shader adds the bias to
    /// (`USER_VIEW_BIAS` user data), by bit.
    pub(crate) bias: u64,
    /// Such a slot from 64 up (then the user data is looked through).
    pub(crate) bias_high: bool,
    /// Its descriptor-table UAVs: (root slot, dword offset in the table), in
    /// the order of `Translated::used`.
    pub(crate) table_uavs: Box<[(u8, u32)]>,
    /// [`uav_table_roots`] of this shader alone.
    pub(crate) uav_roots: u64,
    /// Wave 28A: the stage's root views in `bind_stage`'s order
    /// ([`view_slots`]), each with its bias and class found once.
    pub(crate) views: Box<[ViewPlan]>,
    /// Wave 28A: every root view is a title slot or the strides table, so
    /// [`host_views`] passes whatever the switches (not asked per bind).
    pub(crate) plain_views: bool,
}

impl StageFacts {
    pub(crate) fn of(t: &crate::pipeline::Translated) -> StageFacts {
        let host = &t.host;
        let mut bias = 0u64;
        let mut bias_high = false;
        for u in host
            .user_data
            .iter()
            .filter(|u| u.root == RootType::Other(USER_VIEW_BIAS))
        {
            if u.slot < 64 {
                bias |= 1 << u.slot;
            } else {
                bias_high = true;
            }
        }
        let table_uavs: Box<[(u8, u32)]> = t
            .used
            .iter()
            .filter(|u| u.kind == victory_shader::ResourceType::Uav && u.root == RootType::Table)
            .map(|u| (u.slot, u.table_offset_dwords))
            .collect();
        let uav_roots = table_uavs
            .iter()
            .fold(0, |m, &(slot, _)| m | root_bit(usize::from(slot)));
        let mut facts = StageFacts {
            uses_memory: uses_memory(host),
            roots: stage_roots(host),
            bias,
            bias_high,
            table_uavs,
            uav_roots,
            views: Box::new([]),
            plain_views: false,
        };
        facts.views = view_slots(host)
            .into_iter()
            .flat_map(|(kind, slots)| slots.iter().map(move |&slot| (kind, slot)))
            .map(|(kind, slot)| ViewPlan {
                kind,
                slot,
                biased: facts.biased(host, slot),
                special: slot == victory_shader::emit::SLOT_MEMORY
                    || slot == victory_shader::emit::SLOT_FAULTS
                    || crate::vkrt::is_tlas_slot(slot)
                    || slot >= HOST_SLOTS,
            })
            .collect();
        facts.plain_views = view_slots(host)
            .iter()
            .all(|(_, slots)| slots.iter().all(|&s| s < HOST_SLOTS || s == SLOT_STRIDES));
        facts
    }

    /// Whether the view of root slot `slot` is given biased (as `bind_stage`
    /// looks it up in the user data).
    fn biased(&self, host: &HostShader, slot: u8) -> bool {
        if slot < 64 {
            self.bias & (1 << slot) != 0
        } else {
            self.bias_high
                && host
                    .user_data
                    .iter()
                    .any(|u| u.slot == slot && u.root == RootType::Other(USER_VIEW_BIAS))
        }
    }
}

/// Wave 12B: [`uav_table_roots`] from the shaders' facts.
fn facts_uav_roots(shaders: &[Arc<crate::pipeline::Shader>]) -> Option<u64> {
    let mut mask = 0;
    for s in shaders {
        mask |= match s.vk_facts() {
            Some(f) => f.uav_roots,
            None => uav_table_roots(std::slice::from_ref(s))?,
        };
    }
    Some(mask)
}

/// Wave 12B: a stage's [`stage_roots`], from its facts when `opt`.
fn shader_stage_roots(shader: &Shader, opt: bool) -> Option<u64> {
    if opt && let Some(f) = shader.vk_facts() {
        return f.roots;
    }
    shader.translated().and_then(|t| stage_roots(&t.host))
}

/// Wave 12B: entries of a [`PipeCache`] (direct-mapped).
const PIPE_CACHE: usize = 16;

/// Wave 12B: a list's resolved pipelines, by key, direct-mapped: the
/// pipelines its draws and dispatches waited for (a compile-pool lookup and
/// two clock reads each) while the title alternated between more than the
/// one `last_gfx_pipe` kept. A pipeline a recording used stays alive until
/// the list has run (the title keeps its pipeline state objects), so an
/// entry holds for the recording; emptied at each begin.
struct PipeCache<K> {
    slots: [Option<(K, Pipeline)>; PIPE_CACHE],
}

impl<K: PartialEq + Copy> PipeCache<K> {
    fn new() -> Self {
        PipeCache {
            slots: [None; PIPE_CACHE],
        }
    }

    fn clear(&mut self) {
        self.slots = [None; PIPE_CACHE];
    }

    fn get(&self, at: usize, key: &K) -> Option<Pipeline> {
        match &self.slots[at % PIPE_CACHE] {
            Some((k, p)) if k == key => Some(*p),
            _ => None,
        }
    }

    fn put(&mut self, at: usize, key: K, p: Pipeline) {
        self.slots[at % PIPE_CACHE] = Some((key, p));
    }
}

/// A graphics pipeline's key in a [`PipeCache`]: the title's pipeline, the
/// bound colour formats (up to 8) and their count, the depth format, the
/// sample count and the rectangle draws (as `last_gfx_pipe`'s).
type GfxKey = (usize, [u32; 8], u8, u32, u32, bool);

/// The slot of a [`PipeCache`] for `key`.
fn gfx_slot(key: &GfxKey) -> usize {
    let mut h = (key.0 >> 4) as u64;
    for f in key.1 {
        h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ u64::from(f);
    }
    h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ u64::from(key.3) ^ (u64::from(key.4) << 8);
    ((h ^ (h >> 29)) as usize).wrapping_add(usize::from(key.5))
}

/// The slot of a [`PipeCache`] for a title pipeline at `address`.
fn pipe_slot(address: usize) -> usize {
    (address >> 4) ^ (address >> 12)
}

// ---- the list's side --------------------------------------------------

/// Where a list's recording is.
enum Phase {
    /// Recording (boxed by `Recorder::begin`: a recorder is ~14 KB, and a
    /// phase is moved at each reset, close and discard; WPR `1684` had those
    /// copies in `list::reset`/`list::close`).
    Open(Box<Recorder>),
    /// Closed: executed any number of times until Reset or Release. The
    /// `Executable` holds the recording's textures (`keep`) until the list
    /// lets go of it and every execution has passed.
    Closed(Executable),
    /// Failed (the reason): skipped at Execute.
    Failed(String),
    /// Between recordings (only inside `discard` and `begin`).
    Submitted,
}

/// What an Execute finds on a list: one execution of its recording, and
/// whether an earlier Execute already ran it.
pub(crate) enum Take {
    /// One execution, whether an earlier Execute already ran it, and the
    /// holds of the closed recording (for `used_until` at each Execute).
    Ready(Executable, bool, Arc<ListKeep>),
    NotClosed,
    Failed(String),
    /// No recording (only between `discard` and `begin`).
    Gone,
}

/// What a closed recording keeps until its last execution has run: the
/// textures it names (P2b) and its uses of alias-pool images, claimed at
/// each execution (`vk_alias_own`, main 12-07).
pub(crate) struct ListKeep {
    pub(crate) held: Box<[Held]>,
    pub(crate) alias: crate::vk_alias_own::InList<Arc<crate::vk_tex::TexImage>>,
    /// The recording's texture readbacks (`crate::vk_texback`): landed
    /// after each execution, ended when the keep goes.
    pub(crate) backs: Option<Arc<crate::vk_texback::Backs>>,
}

/// One use of a pooled image recorded now (`vk_alias_own`): a handover
/// inside the recording gets its discard right here, ahead of the use.
pub(crate) fn alias_use(
    alias: &mut crate::vk_alias_own::InList<Arc<crate::vk_tex::TexImage>>,
    rec: &mut Recorder,
    snap: &Arc<crate::vk_tex::TexImage>,
    kind: u8,
) {
    alias_note(alias, rec, snap, true, kind);
}

/// Wave 10B (`vk_alias_own::title_claim_on`): the title's own discard of
/// `snap` (its barrier's `UNDEFINED` / `DISCARD`, or a legacy aliasing
/// barrier), just recorded inline as `image`, counts as the image's use
/// here with its discard done: a first use of it in the list needs no
/// discard of ours ahead of the list. Only when `image` is the image the
/// barrier discarded (a residency swap between the two looks finds
/// another, which then keeps its claim).
pub(crate) fn alias_title_discard(
    alias: &mut crate::vk_alias_own::InList<Arc<crate::vk_tex::TexImage>>,
    snap: &Arc<crate::vk_tex::TexImage>,
    image: vk::Image,
) {
    let Some(a) = snap.alias() else {
        return;
    };
    if snap.image != image
        || !crate::vk_alias_own::on()
        || !crate::vk_alias_own::title_claim_on()
        || crate::vk_alias_own::hdr_zero_clear_format(snap.desc.dxgi)
    {
        return;
    }
    let first = !alias.used_bits().get(a.slot);
    alias.title_discarded(a.slot, || snap.clone());
    crate::vk_alias_own::note_title_discard(first);
}

/// [`alias_use`], or (`ahead` false) a write noted after it was made (a UAV
/// barrier naming the image): it is claimed with the list and owns its
/// tiles from here, but a handover found now is not discarded (that would
/// throw away the write the barrier orders).
pub(crate) fn alias_note(
    alias: &mut crate::vk_alias_own::InList<Arc<crate::vk_tex::TexImage>>,
    rec: &mut Recorder,
    snap: &Arc<crate::vk_tex::TexImage>,
    ahead: bool,
    kind: u8,
) {
    let Some(a) = snap.alias() else {
        return;
    };
    if !crate::vk_alias_own::on() {
        return;
    }
    if alias.used(a.slot, kind, || snap.clone()) {
        if ahead {
            rec.alias_discard_images(&[(snap.image, a.aspect)]);
            if crate::vk_alias_own::hdr_zero_clear_format(snap.desc.dxgi) {
                rec.alias_clear_color_images(&[snap.image]);
            }
            crate::vk_alias_own::STATS[crate::vk_alias_own::IN_LIST].fetch_add(1, Relaxed);
        } else {
            crate::vk_alias_own::STATS[crate::vk_alias_own::LATE].fetch_add(1, Relaxed);
        }
    }
}

/// Main 12-07 (runs 1627/1628): a barrier of the title that names
/// `resource` as about to be written (a transition into a write state or
/// layout) or as written (a UAV barrier, `ahead` false). Shaders write the
/// pool's targets through the resource heap (SM 6.6 indexing) and through
/// table ranges past their first view, which no scan of the bound state
/// sees; the barriers name them. Unnoted, such a write neither discards
/// the image it takes tiles from nor claims them, and the next noted use
/// of that image then discards what the unnoted write made (or keeps its
/// stale state over another's bytes).
pub(crate) fn alias_barrier_note(
    alias: &mut crate::vk_alias_own::InList<Arc<crate::vk_tex::TexImage>>,
    holds: &mut Vec<Held>,
    rec: &mut Recorder,
    resource: usize,
    ahead: bool,
) {
    if resource == 0 || !crate::vk_alias_own::on() {
        return;
    }
    let Some((vk, _, _)) = crate::vk_tex::global().aliased_target(resource) else {
        return;
    };
    let held = Held::new(&vk);
    alias_note(
        alias,
        rec,
        &held.snap,
        ahead,
        crate::vk_alias_own::kind::BARRIER,
    );
    crate::vk_alias_own::STATS[crate::vk_alias_own::BARRIER].fetch_add(1, Relaxed);
    if !holds.iter().any(|h| Arc::ptr_eq(&h.snap, &held.snap)) {
        holds.push(held);
    }
}

/// Magenta fix (12-08): a barrier of the title names `resource` with a read
/// state before it: if it is a pooled image, the list finds it as something
/// to read (`vk_alias_own::InList::read_before`; readers after a takeover go
/// private at submission). Holds the image like the other barrier notes.
pub(crate) fn alias_read_note(
    alias: &mut crate::vk_alias_own::InList<Arc<crate::vk_tex::TexImage>>,
    holds: &mut Vec<Held>,
    resource: usize,
) {
    if resource == 0 || !crate::vk_alias_own::readers_on() {
        return;
    }
    let Some((vk, _, _)) = crate::vk_tex::global().aliased_target(resource) else {
        return;
    };
    let held = Held::new(&vk);
    let Some(a) = held.snap.alias() else {
        return;
    };
    alias.read_before(a.slot, || held.snap.clone());
    if !holds.iter().any(|h| Arc::ptr_eq(&h.snap, &held.snap)) {
        holds.push(held);
    }
}

/// What the title bound with `OMSetRenderTargets`, as the recorder and the
/// pipeline key take it.
#[derive(Default)]
struct Targets {
    colors: Vec<ColorTarget>,
    /// The colour targets as the flip diagnostics count them (run 1116).
    notes: Vec<flip::Target>,
    /// The bound format of each colour slot (a DXGI format as the host has
    /// it), for the pipeline key.
    formats: Vec<u32>,
    depth: Option<DepthTarget>,
    depth_format: u32,
    /// The depth target's texture id (a held clear's draw check,
    /// [`held_clear`]).
    depth_id: Option<u64>,
    /// The sample count of the bound targets (at least 1).
    samples: u32,
    /// A bound target's format cannot be rendered to: draws are skipped.
    bad: bool,
    /// R9G9B9E5 colour targets drawn through a stand-in
    /// ([`e5_targets`]): each draw is wrapped by its unpack and pack.
    e5: Vec<e5_targets::E5Bound>,
}

impl Targets {
    /// None bound (as `default`), keeping the allocations.
    fn clear(&mut self) {
        self.colors.clear();
        self.notes.clear();
        self.formats.clear();
        self.depth = None;
        self.depth_format = 0;
        self.depth_id = None;
        self.samples = 0;
        self.bad = false;
        self.e5.clear();
    }
}

/// Slots of a bound table [`Args::tables_written`] looks at (r1q).
const TABLE_LOOK: u32 = 8;
/// Bytes of one record in the title's view heap (`descriptor::increment`).
const TITLE_RECORD: usize = 32;

/// The view heap (not samplers) of `heaps` that holds `handle`: its start
/// and the handle's slot.
fn view_table(heaps: &[usize; 2], handle: u64) -> Option<(u64, u32)> {
    heaps
        .iter()
        .filter(|&&h| h != 0)
        .map(|&h| crate::descriptor::heap(h as This))
        .filter(|h| !h.samplers())
        .find_map(|h| h.index(handle).map(|i| (h.start, i)))
}

/// The title's record at `slot` of the view heap at `heap_start`, read
/// through the memory engine (class B through its page bytes: never a
/// fault, never a fetch), `None` if it cannot be read.
fn title_record(heap_start: u64, slot: u32) -> Option<[u8; TITLE_RECORD]> {
    let b = crate::backend::vk()?;
    let mut r = [0u8; TITLE_RECORD];
    let at = heap_start + u64::from(slot) * TITLE_RECORD as u64;
    b.engine.read_bytes(at, &mut r).then_some(r)
}

/// A title list under vk.
pub(crate) struct Side {
    b: &'static Backend,
    /// The queue the list's type executes on (Wave 17B: its recordings'
    /// command buffers are of that queue's family, `Recorder::begin_on`).
    queue: QueueKind,
    /// The address snapshot of this recording.
    snap: Arc<AddrTable>,
    phase: Phase,
    /// The title's root arrays: graphics (0) and compute (1).
    roots: [Vec<Root>; 2],
    /// The bound pipeline (a title object's address, 0: none).
    pipeline: usize,
    /// The bound heaps (views, samplers): title descriptor heap objects.
    heaps: [usize; 2],
    /// Why the recording failed, set by a call and kept for Close.
    failed: Option<String>,
    /// The title's topology (0: none set yet).
    topology: u32,
    /// The index buffer view and the vertex buffer views the title set.
    index: IndexView,
    vertex: [VertexView; 32],
    targets: Targets,
    /// The textures this recording names (targets): held until it has run
    /// or the list is reset (the P2b contract: a list holds its `Arc`s), with
    /// the image snapshot each was recorded against (WP-20b). At Close they
    /// move into the `Executable` and `closed`.
    holds: Vec<Held>,
    /// The closed recording's holds, shared with its `Executable`s: Execute
    /// tells each snapshot the epoch of every execution. Cleared at Reset and
    /// Release.
    closed: Arc<ListKeep>,
    /// This recording's uses of alias-pool images (`vk_alias_own`); at
    /// Close they move into `closed`.
    alias: crate::vk_alias_own::InList<Arc<crate::vk_tex::TexImage>>,
    /// The pooled images the last draw's table UAVs named (noted again at
    /// each draw whose bound state did not change).
    alias_draw_uavs: Vec<Arc<crate::vk_tex::TexImage>>,
    /// The pooled images bound as writable targets (colour, and depth not
    /// bound read-only): noted at each draw, not at the bind (main 12-07: a
    /// bind no draw writes through took tiles it never wrote).
    alias_bound: Vec<Arc<crate::vk_tex::TexImage>>,
    /// The texback textures this recording writes (`crate::vk_texback`),
    /// each once: read back into the down ring at Close.
    back: Vec<Arc<VkTexture>>,
    /// The texback textures bound as colour targets, moved into `back` at
    /// the next draw (a bind no draw writes through writes nothing).
    back_bound: Vec<Arc<VkTexture>>,
    /// An Execute took this recording already.
    ran: bool,
    /// What the value, indirect and query calls keep (P7).
    values: values::State,
    /// Wave 19G: 1-entry cache of the last resolved graphics `Pipeline` for
    /// `(pipeline_ptr, color_formats[..n], n, depth_format, samples, ia_rects)`,
    /// avoiding `vkpipe::graphics` + `wait_ticket_kind` locks on consecutive draws.
    last_gfx_pipe: Option<(usize, [u32; 8], u8, u32, u32, bool, Pipeline)>,
    /// Wave 44: per-list mutation generations + 1-entry memo caches to skip
    /// redundant `bind_stage`, `claim_table_uavs`, and VB/IB resolution across
    /// consecutive draws with unchanged state.
    roots_gen: [u64; 2],
    heaps_gen: u64,
    vb_gen: u64,
    ib_gen: u64,
    last_gfx_bind: Option<(usize, u64, u64)>,
    /// Whether the pipeline of `last_gfx_bind` has a decoration-bake shader
    /// (`draw::BAKE_PIXEL_SHADERS`), tested when the bind changes.
    last_bake: bool,
    last_vb_bound: Option<(u32, u64)>,
    last_ib_bound: Option<u64>,
    /// T2.7: per bind point (graphics, compute), the root slots set since
    /// its last complete bind and what each stage of that bind read
    /// ([`BindMemo`]): a bind of the same pipeline under the same heaps
    /// gives the recorder again only the stages whose roots changed.
    memo: [BindMemo; 2],
    /// T2.7: the vertex slots the input layout of pipeline `.0` reads
    /// (computed when the pipeline changes, not at every draw).
    last_used: Option<(usize, u32)>,
    /// T2.7: root-constant buffers of earlier recordings and of slots that
    /// became another kind of root, reused by `set_constants` (one
    /// allocation each time a slot became constants: uProf 1777's
    /// `mi_malloc_aligned` on the render workers).
    spare_constants: Vec<Vec<u32>>,
    /// `VICTORY_VK_HW_RT=1`: the scratch and the structures this recording's
    /// ray-tracing builds use (`crate::vkrt`); at Close it goes with the
    /// `Executable`, which keeps it until the list has run its last time.
    rt: Option<Arc<crate::vkrt::RtKeep>>,
    /// The stats overlay's `RES` (`res_meter`): the first viewport the title
    /// set (width, height) and the draws recorded since the viewport or the
    /// targets last changed, given to the meter when they change and at
    /// close. A plain count a draw, no atomic.
    res_viewport: (u32, u32),
    res_draws: u32,
    /// Draws and dispatches recorded, and their recording time (ns, for
    /// [`REC_CPU_NS`]), not yet added to the shared counters: added at Close
    /// and when the recording is dropped ([`Side::flush_counts`]).
    /// vk-render-words-opt (WPR 1763, uProf 1761: `Side::draw` #2 on all
    /// five render workers): two shared adds a draw bounced their lines
    /// between the render workers.
    pend: Pending,
    /// Draws and dispatches since the last timed one ([`rec_time_every`]).
    time_tick: u32,
    /// Wave 12B: [`record_opt_on`] for this recording (read at its begin).
    opt: bool,
    /// Wave 28A: [`w28a_rec_opt`] for this recording (read at its begin).
    w28a: bool,
    /// Wave 12B: this recording's graphics and compute pipelines
    /// ([`PipeCache`]; with `opt`).
    gfx_pipes: PipeCache<GfxKey>,
    /// Wave H14d: 1-entry fast path for consecutive draws using the same
    /// `(pipeline, targets_gen, ia_rects)` without constructing/hashing `GfxKey`.
    targets_gen: u64,
    last_gfx_fast: Option<(usize, u64, bool, Pipeline)>,
    cmp_pipes: PipeCache<usize>,
    /// Wave 12B: per stage of pipeline `.0` (its `VkPso::stages` order), the
    /// index of its shader among `shaders_of` (`u8::MAX`: none), found when
    /// the pipeline changes and not at every bind (with `opt`).
    stage_shaders: Option<(usize, [u8; MEMO_STAGES])>,
    /// Wave 12B: the pipeline `last_bake` was found for (with `opt` the
    /// bake list is tested when the pipeline changes, not at every bind).
    bake_pipe: Option<usize>,
    /// Wave 12B: `twin_uses`' twins and pooled images, their room kept
    /// across dispatches (with `opt`).
    scratch_twin: TwinUses,
    /// Wave 12B: the holds of the last closed recording, so the next one's
    /// list starts that large (with `opt`; it moves into the `Executable`
    /// at each Close and grew from empty again).
    holds_cap: usize,
    /// Wave 17A: [`crate::vkrt::w17a_opt`] for this recording (read at its
    /// begin, so an A/B lap flip never splits one).
    w17a: bool,
    /// Wave 17A: the depth textures whose twins hold this recording's
    /// writes, not yet copied back ([`Side::flush_twins`]).
    twin_pending: Vec<TwinPending>,
    /// Wave 17A: depth textures this recording discarded (a whole-texture
    /// discard barrier) with nothing recorded since that could have written
    /// them: a dispatch that writes their twins needs no copy into them.
    twin_fresh: Vec<Arc<VkTexture>>,
    /// Wave 17A: the title's structure builds not yet recorded, title order
    /// ([`Side::record_rt_op`], [`Side::flush_rt`]).
    rt_pending: Option<Vec<crate::vkrt::OwnedBuild>>,
    /// A whole-view depth clear not yet recorded ([`held_clear`]).
    held_clear: Option<held_clear::HeldClear>,
    /// H23: [`crate::vkpipe::rec_opt_on`] for this recording (read at its
    /// begin, so an A/B flip never splits one).
    rec_opt: bool,
    /// H23: the split's marks of the draw being sampled ([`SplitMarks`]).
    split_marks: SplitMarks,
    /// H23: split samples taken, for the on-processor sample (1 in 8).
    cpu_n: u32,
    /// Wave C (DLSS RR): the G-buffer pass whose targets are copied when
    /// it ends ([`rr`]).
    rr_pending: Option<rr::Pending>,
    /// Wave C: RR's and the bias mask's images this recording names, held
    /// with it until it has run (at Close they go with the `Executable`).
    rr_keep: Vec<Arc<dyn std::any::Any + Send + Sync>>,
}

/// Wave 17A: whether an enhanced texture barrier's subresource range
/// (`[first mip or index, mips, first slice, slices]`) names every
/// subresource of a texture of `(mips, layers)`: the all-subresources form
/// (index `u32::MAX` with no mip count), or a range from mip 0 and slice 0
/// over at least all of them.
fn discard_covers(range: [u32; 4], (mips, layers): (u32, u32)) -> bool {
    let [first, n_mips, first_slice, n_slices] = range;
    if n_mips == 0 {
        return first == u32::MAX || (mips <= 1 && layers <= 1 && first == 0);
    }
    first == 0 && n_mips >= mips && first_slice == 0 && n_slices >= layers
}

/// Wave 17A: a depth texture whose twin holds writes of the recording that
/// are not in the depth texture yet: the planes and the subresources
/// ([`crate::vk_tex::twin::sub_mask`]) to copy back.
struct TwinPending {
    tex: Arc<VkTexture>,
    planes: crate::vk_tex::twin::Planes,
    mask: u64,
}

/// [`Side::pend`].
#[derive(Default)]
struct Pending {
    draws: u64,
    dispatches: u64,
    ns: u64,
    /// T2.7: stage binds given to the recorder, and those a [`BindMemo`]
    /// kept (their roots had not changed).
    binds: u64,
    kept: u64,
    /// H23: the split's sums and counts ([`REC_SPLIT`], indices `SP_*`),
    /// added to the shared ones once a recording.
    split: [u64; SP_N],
}

/// The most stages of a pipeline a [`BindMemo`] keeps masks for (vertex,
/// hull, domain, geometry, pixel; or amplification, mesh, pixel).
const MEMO_STAGES: usize = 8;

/// T2.7 (`VICTORY_VK_BIND_MEMO`, on unless `0`): any root call used to make
/// the next draw give the recorder every stage's arguments again. A stage's
/// arguments are a function of the pipeline, the bound heaps and the root
/// slots its user data and root views read ([`stage_roots`]); the
/// recorder keeps each stage's part of the push block until it is set
/// again. So when only roots changed since the last complete bind of the
/// same pipeline under the same heaps, a stage none of whose slots changed
/// would be given the same words and views: it is left as it is.
/// Read through `toggled!`, so an in-run A/B can flip it.
fn bind_memo_on() -> bool {
    crate::toggled!("VICTORY_VK_BIND_MEMO", on)
}

/// The bit of root slot `slot` in a [`BindMemo`] mask: slots from 63 up
/// share the top bit (a change to any of them counts for all).
fn root_bit(slot: usize) -> u64 {
    1u64 << slot.min(63)
}

/// T2.7: the title root slots a stage's binding reads (its user data and
/// root views, as [`Args::bind_stage`] reads them), or `None` when it also
/// reads what can change without a root call (title memory by address, a
/// ray-tracing structure, the bindless records or verify counters): such a
/// stage is given again at every bind, as before.
pub(crate) fn stage_roots(host: &HostShader) -> Option<u64> {
    if uses_memory(host) {
        return None;
    }
    let mut mask = 0;
    for u in &host.user_data {
        mask |= root_bit(usize::from(u.slot));
    }
    for (_, slots) in view_slots(host) {
        for &slot in slots {
            if crate::vkrt::is_tlas_slot(slot) {
                return None;
            }
            if slot >= HOST_SLOTS {
                // The strides table is the backend's, made once.
                if slot == SLOT_STRIDES {
                    continue;
                }
                return None;
            }
            mask |= root_bit(usize::from(slot));
        }
    }
    Some(mask)
}

/// T2.7: the root slots of the descriptor-table UAVs `shaders` reach (what
/// `claim_table_uavs` and `pooled_uavs` read of the roots), or `None` when
/// one has no translation.
fn uav_table_roots(shaders: &[Arc<crate::pipeline::Shader>]) -> Option<u64> {
    let mut mask = 0;
    for s in shaders {
        let t = s.translated()?;
        for u in t
            .used
            .iter()
            .filter(|u| u.kind == victory_shader::ResourceType::Uav && u.root == RootType::Table)
        {
            mask |= root_bit(usize::from(u.slot));
        }
    }
    Some(mask)
}

/// T2.7: what the last complete bind of one bind point read, and the root
/// slots set since ([`bind_memo_on`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BindMemo {
    /// Root slots set since the last complete bind ([`root_bit`]).
    dirty: u64,
    /// That bind's (pipeline, heaps generation); `None`: there is none to
    /// build on (none yet, or one that did not finish).
    base: Option<(usize, u64)>,
    /// Per stage (the pipeline's stage order), the root slots it read
    /// ([`stage_roots`]; `None`: given again at every bind).
    stages: [Option<u64>; MEMO_STAGES],
    /// The root slots of the shaders' table UAVs ([`uav_table_roots`]).
    uavs: Option<u64>,
    /// H23: per Vulkan stage (`Stage as usize`), what the recorder's part of
    /// the push block for that stage was last given from ([`StageKeep`]).
    keep: [StageKeep; KEEP_STAGES],
    /// H23: per Vulkan stage, the root slots set since its `keep` was taken.
    since: [u64; KEEP_STAGES],
}

/// H23: Vulkan stages a [`BindMemo`] keeps a [`StageKeep`] for (every
/// `Stage`: the recorder keeps one part of the push block per stage).
const KEEP_STAGES: usize = 6;

/// H23: root views of a stage's layout a [`StageKeep`] holds (a layout with
/// more is never kept).
const KEEP_VIEWS: usize = 12;

/// H23 (`VICTORY_VK_REC_OPT`): the last complete binding of one Vulkan stage
/// of a bind point. The recorder keeps each stage's arguments (its part of
/// the push block, `Recorder::set_user_data` / `set_root_view*`) until that
/// stage is given arguments again, whatever pipeline is bound between; a
/// stage's arguments are a function of its shader (and translation), the
/// part of its root layout `Args::bind_stage` reads (the user-data word
/// count and the root views' order), the bound heaps and the root slots of
/// [`stage_roots`]. So a stage bound again from the same shader and layout
/// under the same heaps, none of whose slots was set since, would be given
/// what it holds. This is T2.7's keep ([`BindMemo::keeps`]) for a stage
/// shared between pipelines (a vertex shader drawn with several pixel
/// shaders or states), which T2.7 keeps only when the pipeline is the same.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StageKeep {
    /// The shader's address (0: nothing kept) and its translation's.
    shader: usize,
    translated: usize,
    /// The heaps generation it was bound under.
    heaps: u64,
    /// Its [`stage_roots`].
    mask: u64,
    /// The layout's `user_data_words` and `root_views` (each as
    /// [`view_word`]).
    words: u32,
    views: u8,
    view: [u64; KEEP_VIEWS],
}

/// H23: a root view of a layout (register, kind) as one [`StageKeep`] word.
fn view_word(register: u32, kind: RootViewKind) -> u64 {
    let k = match kind {
        RootViewKind::Cbv => 0,
        RootViewKind::Srv => 1,
        RootViewKind::Uav => 2,
    };
    (u64::from(register) << 2) | k
}

/// H23: a shader's identity for a [`StageKeep`]: its address and its
/// translation's (`None` without a translation: never kept).
fn shader_ids(shader: &Shader) -> Option<(usize, usize)> {
    let t = shader.translated()?;
    Some((std::ptr::from_ref(shader) as usize, Arc::as_ptr(t) as usize))
}

impl StageKeep {
    /// What a complete binding of the shader `ids` ([`shader_ids`]) with
    /// `layout` under `heaps` gave, the stage reading root slots `mask`;
    /// `None` when it cannot be kept (a layout with more than [`KEEP_VIEWS`]
    /// root views).
    fn of(ids: (usize, usize), layout: &RootLayout, heaps: u64, mask: u64) -> Option<StageKeep> {
        if ids.0 == 0 || layout.root_views.len() > KEEP_VIEWS {
            return None;
        }
        let mut view = [0u64; KEEP_VIEWS];
        for (w, &(r, k)) in view.iter_mut().zip(&layout.root_views) {
            *w = view_word(r, k);
        }
        Some(StageKeep {
            shader: ids.0,
            translated: ids.1,
            heaps,
            mask,
            words: layout.user_data_words,
            views: layout.root_views.len() as u8,
            view,
        })
    }

    /// Whether binding the shader `ids` with `layout` under `heaps` would
    /// give what this keep's binding gave (its roots unchanged is the
    /// caller's test).
    fn same(&self, ids: (usize, usize), layout: &RootLayout, heaps: u64) -> bool {
        self.shader != 0
            && (self.shader, self.translated) == ids
            && self.heaps == heaps
            && self.words == layout.user_data_words
            && usize::from(self.views) == layout.root_views.len()
            && layout
                .root_views
                .iter()
                .zip(&self.view)
                .all(|(&(r, k), &w)| view_word(r, k) == w)
    }
}

impl BindMemo {
    /// Root slot `slot` was set to something else.
    pub(crate) fn set(&mut self, slot: u32) {
        let bit = root_bit(slot as usize);
        self.dirty |= bit;
        for s in &mut self.since {
            *s |= bit;
        }
    }

    /// H23: the root slots of `stage`'s binding, if the recorder holds what
    /// binding `shader` with `layout` under `heaps` would give it now: the
    /// stage was last bound from them and none of its slots was set since.
    pub(crate) fn stage_keeps(
        &self,
        stage: Stage,
        shader: &Shader,
        layout: &RootLayout,
        heaps: u64,
    ) -> Option<u64> {
        self.stage_keeps_ids(stage, shader_ids(shader)?, layout, heaps)
    }

    /// [`Self::stage_keeps`] of a shader by its [`shader_ids`].
    fn stage_keeps_ids(
        &self,
        stage: Stage,
        ids: (usize, usize),
        layout: &RootLayout,
        heaps: u64,
    ) -> Option<u64> {
        let s = stage as usize;
        let k = self.keep.get(s)?;
        (k.mask & self.since[s] == 0 && k.same(ids, layout, heaps)).then_some(k.mask)
    }

    /// H23: `stage` was just given its arguments in full from `shader` and
    /// `layout` under `heaps`, reading root slots `mask` (`None`: it read
    /// something else too, or missed something; never kept).
    pub(crate) fn stage_done(
        &mut self,
        stage: Stage,
        shader: &Shader,
        layout: &RootLayout,
        heaps: u64,
        mask: Option<u64>,
    ) {
        self.stage_done_ids(stage, shader_ids(shader), layout, heaps, mask);
    }

    /// [`Self::stage_done`] of a shader by its [`shader_ids`] (`None`: none).
    fn stage_done_ids(
        &mut self,
        stage: Stage,
        ids: Option<(usize, usize)>,
        layout: &RootLayout,
        heaps: u64,
        mask: Option<u64>,
    ) {
        let s = stage as usize;
        if s >= KEEP_STAGES {
            return;
        }
        self.keep[s] = match (ids, mask) {
            (Some(ids), Some(m)) => StageKeep::of(ids, layout, heaps, m).unwrap_or_default(),
            _ => StageKeep::default(),
        };
        self.since[s] = 0;
    }

    /// H23: what the recorder holds for `stage` is no longer known.
    pub(crate) fn stage_forget(&mut self, stage: Stage) {
        if let Some(k) = self.keep.get_mut(stage as usize) {
            *k = StageKeep::default();
        }
    }

    /// A bind of `pipeline` (with `stages` stages) under heaps generation
    /// `heaps` starts: whether it may keep stages of the last complete bind
    /// (`on`: [`bind_memo_on`] and no per-call tags wanted). Nothing builds
    /// on this memo again until [`Self::done`].
    pub(crate) fn start(&mut self, on: bool, pipeline: usize, heaps: u64, stages: usize) -> bool {
        let partial = on && stages <= MEMO_STAGES && self.base == Some((pipeline, heaps));
        self.base = None;
        partial
    }

    /// Whether stage `i` of a partial bind keeps what it was given.
    pub(crate) fn keeps(&self, partial: bool, i: usize) -> bool {
        partial && i < MEMO_STAGES && self.stages[i].is_some_and(|m| m & self.dirty == 0)
    }

    /// Whether a partial bind keeps the table UAVs claimed and pooled.
    pub(crate) fn keeps_uavs(&self, partial: bool) -> bool {
        partial && self.uavs.is_some_and(|m| m & self.dirty == 0)
    }

    /// The stage masks so far (a partial bind keeps those of kept stages).
    pub(crate) fn stages(&self) -> [Option<u64>; MEMO_STAGES] {
        self.stages
    }

    /// The table-UAV mask so far.
    pub(crate) fn uavs(&self) -> Option<u64> {
        self.uavs
    }

    /// The bind finished: what it read is what the next builds on.
    pub(crate) fn done(
        &mut self,
        pipeline: usize,
        heaps: u64,
        stages: [Option<u64>; MEMO_STAGES],
        uavs: Option<u64>,
    ) {
        self.dirty = 0;
        self.base = Some((pipeline, heaps));
        self.stages = stages;
        self.uavs = uavs;
    }
}

/// A side for a list made now, or `None` when the title's calls do not go to
/// the vk backend. `pipeline` is the list's initial pipeline.
pub(crate) fn new_side(pipeline: This, kind: u32) -> Option<Side> {
    let b = active()?;
    let mut side = Side {
        b,
        queue: crate::vkq::map_kind(kind),
        snap: b.addr(),
        phase: Phase::Submitted,
        roots: [Vec::new(), Vec::new()],
        pipeline: pipeline as usize,
        heaps: [0; 2],
        failed: None,
        topology: 0,
        index: IndexView::default(),
        vertex: [VertexView::default(); 32],
        targets: Targets::default(),
        holds: Vec::new(),
        closed: empty_keep(),
        alias: Default::default(),
        alias_draw_uavs: Vec::new(),
        alias_bound: Vec::new(),
        back: Vec::new(),
        back_bound: Vec::new(),
        ran: false,
        values: values::State::default(),
        last_gfx_pipe: None,
        roots_gen: [0; 2],
        heaps_gen: 0,
        vb_gen: 0,
        ib_gen: 0,
        last_gfx_bind: None,
        last_bake: false,
        last_vb_bound: None,
        last_ib_bound: None,
        memo: Default::default(),
        last_used: None,
        spare_constants: Vec::new(),
        rt: None,
        res_viewport: (0, 0),
        res_draws: 0,
        pend: Pending::default(),
        time_tick: 0,
        opt: false,
        gfx_pipes: PipeCache::new(),
        targets_gen: 0,
        last_gfx_fast: None,
        cmp_pipes: PipeCache::new(),
        stage_shaders: None,
        bake_pipe: None,
        scratch_twin: (Vec::new(), Vec::new()),
        holds_cap: 0,
        w17a: false,
        w28a: false,
        twin_pending: Vec::new(),
        twin_fresh: Vec::new(),
        rt_pending: None,
        held_clear: None,
        rec_opt: false,
        split_marks: SplitMarks::default(),
        cpu_n: 0,
        rr_pending: None,
        rr_keep: Vec::new(),
    };
    side.begin();
    Some(side)
}

/// A keep with nothing in it.
fn empty_keep() -> Arc<ListKeep> {
    Arc::new(ListKeep {
        held: Box::new([]),
        alias: Default::default(),
        backs: None,
    })
}

/// Sets `roots[slot]`, growing the array.
fn set_root(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

/// The most root-constant buffers a list keeps for reuse (T2.7).
const SPARE_CONSTANTS: usize = 64;

/// Keeps `v` for a later `set_constants` (up to [`SPARE_CONSTANTS`]).
fn keep_spare(spare: &mut Vec<Vec<u32>>, v: Vec<u32>) {
    if spare.len() < SPARE_CONSTANTS && v.capacity() != 0 {
        spare.push(v);
    }
}

/// One bind point's roots as a root call changes them (T2.7): the array,
/// its generation (`Side::roots_gen`), its [`BindMemo`], and the list's
/// spare constant buffers.
pub(crate) struct RootsMut<'a> {
    pub(crate) roots: &'a mut Vec<Root>,
    pub(crate) generation: &'a mut u64,
    pub(crate) memo: &'a mut BindMemo,
    pub(crate) spare: &'a mut Vec<Vec<u32>>,
}

/// Sets a table or view root. With `same_skips` ([`bind_memo_on`]) one
/// equal to what the slot holds changes nothing (the generation stays, so
/// the next draw's bind may be skipped whole); constants it replaces give
/// their buffer to `spare`.
pub(crate) fn put_root(r: RootsMut<'_>, slot: u32, root: Root, same_skips: bool) {
    let s = slot as usize;
    if same_skips && r.roots.get(s) == Some(&root) {
        return;
    }
    if let Some(old) = r.roots.get_mut(s)
        && let Root::Constants(v) = std::mem::replace(old, Root::None)
    {
        keep_spare(r.spare, v);
    }
    set_root(r.roots, slot, root);
    *r.generation = r.generation.wrapping_add(1);
    r.memo.set(slot);
}

/// Sets `values` at dword `offset` of root constants `slot` (a slot of
/// another kind becomes constants, zeros before `offset`). With
/// `same_skips`, the words it holds already change nothing. A slot that
/// becomes constants takes a spare buffer (no allocation once the list has
/// run a while: uProf 1777's `mi_malloc_aligned`).
pub(crate) fn put_constants(
    r: RootsMut<'_>,
    slot: u32,
    values: &[u32],
    offset: u32,
    same_skips: bool,
) {
    let s = slot as usize;
    let start = offset as usize;
    let end = start + values.len();
    if same_skips
        && let Some(Root::Constants(c)) = r.roots.get(s)
        && c.get(start..end) == Some(values)
    {
        return;
    }
    *r.generation = r.generation.wrapping_add(1);
    r.memo.set(slot);
    if !matches!(r.roots.get(s), Some(Root::Constants(_))) {
        let mut v = r.spare.pop().unwrap_or_default();
        v.clear();
        set_root(r.roots, slot, Root::Constants(v));
    }
    if let Root::Constants(c) = &mut r.roots[s] {
        if c.len() < end {
            c.resize(end, 0);
        }
        c[start..end].copy_from_slice(values);
    }
}

impl Drop for Side {
    fn drop(&mut self) {
        self.discard();
    }
}

/// Wave 13: outside-ECL recording CPU ns totals (10 s, summed across recording
/// threads): `[reset_ns, close_ns, draw_dispatch_ns]`.
pub(crate) static REC_CPU_NS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `VICTORY_VK_REC_TIME_EVERY` (default 8; `1` times every call): one draw
/// or dispatch in this many is timed for `REC_CPU_NS[2]`, its time counted
/// that many times. WPR 1958 (house-pan): the two `Instant::now` a call
/// (QueryPerformanceCounter) were 3.7% of the render workers' time in the
/// list calls, for a 10 s log line's total.
fn rec_time_every() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_VK_REC_TIME_EVERY")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(128)
    })
}

struct RecTimer(usize, std::time::Instant);

impl Drop for RecTimer {
    fn drop(&mut self) {
        REC_CPU_NS[self.0].fetch_add(
            self.1.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}

// ---- H23: where `rec_draw` goes (the `vk h23 rec split (10 s)` line) ----

/// H23: a draw's parts, in order (each a [`REC_SPLIT`] sum of time-stamp
/// counter ticks of the split's samples, times their weight): the pipeline
/// found (and the checks before it), the stages' arguments (`bind_stage`),
/// the vertex and index buffers, the claims and notes after them, the
/// recorder's draw (its state and the Vulkan calls), what is left.
const SP_PIPE: usize = 0;
const SP_BIND: usize = 1;
const SP_IA: usize = 2;
const SP_CLAIM: usize = 3;
const SP_VK: usize = 4;
const SP_TAIL: usize = 5;
/// The sampled draws' whole ticks (weighted) and their count.
const SP_DRAW: usize = 6;
const SP_DRAW_N: usize = 7;
/// The sampled dispatches' ticks (weighted) and their count.
const SP_DISP: usize = 8;
const SP_DISP_N: usize = 9;
/// On-processor samples: the thread's cycles (`QueryThreadCycleTime`, less
/// the query's own) against time-stamp ticks over the same calls.
const SP_CPU_CYC: usize = 10;
const SP_CPU_TSC: usize = 11;
const SP_CPU_N: usize = 12;
/// Stage binds kept by [`BindMemo::stage_keeps`] (across pipelines).
const SP_KEPT_X: usize = 13;
/// Graphics pipelines found by the 1-entry path, the list's cache, and
/// those asked of `vkpipe::graphics` (with its wait).
const SP_PIPE_FAST: usize = 14;
const SP_PIPE_CACHE: usize = 15;
const SP_PIPE_ASKED: usize = 16;
/// Vertex slots and index buffers resolved; vertex and index sets that
/// changed nothing (the bound views kept).
const SP_VB_SLOTS: usize = 17;
const SP_IB: usize = 18;
const SP_VB_SAME: usize = 19;
const SP_IB_SAME: usize = 20;
const SP_N: usize = 21;

/// H23: the split's shared sums (10 s, every recording thread's, added once
/// a recording).
static REC_SPLIT: [AtomicU64; SP_N] = [const { AtomicU64::new(0) }; SP_N];

/// The processor's time-stamp counter (a few cycles, no system call).
#[inline]
fn tsc() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: RDTSC has no preconditions on x86-64.
        unsafe { core::arch::x86_64::_rdtsc() }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        static BASE: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
        BASE.get_or_init(Instant::now).elapsed().as_nanos() as u64
    }
}

/// The calling thread's cycles so far (`QueryThreadCycleTime`).
fn thread_cycles() -> u64 {
    use windows_sys::Win32::System::Threading::GetCurrentThread;
    use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;
    let mut c = 0u64;
    // SAFETY: the pseudo-handle of the calling thread; `c` is a valid out.
    unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut c) };
    c
}

/// H23: which sample a call is ([`Side::split_this`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sampling {
    None,
    /// The split's, of this weight.
    Split(u32),
    /// The on-processor sample.
    Cpu,
}

/// H23: a draw's split marks (`tsc` at each part's end; `[0]` its start),
/// taken on the split's sample only.
#[derive(Clone, Copy, Default)]
struct SplitMarks {
    on: bool,
    at: [u64; 7],
}

impl SplitMarks {
    #[inline]
    fn mark(&mut self, i: usize) {
        if self.on {
            self.at[i] = tsc();
        }
    }
}

/// H23: when the split's line is next due (time-stamp ticks; 0: not yet
/// started), and the (clock, ticks) it was last said at.
static SPLIT_DUE: AtomicU64 = AtomicU64::new(0);
static SPLIT_LAST: std::sync::Mutex<Option<(Instant, u64)>> = std::sync::Mutex::new(None);

/// H23: says the split's line when 10 s have passed (or a replay's stats
/// epoch moved). One relaxed load and a counter read when not due.
fn split_log_maybe() {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    let now = tsc();
    let due = now >= SPLIT_DUE.load(Relaxed);
    // A replay's new stats epoch says the line now (`victory_vk::stats_due`).
    let forced = !due && victory_vk::stats_due(&SEEN);
    if !due && !forced {
        return;
    }
    let Ok(mut last) = SPLIT_LAST.try_lock() else {
        return;
    };
    let clock = Instant::now();
    let Some((then, then_tsc)) = *last else {
        *last = Some((clock, now));
        // Looked at again in ~1 s of a ≥1 GHz counter, then timed properly.
        SPLIT_DUE.store(now.saturating_add(1 << 30), Relaxed);
        return;
    };
    let ns = clock.duration_since(then).as_nanos() as f64;
    let ticks = now.saturating_sub(then_tsc) as f64;
    if ns <= 0.0 || ticks <= 0.0 {
        return;
    }
    let per_ns = ticks / ns;
    if ns < 10e9 && !forced {
        let left = ((10e9 - ns) * per_ns) as u64;
        SPLIT_DUE.store(now.saturating_add(left.max(1)), Relaxed);
        return;
    }
    *last = Some((clock, now));
    SPLIT_DUE.store(now.saturating_add((10e9 * per_ns) as u64), Relaxed);
    drop(last);
    let s: [u64; SP_N] = std::array::from_fn(|i| REC_SPLIT[i].swap(0, Relaxed));
    let ms = |t: u64| t as f64 / per_ns / 1e6;
    // A sample's weight is `rec_time_every` (fixed for the run): the
    // weighted sums stand for every call, and a sampled call's mean is the
    // sum over the weight and the samples.
    let every = f64::from(rec_time_every());
    let per = |t: u64, n: u64| {
        if n == 0 {
            0.0
        } else {
            t as f64 / per_ns / every / n as f64
        }
    };
    let draw_w = s[SP_DRAW];
    let disp_w = s[SP_DISP];
    let oncpu = if s[SP_CPU_TSC] == 0 {
        0.0
    } else {
        100.0 * s[SP_CPU_CYC] as f64 / s[SP_CPU_TSC] as f64
    };
    tracing::info!(
        on = u8::from(crate::vkpipe::rec_opt_on()),
        tsc_ghz = %format_args!("{per_ns:.2}"),
        draw_ms = %format_args!("{:.0}", ms(draw_w)),
        dispatch_ms = %format_args!("{:.0}", ms(disp_w)),
        draw_split_ms = %format_args!(
            "pipe={:.0} bind={:.0} ia={:.0} claim={:.0} vk={:.0} tail={:.0}",
            ms(s[SP_PIPE]),
            ms(s[SP_BIND]),
            ms(s[SP_IA]),
            ms(s[SP_CLAIM]),
            ms(s[SP_VK]),
            ms(s[SP_TAIL]),
        ),
        // Per sampled call (ns): the samples' unweighted means.
        per_call_ns = %format_args!(
            "draw={:.0} dispatch={:.0}",
            per(draw_w, s[SP_DRAW_N]),
            per(disp_w, s[SP_DISP_N]),
        ),
        samples = %format_args!("draws={} dispatches={} oncpu={}", s[SP_DRAW_N], s[SP_DISP_N], s[SP_CPU_N]),
        oncpu_pct = %format_args!("{oncpu:.0}"),
        stage_binds = %format_args!("kept_across_pipelines={}", s[SP_KEPT_X]),
        pipes = %format_args!(
            "fast={} list_cache={} asked={}",
            s[SP_PIPE_FAST], s[SP_PIPE_CACHE], s[SP_PIPE_ASKED]
        ),
        ia = %format_args!(
            "vb_slots_resolved={} ib_resolved={} vb_sets_same={} ib_sets_same={}",
            s[SP_VB_SLOTS], s[SP_IB], s[SP_VB_SAME], s[SP_IB_SAME]
        ),
        "vk h23 rec split (10 s)"
    );
}

impl Side {
    /// Begins a recording (`Recorder::begin`), or fails the list.
    fn begin(&mut self) {
        self.snap = self.b.addr();
        self.ran = false;
        self.closed = empty_keep();
        // Wave 12B: one setting for the whole recording; its caches start
        // empty (the pipelines and shaders of the last one need not be
        // alive any more).
        self.opt = record_opt_on();
        self.w28a = w28a_rec_opt();
        self.rec_opt = crate::vkpipe::rec_opt_on();
        self.gfx_pipes.clear();
        self.last_gfx_fast = None;
        self.cmp_pipes.clear();
        self.stage_shaders = None;
        self.bake_pipe = None;
        self.scratch_twin.0.clear();
        self.scratch_twin.1.clear();
        self.w17a = crate::vkrt::w17a_opt();
        self.twin_pending.clear();
        self.twin_fresh.clear();
        self.rt_pending = None;
        self.held_clear = None;
        if self.opt && self.holds.capacity() < self.holds_cap {
            self.holds.reserve(self.holds_cap);
        }
        let heaps = self.b.heap.addrs(&self.b.samplers);
        let opt = self.opt;
        let w28a = self.w28a;
        self.phase = match Recorder::begin_on(
            &self.b.dev,
            &self.b.arenas,
            &self.b.writer,
            heaps,
            self.queue,
        ) {
            Ok(mut r) => {
                r.set_record_opt(opt);
                r.set_w28a(w28a);
                Phase::Open(r)
            }
            Err(e) => {
                count(C::BeginErrors, 1);
                static SAID: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if !SAID.swap(true, Relaxed) {
                    tracing::error!(error = %e, "vk: a list recording cannot begin");
                }
                Phase::Failed(format!("begin: {e}"))
            }
        };
    }

    /// Drops the recording: an open one gives its arena back by
    /// `Drop for Recorder`; a closed one lets go of its `Executable`, whose
    /// last holder (this, or the last execution still running) gives the
    /// arena and the textures back.
    fn discard(&mut self) {
        self.flush_counts();
        self.res_flush();
        drop(std::mem::replace(&mut self.phase, Phase::Submitted));
        // An open recording's: nothing will use the textures it named.
        self.holds.clear();
        self.alias = Default::default();
        self.alias_draw_uavs.clear();
        self.alias_bound.clear();
        self.back.clear();
        self.back_bound.clear();
        // Wave 17A: nothing deferred outlives its recording.
        self.twin_pending.clear();
        self.twin_fresh.clear();
        self.rt_pending = None;
        self.held_clear = None;
        // Nor the structures its builds made (a closed recording's went with
        // its `Executable`).
        self.rt = None;
        // Wave C: nor a G-buffer copy still to record, nor RR's images.
        self.rr_pending = None;
        self.rr_keep.clear();
    }

    /// Wave 17A: records what this recording deferred (the pending
    /// structure builds, then the twins' copies back): before any call that
    /// is not a dispatch or a barrier, and at Close.
    /// A held depth clear ([`held_clear`]) goes in last: what is pending with
    /// it came after it (dispatches and builds keep it held), and on the
    /// console a dispatch's writes through a depth texture's UAV do not
    /// change its HTile, so a clear not undone by a resummarize still wins.
    #[inline]
    pub(crate) fn flush_deferred(&mut self) {
        if self.rt_pending.is_some() || !self.twin_pending.is_empty() || !self.twin_fresh.is_empty()
        {
            self.flush_rt();
            self.flush_twins();
        }
        self.flush_held_clear();
    }

    /// [`Side::flush_deferred`] for a call that leaves a held clear's texture
    /// alone (state, or a draw into other targets): the clear
    /// ([`held_clear`]) stays held, what is pending with it goes in.
    fn flush_deferred_keep_held(&mut self) {
        let held = self.held_clear.take();
        self.flush_deferred();
        self.held_clear = held;
    }

    /// Wave 17A: the pending structure builds ([`Side::record_rt_op`]) as
    /// one batch.
    fn flush_rt(&mut self) {
        let Some(builds) = self.rt_pending.take() else {
            return;
        };
        let Side {
            b,
            snap,
            phase,
            rt,
            failed,
            ..
        } = self;
        let Phase::Open(rec) = phase else {
            return;
        };
        if failed.is_some() {
            return;
        }
        crate::vkrt::rt10(crate::vkrt::R_W17_BATCHES, 1);
        crate::vkrt::record(b, snap, rec, rt, crate::vkrt::VkRtOp::Build(builds));
    }

    /// Wave 17A: every twin holding this recording's writes is copied back
    /// into its depth texture now; and nothing counts as freshly discarded
    /// any more (the call that flushes may write the depth texture).
    fn flush_twins(&mut self) {
        self.twin_fresh.clear();
        if self.twin_pending.is_empty() {
            return;
        }
        let b = self.b;
        let Phase::Open(rec) = &mut self.phase else {
            self.twin_pending.clear();
            return;
        };
        for p in self.twin_pending.drain(..) {
            twin_copy_back(b, rec, p);
        }
    }

    /// Wave 17A: a whole-texture discard of the title resource at `resource`
    /// was recorded (an enhanced barrier from an undefined layout or with the
    /// discard flag). Its twin's writes pending in this recording are
    /// dropped (nothing may read what a discard left), and until something
    /// else is recorded a dispatch writing its twin copies nothing into it.
    /// Only depth textures without a stencil twin (the shadow maps), and only
    /// a discard of every subresource (`range`: the barrier's first mip or
    /// subresource index, mips, first slice, slices; [`discard_covers`]).
    pub(crate) fn twin_discarded(&mut self, resource: usize, range: [u32; 4]) {
        if !self.w17a || resource == 0 {
            return;
        }
        let Some(tex) = crate::vk_tex::global().lookup(&crate::vk_tex::TexKey::Resource(resource))
        else {
            return;
        };
        let Some(tw) = tex.twin() else {
            return;
        };
        if tw.has_stencil() || !discard_covers(range, tw.shape()) {
            return;
        }
        let before = self.twin_pending.len();
        self.twin_pending.retain(|p| !Arc::ptr_eq(&p.tex, &tex));
        if self.twin_pending.len() != before {
            crate::vk_tex::twin::TWIN17[crate::vk_tex::twin::T_BACK_DROPPED].fetch_add(1, Relaxed);
        }
        if !self.twin_fresh.iter().any(|t| Arc::ptr_eq(t, &tex)) {
            self.twin_fresh.push(tex);
        }
    }

    /// A ray-tracing structure call of the title (`crate::vkrt`,
    /// `VICTORY_VK_HW_RT=1`) at this place of the recording: the builds and
    /// copies are recorded in title order, and what they make is kept by this
    /// recording until its list has run.
    pub(crate) fn record_rt_op(&mut self, op: crate::vkrt::VkRtOp) {
        // Wave 17A: a build call is kept and joined by the next ones while
        // nothing else is recorded (barriers aside: the batch keeps title
        // order inside, BLASes before the TLASes over them), then recorded
        // as one `execute_op` ([`Side::flush_rt`]); a copy goes in at once.
        if self.w17a && matches!(self.phase, Phase::Open(_)) && self.failed.is_none() {
            crate::vkrt::rt10(crate::vkrt::R_W17_OPS_IN, 1);
            let op = match op {
                crate::vkrt::VkRtOp::Build(builds) => {
                    let join = self
                        .rt_pending
                        .as_deref()
                        .map(|p| crate::vkrt::rt_may_join(p, &builds));
                    match join {
                        Some(true) => {
                            if let Some(p) = self.rt_pending.as_mut() {
                                p.extend(builds);
                            }
                            crate::vkrt::rt10(crate::vkrt::R_W17_MERGED, 1);
                        }
                        Some(false) => {
                            self.flush_rt();
                            self.rt_pending = Some(builds);
                        }
                        None => self.rt_pending = Some(builds),
                    }
                    return;
                }
                other => other,
            };
            self.flush_rt();
            crate::vkrt::rt10(crate::vkrt::R_W17_BATCHES, 1);
            let Side {
                b, snap, phase, rt, ..
            } = self;
            if let Phase::Open(rec) = phase {
                crate::vkrt::record(b, snap, rec, rt, op);
            }
            return;
        }
        let Side {
            b,
            snap,
            phase,
            rt,
            failed,
            ..
        } = self;
        let Phase::Open(rec) = phase else {
            return;
        };
        if failed.is_some() {
            return;
        }
        crate::vkrt::record(b, snap, rec, rt, op);
    }

    /// `Reset[X]`: the old recording is dropped, a new one begins with
    /// `pipeline` bound and nothing else.
    pub(crate) fn reset(&mut self, pipeline: This) {
        let _t = RecTimer(0, std::time::Instant::now());
        self.discard();
        self.res_viewport = (0, 0);
        // Emptied, not replaced: the next recording reuses the allocations
        // (T2.7: the root constants' buffers too).
        for r in &mut self.roots {
            for root in r.drain(..) {
                if let Root::Constants(v) = root {
                    keep_spare(&mut self.spare_constants, v);
                }
            }
        }
        self.memo = Default::default();
        self.last_used = None;
        self.heaps = [0; 2];
        self.pipeline = pipeline as usize;
        self.failed = None;
        self.topology = 0;
        self.index = IndexView::default();
        self.vertex = [VertexView::default(); 32];
        self.targets.clear();
        self.targets_gen = self.targets_gen.wrapping_add(1);
        self.values = values::State::default();
        self.last_gfx_pipe = None;
        self.last_gfx_bind = None;
        self.last_vb_bound = None;
        self.last_ib_bound = None;
        self.begin();
    }

    /// `Close`: the recording becomes a `Recorded` (or the list's error).
    pub(crate) fn close(&mut self) {
        let _t = RecTimer(1, std::time::Instant::now());
        self.flush_counts();
        self.res_flush();
        // Wave 17A: what the recording deferred goes in before its end.
        self.flush_deferred();
        if !matches!(self.phase, Phase::Open(_)) {
            // Closed twice, or never begun: what it was stays.
            return;
        }
        // Wave C: a G-buffer pass still armed ends with the recording.
        if let Some(p) = self.rr_pending.take() {
            self.record_gbuffer_copy(p);
        }
        let Phase::Open(mut rec) = std::mem::replace(&mut self.phase, Phase::Submitted) else {
            return;
        };
        self.back_bound.clear();
        if let Some(why) = self.failed.take() {
            drop(rec);
            self.back.clear();
            self.phase = Phase::Failed(why);
            return;
        }
        // The texback textures it wrote: into the down ring, last
        // (`crate::vk_texback`). Each is held with the list. Dropped with
        // the recording if it cannot finish (never submitted: cancelled).
        let backs = {
            let holds = &mut self.holds;
            crate::vk_texback::record(self.b, &mut rec, std::mem::take(&mut self.back), |tex| {
                let held = Held::new(tex);
                let snap = held.snap.clone();
                if !holds.iter().any(|h| Arc::ptr_eq(&h.snap, &snap)) {
                    holds.push(held);
                }
                snap
            })
        };
        self.phase = match rec.finish() {
            Ok(r) => {
                count(C::Recorded, 1);
                self.holds_cap = self.holds.len().min(4096);
                let holds = Arc::new(ListKeep {
                    held: std::mem::take(&mut self.holds).into(),
                    alias: std::mem::take(&mut self.alias),
                    backs,
                });
                self.alias_draw_uavs.clear();
                self.alias_bound.clear();
                self.closed = holds.clone();
                // The ray-tracing builds' scratch and structures live as long
                // as the textures: until the last execution has run.
                let rt = self.rt.take();
                // Wave C: RR's images live as long.
                let rr_keep = std::mem::take(&mut self.rr_keep);
                Phase::Closed(
                    self.b
                        .submit
                        .executable(r, Some(Box::new((holds, rt, rr_keep)))),
                )
            }
            Err(e) => {
                tracing::error!(error = %e, "vk: a list recording cannot finish");
                Phase::Failed(format!("finish: {e}"))
            }
        };
    }

    /// What `ExecuteCommandLists` takes of this list.
    pub(crate) fn take(&mut self) -> Take {
        match &self.phase {
            Phase::Closed(e) => Take::Ready(
                e.clone(),
                std::mem::replace(&mut self.ran, true),
                self.closed.clone(),
            ),
            Phase::Failed(why) => Take::Failed(why.clone()),
            Phase::Open(_) => Take::NotClosed,
            Phase::Submitted => Take::Gone,
        }
    }

    /// `SetPipelineState`.
    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
    }

    /// `SetDescriptorHeaps`: the view heap and the sampler heap the title
    /// binds (the vk heaps are the same two; only the title's heap start is
    /// needed, for a table's offset).
    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        let before = self.heaps;
        self.heaps = [0; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                self.heaps[usize::from(samplers)] = h as usize;
            }
        }
        // Wave 12B: the same heaps set again change nothing a bind reads
        // (a heap's start is fixed while the list may use it), so the
        // generation, and with it the bind memos, stay.
        if self.opt && self.heaps == before {
            return;
        }
        self.heaps_gen = self.heaps_gen.wrapping_add(1);
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        self.set_plain_root(compute, slot, Root::Table(handle));
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        self.set_plain_root(compute, slot, Root::View(address));
    }

    /// A table or view root ([`put_root`]).
    fn set_plain_root(&mut self, compute: bool, slot: u32, root: Root) {
        let i = usize::from(compute);
        put_root(
            RootsMut {
                roots: &mut self.roots[i],
                generation: &mut self.roots_gen[i],
                memo: &mut self.memo[i],
                spare: &mut self.spare_constants,
            },
            slot,
            root,
            bind_memo_on(),
        );
    }

    /// `SetXRoot32BitConstant(s)` ([`put_constants`]).
    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let i = usize::from(compute);
        put_constants(
            RootsMut {
                roots: &mut self.roots[i],
                generation: &mut self.roots_gen[i],
                memo: &mut self.memo[i],
                spare: &mut self.spare_constants,
            },
            slot,
            values,
            offset,
            bind_memo_on(),
        );
    }

    /// `Dispatch` / `DispatchX`.
    pub(crate) fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.pend.dispatches += 1;
        let every = self.time_this();
        if every == 0 {
            match self.split_this() {
                Sampling::None => self.dispatch_as(|rec| rec.dispatch(x, y, z)),
                Sampling::Split(w) => {
                    let t0 = tsc();
                    self.dispatch_as(|rec| rec.dispatch(x, y, z));
                    let d = tsc().saturating_sub(t0);
                    let s = &mut self.pend.split;
                    s[SP_DISP] += d * u64::from(w);
                    s[SP_DISP_N] += 1;
                }
                Sampling::Cpu => self.on_cpu_sample(|s| s.dispatch_as(|rec| rec.dispatch(x, y, z))),
            }
            return;
        }
        let t = std::time::Instant::now();
        self.dispatch_as(|rec| rec.dispatch(x, y, z));
        self.pend.ns += t.elapsed().as_nanos() as u64 * u64::from(every);
    }

    /// Whether this draw or dispatch is timed ([`rec_time_every`]): the
    /// weight of its time, or 0.
    #[inline]
    fn time_this(&mut self) -> u32 {
        let every = rec_time_every();
        self.time_tick += 1;
        if self.time_tick >= every {
            self.time_tick = 0;
            every
        } else {
            0
        }
    }

    /// H23: whether a call [`Self::time_this`] did not time is one of the
    /// split's samples (`Split`, of that weight: halfway between two timed
    /// calls), or the on-processor sample (a quarter of the way, one cycle
    /// in 8). Never the timed call, so neither sample's own reads reach
    /// `REC_CPU_NS`.
    #[inline]
    fn split_this(&mut self) -> Sampling {
        let every = rec_time_every();
        if every < 8 {
            return Sampling::None;
        }
        if self.time_tick == every / 2 {
            return Sampling::Split(every);
        }
        if self.time_tick == every / 4 {
            self.cpu_n = self.cpu_n.wrapping_add(1);
            if self.cpu_n % 8 == 0 {
                return Sampling::Cpu;
            }
        }
        Sampling::None
    }

    /// H23: `call` with the thread's cycles and the time-stamp ticks it
    /// took added to the on-processor sums. The cycles of one query (taken
    /// twice in a row first) are taken off: a query's own system call is
    /// partly counted on either side.
    fn on_cpu_sample(&mut self, call: impl FnOnce(&mut Self)) {
        let c0 = thread_cycles();
        let c1 = thread_cycles();
        let t0 = tsc();
        call(self);
        let t1 = tsc();
        let c2 = thread_cycles();
        let own = c1.saturating_sub(c0);
        let s = &mut self.pend.split;
        s[SP_CPU_CYC] += c2.saturating_sub(c1).saturating_sub(own);
        s[SP_CPU_TSC] += t1.saturating_sub(t0);
        s[SP_CPU_N] += 1;
    }

    /// Adds [`Side::pend`] to the shared counters.
    fn flush_counts(&mut self) {
        let p = std::mem::take(&mut self.pend);
        if p.draws != 0 {
            count(C::Draws, p.draws);
        }
        if p.dispatches != 0 {
            count(C::Dispatches, p.dispatches);
        }
        if p.ns != 0 {
            REC_CPU_NS[2].fetch_add(p.ns, Relaxed);
        }
        if p.binds != 0 {
            count(C::StageBinds, p.binds);
        }
        if p.kept != 0 {
            count(C::StageKept, p.kept);
        }
        // H23: the split's sums, once a recording.
        for (c, &n) in REC_SPLIT.iter().zip(&p.split) {
            if n != 0 {
                c.fetch_add(n, Relaxed);
            }
        }
        split_log_maybe();
    }

    /// A dispatch whose last call is `record`, made once the pipeline and the
    /// arguments are bound (P7: an indirect one).
    fn dispatch_as(&mut self, record: impl FnOnce(&mut Recorder)) {
        // Wave 17A: pending structure builds go in first; the twins' copies
        // back are looked at below (a dispatch writing the same twins keeps
        // them).
        self.flush_rt();
        let Side {
            b,
            snap,
            phase,
            roots,
            pipeline,
            heaps,
            failed,
            alias,
            back,
            heaps_gen,
            memo,
            pend,
            opt,
            w28a,
            cmp_pipes,
            scratch_twin,
            w17a,
            twin_pending,
            twin_fresh,
            ..
        } = self;
        let w17a = *w17a;
        let w28a = *w28a;
        let b = *b;
        let opt = *opt;
        let Phase::Open(rec) = phase else {
            skip(Skip::Failed, "dispatch on a list that is not recording");
            return;
        };
        if failed.is_some() {
            skip(Skip::Failed, "dispatch after a failure");
            return;
        }
        let this = *pipeline as This;
        // Main 12-03 (runs 1205-1211: copy-backs put bounding-box patterns
        // over the title's pointers): the structure builder's stages store
        // through root views with no size, computed from structures nothing
        // built, onto the title's neighbouring objects. D3D12 drops them
        // unless `VICTORY_BVH_BUILDER=1` (D3D12 run 98); so does vk.
        if crate::pipeline::is_builder(this) {
            skip(
                Skip::Builder,
                "a stage of the ray-tracing structure builder, which is off",
            );
            return;
        }
        let Some(vk) = crate::pipeline::vk_of(this) else {
            skip(Skip::NoPipeline, "dispatch");
            return;
        };
        let Some(ticket) = vk.compute_ticket() else {
            let why = if vk.refused().is_some() {
                Skip::Refused
            } else {
                Skip::WrongKind
            };
            skip(
                why,
                vk.refused()
                    .unwrap_or("a dispatch with a graphics pipeline"),
            );
            return;
        };
        let (Some(root), Some(shader)) = (
            vk.compute_root(),
            crate::pipeline::shaders_of(this)
                .iter()
                .find(|s| s.stage == "compute"),
        ) else {
            skip(Skip::NoPipeline, "a compute pipeline without its shader");
            return;
        };
        // Wave 12B: the pipeline this recording resolved for it already.
        let cached = if opt {
            cmp_pipes.get(pipe_slot(*pipeline), pipeline)
        } else {
            None
        };
        let pipe = match cached {
            Some(p) => p,
            None => match wait_ticket(b, ticket) {
                Ok(p) => {
                    if opt {
                        cmp_pipes.put(pipe_slot(*pipeline), *pipeline, p);
                    }
                    p
                }
                Err(Wait::Failed(why)) => {
                    skip(Skip::Refused, &why);
                    return;
                }
                Err(Wait::Busy) => {
                    skip(Skip::NotReady, "its pipeline is still being made");
                    return;
                }
                Err(Wait::TimedOut(why)) => {
                    if timeout_fails() {
                        tracing::error!(%why, "vk: a recording fails");
                        *failed = Some(why);
                        skip(Skip::Failed, "a pipeline did not come");
                    } else {
                        timed_out(&why);
                    }
                    return;
                }
            },
        };
        // Main 12-04: depth textures written through UAVs go through their
        // colour twins (`vk_tex::twin`); the copies (and the D24 conversion
        // program) come before the title's state is bound.
        let (mut twins, mut pooled) = if opt {
            // Wave 12B: into the side's lists (no allocation a dispatch).
            let mut uses = std::mem::take(scratch_twin);
            twin_uses_into(
                &roots[1],
                std::slice::from_ref(shader),
                back,
                &mut uses,
                true,
            );
            uses
        } else {
            twin_uses(&roots[1], std::slice::from_ref(shader), back)
        };
        // Main 12-07: pooled images it writes take their tiles (a handover
        // inside the list is discarded here, ahead of the dispatch).
        // Wave 17A: copies back this dispatch may not run ahead of go in
        // before its alias handovers and its copies in.
        if w17a {
            twins_settle(b, rec, &twins, twin_pending, &roots[1], shader);
        }
        for p in &pooled {
            alias_use(alias, rec, p, crate::vk_alias_own::kind::UAV);
        }
        if w17a {
            twins_before_w17(b, rec, &twins, twin_pending, twin_fresh);
        } else {
            twins_before(b, rec, &twins);
        }
        // T2.7: the last complete bind of this pipeline under these heaps
        // gave the recorder what this one would, unless a root it reads was
        // set since (`BindMemo`; per-call tags want every bind).
        let memo_on = bind_memo_on() && !rec.crumbs_on() && !victory_vk::list::card_time::on();
        let memo = &mut memo[1];
        let partial = memo.start(memo_on, *pipeline, *heaps_gen, 1);
        let mut masks = memo.stages();
        if memo.keeps(partial, 0) {
            pend.kept += 1;
        } else {
            let args = Args {
                b,
                roots: &roots[1],
                heaps,
                bind: Bind::Compute,
                missed: Default::default(),
                opt,
                w28a,
            };
            if let Err(why) = args.bind_stage(snap, rec, Stage::Compute, shader, root) {
                skip_shaders(why, "dispatch", &[shader.hash.as_str()]);
                return;
            }
            pend.binds += 1;
            masks[0] = if args.missed.get() {
                None
            } else {
                shader_stage_roots(shader, opt)
            };
        }
        keep_call(
            rec,
            "dispatch",
            std::slice::from_ref(shader),
            &roots[1],
            heaps,
        );
        rec.set_pipeline(&pipe);
        // `VICTORY_VK_FENCE_PROGRAMS` (diagnostic, main 12-12): a full
        // barrier before and after each dispatch of these programs.
        if victory_vk::list::chain_trace::on() {
            let h = shader.hash.to_string();
            // `VICTORY_CAPTURE_FRAMES` frames too (main 12-13), not only a
            // capture burst's.
            if victory_vk::list::chain_trace::named(&h)
                && (crate::capture::in_burst(crate::frame::current())
                    || crate::capture::wanted(crate::frame::current()))
            {
                victory_vk::list::chain_trace::hit(&format!(
                    "frame {} dispatch of {h}",
                    crate::frame::current()
                ));
            } else {
                victory_vk::list::chain_trace::note(|| format!("call {h}"));
            }
        }
        let (fence_before, fence_after) = if fenced_programs().is_empty() {
            (false, false)
        } else {
            fenced_program(&shader.hash.to_string())
        };
        if fence_before {
            rec.full_barrier();
        }
        record(rec);
        if fence_after {
            rec.full_barrier();
        } else if temporal_resolve_barrier(&shader.hash) {
            // Its UAV stores ordered before any later shader's reads of the
            // packed history through typed views (RTX 50 history flicker;
            // from dagorhir-larpiest/dagorhir 03af73832, GPL-3.0).
            use vk::AccessFlags2 as A;
            use vk::PipelineStageFlags2 as S;
            rec.own_barrier(
                S::COMPUTE_SHADER,
                A::SHADER_STORAGE_WRITE,
                S::ALL_COMMANDS,
                A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ | A::SHADER_READ,
            );
        }
        if w17a {
            twins_after_w17(b, rec, &twins, twin_pending, twin_fresh);
        } else {
            twins_after(b, rec, &twins);
        }
        if opt {
            // Wave 12B: emptied (no texture held past its call), room kept.
            twins.clear();
            pooled.clear();
            *scratch_twin = (twins, pooled);
        }
        ambient_after(rec, &roots[1], shader);
        // `VICTORY_VK_HOIST_RANGES`: a dispatch no longer makes later indirect
        // clamps inline by itself; only one whose writes were not all
        // declared (a table UAV that did not resolve or was too large to
        // claim) does.
        // T2.7: claims last the whole recording, so a partial bind whose
        // table UAV roots did not change would make the same ones again:
        // left out. Only after a complete claim (one that missed a view may
        // find it later).
        let uavs = if memo.keeps_uavs(partial) {
            memo.uavs()
        } else if claim_table_uavs_opt(rec, &roots[1], std::slice::from_ref(shader), opt) {
            if opt {
                facts_uav_roots(std::slice::from_ref(shader))
            } else {
                uav_table_roots(std::slice::from_ref(shader))
            }
        } else {
            rec.note_unknown_writer();
            None
        };
        memo.done(*pipeline, *heaps_gen, masks, uavs);
        if flip::uav_targets_on() {
            note_uav_targets(&roots[1], shader);
        }
        if !readers_of().is_empty() {
            note_readers(&roots[1], shader, "dispatch");
        }
        if !describe_programs().is_empty() {
            describe_call(&roots[1], shader, "dispatch");
        }
        if kind_check_on() {
            kind_check(&roots[1], shader);
        }
        if watched_shader(&shader.hash) {
            keep_watched(
                "dispatch",
                std::slice::from_ref(shader),
                &roots[1],
                heaps,
                "",
                None,
                rec.seq(),
                Vec::new(),
            );
        }
        if flip::dispatch_log_wanted() {
            say_tables(
                "dispatch",
                &[],
                std::slice::from_ref(shader),
                &roots[1],
                heaps,
            );
        }
        // Wave C (DLSS RR): the reflections' resolve gives the camera and
        // the hit distances.
        let rr = crate::streamline::rr_armed();
        let fg = crate::streamline::fg::taking();
        let reflections = (rr || fg) && shader.hash.starts_with(crate::streamline::rr::REFLECTIONS);
        if reflections {
            if rr {
                self.rr_on_reflections();
            } else {
                // Frame generation alone: the camera only.
                self.fg_on_reflections();
            }
        }
    }

    /// The recorder, while the recording is open (Wave 17A: what the
    /// recording deferred goes in first, [`Side::flush_deferred`]).
    fn recorder(&mut self) -> Option<&mut Recorder> {
        // State alone: a held clear waits for a call that records work.
        self.flush_deferred_keep_held();
        match &mut self.phase {
            Phase::Open(rec) => Some(rec.as_mut()),
            _ => None,
        }
    }

    /// `IASetPrimitiveTopology`: kept for the draws (the recorder is given
    /// it, as a Vulkan topology, at each draw).
    pub(crate) fn set_topology(&mut self, topology: u32) {
        self.topology = topology;
    }

    /// Gives the draws counted under the viewport and depth target in force
    /// to `res_meter` (only those that can be the scene's: a depth target,
    /// and a widescreen viewport of enough width).
    fn res_flush(&mut self) {
        if self.res_draws == 0 {
            return;
        }
        if self.targets.depth.is_some()
            && let Some(key) = crate::res_meter::key(self.res_viewport.0, self.res_viewport.1)
        {
            crate::res_meter::add(key, self.res_draws);
        }
        self.res_draws = 0;
    }

    /// `RSSetViewports`.
    pub(crate) fn set_viewports(&mut self, viewports: &[D3D12_VIEWPORT]) {
        if let Some(first) = viewports.first() {
            let now = (first.Width.round() as u32, first.Height.round() as u32);
            if now != self.res_viewport {
                self.res_flush();
                self.res_viewport = now;
            }
        }
        // H23: on the stack (D3D12 sets at most 16; more go through a Vec).
        let mut on_stack = [vk::Viewport::default(); STATE_ON_STACK];
        let heap: Vec<vk::Viewport>;
        let v: &[vk::Viewport] = if viewports.len() <= STATE_ON_STACK {
            for (d, s) in on_stack.iter_mut().zip(viewports) {
                *d = viewport(s);
            }
            &on_stack[..viewports.len()]
        } else {
            heap = viewports.iter().map(viewport).collect();
            &heap
        };
        if let Some(rec) = self.recorder() {
            rec.set_viewports(v);
        }
    }

    /// `RSSetScissorRects`.
    pub(crate) fn set_scissors(&mut self, rects: &[RECT]) {
        // H23: on the stack, as the viewports.
        let mut on_stack = [vk::Rect2D::default(); STATE_ON_STACK];
        let heap: Vec<vk::Rect2D>;
        let r: &[vk::Rect2D] = if rects.len() <= STATE_ON_STACK {
            for (d, s) in on_stack.iter_mut().zip(rects) {
                *d = scissor(s);
            }
            &on_stack[..rects.len()]
        } else {
            heap = rects.iter().map(scissor).collect();
            &heap
        };
        if let Some(rec) = self.recorder() {
            rec.set_scissors(r);
        }
    }

    /// `OMSetBlendFactor` (none given: unchanged).
    pub(crate) fn set_blend_factor(&mut self, factor: Option<&[f32; 4]>) {
        if let (Some(f), Some(rec)) = (factor, self.recorder()) {
            rec.set_blend_factor(*f);
        }
    }

    /// `OMSetStencilRef`.
    pub(crate) fn set_stencil_ref(&mut self, reference: u32) {
        if let Some(rec) = self.recorder() {
            rec.set_stencil_ref(reference);
        }
    }

    /// `OMSetDepthBounds`.
    pub(crate) fn set_depth_bounds(&mut self, min: f32, max: f32) {
        if let Some(rec) = self.recorder() {
            rec.set_depth_bounds(min, max);
        }
    }

    /// `IASetIndexBuffer` (none: cleared).
    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        let new = view.copied().unwrap_or_default();
        let old = self.index;
        self.index = new;
        // H23: the same view set again changes nothing a draw resolves (the
        // address snapshot is the recording's): the generation, and with it
        // the bound index buffer, stay.
        if self.rec_opt
            && (old.address, old.size, old.format) == (new.address, new.size, new.format)
        {
            self.pend.split[SP_IB_SAME] += 1;
            return;
        }
        self.ib_gen = self.ib_gen.wrapping_add(1);
    }

    /// `IASetVertexBuffers` with views.
    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        let mut changed = false;
        for (slot, v) in self.vertex.iter_mut().skip(start as usize).zip(views) {
            changed |= !same_vertex(slot, v);
            *slot = *v;
        }
        // H23: as the index buffer's.
        if self.rec_opt && !changed {
            self.pend.split[SP_VB_SAME] += 1;
            return;
        }
        self.vb_gen = self.vb_gen.wrapping_add(1);
    }

    /// `IASetVertexBuffers` with none: those slots are cleared.
    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        let mut changed = false;
        for slot in self
            .vertex
            .iter_mut()
            .skip(start as usize)
            .take(count as usize)
        {
            changed |= !same_vertex(slot, &VertexView::default());
            *slot = VertexView::default();
        }
        if self.rec_opt && !changed {
            self.pend.split[SP_VB_SAME] += 1;
            return;
        }
        self.vb_gen = self.vb_gen.wrapping_add(1);
    }

    /// `OMSetRenderTargets`: each handle's view record names a resource and a
    /// slice of it; the texture is made on first use (P2b), the view by the
    /// view cache, and the recorder is given the set. A target that has no
    /// record, texture or format is left out and counted, as the D3D12 path
    /// leaves out one with no record; one the card cannot render to makes the
    /// draws into the set skip (`Skip::UnrenderableTarget`).
    pub(crate) fn set_targets(&mut self, handles: &[u64], depth: u64) {
        self.res_flush();
        // Wave 17A: a twin's writes go back before its texture may be bound.
        self.flush_deferred_keep_held();
        let b = self.b;
        let mut t = Targets::default();
        let mut made = Vec::new();
        for &h in handles.iter().take(MAX_COLORS) {
            let Some(record) = crate::descriptor::rtv_record(h) else {
                count(C::NullTargets, 1);
                continue;
            };
            match target_view_as(b, record.resource, record.words(), false, true) {
                Ok(m) => {
                    if let Some(e) = m.e5 {
                        t.e5.push(e);
                    }
                    t.notes.push(flip::Target {
                        id: u64::from(m.tex.texture_id().0),
                        resource: record.resource as usize,
                        address: m.address,
                        extent: (m.extent.width, m.extent.height),
                        dxgi: m.dxgi,
                    });
                    t.formats.push(m.dxgi);
                    t.samples = t.samples.max(m.samples);
                    t.colors.push(ColorTarget {
                        view: m.view,
                        image: m.image,
                        format: m.format,
                        extent: m.extent,
                        layers: m.layers,
                        mip: m.mip,
                        first_layer: m.first_layer,
                    });
                    made.push(Held {
                        _tex: m.tex,
                        snap: m.snap,
                    });
                }
                Err(e) => e.count(&mut t),
            }
        }
        if let Some(record) = crate::descriptor::dsv_record(depth) {
            match target_view(b, record.resource, record.words(), true) {
                Ok(m) => {
                    say_depth_target("draw", &m);
                    let stencil = m.aspect.contains(vk::ImageAspectFlags::STENCIL);
                    let flags = m.flags;
                    // Main 12-04: a writable depth target leaves its twins behind.
                    if !(flags & 1 != 0 && (!stencil || flags & 2 != 0))
                        && let Some(tw) = m.tex.twin()
                    {
                        // Wave 17A: the target's mip and layers alone.
                        if self.w17a {
                            tw.mark_stale_mask(target_sub_mask(tw, &m));
                        } else {
                            tw.mark_stale();
                        }
                    }
                    t.depth_format = m.dxgi;
                    t.depth_id = Some(u64::from(m.tex.texture_id().0));
                    t.samples = t.samples.max(m.samples);
                    t.depth = Some(DepthTarget {
                        view: m.view,
                        image: m.image,
                        format: m.format,
                        extent: m.extent,
                        layers: m.layers,
                        mip: m.mip,
                        first_layer: m.first_layer,
                        read_only: flags & 1 != 0 && (!stencil || flags & 2 != 0),
                    });
                    made.push(Held {
                        _tex: m.tex,
                        snap: m.snap,
                    });
                }
                Err(e) => e.count(&mut t),
            }
        }
        t.samples = t.samples.max(1);
        // Main 12-07: the pooled ones written through are noted at each draw
        // (`Side::alias_bound`); a read-only depth target writes nothing.
        self.alias_bound.clear();
        if !t.bad && crate::vk_alias_own::on() {
            let depth_writes = t.depth.as_ref().is_some_and(|d| !d.read_only);
            for (i, held) in made.iter().enumerate() {
                let depth = i >= t.colors.len();
                if (!depth || depth_writes) && held.snap.alias().is_some() {
                    self.alias_bound.push(held.snap.clone());
                }
            }
        }
        // Texback colour targets (`crate::vk_texback`): noted at the next
        // draw.
        self.back_bound.clear();
        if !t.bad {
            for held in made.iter().take(t.colors.len()) {
                if held._tex.texback() {
                    self.back_bound.push(held._tex.clone());
                }
            }
        }
        // Wave C (DLSS RR): the G-buffer pass ends (its targets copied) or
        // begins (armed), before this bind takes effect.
        if self.rr_pending.is_some() || crate::streamline::rr_armed() {
            let colors: Vec<Arc<TexImage>> = made
                .iter()
                .take(t.colors.len())
                .map(|h| h.snap.clone())
                .collect();
            self.rr_targets(handles.len(), &t, &colors);
        }
        for held in made {
            // One hold per image: a texture swapped between two recordings of
            // the same list is held at both images.
            if !self.holds.iter().any(|h| Arc::ptr_eq(&h.snap, &held.snap)) {
                self.holds.push(held);
            }
        }
        if !t.bad
            && let Some(rec) = self.recorder()
        {
            rec.set_targets(&t.colors, t.depth);
        }
        self.targets = t;
        self.targets_gen = self.targets_gen.wrapping_add(1);
    }

    /// `DrawInstanced`, `DrawIndexedInstanced`, `DispatchMesh`: the
    /// pipeline of the bound targets' formats (a ticket of the compile pool,
    /// waited for), each stage's user data and root views, the vertex and
    /// index buffers the draw reads, then the draw.
    pub(crate) fn draw(&mut self, draw: Draw) {
        mirror_cbv::check(self.pipeline as This, &self.roots[0], &self.heaps);
        // DLSS Frame Generation: the HUD-less and UI copies before the
        // title's interface composite (one atomic load when off).
        if crate::streamline::fg::taking() && self.fg_is_composite(&draw) {
            self.fg_on_composite();
        }
        if self.targets.e5.is_empty() || self.targets.bad {
            self.draw_counted(draw);
            return;
        }
        // R9G9B9E5 targets (`e5_targets`): their contents into the
        // stand-ins, the draw, the stand-ins packed back.
        let bound = self.targets.e5.clone();
        let b: &'static Backend = self.b;
        let dev = &b.dev;
        let Some(rec) = self.recorder() else {
            self.draw_counted(draw);
            return;
        };
        rec.external_foreign(|cb| e5_targets::record_before(dev, cb, &bound));
        self.draw_counted(draw);
        if let Some(rec) = self.recorder() {
            rec.external_foreign(|cb| e5_targets::record_after(dev, cb, &bound));
        }
        e5_targets::note_draw(bound[0].s.extent);
    }

    /// [`Side::draw`] but the R9G9B9E5 stand-ins' work.
    fn draw_counted(&mut self, draw: Draw) {
        self.pend.draws += 1;
        let every = self.time_this();
        if every == 0 {
            match self.split_this() {
                Sampling::None => self.draw_timed(draw),
                Sampling::Split(w) => {
                    // H23: the split's sample (its parts' marks, `SplitMarks`).
                    self.split_marks = SplitMarks {
                        on: true,
                        at: [0; 7],
                    };
                    self.draw_timed(draw);
                    let m = std::mem::take(&mut self.split_marks);
                    // Only a draw that reached its end (not skipped) counts.
                    if m.at[6] != 0 {
                        let w = u64::from(w);
                        let s = &mut self.pend.split;
                        for (i, part) in m.at.windows(2).enumerate() {
                            s[SP_PIPE + i] += part[1].saturating_sub(part[0]) * w;
                        }
                        s[SP_DRAW] += m.at[6].saturating_sub(m.at[0]) * w;
                        s[SP_DRAW_N] += 1;
                    }
                }
                Sampling::Cpu => self.on_cpu_sample(|s| s.draw_timed(draw)),
            }
            return;
        }
        let t = std::time::Instant::now();
        self.draw_timed(draw);
        self.pend.ns += t.elapsed().as_nanos() as u64 * u64::from(every);
    }

    /// [`Side::draw`] but its counts.
    fn draw_timed(&mut self, draw: Draw) {
        self.split_marks.mark(0);
        self.res_draws = self.res_draws.wrapping_add(1);
        // Wave 17A: a draw may read or write anything deferred. A held depth
        // clear stays held unless the draw renders into its texture.
        if self.held_clear_outlives_draw() {
            self.flush_deferred_keep_held();
        } else {
            self.flush_deferred();
        }
        let Side {
            b,
            snap,
            phase,
            roots,
            pipeline,
            heaps,
            failed,
            topology,
            index,
            vertex,
            targets,
            last_gfx_pipe,
            roots_gen,
            heaps_gen,
            vb_gen,
            ib_gen,
            last_gfx_bind,
            last_bake,
            last_vb_bound,
            last_ib_bound,
            alias,
            alias_draw_uavs,
            alias_bound,
            back,
            back_bound,
            memo,
            last_used,
            pend,
            opt,
            w28a,
            gfx_pipes,
            targets_gen,
            last_gfx_fast,
            stage_shaders,
            bake_pipe,
            rec_opt,
            split_marks,
            ..
        } = self;
        let b = *b;
        let opt = *opt;
        let w28a = *w28a;
        let rec_opt = *rec_opt;
        let Phase::Open(rec) = phase else {
            skip(Skip::Failed, "draw on a list that is not recording");
            return;
        };
        if failed.is_some() {
            skip(Skip::Failed, "draw after a failure");
            return;
        }
        if targets.bad {
            skip(Skip::UnrenderableTarget, "a draw into a bound target");
            return;
        }
        // r1z3 (runs 1156, 1157: four draws at the scene load have pipelines
        // with no render target and no depth format: they only write UAVs):
        // such a draw runs in a pass with no attachments (the recorder's
        // render area is then the card's largest framebuffer). A draw with
        // none bound whose pipeline wants some is still skipped (r1z2: with
        // its shaders and the pipeline's wants).
        if targets.colors.is_empty() && targets.depth.is_none() {
            let this = *pipeline as This;
            let wanted = crate::pipeline::vk_of(this)
                .and_then(|v| v.state().map(|s| (s.target_count, s.depth_format)));
            if wanted != Some((0, 0)) {
                let shaders = crate::pipeline::shaders_of(this);
                let hashes: Vec<&str> = shaders.iter().map(|s| s.hash.as_str()).collect();
                skip_shaders(
                    Skip::NoTargets,
                    &format!(
                        "a draw with no target; the pipeline's (targets, depth format): {wanted:?}"
                    ),
                    &hashes,
                );
                return;
            }
            count(C::NoAttachmentDraws, 1);
        }
        let this = *pipeline as This;
        let Some(vk) = crate::pipeline::vk_of(this) else {
            skip(Skip::NoPipeline, "draw");
            return;
        };
        // r1z4: a rectangle-list draw, by the draw's topology or by the type
        // the pipeline declares; it needs the rectangle geometry stage.
        let ia_rects = !draw.is_mesh() && *topology == RECTANGLES;
        let rect = ia_rects
            || vk
                .state()
                .is_some_and(|s| crate::vkpipe::is_rect_type(s.topology));
        let stages = vk.stages();
        if stages.is_empty() {
            if rect {
                rect_lost(vk.refused().unwrap_or(""));
            }
            let why = if vk.refused().is_some() {
                Skip::Refused
            } else {
                Skip::WrongKind
            };
            skip(
                why,
                vk.refused().unwrap_or("a draw with a compute pipeline"),
            );
            return;
        }
        let mesh = draw.is_mesh();
        if stages.iter().any(|s| s.stage == Stage::Mesh) != mesh {
            skip(Skip::WrongKind, "mesh and vertex pipelines mixed up");
            return;
        }
        let pipe = if let Some((lp, lg, lr, ref cached)) = *last_gfx_fast
            && lp == *pipeline
            && lg == *targets_gen
            && lr == ia_rects
        {
            pend.split[SP_PIPE_FAST] += 1;
            *cached
        } else {
            let mut fmt_key = [0u32; 8];
            let fmt_n = targets.formats.len().min(8);
            fmt_key[..fmt_n].copy_from_slice(&targets.formats[..fmt_n]);
            // Wave 12B: the pipelines this recording resolved (not only the last).
            let gkey: GfxKey = (
                *pipeline,
                fmt_key,
                fmt_n as u8,
                targets.depth_format,
                targets.samples,
                ia_rects,
            );
            let hit = if opt {
                if targets.formats.len() <= 8 {
                    gfx_pipes.get(gfx_slot(&gkey), &gkey)
                } else {
                    None
                }
            } else if let Some((cp, cf, cn, cd, cs, cr, ref cached)) = *last_gfx_pipe
                && cp == *pipeline
                && cn == fmt_n as u8
                && cf == fmt_key
                && cd == targets.depth_format
                && cs == targets.samples
                && cr == ia_rects
            {
                Some(*cached)
            } else {
                None
            };
            let p = if let Some(p) = hit {
                pend.split[SP_PIPE_CACHE] += 1;
                p
            } else {
                pend.split[SP_PIPE_ASKED] += 1;
                let ticket = match crate::vkpipe::graphics(
                    vk,
                    &targets.formats,
                    targets.depth_format,
                    targets.samples,
                    ia_rects,
                ) {
                    Ok(t) => t,
                    Err(why) => {
                        if rect {
                            rect_lost(&why);
                        }
                        skip(Skip::Refused, &why);
                        return;
                    }
                };
                let p = match wait_ticket_kind(b, ticket, true) {
                    Ok(p) => p,
                    Err(Wait::Failed(why)) => {
                        if rect {
                            rect_lost(&why);
                        }
                        skip(Skip::Refused, &why);
                        return;
                    }
                    Err(Wait::Busy) => {
                        skip(Skip::NotReady, "its pipeline is still being made");
                        return;
                    }
                    Err(Wait::TimedOut(why)) => {
                        if timeout_fails() {
                            tracing::error!(%why, "vk: a recording fails");
                            *failed = Some(why);
                            skip(Skip::Failed, "a pipeline did not come");
                        } else {
                            timed_out(&why);
                        }
                        return;
                    }
                };
                if targets.formats.len() <= 8 {
                    if opt {
                        gfx_pipes.put(gfx_slot(&gkey), gkey, p);
                    } else {
                        *last_gfx_pipe = Some((
                            *pipeline,
                            fmt_key,
                            fmt_n as u8,
                            targets.depth_format,
                            targets.samples,
                            ia_rects,
                            p,
                        ));
                    }
                }
                p
            };
            *last_gfx_fast = Some((*pipeline, *targets_gen, ia_rects, p));
            p
        };
        let primitive = if mesh {
            None
        } else {
            match vk_topology(*topology) {
                Some(t) => Some(t),
                None => {
                    skip(Skip::Topology, &format!("topology {}", *topology));
                    return;
                }
            }
        };
        split_marks.mark(1);
        let shaders = crate::pipeline::shaders_of(this);
        let bind_key = (*pipeline, roots_gen[0], *heaps_gen);
        let same_bind = *last_gfx_bind == Some(bind_key);
        // Wave H8e: `Shader::is_bake` is precomputed at creation time (no
        // string-prefix scan on every draw/pipeline change).
        if !same_bind && (!opt || *bake_pipe != Some(*pipeline)) {
            *last_bake = shaders.iter().any(|s| s.is_bake);
            *bake_pipe = Some(*pipeline);
        }
        let bake = *last_bake;
        // T2.7: a bind of the pipeline and heaps of the last complete one
        // gives again only the stages whose roots were set since (`BindMemo`;
        // per-call tags want every stage bound).
        let memo = &mut memo[0];
        let mut partial = false;
        let mut masks = [None; MEMO_STAGES];
        if !same_bind {
            *last_gfx_bind = None;
            let memo_on = bind_memo_on() && !rec.crumbs_on() && !victory_vk::list::card_time::on();
            // H23: the per-stage keep across pipelines (`BindMemo::stage_keeps`).
            let keep_on = rec_opt && memo_on;
            partial = memo.start(memo_on, *pipeline, *heaps_gen, stages.len());
            if partial {
                masks = memo.stages();
            }
            let args = Args {
                b,
                roots: &roots[0],
                heaps,
                bind: Bind::Graphics,
                missed: Default::default(),
                opt,
                w28a,
            };
            // Wave 12B: each stage's shader, found when the pipeline changes.
            let found = if opt && stages.len() <= MEMO_STAGES {
                match *stage_shaders {
                    Some((sp, ix)) if sp == *pipeline => Some(ix),
                    _ => {
                        let mut ix = [u8::MAX; MEMO_STAGES];
                        for (i, p) in stages.iter().enumerate() {
                            let name = stage_name(p.stage);
                            if let Some(at) = shaders.iter().position(|s| s.stage == name) {
                                ix[i] = at.min(usize::from(u8::MAX - 1)) as u8;
                            }
                        }
                        *stage_shaders = Some((*pipeline, ix));
                        Some(ix)
                    }
                }
            } else {
                None
            };
            for (i, p) in stages.iter().enumerate() {
                let shader = match found {
                    Some(ix) => shaders.get(usize::from(ix[i])),
                    None => {
                        let name = stage_name(p.stage);
                        shaders.iter().find(|s| s.stage == name)
                    }
                };
                let Some(shader) = shader else {
                    skip(Skip::NoPipeline, "a stage without its shader");
                    return;
                };
                if memo.keeps(partial, i) {
                    pend.kept += 1;
                    continue;
                }
                // H23: the recorder holds what this stage's bind would give
                // (another pipeline bound it from the same shader and layout
                // under these heaps, none of its roots set since): its mask,
                // as a bind would have found it.
                if keep_on
                    && let Some(mask) = memo.stage_keeps(p.stage, shader, &p.root, *heaps_gen)
                {
                    pend.split[SP_KEPT_X] += 1;
                    if i < MEMO_STAGES {
                        masks[i] = Some(mask);
                    }
                    continue;
                }
                args.missed.set(false);
                if let Err(why) = args.bind_stage(snap, rec, p.stage, shader, &p.root) {
                    // (Nothing was given to the recorder; forgotten anyway.)
                    memo.stage_forget(p.stage);
                    let hashes: Vec<&str> = shaders.iter().map(|s| s.hash.as_str()).collect();
                    skip_shaders(why, "draw", &hashes);
                    return;
                }
                pend.binds += 1;
                let mask = if args.missed.get() {
                    None
                } else {
                    shader_stage_roots(shader, opt)
                };
                if i < MEMO_STAGES {
                    masks[i] = mask;
                }
                // H23: what the recorder now holds for the stage. Taken at
                // every bind of the recording (with `rec_opt`, fixed for it),
                // not only when `keep_on`: `bind_memo_on` can flip inside a
                // recording, and a keep not replaced at a bind made while it
                // was off would describe arguments the stage no longer holds.
                if rec_opt {
                    memo.stage_done(p.stage, shader, &p.root, *heaps_gen, mask);
                }
            }
        }
        split_marks.mark(2);
        if let Some(primitive) = primitive {
            // The vertex buffers the input layout reads, and the index
            // buffer of an indexed draw (T2.7: the layout's slots found when
            // the pipeline changes).
            let used = match *last_used {
                Some((p, used)) if p == *pipeline => used,
                _ => {
                    let mut used = 0u32;
                    for e in vk.state().map_or(&[][..], |s| &s.inputs[..]) {
                        if e.slot < 32 {
                            used |= 1 << e.slot;
                        }
                    }
                    *last_used = Some((*pipeline, used));
                    used
                }
            };
            if *last_vb_bound != Some((used, *vb_gen)) {
                *last_vb_bound = None;
                for slot in (0..32usize).filter(|s| used & 1 << s != 0) {
                    let v = vertex[slot];
                    let Some(r) = resolve_view(b, snap, v.address, u64::from(v.size)) else {
                        skip(Skip::NoBuffers, "a vertex buffer the draw reads");
                        return;
                    };
                    rec.note_named_as(Range::new(v.address, u64::from(v.size)), "vertex");
                    rec.set_vertex_buffers(
                        slot as u32,
                        &[(r.buffer, r.offset, u64::from(v.size), u64::from(v.stride))],
                    );
                    pend.split[SP_VB_SLOTS] += 1;
                }
                *last_vb_bound = Some((used, *vb_gen));
            }
            if draw.is_indexed() && *last_ib_bound != Some(*ib_gen) {
                *last_ib_bound = None;
                let ty = match index.format {
                    57 => vk::IndexType::UINT16,
                    42 => vk::IndexType::UINT32,
                    _ => {
                        skip(Skip::NoBuffers, "an index format that is not 16 or 32 bits");
                        return;
                    }
                };
                let Some(r) = resolve_view(b, snap, index.address, u64::from(index.size)) else {
                    skip(Skip::NoBuffers, "the index buffer");
                    return;
                };
                rec.note_named_as(Range::new(index.address, u64::from(index.size)), "index");
                rec.set_index_buffer(r.buffer, r.offset, u64::from(index.size), ty);
                *last_ib_bound = Some(*ib_gen);
                pend.split[SP_IB] += 1;
            }
            rec.set_topology(primitive);
        }
        split_marks.mark(3);
        // Wave H8e: check once whether any shader in this graphics pipeline
        // has table UAVs (95%+ of graphics pipelines have none); skips all
        // three table-UAV walks (`pooled_uavs`, `back_uavs`, `claim_table_uavs`)
        // in one branch.
        let any_table_uavs = if !same_bind {
            !opt || shaders
                .iter()
                .any(|s| s.vk_facts().is_none_or(|f| !f.table_uavs.is_empty()))
        } else {
            false
        };
        if !same_bind {
            // Main 12-07: the pooled images its table UAVs name (kept for
            // the draws after it with the same bound state).
            alias_draw_uavs.clear();
            if any_table_uavs {
                if crate::vk_alias_own::on() {
                    if opt {
                        // Wave 12B: in place (its room kept).
                        pooled_uavs_into(&roots[0], shaders, alias_draw_uavs, true);
                    } else {
                        *alias_draw_uavs = pooled_uavs(&roots[0], shaders);
                    }
                }
                // Texback textures its table UAVs write (`crate::vk_texback`;
                // the recording keeps them, so a draw with the same bound state
                // adds nothing).
                back_uavs_opt(&roots[0], shaders, back, opt);
            }
        }
        // Texback textures bound as colour targets: written from this draw.
        if !back_bound.is_empty() {
            for t in back_bound.drain(..) {
                crate::vk_texback::note(back, &t);
            }
        }
        for p in alias_draw_uavs.iter() {
            alias_use(alias, rec, p, crate::vk_alias_own::kind::UAV);
        }
        for p in alias_bound.iter() {
            alias_use(alias, rec, p, crate::vk_alias_own::kind::TARGET);
        }
        if !same_bind {
            keep_call(rec, "draw", shaders, &roots[0], heaps);
            // T2.7: as at a dispatch, after a complete claim only.
            let uavs = if memo.keeps_uavs(partial) {
                memo.uavs()
            } else if !any_table_uavs {
                // Zero table UAVs across every stage: complete with empty mask
                // when `table_uav_claim_on()` is active and every stage is translated.
                if table_uav_claim_on() && shaders.iter().all(|s| s.translated().is_some()) {
                    Some(0)
                } else {
                    None
                }
            } else if claim_table_uavs_opt(rec, &roots[0], shaders, opt) {
                if opt {
                    facts_uav_roots(shaders)
                } else {
                    uav_table_roots(shaders)
                }
            } else {
                None
            };
            memo.done(*pipeline, *heaps_gen, masks, uavs);
            if !readers_of().is_empty() {
                for s in shaders {
                    note_readers(&roots[0], s, "draw");
                }
            }
            // Named pixel programs (VICTORY_VK_CAPTURE_PROGRAMS) get the same
            // SRV/UAV logging and readback as named dispatches.
            if flip::uav_targets_on() && !flip::capture_programs().is_empty() {
                for s in shaders.iter().filter(|s| {
                    s.program_name().is_some_and(|n| {
                        flip::capture_programs()
                            .iter()
                            .any(|w| n.contains(w.as_str()))
                    })
                }) {
                    note_uav_targets(&roots[0], s);
                }
            }
            if victory_vk::list::chain_trace::on() {
                victory_vk::list::chain_trace::note(|| {
                    let h: Vec<String> = shaders
                        .iter()
                        .map(|s| s.hash.to_string()[..8].to_string())
                        .collect();
                    format!("draw {}", h.join("+"))
                });
            }
            if bake {
                crate::vk_tex::note_bake_draw();
            }
            *last_gfx_bind = Some(bind_key);
        }
        split_marks.mark(4);
        rec.set_pipeline(&pipe);
        if rect {
            count(C::RectDraws, 1);
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::info!(
                    pipeline_topology_type = vk.state().map(|s| s.topology),
                    draw_topology = *topology,
                    shaders = ?shaders.iter().map(|s| s.hash.as_str()).collect::<Vec<_>>(),
                    "vk: the first rectangle-list draw (r1z4; it has the rectangle geometry stage)"
                );
            }
        }
        match draw {
            Draw::Plain {
                vertices,
                instances,
                first,
                first_instance,
            } => rec.draw(vertices, instances, first, first_instance),
            Draw::Indexed {
                indices,
                instances,
                first,
                base,
                first_instance,
            } => rec.draw_indexed(indices, instances, first, base, first_instance),
            Draw::Mesh { x, y, z } => rec.dispatch_mesh(x, y, z),
            // Wave 38: an indirect mesh call of an `ST_DS_…` pipeline is
            // clamped (Y = Z = 1); found once per pipeline, asked of mesh
            // calls only. `VICTORY_VK_MESH_YZ_AUDIT`: every indirect mesh
            // call is clamped and audited, tagged with its shaders.
            Draw::Indirect(call) => {
                let yz_fix = call.is_mesh() && crate::pipeline::mesh_yz_fix(this);
                let audit = (call.is_mesh() && !call.forces_clamp() && mesh_audit::on())
                    .then(|| mesh_audit::tag(shaders));
                call.record(rec, yz_fix, audit)
            }
        }
        split_marks.mark(5);
        // (Wave 12B: with `opt`, the diagnostics below are asked once a
        // draw whether they are on at all, not per target or shader.)
        if !opt || crate::vk_tex::alias_watch::on() {
            flip::note_draw(&targets.notes);
        }
        if bake {
            flip::note_bake_targets(&targets.notes);
        }
        // r1p: draws too (run 1133: the faulting d126bcae5d5d8d26 is a pixel
        // shader, and r1o watched dispatches only).
        if (!opt || !watch().is_empty()) && shaders.iter().any(|s| watched_shader(&s.hash)) {
            // r1z2 (run 1153: the composite had good tables and drew black):
            // the draw's targets, dynamic state and pipeline tests, and in a
            // capture frame its colour target 0 right after it.
            let state = format!(
                "\n    colour ids: {:?}\n    state: {}\n    pso: {:?}",
                targets.notes.iter().map(|t| t.id).collect::<Vec<_>>(),
                rec.state_text(),
                vk.state()
                    .map(|s| (&s.depth, s.depth_bounds, &s.blend, &s.raster))
            );
            // r1z3 (runs 1155/1156: the composite's target is black right
            // after its draw; its pixel shader is COLOR x texture, COLOR
            // from the vertex buffer): the input layout, each vertex slot's
            // title bytes, and in a capture frame the card's bytes after
            // the draw.
            let mut state = state;
            let mut vsnaps = Vec::new();
            {
                use std::fmt::Write;
                let inputs = vk.state().map_or(&[][..], |s| &s.inputs[..]);
                let _ = write!(
                    state,
                    "
    inputs: {inputs:?}"
                );
                let want = crate::capture::wanted(crate::frame::current());
                let mut used = 0u32;
                for e in inputs {
                    if e.slot < 32 {
                        used |= 1 << e.slot;
                    }
                }
                for slot in (0..32usize).filter(|s| used & 1 << s != 0) {
                    let v = vertex[slot];
                    let n = u64::from(v.size).min(VSNAP_BYTES);
                    let mut bytes = vec![0u8; n as usize];
                    let title = if b.engine.read_bytes(v.address, &mut bytes) {
                        words_text(&bytes)
                    } else {
                        "(unreadable)".to_string()
                    };
                    let _ = write!(
                        state,
                        "
    vertex slot {slot}: address {:#x} size {} stride {}; title's first {n} bytes {title}",
                        v.address, v.size, v.stride
                    );
                    if want
                        && n > 0
                        && let Some(r) = resolve_view(b, snap, v.address, n)
                        && let Ok(buf) = b.dev.buffer(
                            n,
                            vk::BufferUsageFlags::TRANSFER_DST,
                            vk::MemoryPropertyFlags::HOST_VISIBLE
                                | vk::MemoryPropertyFlags::HOST_COHERENT,
                        )
                    {
                        rec.copy_buffer((buf.buffer, 0), (r.buffer, r.offset), n);
                        vsnaps.push(VSnap {
                            slot: slot as u32,
                            buf,
                            len: n,
                        });
                    }
                }
            }
            let csnap = crate::capture::wanted(crate::frame::current())
                .then(|| snapshot(b, rec))
                .flatten();
            let seq = rec.seq();
            keep_watched(
                "draw", shaders, &roots[0], heaps, &state, csnap, seq, vsnaps,
            );
        }
        // (Both of its logs take capture frames only.)
        if (!opt || crate::capture::wanted(crate::frame::current()))
            && flip::draw_log_wanted(&targets.notes)
        {
            let ids: Vec<u64> = targets.notes.iter().map(|t| t.id).collect();
            say_tables("draw", &ids, shaders, &roots[0], heaps);
        }
        split_marks.mark(6);
    }
}

/// r1o (runs 1120-1130: compute 17af15c4015cb4b6 is on the card at 4 of 7
/// device losses, an atomic fault each time): the calls of the shaders named
/// in `VICTORY_VK_WATCH_SHADERS` (hashes, comma-separated) keep their tables'
/// text; the last [`WATCHED_KEPT`] of each listed shader go into the
/// device-fault report, and the first 8 calls are logged.
fn watch() -> &'static [String] {
    static WATCH: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    WATCH.get_or_init(|| {
        std::env::var("VICTORY_VK_WATCH_SHADERS")
            .map(|v| watch_list(&v))
            .unwrap_or_default()
    })
}

fn watched_shader(hash: &str) -> bool {
    watched_in(watch(), &[hash])
}

/// Calls kept per watched shader (r1t, run 1140: one ring for all let a
/// frequent draw push a rare dispatch out, so each listed hash has its own).
const WATCHED_KEPT: usize = 4;

/// One watched call: its text at Draw, the view tables it binds, and their
/// state after the next Execute's sync (r1q, Neon 12-03: t0 at Draw, t1
/// after the sync, then at the fault).
struct Watched {
    /// The listed hash the call matched (its ring).
    key: String,
    text: String,
    /// (root slot, heap start, first slot).
    tables: Vec<(u8, u64, u32)>,
    t1: Option<String>,
    /// The frame of the call (t1 is said for every call of a capture frame).
    frame: u64,
    /// r1z2: t2 was said (at the first present after the call's list ran).
    t2_said: bool,
    /// The call's number among the watched calls.
    call: u64,
    /// r1z2: colour target 0 right after the draw (capture frames).
    snap: Option<Snap>,
    /// r1z3: the recording the call is in ([`Recorder::seq`]).
    seq: u32,
    /// r1z3: the epoch of the latest submitted execution of that recording.
    ran: Option<victory_vk::submit::GpuEpoch>,
    /// r1z3: the vertex buffers as the card had them after the draw.
    vsnaps: Vec<VSnap>,
}

static WATCHED: std::sync::Mutex<std::collections::VecDeque<Watched>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

/// The state of the first [`TABLE_LOOK`] slots of a view table: per slot,
/// whether the title's heap holds a record (`T`, read through the engine;
/// `?` unreadable) and whether the mirror wrote the slot (`M`), then the
/// first record's first 16 bytes. `t-` / `-M` / `TM` / `--` per slot.
fn table_state(heap_start: u64, base: u32) -> String {
    use std::fmt::Write;
    let mut out = format!("slot {base}:");
    let mut first: Option<[u8; TITLE_RECORD]> = None;
    // r1s: why each `T-` slot (a title record the mirror did not write) is so,
    // with its record's first 12 bytes.
    let mut whys = Vec::new();
    for slot in base..base.saturating_add(TABLE_LOOK) {
        let rec = title_record(heap_start, slot);
        let written = crate::vkdesc::kind_at(slot).is_some();
        let title = match rec {
            Some(r) if r.iter().any(|&b| b != 0) => {
                first.get_or_insert(r);
                if !written {
                    let w = |i: usize| {
                        u32::from_le_bytes(r[i * 4..i * 4 + 4].try_into().unwrap_or([0; 4]))
                    };
                    whys.push(format!(
                        "{slot} {} [{:#010x} {:#010x} {:#010x}]",
                        crate::vkdesc::unwritten_why(slot, &r),
                        w(0),
                        w(1),
                        w(2)
                    ));
                }
                'T'
            }
            Some(_) => '-',
            None => '?',
        };
        let mirror = if written { 'M' } else { '-' };
        let _ = write!(out, " {title}{mirror}");
    }
    if let Some(r) = first {
        let lo = u64::from_le_bytes(r[..8].try_into().unwrap_or([0; 8]));
        let hi = u64::from_le_bytes(r[8..16].try_into().unwrap_or([0; 8]));
        let _ = write!(out, " (first title record {lo:#018x} {hi:#018x})");
    }
    if !whys.is_empty() {
        let _ = write!(out, " unwritten: {}", whys.join("; "));
    }
    out
}

/// The view tables of `roots` (root slot, heap start, first slot).
fn view_tables(roots: &[Root], heaps: &[usize; 2]) -> Vec<(u8, u64, u32)> {
    roots
        .iter()
        .enumerate()
        .filter_map(|(r, root)| match *root {
            Root::Table(handle) => {
                view_table(heaps, handle).map(|(start, base)| (r as u8, start, base))
            }
            _ => None,
        })
        .collect()
}

fn tables_state(tables: &[(u8, u64, u32)]) -> String {
    tables
        .iter()
        .map(|&(r, start, base)| format!("\n      root {r} {}", table_state(start, base)))
        .collect()
}

/// The mirror's view in each written slot of `tables` (the first
/// [`TABLE_LOOK`] of each): the texture, its format and source, and the
/// draws, clears and copies that wrote it (`vkdesc::slot_text`).
fn tables_named(tables: &[(u8, u64, u32)]) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    for &(r, _, base) in tables {
        for slot in base..base.saturating_add(TABLE_LOOK) {
            if crate::vkdesc::kind_at(slot).is_some() {
                let (text, _, _) = crate::vkdesc::slot_text(slot);
                let _ = write!(out, "\n      root {r} {text}{}", title_values(slot));
            }
        }
    }
    out
}

/// Bytes of a buffer slot's title range shown by [`title_values`] (r1z2:
/// 512, the composite's whole constant buffer; was 64).
const VALUES_LOOK: usize = 512;

/// r1y (run 1152: at frame 1024 the composite's input, t1703, held the art
/// and its output was black; the composite reads t1703, a storage buffer and
/// a constant buffer): a buffer slot's title range and its first
/// [`VALUES_LOOK`] bytes as the title has them now, as f32 (empty for a slot
/// that names no title range).
fn title_values(slot: u32) -> String {
    let Some(b) = crate::backend::vk() else {
        return String::new();
    };
    let Some(r) = b.heap.title_of(slot) else {
        return String::new();
    };
    let n = (r.end.saturating_sub(r.start) as usize).min(VALUES_LOOK);
    let mut bytes = vec![0u8; n];
    if !b.engine.read_bytes(r.start, &mut bytes) {
        return format!(" title {:#x}..{:#x} (unreadable)", r.start, r.end);
    }
    let floats: Vec<String> = bytes
        .chunks_exact(4)
        .map(|w| format!("{}", f32::from_le_bytes(w.try_into().unwrap_or([0; 4]))))
        .collect();
    format!(
        " title {:#x}..{:#x} first {n} bytes as f32 [{}]",
        r.start,
        r.end,
        floats.join(" ")
    )
}

/// r1y: after a capture frame's GPU work, the watched calls of capture
/// frames once more (t2): their slots' views and the buffers' title values,
/// to set beside t0 (Draw) and t1 (the sync). r1z3 (run 1155: r1z2 took
/// "t1 said" for "its list ran", freed a snapshot its list had not yet
/// written, and the copy wrote freed memory: a device loss): a call is due
/// once an execution of its own recording was submitted ([`watched_ran`]),
/// and is read after that execution's epoch, each once; with its snapshots.
pub(crate) fn watched_at_present(frame: u64, _after: victory_vk::submit::GpuEpoch) {
    let Some(b) = active() else { return };
    let mut q = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
    let due = |w: &Watched| crate::capture::wanted(w.frame) && w.ran.is_some() && !w.t2_said;
    if !q.iter().any(due) {
        return;
    }
    for w in q.iter_mut().filter(|w| due(w)) {
        let Some(ran) = w.ran else { continue };
        let passed = matches!(b.submit.handle().wait_epoch(ran, 10_000_000_000), Ok(true));
        w.t2_said = true;
        let head = w.text.lines().next().unwrap_or("");
        tracing::info!(
            "vk: a watched call's tables after its list ran (r1y t2, present of frame {frame}):\n{head}{}{}",
            tables_state(&w.tables),
            tables_named(&w.tables)
        );
        if passed {
            for v in &w.vsnaps {
                tracing::info!(
                    "vk: a watched draw's vertex buffer as the card had it after the draw (r1z3; call {}, slot {}): {}",
                    w.call,
                    v.slot,
                    words_text(&v.read())
                );
            }
        }
        if let Some(s) = w.snap.take() {
            let name = format!("frame-{}-after-call-{}", w.frame, w.call);
            if passed {
                say_snap(&s, &name);
            } else {
                tracing::warn!(
                    name,
                    "vk: a snapshot's copy did not pass in 10 s; left unread"
                );
            }
        }
    }
}

/// After an Execute's descriptor sync, the recordings `seqs` were submitted
/// at `epoch` (`execute`): their watched calls are looked at again (t1, once;
/// the first 16 said outside capture frames) and remember the epoch (r1z3:
/// their own list's execution, not the next Execute's).
pub(crate) fn watched_ran(seqs: &[u32], epoch: victory_vk::submit::GpuEpoch) {
    let mut q = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
    if q.is_empty() {
        return;
    }
    static SAID: AtomicU64 = AtomicU64::new(0);
    for w in q.iter_mut().filter(|w| seqs.contains(&w.seq)) {
        w.ran = Some(epoch);
        if w.t1.is_some() {
            continue;
        }
        // r1x (run 1150: the composite's slots were TM on colour and black
        // frames alike): what each written slot names after the sync.
        let state = tables_state(&w.tables) + &tables_named(&w.tables);
        if crate::capture::wanted(w.frame) || SAID.fetch_add(1, Relaxed) < 16 {
            let head = w.text.lines().next().unwrap_or("");
            tracing::info!(
                "vk: a watched call's tables after the Execute's sync (r1q t1):\n{head}{state}"
            );
        }
        w.t1 = Some(state);
    }
}

/// The fault note: each kept watched call with its tables at Draw (t0),
/// after the sync (t1) and now (the fault).
fn watched_note() -> String {
    let q = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
    let mut s = format!(
        "victory-vk: the last {} calls of the watched shaders (VICTORY_VK_WATCH_SHADERS; up to {WATCHED_KEPT} each), oldest first; tables per slot: T title record, M mirror written:\n",
        q.len()
    );
    for w in q.iter() {
        s.push_str(&w.text);
        s.push_str("\n    t1 (after the Execute's sync):");
        s.push_str(w.t1.as_deref().unwrap_or(" (no Execute since)"));
        s.push_str("\n    at the fault:");
        s.push_str(&tables_state(&w.tables));
        s.push('\n');
    }
    s
}

/// Whether any of `hashes` is in `watch` (r1q: a draw is watched if any of
/// its stages is).
fn watched_in(watch: &[String], hashes: &[&str]) -> bool {
    hashes
        .iter()
        .any(|h| watch.iter().any(|w| w.eq_ignore_ascii_case(h)))
}

/// `VICTORY_VK_WATCH_SHADERS`'s list: hashes, comma-separated, any case.
fn watch_list(v: &str) -> Vec<String> {
    v.split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect()
}

/// The listed hash a call's `hashes` match first (its ring's key).
fn watch_key(watch: &[String], hashes: &[&str]) -> Option<String> {
    hashes
        .iter()
        .find_map(|h| watch.iter().find(|w| w.eq_ignore_ascii_case(h)).cloned())
}

/// Keeps `w`, dropping the oldest call of its key when that key already has
/// [`WATCHED_KEPT`]; other keys' calls stay.
fn push_watched(q: &mut std::collections::VecDeque<Watched>, w: Watched) {
    if q.iter().filter(|o| o.key == w.key).count() >= WATCHED_KEPT
        && let Some(i) = q.iter().position(|o| o.key == w.key)
    {
        q.remove(i);
    }
    q.push_back(w);
}

fn keep_watched(
    what: &str,
    shaders: &[Arc<crate::pipeline::Shader>],
    roots: &[Root],
    heaps: &[usize; 2],
    state: &str,
    snap: Option<Snap>,
    seq: u32,
    vsnaps: Vec<VSnap>,
) {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    register_fault_note();
    let n = SEEN.fetch_add(1, Relaxed);
    let hashes: Vec<&str> = shaders.iter().map(|s| s.hash.as_str()).collect();
    let key = watch_key(watch(), &hashes).unwrap_or_default();
    let tables = view_tables(roots, heaps);
    let text = format!(
        "  {what} {hashes:?} (call {n}, frame {}):{state}{}{}\n    t0 (at Draw):{}",
        crate::frame::current(),
        roots_text(roots),
        tables_text(roots, heaps, false, true),
        tables_state(&tables)
    );
    if crate::capture::wanted(crate::frame::current()) {
        tracing::info!("vk: a watched call in a capture frame (r1z2 t0):\n{text}");
    }
    if n < 8 {
        tracing::info!("vk: a watched shader's call (r1o):\n{text}");
    }
    let mut q = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
    push_watched(
        &mut q,
        Watched {
            key,
            text,
            tables,
            t1: None,
            frame: crate::frame::current(),
            t2_said: false,
            call: n,
            snap,
            seq,
            ran: None,
            vsnaps,
        },
    );
}

/// r1z3: a watched draw's vertex buffer slot as the card had it right after
/// the draw (at most [`VSNAP_BYTES`]), copied into a host buffer that is
/// never freed (a list can run again and copy again).
pub(crate) struct VSnap {
    slot: u32,
    buf: victory_vk::device::Buf,
    len: u64,
}

/// Bytes of a vertex buffer a [`VSnap`] keeps.
const VSNAP_BYTES: u64 = 256;

impl VSnap {
    fn read(&self) -> Vec<u8> {
        // SAFETY: host-coherent mapping of `len` bytes; read after the copy
        // passed (a later execution may be writing the same bytes again).
        unsafe { std::slice::from_raw_parts(self.buf.mapped, self.len as usize) }.to_vec()
    }
}

/// Bytes as f32 words and as hex, for the logs.
fn words_text(bytes: &[u8]) -> String {
    let w: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap_or([0; 4])))
        .collect();
    let f: Vec<String> = w
        .iter()
        .map(|&x| format!("{}", f32::from_bits(x)))
        .collect();
    let h: Vec<String> = w.iter().map(|x| format!("{x:08x}")).collect();
    format!("f32 [{}] hex [{}]", f.join(" "), h.join(" "))
}

/// r1z2: a watched draw's colour target 0, copied right after the draw into
/// a host buffer (capture frames only). Read once the call's list has run
/// (t2); one dropped unread (pushed out of its ring first) leaks its buffer
/// rather than free memory a copy may still write.
pub(crate) struct Snap {
    buf: victory_vk::device::Buf,
    len: u64,
    format: vk::Format,
    extent: vk::Extent2D,
}

/// Records the copy of `rec`'s colour target 0 into a new host buffer.
/// r1z3: only with `VICTORY_VK_SNAPSHOT=1`, at most [`SNAPS_MAX`] in a run;
/// the buffers are never freed (each execution of the list copies again).
fn snapshot(b: &Backend, rec: &mut Recorder) -> Option<Snap> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static MADE: AtomicU64 = AtomicU64::new(0);
    if !*ON.get_or_init(|| std::env::var("VICTORY_VK_SNAPSHOT").is_ok_and(|v| v == "1")) {
        return None;
    }
    if MADE.fetch_add(1, Relaxed) >= SNAPS_MAX {
        return None;
    }
    let (format, extent) = rec.color0()?;
    let texel = flip::texel_bytes(format)?;
    let len = u64::from(extent.width) * u64::from(extent.height) * u64::from(texel);
    let buf = b
        .dev
        .buffer(
            len,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .ok()?;
    if !rec.snapshot_color0(buf.buffer, len, texel) {
        b.dev.free(&buf);
        return None;
    }
    Some(Snap {
        buf,
        len,
        format,
        extent,
    })
}

/// Snapshots of colour targets a run makes at most (33 MB each at 4K).
const SNAPS_MAX: u64 = 8;

/// Reads, says and saves a snapshot whose copy has passed (never freed).
fn say_snap(s: &Snap, name: &str) {
    // SAFETY: the caller waited for the copy; the mapping is host-coherent,
    // `len` bytes.
    let bytes = unsafe { std::slice::from_raw_parts(s.buf.mapped, s.len as usize) }.to_vec();
    match flip::to_rgba8(s.format, &bytes) {
        Some(rgba) => {
            flip::say_texels(name, &rgba);
            let (w, h) = (s.extent.width, s.extent.height);
            crate::capture::save_as(name, w, h, w as usize * 4, false, &rgba);
        }
        None => {
            tracing::info!(name, format = ?s.format, "vk: a snapshot's format is not converted")
        }
    }
}

/// The fault note (once): the watched shaders' calls, then the calls the
/// breadcrumbs name, then (vk-w24a) the descriptor graveyard's scan.
pub(crate) fn register_fault_note() {
    static NOTE: std::sync::Once = std::sync::Once::new();
    NOTE.call_once(|| {
        victory_vk::sync::set_fault_note(Box::new(|| {
            let mut s = String::new();
            if !WATCHED.lock().unwrap_or_else(|e| e.into_inner()).is_empty() {
                s.push_str(&watched_note());
            }
            s.push_str(&crumb_calls_note());
            // vk-w24a: the descriptor graveyard's scan (VICTORY_VK_W24A_GRAVE=1).
            if victory_vk::desc::grave::on()
                && let Some(b) = crate::backend::vk_if_made()
            {
                s.push_str(&victory_vk::desc::grave::scan(&b.heap, &b.views));
            }
            s
        }));
    });
}

/// r1t (runs 1139-1141: each loss came in a shader the watch list did not
/// name yet): with breadcrumbs on, every draw and dispatch keeps its roots
/// here under a context id the breadcrumbs carry, and the fault report
/// shows the tables of the calls the breadcrumbs name, whatever their shader.
struct CallCtx {
    what: &'static str,
    hashes: Vec<String>,
    roots: Vec<Root>,
    heaps: [usize; 2],
    frame: u64,
}

/// Calls kept (the breadcrumbs keep as many tags).
const CALLS_KEPT: usize = 1 << 16;

static CALLS: std::sync::Mutex<std::collections::VecDeque<(u64, CallCtx)>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

/// Bytes of a root view's memory the fault note reads to look for the fault
/// addresses (main 12-03: a pointer embedded in data).
const VIEW_LOOK: usize = 4096;

/// How near a value must be to a fault range to be named (either side).
const NEAR: u64 = 16 << 20;

/// Keeps the call's roots for a fault report and gives the recorder its id
/// (breadcrumbs on only).
fn keep_call(
    rec: &mut Recorder,
    what: &'static str,
    shaders: &[Arc<crate::pipeline::Shader>],
    roots: &[Root],
    heaps: &[usize; 2],
) {
    if !rec.crumbs_on() {
        return;
    }
    static NEXT: AtomicU64 = AtomicU64::new(1);
    register_fault_note();
    let id = NEXT.fetch_add(1, Relaxed);
    let ctx = CallCtx {
        what,
        hashes: shaders.iter().map(|s| s.hash.clone()).collect(),
        roots: roots.to_vec(),
        heaps: *heaps,
        frame: crate::frame::current(),
    };
    {
        let mut q = CALLS.lock().unwrap_or_else(|e| e.into_inner());
        if q.len() == CALLS_KEPT {
            q.pop_front();
        }
        q.push_back((id, ctx));
    }
    rec.set_call_ctx(id);
}

/// The values among `bytes` (8-byte aligned words, little-endian) within
/// [`NEAR`] of any of `ranges`: (byte offset, value).
fn near_fault(bytes: &[u8], ranges: &[(i32, u64, u64)]) -> Vec<(usize, u64)> {
    bytes
        .chunks_exact(8)
        .enumerate()
        .filter_map(|(i, w)| {
            let v = u64::from_le_bytes(w.try_into().ok()?);
            ranges
                .iter()
                .any(|&(_, lo, hi)| {
                    v != 0 && v >= lo.saturating_sub(NEAR) && v < hi.saturating_add(NEAR)
                })
                .then_some((i * 8, v))
        })
        .collect()
}

/// A root view's first bytes (title memory) and any word near a fault range.
fn view_bytes_text(address: u64, ranges: &[(i32, u64, u64)]) -> String {
    let Some(b) = crate::backend::vk() else {
        return String::new();
    };
    let mut bytes = vec![0u8; VIEW_LOOK];
    if !b.engine.read_bytes(address, &mut bytes) {
        return format!("\n      (its {VIEW_LOOK} bytes at title {address:#x} are unreadable)");
    }
    let head: Vec<String> = bytes
        .chunks_exact(8)
        .take(8)
        .map(|w| {
            format!(
                "{:#018x}",
                u64::from_le_bytes(w.try_into().unwrap_or([0; 8]))
            )
        })
        .collect();
    let near = near_fault(&bytes, ranges);
    let near_text = if near.is_empty() {
        format!("none in its first {VIEW_LOOK} bytes")
    } else {
        near.iter()
            .take(16)
            .map(|(o, v)| format!("+{o:#x}: {v:#x}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!(
        "\n      first 64 bytes: {}\n      words near a fault address: {near_text}",
        head.join(" ")
    )
}

/// The fault note's calls the breadcrumbs name: each one's roots (with its
/// root views' first bytes), its tables with raw slot bytes, and the title
/// records against the mirror now.
fn crumb_calls_note() -> String {
    use std::fmt::Write;
    let Some(found) = victory_vk::sync::fault_found() else {
        return String::new();
    };
    let mut out = String::from(
        "victory-vk: the calls the breadcrumbs name (r1t; roots, tables with raw slot bytes, title records now):\n",
    );
    let mut said = std::collections::HashSet::new();
    for &(queue, stage, marker) in &found.markers {
        let (list, seg, call) = victory_vk::sync::crumb_parts(marker);
        let Some(ctx) = victory_vk::sync::crumb_call(marker) else {
            let _ = writeln!(
                out,
                "  {queue} {stage:?} list {list} segment {seg} call {call}: no call context"
            );
            continue;
        };
        if !said.insert(ctx) {
            let _ = writeln!(
                out,
                "  {queue} {stage:?} list {list} segment {seg} call {call}: as above"
            );
            continue;
        }
        let kept = {
            let q = CALLS.lock().unwrap_or_else(|e| e.into_inner());
            q.iter()
                .rev()
                .find(|e| e.0 == ctx)
                .map(|(_, c)| (c.what, c.hashes.clone(), c.roots.clone(), c.heaps, c.frame))
        };
        let Some((what, hashes, roots, heaps, frame)) = kept else {
            let _ = writeln!(
                out,
                "  {queue} {stage:?} list {list} segment {seg} call {call}: its context is gone"
            );
            continue;
        };
        let _ = write!(
            out,
            "  {queue} {stage:?} list {list} segment {seg} call {call}: {what} {hashes:?} (frame {frame}):{}",
            roots_text(&roots)
        );
        for (r, root) in roots.iter().enumerate() {
            if let Root::View(address) = *root
                && address != 0
            {
                let _ = write!(
                    out,
                    "\n    root {r} view's memory:{}",
                    view_bytes_text(address, &found.ranges)
                );
            }
        }
        out.push_str(&tables_text(&roots, &heaps, false, true));
        let _ = writeln!(
            out,
            "\n    title records now:{}",
            tables_state(&view_tables(&roots, &heaps))
        );
    }
    out
}

/// r1p: the root array's views and constants in words: a root view's title
/// address, its home's class and the card address it resolves to.
fn roots_text(roots: &[Root]) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    let b = crate::backend::vk();
    for (r, root) in roots.iter().enumerate() {
        match *root {
            Root::View(address) => {
                let (class, card) = match b {
                    Some(b) => {
                        let mut snap = b.addr();
                        let card = b.resolve(&mut snap, address, None).map_or_else(
                            |m| format!("miss {m:?}"),
                            |r| format!("card {:#x} room {:#x}", r.address, r.room),
                        );
                        (format!("{:?}", b.engine.home_class(address)), card)
                    }
                    None => (String::new(), String::new()),
                };
                let _ = write!(
                    out,
                    "\n    root {r} view at title {address:#x} ({class}) -> {card}"
                );
            }
            Root::Table(_) => {}
            ref other => {
                let _ = write!(out, "\n    root {r} {other:?}");
            }
        }
    }
    out
}

/// The text of `roots`' descriptor tables (the first 6, 8 slots each), then
/// the other live textures at the same source addresses; `small` notes the
/// small textures for the capture's read-back; `raw` adds each slot's 16
/// descriptor bytes as the card reads them (r1p: run 1133's read at
/// 0x6d675000 lay 1.2 GiB from any object, a garbage descriptor's look).
fn tables_text(roots: &[Root], heaps: &[usize; 2], small: bool, raw: bool) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    let mut sources = Vec::new();
    for (r, root) in roots.iter().enumerate() {
        let Root::Table(handle) = *root else {
            continue;
        };
        let Some(base) = heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .filter(|h| !h.samplers())
            .find_map(|h| h.index(handle))
        else {
            continue;
        };
        let _ = write!(out, "\n    root {r} table at slot {base}:");
        for slot in base..base.saturating_add(8) {
            let (text, at, t) = crate::vkdesc::slot_text(slot);
            let _ = write!(out, "\n      {text}");
            if raw && let Some(bytes) = crate::backend::vk().and_then(|b| b.heap.slot_bytes(slot)) {
                let lo = u64::from_le_bytes(bytes[..8].try_into().unwrap_or([0; 8]));
                let hi = u64::from_le_bytes(bytes[8..].try_into().unwrap_or([0; 8]));
                let _ = write!(out, " [bytes {lo:#018x} {hi:#018x}]");
                // r1v: binding 1, when it holds more than the texel null.
                if let Some(b) = crate::backend::vk()
                    && let Some(tb) = b.heap.texel_slot_bytes(slot)
                    && tb != [0; 16]
                {
                    let lo = u64::from_le_bytes(tb[..8].try_into().unwrap_or([0; 8]));
                    let hi = u64::from_le_bytes(tb[8..].try_into().unwrap_or([0; 8]));
                    let _ = write!(out, " [texel {lo:#018x} {hi:#018x}]");
                }
            }
            if small && let Some(t) = t {
                flip::note_small(&t);
            }
            if at != 0 && !sources.contains(&at) {
                sources.push(at);
            }
        }
        if out.matches("root ").count() >= 6 {
            break;
        }
    }
    for at in sources {
        let same = crate::vk_tex::global().at_source(at);
        if same.len() > 1 {
            let _ = write!(out, "\n    {} textures at {at:#x}:", same.len());
            for t in same {
                let _ = write!(out, "\n      {}", crate::vkdesc::texture_text(&t));
            }
        }
    }
    out
}

/// The r1l picture log (vk-mem 12-03, the green movie): on a capture frame,
/// a draw into the presented texture or a dispatch says its shaders and, per
/// descriptor table of its root array (the first 6), the first 8 view-heap
/// slots: the texture each names (format, size, source and its class, the
/// draws, clears and copies into it), then the other live textures at the
/// same source address (one allocation seen in several formats is several
/// images under vk).
fn say_tables(
    what: &str,
    targets: &[u64],
    shaders: &[Arc<crate::pipeline::Shader>],
    roots: &[Root],
    heaps: &[usize; 2],
) {
    // r1p: the root views and each slot's raw descriptor bytes too.
    let out = roots_text(roots) + &tables_text(roots, heaps, true, true);
    let hashes: Vec<&str> = shaders.iter().map(|s| s.hash.as_str()).collect();
    tracing::info!(
        frame = crate::frame::current(),
        targets = ?targets,
        shaders = ?hashes,
        "vk: {what} tables (r1l):{out}"
    );
}

/// A draw the title records.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Draw {
    Plain {
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    },
    Indexed {
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    },
    /// `DispatchMesh(x, y, z)` (direct mesh-task draw).
    Mesh { x: u32, y: u32, z: u32 },
    /// `ExecuteIndirect` of a draw, indexed draw or mesh signature (P7).
    Indirect(values::Call),
}

/// The most colour targets a set has.
const MAX_COLORS: usize = 8;

/// H23: viewports or scissors converted on the stack (D3D12's most, 16).
const STATE_ON_STACK: usize = 16;

/// H23: whether two vertex views are the same view.
fn same_vertex(a: &VertexView, b: &VertexView) -> bool {
    (a.address, a.size, a.stride) == (b.address, b.size, b.stride)
}

/// The stage's name as `pipeline::Shader` keeps it.
fn stage_name(stage: Stage) -> &'static str {
    match stage {
        Stage::Vertex => "vertex",
        Stage::Pixel => "pixel",
        Stage::Geometry => "geometry",
        Stage::Mesh => "mesh",
        Stage::Compute => "compute",
        Stage::Amplification => "amplification",
    }
}

/// `[address, address + len)` on the card (`Backend::resolve` on the
/// recording's snapshot), or a counted miss; `None` for an empty range.
fn resolve_view(
    b: &Backend,
    snap: &mut Arc<AddrTable>,
    address: u64,
    len: u64,
) -> Option<victory_vk::addr::Resolved> {
    if address == 0 || len == 0 {
        return None;
    }
    match b.resolve(snap, address, Some(len)) {
        Ok(r) => Some(r),
        Err(_) => {
            count(C::ViewMisses, 1);
            None
        }
    }
}

// ---- fixed state and views (pure) ---------------------------------------

/// A D3D12 viewport as Vulkan has it: a **negative height** (`y` = top +
/// height), so the translated shaders' y-down convention holds (core since
/// Vulkan 1.1). The depth range as given.
pub(crate) fn viewport(v: &D3D12_VIEWPORT) -> vk::Viewport {
    vk::Viewport {
        x: v.TopLeftX,
        y: v.TopLeftY + v.Height,
        width: v.Width,
        height: -v.Height,
        min_depth: v.MinDepth,
        max_depth: v.MaxDepth,
    }
}

/// A D3D12 scissor rectangle as Vulkan has it (an empty or inverted one is
/// empty).
pub(crate) fn scissor(r: &RECT) -> vk::Rect2D {
    vk::Rect2D {
        offset: vk::Offset2D {
            x: r.left,
            y: r.top,
        },
        extent: vk::Extent2D {
            width: (i64::from(r.right) - i64::from(r.left)).max(0) as u32,
            height: (i64::from(r.bottom) - i64::from(r.top)).max(0) as u32,
        },
    }
}

/// The primitive topology of a title topology, `None` for one vk has no
/// pipeline for yet: quads, fans, line loops, quad strips (the console's own),
/// patches, and a topology the title did not set. The console's rectangle
/// list is drawn as triangles by the pipeline's rectangle geometry stage
/// (P4).
pub(crate) fn vk_topology(topology: u32) -> Option<vk::PrimitiveTopology> {
    use vk::PrimitiveTopology as T;
    Some(match topology {
        1 => T::POINT_LIST,
        2 => T::LINE_LIST,
        3 => T::LINE_STRIP,
        4 => T::TRIANGLE_LIST,
        5 => T::TRIANGLE_STRIP,
        10 => T::LINE_LIST_WITH_ADJACENCY,
        11 => T::LINE_STRIP_WITH_ADJACENCY,
        12 => T::TRIANGLE_LIST_WITH_ADJACENCY,
        13 => T::TRIANGLE_STRIP_WITH_ADJACENCY,
        RECTANGLES => T::TRIANGLE_LIST,
        _ => return None,
    })
}

/// The part of a texture a target view covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Slice {
    pub mip: u32,
    pub first: u32,
    /// `u32::MAX`: all the layers from `first`.
    pub layers: u32,
    /// The view is of an array (or of the slices of a 3-D texture).
    pub array: bool,
}

/// The slice a render target view description names (D3D12_RENDER_TARGET_VIEW_DESC:
/// format, dimension, then the dimension's fields).
pub(crate) fn rtv_slice(w: &[u32; 6]) -> Slice {
    let one = Slice {
        mip: 0,
        first: 0,
        layers: 1,
        array: false,
    };
    match w[1] {
        // 1-D and 2-D: a mip.
        2 | 4 => Slice { mip: w[2], ..one },
        // Arrays: mip, first, size.
        3 | 5 => Slice {
            mip: w[2],
            first: w[3],
            layers: w[4],
            array: true,
        },
        // Multisampled array: first, size.
        7 => Slice {
            first: w[2],
            layers: w[3],
            array: true,
            ..one
        },
        // 3-D: mip, first slice, slice count.
        8 => Slice {
            mip: w[2],
            first: w[3],
            layers: w[4],
            array: true,
        },
        _ => one,
    }
}

/// The slice a depth view description names (D3D12_DEPTH_STENCIL_VIEW_DESC:
/// format, dimension, flags, then the dimension's fields).
pub(crate) fn dsv_slice(w: &[u32; 6]) -> Slice {
    let one = Slice {
        mip: 0,
        first: 0,
        layers: 1,
        array: false,
    };
    match w[1] {
        1 | 3 => Slice { mip: w[3], ..one },
        2 | 4 => Slice {
            mip: w[3],
            first: w[4],
            layers: w[5],
            array: true,
        },
        6 => Slice {
            first: w[3],
            layers: w[4],
            array: true,
            ..one
        },
        _ => one,
    }
}

/// What can go wrong making a target's view.
enum TargetErr {
    /// Not a texture of ours (or no resource): a null target.
    Gone,
    /// No texture or no view could be made.
    Texture,
    /// The format has no Vulkan mapping.
    Format,
    /// The card cannot render to the format.
    Unrenderable,
}

impl TargetErr {
    fn count(&self, t: &mut Targets) {
        match self {
            TargetErr::Gone => count(C::NullTargets, 1),
            TargetErr::Texture => count(C::TargetFailures, 1),
            TargetErr::Format => count(C::UnmappedFormats, 1),
            TargetErr::Unrenderable => t.bad = true,
        }
    }
}

/// Wave 17A: the subresources ([`crate::vk_tex::twin::sub_mask`]) a depth
/// target or clear view `m` names, in the shape of `tw`'s images; all of
/// them when the depth image is not of that shape (a 3-D one, or one that
/// holds other levels than the twins).
fn target_sub_mask(tw: &crate::vk_tex::twin::Twin, m: &TargetView) -> u64 {
    let (tm, tl) = tw.shape();
    let d = &m.snap.desc;
    if d.image_type == vk::ImageType::TYPE_3D || d.mips.max(1) != tm || d.layers.max(1) != tl {
        return crate::vk_tex::twin::ALL_SUBS;
    }
    crate::vk_tex::twin::sub_mask(tm, tl, m.mip, 1, m.first_layer, m.layers)
}

/// A target's texture and view.
struct TargetView {
    tex: Arc<VkTexture>,
    /// The title memory of the texture (the flip diagnostics, run 1116).
    address: u64,
    /// The image `view` and `image` are of (held by the list: see [`Held`]).
    snap: Arc<TexImage>,
    view: vk::ImageView,
    image: vk::Image,
    format: vk::Format,
    /// The format as the pipeline key takes it (a DXGI format).
    dxgi: u32,
    extent: vk::Extent2D,
    layers: u32,
    mip: u32,
    first_layer: u32,
    samples: u32,
    aspect: vk::ImageAspectFlags,
    /// A depth view's flags (read-only depth, read-only stencil).
    flags: u32,
    /// An R9G9B9E5 target drawn through a stand-in ([`e5_targets`]): `view`,
    /// `image` and `format` are the stand-in's.
    e5: Option<e5_targets::E5Bound>,
}

/// Whether the card renders to `format` (colour, or depth/stencil) with
/// optimal tiling; asked once per format.
fn renderable(b: &Backend, format: vk::Format, depth: bool) -> bool {
    static KNOWN: std::sync::Mutex<Vec<(i32, bool, bool)>> = std::sync::Mutex::new(Vec::new());
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, _, ok)) = known
        .iter()
        .find(|&&(f, d, _)| f == format.as_raw() && d == depth)
    {
        return ok;
    }
    // SAFETY: a plain query of the physical device the backend made.
    let props = unsafe {
        b.dev
            .instance
            .get_physical_device_format_properties(b.dev.pdev, format)
    };
    let want = if depth {
        vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT
    } else {
        vk::FormatFeatureFlags::COLOR_ATTACHMENT
    };
    let ok = props.optimal_tiling_features.contains(want);
    known.push((format.as_raw(), depth, ok));
    ok
}

/// The texture of `resource` (made at its first use, P2b) and a view of the
/// slice `words` describe (none: the whole texture in its own format).
/// The view's format is the title's, through `pc_format` and
/// `vkdesc::view_dxgi`: the one the image was made with
/// (`vk_tex::texture_desc`, the RGBA8 stand-in of a 16-bit colour target).
/// r1w (runs 1148/1149: a depth clear's breadcrumb named an image the depth
/// log never had): each depth target's image the first time it is cleared
/// or drawn to (the first 512 images), so a breadcrumb's image is found by
/// its handle: the texture, the image's format and usage, the view's.
fn say_depth_target(what: &str, m: &TargetView) {
    static SEEN: std::sync::Mutex<Option<std::collections::HashSet<u64>>> =
        std::sync::Mutex::new(None);
    let raw = vk::Handle::as_raw(m.image);
    {
        let mut s = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let s = s.get_or_insert_with(Default::default);
        if s.len() >= 512 || !s.insert(raw) {
            return;
        }
    }
    let t = m.tex.texture();
    tracing::info!(
        what,
        texture = m.tex.texture_id().0,
        image = format_args!("{raw:#x}"),
        image_format = ?t.format,
        image_dxgi = t.desc.dxgi,
        usage = ?t.desc.usage,
        view_format = ?m.format,
        view_dxgi = m.dxgi,
        extent = format_args!("{}x{}", t.desc.extent.width, t.desc.extent.height),
        "vk: a depth target's image (r1w)"
    );
}

fn target_view(
    b: &'static Backend,
    resource: This,
    words: Option<[u32; 6]>,
    depth: bool,
) -> Result<TargetView, TargetErr> {
    target_view_as(b, resource, words, depth, false)
}

/// [`target_view`]; with `stand_in`, an R9G9B9E5 colour target is given its
/// RGBA16F stand-in ([`e5_targets`]) instead of [`TargetErr::Unrenderable`]
/// (the draws' targets; a clear keeps the error).
fn target_view_as(
    b: &'static Backend,
    resource: This,
    words: Option<[u32; 6]>,
    depth: bool,
    stand_in: bool,
) -> Result<TargetView, TargetErr> {
    let (data, rdesc) = crate::resource::texture_memory(resource).ok_or(TargetErr::Gone)?;
    crate::vk_tex::register();
    let plain = rdesc.plain();
    let tex = crate::vk_tex::global()
        .get_or_create(
            TexKey::Resource(resource as usize),
            &plain,
            data as usize as u64,
        )
        .map_err(|e| {
            tracing::warn!(error = ?e, "vk: no texture for a render target");
            TargetErr::Texture
        })?;
    // The image's own format as `vk_tex` made it (r1w: a typeless depth
    // buffer is a depth image).
    let own =
        crate::vk_tex::image_dxgi(plain.flags, victory_decode::format::pc_format(plain.format));
    let w = words.unwrap_or([own, if depth { 3 } else { 4 }, 0, 0, 0, 0]);
    // Main 12-13: a view of a 16-bit colour target names the RGBA8 stand-in
    // its image was made in (`vk_tex::image_dxgi`), as shader views do.
    let dxgi = crate::vkdesc::view_dxgi(own, w[0]);
    let info = victory_vk::fmt::from_dxgi(dxgi).ok_or(TargetErr::Format)?;
    let unrenderable = !renderable(b, info.vk, depth);
    let e5 = unrenderable && stand_in && !depth && dxgi == e5_targets::R9G9B9E5 && e5_targets::on();
    if unrenderable && !e5 {
        static LOGGED: std::sync::Mutex<Vec<(u32, bool)>> = std::sync::Mutex::new(Vec::new());
        let mut seen = LOGGED.lock().unwrap_or_else(|e| e.into_inner());
        if !seen.contains(&(dxgi, depth)) {
            seen.push((dxgi, depth));
            tracing::warn!(
                id = tex.id(),
                dxgi,
                raw_format = plain.format,
                view_format = w[0],
                vk_format = ?info.vk,
                flags = format_args!("{:#x}", plain.flags),
                width = plain.width,
                height = plain.height,
                depth,
                "vk: unrenderable target format skipped"
            );
        }
        return Err(TargetErr::Unrenderable);
    }
    let slice = if depth { dsv_slice(&w) } else { rtv_slice(&w) };
    let t = tex.texture();
    let d = &t.desc;
    let total = if d.image_type == vk::ImageType::TYPE_3D {
        d.extent.depth
    } else {
        d.layers
    };
    let mip = slice.mip.min(d.mips.saturating_sub(1));
    let first = slice.first.min(total.saturating_sub(1));
    let room = total - first;
    let layers = if slice.layers == 0 || slice.layers > room {
        room
    } else {
        slice.layers
    };
    if e5 {
        let extent = vk::Extent2D {
            width: (d.extent.width >> mip).max(1),
            height: (d.extent.height >> mip).max(1),
        };
        let refuse = |why: &str| {
            e5_targets::E5_COUNTS[e5_targets::E_REFUSED]
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                tracing::warn!(
                    id = tex.id(),
                    why,
                    "vk: an R9G9B9E5 target without a stand-in: skipped"
                );
            }
            TargetErr::Unrenderable
        };
        if layers != 1
            || d.samples != vk::SampleCountFlags::TYPE_1
            || d.image_type != vk::ImageType::TYPE_2D
        {
            return Err(refuse("not one layer of a single-sampled 2D image"));
        }
        let s = e5_targets::stand_in(b, &t, extent).map_err(refuse)?;
        return Ok(TargetView {
            address: data as usize as u64,
            view: s.attach,
            image: s.rgba,
            format: e5_targets::STAND_IN,
            dxgi: e5_targets::STAND_IN_DXGI,
            extent,
            layers: 1,
            mip: 0,
            first_layer: 0,
            samples: 1,
            aspect: vk::ImageAspectFlags::COLOR,
            flags: w[2],
            e5: Some(e5_targets::E5Bound {
                s,
                image: t.image,
                mip,
                layer: first,
            }),
            tex,
            snap: t,
        });
    }
    let key = ViewDesc {
        image: t.image,
        view_type: if slice.array {
            vk::ImageViewType::TYPE_2D_ARRAY
        } else {
            vk::ImageViewType::TYPE_2D
        },
        format: info.vk,
        components: [vk::ComponentSwizzle::IDENTITY; 4],
        base_mip: mip,
        mips: 1,
        base_layer: first,
        layers,
        aspect: info.aspect,
        storage: false,
        twin: false,
        ring: None,
    };
    let (view, _) = b
        .views
        .get(&b.dev, &key, crate::frame::current() as u32)
        .map_err(|e| {
            tracing::warn!(error = %e, "vk: no view for a render target");
            TargetErr::Texture
        })?;
    Ok(TargetView {
        address: data as usize as u64,
        view,
        image: t.image,
        format: info.vk,
        dxgi,
        extent: vk::Extent2D {
            width: (d.extent.width >> mip).max(1),
            height: (d.extent.height >> mip).max(1),
        },
        layers,
        mip,
        first_layer: first,
        samples: d.samples.as_raw(),
        aspect: info.aspect,
        flags: w[2],
        e5: None,
        tex,
        snap: t,
    })
}

/// What a stage's arguments are read from.
struct Args<'a> {
    b: &'static Backend,
    /// The title's root array of the stage's bind point.
    roots: &'a [Root],
    heaps: &'a [usize; 2],
    bind: Bind,
    /// T2.7: set when a stage's binding found something it could not
    /// resolve (a table outside the heaps, a buffer view or a root view
    /// with no address): what it gave may differ at the next bind with the
    /// same roots, so that stage is not kept ([`BindMemo`]).
    missed: std::cell::Cell<bool>,
    /// Wave 12B: the recording's [`record_opt_on`] (the shader's
    /// [`StageFacts`] are read, not its translation walked).
    opt: bool,
    /// Wave 28A: the recording's [`w28a_rec_opt`] (root views from
    /// [`StageFacts::views`]).
    w28a: bool,
}

impl Args<'_> {
    /// The start of the bound heap that holds `handle`.
    fn heap_start(&self, handle: u64) -> Option<u64> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
            .map(|h| h.start)
    }

    /// The title address of the buffer view the descriptor at `entry`
    /// holds (`victory_decode::view`, as P3 wrote it into the vk heap).
    fn buffer_address(entry: u64) -> Option<u64> {
        let view = crate::descriptor::view(entry)?;
        let buffer_base =
            |r: usize| crate::resource::buffer_bytes(r as This).map(|(base, _)| base as u64);
        match crate::vkdesc::plan(&view, buffer_base) {
            crate::vkdesc::Plan::Buffer { address, .. } => Some(address),
            _ => None,
        }
    }

    /// r1q, observe-only since Neon's review (12-03: a slot the title wrote
    /// after the last Execute reads "never written" at Draw though H08 will
    /// sync it at the next Execute; the card reads descriptors when it runs,
    /// not at record): each descriptor table the stage reads (its
    /// `RootType::Table` user data) whose first [`TABLE_LOOK`] slots the
    /// mirror never wrote is counted, and the first 32 are said with how many
    /// of those slots hold a record in the title's own heap now (read through
    /// the memory engine, never a fault). Nothing is mirrored or skipped here.
    fn note_unwritten_tables(&self, host: &HostShader) {
        // Wave 39: diagnostic-only (allocated a Vec + `kind_at` per stage per
        // draw, 73M+ hits). Off by default; set `VICTORY_VK_LATE_TABLES=1` to enable.
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var("VICTORY_VK_LATE_TABLES").as_deref() == Ok("1")) {
            return;
        }
        let mut seen: Vec<u8> = Vec::new();
        for u in host.user_data.iter().filter(|u| u.root == RootType::Table) {
            if seen.contains(&u.slot) {
                continue;
            }
            seen.push(u.slot);
            let Some(&Root::Table(handle)) = self.roots.get(usize::from(u.slot)) else {
                continue;
            };
            let Some((heap_start, base)) = view_table(self.heaps, handle) else {
                continue;
            };
            let unwritten = |s: u32| crate::vkdesc::kind_at(s).is_none();
            if !(base..base.saturating_add(TABLE_LOOK)).all(unwritten) {
                continue;
            }
            count(C::LateTables, 1);
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Relaxed) < 32 {
                let records = (base..base.saturating_add(TABLE_LOOK))
                    .filter(|&s| {
                        title_record(heap_start, s).is_some_and(|r| r.iter().any(|&b| b != 0))
                    })
                    .count();
                tracing::warn!(
                    root = u.slot,
                    slot = base,
                    title_records = records,
                    frame = crate::frame::current(),
                    "vk: at Draw, a bound descriptor table the mirror has not written (r1q; the first 32; the sync at Execute may still)"
                );
            }
        }
    }

    /// Gives the recorder everything a stage reads from the title's
    /// arguments: its user-data words, then its root views. `Err` skips the
    /// draw or dispatch; nothing was given to the recorder then.
    fn bind_stage(
        &self,
        snap: &mut Arc<AddrTable>,
        rec: &mut Recorder,
        stage: Stage,
        shader: &Shader,
        layout: &RootLayout,
    ) -> Result<(), Skip> {
        let Some(t) = shader.translated() else {
            return Err(Skip::Refused);
        };
        let host = &t.host;
        let facts = if self.opt { shader.vk_facts() } else { None };
        // vk-lead 12-03: title memory by address (`vk_mempath`).
        let memory = if facts.map_or_else(|| uses_memory(host), |f| f.uses_memory) {
            if !crate::vk_mempath::on() {
                return Err(Skip::MemoryPath);
            }
            crate::vk_mempath::name_for_directory(
                snap,
                &crate::vk_mempath::named_addresses(self.roots),
            );
            Some(crate::vk_mempath::ready(self.b, snap).ok_or(Skip::MemoryPath)?)
            // (`ready` may bind arenas into `snap`: mp3b.)
        } else {
            None
        };
        // Wave 28A: the plan of a stage with only title root views (and the
        // strides table) passes `host_views` whatever the switches.
        let plan = if self.w28a { facts } else { None };
        if !plan.is_some_and(|f| f.plain_views) {
            host_views(host, memory.is_some())?;
        }
        self.note_unwritten_tables(host);
        if rec.crumbs_on() || victory_vk::list::card_time::on() {
            // Run 1117: a fault report names the call's shader (for a draw,
            // its last bound stage's). Card time (12-04) charges by it too.
            let tag = u64::from_str_radix(&shader.hash, 16).unwrap_or(0);
            rec.tag_calls(tag);
            if victory_vk::list::card_time::on() {
                victory_vk::list::card_time::name_with(tag, || shader.program_name());
            }
        }
        let words = user_words(
            &host.user_data,
            layout.user_data_words as usize,
            self.roots,
            |h| self.heap_start(h),
            Self::buffer_address,
            memory.map(|m| m.base),
        )?;
        // Each `count` is an atomic add on counters every recording thread
        // shares: the usual all-zero stage touches none of them.
        for (which, n) in [
            (C::UnsetArgs, words.unset),
            (C::OutsideHeaps, words.outside),
            (C::NoAddress, words.no_address),
            (C::UnknownHost, words.unknown),
        ] {
            if n != 0 {
                count(which, u64::from(n));
            }
        }
        // (Unset arguments follow from the roots: not a miss.)
        if words.outside != 0 || words.no_address != 0 || words.unknown != 0 {
            self.missed.set(true);
        }
        rec.set_user_data(self.bind, stage, 0, &words.words);
        if let Some(f) = plan {
            // Wave 28A: the shader's root views as found once: a title root
            // view goes straight to `bind_view` with its bias; the others
            // take the same tests as below.
            std::thread_local! {
                static PLANNED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
            }
            add_batched(&W28A_PLAN_BINDS, &PLANNED, 64);
            for v in f.views.iter() {
                let Some(index) = view_index(layout, v.slot, v.kind) else {
                    continue;
                };
                if v.special && self.bind_special(rec, stage, shader, index, v.slot, memory) {
                    continue;
                }
                self.bind_view(
                    snap,
                    rec,
                    stage,
                    index,
                    v.slot,
                    v.kind,
                    v.biased,
                    &shader.hash,
                );
            }
        } else {
            for (kind, slots) in view_slots(host) {
                for &slot in slots {
                    let Some(index) = view_index(layout, slot, kind) else {
                        continue;
                    };
                    if self.bind_special(rec, stage, shader, index, slot, memory) {
                        continue;
                    }
                    let biased = match facts {
                        Some(f) => f.biased(host, slot),
                        None => host
                            .user_data
                            .iter()
                            .any(|u| u.slot == slot && u.root == RootType::Other(USER_VIEW_BIAS)),
                    };
                    self.bind_view(snap, rec, stage, index, slot, kind, biased, &shader.hash);
                }
            }
        }
        if memory.is_some() {
            // Phase 1 (vk-mem 12-03): what the root arguments point at is
            // named (backed and pushed before the list runs) and, for a
            // stage that stores, written (claimed after it).
            let windows = crate::vk_mempath::written_windows(
                snap,
                &crate::vk_mempath::named_addresses(self.roots),
            );
            // `VICTORY_VK_MEMORY_CLAIM=0` (diagnostic, main 12-03): name the
            // windows but don't claim them as GPU writes (D3D12 claims only
            // root UAVs); 8 MiB claims copy stale card bytes over the
            // title's CPU data.
            static CLAIM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let claim = *CLAIM
                .get_or_init(|| std::env::var("VICTORY_VK_MEMORY_CLAIM").as_deref() != Ok("0"));
            for r in &windows {
                rec.note_named_as(*r, "root-window");
                if t.stores && claim {
                    rec.note_gpu_write_as(*r, "root-window");
                } else if t.stores {
                    // Written but not declared: later clamps stay inline.
                    rec.note_unknown_writer();
                }
            }
            if t.stores {
                crate::vk_mempath::count_named(&windows);
                crate::vk_mempath::say_named(&windows, &shader.hash);
            }
        }
        Ok(())
    }

    /// The root views `bind_stage` gives itself rather than from the root
    /// array: the memory path's directory and faults, a lifted ray query's
    /// TLAS, a host slot (records, verify counters, strides). True: given.
    fn bind_special(
        &self,
        rec: &mut Recorder,
        stage: Stage,
        shader: &Shader,
        index: u32,
        slot: u8,
        memory: Option<crate::vk_mempath::Ready>,
    ) -> bool {
        if let Some(m) = memory {
            if slot == victory_shader::emit::SLOT_MEMORY {
                rec.set_root_view_range(
                    self.bind,
                    stage,
                    index,
                    m.directory,
                    crate::vk_mempath::DIRECTORY_BYTES,
                );
                return true;
            }
            if slot == victory_shader::emit::SLOT_FAULTS {
                rec.set_root_view_range(
                    self.bind,
                    stage,
                    index,
                    m.faults,
                    crate::vk_mempath::FAULTS_BYTES,
                );
                return true;
            }
        }
        if crate::vkrt::is_tlas_slot(slot) && crate::vkrt::requested() {
            // A root SRV of a lifted ray query is the host TLAS device
            // address in the push block. Resolve the console TLAS VA
            // from the descriptor table slot named by `tlas_srvs`.
            let console_va = shader
                .tlas_srvs()
                .iter()
                .find(|&&(tlas_slot, _, _)| tlas_slot == slot)
                .and_then(|&(_, table_root, table_dword)| {
                    let Root::Table(table) = *self.roots.get(usize::from(table_root))? else {
                        return None;
                    };
                    let view = crate::descriptor::view(table + u64::from(table_dword) * 4)?;
                    match &view {
                        crate::descriptor::View::Shader(_, Some(d)) if d[1] == 11 => {
                            Some(u64::from(d[4]) | (u64::from(d[5]) << 32))
                        }
                        other => crate::descriptor::buffer_range(other).map(|(a, _)| a),
                    }
                })
                .unwrap_or(0);
            let host_va = crate::vkrt::tlas_address(console_va);
            static LOGGED: AtomicU64 = AtomicU64::new(0);
            if console_va != 0 {
                let n = LOGGED.fetch_add(1, Relaxed) + 1;
                if n.is_power_of_two() && n <= 4096 {
                    tracing::info!(
                        count = n,
                        slot,
                        console_va = %format_args!("{console_va:#x}"),
                        host_va = %format_args!("{host_va:#x}"),
                        shader = %shader.hash,
                        "vk RT: bound lifted ray-query TLAS root SRV"
                    );
                }
            }
            rec.set_root_view(self.bind, stage, index, host_va);
            return true;
        }
        if slot >= HOST_SLOTS {
            // T3.1 (`host_views` let these by only with the switch):
            // the view heap's records on the card (or the zero
            // page), and the verify counters.
            let (address, bytes) = if slot == victory_shader::emit::SLOT_RECORDS {
                crate::vkdesc::bindless::records_view()
            } else if slot == victory_shader::emit::SLOT_RECORD_VERIFY {
                crate::vkdesc::bindless::verify_view()
            } else {
                // The strides table (and the view table's records
                // after it, with the switch).
                (self.b.strides.address, self.b.strides.bytes())
            };
            rec.set_root_view_range(self.bind, stage, index, address, bytes);
            return true;
        }
        false
    }

    /// Root view `index` of `stage` (the title's slot `slot`) from the root
    /// array: resolved to the card, named (and written, for a UAV), or a
    /// null.
    fn bind_view(
        &self,
        snap: &mut Arc<AddrTable>,
        rec: &mut Recorder,
        stage: Stage,
        index: u32,
        slot: u8,
        kind: RootViewKind,
        biased: bool,
        hash: &str,
    ) {
        let null = |rec: &mut Recorder| match kind {
            RootViewKind::Cbv => rec.set_root_view(self.bind, stage, index, 0),
            _ => rec.set_root_view_range(self.bind, stage, index, 0, 0),
        };
        let Some(&Root::View(address)) = self.roots.get(usize::from(slot)) else {
            count(C::UnsetViews, 1);
            null(rec);
            return;
        };
        let Ok(r) = self.b.resolve(snap, address, None) else {
            count(C::ViewMisses, 1);
            self.missed.set(true);
            null(rec);
            return;
        };
        // A shader that adds the view's bias is given the view from the 16
        // bytes below its address (`address & !15`); it adds the rest.
        let bias = if biased { address & 15 } else { 0 };
        let (at, room) = (r.address - bias, r.room + bias);
        // The title buffer holding the view, asked once for all three uses
        // below (they asked the tables up to three times a view).
        let extent = crate::title_buffers::extent(address);
        // A root view has no size: D3D12 takes all that is left of the
        // title's buffer (`draw::root_view`); the home's end (r.room) can be
        // GiBs of the title's CPU data, claimed as GPU writes for a UAV and
        // copied back stale (Neon review 12-03, runs 1172-1175).
        // `VICTORY_VK_ROOT_BY_BUFFER=0`: to the home's end, as before.
        let left = if root_by_buffer() {
            extent.map_or(r.room, |(s, len)| r.room.min(s + len - address))
        } else {
            r.room
        };
        // Main 12-03 (run 1216: root views named 26 GB of distinct title
        // pages, each to its buffer's or home's end; the sparse pool backs
        // every named page on the card, D3D12's copies are system memory). A
        // CBV is at most 64 KiB (D3D12's `draw::root_view` clamps it too);
        // `VICTORY_VK_ROOT_VIEW_MB=n` caps a root SRV or UAV (unset: no cap).
        let known = extent.is_some();
        if !known {
            // T2.7: a buffer made later may hold it.
            self.missed.set(true);
        }
        let left = match kind {
            RootViewKind::Cbv => left.min(1 << 16),
            _ => left.min(root_view_cap()),
        };
        if matches!(kind, RootViewKind::Cbv) {
            // Fix 2's survey: alignment and size of the title's root CBVs.
            crate::vk_root_cbv_stats::note(address, at, slot, known.then_some(left), biased);
        }
        let named = Range::new(address, left);
        let site = match (kind, known) {
            (RootViewKind::Cbv, true) => "root-cbv",
            (RootViewKind::Cbv, false) => "root-cbv-unknown",
            (RootViewKind::Srv, true) => "root-srv",
            (RootViewKind::Srv, false) => "root-srv-unknown",
            (RootViewKind::Uav, true) => "root-uav",
            (RootViewKind::Uav, false) => "root-uav-unknown",
        };
        let srv_unknown = matches!((kind, known), (RootViewKind::Srv, false));
        if srv_unknown && root_srv_weak() {
            // Past the D3D12 host's 4 MiB window, the pages under live
            // textures are left unbacked (`unknown_srv_split`).
            let (strong, weak) = unknown_srv_split(named);
            rec.note_named_as(strong, site);
            if let Some(weak) = weak {
                rec.note_named_weak_as(weak, "root-srv-unknown-weak");
            }
        } else {
            rec.note_named_as(named, site);
        }
        if srv_unknown {
            crate::vk_tex::sparse_dup::note_root_unknown(address, left, hash);
        }
        // H19 (`VICTORY_VK_ROOT_CBV_A16`): the shader reads root CBV rows
        // `Aligned 16` with no branch, so a root CBV is always bound on 16
        // bytes (`root_cbv_at`).
        let at = if matches!(kind, RootViewKind::Cbv) {
            root_cbv_at(at, victory_vk::desc::root_cbv_a16())
        } else {
            at
        };
        // Main 12-03 (Neon review item 2): root SRV/UAVs below
        // minStorageBufferOffsetAlignment (16) when the shader adds no bias.
        if at % 16 != 0 && !matches!(kind, RootViewKind::Cbv) {
            static N: [std::sync::atomic::AtomicU64; 2] =
                [const { std::sync::atomic::AtomicU64::new(0) }; 2];
            let uav = matches!(kind, RootViewKind::Uav);
            let n = N[usize::from(uav)].fetch_add(1, Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::warn!(
                    uav,
                    count = n,
                    address = format_args!("{address:#x}"),
                    "vk: a root view below 16-byte alignment, no bias in the shader"
                );
            }
        }
        match kind {
            RootViewKind::Cbv => rec.set_root_view(self.bind, stage, index, at),
            RootViewKind::Srv => rec.set_root_view_range(self.bind, stage, index, at, room),
            RootViewKind::Uav => {
                // Diagnostic (main 12-03, Neon review): a root UAV has no
                // size, so the claim ran to its home's end (GiBs of the
                // title's CPU data claimed as GPU writes, then copied back
                // stale). `VICTORY_VK_ROOT_UAV_MB=n` caps the claim.
                // Main 12-03 (run 1209: every pointer a copy-back replaced
                // was claimed by a root UAV in no known title buffer, its
                // claim 7.8 GB to the home's end). D3D12 binds a null view
                // there (`draw::root_uav`: no host copy, writes dropped).
                // `VICTORY_VK_ROOT_UAV_UNKNOWN`: `claim` (default, as
                // before), `noclaim` (bound to the home's end, nothing
                // claimed: the card's writes stay on the card), `null`
                // (D3D12's).
                static N: [std::sync::atomic::AtomicU64; 2] =
                    [const { std::sync::atomic::AtomicU64::new(0) }; 2];
                if known {
                    // Every root UAV bind of the render workers: counted
                    // from each thread's count (vk-render-words-opt).
                    std::thread_local! {
                        static KNOWN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
                    }
                    add_batched(&N[1], &KNOWN, 64);
                } else {
                    let n = N[0].fetch_add(1, Relaxed) + 1;
                    if n.is_power_of_two() {
                        tracing::info!(
                            count = n,
                            known = N[1].load(Relaxed),
                            address = format_args!("{address:#x}"),
                            "vk: a root UAV in no known title buffer"
                        );
                    }
                }
                match (known, root_uav_unknown()) {
                    (false, 2) => null(rec),
                    (false, 1) => {
                        // Written, not claimed: later clamps stay inline.
                        rec.note_unknown_writer();
                        rec.set_root_view_range(self.bind, stage, index, at, room)
                    }
                    _ => {
                        rec.note_gpu_write_as(
                            Range::new(address, left.min(root_uav_cap())),
                            "root-uav",
                        );
                        rec.set_root_view_range(self.bind, stage, index, at, room);
                    }
                }
            }
        }
    }
}

/// After a dispatch: D3D12's stand-in indirect light (`VICTORY_AMBIENT`,
/// `ambient.rs`) on vk (main 12-03, user: D3D12 run 1195 had it at 0.6 and
/// vk not, so whatever the sun misses was black). After the program that
/// resolves the probes' light, its output (an R9G9B9E5 image as R32_UINT) is
/// filled with the constant. The `floor:` mode is not on vk (said once).
fn ambient_after(rec: &mut Recorder, roots: &[Root], shader: &Shader) {
    let Some(mode) = crate::ambient::mode() else {
        return;
    };
    if !shader.resolves_light() {
        return;
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    let say = |why: &'static str| {
        SAID.call_once(|| tracing::warn!(program = %shader.hash, why, "vk: no ambient light"));
    };
    if mode.floor {
        say("the floor mode is D3D12's only");
        return;
    }
    let Some(t) = shader.translated() else {
        return;
    };
    let (slot, offset) = crate::ambient::LIGHT;
    let view = t
        .used
        .iter()
        .find(|u| {
            u.kind == victory_shader::ResourceType::Uav
                && u.root == RootType::Table
                && (u.slot, u.table_offset_dwords) == (slot, offset)
        })
        .and_then(|u| match roots.get(usize::from(u.slot)) {
            Some(Root::Table(table)) => {
                crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4)
            }
            _ => None,
        });
    let Some(view @ crate::descriptor::View::Unordered(..)) = view else {
        say("the resolve's tables are not as expected");
        return;
    };
    let Some(tex) = crate::vkdesc::texture_of(&view) else {
        say("its output image is not made");
        return;
    };
    let image = tex.texture();
    if image.format != vk::Format::R32_UINT {
        say("its output is another kind of image");
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::info!(
            level = mode.level,
            program = %shader.hash,
            "vk: ambient light (VICTORY_AMBIENT): the probes' indirect diffuse light is a constant"
        )
    });
    rec.fill_storage_u32(image.image, crate::ambient::packed(mode.level));
    AMBIENT_FILLS.fetch_add(1, Relaxed);
}

/// `VICTORY_VK_UAV_TARGETS=1` (main 12-03, run 1219: the lit target t30
/// holds only the forward draws; the deferred lighting writes it through a
/// UAV, which the target log does not see): each texture UAV a dispatch's
/// tables name, resolved as the heap would, counted per texture (or per
/// shader when it resolves to no texture).
/// Whether table UAV buffers are claimed as GPU writes (on unless
/// `VICTORY_VK_TABLE_UAV_CLAIM=0`).
fn table_uav_claim_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_TABLE_UAV_CLAIM").map_or(true, |v| v != "0"))
}

/// The largest table UAV view claimed as a GPU write, bytes
/// (`VICTORY_VK_TABLE_UAV_CLAIM_MAX_MB`, default 64; 0 is no cap). Run 1328 (CB_VERIFY): the card-base mask does not keep a 174 MB heap-wide view from copying card zeros over live title pointers (the +0x4e9b54a crash); run 1249: 16 MiB broke a 50 MB skinned buffer.
fn table_uav_claim_max() -> u64 {
    static MAX: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("VICTORY_VK_TABLE_UAV_CLAIM_MAX_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(64)
            << 20
    })
}

/// Wave 12B: each table UAV of `shaders` as (root slot, table dword), each
/// shader's in its `used` order; with `opt` from its facts (the same list,
/// found once). A shader with no translation gives none.
fn each_table_uav(shaders: &[Arc<crate::pipeline::Shader>], opt: bool, mut f: impl FnMut(u8, u32)) {
    for shader in shaders {
        if opt && let Some(facts) = shader.vk_facts() {
            for &(slot, offset) in facts.table_uavs.iter() {
                f(slot, offset);
            }
            continue;
        }
        let Some(t) = shader.translated() else {
            continue;
        };
        for u in t
            .used
            .iter()
            .filter(|u| u.kind == victory_shader::ResourceType::Uav && u.root == RootType::Table)
        {
            f(u.slot, u.table_offset_dwords);
        }
    }
}

/// main 12-03 (run 1231: gpu_owned=0, fetched=0; the HUD's glyphs, the
/// frame-to-frame geometry spikes): a writable buffer a program reaches
/// through a descriptor table is a GPU write, as D3D12 notes it
/// (`draw.rs`, `shadow.gpu_writes`). vk claimed only root windows and root
/// UAVs, so what shaders wrote through the heap never went back to the
/// title, and the next upload of that memory put the title's stale bytes
/// over the card's.
///
/// Returns whether every buffer UAV the programs reach through tables was
/// declared (`false`: some write could not be named, so a dispatch must be
/// taken as writing anywhere).
///
/// Wave 12B: the table UAVs walked as [`each_table_uav`] does with `opt`.
fn claim_table_uavs_opt(
    rec: &mut Recorder,
    roots: &[Root],
    shaders: &[Arc<crate::pipeline::Shader>],
    opt: bool,
) -> bool {
    if !table_uav_claim_on() {
        return false;
    }
    let mut complete = shaders.iter().all(|s| s.translated().is_some());
    static CLAIMS: AtomicU64 = AtomicU64::new(0);
    let skip = table_uav_write_skip_on();
    let verify = victory_vk::mem::copyback::verify_on();
    for shader in shaders {
        // Wave H8e: skip shaders with zero table UAVs BEFORE checking
        // `table_uav_writes` so non-storing graphics shaders don't contend on
        // the global `SKIPPED` atomic across all render worker threads.
        if opt && shader.vk_facts().is_some_and(|f| f.table_uavs.is_empty()) {
            continue;
        }
        let stores = shader.translated().map(|t| t.stores);
        if !table_uav_writes(stores, skip) {
            // W40-2: a shader that cannot store to buffer memory writes none
            // of its table UAV buffers (D3D12's `!stores` gate); `complete`
            // stands (no write of it is unnamed).
            static SKIPPED: AtomicU64 = AtomicU64::new(0);
            std::thread_local! {
                static SKIP_HERE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
            }
            let first = SKIPPED.load(Relaxed) == 0;
            if let Some((before, after)) =
                add_batched(&SKIPPED, &SKIP_HERE, u64::from(!first) * 63 + 1)
                && (before == 0 || before.ilog2() != after.ilog2())
            {
                tracing::info!(
                    count = after,
                    shader = %shader.hash,
                    "vk: table UAVs of a shader that stores to no buffer not claimed as GPU writes \
                     (VICTORY_VK_TABLE_UAV_WRITE_SKIP)"
                );
            }
            continue;
        }
        each_table_uav(std::slice::from_ref(shader), opt, |slot, offset| {
            let Some(Root::Table(table)) = roots.get(usize::from(slot)) else {
                complete = false;
                return;
            };
            let Some(v) = crate::descriptor::view(table + u64::from(offset) * 4) else {
                complete = false;
                return;
            };
            if let crate::vkdesc::Plan::Buffer {
                address,
                len,
                writable: true,
                ..
            } = crate::vkdesc::plan(&v, |r| {
                crate::resource::buffer_bytes(r as This).map(|(base, _)| base as u64)
            }) && len > 0
            {
                if table_uav_claim_max() != 0 && len > table_uav_claim_max() {
                    // Run 1248 (VICTORY_VK_CB_VERIFY=1): a 174 MB view over a
                    // pool of title CPU data, claimed whole, was copied back
                    // over live title pointers (the +0x4e9b54a crash).
                    static SKIPPED: AtomicU64 = AtomicU64::new(0);
                    let n = SKIPPED.fetch_add(1, Relaxed) + 1;
                    if n.is_power_of_two() {
                        tracing::info!(
                            count = n,
                            address = format_args!("{address:#x}"),
                            len,
                            "vk: a table UAV buffer too large to claim as a GPU write (VICTORY_VK_TABLE_UAV_CLAIM_MAX_MB)"
                        );
                    }
                    complete = false;
                    return;
                }
                if verify {
                    // W40-2 (`VICTORY_VK_CB_VERIFY=1` only): the claiming shader.
                    rec.note_gpu_write_by(
                        Range::new(address, len),
                        "table-uav",
                        &shader.hash,
                        stores.unwrap_or(true),
                    );
                } else {
                    rec.note_gpu_write_as(Range::new(address, len), "table-uav");
                }
                // Counted from each thread's count (vk-render-words-opt);
                // the first claim at once, for its line.
                std::thread_local! {
                    static HERE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
                }
                let first = CLAIMS.load(Relaxed) == 0;
                if let Some((before, after)) =
                    add_batched(&CLAIMS, &HERE, u64::from(!first) * 63 + 1)
                {
                    // Past a power of two from 1024 (`before` is then over 0).
                    if after >= 1024 && before.ilog2() != after.ilog2() {
                        tracing::info!(
                            count = after,
                            "vk: table UAV buffers claimed as GPU writes"
                        );
                    } else if before == 0 {
                        tracing::info!(
                            address = format_args!("{address:#x}"),
                            len,
                            "vk: the first table UAV buffer claimed as a GPU write"
                        );
                    }
                }
            }
        });
    }
    complete
}

/// `VICTORY_VK_TABLE_UAV_WRITE_SKIP` (on; `=0`: every shader's table UAV
/// buffers are claimed, as before; flips by bench lap). Run 2340: every hot
/// zero-change copy-back stall (576 of 576 pages, 0 bytes changed) was a
/// `table-uav` claim.
fn table_uav_write_skip_on() -> bool {
    crate::toggled!("VICTORY_VK_TABLE_UAV_WRITE_SKIP", on)
}

/// Whether [`claim_table_uavs_opt`] claims a shader's table UAV buffers:
/// `stores` is its translation's ([`crate::pipeline::Translated::stores`];
/// `None`: not translated, which may store). With `skip`, a shader known to
/// store to no buffer claims none. Image stores do not count (`stores`
/// leaves them out), so only this claim reads it: the texback, twin and
/// alias walks ([`each_table_uav`]) are unchanged.
fn table_uav_writes(stores: Option<bool>, skip: bool) -> bool {
    !skip || stores != Some(false)
}

/// The view a table UAV at (root slot, table dword) names, if it is an
/// unordered-access view of a texture (what the twin, alias and texback
/// walks look at).
fn table_uav_texture(
    roots: &[Root],
    slot: u8,
    offset: u32,
) -> Option<(crate::descriptor::View, Arc<VkTexture>)> {
    let Some(Root::Table(table)) = roots.get(usize::from(slot)) else {
        return None;
    };
    let v = crate::descriptor::view(table + u64::from(offset) * 4)?;
    if !matches!(
        v,
        crate::descriptor::View::Unordered(..) | crate::descriptor::View::Placed(true, ..)
    ) {
        return None;
    }
    let tex = crate::vkdesc::texture_of(&v)?;
    Some((v, tex))
}

/// The texback textures (`crate::vk_texback`) `shaders` name through table
/// UAVs, into `back` (each once), walked as [`each_table_uav`] does with
/// `opt`. Nothing to walk while no kind is wanted.
fn back_uavs_opt(
    roots: &[Root],
    shaders: &[Arc<crate::pipeline::Shader>],
    back: &mut Vec<Arc<VkTexture>>,
    opt: bool,
) {
    if !crate::texback::any() {
        return;
    }
    each_table_uav(shaders, opt, |slot, offset| {
        if let Some((_, tex)) = table_uav_texture(roots, slot, offset) {
            crate::vk_texback::note(back, &tex);
        }
    });
}

/// Main 12-07: the alias-pool images `shaders` name through table UAVs
/// (`vk_alias_own`), each once.
fn pooled_uavs(
    roots: &[Root],
    shaders: &[Arc<crate::pipeline::Shader>],
) -> Vec<Arc<crate::vk_tex::TexImage>> {
    let mut out = Vec::new();
    pooled_uavs_into(roots, shaders, &mut out, false);
    out
}

/// [`pooled_uavs`] into `out` (cleared first, its room kept), walked as
/// [`each_table_uav`] does with `opt`.
fn pooled_uavs_into(
    roots: &[Root],
    shaders: &[Arc<crate::pipeline::Shader>],
    out: &mut Vec<Arc<crate::vk_tex::TexImage>>,
    opt: bool,
) {
    out.clear();
    each_table_uav(shaders, opt, |slot, offset| {
        let Some((_, tex)) = table_uav_texture(roots, slot, offset) else {
            return;
        };
        let img = tex.texture();
        if img.alias().is_some() && !out.iter().any(|o| Arc::ptr_eq(o, &img)) {
            out.push(img);
        }
    });
}

/// The twins and pooled images [`twin_uses`] finds: each twinned depth
/// texture with the planes its views name and (Wave 17A) the subresources
/// they name ([`crate::vk_tex::twin::sub_mask`]).
type TwinUses = (
    Vec<(Arc<VkTexture>, crate::vk_tex::twin::Planes, u64)>,
    Vec<Arc<crate::vk_tex::TexImage>>,
);

/// Wave 17A: the subresources ([`crate::vk_tex::twin::sub_mask`]) an
/// unordered view `v` of twin image `img` names, as `vkdesc::look` reads the
/// view (one mip; its layers); all of them when it cannot say.
fn twin_view_mask(v: &crate::descriptor::View, img: &crate::vk_tex::TexImage) -> u64 {
    use crate::descriptor::View;
    let words: Option<[u32; 10]> = match v {
        View::Shader(_, d) | View::Unordered(_, _, d) => *d,
        View::Placed(_, _, d) => d[..10].try_into().ok(),
        _ => None,
    };
    let (tm, tl) = (img.desc.mips.max(1), img.desc.layers.max(1));
    match crate::vkdesc::look(words.as_ref(), true, &img.desc) {
        Ok(l) => crate::vk_tex::twin::sub_mask(tm, tl, l.base_mip, l.mips, l.base_layer, l.layers),
        Err(_) => crate::vk_tex::twin::ALL_SUBS,
    }
}

/// Wave 17A: which entries of `pending` a dispatch must copy back before
/// it runs (`true`): all but those the dispatch writes (`writes`) and
/// reads through no shader view (`reads`: the textures its table SRVs
/// name; `None`: it may read any texture, so every one goes back).
#[cfg(test)]
fn twins_settle_plan<K>(
    pending: &[K],
    writes: &[K],
    reads: Option<&[K]>,
    same: impl Fn(&K, &K) -> bool,
) -> Vec<bool> {
    twins_settle_why(pending, writes, reads, false, same)
        .into_iter()
        .map(|s| s != Settle::Stay)
        .collect()
}

/// W40-4: why [`twins_settle_why`] sends a pending copy back before a
/// dispatch, or not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Settle {
    /// It stays pending.
    Stay,
    /// The dispatch reads the view heap by index (or has no translation):
    /// it may read any texture.
    Heap,
    /// Its table SRVs name the texture.
    Srv,
    /// Without the lazy rule: the dispatch does not write the texture.
    Unwritten,
}

/// `VICTORY_VK_TWIN_LAZY_BACK` (on; `=0`: a pending copy back goes before
/// every dispatch that does not write its texture, as Wave 17A; flips by
/// bench lap). Run 2339 (f~4620, f~6496): `twin_back_deferred=0`, up to
/// 20 GB/10 s of twin traffic and 30 full barriers a frame, each pending
/// depth twin copied back before the next unrelated dispatch.
fn twin_lazy_back_on() -> bool {
    crate::toggled!("VICTORY_VK_TWIN_LAZY_BACK", on)
}

/// [`twin_lazy_back_on`], for the twin traffic line.
pub(crate) fn twin_lazy_back_enabled() -> bool {
    twin_lazy_back_on()
}

/// [`twins_settle_plan`] with the reason, and (W40-4) with `lazy` a pending
/// copy back goes only before a dispatch that may read its texture: one
/// that reads the view heap by index (`reads` is `None`) or whose table
/// SRVs name it. A dispatch that does not name it leaves it pending; draws,
/// copies and the other calls flush every pending copy first
/// (`Side::flush_deferred`), as does Close.
fn twins_settle_why<K>(
    pending: &[K],
    writes: &[K],
    reads: Option<&[K]>,
    lazy: bool,
    same: impl Fn(&K, &K) -> bool,
) -> Vec<Settle> {
    pending
        .iter()
        .map(|p| {
            let Some(reads) = reads else {
                return Settle::Heap;
            };
            if reads.iter().any(|r| same(r, p)) {
                Settle::Srv
            } else if !lazy && !writes.iter().any(|w| same(w, p)) {
                Settle::Unwritten
            } else {
                Settle::Stay
            }
        })
        .collect()
}

/// Wave 17A: the textures `shader`'s table SRVs name under `roots`, or
/// `None` when it may read others too (no translation, or it reads the view
/// heap by index).
fn srv_textures(roots: &[Root], shader: &crate::pipeline::Shader) -> Option<Vec<Arc<VkTexture>>> {
    let t = shader.translated()?;
    let mut out: Vec<Arc<VkTexture>> = Vec::new();
    for u in t.used.iter() {
        match u.root {
            RootType::ResourceHeap => return None,
            RootType::Table if u.kind == victory_shader::ResourceType::Srv => {
                let Some(Root::Table(table)) = roots.get(usize::from(u.slot)) else {
                    continue;
                };
                let Some(tex) =
                    crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4)
                        .as_ref()
                        .and_then(crate::vkdesc::texture_of)
                else {
                    continue;
                };
                if !out.iter().any(|o| Arc::ptr_eq(o, &tex)) {
                    out.push(tex);
                }
            }
            _ => {}
        }
    }
    Some(out)
}

/// Wave 17A: the deferred copy back of `p` into its depth texture.
fn twin_copy_back(b: &Backend, rec: &mut Recorder, p: TwinPending) {
    if let Some(tw) = p.tex.twin() {
        let image = p.tex.texture();
        tw.record_copy_scoped(&b.dev, rec, &image, false, p.planes, p.mask);
        crate::vk_tex::twin::TWIN17[crate::vk_tex::twin::T_FLUSHED].fetch_add(1, Relaxed);
    }
}

/// Wave 17A: before a dispatch's binds: the pending copies back it may not
/// run ahead of ([`twins_settle_plan`]) are recorded; the others stay.
fn twins_settle(
    b: &Backend,
    rec: &mut Recorder,
    uses: &[(Arc<VkTexture>, crate::vk_tex::twin::Planes, u64)],
    pending: &mut Vec<TwinPending>,
    roots: &[Root],
    shader: &crate::pipeline::Shader,
) {
    if pending.is_empty() {
        return;
    }
    let plan = {
        let keys: Vec<&Arc<VkTexture>> = pending.iter().map(|p| &p.tex).collect();
        let writes: Vec<&Arc<VkTexture>> = uses.iter().map(|u| &u.0).collect();
        let reads = srv_textures(roots, shader);
        let reads: Option<Vec<&Arc<VkTexture>>> = reads.as_ref().map(|r| r.iter().collect());
        twins_settle_why(
            &keys,
            &writes,
            reads.as_deref(),
            twin_lazy_back_on(),
            |a, b| Arc::ptr_eq(a, b),
        )
    };
    if plan.iter().all(|&s| s == Settle::Stay) {
        return;
    }
    use crate::vk_tex::twin::{T_FLUSH_HEAP, T_FLUSH_OTHER, T_FLUSH_SETTLE, T_FLUSH_SRV, TWIN17};
    for (p, why) in std::mem::take(pending).into_iter().zip(plan) {
        let split = match why {
            Settle::Stay => {
                pending.push(p);
                continue;
            }
            Settle::Heap => T_FLUSH_HEAP,
            Settle::Srv => T_FLUSH_SRV,
            Settle::Unwritten => T_FLUSH_OTHER,
        };
        TWIN17[T_FLUSH_SETTLE].fetch_add(1, Relaxed);
        TWIN17[split].fetch_add(1, Relaxed);
        twin_copy_back(b, rec, p);
    }
}

/// Before a call that writes `uses`: each depth texture drawn into since its
/// twins last took it is copied into them.
fn twins_before(
    b: &Backend,
    rec: &mut Recorder,
    uses: &[(Arc<VkTexture>, crate::vk_tex::twin::Planes, u64)],
) {
    for (tex, _, _) in uses {
        if let Some(tw) = tex.twin()
            && tw.take_stale()
        {
            let image = tex.texture();
            tw.record_copy(&b.dev, rec, &image, true, crate::vk_tex::twin::Planes::Both);
        }
    }
}

/// After the call: the planes it wrote go back into the depth textures.
fn twins_after(
    b: &Backend,
    rec: &mut Recorder,
    uses: &[(Arc<VkTexture>, crate::vk_tex::twin::Planes, u64)],
) {
    for (tex, planes, _) in uses {
        if let Some(tw) = tex.twin() {
            let image = tex.texture();
            tw.record_copy(&b.dev, rec, &image, false, *planes);
        }
    }
}

/// Wave 17A [`twins_before`]: only the stale subresources of the views the
/// dispatch writes are copied into the twins, and none into a twin that
/// holds this recording's newer writes (`pending`) or whose depth texture
/// this recording just discarded (`fresh`).
fn twins_before_w17(
    b: &Backend,
    rec: &mut Recorder,
    uses: &[(Arc<VkTexture>, crate::vk_tex::twin::Planes, u64)],
    pending: &[TwinPending],
    fresh: &[Arc<VkTexture>],
) {
    use crate::vk_tex::twin::{T_INTO_SKIPPED, TWIN17};
    for (tex, planes, mask) in uses {
        let Some(tw) = tex.twin() else {
            continue;
        };
        let pending_mask = pending
            .iter()
            .find(|p| Arc::ptr_eq(&p.tex, tex))
            .map(|p| p.mask);
        let in_pending = pending_mask.is_some();
        let in_fresh = fresh.iter().any(|f| Arc::ptr_eq(f, tex));
        // The first uses, for the next wave: which textures, which views,
        // what state the twin was in.
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.load(Relaxed) < 192 && SAID.fetch_add(1, Relaxed) < 192 {
            let (tm, tl) = tw.shape();
            tracing::info!(
                texture = tex.id(),
                mips = tm,
                layers = tl,
                planes = ?planes,
                view_mask = format_args!("{mask:#x}"),
                stale = tw.any_stale(),
                pending = in_pending,
                fresh = in_fresh,
                pending_n = pending.len(),
                "vk twin use (W17A, the first 192)"
            );
        }
        // W40-4 (`VICTORY_VK_TWIN_LAZY_BACK`): a pending twin holds this
        // recording's newer writes of its pending subresources only; the
        // others this dispatch's views name that are stale are copied in
        // (with the lazy rule a twin stays pending across many dispatches,
        // which may write other mips or layers of it).
        if let (Some(pm), false, true) = (pending_mask, in_fresh, twin_lazy_back_on()) {
            let want = tw.take_stale_mask(*mask & !pm);
            if want != 0 {
                let image = tex.texture();
                tw.record_copy_scoped(
                    &b.dev,
                    rec,
                    &image,
                    true,
                    crate::vk_tex::twin::Planes::Both,
                    want,
                );
                TWIN17[crate::vk_tex::twin::T_INTO_PENDING].fetch_add(1, Relaxed);
            }
            if tw.any_stale() {
                TWIN17[T_INTO_SKIPPED].fetch_add(1, Relaxed);
            }
            continue;
        }
        let held = in_pending || in_fresh;
        if held {
            // The stale marks stay: a later recording copies them in.
            if tw.any_stale() {
                TWIN17[T_INTO_SKIPPED].fetch_add(1, Relaxed);
            }
            continue;
        }
        let had = tw.any_stale();
        let want = tw.take_stale_mask(*mask);
        if want != 0 {
            let image = tex.texture();
            tw.record_copy_scoped(
                &b.dev,
                rec,
                &image,
                true,
                crate::vk_tex::twin::Planes::Both,
                want,
            );
        } else if had {
            TWIN17[T_INTO_SKIPPED].fetch_add(1, Relaxed);
        }
    }
}

/// Wave 17A [`twins_after`]: the planes and subresources the dispatch wrote
/// stay in the twins, pending ([`Side::flush_twins`]), except a pooled
/// depth image's (an alias handover must never find a copy back behind it):
/// copied back at once, as before but scoped.
fn twins_after_w17(
    b: &Backend,
    rec: &mut Recorder,
    uses: &[(Arc<VkTexture>, crate::vk_tex::twin::Planes, u64)],
    pending: &mut Vec<TwinPending>,
    fresh: &mut Vec<Arc<VkTexture>>,
) {
    use crate::vk_tex::twin::{Planes, T_BACK_DEFERRED, TWIN17};
    for (tex, planes, mask) in uses {
        let Some(tw) = tex.twin() else {
            continue;
        };
        fresh.retain(|f| !Arc::ptr_eq(f, tex));
        let image = tex.texture();
        if image.alias().is_some() {
            tw.record_copy_scoped(&b.dev, rec, &image, false, *planes, *mask);
            continue;
        }
        match pending.iter_mut().find(|p| Arc::ptr_eq(&p.tex, tex)) {
            Some(p) => {
                if p.planes != *planes {
                    p.planes = Planes::Both;
                }
                p.mask |= *mask;
                TWIN17[T_BACK_DEFERRED].fetch_add(1, Relaxed);
            }
            None => pending.push(TwinPending {
                tex: tex.clone(),
                planes: *planes,
                mask: *mask,
            }),
        }
    }
}

/// Main 12-04: the depth textures with colour twins (`vk_tex::twin`) that
/// `shaders` name through table UAVs, each once, with the planes named
/// (with twins on); and (main 12-07, with `vk_alias_own` on) the alias-pool
/// images they name so, each once.
///
/// And the texback textures they name so (`crate::vk_texback`) go into
/// `back`, each once.
fn twin_uses(
    roots: &[Root],
    shaders: &[Arc<crate::pipeline::Shader>],
    back: &mut Vec<Arc<VkTexture>>,
) -> TwinUses {
    let mut uses = (Vec::new(), Vec::new());
    twin_uses_into(roots, shaders, back, &mut uses, false);
    uses
}

/// [`twin_uses`] into `uses` (both cleared first, their room kept), walked
/// as [`each_table_uav`] does with `opt`.
fn twin_uses_into(
    roots: &[Root],
    shaders: &[Arc<crate::pipeline::Shader>],
    back: &mut Vec<Arc<VkTexture>>,
    uses: &mut TwinUses,
    opt: bool,
) {
    use crate::vk_tex::twin::Planes;
    let (out, pooled) = uses;
    out.clear();
    pooled.clear();
    let twins_on = crate::vk_tex::twin::twins_on();
    let alias_on = crate::vk_alias_own::on();
    let back_on = crate::texback::any();
    if !twins_on && !alias_on && !back_on {
        return;
    }
    each_table_uav(shaders, opt, |slot, offset| {
        let Some((v, tex)) = table_uav_texture(roots, slot, offset) else {
            return;
        };
        crate::vk_texback::note(back, &tex);
        if alias_on {
            let img = tex.texture();
            if img.alias().is_some() && !pooled.iter().any(|o| Arc::ptr_eq(o, &img)) {
                pooled.push(img);
            }
        }
        if !twins_on {
            return;
        }
        let (planes, mask) = {
            let Some(tw) = tex.twin() else {
                return;
            };
            let format = crate::vkdesc::view_format_of(&v);
            let Some((img, planes)) = tw.for_view(format) else {
                return;
            };
            (planes, twin_view_mask(&v, img))
        };
        match out.iter_mut().find(|(t, _, _)| Arc::ptr_eq(t, &tex)) {
            Some((_, p, m)) => {
                if *p != planes {
                    *p = Planes::Both;
                }
                *m |= mask;
            }
            None => out.push((tex, planes, mask)),
        }
    });
}

/// Texture ids in `VICTORY_VK_READERS_OF` (comma separated): every program
/// that names one in a table SRV or UAV is logged once (main 12-04: which
/// pass turns the skin black after the SSS prefilter).
fn readers_of() -> &'static [u64] {
    static R: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    R.get_or_init(|| {
        std::env::var("VICTORY_VK_READERS_OF")
            .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
            .unwrap_or_default()
    })
}

/// `VICTORY_VK_DESCRIBE_PROGRAMS=name,...` (main 12-04: GatherCopy takes
/// 32 ms a call on vk): the first 4 calls of each named program log every
/// resource the program uses: root views with their home class, table
/// views as recorded (texture id and size where one).
fn describe_programs() -> &'static [String] {
    static P: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        std::env::var("VICTORY_VK_DESCRIBE_PROGRAMS")
            .map(|v| {
                v.split(',')
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .collect()
            })
            .unwrap_or_default()
    })
}

fn describe_call(roots: &[Root], shader: &Shader, call: &str) {
    use std::fmt::Write;
    let Some(name) = shader.program_name() else {
        return;
    };
    if !describe_programs()
        .iter()
        .any(|w| name.contains(w.as_str()))
    {
        return;
    }
    static SEEN: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<String, u32>>> =
        std::sync::OnceLock::new();
    {
        let mut m = SEEN
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let n = m.entry(name.clone()).or_default();
        *n += 1;
        if *n > 4 {
            return;
        }
    }
    let Some(t) = shader.translated() else { return };
    let mut out = roots_text(roots);
    for u in &t.used {
        let _ = write!(
            out,
            "
    use {:?} {:?} slot {} off {} reg {}",
            u.kind,
            u.root,
            u.slot,
            u.table_offset_dwords * 4,
            u.lower_bound
        );
        if u.root == RootType::Table
            && let Some(Root::Table(table)) = roots.get(usize::from(u.slot))
        {
            let at = table + u64::from(u.table_offset_dwords) * 4;
            let view = crate::descriptor::view(at);
            if let Some(tex) = view.as_ref().and_then(crate::vkdesc::texture_of) {
                let e = flip::extent_of(&tex);
                let _ = write!(
                    out,
                    " tex id {} {}x{} fmt {}",
                    tex.id(),
                    e.width,
                    e.height,
                    tex.texture().format.as_raw()
                );
            }
            let v = view
                .as_ref()
                .map(|v| format!("{v:?}").chars().take(220).collect::<String>());
            let _ = write!(out, " view {v:?}");
        }
    }
    tracing::info!(call, name, shader = %shader.hash, "vk: a described program's resources{out}");
}

fn note_readers(roots: &[Root], shader: &Shader, call: &str) {
    let Some(t) = shader.translated() else {
        return;
    };
    static SEEN: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashSet<(String, u64, u32)>>,
    > = std::sync::OnceLock::new();
    for u in t.used.iter().filter(|u| {
        matches!(
            u.kind,
            victory_shader::ResourceType::Srv | victory_shader::ResourceType::Uav
        ) && u.root == RootType::Table
    }) {
        let Some(Root::Table(table)) = roots.get(usize::from(u.slot)) else {
            continue;
        };
        let at = table + u64::from(u.table_offset_dwords) * 4;
        let Some(tex) = crate::descriptor::view(at)
            .as_ref()
            .and_then(crate::vkdesc::texture_of)
        else {
            continue;
        };
        let id = tex.id();
        if !readers_of().contains(&id) {
            continue;
        }
        let name = shader.program_name().unwrap_or_default();
        let fresh = SEEN
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert((shader.hash.to_string(), id, u.table_offset_dwords));
        if fresh {
            tracing::info!(
                call,
                shader = %shader.hash,
                name,
                stage = ?shader.stage,
                kind = ?u.kind,
                slot = u.slot,
                offset_bytes = u.table_offset_dwords * 4,
                id,
                "vk: a reader of a watched texture"
            );
        }
    }
}

fn note_uav_targets(roots: &[Root], shader: &Shader) {
    let Some(t) = shader.translated() else {
        return;
    };
    static NAMES: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<String, String>>> =
        std::sync::OnceLock::new();
    let label = NAMES
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entry(shader.hash.to_string())
        .or_insert_with(|| match shader.program_name() {
            Some(n) => format!("{}/{n}", shader.hash),
            None => shader.hash.to_string(),
        })
        .clone();
    let shader_hash = label.as_str();
    // Main 12-04, run 1271: TemporalResolve takes its early-out (radiance
    // 0) on vk; it reads a depth-like input and a 1/16 tile mask first.
    // For programs named in VICTORY_VK_CAPTURE_PROGRAMS, table SRVs are
    // logged (once per program and entry) and read back like UAV targets.
    if flip::capture_programs()
        .iter()
        .any(|w| shader_hash.contains(w.as_str()))
    {
        say_constants(roots, t, shader_hash);
        static SEEN: std::sync::OnceLock<
            std::sync::Mutex<std::collections::HashSet<(String, u8, u32, u32)>>,
        > = std::sync::OnceLock::new();
        for u in t.used.iter().filter(|u| {
            matches!(
                u.kind,
                victory_shader::ResourceType::Srv | victory_shader::ResourceType::Uav
            ) && u.root == RootType::Table
        }) {
            let Some(Root::Table(table)) = roots.get(usize::from(u.slot)) else {
                continue;
            };
            let at = table + u64::from(u.table_offset_dwords) * 4;
            let view = crate::descriptor::view(at);
            let tex = view.as_ref().and_then(crate::vkdesc::texture_of);
            let (id, format, w, h) = tex.as_ref().map_or((0, 0, 0, 0), |t| {
                let e = flip::extent_of(t);
                (t.id(), t.texture().format.as_raw(), e.width, e.height)
            });
            let fresh = SEEN
                .get_or_init(Default::default)
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert((
                    shader_hash.to_string(),
                    u.slot,
                    u.table_offset_dwords,
                    id as u32,
                ));
            if fresh {
                tracing::info!(
                    shader = shader_hash,
                    kind = ?u.kind,
                    slot = u.slot,
                    user_data = u.user_data,
                    offset_bytes = u.table_offset_dwords * 4,
                    lower_bound = u.lower_bound,
                    id,
                    vk_format = format,
                    width = w,
                    height = h,
                    view = ?view.as_ref().map(|v| format!("{v:?}").chars().take(160).collect::<String>()),
                    "vk: a named program's SRV or UAV"
                );
            }
            // SRVs are read back too with VICTORY_VK_CAPTURE_SRVS=1.
            static SRVS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if u.kind == victory_shader::ResourceType::Srv
                && *SRVS.get_or_init(|| {
                    std::env::var("VICTORY_VK_CAPTURE_SRVS").is_ok_and(|v| v == "1")
                })
                && let Some(t) = tex
            {
                flip::note_uav(Some(t.id()), shader_hash, "");
            }
        }
    }
    for u in t
        .used
        .iter()
        .filter(|u| u.kind == victory_shader::ResourceType::Uav && u.root == RootType::Table)
    {
        let Some(Root::Table(table)) = roots.get(usize::from(u.slot)) else {
            flip::note_uav(None, shader_hash, "no table");
            continue;
        };
        let view = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4);
        match view {
            None => flip::note_uav(None, shader_hash, "no record"),
            Some(v @ crate::descriptor::View::Unordered(..))
            | Some(v @ crate::descriptor::View::Placed(true, ..)) => {
                match crate::vkdesc::plan(&v, |r| {
                    crate::resource::buffer_bytes(r as This).map(|(base, _)| base as u64)
                }) {
                    crate::vkdesc::Plan::Texture { .. } => match crate::vkdesc::texture_of(&v) {
                        Some(tex) => flip::note_uav(Some(tex.id()), shader_hash, ""),
                        None => flip::note_uav(None, shader_hash, "texture not made"),
                    },
                    crate::vkdesc::Plan::Null(_) => flip::note_uav(None, shader_hash, "null"),
                    _ => {}
                }
            }
            Some(_) => flip::note_uav(None, shader_hash, "not a UAV record"),
        }
    }
}

fn fenced_programs() -> &'static [(String, bool, bool)] {
    static P: std::sync::OnceLock<Vec<(String, bool, bool)>> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        let raw: Vec<String> = std::env::var("VICTORY_VK_FENCE_PROGRAMS")
            .map(|v| {
                v.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .collect()
            })
            .unwrap_or_default();
        if !raw.is_empty() {
            tracing::warn!(programs = ?raw, "vk: full barriers around these programs' dispatches (VICTORY_VK_FENCE_PROGRAMS, diagnostic)");
        }
        raw.into_iter()
            .map(|w| match (w.strip_suffix('<'), w.strip_suffix('>')) {
                (Some(x), _) => (x.to_owned(), true, false),
                (_, Some(x)) => (x.to_owned(), false, true),
                _ => (w, true, true),
            })
            .collect()
    })
}

/// The reflections' temporal resolve (compute) whose history later passes
/// sample through typed views.
const TEMPORAL_RESOLVE: &str = "c89f7bd38af4f529";

/// `VICTORY_VK_TEMPORAL_RESOLVE_BARRIER` (default on; `=0`: none, as
/// before): whether a dispatch of `hash` is the temporal resolve
/// ([`TEMPORAL_RESOLVE`]), followed by a compute-write -> all-shading-read
/// barrier. Ported from dagorhir-larpiest/dagorhir 03af73832 (`draw.rs`,
/// on Blackwell there; on every card here: one barrier a frame).
fn temporal_resolve_barrier(hash: &str) -> bool {
    hash.starts_with(TEMPORAL_RESOLVE) && crate::toggled!("VICTORY_VK_TEMPORAL_RESOLVE_BARRIER", on)
}

/// `VICTORY_VK_FENCE_PROGRAMS=<hash prefix>,..` (diagnostic, main 12-12,
/// the brightness flash: the exposure chain's histogram is empty on ~4% of
/// frames with the same constants): whether a dispatch of this program gets
/// a full barrier before and after it, to tell a missing barrier from the
/// rest. `<hash>`: both; `<hash><`: before only; `<hash>>`: after only.
fn fenced_program(hash: &str) -> (bool, bool) {
    let (mut before, mut after) = (false, false);
    for (prefix, b, a) in fenced_programs() {
        if hash.starts_with(prefix.as_str()) {
            before |= *b;
            after |= *a;
        }
    }
    (before, after)
}

/// Main 12-12 (the DLSS brightness flash: the depth-weighted histogram is
/// empty on some frames): for a program named in
/// `VICTORY_VK_CAPTURE_PROGRAMS`, each call's constant buffers as the title
/// left them when it recorded the call, in hex dwords (the first 96), with
/// the frame. Read with `ReadProcessMemory`, so a bad address logs a miss.
/// At most 40000 lines.
fn say_constants(roots: &[Root], t: &crate::pipeline::Translated, label: &str) {
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    static LINES: AtomicU32 = AtomicU32::new(0);
    let frame = crate::frame::current();
    for u in t
        .used
        .iter()
        .filter(|u| u.kind == victory_shader::ResourceType::Cbv)
    {
        let (address, size) = match (u.root, roots.get(usize::from(u.slot))) {
            (RootType::Table, Some(Root::Table(table))) => {
                match crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) {
                    Some(crate::descriptor::View::Constant(a, s)) => (a, s),
                    other => {
                        tracing::info!(frame, shader = label, slot = u.slot, view = ?other.map(|v| format!("{v:?}").chars().take(80).collect::<String>()), "vk: a named program's CBV: not a constant view");
                        continue;
                    }
                }
            }
            (_, Some(Root::View(a))) => (*a, 0),
            _ => continue,
        };
        if LINES.fetch_add(1, Relaxed) >= 40_000 {
            return;
        }
        let want = if size == 0 {
            384
        } else {
            (size as usize).min(384)
        };
        let mut buf = vec![0u8; want];
        let mut got = 0usize;
        // SAFETY: a read of our own process into a local buffer; a bad
        // address fails the call.
        let ok = unsafe {
            ReadProcessMemory(
                GetCurrentProcess(),
                address as usize as *const std::ffi::c_void,
                buf.as_mut_ptr().cast(),
                buf.len(),
                &mut got,
            ) != 0
        };
        let mut words = String::new();
        for c in buf[..if ok { got } else { 0 }].chunks_exact(4) {
            let w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            let _ = std::fmt::Write::write_fmt(&mut words, format_args!(" {w:08x}"));
        }
        tracing::info!(
            frame,
            shader = label,
            slot = u.slot,
            root = ?u.root,
            offset_bytes = u.table_offset_dwords * 4,
            register = u.lower_bound,
            address = format_args!("{address:#x}"),
            size,
            read = ok,
            "vk: a named program's CBV:{words}"
        );
    }
}

/// `VICTORY_VK_KIND_CHECK=1` (main 12-03, runs 1226-1233: device faults
/// at low addresses no binding held, ~a quarter of our images' addresses:
/// a descriptor read as another kind, r1u): see [`kind_check`].
fn kind_check_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_KIND_CHECK").as_deref() == Ok("1"))
}

/// For each table entry a dispatch's program reads: the console reads a
/// 4-dword descriptor as a buffer and an 8-dword one as an image; whether
/// the record there plans the other (a texture read as a buffer, or a
/// buffer read as an image). Each (program, entry, what) logged once, the
/// first 256.
fn kind_check(roots: &[Root], shader: &Shader) {
    use crate::vkdesc::Plan;
    let Some(t) = shader.translated() else {
        return;
    };
    static SEEN: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashSet<(String, u32, u8, &'static str)>>,
    > = std::sync::OnceLock::new();
    for u in t.used.iter().filter(|u| {
        u.root == RootType::Table
            && matches!(
                u.kind,
                victory_shader::ResourceType::Uav | victory_shader::ResourceType::Srv
            )
    }) {
        let Some(Root::Table(table)) = roots.get(usize::from(u.slot)) else {
            continue;
        };
        let Some(v) = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) else {
            continue;
        };
        let plan = crate::vkdesc::plan(&v, |r| {
            crate::resource::buffer_bytes(r as This).map(|(base, _)| base as u64)
        });
        let what = match (u.dwords, &plan) {
            (4, Plan::Texture { .. }) => "texture read as a buffer",
            (8, Plan::Buffer { .. }) => "buffer read as an image",
            (8, Plan::Cbv { .. }) => "constants read as an image",
            _ => continue,
        };
        let key = (shader.hash.to_string(), u.table_offset_dwords, u.slot, what);
        let mut seen = SEEN
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if seen.len() >= 256 || !seen.insert(key) {
            continue;
        }
        drop(seen);
        tracing::warn!(
            shader = %shader.hash,
            program = shader.program_name().unwrap_or_default(),
            root = u.slot,
            offset_dwords = u.table_offset_dwords,
            kind = ?u.kind,
            dwords = u.dwords,
            view = ?v,
            what,
            "vk: a table entry read as another kind than its record"
        );
    }
}

/// Ambient fills recorded (diagnostics).
pub(crate) static AMBIENT_FILLS: AtomicU64 = AtomicU64::new(0);

/// Root CBVs bound off 16 bytes (all time; runs 2404/2405: none in 3 laps).
pub(crate) static ROOT_CBV_OFF16: AtomicU64 = AtomicU64::new(0);

/// H19 (`VICTORY_VK_ROOT_CBV_A16`, ported from H17b-1): the address a root
/// CBV at `at` is bound at. With `a16` (the shader's one `Aligned 16` load a
/// row, no branch) a CBV off 16 bytes is bound at `at & !15`, so the load's
/// promise holds and never faults (on NVIDIA a misaligned `LDG.E.128` loses
/// the device): its rows then read from up to 12 bytes early (wrong
/// constants, counted and warned; D3D12 puts root CBVs on 256 bytes). Without
/// `a16`, as given (`Aligned 4`).
fn root_cbv_at(at: u64, a16: bool) -> u64 {
    if at & 15 == 0 {
        return at;
    }
    let n = ROOT_CBV_OFF16.fetch_add(1, Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::warn!(
            count = n,
            address = format_args!("{at:#x}"),
            a16,
            "vk: a root CBV below 16-byte alignment (H19: bound at address & !15, its rows read early; VICTORY_VK_ROOT_CBV_A16=0 reads it Aligned 4)"
        );
    }
    if a16 { at & !15 } else { at }
}

/// `VICTORY_VK_ROOT_VIEW_MB=n`: the most a root SRV or UAV names (and so
/// backs on the card); unset, no cap.
fn root_view_cap() -> u64 {
    static CAP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("VICTORY_VK_ROOT_VIEW_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(u64::MAX, |mb| mb << 20)
    })
}

/// A root SRV in no known title buffer, named to its home's end (`named`),
/// split into what is named as before (`strong`: up to the end of its 4 MiB
/// cell, what the D3D12 host gives such a view: "a root view reads from its
/// address to its window's end", `shadow::WINDOW`) and the rest, named
/// weakly (`Engine::name_weak`: every page but those live texture sources
/// cover whole).
///
/// vk-cut-sparse-dup (12-08). Run 1712's census (`VICTORY_VK_SPARSE_DUP`):
/// of the sparse pool's 1,916 MB of backed pages lying wholly under live
/// texture sources (bytes on the card twice: the texture's own image, and the
/// raw page as a buffer), 1,539 MB were named by `root-srv-unknown` alone
/// (8,613 addresses, 308 shaders), each view named to its home's end, GiBs
/// over the textures placed after it. Cutting those views short at the first
/// texture past the cell (run 1715) took the sparse pool from ~3.9 to 1.85 GB
/// but turned the house dark (the 12-03 16 MiB cap did too): some shaders do
/// read buffer pages far past their address, between textures. A weak name
/// still backs every one of those pages; it leaves out only the texture
/// pages, which the title reads through the textures' images.
///
/// `VICTORY_VK_ROOT_SRV_WEAK=0` names it all strongly, as before.
fn unknown_srv_split(named: Range) -> (Range, Option<Range>) {
    const CELL: u64 = 4 << 20;
    let cell_end = (named.start | (CELL - 1)).saturating_add(1);
    if named.end <= cell_end {
        return (named, None);
    }
    (
        Range {
            start: named.start,
            end: cell_end,
        },
        Some(Range {
            start: cell_end,
            end: named.end,
        }),
    )
}

/// `VICTORY_VK_ROOT_SRV_WEAK` (on; `=0` off): [`unknown_srv_split`].
fn root_srv_weak() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_ROOT_SRV_WEAK").as_deref() != Ok("0"))
}

/// `VICTORY_VK_ROOT_BY_BUFFER` (on; `=0` off): a root view is named and
/// claimed up to its title buffer's end.
fn root_by_buffer() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_ROOT_BY_BUFFER").as_deref() != Ok("0"))
}

/// `VICTORY_VK_ROOT_UAV_UNKNOWN`: 0 `claim` (default), 1 `noclaim`, 2 `null`.
fn root_uav_unknown() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(
        || match std::env::var("VICTORY_VK_ROOT_UAV_UNKNOWN").as_deref() {
            Ok("noclaim") => 1,
            Ok("null") => 2,
            _ => 0,
        },
    )
}

/// `VICTORY_VK_ROOT_UAV_MB`: the most of a root UAV claimed as written
/// (unlimited when unset).
fn root_uav_cap() -> u64 {
    static CAP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("VICTORY_VK_ROOT_UAV_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(u64::MAX, |mb| mb << 20)
    })
}

// ---- pipelines --------------------------------------------------------

/// `VICTORY_VK_TIMEOUT_FAILS=1`: a pipeline that does not come within the
/// ticket limit fails the whole recording, as before 12-12 (its list is
/// skipped at Execute). Off by default: a failed list drops its fence
/// writes with it, and the title then waits for a value that never comes
/// (`pipeline::vk_warm`'s notes, runs 1236-1239: the cold-start hang). The
/// draw or dispatch is skipped instead (one missing draw, or a dispatch's
/// output unwritten for a frame) and the recording goes on. Only a wait
/// past the ticket limit (8 s) gets here: a warm run never does.
fn timeout_fails() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_TIMEOUT_FAILS").is_ok_and(|v| v.trim() == "1"))
}

/// A pipeline past the ticket limit: its draw or dispatch is skipped and
/// the recording goes on (see [`timeout_fails`]); counted with the draws
/// whose pipeline is not made yet, said each time (rare: 8 s waits).
fn timed_out(why: &str) {
    tracing::warn!(
        %why,
        "vk: a pipeline did not come in time: its draw or dispatch is skipped, the list (and its fence writes) kept"
    );
    skip(
        Skip::NotReady,
        "its pipeline did not come within the ticket limit",
    );
}

/// Why a ticket gave no pipeline.
enum Wait {
    /// Not made within the thread's wait budget: the draw is skipped, the
    /// recording goes on.
    Busy,
    /// The pool made none: the pipeline is refused.
    Failed(String),
    /// It did not come in time: the recording fails.
    TimedOut(String),
}

/// The pipeline of `ticket`, waited for up to [`TICKET_LIMIT`] and within
/// the thread's [`WaitBudget`].
fn wait_ticket(b: &Backend, ticket: Ticket) -> Result<Pipeline, Wait> {
    wait_ticket_kind(b, ticket, false)
}

/// Whether draws and dispatches wait until their pipeline finishes compiling
/// instead of skipping (`Skip::NotReady`).
///
/// Default: **off** (`false`), so normal play uses async pipeline compilation
/// with `VICTORY_VK_GFX_WAIT_MS` (50 ms default) / `VICTORY_VK_WAIT_BUDGET_S`
/// and loading screens do not freeze. Explicit wait switches
/// (`WAIT_PIPELINES`, `LARP_WAIT_PIPELINES`, `VICTORY_WAIT_PIPELINES`) take
/// precedence when set (`0` opts into skipping, any other non-empty value
/// waits); otherwise `VICTORY_ASYNC_PIPELINES=0` enables unbounded waits (what
/// the benchmark kit sets).
fn wait_pipelines_from(get: impl Fn(&str) -> Option<String>) -> bool {
    const WAIT_NAMES: [&str; 3] = [
        "WAIT_PIPELINES",
        "LARP_WAIT_PIPELINES",
        "VICTORY_WAIT_PIPELINES",
    ];
    for name in WAIT_NAMES {
        if let Some(v) = get(name) {
            let t = v.trim();
            if !t.is_empty() {
                return t != "0";
            }
        }
    }
    if let Some(v) = get("VICTORY_ASYNC_PIPELINES") {
        let t = v.trim();
        if !t.is_empty() {
            return t == "0";
        }
    }
    false
}

fn wait_pipelines_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| wait_pipelines_from(|k| std::env::var(k).ok()))
}

/// `VICTORY_VK_GFX_WAIT_MS=n` (main 12-03, run 1182): when async pipelines are
/// active (`wait_pipelines_on() == false`), a graphics draw waits at most `n`
/// ms for its pipeline before skipping; unset defaults to 50 ms (the
/// production profile's value), and a non-number disables the per-draw cap.
fn gfx_wait_limit() -> Option<Duration> {
    static L: std::sync::OnceLock<Option<Duration>> = std::sync::OnceLock::new();
    *L.get_or_init(|| {
        std::env::var("VICTORY_VK_GFX_WAIT_MS")
            .map_or(Some(50), |v| v.trim().parse::<u64>().ok())
            .map(Duration::from_millis)
    })
}

fn wait_ticket_kind(b: &Backend, ticket: Ticket, graphics: bool) -> Result<Pipeline, Wait> {
    // H23: a pipeline already made is taken as the wait's first look takes
    // it, without the wait's clock reads and the thread's budget (a wait of
    // no time spends none of it; a window the clock would have rolled is
    // rolled by the next real wait just the same).
    if crate::vkpipe::rec_opt_on()
        && let Some(Ok(p)) = b.compile.get(ticket)
    {
        return Ok(p);
    }
    let start = Instant::now();
    if wait_pipelines_on() {
        return wait_ticket_for(b, ticket, start, None);
    }
    let mut budget = BUDGET.get().unwrap_or_else(|| WaitBudget::new(start));
    let mut limit = budget.allowed(start);
    let one = if graphics { gfx_wait_limit() } else { None };
    // A draw's pipeline is waited for in vain only once (`gfx_wait`).
    let once = one.filter(|_| gfx_wait::on());
    if let Some(one) = once {
        if b.compile.gave_up(ticket) && b.compile.get(ticket).is_none() {
            return Err(Wait::Busy);
        }
        limit = limit.min(gfx_wait::allowed(b.compile.frame(), one));
    } else if let Some(one) = one {
        limit = limit.min(one);
    }
    let r = wait_ticket_for(b, ticket, start, Some(limit));
    budget.spend(start.elapsed());
    BUDGET.set(Some(budget));
    if let Some(one) = once
        && gfx_wait::waited(limit >= one, !matches!(r, Err(Wait::Busy)))
    {
        b.compile.give_up(ticket);
    }
    r
}

fn wait_ticket_for(
    b: &Backend,
    ticket: Ticket,
    start: Instant,
    limit: Option<Duration>,
) -> Result<Pipeline, Wait> {
    let mut waited = false;
    // Where the hurried ticket stood in the queue (main 12-02: a wait over
    // 1 s is logged with it, to judge hurrying against deferring the draw).
    let mut place = None;
    let mut said = false;
    loop {
        match b.compile.get(ticket) {
            Some(Ok(p)) => {
                if waited {
                    let us = start.elapsed().as_micros() as u64;
                    count(C::Waits, 1);
                    count_longest(us);
                    if said {
                        tracing::warn!(
                            ticket = ticket.0,
                            queued_at = ?place,
                            ms = us / 1000,
                            "vk: a recording's pipeline came after a long wait"
                        );
                    }
                }
                return Ok(p);
            }
            Some(Err(e)) => return Err(Wait::Failed(e.to_string())),
            None => {
                if !waited {
                    // Ahead of the title's boot-time pipelines (run 1114).
                    place = b.compile.hurry(ticket);
                }
                waited = true;
                if !said && start.elapsed() >= Duration::from_secs(1) {
                    said = true;
                    tracing::warn!(
                        ticket = ticket.0,
                        queued_at = ?place,
                        "vk: a recording has waited 1 s for a pipeline (a title thread)"
                    );
                }
                if let Some(limit) = limit {
                    if limit < ticket_limit() && start.elapsed() >= limit {
                        // The thread's budget, not the ticket's limit: the draw
                        // goes, the recording stays (the job stays hurried).
                        return Err(Wait::Busy);
                    }
                    if start.elapsed() >= ticket_limit() {
                        count(C::Waits, 1);
                        count_longest(start.elapsed().as_micros() as u64);
                        return Err(Wait::TimedOut(format!(
                            "no pipeline for ticket {} after {:?}",
                            ticket.0,
                            ticket_limit()
                        )));
                    }
                }
                // W39-2: woken by any publish (`VICTORY_VK_PIPE_HURRY_ALL`);
                // `=0`, a plain sleep. The recording sees only this draw's
                // pipeline: the list's later ones were queued when they
                // were made, and each is hurried when its draw comes.
                if victory_vk::shader::pipeline::hurry_all_on() {
                    b.compile.park(Duration::from_micros(200));
                } else {
                    std::thread::sleep(Duration::from_micros(200));
                }
            }
        }
    }
}

// ---- Execute ----------------------------------------------------------

/// `ExecuteCommandLists[X]` on a queue of `kind`: each list's recording goes
/// to the submitter, in the title's order. A list that has none (made before
/// the backend, still open, failed, or named again) is skipped and counted.
pub(crate) fn take_for_execute(lists: &[This]) -> (Vec<Executable>, Vec<Arc<ListKeep>>) {
    let mut recs = Vec::new();
    let mut holds: Vec<Arc<ListKeep>> = Vec::new();
    for &list in lists {
        if list.is_null() {
            continue;
        }
        let Some(mut side) = crate::list::vk_side(list) else {
            count(C::NotVk, 1);
            continue;
        };
        match side.take() {
            Take::Ready(e, again, h) => {
                if again {
                    count(C::Twice, 1);
                }
                recs.push(e);
                holds.push(h);
            }
            Take::Gone => count(C::NotClosed, 1),
            Take::NotClosed => {
                count(C::NotClosed, 1);
                say_once(&OPEN_SAID, "a list executed while still open is skipped");
            }
            Take::Failed(why) => {
                count(C::FailedLists, 1);
                tracing::warn!(%why, "vk: a list whose recording failed is skipped");
            }
        }
    }
    (recs, holds)
}

/// Monotonic non-zero id for each title `ExecuteCommandLists` call, used by
/// `victory_vk::submit::MergeBar::Ecl` to skip full-GPU merge barriers
/// between lists submitted in the same `ExecuteCommandLists` call.
pub(crate) fn next_ecl_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Relaxed)
}

pub(crate) fn execute_taken(
    b: &'static Backend,
    kind: QueueKind,
    recs: Vec<(Executable, u64)>,
    holds: Vec<Arc<ListKeep>>,
    frame: u32,
) {
    let _ = execute_taken_then_signal(b, kind, recs, holds, frame, &[]);
}

/// H18b-B (`victory_vk::submit::flush_single_pump`): [`execute_taken`], then
/// the title's queue `Signal`s `signals` on `kind` behind the lists, given
/// to the submitter in the same call (one pump:
/// `Submitter::execute_batches_then_signal`; signals alone:
/// `Submitter::signal_title_fences`). Each signal's epoch, in order; `Err`
/// if the submitter refused them (said here).
pub(crate) fn execute_taken_then_signal(
    b: &'static Backend,
    kind: QueueKind,
    recs: Vec<(Executable, u64)>,
    holds: Vec<Arc<ListKeep>>,
    frame: u32,
    signals: &[(victory_vk::submit::FenceSlot, u64)],
) -> Result<Vec<victory_vk::submit::GpuEpoch>, ()> {
    if recs.is_empty() {
        if signals.is_empty() {
            return Ok(Vec::new());
        }
        return b.submit.signal_title_fences(kind, signals).map_err(|e| {
            tracing::error!(error = %e, signals = signals.len(), "vk: coalesced queue Signals failed");
        });
    }
    let n = recs.len() as u64;
    // Main 12-07: each list's alias-pool images claim their tiles in
    // submission order; one that takes tiles over is discarded ahead of the
    // list (`vk_alias_own`), in one prelude for the Execute where nothing
    // between moves them (`vk_alias_own::place`).
    let recs = if recs.len() == holds.len()
        && crate::vk_alias_own::on()
        && holds.iter().any(|k| !k.alias.is_empty())
    {
        with_alias_preludes(b, kind, recs, &holds)
    } else {
        recs
    };
    // r1z3: the recordings, for their watched calls (`watched_ran`).
    let seqs: Vec<u32> = recs.iter().map(|(e, _)| e.rec().seq).collect();
    // Each execution holds its list's `Executable` (and so its textures,
    // the P2b contract) until it has run.
    let r = match b
        .submit
        .execute_batches_then_signal(&b.dev, kind, recs, frame, signals)
    {
        Ok((epoch, sigs)) => {
            count(C::Executed, n);
            watched_ran(&seqs, epoch);
            // The images the lists recorded against retire (if a swap
            // replaced them) at the later of their `last` and the latest
            // epoch of any execution (WP-20b): `used_until` keeps the max, and
            // the last `Executable` clone drops once every execution passed.
            for h in holds.iter().flat_map(|l| l.held.iter()) {
                h.used_until(epoch);
            }
            for img in holds.iter().flat_map(|l| l.alias.items()) {
                img.used_until(epoch);
            }
            // Texture readbacks land once this execution has run
            // (`crate::vk_texback`).
            for backs in holds.iter().filter_map(|l| l.backs.as_ref()) {
                backs.executed(b, epoch);
            }
            Ok(sigs)
        }
        Err(e) => {
            count(C::SubmitErrors, 1);
            tracing::error!(
                error = %e,
                lists = n,
                signals = signals.len(),
                "vk: the submitter refused lists"
            );
            Err(())
        }
    };
    log_now();
    values::log_now();
    crate::vk_mempath::log_after_fill();
    r
}

/// The claims of `keep`'s alias-pool uses at this execution: the images
/// that took tiles over (to be discarded ahead of the list).
fn alias_claims(keep: &ListKeep) -> Vec<Arc<crate::vk_tex::TexImage>> {
    use crate::vk_alias_own as own;
    let claims = own::submit_claims(&keep.alias);
    let (hit, readers) = (claims.discard, claims.readers);
    // Readers after a takeover go private (claimed before: one never
    // claimed read nothing of its own). Before the first claims below.
    for img in readers {
        if img.alias().is_some_and(own::ever_claimed) {
            own::queue_private(img.id.0);
        }
    }
    let hit: Vec<Arc<crate::vk_tex::TexImage>> = hit
        .into_iter()
        .filter(|img| img.alias().is_some())
        .cloned()
        .collect();
    let firsts = hit
        .iter()
        .filter(|img| img.alias().is_some_and(own::first_claim))
        .count();
    own::STATS[own::FIRST].fetch_add(firsts as u64, Relaxed);
    hit
}

/// `recs` with the takeover discards of their lists' claims (made list by
/// list in submission order) in preludes of ours: one ahead of the first
/// list that has any, carrying every later list's whose tiles no list in
/// between touched; another only where a list's discards meet a tile
/// touched since (`vk_alias_own::place`; `VICTORY_VK_ALIAS_PRELUDE_BATCH=0`:
/// one ahead of each such list, as before).
fn alias_preludes_placed(
    takes: &[Vec<Arc<crate::vk_tex::TexImage>>],
    holds: &[Arc<ListKeep>],
) -> Vec<usize> {
    if !crate::vk_alias_own::batch_on() {
        return takes
            .iter()
            .enumerate()
            .map(|(i, t)| if t.is_empty() { usize::MAX } else { i })
            .collect();
    }
    let slots: Vec<Vec<u32>> = takes
        .iter()
        .map(|t| {
            t.iter()
                .filter_map(|img| img.alias().map(|a| a.slot))
                .collect()
        })
        .collect();
    crate::vk_alias_own::place_live(&slots, |i, bits| {
        let k = &holds[i];
        bits.or(k.alias.used_bits());
        // Reads too, as far as they are known (the textures the list holds:
        // targets, copy operands, resources its barriers name). Sampled
        // reads are not held, which is why this placement is off by
        // default (`vk_alias_own::batch_on`).
        for h in k.held.iter() {
            if let Some(a) = h.snap.alias() {
                bits.set(a.slot);
            }
        }
    })
}

fn with_alias_preludes(
    b: &'static Backend,
    kind: QueueKind,
    recs: Vec<(Executable, u64)>,
    holds: &[Arc<ListKeep>],
) -> Vec<(Executable, u64)> {
    let takes: Vec<Vec<Arc<crate::vk_tex::TexImage>>> = holds
        .iter()
        .map(|k| {
            if k.alias.is_empty() {
                Vec::new()
            } else {
                alias_claims(k)
            }
        })
        .collect();
    crate::vk_alias_own::log_now();
    crate::vk_alias_own::log_opt_now();
    if takes.iter().all(Vec::is_empty) {
        return recs;
    }
    let at = alias_preludes_placed(&takes, holds);
    let mut out = Vec::with_capacity(recs.len() + 1);
    let mut preludes = 0;
    for (i, pair) in recs.into_iter().enumerate() {
        if at[i] == i {
            let group: Vec<usize> = (i..takes.len()).filter(|&j| at[j] == i).collect();
            if let Some(pre) = alias_prelude(b, kind, &takes, &group, holds) {
                out.push((pre, 0));
                preludes += 1;
            }
        }
        out.push(pair);
    }
    crate::vk_alias_own::note_execute_preludes(preludes);
    out
}

/// A recording of ours that discards (`UNDEFINED -> GENERAL`) the images the
/// lists `group` (the first is the list it runs ahead of) took tiles over
/// with, to run ahead of `group[0]` on its queue. It holds those lists'
/// keeps until it has run.
fn alias_prelude(
    b: &'static Backend,
    kind: QueueKind,
    takes: &[Vec<Arc<crate::vk_tex::TexImage>>],
    group: &[usize],
    holds: &[Arc<ListKeep>],
) -> Option<Executable> {
    use crate::vk_alias_own as own;
    let take: Vec<(vk::Image, vk::ImageAspectFlags)> = group
        .iter()
        .flat_map(|&j| takes[j].iter())
        .filter_map(|img| img.alias().map(|a| (img.image, a.aspect)))
        .collect();
    if take.is_empty() {
        return None;
    }
    let clear: Vec<vk::Image> = group
        .iter()
        .flat_map(|&j| takes[j].iter())
        .filter(|img| img.alias().is_some() && own::hdr_zero_clear_format(img.desc.dxgi))
        .map(|img| img.image)
        .collect();
    own::STATS[own::AHEAD].fetch_add(take.len() as u64, Relaxed);
    let moved: usize = group.iter().skip(1).map(|&j| takes[j].len()).sum();
    own::STATS[own::MOVED].fetch_add(moved as u64, Relaxed);
    let keeps: Vec<Arc<ListKeep>> = group.iter().map(|&j| holds[j].clone()).collect();
    let heaps = b.heap.addrs(&b.samplers);
    let mut rec = match Recorder::begin_on(&b.dev, &b.arenas, &b.writer, heaps, kind) {
        Ok(r) => r,
        Err(e) => {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::error!(error = %e, "vk: an alias takeover discard cannot begin a recording");
            }
            return None;
        }
    };
    rec.alias_discard_images(&take);
    if !clear.is_empty() {
        rec.alias_clear_color_images(&clear);
    }
    match rec.finish() {
        Ok(r) => {
            own::STATS[own::PRELUDES].fetch_add(1, Relaxed);
            Some(b.submit.executable(r, Some(Box::new(keeps))))
        }
        Err(e) => {
            tracing::error!(error = %e, "vk: an alias takeover discard cannot finish");
            None
        }
    }
}

pub(crate) fn execute(b: &'static Backend, kind: QueueKind, lists: &[This]) {
    let (recs, holds) = take_for_execute(lists);
    let ecl_id = next_ecl_id();
    let paired = recs.into_iter().map(|e| (e, ecl_id)).collect();
    execute_taken(b, kind, paired, holds, crate::frame::current() as u32);
}

static OPEN_SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn say_once(flag: &std::sync::atomic::AtomicBool, what: &str) {
    if !flag.swap(true, Relaxed) {
        tracing::warn!("vk: {what} (said once)");
    }
}

#[cfg(test)]
mod tests {
    use std::sync::OnceLock;

    use victory_shader::HwStage;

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

    #[test]
    fn vk_cpu_root_cbvs_are_bound_on_16_bytes_for_the_aligned_load() {
        // H19: on 16 bytes as given; off them, `& !15` with the switch (the
        // shader's `Aligned 16` load), as given without it (`Aligned 4`).
        for at in [0u64, 0x10, 0x1_0000_0100, 0xFFFF_FFF0] {
            assert_eq!(root_cbv_at(at, true), at);
            assert_eq!(root_cbv_at(at, false), at);
        }
        let before = ROOT_CBV_OFF16.load(Relaxed);
        assert_eq!(root_cbv_at(0x1_0000_0104, true), 0x1_0000_0100);
        assert_eq!(root_cbv_at(0x1_0000_010C, true), 0x1_0000_0100);
        assert_eq!(root_cbv_at(0x1_0000_0104, false), 0x1_0000_0104);
        assert!(ROOT_CBV_OFF16.load(Relaxed) >= before + 3);
    }

    /// W40-2 `VICTORY_VK_TABLE_UAV_WRITE_SKIP`: a shader known to store to
    /// no buffer claims none of its table UAVs; one that stores, and one not
    /// translated (it may store), still claim; with the switch off every
    /// shader claims, as before.
    #[test]
    fn table_uav_write_skip_claims_only_shaders_that_may_store() {
        assert!(!table_uav_writes(Some(false), true), "non-storing: skipped");
        assert!(table_uav_writes(Some(true), true), "storing: claimed");
        assert!(table_uav_writes(None, true), "untranslated: claimed");
        for stores in [Some(false), Some(true), None] {
            assert!(table_uav_writes(stores, false), "=0: {stores:?} claimed");
        }
    }

    /// vk-cut-sparse-dup: an unknown root SRV is named strongly to its
    /// 4 MiB cell's end and weakly past it.
    #[test]
    fn unknown_root_srvs_are_weak_past_their_4_mib_cell() {
        let cell = 4u64 << 20;
        let a = 0x7_0000_0000u64 + 0x1000;
        let r = |s: u64, e: u64| Range { start: s, end: e };
        assert_eq!(
            unknown_srv_split(r(a, a + (1 << 30))),
            (
                r(a, 0x7_0000_0000 + cell),
                Some(r(0x7_0000_0000 + cell, a + (1 << 30)))
            )
        );
        // Within the cell: all strong.
        assert_eq!(unknown_srv_split(r(a, a + 0x800)), (r(a, a + 0x800), None));
        assert_eq!(
            unknown_srv_split(r(a, 0x7_0000_0000 + cell)),
            (r(a, 0x7_0000_0000 + cell), None)
        );
        // At a cell's start: the whole cell is strong.
        let b = 0x7_0000_0000u64;
        assert_eq!(
            unknown_srv_split(r(b, b + 2 * cell)),
            (r(b, b + cell), Some(r(b + cell, b + 2 * cell)))
        );
    }

    // --- fixtures ----------------------------------------------------------------------------

    // DXIL of two tiny compute shaders (SM 6.6), compiled once with the Windows SDK's dxc 1.9
    // (`-T cs_6_6 -E main`) from this source (ours, not a title's):
    //
    //   table: cbuffer UserData : register(b0, space0) { uint4 ud0; uint4 ud1; };
    //          RWByteAddressBuffer rootDst : register(u2, space1);
    //          [numthreads(64,1,1)] void main(uint3 t : SV_DispatchThreadID)
    //          { RWByteAddressBuffer tab = ResourceDescriptorHeap[ud1.x >> 5];
    //            tab.Store(t.x * 4, t.x * ud0.x + ud0.y);
    //            rootDst.Store(t.x * 4, ud0.z + t.x); }
    //   bias:  cbuffer UserData : register(b0, space0) { uint4 ud; };
    //          ByteAddressBuffer src : register(t3, space1);
    //          RWByteAddressBuffer dst : register(u2, space1);
    //          [numthreads(8,1,1)] void main(uint3 t : SV_DispatchThreadID)
    //          { dst.Store(t.x * 4, src.Load(ud.x + t.x * 4)); }
    //
    // The user data is the b0 of space 0, the root views the registers of space 1 by the title's
    // root slot (`table`: constants in slot 0, a table in slot 1, a UAV in slot 2; `bias`: an SRV
    // in slot 3 whose address bias is user data 0, a UAV in slot 2): the binding model of
    // `victory_vk::shader::layout`.
    /// 3504 bytes.
    const CS_TABLE: &str = "\
        445842433394c372457f1230c63e6b1b01d8958d01000000b00d0000070000003c0000004c0000005c0000006c000000\
        f40000002c0700004807000053464930080000000000000200000000495347310800000000000000080000004f534731\
        0800000000000000080000005053563080000000340000000000000000000000000000000000000000000000ffffffff\
        050000000000000000000000400000000100000001000000010000000200000018000000020000000000000000000000\
        000000000d00000000000000070000000100000002000000020000000b0000000000000008000000006d61696e000000\
        000000005354415430060000660005008c0100004458494c0601000010000000180600004243c0de210c000083010000\
        0b82200002000000130000000781239141c80449061032399201840c250508191e048b628014450242920b42a4103214\
        3808184b0a32528848901420434688a500193242e4480e909122c4504151818ce183e58a042946065118000008000000\
        1b8ce0ffffffff074002a80d84f0ffffffff03206d3086ffffffff1f0009a800491800000300000013826042204c0806\
        00000000892000003300000032224809206485049322a484049322e384a19014124c8a8c0b84a44c10782300250014e6\
        08c0a00c630c22730408997b86cb9fb08790fc1068868540c19923084a81c648895459c040638c318619c48e1a2e7fc2\
        1e42f2b98d2a5662f291db46c4186314c20d34e8dd365cfe843d84e4af84e4509140a491f310d184101212c628041a28\
        923c68b8fc097b08c95f0969439a0111630c530a34e8485407024e93a68812267f85376c22b461880849daa8a2202214\
        0cc2c308c470882b1151074c0012b4a63d47000a00000000131472c08774608736688779680372c0870daf500e6dd00e\
        7a500e6d000f7a300772a0077320076d900e71a0077320076d900e78a0077320076d900e7160077a300772d006e93007\
        72a0077320076d900e7640077a600774d006e6100776a0077320076d600e7320077a300772d006e6600774a007764007\
        6de00e78a0077160077a300772a007764007439e0008000000000000000000863c04100001000000000000000c791420\
        00020000000000000018f2304000080000000000000030e4798000180000000000000060c82301011000000000000000\
        c090a702022000000000000000802c1010000000321e981419114c908c092647c604431a25500c2300455016055406e5\
        500a25511a8550200518502c9446006a807a8102020222d09e01203e0340790600000000791800006b0000001a034c90\
        460213448f0c6feced4d0c24c625c745c60646c625e606044526864c06c7ec46e6266543104c1086638230201b848198\
        200cc906c130288ccd6d1810829820641b0fb9b7373aa239ba09c2a04c1086658290581b1643590666681cc7013604cf\
        0481d38854cd95c91185d1854d10066603624492610c13b021a0361000540113842de35047063341189a09c2e04c1086\
        678230401384e49a200cd10461903628049619dac675dec7a18e2c6682304c1b14220c3231d036aef3be0dc3040663b0\
        61302e32982008c00660c3609cc1196c08d060c33098411a90680b4b739b2074d80461a0360c6d300c1b08830d3e37d8\
        5098c11a00d61bb048739ba39b9b200c15893437ba39267465785f73746f72652cead2dce8e636207120077390d10153\
        074c153636bb369734b23237ba294150850ccfc5ae4c6e2eedcd6d4a403421c373b10b63b32b939b121875c8f05ce6d0\
        c2c8cae49adec8cad8a6044819323c17b9b2b9b73ab9b1b2b9294155890ccf852e0fae2cc8cded8d2e8c2eedcd6d6e8a\
        40066950870ccfa5cc8d4e2e0fea2dcd8d6e6e4af0065dc8f05cc6deeadce8cae4e6a60475000000791800004c000000\
        3308801cc4e11c6614013d88433884c38c4280077978077398710ce6000fed100ef4800e330c421ec2c11dcea11c6630\
        053d88433884831bcc033dc8433d8c033dcc788c7470077b08077948877070077a700376788770208719cc110eec900e\
        e1300f6e300fe3f00ef0500e3310c41dde211cd8211dc2611e6630893bbc833bd04339b4033cbc833c84033bccf01476\
        60077b680737688772680737808770908770600776280776f8057678877780875f08877118877298877998812ceef00e\
        eee00ef5c00eec300362c8a11ce4a11ccca11ce4a11cdc611cca211cc4811dca6106d6904339c84339984339c84339b8\
        c33894433888033b94c32fbc833cfc823bd4033bb0c30cc421077c70037a288776808719d1430ef8e006e4200ee7e006\
        f6100ef2c00ee1900fef500ff4000000712000002000000056400d97ef3c3ed034ce044c440834c34218c1365cbef3f8\
        4240150511950e3094840108988fdcb61974c3e53b8f2f4404301121d00c0bf1450eb321cd8034860968c3e53b8f2f44\
        04301121d00c0bf1450e1312c06303d870f9cee34780b551454144ece444848fdcb60548c3e53b8f3f1d11010ce2e023\
        b76d000403200d0000000000484153481400000000000000efb4670eb3ac8fe4f68e48a4aa0e1eaf4458494c60060000\
        66000500980100004458494c0601000010000000480600004243c0de210c00008f0100000b8220000200000013000000\
        0781239141c80449061032399201840c250508191e048b628014450242920b42a41032143808184b0a32528848901420\
        434688a500193242e4480e909122c4504151818ce183e58a0429460651180000080000001b8ce0ffffffff074002a80d\
        84f0ffffffff03206d3086ffffffff1f0009a800491800000300000013826042204c0806000000008920000033000000\
        32224809206485049322a484049322e384a19014124c8a8c0b84a44c10782300250014e608c0a00c630c22730408997b\
        86cb9fb08790fc1068868540c19923084a81c648895459c040638c318619c48e1a2e7fc21e42f2b98d2a5662f291db46\
        c4186314c20d34e8dd365cfe843d84e4af84e4509140a491f310d184101212c628041a28923c68b8fc097b08c95f0969\
        439a0111630c530a34e8485407024e93a68812267f85376c22b461880849daa8a22022140cc2c308c470882b1151074c\
        0012b4a63d47000a00000000131472c08774608736688779680372c0870daf500e6dd00e7a500e6d000f7a300772a007\
        7320076d900e71a0077320076d900e78a0077320076d900e7160077a300772d006e9300772a0077320076d900e764007\
        7a600774d006e6100776a0077320076d600e7320077a300772d006e6600774a0077640076de00e78a0077160077a3007\
        72a007764007439e0000000000000000000000863c04100001000000000000000c79142000020000000000000018f230\
        4000080000000000000030e4798000180000000000000060c82301011000000000000000c090a7020220000000000000\
        00802c100c000000321e981419114c908c092647c604431a25500c253102500465514085508001944600a81728202020\
        02f11900ca330000791800003d0000001a034c90460213448f0c6feced4d0c24c625c745c60646c625e606044526864c\
        06c7ec46e6266543104c1086638230201b848198200cc9066130288ccd6d18108298200cca04219b084c108665823030\
        138404dab0280b333483f33c0fb0218026089c3441189a0d8822318a324cc08680da400051054c100480445b589adb04\
        a18b2608833341189e0dc3360c1b0825d3b80dc585015657858dcdaecd258daccc8d6e4a105421c373b12b939b4b7b73\
        9b12104dc8f05cecc2d8eccae4a604461d323c9739b430b232b9a637b232b6290152860ccf45ae6ceead4e6eac6c6e4a\
        50d521c3732973a393cb837a4b73a39b9b127400791800004c0000003308801cc4e11c6614013d88433884c38c428007\
        7978077398710ce6000fed100ef4800e330c421ec2c11dcea11c6630053d88433884831bcc033dc8433d8c033dcc788c\
        7470077b08077948877070077a700376788770208719cc110eec900ee1300f6e300fe3f00ef0500e3310c41dde211cd8\
        211dc2611e6630893bbc833bd04339b4033cbc833c84033bccf0147660077b6807376887726807378087709087706007\
        76280776f8057678877780875f08877118877298877998812ceef00eeee00ef5c00eec300362c8a11ce4a11ccca11ce4\
        a11cdc611cca211cc4811dca6106d6904339c84339984339c84339b8c33894433888033b94c32fbc833cfc823bd4033b\
        b0c30cc421077c70037a288776808719d1430ef8e006e4200ee7e006f6100ef2c00ee1900fef500ff400000071200000\
        2000000056400d97ef3c3ed034ce044c440834c34218c1365cbef3f84240150511950e3094840108988fdcb61974c3e5\
        3b8f2f4404301121d00c0bf1450eb321cd8034860968c3e53b8f2f4404301121d00c0bf1450e1312c06303d870f9cee3\
        4780b551454144ece444848fdcb60548c3e53b8f3f1d11010ce2e023b76d000403200d00612000003c0000001304412c\
        100000000c0000003466000a76a0ec4a76a030054aa374034aa16807ca12884c091401c539844e9943c81aa27310cb72\
        7873108aa27c000023060800826050798d9051230608008260507d8eb055230607008260208541141423060600826040\
        9841d38d181c000882c14306921006a3090150c183230608008260a0a4c1136cdb88c10180201848677005cc88c10180\
        20183c69701d63309a10001520329a3004250450cb19dc8881038020183070b01dc1277cdf5795c188c1018020183c6f\
        d03569309a1008153830627000200806521c8481648d18380008820143075f508c813006633006591a20000000000000\
    ";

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

    // --- pure helpers (CPU) ------------------------------------------------------------------

    // P5, vk-lead 12-02: the user-data words of a stage as `draw::State::bind` computes
    // them: a table is its byte offset in the heap that holds it (0 and a count when it lies in
    // none), constants are their dwords, an argument the title did not set is 0 and counted,
    // `ViewBias` is the root view's address & 15, a buffer-view address is the title address of
    // the view at that table entry (low and high halves), and a shader that finds title memory
    // by address is refused.
    #[test]
    fn vk_cpu_user_words_follow_the_title_roots() {
        let heap = |h: u64| (0x1000..0x9000).contains(&h).then_some(0x1000);
        let roots = [
            Root::Constants(vec![7, 8, 9]),
            Root::Table(0x1140),
            Root::View(0x2_0000_0014),
            Root::Table(0xdead_0000),
            Root::None,
        ];
        let entry = |at: u64| (at == 0x1140 + 3 * 4).then_some(0x1_2345_6780);
        let data = [
            user(0, 0, RootType::Constants, 0),
            user(1, 0, RootType::Constants, 2),
            user(2, 1, RootType::Table, 0),
            user(3, 2, RootType::Other(USER_VIEW_BIAS), 0),
            user(4, 1, RootType::Other(USER_VIEW_ADDRESS), 3),
            user(5, 1, RootType::Other(USER_VIEW_ADDRESS + 1), 3),
            // A table outside the bound heaps, an argument not set, a constant past the end.
            user(6, 3, RootType::Table, 0),
            user(7, 4, RootType::Constants, 0),
            user(8, 0, RootType::Constants, 5),
            // A host value this build does not know.
            user(9, 0, RootType::Other(0x1ff), 0),
        ];
        let w = user_words(&data, 12, &roots, heap, entry, None).expect("no memory path");
        assert_eq!(
            w.words,
            [7, 9, 0x140, 4, 0x2345_6780, 1, 0, 0, 0, 0, 0, 0],
            "constants, a table's offset in its heap, the view's bias, its address halves"
        );
        assert_eq!(
            (w.unset, w.outside, w.no_address, w.unknown),
            (1, 1, 0, 1),
            "one argument not set, one table outside the heaps, one host value unknown"
        );
        // A buffer view that is not there reads 0 and is counted.
        let none = |_: u64| None;
        let w = user_words(
            &[user(0, 1, RootType::Other(USER_VIEW_ADDRESS), 0)],
            4,
            &roots,
            heap,
            none,
            None,
        )
        .expect("no memory path");
        assert_eq!((w.words[0], w.no_address), (0, 1));
        // The memory directory's base: the path's base slot when it is bound
        // (vk-lead 12-03), else the call is skipped for the memory path.
        assert_eq!(
            user_words(
                &[user(0, 0, RootType::Other(USER_MEMORY_BASE), 0)],
                4,
                &roots,
                heap,
                none,
                None
            ),
            Err(Skip::MemoryPath)
        );
        let w = user_words(
            &[user(2, 0, RootType::Other(USER_MEMORY_BASE), 0)],
            4,
            &roots,
            heap,
            none,
            Some(1_245_184),
        )
        .expect("the path is bound");
        assert_eq!(w.words, [0, 0, 1_245_184, 0]);
    }

    // The words live on the stack up to 64 and in a Vec past that, the same either way.
    #[test]
    fn vk_cpu_user_words_past_the_inline_64_read_the_same() {
        let roots = [Root::Constants((0..80).collect())];
        let heap = |_: u64| None;
        let none = |_: u64| None;
        for len in [0usize, 1, 63, 64, 65, 80] {
            let data: Vec<UserData> = (0..len as u32)
                .map(|i| user(i, 0, RootType::Constants, i))
                .collect();
            let w = user_words(&data, len, &roots, heap, none, None).expect("no memory path");
            let want: Vec<u32> = (0..len as u32).collect();
            assert_eq!(&*w.words, &want[..], "{len} words");
            let mut copy = w.words.clone();
            if len > 0 {
                copy[len - 1] = 7;
                assert_ne!(copy, w.words, "{len} words: a change is seen");
            }
            assert_eq!(format!("{:?}", w.words), format!("{want:?}"));
        }
    }

    // P5, vk-lead 12-02: a root view is named to the recorder by its place among the stage's
    // root views (`RootLayout::root_views`, ordered by register then kind), not by its root slot.
    #[test]
    fn vk_cpu_a_draw_is_watched_if_any_of_its_stages_is_and_the_ring_keeps_the_last() {
        // r1q (run 1133: the watch looked at dispatches only, and the faulting shader was a
        // pixel shader): a draw is watched when any stage's hash is listed, in any case.
        let w = watch_list(" D126BCAE5D5D8D26 ,17af15c4015cb4b6,,");
        assert_eq!(w, ["d126bcae5d5d8d26", "17af15c4015cb4b6"]);
        assert!(watched_in(&w, &["089d6271be6650ef", "d126bcae5d5d8d26"]));
        assert!(!watched_in(&w, &["089d6271be6650ef"]));
        assert!(!watched_in(&[], &["d126bcae5d5d8d26"]));
        let call = |key: &str, i: usize| Watched {
            key: key.into(),
            text: format!("{key} {i}"),
            tables: vec![],
            t1: None,
            frame: 0,
            t2_said: false,
            call: i as u64,
            snap: None,
            seq: 0,
            ran: None,
            vsnaps: vec![],
        };
        let mut q = std::collections::VecDeque::new();
        for i in 0..(WATCHED_KEPT + 3) {
            push_watched(&mut q, call("d126", i));
        }
        assert_eq!(q.len(), WATCHED_KEPT);
        assert_eq!(q.front().map(|w| w.text.as_str()), Some("d126 3"));
        assert_eq!(tables_state(&[]), "");
        assert_eq!(
            watch_key(&w, &["089d6271be6650ef", "D126BCAE5D5D8D26"]).as_deref(),
            Some("d126bcae5d5d8d26")
        );
    }

    #[test]
    fn vk_cpu_words_near_a_fault_address_are_named_with_their_offsets() {
        // r1t (main 12-03): a root view's memory is searched for a pointer that lands near a
        // fault range (16 MiB either side); zero never matches.
        let ranges = [
            (1, 0x8198_0000u64, 0x8198_1000u64),
            (0, 0xd713_b000, 0xd713_c000),
        ];
        let words: [u64; 6] = [
            0,
            0x8198_0040,
            0x1234,
            0x8098_0000,
            0xd800_0000,
            0x7198_0000,
        ];
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(
            near_fault(&bytes, &ranges),
            [(8, 0x8198_0040), (24, 0x8098_0000), (32, 0xd800_0000)]
        );
        assert!(near_fault(&[0; 64], &ranges).is_empty());
    }

    #[test]
    fn vk_cpu_a_frequent_watched_draw_does_not_push_out_a_rare_dispatch() {
        // r1t (runs 1139/1140): with one ring of 6 for every watched shader, the frequent
        // d126 draws after 89d08e5's one dispatch would push it out before the loss is seen.
        // Each listed hash keeps its own last WATCHED_KEPT calls.
        let call = |key: &str, i: usize| Watched {
            key: key.into(),
            text: format!("{key} {i}"),
            tables: vec![],
            t1: None,
            frame: 0,
            t2_said: false,
            call: i as u64,
            snap: None,
            seq: 0,
            ran: None,
            vsnaps: vec![],
        };
        let mut q = std::collections::VecDeque::new();
        push_watched(&mut q, call("89d08e561897d4e5", 0));
        for i in 0..50 {
            push_watched(&mut q, call("d126bcae5d5d8d26", i));
        }
        let texts: Vec<&str> = q.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts.len(), WATCHED_KEPT + 1);
        assert_eq!(texts[0], "89d08e561897d4e5 0");
        assert_eq!(texts[WATCHED_KEPT], "d126bcae5d5d8d26 49");
    }

    #[test]
    fn vk_cpu_a_title_threads_waits_stay_within_its_budget() {
        // vk-lead 12-02 (run 1119): a thread may wait wait_budget() per WAIT_WINDOW in all;
        // a new window gives the budget back.
        let t0 = Instant::now();
        let budget = wait_budget();
        let mut b = WaitBudget::new(t0);
        assert_eq!(b.allowed(t0), budget);
        b.spend(budget - Duration::from_millis(500));
        assert_eq!(
            b.allowed(t0 + Duration::from_secs(3)),
            Duration::from_millis(500)
        );
        b.spend(Duration::from_millis(700));
        assert_eq!(
            b.allowed(t0 + Duration::from_secs(4)),
            Duration::ZERO,
            "spent"
        );
        assert_eq!(b.allowed(t0 + WAIT_WINDOW), budget, "a new window");
        assert!(
            budget * 3 < Duration::from_secs(30),
            "far inside the title's watchdog"
        );
    }

    #[test]
    fn vk_cpu_view_index_is_the_place_among_the_root_views() {
        let layout = RootLayout::for_title(&[1], &[3, 5], &[2], 4, true);
        assert_eq!(view_index(&layout, 1, RootViewKind::Cbv), Some(0));
        assert_eq!(view_index(&layout, 2, RootViewKind::Uav), Some(1));
        assert_eq!(view_index(&layout, 3, RootViewKind::Srv), Some(2));
        assert_eq!(view_index(&layout, 5, RootViewKind::Srv), Some(3));
        assert_eq!(
            view_index(&layout, 2, RootViewKind::Srv),
            None,
            "wrong kind"
        );
        assert_eq!(
            view_index(&layout, 9, RootViewKind::Uav),
            None,
            "not a view"
        );
    }

    // P5, vk-lead 12-02: the host-owned root views a shader may read: the strides table is ours
    // to give; the memory directory (and the fault notes) are the path vk does not support yet
    // and skip the draw as such; the other options of the D3D12 host (records, rows) are
    // skipped as host views.
    #[test]
    fn vk_cpu_host_owned_root_views_are_given_or_skipped() {
        use victory_shader::emit::{SLOT_FAULTS, SLOT_MEMORY, SLOT_RECORDS};
        let with = |srvs: Vec<u8>, uavs: Vec<u8>| host_shader(Vec::new(), Vec::new(), srvs, uavs);
        assert_eq!(
            host_views(&with(vec![3, SLOT_STRIDES], vec![2]), false),
            Ok(())
        );
        assert_eq!(
            host_views(&with(vec![SLOT_STRIDES, SLOT_MEMORY], vec![]), false),
            Err(Skip::MemoryPath)
        );
        assert_eq!(
            host_views(&with(vec![], vec![SLOT_FAULTS]), false),
            Err(Skip::MemoryPath)
        );
        // vk-lead 12-03: with the memory path bound, its slots are given.
        assert_eq!(
            host_views(
                &with(vec![SLOT_STRIDES, SLOT_MEMORY], vec![SLOT_FAULTS]),
                true
            ),
            Ok(())
        );
        assert!(uses_memory(&with(vec![SLOT_MEMORY], vec![])));
        assert!(!uses_memory(&with(vec![SLOT_STRIDES], vec![2])));
        assert_eq!(
            host_views(&with(vec![SLOT_RECORDS], vec![]), true),
            Err(Skip::HostView)
        );
    }

    // --- under vk, on the card ---------------------------------------------------------------

    /// Runs the test in a child with the vk backend (latched once per
    /// process). `true` in the child, where the test does its work. Run
    /// through `gpu-test.sh` (it sets `VICTORY_GPU_LOCK`, which the child
    /// inherits).
    fn in_vk(name: &str) -> bool {
        if crate::backend::selected() == crate::backend::Backend::Vk {
            return true;
        }
        crate::test_child::run_in_child(
            "vklist",
            &["vklist::tests::gpu_vk_"],
            &[("VICTORY_BACKEND", "vk"), ("VICTORY_VK_VVL", "1")],
            &format!("{name}: the backend is chosen once per process"),
        );
        false
    }

    /// In the child: the vk backend exists, and the arena glue is attached.
    // vk-lead 12-02 (rung 1, run 1114): the vk backend gives the translator its host wave (the
    // card's widest subgroup), as the D3D12 host does at its device; it was 0 under vk, so console
    // wave64 compute programs never got their 32-lane forms. Fails on the code before (0).
    #[test]
    fn gpu_vk_the_backend_gives_the_translator_its_host_wave() {
        if !in_vk("gpu_vk_the_backend_gives_the_translator_its_host_wave") {
            return;
        }
        backend();
        let lanes = crate::backend::HOST_MAX_WAVE.load(std::sync::atomic::Ordering::Relaxed);
        assert!(lanes == 32 || lanes == 64, "host wave {lanes}");
    }

    fn backend() -> &'static Backend {
        crate::vk_arenas::register();
        crate::backend::vk().expect("the vk backend is made in the child")
    }

    fn vvl_clean() {
        let (errors, _warnings, first) = victory_vk::device::take_messages();
        assert_eq!(errors, 0, "validation errors: {first:?}");
    }

    /// 32 MiB of write-watched title memory, a class A reservation the card
    /// imports when it first names an address in it. Never freed.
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

    /// 32 MiB of write-watched class A title memory at a title address below 128 GiB, where
    /// the memory directory reaches (`title` is a host address above 2^40, which a 40-bit
    /// address cannot name). Made as `title` makes its region, at the first free hint from
    /// 64 GiB up. Never freed.
    fn low_title() -> usize {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        static AT: OnceLock<usize> = OnceLock::new();
        *AT.get_or_init(|| {
            backend();
            const MEM_WRITE_WATCH: u32 = 0x0020_0000;
            const LEN: usize = 32 * MIB;
            const LIMIT: u64 = 1 << 37;
            let mut hint = 1u64 << 36;
            loop {
                assert!(
                    hint + (LEN as u64) <= LIMIT,
                    "no free title address below 128 GiB"
                );
                // SAFETY: a new region at a hint address, `LEN` bytes, read-write; the pointer
                // is checked for null before any use.
                let p = unsafe {
                    VirtualAlloc(
                        hint as *const _,
                        LEN,
                        MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                        PAGE_READWRITE,
                    )
                };
                if !p.is_null() {
                    let at = p as usize;
                    // Class A: cached private memory, reserved and committed at once.
                    crate::vk_arenas::on_reserved(at, LEN, 0x2004, 0x3000);
                    crate::vk_arenas::on_committed(at, LEN);
                    return at;
                }
                hint += 64 * MIB as u64;
            }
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

    /// A descriptor heap of the title (shader-visible views placed in title memory).
    struct TitleHeap {
        this: This,
        start: u64,
    }

    impl TitleHeap {
        fn handle(&self, i: u32) -> u64 {
            self.start + u64::from(i) * 32
        }
    }

    impl Drop for TitleHeap {
        fn drop(&mut self) {
            release(self.this);
        }
    }

    /// `CreateDescriptorHeap` through the device's table: `count` shader-visible views placed
    /// at `at`.
    fn make_heap(count: u32, at: usize) -> TitleHeap {
        #[repr(C)]
        struct Extended {
            kind: u32,
            count: u32,
            flags: u32,
            nodes: u32,
            address: u64,
            size: u64,
        }
        let d = Extended {
            kind: 0,
            count,
            flags: 1,
            nodes: 0,
            address: at as u64,
            size: u64::from(count) * 32,
        };
        let mut out: This = std::ptr::null();
        let create = slot::<
            extern "system" fn(This, *const Extended, *const Iid, *mut This) -> HRESULT,
        >(dev(), 0x70);
        assert_eq!(
            create(dev(), &d, &crate::descriptor::HEAP_IIDS[0], &mut out),
            S_OK
        );
        let start = slot::<extern "system" fn(This) -> u64>(out, 0x48)(out);
        TitleHeap { this: out, start }
    }

    /// `CreateUnorderedAccessView` of a raw buffer view of `words` 32-bit words at title address
    /// `at`, as the title writes it (the placed form, the PC layout of the view).
    fn create_raw_uav(handle: u64, at: u64, words: u32) {
        let mut resource = [0u32; 14];
        resource[0] = 1;
        resource[4] = 0x10000;
        let view: [u32; 16] = [
            0,
            1,
            0,
            0,
            words,
            0,
            0,
            0,
            1,
            0,
            at as u32,
            (at >> 32) as u32,
            0,
            0,
            0,
            0,
        ];
        slot::<extern "system" fn(This, *const [u32; 14], *const [u32; 16], u64)>(dev(), 0x238)(
            dev(),
            &resource,
            &view,
            handle,
        );
    }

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
    fn reset(l: This, allocator: This, pipeline: This) -> HRESULT {
        slot::<extern "system" fn(This, This, This) -> HRESULT>(l, 0x50)(l, allocator, pipeline)
    }
    fn dispatch(l: This, x: u32, y: u32, z: u32) {
        slot::<extern "system" fn(This, u32, u32, u32)>(l, 0x70)(l, x, y, z);
    }
    fn set_pipeline(l: This, p: This) {
        slot::<extern "system" fn(This, This)>(l, 0xc8)(l, p);
    }
    fn set_heaps(l: This, heaps: &[This]) {
        slot::<extern "system" fn(This, u32, *const This)>(l, 0x100)(
            l,
            heaps.len() as u32,
            heaps.as_ptr(),
        );
    }
    fn compute_table(l: This, root: u32, handle: u64) {
        slot::<extern "system" fn(This, u32, u64)>(l, 0x118)(l, root, handle);
    }
    fn compute_constants(l: This, root: u32, values: &[u32]) {
        slot::<extern "system" fn(This, u32, u32, *const u32, u32)>(l, 0x138)(
            l,
            root,
            values.len() as u32,
            values.as_ptr(),
            0,
        );
    }
    fn compute_srv(l: This, root: u32, address: u64) {
        slot::<extern "system" fn(This, u32, u64)>(l, 0x158)(l, root, address);
    }
    fn compute_uav(l: This, root: u32, address: u64) {
        slot::<extern "system" fn(This, u32, u64)>(l, 0x168)(l, root, address);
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

    /// Executes `lists` on a new graphics queue and waits (10 s) for a title fence the queue
    /// signals behind them.
    fn run(lists: &[This]) {
        let (q, f) = (queue(0), fence());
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

    /// Arenas out of the pool: made less free ones. Waits (5 s) for the retire queue to bring
    /// back what earlier submissions held, so the number is the lists alive now.
    fn arenas_out(b: &Backend) -> usize {
        let out = || {
            let (made, free) = b.arenas.counts();
            made - free
        };
        let _ = within(Duration::from_secs(5), || out() == 0);
        out()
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

    // P5, vk-lead 12-02: a list made and recorded through the vtables (root constants, a table
    // whose entry is a UAV in the title's descriptor heap, a root UAV) dispatches a compute PSO
    // that writes into class A memory through both. Executed on a queue, a title fence behind it
    // reaches its value, and the bytes the shader wrote are in the title's memory. The user
    // data is the table's byte offset (heap slot 5 = 160) and the constants; VVL clean.
    #[test]
    fn gpu_vk_list_dispatches_with_constants_a_table_and_a_root_uav() {
        if !in_vk("gpu_vk_list_dispatches_with_constants_a_table_and_a_root_uav") {
            return;
        }
        backend();
        let base = title();
        let heap = make_heap(256, base);
        let (via_table, via_root) = (base + 0x20000, base + 0x30000);
        put_words(via_table, &[0xdead_beef; 64]);
        put_words(via_root, &[0xdead_beef; 64]);
        create_raw_uav(heap.handle(5), via_table as u64, 64);

        let container = b"p5 test container: table, constants and a root UAV".to_vec();
        prime_translation(
            "compute",
            &container,
            translated(
                hex(CS_TABLE),
                vec![
                    user(0, 0, RootType::Constants, 0),
                    user(1, 0, RootType::Constants, 1),
                    user(2, 0, RootType::Constants, 2),
                    user(4, 1, RootType::Table, 0),
                ],
                vec![],
                vec![2],
            ),
        );
        let pso = compute_pso(&container);
        let before = counts();
        let a = allocator();
        let l = new_list(a, std::ptr::null());
        set_pipeline(l, pso);
        set_heaps(l, &[heap.this]);
        compute_constants(l, 0, &[7, 100, 1000]);
        compute_table(l, 1, heap.handle(5));
        compute_uav(l, 2, via_root as u64);
        dispatch(l, 1, 1, 1);
        assert_eq!(close(l), S_OK);
        run(&[l]);

        let want_table: Vec<u32> = (0..64).map(|i| i * 7 + 100).collect();
        let want_root: Vec<u32> = (0..64).map(|i| 1000 + i).collect();
        assert_eq!(get_words(via_table, 64), want_table, "through the table");
        assert_eq!(get_words(via_root, 64), want_root, "through the root UAV");
        let after = counts();
        assert_eq!(after.dispatches - before.dispatches, 1);
        assert_eq!(after.executed - before.executed, 1);
        assert_eq!(after.skipped, before.skipped, "nothing skipped");
        assert_eq!(
            after.unset_args, before.unset_args,
            "every argument was set"
        );
        assert_eq!(after.outside_heaps, before.outside_heaps);
        assert_eq!(after.view_misses, before.view_misses);
        for o in [l, a, pso] {
            assert_eq!(release(o), 0);
        }
        drop(heap);
        vvl_clean();
    }

    /// The console program of the memory-path test (GFX10 words, one thread, wave32): the title
    /// address comes in user SGPRs s0 (low dword) and s1 (high byte) and is copied to v[2:3];
    /// `global_load_dword v1, v[2:3], off` reads the title dword there, `v1 += 1`, and
    /// `global_store_dword v[2:3], v1, off offset:4` writes it 4 bytes on.
    fn memory_path_program() -> victory_shader::native::NativeProgram {
        use victory_shader::native::{ComputeIo, NativeProgram, RootParam, StageIo};
        let words: [u32; 9] = [
            0x7E04_0200, // v_mov_b32 v2, s0
            0x7E06_0201, // v_mov_b32 v3, s1
            0xDC30_8000, // global_load_dword v1, v[2:3], off (saddr 125 = no SGPR base, GFX10)
            0x017D_0002,
            0xBF8C_0F70, // s_waitcnt vmcnt(0) lgkmcnt(15) expcnt(7)
            0x4A02_0281, // v_add_nc_u32 v1, 1, v1
            0xDC70_8004, // global_store_dword v[2:3], v1, off offset:4
            0x007D_0102,
            0xBF81_0000, // s_endpgm
        ];
        NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout: vec![RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: Vec::new(),
            io: StageIo::Cs(ComputeIo {
                rsrc2: 2 << 1,
                threads: [1, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    /// The host shader the translator makes of a console program: `emit::translate`'s steps
    /// from the parsed program on, for a program that has no container of its own.
    fn translate_native(native: &victory_shader::native::NativeProgram) -> HostShader {
        use victory_shader::{Container, emit, io, resource, spill, structure};
        let c = Container {
            digest: [0; 16],
            version: (0, 0),
            parts: Vec::new(),
        };
        let p = spill::build(native).expect("spill::build");
        let st = structure::structure(&p);
        let res = resource::track(&p, &native.layout, native.stage, st.as_ref().ok())
            .expect("resource::track");
        let io = io::raise(&p, native).expect("io::raise");
        let st = st.expect("structure");
        emit::emit(&c, native, &p, &st, &io, &res).expect("emit")
    }

    // vk-lead (memory path, 12-03): a translated compute shader that reads a title dword by its
    // 40-bit address (`global_load`), adds 1 and stores it 4 bytes on (`global_store`), lowers to
    // the memory directory (root SRV `SLOT_MEMORY`, fault list `SLOT_FAULTS`, the user word
    // `USER_MEMORY_BASE`) and runs under vk: the title's bytes are read and written through the
    // path, nothing is skipped, the calls are bound and VVL is clean.
    #[test]
    fn gpu_vk_a_shader_reads_and_writes_title_memory_by_address() {
        if !in_vk("gpu_vk_a_shader_reads_and_writes_title_memory_by_address") {
            return;
        }
        backend();
        let at = low_title() + 0x40000;
        let (lo, hi) = (at as u64 as u32, (at as u64 >> 32) as u32);
        assert!(hi < 256, "a 40-bit title address: {at:#x}");
        put_words(at, &[41, 0]);

        let host = translate_native(&memory_path_program());
        assert!(host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY));
        assert!(host.root_uavs.contains(&victory_shader::emit::SLOT_FAULTS));
        let container = b"memory path test container: a global load, +1, a global store".to_vec();
        prime_translation(
            "compute",
            &container,
            Translated {
                host,
                used: Vec::new(),
                stores: true,
            },
        );
        let pso = compute_pso(&container);
        let before = counts();
        let bound_before = crate::vk_mempath::counts()[0];
        let a = allocator();
        let l = new_list(a, std::ptr::null());
        set_pipeline(l, pso);
        compute_constants(l, 0, &[lo, hi]);
        dispatch(l, 1, 1, 1);
        assert_eq!(close(l), S_OK);
        run(&[l]);

        assert_eq!(get_words(at, 2), [41, 42], "read 41, wrote 42 at +4");
        let after = counts();
        assert_eq!(after.dispatches - before.dispatches, 1);
        assert_eq!(after.executed - before.executed, 1);
        assert_eq!(after.skipped, before.skipped, "nothing skipped");
        assert!(
            crate::vk_mempath::counts()[0] > bound_before,
            "the memory path's calls were bound"
        );
        for o in [l, a, pso] {
            assert_eq!(release(o), 0);
        }
        vvl_clean();
    }

    // r1q (run 1134: a pixel shader's bound tables read "never written" at Draw; Neon 12-03:
    // the title may write a table's records after the Draw that binds it, before the Execute,
    // and H08's sync at Execute is what mirrors them). A table the mirror has not written at
    // Draw is counted, never skipped or mirrored there; a record the title writes into its heap
    // as raw bytes after the Draw is mirrored by the Execute's sync and the dispatch writes
    // through it; an empty table's dispatch still runs (it reads a null).
    #[test]
    fn gpu_vk_a_table_written_after_the_draw_is_mirrored_by_the_executes_sync() {
        if !in_vk("gpu_vk_a_table_written_after_the_draw_is_mirrored_by_the_executes_sync") {
            return;
        }
        backend();
        let base = title();
        let heap = make_heap(256, base);
        assert_eq!(
            heap.start, base as u64,
            "the heap lies at its title address"
        );
        let (via_table, via_root) = (base + 0x20000, base + 0x30000);
        put_words(via_table, &[0xdead_beef; 64]);
        put_words(via_root, &[0xdead_beef; 64]);
        create_raw_uav(heap.handle(5), via_table as u64, 64);

        let container = b"r1q test container: a late table and an empty one".to_vec();
        prime_translation(
            "compute",
            &container,
            translated(
                hex(CS_TABLE),
                vec![
                    user(0, 0, RootType::Constants, 0),
                    user(1, 0, RootType::Constants, 1),
                    user(2, 0, RootType::Constants, 2),
                    user(4, 1, RootType::Table, 0),
                ],
                vec![],
                vec![2],
            ),
        );
        let pso = compute_pso(&container);
        let before = counts();
        let late_before = COUNTS[C::LateTables as usize].load(Relaxed);
        let a = allocator();
        let l = new_list(a, std::ptr::null());
        set_pipeline(l, pso);
        set_heaps(l, &[heap.this]);
        compute_constants(l, 0, &[7, 100, 1000]);
        compute_uav(l, 2, via_root as u64);
        compute_table(l, 1, heap.handle(41));
        dispatch(l, 1, 1, 1);
        compute_table(l, 1, heap.handle(100));
        dispatch(l, 1, 1, 1);
        assert_eq!(close(l), S_OK);
        assert!(crate::vkdesc::kind_at(41).is_none(), "not mirrored at Draw");
        // The title writes slot 41's record as raw bytes after the Draw, before the Execute.
        // SAFETY: both records lie inside the heap's 256 slots of title memory.
        unsafe {
            std::ptr::copy_nonoverlapping(
                heap.handle(5) as usize as *const u8,
                heap.handle(41) as usize as *mut u8,
                32,
            )
        };
        run(&[l]);

        let want_table: Vec<u32> = (0..64).map(|i| i * 7 + 100).collect();
        assert_eq!(
            get_words(via_table, 64),
            want_table,
            "through the slot written after the Draw, mirrored by the Execute's sync"
        );
        let after = counts();
        assert_eq!(after.dispatches - before.dispatches, 2);
        assert_eq!(after.skipped, before.skipped, "nothing is skipped at Draw");
        assert_eq!(
            COUNTS[C::LateTables as usize].load(Relaxed) - late_before,
            2,
            "both tables were looked up"
        );
        for o in [l, a, pso] {
            assert_eq!(release(o), 0);
        }
        drop(heap);
        vvl_clean();
    }

    // P5, vk-lead 12-02 (re-execution, rung 0 run 1113): a closed list runs again on every
    // Execute until it is reset, reading the title's memory as it is then (the second run sees
    // the new source); named twice in one call it runs twice; a Reset then a new recording runs;
    // a list released unsubmitted, open or closed, one reset while closed, and one released
    // while its executions are in flight, give their arena back (`CmdArenaPool::counts`). The
    // old code refused the second Execute (dst kept the first source).
    #[test]
    fn gpu_vk_a_closed_list_runs_again_until_reset_and_gives_its_arena_back() {
        if !in_vk("gpu_vk_a_closed_list_runs_again_until_reset_and_gives_its_arena_back") {
            return;
        }
        let b = backend();
        let base = title();
        let (src, dst) = (base + 0x40000, base + 0x41000);
        put_words(src, &(0..32).map(|i| 0x500 + i).collect::<Vec<_>>());
        put_words(dst, &[0; 8]);
        let pso = bias_pso(b"p5 test container: bias (twice)");
        let a = allocator();
        let record = |l: This| {
            compute_srv(l, 3, src as u64);
            compute_uav(l, 2, dst as u64);
            dispatch(l, 1, 1, 1);
            assert_eq!(close(l), S_OK);
        };

        // Released unsubmitted, open then closed: the arena is back at once.
        assert_eq!(arenas_out(b), 0);
        let l = new_list(a, pso);
        assert_eq!(
            b.arenas.counts().0 - b.arenas.counts().1,
            1,
            "a recording holds one"
        );
        assert_eq!(release(l), 0);
        assert_eq!(
            arenas_out(b),
            0,
            "an open list released gives its arena back"
        );
        let l = new_list(a, pso);
        record(l);
        assert_eq!(
            b.arenas.counts().0 - b.arenas.counts().1,
            1,
            "a closed one still holds it"
        );
        assert_eq!(release(l), 0);
        assert_eq!(
            arenas_out(b),
            0,
            "a closed list released gives its arena back"
        );
        // Reset while closed: the old recording goes, a new one holds one arena.
        let l = new_list(a, pso);
        record(l);
        assert_eq!(reset(l, a, pso), S_OK);
        assert_eq!(
            b.arenas.counts().0 - b.arenas.counts().1,
            1,
            "the reset begins one"
        );
        assert_eq!(close(l), S_OK);
        assert_eq!(release(l), 0);
        assert_eq!(arenas_out(b), 0, "a reset closed list gave its arena back");

        // Executed: runs; executed again without a Reset it runs again (counted), reading
        // the source as it is now.
        let before = counts();
        let l = new_list(a, pso);
        record(l);
        run(&[l]);
        assert_eq!(
            get_words(dst, 8),
            (0..8).map(|i| 0x500 + i).collect::<Vec<_>>()
        );
        let n = counts();
        assert_eq!(
            (n.executed - before.executed, n.twice - before.twice),
            (1, 0)
        );
        put_words(src, &(0..32).map(|i| 0x900 + i).collect::<Vec<_>>());
        run(&[l]);
        assert_eq!(
            get_words(dst, 8),
            (0..8).map(|i| 0x900 + i).collect::<Vec<_>>(),
            "the second Execute ran the list again"
        );
        let n = counts();
        assert_eq!(
            (n.executed - before.executed, n.twice - before.twice),
            (2, 1)
        );
        assert_eq!(
            b.arenas.counts().0 - b.arenas.counts().1,
            1,
            "executed, the list still holds its one arena"
        );
        // The same list twice in one call: twice. Reset and record again first.
        put_words(dst, &[0; 8]);
        put_words(src, &(0..32).map(|i| 0x500 + i).collect::<Vec<_>>());
        assert_eq!(reset(l, a, pso), S_OK);
        record(l);
        run(&[l, l]);
        let n = counts();
        assert_eq!(
            (n.executed - before.executed, n.twice - before.twice),
            (4, 2),
            "a recorded list runs, and named twice in a call it runs twice"
        );
        assert_eq!(
            get_words(dst, 8),
            (0..8).map(|i| 0x500 + i).collect::<Vec<_>>()
        );
        // Released while executions are in flight: the arena comes back once they pass.
        let (q, f) = (queue(0), fence());
        execute_lists(q, &[l, l, l]);
        assert_eq!(queue_signal(q, f, 1), S_OK);
        assert_eq!(release(l), 0);
        assert!(within(Duration::from_secs(10), || completed(f) == 1));
        assert_eq!(
            arenas_out(b),
            0,
            "a list released in flight gives its arena back after its last execution"
        );
        for o in [f, q, a, pso] {
            assert_eq!(release(o), 0);
        }
        vvl_clean();
    }

    // P5, vk-lead 12-02: `ViewBias` for root views at addresses ending in 4 and c (the RT
    // builder's counters): the shader is given the view from the 16 bytes below the address
    // and the bias (4, 12) as user data, and reads the dword the title's address names.
    #[test]
    fn gpu_vk_root_views_at_unaligned_addresses_get_their_bias() {
        if !in_vk("gpu_vk_root_views_at_unaligned_addresses_get_their_bias") {
            return;
        }
        backend();
        let base = title();
        let src = base + 0x50000;
        let (dst1, dst2) = (base + 0x51000, base + 0x52000);
        put_words(src, &(0..32).map(|i| 0x1000 + i).collect::<Vec<_>>());
        put_words(dst1, &[0xdead_beef; 8]);
        put_words(dst2, &[0xdead_beef; 8]);
        let pso = bias_pso(b"p5 test container: bias");
        let a = allocator();
        let l = new_list(a, pso);
        for (view, dst) in [(src + 4, dst1), (src + 0xc, dst2)] {
            compute_srv(l, 3, view as u64);
            compute_uav(l, 2, dst as u64);
            dispatch(l, 1, 1, 1);
        }
        assert_eq!(close(l), S_OK);
        run(&[l]);
        assert_eq!(
            get_words(dst1, 8),
            (0..8).map(|i| 0x1001 + i).collect::<Vec<_>>(),
            "a view at an address ending in 4"
        );
        assert_eq!(
            get_words(dst2, 8),
            (0..8).map(|i| 0x1003 + i).collect::<Vec<_>>(),
            "a view at an address ending in c"
        );
        for o in [l, a, pso] {
            assert_eq!(release(o), 0);
        }
        vvl_clean();
    }

    // --- P5b: fixed state, targets and draws ---------------------------------------------------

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

    // P5, vk-lead 12-02: a D3D12 viewport is given to Vulkan with a negative height (y = top +
    // height), the depth range as given; a scissor rectangle is an offset and an extent (empty
    // for an empty or inverted one).
    #[test]
    fn vk_cpu_viewports_have_a_negative_height_and_scissors_are_rectangles() {
        let v = viewport(&D3D12_VIEWPORT {
            TopLeftX: 10.0,
            TopLeftY: 20.0,
            Width: 640.0,
            Height: 360.0,
            MinDepth: 0.25,
            MaxDepth: 0.75,
        });
        assert_eq!(
            (v.x, v.y, v.width, v.height, v.min_depth, v.max_depth),
            (10.0, 380.0, 640.0, -360.0, 0.25, 0.75)
        );
        let s = scissor(&RECT {
            left: 1,
            top: 2,
            right: 11,
            bottom: 5,
        });
        assert_eq!(
            (s.offset.x, s.offset.y, s.extent.width, s.extent.height),
            (1, 2, 10, 3)
        );
        let empty = scissor(&RECT {
            left: 9,
            top: 9,
            right: 3,
            bottom: 9,
        });
        assert_eq!((empty.extent.width, empty.extent.height), (0, 0));
    }

    // P5, vk-lead 12-02: the title's topologies map to Vulkan's; the console's rectangle list is
    // drawn as triangles by the pipeline's rectangle stage; fans, line loops, quads, quad strips,
    // patches and a topology never set are refused (skipped with a count).
    #[test]
    fn vk_cpu_topologies_map_and_the_unsupported_are_refused() {
        use vk::PrimitiveTopology as T;
        assert_eq!(vk_topology(1), Some(T::POINT_LIST));
        assert_eq!(vk_topology(2), Some(T::LINE_LIST));
        assert_eq!(vk_topology(3), Some(T::LINE_STRIP));
        assert_eq!(vk_topology(4), Some(T::TRIANGLE_LIST));
        assert_eq!(vk_topology(5), Some(T::TRIANGLE_STRIP));
        assert_eq!(vk_topology(12), Some(T::TRIANGLE_LIST_WITH_ADJACENCY));
        assert_eq!(vk_topology(RECTANGLES), Some(T::TRIANGLE_LIST));
        // The console's fan (6), line loop (18), quads (19), quad strip (20); a patch list; none.
        for t in [6, 18, 19, 20, 33, 0] {
            assert_eq!(vk_topology(t), None, "topology {t}");
        }
    }

    // P5, vk-lead 12-02: the slice of a texture a render target or depth view covers, from the
    // title's description words (D3D12_RENDER_TARGET_VIEW_DESC / D3D12_DEPTH_STENCIL_VIEW_DESC).
    #[test]
    fn vk_cpu_target_view_slices_follow_the_d3d12_descriptions() {
        let s = |mip, first, layers, array| Slice {
            mip,
            first,
            layers,
            array,
        };
        // Render targets: 2-D (a mip), 2-D array (mip, first, size), multisampled array (first,
        // size), 3-D (mip, first slice, count), the multisampled and unknown ones (the whole).
        assert_eq!(rtv_slice(&[28, 4, 3, 0, 0, 0]), s(3, 0, 1, false));
        assert_eq!(rtv_slice(&[28, 5, 1, 2, 3, 0]), s(1, 2, 3, true));
        assert_eq!(rtv_slice(&[28, 7, 4, 2, 0, 0]), s(0, 4, 2, true));
        assert_eq!(rtv_slice(&[28, 8, 2, 5, 7, 0]), s(2, 5, 7, true));
        assert_eq!(rtv_slice(&[28, 6, 0, 0, 0, 0]), s(0, 0, 1, false));
        assert_eq!(rtv_slice(&[28, 0, 9, 9, 9, 9]), s(0, 0, 1, false));
        // Depth views have their flags before the fields.
        assert_eq!(dsv_slice(&[45, 3, 0, 2, 0, 0]), s(2, 0, 1, false));
        assert_eq!(dsv_slice(&[45, 4, 0, 1, 2, 3]), s(1, 2, 3, true));
        assert_eq!(dsv_slice(&[45, 6, 0, 3, 2, 0]), s(0, 3, 2, true));
        assert_eq!(dsv_slice(&[45, 5, 0, 7, 7, 7]), s(0, 0, 1, false));
    }

    // --- P5b on the card ------------------------------------------------------------------------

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
        triangle_pso_into(tag, 1)
    }

    /// [`triangle_pso`] declared into `count` targets (0: none, a pipeline that only
    /// writes UAVs as far as the targets go).
    fn triangle_pso_into(tag: &str, count: u32) -> This {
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
        targets.extend(count.to_le_bytes());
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

    /// Draws into the bound target: a triangle over all of it in `under`, then one over its
    /// top half in `over`.
    fn two_triangles(l: This, under: [u32; 4], over: [u32; 4]) {
        for (variant, colour) in [(0, under), (1, over)] {
            graphics_constants(l, 0, &[variant]);
            graphics_constants(l, 1, &colour);
            draw(l, 3);
        }
    }

    /// The 64 x 64 texels of `resource`'s vk texture, read back by a copy once the card is
    /// idle (the images rest in GENERAL).
    fn read_back(b: &Backend, resource: This) -> Vec<u8> {
        let vt = crate::vk_tex::global()
            .lookup(&TexKey::Resource(resource as usize))
            .expect("the resource has its vk texture");
        let image = vt.texture().image;
        let dev = &b.dev;
        let len = 64 * 64 * 4;
        let back = dev
            .buffer(
                len,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .expect("a readback buffer");
        dev.once(|cb| {
            let region = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: 64,
                    height: 64,
                    depth: 1,
                })];
            // SAFETY: both live until the wait inside `once`; the image has TRANSFER_SRC.
            unsafe {
                dev.device.cmd_copy_image_to_buffer(
                    cb,
                    image,
                    vk::ImageLayout::GENERAL,
                    back.buffer,
                    &region,
                )
            };
            dev.host_read_barrier(cb);
        })
        .expect("the copy runs (10 s limit)");
        let out: Vec<u8> = back.words().iter().flat_map(|w| w.to_le_bytes()).collect();
        dev.free(&back);
        out
    }

    /// The four bytes of texel (`x`, `y`).
    fn texel(image: &[u8], x: usize, y: usize) -> [u8; 4] {
        let at = (y * 64 + x) * 4;
        [image[at], image[at + 1], image[at + 2], image[at + 3]]
    }

    // P5, vk-lead 12-02: a list made through the vtables draws into a P2b texture (a render
    // target view of a committed texture, made on first use). A triangle over all of clip space
    // in red, then one over the top half in green; read back by a copy, the top 32 rows are
    // green and the bottom 32 red (the orientation: the title's clip y up is the image's
    // row 0, by the viewport's negative height). VVL clean.
    #[test]
    fn gpu_vk_a_triangle_into_a_render_target_lands_in_the_right_rows() {
        if !in_vk("gpu_vk_a_triangle_into_a_render_target_lands_in_the_right_rows") {
            return;
        }
        let b = backend();
        let (rt, mut rtv_memory) = (render_target(28), Vec::new());
        let handle = make_rtv(rt, Some([28, 4, 0, 0, 0, 0]), &mut rtv_memory);
        let pso = triangle_pso("rows");
        let a = allocator();
        let l = new_list(a, pso);
        let before = counts();
        set_targets(l, &handle);
        set_viewport(l, [0.0, 0.0, 64.0, 64.0, 0.0, 1.0]);
        set_scissor(l, [0, 0, 64, 64]);
        set_topology(l, 4);
        set_pipeline(l, pso);
        two_triangles(l, color(1.0, 0.0, 0.0, 1.0), color(0.0, 1.0, 0.0, 1.0));
        assert_eq!(close(l), S_OK);
        run(&[l]);
        let image = read_back(b, rt);
        let (red, green) = ([255, 0, 0, 255], [0, 255, 0, 255]);
        for x in [0, 8, 31, 32, 56, 63] {
            for y in [0, 8, 31] {
                assert_eq!(texel(&image, x, y), green, "the top half at ({x}, {y})");
            }
            for y in [32, 40, 63] {
                assert_eq!(texel(&image, x, y), red, "the bottom half at ({x}, {y})");
            }
        }
        let after = counts();
        assert_eq!(after.draws - before.draws, 2);
        assert_eq!(after.skipped, before.skipped, "nothing skipped");
        assert_eq!(after.target_failures, before.target_failures);
        for o in [l, a, pso, rt] {
            assert_eq!(release(o), 0);
        }
        vvl_clean();
    }

    // r1z3 (runs 1156, 1157: four draws at the scene load with pipelines of no target and no
    // depth were skipped, and the title then read GPU output that was never written): a draw
    // with nothing bound whose pipeline declares no target runs, in a pass with no
    // attachments (VVL clean), and is counted; nothing is skipped.
    #[test]
    fn gpu_vk_a_draw_with_no_targets_runs_when_its_pipeline_wants_none() {
        if !in_vk("gpu_vk_a_draw_with_no_targets_runs_when_its_pipeline_wants_none") {
            return;
        }
        let pso = triangle_pso_into("no targets", 0);
        let a = allocator();
        let l = new_list(a, pso);
        let before = counts();
        let none_before = COUNTS[C::NoAttachmentDraws as usize].load(Relaxed);
        set_viewport(l, [0.0, 0.0, 64.0, 64.0, 0.0, 1.0]);
        set_scissor(l, [0, 0, 64, 64]);
        set_topology(l, 4);
        set_pipeline(l, pso);
        two_triangles(l, color(1.0, 0.0, 0.0, 1.0), color(0.0, 1.0, 0.0, 1.0));
        assert_eq!(close(l), S_OK);
        run(&[l]);
        let after = counts();
        assert_eq!(after.draws - before.draws, 2);
        assert_eq!(after.skipped, before.skipped, "nothing skipped");
        assert_eq!(
            COUNTS[C::NoAttachmentDraws as usize].load(Relaxed) - none_before,
            2
        );
        for o in [l, a, pso] {
            assert_eq!(release(o), 0);
        }
        vvl_clean();
    }

    // P5, vk-lead 12-02: one PSO drawn into two sets of target formats (RGBA8 and BGRA8) asks
    // the compile pool for two pipelines (P4's cache: a repeat of a set asks for none) and the
    // pixels are right in both: red is [255, 0, 0, 255] in memory in the first and
    // [0, 0, 255, 255] in the second.
    #[test]
    fn gpu_vk_one_pso_into_two_format_sets_makes_two_pipelines() {
        if !in_vk("gpu_vk_one_pso_into_two_format_sets_makes_two_pipelines") {
            return;
        }
        let b = backend();
        let (rgba, bgra) = (render_target(28), render_target(87));
        let (mut m0, mut m1) = (Vec::new(), Vec::new());
        // One described, one not (the whole texture in its own format).
        let (h0, h1) = (
            make_rtv(rgba, Some([28, 4, 0, 0, 0, 0]), &mut m0),
            make_rtv(bgra, None, &mut m1),
        );
        let pso = triangle_pso("formats");
        let asks = || crate::pipeline::vk_of(pso).expect("a vk PSO").pool_asks();
        assert_eq!(asks(), 0, "no pipeline before a draw");
        let a = allocator();
        let l = new_list(a, pso);
        set_viewport(l, [0.0, 0.0, 64.0, 64.0, 0.0, 1.0]);
        set_scissor(l, [0, 0, 64, 64]);
        set_topology(l, 4);
        set_pipeline(l, pso);
        let (red, blue) = (color(1.0, 0.0, 0.0, 1.0), color(0.0, 0.0, 1.0, 1.0));
        set_targets(l, &h0);
        two_triangles(l, red, blue);
        assert_eq!(asks(), 1, "the first set asked once");
        set_targets(l, &h1);
        two_triangles(l, red, blue);
        assert_eq!(asks(), 2, "the second set asked once more");
        set_targets(l, &h0);
        two_triangles(l, red, blue);
        assert_eq!(asks(), 2, "a repeat of a set asks for nothing");
        assert_eq!(close(l), S_OK);
        run(&[l]);
        let (first, second) = (read_back(b, rgba), read_back(b, bgra));
        // Red under blue's top half: RGBA memory is r, g, b, a; BGRA's is b, g, r, a.
        assert_eq!(texel(&first, 8, 8), [0, 0, 255, 255], "RGBA, top");
        assert_eq!(texel(&first, 8, 56), [255, 0, 0, 255], "RGBA, bottom");
        assert_eq!(texel(&second, 8, 8), [255, 0, 0, 255], "BGRA, top");
        assert_eq!(texel(&second, 8, 56), [0, 0, 255, 255], "BGRA, bottom");
        for o in [l, a, pso, rgba, bgra] {
            assert_eq!(release(o), 0);
        }
        vvl_clean();
    }

    // --- r1z4: the console's rectangle lists ----------------------------------------------------

    // DXIL of a vertex and a pixel shader (SM 6.0), compiled once with the Windows SDK's dxc
    // (`-T vs_6_0` and `-T ps_6_0`, entry `main`) from this source (ours, not a title's):
    //
    //   vs: struct VI { float3 pos : POSITION; float4 col : COLOR; float2 uv : TEXCOORD; };
    //       struct VO { float4 pos : SV_Position; float4 col : COLOR; float2 uv : TEXCOORD; };
    //       VO main(VI i) { VO o; o.pos = float4(i.pos.xy, 0.5, 1.0); o.col = i.col;
    //                       o.uv = i.uv; return o; }
    //   ps: struct PI { float4 pos : SV_Position; float4 col : COLOR; float2 uv : TEXCOORD; };
    //       float4 main(PI i) : SV_Target0 { return float4(i.col.r, i.col.g, i.uv.x, i.uv.y); }
    //
    // The title's composite in small: position, colour and texture coordinates from the
    // vertex buffer through to the pixel shader, which writes them as the pixel.
    /// 3408 bytes.
    const VS_RECT: &str = "\
        44584243f9804b388a71ff5a6972e18d83d2c60d01000000500d0000070000003c0000004c000000d4000000600100007402\
        0000800700009c07000053464930080000000000000000000000495347318000000003000000080000000000000068000000\
        0000000000000000030000000000000007030000000000000000000071000000000000000000000003000000010000000f0f\
        0000000000000000000077000000000000000000000003000000020000000303000000000000504f534954494f4e00434f4c\
        4f5200544558434f4f5244004f53473184000000030000000800000000000000680000000000000001000000030000000000\
        00000f000000000000000000000074000000000000000000000003000000010000000f00000000000000000000007a000000\
        00000000000000000300000002000000030c00000000000053565f506f736974696f6e00434f4c4f5200544558434f4f5244\
        0000505356300c010000340000000100000000000000000000000000000000000000ffffffff010000000303000303000000\
        00000000000000000000000028000000000000003000000000504f534954494f4e00434f4c4f5200544558434f4f52440043\
        4f4c4f5200544558434f4f5244006d61696e0000000001000000000000001000000001000000000000000100430003000000\
        0a00000000000000010144000300000010000000000000000102420003000000000000000000000001004403030400001900\
        00000000000001014400030200001f0000000000000001024200030200000100000002000000000000000000000010000000\
        20000000400000008000000000010000000200000000000000000000535441540405000060000100410100004458494c0001\
        000010000000ec0400004243c0de210c0000380100000b82200002000000130000000781239141c80449061032399201840c\
        250508191e048b628010450242920b42841032143808184b0a32428848901420434688a500193242e4480e901122c4504151\
        818ce183e58a0421460651180000060000001b8ce0ffffffff074002a80d84f0ffffffff0320010000004918000002000000\
        1382604220000000892000000f00000032220809206485041322a484041322e384a19014124c888c0b84844c103023002500\
        8a19803902309823408a31445444560c20a21ac2818064200000131472c08774608736688779680372c0870daf500e6dd00e\
        7a500e6d000f7a300772a0077320076d900e71a0077320076d900e78a0077320076d900e7160077a300772d006e9300772a0\
        077320076d900e7640077a600774d006e6100776a0077320076d600e7320077a300772d006e6600774a0077640076de00e78\
        a0077160077a300772a007764007439e0008000000000000000000863c06100001000000000000000c791020000400000000\
        000000c802010e000000321e981419114c908c092647c60443a2121801288632288f22289382280aaa9218012883422802da\
        b1184509040080c00014400244400800791800006b0000001a034c90460213448f0c6feced4d0c24c625c745c60646c625e6\
        06044526864c06c7ec46e6266543104c1088618240101b8481d820100405bbb90902516c180e84982008c00660c3402ccb86\
        80d9300c4a334158a20dc143a22d2ccd8d08d4d3541255d293d304a160260845b321202608853341208c0dc2756d580869a2\
        2a6ab0080a6331f4c4f4243541289e0902716c102e6ec33268135551c33650dd048140885015610d3d3d49114d100a68c3f2\
        81c14455d410061f856d18324f0cb84c597d41bdcda5d1a5bdb96d58083298ac6a1b3682ea362c83365155180cdb40751b96\
        0f0c26aa0a83210c3e0adb309481199cc186610cd000d85028511a00008b34b739bab9090291d0984b3bfb62239b20100a8d\
        b9b4b3af39ba0902b16c30d6800ddac00dde000eaab0b1d9b5b9a49195b9d14d09822a64782e76657273696f6e5302a20919\
        9e8b5d189b5d99dc94a0a84386e7328716465626d7f44656c63625402a91e1b9d0e5c19505b9b9bdd185d1a5bdb9cd4d099a\
        3a64782e76696577496453746174655382a70e199e4b991b9d5c1ed45b9a1bdddc94200dba90e1b98cbdd5b9d195c9cd4d09\
        e000791800004c0000003308801cc4e11c6614013d88433884c38c4280077978077398710ce6000fed100ef4800e330c421e\
        c2c11dcea11c6630053d88433884831bcc033dc8433d8c033dcc788c7470077b08077948877070077a700376788770208719\
        cc110eec900ee1300f6e300fe3f00ef0500e3310c41dde211cd8211dc2611e6630893bbc833bd04339b4033cbc833c84033b\
        ccf0147660077b680737688772680737808770908770600776280776f8057678877780875f08877118877298877998812cee\
        f00eeee00ef5c00eec300362c8a11ce4a11ccca11ce4a11cdc611cca211cc4811dca6106d6904339c84339984339c84339b8\
        c33894433888033b94c32fbc833cfc823bd4033bb0c38cc821077c70037210877370037b080779608770c88777a8077a9881\
        3ce4800f6e400fe5d00ef0000000712000000b00000016300d97ef3cfee20083d83cd4e417b76d02d570f9cee34b93131128\
        353dd4e417b76d000403200d0000000000000000484153481400000000000000c4b0048aafd163ecff6002c065faac6d4458\
        494cac050000600001006b0100004458494c0001000010000000940500004243c0de210c0000620100000b82200002000000\
        130000000781239141c80449061032399201840c250508191e048b628010450242920b42841032143808184b0a3242884890\
        1420434688a500193242e4480e901122c4504151818ce183e58a0421460651180000060000001b8ce0ffffffff074002a80d\
        84f0ffffffff03200100000049180000020000001382604220000000892000000f00000032220809206485041322a4840413\
        22e384a19014124c888c0b84844c1030230025008a19803902309823408a31445444560c20a21ac2818064200000131472c0\
        8774608736688779680372c0870daf500e6dd00e7a500e6d000f7a300772a0077320076d900e71a0077320076d900e78a007\
        7320076d900e7160077a300772d006e9300772a0077320076d900e7640077a600774d006e6100776a0077320076d600e7320\
        077a300772d006e6600774a0077640076de00e78a0077160077a300772a007764007439e0000000000000000000000863c06\
        100001000000000000000c791020000400000000000000c802010e000000321e981419114c908c092647c60443a212180128\
        89622883f22802aa9218012883422802dab1184509040080c0001440024440080000000079180000540000001a034c904602\
        13448f0c6feced4d0c24c625c745c60646c625e606044526864c06c7ec46e6266543104c1088618240101b8481982010c506\
        613028d8cd4d100863c38024c40461793604cb04410048b485a5b911817a9a4aa24a7a729a2014ca04a1583604c404a16026\
        08c4b141a0a80d0bf14091140d1311552c869e989ea4260845334120900d02956d58860b8aa468c086489b20100911aa22ac\
        a1a72729a20942e16c58b80e8aa468f0b8a8da3058dbc765caea0bea6d2e8d2eedcd6dc34284013449d8801191b661192e28\
        92bc011b226dc3c27550247983c745d586410cc6800c360c605006c086a271cc0000aab0b1d9b5b9a49195b9d14d09822a64\
        782e76657273696f6e5302a209199e8b5d189b5d99dc94c0a84386e7328716465626d7f44656c6362548ea90e1b9d8a595dd\
        25914dd185d1954d09963a64782e656e747279506f696e74735302330000791800004c0000003308801cc4e11c6614013d88\
        433884c38c4280077978077398710ce6000fed100ef4800e330c421ec2c11dcea11c6630053d88433884831bcc033dc8433d\
        8c033dcc788c7470077b08077948877070077a700376788770208719cc110eec900ee1300f6e300fe3f00ef0500e3310c41d\
        de211cd8211dc2611e6630893bbc833bd04339b4033cbc833c84033bccf0147660077b680737688772680737808770908770\
        600776280776f8057678877780875f08877118877298877998812ceef00eeee00ef5c00eec300362c8a11ce4a11ccca11ce4\
        a11cdc611cca211cc4811dca6106d6904339c84339984339c84339b8c33894433888033b94c32fbc833cfc823bd4033bb0c3\
        8cc821077c70037210877370037b080779608770c88777a8077a98813ce4800f6e400fe5d00ef0000000712000000b000000\
        16300d97ef3cfee20083d83cd4e417b76d02d570f9cee34b93131128353dd4e417b76d000403200d00000000612000003f00\
        00001304412c10000000060000005425403403500a85403346008220887f6304200882f00700230609008260605443232dc5\
        8841028020181816e14c8731629000200806c6555454738c18240008828181195695202306090082606064c76531c9884102\
        802018181a825d8f32629000200806c6966058b48c182400088281c12959d63023060900826080708ca64dc2884102802018\
        201ca3694e3062900020080608c7681a948c182400088201c2319a26292306090082608070cca64dc6884102802018201cb3\
        694e3162900020080608c76c1a448c182400088201c2319b260d23060900826080704ca54dc8884102802018201c5369ce81\
        0000000000000000\
    ";

    /// 3096 bytes.
    const PS_RECT: &str = "\
        44584243c80ba57eea6ceb12863adac2f2500c5b01000000180c0000070000003c0000004c000000d800000014010000f001\
        0000e0060000fc06000053464930080000000000000000000000495347318400000003000000080000000000000068000000\
        000000000100000003000000000000000f000000000000000000000074000000000000000000000003000000010000000f03\
        000000000000000000007a00000000000000000000000300000002000000030300000000000053565f506f736974696f6e00\
        434f4c4f5200544558434f4f524400004f534731340000000100000008000000000000002800000000000000400000000300\
        0000000000000f0000000000000053565f54617267657400000050535630d400000034000000000000000000000000000000\
        0000000000000000ffffffff0000000003010003010000000000000000000000000000001000000000000000180000000043\
        4f4c4f5200544558434f4f5244006d61696e0000000001000000000000001000000000000000000000000100440303040000\
        0100000000000000010144000302000007000000000000000102420003020000000000000000000001004410030000000000\
        0000000000000000000000000000010000000200000000000000000000000400000008000000000000000000000053544154\
        e8040000600000003a0100004458494c0001000010000000d00400004243c0de210c0000310100000b822000020000001300\
        00000781239141c80449061032399201840c250508191e048b628010450242920b42841032143808184b0a32428848901420\
        434688a500193242e4480e901122c4504151818ce183e58a0421460651180000060000001b8ce0ffffffff074002a80d84f0\
        ffffffff03200100000049180000020000001382604220000000892000000f00000032220809206485041322a484041322e3\
        84a19014124c888c0b84844c1030230025008a19803902309823408a31445444560c20a21ac2818064200000131472c08774\
        608736688779680372c0870daf500e6dd00e7a500e6d000f7a300772a0077320076d900e71a0077320076d900e78a0077320\
        076d900e7160077a300772d006e9300772a0077320076d900e7640077a600774d006e6100776a0077320076d600e7320077a\
        300772d006e6600774a0077640076de00e78a0077160077a300772a007764007439e0008000000000000000000863c061000\
        01000000000000000c791020000400000000000000c802010d000000321e981419114c908c092647c60443a2121801288632\
        2882f2288942a02a893228841180222810dab1188500000008040020100079180000650000001a034c90460213448f0c6fec\
        ed4d0c24c625c745c60646c625e606044526864c06c7ec46e6266543104c1088618240101b8481d820100405b8b90902516c\
        180e84982008c00660c3402ccb8680d9300c4a334158a20dc143a22d2ccd8dcb94d517d4db5c1a5dda9bdb04a158260805b3\
        21202608453341289c0d0b214d54650d1671012c869e989ea42608c53341208c0dc2b66d58866cba2a6db0868b9b20100711\
        aa22aca1a72729a20d8bf74d57a50d9a77711b06ac03032653565f5461726765741384029a2010c8066123830d0b2106d318\
        54d7601157196c08cc60c3100667006c2894080d0080459adb1cdddc04814868cca59d7db1914d100885c65cdad9d71cdd06\
        430dd6800ddac00ddaa00a1b9b5d9b4b1a59991bdd9420a84286e76257263797f6e63625209a90e1b9d885b1d995c94d098a\
        3a64782e7368616465724d6f64656c5302a412199e0b5d1e5c59909bdb1b5d185dda9bdbdc94a0a94386e762975676974436\
        45174657362578ea90e1b994b9d1c9e541bda5b9d1cd4d09d0a00b199ecbd85b9d1b5d99dcdc94c00d00791800004c000000\
        3308801cc4e11c6614013d88433884c38c4280077978077398710ce6000fed100ef4800e330c421ec2c11dcea11c6630053d\
        88433884831bcc033dc8433d8c033dcc788c7470077b08077948877070077a700376788770208719cc110eec900ee1300f6e\
        300fe3f00ef0500e3310c41dde211cd8211dc2611e6630893bbc833bd04339b4033cbc833c84033bccf0147660077b680737\
        688772680737808770908770600776280776f8057678877780875f08877118877298877998812ceef00eeee00ef5c00eec30\
        0362c8a11ce4a11ccca11ce4a11cdc611cca211cc4811dca6106d6904339c84339984339c84339b8c33894433888033b94c3\
        2fbc833cfc823bd4033bb0c30cc421077c70037a288776808719d1430ef8e006e4200ee7e006f6100ef2c00ee1900fef500f\
        f4000000712000000b00000016300d97ef3cfee20083d83cd4e417b76d02d570f9cee34b93131128353dd4e417b76d000403\
        200d0000000000000000484153481400000000000000d7659870532173d9a03f062cfb6c00e84458494c1405000060000000\
        450100004458494c0001000010000000fc0400004243c0de210c00003c0100000b82200002000000130000000781239141c8\
        0449061032399201840c250508191e048b628010450242920b42841032143808184b0a32428848901420434688a500193242\
        e4480e901122c4504151818ce183e58a0421460651180000060000001b8ce0ffffffff074002a80d84f0ffffffff03200100\
        000049180000020000001382604220000000892000000f00000032220809206485041322a484041322e384a19014124c888c\
        0b84844c1030230025008a19803902309823408a31445444560c20a21ac2818064200000131472c087746087366887796803\
        72c0870daf500e6dd00e7a500e6d000f7a300772a0077320076d900e71a0077320076d900e78a0077320076d900e7160077a\
        300772d006e9300772a0077320076d900e7640077a600774d006e6100776a0077320076d600e7320077a300772d006e66007\
        74a0077640076de00e78a0077160077a300772a007764007439e0000000000000000000000863c0610000100000000000000\
        0c791020000400000000000000c802010d000000321e981419114c908c092647c60443a2121801288962288322280faa9228\
        83421801288202a11d8b51080000804000000201000079180000500000001a034c90460213448f0c6feced4d0c24c625c745\
        c60646c625e606044526864c06c7ec46e6266543104c1088618240101b8481982010c506613028c0cd4d100863c38024c404\
        61813604cb04410048b485a5b97199b2fa827a9b4ba34b7b739b2014ca04a1583604c404a160260845b361211e2892a66122\
        2880c5d013d393d404a1702608c4b141c0b00dcb604194740dd340651304022142558435f4f42445b461d9388892aee1daa8\
        6cc350691d9329ab2faa30b9b332ba0942f14c108864838085c18685f8203090a861222831d8108cc186c123036043d13865\
        000055d8d8ecda5cd2c8cadce8a6044115323c17bb32b9b9b437b72901d1840ccfc52e8ccdae4c6e4a60d421c37399430b23\
        2b936b7a232b639b122475c8f05cecd2caee92c8a6e8c2e8caa6044b1d323c9732373ab93ca8b73437bab929411900000000\
        791800004c0000003308801cc4e11c6614013d88433884c38c4280077978077398710ce6000fed100ef4800e330c421ec2c1\
        1dcea11c6630053d88433884831bcc033dc8433d8c033dcc788c7470077b08077948877070077a700376788770208719cc11\
        0eec900ee1300f6e300fe3f00ef0500e3310c41dde211cd8211dc2611e6630893bbc833bd04339b4033cbc833c84033bccf0\
        147660077b680737688772680737808770908770600776280776f8057678877780875f08877118877298877998812ceef00e\
        eee00ef5c00eec300362c8a11ce4a11ccca11ce4a11cdc611cca211cc4811dca6106d6904339c84339984339c84339b8c338\
        94433888033b94c32fbc833cfc823bd4033bb0c30cc421077c70037a288776808719d1430ef8e006e4200ee7e006f6100ef2\
        c00ee1900fef500ff4000000712000000b00000016300d97ef3cfee20083d83cd4e417b76d02d570f9cee34b93131128353d\
        d4e417b76d000403200d00000000612000001e0000001304412c100000000300000044853003500a54250000000023060900\
        82606050441321c38841028020181855e148023162900020080686655093528c182400088281711d15451823060900826080\
        5c465531c2884102802018209751554530629000200806c86554d5428c182400088201721955e50c080000000000\
    ";

    /// The pipeline the title makes for the rectangle shaders: vertices of 24 bytes (POSITION
    /// float3 at 0, COLOR RGBA8 at 12, TEXCOORD float2 at 16) in slot 0, no culling, no depth,
    /// no blending, `topology_type` declared (19: the console's rectangles; 3: triangles), one
    /// RGBA8 target.
    fn rect_pso(tag: &str, topology_type: u32) -> This {
        let vs = format!("r1z4 test container: rect vertex {tag}").into_bytes();
        let ps = format!("r1z4 test container: rect pixel {tag}").into_bytes();
        prime_translation(
            "vertex",
            &vs,
            translated_stage(HwStage::Vs, hex(VS_RECT), &[]),
        );
        prime_translation(
            "pixel",
            &ps,
            translated_stage(HwStage::Ps, hex(PS_RECT), &[]),
        );
        // {name, index, format, slot, offset, class, step rate} of 32 bytes each.
        static NAMES: [&[u8]; 3] = [b"POSITION\0", b"COLOR\0", b"TEXCOORD\0"];
        let elements: Vec<u8> = [(0u32, 6u32, 0u32), (0, 28, 12), (0, 16, 16)]
            .iter()
            .zip(NAMES)
            .flat_map(|(&(index, format, offset), name)| {
                let mut e = (name.as_ptr() as u64).to_le_bytes().to_vec();
                e.extend(words(&[index, format, 0, offset, 0, 0]));
                e
            })
            .collect();
        // The layout subobject: the elements' pointer and their count (at +8 and +16).
        let mut layout = (elements.as_ptr() as u64).to_le_bytes().to_vec();
        layout.extend(3u32.to_le_bytes());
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
            (12, 8, layout),
            (14, 4, topology_type.to_le_bytes().to_vec()),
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
        // The description's element array and names are read at creation.
        drop(elements);
        p
    }

    /// `IASetVertexBuffers` of one view.
    fn set_vertex_buffer(l: This, slot_index: u32, address: u64, size: u32, stride: u32) {
        let view = VertexView {
            address,
            size,
            stride,
        };
        slot::<extern "system" fn(This, u32, u32, *const VertexView)>(l, 0x180)(
            l, slot_index, 1, &view,
        );
    }

    /// The three vertices of a rectangle that covers the whole target: top left, bottom left,
    /// bottom right; the implied fourth is the top right, `v0 + v2 - v1`. Per vertex:
    /// position (x, y, 0), RGBA8 colour, texture coordinates.
    /// Colour R is 1 - s and G is t, the texture coordinates are (s, 1 - t), where s and t are
    /// the fractions across and down the target: every attribute is linear over it, so the
    /// fourth vertex's values are `v0 + v2 - v1` of each.
    fn rect_vertices() -> Vec<u32> {
        let vertex = |x: f32, y: f32, rgba: [u8; 4], u: f32, v: f32| {
            [
                x.to_bits(),
                y.to_bits(),
                0f32.to_bits(),
                u32::from_le_bytes(rgba),
                u.to_bits(),
                v.to_bits(),
            ]
        };
        [
            vertex(-1.0, 1.0, [255, 0, 0, 255], 0.0, 1.0),
            vertex(-1.0, -1.0, [255, 255, 0, 255], 0.0, 0.0),
            vertex(1.0, -1.0, [0, 255, 0, 255], 1.0, 0.0),
        ]
        .concat()
    }

    /// Draws three vertices of [`rect_vertices`] as a rectangle list (IA topology 17) with a
    /// pipeline of `topology_type`, and checks that every texel of the target is the
    /// interpolant of the rectangle's four corners, the fourth included: the texel is
    /// (1 - s, t, s, 1 - t) in RGBA, s and t the fractions of the texel centre.
    fn check_rect_draw(name: &str, topology_type: u32) {
        let b = backend();
        let (rt, mut rtv_memory) = (render_target(28), Vec::new());
        let handle = make_rtv(rt, Some([28, 4, 0, 0, 0, 0]), &mut rtv_memory);
        let pso = rect_pso(name, topology_type);
        let at = title() + 0x40000;
        put_words(at, &rect_vertices());
        let a = allocator();
        let l = new_list(a, pso);
        let before = counts();
        let rects = |c: C| COUNTS[c as usize].load(Relaxed);
        let (draws, lost) = (
            rects(C::RectDraws),
            rects(C::RectLostTitleGs) + rects(C::RectLostNoStage) + rects(C::RectLostOther),
        );
        set_targets(l, &handle);
        set_viewport(l, [0.0, 0.0, 64.0, 64.0, 0.0, 1.0]);
        set_scissor(l, [0, 0, 64, 64]);
        set_topology(l, RECTANGLES);
        set_vertex_buffer(l, 0, at as u64, 72, 24);
        set_pipeline(l, pso);
        draw(l, 3);
        assert_eq!(close(l), S_OK);
        run(&[l]);
        let image = read_back(b, rt);
        let mut worst = 0i32;
        for y in 0..64usize {
            for x in 0..64usize {
                let (s, t) = ((x as f32 + 0.5) / 64.0, (y as f32 + 0.5) / 64.0);
                let want = [1.0 - s, t, s, 1.0 - t].map(|c| (c * 255.0).round() as i32);
                let got = texel(&image, x, y).map(i32::from);
                for c in 0..4 {
                    worst = worst.max((got[c] - want[c]).abs());
                }
                assert!(
                    (0..4).all(|c| (got[c] - want[c]).abs() <= 4),
                    "{name}: texel ({x}, {y}) is {got:?}, not {want:?}"
                );
            }
        }
        eprintln!("{name}: all 4096 texels within {worst} of the rectangle's interpolants");
        let after = counts();
        assert_eq!(after.draws - before.draws, 1);
        assert_eq!(after.skipped, before.skipped, "nothing skipped");
        assert_eq!(after.target_failures, before.target_failures);
        assert_eq!(
            rects(C::RectDraws) - draws,
            1,
            "one rectangle-list draw counted"
        );
        assert_eq!(
            rects(C::RectLostTitleGs) + rects(C::RectLostNoStage) + rects(C::RectLostOther),
            lost,
            "none lost"
        );
        for o in [l, a, pso, rt] {
            assert_eq!(release(o), 0);
        }
        vvl_clean();
    }

    // r1z4: a rectangle draw's pipeline keys apart from the same pipeline's other draws (the
    // key's `rect_list` flag, the geometry stage), and rectangle draws without a pipeline are
    // counted by reason.
    #[test]
    fn vk_cpu_rect_draws_key_apart_and_the_lost_ones_are_counted() {
        use crate::vkpipe::{Bound, WHY_RECT_NO_STAGE, WHY_RECT_TITLE_GS};
        let plain = Bound::new(&[28], 0, 1);
        assert_ne!(plain, plain.clone().with_rects(true));
        assert_eq!(plain, plain.clone().with_rects(false));
        let lost = |c: C| COUNTS[c as usize].load(Relaxed);
        let before = [C::RectLostTitleGs, C::RectLostNoStage, C::RectLostOther].map(lost);
        rect_lost(WHY_RECT_TITLE_GS);
        rect_lost(&format!(
            "{WHY_RECT_NO_STAGE}: a rectangle list without a position"
        ));
        rect_lost("a pipeline that did not come");
        rect_lost("a pipeline that did not come");
        let after = [C::RectLostTitleGs, C::RectLostNoStage, C::RectLostOther].map(lost);
        assert_eq!(
            [0, 1, 2].map(|i| after[i] - before[i]),
            [1, 1, 2],
            "title geometry shader, no stage, other"
        );
    }

    // r1z4 (run 1158: the composite of the title is a rectangle list of three vertices with
    // COLOR and TEXCOORD, white and 0..1, over the whole target; it drew black under vk): a
    // pipeline the title declares for rectangles (type 19) drawn with the rectangle list
    // covers the whole target, and every attribute, position, colour and texture coordinates,
    // continues linearly into the implied fourth corner. VVL clean.
    #[test]
    fn gpu_vk_a_rectangle_list_covers_its_four_corners_with_every_attribute() {
        if !in_vk("gpu_vk_a_rectangle_list_covers_its_four_corners_with_every_attribute") {
            return;
        }
        check_rect_draw("rect type", 19);
    }

    // r1z4: a pipeline declared for triangles (type 3) drawn with the console's rectangle list
    // at the draw (IA topology 17) is a rectangle draw too: the pipeline for it gets the
    // geometry stage. VVL clean.
    #[test]
    fn gpu_vk_a_rectangle_list_into_a_triangle_pipeline_is_completed_too() {
        if !in_vk("gpu_vk_a_rectangle_list_into_a_triangle_pipeline_is_completed_too") {
            return;
        }
        check_rect_draw("triangle type", 3);
    }

    // ---- T2.7: the bind path's memo (CPU) -----------------------------------------------------

    /// A stage reading `user_data`, root CBVs `cbvs` and root SRVs `srvs`.
    fn stage_host(user_data: Vec<UserData>, cbvs: Vec<u8>, srvs: Vec<u8>) -> HostShader {
        let mut h = host_shader(Vec::new(), user_data, srvs, Vec::new());
        h.root_cbvs = cbvs;
        h
    }

    // Wave 28A: a stage's view plan is `bind_stage`'s walk of its root views (CBVs, SRVs,
    // UAVs, in order), each with the bias `bind_stage` finds and `special` on every slot it
    // gives itself (memory path, TLAS, host slots); `plain_views` exactly when `host_views`
    // passes whatever the switches.
    #[test]
    fn vk_cpu_w28a_view_plan_is_bind_stages_walk() {
        let walk = |t: &Translated, f: &StageFacts| -> Vec<(RootViewKind, u8, bool, bool)> {
            view_slots(&t.host)
                .into_iter()
                .flat_map(|(k, s)| s.iter().map(move |&s| (k, s)))
                .map(|(k, s)| {
                    let special = s == victory_shader::emit::SLOT_MEMORY
                        || s == victory_shader::emit::SLOT_FAULTS
                        || crate::vkrt::is_tlas_slot(s)
                        || s >= HOST_SLOTS;
                    (k, s, f.biased(&t.host, s), special)
                })
                .collect()
        };
        let plan = |f: &StageFacts| -> Vec<(RootViewKind, u8, bool, bool)> {
            f.views
                .iter()
                .map(|v| (v.kind, v.slot, v.biased, v.special))
                .collect()
        };
        let mut h = stage_host(
            vec![
                user(0, 2, RootType::Other(USER_VIEW_BIAS), 0),
                user(1, 70, RootType::Other(USER_VIEW_BIAS), 0),
                user(2, 3, RootType::Constants, 0),
            ],
            vec![1],
            vec![2, SLOT_STRIDES, 70],
        );
        h.root_uavs = vec![5];
        let t = Translated {
            host: h,
            used: Vec::new(),
            stores: false,
        };
        let f = StageFacts::of(&t);
        assert_eq!(plan(&f), walk(&t, &f));
        assert_eq!(
            plan(&f),
            vec![
                (RootViewKind::Cbv, 1, false, false),
                (RootViewKind::Srv, 2, true, false),
                (RootViewKind::Srv, SLOT_STRIDES, false, true),
                (RootViewKind::Srv, 70, true, false),
                (RootViewKind::Uav, 5, false, false),
            ]
        );
        assert!(f.plain_views);
        assert!(host_views(&t.host, false).is_ok());
        for slots in [
            vec![victory_shader::emit::SLOT_MEMORY],
            vec![victory_shader::emit::SLOT_RECORDS],
            vec![HOST_SLOTS + 1],
        ] {
            let t = Translated {
                host: stage_host(Vec::new(), Vec::new(), slots.clone()),
                used: Vec::new(),
                stores: false,
            };
            let f = StageFacts::of(&t);
            assert!(!f.plain_views, "{slots:?}");
            assert_eq!(plan(&f), walk(&t, &f));
            assert!(f.views.iter().all(|v| v.special), "{slots:?}");
        }
    }

    // A stage's mask holds every root slot its user data and root views read; the strides
    // table is the backend's (no slot); title memory, the bindless records and a lifted
    // ray-tracing structure can change with no root call, so such a stage has no mask.
    #[test]
    fn vk_cpu_t27_stage_roots_are_the_slots_a_stage_reads() {
        let h = stage_host(
            vec![
                user(0, 0, RootType::Constants, 0),
                user(1, 2, RootType::Table, 0),
                user(2, 4, RootType::Other(USER_VIEW_ADDRESS), 1),
            ],
            vec![1],
            vec![3, SLOT_STRIDES],
        );
        assert_eq!(stage_roots(&h), Some(0b1_1111));
        let mut uav = stage_host(Vec::new(), Vec::new(), Vec::new());
        uav.root_uavs = vec![6];
        assert_eq!(stage_roots(&uav), Some(1 << 6));
        // Slots from 63 up share the top bit.
        let high = stage_host(
            vec![user(0, 70, RootType::Constants, 0)],
            Vec::new(),
            Vec::new(),
        );
        assert_eq!(stage_roots(&high), Some(1 << 63));
        let mut b = BindMemo::default();
        b.set(64);
        assert_eq!(b.dirty, 1 << 63, "a high slot set marks the shared bit");
        // Nothing read: an empty mask (kept whatever roots change).
        assert_eq!(
            stage_roots(&stage_host(Vec::new(), Vec::new(), Vec::new())),
            Some(0)
        );
        for (what, h) in [
            (
                "memory directory",
                stage_host(
                    Vec::new(),
                    Vec::new(),
                    vec![victory_shader::emit::SLOT_MEMORY],
                ),
            ),
            (
                "memory base word",
                stage_host(
                    vec![user(0, 0, RootType::Other(USER_MEMORY_BASE), 0)],
                    Vec::new(),
                    Vec::new(),
                ),
            ),
            (
                "bindless records",
                stage_host(
                    Vec::new(),
                    Vec::new(),
                    vec![victory_shader::emit::SLOT_RECORDS],
                ),
            ),
            (
                "lifted TLAS",
                stage_host(Vec::new(), Vec::new(), vec![crate::vkrt::SLOT_TLAS_BASE]),
            ),
        ] {
            assert_eq!(stage_roots(&h), None, "{what}");
        }
    }

    // The memo builds only on a complete bind of the same pipeline under the same heaps, with
    // the switch on and no more stages than it keeps; then it keeps exactly the stages none of
    // whose slots were set since, and a stage with no mask never.
    #[test]
    fn vk_cpu_t27_memo_keeps_only_untouched_stages_of_the_same_bind() {
        let (p, q, h) = (0x1000usize, 0x2000usize, 7u64);
        let mut m = BindMemo::default();
        assert!(!m.start(true, p, h, 3), "nothing to build on yet");
        let mut stages = [None; MEMO_STAGES];
        stages[0] = Some(0b0011);
        stages[1] = Some(0b0100);
        stages[2] = None;
        m.done(p, h, stages, Some(0b1000));
        assert_eq!(m.dirty, 0);
        // Slot 2 set: stage 1 rebinds, stage 0 keeps, stage 2 (no mask) always rebinds.
        m.set(2);
        let mut probe = m;
        assert!(probe.start(true, p, h, 3));
        let partial = true;
        assert!(probe.keeps(partial, 0));
        assert!(!probe.keeps(partial, 1));
        assert!(!probe.keeps(partial, 2));
        assert!(probe.keeps_uavs(partial), "slot 3 not set");
        assert!(
            !probe.start(true, p, h, 3),
            "a started bind is no base until done"
        );
        // Slot 3 set: the claims are made again.
        let mut uavs = m;
        uavs.set(3);
        assert!(uavs.start(true, p, h, 3));
        assert!(!uavs.keeps_uavs(true));
        // Another pipeline, other heaps, the switch off, too many stages: a whole bind.
        for (on, pipe, heaps, n) in [
            (true, q, h, 3),
            (true, p, h + 1, 3),
            (false, p, h, 3),
            (true, p, h, MEMO_STAGES + 1),
        ] {
            let mut t = m;
            assert!(!t.start(on, pipe, heaps, n), "{on} {pipe:#x} {heaps} {n}");
            assert!(!t.keeps(false, 0) && !t.keeps_uavs(false));
        }
        // A finished bind clears the slots set and takes the new masks.
        let mut d = m;
        let mut next = [None; MEMO_STAGES];
        next[0] = Some(1);
        d.done(q, h, next, None);
        assert_eq!(
            (d.dirty, d.base, d.stages()[0], d.uavs()),
            (0, Some((q, h)), Some(1), None)
        );
        assert!(d.start(true, q, h, 1));
        assert!(!d.keeps_uavs(true), "no UAV mask: claimed at every bind");
    }

    // Root calls: a value equal to the slot's is no change (generation and memo stay); any
    // other bumps the generation and marks the slot, for its bind point only; with the switch
    // off every call counts, as before.
    #[test]
    fn vk_cpu_t27_root_calls_mark_only_real_changes_per_bind_point() {
        let mut roots = [Vec::new(), Vec::new()];
        let mut generation = [0u64; 2];
        let mut memo = [BindMemo::default(); 2];
        let mut spare = Vec::new();
        macro_rules! at {
            ($i:expr) => {
                RootsMut {
                    roots: &mut roots[$i],
                    generation: &mut generation[$i],
                    memo: &mut memo[$i],
                    spare: &mut spare,
                }
            };
        }
        put_root(at!(0), 3, Root::Table(0x40), true);
        assert_eq!(
            (generation, memo[0].dirty, memo[1].dirty),
            ([1, 0], 1 << 3, 0)
        );
        memo[0].done(1, 0, [None; MEMO_STAGES], None);
        put_root(at!(0), 3, Root::Table(0x40), true);
        assert_eq!(
            (generation[0], memo[0].dirty),
            (1, 0),
            "the same table again"
        );
        put_root(at!(0), 3, Root::Table(0x80), true);
        assert_eq!((generation[0], memo[0].dirty), (2, 1 << 3));
        put_root(at!(0), 3, Root::View(0x80), true);
        assert_eq!(generation[0], 3, "a view where a table was is a change");
        // Compute: its own generation and memo.
        put_constants(at!(1), 1, &[5, 6], 0, true);
        assert_eq!((generation, memo[1].dirty), ([3, 1], 1 << 1));
        memo[1].done(2, 0, [None; MEMO_STAGES], None);
        put_constants(at!(1), 1, &[5, 6], 0, true);
        put_constants(at!(1), 1, &[6], 1, true);
        assert_eq!((generation[1], memo[1].dirty), (1, 0), "the words it holds");
        put_constants(at!(1), 1, &[7], 1, true);
        assert_eq!((generation[1], memo[1].dirty), (2, 1 << 1));
        assert_eq!(roots[1][1], Root::Constants(vec![5, 7]));
        // Past the words it holds: a change (the slot grows).
        put_constants(at!(1), 1, &[], 4, true);
        assert_eq!(
            (generation[1], &roots[1][1]),
            (3, &Root::Constants(vec![5, 7, 0, 0]))
        );
        assert_eq!(memo[0].dirty, 1 << 3, "graphics untouched by compute");
        // Switch off: equal values still count.
        put_root(at!(0), 3, Root::View(0x80), false);
        put_constants(at!(1), 1, &[5], 0, false);
        assert_eq!(generation, [4, 4]);
    }

    // Root constants past the user-data words' inline cap keep every word, zeros before the
    // first offset set, and a slot that becomes constants again takes a buffer an earlier slot
    // gave back (no allocation); a stage reads the same words through either.
    #[test]
    fn vk_cpu_t27_constants_past_the_inline_cap_reuse_spare_buffers() {
        let mut roots = Vec::new();
        let mut generation = 0u64;
        let mut memo = BindMemo::default();
        let mut spare = Vec::new();
        macro_rules! at {
            () => {
                RootsMut {
                    roots: &mut roots,
                    generation: &mut generation,
                    memo: &mut memo,
                    spare: &mut spare,
                }
            };
        }
        let words: Vec<u32> = (100..180).collect();
        put_constants(at!(), 2, &words[..40], 10, true);
        put_constants(at!(), 2, &words[40..], 50, true);
        let Root::Constants(c) = &roots[2] else {
            panic!("constants");
        };
        assert_eq!(c.len(), 90);
        assert!(c[..10].iter().all(|&w| w == 0));
        assert_eq!(&c[10..], &words[..]);
        let ptr = c.as_ptr();
        let data: Vec<UserData> = (0..80)
            .map(|i| user(i, 2, RootType::Constants, i + 10))
            .collect();
        let none = |_: u64| None;
        let read = |roots: &[Root]| {
            user_words(&data, 80, roots, none, none, None)
                .expect("no memory path")
                .words
                .to_vec()
        };
        assert_eq!(read(&roots), words);
        // A table over it gives the buffer back; constants on another slot take it.
        put_root(at!(), 2, Root::Table(0x10), true);
        assert_eq!(spare.len(), 1);
        put_constants(at!(), 5, &words, 10, true);
        let Root::Constants(c) = &roots[5] else {
            panic!("constants");
        };
        assert_eq!(c.as_ptr(), ptr, "the spare buffer, not a new one");
        assert!(c[..10].iter().all(|&w| w == 0), "emptied before reuse");
        assert_eq!(&c[10..], &words[..]);
        assert!(spare.is_empty());
        let data5: Vec<UserData> = (0..80)
            .map(|i| user(i, 5, RootType::Constants, i + 10))
            .collect();
        assert_eq!(
            user_words(&data5, 80, &roots, none, none, None)
                .expect("no memory path")
                .words
                .to_vec(),
            words
        );
        // At most SPARE_CONSTANTS are kept, and no empty buffer.
        let mut many = Vec::new();
        for _ in 0..SPARE_CONSTANTS + 4 {
            keep_spare(&mut many, vec![1]);
        }
        keep_spare(&mut many, Vec::new());
        assert_eq!(many.len(), SPARE_CONSTANTS);
    }

    /// The draw path's bind as `Side::draw_timed` makes it, over a model recorder that keeps
    /// each stage's words until they are set again (`Recorder::set_user_data`): `stages` are
    /// the pipeline's stages (their user data), `heap` the bound heap's start. Returns the
    /// stages given to the recorder.
    #[allow(clippy::too_many_arguments)]
    fn model_bind(
        memo: &mut BindMemo,
        last: &mut Option<(usize, u64, u64)>,
        recorder: &mut [Vec<u32>; MEMO_STAGES],
        pipeline: usize,
        generation: u64,
        heap: u64,
        stages: &[Vec<UserData>],
        roots: &[Root],
    ) -> usize {
        let words = |data: &[UserData]| {
            user_words(data, 8, roots, |_| Some(heap), |_| None, None)
                .expect("no memory path")
                .words
                .to_vec()
        };
        let key = (pipeline, generation, heap);
        if *last == Some(key) {
            return 0;
        }
        *last = None;
        let partial = memo.start(true, pipeline, heap, stages.len());
        let mut masks = if partial {
            memo.stages()
        } else {
            [None; MEMO_STAGES]
        };
        let mut bound = 0;
        for (i, data) in stages.iter().enumerate() {
            if memo.keeps(partial, i) {
                continue;
            }
            recorder[i] = words(data);
            bound += 1;
            masks[i] = stage_roots(&stage_host(data.clone(), Vec::new(), Vec::new()));
        }
        memo.done(pipeline, heap, masks, None);
        *last = Some(key);
        bound
    }

    // Exactness: over a long random run of root calls (tables, constants past the inline cap,
    // views, equal values), pipeline changes and heap changes, the model recorder's words after
    // every bind with the memo are those of a full bind, for graphics and compute alike; and
    // the memo keeps a good share of the stages.
    #[test]
    fn vk_cpu_t27_memo_binds_give_the_words_of_a_full_bind() {
        let t = |slot: u8, dword: u32, i: u32| user(i, slot, RootType::Table, dword);
        let k = |slot: u8, dword: u32, i: u32| user(i, slot, RootType::Constants, dword);
        // Two graphics pipelines (vertex / pixel, and a three-stage one) and one compute one.
        let gfx: [Vec<Vec<UserData>>; 2] = [
            vec![vec![k(0, 0, 0), t(1, 0, 1)], vec![t(2, 0, 0), k(3, 70, 1)]],
            vec![
                vec![k(0, 1, 0)],
                vec![t(4, 0, 0)],
                vec![k(3, 0, 0), t(2, 0, 1)],
            ],
        ];
        let cmp: Vec<Vec<UserData>> = vec![vec![k(0, 2, 0), t(5, 0, 1), k(6, 0, 2)]];
        let mut roots = [Vec::new(), Vec::new()];
        let mut generation = [0u64; 2];
        let mut memo = [BindMemo::default(); 2];
        let mut spare = Vec::new();
        let mut last = [None; 2];
        let mut rec = [
            std::array::from_fn::<_, MEMO_STAGES, _>(|_| Vec::new()),
            std::array::from_fn::<_, MEMO_STAGES, _>(|_| Vec::new()),
        ];
        let (mut pipe, mut heap) = (0usize, 0x1_0000u64);
        let (mut bound, mut binds) = (0usize, 0usize);
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        for _ in 0..20_000 {
            let point = next(2) as usize;
            let slot = next(7) as u32;
            let r = RootsMut {
                roots: &mut roots[point],
                generation: &mut generation[point],
                memo: &mut memo[point],
                spare: &mut spare,
            };
            match next(10) {
                0..=2 => put_root(r, slot, Root::Table(0x1_0000 + 0x40 * next(4)), true),
                3 => put_root(r, slot, Root::View(0x9000 + next(3)), true),
                4..=6 => {
                    let n = 1 + next(80) as usize;
                    let v: Vec<u32> = (0..n).map(|_| next(3) as u32).collect();
                    put_constants(r, slot, &v, next(4) as u32, true);
                }
                7 => pipe = next(2) as usize,
                8 if next(8) == 0 => heap = 0x1_0000 - 0x100 * next(2),
                _ => {}
            }
            // A draw and a dispatch.
            let stages = &gfx[pipe];
            let p = 0x100 + pipe;
            bound += model_bind(
                &mut memo[0],
                &mut last[0],
                &mut rec[0],
                p,
                generation[0],
                heap,
                stages,
                &roots[0],
            );
            binds += stages.len();
            bound += model_bind(
                &mut memo[1],
                &mut last[1],
                &mut rec[1],
                0x300,
                generation[1],
                heap,
                &cmp,
                &roots[1],
            );
            binds += cmp.len();
            for (point, stages) in [(0, stages), (1, &cmp)] {
                for (i, data) in stages.iter().enumerate() {
                    let full = user_words(data, 8, &roots[point], |_| Some(heap), |_| None, None)
                        .expect("no memory path")
                        .words
                        .to_vec();
                    assert_eq!(rec[point][i], full, "bind point {point}, stage {i}");
                }
            }
        }
        assert!(
            bound * 2 < binds,
            "the memo kept most stages: {bound} of {binds} bound"
        );
    }

    // ---- H23 (`VICTORY_VK_REC_OPT`, CPU) ------------------------------------------------------

    fn h23_layout(words: u32, views: &[(u32, RootViewKind)]) -> RootLayout {
        RootLayout {
            user_data_words: words,
            root_views: views.to_vec(),
            ..Default::default()
        }
    }

    // A stage keep holds only for the same shader and translation, the same layout (word count
    // and views), the same heaps, and none of its roots set since; a stage given in full with
    // no mask, or a layout past `KEEP_VIEWS`, is never kept.
    #[test]
    fn vk_cpu_h23_a_stage_keep_needs_the_same_shader_layout_heaps_and_roots() {
        let l = h23_layout(3, &[(0, RootViewKind::Cbv), (1, RootViewKind::Srv)]);
        let mut m = BindMemo::default();
        let ids = (0x1000, 0x2000);
        let mask = root_bit(3) | root_bit(70);
        assert_eq!(
            m.stage_keeps_ids(Stage::Vertex, ids, &l, 1),
            None,
            "nothing kept"
        );
        m.stage_done_ids(Stage::Vertex, Some(ids), &l, 1, Some(mask));
        assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &l, 1), Some(mask));
        // Another stage keeps its own.
        assert_eq!(m.stage_keeps_ids(Stage::Pixel, ids, &l, 1), None);
        assert_eq!(
            m.stage_keeps_ids(Stage::Vertex, (0x1000, 0x2001), &l, 1),
            None
        );
        assert_eq!(
            m.stage_keeps_ids(Stage::Vertex, (0x1001, 0x2000), &l, 1),
            None
        );
        assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &l, 2), None, "heaps");
        for other in [
            h23_layout(4, &[(0, RootViewKind::Cbv), (1, RootViewKind::Srv)]),
            h23_layout(3, &[(0, RootViewKind::Cbv), (1, RootViewKind::Uav)]),
            h23_layout(3, &[(0, RootViewKind::Cbv), (2, RootViewKind::Srv)]),
            h23_layout(3, &[(0, RootViewKind::Cbv)]),
            h23_layout(
                3,
                &[
                    (0, RootViewKind::Cbv),
                    (1, RootViewKind::Srv),
                    (2, RootViewKind::Srv),
                ],
            ),
        ] {
            assert_eq!(
                m.stage_keeps_ids(Stage::Vertex, ids, &other, 1),
                None,
                "{other:?}"
            );
        }
        // Parts of the layout `bind_stage` does not read do not matter.
        let mut same = l.clone();
        same.push_base = 64;
        same.bounded = 1;
        assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &same, 1), Some(mask));
        // A root it does not read leaves it; one it reads (or any from 63 up) does not.
        m.set(5);
        assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &l, 1), Some(mask));
        m.set(90);
        assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &l, 1), None);
        m.stage_done_ids(Stage::Vertex, Some(ids), &l, 1, Some(mask));
        m.set(3);
        assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &l, 1), None);
        // A complete bind of the T2.7 memo does not clear what a stage was set since.
        m.done(1, 1, [None; MEMO_STAGES], None);
        assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &l, 1), None);
        // No mask (a miss, or what roots do not say), or no translation: nothing kept.
        m.stage_done_ids(Stage::Vertex, Some(ids), &l, 1, None);
        assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &l, 1), None);
        m.stage_done_ids(Stage::Vertex, Some(ids), &l, 1, Some(mask));
        m.stage_done_ids(Stage::Vertex, None, &l, 1, Some(mask));
        assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &l, 1), None);
        // Forgotten.
        m.stage_done_ids(Stage::Vertex, Some(ids), &l, 1, Some(mask));
        m.stage_forget(Stage::Vertex);
        assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &l, 1), None);
        // A layout with more root views than a keep holds.
        let views: Vec<(u32, RootViewKind)> = (0..=KEEP_VIEWS as u32)
            .map(|r| (r, RootViewKind::Srv))
            .collect();
        let wide = h23_layout(3, &views);
        m.stage_done_ids(Stage::Vertex, Some(ids), &wide, 1, Some(mask));
        assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &wide, 1), None);
    }

    /// One stage of a model pipeline for the H23 model: its Vulkan stage, its shader (by id),
    /// its user data and its layout.
    type H23Stage = (Stage, usize, Vec<UserData>, RootLayout);

    /// What the model recorder holds for a Vulkan stage: the shader, the layout and the words
    /// it was last given.
    type H23Held = Option<(usize, RootLayout, Vec<u32>)>;

    /// The draw path's bind as `Side::draw_timed` makes it with H23 (`keep`) or without, over a
    /// model recorder that keeps each Vulkan stage's arguments until that stage is given
    /// arguments again, whatever the pipeline. Returns (stages given, stages kept by H23).
    #[allow(clippy::too_many_arguments)]
    fn h23_model_bind(
        memo: &mut BindMemo,
        last: &mut Option<(usize, u64, u64)>,
        recorder: &mut [H23Held; KEEP_STAGES],
        pipeline: usize,
        generation: u64,
        heap: u64,
        stages: &[H23Stage],
        roots: &[Root],
        keep: bool,
    ) -> (usize, usize) {
        let key = (pipeline, generation, heap);
        if *last == Some(key) {
            return (0, 0);
        }
        *last = None;
        let partial = memo.start(true, pipeline, heap, stages.len());
        let mut masks = if partial {
            memo.stages()
        } else {
            [None; MEMO_STAGES]
        };
        let (mut bound, mut kept) = (0, 0);
        for (i, (stage, id, data, layout)) in stages.iter().enumerate() {
            if memo.keeps(partial, i) {
                continue;
            }
            let ids = (*id, *id + 1);
            if keep && let Some(m) = memo.stage_keeps_ids(*stage, ids, layout, heap) {
                masks[i] = Some(m);
                kept += 1;
                continue;
            }
            let words = user_words(
                data,
                layout.user_data_words as usize,
                roots,
                |_| Some(heap),
                |_| None,
                None,
            )
            .expect("no memory path")
            .words
            .to_vec();
            recorder[*stage as usize] = Some((*id, layout.clone(), words));
            bound += 1;
            let mask = stage_roots(&stage_host(data.clone(), Vec::new(), Vec::new()));
            masks[i] = mask;
            memo.stage_done_ids(*stage, Some(ids), layout, heap, mask);
        }
        memo.done(pipeline, heap, masks, None);
        *last = Some(key);
        (bound, kept)
    }

    // Exactness of the keep across pipelines: over a long random run of root calls, pipeline
    // changes between pipelines that share shaders (some with another layout for the same
    // shader) and heap changes, the model recorder holds after every draw, for each stage of
    // the draw's pipeline, exactly what a full bind of that stage gives; and the keep gives a
    // good share of the stages T2.7 alone gives again.
    #[test]
    fn vk_cpu_h23_stage_keeps_across_pipelines_give_the_words_of_a_full_bind() {
        let t = |slot: u8, dword: u32, i: u32| user(i, slot, RootType::Table, dword);
        let k = |slot: u8, dword: u32, i: u32| user(i, slot, RootType::Constants, dword);
        let l2 = h23_layout(2, &[(0, RootViewKind::Cbv)]);
        let l3 = h23_layout(3, &[(0, RootViewKind::Cbv)]);
        let l2b = h23_layout(2, &[(1, RootViewKind::Cbv)]);
        // Shaders: vertex 1 and 2, pixel 10 and 11, geometry 20.
        let vs1 = vec![k(0, 0, 0), t(1, 0, 1)];
        let vs2 = vec![k(0, 1, 0)];
        let ps10 = vec![t(2, 0, 0), k(3, 0, 1)];
        let ps11 = vec![t(4, 0, 0), k(3, 1, 1), k(5, 0, 2)];
        let gs20 = vec![k(6, 0, 0)];
        let s = |st: Stage, id: usize, d: &Vec<UserData>, l: &RootLayout| -> H23Stage {
            (st, id, d.clone(), l.clone())
        };
        let pipes: Vec<Vec<H23Stage>> = vec![
            vec![
                s(Stage::Vertex, 1, &vs1, &l2),
                s(Stage::Pixel, 10, &ps10, &l2),
            ],
            vec![
                s(Stage::Vertex, 1, &vs1, &l2),
                s(Stage::Pixel, 11, &ps11, &l3),
            ],
            vec![
                s(Stage::Vertex, 2, &vs2, &l2),
                s(Stage::Pixel, 10, &ps10, &l2),
            ],
            vec![
                s(Stage::Vertex, 1, &vs1, &l2),
                s(Stage::Geometry, 20, &gs20, &l2),
                s(Stage::Pixel, 11, &ps11, &l3),
            ],
            // The same vertex shader with another layout: never kept from the others.
            vec![
                s(Stage::Vertex, 1, &vs1, &l2b),
                s(Stage::Pixel, 10, &ps10, &l3),
            ],
        ];
        for keep in [false, true] {
            let mut roots = Vec::new();
            let mut generation = 0u64;
            let mut memo = BindMemo::default();
            let mut spare = Vec::new();
            let mut last = None;
            let mut rec: [H23Held; KEEP_STAGES] = Default::default();
            let (mut pipe, mut heap) = (0usize, 0x1_0000u64);
            let (mut bound, mut kept) = (0usize, 0usize);
            let mut seed = 0x2545_f491_4f6c_dd1du64;
            let mut next = |n: u64| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed % n
            };
            for _ in 0..30_000 {
                let slot = next(7) as u32;
                let r = RootsMut {
                    roots: &mut roots,
                    generation: &mut generation,
                    memo: &mut memo,
                    spare: &mut spare,
                };
                match next(12) {
                    0..=1 => put_root(r, slot, Root::Table(0x1_0000 + 0x40 * next(4)), true),
                    2 => put_root(r, slot, Root::View(0x9000 + next(3)), true),
                    3..=4 => {
                        let n = 1 + next(4) as usize;
                        let v: Vec<u32> = (0..n).map(|_| next(3) as u32).collect();
                        put_constants(r, slot, &v, next(2) as u32, true);
                    }
                    5..=9 => pipe = next(pipes.len() as u64) as usize,
                    10 if next(16) == 0 => heap = 0x1_0000 - 0x100 * next(2),
                    _ => {}
                }
                let stages = &pipes[pipe];
                let (b, kx) = h23_model_bind(
                    &mut memo,
                    &mut last,
                    &mut rec,
                    0x100 + pipe,
                    generation,
                    heap,
                    stages,
                    &roots,
                    keep,
                );
                bound += b;
                kept += kx;
                for (stage, id, data, layout) in stages {
                    let full = user_words(
                        data,
                        layout.user_data_words as usize,
                        &roots,
                        |_| Some(heap),
                        |_| None,
                        None,
                    )
                    .expect("no memory path")
                    .words
                    .to_vec();
                    assert_eq!(
                        rec[*stage as usize],
                        Some((*id, layout.clone(), full)),
                        "keep {keep}, pipeline {pipe}, stage {stage:?}"
                    );
                }
            }
            if keep {
                assert!(
                    kept * 5 > bound,
                    "the keep across pipelines kept a good share: {kept} kept, {bound} bound"
                );
            } else {
                assert_eq!(kept, 0);
            }
        }
    }

    // ---- Wave 12B (`VICTORY_VK_RECORD_OPT`, CPU) ---------------------------------------------

    fn used(
        kind: victory_shader::ResourceType,
        root: RootType,
        slot: u8,
        offset: u32,
    ) -> victory_shader::UsedResource {
        victory_shader::UsedResource {
            kind,
            root,
            table_offset_dwords: offset,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot,
        }
    }

    // A shader's facts are what the bind path asked of its translation at every bind: the
    // memory path, the stage's root mask, which root views are biased (below and from slot
    // 64), and its table UAVs in `used` order with their slots' mask.
    #[test]
    fn vk_cpu_w12b_stage_facts_match_the_walks() {
        use victory_shader::ResourceType as R;
        let hosts = [
            stage_host(
                vec![
                    user(0, 0, RootType::Constants, 0),
                    user(1, 2, RootType::Table, 0),
                    user(2, 3, RootType::Other(USER_VIEW_BIAS), 0),
                    user(3, 70, RootType::Other(USER_VIEW_BIAS), 0),
                ],
                vec![1],
                vec![3, SLOT_STRIDES],
            ),
            stage_host(
                vec![user(0, 0, RootType::Other(USER_MEMORY_BASE), 0)],
                Vec::new(),
                Vec::new(),
            ),
            stage_host(
                Vec::new(),
                Vec::new(),
                vec![victory_shader::emit::SLOT_MEMORY],
            ),
            stage_host(Vec::new(), Vec::new(), Vec::new()),
        ];
        let used_list = vec![
            used(R::Srv, RootType::Table, 2, 0),
            used(R::Uav, RootType::Table, 5, 3),
            used(R::Uav, RootType::Other(9), 6, 0),
            used(R::Uav, RootType::Table, 1, 7),
            used(R::Cbv, RootType::Table, 4, 0),
        ];
        for (i, host) in hosts.into_iter().enumerate() {
            let t = Translated {
                host,
                used: used_list.clone(),
                stores: true,
            };
            let f = StageFacts::of(&t);
            assert_eq!(f.uses_memory, uses_memory(&t.host), "host {i}");
            assert_eq!(f.roots, stage_roots(&t.host), "host {i}");
            for slot in 0..=255u8 {
                let scan = t
                    .host
                    .user_data
                    .iter()
                    .any(|u| u.slot == slot && u.root == RootType::Other(USER_VIEW_BIAS));
                assert_eq!(f.biased(&t.host, slot), scan, "host {i} slot {slot}");
            }
            assert_eq!(&f.table_uavs[..], &[(5, 3), (1, 7)], "host {i}");
            assert_eq!(f.uav_roots, (1 << 5) | (1 << 1), "host {i}");
        }
        let empty = StageFacts::of(&translated(Vec::new(), Vec::new(), Vec::new(), Vec::new()));
        assert!(empty.table_uavs.is_empty());
        assert_eq!(empty.uav_roots, 0);
        assert_eq!(empty.roots, Some(0));
        assert!(!empty.uses_memory);
    }

    // A list's pipeline cache answers only for the key it was given, a key that maps to the
    // same entry replaces it, and a cleared cache (a new recording) answers nothing.
    #[test]
    fn vk_cpu_w12b_pipe_cache_answers_its_keys_only() {
        use ash::vk::Handle;
        let pipe = |n: u64| Pipeline {
            pipeline: vk::Pipeline::from_raw(n),
            layout: vk::PipelineLayout::null(),
            bind_point: vk::PipelineBindPoint::GRAPHICS,
            optimised: true,
            push: [victory_vk::shader::pipeline::StagePush::default(); 6],
            push_bytes: 0,
            robust: false,
            strip_cut: false,
            uav_writes: false,
        };
        let mut c: PipeCache<GfxKey> = PipeCache::new();
        let k1: GfxKey = (0x1000, [28, 0, 0, 0, 0, 0, 0, 0], 1, 45, 1, false);
        let mut k2 = k1;
        k2.5 = true;
        let mut k3 = k1;
        k3.1[0] = 10;
        assert_eq!(c.get(gfx_slot(&k1), &k1), None);
        c.put(gfx_slot(&k1), k1, pipe(1));
        assert_eq!(
            c.get(gfx_slot(&k1), &k1).map(|p| p.pipeline),
            Some(pipe(1).pipeline)
        );
        for other in [k2, k3] {
            assert_eq!(c.get(gfx_slot(&other), &other), None, "{other:?}");
        }
        // The same entry under another key: the newer key holds it.
        c.put(gfx_slot(&k1), k2, pipe(2));
        assert_eq!(c.get(gfx_slot(&k1), &k1), None);
        assert_eq!(
            c.get(gfx_slot(&k1), &k2).map(|p| p.pipeline),
            Some(pipe(2).pipeline)
        );
        c.clear();
        assert_eq!(c.get(gfx_slot(&k1), &k2), None);
        let mut m: PipeCache<usize> = PipeCache::new();
        for a in (0..64usize).map(|i| 0x7000_0000 + i * 0x340) {
            m.put(pipe_slot(a), a, pipe(a as u64));
            assert_eq!(
                m.get(pipe_slot(a), &a).map(|p| p.pipeline),
                Some(pipe(a as u64).pipeline)
            );
        }
        let hits = (0..64usize)
            .map(|i| 0x7000_0000 + i * 0x340)
            .filter(|a| m.get(pipe_slot(*a), a).is_some())
            .count();
        assert!(hits <= PIPE_CACHE, "a direct-mapped cache of {PIPE_CACHE}");
    }

    // ---- Wave 17A ------------------------------------------------------------------------

    #[test]
    fn w17a_settle_keeps_a_twin_only_for_a_dispatch_writing_it_unread() {
        let same = |a: &u32, b: &u32| a == b;
        // Pending: shadow maps 1 and 2. The next dispatch writes 1 and reads
        // texture 7 through an SRV: 1 stays pending, 2 goes back.
        assert_eq!(
            twins_settle_plan(&[1, 2], &[1], Some(&[7][..]), same),
            vec![false, true]
        );
        // It also reads 1 through an SRV: 1 goes back first.
        assert_eq!(
            twins_settle_plan(&[1, 2], &[1, 2], Some(&[1][..]), same),
            vec![true, false]
        );
        // A dispatch that may read anything (no translation, heap-indexed
        // views): everything goes back.
        assert_eq!(
            twins_settle_plan(&[1, 2], &[1, 2], None, same),
            vec![true, true]
        );
        assert!(twins_settle_plan(&[], &[1], None, same).is_empty());
    }

    /// W40-4 `VICTORY_VK_TWIN_LAZY_BACK`: a dispatch that does not name a
    /// pending twin's texture leaves it pending; one whose table SRVs name
    /// it, or that reads the view heap by index, sends it back first; with
    /// the switch off the Wave 17A rule (back before every dispatch not
    /// writing it) is kept, reason by reason.
    #[test]
    fn w40_lazy_twin_back_waits_for_a_reader() {
        let same = |a: &u32, b: &u32| a == b;
        use Settle::{Heap, Srv, Stay, Unwritten};
        // Pending: 1 and 2. A dispatch writing nothing twinned, reading 7.
        assert_eq!(
            twins_settle_why(&[1, 2], &[], Some(&[7][..]), true, same),
            vec![Stay, Stay],
            "an unrelated dispatch leaves both pending"
        );
        assert_eq!(
            twins_settle_why(&[1, 2], &[], Some(&[7][..]), false, same),
            vec![Unwritten, Unwritten],
            "=0: both go back"
        );
        // Writing 1, reading 2 through an SRV: 2 goes back, 1 stays.
        assert_eq!(
            twins_settle_why(&[1, 2], &[1], Some(&[2][..]), true, same),
            vec![Stay, Srv]
        );
        // Reading 1 through an SRV while writing it: back first, either way.
        for lazy in [true, false] {
            assert_eq!(
                twins_settle_why(&[1], &[1], Some(&[1][..]), lazy, same),
                vec![Srv]
            );
        }
        // Heap-indexed (or untranslated): everything goes back.
        for lazy in [true, false] {
            assert_eq!(
                twins_settle_why(&[1, 2], &[1], None, lazy, same),
                vec![Heap, Heap]
            );
        }
        // `=0` is the Wave 17A plan exactly.
        for (pending, writes, reads) in [
            (&[1u32, 2][..], &[1u32][..], Some(&[7u32][..])),
            (&[1, 2], &[1, 2], Some(&[1][..])),
            (&[1, 2], &[], None),
            (&[3], &[3], Some(&[][..])),
        ] {
            let old = twins_settle_plan(pending, writes, reads, same);
            let why = twins_settle_why(pending, writes, reads, false, same);
            assert_eq!(old, why.iter().map(|&s| s != Stay).collect::<Vec<_>>());
        }
    }

    /// One recording of twin uses, as the list side runs them with the
    /// switch on: per dispatch the copies into and back out of the twin of
    /// texture 1 (one subresource), with `Draw` flushing everything.
    #[derive(Clone, Copy)]
    enum Call {
        /// A dispatch writing texture 1's twin; `true`: also reading 1 by SRV.
        Shadow(bool),
        /// A dispatch writing nothing twinned.
        Other,
        /// A depth draw into texture 1 (marks it stale, flushes).
        DepthDraw,
        Close,
    }

    /// (copies into the twin, copies back) for `calls` with the deferral, and
    /// as before Wave 17A (a copy back after every shadow dispatch, a copy in
    /// whenever stale).
    fn w17a_simulate(calls: &[Call]) -> ((u32, u32), (u32, u32)) {
        let same = |a: &u32, b: &u32| a == b;
        let (mut stale, mut pending) = (true, false);
        let (mut into, mut back) = (0, 0);
        let (mut stale_old, mut into_old, mut back_old) = (true, 0, 0);
        for &c in calls {
            match c {
                Call::Shadow(reads) => {
                    let reads_v: Vec<u32> = if reads { vec![1] } else { vec![9] };
                    if pending
                        && twins_settle_plan(&[1u32], &[1], Some(reads_v.as_slice()), same)
                            == vec![true]
                    {
                        back += 1;
                        pending = false;
                    }
                    if !pending && stale {
                        into += 1;
                        stale = false;
                    }
                    pending = true;
                    if stale_old {
                        into_old += 1;
                        stale_old = false;
                    }
                    back_old += 1;
                }
                Call::Other => {
                    if pending && twins_settle_plan(&[1u32], &[], Some(&[][..]), same) == vec![true]
                    {
                        back += 1;
                        pending = false;
                    }
                }
                Call::DepthDraw | Call::Close => {
                    if pending {
                        back += 1;
                        pending = false;
                    }
                    if matches!(c, Call::DepthDraw) {
                        stale = true;
                        stale_old = true;
                    }
                }
            }
        }
        ((into, back), (into_old, back_old))
    }

    #[test]
    fn w17a_consecutive_shadow_dispatches_keep_the_twin_hot() {
        use Call::*;
        // Four tiled shadow dispatches in a row: one copy in, one back
        // (before: one in, four back).
        let (now, old) = w17a_simulate(&[
            Shadow(false),
            Shadow(false),
            Shadow(false),
            Shadow(false),
            Close,
        ]);
        assert_eq!(now, (1, 1));
        assert_eq!(old, (1, 4));
        // A depth draw between them: back before it, in again after it.
        let (now, old) = w17a_simulate(&[Shadow(false), DepthDraw, Shadow(false), Close]);
        assert_eq!(now, (2, 2));
        assert_eq!(old, (2, 2));
        // A dispatch that reads the depth texture through an SRV: the twin's
        // writes go back before it.
        let (now, _) = w17a_simulate(&[Shadow(false), Shadow(true), Close]);
        assert_eq!(now, (1, 2));
        // An unrelated dispatch in between: the twin's writes go back (it may
        // read the depth texture through a view not listed).
        let (now, _) = w17a_simulate(&[Shadow(false), Other, Shadow(false), Close]);
        assert_eq!(now, (1, 2));
    }

    #[test]
    fn w17a_discard_covers_only_whole_textures() {
        // The all-subresources form.
        assert!(discard_covers([u32::MAX, 0, 0, 0], (1, 6)));
        // Subresource index 0 of a one-subresource texture.
        assert!(discard_covers([0, 0, 0, 0], (1, 1)));
        assert!(!discard_covers([0, 0, 0, 0], (1, 6)));
        // An explicit range over every mip and slice, or past them.
        assert!(discard_covers([0, 1, 0, 6], (1, 6)));
        assert!(discard_covers([0, u32::MAX, 0, u32::MAX], (1, 3)));
        // One face of a cube, or from slice 1.
        assert!(!discard_covers([0, 1, 2, 1], (1, 6)));
        assert!(!discard_covers([0, 1, 1, 5], (1, 6)));
    }

    #[test]
    fn vk_cpu_wait_pipelines_env_honors_standard_and_larp_switches() {
        let none = |_: &str| None;
        assert!(
            !wait_pipelines_from(none),
            "default uses async pipelines (bounded wait) for normal play"
        );
        for key in [
            "WAIT_PIPELINES",
            "LARP_WAIT_PIPELINES",
            "VICTORY_WAIT_PIPELINES",
        ] {
            let off = |k: &str| (k == key).then(|| "0".to_string());
            assert!(!wait_pipelines_from(off), "{key}=0 must allow skipping");
            let on = |k: &str| (k == key).then(|| "1".to_string());
            assert!(wait_pipelines_from(on), "{key}=1 must enable full waits");
        }
        assert!(
            wait_pipelines_from(|k| (k == "VICTORY_ASYNC_PIPELINES").then(|| "0".to_string())),
            "VICTORY_ASYNC_PIPELINES=0 must enable full waits"
        );
        assert!(
            !wait_pipelines_from(|k| (k == "VICTORY_ASYNC_PIPELINES").then(|| "1".to_string())),
            "VICTORY_ASYNC_PIPELINES=1 must allow skipping"
        );
        // Explicit wait switch overrides VICTORY_ASYNC_PIPELINES=1.
        let both = |k: &str| match k {
            "VICTORY_WAIT_PIPELINES" => Some("1".to_string()),
            "VICTORY_ASYNC_PIPELINES" => Some("1".to_string()),
            _ => None,
        };
        assert!(wait_pipelines_from(both));
    }
}
