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

use victory_decode::root::{HostWord, Root, UserValue, Wants, host_word, user_value, view_bias};
use victory_mem::Range;
use victory_shader::RootType;
use victory_shader::emit::{
    HostShader, SLOT_STRIDES, USER_MEMORY_BASE, USER_VIEW_ADDRESS, USER_VIEW_BIAS, UserData,
};
use victory_vk::addr::AddrTable;
use victory_vk::backend::Backend;
use victory_vk::desc::heap::STRIDES_BYTES;
use victory_vk::list::{Bind, Recorded, Recorder};
use victory_vk::shader::dxil::{RootLayout, RootViewKind, Stage};
use victory_vk::shader::pipeline::{Pipeline, Ticket};
use victory_vk::submit::QueueKind;

use crate::object::This;
use crate::pipeline::Shader;

/// The longest a recording waits for a pipeline of the compile pool: past it
/// the recording fails (its list is skipped at Execute).
const TICKET_LIMIT: Duration = Duration::from_secs(10);

/// The first title root slot that is the host's: slots from here up are
/// ours (`victory_shader::emit`: `ROOT_CBV0` 224, the strides table 255, the
/// memory directory 254, ...), no title root parameter.
const HOST_SLOTS: u8 = 224;

/// The vk backend, when this process runs on it and it was made.
fn active() -> Option<&'static Backend> {
    if crate::backend::selected() != crate::backend::Backend::Vk {
        return None;
    }
    crate::backend::vk()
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
}

const SKIPS: usize = 6;
const SKIP_NAMES: [&str; SKIPS] = [
    "no vk pipeline set",
    "pipeline refused",
    "wrong kind of pipeline",
    "memory directory path",
    "host-owned root view",
    "recording failed",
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
    /// Lists named by an Execute after one that took their recording.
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
}

/// The counters of [`Counts`], by place in [`COUNTS`].
#[derive(Clone, Copy)]
enum C {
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
}
const COUNTERS: usize = C::ViewMisses as usize + 1;

static COUNTS: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];
static SKIPPED: [AtomicU64; SKIPS] = [const { AtomicU64::new(0) }; SKIPS];

fn count(which: C, n: u64) {
    COUNTS[which as usize].fetch_add(n, Relaxed);
}

/// The longest wait so far, as a maximum.
fn count_longest(us: u64) {
    COUNTS[C::WaitLongest as usize].fetch_max(us, Relaxed);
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
    }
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
        "vk lists (per 600 frames)"
    );
}

// ---- user data (pure) -------------------------------------------------

/// The user-data words of a stage and what was not as the title should have
/// set it.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Words {
    pub words: Vec<u32>,
    /// Arguments the shader reads that the title did not set (as 0).
    pub unset: u32,
    /// Tables outside every bound heap (as 0).
    pub outside: u32,
    /// Buffer-view addresses asked for and not there (as 0).
    pub no_address: u32,
    /// Host values this build does not know (as 0).
    pub unknown: u32,
}

/// The words of `len` dwords of user data a translated stage reads
/// (`draw::State::user_value` and `host_word`, without the D3D12 host):
/// `roots` is the title's root array of the stage's bind point,
/// `heap_start` gives the start of the bound heap that holds a table's
/// handle, `buffer_address` the title address of the buffer view at a table
/// entry's handle. `Err` for a shader that finds title memory by address
/// (`USER_MEMORY_BASE`): not supported under vk.
pub(crate) fn user_words(
    user_data: &[UserData],
    len: usize,
    roots: &[Root],
    heap_start: impl Fn(u64) -> Option<u64>,
    buffer_address: impl Fn(u64) -> Option<u64>,
) -> Result<Words, Skip> {
    let mut out = Words {
        words: vec![0; len],
        ..Words::default()
    };
    for u in user_data {
        let root = roots.get(usize::from(u.slot));
        let value = match u.root {
            RootType::Other(kind) => {
                let which = match kind {
                    USER_MEMORY_BASE => return Err(Skip::MemoryPath),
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
/// table (`SLOT_STRIDES`) is ours to give.
pub(crate) fn host_views(host: &HostShader) -> Result<(), Skip> {
    for (_, slots) in view_slots(host) {
        for &slot in slots {
            if slot < HOST_SLOTS || slot == SLOT_STRIDES {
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

// ---- the list's side --------------------------------------------------

/// Where a list's recording is.
enum Phase {
    /// Recording.
    Open(Recorder),
    /// Closed, waiting for its Execute.
    Closed(Recorded),
    /// Failed (the reason): skipped at Execute.
    Failed(String),
    /// Its recording went to the submitter (or is dropped).
    Submitted,
}

/// What an Execute finds on a list.
pub(crate) enum Take {
    Ready(Box<Recorded>),
    /// Named again after its recording went.
    Twice,
    NotClosed,
    Failed(String),
}

/// A title list under vk.
pub(crate) struct Side {
    b: &'static Backend,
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
}

/// A side for a list made now, or `None` when the title's calls do not go to
/// the vk backend. `pipeline` is the list's initial pipeline.
pub(crate) fn new_side(pipeline: This) -> Option<Side> {
    let b = active()?;
    let mut side = Side {
        b,
        snap: b.addr(),
        phase: Phase::Submitted,
        roots: [Vec::new(), Vec::new()],
        pipeline: pipeline as usize,
        heaps: [0; 2],
        failed: None,
    };
    side.begin();
    Some(side)
}

/// Sets `roots[slot]`, growing the array.
fn set_root(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

impl Drop for Side {
    fn drop(&mut self) {
        self.discard();
    }
}

impl Side {
    /// Begins a recording (`Recorder::begin`), or fails the list.
    fn begin(&mut self) {
        self.snap = self.b.addr();
        let heaps = self.b.heap.addrs(&self.b.samplers);
        self.phase = match Recorder::begin(&self.b.dev, &self.b.arenas, &self.b.writer, heaps) {
            Ok(r) => Phase::Open(r),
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
    /// `Drop for Recorder`, a closed one that was never submitted by us.
    fn discard(&mut self) {
        if let Phase::Closed(r) = std::mem::replace(&mut self.phase, Phase::Submitted) {
            self.b.arenas.give_back(r.arena);
        }
    }

    /// `Reset[X]`: the old recording is dropped, a new one begins with
    /// `pipeline` bound and nothing else.
    pub(crate) fn reset(&mut self, pipeline: This) {
        self.discard();
        self.roots = [Vec::new(), Vec::new()];
        self.heaps = [0; 2];
        self.pipeline = pipeline as usize;
        self.failed = None;
        self.begin();
    }

    /// `Close`: the recording becomes a `Recorded` (or the list's error).
    pub(crate) fn close(&mut self) {
        if !matches!(self.phase, Phase::Open(_)) {
            // Closed twice, or never begun: what it was stays.
            return;
        }
        let Phase::Open(rec) = std::mem::replace(&mut self.phase, Phase::Submitted) else {
            return;
        };
        if let Some(why) = self.failed.take() {
            drop(rec);
            self.phase = Phase::Failed(why);
            return;
        }
        self.phase = match rec.finish() {
            Ok(r) => {
                count(C::Recorded, 1);
                Phase::Closed(r)
            }
            Err(e) => {
                tracing::error!(error = %e, "vk: a list recording cannot finish");
                Phase::Failed(format!("finish: {e}"))
            }
        };
    }

    /// What `ExecuteCommandLists` takes of this list.
    pub(crate) fn take(&mut self) -> Take {
        match std::mem::replace(&mut self.phase, Phase::Submitted) {
            Phase::Closed(r) => Take::Ready(Box::new(r)),
            Phase::Submitted => Take::Twice,
            Phase::Failed(why) => {
                self.phase = Phase::Failed(why.clone());
                Take::Failed(why)
            }
            Phase::Open(rec) => {
                self.phase = Phase::Open(rec);
                Take::NotClosed
            }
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
        self.heaps = [0; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                self.heaps[usize::from(samplers)] = h as usize;
            }
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        set_root(
            &mut self.roots[usize::from(compute)],
            slot,
            Root::Table(handle),
        );
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        set_root(
            &mut self.roots[usize::from(compute)],
            slot,
            Root::View(address),
        );
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = &mut self.roots[usize::from(compute)];
        let s = slot as usize;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set_root(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
            }
            c[offset as usize..end].copy_from_slice(values);
        }
    }

    /// `Dispatch` / `DispatchX`.
    pub(crate) fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        count(C::Dispatches, 1);
        let Side {
            b,
            snap,
            phase,
            roots,
            pipeline,
            heaps,
            failed,
        } = self;
        let b: &'static Backend = *b;
        let Phase::Open(rec) = phase else {
            skip(Skip::Failed, "dispatch on a list that is not recording");
            return;
        };
        if failed.is_some() {
            skip(Skip::Failed, "dispatch after a failure");
            return;
        }
        let this = *pipeline as This;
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
        let pipe = match wait_ticket(b, ticket) {
            Ok(p) => p,
            Err(Wait::Failed(why)) => {
                skip(Skip::Refused, &why);
                return;
            }
            Err(Wait::TimedOut(why)) => {
                tracing::error!(%why, "vk: a recording fails");
                *failed = Some(why);
                skip(Skip::Failed, "a pipeline did not come");
                return;
            }
        };
        let args = Args {
            b,
            roots: &roots[1],
            heaps,
            bind: Bind::Compute,
        };
        if let Err(why) = args.bind_stage(snap, rec, Stage::Compute, shader, root) {
            skip(why, "dispatch");
            return;
        }
        rec.set_pipeline(&pipe);
        rec.dispatch(x, y, z);
    }
}

/// What a stage's arguments are read from.
struct Args<'a> {
    b: &'static Backend,
    /// The title's root array of the stage's bind point.
    roots: &'a [Root],
    heaps: &'a [usize; 2],
    bind: Bind,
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
        host_views(host)?;
        let words = user_words(
            &host.user_data,
            layout.user_data_words as usize,
            self.roots,
            |h| self.heap_start(h),
            Self::buffer_address,
        )?;
        count(C::UnsetArgs, u64::from(words.unset));
        count(C::OutsideHeaps, u64::from(words.outside));
        count(C::NoAddress, u64::from(words.no_address));
        count(C::UnknownHost, u64::from(words.unknown));
        rec.set_user_data(self.bind, stage, 0, &words.words);
        for (kind, slots) in view_slots(host) {
            for &slot in slots {
                let Some(index) = view_index(layout, slot, kind) else {
                    continue;
                };
                if slot >= HOST_SLOTS {
                    // The strides table (`host_views` let nothing else by).
                    rec.set_root_view_range(
                        self.bind,
                        stage,
                        index,
                        self.b.strides.address,
                        STRIDES_BYTES,
                    );
                    continue;
                }
                let biased = host
                    .user_data
                    .iter()
                    .any(|u| u.slot == slot && u.root == RootType::Other(USER_VIEW_BIAS));
                self.bind_view(snap, rec, stage, index, slot, kind, biased);
            }
        }
        Ok(())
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
            null(rec);
            return;
        };
        // A shader that adds the view's bias is given the view from the 16
        // bytes below its address (`address & !15`); it adds the rest.
        let bias = if biased { address & 15 } else { 0 };
        let (at, room) = (r.address - bias, r.room + bias);
        let named = Range::new(address, r.room);
        rec.note_named(named);
        match kind {
            RootViewKind::Cbv => rec.set_root_view(self.bind, stage, index, at),
            RootViewKind::Srv => rec.set_root_view_range(self.bind, stage, index, at, room),
            RootViewKind::Uav => {
                rec.note_gpu_write(named);
                rec.set_root_view_range(self.bind, stage, index, at, room);
            }
        }
    }
}

// ---- pipelines --------------------------------------------------------

/// Why a ticket gave no pipeline.
enum Wait {
    /// The pool made none: the pipeline is refused.
    Failed(String),
    /// It did not come in time: the recording fails.
    TimedOut(String),
}

/// The pipeline of `ticket`, waited for up to [`TICKET_LIMIT`].
fn wait_ticket(b: &Backend, ticket: Ticket) -> Result<Pipeline, Wait> {
    let start = Instant::now();
    let mut waited = false;
    loop {
        match b.compile.get(ticket) {
            Some(Ok(p)) => {
                if waited {
                    let us = start.elapsed().as_micros() as u64;
                    count(C::Waits, 1);
                    count_longest(us);
                }
                return Ok(p);
            }
            Some(Err(e)) => return Err(Wait::Failed(e.to_string())),
            None => {
                waited = true;
                if start.elapsed() >= TICKET_LIMIT {
                    count(C::Waits, 1);
                    count_longest(start.elapsed().as_micros() as u64);
                    return Err(Wait::TimedOut(format!(
                        "no pipeline for ticket {} after {TICKET_LIMIT:?}",
                        ticket.0
                    )));
                }
                std::thread::sleep(Duration::from_micros(200));
            }
        }
    }
}

// ---- Execute ----------------------------------------------------------

/// `ExecuteCommandLists[X]` on a queue of `kind`: each list's recording goes
/// to the submitter, in the title's order. A list that has none (made before
/// the backend, still open, failed, or named again) is skipped and counted.
pub(crate) fn execute(b: &'static Backend, kind: QueueKind, lists: &[This]) {
    let mut recs = Vec::new();
    for &list in lists {
        if list.is_null() {
            continue;
        }
        let Some(mut side) = crate::list::vk_side(list) else {
            count(C::NotVk, 1);
            continue;
        };
        match side.take() {
            Take::Ready(r) => recs.push(*r),
            Take::Twice => {
                count(C::Twice, 1);
                say_once(
                    &TWICE_SAID,
                    "a list executed twice without a Reset is refused",
                );
            }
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
    if recs.is_empty() {
        return;
    }
    let n = recs.len() as u64;
    match b
        .submit
        .submit(&b.dev, kind, recs, crate::frame::current() as u32)
    {
        Ok(_) => count(C::Executed, n),
        Err(e) => {
            count(C::SubmitErrors, 1);
            tracing::error!(error = %e, lists = n, "vk: the submitter refused lists");
        }
    }
    log_now();
}

static TWICE_SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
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
        Bytecode, ComputeHead, PIPELINE_IIDS, Translated, create_compute, prime_translation,
    };
    use crate::queue::for_tests::{execute_lists, queue};

    const MIB: usize = 1 << 20;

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
    // `victory_vk::shader::dxil`.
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
            computed: Default::default(),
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
        let w = user_words(&data, 12, &roots, heap, entry).expect("no memory path");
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
        )
        .expect("no memory path");
        assert_eq!((w.words[0], w.no_address), (0, 1));
        // The memory directory's base is not supported under vk.
        assert_eq!(
            user_words(
                &[user(0, 0, RootType::Other(USER_MEMORY_BASE), 0)],
                4,
                &roots,
                heap,
                none
            ),
            Err(Skip::MemoryPath)
        );
    }

    // P5, vk-lead 12-02: a root view is named to the recorder by its place among the stage's
    // root views (`RootLayout::root_views`, ordered by register then kind), not by its root slot.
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
        assert_eq!(host_views(&with(vec![3, SLOT_STRIDES], vec![2])), Ok(()));
        assert_eq!(
            host_views(&with(vec![SLOT_STRIDES, SLOT_MEMORY], vec![])),
            Err(Skip::MemoryPath)
        );
        assert_eq!(
            host_views(&with(vec![], vec![SLOT_FAULTS])),
            Err(Skip::MemoryPath)
        );
        assert_eq!(
            host_views(&with(vec![SLOT_RECORDS], vec![])),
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

    // P5, vk-lead 12-02: a list executed twice without a Reset is refused (counted, nothing
    // submitted the second time); a Reset then a new recording works and runs; a list released
    // unsubmitted, open or closed, and one reset while closed, give their arena back to the pool
    // (`CmdArenaPool::counts`).
    #[test]
    fn gpu_vk_a_list_runs_once_per_recording_and_gives_its_arena_back() {
        if !in_vk("gpu_vk_a_list_runs_once_per_recording_and_gives_its_arena_back") {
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

        // Executed: runs once; named again without a Reset it is refused and counted.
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
        let (q, f) = (queue(0), fence());
        execute_lists(q, &[l]);
        assert_eq!(queue_signal(q, f, 1), S_OK);
        assert!(within(Duration::from_secs(10), || completed(f) == 1));
        let n = counts();
        assert_eq!(
            (n.executed - before.executed, n.twice - before.twice),
            (1, 1),
            "the second Execute is refused, not run"
        );
        // The same list twice in one call: once.
        // Reset and record again: it runs again.
        put_words(dst, &[0; 8]);
        assert_eq!(reset(l, a, pso), S_OK);
        record(l);
        run(&[l, l]);
        let n = counts();
        assert_eq!(
            (n.executed - before.executed, n.twice - before.twice),
            (2, 2),
            "a recorded list runs, and named twice in a call it runs once"
        );
        assert_eq!(
            get_words(dst, 8),
            (0..8).map(|i| 0x500 + i).collect::<Vec<_>>()
        );
        for o in [l, f, q, a, pso] {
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
}
